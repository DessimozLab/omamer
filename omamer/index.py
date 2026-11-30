"""
    OMAmer - tree-driven and alignment-free protein assignment to sub-families

    (C) 2024-2025 Nikolai Romashchenko <nikolai.romashchenko@unil.ch>
    (C) 2022-2023 Alex Warwick Vesztrocy <alex.warwickvesztrocy@unil.ch>
    (C) 2019-2021 Victor Rossier <victor.rossier@unil.ch> and
                  Alex Warwick Vesztrocy <alex@warwickvesztrocy.co.uk>

    This file is part of OMAmer.

    OMAmer is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OMAmer is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with OMAmer. If not, see <http://www.gnu.org/licenses/>.
"""
import gc

from property_manager import lazy_property
import numba
import numpy as np

from ._utils import LOG
from .alphabets import Alphabet, get_transform
from .hierarchy import get_leaves


# numba kernels of the k-mer table build, at module level so that they are
# compiled once and cached (NUMBA_CACHE_DIR), not at every build
@numba.njit(cache=True)
def _same_kmer(translated, sa, s, jj, k):
    """
    whether the suffix sa[jj] starts with the k letters at translated[s]
    """
    t = sa[jj]
    for i in range(k):
        if translated[s + i] != translated[t + i]:
            return False
    return True


@numba.njit(cache=True)
def _kmer_run_end(sa, translated, ii, hi, k):
    """
    end of the run of suffixes in sa[ii:hi] with the translated k-mer of sa[ii]
    """
    s = sa[ii]
    # first in windows of 50s
    # THIS MAY NEED TO BE INCREASED OVER TIME AND IS OPTIMISED FOR THE LUCA DB
    jj = min(ii + 50, hi)
    while (jj < hi) and _same_kmer(translated, sa, s, jj, k):
        jj = min(jj + 50, hi)

    # then, refine with binary search
    lo = max(ii, (jj - 50) + 1)
    while lo < jj:
        m = (lo + jj) // 2
        if _same_kmer(translated, sa, s, m, k):
            lo = m + 1
        else:
            jj = m
    return lo


@numba.njit(cache=True)
def _kmer_chunk_bounds(sa, translated, k, n_chunks):
    """
    split sa in n_chunks chunks of about equal size, moving each cut forward
    to the end of the k-mer run it falls in, so that no run is split
    """
    n = len(sa)
    bounds = np.zeros(n_chunks + 1, dtype=np.int64)
    for c in range(1, n_chunks):
        cut = max(bounds[c - 1], (n * c) // n_chunks)
        if 0 < cut < n:
            cut = _kmer_run_end(sa, translated, cut - 1, n, k)
        bounds[c] = cut
    bounds[n_chunks] = n
    return bounds


@numba.njit(cache=True)
def _hog_depths(hog_parents):
    """
    depth of every HOG below its root-HOG (root-HOG: 0)
    """
    n = len(hog_parents)
    depth = np.full(n, -1, dtype=np.int64)
    for h in range(n):
        # climb to the first HOG of known depth, then assign on the way back
        x = h
        d = 0
        while x != -1 and depth[x] < 0:
            x = hog_parents[x]
            d += 1
            if d > n:
                raise ValueError("cycle in parent pointers")
        base = -1 if x == -1 else depth[x]
        x = h
        while x != -1 and depth[x] < 0:
            depth[x] = base + d
            d -= 1
            x = hog_parents[x]
    return depth


@numba.njit(cache=True)
def _lca2(a, b, hog_parents, hog_depth):
    """
    LCA of two HOGs of the same root-HOG
    """
    a = np.int64(a)
    b = np.int64(b)
    while hog_depth[a] > hog_depth[b]:
        a = hog_parents[a]
    while hog_depth[b] > hog_depth[a]:
        b = hog_parents[b]
    while a != b:
        a = hog_parents[a]
        b = hog_parents[b]
    return a


@numba.njit(cache=True)
def _kmer_lca_hogs(
    sa_mask, ii, jj, hog_fams, hog_parents, hog_depth, hog_seen, fam_seen, fam_lca, stamp, out
):
    """
    write to out the LCA HOG of each family with a suffix in sa_mask[ii:jj],
    in family order, and return their number (at most jj - ii). hog_seen and
    fam_seen hold the stamp of the last k-mer that saw a HOG / family, so the
    scratch arrays are never cleared and nothing is allocated.
    """
    n = 0
    for t in range(ii, jj):
        h = sa_mask[t]
        if hog_seen[h] == stamp:
            continue
        hog_seen[h] = stamp
        f = hog_fams[h]
        if fam_seen[f] != stamp:
            fam_seen[f] = stamp
            fam_lca[f] = h
            out[n] = f
            n += 1
        else:
            fam_lca[f] = _lca2(fam_lca[f], h, hog_parents, hog_depth)
    if n > 1:
        out[:n].sort()
    for i in range(n):
        out[i] = fam_lca[out[i]]
    return n


@numba.njit(cache=True)
def _kmer_code(seq_u8, s, k, trans, DIGITS_AA_LOOKUP):
    code = 0
    for i in range(k):
        code += int(DIGITS_AA_LOOKUP[seq_u8[s + i]] * trans[i])
    return code


@numba.njit(cache=True)
def _shift_offsets(table_idx, lo, hi, empty, shift):
    for i in range(lo, hi):
        if table_idx[i] != empty:
            table_idx[i] += shift


@numba.njit(cache=True)
def _kmer_table_chunk(
    sa,
    seq_u8,
    tr_u8,
    sa_mask,
    hog_fams,
    hog_parents,
    hog_depth,
    n_fams,
    table_idx,
    table_buff,
    counts,
    codes,
    lo,
    hi,
    k,
    trans,
    DIGITS_AA_LOOKUP,
    max_df,
):
    """
    k-mers of sa[lo:hi]: their LCA HOGs are written to table_buff from lo
    on, the offset of each k-mer relative to lo to table_idx at its code, and
    they are counted in counts. The codes of the first and last k-mer go to
    codes. Returns the number of LCA HOGs.
    """
    hog_seen = np.zeros(len(hog_parents), dtype=np.int64)
    fam_seen = np.zeros(n_fams, dtype=np.int64)
    fam_lca = np.zeros(n_fams, dtype=np.int64)
    ii = lo
    stamp = 0
    ii_buff = lo
    while ii < hi:
        stamp += 1
        ## compute the k-mer code from the original sequences
        kk1 = _kmer_code(seq_u8, sa[ii], k, trans, DIGITS_AA_LOOKUP)

        ## find the end of the k-mer run, compared in translated form
        jj = _kmer_run_end(sa, tr_u8, ii, hi, k)

        ## LCA HOGs containing the k-mer, written in place
        nr_lca = _kmer_lca_hogs(
            sa_mask, ii, jj, hog_fams, hog_parents, hog_depth,
            hog_seen, fam_seen, fam_lca, stamp, table_buff[ii_buff:],
        )

        ## count the k-mer for its LCA HOGs, without the k-mers above the
        ## document-frequency cap
        if max_df == 0 or nr_lca <= max_df:
            for i in range(ii_buff, ii_buff + nr_lca):
                counts[table_buff[i]] += 1

        table_idx[kk1] = ii_buff - lo
        if ii == lo:
            codes[0] = kk1
        codes[1] = kk1
        ii_buff += nr_lca
        ii = jj
    return ii_buff - lo


@numba.njit(cache=True)
def _compact_table_buff(table_buff, bounds, buff_len, buff_off):
    """
    move the chunk regions of table_buff to the left, in order
    """
    for c in range(len(buff_len)):
        s = bounds[c]
        d = buff_off[c]
        if s != d:
            for i in range(buff_len[c]):
                table_buff[d + i] = table_buff[s + i]


@numba.njit(cache=True)
def _fill_table_idx_gaps(table_idx, empty, end):
    """
    codes without k-mer (empty) point to the next k-mer, or to the end
    """
    nxt = end
    for i in range(len(table_idx) - 1, -1, -1):
        if table_idx[i] == empty:
            table_idx[i] = nxt
        else:
            nxt = table_idx[i]


@numba.njit(parallel=True, nogil=True, cache=True)
def _compute_kmer_table(
    sa,
    seq_buff,
    translated,
    sa_mask,
    hog_fams,
    hog_parents,
    table_idx,
    table_buff,
    hog_kmer_counts,
    k,
    DIGITS_AA,
    DIGITS_AA_LOOKUP,
    max_df,
    n_chunks,
):
    """
    For every k-mer (run of suffixes with the same translated k-mer in sa),
    store the LCA HOG of each family containing it in table_buff, its buffer
    offset in table_idx at its code, and count it for its LCA HOGs unless it
    is in more families than max_df (0: no cap). The codes without k-mer
    point to the next k-mer.

    The sa is cut in n_chunks chunks on k-mer boundaries, processed in
    parallel; each chunk writes into its own region of table_buff (a k-mer
    has at most as many LCA HOGs as suffixes) and its offsets relative to that
    region into table_idx (the codes of a chunk are its own). Then the regions
    are compacted and the offsets shifted. The output does not depend on
    n_chunks.

    The loops are in serial helpers: in a parallel function, numba turns
    array expressions and slice assignments into parallel regions of their
    own, which is slow when done per k-mer.
    """
    n_chunks = max(1, n_chunks)
    seq_u8 = seq_buff.view(np.uint8)
    tr_u8 = translated.view(np.uint8)
    bounds = _kmer_chunk_bounds(sa, tr_u8, k, n_chunks)
    trans = get_transform(k, DIGITS_AA)
    hog_depth = _hog_depths(hog_parents)
    n_hogs = len(hog_parents)
    n_fams = hog_fams.max() + 1 if n_hogs > 0 else 0

    empty = np.uint32(0xFFFFFFFF)
    for i in range(len(table_idx)):
        table_idx[i] = empty
    buff_len = np.zeros(n_chunks, dtype=np.int64)
    chunk_codes = np.zeros((n_chunks, 2), dtype=np.int64)
    # a HOG is counted at most once per k-mer, so uint32 is enough
    chunk_counts = np.zeros((n_chunks, n_hogs), dtype=np.uint32)

    for c in numba.prange(n_chunks):
        buff_len[c] = _kmer_table_chunk(
            sa, seq_u8, tr_u8, sa_mask, hog_fams, hog_parents, hog_depth, n_fams,
            table_idx, table_buff, chunk_counts[c], chunk_codes[c],
            bounds[c], bounds[c + 1], k, trans, DIGITS_AA_LOOKUP, max_df,
        )

    buff_off = np.zeros(n_chunks + 1, dtype=np.int64)
    buff_off[1:] = np.cumsum(buff_len)
    _compact_table_buff(table_buff, bounds, buff_len, buff_off)

    # shift the offsets of every chunk to its compacted region
    for c in numba.prange(n_chunks):
        if bounds[c + 1] > bounds[c]:
            _shift_offsets(
                table_idx, chunk_codes[c, 0], chunk_codes[c, 1] + 1, empty, buff_off[c]
            )
    _fill_table_idx_gaps(table_idx, empty, buff_off[n_chunks])

    for h in numba.prange(n_hogs):
        for c in range(n_chunks):
            hog_kmer_counts[h] += chunk_counts[c, h]
    return buff_off[n_chunks]


@numba.njit(cache=True)
def _delimiters(seq_u8, n):
    """positions of the n protein delimiters (spaces) of the buffer"""
    out = np.empty(n, dtype=np.int64)
    j = 0
    for i in range(len(seq_u8)):
        if seq_u8[i] == 32:
            if j == n:
                raise ValueError("more delimiters than proteins")
            out[j] = i
            j += 1
    if j != n:
        raise ValueError("fewer delimiters than proteins")
    return out


@numba.njit(cache=True)
def _count_kmer_buckets(seq_u8, prot_start, prot_end, keep_prot, lo, hi, k, trans, lookup, lo_div, counts):
    """
    count the k-mers of the kept proteins lo..hi-1 by bucket (code // lo_div)
    """
    for i in range(lo, hi):
        if not keep_prot[i]:
            continue
        for p in range(prot_start[i], prot_end[i] - k + 1):
            counts[_kmer_code(seq_u8, p, k, trans, lookup) // lo_div] += 1


@numba.njit(cache=True)
def _scatter_kmer_buckets(
    seq_u8, prot_start, prot_end, keep_prot, prot_hog, lo, hi, k, trans, lookup, lo_div,
    fill, pos, hogs, low,
):
    """
    write the k-mers of the kept proteins lo..hi-1 into their buckets (from
    fill, which is advanced): position, HOG and code % lo_div
    """
    for i in range(lo, hi):
        if not keep_prot[i]:
            continue
        hog = prot_hog[i]
        for p in range(prot_start[i], prot_end[i] - k + 1):
            code = _kmer_code(seq_u8, p, k, trans, lookup)
            b = code // lo_div
            j = fill[b]
            pos[j] = p
            hogs[j] = hog
            low[j] = code % lo_div
            fill[b] = j + 1


@numba.njit(cache=True)
def _sort_kmer_bucket(pos, hogs, low, lo, hi, lo_div):
    """
    stable counting sort of pos[lo:hi] and hogs[lo:hi] by low[lo:hi]
    """
    n = hi - lo
    if n < 2:
        return
    counts = np.zeros(lo_div + 1, dtype=np.int64)
    for i in range(lo, hi):
        counts[low[i] + 1] += 1
    for c in range(lo_div):
        counts[c + 1] += counts[c]
    tmp_pos = np.empty(n, dtype=pos.dtype)
    tmp_hogs = np.empty(n, dtype=hogs.dtype)
    for i in range(lo, hi):
        j = counts[low[i]]
        tmp_pos[j] = pos[i]
        tmp_hogs[j] = hogs[i]
        counts[low[i]] = j + 1
    for i in range(n):
        pos[lo + i] = tmp_pos[i]
        hogs[lo + i] = tmp_hogs[i]


@numba.njit(cache=True)
def _sort_kmer_buckets(pos, hogs, low, bucket_off, buckets, lo_div):
    for b in buckets:
        _sort_kmer_bucket(pos, hogs, low, bucket_off[b], bucket_off[b + 1], lo_div)


@numba.njit(cache=True)
def _protein_chunks(prot_end, n_chunks):
    """bounds of n_chunks chunks of proteins with about the same number of residues"""
    n = len(prot_end)
    pbounds = np.zeros(n_chunks + 1, dtype=np.int64)
    total = prot_end[n - 1] if n > 0 else 0
    for c in range(1, n_chunks):
        pbounds[c] = max(pbounds[c - 1], np.searchsorted(prot_end, (total * c) // n_chunks))
    pbounds[n_chunks] = n
    return pbounds


@numba.njit(cache=True)
def _bucket_groups(bucket_off, n_groups):
    """
    the buckets in n_groups groups of about the same size (largest bucket
    first, to the smallest group): group offsets and buckets by group
    """
    n_buckets = len(bucket_off) - 1
    sizes = np.empty(n_buckets, dtype=np.int64)
    for b in range(n_buckets):
        sizes[b] = bucket_off[b + 1] - bucket_off[b]
    order = np.argsort(-sizes)
    group_size = np.zeros(n_groups, dtype=np.int64)
    group_of = np.empty(n_buckets, dtype=np.int64)
    group_n = np.zeros(n_groups + 1, dtype=np.int64)
    for b in order:
        g = np.argmin(group_size)
        group_of[b] = g
        group_size[g] += sizes[b]
        group_n[g + 1] += 1
    group_off = np.cumsum(group_n)
    fill = group_off[:-1].copy()
    group_buckets = np.empty(n_buckets, dtype=np.int64)
    for b in range(n_buckets):
        g = group_of[b]
        group_buckets[fill[g]] = b
        fill[g] += 1
    return group_off, group_buckets


@numba.njit(parallel=True, nogil=True, cache=True)
def _sort_kmers(
    seq_u8, prot_start, prot_end, keep_prot, prot_hog, k, trans, lookup, n_letters,
    pos_like, n_chunks,
):
    """
    The positions of the k-mers of the kept proteins (k letters inside the
    protein), sorted by k-mer code and, within a k-mer, by position; and the
    HOG of each. This is the suffix array of the buffer, filtered as mkdb
    filters it, up to the order of the suffixes of each k-mer, which the
    k-mer table does not depend on.

    Two-level parallel counting sort: the k-mers of chunks of proteins go to
    buckets of their first letters (stable; 3 letters for k = 6), then each
    bucket is sorted by the code of the other letters.
    """
    n_chunks = max(1, n_chunks)
    # the first letters make the bucket, the code of the others (< lo_div)
    # must fit in uint16
    n_hi_letters = 0
    while n_letters ** (k - n_hi_letters) > 65535:
        n_hi_letters += 1
    lo_div = n_letters ** (k - n_hi_letters)
    n_buckets = n_letters ** n_hi_letters

    # chunks of proteins with about the same number of residues
    pbounds = _protein_chunks(prot_end, n_chunks)

    counts = np.zeros((n_chunks, n_buckets), dtype=np.int64)
    for c in numba.prange(n_chunks):
        _count_kmer_buckets(
            seq_u8, prot_start, prot_end, keep_prot, pbounds[c], pbounds[c + 1],
            k, trans, lookup, lo_div, counts[c],
        )

    # bucket-major, chunk-minor offsets: the buckets keep the position order
    fill = np.zeros((n_chunks, n_buckets), dtype=np.int64)
    bucket_off = np.zeros(n_buckets + 1, dtype=np.int64)
    off = 0
    for b in range(n_buckets):
        bucket_off[b] = off
        for c in range(n_chunks):
            fill[c, b] = off
            off += counts[c, b]
    bucket_off[n_buckets] = off

    pos = np.empty(off, dtype=pos_like.dtype)
    hogs = np.empty(off, dtype=prot_hog.dtype)
    low = np.empty(off, dtype=np.uint16)
    for c in numba.prange(n_chunks):
        _scatter_kmer_buckets(
            seq_u8, prot_start, prot_end, keep_prot, prot_hog, pbounds[c], pbounds[c + 1],
            k, trans, lookup, lo_div, fill[c], pos, hogs, low,
        )

    # buckets to groups of about the same size, sorted in parallel
    group_off, group_buckets = _bucket_groups(bucket_off, 4 * n_chunks)
    for g in numba.prange(len(group_off) - 1):
        _sort_kmer_buckets(
            pos, hogs, low, bucket_off, group_buckets[group_off[g] : group_off[g + 1]], lo_div
        )
    return pos, hogs


@numba.njit(cache=True)
def count_family_occurrence(tab, idx, h2f, max_df):
    c = np.zeros(h2f.max() + 1, dtype=np.int64)
    n = 0
    for i in range(len(idx) - 1):
        df = np.int64(idx[i + 1]) - np.int64(idx[i])
        if max_df != 0 and df > max_df:
            continue
        # the LCA HOGs of a k-mer are in different families
        for j in range(idx[i], idx[i + 1]):
            c[h2f[tab[j]]] += df
        n += df
    return c, n


@numba.njit(cache=True)
def _cumulate_counts_fam(hog_cum_counts, fam_level_offsets, hog2parent):
    """
    merge_search.cumulate_counts_1fam on the full HOG arrays, with a scratch
    array for the HOGs of the family only (fam_level_offsets[0] to
    fam_level_offsets[-2]): the original zeroes one of the size of all HOGs
    per family, which is quadratic in the database size (LUCA: ~20 MB per
    family, ~1 M families)
    """
    n_levels = fam_level_offsets.size - 2
    if n_levels <= 0:
        return
    lo = fam_level_offsets[0]
    best = np.zeros(fam_level_offsets[n_levels] - lo, dtype=np.uint32)

    # iterate over the levels backward
    for i in range(n_levels):
        a = fam_level_offsets[n_levels - 1 - i]
        b = fam_level_offsets[n_levels - i]

        # when reaching level, sum all hog counts with their best child count
        for j in range(a, b):
            hog_cum_counts[j] += best[j - lo]

        # update the best child count of the parents of the current hogs
        for j in range(a, b):
            parent_off = hog2parent[j]
            if parent_off != -1:
                best[parent_off - lo] = max(best[parent_off - lo], hog_cum_counts[j])


@numba.njit(parallel=True, nogil=True, cache=True)
def cumulate_counts_nfams(
    hog_counts, fam_level_off, fam_level_num, level_arr, hog2parent
):
    hog_cum_counts = hog_counts.copy()

    for i in numba.prange(len(fam_level_off)):
        s = fam_level_off[i]
        e = np.int32(s + fam_level_num[i] + 2)
        _cumulate_counts_fam(hog_cum_counts, level_arr[s:e], hog2parent)

    return hog_cum_counts


class Index(object):
    def __init__(
        self,
        db,
        k=6,
        reduced_alphabet=False,
        hidden_taxa=[],
        kmer_max_df=0,
        ss_kmer_max_df=0,
        seq_min_distinct=None,
        ss_min_distinct=None,
    ):
        # load database object
        self.db = db

        # load k, alphabet size and hidden taxa
        if "/Index" in self.db.db:
            self.k = self.db.db.root.Index._v_attrs["k"]
            alphabet_n = self.db.db.root.Index._v_attrs["alphabet_n"]
            self.hidden_taxa = self.db.db.root.Index._v_attrs["hidden_taxa"]
        else:
            self.k = k
            alphabet_n = 21 if not reduced_alphabet else 13
            self.hidden_taxa = hidden_taxa
            if kmer_max_df < 0 or ss_kmer_max_df < 0:
                raise ValueError("k-mer document-frequency caps must be >= 0")
            self.kmer_max_df = int(kmer_max_df)
            self.ss_kmer_max_df = int(ss_kmer_max_df)
            # low-complexity k-mer mask of each modality, stored for search
            self.min_distinct = {"seq": seq_min_distinct, "ss": ss_min_distinct}

        self.alphabet = Alphabet(n=alphabet_n)

    @lazy_property
    def sp_filter(self):
        sp_filter = np.full((len(self.db._db_Species),), False)
        if len(self.hidden_taxa) > 0:
            tax_tab = self.db._db_Taxonomy[:]
            child_tax = self.db._db_ChildrenTax[:]

            if len(self.hidden_taxa) > 0:
                LOG.debug(' - creating species filter to hide declared taxa')

            for hidden_taxon in self.hidden_taxa:
                LOG.debug('   - identifying: {}'.format(hidden_taxon))
                taxon = np.argwhere(tax_tab["ID"] == hidden_taxon.encode("ascii")).flatten()
                if len(taxon) == 0:
                    raise ValueError("Can't find {} in taxonomy.".format(hidden_taxon))
                elif len(taxon) > 1:
                    raise ValueError("Ambiguous taxon {}.".format(hidden_taxon))

                tax_ii = taxon[0]
                sp_ii = tax_tab[tax_ii]['SpeOff']

                if sp_ii >= 0:
                    # leaf (i.e., extant species listed)
                    LOG.debug('     - hiding {}'.format(self.db._db_Species[sp_ii]['ID'].decode('ascii')))
                    sp_filter[sp_ii] = True
                else:
                    # filter all leaves below declared taxon
                    for sp_jj in tax_tab["SpeOff"][get_leaves(tax_ii, tax_tab, child_tax)]:
                        LOG.debug('     - hiding {}'.format(self.db._db_Species[sp_jj]['ID'].decode('ascii')))
                        sp_filter[sp_jj] = True
        return sp_filter

    @property
    def kmer_table(self):
        return {
            "buff": self.db._db_Index_TableBuffer,
            "idx": self.db._db_Index_TableIndex,
        }

    ### main function to build the index ###
    def build_kmer_table(self, seq_buff, ss_buff=None):
        """
        Build the k-mer table of the sequences and, if ss_buff is given, the
        one of the 3Di sequences. Record i of both buffers is protein i.
        """
        assert self.db.mode in {"w", "a"}, "Index must be opened in write mode."
        assert "/Index" not in self.db.db, "Index has already been computed"

        idx = self.db.db.create_group("/", "Index", "hog indexes")
        idx._f_setattr("k", self.k)
        idx._f_setattr("alphabet_n", self.alphabet.n)
        idx._f_setattr("hidden_taxa", self.hidden_taxa)

        for modality, buff in (("seq", seq_buff), ("ss", ss_buff)):
            if buff is None:
                continue
            # free the large arrays of the database build and of the previous
            # modality that are only held by reference cycles: the index build
            # creates too few Python objects to trigger a full collection, and
            # without it the peak memory varied between runs (Vertebrata
            # 36-54 GB)
            gc.collect()
            translated = self.alphabet.translate(buff)
            self._build_kmer_table(buff, translated, modality=modality)
            del translated

    def _build_kmer_table(self, seq_buff, translated=None, modality="seq"):
        """
        Build the k-mer table of the sequence buffer: the k-mer positions are
        sorted by k-mer code (_sort_kmers), the codes computed from the original
        sequences; the positions of a k-mer are found by comparing the
        translated sequences, as with a reduced alphabet different k-mers of the
        original sequences belong to the same k-mer.

        modality is "seq" (sequences) or "ss" (3Di sequences, stored with the
        prefix SS). The family and HOG probabilities ignore the k-mers found
        in more families than the document-frequency cap of the modality.
        """
        if translated is None:
            translated = self.alphabet.translate(seq_buff)
        max_df = self.kmer_max_df if modality == "seq" else self.ss_kmer_max_df

        def estimate_family_prob(tab, idx, h2f, max_df):
            fam_occ, n = count_family_occurrence(tab, idx, h2f, max_df)
            return fam_occ / n

        def estimate_hog_prob(hog_counts, fam_tab, level_arr, hog2parent):
            hog_occ = cumulate_counts_nfams(
                hog_counts,
                fam_tab.col("LevelOff"),
                fam_tab.col("LevelNum"),
                level_arr[:],
                hog2parent,
            )

            return hog_occ / hog_counts.sum()

        LOG.debug(" - sort the k-mers and get their HOGs")
        n = len(self.db._db_Protein)
        seq_u8 = seq_buff.view(np.uint8)
        # proteins end with the delimiter (the space)
        prot_end = _delimiters(seq_u8, n)
        prot_start = np.zeros(n, dtype=np.int64)
        prot_start[1:] = prot_end[:-1] + 1
        keep_prot = ~self.sp_filter[self.db._db_Protein.col("SpeOff")]
        prot_hog = self.db._db_Protein.col("HOGoff").astype(np.uint32)
        # positions as int32 when they fit (as in the suffix array before)
        pos_like = np.empty(
            0, dtype=np.int32 if len(seq_u8) <= np.iinfo(np.int32).max else np.int64
        )
        sa, sa_mask = _sort_kmers(
            seq_u8,
            prot_start,
            prot_end,
            keep_prot,
            prot_hog,
            self.k,
            get_transform(self.k, self.alphabet.DIGITS_AA),
            self.alphabet.DIGITS_AA_LOOKUP,
            len(self.alphabet.DIGITS_AA),
            pos_like,
            numba.get_num_threads(),
        )
        del prot_start, prot_end, keep_prot, prot_hog

        LOG.debug(" - compute k-mer table")
        table_idx = np.zeros(
            (len(self.alphabet.DIGITS_AA) ** self.k + 1), dtype=np.uint32
        )

        # initiate buffer of size sa_mask, which is maximum size if all suffixes are from different HOGs
        table_buff = np.zeros((len(sa_mask)), dtype=np.uint32)

        hog_kmer_counts = np.zeros(len(self.db._db_HOG), dtype=np.uint64)

        h2f = self.db._db_HOG.col("FamOff")

        ii_table_buff = _compute_kmer_table(
            sa,
            seq_buff,
            translated,
            sa_mask,
            h2f,
            self.db._db_HOG.col("ParentOff"),
            table_idx,
            table_buff,
            hog_kmer_counts,
            self.k,
            self.alphabet.DIGITS_AA,
            self.alphabet.DIGITS_AA_LOOKUP,
            max_df,
            numba.get_num_threads(),
        )

        # remove extra space
        table_buff = table_buff[:ii_table_buff]

        LOG.debug(" - write k-mer table")
        idx = self.db.db.root.Index
        prefix = "" if modality == "seq" else "SS"
        idx._f_setattr("kmer_max_df" if modality == "seq" else "ss_kmer_max_df", max_df)
        min_distinct = self.min_distinct.get(modality)
        if min_distinct is not None:
            idx._f_setattr("{}_kmer_min_distinct".format(modality), int(min_distinct))
        self.db.db.create_carray(
            idx, prefix + "TableIndex", obj=table_idx, filters=self.db._compr
        )
        self.db.db.create_carray(
            idx, prefix + "TableBuffer", obj=table_buff, filters=self.db._compr
        )

        # compute the family / hog probability estimates, assuming binomial distns
        fam_prob = estimate_family_prob(table_buff, table_idx, h2f, max_df)
        self.db.db.create_carray(
            idx, prefix + "FamilyProbability", obj=fam_prob, filters=self.db._compr
        )

        hog_prob = estimate_hog_prob(
            hog_kmer_counts,
            self.db._db_Family,
            self.db._db_LevelOffsets,
            self.db._db_HOG.col("ParentOff"),
        )
        self.db.db.create_carray(
            idx, prefix + "HOGProbability", obj=hog_prob, filters=self.db._compr
        )
