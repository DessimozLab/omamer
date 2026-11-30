"""
References that the current mkdb index build must reproduce:
- the k-mer table kernel before the allocation-free rewrite (one np.unique and
  one root-to-leaf LCA per k-mer);
- the suffix array of the translated buffer, filtered and with the HOG of each
  suffix, which _sort_kmers replaces.
"""
import numba
import numpy as np

from omamer.alphabets import get_transform
from omamer.hierarchy import get_lca_off
from omamer.merge_search import cumulate_counts_1fam


@numba.njit
def _same_kmer(seq_buff, sa, kmer, jj, k):
    kmer_jj = seq_buff[sa[jj] : (sa[jj] + k)].view(np.uint8)
    return np.all(np.equal(kmer, kmer_jj))


@numba.njit
def _compute_many_lca_hogs(hog_offsets, fam_offsets, hog_parents):
    """
    compute lca hogs for a list of hogs and their families
    """
    # as many lca hogs as unique families
    lca_hogs = np.zeros((np.unique(fam_offsets).size,), dtype=np.int32)

    # keep track of family, the corresponding hogs and the lca hog offset
    curr_fam = fam_offsets[0]
    curr_hogs = list(
        hog_offsets[0:1]
    )  # set the type of items in list to integers
    lca_off = 0

    for i in range(1, len(hog_offsets)):
        fam = fam_offsets[i]
        # wait to have all hogs of the family between computing the lca hog
        if fam == curr_fam:
            curr_hogs.append(hog_offsets[i])
        else:
            lca_hogs[lca_off] = get_lca_off(curr_hogs, hog_parents)
            curr_hogs = list(hog_offsets[i : i + 1])
            curr_fam = fam
            lca_off += 1

    # last family
    lca_hogs[lca_off] = get_lca_off(curr_hogs, hog_parents)
    return lca_hogs


@numba.njit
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
):
    ii = 0  # pointer to sa offset of kk
    kk = 0  # pointer to k-mer (offset in table_idx)
    ii_table_buff = 0  # pointer to offset in table_buff (~rows of k-mer table)
    trans = get_transform(k, DIGITS_AA)
    while ii < len(sa):
        ## compute the new k-mer (kk1)
        kmer = seq_buff[sa[ii] : (sa[ii] + k)].view(np.uint8)
        kk1 = 0
        for i in range(k):
            kk1 += int(DIGITS_AA_LOOKUP[kmer[i]] * trans[i])

        ## find offset of new k-mer in sa (jj)
        # the suffix array is sorted by the translated sequences, so
        # the suffixes of the k-mer are compared in translated form
        translated_kmer = translated[sa[ii] : (sa[ii] + k)].view(np.uint8)
        # first in windows of 50s
        # THIS MAY NEED TO BE INCREASED OVER TIME AND IS OPTIMISED FOR THE LUCA DB
        jj = min(ii + 50, len(sa))
        while (jj < len(sa)) and _same_kmer(translated, sa, translated_kmer, jj, k):
            jj = min(jj + 50, len(sa))

        # then, refine with binary search
        lo = max(ii, (jj - 50) + 1)
        hi = jj
        while lo < hi:
            m = int(np.floor((lo + hi) / 2))
            if _same_kmer(translated, sa, translated_kmer, m, k):
                lo = m + 1
            else:
                hi = m
        jj = lo

        ## compute LCA HOGs containing current k-mer (kk)
        # get the hog offsets for each suffix containing kk
        hog_offsets = np.unique(sa_mask[ii:jj])

        # get the corresponding fam offsets
        fam_offsets = hog_fams[hog_offsets]

        # compute the LCA hog offsets
        lca_hog_offsets = _compute_many_lca_hogs(
            hog_offsets, fam_offsets, hog_parents
        )

        ## store kmer counts of fams and lca hogs, without the
        ## k-mers above the document-frequency cap
        nr_lca_hog_offsets = len(lca_hog_offsets)
        if max_df == 0 or nr_lca_hog_offsets <= max_df:
            hog_kmer_counts[lca_hog_offsets] = hog_kmer_counts[lca_hog_offsets] + 1

        ## store LCA HOGs in table buffer
        table_buff[
            ii_table_buff : ii_table_buff + nr_lca_hog_offsets
        ] = lca_hog_offsets

        ## store buffer offset in table index at offset corresponding to k-mer integer encoding
        table_idx[kk : kk1 + 1] = ii_table_buff

        ## find buffer offset of new k-mer in table index
        ii_table_buff += nr_lca_hog_offsets
        ii = jj
        kk = kk1 + 1

    # fill until the end
    table_idx[kk:] = ii_table_buff
    return ii_table_buff


def filtered_suffixarray(seq_buff, translated, prot_hog, prot_sp, sp_filter, k):
    """
    the suffix array of the translated buffer without the suffixes of hidden
    species and those within k - 1 letters of a protein end, and the HOG of
    each, as mkdb computed them before _sort_kmers
    """
    from pydivsufsort import divsufsort

    n = len(prot_hog)
    sa = divsufsort(translated.view(np.uint8).copy())
    sa[:n].sort()  # Sort delimiters by position
    sa_mask = np.zeros(sa.shape, dtype=np.uint32)
    sa_filter = np.zeros(sa.shape, dtype=np.bool_)
    _compute_mask_and_filter(sa, sa_mask, sa_filter, k, n, prot_sp, prot_hog, sp_filter)
    sa = sa[~sa_filter[sa]]
    return sa, sa_mask[sa]


@numba.njit(parallel=True)
def _compute_mask_and_filter(
    sa, sa_mask, sa_filter, k, n, prot2spoff, prot2hogoff, sp_filter
):
    """
    1. compute a mapper between suffixes and HOGs
    2. simultaneously, compute suffix filter for species and suffixes < k
    """
    for i in numba.prange(n):
        # leverages the sorted protein delimiters at the beggining of the sa to get the suffix offsets by protein
        s = (sa[i - 1] if i > 0 else -1) + 1
        e = sa[i] + 1
        sa_mask[s:e] = prot2hogoff[i]
        if sp_filter[prot2spoff[i]]:
            sa_filter[s:e] = True
        else:
            sa_filter[(e - k) : e] = True




@numba.njit(parallel=True)
def cumulate_counts_nfams(
    hog_counts, fam_level_off, fam_level_num, level_arr, hog2parent
):
    hog_cum_counts = hog_counts.copy()

    for i in numba.prange(len(fam_level_off)):
        s = fam_level_off[i]
        e = np.int32(s + fam_level_num[i] + 2)
        fam_level_offsets = level_arr[s:e]
        cumulate_counts_1fam(hog_cum_counts, fam_level_offsets, hog2parent)

    return hog_cum_counts
