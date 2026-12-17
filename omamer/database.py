"""
    OMAmer - tree-driven and alignment-free protein assignment to sub-families

    (C) 2024-2025  Nikolai Romashchenko <nikolai.romashchenko@unil.ch>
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
from Bio import SeqIO
from collections import defaultdict
from itertools import repeat
from packaging.version import parse as parse_version
from tqdm.auto import tqdm
import numba
import numpy as np
import os
import tables

from . import __version__
from .alphabets import Alphabet
from .hierarchy import (
    get_hog_child_prots,
    get_hog2taxa,
    traverse,
)
from .index import Index
from ._utils import LOG, is_progress_disabled, compute_file_md5, auto_open

# sanitises the 3Di sequences as the protein sequences, built once
_sanitise_3di = Alphabet(n=21).sanitise_seq
# the same as a byte table: upper-case, then the sanitiser's translation
_SANITISE_TABLE = np.frombuffer(
    bytes(range(256)).upper().translate(Alphabet(n=21).sanitize_translate),
    dtype=np.uint8,
)

# the 3Di records are read from the OMA structure file in blocks of about this
# many bytes (one HDF5 read per block instead of one per protein)
READ_BLOCK_BYTES = 1 << 28
# a block also ends where the next selected record starts more than this many
# bytes after the end of the previous one (the unselected records in between
# are not read)
READ_GAP_BYTES = 1 << 20

# rows of the HOG table appended at once
APPEND_BATCH_ROWS = 1000000

# rows of the OMA HogLevel table read at once (about 1 KB each), by the
# serial HOG selection and per task of the parallel one
HOG_READ_CHUNK_ROWS = 1 << 22
HOG_TASK_ROWS = 1 << 20


@numba.njit(nogil=True, cache=True)
def _kept_3di_length(src):
    """
    Number of the bytes of a raw 3Di record kept by
    `_normalise_structure_sequence`: the ASCII bytes (others are dropped),
    without the trailing NULs and then one trailing space.
    """
    n = 0
    for b in src:
        if b < 128:
            n += 1
    # trailing NULs, then one trailing space, of the ASCII bytes
    i = len(src) - 1
    while i >= 0 and (src[i] >= 128 or src[i] == 0):
        if src[i] == 0:
            n -= 1
        i -= 1
    while i >= 0 and src[i] >= 128:
        i -= 1
    if i >= 0 and src[i] == 32:
        n -= 1
    return n


@numba.njit(parallel=True, nogil=True, cache=True)
def _normalise_3di_block(block, rel_off, lens, table):
    """
    The records block[rel_off[r] : rel_off[r] + lens[r]] normalised as
    `_normalise_structure_sequence` does (sanitised, with the space
    delimiter), concatenated; and the start of each record in the output.
    """
    nrec = len(rel_off)
    out_len = np.empty(nrec, dtype=np.int64)
    for r in numba.prange(nrec):
        out_len[r] = _kept_3di_length(block[rel_off[r] : rel_off[r] + lens[r]]) + 1
    out_start = np.zeros(nrec + 1, dtype=np.int64)
    out_start[1:] = np.cumsum(out_len)
    out = np.empty(out_start[-1], dtype=np.uint8)
    for r in numba.prange(nrec):
        src = block[rel_off[r] : rel_off[r] + lens[r]]
        o = out_start[r]
        keep = out_len[r] - 1
        k = 0
        for b in src:
            if k == keep:
                break
            if b < 128:
                out[o + k] = table[b]
                k += 1
        out[o + keep] = 32
    return out, out_start


@numba.njit(parallel=True, nogil=True, cache=True)
def _gather_records(src, src_start, src_len, dst_start, dst):
    for r in numba.prange(len(src_start)):
        dst[dst_start[r] : dst_start[r] + src_len[r]] = src[
            src_start[r] : src_start[r] + src_len[r]
        ]


@numba.njit(cache=True)
def _median_seq_lengths(hog_parents, cprot_off, cprot_num, cprot_buff, prot_seq_lens):
    """
    median sequence length of the member proteins of every HOG (its own and
    those of its descendants), truncated to an integer; 0 without members
    """
    n = len(hog_parents)
    # number of member proteins of every HOG
    off = np.zeros(n + 1, dtype=np.int64)
    for h in range(n):
        x = h
        while x != -1:
            off[x + 1] += cprot_num[h]
            x = hog_parents[x]
    off = np.cumsum(off)

    # their sequence lengths, by HOG
    fill = off[:-1].copy()
    lens = np.empty(off[n], dtype=np.float64)
    for h in range(n):
        for i in range(cprot_off[h], cprot_off[h] + cprot_num[h]):
            seq_len = prot_seq_lens[cprot_buff[i]]
            x = h
            while x != -1:
                lens[fill[x]] = seq_len
                fill[x] += 1
                x = hog_parents[x]

    median = np.zeros(n, dtype=np.uint32)
    for h in range(n):
        if off[h + 1] > off[h]:
            median[h] = np.uint32(np.median(lens[off[h] : off[h + 1]]))
    return median


# open read-only HDF5 files of a read_slices worker process, by path
_WORKER_FILES = {}
# the row selection of the read_slices worker processes (set once per process)
_WORKER_SELECT = None


def _init_worker_select(select):
    global _WORKER_SELECT
    _WORKER_SELECT = select


def _select_fields(x, fields, trim, select=None):
    """
    the given fields of the table rows x (all of x if None), the byte-string
    fields in trim cut to their width (longer values become empty); with
    select = (field, sorted values), only the rows whose (cut) field is one of
    the values
    """
    if fields is None:
        return x
    cols = {}
    for f in fields:
        c = x[f]
        w = trim.get(f)
        if w is not None:
            c = np.where(np.char.str_len(c) <= w, c, b"").astype("S{}".format(w))
        cols[f] = c
    if select is not None:
        field, values = select
        c = cols[field]
        pos = np.searchsorted(values, c)
        pos[pos == len(values)] = 0
        keep = np.flatnonzero(values[pos] == c) if len(values) else np.zeros(0, dtype=np.int64)
        cols = {f: c[keep] for f, c in cols.items()}
    return cols


def _read_slice_worker(path, node_path, lo, hi, fields, trim):
    """node[lo:hi] of an HDF5 file, in a worker process of read_slices"""
    h = _WORKER_FILES.get(path)
    if h is None:
        h = _WORKER_FILES[path] = tables.open_file(path, "r")
    return _select_fields(h.get_node(node_path).read(lo, hi), fields, trim, _WORKER_SELECT)


def _is_descendant_hog(hog1, hog2):
    """
    True if hog1 is hog2 or one of its descendants: hog2 is one of the
    prefixes of hog1 ending before a dot (Database.parse_hogs)
    """
    if hog2 is None:
        return False
    sep = b"." if isinstance(hog1, bytes) else "."
    return hog1 == hog2 or hog1.startswith(hog2 + sep)


def _select_oma_family(rows, sel, excluded_roothogs):
    """
    Select and strip the HOGs of one OMA family. rows: (ID, Level,
    CompletenessScore, NrMemberGenes) of its HogLevel rows with a level in
    the taxonomic scope, sorted; sel: the selection parameters
    (_select_oma_hog_rows). Returns one list per root-HOG kept as a family, in
    order, of (ID suffix below the root-HOG, OMA HOG id, taxon, size,
    completeness) of the root-HOG and its sub-HOGs. The root-HOGs left out by
    the excluded families are appended to excluded_roothogs.
    """
    tax2level, roottax, include_younger_fams, min_fam_size, min_fam_completeness, logic, excluded = sel
    fams = []
    curr_roothog = None
    curr_ok = False
    i = 0
    n = len(rows)
    while i < n:
        hog = rows[i][0]
        # the HOG taxon is the oldest of its taxa (the first one at the
        # lowest level)
        best = i
        best_level = tax2level[rows[i][1]]
        j = i + 1
        while j < n and rows[j][0] == hog:
            level = tax2level[rows[j][1]]
            if level < best_level:
                best, best_level = j, level
            j += 1
        _, tax, comp, size = rows[best]

        # a descendant of the current root-HOG is a sub-HOG, stored if the
        # root-HOG passed the quality thresholds
        if _is_descendant_hog(hog, curr_roothog):
            if curr_ok:
                fams[-1].append((hog[len(curr_roothog) :], hog, tax, size, comp))
        # else, a new root-HOG (only at the root taxon unless
        # include_younger_fams), stored if it passes the thresholds
        elif include_younger_fams or tax == roottax:
            curr_roothog = hog
            if logic == "OR":
                ok = size >= min_fam_size or comp >= min_fam_completeness
            else:
                ok = size >= min_fam_size and comp >= min_fam_completeness
            # families removed on purpose, e.g. to make negative queries
            if hog.split(b".")[0] in excluded:
                excluded_roothogs.append(hog)
                ok = False
            curr_ok = ok
            if ok:
                fams.append([(hog[:0], hog, tax, size, comp)])
        i = j
    return fams


def _select_oma_hog_rows(hog_tab, lo, hi, sel):
    """
    Select the HOGs of the OMA families that start in the rows lo..hi-1 of
    hog_tab (HogLevel; a PyTables table or an array): the families are the
    runs of consecutive rows with the same Fam, so a family that starts
    before lo is left to the previous range, and the last one is read to its
    end. Only the rows with a level in the taxonomic scope are used: a HOG
    without such a level is skipped, and only the in-scope levels of a HOG
    decide. Returns the families (_select_oma_family) and the excluded
    root-HOGs.
    sel: (tax2level, root taxon, include_younger_fams, min_fam_size,
    min_fam_completeness, logic, excluded families)
    """
    n = len(hog_tab)
    rows = hog_tab[lo:hi]
    if lo > 0:
        first = np.flatnonzero(rows["Fam"] != hog_tab[lo - 1 : lo]["Fam"][0])
        if len(first) == 0:
            return [], []
        rows = rows[first[0] :]
    # the last family, to its end
    parts = [rows]
    last = rows["Fam"][-1]
    end, step = hi, 1 << 12
    while end < n:
        more = hog_tab[end : min(end + step, n)]
        stop = np.flatnonzero(more["Fam"] != last)
        if len(stop):
            parts.append(more[: stop[0]])
            break
        parts.append(more)
        end += len(more)
        step *= 2
    if len(parts) > 1:
        rows = np.concatenate(parts)
    del parts

    tax2level = sel[0]
    fam_col = rows["Fam"]
    new_run = np.empty(len(rows), dtype=np.bool_)
    new_run[0] = True
    new_run[1:] = fam_col[1:] != fam_col[:-1]
    in_scope = np.fromiter(
        (x in tax2level for x in rows["Level"].tolist()), dtype=np.bool_, count=len(rows)
    )
    run_id = np.cumsum(new_run)[in_scope]
    rows = rows[in_scope]
    # the rows as Python values: much faster than numpy record access
    cols = [rows[c].tolist() for c in ("ID", "Level", "CompletenessScore", "NrMemberGenes")]
    del rows
    bounds = np.flatnonzero(np.diff(run_id)) + 1
    starts = [0] + bounds.tolist()
    ends = bounds.tolist() + [len(run_id)]

    fams, excluded_roothogs = [], []
    for i, j in zip(starts, ends):
        if i == j:
            continue
        # sorted by HOG id; (ID, Level) is unique in HogLevel, so this is
        # the order of np.sort(order="ID") (ID, then the other fields)
        fam_rows = sorted(zip(*(c[i:j] for c in cols)))
        fams.extend(_select_oma_family(fam_rows, sel, excluded_roothogs))
    return fams, excluded_roothogs


def _select_oma_hogs_worker(path, node_path, lo, hi, sel):
    """_select_oma_hog_rows of an HDF5 table, in a worker process"""
    h = _WORKER_FILES.get(path)
    if h is None:
        h = _WORKER_FILES[path] = tables.open_file(path, "r")
    return _select_oma_hog_rows(h.get_node(node_path), lo, hi, sel)


def read_slices(node, ranges, workers=1, fields=None, trim=None, select=None):
    """
    Yield node[lo:hi] for each (lo, hi) in ranges, in order (for a table: a
    dict of the given fields; byte-string fields in trim cut to the given
    width, longer values become empty; with select = (field, sorted values),
    only the rows whose field is one of the values). An HDF5 node is read by
    that many worker processes, each with its own read-only handle of the
    file: reading is bound by decompression on one CPU, and HDF5 does not run
    in parallel threads. At most 2 x workers ranges are in flight.
    """
    trim = trim or {}
    if workers <= 1 or not isinstance(node, tables.Leaf) or len(ranges) <= 1:
        for lo, hi in ranges:
            if isinstance(node, tables.Leaf):
                yield _select_fields(node.read(lo, hi), fields, trim, select)
            else:
                yield node[lo:hi]
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    path, node_path = node._v_file.filename, node._v_pathname
    # spawn: the parent runs numba and OpenMP threads, which do not survive
    # a fork
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker_select,
        initargs=(select,),
    ) as pool:
        pending = []
        it = iter(ranges)
        for lo, hi in it:
            pending.append(pool.submit(_read_slice_worker, path, node_path, lo, hi, fields, trim))
            if len(pending) >= 2 * workers:
                break
        while pending:
            x = pending.pop(0).result()
            for lo, hi in it:
                pending.append(pool.submit(_read_slice_worker, path, node_path, lo, hi, fields, trim))
                break
            yield x


def _read_blocks(so, sl):
    """
    blocks (first, last + 1) of the records sorted by offset (so, lengths
    sl): about READ_BLOCK_BYTES each, ending where the gap to the next
    record is larger than READ_GAP_BYTES
    """
    # positions after which the gap to the next record is too large to read
    gap_ends = np.flatnonzero(so[1:] - (so[:-1] + sl[:-1]) > READ_GAP_BYTES) + 1
    blocks = []
    i = 0
    while i < len(so):
        j = max(i + 1, int(np.searchsorted(so, so[i] + READ_BLOCK_BYTES, "left")))
        g = np.searchsorted(gap_ends, i, "right")
        if g < len(gap_ends):
            j = min(j, int(gap_ends[g]))
        blocks.append((i, j))
        i = j
    return blocks


def read_records(buffer, offsets, lengths, workers=1):
    """
    The records buffer[offsets[i] : offsets[i] + lengths[i]], concatenated in
    this order. The records are read in blocks of about READ_BLOCK_BYTES, in
    the order of their offsets; a gap larger than READ_GAP_BYTES ends a block.
    An HDF5 buffer is read by that many worker processes (read_slices).
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    out = np.empty(int(lengths.sum()), dtype=buffer.dtype)
    if len(offsets) == 0:
        return out
    dst_start = np.zeros(len(offsets), dtype=np.int64)
    np.cumsum(lengths[:-1], out=dst_start[1:])
    order = np.argsort(offsets, kind="stable")
    so, sl = offsets[order], lengths[order]
    blocks = _read_blocks(so, sl)
    ranges = [(int(so[i]), int((so[i:j] + sl[i:j]).max())) for i, j in blocks]
    for (i, j), (lo, _), block in zip(blocks, ranges, read_slices(buffer, ranges, workers)):
        block = np.asarray(block)
        _gather_records(block, so[i:j] - lo, sl[i:j], dst_start[order[i:j]], out)
    return out


def read_3di_records(ss_buffer, offsets, lengths, workers=1):
    """
    3Di buffer of the records ss_buffer[offsets[i] : offsets[i] + lengths[i]],
    in this order, each normalised as `_normalise_structure_sequence`. The
    records are read in blocks of about READ_BLOCK_BYTES, in the order of
    their offsets.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    if len(offsets) == 0:
        return np.zeros(0, dtype="S1")
    order = np.argsort(offsets, kind="stable")
    so, sl = offsets[order], lengths[order]
    parts, part_starts = [], []
    blocks = _read_blocks(so, sl)
    ranges = [(int(so[i]), int((so[i:j] + sl[i:j]).max())) for i, j in blocks]
    total = 0
    for (i, j), (lo, _), block in zip(blocks, ranges, read_slices(ss_buffer, ranges, workers)):
        block = np.asarray(block).view(np.uint8)
        out, out_start = _normalise_3di_block(block, so[i:j] - lo, sl[i:j], _SANITISE_TABLE)
        parts.append(out)
        part_starts.append(out_start[:-1] + total)
        total += len(out)
    sorted_out = np.concatenate(parts)
    sorted_start = np.concatenate(part_starts)
    sorted_len = np.diff(np.append(sorted_start, total))
    # back to the requested order
    src_start = np.empty_like(sorted_start)
    src_len = np.empty_like(sorted_len)
    src_start[order] = sorted_start
    src_len[order] = sorted_len
    dst_start = np.zeros(len(src_len), dtype=np.int64)
    dst_start[1:] = np.cumsum(src_len)[:-1]
    dst = np.empty(total, dtype=np.uint8)
    _gather_records(sorted_out, src_start, src_len, dst_start, dst)
    return dst.view("S1")


class Database(object):
    """
    Database definition for the OMAmer algorithm.
    """

    class ProteinTableFormat(tables.IsDescription):
        # Note, the ID field could be generalised and replaced with a SequenceBuffer,
        # for now use OMA formatted sequence identifiers. 5CHAR + max 7digit.
        # ID = tables.StringCol(PROT_ID_LEN, pos=1, dflt=b"")
        IDBufferOff = tables.UInt64Col(pos=1)
        IDLen = tables.UInt16Col(pos=2)
        SpeOff = tables.Int32Col(pos=3)
        HOGoff = tables.UInt32Col(pos=4)
        SeqLen = tables.UInt32Col(pos=5)

    class HOGTableFormat(tables.IsDescription):
        IDBufferOff = tables.UInt64Col(pos=1)
        IDLen = tables.UInt16Col(pos=2)
        FamOff = tables.UInt32Col(pos=3)
        TaxOff = tables.UInt32Col(pos=4)
        ParentOff = tables.Int32Col(pos=5)
        ChildrenOff = tables.Int32Col(pos=6)
        ChildrenNum = tables.Int32Col(pos=7)
        ChildrenProtOff = tables.Int32Col(pos=8)
        ChildrenProtNum = tables.Int32Col(pos=9)
        HOGtaxaOff = tables.UInt32Col(pos=10)
        HOGtaxaNum = tables.UInt32Col(pos=11)
        LCAtaxOff = tables.UInt32Col(pos=12)
        NrMemberGenes = tables.UInt32Col(pos=13)
        CompletenessScore = tables.Float64Col(pos=14)  # not used in search, but potentially useful
        MedianSeqLen = tables.UInt32Col(pos=15)

    class FamilyTableFormat(tables.IsDescription):
        ID = tables.UInt32Col(pos=1)
        TaxOff = tables.UInt32Col(pos=2)
        HOGoff = tables.UInt32Col(pos=3)
        HOGnum = tables.UInt32Col(pos=4)
        LevelOff = tables.UInt32Col(pos=5)
        LevelNum = tables.UInt32Col(pos=6)

    class SpeciesTableFormat(tables.IsDescription):
        ID = tables.StringCol(255, pos=1, dflt=b"")
        TaxOff = tables.UInt32Col(pos=2)

    class TaxonomyTableFormat(tables.IsDescription):
        ID = tables.StringCol(255, pos=1, dflt=b"")
        TaxID = tables.Int32Col(pos=2)
        ParentOff = tables.Int32Col(pos=3)
        ChildrenOff = tables.Int32Col(pos=4)
        ChildrenNum = tables.Int32Col(pos=5)
        SpeOff = tables.Int32Col(pos=6)
        Level = tables.Int32Col(pos=7)

    def __init__(self, filename, root_taxon=None, mode="r"):
        assert mode in {
            "r",
            "w",
        }, "Databased must only be opened in read or write mode."
        assert (
            mode != "w" or root_taxon
        ), "A root_taxon must be defined when building the database"
        self.root_taxon = root_taxon
        self.filename = filename
        self.mode = mode

        self._compr = tables.Filters(complevel=6, complib="blosc", fletcher32=True)

        if os.path.isfile(self.filename) and self.mode == "w":
            LOG.warning("Overwriting database file ({})".format(self.filename))

        self.db = tables.open_file(self.filename, self.mode, filters=self._compr)

        if "/Index" in self.db:
            self.ki = Index(self)
        if self.mode == "r":
            try:
                self._check_db_version()
            except Exception:
                self.db.close()
                raise

    def _check_db_version(self):
        # check that the database version is the same minor version as us.
        attrs = self.db.root._v_attrs
        if "omamer_version" not in attrs:
            # databases built with OMAmer <= 0.2.3 do not store their version
            raise RuntimeError(
                "Database {} was built with OMAmer <= 0.2.3 and cannot be used "
                "with OMAmer {}. Please download or build a new database.".format(
                    self.filename, __version__
                )
            )
        db_version = parse_version(attrs["omamer_version"])
        my_version = parse_version(__version__)
        if (db_version.major == my_version.major) and (
            db_version.minor == my_version.minor
        ):
            pass
        elif (db_version.major == my_version.major) and (
            db_version.minor < my_version.minor
        ):
            LOG.warning(
                "Database version mismatch: DB {} / OMAmer {}".format(
                    db_version, my_version
                )
            )
        else:
            raise RuntimeError(
                "Database major version mismatch: DB {} / OMAmer {}".format(
                    db_version, my_version
                )
            )

    def _check_open_writeable(self):
        assert self.mode == "w", "Database must be opened in write mode."

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __getattr__(self, attr):
        # make paths in the database accessible as attributes
        if attr.startswith("_db_"):
            path = "/" + "/".join(attr.split("_")[2:])
            if path in self.db:
                return self.db.get_node(path)
            else:
                raise tables.NoSuchNodeError(
                    "Path not found in database ({})".format(path)
                )

        return self.__getattribute__(attr)

    def has_structure(self):
        return "/Index/SSTableIndex" in self.db

    def get_hog_id(self, i):
        # extract the hog id from the hog id buffer
        x = self._db_HOG[i]
        s = x["IDBufferOff"]
        e = s + x["IDLen"]
        return self._db_HOGIDBuffer[s:e].tobytes().decode("ascii")

    def get_prot_id(self, i):
        if "ID" not in self._db_Protein.colinstances:
            # extract the protein id from the protein id buffer
            x = self._db_Protein[i]
            s = x["IDBufferOff"]
            e = s + x["IDLen"]
            return self._db_ProteinIDBuffer[s:e].tobytes().decode("ascii")
        else:
            # backwards compatability, as 2.3.0 introduced the above ID storage
            return self._db_Protein[i]["ID"].decode("ascii")

    def initiate_tax_tab(self, stree_path):
        """
        except SpeOff column
        """
        self._check_open_writeable()

        def _parse_stree(stree_path, roottax):
            from .species_tree import load_species_tree

            LOG.debug("parsing species tree {}".format(stree_path))
            stree = load_species_tree(stree_path).subtree(roottax)

            tax2parent = {}
            tax2children = {}
            tax2level = {}
            species = set()
            nspecies_below = {}

            for name, parent, children, level, is_species, nspecies in stree.taxa():
                tax = name.encode("ascii")
                # the parent of the root taxon is not used, it gets ParentOff -1
                tax2parent[tax] = (parent if parent is not None else "root").encode("ascii")
                tax2children[tax] = [x.encode("ascii") for x in children]
                tax2level[tax] = level
                if is_species:
                    species.add(tax)
                nspecies_below[tax] = nspecies

            return (tax2parent, tax2children, tax2level, species, nspecies_below)

        # create tax table
        tax_tab = self.db.create_table(
            "/", "Taxonomy", self.TaxonomyTableFormat, filters=self._compr
        )

        # parse species tree
        tax2parent, tax2children, tax2level, species, nspecies_below = _parse_stree(
            stree_path, self.root_taxon
        )

        # sort taxa and create mapper to their offsets
        sorted_taxa = sorted(tax2parent.keys())
        tax2taxoff = dict(zip(sorted_taxa, range(len(tax2parent))))

        # collect rows of taxonomy table and children buffer
        tax_rows = []
        children_buffer = []

        children_buffer_off = 0
        for tax in sorted_taxa:
            # must not be root
            par_off = (
                np.searchsorted(sorted_taxa, tax2parent[tax])
                if tax != self.root_taxon.encode("ascii")
                else -1
            )

            child_offsets = [np.searchsorted(sorted_taxa, x) for x in tax2children[tax]]

            # if no children, -1
            tax_rows.append(
                (
                    tax,
                    -1,
                    par_off,
                    children_buffer_off if child_offsets else -1,
                    len(child_offsets),
                    -1,
                    tax2level[tax],
                )
            )

            children_buffer.extend(child_offsets)
            children_buffer_off += len(child_offsets)

        # fill tax table
        tax_tab.append(tax_rows)
        tax_tab.flush()

        # store children taxa
        self.db.create_carray(
            "/",
            "ChildrenTax",
            obj=np.array(children_buffer, dtype=np.int32),
            filters=self._compr,
        )

        return (tax2taxoff, species, nspecies_below)

    def update_hog_and_fam_tabs(
        self,
        fam2hogs,
        hog2taxoff,
        hog2protoffs,
        hog2oma_hog,
        hog2gene_nr,
        hog2completeness,
    ):
        self._check_open_writeable()

        def _get_parents(hog_off, hogs):
            """
            the parent of each HOG: its closest ancestor in the family
            (find_parent_hog; intermediate HOGs can be missing), by id
            """
            parents = []
            parent2child_hogs = defaultdict(list)
            hog_index = {hog_id: i for i, hog_id in enumerate(hogs)}

            for i, hog_id in enumerate(hogs):
                parent_hog = -1
                split_hog = hog_id.split(b".")
                for j in range(len(split_hog) - 1, 0, -1):
                    p = hog_index.get(b".".join(split_hog[:j]))
                    if p is not None:
                        parent_hog = hog_off + p
                        parent2child_hogs[parent_hog].append(hog_off + i)
                        break
                parents.append(parent_hog)

            return parents, parent2child_hogs

        def _get_child_hogs(hog_off, hog_num, parent2child_hogs, child_hogs_off):
            children_offsets = []
            children_numbers = []
            children = []
            children_off = child_hogs_off

            for tmp_hog_off in range(hog_off, hog_off + hog_num):
                # get child hogs from the current HOG's offset
                tmp_children = parent2child_hogs.get(tmp_hog_off, [])
                children_num = len(tmp_children)

                # if >0 child hogs, keep track of offset, number and child hogs
                if children_num > 0:
                    children_offsets.append(children_off)
                    children.extend(tmp_children)

                # else, store -1 as offset and 0 as count
                else:
                    children_offsets.append(-1)

                # keep track of number of children
                children_numbers.append(children_num)

                # update children offset
                children_off += children_num

            return children_offsets, children_numbers, children, children_off

        def _get_child_prots(hogs, hog2protoffs, child_prots_off):
            children_offsets = []
            children_numbers = []
            children = []
            children_off = child_prots_off

            for hog in hogs:
                # get child prots from the current HOG id
                tmp_children = hog2protoffs.get(hog, [])
                children_num = len(tmp_children)

                # if >0 child prots, keep track of offset, number and child hogs
                if children_num > 0:
                    children_offsets.append(children_off)
                    children.extend(tmp_children)

                # else, store -1 as offset and 0 as count
                else:
                    children_offsets.append(-1)

                # keep track of number of children
                children_numbers.append(children_num)

                # update children offset
                children_off += children_num

            return children_offsets, children_numbers, children, children_off

        hog_tab = self.db.create_table(
            "/", "HOG", self.HOGTableFormat, filters=self._compr, expectedrows=1e7
        )
        fam_tab = self.db.create_table(
            "/", "Family", self.FamilyTableFormat, filters=self._compr, expectedrows=1e6
        )
        hog_tab.autoindex = fam_tab.autoindex = False

        # initiate HOG and protein children arrays
        hog_off = 0
        fam_off = 0
        child_hogs = []
        child_prots = []
        child_hogs_off = 0
        child_prots_off = 0
        hog2hogoff = {}

        # initiate level array
        level_offsets = [0]
        level_offsets_off = 0

        # initialise hog id buffer
        hog_id_buff = self.db.create_earray(
            "/", "HOGIDBuffer", tables.StringAtom(1), (0,), filters=self._compr
        )

        # the rows are appended in batches, as for the protein table: one
        # append per HOG takes minutes for LUCA
        fam_rows = []
        hog_rows = []
        hog_ids = []
        hog_id_off = 0

        def append_rows():
            if fam_rows:
                fam_tab.append(fam_rows)
                fam_rows.clear()
            if hog_rows:
                hog_tab.append(hog_rows)
                hog_id_buff.append(
                    np.frombuffer(b"".join(hog_ids), dtype=tables.StringAtom(1))
                )
                hog_rows.clear()
                hog_ids.clear()

        for fam_id, hogs in sorted(fam2hogs.items(), key=lambda x: int(x[0])):
            ### hogs
            # sort by level
            leveled = sorted((len(x.split(b".")), x) for x in hogs)
            hogs = [x for _, x in leveled]
            hog_num = len(hogs)

            # parents
            (parents, parent2child_hogs) = _get_parents(hog_off, hogs)

            # levels: the end offset of each level
            hog_level_offsets_num = 0
            for i in range(1, hog_num + 1):
                if i == hog_num or leveled[i][0] != leveled[i - 1][0]:
                    level_offsets.append(hog_off + i)
                    hog_level_offsets_num += 1

            # children hogs
            (
                child_hogs_offsets,
                child_hogs_numbers,
                tmp_child_hogs,
                child_hogs_off,
            ) = _get_child_hogs(hog_off, hog_num, parent2child_hogs, child_hogs_off)

            child_hogs.extend(tmp_child_hogs)

            # children prots
            (
                child_prots_offsets,
                child_prots_numbers,
                tmp_child_prots,
                child_prots_off,
            ) = _get_child_prots(hogs, hog2protoffs, child_prots_off)

            child_prots.extend(tmp_child_prots)

            # store family information
            fam_rows.append(
                (
                    fam_id,
                    hog2taxoff[hogs[0]],
                    hog_off,
                    hog_num,
                    level_offsets_off,
                    hog_level_offsets_num,
                )
            )

            # store sub-family information
            for i in range(len(hogs)):
                oma_hog_id = hog2oma_hog[hogs[i]]
                oma_hog_size = hog2gene_nr[hogs[i]]
                oma_hog_completeness = hog2completeness[hogs[i]]
                hog_taxoff = hog2taxoff[hogs[i]]

                # write record
                r = (
                    hog_id_off,
                    len(oma_hog_id),
                    fam_off,
                    hog_taxoff,
                    parents[i],
                    child_hogs_offsets[i],
                    child_hogs_numbers[i],
                    child_prots_offsets[i],
                    child_prots_numbers[i],
                    0,
                    0,
                    0,
                    oma_hog_size,
                    oma_hog_completeness,
                    0,
                )
                hog_rows.append(r)
                hog_ids.append(oma_hog_id)
                hog_id_off += len(oma_hog_id)

                # store hog2hogoff
                hog2hogoff[hogs[i]] = hog_off + i

            fam_off += 1
            level_offsets_off += hog_level_offsets_num
            hog_off += hog_num
            if len(hog_rows) >= APPEND_BATCH_ROWS:
                append_rows()

        append_rows()

        # flush the family and HOG tables and then reset autoindex
        fam_tab.flush()
        hog_tab.flush()
        hog_id_buff.flush()
        hog_tab.autoindex = fam_tab.autoindex = True

        # create child hog and protein tables
        if len(child_hogs) == 0:
            # TODO: check what else would break. this could be used if someone wanted to build a
            # database for flat OGs.
            LOG.warning("No nesting structure in HOGs defined in OrthoXML.")
            child_hogs = [0]  # adding sentinel in case no nested HOGs are defined.
        self.db.create_carray(
            "/",
            "ChildrenHOG",
            obj=np.array(child_hogs, dtype=np.uint32),
            filters=self._compr,
        )
        self.db.create_carray(
            "/",
            "ChildrenProt",
            obj=np.array(child_prots, dtype=np.uint32),
            filters=self._compr,
        )

        # store offsets of levels of hogs inside families. copy the last one to go reverse
        level_offsets.append(level_offsets[-1])
        self.db.create_carray(
            "/",
            "LevelOffsets",
            obj=np.array(level_offsets, dtype=np.uint32),
            filters=self._compr,
        )
        return hog2hogoff

    def add_speoff_col(self):
        """
        to the taxonomy table
        """
        # load species and taxa
        species = self._db_Species.col("ID")
        taxa = self._db_Taxonomy.col("ID")

        # potential idx of each taxon in species
        species_idx = np.searchsorted(species, taxa)

        # add extra elem because np.searchsorted gave idx 1 too high
        species = np.append(species, b"")

        # mask for taxa being species
        species_mask = species[species_idx] == taxa

        # species offsets
        spe_offsets = np.arange(0, species.size - 1)

        # create SpeOff column
        speoff_col = np.full(taxa.size, -1)
        speoff_col[species_mask] = spe_offsets

        # update tax table
        self._db_Taxonomy.modify_column(colname="SpeOff", column=speoff_col)

    def add_taxoff_col(self):
        """
        to the species table
        """
        # load species and taxa
        species = self._db_Species.col("ID")
        taxa = self._db_Taxonomy.col("ID")

        tax_offsets = np.searchsorted(taxa, species)

        self._db_Species.modify_column(colname="TaxOff", column=tax_offsets)

    def update_prot_tab(self, hog2protoffs, hog2hogoff):
        """
        add HOGoff column in the protein table
        """
        self._check_open_writeable()

        # newer way of doing this
        hogoff_col = np.zeros(len(self._db_Protein), dtype=np.uint32)
        for hog, protoffs in hog2protoffs.items():
            hogoff_col[np.array(list(protoffs), dtype=np.uint64)] = hog2hogoff[hog]

        # replace the empty columns
        self._db_Protein.modify_column(colname="HOGoff", column=hogoff_col)

    def store_hog2taxa(self):
        """
        Store taxonomic levels of HOGs.
        """
        (hog_taxa_idx, hog_taxa_buff) = get_hog2taxa(
            self._db_HOG[:],
            self._db_Species[:],
            self._db_Protein.col("SpeOff"),
            self._db_ChildrenProt[:],
            self._db_Taxonomy[:],
            self._db_ChildrenHOG[:],
            workers=numba.get_num_threads(),
        )

        # this is already a uint32
        self.db.create_carray("/", "HOGtaxa", obj=hog_taxa_buff, filters=self._compr)

        self._db_HOG.modify_column(colname="HOGtaxaOff", column=hog_taxa_idx[:-1])
        self._db_HOG.modify_column(
            colname="HOGtaxaNum", column=hog_taxa_idx[1:] - hog_taxa_idx[:-1]
        )

    ### generic functions ###
    @staticmethod
    def parse_hogs(hog_id):
        if isinstance(hog_id, str):
            split_hog_id = hog_id.split(".")
            return [".".join(split_hog_id[: i + 1]) for i in range(len(split_hog_id))]
        elif isinstance(hog_id, bytes):
            split_hog_id = hog_id.split(b".")
            return [b".".join(split_hog_id[: i + 1]) for i in range(len(split_hog_id))]

    @staticmethod
    def find_parent_hog(hog_id, hogs):
        """
        Offset in the sorted array hogs of the closest ancestor of hog_id, or -1.

        Intermediate HOGs can be missing, e.g. for a duplication nested directly
        in another duplication HOG:1.1a.1a exists but HOG:1.1a does not.
        """
        sep = "." if isinstance(hog_id, str) else b"."
        split_hog = hog_id.split(sep)
        for i in range(len(split_hog) - 1, 0, -1):
            parent_id = sep.join(split_hog[:i])
            parent_hog = np.searchsorted(hogs, parent_id)
            if parent_hog < len(hogs) and hogs[parent_hog] == parent_id:
                return parent_hog
        return -1

    def add_median_seqlen_col(self):
        """
        Compute the median sequence length for each HOG
        """
        hog_tab = self._db_HOG[:]
        median_seq_lengths = _median_seq_lengths(
            hog_tab["ParentOff"],
            hog_tab["ChildrenProtOff"],
            hog_tab["ChildrenProtNum"],
            self._db_ChildrenProt[:],
            self._db_Protein.col("SeqLen"),
        )
        self._db_HOG.modify_column(colname="MedianSeqLen", column=median_seq_lengths)

    def add_metadata(self):
        """
        Store metadata within the database to track the versioning / build time.
        """
        from datetime import datetime

        from . import __version__

        self.db.set_node_attr("/", "omamer_version", __version__)
        self.db.set_node_attr("/", "root_level", self.root_taxon)
        self.db.set_node_attr("/", "create_timestamp", datetime.now().isoformat())

    def get_metadata(self):
        """
        Load metadata from the database.
        """
        attrs = self.db.root._v_attrs
        meta = {
            k.replace("_", " "): attrs[k] for k in attrs._f_list() if k != "oma_version"
        }
        if "source" in meta:
            src_version = "_".join(meta["source"].lower().split(" ")) + "_version"
            meta["source"] += " / {}".format(attrs[src_version])
        if "omamer version" not in meta:
            meta["omamer version"] = "<= 0.2.3"
        meta["k-mer length"] = self.ki.k
        meta["alphabet size"] = self.ki.alphabet.n
        meta["nr species"] = len(self._db_Species)
        meta["nr indexed species"] = (len(self._db_Species) - np.sum(self.ki.sp_filter))
        meta["hidden taxa"] = self.ki.hidden_taxa
        from .query_mask import QueryMasker

        masker = QueryMasker.from_index_attrs(self.db.root.Index._v_attrs)
        meta["sequence masking"] = (
            masker.method if masker is not None else "none (not recorded)"
        )
        return meta

    def add_md5_hash(self):
        # generate unique hash for the database
        self._check_open_writeable()

        # temporarily close the database
        self.db.close()

        md5 = compute_file_md5(self.filename)

        # reopen the database and save the hash
        self.db = tables.open_file(self.filename, "a", filters=self._compr)
        self.db.set_node_attr("/", "database_hash", md5)


class DatabaseFromOMA(Database):
    def select_and_strip_OMA_HOGs(self, hog_tab, workers=1):
        """
        Select the OMA HOGs of the taxonomic scope and number their families:
        a root-HOG passing the quality thresholds is a family, its sub-HOGs
        are stored with ids below the family number. hog_tab: the HogLevel
        table (OMA browser, read in ranges by that many worker processes) or
        array (OrthoXML).
        """
        tax2level = dict(zip(self._db_Taxonomy[:]["ID"], self._db_Taxonomy[:]["Level"]))

        # root-HOG ids to leave out (mkdb --exclude_families), and the
        # root-HOGs left out
        excluded_families = getattr(self, "excluded_families", set())
        excluded_roothogs = []
        sel = (
            tax2level,
            self.root_taxon.encode("ascii"),
            self.include_younger_fams,
            self.min_fam_size,
            self.min_fam_completeness,
            self.logic,
            excluded_families,
        )

        # The OMA families are the runs of consecutive rows with the same Fam,
        # selected in ranges of rows (one row-by-row pass over all OMA
        # families took ~5 min whatever the root taxon).
        nrows = len(hog_tab)
        parallel = workers > 1 and isinstance(hog_tab, tables.Table)
        chunk_rows = HOG_TASK_ROWS if parallel else HOG_READ_CHUNK_ROWS
        ranges = [(lo, min(lo + chunk_rows, nrows)) for lo in range(0, nrows, chunk_rows)]
        if parallel:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            path, node_path = hog_tab._v_file.filename, hog_tab._v_pathname
            # spawn: the parent runs numba and OpenMP threads, which do not
            # survive a fork
            pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            )
            results = pool.map(
                _select_oma_hogs_worker,
                repeat(path), repeat(node_path), *zip(*ranges), repeat(sel),
            )
        else:
            pool = None
            results = (_select_oma_hog_rows(hog_tab, lo, hi, sel) for lo, hi in ranges)

        # containers, filled in family order
        fam2hogs = defaultdict(set)
        hog2oma_hog = dict()
        hog2tax = dict()
        hog2gene_nr = dict()
        hog2completeness = dict()
        fam = 0
        try:
            for fams, excluded in tqdm(
                results,
                total=len(ranges),
                disable=is_progress_disabled(),
                mininterval=10,
                desc="Parsing HOGs",
            ):
                excluded_roothogs.extend(excluded)
                for hogs in fams:
                    fam += 1
                    fam_id = str(fam).encode("ascii")
                    fam_hogs = fam2hogs[fam]
                    for suffix, oma_hog, tax, size, comp in hogs:
                        hog = fam_id + suffix
                        fam_hogs.add(hog)
                        hog2oma_hog[hog] = oma_hog
                        hog2tax[hog] = tax
                        hog2gene_nr[hog] = size
                        hog2completeness[hog] = comp
        finally:
            if pool is not None:
                pool.shutdown()

        if excluded_families:
            matched = {h.split(b".")[0] for h in excluded_roothogs}
            LOG.info(
                "Excluded {} families from {} root-HOGs".format(
                    len(excluded_roothogs), len(matched)
                )
            )
            unmatched = excluded_families - matched
            if unmatched:
                LOG.warning(
                    "{} ids of --exclude_families match no root-HOG, e.g. {}".format(
                        len(unmatched), min(unmatched).decode("ascii")
                    )
                )

        return fam2hogs, hog2oma_hog, hog2tax, hog2gene_nr, hog2completeness

    @staticmethod
    def _normalise_structure_sequence(seq):
        """
        A 3Di sequence (str, bytes or array of ASCII codes, possibly ending
        with the space delimiter) as a record of the 3Di buffer, sanitised as
        the protein sequences.
        """
        if isinstance(seq, np.ndarray):
            seq = seq.astype(np.uint8).tobytes() if seq.dtype.kind in "ui" else seq.tobytes()
        if isinstance(seq, bytes):
            seq = seq.decode("ascii", "ignore")
        seq = seq.rstrip("\x00")
        if seq.endswith(" "):
            seq = seq[:-1]
        seq = _sanitise_3di(seq) + " "
        return np.frombuffer(seq.encode("ascii"), dtype="S1")


class DatabaseFromOrthoXML(DatabaseFromOMA):
    """
    Used to parse the data from OrthoXML and FASTA sequences
    """

    def __init__(
        self,
        filename,
        root_taxon,
        min_fam_size=6,
        min_fam_completeness=0.5,
        logic="OR",
        include_younger_fams=True,
        mode="r",
    ):
        super().__init__(filename, root_taxon, mode=mode)

        self.min_fam_size = min_fam_size
        self.min_fam_completeness = min_fam_completeness
        self.logic = logic
        self.include_younger_fams = include_younger_fams

    def setup_hogparser(self, oxml_path):
        from .orthoxml_parser import OrthoxmlParser

        LOG.debug("loading species table from orthoxml")
        self.oxml_path = oxml_path
        self.hog_parser = OrthoxmlParser(oxml_path)

    def parse_oxml(self, nspecies_below, stree_path):
        from .orthoxml_parser import TaxonomyLevels, is_orthologGroup_node
        from .species_tree import load_species_tree

        # the whole tree, HOGs above the root taxon are only filtered later
        taxonomy = TaxonomyLevels(load_species_tree(stree_path).parents())

        def gene_species(gene_id):
            return self.hog_parser.species.get_species(gene_id).name

        def generate_hog_tab(hog):
            # this is more memory intensive (we cache the results)
            # -- generate m for the hog
            def ortholog_info(node):
                loft_id = node.attrib["og"].split(".")[1:]
                # NOTE: this is not efficient, to be replaced
                genes = list(hog.geneRefs(node))
                nmembers = len(genes)
                nspecies_represented = len(
                    set(
                        map(
                            lambda g: self.hog_parser.species.get_species(
                                int(g.attrib["id"])
                            ).name,
                            genes,
                        )
                    )
                )
                hog_level = hog.get_properties(node)["TaxRange"].encode("ascii")
                if hog_level not in nspecies_below:
                    # filtered
                    return None
                completeness = nspecies_represented / nspecies_below[hog_level]

                return (
                    hog.fam,  # Fam
                    ".".join(["HOG:{:07d}".format(hog.fam)] + loft_id).encode(
                        "ascii"
                    ),  # ID
                    hog_level,  # Level
                    completeness,  # CompletenessScore
                    nmembers,  # NrMemberGenes
                    (node == hog.struct),  # IsRoot
                )

            if is_orthologGroup_node(hog.struct):
                yield ortholog_info(hog.struct)

            for n in filter(is_orthologGroup_node, hog.struct.findall(".//*")):
                yield ortholog_info(n)

        def generate_prot_tab(hog):
            for g in hog.geneRefs():
                loft_id = g.attrib["og"].split(".")[1:]
                sp = self.hog_parser.species.get_species(int(g.attrib["id"]))
                sp_name = sp.name.encode("ascii")
                if sp_name in nspecies_below:
                    # not filtered out
                    yield (
                        self.hog_parser.species.get_xref(
                            int(g.attrib["id"]), xref_type="protId", sp=sp
                        ),
                        sp_name,
                        ".".join(["HOG:{:07d}".format(hog.fam)] + loft_id).encode("ascii"),
                    )

        def generate_hogs_for_prot(hog, gene_data):
            for g in gene_data:
                yield (hog.fam,  # Fam
                        g[2],  # ID
                        g[1],  # Level
                        1,  # CompletenessScore
                        1,  # NrMemberGenes
                        False  # IsRoot
                        )

        # load hog parser (using hogprop hogparser)
        hogs = []
        entries = []
        LOG.debug("loading hog structure and membership from orthoxml")
        for hog in tqdm(self.hog_parser.iter_hogs(auto_clean=True), desc="Parsing HOGs"):
            # same HOG levels as in the OMA browser
            hog.insert_missing_levels(taxonomy, gene_species)
            hog_data = list(filter(lambda x: x is not None, generate_hog_tab(hog)))
            gene_data = list(generate_prot_tab(hog))
            hog_data += list(generate_hogs_for_prot(hog, gene_data))

            hogs += hog_data
            entries += gene_data

        import pandas as pd

        hog_tab = pd.DataFrame(
            hogs,
            columns=[
                "Fam",
                "ID",
                "Level",
                "CompletenessScore",
                "NrMemberGenes",
                "IsRoot",
            ],
        )
        ent_tab = pd.DataFrame(entries, columns=["protId", "species", "hogid"])

        # perform post filtering on the protein table.
        # set index as the protein id so that we can look up the hog id.
        ent_tab = ent_tab[ent_tab["hogid"].isin(set(hog_tab["ID"]))].set_index("protId")
        return hog_tab.to_records(), ent_tab

    ### main function ###
    def build_database(self, oxml_path, fasta_paths, stree_path, structure_paths=None):
        self._check_open_writeable()

        # build taxonomy table except the SpeOff column
        LOG.debug("initiate taxonomy table")
        tax2taxoff, species, nspecies_below = self.initiate_tax_tab(stree_path)

        self.setup_hogparser(oxml_path)
        self.add_taxid_col()

        LOG.debug("build hog_table from orthoxml")
        (hog_tab, ent_tab) = self.parse_oxml(nspecies_below, stree_path)

        LOG.debug("select and strip OMA HOGs")
        (
            fam2hogs,
            hog2oma_hog,
            hog2tax,
            hog2gene_nr,
            hog2completeness,
        ) = self.select_and_strip_OMA_HOGs(hog_tab)

        LOG.debug("fill sequence buffer, species table and initiate protein table")
        (
            fam2hogs,
            hog2protoffs,
            hog2tax,
            hog2oma_hog,
            seq_buff,
            prot_ids,
        ) = self.select_and_filter_OMA_proteins(
            ent_tab,
            fasta_paths,
            fam2hogs,
            hog2oma_hog,
            hog2tax,
            species,
            self.min_fam_size,
        )

        LOG.debug("add SpeOff and TaxOff columns in taxonomy and species tables")
        self.add_speoff_col()
        self.add_taxoff_col()

        # mapper HOG to taxon offset
        hog2taxoff = {h: tax2taxoff.get(t, -1) for h, t in hog2tax.items()}

        LOG.debug("fill family and HOG tables")
        hog2hogoff = self.update_hog_and_fam_tabs(
            fam2hogs,
            hog2taxoff,
            hog2protoffs,
            hog2oma_hog,
            hog2gene_nr,
            hog2completeness,
        )

        # add family and hog offsets
        LOG.debug("complete protein table")
        self.update_prot_tab(hog2protoffs, hog2hogoff)

        LOG.debug("store HOG taxa")
        self.store_hog2taxa()

        # compute the median sequence length of each HOG
        self.add_median_seqlen_col()

        ss_buff = None
        if structure_paths:
            LOG.debug("load 3Di sequences")
            ss_buff = self._load_selected_3di_fasta(structure_paths, prot_ids)

        return seq_buff, ss_buff

    def add_metadata(self):
        super().add_metadata()
        self.db.set_node_attr("/", "source", "OMA standalone")
        self.db.set_node_attr("/", "oma_standalone_version", self.oxml_path)
        self.db.set_node_attr("/", "min_fam_size", self.min_fam_size)
        self.db.set_node_attr("/", "min_fam_completeness", self.min_fam_completeness)
        self.db.set_node_attr("/", "filter_logic", self.logic)
        self.db.set_node_attr("/", "include_younger_fams", self.include_younger_fams)

    def select_and_filter_OMA_proteins(
        self,
        ent_tab,
        fasta_paths,
        fam2hogs,
        hog2oma_hog,
        hog2tax,
        species,
        min_fam_size,
    ):
        # temporary mappers and booking for latter
        sp2sp_off = dict(
            zip(sorted(species), range(len(species)))
        )  # this is to sort the species table
        oma_hog2hog = dict(zip(hog2oma_hog.values(), hog2oma_hog.keys()))
        hog2protoffs = defaultdict(set)

        ent_tab = ent_tab[ent_tab["hogid"].map(lambda x: x in oma_hog2hog)]

        # Make ent_tab into a dict {protID -> (hogid, species)} as it's
        # more efficient for querying individual protID than pd.DataFrame.loc

        duplicates = ent_tab[ent_tab.index.duplicated(keep=False)]

        # if found duplicated keys (i.e. protId), raise error
        if len(duplicates) > 0:
            nonunique_keys = duplicates.index.unique()
            error_message = "Found duplicated protein IDs:\n" + "\n\t".join(s for s in nonunique_keys)
            LOG.error(error_message)
            raise RuntimeError(error_message)

        ent_tab = ent_tab[~ent_tab.index.duplicated(keep="first")].to_dict("index")

        prot_off = 0  # pointer to protein in protein table

        # store rows for species and protein tables and sequence buffer
        seq_buffs = []

        LOG.debug(" - loading proteins from FASTA sequences for selected HOGs")
        prot_tab = self.db.create_table(
            "/",
            "Protein",
            self.ProteinTableFormat,
            filters=self._compr,
            expectedrows=25e6,
        )

        prot_id_buff = self.db.create_earray(
            "/", "ProteinIDBuffer", tables.StringAtom(1), (0,), filters=self._compr
        )

        sanitiser = Alphabet(n=21).sanitise_seq
        # ids of the stored proteins, in the order of the protein table
        prot_ids = []

        # go over all fasta records
        for fasta_fn in fasta_paths:
            with auto_open(fasta_fn, "rt") as fp:
                for rec in tqdm(
                    SeqIO.parse(fp, "fasta"),
                    desc="Parsing sequences ({})".format(os.path.basename(fasta_fn)),
                ):
                    if rec.description in ent_tab:
                        # this seems to be most common, full header is used in standalone orthoXML
                        prot_id = rec.description
                    elif rec.id in ent_tab:
                        # otherwise we might only see the first part of the id.
                        prot_id = rec.id
                    else:
                        # otherwise we can't do anything...
                        continue
                    # get hog id, skip if we have filtered it out
                    r = ent_tab[prot_id]
                    hog_id = r["hogid"]
                    sp = r["species"]

                    # (hog_id, sp) = entry_mapping[prot_id]
                    if hog_id not in oma_hog2hog:
                        continue

                    # check if the species of the sequence should be loaded
                    if sp in species:
                        # store
                        sp_off = sp2sp_off[sp]

                        seq = sanitiser(str(rec.seq)) + " "  # add the padding
                        seq = np.frombuffer(seq.encode("ascii"), dtype="S1")
                        seq_len = len(seq) - 1
                        seq_buffs.append(seq)

                        # store protein information
                        prot_ids.append(prot_id)
                        prot_id = prot_id.encode("ascii")
                        prot_tab.append(
                            [(len(prot_id_buff), len(prot_id), sp_off, 0, seq_len)]
                        )

                        # store protein id
                        prot_id_buff.append(
                            np.frombuffer(prot_id, dtype=tables.StringAtom(1))
                        )

                        # track hog and family
                        hog = oma_hog2hog[hog_id]
                        hog2protoffs[hog].add(prot_off)

                        # update offset of protein row in table
                        prot_off += 1


        # store species info
        sp_rows = [()] * len(species)  # keep sorted
        for sp in sp2sp_off:
            sp_rows[sp2sp_off[sp]] = (sp, 0)

        # fill species and protein tables
        sp_tab = self.db.create_table(
            "/", "Species", self.SpeciesTableFormat, filters=self._compr
        )
        sp_tab.append(sp_rows)
        sp_tab.flush()

        prot_tab.flush()
        if prot_off != len(ent_tab):
            raise ValueError("Did not find all protein sequences ({} / {})".format(prot_off, len(ent_tab)))

        seq_buff = np.concatenate(seq_buffs)
        return fam2hogs, hog2protoffs, hog2tax, hog2oma_hog, seq_buff, prot_ids

    @classmethod
    def _load_selected_3di_fasta(cls, fasta_paths, prot_ids):
        """
        3Di buffer of the selected proteins, in the order of the protein table
        (record i of the 3Di and sequence buffers is protein i). The FASTA
        records are matched to the proteins as the sequences are. Every
        protein needs one 3Di sequence.
        """
        selected = set(prot_ids)
        structures = {}
        for fasta_fn in fasta_paths:
            with auto_open(fasta_fn, "rt") as fp:
                for rec in tqdm(
                    SeqIO.parse(fp, "fasta"),
                    disable=is_progress_disabled(),
                    desc="Parsing structures ({})".format(os.path.basename(fasta_fn)),
                ):
                    if rec.description in selected:
                        prot_id = rec.description
                    elif rec.id in selected:
                        prot_id = rec.id
                    else:
                        continue
                    if prot_id in structures:
                        raise ValueError(
                            "Found multiple 3Di sequences for protein {}".format(prot_id)
                        )
                    structures[prot_id] = str(rec.seq)

        missing = [x for x in prot_ids if not structures.get(x)]
        if missing:
            raise ValueError(
                "Did not find 3Di sequences for {} of {} selected proteins, e.g. {}".format(
                    len(missing), len(prot_ids), ", ".join(missing[:5])
                )
            )

        return np.concatenate(
            [cls._normalise_structure_sequence(structures[x]) for x in prot_ids]
        )

    def add_taxid_col(self):
        """
        Add the NCBI taxon id from orthoxml
        """
        taxid_column = []
        i = -100
        for tax_name in self._db_Taxonomy.col("ID"):
            sp = self.hog_parser.species[tax_name.decode("ascii")]
            # NCBITaxId="0" means unknown, e.g. in FastOMA output
            if sp is not None and sp.NCBITaxID > 0:
                taxid_column.append(sp.NCBITaxID)
            else:
                taxid_column.append(i)
                i -= 1

        self._db_Taxonomy.modify_column(colname="TaxID", column=taxid_column)


class DatabaseFromOMABrowser(DatabaseFromOMA):
    """
    Used to parse the OMA browser database file
    """

    def __init__(
        self,
        filename,
        root_taxon,
        min_fam_size=6,
        min_fam_completeness=0.5,
        logic="OR",
        include_younger_fams=True,
        mode="r",
    ):
        super().__init__(filename, root_taxon, mode=mode)

        self.min_fam_size = min_fam_size
        self.min_fam_completeness = min_fam_completeness
        self.logic = logic
        self.include_younger_fams = include_younger_fams
        self.oma_version = ""

    ### main function ###
    def build_database(self, oma_h5_path, stree_path, structure_h5_path=None):
        self._check_open_writeable()

        # load OMA h5 file
        h5file = tables.open_file(oma_h5_path, mode="r")
        try:
            self.oma_version = h5file.get_node_attr("/", "oma_version")
        except AttributeError:
            raise Exception(
                "Provided file '{}' does not seem to be an OMA HDF5 database".format(
                    oma_h5_path
                )
            )

        # build taxonomy table except the SpeOff column
        LOG.debug("initiate taxonomy table")
        tax2taxoff, species, nspecies_below = self.initiate_tax_tab(stree_path)
        self.add_taxid_col(h5file)

        LOG.debug("select and strip OMA HOGs")
        (
            fam2hogs,
            hog2oma_hog,
            hog2tax,
            hog2gene_nr,
            hog2completeness,
        ) = self.select_and_strip_OMA_HOGs(
            hog_tab=h5file.root.HogLevel, workers=numba.get_num_threads()
        )

        LOG.debug("fill sequence buffer, species table and initiate protein table")
        (
            fam2hogs,
            hog2protoffs,
            hog2tax,
            hog2oma_hog,
            seq_buff,
            entry_nrs,
        ) = self.select_and_filter_OMA_proteins(
            h5file, fam2hogs, hog2oma_hog, hog2tax, species, self.min_fam_size
        )

        LOG.debug("add SpeOff and TaxOff columns in taxonomy and species tables")
        self.add_speoff_col()
        self.add_taxoff_col()

        # mapper HOG to taxon offset
        hog2taxoff = {h: tax2taxoff.get(t, -1) for h, t in hog2tax.items()}

        LOG.debug("fill family and HOG tables")
        hog2hogoff = self.update_hog_and_fam_tabs(
            fam2hogs,
            hog2taxoff,
            hog2protoffs,
            hog2oma_hog,
            hog2gene_nr,
            hog2completeness,
        )

        # add family and hog offsets
        LOG.debug("complete protein table")
        self.update_prot_tab(hog2protoffs, hog2hogoff)

        LOG.debug("store HOG taxa")
        self.store_hog2taxa()

        # compute the median sequence length of each HOG
        self.add_median_seqlen_col()

        # close and open in read mode
        h5file.close()

        ss_buff = None
        if structure_h5_path:
            LOG.debug("load 3Di sequences")
            with tables.open_file(structure_h5_path, mode="r") as structure_h5file:
                ss_buff = self.load_3di_sequences(structure_h5file, entry_nrs)

        return seq_buff, ss_buff

    def add_metadata(self):
        super().add_metadata()
        self.db.set_node_attr("/", "source", "OMA")
        self.db.set_node_attr("/", "oma_version", self.oma_version)
        self.db.set_node_attr("/", "min_fam_size", self.min_fam_size)
        self.db.set_node_attr("/", "min_fam_completeness", self.min_fam_completeness)
        self.db.set_node_attr("/", "filter_logic", self.logic)
        self.db.set_node_attr("/", "include_younger_fams", self.include_younger_fams)

    def select_and_filter_OMA_proteins(
        self, h5file, fam2hogs, hog2oma_hog, hog2tax, species, min_fam_size
    ):
        genome_tab = h5file.root.Genome[:]
        ent_tab = h5file.root.Protein.Entries

        oma_seq_buffer = h5file.root.Protein.SequenceBuffer

        # temporary mappers and booking for latter
        sp2sp_off = dict(
            zip(sorted(species), range(len(species)))
        )  # this is to sort the species table
        oma_hog2hog = dict(zip(hog2oma_hog.values(), hog2oma_hog.keys()))
        hog2protoffs = defaultdict(set)

        LOG.debug(" - select proteins from selected HOGs")

        prot_off = 0  # pointer to protein in protein table

        # store rows for species and protein tables and sequence buffer
        sp_rows = [()] * len(species)  # keep sorted
        # where the sequences of the proteins are in the OMA sequence buffer
        seq_offsets = []
        seq_lengths = []
        # OMA entry numbers of the proteins, to find their 3Di sequences
        entry_nrs = []

        prot_tab = self.db.create_table(
            "/",
            "Protein",
            self.ProteinTableFormat,
            filters=self._compr,
            expectedrows=25e6,
        )

        prot_id_buff = self.db.create_earray(
            "/", "ProteinIDBuffer", tables.StringAtom(1), (0,), filters=self._compr
        )

        # the selected OMA HOG ids, sorted, to select the entries of a species
        # with a binary search instead of one Python iteration per entry
        # (26.5 M for LUCA); np.isin would sort them again for every species
        sel_oma_hogs = np.sort(np.array(list(oma_hog2hog)))
        # the OmaHOG column is read cut to the longest selected id (to move
        # less data from the reader processes): a longer id becomes empty, which
        # is never selected
        assert b"" not in oma_hog2hog
        hog_id_width = sel_oma_hogs.dtype.itemsize
        prot_dtype = prot_tab.dtype
        id_off = 0

        # the genomes in scope, in the order of the genome table
        genomes = []
        for r in genome_tab:
            sp = r["SciName"]
            sp_code = r["UniProtSpeciesCode"]

            # If no scientific name is set in the OMA DB, use the species code.
            sp = sp_code if sp not in species else sp

            # filter if species outside root-taxon
            if sp in species:
                entry_off = int(r["EntryOff"])
                genomes.append((sp, sp_code, entry_off, entry_off + int(r["TotEntries"])))

        # their entries, read in parallel processes
        workers = numba.get_num_threads()
        entries = read_slices(
            ent_tab,
            [(lo, hi) for _, _, lo, hi in genomes],
            workers,
            fields=["OmaHOG", "EntryNr", "SeqBufferOffset", "SeqBufferLength"],
            trim={"OmaHOG": hog_id_width},
            # only the proteins that are members of selected OMA HOGs
            select=("OmaHOG", sel_oma_hogs),
        )
        for (sp, sp_code, entry_off, _), sp_ent_tab in tqdm(
            zip(genomes, entries),
            total=len(genomes),
            disable=is_progress_disabled(),
            mininterval=1,
            desc="Parsing genomes",
        ):
            sp_off = sp2sp_off[sp]
            # the proteins that are members of selected OMA HOGs
            oma_hogs = sp_ent_tab["OmaHOG"]
            n_keep = len(oma_hogs)
            if n_keep > 0:
                nrs = sp_ent_tab["EntryNr"]
                seq_offs = sp_ent_tab["SeqBufferOffset"].astype(np.int64)
                seq_lens = sp_ent_tab["SeqBufferLength"].astype(np.int64)

                # sequences with their terminator, read after the loop
                seq_offsets.append(seq_offs)
                seq_lengths.append(seq_lens)

                # protein rows and ids
                oma_ids = [
                    b"%s%05d" % (sp_code, nr - entry_off) for nr in nrs.tolist()
                ]
                id_lens = np.array([len(x) for x in oma_ids], dtype=np.int64)
                rows = np.zeros(n_keep, dtype=prot_dtype)
                rows["IDBufferOff"][0] = id_off
                np.cumsum(id_lens[:-1], out=rows["IDBufferOff"][1:])
                rows["IDBufferOff"][1:] += id_off
                rows["IDLen"] = id_lens
                rows["SpeOff"] = sp_off
                rows["SeqLen"] = seq_lens - 1
                prot_tab.append(rows)
                prot_id_buff.append(
                    np.frombuffer(b"".join(oma_ids), dtype=tables.StringAtom(1))
                )
                id_off += int(id_lens.sum())
                entry_nrs.extend(nrs.tolist())

                # track hog and family
                for oma_hog in oma_hogs.tolist():
                    hog2protoffs[oma_hog2hog[oma_hog]].add(prot_off)
                    prot_off += 1

            # store species info
            sp_rows[sp2sp_off[sp]] = (sp, 0)

        # fill species and protein tables
        sp_tab = self.db.create_table(
            "/", "Species", self.SpeciesTableFormat, filters=self._compr
        )
        sp_tab.append(sp_rows)
        sp_tab.flush()

        prot_tab.flush()

        # the sequences, read in blocks of the OMA sequence buffer instead of
        # the whole buffer (12 GB) or one read per protein
        LOG.debug(" - read the sequences of the selected proteins")
        seq_buff = read_records(
            oma_seq_buffer,
            np.concatenate(seq_offsets),
            np.concatenate(seq_lengths),
            workers,
        )

        # cleanup, ensure gc
        del genome_tab, ent_tab, oma_seq_buffer

        return (fam2hogs, hog2protoffs, hog2tax, hog2oma_hog, seq_buff, entry_nrs)

    def load_3di_sequences(self, structure_h5file, entry_nrs):
        """
        3Di buffer of the selected proteins, in the order of the protein table
        (record i of the 3Di and sequence buffers is protein i), from the OMA
        browser structure file. Every protein needs a 3Di sequence.
        """
        ss_index = structure_h5file.root.index
        ss_buffer = structure_h5file.root.sequences_3di

        # the three columns in one pass over the index, in worker processes
        # (each .col() decompresses the whole table on one CPU)
        n = len(ss_index)
        fields = ["EntryNr", "Offset_3DI", "Length_3DI"]
        parts = list(
            read_slices(
                ss_index,
                [(lo, min(lo + HOG_READ_CHUNK_ROWS, n)) for lo in range(0, n, HOG_READ_CHUNK_ROWS)],
                numba.get_num_threads(),
                fields=fields,
            )
        )
        cols = {f: np.concatenate([p[f] for p in parts]) for f in fields} if parts else {
            f: ss_index.col(f) for f in fields
        }
        del parts
        ss_entry_nrs = cols["EntryNr"]
        order = np.argsort(ss_entry_nrs, kind="mergesort")
        ss_entry_nrs = ss_entry_nrs[order]
        offsets = cols["Offset_3DI"][order]
        lengths = cols["Length_3DI"][order]
        del cols
        duplicated = ss_entry_nrs[1:][ss_entry_nrs[1:] == ss_entry_nrs[:-1]]
        if len(duplicated) > 0:
            raise ValueError(
                "Found multiple 3Di index rows for EntryNr={}".format(duplicated[0])
            )

        entry_nrs = np.asarray(entry_nrs, dtype=ss_entry_nrs.dtype)
        pos = np.searchsorted(ss_entry_nrs, entry_nrs)
        found = pos < len(ss_entry_nrs)
        found[found] = ss_entry_nrs[pos[found]] == entry_nrs[found]
        found[found] = lengths[pos[found]] > 0
        if not np.all(found):
            raise ValueError(
                "Did not find 3Di sequences for {} of {} selected proteins, "
                "e.g. EntryNr={}".format(
                    np.count_nonzero(~found), len(entry_nrs), entry_nrs[~found][0]
                )
            )

        return read_3di_records(
            ss_buffer, offsets[pos], lengths[pos], numba.get_num_threads()
        )

    def add_taxid_col(self, h5file):
        """
        Add the NCBI taxon id from OMA hdf5.
        """
        oma_tax_tab = h5file.root.Taxonomy[:]
        oma_sp_tab = h5file.root.Genome[:]

        # unsure why there was this check. for jul23 we use -ve for GTDB
        # quick check that the values are positives
        # if (oma_tax_tab["NCBITaxonId"][0] >= 0) and (oma_sp_tab["NCBITaxonId"][0] >= 0):
        taxid_column = []
        for tax_name in self._db_Taxonomy.col("ID"):
            if tax_name == b"LUCA":
                taxid_column.append(0)  # -1)  # 0 is unused.
            else:
                try:
                    taxid_column.append(
                        oma_tax_tab["NCBITaxonId"][
                            np.argwhere(oma_tax_tab["Name"] == tax_name)[0][0]
                        ]
                    )
                # when the taxon name is a uniprot species code
                except IndexError:
                    taxid_column.append(
                        oma_sp_tab["NCBITaxonId"][
                            np.argwhere(oma_sp_tab["UniProtSpeciesCode"] == tax_name)[
                                0
                            ][0]
                        ]
                    )
        self._db_Taxonomy.modify_column(colname="TaxID", column=taxid_column)
