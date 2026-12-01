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
import numba
import numpy as np


## Generic functions for hierarchical tables (hog_tab and tax_tab)
@numba.njit(cache=True)
def get_root_leaf_offsets(off, parent_arr):
    """
    Leverages parent pointers to gather parents until root.
    """
    leaf_root = [off]
    parent = parent_arr[off]
    while parent != -1:
        leaf_root.append(parent)
        if len(leaf_root) > len(parent_arr):
            raise ValueError("cycle in parent pointers")
        parent = parent_arr[parent]
    return np.array(leaf_root[::-1], dtype=np.uint32)


@numba.njit(cache=True)
def get_lca_off(offsets, parent_arr):
    """
    Compute the last common ancestor (LCA) of an offset list.
     - for HOGs, works if they all come from the same root-HOG
    """
    off_nr = len(offsets)

    # lca of one off is itself
    if off_nr == 1:
        return np.uint32(offsets[0])

    else:
        # gather every root-to-leaf paths and keep track of the shortest one
        root_leaf_paths = []
        min_path = np.iinfo(np.int32).max
        for x in offsets:
            root_leaf = get_root_leaf_offsets(x, parent_arr)
            root_leaf_paths.append(root_leaf)
            if len(root_leaf) < min_path:
                min_path = len(root_leaf)

        # if one off is root, lca is root
        if min_path == 1:
            return np.uint32(root_leaf_paths[0][0])

        else:
            # off from root to leaves and stop at min_path
            mat = np.zeros((off_nr, min_path), dtype=np.int32)
            for i in range(off_nr):
                mat[i] = root_leaf_paths[i][:min_path]
            matT = mat.T

            # the lca off is the one before they start diverging
            i = 0
            while i < min_path and np.unique(matT[i]).size == 1:
                i += 1
            return np.uint32(matT[i - 1][0])


@numba.njit(cache=True)
def get_children(off, tab, c_buff):
    ent = tab[off]
    c_off = ent["ChildrenOff"]
    return c_buff[c_off : c_off + ent["ChildrenNum"]]


def traverse(off, tab, c_buff, acc, leaf_fun, prefix_fun, postfix_fun, **kwargs):
    if prefix_fun:
        prefix_fun(off, acc, **kwargs)

    for c in get_children(off, tab, c_buff):
        # come back when no more children (could add a stop_fun)
        if tab[c]["ChildrenOff"] == -1:
            if leaf_fun:
                leaf_fun(c, acc, **kwargs)
        else:
            traverse(c, tab, c_buff, acc, leaf_fun, prefix_fun, postfix_fun, **kwargs)

    if postfix_fun:
        postfix_fun(off, acc, **kwargs)

    return acc


def get_descendants(off, tab, c_buff):
    def append(off, list):
        list.append(off)
        return list

    descendants = traverse(off, tab, c_buff, [], append, append, None)
    descendants.remove(off)

    return np.array(descendants, dtype=np.uint32)


def get_leaves(off, tab, c_buff):
    def append(off, list):
        list.append(off)
        return list

    if tab["ChildrenOff"][off] == -1:
        return np.array([off], dtype=np.uint32)
    else:
        return np.array(
            traverse(off, tab, c_buff, [], append, None, None), dtype=np.uint32
        )


def is_ancestor(off1, off2, parent_arr):
    """
    Is off1 ancestral to off2?
    """
    return off1 in get_root_leaf_offsets(off2, parent_arr)


## HOG specific functions
def get_hog_child_prots(hog_off, hog_tab, cprot_buff):
    hog_ent = hog_tab[hog_off]
    cprot_off = hog_ent["ChildrenProtOff"]
    return cprot_buff[cprot_off : cprot_off + hog_ent["ChildrenProtNum"]]


def get_hog_member_prots(hog_off, hog_tab, chog_buff, cprot_buff):
    """
    Collect proteins from HOG and its descendants.
    """
    descendant_hogs = get_descendants(hog_off, hog_tab, chog_buff)
    descendant_prots = list(get_hog_child_prots(hog_off, hog_tab, cprot_buff))
    for dhog_off in descendant_hogs:
        descendant_prots.extend(
            list(get_hog_child_prots(dhog_off, hog_tab, cprot_buff))
        )
    return descendant_prots


@numba.njit(cache=True)
def is_taxon_implied(true_tax_lineage, hog_off, hog_tab, chog_buff):
    """
    Check whether the HOG implies the true taxon.
    """
    implied = False

    # the HOG defined on the lineage of the true taxon
    if np.argwhere(true_tax_lineage == hog_tab["TaxOff"][hog_off]).size == 1:
        implied = True

    # child HOGs are defined on the lineage of the true taxon
    child_hog_taxa = np.unique(
        hog_tab["TaxOff"][get_children(hog_off, hog_tab, chog_buff)]
    )
    for tax_off in true_tax_lineage:
        if np.argwhere(child_hog_taxa == tax_off).size == 1:
            implied = False
            break

    return implied


# functions to precompute HOG taxonomic levels (implied or not)
def get_hog_taxa(hog_off, sp_tab, prot_sp_off, hog_tab, cprot_buff, tax_tab, chog_buff):
    """
    Compute all HOG taxonomic level induced by child HOGs or member proteins.
    """
    taxa = set()

    # add taxa induced by member proteins
    cprot_taxa = np.unique(
        sp_tab[prot_sp_off[get_hog_child_prots(hog_off, hog_tab, cprot_buff)]]["TaxOff"]
    )
    for tax_off in cprot_taxa:
        taxa.update(get_root_leaf_offsets(tax_off, tax_tab["ParentOff"]))

    # add taxa induced by child HOGs (thus exluding their own taxon)
    chog_taxa = np.unique(hog_tab[get_children(hog_off, hog_tab, chog_buff)]["TaxOff"])
    for tax_off in chog_taxa:
        taxa.update(get_root_leaf_offsets(tax_off, tax_tab["ParentOff"])[:-1])

    # remove taxa older than the HOG root-taxon
    hog_tax_off = hog_tab[hog_off]["TaxOff"]
    taxa = taxa.difference(
        get_root_leaf_offsets(hog_tax_off, tax_tab["ParentOff"])[:-1]
    )

    return taxa


def _hog2taxa_range(lo, hi, lineages, prot_tax, hog_tax, cprot_off, cprot_num, chog_off, chog_num, cprot_buff, chog_buff):
    """
    the number of taxa of each HOG lo..hi-1, and their taxa (get_hog2taxa);
    the arguments are Python lists
    """
    hog_taxa_num = []
    hog_taxa_buff = []
    for hog_off in range(lo, hi):
        taxa = set()

        # add taxa induced by member proteins
        s = cprot_off[hog_off]
        for tax_off in sorted({prot_tax[p] for p in cprot_buff[s : s + cprot_num[hog_off]]}):
            taxa.update(lineages[tax_off])

        # add taxa induced by child HOGs (thus exluding their own taxon)
        s = chog_off[hog_off]
        for tax_off in sorted({hog_tax[c] for c in chog_buff[s : s + chog_num[hog_off]]}):
            taxa.update(lineages[tax_off][:-1])

        # remove taxa older than the HOG root-taxon
        taxa = taxa.difference(lineages[hog_tax[hog_off]][:-1])

        hog_taxa_num.append(len(taxa))
        hog_taxa_buff.extend(taxa)
    return np.array(hog_taxa_num, dtype=np.int64), np.array(hog_taxa_buff, dtype=np.uint32)


# the get_hog2taxa arguments of a worker process, as Python lists
_HOG2TAXA_ARGS = None


def _init_hog2taxa_worker(args):
    global _HOG2TAXA_ARGS
    _HOG2TAXA_ARGS = [a if isinstance(a, list) else a.tolist() for a in args]


def _hog2taxa_worker(lo, hi):
    return _hog2taxa_range(lo, hi, *_HOG2TAXA_ARGS)


# HOGs per task of the parallel get_hog2taxa
HOG2TAXA_TASK_HOGS = 1 << 17


def get_hog2taxa(hog_tab, sp_tab, prot_sp_off, cprot_buff, tax_tab, chog_buff, workers=1):
    """
    Precompute compact hog2taxa.

    Same taxa as get_hog_taxa, built from root-to-leaf lineages computed once
    per taxon, and with the same updates of a Python set, so that the taxa
    of a HOG come out in the same order. The HOGs are processed in ranges by
    that many worker processes (the same Python version, so the same set
    order).
    """
    tax_parents = tax_tab["ParentOff"]
    lineages = [
        tuple(get_root_leaf_offsets(t, tax_parents).tolist())
        for t in range(len(tax_tab))
    ]
    args = [
        lineages,
        sp_tab["TaxOff"][prot_sp_off],
        hog_tab["TaxOff"],
        hog_tab["ChildrenProtOff"],
        hog_tab["ChildrenProtNum"],
        hog_tab["ChildrenOff"],
        hog_tab["ChildrenNum"],
        cprot_buff,
        chog_buff,
    ]
    n = hog_tab.size
    ranges = [(lo, min(lo + HOG2TAXA_TASK_HOGS, n)) for lo in range(0, n, HOG2TAXA_TASK_HOGS)]
    if workers <= 1 or len(ranges) <= 1:
        _init_hog2taxa_worker(args)
        try:
            parts = [_hog2taxa_worker(0, n)]
        finally:
            _init_hog2taxa_worker([])
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # spawn: the parent runs numba and OpenMP threads, which do not
        # survive a fork
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_hog2taxa_worker,
            initargs=(args,),
        ) as pool:
            parts = list(pool.map(_hog2taxa_worker, *zip(*ranges)))

    hog_taxa_idx = np.zeros(n + 1, dtype=np.uint32)
    np.cumsum(np.concatenate([p[0] for p in parts]), out=hog_taxa_idx[1:])
    return hog_taxa_idx, np.concatenate([p[1] for p in parts])
