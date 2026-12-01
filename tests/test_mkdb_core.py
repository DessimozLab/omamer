from __future__ import annotations

import numpy as np
import pytest
import tables
from property_manager import set_property

from omamer.database import Database, DatabaseFromOMA
from omamer.hierarchy import get_root_leaf_offsets
from omamer.index import Index
from omamer.species_tree import SpeciesTree

HOG_LEVEL_DTYPE = np.dtype(
    [
        ("Fam", np.uint32),
        ("ID", "S32"),
        ("Level", "S32"),
        ("CompletenessScore", np.float64),
        ("NrMemberGenes", np.uint32),
    ]
)


def _hog_level(family, hog_id, taxon, completeness, members):
    return family, hog_id, taxon, completeness, members


def _hog_selector(logic="OR"):
    """Build the minimal object required by select_and_strip_OMA_HOGs."""
    taxonomy = np.asarray(
        [
            (b"Metazoa", 0.0),
            (b"Primates", 1.0),
            (b"Homo sapiens", 2.0),
        ],
        dtype=[("ID", "S32"), ("Level", np.float64)],
    )
    selector = object.__new__(DatabaseFromOMA)
    selector.root_taxon = "Metazoa"
    selector.include_younger_fams = True
    selector.min_fam_size = 6
    selector.min_fam_completeness = 0.5
    selector.logic = logic
    selector._db_Taxonomy = taxonomy
    return selector


def test_select_mapping():
    """Tests that HOG selection preserves family filtering and subhog mapping"""
    hog_levels = np.asarray(
        [
            # Passing root family with two taxonomic observations and a child.
            _hog_level(10, b"HOG:0001", b"Metazoa", 0.9, 10),
            _hog_level(10, b"HOG:0001", b"Primates", 0.8, 8),
            _hog_level(10, b"HOG:0001.1a", b"Primates", 0.7, 4),
            # Fails both OR thresholds; its child must not leak into the DB.
            _hog_level(20, b"HOG:0002", b"Primates", 0.1, 2),
            _hog_level(20, b"HOG:0002.1a", b"Homo sapiens", 0.9, 1),
            # Passes only completeness and becomes the next internal family.
            _hog_level(30, b"HOG:0003", b"Primates", 0.8, 2),
            # Entirely outside the selected taxonomy.
            _hog_level(40, b"HOG:0004", b"Fungi", 1.0, 100),
        ],
        dtype=HOG_LEVEL_DTYPE,
    )

    (
        family_to_hogs,
        hog_to_oma_hog,
        hog_to_taxon,
        hog_to_members,
        hog_to_completeness,
    ) = _hog_selector().select_and_strip_OMA_HOGs(hog_levels)

    assert dict(family_to_hogs) == {
        1: {b"1", b"1.1a"},
        2: {b"2"},
    }
    assert hog_to_oma_hog == {
        b"1": b"HOG:0001",
        b"1.1a": b"HOG:0001.1a",
        b"2": b"HOG:0003",
    }
    assert hog_to_taxon == {
        b"1": b"Metazoa",
        b"1.1a": b"Primates",
        b"2": b"Primates",
    }
    assert hog_to_members == {b"1": 10, b"1.1a": 4, b"2": 2}
    assert hog_to_completeness == {b"1": 0.9, b"1.1a": 0.7, b"2": 0.8}


def test_logic_and():
    hog_levels = np.asarray(
        [
            _hog_level(10, b"HOG:0001", b"Metazoa", 0.9, 10),
            _hog_level(20, b"HOG:0002", b"Primates", 0.2, 10),
            _hog_level(30, b"HOG:0003", b"Primates", 0.9, 2),
        ],
        dtype=HOG_LEVEL_DTYPE,
    )

    family_to_hogs, hog_to_oma_hog, *_ = (
        _hog_selector(logic="AND").select_and_strip_OMA_HOGs(hog_levels)
    )

    assert dict(family_to_hogs) == {1: {b"1"}}
    assert hog_to_oma_hog == {b"1": b"HOG:0001"}


def test_construct_from_tiny_tree(tmp_path):
    tree_path = tmp_path / "species.nwk"
    tree_path.write_text("((spA:1,spB:1)Clade:1,spC:2)Root;\n")
    db = Database(tmp_path / "taxonomy.h5", root_taxon="Root", mode="w")
    try:
        taxon_offsets, species, species_below = db.initiate_tax_tab(str(tree_path))
        taxonomy = db.db.root.Taxonomy[:]
        children = db.db.root.ChildrenTax[:]

        assert set(species) == {b"spA", b"spB", b"spC"}
        assert species_below == {
            b"Root": 3,
            b"Clade": 2,
            b"spA": 1,
            b"spB": 1,
            b"spC": 1,
        }
        assert set(taxon_offsets) == set(species_below)

        by_id = {bytes(row["ID"]): row for row in taxonomy}
        assert int(by_id[b"Root"]["ParentOff"]) == -1
        assert int(by_id[b"Clade"]["ParentOff"]) == taxon_offsets[b"Root"]
        clade = by_id[b"Clade"]
        start = int(clade["ChildrenOff"])
        stop = start + int(clade["ChildrenNum"])
        assert {
            bytes(taxonomy[offset]["ID"])
            for offset in children[start:stop]
        } == {b"spA", b"spB"}
    finally:
        db.close()


def test_hog_and_family_tables(tmp_path):
    db = Database(tmp_path / "hogs.h5", root_taxon="Root", mode="w")
    try:
        hog_offsets = db.update_hog_and_fam_tabs(
            fam2hogs={
                1: [b"1", b"1.1a", b"1.1a.1b"],
                2: [b"2"],
            },
            hog2taxoff={b"1": 10, b"1.1a": 11, b"1.1a.1b": 12, b"2": 20},
            hog2protoffs={
                b"1": [0],
                b"1.1a": [1, 2],
                b"1.1a.1b": [],
                b"2": [3],
            },
            hog2oma_hog={
                b"1": b"HOG:0001",
                b"1.1a": b"HOG:0001.1a",
                b"1.1a.1b": b"HOG:0001.1a.1b",
                b"2": b"HOG:0002",
            },
            hog2gene_nr={b"1": 4, b"1.1a": 3, b"1.1a.1b": 1, b"2": 1},
            hog2completeness={
                b"1": 1.0,
                b"1.1a": 0.75,
                b"1.1a.1b": 0.5,
                b"2": 1.0,
            },
        )

        assert hog_offsets == {b"1": 0, b"1.1a": 1, b"1.1a.1b": 2, b"2": 3}
        assert [db.get_hog_id(i) for i in range(4)] == [
            "HOG:0001",
            "HOG:0001.1a",
            "HOG:0001.1a.1b",
            "HOG:0002",
        ]

        families = db._db_Family[:]
        np.testing.assert_array_equal(families["ID"], [1, 2])
        np.testing.assert_array_equal(families["TaxOff"], [10, 20])
        np.testing.assert_array_equal(families["HOGoff"], [0, 3])
        np.testing.assert_array_equal(families["HOGnum"], [3, 1])
        np.testing.assert_array_equal(families["LevelOff"], [0, 3])
        np.testing.assert_array_equal(families["LevelNum"], [3, 1])

        hogs = db._db_HOG[:]
        np.testing.assert_array_equal(hogs["FamOff"], [0, 0, 0, 1])
        np.testing.assert_array_equal(hogs["ParentOff"], [-1, 0, 1, -1])
        np.testing.assert_array_equal(hogs["ChildrenOff"], [0, 1, -1, -1])
        np.testing.assert_array_equal(hogs["ChildrenNum"], [1, 1, 0, 0])
        np.testing.assert_array_equal(hogs["ChildrenProtOff"], [0, 1, -1, 3])
        np.testing.assert_array_equal(hogs["ChildrenProtNum"], [1, 2, 0, 1])
        # HOG taxon lists are populated by the following mkdb stage. Their
        # unsigned offset and count fields must start from a valid empty state.
        np.testing.assert_array_equal(hogs["HOGtaxaOff"], [0, 0, 0, 0])
        np.testing.assert_array_equal(hogs["HOGtaxaNum"], [0, 0, 0, 0])

        np.testing.assert_array_equal(db._db_ChildrenHOG[:], [1, 2])
        np.testing.assert_array_equal(db._db_ChildrenProt[:], [0, 1, 2, 3])
        np.testing.assert_array_equal(db._db_LevelOffsets[:], [0, 1, 2, 3, 4, 4])
    finally:
        db.close()


@pytest.mark.parametrize("sep", [".", b"."])
def test_find_parent_hog_skips_missing_levels(sep):
    """A duplication nested in a duplication has no HOG for the middle level."""
    as_id = (lambda x: x) if isinstance(sep, str) else str.encode
    hogs = np.asarray(
        sorted(as_id(h) for h in ("1", "1.1a", "1.1b.1a", "1.1b.1b", "1.1b.1b.2a"))
    )

    def parent(hog_id):
        off = Database.find_parent_hog(as_id(hog_id), hogs)
        return None if off == -1 else hogs[off]

    assert parent("1") is None
    assert parent("1.1a") == as_id("1")
    # HOG 1.1b does not exist, the parent is the closest existing ancestor
    assert parent("1.1b.1a") == as_id("1")
    assert parent("1.1b.1b") == as_id("1")
    assert parent("1.1b.1b.2a") == as_id("1.1b.1b")


def test_hog_table_with_missing_intermediate_hog(tmp_path):
    db = Database(tmp_path / "hogs.h5", root_taxon="Root", mode="w")
    try:
        hogs = [b"1", b"1.1a", b"1.1b.1a", b"1.1b.1b", b"1.1b.1b.2a"]
        db.update_hog_and_fam_tabs(
            fam2hogs={1: hogs},
            hog2taxoff={h: 0 for h in hogs},
            hog2protoffs={h: [i] for i, h in enumerate(hogs)},
            hog2oma_hog={h: b"HOG:000" + h for h in hogs},
            hog2gene_nr={h: 1 for h in hogs},
            hog2completeness={h: 1.0 for h in hogs},
        )
        ids = [db.get_hog_id(i) for i in range(len(hogs))]
        parents = {
            ids[i]: ids[p] if p >= 0 else None
            for i, p in enumerate(db._db_HOG.col("ParentOff"))
        }
        assert parents == {
            "HOG:0001": None,
            "HOG:0001.1a": "HOG:0001",
            "HOG:0001.1b.1a": "HOG:0001",
            "HOG:0001.1b.1b": "HOG:0001",
            "HOG:0001.1b.1b.2a": "HOG:0001.1b.1b",
        }
    finally:
        db.close()


def test_root_leaf_offsets_detects_cycle():
    np.testing.assert_array_equal(
        get_root_leaf_offsets(2, np.asarray([-1, 0, 1], dtype=np.int32)), [0, 1, 2]
    )
    with pytest.raises(ValueError, match="cycle"):
        get_root_leaf_offsets(2, np.asarray([-1, 2, 1], dtype=np.int32))


class TinyIndexDatabase:
    """Minimal database adapter needed by the sequence index builder."""

    def __init__(self, path):
        self.mode = "w"
        self._compr = tables.Filters(complevel=0)
        self.db = tables.open_file(path, mode="w", filters=self._compr)
        self._create_tables()

    def _create_tables(self):
        protein = self.db.create_table(
            "/",
            "Protein",
            {
                "SpeOff": tables.Int32Col(pos=0),
                "HOGoff": tables.UInt32Col(pos=1),
            },
        )
        protein.append([(0, 1), (1, 0), (0, 2)])
        protein.flush()

        hog = self.db.create_table(
            "/",
            "HOG",
            {
                "FamOff": tables.UInt32Col(pos=0),
                "ParentOff": tables.Int32Col(pos=1),
            },
        )
        hog.append([(0, -1), (0, 0), (1, -1)])
        hog.flush()

        family = self.db.create_table(
            "/",
            "Family",
            {
                "LevelOff": tables.UInt32Col(pos=0),
                "LevelNum": tables.UInt32Col(pos=1),
            },
        )
        family.append([(0, 1), (3, 0)])
        family.flush()

        species = self.db.create_table(
            "/", "Species", {"ID": tables.StringCol(8)}
        )
        species.append([(b"sp0",), (b"sp1",)])
        species.flush()

        self.db.create_carray(
            "/",
            "LevelOffsets",
            obj=np.asarray([0, 1, 2, 2, 3], dtype=np.uint32),
        )

        self._db_Protein = protein
        self._db_HOG = hog
        self._db_Family = family
        self._db_Species = species
        self._db_LevelOffsets = self.db.root.LevelOffsets

    def close(self):
        self.db.close()


def test_tiny_sequence_index(tmp_path):
    db = TinyIndexDatabase(tmp_path / "tiny-index.h5")
    try:
        index = Index(db, k=2, reduced_alphabet=False, hidden_taxa=())
        sequence_buffer = np.frombuffer(b"AAAA AAAC AAAG ", dtype="S1")
        # Without a 3Di buffer only the sequence half of the index is built.
        index.build_kmer_table(sequence_buffer)

        assert "/Index/SSTableIndex" not in db.db

        table_index = db.db.root.Index.TableIndex[:]
        table_buffer = db.db.root.Index.TableBuffer[:]
        nonempty_codes = np.flatnonzero(np.diff(table_index))

        np.testing.assert_array_equal(nonempty_codes, [0, 1, 5])
        np.testing.assert_array_equal(table_index[nonempty_codes], [0, 2, 3])
        np.testing.assert_array_equal(table_index[nonempty_codes + 1], [2, 3, 4])
        np.testing.assert_array_equal(table_buffer, [0, 2, 0, 2])
        np.testing.assert_allclose(
            db.db.root.Index.FamilyProbability[:],
            [0.75, 0.75],
        )
        # Family probabilities are independent, not a distribution over families.
        assert db.db.root.Index.FamilyProbability[:].sum() == 1.5
        np.testing.assert_allclose(
            db.db.root.Index.HOGProbability[:],
            [0.5, 0.0, 0.5],
        )
    finally:
        db.close()


def test_tiny_sequence_index_reduced_alphabet(tmp_path):
    # The reduced alphabet merges S and T into A, and N into D. The 2-mers of
    # the proteins of family 0 (AS, SD and AT, TN) differ only in merged
    # letters, so they must be stored as the same k-mers (AA and AD), with
    # the LCA of both proteins (HOG 0) as their only entry for family 0.
    db = TinyIndexDatabase(tmp_path / "tiny-index.h5")
    try:
        index = Index(db, k=2, reduced_alphabet=True, hidden_taxa=())
        index.build_kmer_table(np.frombuffer(b"ASD ATN AAC ", dtype="S1"))

        table_index = db.db.root.Index.TableIndex[:]
        table_buffer = db.db.root.Index.TableBuffer[:]
        assert len(table_index) == 13**2 + 1
        nonempty_codes = np.flatnonzero(np.diff(table_index))

        # digits of the reduced alphabet: A=0, C=1, D=2
        np.testing.assert_array_equal(nonempty_codes, [0, 1, 2])  # AA, AC, AD
        np.testing.assert_array_equal(table_index[nonempty_codes], [0, 2, 3])
        np.testing.assert_array_equal(table_index[nonempty_codes + 1], [2, 3, 4])
        np.testing.assert_array_equal(table_buffer, [0, 2, 2, 0])
        np.testing.assert_allclose(
            db.db.root.Index.FamilyProbability[:], [0.75, 0.75]
        )
        np.testing.assert_allclose(
            db.db.root.Index.HOGProbability[:], [0.5, 0.0, 0.5]
        )
    finally:
        db.close()


def test_reduced_alphabet_index_has_one_posting_per_family(tmp_path):
    """
    The suffix array is sorted on the reduced alphabet, where AS and AT are
    the same k-mer. Comparing the k-mers on the original letters split them
    into separate runs of the same code, so a family was listed once per run.
    """
    db = TinyIndexDatabase(tmp_path / "reduced.h5")
    try:
        index = Index(db, k=2, reduced_alphabet=True, hidden_taxa=())
        # proteins 0 and 1 are in family 0, protein 2 in family 1
        index.build_kmer_table(np.frombuffer(b"ASC ATA ASD ", dtype="S1"))

        table_index = db.db.root.Index.TableIndex[:]
        table_buffer = db.db.root.Index.TableBuffer[:]
        hog_families = db._db_HOG.col("FamOff")
        alphabet = index.alphabet
        for code in np.flatnonzero(np.diff(table_index)):
            families = hog_families[table_buffer[table_index[code]:table_index[code + 1]]]
            assert len(families) == len(set(families)), code

        # AS == AT: one posting per family, families 0 and 1
        code = alphabet.DIGITS_AA_LOOKUP[ord("A")] * alphabet.n + alphabet.DIGITS_AA_LOOKUP[ord("S")]
        families = hog_families[table_buffer[table_index[code]:table_index[code + 1]]]
        assert sorted(families) == [0, 1]
        # family 0 has AA and AC, family 1 AA and AD: with each k-mer counted
        # once per family, the two families are symmetric
        np.testing.assert_allclose(db.db.root.Index.FamilyProbability[:], [0.75, 0.75])
    finally:
        db.close()


def test_tiny_structure_index(tmp_path):
    """A 3Di buffer adds a structure half without disturbing the sequence half."""
    db = TinyIndexDatabase(tmp_path / "tiny-structure-index.h5")
    try:
        index = Index(db, k=2, reduced_alphabet=False, hidden_taxa=())
        sequence_buffer = np.frombuffer(b"AAAA AAAC AAAG ", dtype="S1")
        # The same proteins relabelled, so the two halves index disjoint k-mer
        # codes but must agree on every derived probability.
        structure_buffer = np.frombuffer(b"CCCC CCCD CCCE ", dtype="S1")
        index.build_kmer_table(sequence_buffer, structure_buffer)

        idx = db.db.root.Index
        assert "/Index/SSTableIndex" in db.db

        structure_index = idx.SSTableIndex[:]
        nonempty_codes = np.flatnonzero(np.diff(structure_index))
        # "CC", "CD" and "CE" over the 21-letter alphabet.
        np.testing.assert_array_equal(nonempty_codes, [22, 23, 24])
        np.testing.assert_array_equal(structure_index[nonempty_codes], [0, 2, 3])
        np.testing.assert_array_equal(structure_index[nonempty_codes + 1], [2, 3, 4])
        np.testing.assert_array_equal(idx.SSTableBuffer[:], [0, 2, 0, 2])

        np.testing.assert_allclose(idx.SSFamilyProbability[:], [0.75, 0.75])
        np.testing.assert_allclose(idx.SSHOGProbability[:], [0.5, 0.0, 0.5])
        np.testing.assert_allclose(idx.SSFamilyProbability[:], idx.FamilyProbability[:])
        np.testing.assert_allclose(idx.SSHOGProbability[:], idx.HOGProbability[:])
    finally:
        db.close()


def test_modalities_keep_independent_document_frequency_caps(tmp_path):
    db = TinyIndexDatabase(tmp_path / "capped-index.h5")
    try:
        index = Index(
            db, k=2, kmer_max_df=1, ss_kmer_max_df=2, seq_min_distinct=0, ss_min_distinct=3
        )
        index.build_kmer_table(
            np.frombuffer(b"AAAA AAAC AAAG ", dtype="S1"),
            np.frombuffer(b"CCCC CCCC CCCC ", dtype="S1"),
        )

        idx = db.db.root.Index
        attrs = idx._v_attrs
        assert attrs.kmer_max_df == 1 and attrs.ss_kmer_max_df == 2
        assert attrs.seq_kmer_min_distinct == 0 and attrs.ss_kmer_min_distinct == 3
        # the k-mer tables keep every k-mer, the probabilities ignore AA (in
        # both families) for the sequences
        np.testing.assert_array_equal(idx.TableBuffer[:], [0, 2, 0, 2])
        np.testing.assert_array_equal(idx.SSTableBuffer[:], [0, 2])
        np.testing.assert_allclose(idx.FamilyProbability[:], [0.5, 0.5])
        np.testing.assert_allclose(idx.SSFamilyProbability[:], [1.0, 1.0])
        np.testing.assert_allclose(idx.HOGProbability[:], [0.5, 0.0, 0.5])
        np.testing.assert_allclose(idx.SSHOGProbability[:], [0.5, 0.0, 0.5])
    finally:
        db.close()


def test_sequence_only_index_has_no_3di_attributes(tmp_path):
    db = TinyIndexDatabase(tmp_path / "seq-index.h5")
    try:
        index = Index(db, k=2, ss_kmer_max_df=1000, ss_min_distinct=3)
        index.build_kmer_table(np.frombuffer(b"AAAA AAAC AAAG ", dtype="S1"))
        names = db.db.root.Index._v_attrs._f_list()
        assert "kmer_max_df" in names
        assert not {"ss_kmer_max_df", "ss_kmer_min_distinct", "seq_kmer_min_distinct"} & set(names)
    finally:
        db.close()


def test_hidden_species_excluded_from_both_modalities(tmp_path):
    db = TinyIndexDatabase(tmp_path / "hidden-species-index.h5")
    try:
        index = Index(db, k=2)
        set_property(index, "sp_filter", np.asarray([True, False]))
        index.build_kmer_table(
            np.frombuffer(b"AAAA AAAC AAAG ", dtype="S1"),
            np.frombuffer(b"CCCC CCCD CCCE ", dtype="S1"),
        )

        idx = db.db.root.Index
        for prefix, expected_codes in (("", [0, 1]), ("SS", [22, 23])):
            table_index = getattr(idx, prefix + "TableIndex")[:]
            np.testing.assert_array_equal(
                np.flatnonzero(np.diff(table_index)), expected_codes
            )
            np.testing.assert_array_equal(getattr(idx, prefix + "TableBuffer")[:], [0, 0])
            np.testing.assert_allclose(
                getattr(idx, prefix + "FamilyProbability")[:], [1.0, 0.0]
            )
            np.testing.assert_allclose(
                getattr(idx, prefix + "HOGProbability")[:], [1.0, 0.0, 0.0]
            )
    finally:
        db.close()


def test_insert_missing_hog_levels():
    """OrthoXML HOGs get the implied levels that pyoma adds for the OMA browser."""
    from lxml import etree

    from omamer.orthoxml_parser import (
        HOG,
        NS,
        TaxonomyLevels,
        is_orthologGroup_node,
    )

    def og(level, *children):
        return (
            f'<orthologGroup><property name="TaxRange" value="{level}"/>'
            + "".join(children)
            + "</orthologGroup>"
        )

    def pg(*children):
        return "<paralogGroup>" + "".join(children) + "</paralogGroup>"

    def gene(i):
        return f'<geneRef id="{i}"/>'

    # a duplication in R, nested in it a second one in AB, and genes several
    # levels below their parent orthologGroup
    xml = og(
        "R",
        pg(pg(og("AB", gene(1), gene(2)), gene(3)), og("ABC", gene(4), gene(5))),
        gene(6),
    ).replace(
        "<orthologGroup>", f'<orthologGroup xmlns="{NS["OrthoXML"]}" id="1">', 1
    )
    species = {1: "A", 2: "B", 3: "A", 4: "A", 5: "C", 6: "D"}
    hog = HOG(etree.fromstring(xml))
    hog.insert_missing_levels(
        TaxonomyLevels(SpeciesTree.from_string("(((A,B)AB,C)ABC,D)R;").parents()), species.get
    )

    levels = sorted(
        (n.attrib["og"], hog.get_properties(n)["TaxRange"])
        for n in hog.struct.iter()
        if is_orthologGroup_node(n)
    )
    assert levels == [
        ("1", "D"),
        ("1", "R"),
        # the duplication in R has no orthologGroup for 1.1a in the OrthoXML
        ("1.1a", "ABC"),
        ("1.1a.1a", "A"),
        ("1.1a.1a", "AB"),
        ("1.1a.1a", "B"),
        ("1.1a.1b", "A"),
        ("1.1a.1b", "AB"),
        ("1.1b", "A"),
        ("1.1b", "AB"),
        ("1.1b", "ABC"),
        ("1.1b", "C"),
    ]
    # the genes keep their subHOGs
    assert {g.attrib["id"]: g.attrib["og"] for g in hog.geneRefs()} == {
        "1": "1.1a.1a",
        "2": "1.1a.1a",
        "3": "1.1a.1b",
        "4": "1.1b",
        "5": "1.1b",
        "6": "1",
    }

    # inserting again changes nothing
    before = etree.tostring(hog.struct)
    hog.insert_missing_levels(
        TaxonomyLevels(SpeciesTree.from_string("(((A,B)AB,C)ABC,D)R;").parents()), species.get
    )
    assert etree.tostring(hog.struct) == before


@pytest.mark.parametrize(
    "seq",
    [
        np.frombuffer(b"DEAEA ", dtype=np.uint8),  # OMA browser structure file
        np.frombuffer(b"DEAEA ", dtype="S1"),
        np.frombuffer(b"DEAEA \x00\x00", dtype=np.uint8),
        b"DEAEA",
        "DEAEA",
    ],
)
def test_normalise_structure_sequence(seq):
    norm = DatabaseFromOMA._normalise_structure_sequence(seq)
    assert norm.dtype == np.dtype("S1")
    assert norm.tobytes() == b"DEAEA "


def test_normalise_structure_sequence_sanitises_as_sequences():
    norm = DatabaseFromOMA._normalise_structure_sequence("deaBz")
    assert norm.tobytes() == b"DEAXX "


def _structure_file(path, records):
    """An OMA browser structure file with the given {EntryNr: 3Di} records."""
    h5 = tables.open_file(str(path), mode="w")
    index = h5.create_table(
        "/",
        "index",
        {
            "EntryNr": tables.UInt32Col(pos=0),
            "Offset_3DI": tables.UInt64Col(pos=1),
            "Length_3DI": tables.UInt32Col(pos=2),
        },
    )
    buff = h5.create_earray("/", "sequences_3di", tables.UInt8Atom(), (0,))
    off = 0
    for entry_nr, seq in records:
        data = (seq + " ").encode("ascii") if seq else b""
        index.append([(entry_nr, off, len(data))])
        buff.append(np.frombuffer(data, dtype=np.uint8))
        off += len(data)
    index.flush()
    return h5


def test_load_3di_sequences_in_protein_order(tmp_path):
    from omamer.database import DatabaseFromOMABrowser

    db = DatabaseFromOMABrowser.__new__(DatabaseFromOMABrowser)
    with _structure_file(tmp_path / "ss.h5", [(3, "CCC"), (1, "AAAA"), (2, "dd"), (4, "")]) as h5:
        ss_buff = db.load_3di_sequences(h5, [2, 3, 1])
        assert ss_buff.tobytes() == b"DD CCC AAAA "
        # entry 4 has an empty 3Di sequence, entry 5 none
        for entry_nrs in ([1, 4], [5, 1]):
            with pytest.raises(ValueError, match="Did not find 3Di sequences for 1 of 2"):
                db.load_3di_sequences(h5, entry_nrs)

    with _structure_file(tmp_path / "dup.h5", [(1, "AA"), (1, "CC")]) as h5:
        with pytest.raises(ValueError, match="multiple 3Di index rows for EntryNr=1"):
            db.load_3di_sequences(h5, [1])


@pytest.mark.parametrize("block_bytes", [7, 64, 1 << 20])
@pytest.mark.parametrize("gap_bytes", [0, 3, 1 << 20])
def test_read_3di_records_matches_per_record_normalisation(monkeypatch, block_bytes, gap_bytes):
    """The block reader gives the same buffer as normalising every record on
    its own, for any block size and request order."""
    import omamer.database as database

    rng = np.random.default_rng(0)
    alphabet = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWYacdxz \x00\x80\xff", dtype=np.uint8)
    records = [rng.choice(alphabet, rng.integers(0, 12)) for _ in range(200)]
    records += [np.frombuffer(b"DE \x00\x00", dtype=np.uint8), np.frombuffer(b"DE \x80", dtype=np.uint8),
                np.frombuffer(b"  ", dtype=np.uint8), np.frombuffer(b"\x00", dtype=np.uint8)]
    buff = np.concatenate(records)
    offsets = np.cumsum([0] + [len(r) for r in records[:-1]])
    lengths = np.array([len(r) for r in records])
    req = rng.permutation(len(records))[:150]
    monkeypatch.setattr(database, "READ_BLOCK_BYTES", block_bytes)
    monkeypatch.setattr(database, "READ_GAP_BYTES", gap_bytes)
    got = database.read_3di_records(buff, offsets[req], lengths[req])
    expected = np.concatenate([DatabaseFromOMA._normalise_structure_sequence(records[i]) for i in req])
    assert got.dtype == np.dtype("S1")
    assert got.tobytes() == expected.tobytes()


def test_mkdb_kernels_are_cached():
    """The numba kernels of mkdb are compiled once and cached on disk, not at
    every build (kernels defined inside a method cannot be cached)."""
    import omamer.database as database
    import omamer.hierarchy as hierarchy
    import omamer.index as index

    kernels = [
        index._delimiters, index._count_kmer_buckets, index._scatter_kmer_buckets,
        index._sort_kmer_bucket, index._sort_kmer_buckets, index._protein_chunks,
        index._bucket_groups, index._sort_kmers, index._hog_depths, index._lca2,
        index._kmer_lca_hogs, index._kmer_table_chunk, index._compact_table_buff, index._kmer_code, index._shift_offsets, database._median_seq_lengths,
        index._compute_kmer_table, index.count_family_occurrence, index.cumulate_counts_nfams,
        index._cumulate_counts_fam,
        hierarchy.get_lca_off, hierarchy.get_root_leaf_offsets,
        database._kept_3di_length, database._normalise_3di_block, database._gather_records,
    ]
    for f in kernels:
        assert type(f._cache).__name__ != "NullCache", f.__name__


class _RowTable:
    """The part of a PyTables table that select_and_strip_OMA_HOGs uses."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        assert isinstance(key, slice)
        return self.rows[key]


def test_select_and_strip_oma_hogs_skips_families_outside_scope(monkeypatch):
    from omamer.database import DatabaseFromOMABrowser
    import omamer.database as database

    dt = [("Fam", "i4"), ("ID", "S20"), ("Level", "S10"), ("CompletenessScore", "f4"), ("NrMemberGenes", "i4")]
    rows = np.array(
        [
            (1, b"HOG:0000001.1a", b"A", 1.0, 5), (1, b"HOG:0000001", b"R", 1.0, 10), (1, b"HOG:0000001", b"A", 1.0, 10),
            (2, b"HOG:0000002", b"Z", 1.0, 50),  # no level in scope
            (3, b"HOG:0000003", b"A", 0.1, 2),  # too small and incomplete
            (4, b"HOG:0000004", b"R", 0.2, 7), (4, b"HOG:0000004.2b", b"Y", 0.2, 7),
            (2, b"HOG:0000005", b"A", 0.9, 1),  # Fam 2 again, not contiguous: its own family
        ],
        dtype=dt,
    )
    tax = np.array([(b"A", 1), (b"R", 0), (b"sp1", 2)], dtype=[("ID", "S10"), ("Level", "i4")])
    db = DatabaseFromOMABrowser.__new__(DatabaseFromOMABrowser)
    db._db_Taxonomy = tax
    db.root_taxon = "R"
    db.include_younger_fams = True
    db.min_fam_size, db.min_fam_completeness, db.logic = 6, 0.5, "OR"
    for chunk in (2, 3, 100):
        monkeypatch.setattr(database, "HOG_READ_CHUNK_ROWS", chunk)
        fam2hogs, hog2oma_hog, hog2tax, hog2gene_nr, hog2comp = db.select_and_strip_OMA_HOGs(_RowTable(rows))
        assert {k: sorted(v) for k, v in fam2hogs.items()} == {1: [b"1", b"1.1a"], 2: [b"2"], 3: [b"3"]}
        assert hog2oma_hog[b"3"] == b"HOG:0000005"
        assert hog2tax[b"1"] == b"R" and hog2tax[b"1.1a"] == b"A" and hog2gene_nr[b"2"] == 7


def _random_hogs(rng, n_fams):
    """
    families of 1-12 HOGs with random trees (parents before children, as in
    mkdb), contiguous and in family order
    """
    parents, fams = [], []
    for f in range(n_fams):
        base = len(parents)
        for i in range(rng.integers(1, 13)):
            parents.append(-1 if i == 0 else base + rng.integers(i))
            fams.append(f)
    return np.array(parents, dtype=np.int32), np.array(fams, dtype=np.int64)


def _kmer_table_inputs(alphabet, k, rng, n_fams=30, n_prots=300, letters="ASTDNW"):
    """
    Random proteins over a few letters (long k-mer runs, several HOGs and
    families per k-mer), with the sa sorted on the translated k-mers and
    filtered as mkdb does.
    """
    hog_parents, hog_fams = _random_hogs(rng, n_fams)
    seqs = ["".join(rng.choice(list(letters), rng.integers(k, 40))) for _ in range(n_prots)]
    seq_buff = np.frombuffer(("".join(s + " " for s in seqs)).encode(), dtype="|S1")
    translated = alphabet.translate(seq_buff)
    tr = translated.view(np.uint8)
    sa, sa_mask = [], []
    off = 0
    for s in seqs:
        hog = rng.integers(len(hog_parents))
        for i in range(len(s) - k + 1):
            sa.append(off + i)
            sa_mask.append(hog)
        off += len(s) + 1
    order = sorted(range(len(sa)), key=lambda i: (tr[sa[i] : sa[i] + k].tobytes(), sa[i]))
    sa = np.array(sa, dtype=np.int64)[order]
    sa_mask = np.array(sa_mask, dtype=np.uint32)[order]
    return seq_buff, translated, sa, sa_mask, hog_fams, hog_parents


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [21, 13])
@pytest.mark.parametrize("max_df", [0, 1, 3])
def test_kmer_table_matches_reference(seed, n, max_df):
    """
    The allocation-free, chunked k-mer table kernel gives the output of the
    previous serial kernel (np.unique + root-to-leaf LCA per k-mer) for any
    number of chunks, including cuts that fall inside a k-mer run.
    """
    from _kmer_reference import _compute_kmer_table as reference

    from omamer.alphabets import Alphabet, get_transform
    from omamer.index import _compute_kmer_table, _kmer_code

    alphabet = Alphabet(n=n)
    k = 3
    rng = np.random.default_rng(100 * seed + 10 * n + max_df)
    seq_buff, translated, sa, sa_mask, hog_fams, hog_parents = _kmer_table_inputs(alphabet, k, rng)
    n_codes = len(alphabet.DIGITS_AA) ** k

    def run_reference(max_df):
        table_idx = np.zeros(n_codes + 1, dtype=np.uint32)
        table_buff = np.zeros(len(sa_mask), dtype=np.uint32)
        counts = np.zeros(len(hog_parents), dtype=np.uint64)
        n_buff = reference(
            sa, seq_buff, translated, sa_mask, hog_fams, hog_parents,
            table_idx, table_buff, counts, k,
            alphabet.DIGITS_AA, alphabet.DIGITS_AA_LOOKUP, max_df,
        )
        return n_buff, table_idx, table_buff[:n_buff], counts

    # the input of the kernel: the HOGs by code, and the offset of each code
    trans = get_transform(k, alphabet.DIGITS_AA)
    codes = np.array([_kmer_code(seq_buff.view(np.uint8), p, k, trans, alphabet.DIGITS_AA_LOOKUP) for p in sa])
    assert np.all(np.diff(codes) >= 0)
    code_off = np.zeros(n_codes + 1, dtype=np.int64)
    code_off[1:] = np.cumsum(np.bincount(codes, minlength=n_codes))

    def run(n_chunks):
        hogs = sa_mask.copy()
        table_idx = np.zeros(n_codes + 1, dtype=np.uint32)
        counts = np.zeros(len(hog_parents), dtype=np.uint64)
        n_buff = _compute_kmer_table(hogs, code_off, hog_fams, hog_parents, table_idx, counts, max_df, n_chunks)
        return n_buff, table_idx, hogs[:n_buff], counts

    expected = run_reference(max_df)
    # k-mers with several LCA HOGs, and LCA HOGs that are not leaves
    assert np.max(np.diff(expected[1].astype(np.int64))) > 3
    assert not set(expected[2]) <= set(sa_mask)
    if max_df:
        assert np.any(run_reference(0)[3] != expected[3])
    for n_chunks in (1, 2, 3, 7, n_codes + 5):
        got = run(n_chunks)
        assert got[0] == expected[0]
        for g, e in zip(got[1:], expected[1:]):
            np.testing.assert_array_equal(g, e)


def test_hog_depths_and_lca():
    """depths and pairwise LCAs agree with the root-to-leaf paths"""
    from omamer.index import _hog_depths, _lca2

    rng = np.random.default_rng(3)
    parents, fams = _random_hogs(rng, 50)
    depth = _hog_depths(parents)
    paths = [list(get_root_leaf_offsets(h, parents)) for h in range(len(parents))]
    assert [len(p) - 1 for p in paths] == list(depth)
    for _ in range(2000):
        a, b = rng.integers(len(parents), size=2)
        if fams[a] != fams[b]:
            continue
        common = [x for x, y in zip(paths[a], paths[b]) if x == y]
        assert _lca2(a, b, parents, depth) == common[-1]
    # children listed before their parents
    rev = np.array([1, 2, 3, -1], dtype=np.int32)
    assert list(_hog_depths(rev)) == [3, 2, 1, 0]
    with pytest.raises(ValueError):
        _hog_depths(np.array([1, 0], dtype=np.int32))


def _random_hog_table(rng, n_fams=40, n_prots=600, n_tax=60):
    """
    HOG table with random trees and taxa, children and member proteins as
    mkdb stores them (offsets into children buffers, -1 without children)
    """
    tax_parents = np.array([-1] + [rng.integers(i) for i in range(1, n_tax)], dtype=np.int32)
    parents, _ = _random_hogs(rng, n_fams)
    n = len(parents)
    hog_tax = rng.integers(n_tax, size=n)
    prot_hog = rng.integers(n, size=n_prots)
    dt = [(c, np.int64) for c in ("TaxOff", "ParentOff", "ChildrenOff", "ChildrenNum", "ChildrenProtOff", "ChildrenProtNum")]
    tab = np.zeros(n, dtype=dt)
    tab["TaxOff"], tab["ParentOff"] = hog_tax, parents
    chog, cprot = [], []
    for h in range(n):
        ch = list(np.flatnonzero(parents == h))
        tab[h]["ChildrenOff"] = len(chog) if ch else -1
        tab[h]["ChildrenNum"] = len(ch)
        chog += ch
        cp = list(np.flatnonzero(prot_hog == h))
        tab[h]["ChildrenProtOff"] = len(cprot) if cp else -1
        tab[h]["ChildrenProtNum"] = len(cp)
        cprot += cp
    tax_tab = np.zeros(n_tax, dtype=[("ParentOff", np.int32)])
    tax_tab["ParentOff"] = tax_parents
    return tab, np.array(chog, dtype=np.int64), np.array(cprot, dtype=np.int64), tax_tab


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("workers", [1, 3])
def test_get_hog2taxa_matches_per_hog_taxa(seed, workers, monkeypatch):
    """get_hog2taxa gives the taxa of get_hog_taxa, in the same order, also
    from worker processes"""
    import omamer.hierarchy
    from omamer.hierarchy import get_hog2taxa, get_hog_taxa

    monkeypatch.setattr(omamer.hierarchy, "HOG2TAXA_TASK_HOGS", 7)

    rng = np.random.default_rng(seed)
    hog_tab, chog_buff, cprot_buff, tax_tab = _random_hog_table(rng)
    sp_tab = np.zeros(30, dtype=[("TaxOff", np.int64)])
    sp_tab["TaxOff"] = rng.integers(len(tax_tab), size=30)
    prot_sp_off = rng.integers(30, size=cprot_buff.max() + 1)

    idx, buff = [0], []
    for h in range(len(hog_tab)):
        taxa = get_hog_taxa(h, sp_tab, prot_sp_off, hog_tab, cprot_buff, tax_tab, chog_buff)
        buff.extend(taxa)
        idx.append(len(buff))
    got_idx, got_buff = get_hog2taxa(hog_tab, sp_tab, prot_sp_off, cprot_buff, tax_tab, chog_buff, workers)
    np.testing.assert_array_equal(got_idx, np.array(idx, dtype=np.uint32))
    np.testing.assert_array_equal(got_buff, np.array(buff, dtype=np.uint32))
    # set order is not sorted order for these taxa
    assert any(list(buff[a:b]) != sorted(buff[a:b]) for a, b in zip(idx[:-1], idx[1:]))


@pytest.mark.parametrize("seed", range(3))
def test_median_seq_lengths(seed):
    """median of the lengths of the proteins of a HOG and its descendants,
    truncated as the uint32 column does"""
    from omamer.database import _median_seq_lengths

    rng = np.random.default_rng(seed)
    hog_tab, chog_buff, cprot_buff, _ = _random_hog_table(rng)
    seq_lens = rng.integers(20, 3000, size=cprot_buff.max() + 1).astype(np.uint32)

    def members(h):
        s, m = hog_tab[h]["ChildrenProtOff"], hog_tab[h]["ChildrenProtNum"]
        out = list(cprot_buff[s : s + m])
        for c in np.flatnonzero(hog_tab["ParentOff"] == h):
            out += members(c)
        return out

    expected = np.zeros(len(hog_tab), dtype=np.uint32)
    for h in range(len(hog_tab)):
        m = members(h)
        if m:
            expected[h] = np.median(seq_lens[m])
    got = _median_seq_lengths(
        hog_tab["ParentOff"], hog_tab["ChildrenProtOff"], hog_tab["ChildrenProtNum"], cprot_buff, seq_lens
    )
    np.testing.assert_array_equal(got, expected)
    # HOGs without members (0) and many different medians
    assert np.any(expected == 0) and len(set(expected)) > 10


@pytest.mark.parametrize("block_bytes", [7, 64, 1 << 20])
@pytest.mark.parametrize("gap_bytes", [0, 3, 1 << 20])
def test_read_records(monkeypatch, block_bytes, gap_bytes):
    """The block reader gives the requested records, in the requested order,
    for any block and gap size"""
    import omamer.database as database

    rng = np.random.default_rng(block_bytes + gap_bytes)
    records = [bytes(rng.integers(65, 91, rng.integers(1, 30))) + b"\0" for _ in range(300)]
    buff = np.frombuffer(b"".join(records), dtype="S1")
    offsets = np.cumsum([0] + [len(r) for r in records[:-1]])
    lengths = np.array([len(r) for r in records])
    req = rng.permutation(len(records))[:150]
    monkeypatch.setattr(database, "READ_BLOCK_BYTES", block_bytes)
    monkeypatch.setattr(database, "READ_GAP_BYTES", gap_bytes)
    got = database.read_records(buff, offsets[req], lengths[req])
    assert got.dtype == np.dtype("S1")
    assert got.tobytes() == b"".join(records[i] for i in req)
    assert len(database.read_records(buff, [], [])) == 0


def test_read_slices_in_worker_processes(tmp_path, monkeypatch):
    """read_slices and read_records give the same data from worker processes
    as in this process, in the requested order; table fields are selected
    and byte-string fields cut (longer values become empty)"""
    import omamer.database as database

    rng = np.random.default_rng(4)
    buff = np.frombuffer(bytes(rng.integers(65, 91, 5000).astype(np.uint8)), dtype="S1")
    rows = np.zeros(300, dtype=[("Id", "S12"), ("Nr", np.uint32), ("Other", np.float64)])
    rows["Id"] = [b"HOG:%d" % i * (1 + i % 3) for i in range(300)]
    rows["Nr"] = np.arange(300)
    fn = str(tmp_path / "data.h5")
    with tables.open_file(fn, "w") as h:
        h.create_earray("/", "Buff", obj=buff, chunkshape=(64,), filters=tables.Filters(5, "zlib"))
        h.create_table("/", "Rows", obj=rows, chunkshape=(16,))
    ranges = [(int(a), int(a + rng.integers(0, 200))) for a in rng.integers(0, 4800, 25)]
    monkeypatch.setattr(database, "READ_BLOCK_BYTES", 300)
    with tables.open_file(fn) as h:
        for workers in (1, 3):
            got = list(database.read_slices(h.root.Buff, ranges, workers))
            assert [g.tobytes() for g in got] == [buff[a:b].tobytes() for a, b in ranges]
            got = list(database.read_slices(h.root.Rows, [(0, 100), (250, 300), (5, 6)], workers,
                                            fields=["Id", "Nr"], trim={"Id": 7}))
            for g, (a, b) in zip(got, [(0, 100), (250, 300), (5, 6)]):
                assert set(g) == {"Id", "Nr"} and g["Id"].dtype == np.dtype("S7")
                exp = [x if len(x) <= 7 else b"" for x in rows["Id"][a:b].tolist()]
                assert g["Id"].tolist() == exp
                np.testing.assert_array_equal(g["Nr"], rows["Nr"][a:b])
            # only the rows with selected (cut) ids
            sel = np.sort(np.array([b"HOG:3", b"HOG:5HOG", b"HOG:252", b"HOG:250", b"ZZZ"], dtype="S7"))
            got = list(database.read_slices(h.root.Rows, [(0, 100), (250, 300), (5, 6)], workers,
                                            fields=["Id", "Nr"], trim={"Id": 7}, select=("Id", sel)))
            for g, (a, b) in zip(got, [(0, 100), (250, 300), (5, 6)]):
                exp = [i for i in range(a, b) if len(rows["Id"][i]) <= 7 and rows["Id"][i] in sel.tolist()]
                assert g["Nr"].tolist() == exp and g["Id"].tolist() == rows["Id"][exp].tolist()
            assert [len(g["Nr"]) for g in got] == [1, 1, 0]
            offsets = rng.integers(0, 4900, 200)
            lengths = rng.integers(1, 100, 200)
            got = database.read_records(h.root.Buff, offsets, lengths, workers)
            assert got.tobytes() == b"".join(buff[o : o + n].tobytes() for o, n in zip(offsets, lengths))


@pytest.mark.parametrize("n_letters", [21, 13])
@pytest.mark.parametrize("n_chunks", [1, 3, 50])
def test_sort_kmers_matches_filtered_suffixarray(n_letters, n_chunks):
    """
    _sort_kmers gives the HOG mask of the filtered suffix array of the
    translated buffer, up to the order of the suffixes within a k-mer (by
    position): the same k-mers in the same order, each with the same HOGs,
    and the code offsets of these k-mers
    """
    pytest.importorskip("pydivsufsort")
    from _kmer_reference import filtered_suffixarray

    from omamer.alphabets import Alphabet, get_transform
    from omamer.index import _delimiters, _kmer_code, _sort_kmers

    alphabet = Alphabet(n=n_letters)
    k = 4
    rng = np.random.default_rng(n_letters + n_chunks)
    letters = list("ACDEFGHIKLMNPQRSTVWXY")
    # proteins of 0-40 letters (some shorter than k), a few letters each
    # (long k-mer runs), some repeated
    prots = ["".join(rng.choice(letters[: rng.integers(2, 21)], rng.integers(0, 40))) for _ in range(150)]
    prots += prots[:20]
    seq_buff = np.frombuffer("".join(p + " " for p in prots).encode(), dtype="S1")
    translated = alphabet.translate(seq_buff)
    n = len(prots)
    prot_hog = rng.integers(0, 30, n).astype(np.uint32)
    prot_sp = rng.integers(0, 5, n).astype(np.int32)
    sp_filter = np.array([False, True, False, False, False])

    exp_sa, exp_mask = filtered_suffixarray(seq_buff, translated, prot_hog, prot_sp, sp_filter, k)
    seq_u8 = seq_buff.view(np.uint8)
    prot_end = _delimiters(seq_u8, n)
    prot_start = np.zeros(n, dtype=np.int64)
    prot_start[1:] = prot_end[:-1] + 1
    trans = get_transform(k, alphabet.DIGITS_AA)
    hogs, code_off = _sort_kmers(
        seq_u8, prot_start, prot_end, ~sp_filter[prot_sp], prot_hog, k,
        trans, alphabet.DIGITS_AA_LOOKUP, len(alphabet.DIGITS_AA), n_chunks,
    )
    tr = translated.view(np.uint8)

    # the expected k-mers: code and HOGs by position
    expected = []
    for p, h in zip(exp_sa.tolist(), exp_mask.tolist()):
        kmer = tr[p : p + k].tobytes()
        if not expected or expected[-1][0] != kmer:
            expected.append((kmer, _kmer_code(seq_u8, p, k, trans, alphabet.DIGITS_AA_LOOKUP), []))
        expected[-1][2].append((p, h))
    expected = [(code, [h for _, h in sorted(x)]) for _, code, x in expected]

    assert len(code_off) == len(alphabet.DIGITS_AA) ** k + 1
    assert code_off[0] == 0 and np.all(np.diff(code_off) >= 0)
    assert len(hogs) == code_off[-1] == len(exp_sa) > 0
    got = [(c, hogs[code_off[c] : code_off[c + 1]].tolist()) for c in np.flatnonzero(np.diff(code_off))]
    assert got == expected



@pytest.mark.parametrize("seed", range(3))
def test_cumulate_counts_nfams_matches_reference(seed):
    """
    the HOG counts cumulated with a scratch array per family are those of
    the previous version (merge_search.cumulate_counts_1fam on all HOGs), on
    families laid out by level as mkdb stores them
    """
    from _kmer_reference import cumulate_counts_nfams as reference

    from omamer.index import cumulate_counts_nfams

    rng = np.random.default_rng(seed)
    parents, level_offsets, fam_level_off, fam_level_num = [], [0], [], []
    for f in range(60):
        fam_level_off.append(len(level_offsets) - 1)
        prev = []
        n_levels = rng.integers(1, 5)
        for lv in range(n_levels):
            cur = list(range(len(parents), len(parents) + (1 if lv == 0 else rng.integers(1, 5))))
            parents += [-1 if lv == 0 else int(rng.choice(prev)) for _ in cur]
            level_offsets.append(len(parents))
            prev = cur
        fam_level_num.append(n_levels)
    level_offsets.append(level_offsets[-1])
    parents = np.array(parents, dtype=np.int32)
    counts = rng.integers(0, 1000, len(parents)).astype(np.uint64)
    args = (
        counts, np.array(fam_level_off, dtype=np.uint32), np.array(fam_level_num, dtype=np.uint32),
        np.array(level_offsets, dtype=np.uint32), parents,
    )
    expected = reference(*args)
    np.testing.assert_array_equal(cumulate_counts_nfams(*args), expected)
    assert np.any(expected != counts)


_HOG_LEVEL_DTYPE = np.dtype(
    [("Fam", "<i4"), ("ID", "S255"), ("Level", "S255"), ("CompletenessScore", "<f4"),
     ("ImpliedLosses", "<i4"), ("NrMemberGenes", "<i4"), ("IsRoot", "?"), ("IdxPerLevelTable", "<i4")]
)


def _hog_level_rows(rows):
    out = np.zeros(len(rows), dtype=_HOG_LEVEL_DTYPE)
    for i, (fam, hog, level, comp, size) in enumerate(rows):
        out[i]["Fam"], out[i]["ID"], out[i]["Level"] = fam, hog, level
        out[i]["CompletenessScore"], out[i]["NrMemberGenes"] = comp, size
    return out


def test_select_oma_hogs_rules():
    """
    the selection rules: oldest in-scope taxon of a HOG, quality thresholds of
    the root-HOG (sub-HOGs of a failed root-HOG dropped), root-HOGs only at the
    root taxon without include_younger_fams, excluded families
    """
    from omamer.database import _select_oma_hog_rows

    tax2level = {b"R": 0, b"A": 1, b"B": 2}
    tab = _hog_level_rows([
        # family 1: root-HOG at R (out-of-scope level X ignored), sub-HOGs
        (1, b"H1", b"X", 0.9, 50), (1, b"H1", b"A", 0.9, 8), (1, b"H1", b"R", 0.9, 9),
        (1, b"H1.1a", b"B", 0.9, 3), (1, b"H1.1a", b"A", 0.8, 4),
        # family 2: fails the thresholds, its sub-HOG is dropped
        (2, b"H2", b"R", 0.1, 2), (2, b"H2.2a", b"A", 0.9, 9),
        # family 3: root-HOG at a younger taxon; only out-of-scope HOG H3b
        (3, b"H3", b"A", 0.9, 9), (3, b"H3b", b"X", 0.9, 9),
        # family 4: excluded
        (4, b"H4", b"R", 0.9, 9),
    ])

    def select(include_younger):
        sel = (tax2level, b"R", include_younger, 6, 0.5, "AND", {b"H4"})
        return _select_oma_hog_rows(tab, 0, len(tab), sel)

    fams, excluded = select(True)
    assert excluded == [b"H4"]
    assert [[(s, h, t, n) for s, h, t, n, _ in f] for f in fams] == [
        [(b"", b"H1", b"R", 9), (b".1a", b"H1.1a", b"A", 4)],
        [(b"", b"H3", b"A", 9)],
    ]
    fams, _ = select(False)
    assert [f[0][1] for f in fams] == [b"H1"]


@pytest.mark.parametrize("seed", range(3))
def test_select_oma_hogs_in_ranges(tmp_path, seed):
    """
    the HOGs selected in ranges of rows, from an array or an HDF5 table, are
    those selected at once: a family split by a range bound goes to the range
    it starts in
    """
    from omamer.database import _select_oma_hog_rows

    rng = np.random.default_rng(seed)
    taxa = [b"R", b"A", b"B", b"C", b"X"]
    tax2level = {b"R": 0, b"A": 1, b"B": 2, b"C": 2}
    rows = []
    for fam in rng.integers(1, 30, 40):
        roots = [b"F%d" % fam, b"F%dy" % fam]
        for _ in range(rng.integers(1, 12)):
            hog = roots[rng.integers(2)] + b"".join(b".%d" % x for x in rng.integers(0, 3, rng.integers(0, 3)))
            rows.append((fam, hog, taxa[rng.integers(len(taxa))], rng.random(), rng.integers(1, 12)))
    # unique (ID, Level) per family, as in OMA
    seen = set()
    rows = [r for r in rows if (r[0], r[1], r[2]) not in seen and not seen.add((r[0], r[1], r[2]))]
    tab = _hog_level_rows(rows)
    sel = (tax2level, b"R", True, 5, 0.5, "OR", set())
    expected = _select_oma_hog_rows(tab, 0, len(tab), sel)
    assert len(expected[0]) > 3

    with tables.open_file(str(tmp_path / "h.h5"), "w") as h:
        table = h.create_table("/", "HogLevel", obj=tab)
        for source in (tab, table):
            for size in (1, 2, 5, 17):
                got = [[], []]
                for lo in range(0, len(tab), size):
                    fams, excluded = _select_oma_hog_rows(source, lo, min(lo + size, len(tab)), sel)
                    got[0] += fams
                    got[1] += excluded
                assert tuple(got) == expected
