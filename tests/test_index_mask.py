"""
Masking of the indexed sequences (mkdb --seq_mask): the sequence buffer is
masked as the queries are, the k-mers with masked residues are left out of the
index, and the masking is recorded in the database and imposed at search.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest
import tables

from omamer.database import Database
from omamer.index import _kmer_code
from omamer.main import main
from omamer.merge_search import MergeSearch
from omamer.query_mask import MASK_ATTRS, QueryMasker

SPECIES = ["A", "B", "C"]
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
POLY_Q = "Q" * 20
K = 3


def _protein_id(fam, sp):
    return "P{}_{}".format(fam, sp)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """two families of three species; the proteins of family 0 have a poly-Q"""
    path = tmp_path_factory.mktemp("index_mask")
    rng = np.random.default_rng(5)

    genes = {}
    species_xml = []
    for i, sp in enumerate(SPECIES):
        rows = []
        for fam in range(2):
            gene_id = 1 + i * 2 + fam
            genes[(fam, sp)] = gene_id
            rows.append('<gene id="{}" protId="{}"/>'.format(gene_id, _protein_id(fam, sp)))
        species_xml.append(
            '<species name="{}" NCBITaxId="{}"><database name="db" version="1">'
            "<genes>{}</genes></database></species>".format(sp, i + 1, "".join(rows))
        )
    groups = [
        '<orthologGroup id="{}"><property name="TaxRange" value="R"/>'
        '<geneRef id="{}"/><geneRef id="{}"/><geneRef id="{}"/></orthologGroup>'.format(
            fam + 1, *(genes[(fam, sp)] for sp in SPECIES)
        )
        for fam in range(2)
    ]
    (path / "hogs.orthoxml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<orthoXML xmlns="http://orthoXML.org/2011/" origin="test" '
        'originVersion="1" version="0.3">{}<groups>{}</groups></orthoXML>'.format(
            "".join(species_xml), "".join(groups)
        )
    )
    (path / "speciestree.nwk").write_text("((A,B)AB,C)R;\n")

    seqs = {}
    for sp in SPECIES:
        with open(path / "{}.fa".format(sp), "w") as fp:
            for fam in range(2):
                seq = "".join(rng.choice(list(AMINO_ACIDS), 60))
                if fam == 0:
                    seq = seq[:30] + POLY_Q + seq[30:]
                seqs[_protein_id(fam, sp)] = seq
                fp.write(">{}\n{}\n".format(_protein_id(fam, sp), seq))
    return path, seqs


def _mkdb(db_path, dataset, *options):
    path = dataset[0]
    argv = [
        "omamer", "mkdb", "--db", str(db_path), "--log_level", "warning",
        "--orthoxml", str(path / "hogs.orthoxml"),
        "--species_tree", str(path / "speciestree.nwk"),
        "--sequences", *[str(path / "{}.fa".format(sp)) for sp in SPECIES],
        "--min_fam_size", "1",
        "--k", str(K),
        *options,
    ]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sys, "argv", argv)
        main()


def _table_has(db, kmer):
    code = _kmer_code(
        np.frombuffer(kmer.encode("ascii"), dtype=np.uint8), 0, K,
        _trans(db), db.ki.alphabet.DIGITS_AA_LOOKUP,
    )
    idx = db._db_Index_TableIndex
    return idx[code + 1] > idx[code]


def _trans(db):
    from omamer.alphabets import get_transform

    return get_transform(K, db.ki.alphabet.DIGITS_AA)


@pytest.mark.parametrize("method", ["seg", "tantan", "tantan+seg"])
def test_mask_buffer_masks_like_the_queries(method):
    if "tantan" in method:
        pytest.importorskip("pytantan")
    rng = np.random.default_rng(1)
    seqs = [
        "".join(rng.choice(list(AMINO_ACIDS), int(n)))
        for n in rng.integers(5, 200, size=40)
    ]
    seqs[3] = seqs[3][:10] + "PEGSWTRANDY" * 6 + seqs[3][10:]
    seqs[7] = seqs[7][:5] + POLY_Q + "XX" + seqs[7][5:]
    keep = np.ones(len(seqs), dtype=bool)
    keep[7] = False
    buff = np.frombuffer(" ".join(seqs).encode("ascii") + b" ", dtype=np.uint8).copy()
    ends = np.cumsum([len(s) + 1 for s in seqs]) - 1
    starts = np.r_[0, ends[:-1] + 1]

    masker = QueryMasker(method)
    n_masked = masker.mask_buffer(buff, starts, ends, keep, workers=3)
    got = buff.tobytes().decode("ascii").split(" ")[:-1]
    want = [masker(s) if k else s for s, k in zip(seqs, keep)]
    assert got == want
    assert n_masked == sum(w.count("X") - s.count("X") for s, w in zip(seqs, want))
    assert n_masked > 0


def test_tantan_chunks_in_worker_processes(monkeypatch):
    pytest.importorskip("pytantan")
    import omamer.query_mask as query_mask

    rng = np.random.default_rng(2)
    seqs = [
        "".join(rng.choice(list(AMINO_ACIDS), int(n))) + "PEGSWTRANDY" * 4
        for n in rng.integers(5, 200, size=60)
    ]
    keep = rng.random(len(seqs)) < 0.8
    buff = np.frombuffer(" ".join(seqs).encode("ascii") + b" ", dtype=np.uint8).copy()
    ends = np.cumsum([len(s) + 1 for s in seqs]) - 1
    starts = np.r_[0, ends[:-1] + 1]

    monkeypatch.setattr(query_mask, "TANTAN_CHUNK", 1000)
    masker = QueryMasker("tantan")
    masker.mask_buffer(buff, starts, ends, keep, workers=2)
    got = buff.tobytes().decode("ascii").split(" ")[:-1]
    assert got == [masker(s) if k else s for s, k in zip(seqs, keep)]


def test_masker_record_round_trip(tmp_path):
    masker = QueryMasker("seg", window=10, trigger_bits=2.0, extension_bits=2.4)
    with tables.open_file(str(tmp_path / "a.h5"), "w") as h5:
        group = h5.create_group("/", "Index")
        assert QueryMasker.from_index_attrs(group._v_attrs) is None
        for name, value in masker.index_attrs().items():
            group._f_setattr(name, value)
        stored = QueryMasker.from_index_attrs(group._v_attrs)
    assert stored == masker
    assert stored.window == 10 and stored.extension_bits == 2.4
    assert stored != QueryMasker("seg")


def test_unmasked_build_records_none(dataset, tmp_path):
    db_path = tmp_path / "none.h5"
    _mkdb(db_path, dataset)
    with Database(str(db_path)) as db:
        attrs = db.db.root.Index._v_attrs
        assert attrs.seq_mask == "none"
        assert _table_has(db, "QQQ")
        assert MergeSearch(db.ki).query_masker().method == "none"


def test_masked_build(dataset, tmp_path):
    db_path = tmp_path / "seg.h5"
    _mkdb(db_path, dataset, "--seq_mask", "seg")
    with Database(str(db_path)) as db:
        attrs = db.db.root.Index._v_attrs
        assert {name: getattr(attrs, name) for name in MASK_ATTRS.values()} == (
            QueryMasker("seg").index_attrs()
        )
        # the poly-Q is masked and no k-mer with X is indexed
        assert not _table_has(db, "QQQ")
        assert not _table_has(db, "QQX")
        assert not _table_has(db, "XXX")
        # the k-mers outside the masked region are kept
        seq = dataset[1][_protein_id(0, "A")]
        masked = QueryMasker("seg")(seq)
        assert masked != seq
        assert all(
            _table_has(db, masked[i:i + K])
            for i in range(len(masked) - K + 1)
            if "X" not in masked[i:i + K]
        )


def test_search_imposes_the_masking_of_the_database(dataset, tmp_path):
    db_path = tmp_path / "seg.h5"
    _mkdb(db_path, dataset, "--seq_mask", "seg")
    query = dataset[1][_protein_id(0, "B")]
    with Database(str(db_path)) as db:
        ms = MergeSearch(db.ki)
        assert ms.query_masker() == QueryMasker("seg")
        assert ms.query_masker("seg") is ms.index_masker
        with pytest.raises(ValueError, match="masked with 'seg'"):
            ms.merge_search(seqs=[query], ids=["q"], seq_mask="none")
        df = ms.merge_search(seqs=[query], ids=["q"], alpha=1.0)
    assert list(df["hogid"]) == ["HOG:0000001"]


def test_database_without_record_masks_the_queries_only(dataset, tmp_path):
    db_path = tmp_path / "legacy.h5"
    _mkdb(db_path, dataset)
    with tables.open_file(str(db_path), "a") as h5:
        for name in MASK_ATTRS.values():
            h5.root.Index._v_attrs.__delattr__(name)
    with Database(str(db_path)) as db:
        ms = MergeSearch(db.ki)
        assert ms.index_masker is None
        assert ms.query_masker().method == "none"
        assert ms.query_masker("seg").method == "seg"
