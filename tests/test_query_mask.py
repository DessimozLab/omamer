import math
from collections import Counter

import pytest

from omamer.query_mask import QueryMasker, entropy_mask, ENTROPY_EXTENSION_BITS


def _entropy_mask_reference(s, k=ENTROPY_EXTENSION_BITS, w=12):
    out = list(s)
    for i in range(len(s) - w + 1):
        c = Counter(s[i:i + w])
        if -sum(v / w * math.log2(v / w) for v in c.values()) <= k:
            out[i:i + w] = "X" * w
    return "".join(out)


@pytest.mark.parametrize(
    "seq",
    [
        "MKTAYIAKQRQISFVKSHFSRQ",
        "MSTNPKPYIAKQQQQQQQQQQQQQQQRKTKRNTNSHFSRRR",
        "ACDEFGHIKLMNPQRSTVWY" * 2,
        "MKAAAAAAAAGGGGPLW",
        "SHORT",
    ],
)
def test_entropy_mask_matches_reference(seq):
    assert entropy_mask(seq) == _entropy_mask_reference(seq)


def test_entropy_mask_keeps_complex_sequence():
    seq = "ACDEFGHIKLMNPQRSTVWY"
    assert entropy_mask(seq) == seq


def test_entropy_mask_masks_poly_q():
    masked = entropy_mask("MSTNPKPQQQQQQQQQQQQQQRKTKRNTNRR")
    assert "QQQQQQQQQQQQQQ" not in masked
    assert masked.count("X") >= 14


def test_tantan_masks_tandem_repeat():
    pytest.importorskip("pytantan")
    seq = "MKLV" + "PEGSWTRANDY" * 6 + "LKEFGHIACDQ"
    masked = QueryMasker("tantan")(seq)
    assert len(masked) == len(seq)
    assert masked.count("X") > 30


def test_none_and_bad_method():
    assert QueryMasker("none").mask_all(["AAAAAAAAAAAAAAAA"]) == ["AAAAAAAAAAAAAAAA"]
    with pytest.raises(ValueError):
        QueryMasker("dust")
