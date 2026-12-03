import math
from collections import Counter

import pytest

from omamer.query_mask import QueryMasker, entropy_mask


def _entropy_mask_reference(s, trigger=2.2, extension=2.5, w=12):
    """
    runs of consecutive windows with entropy <= extension are masked whole
    if one of their windows has entropy <= trigger
    """
    def h(i):
        c = Counter(s[i:i + w])
        return -sum(v / w * math.log2(v / w) for v in c.values())

    out = list(s)
    runs, run = [], []
    for i in range(len(s) - w + 1):
        if h(i) <= extension:
            run.append(i)
        else:
            runs.append(run)
            run = []
    runs.append(run)
    for run in runs:
        if run and any(h(i) <= trigger for i in run):
            out[run[0]:run[-1] + w] = "X" * (run[-1] + w - run[0])
    return "".join(out)


@pytest.mark.parametrize(
    "seq",
    [
        "MKTAYIAKQRQISFVKSHFSRQ",
        "MSTNPKPQQQQQQQQQQQQQQRKTKRNTNRR",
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
