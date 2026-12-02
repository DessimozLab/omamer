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

import math

import numba
import numpy as np

SEQ_MASKS = ("tantan+seg", "tantan", "seg", "none")
DEFAULT_METHOD = "none"

# Parameters for the SEG algorithm from the literature.
# For details, see: https://doi.org/10.1038/s41598-023-50991-8
ENTROPY_WINDOW = 12
ENTROPY_TRIGGER_BITS = 2.2
ENTROPY_EXTENSION_BITS = 2.5


@numba.njit(cache=True, nogil=True)
def _entropy_mask(s, window, trigger_bits, extension_bits, x):
    """
    SEG-like algorithm to mask low complexity regions.

    Threshold 1: Masks every window of `window` bytes of s whose
    Shannon entropy (bits) is <= trigger_bits.

    Threshold 2: Additionally masks adjacent windows if their
    entropy <= extension_bits.
    """
    n = s.shape[0]
    if n < window:
        return

    # set up
    counts = np.zeros(256, dtype=np.int64)
    for i in range(window):
        counts[s[i]] += 1

    mask = np.zeros(n, dtype=np.bool_)
    start = -1
    triggered = False

    for i in range(n - window + 1):
        if i > 0:
            counts[s[i - 1]] -= 1
            counts[s[i + window - 1]] += 1
        h = 0.0

        # compute window entropy
        for c in range(256):
            if counts[c] > 0:
                p = counts[c] / window
                h -= p * math.log2(p)

        if h <= extension_bits:
            # Start or continue a candidate region
            if start == -1:
                start = i

            if h <= trigger_bits:
                triggered = True

        elif start != -1:
            # End of a candidate region
            if triggered:
                mask[start:i + window - 1] = True

            start = -1
            triggered = False

    # Handle a region reaching the end of the sequence
    if start != -1 and triggered:
        mask[start:n] = True

    for i in range(n):
        if mask[i]:
            s[i] = x


def entropy_mask(seq,
                 window=ENTROPY_WINDOW,
                 trigger_bits=ENTROPY_TRIGGER_BITS,
                 extension_bits=ENTROPY_EXTENSION_BITS):
    """seq with every residue of a low-entropy window replaced by X"""
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    _entropy_mask(b, window, trigger_bits, extension_bits, np.uint8(ord("X")))
    return b.tobytes().decode("ascii")


class QueryMasker(object):
    """Masks query sequences with one of SEQ_MASKS"""

    def __init__(self, method=DEFAULT_METHOD):
        if method not in SEQ_MASKS:
            raise ValueError(
                "seq_mask must be one of {}, got {!r}".format(", ".join(SEQ_MASKS), method)
            )
        self.method = method
        self._tantan = None

        if "tantan" in method:
            self._init_tantan(method)

    def _init_tantan(self, method):
        try:
            import pytantan
        except ImportError as e:
            raise ImportError(
                "seq_mask {!r} needs the pytantan package".format(method)
            ) from e
        self._tantan = pytantan.RepeatFinder(
            pytantan.default_scoring_matrix(True), protein=True
        )

    def __call__(self, seq):
        if self._tantan is not None:
            seq = self._tantan.mask_repeats(seq, mask="X")

        if self.method.endswith("seg"):
            seq = entropy_mask(seq)

        return seq

    def mask_all(self, seqs):
        if self.method == "none":
            return list(seqs)
        return [self(s) for s in seqs]
