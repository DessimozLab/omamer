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

Masking of low-complexity and tandem-repeat regions of the query sequences.

Masked residues are replaced by X, so that every k-mer that overlaps them is
skipped by the search and does not count towards n (`search_seq_kmers`). The
k-mers of such regions are shared with many unrelated families and are not
independent evidence; counting them is the main source of the false
placements at low false-positive rates (third statistical audit, 2026-11).

Two maskers, applied in this order:
- tantan (Frith 2011), through pytantan, with the protein defaults of the
  tantan program (`tantan -p`): tandem repeats of units of any length;
- an entropy window: every residue of a window of 12 residues whose Shannon
  entropy is at most 2.2 bits (the trigger of SEG's default) is masked. The
  window counts X as a letter, so it is applied after tantan as a filter on
  its output.
"""
import math

import numba
import numpy as np

SEQ_MASKS = ("tantan+seg", "tantan", "seg", "none")
ENTROPY_WINDOW = 12
ENTROPY_MAX_BITS = 2.2


@numba.njit(cache=True, nogil=True)
def _entropy_mask(s, window, max_bits, x):
    """masks, in place, every window of `window` bytes of s whose Shannon
    entropy (bits) is <= max_bits"""
    n = s.shape[0]
    if n < window:
        return
    counts = np.zeros(256, dtype=np.int64)
    for i in range(window):
        counts[s[i]] += 1
    mask = np.zeros(n, dtype=np.bool_)
    for i in range(n - window + 1):
        if i > 0:
            counts[s[i - 1]] -= 1
            counts[s[i + window - 1]] += 1
        h = 0.0
        for j in range(i, i + window):
            # each distinct letter once: at its first position in the window
            c = s[j]
            first = True
            for t in range(i, j):
                if s[t] == c:
                    first = False
                    break
            if first:
                p = counts[c] / window
                h -= p * math.log2(p)
        if h <= max_bits:
            mask[i:i + window] = True
    for i in range(n):
        if mask[i]:
            s[i] = x


def entropy_mask(seq, window=ENTROPY_WINDOW, max_bits=ENTROPY_MAX_BITS):
    """seq with every residue of a low-entropy window replaced by X"""
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    _entropy_mask(b, window, max_bits, np.uint8(ord("X")))
    return b.tobytes().decode("ascii")


class QueryMasker(object):
    """masks query sequences with one of SEQ_MASKS"""

    def __init__(self, method="tantan+seg"):
        if method not in SEQ_MASKS:
            raise ValueError(
                "seq_mask must be one of {}, got {!r}".format(", ".join(SEQ_MASKS), method)
            )
        self.method = method
        self._tantan = None
        if "tantan" in method:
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
