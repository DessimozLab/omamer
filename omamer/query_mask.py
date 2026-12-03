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

# tantan masks the positions whose repeat probability is above this threshold
TANTAN_THRESHOLD = 0.5
# residues per chunk of the sequence buffer masked by a tantan worker process
TANTAN_CHUNK = 1 << 22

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

    # set up: the count of each letter in the window, and the number of
    # letters with each count; the entropy is a sum over the counts 1..window
    # (the window entropies of the defaults are >= 0.011 bits from the
    # thresholds, far above the rounding errors of any summation order)
    counts = np.zeros(256, dtype=np.int64)
    n_letters = np.zeros(window + 1, dtype=np.int64)
    term = np.zeros(window + 1, dtype=np.float64)
    for j in range(1, window + 1):
        term[j] = -(j / window) * math.log2(j / window)
    for i in range(window):
        counts[s[i]] += 1
    for c in range(256):
        n_letters[counts[c]] += 1

    mask = np.zeros(n, dtype=np.bool_)
    start = -1
    triggered = False

    for i in range(n - window + 1):
        if i > 0:
            a = s[i - 1]
            n_letters[counts[a]] -= 1
            counts[a] -= 1
            n_letters[counts[a]] += 1
            b = s[i + window - 1]
            n_letters[counts[b]] -= 1
            counts[b] += 1
            n_letters[counts[b]] += 1

        # compute window entropy
        h = 0.0
        for j in range(1, window + 1):
            if n_letters[j] > 0:
                h += n_letters[j] * term[j]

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


@numba.njit(parallel=True, nogil=True, cache=True)
def _entropy_mask_buffer(seq_u8, prot_start, prot_end, keep_prot, window, trigger_bits, extension_bits, x):
    """_entropy_mask of each kept protein of the buffer, in place"""
    for i in numba.prange(prot_start.shape[0]):
        if keep_prot[i]:
            _entropy_mask(
                seq_u8[prot_start[i]:prot_end[i]], window, trigger_bits, extension_bits, x
            )


def entropy_mask(seq,
                 window=ENTROPY_WINDOW,
                 trigger_bits=ENTROPY_TRIGGER_BITS,
                 extension_bits=ENTROPY_EXTENSION_BITS):
    """seq with every residue of a low-entropy window replaced by X"""
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    _entropy_mask(b, window, trigger_bits, extension_bits, np.uint8(ord("X")))
    return b.tobytes().decode("ascii")


# the /Index attributes that record the masking of the indexed sequences
MASK_ATTRS = {
    "method": "seq_mask",
    "window": "seq_mask_entropy_window",
    "trigger_bits": "seq_mask_entropy_trigger_bits",
    "extension_bits": "seq_mask_entropy_extension_bits",
    "tantan_threshold": "seq_mask_tantan_threshold",
}


class QueryMasker(object):
    """
    Masks protein sequences with one of SEQ_MASKS: the queries at search
    and, with `mask_buffer`, the sequences of the index, so that the k-mers
    of both come from the same filtering
    """

    def __init__(
        self,
        method=DEFAULT_METHOD,
        window=ENTROPY_WINDOW,
        trigger_bits=ENTROPY_TRIGGER_BITS,
        extension_bits=ENTROPY_EXTENSION_BITS,
        tantan_threshold=TANTAN_THRESHOLD,
    ):
        # (the attributes read from a database are numpy scalars)
        method = str(method)
        if method not in SEQ_MASKS:
            raise ValueError(
                "seq_mask must be one of {}, got {!r}".format(", ".join(SEQ_MASKS), method)
            )
        self.method = method
        self.window = int(window)
        self.trigger_bits = float(trigger_bits)
        self.extension_bits = float(extension_bits)
        self.tantan_threshold = float(tantan_threshold)
        self._tantan = None

        if "tantan" in method:
            self._init_tantan(method)

    @classmethod
    def from_index_attrs(cls, index_attrs):
        """
        The masker recorded in the /Index attributes by `index_attrs`, or
        None for a database built without this record (before 2.3.0)
        """
        names = index_attrs._f_list()
        if MASK_ATTRS["method"] not in names:
            return None
        return cls(**{
            key: getattr(index_attrs, name)
            for (key, name) in MASK_ATTRS.items()
            if name in names
        })

    def index_attrs(self):
        """the /Index attributes that record this masker"""
        return {
            name: getattr(self, key) for (key, name) in MASK_ATTRS.items()
        }

    def __eq__(self, other):
        return (
            isinstance(other, QueryMasker)
            and self.index_attrs() == other.index_attrs()
        )

    def __repr__(self):
        if self.method == "none":
            return "none"
        params = []
        if "tantan" in self.method:
            params.append("tantan threshold {:g}".format(self.tantan_threshold))
        if self.method.endswith("seg"):
            params.append(
                "entropy window {}, trigger {:g} bits, extension {:g} bits".format(
                    self.window, self.trigger_bits, self.extension_bits
                )
            )
        return "{} ({})".format(self.method, "; ".join(params))

    def _new_tantan(self):
        import pytantan

        return pytantan.RepeatFinder(
            pytantan.default_scoring_matrix(True), protein=True
        )

    def _init_tantan(self, method):
        try:
            import pytantan  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "seq_mask {!r} needs the pytantan package".format(method)
            ) from e
        self._tantan = self._new_tantan()

    def __call__(self, seq):
        if self._tantan is not None:
            seq = self._tantan.mask_repeats(
                seq, threshold=self.tantan_threshold, mask="X"
            )

        if self.method.endswith("seg"):
            seq = entropy_mask(
                seq, self.window, self.trigger_bits, self.extension_bits
            )

        return seq

    def mask_all(self, seqs):
        if self.method == "none":
            return list(seqs)
        return [self(s) for s in seqs]

    def _tantan_buffer(self, seq_u8, prot_start, prot_end, keep_prot, workers):
        """
        tantan on the kept proteins of the buffer, in place, by chunks of
        consecutive proteins of about TANTAN_CHUNK residues; in worker
        processes, as the Python calls around pytantan hold the GIL (threads
        do not scale)
        """
        n = prot_start.shape[0]
        if n == 0:
            return
        n_chunks = max(1, min(n, int(prot_end[-1] - prot_start[0]) // TANTAN_CHUNK + 1))
        bounds = np.unique(
            np.searchsorted(
                prot_end, np.linspace(prot_start[0], prot_end[-1], n_chunks + 1)[1:-1]
            )
        )
        bounds = np.r_[0, bounds[(bounds > 0) & (bounds < n)], n]

        def chunk(c):
            (i, j) = (bounds[c], bounds[c + 1])
            (a, b) = (prot_start[i], prot_end[j - 1])
            return (
                (a, b),
                (seq_u8[a:b].tobytes(), prot_start[i:j] - a, prot_end[i:j] - a,
                 keep_prot[i:j], self.tantan_threshold),
            )

        workers = max(1, int(workers))
        if workers == 1 or len(bounds) <= 2:
            for c in range(len(bounds) - 1):
                ((a, b), args) = chunk(c)
                seq_u8[a:b] = np.frombuffer(_tantan_chunk(*args), dtype=np.uint8)
            return

        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # spawn: the parent runs numba and OpenMP threads, which do not
        # survive a fork; at most 2 x workers chunks in flight
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pending = []
            for c in range(len(bounds) - 1):
                ((a, b), args) = chunk(c)
                pending.append(((a, b), pool.submit(_tantan_chunk, *args)))
                if len(pending) >= 2 * workers:
                    ((a, b), f) = pending.pop(0)
                    seq_u8[a:b] = np.frombuffer(f.result(), dtype=np.uint8)
            for ((a, b), f) in pending:
                seq_u8[a:b] = np.frombuffer(f.result(), dtype=np.uint8)

    def mask_buffer(self, seq_u8, prot_start, prot_end, keep_prot, workers=1):
        """
        Mask the kept proteins of a sequence buffer in place, as `__call__`
        masks one sequence: protein i is seq_u8[prot_start[i]:prot_end[i]].
        Returns the number of masked residues (X after masking, minus X
        before).
        """
        if self.method == "none":
            return 0
        x = np.uint8(ord("X"))
        n_x = _count_x(seq_u8, prot_start, prot_end, keep_prot, x)

        if self._tantan is not None:
            self._tantan_buffer(seq_u8, prot_start, prot_end, keep_prot, workers)

        if self.method.endswith("seg"):
            _entropy_mask_buffer(
                seq_u8, prot_start, prot_end, keep_prot,
                self.window, self.trigger_bits, self.extension_bits, x,
            )

        return _count_x(seq_u8, prot_start, prot_end, keep_prot, x) - n_x


# the repeat finder of a _tantan_chunk worker process
_TANTAN = None


def _tantan_chunk(buff, starts, ends, keep, threshold):
    """tantan on the kept proteins of a chunk of the sequence buffer: the masked chunk"""
    global _TANTAN
    if _TANTAN is None:
        import pytantan

        _TANTAN = pytantan.RepeatFinder(
            pytantan.default_scoring_matrix(True), protein=True
        )
    out = bytearray(buff)
    for (a, b, k) in zip(starts.tolist(), ends.tolist(), keep.tolist()):
        if k:
            out[a:b] = _TANTAN.mask_repeats(
                buff[a:b], threshold=threshold, mask="X"
            ).encode("ascii")
    return bytes(out)


@numba.njit(parallel=True, cache=True)
def _count_x(seq_u8, prot_start, prot_end, keep_prot, x):
    n = 0
    for i in numba.prange(prot_start.shape[0]):
        if keep_prot[i]:
            for p in range(prot_start[i], prot_end[i]):
                if seq_u8[p] == x:
                    n += 1
    return n
