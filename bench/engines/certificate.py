"""Bounds-checked partial replies for the distributed block experiment."""

import ctypes as c

import numpy as np

from .native import Group


class Certificate:
    # The mask identifies the 1,024 complete partials. One word bounds
    # every missing contribution from this rank, including ties.
    words = 64 + 1 + 1024

    def __init__(self, packed):
        self.full = packed
        self.raw = np.empty(packed.words, dtype=np.uint64)
        lib = packed.lib
        self.summarize = lib.summarize_rank
        self.summarize.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
        self.certify = lib.certify_ranks
        self.certify.argtypes = [c.c_void_p, c.c_size_t, c.c_uint, c.POINTER(Group), c.c_size_t]

    def execute(self, out):
        if (out.dtype != np.uint64 or out.size != self.words or not out.flags.c_contiguous
                or not out.flags.writeable or not out.flags.aligned):
            raise ValueError("invalid certificate buffer")
        self.full.execute(self.raw)
        if self.summarize(self.raw.ctypes.data, self.raw.size, out.ctypes.data, out.size) != self.words:
            raise ValueError("invalid packed contribution")

    def merge(self, rows):
        if (rows.dtype != np.uint64 or rows.ndim != 2 or rows.shape[1] != self.words
                or not rows.flags.c_contiguous or not rows.flags.aligned):
            raise ValueError("invalid certificate batch")
        out = (Group * 10)()
        n = self.certify(rows.ctypes.data, rows.size, len(rows), out, 10)
        # Only mathematical uncertainty permits a second request. Invalid
        # certificates must abort the session, even on a trusted link.
        if n == 0:
            return None
        if n != 10:
            raise ValueError("invalid rank certificate")
        return [(row.portfolio, row.turnover, row.matches) for row in out]
