"""One GPU's prepared output and the exact native coordinator merge."""

import ctypes as c
from time import perf_counter_ns

import numpy as np

from .datasets import checksum
from .native import Group
from .prepared import Prepared

GROUPS = 4096
SYMBOLS = 65536


class Export:
    sum_bits = 48

    def __init__(self, tape, resident, packed, window=None):
        self.handle = c.c_void_p()
        self.lib = lib = tape.lib
        self.words = GROUPS if packed else GROUPS * 2
        self.packed = packed
        lib.prepare_host.argtypes = [c.c_void_p, c.c_bool, c.c_bool, c.POINTER(c.c_void_p)]
        lib.execute_prepared.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        lib.release_prepared.argtypes = [c.c_void_p]
        lib.release_prepared.restype = None
        self.merge_fn = lib.merge_host_ranks
        self.merge_fn.argtypes = [c.c_void_p, c.c_size_t, c.c_uint, c.c_uint, c.c_bool,
                                        c.POINTER(Group), c.c_size_t]
        if window is None:
            rc = lib.prepare_host(tape.handle, resident, packed, c.byref(self.handle))
        else:
            if packed or window not in ("pruned", "full", "window", "direct", "price", "fused"):
                raise ValueError("expected a dense time partition")
            lib.prepare_window.argtypes = [c.c_void_p, c.c_bool, c.c_bool, c.c_bool, c.c_bool,
                                            c.POINTER(c.c_void_p), c.POINTER(c.c_size_t), c.c_size_t]
            lengths = (c.c_size_t * 2)()
            rc = lib.prepare_window(tape.handle, resident, window != "full", window in ("direct", "fused"),
                                    window in ("price", "fused"),
                                    c.byref(self.handle), lengths, len(lengths))
            self.sizes = list(lengths)
        if rc:
            raise RuntimeError(lib.warpdb_error().decode())

    def close(self):
        self.lib.release_prepared(self.handle)
        self.handle = None

    def execute(self, out):
        if (out.dtype != np.uint64 or out.size != self.words or not out.flags.c_contiguous
                or not out.flags.writeable or not out.flags.aligned):
            raise ValueError("invalid rank output buffer")
        if self.lib.execute_prepared(self.handle, out.ctypes.data, out.nbytes) != GROUPS:
            raise RuntimeError(self.lib.warpdb_error().decode())

    def audit(self, expected):
        raw = np.empty(self.words, dtype=np.uint64)
        self.execute(raw)
        actual = np.stack((raw & ((1 << self.sum_bits) - 1), raw >> self.sum_bits)) if self.packed else raw.reshape(2, -1)
        if not np.array_equal(actual, expected):
            raise ValueError("shard differs from DuckDB")

    def merge(self, rows):
        if (rows.dtype != np.uint64 or rows.ndim != 2 or rows.shape[1] != self.words
                or not rows.flags.c_contiguous or not rows.flags.aligned):
            raise ValueError("invalid merge buffer")
        out = (Group * 10)()
        n = self.merge_fn(rows.ctypes.data, rows.size, len(rows), GROUPS, self.packed, out, 10)
        if n < 0:
            raise ValueError("invalid global reduction")
        return [(row.portfolio, row.turnover, row.matches) for row in out[:n]]


def prepare(stack, engine, data, rank):
    shard = data.shard(rank)
    local = data.local_totals(rank, packed=data.width > 1)
    digest = checksum(shard)
    plans, details = {}, {}
    tape = engine.bind_tape(shard, SYMBOLS, GROUPS)
    try:
        for placement in ("pinned", "resident"):
            resident = placement == "resident"
            for codec in (("single",) if data.width == 1 else ("dense", "packed")):
                start = perf_counter_ns()
                if codec == "single":
                    plan = Prepared(engine, "tape", shard, tape, resident, fast=True, grouped=resident)
                else:
                    plan = Export(tape, resident, codec == "packed")
                ms = (perf_counter_ns() - start) / 1e6
                stack.callback(plan.close)
                if codec == "single":
                    if plan.run() != data.answer:
                        raise ValueError("single-device baseline disagrees with DuckDB")
                else:
                    plan.audit(local)
                # Batch cases share allocations. Every execution still clears
                # and recomputes all aggregate state from the input columns.
                for count in ((1,) if codec == "dense" else (1, 8)):
                    name = f"{data.width}/{placement}/{codec}/{count}"
                    plans[name] = (plan, data.width, count)
                    details[name] = dict(setup_ms=ms, shard=digest)
    finally:
        tape.close()
    return plans, details
