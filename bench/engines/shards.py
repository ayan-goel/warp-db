"""Prepared rank outputs retain every portfolio for the global merge."""

import ctypes as c
from time import perf_counter_ns

import numpy as np

from .partials import pack


class Shard:
    def __init__(self, tape, device, groups, resident):
        lib = self.lib = tape.lib
        self.handle = c.c_void_p()
        self.groups = groups
        lib.prepare_shard.argtypes = [c.c_void_p, c.c_bool, c.c_int, c.POINTER(c.c_void_p)]
        lib.execute_prepared.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        lib.release_prepared.argtypes = [c.c_void_p]
        lib.release_prepared.restype = None
        if lib.prepare_shard(tape.handle, resident, device, c.byref(self.handle)):
            raise RuntimeError(lib.warpdb_error().decode())

    def run(self):
        # The device stores all sums followed by all counts. A transposed
        # view preserves the coordinator's existing two-column interface.
        data = np.empty((2, self.groups), dtype=np.int64)
        n = self.lib.execute_prepared(self.handle, data.ctypes.data, data.nbytes)
        if n != self.groups:
            raise RuntimeError(self.lib.warpdb_error().decode())
        return data.T, int(np.count_nonzero(data[1]))

    def close(self):
        if self.handle:
            self.lib.release_prepared(self.handle)
            self.handle = None


def prepare(stack, handle, rank, groups):
    raw, n = handle.run_buffer(groups, rank, True)
    expected = pack(raw, n, groups)
    plans, costs = {}, {}
    for key in ("pinned", "resident"):
        start = perf_counter_ns()
        plan = Shard(handle, rank, groups, key == "resident")
        costs[key] = (perf_counter_ns() - start) / 1e6
        stack.callback(plan.close)
        # Validate the full partial array before benchmarking. Comparing
        # only the final ten rows can conceal an incorrect local count.
        actual, count = plan.run()
        if n != count or not np.array_equal(actual, expected):
            raise ValueError("rank totals differ from the original sorted groups")
        plans[key] = plan
    return plans, costs
