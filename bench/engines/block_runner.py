"""Measure multi-block trade scans with and without a GPU-local reduction."""

import ctypes as c
from contextlib import ExitStack
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from .block_data import BLOCKS, GROUPS, block, combine
from .block_evidence import SCALE, digest, ownership, variants
from .certificate import Certificate
from .host_evidence import WIDTHS
from .host_plan import Export, SYMBOLS
from .host_runner import measure, serve
from .native import Native
from .window_evidence import BASE_BYTES, layouts, variants as window_variants


class Bank(Export):
    sum_bits = 45

    def __init__(self, parts, packed):
        self.lib = lib = parts[0].lib
        lib.prepare_blocks.argtypes = [c.POINTER(c.c_void_p), c.c_uint, c.c_bool, c.POINTER(c.c_void_p)]
        self.merge_fn = lib.merge_block_ranks
        self.merge_fn.argtypes = lib.merge_host_ranks.argtypes
        self.words = GROUPS if packed else GROUPS * 2
        self.packed = packed
        self.handle = c.c_void_p()
        handles = (c.c_void_p * len(parts))(*(p.handle.value for p in parts))
        if lib.prepare_blocks(handles, len(parts), packed, c.byref(self.handle)):
            raise RuntimeError(lib.warpdb_error().decode())


class Staged(Export):
    def __init__(self, parts):
        self.parts = parts
        self.lib = parts[0].lib
        self.merge_fn = self.lib.merge_host_ranks
        self.words, self.packed = GROUPS * 2, False
        self.rows = np.empty((len(parts), self.words), dtype=np.uint64)

    def execute(self, out):
        for part, row in zip(self.parts, self.rows):
            part.execute(row)
        # The full snapshot bound and per-block audits precede timing. This
        # host control exports every block, then combines all group slots.
        if len(self.parts) == 1:
            out[:] = self.rows[0]
        else:
            np.sum(self.rows, axis=0, out=out)


def register(stack, engine, rank, widths, seed, modes):
    sizes = {mode: [] for mode in modes}
    owned = {i for w in widths if rank < w for i in ownership(w, rank)}
    parts, costs, hashes, totals = {}, {}, [], []
    for index in range(BLOCKS):
        print(f"Rank {rank} verifying block {index}", flush=True)
        data = block(index, seed)
        hashes.append(data.checksum)
        totals.append(data.totals)
        if index in owned:
            tape = engine.bind_tape(data.tables, SYMBOLS, GROUPS)
            try:
                for mode in modes:
                    place, _, layout = mode.partition("-")
                    resident = place == "resident"
                    start = perf_counter_ns()
                    part = Export(tape, resident, False, None if layout in ("", "base") else layout)
                    costs[index, mode] = (perf_counter_ns() - start) / 1e6
                    stack.callback(part.close)
                    part.audit(data.totals)
                    if layout:
                        size = [BASE_BYTES[mode]] * 2 if layout == "base" else part.sizes
                        sizes[mode].append(size)
                    parts[index, mode] = part
            finally:
                tape.close()
        del data
    return parts, costs, hashes, totals, sizes


def run(rank, width, peers, seed, sweep, window=False, prices=False):
    modes = ("pinned", "resident")
    widths = [w for w in WIDTHS if w <= width]
    if sweep or window:
        widths = sorted({1, width})
    if window:
        modes = tuple(layouts(prices))
    cases, samples, plans, details = {}, [], {}, {}
    with ExitStack() as stack:
        parts, costs, hashes, totals, sizes = register(stack, Native(), rank, widths, seed, modes)
        data = SimpleNamespace(checksum=digest(hashes), answer=combine(totals)[0])
        for w in widths:
            if rank >= w:
                continue
            ids = ownership(w, rank)
            expected = combine([totals[i] for i in ids])[1]
            for mode in modes:
                inputs = [parts[i, mode] for i in ids]
                cache = {}
                configs = window_variants(w, mode) if window else variants(w, True, True, mode if sweep else None)
                for codec, batch in configs:
                    # Overlap changes coordinator scheduling alone. Reuse the
                    # exact same prepared reduction and worker-side codecs.
                    kind = {"stream": "packed", "stream-cert": "cert"}.get(codec, codec)
                    if kind == "cert" and kind not in cache:
                        # The same checked packed GPU plan supplies both paths.
                        # Only the CPU summary and the reply differ.
                        full, cost = cache["packed"]
                        start = perf_counter_ns()
                        plan = Certificate(full)
                        cache[kind] = plan, cost + (perf_counter_ns() - start)/1e6
                    if kind not in cache:
                        start = perf_counter_ns()
                        if kind == "cpu":
                            plan = Staged(inputs)
                        else:
                            plan = Bank(inputs, kind == "packed")
                            stack.callback(plan.close)
                        cost = (perf_counter_ns() - start)/1e6 + sum(costs[i, mode] for i in ids)
                        plan.audit(expected)
                        cache[kind] = plan, cost
                    plan, cost = cache[kind]
                    name = f"{w}/{mode}/{codec}/{batch}"
                    plans[name] = (plan, w, batch)
                    details[name] = dict(setup_ms=cost, shard=digest([hashes[i] for i in ids]))
        if rank:
            peers[0].publish(dict(checksum=data.checksum, plans=details))
            serve(peers[0], plans)
        else:
            measure(SCALE, data, peers, plans, details, cases, samples)
            for key, case in cases.items():
                case["blocks"] = hashes
                if window:
                    case["sizes"] = sizes[key.split("/")[2]]
    return cases, samples
