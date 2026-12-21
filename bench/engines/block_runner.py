"""Measure multi-block trade scans with and without a GPU-local reduction."""

import ctypes as c
from contextlib import ExitStack
import hashlib
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from .block_data import BLOCKS, GROUPS, block, combine
from .certificate import Certificate
from .host_evidence import WIDTHS
from .host_plan import Export, SYMBOLS
from .host_runner import measure, serve
from .native import Native

SCALE = BLOCKS * 24


def digest(parts):
    # The digest commits to ordered block membership, including block count
    # through the fixed length of each individual SHA-256 digest.
    return hashlib.sha256(b"".join(bytes.fromhex(part) for part in parts)).hexdigest()


def ownership(width, rank):
    size = BLOCKS // width
    return range(size * rank, size * (rank + 1))


def variants(width, certified, pipeline):
    yield "cpu", 1
    yield "dense", 1
    if width > 1:
        yield "packed", 1
    yield "packed" if width > 1 else "dense", 8
    if certified and width == 1:
        yield "cpu", 8
    if certified and width > 1:
        yield "cert", 1
        yield "cert", 8
        if pipeline:
            yield "stream", 8
            yield "stream-cert", 8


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


def register(stack, engine, rank, widths, seed):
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
                for mode in ("pinned", "resident"):
                    start = perf_counter_ns()
                    part = Export(tape, mode == "resident", False)
                    costs[index, mode] = (perf_counter_ns() - start) / 1e6
                    stack.callback(part.close)
                    part.audit(data.totals)
                    parts[index, mode] = part
            finally:
                tape.close()
        del data
    return parts, costs, hashes, totals


def run(rank, width, peers, seed):
    widths = [w for w in WIDTHS if w <= width]
    cases, samples, plans, details = {}, [], {}, {}
    with ExitStack() as stack:
        parts, costs, hashes, totals = register(stack, Native(), rank, widths, seed)
        data = SimpleNamespace(checksum=digest(hashes), answer=combine(totals)[0])
        for w in widths:
            if rank >= w:
                continue
            ids = ownership(w, rank)
            expected = combine([totals[i] for i in ids])[1]
            for mode in ("pinned", "resident"):
                inputs = [parts[i, mode] for i in ids]
                cache = {}
                for codec, batch in variants(w, True, True):
                    # Overlap changes coordinator scheduling alone. Reuse the
                    # exact same prepared reduction and worker-side codecs.
                    if codec in ("stream", "stream-cert"):
                        cache[codec] = cache["packed" if codec == "stream" else "cert"]
                    if codec == "cert" and codec not in cache:
                        # The same checked packed GPU plan supplies both paths.
                        # Only the CPU summary and the reply differ.
                        full, cost = cache["packed"]
                        start = perf_counter_ns()
                        plan = Certificate(full)
                        cache[codec] = plan, cost + (perf_counter_ns() - start)/1e6
                    if codec not in cache:
                        start = perf_counter_ns()
                        if codec == "cpu":
                            plan = Staged(inputs)
                        else:
                            plan = Bank(inputs, codec == "packed")
                            stack.callback(plan.close)
                        cost = (perf_counter_ns() - start)/1e6 + sum(costs[i, mode] for i in ids)
                        plan.audit(expected)
                        cache[codec] = plan, cost
                    plan, cost = cache[codec]
                    name = f"{w}/{mode}/{codec}/{batch}"
                    plans[name] = (plan, w, batch)
                    details[name] = dict(setup_ms=cost, shard=digest([hashes[i] for i in ids]))
        if rank:
            peers[0].publish(dict(checksum=data.checksum, plans=details))
            serve(peers[0], plans)
        else:
            measure(SCALE, data, peers, plans, details, cases, samples)
            for case in cases.values():
                case["blocks"] = hashes
    return cases, samples


def validate_blocks(meta, cases):
    expected = {}
    if meta["blocks"] is not True or meta["scales"] != [SCALE]:
        raise ValueError("wrong multi-block experiment")
    parts = next(iter(cases.values()), {}).get("blocks", [])
    if (len(parts) != BLOCKS or len(set(parts)) != BLOCKS
            or any(len(value) != 64 for value in parts)):
        raise ValueError("missing block digests")
    for w in WIDTHS:
        if w > meta["width"]:
            continue
        subset = [digest([parts[i] for i in ownership(w, rank)]) for rank in range(w)]
        for mode in ("pinned", "resident"):
            for codec, count in variants(w, meta.get("certified", False), meta.get("pipeline", False)):
                key = f"{SCALE}/{w}/{mode}/{codec}/{count}"
                row = cases[key]
                if (row["blocks"] != parts or row["checksum"] != digest(parts)
                        or row["shards"] != subset):
                    raise ValueError("different block assignment")
                expected[key] = SCALE, w
    return expected


def verify_blocks(cases, seed):
    totals, digests = [], []
    for index in range(BLOCKS):
        data = block(index, seed)
        digests.append(data.checksum)
        totals.append(data.totals)
        del data
    winners = [list(row) for row in combine(totals)[0]]
    for case in cases.values():
        if case["blocks"] != digests or case["answer"] != winners:
            raise ValueError("block inputs or winners do not reproduce")
