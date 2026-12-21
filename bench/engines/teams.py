"""Single-host strong and weak scaling with a device-side portfolio reduction."""

import argparse
from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import random
from time import perf_counter_ns

import duckdb
import numpy as np

from .datasets import TapeConfig, checksum, tape
from .native import Native
from .plans import sql
from .prepared import Prepared


class Team(Prepared):
    def __init__(self, tape_handle, ranks, placement):
        self.kind, self.ranks = "tape", ranks
        self.handle = c.c_void_p()
        lib = self.lib = tape_handle.lib
        lib.prepare_team.argtypes = [c.c_void_p, c.c_int, c.c_bool, c.POINTER(c.c_void_p)]
        lib.replay_team.argtypes = [c.c_void_p, c.c_bool]
        lib.audit_team.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_int]
        lib.release_prepared.argtypes = [c.c_void_p]
        lib.release_prepared.restype = None
        lib.execute_prepared.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        layout = placement.removeprefix("symbol-")
        resident = layout != "pinned"
        if placement.startswith("symbol-"):
            lib.prepare_symbol_team.argtypes = [c.c_void_p, c.c_int, c.c_bool, c.c_bool, c.POINTER(c.c_void_p)]
            rc = lib.prepare_symbol_team(tape_handle.handle, ranks, resident, layout == "grouped",
                                         c.byref(self.handle))
        elif layout == "grouped":
            lib.prepare_grouped_team.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_void_p)]
            rc = lib.prepare_grouped_team(tape_handle.handle, ranks, c.byref(self.handle))
        else:
            rc = lib.prepare_team(tape_handle.handle, ranks, resident, c.byref(self.handle))
        if rc:
            raise RuntimeError(lib.warpdb_error().decode())

    def replay(self, enabled):
        if self.lib.replay_team(self.handle, enabled):
            raise RuntimeError(self.lib.warpdb_error().decode())

    def audit(self, expected):
        # Download all groups in separate diagnostic calls. Copying them
        # during timing would hide the effect of device-side ranking.
        actual = np.empty_like(expected)
        ms = np.empty(self.ranks, dtype=np.float32)
        if self.lib.audit_team(self.handle, actual.ctypes.data, actual.size, ms.ctypes.data, self.ranks):
            raise RuntimeError(self.lib.warpdb_error().decode())
        if not np.array_equal(actual, expected):
            raise ValueError("incorrect reduced array")
        return ms.tolist()


def oracle(tables, groups):
    query = sql("tape").strip().removesuffix("LIMIT 10;")
    with duckdb.connect(config={"threads": 1}) as db:
        for name, columns in tables.items():
            db.register(name, columns)
        rows = db.execute(query).fetchall()
    totals = np.zeros((2, groups), dtype=np.uint64)
    for key, amount, count in rows:
        totals[:, key] = amount, count
    return rows[:10], totals


def prepare(stack, width, grouped, symbols):
    engine = Native()
    plans, details, answers, arrays = {}, {}, {}, {}
    sizes = [n for n in (1, 2, 4, 8) if n <= width]
    # Retain identical labels for every weak and strong input. The generator
    # otherwise advances its RNG differently as the number of trades changes.
    labels = tape(TapeConfig())["labels"]
    for scale in sorted(set(sizes + [8])):
        config = TapeConfig(rows=scale << 20)
        tables = tape(config)
        tables["labels"] = labels
        answers[scale], arrays[scale] = oracle(tables, config.groups)
        digest = checksum(tables)
        bound = engine.bind_tape(tables, config.symbols, config.groups)
        try:
            for ranks in sizes if scale in (1, 8) else [scale]:
                print(f"Preparing {scale}x with {ranks} devices", flush=True)
                placements = ("pinned", "resident", "grouped") if grouped else ("pinned", "resident")
                if symbols:
                    placements += tuple("symbol-" + p for p in placements)
                for placement in placements:
                    start = perf_counter_ns()
                    plan = Team(bound, ranks, placement)
                    cost = (perf_counter_ns() - start) / 1e6
                    stack.callback(plan.close)
                    # Pair dispatch methods on identical buffers and communicators.
                    # Setup is shared, including the cost of building the graph.
                    modes = (placement,) if placement.startswith("symbol-") else (placement, "direct-" + placement)
                    for mode in modes:
                        key = f"{scale}/{ranks}/{mode}"
                        plans[key] = plan
                        details[key] = dict(scale=scale, ranks=ranks, placement=mode,
                                            checksum=digest, setup_ms=cost, answer=answers[scale])
        finally:
            bound.close()
    return plans, details, answers, arrays


def run(root, width, grouped=False, symbols=False):
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, (root / "team.jsonl").open("x") as log:
        plans, details, answers, arrays = prepare(stack, width, grouped, symbols)
        rng = random.Random(42)
        order = list(plans)
        for iteration in range(-6, 30):
            rng.shuffle(order)
            if iteration == 0:
                for key in order:
                    info = details[key]
                    plans[key].replay(not info["placement"].startswith("direct-"))
                    info["rank_ms"] = [plans[key].audit(arrays[info["scale"]]) for _ in range(5)]
            for key in order:
                info = details[key]
                scale, plan = info["scale"], plans[key]
                plan.replay(not info["placement"].startswith("direct-"))
                start = perf_counter_ns()
                rows = plan.run()
                ms = (perf_counter_ns() - start) / 1e6
                if rows != answers[scale]:
                    raise ValueError(f"wrong top ten in {key}")
                if iteration == -6:
                    info["first_ms"] = ms
                elif iteration >= 0:
                    print(json.dumps(dict(key=key, iteration=iteration, ms=ms, verified=True,
                                          checksum=info["checksum"]), allow_nan=False), file=log)
        (root / "teams.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("width", type=int, choices=(2, 4, 8))
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--symbols", action="store_true")
    args = parser.parse_args()
    run(args.output, args.width, args.grouped, args.symbols)
