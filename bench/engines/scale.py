"""Measure one-host strong and weak scaling on two GPUs."""

import argparse
import json
import multiprocessing
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns

from .datasets import TapeConfig, checksum, tape
from .partials import merge_dense, merge_rows, pack

BASE = 1_048_576
RANKS = {"single": 1, "strong": 2, "weak": 2}
SEED = 42
WARMUPS = 5
SAMPLES = 30


def reference(tables):
    import duckdb

    sql = (Path(__file__).resolve().parents[2] / "queries/turnover.sql").read_text()
    with duckdb.connect(":memory:", config={"threads": 1}) as db:
        for name in ("trades", "labels"):
            db.register(name, tables[name])
        return db.execute(sql).fetchall()


def rank_task(pipe, rank, inputs, symbols, groups, reuse):
    # Spawn instead of forking a live CUDA runtime. Each rank keeps its host
    # registrations across trials and owns its own GPU resources.
    from .native import Native

    engine = Native()
    with pipe, ExitStack() as cleanup:
        bound, prepared, costs = {}, {}, {}
        for name, tables in inputs.items():
            handle = engine.bind_tape(tables, symbols, groups)
            cleanup.callback(handle.close)
            bound[name] = handle
            if reuse:
                from .shards import prepare
                prepared[name], costs[name] = prepare(cleanup, handle, rank, groups)
        pipe.send(("ready", costs))
        while (request := pipe.recv()) is not None:
            name, layout = request
            handle = bound[name]
            # End the worker interval before serializing partials for IPC.
            start = perf_counter_ns()
            if layout in ("pinned", "resident"):
                payload, count = prepared[name][layout].run()
            elif layout == "dense":
                raw, count = handle.run_buffer(groups, rank, True)
                payload = pack(raw, count, groups)
            else:
                payload = handle.run(limit=groups, device=rank)
                count = len(payload)
            ms = (perf_counter_ns() - start) / 1e6
            pipe.send((payload, ms, count))


def receive(pipe):
    if not pipe.poll(60):
        raise TimeoutError("GPU rank did not respond within 60 seconds")
    return pipe.recv()


@contextmanager
def workers(cases, config, reuse):
    ctx = multiprocessing.get_context("spawn")
    children = []
    pipes = []
    try:
        for rank in range(2):
            inputs = {}
            for name, tables in cases.items():
                if rank >= RANKS[name]:
                    continue
                # Contiguous disjoint trade slices give each probe one owner.
                # Replicate all labels so every matching pair is visible there.
                n = len(tables["trades"]["symbol_id"]) // RANKS[name]
                trades = {k: v[rank * n:(rank + 1) * n] for k, v in tables["trades"].items()}
                inputs[name] = {"trades": trades, "labels": tables["labels"]}
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=rank_task, args=(child, rank, inputs, config.symbols, config.groups, reuse))
            proc.start()
            child.close()
            pipes.append(parent)
            children.append(proc)
        costs = []
        for pipe in pipes:
            state, setup = receive(pipe)
            if state != "ready":
                raise RuntimeError("rank failed to register inputs")
            costs.append(setup)
        yield pipes, costs
        for pipe in pipes:
            pipe.send(None)
        for proc in children:
            proc.join(timeout=60)
            if proc.exitcode != 0:
                raise RuntimeError(f"rank failed with status {proc.exitcode}")
    finally:
        for pipe in pipes:
            pipe.close()
        for proc in children:
            if proc.is_alive():
                proc.kill()
                proc.join()


def measure(pipes, name, layout, expected):
    active = pipes[:RANKS[name]]
    start = perf_counter_ns()
    for pipe in active:
        pipe.send((name, layout))
    partials = [receive(pipe) for pipe in active]
    merge = merge_rows if layout == "rows" else merge_dense
    actual = merge([payload for payload, _, _ in partials])
    elapsed = (perf_counter_ns() - start) / 1e6
    if actual != expected:
        raise ValueError(f"{name} disagrees with DuckDB: {actual} vs {expected}")
    rank_ms = [ms for _, ms, _ in partials]
    return dict(rank_ms=rank_ms, slowest_rank_ms=max(rank_ms), end_to_end_ms=elapsed,
                layout=layout, rank_groups=[n for _, _, n in partials], verified=True)


def run(output, reuse=False):
    config = TapeConfig(rows=BASE)
    base = tape(config)
    weak = tape(TapeConfig(rows=2 * BASE))
    # Keep the broadcast side fixed even if the generator consumes additional
    # random draws when producing twice as many trades.
    weak["labels"] = base["labels"]
    cases = {"single": base, "strong": base, "weak": weak}
    expected = {name: reference(tables) for name, tables in cases.items()}
    details = {}
    for name, tables in cases.items():
        n = len(tables["trades"]["symbol_id"])
        ranks = RANKS[name]
        details[name] = dict(case=name, ranks=ranks, input_rows=n, input_checksum=checksum(tables),
                             build_rows=len(tables["labels"]["symbol_id"]), seed=SEED,
                             rank_rows=[n // ranks] * ranks)

    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        paths = {"rows": "control.jsonl", "dense": "scale.jsonl"}
        if reuse:
            paths = {name: f"{name}.jsonl" for name in ("dense", "pinned", "resident")}
        logs = {k: stack.enter_context((output / f).open("x")) for k, f in paths.items()}
        pipes, costs = stack.enter_context(workers(cases, config, reuse))
        if reuse:
            (output / "setup.json").write_text(json.dumps(costs, indent=2) + "\n")
        order = [(case, layout) for case in cases for layout in paths]
        rng = random.Random(SEED)
        # Interleave the three cases once per round to distribute temporal
        # drift. Warmup responses must pass the same oracle as timed samples.
        for iteration in range(-WARMUPS, SAMPLES):
            rng.shuffle(order)
            for name, layout in order:
                timing = measure(pipes, name, layout, expected[name])
                if iteration >= 0:
                    record = {**details[name], **timing, "iteration": iteration}
                    print(json.dumps(record, allow_nan=False), file=logs[layout], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.output, args.reuse)
