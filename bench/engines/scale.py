"""Measure one-host strong and weak scaling on two GPUs."""

import argparse
import json
import multiprocessing
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns

from .datasets import TapeConfig, checksum, tape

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


def rank_task(pipe, rank, inputs, symbols, groups):
    # Spawn instead of forking a live CUDA runtime. Each rank keeps its host
    # registrations across trials but the native call uploads all inputs anew.
    from .native import Native

    engine = Native()
    with pipe, ExitStack() as cleanup:
        bound = {}
        for name, tables in inputs.items():
            handle = engine.bind_tape(tables, symbols, groups)
            cleanup.callback(handle.close)
            bound[name] = handle
        pipe.send("ready")
        while (name := pipe.recv()) is not None:
            handle = bound[name]
            # End the worker interval before serializing partials for IPC.
            start = perf_counter_ns()
            rows = handle.run(limit=groups, device=rank, dense=True)
            ms = (perf_counter_ns() - start) / 1e6
            pipe.send((rows, ms))


def receive(pipe):
    if not pipe.poll(60):
        raise TimeoutError("GPU rank did not respond within 60 seconds")
    return pipe.recv()


@contextmanager
def workers(cases, config):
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
            proc = ctx.Process(target=rank_task, args=(child, rank, inputs, config.symbols, config.groups))
            proc.start()
            child.close()
            pipes.append(parent)
            children.append(proc)
        for pipe in pipes:
            if receive(pipe) != "ready":
                raise RuntimeError("rank failed to register inputs")
        yield pipes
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


def merge(partials):
    # Every local group participates. Truncating before this merge could
    # omit a portfolio that wins globally through contributions on both ranks.
    groups = {}
    for rows, _ in partials:
        for portfolio, turnover, matches in rows:
            total, count = groups.get(portfolio, (0, 0))
            groups[portfolio] = (total + turnover, count + matches)
    rows = [(portfolio, *values) for portfolio, values in groups.items()]
    return sorted(rows, key=lambda row: (-row[1], row[0]))[:10]


def measure(pipes, name, expected):
    active = pipes[:RANKS[name]]
    start = perf_counter_ns()
    for pipe in active:
        pipe.send(name)
    partials = [receive(pipe) for pipe in active]
    actual = merge(partials)
    elapsed = (perf_counter_ns() - start) / 1e6
    if actual != expected:
        raise ValueError(f"{name} disagrees with DuckDB: {actual} vs {expected}")
    rank_ms = [ms for _, ms in partials]
    return dict(rank_ms=rank_ms, slowest_rank_ms=max(rank_ms), end_to_end_ms=elapsed,
                rank_groups=[len(rows) for rows, _ in partials], verified=True)


def run(output):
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
    with (output / "scale.jsonl").open("x", encoding="utf-8") as log, workers(cases, config) as pipes:
        order = list(cases)
        rng = random.Random(SEED)
        # Interleave the three cases once per round to distribute temporal
        # drift. Warmup responses must pass the same oracle as timed samples.
        for iteration in range(-WARMUPS, SAMPLES):
            rng.shuffle(order)
            for name in order:
                timing = measure(pipes, name, expected[name])
                if iteration >= 0:
                    record = {**details[name], **timing, "iteration": iteration}
                    print(json.dumps(record, allow_nan=False), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
