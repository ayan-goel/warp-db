"""Compare equivalent integer results with host input and output boundaries."""

import json
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import duckdb

from .datasets import TapeConfig, checksum, commerce, tape
from .native import Native
from .plans import evaluate, frames, projected, sql

SEED = 42
THREADS = 4
WARMUPS = 5
SAMPLES = 30


def inputs():
    for name, config in [
        ("tape", TapeConfig()),
        ("selective", TapeConfig(selectivity=0.05, skew=0.2, groups=1024, fanout=2,
                                 duplication=0.0, seed=73)),
        ("hot", TapeConfig(selectivity=0.9, skew=0.98, groups=8192, fanout=8,
                           duplication=0.4, seed=137)),
    ]:
        yield name, "tape", asdict(config), tape(config)
    for scale in (1, 4):
        info = {"rows": scale << 20, "seed": SEED}
        data = commerce(**info)
        for kind in ("q6", "q3"):
            yield f"{kind}-{scale}x", kind, info, data


def runners(stack, db, kind, config, tables, engine, reuse):
    from cupy.cuda.runtime import deviceSynchronize

    matrices = projected(kind, tables)
    start = perf_counter_ns()
    resident = frames(matrices)
    deviceSynchronize()
    load_ms = (perf_counter_ns() - start) / 1e6
    plans, costs = {}, {}
    handle = None
    names = ["tape", "early"] if kind == "tape" else [kind]
    if kind == "tape":
        handle = engine.bind_tape(tables, config["symbols"], config["groups"])
        stack.callback(handle.close)
        plans["WarpDB"] = handle.run
        plans["WarpDB join"] = lambda: handle.run(dense=False)
    else:
        plans["WarpDB"] = engine.bind(kind, tables)
    if reuse:
        from .prepared import Prepared
        variants = ["WarpDB pinned", "WarpDB resident"]
        if reuse in ("compact", "fast", "grouped") and kind == "q6":
            variants.append("WarpDB compact")
        if reuse in ("fast", "grouped"):
            variants.extend(["WarpDB fast pinned", "WarpDB fast resident"])
        if reuse == "grouped" and kind in ("q3", "tape"):
            variants.append("WarpDB grouped resident")
            if kind == "q3":
                variants.append("WarpDB grouped pinned")
        for label in variants:
            start = perf_counter_ns()
            plan = Prepared(engine, kind, tables, handle, label.endswith("resident"),
                            compact=label == "WarpDB compact", fast="fast" in label,
                            grouped="grouped" in label)
            stack.callback(plan.close)
            costs[label] = (perf_counter_ns() - start) / 1e6
            plans[label] = plan.run
    for name in names:
        suffix = " join" if name == "tape" else ""
        db.execute(f"PREPARE bench_{name} AS " + sql(name))
        plans["DuckDB" + suffix] = lambda k=name: db.execute(f"EXECUTE bench_{k}").fetchall()
        plans["cuDF" + suffix] = lambda k=name: evaluate(k, frames(matrices))
        plans["cuDF resident" + suffix] = lambda k=name: evaluate(k, resident)
    return plans, load_ms, costs


def benchmark(log, case, kind, config, tables, engine, reuse):
    from cupy.cuda.runtime import deviceSynchronize

    with ExitStack() as stack:
        db = stack.enter_context(duckdb.connect(config={"threads": THREADS}))
        start = perf_counter_ns()
        for name, table in tables.items():
            db.register(name, table)
        # Evaluate the original SQL even when timing a rewritten equivalent.
        # Never use the measured CUDA path as the expected answer.
        expected = db.execute(sql(kind)).fetchall()
        setup = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        plans, upload, costs = runners(stack, db, kind, config, tables, engine, reuse)
        bind = (perf_counter_ns() - start) / 1e6
        digest = checksum(tables)
        order = list(plans)
        generator = random.Random(SEED)
        for iteration in range(-WARMUPS - 1, SAMPLES):
            generator.shuffle(order)
            for label in order:
                # Exclude any prior GPU activity. Include device completion
                # and conversion of the bounded answer to host integers.
                deviceSynchronize()
                start = perf_counter_ns()
                rows = plans[label]()
                if not label.startswith("DuckDB"):
                    deviceSynchronize()
                ms = (perf_counter_ns() - start) / 1e6
                if rows != expected:
                    raise ValueError(f"{case} {label}: {rows} differs from {expected}")
                if -WARMUPS <= iteration < 0:
                    continue
                phase = "first" if iteration < 0 else "measured"
                sample = dict(case=case, engine=label, phase=phase, iteration=max(-1, iteration),
                              input_checksum=digest, ms=ms, verified=True)
                print(json.dumps(sample, allow_nan=False), file=log)
        log.flush()
        return dict(query=kind, config=config, checksum=digest, output=expected, engines=list(plans),
                    input_rows={k: len(next(iter(v.values()))) for k, v in tables.items()},
                    registration_and_oracle_ms=setup, combined_plan_setup_ms=bind,
                    resident_cudf_upload_ms=upload, preparation_ms=costs)


def main(output, reuse=False):
    import cupy
    import cudf

    engine = Native()
    output.mkdir(parents=True, exist_ok=True)
    info = dict(threads=THREADS, seed=SEED, warmups=WARMUPS, rounds=SAMPLES,
                python=sys.version, cudf=cudf.__version__, cupy=cupy.__version__,
                numpy=version("numpy"), duckdb=duckdb.__version__, cases={})
    with (output / "engines.jsonl").open("x") as log:
        for name, kind, config, tables in inputs():
            print(f"Checking {name}", flush=True)
            info["cases"][name] = benchmark(log, name, kind, config, tables, engine, reuse)
    (output / "cases.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    variant = next((k for k in ("grouped", "fast", "compact", "reuse") if "--" + k in sys.argv[2:]), False)
    main(Path(sys.argv[1]), variant)
