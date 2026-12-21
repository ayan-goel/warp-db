"""Time setup through first answer for every historical query invocation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import json
import sys

import duckdb
import numpy as np

from .market import ROUNDS, SEED, WARMUPS, schedule
from .market_data import DAYS, snapshot
from .market_plans import rank
from .native import Native
from .once_plans import BULK, PLANS, configure, execute, sql


def measure(log, day, data, case, lib):
    from cupy.cuda.runtime import deviceSynchronize

    with duckdb.connect(config={"threads": 4}) as db:
        expected = case["totals"]
        for i, label in schedule((*PLANS, BULK)):
            gpu = not label.startswith(("DuckDB", "WarpDB CPU"))
            # Keep the process and contexts warm. Every request binds its
            # own data and pays for all ephemeral buffers and their release.
            deviceSynchronize()
            start = perf_counter_ns()
            rows, extra = execute(label, db, lib, data)
            top = rank(rows)
            if gpu:
                deviceSynchronize()
            ms = (perf_counter_ns() - start) / 1e6
            if sorted(map(list, rows)) != expected or list(map(list, top)) != rank(expected):
                raise ValueError(f"wrong one-off result for {day} {label}")
            row = dict(day=day, iteration=i, plan=label, ms=ms, verified=True,
                       checksum=case["checksum"], **extra)
            print(json.dumps(row, allow_nan=False), file=log)
        # Inspect physical plans after all samples to avoid priming the
        # first registration with a relation or an optimizer decision.
        db.register("trades", data)
        case["explain"] = [db.execute("EXPLAIN " + sql(narrow)).fetchone()[1] for narrow in (False, True)]


def main(output):
    import cudf
    import cupy

    output.mkdir(parents=True)
    info = dict(streamed=True, threads=4, python=sys.version, duckdb=duckdb.__version__, numpy=np.__version__,
                cudf=cudf.__version__, cupy=cupy.__version__, rounds=ROUNDS, seed=SEED, warmups=WARMUPS, cases={})
    lib = Native().lib
    configure(lib)
    with TemporaryDirectory() as work, (output / "samples.jsonl").open("x") as log:
        for day in DAYS:
            print(f"Loading {day}", flush=True)
            data, case = snapshot(Path(work), day)
            print(f"Timing {case['rows']} rows", flush=True)
            measure(log, day, data, case, lib)
            info["cases"][day] = case
            del data
    (output / "cases.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
