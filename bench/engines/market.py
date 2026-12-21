"""Interleave matched historical turnover plans on a single Modal worker."""

from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import duckdb
import numpy as np

from .market_data import DAYS, snapshot
from .market_plans import PLANS, prepare, rank

ROUNDS = 30
WARMUPS = 5
SEED = 42


def schedule(plans=PLANS):
    rng = random.Random(SEED)
    order = list(plans)
    # Rotate all competitors within each round to distribute drift. Reserve
    # a separate first call and five warmups before collecting the medians.
    for i in range(-1 - WARMUPS, ROUNDS):
        rng.shuffle(order)
        for label in order:
            yield i, label


def measure(day, data, case, log):
    from cupy.cuda.runtime import deviceSynchronize

    with ExitStack() as stack:
        db = stack.enter_context(duckdb.connect(config={"threads": 4}))
        plans, costs, sizes = prepare(stack, db, data)
        case.update(setup_ms=costs, sizes=sizes, first_ms={})
        expected = case["totals"]
        for i, label in schedule():
            deviceSynchronize()
            start = perf_counter_ns()
            rows = plans[label]()
            top = rank(rows)
            if not label.startswith("DuckDB"):
                deviceSynchronize()
            ms = (perf_counter_ns() - start) / 1e6
            # Validate even the groups omitted from the top ten. Any mismatch
            # invalidates the entire run, including samples already collected.
            if sorted(map(list, rows)) != expected or list(map(list, top)) != rank(expected):
                raise ValueError(f"incorrect market totals for {day} {label}")
            if i == -1 - WARMUPS:
                case["first_ms"][label] = ms
            if i >= 0:
                record = dict(day=day, plan=label, iteration=i, ms=ms,
                              checksum=case["checksum"], verified=True)
                print(json.dumps(record, allow_nan=False), file=log)


def main(output):
    import cudf
    import cupy

    output.mkdir(parents=True)
    info = dict(threads=4, python=sys.version, duckdb=duckdb.__version__, numpy=np.__version__,
                cudf=cudf.__version__, cupy=cupy.__version__, rounds=ROUNDS, seed=SEED, warmups=WARMUPS, cases={})
    with TemporaryDirectory() as work, (output / "samples.jsonl").open("x") as log:
        for day in DAYS:
            print(f"Loading {day}", flush=True)
            data, case = snapshot(Path(work), day)
            print(f"Checking {day} on {case['rows']} trades", flush=True)
            measure(day, data, case, log)
            info["cases"][day] = case
            del data
    (output / "cases.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
