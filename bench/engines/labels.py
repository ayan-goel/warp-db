"""Compare three trade plans on identical host columns and query boundaries."""

import argparse
from itertools import islice
import json
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np

from .compare import inputs, WARMUPS, SAMPLES, SEED
from .datasets import checksum
from .native import Native
from .scale import reference


def work(tables, symbols, groups):
    t, l = tables["trades"], tables["labels"]
    selected = (t["ts"] >= 100) & (t["ts"] < 110)
    counts = np.bincount(t["symbol_id"][selected], minlength=symbols)
    multiplicity = counts[l["symbol_id"]]
    active = multiplicity > 0
    # Derive work from the actual layout outside timing. Include the warp
    # index because equal keys in different warps have different owners.
    warp = np.arange(len(active), dtype=np.int64) // 32
    keys = (warp * symbols + l["symbol_id"]) * groups + l["portfolio_id"]
    return dict(logical=int(multiplicity.sum()), labels=len(active),
                active=int(active.sum()), combined=len(np.unique(keys[active])))


def run(output):
    engine = Native()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "labels.jsonl").open("x") as log:
        for case, _, config, tables in islice(inputs(), 3):
            expected = reference(tables)
            sizes = work(tables, config["symbols"], config["groups"])
            digest = checksum(tables)
            handle = engine.bind_tape(tables, config["symbols"], config["groups"])
            try:
                order = ["join", "symbol", "combined"]
                rng = random.Random(SEED)
                # Interleave plans after recording first calls to distribute
                # host timing drift. Every invocation returns host tuples.
                for i in range(-1 - WARMUPS, SAMPLES):
                    rng.shuffle(order)
                    for plan in order:
                        start = perf_counter_ns()
                        rows = handle.run(dense=plan != "join", combine=plan == "combined")
                        elapsed = (perf_counter_ns() - start) / 1e6
                        if rows != expected:
                            raise ValueError(f"{case}/{plan} differs from DuckDB")
                        if i >= 0 or i < -WARMUPS:
                            sample = dict(case=case, plan=plan, iteration=max(i, -1), ms=elapsed,
                                          verified=True, input_checksum=digest, **sizes)
                            print(json.dumps(sample, allow_nan=False), file=log)
            finally:
                handle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
