"""Rebuild the published inputs and check exact engine answers without CUDA."""

import argparse
from pathlib import Path

import duckdb

from .compare import inputs
from .datasets import checksum
from .plans import sql
from .report import load


def verify(directory):
    info, stats = load(directory)
    for name, query, config, tables in inputs():
        case = info["cases"][name]
        sizes = {key: len(next(iter(table.values()))) for key, table in tables.items()}
        if (case["query"] != query or case["config"] != config or
                case["input_rows"] != sizes or checksum(tables) != case["checksum"]):
            raise ValueError(f"cannot reproduce {name} inputs")
        # Recompute outside the measurement process with one thread. Comparing
        # both SQL orders catches changes to multiplicity or tie breaking.
        with duckdb.connect(config={"threads": 1}) as db:
            for key, table in tables.items():
                db.register(key, table)
            for plan in (query, "early") if query == "tape" else (query,):
                result = db.execute(sql(plan)).fetchall()
                if [list(row) for row in result] != case["output"]:
                    raise ValueError(f"answer mismatch for {name}/{plan}")
        print(f"{name} matches the published checksum and answer")
    print(f"{len(stats)} configurations have one first call and 30 verified timings each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
