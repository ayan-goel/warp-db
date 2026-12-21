"""Bind setup-inclusive wall times to the measured schedule and source days."""

import argparse
import json
from pathlib import Path
import re

from .host_evidence import elapsed, unique_fields
from .market import ROUNDS, SEED, WARMUPS, schedule
from .market_data import DAYS
from .market_evidence import replay, validate_inputs
from .once_plans import BULK, PLANS

PACKED = ("WarpDB histogram", "WarpDB sort")


def validate_sample(row, case, day, i, plan):
    if ((row["day"], row["plan"], row["iteration"]) != (day, plan, i)
            or type(row["iteration"]) is not int or row["verified"] is not True
            or row["checksum"] != case["checksum"] or not elapsed(row["ms"])):
        raise ValueError("unexpected one-off sample")
    if plan in PACKED:
        # Packing is inside each measured request. Both builders must emit
        # the same lengths, including tail padding and inactive timestamps.
        sizes = row["sizes"]
        if (not isinstance(sizes, list) or len(sizes) != 2 or any(type(v) is not int for v in sizes)
                or not 0 < sizes[1] < sizes[0] or case.setdefault("sizes", sizes) != sizes
                or not elapsed(row["registration_ms"]) or not elapsed(row["preparation_ms"])
                or row["registration_ms"] + row["preparation_ms"] >= row["ms"]):
            raise ValueError("inconsistent packed query or excluded setup")


def load(root):
    def parse(line):
        return json.loads(line, object_pairs_hook=unique_fields)

    meta = parse((root / "manifest.json").read_text())
    info = parse((root / "cases.json").read_text())
    if (meta["suite"] != "once" or not re.fullmatch("[0-9a-f]{40}", meta["commit"])
            or "NVIDIA A10," not in meta["gpu"] or meta["cpu_cores_requested"] != 4
            or meta["samples"] != ROUNDS or meta["warmups"] != WARMUPS
            or info["threads"] != 4 or info["cases"].keys() != set(DAYS)
            or (info["seed"], info["rounds"], info["warmups"]) != (SEED, ROUNDS, WARMUPS)):
        raise ValueError("unexpected one-off environment or schedule")
    if type(info.get("streamed", False)) is not bool:
        raise ValueError("invalid stream flag")
    plans = (*PLANS, BULK) if info.get("streamed") is True else PLANS
    groups = {}
    with (root / "samples.jsonl").open() as log:
        for day in DAYS:
            case = info["cases"][day]
            validate_inputs(case)
            if len(case["explain"]) != 2 or not all(case["explain"]):
                raise ValueError("missing DuckDB physical plans")
            groups[day] = {name: [] for name in plans}
            for i, label in schedule(plans):
                row = parse(log.readline())
                validate_sample(row, case, day, i, label)
                groups[day][label].append(row)
        if log.read().strip():
            raise ValueError("unexpected extra sample")
    return info, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("build/market"))
    args = parser.parse_args()
    replay(load(args.root)[0], args.cache)
