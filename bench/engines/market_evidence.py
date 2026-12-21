"""Validate the complete market schedule and independently replay each day."""

import argparse
import json
from pathlib import Path
import re

import duckdb

from .host_evidence import elapsed, unique_fields
from .market import ROUNDS, SEED, WARMUPS, schedule
from .market_data import DAYS, LOTS, NOON, snapshot
from .market_plans import PLANS, duck, selected

SETUPS = {"Registration", "Partition", *PLANS} - {"cuDF full", "cuDF partition"}


def lengths(db):
    # Independent SQL counts include the tail padding of each width, the
    # 16-byte descriptor per warp, identity labels and exact millisecond column.
    groups = db.execute(f"""
        SELECT ts >= {NOON} AS active, qty > 1023 AS wide, count(*) AS n
        FROM original GROUP BY active, symbol_id, price_ticks, wide
    """).fetchall()
    total = prefix = 2 * len(LOTS)
    for active, wide, n in groups:
        slots = 2 if wide else 6
        words = (n + slots - 1) // slots
        size = words * 8 + ((words + 31) // 32) * 16
        total += size + 4 * n
        if active:
            prefix += size
    return [total, prefix]


def validate(case):
    for field, keys in (("setup_ms", SETUPS), ("first_ms", set(PLANS))):
        if case[field].keys() != keys or not all(map(elapsed, case[field].values())):
            raise ValueError("incomplete market plan timings")
    total, prefix = case["sizes"]
    if any(type(x) is not int for x in (total, prefix)) or not 0 < prefix < total:
        raise ValueError("invalid market image size")
    validate_inputs(case)


def validate_inputs(case):
    counts = case["counts"]
    if (not re.fullmatch("[0-9a-f]{64}", case["checksum"])
            or set(counts) != {key + "USDT" for key in LOTS}
            or any(type(n) is not int or n < 1 for n in counts.values())
            or sum(counts.values()) != case["rows"] or len(case["totals"]) != len(LOTS)):
        raise ValueError("invalid input coverage")
    for i, (pair, amount, n) in enumerate(case["totals"]):
        if (any(type(x) is not int for x in (pair, amount, n)) or pair != i or
                not 0 < amount < 2**63 or not 0 < n <= counts[list(LOTS)[i] + "USDT"]):
            raise ValueError("invalid market total")
    if sum(row[2] for row in case["totals"]) != case["selected"]:
        raise ValueError("invalid trade count")


def load(root):
    def parse(line):
        return json.loads(line, object_pairs_hook=unique_fields)

    meta = parse((root / "manifest.json").read_text())
    info = parse((root / "cases.json").read_text())
    if (meta["suite"] != "market" or not re.fullmatch("[0-9a-f]{40}", meta["commit"])
            or "NVIDIA A10," not in meta["gpu"] or meta["cpu_cores_requested"] != 4
            or meta["samples"] != ROUNDS or meta["warmups"] != WARMUPS
            or info["threads"] != 4 or info["cases"].keys() != set(DAYS)
            or (info["seed"], info["rounds"], info["warmups"]) != (SEED, ROUNDS, WARMUPS)):
        raise ValueError("unexpected hardware or measurement protocol")
    times = {}
    with (root / "samples.jsonl").open() as log:
        for day in DAYS:
            case = info["cases"][day]
            validate(case)
            times[day] = {label: [] for label in PLANS}
            for i, label in schedule():
                if i < 0:
                    continue
                record = parse(log.readline())
                if ((record["day"], record["plan"], record["iteration"]) != (day, label, i)
                        or type(record["iteration"]) is not int or record["verified"] is not True
                        or record["checksum"] != case["checksum"] or not elapsed(record["ms"])):
                    raise ValueError("invalid market timing or order")
                times[day][label].append(record["ms"])
        if log.read().strip():
            raise ValueError("extra market samples")
    return info, times


def verify(root, cache):
    info, _ = load(root)
    replay(info, cache)


def replay(info, cache):
    for day in DAYS:
        trades, rebuilt = snapshot(cache, day)
        case = info["cases"][day]
        if not all(case[k] == v for k, v in rebuilt.items()):
            raise ValueError("market inputs or decimal results changed")
        with duckdb.connect(config={"threads": 1}) as db:
            db.register("original", trades)
            db.register("cut", selected(trades))
            db.execute("CREATE TABLE afternoon AS SELECT * FROM cut")
            for table in ("original", "cut", "afternoon"):
                rows = duck(db, table, "q_" + table, table == "original")()
                if sorted(map(list, rows)) != rebuilt["totals"]:
                    raise ValueError("wrong historical turnover")
            if case["sizes"] != lengths(db):
                raise ValueError("incorrect market image sizes")
        print(f"{day} matched {case['rows']:,} source rows, all groups and both byte counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("build/market"))
    args = parser.parse_args()
    verify(args.root, args.cache)
