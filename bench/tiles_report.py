"""Validate a full E2 tile sweep and summarize device latency beside the JSONL."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import median
from urllib.parse import quote


DISTRIBUTIONS = ("uniform", "concentrated")
THREADS = (128, 256)
WIDTHS = (256, 1024, 4096, 16384)
GRIDS = {
    ("tiles", 0): "One block per tile",
    ("graph", 0): "One block per tile",
    ("grid-stride", 1): "One worker",
    ("persistent", 1): "One worker",
    ("grid-stride", 0): "Occupancy",
    ("persistent", 0): "Occupancy",
}
RUNS = 30


def load(path):
    # Predeclare all 96 cells so omitting a whole mode cannot bias a comparison.
    samples = {key: {} for key in product(DISTRIBUTIONS, THREADS, WIDTHS, GRIDS)}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if row["verified"] is not True:
                    raise ValueError("unverified result")
                if any(type(row[k]) is not int for k in ("threads", "tile_size", "workers", "iteration")):
                    raise ValueError("expected integer configuration and iteration")
                key = row["distribution"], row["threads"], row["tile_size"], (row["mode"], row["workers"])
                if key not in samples:
                    raise ValueError(f"unexpected configuration {key}")
                i = row["iteration"]
                if i not in range(RUNS) or i in samples[key]:
                    raise ValueError("out-of-range or duplicate iteration")
                ms = row["device_ms"]
                if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError("expected positive finite device time")
                samples[key][i] = ms
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                raise ValueError(f"{path} line {number} — {error}") from error

    summary = {}
    for key, cell in samples.items():
        if len(cell) != RUNS:
            raise ValueError(f"{key} has {len(cell)} of {RUNS} required iterations")
        # Median resists isolated slow trials. Nearest-rank p95 reports an
        # observed tail latency instead of interpolating between two trials.
        times = sorted(cell.values())
        summary[key] = median(times), times[math.ceil(0.95 * RUNS) - 1]
    return summary


def report(summary, path):
    lines = [
        "# E2 · Tile size and worker count", "", f"[Raw timings]({quote(path.name)})", "",
        "Both inputs produce 1,048,576 matches from 65,536 ordered probes. Uniform work "
        "spans all probes. Concentrated work falls on the first 1,024. Each configuration "
        "reuses the same match ranges for its input and checks all 1,024 portfolios.", "",
        "CUDA events measure expansion and aggregation in milliseconds, including the "
        "persistent cursor reset. Setup, aggregate clearing, and result transfers are "
        "outside the interval. Occupancy uses a worker grid sized for the compiled kernel.", "",
        "After five warmups, each configuration contributes 30 verified measurements. "
        "Seed 42 randomizes the order within each round. The median describes typical "
        "latency and p95 is the 29th sorted observation.", "",
    ]
    for threads in THREADS:
        lines.extend([
            f"## {threads} threads per block", "",
            "| Matches per tile | Mode | Grid | Uniform median | Uniform p95 | Concentrated median | Concentrated p95 |",
            "|---:|---|---|---:|---:|---:|---:|",
        ])
        for width, grid in product(WIDTHS, GRIDS):
            cells = [f"{width:,}", grid[0], GRIDS[grid]]
            for distribution in DISTRIBUTIONS:
                cells.extend(f"{v:.5g}" for v in summary[distribution, threads, width, grid])
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    path = parser.parse_args().jsonl
    if path.suffix != ".jsonl":
        parser.error("supply a .jsonl input")
    try:
        summary = load(path)
        path.with_suffix(".md").write_text(report(summary, path), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
