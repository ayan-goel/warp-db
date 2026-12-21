"""Validate E2 pipeline and DAG samples in a run directory and summarize matched cells."""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


REPEATS = 30
SCALES = (1, 2, 4)
# Lock to the deterministic generator outputs. Consistent but mislabeled
# checksums across an entire file must not make a different workload comparable.
INPUTS = {
    ("uniform", False): ("5c4288aa619037f5", "d8cae6d229345385", "e84fea1f17113aa5"),
    ("concentrated", False): ("6ba0d012befad7f5", "c54314875e51fb85", "7bd97b535effcaa5"),
    ("concentrated", True): ("81d6ff630c4424fd", "6deebd9bbdb70525", "12ffe8210b350e0d"),
}


class Cell(NamedTuple):
    experiment: str
    scale: int
    distribution: str
    shuffled: bool
    threads: int
    tile_size: int
    grid: str
    backend: str
    policy: str


def matrix():
    # Predeclare every cell so an omitted mode or scale cannot silently
    # narrow the comparison to the configurations that happened to finish.
    sweep = list(product((128, 256), (256, 1024, 4096, 16384)))
    standard = [(128, 4096)]
    for scale, (skew, shuffled) in product(SCALES, INPUTS):
        for threads, size in sweep if scale == 1 else standard:
            config = ("pipeline", scale, skew, shuffled, threads, size)
            for mode in ("fused", "separate"):
                yield Cell(*config, "tiles", "direct", mode)
            for grid, mode in product(("one", "occupancy"), ("fused", "separate", "combined")):
                yield Cell(*config, grid, "persistent", mode)
        if skew == "concentrated":
            full = scale == 1 and not shuffled
            grids = ("one", "occupancy", "over") if full else ("occupancy",)
            for (threads, size), grid, mode in product(sweep if full else standard, grids,
                                                       ("counter", "hints", "stealing")):
                yield Cell("dag", scale, skew, shuffled, threads, size, grid, "tasks", mode)


def validate(row, experiment):
    for field in ("scale", "threads", "tile_size", "workers", "matches", "peak_device_bytes"):
        if type(row[field]) is not int or row[field] < 1:
            raise ValueError(f"invalid {field}")
    if type(row["shuffled"]) is not bool or row["verified"] is not True:
        raise ValueError("invalid probe order or failed verification")
    scale, skew, shuffled = row["scale"], row["distribution"], row["shuffled"]
    if row["input_checksum"] != INPUTS[skew, shuffled][SCALES.index(scale)]:
        raise ValueError("wrong input checksum")
    if row["seed"] != (2027 if shuffled else 42) or row["matches"] != 1_048_576 * scale:
        raise ValueError("wrong seed or match count")
    grid = row["grid"]
    tiles = row["matches"] // row["tile_size"]
    if (grid == "one" and row["workers"] != 1) or (grid == "tiles" and row["workers"] != tiles):
        raise ValueError("wrong launch grid")
    if experiment == "dag":
        if row["tasks"] != 49 or row["tiles"] != tiles:
            raise ValueError("wrong graph shape")
        for field in ("scans", "steals", "misses", "claims"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"invalid {field}")
        backend, policy = "tasks", row["mode"]
    else:
        if row["held_out"] is not shuffled:
            raise ValueError("holdout flag disagrees with order")
        backend, policy = row["backend"], row["policy"]
    for field in ("device_ms", "stage_ms" if experiment == "dag" else "host_ms"):
        value = row[field]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {field}")
    return Cell(experiment, scale, skew, shuffled, row["threads"], row["tile_size"],
                grid, backend, policy)


def load(directory):
    groups = {cell: {} for cell in matrix()}
    grids = {}
    for experiment in ("pipeline", "dag"):
        path = directory / f"{experiment}.jsonl"
        with path.open(encoding="utf-8") as source:
            for line, text in enumerate(source, 1):
                try:
                    row = json.loads(text)
                    cell = validate(row, experiment)
                    samples = groups[cell]
                    index = row["iteration"]
                    if type(index) is not int or index not in range(REPEATS) or index in samples:
                        raise ValueError("invalid or repeated iteration")
                    if grids.setdefault(cell[:-1], row["workers"]) != row["workers"]:
                        raise ValueError("unmatched worker counts")
                    samples[index] = row
                except (TypeError, ValueError, KeyError, OverflowError) as error:
                    raise ValueError(f"{path} line {line} — {error}") from error
    for cell, samples in groups.items():
        if len(samples) != REPEATS:
            raise ValueError(f"incomplete {cell} — got {len(samples)} of {REPEATS}")
    return {cell: summarize(cell, list(samples.values())) for cell, samples in groups.items()}


def summarize(cell, rows):
    wall = "stage_ms" if cell.experiment == "dag" else "host_ms"
    result = dict(cell._asdict(), workers=rows[0]["workers"], n=len(rows), wall_metric=wall,
                  input_checksum=rows[0]["input_checksum"], matches=rows[0]["matches"],
                  peak_device_bytes=max(row["peak_device_bytes"] for row in rows))
    # Median reduces the influence of isolated slow runs. Nearest-rank p95
    # preserves an observed tail latency and min/max expose the full spread.
    for label, field in (("device", "device_ms"), ("wall", wall)):
        values = sorted(row[field] for row in rows)
        for name, value in [("median", median(values)), ("p95", values[math.ceil(.95 * len(rows)) - 1]),
                            ("mean", mean(values)), ("min", values[0]), ("max", values[-1])]:
            result[f"{label}_{name}_ms"] = value
    for field in ("scans", "steals", "misses", "claims"):
        result[f"mean_{field}"] = mean(r[field] for r in rows) if cell.experiment == "dag" else ""
    return result


def report(groups):
    lines = [
        "# E2 · Join materialization and task scheduling", "",
        "[Pipeline samples](pipeline.jsonl) · [Task samples](dag.jsonl) · "
        "[All configurations and statistics](ablations.csv)", "",
        "Each cell has 30 verified measurements after five warmups. The tables use 128 threads, "
        "4,096 matches per tile and occupancy-derived persistent grids. Direct launches use "
        "one block per tile. The CSV includes the geometry sweeps, single-worker tests, "
        "median, nearest-rank p95, mean and min–max spread. All times are milliseconds.", "",
        "Each timing cell shows **device median / device p95 / host median**. "
        "Ratios divide the first device median by the second. Above 1× favors the second method. "
        "These stage measurements do not establish an end-to-end routing decision.", "",
        "## Join expansion and grouping", "",
        "Separate launches write and consume row pairs. Combined dispatch does the same work "
        "in one persistent kernel with a block barrier per tile. That comparison includes cache "
        "locality and scheduling effects alongside launch count. Fusion avoids the pair buffer. "
        "Host time spans submission through synchronization. Input setup, clearing aggregates "
        "and validation are outside the interval.", "",
        "| Input | Backend | Separate | Fused | Combined | Separate / fused | Separate / combined |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def timing(row):
        return " / ".join(f"{row[key]:.5g}" for key in
                          ("device_median_ms", "device_p95_ms", "wall_median_ms"))

    def ratio(a, b):
        return f"{a['device_median_ms'] / b['device_median_ms']:.3f}×"

    for scale, (skew, shuffled), backend in product(SCALES, INPUTS, ("direct", "persistent")):
        name = f"{scale}× {skew}" + (" held out" if shuffled else "")
        grid = "tiles" if backend == "direct" else "occupancy"
        key = Cell("pipeline", scale, skew, shuffled, 128, 4096, grid, backend, "separate")
        separate, fused = groups[key], groups[key._replace(policy="fused")]
        combined = groups.get(key._replace(policy="combined"))
        lines.append(f"| {name} | {backend} | {timing(separate)} | {timing(fused)} | "
                     f"{timing(combined) if combined else '—'} | {ratio(separate, fused)} | "
                     f"{ratio(separate, combined) if combined else '—'} |")

    lines += ["", "## Scheduling the same task graph", "",
              "All policies use the same 49 tasks on concentrated inputs. Device time covers "
              "the worker kernel. The host stage includes graph setup and completion checks. "
              "Held-out rows shuffle probes with seed 2027 and preserve all matches.", "",
              "| Input | Counter | Hints | Stealing | Counter / hints | Counter / stealing |",
              "|---|---:|---:|---:|---:|---:|"]
    for scale, shuffled in product(SCALES, (False, True)):
        name = f"{scale}× " + ("held out" if shuffled else "ordered")
        key = Cell("dag", scale, "concentrated", shuffled, 128, 4096, "occupancy", "tasks", "counter")
        counter, hints, stealing = (groups[key._replace(policy=p)] for p in ("counter", "hints", "stealing"))
        lines.append(f"| {name} | {timing(counter)} | {timing(hints)} | {timing(stealing)} | "
                     f"{ratio(counter, hints)} | {ratio(counter, stealing)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    try:
        groups = load(directory)
        with (directory / "ablations.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, lineterminator="\n", fieldnames=next(iter(groups.values())).keys())
            writer.writeheader()
            writer.writerows(groups.values())
        (directory / "ablations.md").write_text(report(groups), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
