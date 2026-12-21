"""Reject incomplete matrices before rendering benchmark tables."""

import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __package__:
    from .chart import draw
else:
    from chart import draw

LABELS = {"tape": "Trade tape", "selective": "Selective tape", "hot": "Hot tape",
          "q6-1x": "Q6-derived · 1×", "q6-4x": "Q6-derived · 4×",
          "q3-1x": "Q3-derived · 1×", "q3-4x": "Q3-derived · 4×"}
PRIMARY = ("WarpDB", "DuckDB", "cuDF")
VARIANTS = (*PRIMARY, "cuDF resident")


def load(directory):
    info = json.loads((directory / "cases.json").read_text())
    meta = json.loads((directory / "manifest.json").read_text())
    if (set(info["cases"]) != set(LABELS) or info["threads"] != 4 or info["rounds"] != 30 or
            info["warmups"] != 5 or meta["suite"] not in ("engines", "reuse", "compact", "fast", "grouped") or not meta["commit"]):
        raise ValueError("invalid benchmark manifest")
    samples = {}
    for name, case in info["cases"].items():
        variants = list(VARIANTS)
        if case["query"] == "tape":
            variants += [x + " join" for x in VARIANTS]
        if meta["suite"] in ("reuse", "compact", "fast", "grouped"):
            prepared = ["WarpDB pinned", "WarpDB resident"]
            if meta["suite"] in ("compact", "fast", "grouped") and name.startswith("q6-"):
                prepared.append("WarpDB compact")
            if meta["suite"] in ("fast", "grouped"):
                prepared.extend(["WarpDB fast pinned", "WarpDB fast resident"])
            if meta["suite"] == "grouped" and case["query"] in ("q3", "tape"):
                prepared.append("WarpDB grouped resident")
                if case["query"] == "q3":
                    prepared.append("WarpDB grouped pinned")
            variants += prepared
            for key in prepared:
                ms = case["preparation_ms"][key]
                if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError("bad preparation time")
        if set(case["engines"]) != set(variants):
            raise ValueError(f"{name} missing plans")
        for variant in variants:
            samples[name, variant] = {}
    for line in (directory / "engines.jsonl").read_text().splitlines():
        r = json.loads(line)
        case, engine, i, ms = r["case"], r["engine"], r["iteration"], r["ms"]
        slot = samples[case, engine]
        phase = "first" if i == -1 else "measured"
        if (type(i) is not int or i in slot or i not in range(-1, 30) or r["phase"] != phase or
                r["verified"] is not True or type(ms) not in (int, float) or
                not math.isfinite(ms) or ms <= 0 or r["input_checksum"] != info["cases"][case]["checksum"]):
            raise ValueError(f"invalid record for {case}/{engine}/{i}")
        slot[i] = ms
    results = {}
    for key, slot in samples.items():
        if len(slot) != 31:
            raise ValueError(f"missing observations for {key}")
        # Keep first calls separate. Nearest rank selects sample 29 of 30
        # for p95 without interpolating unobserved tail latencies.
        first = slot.pop(-1)
        values = sorted(slot.values())
        results[key] = (median(values), values[28], mean(values), stdev(values), first)
    return info, results


def write(directory):
    info, stats = load(directory)
    fastest = {}
    for case in LABELS:
        fastest[case] = []
        for engine in PRIMARY:
            keys = [k for k in (engine, engine + " join") if (case, k) in stats]
            fastest[case].append(min(stats[case, k][0] for k in keys))
    draw(directory / "comparison.svg", LABELS, fastest)
    lines = [
        "# Host-to-host query latency", "",
        "[Hardware and build](manifest.json) · [Inputs and exact answers](cases.json) · "
        "[Verified samples](engines.jsonl) · [Reproduction](../../SPEC.md#engine-comparisons)", "",
        "![Engine medians](comparison.svg)", "",
        "The table uses the lower observed median of two explicit trade plans per engine. "
        "Q3 and Q6 have one plan each. These are retrospective comparisons on generated inputs. "
        "There is no automatic plan selection.", "",
        "| Workload | WarpDB ms | DuckDB ms | cuDF ms | Fastest median |",
        "|---|---:|---:|---:|---|",
    ]
    for case, values in fastest.items():
        winner = PRIMARY[values.index(min(values))]
        lines.append(f"| {LABELS[case]} | " + " | ".join(f"{x:.3f}" for x in values) + f" | {winner} |")
    lines += [
        "", "## Method", "",
        f"One T4, four CPU cores, DuckDB {info['duckdb']} with four threads and cuDF {info['cudf']}. "
        "Times start with host columns available and end with Python integer results. "
        "They include GPU allocation, upload, computation, synchronization and result retrieval. "
        "The resident cuDF rows below start with device tables and are excluded from the chart.", "",
        "WarpDB uses typed, compiled plans. DuckDB executes prepared SQL over registered NumPy arrays. "
        "cuDF executes Python dataframe expressions. Input generation, engine startup, host registration, "
        "SQL preparation and validation are outside the timer. cuDF dataframe construction from "
        "host columns is included except for the separately labeled resident measurements. "
        "All methods run in one process and can reuse runtime caches.", "",
        "Each plan has a recorded first call followed by five warmups. "
        "Thirty shuffled rounds use seed 42. Every invocation must return the same exact answer "
        "as the original DuckDB query. First calls share process state. Standard deviation is "
        "the sample standard deviation. The p95 is the 29th ordered observation.", "",
        "Trade inputs have 1,048,576 trades. The default, selective and hot cases target "
        "50%, 5% and 90% timestamp selectivity. The unmarked plans aggregate by symbol before "
        "the label join. Rows marked join use the original join followed by grouping. "
        "The Q6 and Q3 derivatives use 1,048,576 and 4,194,304 line items. "
        "WarpDB exploits dense zero-based IDs for Q3. These are custom workloads with integer "
        "arithmetic and synthetic dates. See the [schema and assumptions](../../docs/decisions/014-analytics.md).",
        "", "## All measured plans", "",
        "| Input | Engine | Median ms | p95 ms | Mean ms | SD ms | First ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (case, engine), row in stats.items():
        lines.append(f"| {LABELS[case]} | {engine} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    (directory / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
