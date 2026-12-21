"""Validate the complete scale experiment and render its adjacent report."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median, stdev
from typing import NamedTuple

CASES = {"single": (1, 1_048_576), "strong": (2, 1_048_576), "weak": (2, 2_097_152)}
SAMPLES = 30


class Summary(NamedTuple):
    elapsed: float
    p95: float
    slowest: float
    rank_ms: tuple
    average: float
    deviation: float


def summarize(samples):
    # Interleaving limits drift. Medians reduce sensitivity to slow outliers,
    # and nearest-rank p95 preserves an observed sample in the upper tail.
    times = sorted(row["end_to_end_ms"] for row in samples)
    ranks = zip(*(row["rank_ms"] for row in samples))
    return Summary(median(times), times[math.ceil(0.95 * SAMPLES) - 1],
                   median(row["slowest_rank_ms"] for row in samples),
                   tuple(median(rank) for rank in ranks), mean(times), stdev(times))


def load(path, layout=None, checksums=None):
    samples = {name: {} for name in CASES}
    checksums = {} if checksums is None else checksums
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                name, i = row["case"], row["iteration"]
                ranks, trades = CASES[name]
                if row.get("layout") != layout:
                    raise ValueError("unexpected group representation")
                if type(i) is not int or i not in range(SAMPLES) or i in samples[name]:
                    raise ValueError("invalid or duplicate iteration")
                if row["verified"] is not True or row["seed"] != 42:
                    raise ValueError("unverified sample or unexpected round seed")
                if any(type(row[k]) is not int for k in ("ranks", "input_rows", "build_rows")):
                    raise ValueError("invalid dimensions")
                if (row["ranks"], row["input_rows"]) != CASES[name] or row["build_rows"] != 262144:
                    raise ValueError("wrong scale")
                if row["rank_rows"] != [trades // ranks] * ranks:
                    raise ValueError("wrong shard sizes")
                if len(row["rank_groups"]) != ranks or len(row["rank_ms"]) != ranks:
                    raise ValueError("missing rank measurement")
                if any(type(n) is not int or not 0 <= n <= 4096 for n in row["rank_groups"]):
                    raise ValueError("invalid partial group count")
                total, slowest = row["end_to_end_ms"], row["slowest_rank_ms"]
                for ms in [total, slowest, *row["rank_ms"]]:
                    if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                        raise ValueError("invalid elapsed time")
                if max(row["rank_ms"]) != slowest or slowest > total:
                    raise ValueError("inconsistent worker intervals")
                # The single-GPU baseline and strong run must use identical data.
                digest = row["input_checksum"]
                if not re.fullmatch("[0-9a-f]{64}", digest) or checksums.setdefault(trades, digest) != digest:
                    raise ValueError("missing or inconsistent input checksum")
                samples[name][i] = row
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                raise ValueError(f"{path} line {number} — {error}") from error
    if any(len(rows) != SAMPLES for rows in samples.values()):
        raise ValueError("each case requires exactly 30 verified rounds")
    if len(set(checksums.values())) != 2:
        raise ValueError("expected two distinct trade datasets")
    return {case: summarize(rows.values()) for case, rows in samples.items()}


def figure(stats):
    single, strong, weak = (stats[name] for name in CASES)
    high = max(row.p95 for row in stats.values())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="930" height="385" viewBox="0 0 930 385">',
        '<title>One-host strong and weak scaling of the tape query</title>',
        '<rect width="930" height="385" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#18324a" font-size="16">',
        '<text x="26" y="34" font-size="23" font-weight="bold">End-to-end latency</text>',
        '<text x="26" y="62">Bars show median time in milliseconds. Dots show p95. Lower is faster.</text>',
    ]
    for y, title, pair, color in [(100, "Strong scaling · 1,048,576 trades total", strong, "#1662a7"),
                                  (245, "Weak scaling · 1,048,576 trades per GPU", weak, "#00766b")]:
        svg.append(f'<text x="26" y="{y}" font-weight="bold">{title}</text>')
        for i, row in enumerate((single, pair)):
            cy = y + 38 + 43 * i
            width = 595 * row.elapsed / high
            dot = 120 + 595 * row.p95 / high
            label = "1 GPU" if not i else "2 GPUs"
            svg.extend([
                f'<text x="26" y="{cy+5}">{label}</text>',
                f'<rect x="120" y="{cy-12}" width="{width:.2f}" height="24" fill="{color}"/>',
                f'<circle cx="{dot:.2f}" cy="{cy}" r="6" fill="#142d43" stroke="white"/>',
                f'<text x="737" y="{cy+5}">{row.elapsed:.4g} · p95 {row.p95:.4g}</text>',
            ])
    return "\n".join(svg + ["</g></svg>", ""])


def report(stats, control=None):
    single, strong, weak = (stats[name] for name in CASES)
    speedup = single.elapsed / strong.elapsed
    change = weak.elapsed / single.elapsed - 1
    lines = [
        "# Trade tape scaling on one host", "",
        "[Hardware and topology](manifest.json) · [Raw measurements](scale.jsonl)", "",
        f"At fixed input size, the median two-GPU speedup was **{speedup:.3f}×** "
        f"with **{speedup / 2:.1%}** parallel efficiency. At fixed trades per GPU, "
        f"the median latency changed by **{change:+.1%}** when doubling total trades.", "",
        "![Strong and weak scaling latencies](scale.svg)", "",
        "| Case | GPUs | Trades | Trades per GPU | Median (ms) | p95 (ms) | Rank medians (ms) | Median slowest rank (ms) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for case, (ranks, rows) in CASES.items():
        row = stats[case]
        times = ", ".join(f"{ms:.5g}" for ms in row.rank_ms)
        lines.append(f"| {case.title()} | {ranks} | {rows:,} | {rows//ranks:,} | {row.elapsed:.5g} "
                     f"| {row.p95:.5g} | {times} | {row.slowest:.5g} |")
    if control is not None:
        lines.extend([
            "", "## Cost of returning portfolio groups", "",
            "The same workers alternated [Python tuples](control.jsonl) and two dense int64 "
            "columns per rank in shuffled order. Both paths return every group, merge and then "
            "apply the global limit. Ratios divide the tuple median by the dense median. "
            "The chart above uses dense results only.", "",
            "| Case | Tuples ms | Tuples p95 ms | Dense ms | Dense p95 ms | Speedup |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for case, row in stats.items():
            old = control[case]
            lines.append(f"| {case.title()} | {old.elapsed:.4f} | {old.p95:.4f} | "
                         f"{row.elapsed:.4f} | {row.p95:.4f} | {old.elapsed/row.elapsed:.3f}× |")
    lines += ["", "## Variability", "",
              "| Layout | Case | Mean ms | Sample SD ms |", "|---|---|---:|---:|"]
    layouts = [("Dense", stats), ("Tuples", control)] if control else [("Tuples", stats)]
    for label, series in layouts:
        for case, row in series.items():
            lines.append(f"| {label} | {case.title()} | {row.average:.4f} | {row.deviation:.4f} |")
    lines.extend([
        "", "## What the clock includes", "",
        "The generator targets 50% timestamp selectivity and draws 80% of trades from the "
        "hottest 1% of symbols. The remaining draws cover all symbols. Both T4s communicate "
        "through the host coordinator. See the manifest for the physical topology probe.", "",
        "Each worker process starts with a disjoint host trade slice and a full copy of the "
        "262,144 labels. Generation, partitioning, replication, and host registration precede timing. "
        "The same one-GPU measurement is the baseline for both comparisons.", "",
        "The host clock covers dispatch, device allocation, uploads, dense aggregation, "
        "returning all local groups through process pipes, the global host merge, ordering, "
        "and limit. Rank intervals cover each native call and its Python result conversion. "
        "They exclude pipe transfers. The slowest rank is selected within each round before "
        "taking the median.", "",
        "Five warmups precede 30 measured rounds per case. Seed 42 shuffles case order "
        "within each round. Every result is checked against single-threaded DuckDB outside "
        "the measured interval. The p95 is the 29th sorted observation.", "",
        "Strong speedup divides the single-GPU median by the two-GPU median on the identical "
        "input. Efficiency divides that ratio by two. Weak scaling keeps the trade count per "
        "GPU and replicated label count fixed. These runs do not measure inter-host exchange.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    try:
        if not (root / "manifest.json").is_file():
            raise ValueError("missing run manifest")
        control = None
        if (root / "control.jsonl").is_file():
            checksums = {}
            control = load(root / "control.jsonl", "rows", checksums)
            results = load(root / "scale.jsonl", "dense", checksums)
        else:
            results = load(root / "scale.jsonl")
        (root / "scale.svg").write_text(figure(results), encoding="utf-8")
        (root / "scale.md").write_text(report(results, control), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))
