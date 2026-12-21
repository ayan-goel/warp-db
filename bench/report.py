"""Render a complete E1 expansion run beside its JSONL source."""

import argparse
import json
import math
import os
from itertools import product
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote


MODES = {
    "rows": ("Rows", "#215ab0"),
    "tiles": ("Tiles", "#00806c"),
    "graph": ("Graph replay", "#9847b2"),
    "grid-stride": ("Grid-stride", "#bd6200"),
    "persistent": ("Persistent", "#c52f55"),
}
SKEW = {"uniform": "Uniform", "concentrated": "Concentrated", "single-key": "Single key"}
PANELS = ("Ordered probes", "Shuffled probes")
RUNS = 30


def load(path):
    # Predeclare all groups so an entirely missing mode cannot disappear from the chart.
    groups = {key: {} for key in product((False, True), SKEW, MODES)}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                key = row["shuffled"], row["distribution"], row["mode"]
                samples = groups[key]
                index = row["iteration"]
                if type(key[0]) is not bool or type(index) is not int or index in samples:
                    raise ValueError("invalid order or duplicate/invalid iteration")
                if row["verified"] is not True or row["matches"] != 1_048_576:
                    raise ValueError("unverified or incorrect E1 match count")
                for field in ("device_ms", "setup_ms"):
                    value = row[field]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid {field}")
                if row["device_ms"] == 0:
                    raise ValueError("log plot requires positive device times")
                if type(row["peak_device_bytes"]) is not int or row["peak_device_bytes"] <= 0:
                    raise ValueError("invalid peak device bytes")
                samples[index] = row
            except (KeyError, ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{path} line {number} — {error}") from error

    # The same iteration set in every group prevents missing or repeated trials
    # from giving a configuration more weight in this fixed 30-run experiment.
    indices = next(iter(groups.values())).keys()
    if indices not in (set(range(RUNS)), set(range(1, RUNS + 1))):
        raise ValueError(f"expected {RUNS} consecutive iterations starting at 0 or 1")
    for key, samples in groups.items():
        if samples.keys() != indices:
            raise ValueError(f"{key} requires the same {RUNS} iterations as every other group")
    return {key: summarize(samples.values()) for key, samples in groups.items()}


def summarize(rows):
    # Median limits the effect of slow outliers. Nearest-rank p95 keeps an
    # observed tail value, with the full range exposing both extremes.
    times = sorted(row["device_ms"] for row in rows)
    return (median(times), times[math.ceil(0.95 * RUNS) - 1], mean(times),
            times[0], times[-1], median(row["setup_ms"] for row in rows),
            max(row["peak_device_bytes"] for row in rows))


def chart(groups):
    # Share a logarithmic axis across both panels. A minimum span keeps
    # small differences visible without exaggerating near-identical samples.
    values = [math.log10(stats[0]) for stats in groups.values()]
    padding = max(0.10, (0.7 - (max(values) - min(values))) / 2)
    low, high = min(values) - padding, max(values) + padding

    def y(log_ms):
        return 397 - 264 * (log_ms - low) / (high - low)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 512" role="img">',
        '<title>Median GPU expansion latency by join skew and probe order</title>',
        '<rect width="1120" height="512" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#172d46">',
        '<text x="32" y="38" font-size="25" font-weight="bold">Median GPU expansion latency</text>',
        '<text x="32" y="67" fill="#52677c">Milliseconds · log scale · 30 samples per point</text>',
    ]
    for panel, title in enumerate(PANELS):
        left = 86 + 546 * panel
        svg.append(f'<text x="{left+222}" y="108" text-anchor="middle" font-weight="bold">{title}</text>')
        previous = 1000
        for decade in range(math.floor(low), math.ceil(high)):
            for factor in (1, 2, 5):
                level = decade + math.log10(factor)
                line = y(level)
                if not low <= level <= high or previous - line < 28:
                    continue
                previous = line
                label = f"{factor * 10.0**decade:g}"
                svg.append(f'<path d="M{left} {line:.1f}h444" stroke="#d7e0eb"/>')
                svg.append(f'<text x="{left-10}" y="{line+5:.1f}" text-anchor="end">{label}</text>')

        for col, label in enumerate(SKEW.values()):
            svg.append(f'<text x="{left+74+148*col}" y="432" text-anchor="middle">{label}</text>')
        for i, (mode, (_, color)) in enumerate(MODES.items()):
            # Offset markers within each category so equal medians remain distinguishable.
            points = []
            for col, skew in enumerate(SKEW):
                value = groups[bool(panel), skew, mode][0]
                x = left + 74 + 148 * col + (i - 2) * 13
                points.append((x, y(math.log10(value))))
            coords = " ".join(f"{x},{v:.1f}" for x, v in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                       'stroke-width="1.8" opacity=".6"/>')
            for x, v in points:
                svg.append(f'<circle cx="{x}" cy="{v:.1f}" r="5.5" fill="{color}" stroke="white"/>')
    for i, (label, color) in enumerate(MODES.values()):
        x = 130 + 186 * i
        svg.append(f'<circle cx="{x}" cy="478" r="6" fill="{color}"/>')
        svg.append(f'<text x="{x+14}" y="484">{label}</text>')
    return "\n".join(svg + ["</g></svg>", ""])


def report(groups, path, metadata):
    links = f"[Raw timings]({quote(path.name)})"
    if metadata:
        links += f" · [Run manifest]({quote(os.path.relpath(metadata, path.parent))})"
    lines = [
        "# E1 · Join expansion under skew", "", links, "",
        "Each workload produces 1,048,576 matches from 65,536 trades. Uniform inputs "
        "spread matches across every trade. Concentrated inputs assign them to 1,024 "
        "trades and single-key inputs assign them to one.", "",
        "The five modes reuse the same match ranges within each workload. After five "
        "warmups, each mode contributes 30 verified samples in randomized order. "
        "CUDA events cover expansion into group accumulators, including the persistent "
        "cursor reset. They exclude input preparation, aggregate clearing and result "
        "transfers. These samples cannot establish end-to-end query speedups.", "",
        f"![Median latency by distribution and probe order]({quote(path.with_suffix('.svg').name)})", "",
        "All times are in milliseconds. The median describes a typical run. The p95 is "
        "the 29th sorted observation and the range spans the minimum and maximum. "
        "Setup is a separate host measurement of schedule construction, recorded "
        "once per configuration and repeated in the raw data. Peak bytes tracks "
        "the shared arena high-water mark and excludes external allocations.", "",
    ]
    for panel, title in enumerate(PANELS):
        lines.extend([f"## {title}", "",
                      "| Skew | Mode | Median | p95 | Mean | Range | Setup | Peak bytes |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for skew, mode in product(SKEW, MODES):
            mid, tail, avg, lo, hi, setup, peak = groups[bool(panel), skew, mode]
            lines.append(f"| {SKEW[skew]} | {MODES[mode][0]} | {mid:.5g} | {tail:.5g} | "
                         f"{avg:.5g} | {lo:.5g}–{hi:.5g} | {setup:.5g} | {peak:,} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    path = args.jsonl
    if path.suffix != ".jsonl" or (args.metadata and not args.metadata.is_file()):
        parser.error("supply a .jsonl input and an existing manifest if specified")
    try:
        groups = load(path)
        path.with_suffix(".svg").write_text(chart(groups), encoding="utf-8")
        path.with_suffix(".md").write_text(report(groups, path, args.metadata), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
