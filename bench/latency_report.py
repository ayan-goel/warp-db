"""Validate a complete E1 query run and write adjacent Markdown and SVG files."""

import argparse
import json
import math
import os
import re
from itertools import product
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple
from urllib.parse import quote


MODES = {
    "rows": ("Rows", "direct", "rows"),
    "tiles": ("Tiles", "direct", "tiles"),
    "graph": ("Graph", "graph", "tiles"),
    "grid-stride": ("Grid-stride", "direct", "grid-stride"),
    "persistent": ("Persistent", "persistent", "counter"),
    "tasks": ("Tasks", "tasks", "hints"),
}
CONVENTIONAL = ("rows", "tiles", "graph", "grid-stride")
SKEW = {"uniform": "Uniform", "concentrated": "Concentrated", "single-key": "Single key"}
CASES = tuple(product((False, True), SKEW))
RUNS = 30


class Summary(NamedTuple):
    cold: float
    median: float
    p95: float
    mean: float
    minimum: float
    maximum: float


def summarize(samples):
    # Keep first-use effects out of the median. Nearest-rank p95 preserves an
    # observed tail value while the range exposes extremes in the 30 trials.
    times = sorted(samples[i] for i in range(RUNS))
    return Summary(samples[-1], median(times), times[math.ceil(0.95 * RUNS) - 1],
                   mean(times), times[0], times[-1])


def load(path):
    groups = {key: {} for key in product(CASES, MODES)}
    checksums = {}
    fixed = {"query_id": "E1", "input_rows": 65_536, "build_rows": 1_048_576,
             "matches": 1_048_576, "seed": 42, "status": "ok"}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                case = row["shuffled"], row["distribution"]
                mode = row["mode"]
                samples = groups[case, mode]
                if type(case[0]) is not bool or row["verified"] is not True:
                    raise ValueError("invalid probe order or unverified result")
                if any(row[k] != v for k, v in fixed.items()):
                    raise ValueError("unexpected workload or status")
                if (row["backend"], row["policy"]) != MODES[mode][1:]:
                    raise ValueError("mode disagrees with backend or policy")
                # Never compare a mode with a baseline that ran on a different input.
                checksum = row["input_checksum"]
                if not re.fullmatch("[0-9a-f]{16}", checksum) or checksums.setdefault(case, checksum) != checksum:
                    raise ValueError("invalid or inconsistent input checksum")
                index = row["iteration"]
                if type(index) is not int or index not in range(-1, RUNS) or index in samples:
                    raise ValueError("invalid or duplicate iteration")
                if row["phase"] != ("cold" if index == -1 else "measured"):
                    raise ValueError("phase disagrees with iteration")
                ms = row["end_to_end_ms"]
                if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError("expected positive finite query latency")
                samples[index] = ms
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path} line {number} — {error}") from error

    for key, samples in groups.items():
        if len(samples) != RUNS + 1:
            raise ValueError(f"{key} needs one cold and {RUNS} measured trials")
    return {key: summarize(samples) for key, samples in groups.items()}


def label(case):
    shuffled, skew = case
    return f"{'Shuffled' if shuffled else 'Ordered'} · {SKEW[skew]}"


def chart(groups):
    # One scale spans all inputs. Log color spacing keeps typical latencies
    # legible when a single skewed join has an unusually slow row baseline.
    logs = [math.log(s.median) for s in groups.values()]
    low, high = min(logs), max(logs)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 490" role="img">',
        '<title>Median end-to-end query time by expansion mode and input</title>',
        '<rect width="1140" height="490" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="17" fill="#17334d">',
        '<text x="28" y="40" font-size="25" font-weight="bold">Median query latency</text>',
        '<text x="28" y="71">Milliseconds · 30 samples per cell · darker cells indicate slower queries on a log scale</text>',
    ]
    for col, (mode, (title, _, _)) in enumerate(MODES.items()):
        x = 260 + col * 143
        svg.append(f'<text x="{x+69}" y="112" text-anchor="middle">{title}</text>')
        for index, case in enumerate(CASES):
            y = 127 + index * 55 + int(case[0]) * 10
            if col == 0:
                svg.append(f'<text x="28" y="{y+31}">{label(case)}</text>')
            ms = groups[case, mode].median
            fraction = (math.log(ms) - low) / max(high - low, math.log(1.25))
            rgb = [round(a + (b - a) * fraction) for a, b in zip((226, 244, 242), (17, 64, 101))]
            ink = "white" if fraction > 0.61 else "#05111f"
            svg.append(f'<rect x="{x}" y="{y}" width="138" height="50" rx="5" fill="rgb{tuple(rgb)}"/>')
            svg.append(f'<text x="{x+69}" y="{y+31}" text-anchor="middle" font-weight="bold" '
                       f'fill="{ink}">{ms:.5g}</text>')
    return "\n".join(svg + ["</g></svg>", ""])


def comparisons(groups):
    # Keep the median winner fixed for both comparisons. Picking the best p95
    # independently would compare the candidate to two different configurations.
    for case in CASES:
        best = min(CONVENTIONAL, key=lambda mode: groups[case, mode].median)
        base = groups[case, best]
        cells = [label(case), MODES[best][0], f"{base.median:.5g}"]
        for mode in ("persistent", "tasks"):
            candidate = groups[case, mode]
            cells += [f"{base.median / candidate.median:.4f}×",
                      f"{candidate.p95 / base.p95 - 1:+.2%}"]
        yield "| " + " | ".join(cells) + " |"


def report(groups, path, metadata):
    links = f"[Raw samples]({quote(path.name)})"
    if metadata:
        links += f" · [Run manifest]({quote(os.path.relpath(metadata, path.parent))})"
    lines = [
        "# E1 · End-to-end query latency", "", links, "",
        "Each query starts with 65,536 trades and 1,048,576 labels in host memory. "
        "The six modes change how the GPU expands 1,048,576 matches. The host clock "
        "includes allocation, transfers, selection, probing, schedule construction, "
        "expansion, finalization, synchronization and teardown. Input generation, "
        "checksums and CPU verification are outside the interval.", "",
        "Graph mode captures and instantiates a graph for each query and replays it "
        "once. Its time includes that setup. Reusing a graph across queries would "
        "require a separate measurement.", "",
        f"![Median query latency]({quote(path.with_suffix('.svg').name)})", "",
        "## Comparison with the fastest conventional mode", "",
        "For each input, the baseline has the lowest median among rows, tiles, graph "
        "and grid-stride. Speedup divides that median by the candidate median. "
        "Values below 1× indicate a slowdown. Positive p95 changes mean higher tail "
        "latency relative to the same baseline.", "",
        "| Input | Baseline | Median (ms) | Persistent | p95 change | Tasks | p95 change |",
        "|---|---|---:|---:|---:|---:|---:|", *comparisons(groups), "",
        "These are descriptive ratios on the same six workloads used to select "
        "the baselines. Small differences may reflect run-to-run noise. Automatic "
        "routing requires independent held-out inputs, all correctness checks, at "
        "least 10% lower median latency and at most 5% p95 regression. This run "
        "alone cannot qualify a default policy.", "",
        "## Verified samples", "",
        "All times are milliseconds. Cold is the first call per configuration in "
        "one shared process. It excludes Modal worker startup. After five warmups, "
        "each configuration contributes 30 measured calls in randomized mode order. The "
        "p95 is the 29th sorted observation.", "",
        "| Input | Mode | Cold | Median | p95 | Mean | Range |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (case, mode), s in groups.items():
        lines.append(f"| {label(case)} | {MODES[mode][0]} | {s.cold:.5g} | {s.median:.5g} | "
                     f"{s.p95:.5g} | {s.mean:.5g} | {s.minimum:.5g}–{s.maximum:.5g} |")
    return "\n".join(lines) + "\n"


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
