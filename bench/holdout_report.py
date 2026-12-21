"""Evaluate the fixed WarpDB routing thresholds against an E1 holdout run."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .latency_report import CONVENTIONAL, MODES, RUNS, SKEW, summarize
else:
    from latency_report import CONVENTIONAL, MODES, RUNS, SKEW, summarize


# Pin the generator outputs before inspecting measurements. Matching row counts
# alone cannot distinguish the held-out shuffle from the calibration order.
CHECKSUMS = {
    ("uniform", 1): "10d7cb7770808cfd",
    ("uniform", 2): "ba68011ad39bf525",
    ("uniform", 4): "8f4fa3842bd7e60d",
    ("concentrated", 1): "81d6ff630c4424fd",
    ("concentrated", 2): "6deebd9bbdb70525",
    ("concentrated", 4): "12ffe8210b350e0d",
    ("single-key", 1): "322684ff78ac24fd",
}


def load(path):
    groups = {key: {} for key in product(CHECKSUMS, MODES)}
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                scale = row["scale"]
                case = row["distribution"], scale
                trials = groups[case, row["mode"]]
                if row["verified"] is not True or row["status"] != "ok":
                    raise ValueError("failed or unverified query")
                if type(scale) is not int or row["input_checksum"] != CHECKSUMS[case]:
                    raise ValueError("unexpected holdout checksum or scale")
                if row["shuffled"] is not True or row["seed"] != 2027 or row["query_id"] != "E1":
                    raise ValueError("wrong query or probe order")
                if row["threads"] != 128 or row["tile_size"] != 4096:
                    raise ValueError("changed launch geometry")
                if (row["input_rows"] != 65_536 * scale or
                        row["build_rows"] != 1_048_576 * scale or row["matches"] != row["build_rows"]):
                    raise ValueError("unexpected workload shape")
                index = row["iteration"]
                if type(index) is not int or index not in range(-1, RUNS) or index in trials:
                    raise ValueError("invalid or repeated iteration")
                if row["phase"] != ("cold" if index == -1 else "measured"):
                    raise ValueError("phase disagrees with iteration")
                ms = row["end_to_end_ms"]
                if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError("invalid measured duration")
                trials[index] = ms
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path} line {line_no} — {error}") from error
    for key, trials in groups.items():
        if len(trials) != RUNS + 1:
            raise ValueError(f"{key} needs one cold and {RUNS} measured trials")
    return {key: summarize(trials) for key, trials in groups.items()}


def label(case):
    return f"{SKEW[case[0]]} {case[1]}×"


def decision(base, candidate):
    # SPEC §10 requires a material median gain over the fastest conventional
    # mode while bounding its p95 regression. Use raw times before rounding.
    return candidate.median <= 0.90 * base.median and candidate.p95 <= 1.05 * base.p95


def report(path, groups):
    comparisons = []
    passes = 0
    for case in CHECKSUMS:
        best = min(CONVENTIONAL, key=lambda name: groups[case, name].median)
        base = groups[case, best]
        for mode in ("persistent", "tasks"):
            candidate = groups[case, mode]
            passed = decision(base, candidate)
            passes += int(passed)
            comparisons.append(
                f"| {label(case)} | {MODES[best][0]} | {MODES[mode][0]} | "
                f"{base.median / candidate.median:.4f}× | {candidate.median / base.median - 1:+.2%} | "
                f"{candidate.p95 / base.p95 - 1:+.2%} | {'Pass' if passed else 'Fail'} |"
            )

    lines = [
        "# E1 · Held-out probe order", "", f"[Raw query timings]({quote(path.name)})", "",
        f"**Keep automatic routing disabled.** {passes} of {len(comparisons)} comparisons "
        "met both numerical thresholds. This probe order was held out from the original "
        "tile sweep. Other diagnostics share this seed and all inputs use the same "
        "query shape. A default change still requires independent query shapes and "
        "the remaining correctness checks.", "",
        "## Routing thresholds", "",
        "Each baseline has the lowest median among rows, tiles, graph and grid-stride "
        "on that input. Speedup is baseline median divided by candidate median. "
        "A pass requires at least 10% lower median and at most 5% higher p95 versus "
        "that same baseline. Positive time changes indicate regressions. These "
        "descriptive comparisons cannot resolve differences within timing noise.", "",
        "| Input | Baseline | Candidate | Speedup | Median change | p95 change | Thresholds |",
        "|---|---|---|---:|---:|---:|---|", *comparisons, "",
        "## End-to-end query latency", "",
        "The 1× input has 65,536 trades and 1,048,576 labels. Both tables scale together. "
        "Every input uses shuffle seed 2027, 128 threads per block and 4,096 matches "
        "per output tile where applicable. Timings include allocation, transfers, "
        "schedule setup, GPU work, synchronization and teardown. Graph mode captures "
        "and instantiates the graph on each call. CPU checks run outside the interval.", "",
        "All times are milliseconds. Cold is the first call per configuration in a "
        "shared process. Five warmups precede 30 interleaved measured calls. The "
        "median limits outlier influence, p95 is the 29th sorted observation "
        "and the range spans the minimum and maximum.", "",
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
    path = parser.parse_args().jsonl
    if path.suffix != ".jsonl":
        parser.error("expected a .jsonl file")
    try:
        text = report(path, load(path))
        path.with_suffix(".md").write_text(text, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
