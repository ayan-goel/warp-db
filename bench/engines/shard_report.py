"""Validate the previous dense exchange and prepared rank variants together."""

import json
import math
from pathlib import Path
import sys

if __package__:
    from .scale_report import CASES, load
else:
    from scale_report import CASES, load


def write(root):
    setup = json.loads((root / "setup.json").read_text())
    if len(setup) != 2 or json.loads((root / "manifest.json").read_text())["suite"] != "shards":
        raise ValueError("missing two-rank run")
    checksums = {}
    runs = {name: load(root / f"{name}.jsonl", name, checksums)
            for name in ("dense", "pinned", "resident")}
    lines = [
        "# Direct portfolio totals on two T4s", "",
        "[Environment](manifest.json) · [Setup](setup.json) · [Original dense](dense.jsonl) · "
        "[Pinned](pinned.jsonl) · [Resident](resident.jsonl) · "
        "[Method](../../docs/decisions/019-direct-partials.md)", "",
        "The coordinator starts with partitioned trades and replicated labels on one host. "
        "It times dispatch through the final host top ten. The original path sorts local rows "
        "before packing them. Both prepared paths send unsorted sums and counts directly. "
        "Pinned input is uploaded each time. Resident input stays on the GPU between calls. "
        "All three paths send the same number of portfolio totals through process pipes.", "",
        "| Path | One GPU ms | Two GPUs ms | Strong speedup | Efficiency | Weak ms | Weak latency change |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cases in runs.items():
        single, strong, weak = (cases[k].elapsed for k in ("single", "strong", "weak"))
        lines.append(f"| {name} | {single:.4f} | {strong:.4f} | {single / strong:.3f}× | "
                     f"{single / strong / 2:.1%} | {weak:.4f} | {weak / single - 1:+.1%} |")
    lines += [
        "", "The single and strong runs use the same 1,048,576 trades. Weak scaling doubles "
        "the trades to 2,097,152. Each rank keeps 262,144 labels. The default tape targets "
        "50% selectivity and draws 80% of trades from the first 1% of symbols. This measures "
        "one host with two workers, with no inter-host transport.", "",
        "All local totals are checked against the original dense path before measurement. "
        "Every final answer must match single-threaded DuckDB. Five warmups precede 30 "
        "shuffled rounds per configuration. The p95 is observation 29 in sorted order. "
        "Each incremental setup time is for one snapshot after host registration. "
        "Rank times end before IPC. Slowest uses the larger rank interval per round.", "",
        "| Path | Case | Median ms | p95 ms | Mean ms | SD ms | Rank medians ms | Slowest median ms | Rank setup ms |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for name, cases in runs.items():
        for case, row in cases.items():
            costs = [] if name == "dense" else [setup[i][case][name] for i in range(CASES[case][0])]
            if not all(math.isfinite(x) and x > 0 for x in costs):
                raise ValueError("invalid setup time")
            prep = ", ".join(f"{ms:.4f}" for ms in costs) or "—"
            ranks = ", ".join(f"{ms:.4f}" for ms in row.rank_ms)
            lines.append(f"| {name} | {case} | {row.elapsed:.4f} | {row.p95:.4f} | "
                         f"{row.average:.4f} | {row.deviation:.4f} | {ranks} | {row.slowest:.4f} | {prep} |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
