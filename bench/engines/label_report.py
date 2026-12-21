"""Report end-to-end plan timings alongside the number of group updates."""

import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev
import sys

# Pin the independently reconstructed workload before collecting timings.
WORK = {"tape": (2100176, 262144, 209960, 194345), "selective": (104604, 131072, 62422, 62390),
        "hot": (7552136, 524288, 136480, 88566)}
PLANS = ("join", "symbol", "combined")


def report(root):
    source = Path(__file__).resolve().parents[2] / "reports/engines/cases.json"
    cases = json.loads(source.read_text())["cases"]
    samples = {(case, plan): {} for case in WORK for plan in PLANS}
    for line in (root / "labels.jsonl").read_text().splitlines():
        row = json.loads(line)
        case, plan, i, ms = (row[key] for key in ("case", "plan", "iteration", "ms"))
        slot = samples[case, plan]
        sizes = tuple(row[key] for key in ("logical", "labels", "active", "combined"))
        if (row["verified"] is not True or sizes != WORK[case] or type(i) is not int
                or i not in range(-1, 30) or i in slot or row["input_checksum"] != cases[case]["checksum"]
                or type(ms) not in (float, int) or not isfinite(ms) or ms <= 0):
            raise ValueError("invalid label sample")
        slot[i] = ms

    lines = [
        "# Multiplicity on the trade tape", "",
        "[Raw samples](labels.jsonl) · [Run manifest](manifest.json) · "
        "[Method](../../docs/decisions/017-label-multiplicity.md)", "",
        "The original join visits every logical match. The symbol plan groups selected trades "
        "before visiting the label array. The combined plan also groups identical labels within "
        "each warp. Both scan all labels. Counts below are derived from the input columns and "
        "warp boundaries, independent of the timer. An update adds both turnover and count.", "",
        "| Tape | Logical matches | Labels scanned | Symbol updates to portfolios | Combined updates to portfolios |",
        "|---|---:|---:|---:|---:|",
    ]
    for case, counts in WORK.items():
        lines.append(f"| {case} | " + " | ".join(f"{x:,}" for x in counts) + " |")
    lines += ["", "## Host-to-host milliseconds", "",
              "One T4, five warmups and 30 interleaved measurements per plan after the first call. "
              "All calls include transfer and host result materialization. All answers match DuckDB. "
              "First calls share runtime state. The p95 is observation 29 in sorted order.", "",
              "| Tape | Plan | Median | p95 | Mean | Sample SD | First |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (case, plan), slot in samples.items():
        if len(slot) != 31:
            raise ValueError(f"incomplete matrix for {case}/{plan}")
        first = slot.pop(-1)
        times = sorted(slot.values())
        stats = median(times), times[28], mean(times), stdev(times), first
        lines.append(f"| {case} | {plan} | " + " | ".join(f"{v:.4f}" for v in stats) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
