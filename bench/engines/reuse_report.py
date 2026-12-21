"""Separate repeated-query latency from setup and GPU residency."""

from pathlib import Path
import sys

if __package__:
    from .report import LABELS, load
    from .chart import draw
else:
    from report import LABELS, load
    from chart import draw


def write(directory):
    info, stats = load(directory)
    chart = {}
    lines = [
        "# Repeated queries on a fixed snapshot", "",
        "[Hardware](manifest.json) · [Inputs and answers](cases.json) · [Raw samples](engines.jsonl) · "
        "[Protocol](../../docs/decisions/018-prepared.md)", "",
        "All values are milliseconds. Each invocation recomputes its result. The baseline "
        "allocates resources and uploads host columns each time. The pinned plan reuses a stream "
        "and scratch space but uploads its full page-locked snapshot on every call. The resident "
        "plan keeps input columns on the GPU. Both return host results. Setup is measured once "
        "after common host registration and excluded from the query medians.", "",
        "## WarpDB latency by input location", "",
        "| Workload | Baseline | Pinned | Pinned speedup | Resident | Pinned setup | Resident setup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case, label in LABELS.items():
        base, pinned, resident = (stats[case, k][0] for k in ("WarpDB", "WarpDB pinned", "WarpDB resident"))
        setup = info["cases"][case]["preparation_ms"]
        lines.append(f"| {label} | {base:.4f} | {pinned:.4f} | {base/pinned:.2f}× | {resident:.4f} | "
                     f"{setup['WarpDB pinned']:.3f} | {setup['WarpDB resident']:.3f} |")
    lines += [
        "", "## Engine comparison", "",
        "![Pinned host query medians](comparison.svg)", "",
        "One T4 and four CPU cores on Modal. DuckDB uses four threads. WarpDB uses compiled "
        "queries, DuckDB uses prepared SQL and cuDF uses dataframe expressions. Tape rows use "
        "symbol preaggregation for WarpDB and the lower observed median across both plans for each "
        "competitor. The last two columns have GPU input already loaded. Compare them separately "
        "from the first three columns. No general SQL or official TPC-H performance claim applies.", "",
        "| Workload | Pinned WarpDB | DuckDB | cuDF host | Resident WarpDB | Resident cuDF |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case, label in LABELS.items():
        columns = ["WarpDB pinned", "DuckDB", "cuDF", "WarpDB resident", "cuDF resident"]
        values = [min(stats[case, key][0] for key in (k, k + " join") if (case, key) in stats)
                  for k in columns]
        chart[case] = values[:3]
        lines.append(f"| {label} | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    draw(directory / "comparison.svg", LABELS, chart, pinned=True)
    lines += [
        "", "## Per-plan statistics", "",
        "The first call for each plan shares process state. Five warmups precede 30 measured "
        "rounds shuffled with seed 42. Every result must equal the original DuckDB query. "
        "The median limits the influence of outliers. The p95 is observation 29 in sorted order. "
        "SD is the sample standard deviation. Unmarked trade plans aggregate by symbol. "
        "Rows marked join use the original join first.", "",
        "| Input | Plan | Median | p95 | Mean | SD | First |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (case, plan), values in stats.items():
        lines.append(f"| {LABELS[case]} | {plan} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    (directory / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
