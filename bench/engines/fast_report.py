"""Compare faster layouts with the original paths on the same allocation."""

from pathlib import Path
import sys

if __package__:
    from .chart import draw
    from .report import LABELS, load
else:
    from chart import draw
    from report import LABELS, load


def write(root):
    info, stats = load(root)
    chart = {}
    grouped = ("tape", "WarpDB grouped resident") in stats
    figure = "comparison.png" if grouped else "comparison.svg"
    lines = [
        "# Pipelined queries on one T4", "",
        "[Raw samples](engines.jsonl) · [Inputs and answers](cases.json) · "
        "[Hardware](manifest.json) · [Reproduction](../../SPEC.md#pipelined-analytics)", "",
        f"![Median query time]({figure})", "",
        "The host comparison starts with registered inputs and ends with host-readable results. "
        "WarpDB uploads its entire packed input on every call. cuDF creates GPU dataframes each time. "
        "DuckDB executes prepared SQL on four CPU threads. Each competitor uses its lower observed "
        "median across two trade plans. WarpDB uses the same forced plan for each tape. "
        "The last two columns start with data on the GPU. All numbers are milliseconds.", "",
        "| Workload | WarpDB pinned | DuckDB | cuDF | WarpDB resident | cuDF resident |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if grouped:
        lines[6] += (" The host comparison fixes grouped orders for Q3, price offsets for the tapes "
                     "and the five-byte scan for Q6. The resident comparison uses grouped orders "
                     "and grouped trades. The compact controls are also shown below.")
    for name, label in LABELS.items():
        host = "WarpDB grouped pinned" if grouped and name.startswith("q3") else "WarpDB fast pinned"
        gpu = "WarpDB grouped resident" if grouped and not name.startswith("q6") else "WarpDB fast resident"
        keys = (host, "DuckDB", "cuDF", gpu, "cuDF resident")
        values = [min(stats[name, k][0] for k in (key, key + " join") if (name, k) in stats)
                  for key in keys]
        chart[name] = values[:3]
        lines.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in values) + " |")
    if grouped:
        if __package__:
            from .figures import engines
        else:
            from figures import engines
        engines(root / figure, LABELS, chart)
        lines += ["", "## Grouped layouts", "",
                  "Both methods run on the same worker in shuffled rounds. Speedup divides the "
                  "compact median by the grouped median. Setup includes grouping, allocation "
                  "and initial upload for resident data. Cases below 1× favor compact.", "",
                  "| Workload | Placement | Compact ms | Grouped ms | Speedup | Grouped setup ms |",
                  "|---|---|---:|---:|---:|---:|"]
        for name, label in LABELS.items():
            for place in ("pinned", "resident"):
                key = "WarpDB grouped " + place
                if (name, key) in stats:
                    a = stats[name, "WarpDB fast " + place][0]
                    b = stats[name, key][0]
                    cost = info["cases"][name]["preparation_ms"][key]
                    lines.append(f"| {label} | {place} | {a:.4f} | {b:.4f} | {a/b:.2f}× | {cost:.2f} |")
    else:
        draw(root / figure, LABELS, chart, pinned=True, fast=True)
    lines += [
        "", "## Same-worker WarpDB comparison", "",
        ("Here the new columns refer to the compact paths, before grouping. " if grouped else "") +
        "Old pinned uses the eight-byte scan and ordinary pinned columns for the other queries. "
        "Resident compares against the earlier resident path. Ratios divide the prior median by "
        "the new median. One-time costs include layout validation, encoding and allocation after "
        "common input registration. Resident setup also includes upload. Plans recompute all "
        "filters, joins, reductions and ordering on each call.", "",
        "| Workload | Prior pinned | New pinned | Speedup | Prior resident | New resident | Speedup | New setup pinned / resident |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in LABELS.items():
        old = "WarpDB compact" if name.startswith("q6-") else "WarpDB pinned"
        a, b, c, d = (stats[name, k][0] for k in (old, "WarpDB fast pinned", "WarpDB resident", "WarpDB fast resident"))
        setup = info["cases"][name]["preparation_ms"]
        lines.append(f"| {label} | {a:.4f} | {b:.4f} | {a/b:.2f}× | {c:.4f} | {d:.4f} | {c/d:.2f}× | "
                     f"{setup['WarpDB fast pinned']:.2f} / {setup['WarpDB fast resident']:.2f} |")
    lines += [
        "", "## All observations by plan", "",
        "Synthetic inputs with checked, bounded integer domains. These are compiled plans and "
        "derived analytical workloads. No official TPC-H claims apply. Unmarked tape plans group "
        "trades before joining. Rows marked join use the original order. First calls share a "
        "process. Five warmups precede 30 interleaved rounds shuffled with seed 42. All answers "
        "must agree with the original DuckDB query. The p95 is the 29th sorted measurement.", "",
        "| Workload | Plan | Median | p95 | Mean | Sample SD | First |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (case, plan), row in stats.items():
        lines.append(f"| {LABELS[case]} | {plan} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
