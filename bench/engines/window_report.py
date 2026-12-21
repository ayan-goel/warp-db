"""Compare trade layouts on identical blocks, placements and host counts."""

import argparse
from pathlib import Path

from .block_evidence import SCALE
from .figures import COLORS, INK, canvas, finish
from .host_evidence import load
from .host_report import summary, timings
from .window_evidence import layouts, variants


def key(width, layout, codec, batch):
    return f"{SCALE}/{width}/{layout}/{codec}/{batch}"


def compare(stats, widths):
    rows = {}
    for width in widths:
        for layout in layouts():
            # Match the reduction policy for all layouts. On one host each
            # batch size gets its faster local control by median wall time.
            times = {}
            for codec, n in variants(width, layout):
                if width > 1 and codec not in ("cert", "stream-cert"):
                    continue
                ms = stats[key(width, layout, codec, n)][0]
                times[n] = min(times.get(n, ms), ms)
            if times:
                rows[width, layout] = times
    return rows


def ratios(rows, width, layout):
    # Keep the baseline on the same hardware and placement so host scaling
    # and preloading cannot be mistaken for a faster layout.
    base = rows[width, layout.split("-")[0] + "-base"]
    return {n: base[n] / ms for n, ms in rows[width, layout].items()}


def chart(path, model, rows):
    fig, axes = canvas("Trade layout speedups", f"One {model} per host", 2)
    fig.subplots_adjust(bottom=.17)
    peak = max(max(ratios(rows, *k).values()) for k, v in rows.items() if 8 in v)
    for ax, (mode, title) in zip(axes, (("pinned", "Pinned host input"), ("resident", "Resident GPU input"))):
        keys = [(w, name) for (w, name), v in rows.items()
                if name.startswith(mode) and not name.endswith("base") and 8 in v]
        labels = [("By symbol" if not name.endswith("direct") else "Direct") +
                  ("\n1 host" if w == 1 else f"\n{w} hosts") for w, name in keys]
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=11)
        ax.set_xticks(range(len(keys)), labels)
        ax.set_ylim(0, peak * 1.16)
        ax.grid(axis="y", color="#dbe3ed")
        ax.axhline(1, color="#76889c", lw=1, ls="--")
        for j, (n, name) in enumerate(((1, "Single query"), (8, "Throughput in batches of 8"))):
            values = [ratios(rows, *k)[n] for k in keys]
            bars = ax.bar([i + (j-.5)*.41 for i in range(len(keys))], values,
                          .37, color=COLORS[j], label=name)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color=COLORS[j],
                         weight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    axes[0].set_ylabel("Speedup vs. matched baseline (×)", color=INK, labelpad=8)
    finish(fig, axes[0], path)


def results(rows):
    yield "| Hosts | Layout | Single ms | Speedup | Batch ms | Queries/s | Rate gain |"
    yield "|---:|---|---:|---:|---:|---:|---:|"
    for (w, name), times in rows.items():
        gain = ratios(rows, w, name)
        batch = "— | — | —"
        if 8 in times:
            batch = f"{times[8]:.4f} | {8000/times[8]:,.1f} | {gain[8]:.2f}×"
        yield f"| {w} | {name} | {times[1]:.4f} | {gain[1]:.2f}× | {batch} |"


def uploads(cases):
    yield "## Host-to-device traffic"
    yield ""
    yield ("MiB across all eight blocks, including labels. Resident layouts load the entire "
           "image once during setup. Pinned layouts copy the full image or the selected "
           "time partition on each execution. The figures exclude replies and scratch space.")
    yield ""
    yield "| Layout | Image MiB | Setup upload MiB | Upload per execution MiB |"
    yield "|---|---:|---:|---:|"
    for layout in layouts():
        sizes = cases[key(1, layout, "cpu", 1)]["sizes"]
        full, selected = (sum(column) / 2**20 for column in zip(*sizes))
        setup = full if layout.startswith("resident") else 0
        upload = full if layout in ("pinned-base", "pinned-full") else selected
        yield f"| {layout} | {full:.3f} | {setup:.3f} | {0 if setup else upload:.3f} |"


def write(root):
    meta, cases, samples = load(root)
    if not meta.get("window"):
        raise ValueError("expected a window layout experiment")
    width = meta["width"]
    stats = {k: summary(s) for k, s in samples.items()}
    rows = compare(stats, (1,) if width == 1 else (1, width))
    model = meta["nodes"][0]["model"]
    lines = [
        f"# Time partitions on {SCALE << 20:,} trades", "",
        "[Hardware and build](manifest.json) · [Inputs and answers](cases.json) · "
        "[Samples](samples.jsonl) · [Transfer method](../../docs/decisions/043-window-transfer.md)", "",
        f"Each host uses one {model}. Eight blocks with trade seeds {meta['seed']} through "
        f"{meta['seed']+7} share one label relation. Each query ranks the top ten portfolios "
        "for timestamps from 100 through 109. Every timed result matches the combined DuckDB reference.", "",
        "The pinned baseline uploads per-symbol price deltas. The resident baseline groups "
        "trades by symbol. The new layouts partition by time, then symbol. The chart compares "
        "reducing by symbol before joining labels (pruned and window) with adding contributions "
        "directly to portfolios (direct). Both read only the selected time partition on the GPU. "
        "The full-upload control is measured for single queries on one host only.", "",
        "![Layout speedups for single queries and batch throughput](speedup.png)", "",
        "Ratios compare each layout with its baseline at the same placement, host count and "
        "request size. One host uses the faster median of CPU staging and dense GPU reduction "
        "for each layout and request size. Throughput is eight divided by median batch seconds. "
        "The clock includes execution through final ranking and excludes setup and initial distribution.", "",
    ]
    if width > 1:
        lines += [
            f"The {width}-host comparison includes network exchange. It uses certified replies "
            "for single queries and overlaps certified replies with execution for batches. "
            "If a bound is inconclusive, the timed request repeats with all packed slots. "
            "The detailed table includes the packed controls.", "",
        ]
    lines += ["## Matched comparisons", "", *results(rows), "", *uploads(cases), ""]
    if width > 1:
        lines += ["## Fallbacks", "", "| Key | Repeated requests |", "|---|---:|"]
        for k, series in sorted(samples.items()):
            if "cert/" in k:
                lines.append(f"| {k} | {sum(s['fallback'] for s in series)}/{len(series)} |")
        lines.append("")
    lines += [
        "## All configurations", "",
        "Keys give trade count in units of 1,048,576, hosts, layout, reduction and queries per "
        "request. Five warmups precede 30 interleaved rounds. Times cover the whole request in ms. "
        "The p95 is the 29th sorted sample. Rank is the median slowest local execution interval. "
        "Merge covers CPU selection. Setup is the maximum local preparation time. First is the "
        "initial timed request after validation.", "",
        *timings(stats, cases),
    ]
    chart(root / "speedup.png", model, rows)
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
