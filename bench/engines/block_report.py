"""Rebuild the multi-host trade tables and chart from validated observations."""

import argparse
from pathlib import Path

from .block_runner import SCALE
from .figures import COLORS, INK, canvas, finish
from .host_evidence import WIDTHS, load
from .host_report import summary

INPUTS = {"pinned": "Pinned host input", "resident": "Grouped GPU input"}


def key(width, mode, codec, batch=1):
    return f"{SCALE}/{width}/{mode}/{codec}/{batch}"


def comparison(stats, widths, codec, baselines):
    rows = {}
    for mode in INPUTS:
        # Match placement and request size to avoid crediting distribution
        # for a slower local plan. Medians limit scheduling noise in each plan.
        single, serial = (min(stats[key(1, mode, fmt, n)][0] for fmt in baselines) for n in (1, 8))
        for width in widths:
            ms, batch = single, serial
            if width > 1:
                ms, batch = (stats[key(width, mode, codec, n)][0] for n in (1, 8))
            rows[mode, width] = ms, batch, single / ms, serial / batch
    return rows


def chart(path, model, widths, rows, label):
    baseline = "Faster one-host plan" if label == "Certified" else "Dense one-host plan"
    fig, axes = canvas("Scaling across hosts",
                       f"{SCALE<<20:,} trades   ·   One {model} per host   ·   {label} replies   ·   {baseline}", 2)
    peak = max(max(row[2:]) for row in rows.values())
    for ax, (mode, title) in zip(axes, INPUTS.items()):
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=11)
        ax.set_xticks(range(len(widths)), widths)
        ax.set_xlabel("Active hosts", labelpad=8, color=INK)
        ax.set_ylim(0, peak * 1.16)
        ax.grid(axis="y", color="#dbe3ed")
        ax.axhline(1, color="#76889c", lw=1, ls="--")
        for j, name in enumerate(("Single query", "Throughput in batches of 8")):
            values = [rows[mode, w][2+j] for w in widths]
            x = [i + (j - .5) * .39 for i in range(len(widths))]
            bars = ax.bar(x, values, width=.35, color=COLORS[j], label=name)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9, color=COLORS[j], weight="bold")
    axes[0].set_ylabel("Speedup vs. one host (×)", color=INK, labelpad=8)
    finish(fig, axes[0], path)


def scaling(rows, label):
    yield f"## {label} replies"
    yield ""
    yield "| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for (mode, width), (ms, batch, speed, gain) in rows.items():
        yield (f"| {mode} | {width} | {ms:.4f} | {speed:.2f}× | {batch:.4f} | "
               f"{8000/batch:,.1f} | {gain:.2f}× |")
    yield ""


def controls(stats, widths):
    yield "## Where blocks are combined"
    yield ""
    yield ("Single queries use the same GPU scans. The staged path downloads each block "
           "sequentially and sums on the CPU. The GPU path combines local blocks before one "
           "download. Both send 64 KiB per peer. Packing halves the payload to 32 KiB.")
    yield ""
    yield "| Input | Hosts | Staged ms | GPU dense ms | Staged / dense | Packed ms | Dense / packed |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for mode in INPUTS:
        for width in widths:
            cpu, gpu = (stats[key(width, mode, codec)][0] for codec in ("cpu", "dense"))
            fields = "— | —"
            if width > 1:
                packed = stats[key(width, mode, "packed")][0]
                fields = f"{packed:.4f} | {gpu/packed:.3f}×"
            yield f"| {mode} | {width} | {cpu:.4f} | {gpu:.4f} | {cpu/gpu:.3f}× | {fields} |"
    yield ""


def certificates(stats, samples):
    yield "## Cost of certification"
    yield ""
    yield ("Each peer sends [1,024 candidates and a bound](../../docs/decisions/038-certified-merge.md) "
           "on omitted portfolios in an 8,712-byte payload. If the "
           "coordinator cannot prove the top ten, the entire request runs again with packed "
           "replies inside the same timer. Fallbacks count timed requests per configuration.")
    yield ""
    yield "| Input | Hosts | Queries per request | Packed ms | Certified ms | Packed / certified | Fallbacks |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for k in sorted(stats):
        _, width, mode, codec, batch = k.split("/")
        if codec == "cert":
            full, cert = stats[k.replace("/cert/", "/packed/")][0], stats[k][0]
            retries = sum(s["fallback"] for s in samples[k])
            yield (f"| {mode} | {width} | {batch} | {full:.4f} | {cert:.4f} | "
                   f"{full/cert:.3f}× | {retries}/{len(samples[k])} |")
    yield ""


def write(root):
    meta, cases, samples = load(root)
    if not meta.get("blocks"):
        raise ValueError("expected a multi-block experiment")
    stats = {k: summary(s) for k, s in samples.items()}
    widths = [w for w in WIDTHS if w <= meta["width"]]
    node = meta["nodes"][0]
    label = "Certified" if meta.get("certified") else "Packed"
    baselines = ("cpu", "dense") if meta.get("certified") else ("dense",)
    baseline = ("The one-host baseline uses whichever local reduction has the lower median "
                "for each placement and batch size, staged CPU or dense GPU." if meta.get("certified")
                else "The one-host baseline uses dense GPU reduction for each placement and batch "
                     "size, even where the staged control is faster.")
    rows = comparison(stats, widths, "packed", baselines)
    lines = [
        f"# Distributed turnover on {SCALE<<20:,} trades", "",
        "[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · "
        "[Method](../../docs/decisions/037-multi-block-measurement.md)", "",
        f"Eight equal trade blocks are split evenly across up to {meta['width']} distinct Linux hosts "
        f"in {node['region']}, each with one {node['model']}. Pinned runs upload trades on every query. "
        "Resident runs scan trades grouped by symbol in GPU memory. Each host checks local portfolios "
        "against DuckDB before timing. Every timed top ten matches the combined reference.", "",
        "The coordinator measures dispatch through CPU ranking, including its own GPU work and private "
        "TCP exchange. Initial distribution, connection setup, registration and layout preparation are "
        f"excluded. {baseline} Ratios use median times. Throughput is eight full queries "
        "divided by median batch seconds.", "",
        f"![{label} query speedups by placement and host count](scaling.png)", "",
        *scaling(rows, "Packed"), *controls(stats, widths),
    ]
    if meta.get("certified"):
        rows = comparison(stats, widths, "cert", baselines)
        lines.extend(scaling(rows, label))
        lines.extend(certificates(stats, samples))
    lines += [
        "## All configurations", "",
        "Keys give trade count in units of 1,048,576, hosts, input, reduction format and queries per request. "
        "Five warmups precede 30 interleaved rounds. Times cover the whole request in milliseconds. "
        "The p95 is the 29th sorted sample. Rank shows the median slowest local execution time. "
        "Merge shows median coordinator CPU selection time. Setup is the maximum local plan preparation "
        "time across hosts. First is the first timed request after correctness checks. Plans share allocations.", "",
        "| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, values in sorted(stats.items()):
        row = (*values, max(cases[k]["setup_ms"]), cases[k]["first_ms"])
        lines.append(f"| {k} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    chart(root / "scaling.png", node["model"], widths, rows, label)
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
