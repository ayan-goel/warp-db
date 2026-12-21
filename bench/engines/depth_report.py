"""Compare throughput at equal batch sizes, retaining request turnaround."""

import argparse
from pathlib import Path

from .block_report import INPUTS, key
from .figures import COLORS, INK, canvas, finish
from .host_evidence import load
from .host_report import summary, timings


def rows(stats, samples, width, mode):
    # Use the quicker measured one-host median separately at each depth.
    # This prevents a slower staging plan from inflating distributed gains.
    for count in (8, 32) if mode == "pinned" else (8, 32, 128):
        reference = min(stats[key(1, mode, codec, count)][0] for codec in ("dense", "cpu"))
        for codec in ("stream", "stream-cert"):
            k = key(width, mode, codec, count)
            ms, tail, *_ = stats[k]
            retries = sum(s.get("fallback", False) for s in samples[k])
            yield dict(count=count, base=reference, packed=codec == "stream", retries=retries,
                       ms=ms, tail=tail, speed=reference/ms, rate=count*1000/ms)


def chart(path, meta, results):
    width = meta["width"]
    fig, axes = canvas("Throughput by batch size",
                       f"201,326,592 trades   ·   {width} {meta['nodes'][0]['model']} hosts"
                       "   ·   Same batch size on one host and across hosts", 2)
    limit = max(width, max(r["speed"] for series in results.values() for r in series))
    for ax, (mode, title) in zip(axes, INPUTS.items()):
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=11)
        ax.set_xlabel("Queries per batch", color=INK, labelpad=8)
        ax.set_ylim(0, limit * 1.16)
        ax.grid(axis="y", color="#dbe3ed")
        ax.axhline(width, color="#76889c", lw=1, ls="--")
        for j, label in enumerate(("Packed", "Certified")):
            series = [r for r in results[mode] if r["packed"] == (j == 0)]
            ax.set_xticks(range(len(series)), [r["count"] for r in series])
            bars = ax.bar([i + (j-.5)*.38 for i in range(len(series))],
                          [r["speed"] for r in series], .34, color=COLORS[j], label=label)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9, color=COLORS[j], weight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=1))
    axes[0].set_ylabel("Throughput vs. one host (×)", color=INK, labelpad=8)
    finish(fig, axes[0], path)


def write(root):
    meta, cases, samples = load(root)
    if not meta.get("sweep"):
        raise ValueError("expected a batch sweep")
    stats = {k: summary(series) for k, series in samples.items()}
    width = meta["width"]
    results = {mode: list(rows(stats, samples, width, mode)) for mode in INPUTS}
    lines = [
        "# Distributed throughput by batch size", "",
        "[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · "
        "[Samples](samples.jsonl) · [Protocol](../../docs/decisions/040-batch-depth.md)", "",
        f"One host and {width} distinct {meta['nodes'][0]['model']} hosts run identical batches. "
        f"Each query joins 201,326,592 trades (seeds {meta['seed']} through {meta['seed']+7}) "
        "against replicated labels and ranks the global portfolios. Pinned input uploads every "
        "time. Grouped resident data stays on each GPU. Every answer matches the combined DuckDB reference.", "",
        "The coordinator sends one request per batch, scans its shard and receives one reply "
        "per peer per query. It overlaps private TCP reception and global ranking with local "
        "execution. The clock includes all transfers during execution and any full rerun "
        "needed to prove the top ten. Data generation, distribution and plan setup are excluded.", "",
        "![Throughput gains on the same batches across hosts](throughput.png)", "",
        "The dashed line indicates linear scaling. Each bar compares to the faster one-host "
        "plan at the same placement and batch size. Rate is the query count divided by the "
        "median time to the last answer. For individual latency see the [single-query "
        "comparison](../holdout/README.md).", "",
        "| Input | Queries | Reply | One host ms | Team ms | Team p95 ms | Queries/s | Gain | Fallbacks |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, series in results.items():
        for r in series:
            reply = "packed" if r["packed"] else "certified"
            retries = "—" if r["packed"] else f"{r['retries']}/{meta['rounds']}"
            lines.append(f"| {mode} | {r['count']} | {reply} | {r['base']:.3f} | {r['ms']:.3f} | "
                         f"{r['tail']:.3f} | {r['rate']:,.1f} | {r['speed']:.2f}× | {retries} |")
    lines += [
        "", "## All configurations", "",
        "Key fields identify multiples of 1,048,576 trades, hosts, placement, plan and query count. "
        "The one-host controls stage each block through the CPU or combine them on the GPU. "
        "Distributed plans use packed replies (stream) or certified replies (stream-cert). "
        "Five warmups precede 30 shuffled rounds. Times are milliseconds per batch. "
        "The 29th sorted time is p95. Rank is the median of the largest local execution interval "
        "in each round. Merge covers the coordinator's CPU selections. These intervals overlap. "
        "Setup is the maximum plan preparation time across ranks. First is the first timed request.", "",
        *timings(stats, cases),
    ]
    chart(root / "throughput.png", meta, results)
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
