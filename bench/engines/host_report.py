"""Rebuild latency, throughput and exchange comparisons after validation."""

import argparse
from pathlib import Path
from statistics import mean, median, stdev

from .host_evidence import STRONG, WIDTHS, load


def key(n, w, placement, batch=1, codec="packed"):
    return f"{n}/{w}/{placement}/{'single' if w == 1 else codec}/{batch}"


def summary(samples):
    # Median wall time limits the influence of scheduling outliers. Nearest
    # rank p95 is observed sample 29 of 30, with no tail interpolation.
    times = sorted(s["ms"] for s in samples)
    return (median(times), times[28], mean(times), stdev(times),
            median(max(s["rank_ms"]) for s in samples), median(s["merge_ms"] for s in samples))


def timings(stats, cases):
    yield "| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for k, values in sorted(stats.items()):
        row = (*values, max(cases[k]["setup_ms"]), cases[k]["first_ms"])
        yield f"| {k} | " + " | ".join(f"{v:.4f}" for v in row) + " |"


def results(stats, widths):
    lines = [
        "## Fixed trade counts", "",
        "A single request includes all network round trips, GPU work and final ranking. "
        "For throughput the coordinator asks for eight separate full executions in one request. "
        "Each host recomputes its partials eight times. Throughput is eight divided by median "
        "batch duration in seconds. Ratios use the corresponding one-host path for the same "
        "placement, input and batch size. All distributed rows in this table use packed replies.", "",
        "| Trades | Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in STRONG:
        for mode in ("pinned", "resident"):
            for w in widths:
                ms, batch = (stats[key(n, w, mode, b)][0] for b in (1, 8))
                base, serial = (stats[key(n, 1, mode, b)][0] for b in (1, 8))
                lines.append(f"| {n<<20:,} | {mode} | {w} | {ms:.4f} | {base/ms:.2f}× | "
                             f"{batch:.4f} | {8000/batch:,.1f} | {serial/batch:.2f}× |")
    lines += [
        "", "## Weak scaling", "", "Each active machine owns 1,048,576 trades and the full label table. "
        "The comparison keeps placement and query shape fixed as the dataset grows.", "",
        "| Input | Hosts | Single ms | Latency change | Queries/s in batches |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in ("pinned", "resident"):
        for w in widths:
            ms, batch = (stats[key(w, w, mode, b)][0] for b in (1, 8))
            base = stats[key(1, 1, mode)][0]
            lines.append(f"| {mode} | {w} | {ms:.4f} | {ms/base-1:+.1%} | {8000/batch:,.1f} |")
    return lines


def write(root):
    meta, cases, samples = load(root)
    if meta.get("blocks"):
        raise ValueError("use the block or depth report for multi-block data")
    stats = {k: summary(s) for k, s in samples.items()}
    widths = [w for w in WIDTHS if w <= meta["width"]]
    node = meta["nodes"][0]
    lines = [
        "# Distributed trade queries over private TCP", "",
        "[Host identities and build](manifest.json) · [Shards, setup and answers](cases.json) · "
        "[Raw timings](samples.jsonl) · [Protocol](../../docs/decisions/034-host-transport.md)", "",
        f"{meta['width']} distinct Linux hosts in {node['region']}, each with one {node['model']}. "
        "One host runs the complete query on its GPU. With multiple hosts, rank zero dispatches "
        "over persistent private IPv6 connections and computes its own shard. Each peer sends all "
        "4,096 portfolios. Rank zero combines complete sums and counts on the CPU before ordering. "
        "Every timed answer matches DuckDB.", "",
        "Pinned queries upload each shard every time. Resident queries use trades grouped by "
        "symbol in GPU memory. Each host generates an identical snapshot and verifies its own "
        "contiguous trade shard independently. Data generation, initial distribution, connection "
        "setup, registration and layout preparation are outside the timer. This measures repeated "
        "queries on available shards with replicated labels. It does not measure a cold shuffle.", "",
        *results(stats, widths),
        "", "## Reply size", "",
        "Single-query comparisons differ only in export, exchange and decoding of the same partials. "
        "Each peer sends 64 KiB dense or 32 KiB packed plus framing and diagnostics. "
        "The packed format checks a 48-bit sum and 16-bit count locally. Both are widened before merging.", "",
        "| Trades | Input | Hosts | Dense ms | Packed ms | Dense / packed |", "|---:|---|---:|---:|---:|---:|",
    ]
    for k in sorted(stats):
        n, w, mode, codec, _ = k.split("/")
        if codec == "dense":
            a, b = stats[k][0], stats[k.replace("/dense/", "/packed/")][0]
            lines.append(f"| {int(n)<<20:,} | {mode} | {w} | {a:.4f} | {b:.4f} | {a/b:.3f}× |")
    lines += [
        "", "## All configurations", "",
        "Key fields are multiples of 1,048,576 trades, host count, input placement, reply format "
        "and executions per request. Five warmups precede 30 interleaved rounds per size. "
        "The p95 is observation 29 in sorted order. Times in milliseconds cover the full batch. "
        "Rank is the median slowest local call time summed over the batch. Merge is the final CPU "
        "selection. These intervals overlap communication. Setup is the maximum rank plan "
        "preparation time, shared between batch sizes. First is the first timed request after "
        "local correctness checks.", "",
        *timings(stats, cases),
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
