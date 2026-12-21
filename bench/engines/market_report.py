"""Rebuild the historical comparison and Matplotlib plot from saved timings."""

import argparse
from math import ceil
from pathlib import Path
from statistics import mean, median, stdev

from .figures import COLORS, INK, canvas, finish
from .market_data import DAYS
from .market_evidence import load
from .market_plans import PLANS

HOST = ("WarpDB", "DuckDB", "cuDF")


def winners(times):
    # Use each competitor's lower median per day to avoid attributing the
    # full cost of a redundant timestamp filter to a prepared partition.
    return {name: min((k for k in times if k.startswith(name) and "resident" not in k),
                      key=lambda k: median(times[k])) for name in HOST}


def chart(path, cases, times):
    fig, (ax,) = canvas("Spot turnover on one A10", "Host input to host results")
    fig.subplots_adjust(left=.16, right=.97, top=.76, bottom=.15)
    peak = 0
    for j, name in enumerate(HOST):
        ms = [median(times[d][winners(times[d])[name]]) for d in DAYS]
        peak = max(peak, *ms)
        bars = ax.barh([i + (j-1)*.225 for i in range(len(DAYS))], ms, height=.19,
                       color=COLORS[j], label=name)
        ax.bar_label(bars, fmt="%.3f", padding=6, color=COLORS[j], weight="bold", fontsize=10)
    ax.set_yticks(range(len(DAYS)), [f"Jan {day[-2:]}, 2024\n{cases[day]['rows']/1e6:.2f}M trades"
                                    for day in DAYS])
    ax.set_ylim(len(DAYS)-.5, -.5)
    ax.set_xlim(0, peak*1.14)
    ax.grid(axis="x", color="#dbe3ed")
    ax.set_xlabel("Median milliseconds", color=INK, labelpad=9)
    finish(fig, ax, path)


def detail(day, case, times):
    full, prefix = case["sizes"]
    yield f"## {day}"
    yield ""
    yield (f"{case['selected']:,} of {case['rows']:,} trades qualified. WarpDB packed "
           f"{full/2**20:.2f} MiB and uploaded {prefix/2**20:.2f} MiB per pinned execution. "
           "The resident plan uploaded the entire image once.")
    yield ""
    yield "| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms | Setup ms |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    costs = case["setup_ms"]
    for key in PLANS:
        samples = sorted(times[key])
        # One separate setup per plan, plus registration or partitioning.
        # Nearest-rank p95 is the 29th of 30 measured requests.
        setup = costs.get(key, 0)
        if key.startswith("WarpDB"):
            setup += costs["Registration"]
        elif "partition" in key or key == "DuckDB table":
            setup += costs["Partition"]
        values = [median(samples), samples[28], mean(samples), stdev(samples), case["first_ms"][key], setup]
        yield f"| {key} | " + " | ".join(f"{x:.4f}" for x in values) + " |"
    yield ""
    extra = costs["Registration"] + costs["WarpDB pinned"] - costs["Partition"] - costs["DuckDB table"]
    saving = median(times["DuckDB table"]) - median(times["WarpDB pinned"])
    if extra > 0 and saving > 0:
        yield (f"Estimated break-even against the materialized DuckDB table is **{ceil(extra/saving)} "
               f"queries**. Divide {extra:.3f} ms of extra pinned setup by {saving:.4f} ms saved "
               "per call and round up. This assumes repeated execution on one unchanged snapshot "
               "and uses one setup observation per plan.")
        yield ""


def write(root):
    info, times = load(root)
    cases = info["cases"]
    lines = [
        "# Historical spot turnover", "",
        "[Hardware and revision](manifest.json) · [Source counts, totals and setup](cases.json) · "
        "[Individual timings](samples.jsonl) · [Method](../../docs/decisions/048-historical-market.md)", "",
        "Rank the ten busiest pairs among 12 USDT spot markets by the sum of price times quantity "
        "from noon to midnight UTC. Both dates include every individual execution in each archive. "
        "The source has no portfolio labels. Pair IDs follow alphabetical order.", "",
        "![Median host-input latency for WarpDB, DuckDB and cuDF](comparison.png)", "",
        "## Host input to host results", "",
        "The chart uses the lowest measured median for each engine on each date. "
        "Speedups divide the competitor median by WarpDB pinned latency.", "",
        "| UTC date | WarpDB ms | DuckDB plan | DuckDB ms | Speedup | cuDF plan | cuDF ms | Speedup |",
        "|---|---:|---|---:|---:|---|---:|---:|",
    ]
    for day in DAYS:
        plans = winners(times[day])
        w, d, c = [median(times[day][plans[k]]) for k in HOST]
        lines.append(f"| {day} | {w:.4f} | {plans['DuckDB']} | {d:.4f} | {d/w:.2f}× | "
                     f"{plans['cuDF']} | {c:.4f} | {c/w:.2f}× |")
    lines += [
        "", "## Timing and correctness", "",
        f"One Modal A10 and four CPU cores. DuckDB {info['duckdb']} uses four threads and prepared SQL "
        f"over registered full-day columns, afternoon columns or a materialized afternoon table. cuDF "
        f"{info['cudf']} uses Python dataframe operations on the full day or the afternoon. Host runs "
        "include cuDF construction and upload on every call. Resident runs keep GPU data between calls.", "",
        "WarpDB uses time partitions, packed quantities by price and a fused CUDA Graph. "
        "The clock includes any per-call upload, aggregation, GPU completion and ranking on the host "
        "with ties broken by pair ID. Every call must match all 12 counts and totals computed "
        "in decimal from the original files. Five warmups follow the first call. The next 30 rounds "
        "shuffle the plans with a fixed seed. SD is the sample standard deviation.", "",
        "Setup is a single observation per plan. It includes WarpDB registration and packing, "
        "DuckDB preparation and table creation where used, cuDF resident uploads and any explicit "
        "afternoon selection. DuckDB view registration, common download, decompression, parsing, "
        "unit conversion and validation are excluded. Full-day host cuDF needs no separate setup. "
        "No plan caches the answer.", "",
    ]
    for day in DAYS:
        lines.extend(detail(day, cases[day], times[day]))
    lines += [
        "## Data attribution", "",
        "Source · [Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) "
        "([field definitions](https://github.com/binance/binance-public-data#trades), "
        "[archive checksums](../../bench/engines/market_archives.py)). "
        "We converted timestamps to milliseconds since midnight and prices and quantities to fixed-point "
        "integers, then computed turnover in ten-millionths of USDT. Data derivatives are shared under "
        "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). "
        "See the [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).",
    ]
    chart(root / "comparison.png", cases, times)
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
