"""Plot setup-inclusive historical medians and show all measured alternatives."""

import argparse
from pathlib import Path
from statistics import mean, median, stdev

from .figures import COLORS, INK, canvas, finish
from .market_data import DAYS
from .once_evidence import PACKED, load


def measured(series, field="ms"):
    return [r[field] for r in series if r["iteration"] >= 0]


def best(group, engine):
    # Compare against the lower median for each competitor on the same
    # date. This allows a different physical plan on each volume.
    keys = [k for k in group if k.startswith(engine)]
    return min(keys, key=lambda k: median(measured(group[k])))


def chart(root, groups):
    fig, (ax,) = canvas("One-off turnover", "Full-day columns to ranked results")
    fig.subplots_adjust(left=.16, right=.97, top=.76, bottom=.15)
    peak = 0
    for j, label in enumerate(("WarpDB CPU 4", "WarpDB GPU", "DuckDB", "cuDF")):
        values = []
        for day in DAYS:
            data = groups[day]
            key = label if label in data else best(data, label)
            values.append(median(measured(data[key])))
        peak = max(peak, *values)
        color = (COLORS[0], "#3371a6", COLORS[1], COLORS[2])[j]
        bars = ax.barh([i + (j-1.5)*.19 for i in range(len(DAYS))], values, height=.157,
                       color=color, label=label.replace("CPU 4", "CPU"))
        ax.bar_label(bars, fmt="%.2f", padding=5, color=color, weight="bold", fontsize=10)
    ax.set_yticks(range(len(DAYS)), ["Jan 11, 2024\n8.76M trades", "Jan 14, 2024\n3.94M trades"])
    ax.set_ylim(len(DAYS)-.5, -.5)
    ax.set_xlim(0, peak * 1.15)
    ax.grid(axis="x", color="#dbe3ed")
    ax.set_xlabel("Median milliseconds including setup", color=INK, labelpad=9)
    finish(fig, ax, root / "comparison.png")


def comparisons(group):
    yield "### Matched requests"
    yield ""
    yield "| Plan | Control | Median speedup | Faster rounds |"
    yield "|---|---|---:|---:|"
    # Pair observations by shuffled round. Counting wins complements the
    # ratio of medians when one plan has sporadic latency spikes.
    controls = [best(group, name) for name in ("DuckDB", "cuDF")]
    tests = [(plan, ref) for plan in ("WarpDB CPU 4", "WarpDB GPU") for ref in controls]
    tests.append(("WarpDB histogram", "WarpDB sort"))
    if "WarpDB bulk" in group:
        tests.append(("WarpDB GPU", "WarpDB bulk"))
    for plan, ref in tests:
        a, b = measured(group[plan]), measured(group[ref])
        wins = sum(x < y for x, y in zip(a, b, strict=True))
        yield f"| {plan} | {ref} | {median(b)/median(a):.2f}× | {wins}/{len(a)} |"
    yield ""


def detail(day, case, group):
    yield f"## {day}"
    yield ""
    yield (f"Read {case['rows']:,} trades. The afternoon contains {case['selected']:,}. "
           f"Both packed plans build {case['sizes'][0]/2**20:.2f} MiB and upload "
           f"{case['sizes'][1]/2**20:.2f} MiB per request.")
    yield ""
    yield "| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, series in group.items():
        samples = sorted(measured(series))
        # Nearest-rank p95 is observation 29 of 30. All 30 measured
        # requests include fresh setup, including those after warmup.
        values = median(samples), samples[28], mean(samples), stdev(samples), series[0]["ms"]
        yield f"| {key} | " + " | ".join(f"{x:.3f}" for x in values) + " |"
    yield ""
    yield from comparisons(group)
    yield "### Packed GPU setup"
    yield ""
    yield "| Builder | Median registration ms | Median preparation ms |"
    yield "|---|---:|---:|"
    for plan in PACKED:
        reg, prep = [median(measured(group[plan], k)) for k in ("registration_ms", "preparation_ms")]
        yield f"| {plan} | {reg:.3f} | {prep:.3f} |"
    yield ""
    yield ("Registration validates and owns the tape. Preparation includes layout construction, "
           "allocation and graph capture. Each row above is timed inside a complete request. "
           "The individual phase medians need not add up to the total median.")
    yield ""


def write(root):
    info, groups = load(root)
    lines = [
        "# One-off spot turnover", "",
        "[Hardware and build](manifest.json) · [Inputs, answers and SQL plans](cases.json) · "
        "[Request timings](samples.jsonl) · [Design](../../docs/decisions/049-one-off-market.md)", "",
        "Rank the ten largest afternoon turnovers among 12 USDT pairs. Start from the same four "
        "full-day host columns in a warm process. Pay for every request's binding, selection, "
        "allocation, transfers, aggregation, ranking and cleanup. Only the source data, engine "
        "runtimes and connection persist. Common archive I/O and decimal conversion are excluded.", "",
        "![One-off setup-inclusive comparison](comparison.png)", "",
        f"One NVIDIA A10, four CPU cores, DuckDB {info['duckdb']} and cuDF {info['cudf']}. "
        "DuckDB registers and releases a view on each request. Compare ordinary SQL with an "
        "unsigned byte grouping key. cuDF either filters on the GPU or selects rows on the host "
        "before building its dataframe. The chart takes the lower median per competitor per day.", "",
        "WarpDB CPU scans the columns in one pass using one or four threads. WarpDB GPU validates "
        "and locates contiguous ranges on the CPU and reduces on the GPU. The two packed GPU "
        "controls each build a reusable plan for one execution. This differs from the "
        "[prepared benchmark](../market/README.md), which times subsequent calls.", "",
        "All 12 sums and counts must match the original decimal records after every request. "
        "First is the initial call for that day and plan. Five warmup rounds precede 30 measured "
        "rounds in shuffled order. All calls use fresh bindings. SD is sample standard deviation.", "",
    ]
    if info.get("streamed"):
        lines += [
            "WarpDB GPU submits verified chunks of up to 262,144 rows. WarpDB bulk waits for each "
            "third of the day before submission. The two variants use the same reduction. "
            "The [earlier run](../once/README.md) used bulk validation only.", "",
        ]
    for day in DAYS:
        lines.extend(detail(day, info["cases"][day], groups[day]))
    lines += [
        "## Data source", "",
        "[Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) "
        "for January 11 and 14, 2024. Converted to exact fixed-point units and grouped by pair. "
        "See the [archive checksums](../../bench/engines/market_archives.py) and "
        "[dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). "
        "Data derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).",
    ]
    chart(root, groups)
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
