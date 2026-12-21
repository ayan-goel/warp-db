"""Validate strong and weak scaling and match the process-based controls."""

import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __package__:
    from .scale_report import load as control
else:
    from scale_report import load as control


def valid(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def load(root):
    meta = json.loads((root / "manifest.json").read_text())
    info = json.loads((root / "teams.json").read_text())
    width = meta["width"]
    suite = f"rank{width}" if meta.get("grouped") else f"team{width}"
    if meta.get("symbols"):
        if width != 8 or not meta.get("grouped") or not meta.get("rank_graph"):
            raise ValueError("incomplete symbol-partition controls")
        suite = "symbols"
    if width not in (2, 4, 8) or meta["suite"] != suite or not meta["commit"]:
        raise ValueError("wrong collective suite")
    sizes = [r for r in (1, 2, 4, 8) if r <= width]
    modes = ["pinned", "resident"]
    if meta.get("rank_graph"):
        modes.extend(["direct-pinned", "direct-resident"])
    if meta.get("grouped"):
        modes.extend(["grouped", "direct-grouped"])
    if meta.get("symbols"):
        modes.extend(["symbol-pinned", "symbol-resident", "symbol-grouped"])
    devices = [row.split(",")[0] for row in meta["gpu"].splitlines()[1:]]
    if len(devices) != width or len(set(devices)) != 1:
        raise ValueError("missing or mixed GPUs")
    expected = {(n, r, place) for r in sizes for n in (1, r, 8) for place in modes}
    if set(info) != {f"{n}/{r}/{p}" for n, r, p in expected}:
        raise ValueError("incomplete team matrix")
    checksums, answers = {}, {}
    control(root / "dense.jsonl", "dense", checksums)
    prior = {k: control(root / f"{k}.jsonl", k, checksums) for k in ("pinned", "resident")}
    values = {k: {} for k in info}
    for key, item in info.items():
        n, ranks = item["scale"], item["ranks"]
        digest, answer = item["checksum"], item["answer"]
        if (key != f"{n}/{ranks}/{item['placement']}" or len(digest) != 64 or
                checksums.setdefault(n << 20, digest) != digest or len(answer) != 10 or
                answers.setdefault(n, answer) != answer or not valid(item["setup_ms"]) or
                not valid(item["first_ms"]) or len(item["rank_ms"]) != 5 or
                any(len(v) != ranks or not all(map(valid, v)) for v in item["rank_ms"])):
            raise ValueError(f"invalid diagnostic for {key}")
    for line in (root / "team.jsonl").read_text().splitlines():
        row = json.loads(line)
        key, i = row["key"], row["iteration"]
        if (row["verified"] is not True or type(i) is not int or i not in range(30)
                or i in values[key] or not valid(row["ms"]) or row["checksum"] != info[key]["checksum"]):
            raise ValueError("invalid team sample")
        values[key][i] = row["ms"]
    if any(len(v) != 30 for v in values.values()):
        raise ValueError("missing team observations")
    return meta, sizes, info, {k: sorted(v.values()) for k, v in values.items()}, prior


def write(root):
    meta, sizes, info, values, prior = load(root)
    model = meta["gpu"].splitlines()[1].split(",")[0]
    method = "CUDA Graph replay" if meta.get("rank_graph") else "direct CUDA launches"
    distribution = ("Symbol plans split trades and all 262,144 labels by symbol. The controls "
                    "split trades by row and replicate all labels. " if meta.get("symbols") else
                    "Each GPU receives disjoint trades and replicates the 262,144 labels. ")
    per_device = "per device on average" if meta.get("symbols") else "per device"
    lines = [
        "# Single-host scaling with NCCL", "",
        "[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · "
        "[Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)", "",
        f"One worker with {meta['width']} {model} GPUs and {method}, using the same "
        "prefix of devices at each size. "
        f"All times are milliseconds. {distribution}The tape targets 50% selectivity and samples 80% of trades from the hottest "
        "1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. "
        "Every timed result matches DuckDB. All slots are checked outside timing.", "",
        "## Strong and weak scaling", "",
        "Strong speedup divides the one-GPU median by the median at the stated device count. "
        f"Weak scaling keeps 1,048,576 trades {per_device}. The host clock includes dispatch, "
        "pinned uploads where applicable, GPU work, reduction and returning the final ten rows. "
        "Resident queries skip input transfers. Setup includes host partitioning, creating the "
        "snapshot and any initial communicator construction. It is excluded from timed calls.", "",
        "| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    placements = ["pinned", "resident"]
    if meta.get("grouped"):
        placements.append("grouped")
        if __package__:
            from .figures import placement, scaling
        else:
            from figures import placement, scaling
        chart = values
        if meta.get("symbols"):
            placement(root / "placement.png", model, sizes, values)
            placements.extend(["symbol-pinned", "symbol-resident", "symbol-grouped"])
            chart = {k.replace("/symbol-", "/"): v for k, v in values.items() if "/symbol-" in k}
            lines[4] += (" The chart uses [symbol partitioning](../../docs/decisions/030-symbol-shards.md). "
                         "All symbol plans use replay. Direct comparisons use replicated labels.")
        scaling(root / "scaling.png", model, sizes, chart)
        lines[4:4] = ["![Scaling relative to one GPU](scaling.png)", ""]
        if meta.get("symbols"):
            lines[6:6] = ["![Latency by label placement](placement.png)", ""]
        lines[lines.index("## Strong and weak scaling") + 2] += (
            " Grouped is an alternative resident plan with trades laid out by symbol. "
            "Both resident plans evaluate every trade and label on every call.")
    for mode in placements:
        def elapsed(n, r):
            return median(values[f"{n}/{r}/{mode}"])
        for r in sizes:
            small, large, weak = elapsed(1, r), elapsed(8, r), elapsed(r, r)
            x, y = elapsed(1, 1)/small, elapsed(8, 1)/large
            lines.append(f"| {mode} | {r} | {small:.4f} | {x:.3f}× | {x/r:.1%} | {large:.4f} | "
                         f"{y:.3f}× | {y/r:.1%} | {weak:.4f} | {weak/elapsed(1, 1)-1:+.1%} |")
    if meta.get("rank_graph"):
        lines += [
            "", "## Rank submission", "",
            "Compare local launches with CUDA Graph replay using the same snapshot, buffers "
            "and communicator. Setup is shared. Only local work is captured. Both paths "
            "perform the same NCCL reduction and rank the combined totals on GPU zero. "
            "The scaling table above always uses replay.", "",
            "| Key | Direct ms | Replay ms | Direct / replay |", "|---|---:|---:|---:|",
        ]
        for key, samples in values.items():
            n, r, p = key.split("/")
            if p.startswith(("direct-", "symbol-")):
                continue
            direct = median(values[f"{n}/{r}/direct-{p}"])
            graph = median(samples)
            lines.append(f"| {key} | {direct:.4f} | {graph:.4f} | {direct/graph:.3f}× |")
    lines += [
        "", "## Prior coordinator on the same allocation", "",
        "The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first "
        "in a separate process on the same worker. These changes include layout, local scheduling, "
        "reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.", "",
        "| Placement | GPUs | Process pipes ms | Device path ms | Speedup |", "|---|---:|---:|---:|---:|",
    ]
    for mode in prior:
        for r, case in ((1, "single"), (2, "strong")):
            old, new = prior[mode][case].elapsed, median(values[f"1/{r}/{mode}"])
            lines.append(f"| {mode} | {r} | {old:.4f} | {new:.4f} | {old/new:.2f}× |")
    lines += [
        "", "## Per-configuration statistics", "",
        "Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a "
        "first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered "
        "sample. Slowest is the median over five separate event measurements of the maximum rank "
        "time before reduction. These measurements do not establish inter-host scaling.", "",
        "| Key | Median | p95 | Mean | SD | Slowest | First | Setup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, times in values.items():
        row = info[key]
        stats = (median(times), times[28], mean(times), stdev(times),
                 median(max(v) for v in row["rank_ms"]), row["first_ms"], row["setup_ms"])
        lines.append(f"| {key} | " + " | ".join(f"{v:.4f}" for v in stats) + " |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
