"""Execute WarpDB's turnover SQL subset and optionally explain the observed plan."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import duckdb
from sql_bind import bind


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ("fixture", "distribution", "shuffle-seed", "backend", "policy",
           "workers", "tile-size", "device-budget-bytes")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sql-file", required=True, type=Path)
    parser.add_argument("--query", type=Path, default=ROOT / "build/cpu/query")
    parser.add_argument("--explain", nargs="?", const="text", choices=("text", "json"),
                        help="execute and show estimates, observed counts and results")
    for flag in RUNTIME:
        parser.add_argument("--" + flag)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--verify", action="store_true")
    # Keep the binary's rule that a forced configuration cannot be overwritten.
    flags = [arg.split("=")[0] for arg in sys.argv[1:] if arg.startswith("--")]
    if len(flags) != len(set(flags)):
        parser.error("duplicate option")
    return parser.parse_args()


def execute(args, plan):
    command = [args.query.resolve(), "--begin", str(plan.begin), "--end", str(plan.end),
               "--limit", str(plan.limit)]
    for flag in RUNTIME:
        value = getattr(args, flag.replace("-", "_"))
        if value is not None:
            command.extend(("--" + flag, value))
    if args.verify:
        command.append("--verify")
    if args.stream:
        command.append("--stream")
    with tempfile.TemporaryDirectory() as directory:
        stats = Path(directory) / "stats.json"
        if args.explain:
            command.extend(("--stats-json", stats))
        # Only checked integers and runner flags cross the process boundary.
        # SQL expressions and aliases never become executable command text.
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "query execution failed")
        rows = [dict(zip(plan.columns, (row["portfolio_id"], row["turnover"], row["matches"])))
                for row in json.loads(result.stdout)]
        return rows, json.loads(stats.read_text()) if args.explain else None


def estimate(fixture, plan):
    # Both built-in fixtures have known timestamp distributions. The small
    # fixture uses mean fanout because the estimate ignores symbol correlation.
    if fixture == "join-skew":
        active = int(plan.begin <= 100 < plan.end)
        return dict(trades=65536, labels=1048576, selected=65536 * active,
                    matches=1048576 * active, groups=1024 * active)
    selected = sum(plan.begin <= ts < plan.end for ts in (100, 101, 102, 103, 99, 110))
    matches = round(selected * 10 / 6)
    return dict(trades=6, labels=5, selected=selected, matches=matches, groups=min(2, matches))


def explain(args, plan, actual, rows):
    backend = args.backend or "cpu"
    fixture = args.fixture or "trades-small"
    policy = args.policy or {"cpu": "indexed", "direct": "tiles", "graph": "tiles",
                             "persistent": "counter", "tasks": "hints", "all": "all"}[backend]
    operators = ["filter_project", "build_labels", "probe_scan", "expand_group"]
    if args.stream:
        operators.append("merge_partials")
    operators.append("order_limit")
    physical = {
        "fixture": fixture, "backend": backend, "policy": policy,
        "begin": plan.begin, "end": plan.end, "limit": plan.limit, "columns": plan.columns,
        "operators": operators, "stream": args.stream, "exchanges": [], "fallback_reasons": [],
        "tile_size": None if backend == "cpu" or policy == "rows" else int(args.tile_size or 4096),
        "scratch_bytes": actual["scratch_bytes"],
        "placement": {
            "expand_group": backend,
            "other_batch_operators": "cpu" if backend == "cpu" else "direct",
            "partition_merge_order": "cpu" if args.stream else None,
        },
        "reason": "Reference plan builds labels to preserve the controlled probe distribution.",
    }
    return dict(plan=physical, estimates=estimate(fixture, plan), actual=actual, rows=rows)


def main():
    args = arguments()
    try:
        plan = bind(args.sql_file.read_text(encoding="utf-8"))
        rows, actual = execute(args, plan)
        if not args.explain:
            print(json.dumps(rows))
            return
        report = explain(args, plan, actual, rows)
        if args.explain == "json":
            print(json.dumps(report))
            return
        for section in ("plan", "estimates", "actual"):
            print(section.upper())
            for name, value in report[section].items():
                print(f"  {name} = {json.dumps(value)}")
        print("ROWS", json.dumps(rows))
    except (ValueError, OSError, duckdb.Error) as error:
        sys.exit(f"sql: {error}")


if __name__ == "__main__":
    main()
