"""Check the compiled query against SQL without sharing a physical plan."""

import argparse
import json
import subprocess
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "queries/turnover.sql").read_text()


def compare(query, expected, *args):
    process = subprocess.run([query, *args], capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"{args}: {process.stderr}")
    actual = json.loads(process.stdout)
    rows = [(g["portfolio_id"], g["turnover"], g["matches"]) for g in actual]
    if rows != expected:
        raise AssertionError(f"{args}: got {rows[:10]} ({len(rows)} rows), "
                             f"expected {expected[:10]} ({len(expected)} rows)")


def check_reference(db, query, gpu):
    db.execute((ROOT / "tests/trades-small.sql").read_text())
    expected = db.execute(SQL).fetchall()
    if expected != [(7, 940, 4), (9, 540, 2)]:
        raise AssertionError(expected)
    compare(query, expected, "--fixture", "trades-small", "--backend", "cpu")
    compare(query, expected[:1], "--limit", "1")
    if gpu:
        compare(query, expected, "--fixture", "trades-small", "--backend", "all", "--verify")
        compare(query, expected, "--backend", "tasks", "--workers", "1", "--tile-size", "1")


def check_skew(db, query, gpu):
    # Reconstruct E1 from its formulas. Shuffling the probes cannot change a
    # grouped result, so the same oracle covers ordered and shuffled inputs.
    db.execute("""
        CREATE OR REPLACE TABLE trades AS
        SELECT i+1 AS trade_id, i::INT AS symbol_id, 100::BIGINT AS ts,
               1::BIGINT AS price_ticks, 1 AS qty FROM range(65536) AS r(i)
    """)
    for name, width in [("uniform", 16), ("concentrated", 1024), ("single-key", 1048576)]:
        db.execute("""
            CREATE OR REPLACE TABLE labels AS
            SELECT (j // ?)::INT AS symbol_id, (j % 1024)::INT AS portfolio_id
            FROM range(1048576) AS r(j)
        """, [width])
        top = db.execute(SQL).fetchall()
        full = db.execute(SQL.replace("LIMIT 10", "LIMIT 1024")).fetchall()
        if full != [(i, 1024, 1024) for i in range(1024)] or top != full[:10]:
            raise AssertionError(f"Unexpected SQL result for {name}")
        args = ["--fixture", "join-skew", "--distribution", name]
        compare(query, top, *args)
        compare(query, full, *args, "--limit", "1024")
        compare(query, full, *args, "--limit", "1024", "--shuffle-seed", "42")
        if gpu:
            # Compare all portfolios once per distribution. A top-ten result
            # alone could hide missing or duplicated groups below the cutoff.
            compare(query, full, *args, "--limit", "1024", "--backend", "all", "--verify")


def check_errors(query, gpu):
    cases = [
        ["--limit", "0"], ["--limit", "10x"], ["--limit", "-1"],
        ["--shuffle-seed", "42"], ["--unknown"], ["--fixture"],
        ["--fixture", "join-skew", "--distribution", "other"],
        ["--backend", "auto"], ["--backend", "all"], ["--verify"],
        ["--backend", "direct", "--backend", "cpu"],
        ["--device-budget-bytes", "1024"], ["--policy", "tiles"],
        ["--backend", "direct", "--policy", "bad"],
        ["--backend", "direct", "--policy", "rows", "--tile-size", "32"],
        ["--backend", "graph", "--policy", "tiles"],
        ["--backend", "graph", "--workers", "1"],
        ["--backend", "persistent", "--workers", "0"],
        ["--backend", "persistent", "--workers", "4294967296"],
        ["--backend", "persistent", "--tile-size", "0"],
    ]
    if not gpu:
        cases.extend([["--backend", "persistent"], ["--backend", "all", "--verify"]])
    for args in cases:
        p = subprocess.run([query, *args], capture_output=True, text=True)
        if p.returncode != 1 or p.stdout or not p.stderr:
            raise AssertionError(f"Expected diagnostic for {args}: {p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--gpu", action="store_true", help="verify all CUDA expansion modes")
    options = parser.parse_args()
    with duckdb.connect(":memory:") as db:
        check_reference(db, options.query, options.gpu)
        check_skew(db, options.query, options.gpu)
    check_errors(options.query, options.gpu)
