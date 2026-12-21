"""Check the compiled CPU query against SQL without sharing a physical plan."""

import json
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "queries/turnover.sql").read_text()


def compare(expected, *args):
    process = subprocess.run([sys.argv[1], *args], capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"{args}: {process.stderr}")
    actual = json.loads(process.stdout)
    rows = [(g["portfolio_id"], g["turnover"], g["matches"]) for g in actual]
    if rows != expected:
        raise AssertionError(f"{args}: got {rows[:10]} ({len(rows)} rows), "
                             f"expected {expected[:10]} ({len(expected)} rows)")


def check_reference(db):
    db.execute((ROOT / "tests/trades-small.sql").read_text())
    expected = db.execute(SQL).fetchall()
    if expected != [(7, 940, 4), (9, 540, 2)]:
        raise AssertionError(expected)
    compare(expected, "--fixture", "trades-small", "--backend", "cpu")
    compare(expected[:1], "--limit", "1")


def check_skew(db):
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
        compare(top, *args)
        compare(full, *args, "--limit", "1024")
        compare(full, *args, "--limit", "1024", "--shuffle-seed", "42")


def check_errors():
    for args in [["--backend", "persistent"], ["--limit", "0"], ["--limit", "10x"],
                 ["--limit", "-1"], ["--shuffle-seed", "42"], ["--unknown"],
                 ["--fixture"], ["--fixture", "join-skew", "--distribution", "other"]]:
        p = subprocess.run([sys.argv[1], *args], capture_output=True, text=True)
        if p.returncode != 1 or p.stdout or not p.stderr:
            raise AssertionError(f"Expected diagnostic for {args}: {p}")


if __name__ == "__main__":
    with duckdb.connect(":memory:") as db:
        check_reference(db)
        check_skew(db)
    check_errors()
