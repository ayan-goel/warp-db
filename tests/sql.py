"""Exercise SQL binding, runner integration and EXPLAIN against independent SQL."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import duckdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sql_bind import bind


SQL = (ROOT / "queries/turnover.sql").read_text()


def check_shapes():
    plan = bind(SQL.upper().replace(" ASC", ""))
    assert (plan.begin, plan.end, plan.limit) == (100, 110, 10)
    assert bind(SQL.replace("100", "-9223372036854775808")).begin == -(1 << 63)
    assert bind(SQL.replace("t.", "trades.").replace(" AS t\n", "\n")) == bind(SQL)

    # Every rejected variant changes SQL semantics or crosses the typed plan's
    # numeric limits. No unsupported clause may disappear during lowering.
    changes = [
        ("SELECT", "SELECT DISTINCT"), ("FROM trades", "FROM bogus"),
        ("JOIN", "LEFT JOIN"), ("t.symbol_id", "t.qty"), ("l.symbol_id", "t.symbol_id"),
        ("t.price_ticks", "l.price_ticks"), (" * ", " + "), ("SUM(", "AVG("),
        ("SUM(", "SUM(DISTINCT "), ("COUNT(*)", "COUNT(t.qty)"),
        ("COUNT(*)", "COUNT(*) FILTER (WHERE t.qty > 1)"), ("AND", "OR"),
        (">=", ">"), ("100", "99.9"), ("100", "?"), ("100", "9223372036854775808"),
        ("GROUP BY", "AND t.qty > 1 GROUP BY"), ("GROUP BY l.portfolio_id", "GROUP BY t.qty"),
        ("ORDER BY", "HAVING COUNT(*) > 1 ORDER BY"), ("DESC", "ASC"),
        (", l.portfolio_id ASC", ""), ("turnover DESC", "matches DESC"),
        ("AS matches", "AS turnover"), ("LIMIT 10", "LIMIT 0"), ("LIMIT 10", "LIMIT -1"),
        ("LIMIT 10", "LIMIT 18446744073709551616"), ("LIMIT 10", "LIMIT 1 OFFSET 1"),
        ("LIMIT 10", ""), (";", "; SELECT 1;"), ("SELECT", "SELCT"),
    ]
    for old, new in changes:
        try:
            bind(SQL.replace(old, new))
        except ValueError as error:
            assert "byte" in str(error), (old, new, error)
            continue
        raise AssertionError(f"accepted {old!r} -> {new!r}")


def check_runner(query, gpu, file):
    def run(sql, *flags):
        file.write_text(sql)
        return subprocess.run([sys.executable, ROOT / "tools/sql.py", "--query", query,
                               "--sql-file", file, *flags], text=True, capture_output=True)

    def rows(sql, *flags):
        result = run(sql, *flags)
        if result.returncode:
            raise AssertionError(result.stderr)
        return json.loads(result.stdout)

    renamed = """
        SELECT b.portfolio_id AS id, SUM(a.price_ticks * a.qty) AS net, COUNT(*) AS n
        FROM trades a INNER JOIN labels b ON a.symbol_id = b.symbol_id
        WHERE a.ts >= -1 AND a.ts < 103 GROUP BY b.portfolio_id
        ORDER BY net DESC, id ASC LIMIT 1
    """
    with duckdb.connect(":memory:") as db:
        db.execute((ROOT / "tests/trades-small.sql").read_text())
        for sql in (SQL, renamed, SQL.replace("100", "110")):
            result = db.execute(sql)
            columns = [field[0] for field in result.description]
            assert rows(sql) == [dict(zip(columns, values)) for values in result.fetchall()]

    report = rows(SQL, "--explain", "json")
    assert report["plan"]["backend"] == "cpu"
    assert report["estimates"]["selected"] == report["actual"]["selected"] == 4
    assert report["actual"]["matches"] == 6 and report["actual"]["groups"] == 2
    assert report["rows"][0]["turnover"] == 940
    text = run(SQL, "--explain")
    assert not text.returncode and "probe_scan" in text.stdout and "ACTUAL" in text.stdout
    for sql, flags in [(SQL + "DROP TABLE trades;", []), (SQL, ["--begin", "5"])]:
        failure = run(sql, *flags)
        assert failure.returncode and failure.stderr and not failure.stdout

    if gpu:
        report = rows(SQL, "--fixture", "join-skew", "--distribution", "concentrated",
                      "--backend", "direct", "--stream", "--device-budget-bytes", "8388608",
                      "--verify", "--explain", "json")
        stats = report["actual"]
        assert stats["batches"] > 1
        assert 0 < stats["peak_bytes"] <= stats["budget_bytes"] == 8388608 < stats["input_bytes"]
        assert report["rows"] == [dict(portfolio_id=i, turnover=1024, matches=1024)
                                  for i in range(10)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    check_shapes()
    with tempfile.TemporaryDirectory() as folder:
        check_runner(args.query, args.gpu, Path(folder) / "query.sql")
