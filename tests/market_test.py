"""Historical trade checks using tiny, local exchange-format examples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import duckdb
import numpy as np

from bench.engines.market import schedule
from bench.engines.market_data import DAYS, LOTS, archive, normalize
from bench.engines.market_evidence import SETUPS, lengths, load
from bench.engines.market_plans import PLANS, duck, rank, selected


class Market(unittest.TestCase):
    def parse(self, lines):
        with TemporaryDirectory() as dest, duckdb.connect() as db:
            path = Path(dest) / "trades.zip"
            with ZipFile(path, "w") as z:
                z.writestr("trades.csv", "".join(
                    f"{i},{price},{qty},0,{1704931200000 + ms},True,True\n"
                    for i, price, qty, ms in lines))
            return normalize(db, path, DAYS[0], 100000)

    def test_exact_units_and_boundary(self):
        rows, answer = self.parse([(3, "0.01", "0.00001", 86399999),
                                   (1, "12.34", "0.00003", 43199999),
                                   (2, "46654.01", "0.00123", 43200000)])
        self.assertEqual(answer, [4665401 * 123 + 1, 2])
        self.assertEqual(list(rows["qty"]), [3, 123, 1])
        self.assertEqual(list(selected(rows)["price_ticks"]), [4665401, 1])

    def test_reject_wrong_day_and_lossy_scaling(self):
        for price, qty, ms in [("0.001", "1", 1), ("1", "0.000001", 1),
                               ("1", "1", -1), ("1", "1", 86400000)]:
            with self.assertRaises(ValueError):
                self.parse([(1, price, qty, ms), (2, "1", "1", 43200000)])
        with self.assertRaises(ValueError):
            self.parse([(1, "1", "1", 43200000)] * 2)

    def test_changed_archive(self):
        with TemporaryDirectory() as root:
            (Path(root) / f"BTCUSDT-trades-{DAYS[0]}.zip").write_bytes(b"unknown revision")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive(Path(root), "BTCUSDT", DAYS[0])

    def test_tail_padding_and_ranking(self):
        quantities = [1023] * 193 + [1024] * 65 + [1]
        n = len(quantities)
        data = dict(symbol_id=np.zeros(n, dtype=np.int32),
                    price_ticks=np.ones(n, dtype=np.int64), qty=np.array(quantities, dtype=np.int32),
                    ts=np.array([43200000] * (n - 1) + [0]))
        with duckdb.connect() as db:
            db.register("original", data)
            prefix = 24 + 66 * 8 + 4 * 16
            self.assertEqual(lengths(db), [prefix + 24 + 4 * n, prefix])
            self.assertEqual(duck(db, "original", "q", True)(), [(0, sum(quantities) - 1, n - 1)])
        self.assertEqual(rank([(i, 10, 1) for i in reversed(range(12))])[-1][0], 9)

    def test_interleaving(self):
        rounds = list(schedule())
        self.assertEqual(rounds, list(schedule()))
        for i in range(-6, 30):
            self.assertCountEqual([plan for r, plan in rounds if r == i], PLANS)

    def test_missing_or_unverified_timing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = dict(suite="market", commit="a"*40, gpu="NVIDIA A10, test",
                            cpu_cores_requested=4, samples=30, warmups=5)
            (root / "manifest.json").write_text(json.dumps(manifest))
            case = dict(counts={k+"USDT": 2 for k in LOTS}, rows=24, selected=12,
                        totals=[[i, 3, 1] for i in range(12)], checksum="a"*64,
                        setup_ms=dict.fromkeys(SETUPS, 1), first_ms=dict.fromkeys(PLANS, 2), sizes=[100, 50])
            info = dict(cases=dict.fromkeys(DAYS, case), threads=4, seed=42, rounds=30, warmups=5)
            (root / "cases.json").write_text(json.dumps(info))
            records = [json.dumps(dict(day=d, plan=p, iteration=i, ms=1, verified=True, checksum="a"*64))
                       for d in DAYS for i, p in schedule() if i >= 0]
            samples = root / "samples.jsonl"
            samples.write_text("\n".join(records))
            load(root)
            for data in (records[:-1], records[::-1], records + records[:1],
                         [records[0].replace("true", "false")] + records[1:]):
                samples.write_text("\n".join(data))
                with self.assertRaises(ValueError):
                    load(root)
