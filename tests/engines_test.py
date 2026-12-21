"""Compare the benchmark SQL with independent scalar joins on small data."""

import unittest

import duckdb
import numpy as np

from bench.engines.datasets import TapeConfig, checksum, commerce, tape
from bench.engines.labels import work
from bench.engines.native import checked
from bench.engines.plans import sql


def oracle(kind, data):
    with duckdb.connect(config={"threads": 1}) as db:
        for table, arrays in data.items():
            db.register(table, arrays)
        return db.execute(sql(kind)).fetchall()


def records(table):
    return [dict(zip(table, values)) for values in zip(*(col.tolist() for col in table.values()))]


class EngineInputs(unittest.TestCase):
    def test_tape(self):
        for probability in (0, 0.5, 1):
            config = TapeConfig(rows=513, groups=31, symbols=33, selectivity=probability,
                                skew=probability, duplication=probability, seed=89)
            data = tape(config)
            self.assertEqual(checksum(data), checksum(tape(config)))
            labels = records(data["labels"])
            groups = {}
            for trade in records(data["trades"]):
                if 100 <= trade["ts"] < 110:
                    for label in labels:
                        if label["symbol_id"] == trade["symbol_id"]:
                            key = label["portfolio_id"]
                            total, count = groups.get(key, (0, 0))
                            groups[key] = (total + trade["price_ticks"] * trade["qty"], count + 1)
            top = sorted([(k, *v) for k, v in groups.items()], key=lambda row: (-row[1], row[0]))[:10]
            for plan in ("tape", "early"):
                self.assertEqual(oracle(plan, data), top)

    def test_orders(self):
        for n in (1, 16384):
            data = commerce(n)
            lines = records(data["lineitems"])
            customers = records(data["customers"])
            orders = records(data["orders"])
            revenue = 0
            groups = {}
            for line in lines:
                date, price, pct = line["ship_date"], line["price_cents"], line["discount_pct"]
                if 19940101 <= date < 19950101 and 5 <= pct <= 7 and line["quantity"] < 24:
                    revenue += price * pct
                order = orders[line["order_id"]]
                if customers[order["customer_id"]]["segment"] != 1:
                    continue
                if order["order_date"] < 19950315 < date:
                    key = (order["order_id"], order["order_date"], order["priority"])
                    groups[key] = groups.get(key, 0) + price * (100 - pct)
            top = sorted([(*k, v) for k, v in groups.items()], key=lambda r: (-r[3], r[1], r[0]))[:10]
            self.assertEqual(oracle("q6", data), [(revenue,)])
            self.assertEqual(oracle("q3", data), top)

    def test_label_multiplicity(self):
        # Two active symbols share portfolio 0. Only the 32 identical keys
        # in the first warp can collapse into a single portfolio update.
        trades = {"symbol_id": np.array([0, 0, 1, 2]), "ts": np.array([100, 109, 101, 110])}
        labels = {"symbol_id": np.array([0] * 33 + [1, 2]),
                  "portfolio_id": np.zeros(35, dtype=np.int32)}
        self.assertEqual(work({"trades": trades, "labels": labels}, 3, 1),
                         dict(logical=67, labels=35, active=34, combined=3))

    def test_bounds(self):
        for config in (TapeConfig(rows=0), TapeConfig(skew=2), TapeConfig(fanout=-1)):
            with self.assertRaises(ValueError):
                tape(config)
        for col in (np.arange(5, dtype=np.int64), np.arange(10, dtype=np.int32)[::2]):
            with self.assertRaises(ValueError):
                checked({"x": col}, ["x"])


if __name__ == "__main__":
    unittest.main()
