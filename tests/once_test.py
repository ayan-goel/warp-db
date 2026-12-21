"""Reference checks for the fresh historical request and timing contract."""

import unittest

import duckdb
import numpy as np

from bench.engines.market import schedule
from bench.engines.once_evidence import validate_sample
from bench.engines.once_plans import BULK, PLANS, query


class SingleRequest(unittest.TestCase):
    def test_duckdb_variants(self):
        data = dict(symbol_id=np.array([2, 1, 2, 1], dtype=np.int32),
                    ts=np.array([43199999, 43200000, 86399999, 70000000], dtype=np.int64),
                    price_ticks=np.array([1, 1000000, 3000000, 2], dtype=np.int64),
                    qty=np.array([5, 1200000, 0, 10], dtype=np.int32))
        with duckdb.connect() as db:
            for narrow in (True, False):
                self.assertEqual(sorted(query(db, data, narrow)), [(1, 1200000000020, 2), (2, 0, 1)])
                self.assertEqual(db.execute("show tables").fetchall(), [])

    def test_inclusive_timing(self):
        case = dict(checksum="a" * 64)
        sample = dict(day="day", plan="WarpDB histogram", verified=True, iteration=0,
                      ms=7.0, registration_ms=2, preparation_ms=4, sizes=[300, 110], **case)

        def validate(row):
            validate_sample(row, case, "day", 0, "WarpDB histogram")

        validate(sample)
        for change in (dict(ms=6), dict(registration_ms=-1), dict(preparation_ms=0),
                       dict(verified=False), dict(plan="WarpDB sort"), dict(ms=float("nan")),
                       dict(iteration=1), dict(checksum="0"*64), dict(sizes=[300, 112])):
            with self.assertRaises(ValueError):
                validate(dict(sample, **change))

    def test_complete_rounds(self):
        for plans in (PLANS, (*PLANS, BULK)):
            entries = list(schedule(plans))
            self.assertEqual(len(entries), 36 * len(plans))
            self.assertEqual(entries, list(schedule(plans)))
            for i in range(-6, 30):
                self.assertCountEqual([p for j, p in entries if j == i], plans)
