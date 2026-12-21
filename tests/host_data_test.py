"""Guard the fixed cross-host tape and full partial-sum contract."""

import unittest

import numpy as np

from bench.engines.host_data import WIDTHS, check_packed, snapshot, turnover_bound


class HostData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = snapshot(1, 1)

    def test_reproduces_fixed_tape(self):
        # Match the earlier one-host benchmark before comparing any timings.
        self.assertEqual(self.base.checksum, "72e07891d357e712c4073097209581a687fe3af08c49df5da07d17a853be1f4d")
        self.assertEqual(self.base.answer[0], (3473, 296518089532, 3982))
        self.assertEqual(self.base.bound, 211489088635840)
        self.assertEqual(self.base.totals.shape, (2, 4096))
        self.assertEqual(self.base.totals.dtype, np.uint64)
        other = snapshot(2, 1)
        for name, column in self.base.tables["labels"].items():
            np.testing.assert_array_equal(column, other.tables["labels"][name])

    def test_partition_and_full_oracle(self):
        for width in WIDTHS:
            s = self.base.with_width(width)
            merged = np.zeros_like(s.totals)
            for rank in range(width):
                part = s.shard(rank)
                self.assertIs(part["labels"], s.tables["labels"])
                for name, column in part["trades"].items():
                    self.assertTrue(np.shares_memory(column, s.tables["trades"][name]))
                    self.assertEqual(len(column), (1 << 20) // width)
                merged += s.local_totals(rank, packed=True)
            np.testing.assert_array_equal(merged, s.totals)

    def test_unsigned_codec_edges(self):
        partial = np.array([[2**48 - 1], [2**16 - 1]], dtype=np.uint64)
        check_packed(partial)
        for row in (0, 1):
            invalid = partial.copy()
            invalid[row] += 1
            with self.assertRaises(OverflowError):
                check_packed(invalid)

    def test_arithmetic_bounds(self):
        prices = np.array([1, 3], dtype=np.int64)
        table = dict(trades=dict(price_ticks=prices, qty=np.array([1, 2], dtype=np.int32)),
                     labels=dict(symbol_id=np.array([0, 1, 1])))
        self.assertEqual(turnover_bound(table), 14)
        for invalid in (-1, 2**62):
            prices[0] = invalid
            with self.assertRaises(OverflowError):
                turnover_bound(table)

    def test_invalid_partition(self):
        for size in (True, 0, 3, -1, 32):
            with self.assertRaises(ValueError):
                snapshot(size, 1)
            with self.assertRaises(ValueError):
                snapshot(1, size)
        for rank in (False, 1, -1, 0.0):
            with self.assertRaises(ValueError):
                self.base.shard(rank)


if __name__ == "__main__":
    unittest.main()
