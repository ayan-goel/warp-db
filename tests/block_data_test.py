"""Exercise global selection, duplicate contributions and exact arithmetic."""

import unittest
from unittest.mock import patch

import numpy as np

from bench.engines.block_data import block, combine
from bench.engines.host_data import snapshot
from bench.engines.teams import oracle


def empty():
    return np.zeros((2, 4096), dtype=np.uint64)


class BlockData(unittest.TestCase):
    def test_query_equivalence(self):
        # A small pair fits the CPU test suite and lets DuckDB execute a
        # single independent query over the concatenated physical rows.
        with patch("bench.engines.block_data.ROWS", 1 << 20):
            first, second = block(0), block(1)
        self.assertEqual(first.checksum, snapshot(1, 1).checksum)
        self.assertNotEqual(first.checksum, second.checksum)
        labels = first.tables["labels"]
        for name, values in labels.items():
            np.testing.assert_array_equal(second.tables["labels"][name], values)
        trades = {name: np.concatenate((column, second.tables["trades"][name]))
                  for name, column in first.tables["trades"].items()}
        expected, all_groups = oracle({"trades": trades, "labels": labels}, 4096)
        winners, totals = combine([first.totals, second.totals])
        self.assertEqual(expected, winners)
        np.testing.assert_array_equal(all_groups, totals)

    def test_global_only_winner(self):
        a, b = empty(), empty()
        a[:, :10] = [[8], [1]]
        b[:, 10:20] = [[8], [1]]
        for partial in (a, b):
            partial[:, 20] = 7, 1
        winners, _ = combine([a, b])
        self.assertEqual(winners, [(20, 14, 2)] + [(i, 8, 1) for i in range(9)])

    def test_empty_and_matched_zero(self):
        row = empty()
        self.assertEqual(combine([row])[0], [])
        row[1, 4095] = 1
        self.assertEqual(combine([row] * 8)[0], [(4095, 0, 8)])
        self.assertEqual(row[1, 4095], 1)

    def test_limits(self):
        high, more = empty(), empty()
        high[:, 0] = [2**63 - 1, 2**64 - 1]
        self.assertEqual(combine([high])[0], [(0, 2**63 - 1, 2**64 - 1)])
        more[:, 0] = [0, 1]
        with self.assertRaises(OverflowError):
            combine([high, more])
        high[1, 0] = 1
        more[0, 0] = 1
        with self.assertRaises(OverflowError):
            combine([high, more])

    def test_invalid(self):
        for index in (-1, 8, True, 1.0):
            with self.assertRaises(ValueError):
                block(index)
        bad = empty()
        bad[0, 0] = 1
        for inputs in ([], [empty()] * 9, [bad], [empty().T], [empty().astype(np.float64)]):
            with self.assertRaises(ValueError):
                combine(inputs)


if __name__ == "__main__":
    unittest.main()
