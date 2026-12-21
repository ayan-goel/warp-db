"""Exercise the benchmark's dense merge without a CUDA runtime."""

import unittest

from bench.engines.native import Group
from bench.engines.partials import merge_dense, merge_rows, pack


def block(rows):
    buf = (Group * len(rows))(*(Group(*row) for row in rows))
    return pack(buf, len(rows), 32)


class Partials(unittest.TestCase):
    def test_global_winner_outside_local_limit(self):
        shards = [[(i, 10, 2) for i in range(start, start + 10)] + [(29, 9, 1)]
                  for start in (0, 10)]
        result = merge_dense([block(shard) for shard in shards])
        self.assertEqual(result, merge_rows(shards))
        self.assertEqual(result[0], (29, 18, 2))
        self.assertEqual(result[-1], (8, 10, 2))

    def test_zero_turnover_and_empty_shard(self):
        self.assertEqual(merge_dense([block([]), block([(3, 0, 2), (1, 0, 1)])]),
                         [(1, 0, 1), (3, 0, 2)])

    def test_reject_invalid_partials(self):
        for rows in [[(-1, 1, 2)], [(32, 1, 2)], [(0, 1, 0)], [(0, -1, 1)],
                     [(0, 1, 1), (0, 2, 1)], [(0, 1, 2**63)]]:
            with self.assertRaises(ValueError):
                block(rows)
        with self.assertRaises(ValueError):
            merge_dense([block([(1, 2**63 - 1, 1)]), block([(1, 1, 1)])])


if __name__ == "__main__":
    unittest.main()
