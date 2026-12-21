"""Reject incomplete paired measurements, reordered blocks and mixed byte counts."""

from copy import deepcopy
import unittest

import numpy as np

from bench.engines.block_evidence import digest, price_sizes, window_sizes
from bench.engines.window_evidence import layouts, validate_windows, variants

LAYOUTS = ("pinned-base", "pinned-full", "pinned-pruned", "pinned-direct",
           "resident-base", "resident-window", "resident-direct")
BASE = {"pinned-base": 126615552, "resident-base": 202375168}


def fixture(width, prices=False):
    cases = {}
    parts = [f"{i+1:064x}" for i in range(8)]
    for w in sorted({1, width}):
        stride = 8 // w
        shards = [digest(parts[i:i+stride]) for i in range(0, 8, stride)]
        for layout in layouts(prices):
            for codec, batch in variants(w, layout):
                sizes = [[BASE[layout]] * 2 if layout in BASE else [72000000+i, 36000000+i]
                         for i in range(8)]
                if layout.endswith(("-price", "-fused")):
                    sizes = [[50000000+i, 18000000+i] for i in range(8)]
                cases[f"192/{w}/{layout}/{codec}/{batch}"] = dict(
                    checksum=digest(parts), blocks=parts.copy(), shards=shards.copy(), sizes=sizes)
    return dict(seed=50, window=True, prices=prices, scales=[192], width=width), cases


class WindowEvidence(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(tuple(layouts()), LAYOUTS)
        for width in (1, 2, 4, 8):
            meta, cases = fixture(width)
            for seed in (42, 50):
                matrix = validate_windows(dict(meta, seed=seed), cases)
                self.assertEqual(len(matrix), 26 if width == 1 else 50)
                self.assertEqual(matrix["192/1/pinned-full/dense/1"], (192, 1))
                self.assertNotIn("192/1/pinned-full/cpu/8", matrix)
                self.assertEqual(matrix["192/1/resident-direct/cpu/8"], (192, 1))
                if width > 1:
                    self.assertEqual(matrix[f"192/{width}/pinned-pruned/stream-cert/8"], (192, width))
                    self.assertEqual(matrix[f"192/{width}/resident-window/packed/1"], (192, width))
                    self.assertFalse(list(variants(width, "pinned-full")))

    def test_price_variants(self):
        meta, cases = fixture(8, True)
        self.assertEqual(len(validate_windows(meta, cases)), 64)
        cases["192/8/pinned-fused/stream-cert/8"]["sizes"][0][0] += 1
        with self.assertRaises(ValueError):
            validate_windows(meta, cases)

    def test_price_lengths(self):
        # One cold row, a hot symbol with two price runs and an out-of-range
        # row. An odd tick count must round up to include the final nibble.
        trades = dict(symbol_id=np.array([0]*4097 + [1, 0]),
                      ts=np.array([109]*4098 + [110]),
                      price_ticks=np.array([128]*4096 + [127, 8, 100]))
        data = dict(trades=trades, labels=dict(symbol_id=[0, 1]))
        selected = 4 + 24 + 24 + 8 * 683 + 16 * 22
        self.assertEqual(price_sizes(data), [selected + 2049 + 24, selected])
        plain = 4 + 24 + 8 * 1366 + 16 * 6
        self.assertEqual(window_sizes(data), [plain + 24, plain])

    def test_invalid_experiment(self):
        meta, cases = fixture(1)
        for field, value in (("width", True), ("seed", 51), ("window", 1),
                             ("seed", 50.), ("scales", [192.]), ("scales", [1, 192])):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_windows(dict(meta, **{field: value}), cases)

    def test_extra_or_missing_control(self):
        meta, cases = fixture(8)
        control = cases.pop("192/1/resident-direct/dense/8")
        with self.assertRaises(ValueError):
            validate_windows(meta, cases)
        cases["192/1/resident-direct/dense/8"] = control
        cases["192/4/resident-direct/stream/8"] = control
        with self.assertRaises(ValueError):
            validate_windows(meta, cases)

    def test_different_inputs(self):
        meta, cases = fixture(8)
        for field in ("blocks", "shards", "sizes", "checksum"):
            changed = deepcopy(cases)
            row = changed["192/8/pinned-direct/packed/1"]
            row[field] = "f"*64 if field == "checksum" else row[field][::-1]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_windows(meta, changed)
        for bad in ("-" * 64, "0", None, f"{2:064x}"):
            next(iter(cases.values()))["blocks"][0] = bad
            with self.assertRaises(ValueError):
                validate_windows(meta, cases)

    def test_encoded_sizes(self):
        meta, cases = fixture(1)
        for layout in BASE:
            changed = deepcopy(cases)
            changed[f"192/1/{layout}/cpu/1"]["sizes"][0][1] += 1
            with self.assertRaises(ValueError):
                validate_windows(meta, changed)
        for pair in ([3, 0], [4, 5], [5, 5], [6., 2], [2, True], [BASE["pinned-base"], 5], [8]):
            # Corrupt every copy identically to exercise the domain checks
            # independently of comparison across plans.
            for key, row in cases.items():
                if key.split("/")[2] not in BASE:
                    row["sizes"][0] = pair
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                validate_windows(meta, cases)
