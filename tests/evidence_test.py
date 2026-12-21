"""Ensure incomplete or mixed runs cannot produce published comparisons."""

import json
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
import unittest

from bench.engines import report, scale_report, team_report

REPORTS = Path(__file__).resolve().parents[1] / "reports"


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_engine_matrix(self):
        source = REPORTS / "engines"
        for name in ("cases.json", "manifest.json", "engines.jsonl"):
            copy(source / name, self.root)
        path = self.root / "engines.jsonl"
        _, metrics = report.load(self.root)
        self.assertEqual(len(metrics), 40)
        records = path.read_text().splitlines()
        for broken in (records[1:], records + records[:1]):
            path.write_text("\n".join(broken))
            with self.assertRaises(ValueError):
                report.load(self.root)

        for key, value in (("verified", False), ("input_checksum", "0" * 64),
                           ("ms", -1), ("phase", "invalid")):
            altered = dict(json.loads(records[0]), **{key: value})
            path.write_text("\n".join([json.dumps(altered), *records[1:]]))
            with self.assertRaises(ValueError):
                report.load(self.root)

    def test_snapshot_matrix(self):
        reference, _ = report.load(REPORTS / "engines")
        suites = (("pipeline", 70), ("fast", 70), ("grouped", 77), ("reuse", 54), ("compact", 56))
        for suite, size in suites:
            info, metrics = report.load(REPORTS / suite)
            self.assertEqual(len(metrics), size)
            for case, detail in info["cases"].items():
                previous = reference["cases"][case]
                for field in ("checksum", "output", "config"):
                    self.assertEqual(detail[field], previous[field])

        for name in ("cases.json", "manifest.json", "engines.jsonl"):
            copy(REPORTS / "compact" / name, self.root)
        path = self.root / "cases.json"
        info["cases"]["q6-4x"]["preparation_ms"]["WarpDB compact"] = -1
        path.write_text(json.dumps(info))
        with self.assertRaises(ValueError):
            report.load(self.root)

    def test_collectives(self):
        suites = (("team4", 16), ("team8-direct", 20), ("team8", 40), ("rank8", 60), ("symbols", 90))
        for suite, size in suites:
            _, _, _, samples, _ = team_report.load(REPORTS / suite)
            self.assertEqual(len(samples), size)

        for name in ("manifest.json", "teams.json", "team.jsonl", "dense.jsonl",
                     "pinned.jsonl", "resident.jsonl"):
            copy(REPORTS / "symbols" / name, self.root)
        path = self.root / "team.jsonl"
        original = path.read_text()
        rows = original.splitlines()
        for broken in (rows[1:], rows + rows[:1]):
            path.write_text("\n".join(broken))
            with self.assertRaises(ValueError):
                team_report.load(self.root)
        path.write_text(original)

        # A plausible timing without all peers can hide a failed rank.
        # Require all probes and the same input on both submission paths.
        details = self.root / "teams.json"
        valid = details.read_text()
        for field, value in (("rank_ms", [[1.0]] * 5), ("checksum", "0" * 64),
                             ("first_ms", 0), ("setup_ms", -1)):
            altered = json.loads(valid)
            altered["8/8/symbol-pinned"][field] = value
            details.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                team_report.load(self.root)

    def test_shard_inputs(self):
        checksums = {}
        scale_report.load(REPORTS / "scale-dense/scale.jsonl", "dense", checksums)
        for layout in ("dense", "pinned", "resident"):
            path = REPORTS / "shards" / f"{layout}.jsonl"
            scale_report.load(path, layout, checksums)
            for row in map(json.loads, path.read_text().splitlines()):
                self.assertEqual(row["rank_groups"], [4096] * row["ranks"])

    def test_matched_scaling(self):
        source = REPORTS / "scale-dense"
        checksums = {}
        scale_report.load(source / "control.jsonl", "rows", checksums)
        path = source / "scale.jsonl"
        scale_report.load(path, "dense", checksums)
        with self.assertRaises(ValueError):
            scale_report.load(path, "rows", checksums)

        # A consistent but different weak-scaling dataset can pass a check of
        # one file in isolation. It must fail against the paired control.
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["case"] == "weak":
                row["input_checksum"] = "f" * 64
        altered = self.root / path.name
        altered.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaises(ValueError):
            scale_report.load(altered, "dense", checksums)


if __name__ == "__main__":
    unittest.main()
