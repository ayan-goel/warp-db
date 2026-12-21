"""Reject mixed-host results, duplicate observations and mismatched snapshots."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.engines.datasets import checksum
from bench.engines.host_data import snapshot
from bench.engines.host_evidence import load, matrix, replay


class HostEvidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.json"
        self.details = self.root / "cases.json"
        self.log = self.root / "samples.jsonl"
        nodes = [dict(boot_digest=str(i) * 64, gpu_uuid=f"GPU-{i}", rank=i,
                      model="T4", region="us-east") for i in range(2)]
        self.meta = dict(commit="e" * 40, width=2, nodes=nodes,
                         route="i6pn", seed=42, warmups=5, rounds=30, scales=[1, 2, 8, 24])
        self.manifest.write_text(json.dumps(self.meta))
        self.cases = {}
        self.rows = []
        for key, (n, hosts) in matrix(2):
            digest = f"{n:064x}"
            shard_ids = [digest] if hosts == 1 else ["a" * 64, "b" * 64]
            self.cases[key] = dict(checksum=digest, shards=shard_ids, first_ms=10,
                                   setup_ms=[1] * hosts, answer=[[i, 42, 1] for i in range(10)])
            for i in reversed(range(30)):
                self.rows.append(dict(key=key, iteration=i, checksum=digest, verified=True,
                                      rank_ms=[1.1] * hosts, ms=2.2, merge_ms=0))
        self.details.write_text(json.dumps(self.cases))
        self.log.write_text("\n".join(map(json.dumps, self.rows)))

    def test_order_and_matrix(self):
        meta, cases, samples = load(self.root)
        self.assertEqual(meta, self.meta)
        self.assertEqual(cases, self.cases)
        self.assertEqual(len(samples), 36)
        self.assertEqual(len(dict(matrix(4))), 60)
        self.assertEqual(len(dict(matrix(8))), 78)
        self.assertNotIn("2/1/resident/single/1", cases)
        self.assertIn("24/2/pinned/packed/8", cases)
        for series in samples.values():
            self.assertEqual([r["iteration"] for r in series], list(range(30)))

    def test_hosts(self):
        for field in ("gpu_uuid", "boot_digest", "rank", "region", "model"):
            root, peer = self.meta["nodes"]
            peer = dict(peer, **{field: root[field] if field not in ("model", "region") else "other"})
            self.manifest.write_text(json.dumps(dict(self.meta, nodes=[root, peer])))
            with self.assertRaises(ValueError):
                load(self.root)
        for field, value in (("commit", "bad"), ("scales", [1, 8, 24]), ("width", 3), ("route", "queue"),
                             ("seed", 50), ("warmups", 0), ("rounds", 30.0), ("pipeline", True)):
            self.manifest.write_text(json.dumps(dict(self.meta, **{field: value})))
            with self.assertRaises(ValueError):
                load(self.root)

    def test_cases(self):
        key = "24/2/pinned/packed/8"
        target = self.cases.pop(key)
        self.details.write_text(json.dumps(self.cases))
        with self.assertRaises(ValueError):
            load(self.root)
        for field, value in (("answer", list(reversed(target["answer"]))), ("setup_ms", [1]),
                             ("first_ms", float("nan")), ("shards", target["shards"][::-1]),
                             ("checksum", "0" * 64)):
            self.cases[key] = dict(target, **{field: value})
            self.details.write_text(json.dumps(self.cases))
            with self.assertRaises(ValueError):
                load(self.root)

    def test_observations(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            self.log.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                load(self.root)
        for field, value in (("iteration", 30), ("key", "unknown"), ("verified", 1),
                             ("checksum", "a" * 64), ("ms", float("inf")),
                             ("merge_ms", -1), ("rank_ms", [0]), ("rank_ms", [1, 2])):
            row = dict(self.rows[0], **{field: value})
            self.log.write_text("\n".join(map(json.dumps, [row, *self.rows[1:]])))
            with self.assertRaises(ValueError):
                load(self.root)

    def test_replay(self):
        # Swapping rank identities consistently in every case evades the
        # structural check. Regenerating each contiguous slice catches it.
        data = snapshot(1, 1)
        for key, (n, width) in matrix(2):
            if n != 1:
                continue
            shards = [checksum(data.with_width(width).shard(i)) for i in range(width)]
            self.cases[key].update(answer=[list(r) for r in data.answer],
                                   checksum=data.checksum, shards=shards)
        replay(1, 2, self.cases)
        for key, (n, width) in matrix(2):
            if (n, width) == (1, 2):
                self.cases[key]["shards"].reverse()
        for row in self.rows:
            row["checksum"] = self.cases[row["key"]]["checksum"]
        self.details.write_text(json.dumps(self.cases))
        self.log.write_text("\n".join(map(json.dumps, self.rows)))
        load(self.root)
        with self.assertRaises(ValueError):
            replay(1, 2, self.cases)


if __name__ == "__main__":
    unittest.main()
