"""A report needs the full control matrix and the exact ordered block assignment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bench.engines.block_evidence import digest, ownership, requires_fallback, variants
from bench.engines.host_evidence import load


class BlockEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        nodes = [dict(boot_digest=f"{i:064x}", gpu_uuid=f"GPU-{i}", rank=i,
                      model="A10", region="us-west") for i in range(2)]
        meta = dict(commit="f"*40, width=2, nodes=nodes, blocks=True, seed=50,
                    rounds=30, warmups=5, route="i6pn", pipeline=True, certified=True, scales=[192])
        (self.path / "manifest.json").write_text(json.dumps(meta))
        parts = [f"{i+100:064x}" for i in range(8)]
        cases, samples = {}, []
        for width in (1, 2):
            shards = [digest([parts[i] for i in ownership(width, rank)]) for rank in range(width)]
            for mode in ("pinned", "resident"):
                for codec, batch in variants(width, True, True):
                    key = f"192/{width}/{mode}/{codec}/{batch}"
                    cases[key] = dict(checksum=digest(parts), blocks=parts, shards=shards,
                                      first_ms=2, setup_ms=[1]*width, answer=[[i, 7, 1] for i in range(10)])
                    for i in range(30):
                        row = dict(key=key, iteration=i, checksum=digest(parts), verified=True,
                                   rank_ms=[1]*width, ms=2, merge_ms=.1)
                        if "cert" in codec:
                            row["fallback"] = False
                        samples.append(row)
        self.details = self.path / "cases.json"
        self.log = self.path / "samples.jsonl"
        self.details.write_text(json.dumps(cases))
        self.log.write_text("\n".join(map(json.dumps, samples)))

    def test_strict_bound(self):
        ranks = np.ones((2, 2, 4096), dtype=np.uint64)
        self.assertTrue(requires_fallback(ranks))
        ranks[:, 0, :10] = 2
        self.assertFalse(requires_fallback(ranks))
        ranks[0, 0, -1] = 3
        self.assertTrue(requires_fallback(ranks))

    def test_sweep(self):
        for mode, depths in (("pinned", [8, 32]), ("resident", [8, 32, 128])):
            for width in (1, 8):
                plans = list(variants(width, True, True, mode))
                self.assertEqual([n for _, n in plans], [n for n in depths for _ in range(2)])
                if width > 1:
                    self.assertEqual([fmt for fmt, _ in plans], ["stream", "stream-cert"] * len(depths))

    def test_holdout(self):
        _, _, series = load(self.path)
        self.assertEqual(len(series), 24)
        self.assertIn("192/1/pinned/cpu/8", series)
        self.assertIn("192/2/resident/stream-cert/8", series)

    def test_reassignment(self):
        original = self.details.read_text()
        for field in ("shards", "blocks"):
            cases = json.loads(original)
            cases["192/2/resident/packed/1"][field].reverse()
            self.details.write_text(json.dumps(cases))
            with self.assertRaises(ValueError):
                load(self.path)

    def test_missing_fallback(self):
        rows = list(map(json.loads, self.log.read_text().splitlines()))
        del rows[-1]["fallback"]
        self.log.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaises(ValueError):
            load(self.path)
