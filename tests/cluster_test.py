"""Exercise the transport on loopback with the native CPU rank engine."""

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cluster import nccl
from cluster.data import partials, reduce_groups, shard, verify
from cluster.exchange import GROUPS, INPUTS, counts, validate
from cluster.wire import CHUNK, Peer, Stage, address


@contextmanager
def loopback():
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(server.getsockname()) as client:
            conn, _ = server.accept()
            with conn:
                yield Peer(client, 10, 1), Peer(conn, 10, 1)


class Protocol(unittest.TestCase):
    def test_sequence(self):
        with loopback() as (src, dst):
            src.send(Stage.INPUT, 0, 1, bytes(32), 1, 1)
            dst.receive(Stage.INPUT, 0, 1, 1, 1)
            src.sent = 0
            src.send(Stage.INPUT, 0, 1, bytes(32), 1, 1)
            with self.assertRaises(ValueError):
                dst.receive(Stage.INPUT, 0, 1, 1, 1)

    def test_identity(self):
        for field, value in [("query", 11), ("attempt", 2), ("key", b"wrong")]:
            with self.subTest(field=field), loopback() as (src, dst):
                setattr(src, field, value)
                src.send(Stage.INPUT, 0, 1, bytes(32), 1, 1)
                with self.assertRaises(ValueError):
                    dst.receive(Stage.INPUT, 0, 1, 1, 1)

    def test_bounds_and_disconnect(self):
        with loopback() as (src, dst):
            # An oversized length must fail before a receiver waits for its body.
            src.sock.sendall(src.header(Stage.INPUT, 0, 1, 0, 1, 1, CHUNK + 1))
            with self.assertRaises(ValueError):
                dst.receive(Stage.INPUT, 0, 1, 1, 1)
        with loopback() as (src, dst):
            src.sock.shutdown(socket.SHUT_WR)
            with self.assertRaises(ConnectionError):
                dst.receive(Stage.INPUT, 0, 1, 1, 1)

    def test_negotiation(self):
        self.assertEqual(address("fd00::10:7300"), ("fd00::10", 7300))
        for count in [-1, 0, 4, True]:
            with self.assertRaises(ValueError):
                validate([[[count, 0], [3, 0]], [[3, 0], [2, 0]]], INPUTS, "trades-small", "shuffle")


def copy_peer_files(engine, *args):
    # Exercise orchestration only. Real collectives require two GPUs on Modal.
    flags = dict(zip(args[::2], args[1::2]))
    rank, path = flags["--rank"], flags["--directory"]
    for src in range(2):
        shutil.copyfile(path / f"send-{src}-{rank}.bin", path / f"recv-{rank}-{src}.bin")
    sent = (path / f"send-{rank}-{1 - rank}.bin").stat().st_size
    received = (path / f"recv-{rank}-{1 - rank}.bin").stat().st_size
    return json.dumps(dict(rank=rank, sent_bytes=sent, received_bytes=received, nccl_version=1,
                           rounds=(max(sent, received) + CHUNK - 1) // CHUNK))


class Staging(unittest.TestCase):
    def test_private_rendezvous(self):
        hosts = {r: {"host": socket.gethostname(), "device": r} for r in range(2)}
        with ExitStack() as stack:
            name = nccl.rendezvous(stack, hosts, 10, 1)
            with self.assertRaises(ValueError):
                nccl.directory(SimpleNamespace(query=10, attempt=2), name, INPUTS)
            hosts[1]["device"] = 0
            with self.assertRaises(ValueError):
                nccl.rendezvous(stack, hosts, 10, 1)

    def test_control_plane(self):
        with ExitStack() as stack:
            hosts = {r: {"host": socket.gethostname(), "device": r} for r in range(2)}
            args = [SimpleNamespace(rank=r, engine=ENGINE, backend="cpu") for r in range(2)]
            links = [stack.enter_context(loopback()) for _ in args]
            roots = [Path(stack.enter_context(tempfile.TemporaryDirectory())) for _ in args]
            plan = dict(fixture="trades-small", exchange="shuffle", backend="cpu",
                        shared=nccl.rendezvous(stack, hosts, 10, 1))
            sources = [root / "source" for root in roots]
            inputs = [shard(arg, plan, source)[1] for arg, source in zip(args, sources)]
            stack.enter_context(patch.object(nccl, "helper", return_value="unused"))
            stack.enter_context(patch.object(nccl, "native", side_effect=copy_peer_files))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
            for tables in (INPUTS, (GROUPS,)):
                files = inputs if tables == INPUTS else [partials(a, d) for a, d in zip(args, roots)]
                matrix = [counts(f, tables) for f in files]
                tasks = [pool.submit(nccl.transfer, links[r][0], args[r], plan, matrix,
                                     tables, files[r], roots[r]) for r in range(2)]
                metrics = nccl.coordinate([link[1] for link in links], matrix, tables, "shuffle")
                for task in tasks:
                    task.result()
                self.assertEqual(metrics["relay_body_bytes"], 0)
                self.assertGreater(metrics["peer_payload_bytes"], 0)
            result = verify([reduce_groups(d, i, "trades-small") for i, d in enumerate(roots)],
                            "trades-small")
            self.assertEqual([row["turnover"] for row in result], [940, 540])


class Integration(unittest.TestCase):
    def launch(self, fixture, exchange, retry=False):
        cmd = [sys.executable, "-m", "cluster", "local", "--engine", ENGINE,
               "--backend", "cpu", "--fixture", fixture, "--exchange", exchange]
        if retry:
            cmd.append("--inject-failure")
        proc = subprocess.run(cmd, cwd=ROOT, timeout=90, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # One JSON object rules out publication from a failed attempt.
        result = json.loads(proc.stdout)
        self.assertIs(result["verified"], True)
        self.assertEqual(result["transport"], "host")
        self.assertEqual(result["attempt"], 2 if retry else 1)
        self.assertEqual(len(result["failures"]), int(retry))
        return result

    def test_reference_and_recovery(self):
        broadcast = self.launch("trades-small", "broadcast")
        shuffle = self.launch("trades-small", "shuffle", True)
        self.assertEqual(broadcast["rows"], shuffle["rows"])
        self.assertEqual([row["turnover"] for row in shuffle["rows"]], [940, 540])
        self.assertEqual(broadcast["input_transfer"]["payload_bytes"], 6 * 32 + 10 * 8)
        self.assertEqual(shuffle["input_transfer"]["payload_bytes"], 6 * 32 + 5 * 8)
        self.assertEqual(shuffle["input_counts"][1][0][1], 0)
        failure, = shuffle["failures"]
        self.assertEqual(failure["query_id"], shuffle["query_id"])
        self.assertEqual(failure["snapshot"], shuffle["snapshot"])
        self.assertNotEqual(failure["ranks"]["1"]["pid"], shuffle["ranks"]["1"]["pid"])

    def test_multiple_rounds(self):
        for fixture in ("uniform", "concentrated", "single-key"):
            for strategy in ("broadcast", "shuffle"):
                with self.subTest(fixture=fixture, strategy=strategy):
                    result = self.launch(fixture, strategy)
                    self.assertEqual([row["portfolio_id"] for row in result["rows"]], list(range(10)))
                    self.assertGreater(result["input_transfer"]["frames"], 8)
                    copies = 2 if strategy == "broadcast" else 1
                    expected_bytes = 65536 * 32 + copies * 1048576 * 8
                    self.assertEqual(result["input_transfer"]["payload_bytes"], expected_bytes)
                    self.assertEqual(result["partial_transfer"]["payload_bytes"] % 20, 0)


if __name__ == "__main__":
    os.environ["WARPDB_SESSION_TOKEN"] = secrets.token_hex(32)
    ENGINE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
