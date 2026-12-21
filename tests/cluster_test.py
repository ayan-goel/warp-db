"""Exercise the transport on loopback with the native CPU rank engine."""

import json
import os
import secrets
import socket
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cluster.exchange import INPUTS, validate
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
