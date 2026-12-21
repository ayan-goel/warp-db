"""Exercise ordered frames independently of Modal and the GPU runtime."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import socket
import unittest

from bench.engines.host_link import Channel, LIMIT
from bench.engines.host_runner import issue, serve


class Partial:
    words = 4096

    def __init__(self, rank):
        self.rank = rank
        self.calls = 0

    def execute(self, out):
        self.calls += 1
        out.fill(self.rank * 100 + self.calls)

    def merge(self, rows):
        return rows[:, 0].tolist()


class Link(unittest.TestCase):
    def pair(self, rank=1, remote_key=b"k" * 32):
        resources = ExitStack()
        self.addCleanup(resources.close)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            local = resources.enter_context(socket.create_connection(listener.getsockname()))
            remote = resources.enter_context(listener.accept()[0])
        return Channel(local, b"k" * 32, rank, True), Channel(remote, remote_key, rank, False)

    def test_batch(self):
        for cmd in ("test", "4/resident/stream/8"):
            with self.subTest(cmd=cmd):
                self.batch(cmd)

    def batch(self, cmd):
        plans = [Partial(i) for i in range(4)]
        with ThreadPoolExecutor(4) as pool:
            peers, workers = [], []
            for i in range(1, 4):
                leader, worker = self.pair(i)
                peers.append(leader)
                workers.append(pool.submit(serve, worker, {cmd: (plans[i], 4, 8)}))
            try:
                results, timing = issue(peers, cmd.encode(), plans[0], 4, 8, pool)
                self.assertEqual(len(timing["rank_ms"]), 4)
                for i, row in enumerate(results, 1):
                    self.assertEqual(row, [i, 100+i, 200+i, 300+i])
                self.assertEqual([p.calls for p in plans], [8]*4)
            finally:
                for peer in peers:
                    peer.send(b"")
            for worker in workers:
                worker.result()

    def test_inconclusive_batch(self):
        for fmt in ("cert", "stream-cert"):
            with self.subTest(fmt=fmt):
                self.inconclusive(fmt)

    def inconclusive(self, fmt):
        leader, remote = self.pair()
        summary, full = Partial(0), Partial(0)
        summary.full = full
        summary.merge = lambda rows: None
        first, second = Partial(1), Partial(1)
        request = f"2/pinned/{fmt}/8"
        full_request = "2/pinned/stream/8" if fmt == "stream-cert" else "2/pinned/packed/8"
        plans = {request: (first, 2, 8), full_request: (second, 2, 8)}
        with ThreadPoolExecutor(2) as pool:
            worker = pool.submit(serve, remote, plans)
            try:
                rows, timing = issue([leader], request.encode(), summary, 2, 8, pool)
                self.assertTrue(timing["fallback"])
                self.assertEqual(rows, [[i, i+100] for i in range(1, 9)])
                self.assertEqual([p.calls for p in (first, second, summary, full)], [8]*4)
            finally:
                leader.send(b"")
            worker.result()

    def test_bad_frame(self):
        leader, worker = self.pair(remote_key=b"x" * 32)
        leader.send(b"hello")
        with self.assertRaises(ValueError):
            worker.receive()
        leader, worker = self.pair()
        with self.assertRaises(ValueError):
            leader.send(bytes(LIMIT + 1))
        leader.send(b"hello")
        with self.assertRaises(ValueError):
            worker.receive(4)

    def test_sequence_and_eof(self):
        leader, worker = self.pair()
        leader.send(b"first")
        self.assertEqual(worker.receive(), b"first")
        leader.sent = 0
        leader.send(b"first")
        with self.assertRaises(ValueError):
            worker.receive()
        leader, worker = self.pair()
        leader.sock.sendall(b"short")
        leader.sock.shutdown(socket.SHUT_WR)
        with self.assertRaises(ConnectionError):
            worker.receive()


if __name__ == "__main__":
    unittest.main()
