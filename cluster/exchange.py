"""Count negotiation and bounded relay for one exchange at a time."""

import struct
import time
from contextlib import ExitStack

from .wire import CHUNK, COORD, RANKS, WIDTHS, Stage

TRADES, LABELS, GROUPS = 1, 2, 3
INPUTS = (TRADES, LABELS)
NAMES = {TRADES: "trades", LABELS: "labels", GROUPS: "groups"}
GROUP = struct.Struct("<iqQ")
KEYS = {TRADES: struct.Struct("<8xi20x"), LABELS: struct.Struct("<i4x"), GROUPS: struct.Struct("<i16x")}


def owner(key):
    return (((key ^ 42) * 2654435761) & 0xffffffff) % len(RANKS)


def row_count(path, table):
    rows, remainder = divmod(path.stat().st_size, WIDTHS[table])
    if remainder:
        raise ValueError("truncated binary row")
    return rows


def counts(files, tables):
    return [[row_count(files[table, dst], table) if (table, dst) in files else 0
             for dst in RANKS] for table in tables]


def validate(matrix, tables, fixture, exchange):
    expected = (6, 5) if fixture == "trades-small" else (65536, 1048576)
    if len(matrix) != len(RANKS):
        raise ValueError("incomplete rank counts")
    for src, report in enumerate(matrix):
        if len(report) != len(tables):
            raise ValueError("missing exchange table")
        for table, sizes in zip(tables, report):
            if len(sizes) != len(RANKS) or any(type(n) is not int or n < 0 for n in sizes):
                raise ValueError("invalid exchange count")
            # Only labels may be replicated. Every other input row must be
            # counted exactly once, including the tail of an uneven shard.
            if table == GROUPS:
                if sum(sizes) > 1024:
                    raise ValueError("too many partial groups")
                continue
            rows = len(range(src, expected[table - 1], len(RANKS)))
            if exchange == "broadcast":
                if sizes != [rows if table == LABELS or src == dst else 0 for dst in RANKS]:
                    raise ValueError("invalid broadcast layout")
            elif sum(sizes) != rows:
                raise ValueError("shuffle lost or duplicated rows")


def batches(matrix, tables):
    for i, table in enumerate(tables):
        capacity = CHUNK // WIDTHS[table]
        largest = max(max(report[i]) for report in matrix)
        # All ranks derive the same rounds and zero-length skips from counts.
        for offset in range(0, largest, capacity):
            for src in RANKS:
                for dst, count in enumerate(matrix[src][i]):
                    if offset < count:
                        yield table, src, dst, min(capacity, count - offset)


def transfer(peer, rank, matrix, tables, files, directory):
    stage = Stage.INPUT if tables == INPUTS else Stage.PARTIALS
    with ExitStack() as stack:
        send = {key: stack.enter_context(path.open("rb")) for key, path in files.items()}
        receive = {t: stack.enter_context((directory / f"{NAMES[t]}.bin").open("wb"))
                   for t in tables}
        for table, src, dst, rows in batches(matrix, tables):
            if rank == src:
                data = send[table, dst].read(rows * WIDTHS[table])
                peer.send(stage, src, dst, data, table, rows)
            if rank == dst:
                data = peer.receive(stage, src, dst, table, rows)
                receive[table].write(data)
                peer.send(Stage.ACK, dst, COORD, None)
            if rank == src:
                peer.receive(Stage.ACK, COORD, src)


def relay(peers, matrix, tables, exchange):
    stage = Stage.INPUT if tables == INPUTS else Stage.PARTIALS
    start = time.monotonic()
    frames = payload_bytes = 0
    for table, src, dst, rows in batches(matrix, tables):
        data = peers[src].receive(stage, src, dst, table, rows)
        if table == GROUPS or exchange == "shuffle":
            if any(owner(value) != dst for (value,) in KEYS[table].iter_unpack(data)):
                raise ValueError("misrouted partition")
        # One frame of credit circulates through the relay. No sender can
        # overwrite a batch before the destination consumes it, even locally.
        peers[dst].send(stage, src, dst, data, table, rows)
        peers[dst].receive(Stage.ACK, dst, COORD)
        peers[src].send(Stage.ACK, COORD, src, None)
        frames += 1
        payload_bytes += len(data)
    # Every frame travels through the coordinator twice. Exclude headers
    # and control frames so the reported volume is independent of batching.
    return {"frames": frames, "payload_bytes": payload_bytes, "relay_body_bytes": 2 * payload_bytes,
            "relay_seconds": time.monotonic() - start}
