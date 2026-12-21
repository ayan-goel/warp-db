"""One-host NCCL exchange with an authenticated TCP control plane."""

import hashlib
import json
import os
import re
import socket
import stat
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .data import native
from .exchange import GROUPS, INPUTS, KEYS, NAMES, owner
from .wire import CHUNK, COORD, RANKS, WIDTHS, Stage


def helper(engine):
    # The plan chooses a transport, never an executable path.
    path = engine.with_name("nccl_exchange")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("NCCL requires an executable nccl_exchange beside rank_engine")
    return path


def rendezvous(stack, hosts, query, attempt):
    if any(h["host"] != socket.gethostname() for h in hosts.values()):
        raise ValueError("NCCL requires both ranks on the coordinator host")
    if len({h["device"] for h in hosts.values()}) != len(RANKS):
        raise ValueError("NCCL requires distinct device indices")
    # A fresh communicator per attempt and stage prevents reuse of stale
    # rendezvous IDs and receive files after a cancelled query.
    root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"warpdb-{query}-{attempt}-")))
    for stage in ("inputs", "groups"):
        (root / stage).mkdir(mode=0o700)
    return root.name


def directory(peer, name, tables):
    # Never accept an arbitrary local path over the control channel. Both
    # ranks must share the coordinator's private temporary directory.
    if not re.fullmatch(f"warpdb-{peer.query}-{peer.attempt}-[a-z0-9_]+", name):
        raise ValueError("invalid NCCL rendezvous for attempt")
    root = Path(tempfile.gettempdir()) / name
    stage = root / ("inputs" if tables == INPUTS else "groups")
    for path in (root, stage):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("insecure NCCL rendezvous directory")
    return stage


def copy_rows(source, target, table, rows, digest, rank=None):
    # Restrict each read to whole records. NCCL itself may split a record
    # between rounds, so validate ownership only after reassembly.
    width = WIDTHS[table]
    while rows:
        count = min(rows, CHUNK // width)
        data = source.read(count * width)
        if len(data) != count * width:
            raise ValueError("short NCCL partition")
        if rank is not None and any(owner(key) != rank for (key,) in KEYS[table].iter_unpack(data)):
            raise ValueError("misrouted NCCL partition")
        digest.update(data)
        target.write(data)
        rows -= count


def pack(root, rank, tables, files, sizes):
    signatures = []
    for dst in RANKS:
        digest = hashlib.sha256()
        with (root / f"send-{rank}-{dst}.bin").open("xb") as target:
            for i, table in enumerate(tables):
                if (table, dst) not in files and not sizes[i][dst]:
                    continue
                with files[table, dst].open("rb") as source:
                    copy_rows(source, target, table, sizes[i][dst], digest)
                    if source.read(1):
                        raise ValueError("NCCL input exceeds negotiated length")
        signatures.append(digest.hexdigest())
    return signatures


def unpack(root, rank, matrix, tables, joined, exchange, expected):
    with ExitStack() as stack:
        outputs = [stack.enter_context((joined / f"{NAMES[t]}.bin").open("wb")) for t in tables]
        for src in RANKS:
            digest = hashlib.sha256()
            with (root / f"recv-{rank}-{src}.bin").open("rb") as source:
                for i, table in enumerate(tables):
                    check_rank = rank if table == GROUPS or exchange == "shuffle" else None
                    copy_rows(source, outputs[i], table, matrix[src][i][rank], digest, check_rank)
                if source.read(1) or digest.hexdigest() != expected[src]:
                    raise ValueError("NCCL receive disagrees with source")


def transfer(peer, args, plan, matrix, tables, files, joined):
    rank = args.rank
    root = directory(peer, plan["shared"], tables)
    stage = Stage.INPUT if tables == INPUTS else Stage.PARTIALS
    signatures = pack(root, rank, tables, files, matrix[rank])
    peer.send(stage, rank, COORD, signatures)
    expected = peer.receive(Stage.ACK, COORD, rank)
    start = time.monotonic()
    result = json.loads(native(helper(args.engine), "--rank", rank, "--world-size", len(RANKS),
                               "--directory", root, "--chunk-bytes", CHUNK))
    result["helper_seconds"] = time.monotonic() - start
    unpack(root, rank, matrix, tables, joined, plan["exchange"], expected)
    peer.send(stage, rank, COORD, result)


def coordinate(peers, matrix, tables, exchange):
    start = time.monotonic()
    stage = Stage.INPUT if tables == INPUTS else Stage.PARTIALS
    # The native helpers can inspect peer file lengths only after both
    # senders close all files. Route checksums through the authenticated link.
    signatures = [peers[r].receive(stage, r, COORD) for r in RANKS]
    for dst in RANKS:
        peers[dst].send(Stage.ACK, COORD, dst, [hashes[dst] for hashes in signatures])
    metrics = [peers[r].receive(stage, r, COORD) for r in RANKS]
    sizes = [[sum(report[i][dst] * WIDTHS[t] for i, t in enumerate(tables))
              for dst in RANKS] for report in matrix]
    remote = [sizes[0][1], sizes[1][0]]
    rounds = (max(remote) + CHUNK - 1) // CHUNK
    for rank, result in enumerate(metrics):
        if (result["rank"], result["rounds"], result["sent_bytes"], result["received_bytes"]) != (
                rank, rounds, remote[rank], remote[1 - rank]):
            raise ValueError("NCCL transfer metrics disagree with negotiated counts")
    return {"payload_bytes": sum(map(sum, sizes)), "peer_payload_bytes": sum(remote),
            "relay_body_bytes": 0, "rank_metrics": metrics,
            "nccl_seconds": time.monotonic() - start}
