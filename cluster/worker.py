"""One supervised rank on a single selected device."""

import hashlib
import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import nccl
from .data import partials, reduce_groups, shard
from .exchange import GROUPS, INPUTS, counts, transfer, validate
from .wire import ANY, COORD, TIMEOUT, Peer, Stage

RETRY = 75


def connect(endpoint):
    # Hosts may start in either order. Retry only connection establishment,
    # never a payload whose receiver may already have consumed it.
    deadline = time.monotonic() + TIMEOUT
    while True:
        try:
            return socket.create_connection(endpoint, timeout=TIMEOUT)
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def execute(peer, args, root):
    rank = args.rank
    peer.receive(Stage.HELLO, COORD, ANY)
    # Container hostnames can be identical across machines. Bind the rank
    # to the launcher's observed Linux boot identity without logging the raw ID.
    boot = Path("/proc/sys/kernel/random/boot_id")
    digest = hashlib.sha256(boot.read_bytes().strip()).hexdigest() if boot.exists() else None
    peer.send(Stage.REGISTER, rank, COORD,
              {"host": socket.gethostname(), "device": args.device, "backend": args.backend,
               "pid": os.getpid(), "boot_digest": digest})
    plan = peer.receive(Stage.PLAN, COORD, rank)
    if plan["transport"] not in ("host", "nccl"):
        raise ValueError("unknown exchange transport")
    if plan["transport"] == "nccl" and args.backend != "direct":
        raise ValueError("NCCL requires the direct backend")
    source, joined = root / "source", root / "joined"
    source.mkdir()
    joined.mkdir()
    start = time.monotonic()
    snapshot, files = shard(args, plan, source)
    timings = {"shard_and_pack_seconds": time.monotonic() - start}
    peer.send(Stage.INPUT_COUNTS, rank, COORD, [snapshot, counts(files, INPUTS)])
    if plan["drop"]:
        peer.receive(Stage.DROP, COORD, rank)
        # Exit before sending any payload. The supervisor must start a fresh
        # process, and peers cannot reuse the interrupted attempt's buffers.
        raise SystemExit(RETRY)
    matrix = peer.receive(Stage.INPUT_COUNTS, COORD, rank)
    validate(matrix, INPUTS, plan["fixture"], plan["exchange"])
    if plan["transport"] == "nccl":
        nccl.transfer(peer, args, plan, matrix, INPUTS, files, joined)
    else:
        transfer(peer, rank, matrix, INPUTS, files, joined)

    start = time.monotonic()
    files = partials(args, joined)
    timings["join_and_pack_seconds"] = time.monotonic() - start
    peer.send(Stage.PARTIAL_COUNTS, rank, COORD, counts(files, (GROUPS,)))
    matrix = peer.receive(Stage.PARTIAL_COUNTS, COORD, rank)
    validate(matrix, (GROUPS,), plan["fixture"], plan["exchange"])
    if plan["transport"] == "nccl":
        nccl.transfer(peer, args, plan, matrix, (GROUPS,), files, joined)
    else:
        transfer(peer, rank, matrix, (GROUPS,), files, joined)
    start = time.monotonic()
    rows = reduce_groups(joined, rank, plan["fixture"])
    timings["merge_seconds"] = time.monotonic() - start
    peer.send(Stage.RESULT, rank, COORD, [rows, timings])
    peer.receive(Stage.ACK, COORD, rank)


def attempt(args, number):
    if args.backend == "direct":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    try:
        with connect(args.coordinator) as sock, tempfile.TemporaryDirectory() as root:
            execute(Peer(sock, None, number), args, Path(root))
    except (ConnectionError, TimeoutError, subprocess.SubprocessError) as error:
        print(f"rank={args.rank} attempt={number} cancelled — {error}", file=sys.stderr)
        raise SystemExit(RETRY) from error


def worker(args):
    # A fresh process gives retries a new device context and TCP connection.
    for number in (1, 2):
        child = multiprocessing.get_context("spawn").Process(target=attempt, args=(args, number))
        child.start()
        child.join()
        if child.exitcode == 0:
            return
        # A signal can kill the rank before it reports cancellation. Rebuild
        # that process too, while surfacing deterministic validation errors.
        if child.exitcode != RETRY and child.exitcode >= 0:
            break
    raise RuntimeError(f"rank {args.rank} failed, exit={child.exitcode}")
