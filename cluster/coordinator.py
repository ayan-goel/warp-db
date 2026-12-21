"""Single-query coordinator and publication boundary."""

import json
import secrets
import socket
import sys
import time
from contextlib import ExitStack

from . import nccl
from .data import verify
from .exchange import GROUPS, INPUTS, relay, validate
from .wire import ANY, COORD, RANKS, TIMEOUT, Peer, Stage, session_key


def listen(endpoint):
    session_key()
    family = socket.AF_INET6 if ":" in endpoint[0] else socket.AF_INET
    server = socket.create_server(endpoint, family=family)
    server.settimeout(TIMEOUT)
    return server


def register(stack, server, query, attempt, args):
    peers = {}
    hosts = {}
    for _ in RANKS:
        sock, _ = server.accept()
        peer = Peer(stack.enter_context(sock), query, attempt)
        peer.send(Stage.HELLO, COORD, ANY, None)
        info = peer.receive(Stage.REGISTER, ANY, COORD)
        if peer.rank not in RANKS or peer.rank in peers or info["backend"] != args.backend:
            raise ValueError("unexpected rank registration")
        peers[peer.rank] = peer
        hosts[peer.rank] = info
    shared = nccl.rendezvous(stack, hosts, query, attempt) if args.transport == "nccl" else None
    for rank in RANKS:
        peers[rank].send(Stage.PLAN, COORD, rank,
                         {"exchange": args.exchange, "fixture": args.fixture, "backend": args.backend,
                          "transport": args.transport, "shared": shared,
                          "drop": args.inject_failure and attempt == 1 and rank == 1})
    return peers, hosts


def coordinate(server, args):
    query = secrets.randbits(64)
    snapshot = None
    failures = []
    for attempt in (1, 2):
        start = time.monotonic()
        hosts = {}
        try:
            # Closing every connection cancels the failed attempt. No partial
            # result or receive buffer is reused on the next pass.
            with ExitStack() as stack:
                peers, hosts = register(stack, server, query, attempt, args)
                reports = [peers[r].receive(Stage.INPUT_COUNTS, r, COORD) for r in RANKS]
                checksums = [report[0] for report in reports]
                if snapshot is not None and snapshot != checksums:
                    raise ValueError("input snapshot changed during retry")
                snapshot = checksums
                matrix = [report[1] for report in reports]
                validate(matrix, INPUTS, args.fixture, args.exchange)
                if args.inject_failure and attempt == 1:
                    peers[1].send(Stage.DROP, COORD, 1, None)
                    if peers[1].sock.recv(1):
                        raise ValueError("failed rank sent a payload")
                    raise ConnectionError("injected rank 1 exit after input counts")
                for r in RANKS:
                    peers[r].send(Stage.INPUT_COUNTS, COORD, r, matrix)
                transport = nccl.coordinate if args.transport == "nccl" else relay
                inputs = transport(peers, matrix, INPUTS, args.exchange)
                partials = [peers[r].receive(Stage.PARTIAL_COUNTS, r, COORD) for r in RANKS]
                validate(partials, (GROUPS,), args.fixture, args.exchange)
                for r in RANKS:
                    peers[r].send(Stage.PARTIAL_COUNTS, COORD, r, partials)
                groups = transport(peers, partials, (GROUPS,), args.exchange)
                results = [peers[r].receive(Stage.RESULT, r, COORD) for r in RANKS]
                rows = verify([result[0] for result in results], args.fixture)
                # Only this boundary can publish after every rank has finished
                # and the independent reference agrees with the global order.
                for r in RANKS:
                    peers[r].send(Stage.ACK, COORD, r, None)
                return {"query_id": query, "attempt": attempt, "fixture": args.fixture,
                        "exchange": args.exchange, "backend": args.backend, "ranks": hosts,
                        "transport": args.transport,
                        "snapshot": snapshot, "input_counts": matrix, "partial_counts": partials,
                        "input_transfer": inputs, "partial_transfer": groups,
                        "rank_timings": [result[1] for result in results],
                        "failures": failures, "rows": rows, "verified": True,
                        "attempt_seconds": time.monotonic() - start}
        except (ConnectionError, TimeoutError) as error:
            failure = {"query_id": query, "attempt": attempt, "error": str(error),
                       "ranks": hosts, "snapshot": snapshot}
            failures.append(failure)
            print(json.dumps(failure), file=sys.stderr, flush=True)
            if attempt == 2:
                raise
