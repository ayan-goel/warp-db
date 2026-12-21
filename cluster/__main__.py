"""Run the two-rank reference query locally or across a private network."""

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
from pathlib import Path

from .coordinator import coordinate, listen
from .data import BACKENDS, FIXTURES, STRATEGIES
from .nccl import helper
from .wire import RANKS, TIMEOUT, address, session_key
from .worker import worker


def local(args):
    os.environ["WARPDB_SESSION_TOKEN"] = secrets.token_hex(32)
    workers = []
    with listen(("127.0.0.1", 0)) as server:
        endpoint = f"127.0.0.1:{server.getsockname()[1]}"
        try:
            for rank in RANKS:
                cmd = [sys.executable, "-m", "cluster", "worker", "--coordinator", endpoint,
                       "--engine", args.engine, "--backend", args.backend,
                       "--rank", str(rank), "--device", str(rank)]
                workers.append(subprocess.Popen(cmd, start_new_session=True))
            result = coordinate(server, args)
            for process in workers:
                if process.wait(timeout=TIMEOUT):
                    raise RuntimeError("rank supervisor failed")
            return result
        finally:
            # Cancellation must also stop any native query still borrowing a GPU.
            for process in workers:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=TIMEOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(required=True, dest="role")
    for role in ("local", "coordinator", "worker"):
        cmd = roles.add_parser(role)
        cmd.add_argument("--backend", choices=BACKENDS, default="cpu")
        if role != "coordinator":
            cmd.add_argument("--engine", type=Path, required=True)
        if role != "worker":
            cmd.add_argument("--fixture", choices=FIXTURES, default="trades-small")
            cmd.add_argument("--exchange", choices=STRATEGIES, default="shuffle")
            cmd.add_argument("--transport", choices=("host", "nccl"), default="host")
            cmd.add_argument("--inject-failure", action="store_true")
        if role == "coordinator":
            cmd.add_argument("--listen", type=address, required=True)
        if role == "worker":
            cmd.add_argument("--coordinator", type=address, required=True)
            cmd.add_argument("--rank", type=int, choices=RANKS, required=True)
            cmd.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.role != "worker" and args.transport == "nccl" and args.backend != "direct":
        parser.error("NCCL requires --backend direct")
    if args.role != "coordinator":
        args.engine = args.engine.resolve()
        if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
            parser.error("expected an executable rank engine")
    if args.role == "local" and args.transport == "nccl":
        helper(args.engine)
    if args.role == "worker":
        session_key()
        if args.device < 0:
            parser.error("device index must be nonnegative")
        worker(args)
        return
    if args.role == "coordinator":
        with listen(args.listen) as server:
            result = coordinate(server, args)
    else:
        result = local(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
