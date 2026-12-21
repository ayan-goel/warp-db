"""Fixture shards, native execution and integer partial reduction."""

import hashlib
import json
import os
import subprocess

from .exchange import GROUP, GROUPS, INPUTS, LABELS, NAMES, owner
from .wire import RANKS, TIMEOUT

FIXTURES = ("trades-small", "uniform", "concentrated", "single-key")
BACKENDS = ("cpu", "direct")
STRATEGIES = ("broadcast", "shuffle")


def native(engine, *args):
    # The rank binary receives local paths and a fixed operation, never a
    # shell command or the launcher's authentication key.
    env = dict(os.environ)
    env.pop("WARPDB_SESSION_TOKEN", None)
    return subprocess.run([engine, *map(str, args)], check=True, timeout=TIMEOUT,
                          env=env, stdout=subprocess.PIPE).stdout


def shard(args, plan, directory):
    fixture, exchange = plan["fixture"], plan["exchange"]
    if fixture not in FIXTURES or exchange not in STRATEGIES or plan["backend"] != args.backend:
        raise ValueError("unsupported distributed plan")
    native(args.engine, "shard", fixture, args.rank, len(RANKS), directory)
    snapshot = []
    for table in INPUTS:
        with (directory / f"{NAMES[table]}.bin").open("rb") as source:
            snapshot.append(hashlib.file_digest(source, "sha256").hexdigest())
    if exchange == "shuffle":
        native(args.engine, "partition", args.backend, len(RANKS), directory)
        files = {(t, dst): directory / f"{NAMES[t]}.{dst}.bin" for t in INPUTS for dst in RANKS}
    else:
        files = {(t, dst): directory / f"{NAMES[t]}.bin" for t in INPUTS for dst in RANKS
                 if t == LABELS or dst == args.rank}
    return snapshot, files


def partials(args, directory):
    # LIMIT must follow global group ownership. A local top ten can discard
    # a portfolio whose contributions are distributed over both ranks.
    rows = json.loads(native(args.engine, "query", args.backend, directory))
    if len(rows) > 1024:
        raise ValueError("unexpected fixture cardinality")
    packed = [bytearray() for _ in RANKS]
    seen = set()
    for row in rows:
        key, total, count = row["portfolio_id"], row["turnover"], row["matches"]
        if key in seen or count <= 0:
            raise ValueError("duplicate or empty local group")
        seen.add(key)
        packed[owner(key)].extend(GROUP.pack(key, total, count))
    files = {}
    for dst in RANKS:
        path = directory / f"groups.{dst}.bin"
        path.write_bytes(packed[dst])
        files[GROUPS, dst] = path
    return files


def top(rows):
    return sorted(rows, key=lambda row: (-row[1], row[0]))[:10]


def reduce_groups(directory, rank, fixture):
    groups = {}
    for key, total, count in GROUP.iter_unpack((directory / "groups.bin").read_bytes()):
        if owner(key) != rank or not count:
            raise ValueError("invalid partial group")
        previous, matches = groups.get(key, (0, 0))
        groups[key] = (previous + total, matches + count)
    # Python integers are exact. Check each final group before ordering so
    # an overflow cannot disappear behind the query limit.
    for total, count in groups.values():
        if not -(1 << 63) <= total < 1 << 63 or count >= 1 << 64:
            raise OverflowError("merged group exceeds its wire type")
    # Check all 1,024 E1 groups at their owners before LIMIT conceals errors.
    expected = ({7: (940, 4), 9: (540, 2)} if fixture == "trades-small"
                else {i: (1024, 1024) for i in range(1024)})
    if groups != {k: v for k, v in expected.items() if owner(k) == rank}:
        raise ValueError("owner aggregates disagree with reference")
    return top((key, *values) for key, values in groups.items())


def verify(results, fixture):
    rows = []
    for rank, partial in enumerate(results):
        if len(partial) > 10:
            raise ValueError("unbounded gather")
        for key, total, count in partial:
            if owner(key) != rank or any(type(n) is not int for n in (key, total, count)):
                raise ValueError("invalid gather ownership")
            rows.append((key, total, count))
    answer = top(rows)
    expected = ([(7, 940, 4), (9, 540, 2)] if fixture == "trades-small"
                else [(i, 1024, 1024) for i in range(10)])
    if answer != expected:
        raise ValueError("distributed output disagrees with reference")
    return [dict(portfolio_id=k, turnover=t, matches=c) for k, t, c in answer]
