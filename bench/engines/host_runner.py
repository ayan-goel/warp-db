"""Coordinator clock around complete distributed requests, including the merge."""

from contextlib import ExitStack
import random
import struct
from time import perf_counter_ns as clock

import numpy as np

from .host_data import snapshot
from .host_evidence import matrix
from .host_plan import prepare
from .native import Native

TIME = struct.Struct("<Q")


def issue(peers, command, plan, width, batch):
    if width == 1 and hasattr(plan, "run"):
        start = clock()
        answers = [plan.run() for _ in range(batch)]
        ms = (clock() - start) / 1e6
        return answers, dict(ms=ms, rank_ms=[ms], merge_ms=0)

    start = clock()
    for peer in peers[:width-1]:
        peer.send(command)
    rows = np.empty((batch, width, plan.words), dtype=np.uint64)
    local = clock()
    for result in rows:
        plan.execute(result[0])
    durations = [(clock() - local) / 1e6]
    for index, peer in enumerate(peers[:width-1], 1):
        for result in rows:
            data = peer.receive(plan.words * 8 + TIME.size)
            result[index] = np.frombuffer(data, dtype="<u8", offset=TIME.size)
        durations.append(TIME.unpack_from(data)[0] / 1e6)
    begin = clock()
    answers = [plan.merge(result) for result in rows]
    end = clock()
    timing = dict(ms=(end - start)/1e6, rank_ms=durations, merge_ms=(end - begin)/1e6)
    if b"/cert/" in command:
        # If a missing contribution can still win, recompute the entire
        # immutable batch with full replies. Charge both passes to this call.
        timing["fallback"] = any(answer is None for answer in answers)
        if timing["fallback"]:
            retry = command.replace(b"/cert/", b"/packed/")
            answers, extra = issue(peers, retry, plan.full, width, batch)
            timing["ms"] = (clock() - start)/1e6
            timing["merge_ms"] += extra["merge_ms"]
            timing["rank_ms"] = [a+b for a, b in zip(durations, extra["rank_ms"])]
    return answers, timing


def serve(peer, plans):
    while True:
        command = peer.receive()
        if not command:
            return
        plan, _, batch = plans[command.decode()]
        rows = np.empty(plan.words, dtype=np.uint64)
        elapsed = 0
        # Send each result as soon as it is ready. Include a cumulative
        # compute interval without mixing clocks across different machines.
        for _ in range(batch):
            start = clock()
            plan.execute(rows)
            elapsed += clock() - start
            peer.send(TIME.pack(elapsed) + rows.tobytes())


def measure(scale, data, peers, plans, details, cases, samples):
    records = [details]
    for peer in peers:
        message = peer.collect()
        if message["checksum"] != data.checksum:
            raise ValueError("different snapshots across ranks")
        records.append(message["plans"])
    order = list(plans)
    rng = random.Random(42)
    for iteration in range(-6, 30):
        # Interleave widths and codecs within each scale to distribute drift.
        # Time one first call and exclude five warmups from the steady state.
        rng.shuffle(order)
        for name in order:
            plan, width, batch = plans[name]
            answers, times = issue(peers, name.encode(), plan, width, batch)
            if any(rows != data.answer for rows in answers):
                raise ValueError(f"global answer mismatch for {scale}/{name}")
            key = f"{scale}/{name}"
            if iteration == -6:
                ranks = [r[name] for r in records[:width]]
                cases[key] = dict(checksum=data.checksum, answer=data.answer, first_ms=times["ms"],
                                  setup_ms=[r["setup_ms"] for r in ranks],
                                  shards=[r["shard"] for r in ranks])
            elif iteration >= 0:
                samples.append(dict(key=key, iteration=iteration, checksum=data.checksum,
                                    verified=True, **times))
    for peer in peers:
        peer.send(b"")


def run(rank, width, peers):
    engine = Native()
    cases, samples = {}, []
    shapes = {shape for _, shape in matrix(width)}
    for scale in sorted({n for n, _ in shapes}):
        print(f"Rank {rank} checking {scale} Mi trades", flush=True)
        with ExitStack() as stack:
            data = snapshot(scale, 1)
            plans, details = {}, {}
            for n, size in sorted(shapes):
                if n == scale and rank < size:
                    new, meta = prepare(stack, engine, data.with_width(size), rank)
                    plans.update(new)
                    details.update(meta)
            if rank:
                peers[0].publish(dict(checksum=data.checksum, plans=details))
                serve(peers[0], plans)
            else:
                measure(scale, data, peers, plans, details, cases, samples)
        del data
    return cases, samples
