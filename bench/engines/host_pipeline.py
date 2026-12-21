"""Overlap ordered reply processing with the coordinator's local GPU work."""

from queue import SimpleQueue
import struct
from time import perf_counter_ns as clock

import numpy as np

TIME = struct.Struct("<Q")


def receive(peer, out):
    data = peer.receive(out.nbytes + TIME.size)
    out[:] = np.frombuffer(data, dtype="<u8", offset=TIME.size)
    return TIME.unpack_from(data)[0] / 1e6


def collect(peers, plan, rows, ready):
    answers, merge_ns = [], 0
    durations = [0.] * len(peers)
    # Each socket carries ordered frames. Reading by query across sockets
    # allows ranking query i while the GPUs compute i+1.
    for result in rows:
        for i, peer in enumerate(peers):
            durations[i] = receive(peer, result[i+1])
        if not ready.get():
            return None
        start = clock()
        answers.append(plan.merge(result))
        merge_ns += clock() - start
    return answers, durations, merge_ns / 1e6


def pipeline(pool, peers, plan, rows):
    # Keep CUDA on its owning thread. The only helper owns the sockets
    # until the last merge and never reads an unfinished local result.
    ready = SimpleQueue()
    job = pool.submit(collect, peers, plan, rows, ready)
    start = clock()
    try:
        for result in rows:
            plan.execute(result[0])
            ready.put(True)
    finally:
        # Release a blocked consumer on GPU failure before plan teardown.
        ready.put(False)
    local = (clock() - start) / 1e6
    answers, durations, merge = job.result()
    return answers, [local, *durations], merge
