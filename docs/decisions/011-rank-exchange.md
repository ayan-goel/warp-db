# 011 · Validate distributed execution with a host relay

Accepted · 2026-12-20

## Context

We need to reproduce dropped workers and invalid batches locally before testing two GPUs. The coordinator must never publish partial work or let a retry combine input snapshots.

## Decision

Run two supervised rank processes, each selecting a single visible GPU for native operations. Generate deterministic even and odd fixture rows. Check the SHA-256 digest of each shard on retry. Use the same C++ column types for CPU and CUDA execution. Shuffle by the low bit of the wrapping 32-bit product of (symbol XOR 42) and 2654435761. The GPU histogram and stable scatter operate on at most 65,536 rows at a time. Broadcast keeps each trade on its original rank and gives both ranks all labels.

Negotiate counts including zeros and derive a deterministic order of frames. The initial comparison transport uses a TCP coordinator relay, a 256 KiB payload limit and one acknowledged frame at a time. Authenticate the little-endian header and payload with a fresh session key over a private network. Persist no secrets. See [wire definitions](../../cluster/wire.py) and [exchange rules](../../cluster/exchange.py).

Route partials by portfolio, validate the complete owner aggregates, and gather at most ten per worker. Inject a rank exit after count negotiation. Close sockets, discard temporary files, start fresh rank processes and permit one whole-query retry. Require a consistent snapshot and publish only at the coordinator after both final results pass validation.

## Tradeoffs

The relay copies local partitions too and serializes traffic. Its timing includes host staging and ownership checks. Use it as a portable comparison for GPU transport. Host staging uses temporary files proportional to each fixture. The current runner handles two ranks and a fixed reference plan. It rebuilds deterministic fixtures on each host and retains each rank's own shard. It does not recover loss of an entire host or its supervisor.
