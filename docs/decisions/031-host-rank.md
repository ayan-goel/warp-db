# 031 · Export complete portfolio totals for host exchange

Accepted · 2026-12-21

## Context

Each worker sees only part of a tape. A portfolio outside every local top ten can win after combining contributions. The [single-host collective](024-device-reduction.md) reduces complete arrays inside one process. Separate machines need an exact fragment they can send over the available host transport.

## Decision

Replay the [rank graph](026-rank-graphs.md) on the owning GPU. Use [price deltas](025-delta-tape.md) where supported for pinned snapshots and [grouped trades](028-grouped-trades.md) for resident snapshots. Every call repeats filtering, aggregation and the label join. Export all portfolio slots in ascending key order. Zero matches mark an empty slot. A matched slot with zero turnover remains present.

The dense control returns 64-bit unsigned turnover values followed by 64-bit unsigned counts. The packed path writes one 64-bit word per portfolio, with a 48-bit turnover in the low bits and a 16-bit count in the high bits. Each CUDA block votes on representability and emits a private status word. Download data and status together into reusable pinned storage. Reject the entire call before modifying caller output if any sum reaches 2^48 or any count reaches 65,536. The dense plan remains available for larger local totals.

The execution API checks output capacity in bytes and returns the number of slots. Decode packed fields separately before cross-host addition. Validate the arithmetic bound of the full snapshot or check each addition, since a global count can exceed the local field. Apply the ordering and limit only after reduction.

## Alternatives and tradeoffs

For 4,096 portfolios, dense output occupies 65,536 bytes. Packed output occupies 32,768 bytes plus 128 bytes of local status that stay on the worker. Packing adds a GPU kernel, so it can cost more time than it saves on a fast link. Sparse row lists require additional compaction and per-row keys. Keeping the two fixed lengths makes every receive size predictable.
