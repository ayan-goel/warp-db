# 024 · Reduce portfolio totals on the GPUs

Accepted · 2026-12-21

## Context

The [host merge](019-direct-partials.md) moves 4,096 pairs of 64-bit totals per worker through Python process pipes. In its resident experiment, two devices took longer than one. The [compact trade path](021-fast-tape.md) can run the final ranking directly over the same totals.

## Decision

Use one coordinator thread per experiment on a single host. Give each GPU a contiguous slice of trades and a full label table. Register the entire trade set first to bound cross-rank arithmetic. Keep an NCCL communicator per ordered device group across repeated queries. Launch local work asynchronously and group sends into one NCCL sum reduction to rank zero. Only the root ranks all portfolios and downloads ten rows. Keep the single-device baseline on the same kernels without calling a collective.

Use separate unranked validation runs to compare all sums and counts with DuckDB and time each worker using device events. Check ordered host results on every measured run. Include local submission, uploads for pinned inputs, collective reduction, final ranking and host retrieval. Exclude sharding, setup and diagnostics. Interleave sizes and placements within one allocation, and separate weak scaling from strong scaling.

Request a single [Modal GPU allocation](https://modal.com/docs/guide/gpu) for each run. Test power-of-two device counts on that allocation. The process controls run separately before the NCCL experiment so their CUDA contexts do not affect the new path. Accept A100 and H100 for the eight-device case when a full T4 or L4 host is unavailable. State the actual model and device count and never compute speedup across hosts. Allow for the higher [per-second costs](https://modal.com/pricing) when reserving the full host. A smaller allocation is evidence only for the counts it exercised.

## Tradeoffs

The fixed single-host device group trades fault isolation for lower dispatch and IPC overhead. Keep the process-based exchange for failure recovery. A fast collective result cannot prove network scaling or recovery after a failed GPU. The rank communication path is chosen by NCCL. No particular physical link is assumed.
