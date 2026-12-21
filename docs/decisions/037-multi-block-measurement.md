# 037 · Measure distributed block reduction

Accepted · 2026-12-21 · Extended by [038](038-certified-merge.md) for the certified comparison

## Context

[Four-host timings](../../reports/hosts/README.md) show that at 24 Mi trades the private network round trip exceeds a grouped resident scan. The pinned path still benefits from splitting the uploads. Larger snapshots exceed the bounds of a single rank plan.

## Decision

Assign equal, contiguous ranges of [eight deterministic blocks](036-block-data.md) to a power of two of distinct Linux hosts. Allow ten placement candidates for up to eight hosts because Modal can place multiple containers together. Retain [the private protocol](034-host-transport.md) and record the actual width. Compare sequential dense downloads and a host sum with [a GPU reduction](035-host-bank.md) returning one dense or packed result per host. Each rank verifies all slots against DuckDB before timing. Recompute the full global top ten on the coordinator CPU even at width one. Check every query in the batch and save the elapsed time for the whole batch.

Use the dense GPU reduction on one host as the scaling baseline for each placement. The global maximum needs more than 64 combined bits. Only distributed runs can use the compact format. Record the sequential control separately to avoid counting GPU-local work as a distributed speedup. Keep per-block registration outside the timer along with layout setup and correctness checks.

## Alternatives and tradeoffs

Packing a global winner can silently discard matches. Keeping independent fields in the final reduction costs bandwidth on the one-host download. Reusing prepared blocks across widths keeps the working set bounded, so first calls share previous setup. A cold full-table redistribution would measure a different workload.
