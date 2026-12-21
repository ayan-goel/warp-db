# 018 · Reuse query resources for immutable analytical snapshots

Accepted · 2026-12-20

## Context

The [original engine comparison](../../reports/engines/README.md) measured repeated allocation, pageable transfers and teardown. The four-million-row Q6 scan uploaded 64 MiB per call and lagged DuckDB. Investigate these costs independently of the scheduling experiments.

## Decision

Add explicit single-caller prepared handles for the three compiled analytical queries on the current CUDA device. They own the projected input snapshot, stream and scratch arena until closed. Q3 keeps a private copy of priority on the host for the final gather. The pinned variant packs the projected columns in page-locked memory and transfers every byte for each query. The resident variant copies the input columns to the device during setup. Both rebuild all intermediate state and return host results on every invocation. The host must create a fresh handle after changing the data. Limit pinned storage to 256 MiB per plan. Reject unsupported empty snapshots and undersized result buffers.

Interleave the original controls, both prepared paths, four-thread DuckDB and cuDF in a single process using the [seven existing cases](015-engine-comparison.md). Record setup separately from first calls, five warmups and 30 measured rounds. Exclude the common tape registration from incremental setup. Keep GPU-resident comparisons separate. Run the old randomized GPU checks and test repeated execution after input mutation, capacity errors, invalid values and destruction of the original tape.

## Tradeoffs

Reusing scarce page-locked memory and device capacity carries a setup cost. One-shot queries and mutable inputs can use the original APIs. Implicit global caching could return stale data after host address reuse. The snapshot requires explicit ownership and does not change automatic routing. Warm measurements estimate repeated-query latency on a fixed dataset.
