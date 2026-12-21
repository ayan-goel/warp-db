# 040 · Find the throughput limit of repeated distributed queries

Accepted · 2026-12-21

## Context

On the [held-out trade blocks](../../reports/holdout/README.md), eight hosts needed 44.03 ms for eight pinned queries using overlapping certified replies. The slowest local execution interval was 41.94 ms at the median. Resident queries had a larger gap between the 6.09 ms wall time and the 4.18 ms slowest local interval. The intervals overlap and cannot be subtracted to isolate a network transfer.

## Decision

Keep the same fixed query, trade seeds 50 through 57 and [ordered pipeline](039-host-pipeline.md). Repeat the batch of eight and add 32 complete queries for both placements. Add 128 for resident input where execution is shorter. Every answer must reproduce the same DuckDB result. Record the entire request time and divide the number of results by median seconds. Use the faster of the one-host staged and dense controls separately at each depth. Interleave all depths and both distributed formats over 30 rounds. Do not compare different runs to calculate speedups.

Reproduce certificate decisions separately using a full, stable sort of local turnover and an independent CPU computation of all upper bounds. This checks whether an unnecessary or missing fallback could affect measurements even when the final answer was correct.

## Measurement

In the [matched comparison](../../reports/depth/README.md), the fastest 32-query pinned median was 170.55 ms. The median maximum local interval was 167.44 ms, about 98% of the wall time. For 128 resident queries those times were 69.96 ms and 67.55 ms. These local intervals include the rank's CPU work, GPU work and synchronization. They indicate where further optimization would have to focus. They are neither GPU utilization nor isolated network timings.

## Alternatives and tradeoffs

Batching more queries amortizes one dispatch over more scans but increases time to the final answer. It does not improve isolated request latency. The longest pinned control is limited to 32 because each one-host upload takes about 42 ms and all controls must share the nine-minute worker lifetime. Use the single-query measurements for interactive workloads.
