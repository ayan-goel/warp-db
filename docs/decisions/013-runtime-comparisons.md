# 013 · Compare work assignment and materialization separately

Accepted · 2026-12-20

## Context

The original three [E2 comparisons](../../reports/comparison/README.md) varied assignment and launch shape. They could not isolate scheduler metadata, separate operator dispatch or the cost of writing pairs.

## Decision

Measure the same layered graph of 48 work tasks and one barrier under a global ticket, one shared hint queue and four shards with stealing. Keep the audited dependency state authoritative, even if a ticket proposes a blocked task. Compare one worker, occupancy-sized and overprovisioned grids, including 128 and 256 threads and four tile widths. Count claims locally to limit instrument-induced contention.

For the pipeline experiment, compare writing then reading pairs with a fused join and group update. Also execute the two materializing operators in one persistent kernel using a block barrier between operators per tile. The direct and persistent comparisons use identical validated ranges. Both materializing variants write 16-byte pair records. Check all sums and counts outside timing.

Fix the scaled runs at 128 threads and 4,096 matches per tile before observing them. Use shuffled seed 2027 for full-query validation on additional row orders and scales. Compare the median and nearest-rank p95 to the best conventional alternative on each input. Keep forced modes available even when the thresholds fail.

## Tradeoffs

Expansion and DAG timings isolate resident work. End-to-end evaluation includes setup, transfers and host-readable rows. Publish both to avoid inferring application latency from event intervals alone. The unseen shuffle also appears in the diagnostics and does not establish generalization to arbitrary queries.
