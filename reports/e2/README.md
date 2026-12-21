# What made the join faster?

Splitting uneven work and eliminating intermediate rows produced the largest changes. Persistent scheduling did little for the same work. In [seven full-query cases](holdout.md), neither persistent mode met both routing thresholds on any input. WarpDB keeps them opt-in.

## Six controlled comparisons

These are device medians in milliseconds on a Modal T4 for ordered, concentrated probes at 1×. Compare within each row. The first three use identical resident match ranges in the [expansion experiment](../e1/e1.md). The last three use the [scheduler and pipeline experiments](ablations.md). Each configuration has 30 measurements after five warmups.

| Change | Before (ms) | After (ms) | Interpretation |
|---|---:|---:|---|
| Assign output tiles instead of probe rows | 1.31690 | 0.07797 | Splitting alone reduced expansion time by 16.9×. |
| Replay the direct tile kernel in a graph | 0.07797 | 0.07754 | The difference was under 1%. Capture and instantiation are excluded. |
| Claim tiles dynamically instead of grid-stride assignment | 0.07792 | 0.07965 | The persistent counter took 2.2% longer. |
| Replace task tickets with shared hints or four stealing queues | 0.20021 | 0.20102 / 0.20286 | Neither queue beat tickets on this graph. |
| Combine two materializing persistent stages in one kernel | 0.25022 | 0.24630 | Dispatch saved 1.6% here and regressed slightly at 4× uniform. |
| Fuse matching and grouping to omit the pair buffer | 0.29486 direct / 0.25022 persistent | 0.07944 / 0.08016 | Fusion sped up the stage by 3.71× and 3.12× respectively. |

## Full-query decision

The [original comparison](../comparison/README.md) and [tile sweep](../comparison/tiles.md) informed a fixed configuration of 128 threads and 4,096 matches per tile. The [holdout](holdout.md) uses shuffle seed 2027 at 1×, 2× and 4× plus a single-key stress case. Timings include setup, transfers, queue construction where applicable, synchronization and teardown. The best conventional baseline varies among tiles, graph and grid-stride.

The rule requires a median at least 10% lower with a p95 at most 5% higher than the fastest conventional baseline by median. Zero of 14 comparisons qualified. This tests a new probe order for one query shape. It does not establish a routing rule for arbitrary queries.

[Run manifest](manifest.json) · [All stage configurations](ablations.csv) · [Raw full queries](holdout.jsonl) · [Method](../../docs/decisions/013-runtime-comparisons.md) · [Reproduction](../../SPEC.md#e2--separate-partitioning-from-runtime-effects)
