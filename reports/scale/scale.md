# Trade tape scaling on one host

[Hardware and topology](manifest.json) · [Raw measurements](scale.jsonl)

At fixed input size, the median two-GPU speedup was **0.936×** with **46.8%** parallel efficiency. At fixed trades per GPU, the median latency changed by **+32.4%** when doubling total trades.

![Strong and weak scaling latencies](scale.svg)

| Case | GPUs | Trades | Trades per GPU | Median (ms) | p95 (ms) | Rank medians (ms) | Median slowest rank (ms) |
|---|---:|---:|---:|---:|---:|---|---:|
| Single | 1 | 1,048,576 | 1,048,576 | 13.58 | 52.814 | 9.1552 | 9.1552 |
| Strong | 2 | 1,048,576 | 524,288 | 14.508 | 34.715 | 6.7726, 6.7511 | 7.2444 |
| Weak | 2 | 2,097,152 | 1,048,576 | 17.975 | 43.28 | 10.425, 9.8478 | 10.425 |

## Variability

| Layout | Case | Mean ms | Sample SD ms |
|---|---|---:|---:|
| Tuples | Single | 20.8316 | 12.3350 |
| Tuples | Strong | 19.8681 | 9.4305 |
| Tuples | Weak | 22.8751 | 8.9940 |

## What the clock includes

The generator targets 50% timestamp selectivity and draws 80% of trades from the hottest 1% of symbols. The remaining draws cover all symbols. Both T4s communicate through the host coordinator. See the manifest for the physical topology probe.

Each worker process starts with a disjoint host trade slice and a full copy of the 262,144 labels. Generation, partitioning, replication, and host registration precede timing. The same one-GPU measurement is the baseline for both comparisons.

The host clock covers dispatch, device allocation, uploads, dense aggregation, returning all local groups through process pipes, the global host merge, ordering, and limit. Rank intervals cover each native call and its Python result conversion. They exclude pipe transfers. The slowest rank is selected within each round before taking the median.

Five warmups precede 30 measured rounds per case. Seed 42 shuffles case order within each round. Every result is checked against single-threaded DuckDB outside the measured interval. The p95 is the 29th sorted observation.

Strong speedup divides the single-GPU median by the two-GPU median on the identical input. Efficiency divides that ratio by two. Weak scaling keeps the trade count per GPU and replicated label count fixed. These runs do not measure inter-host exchange.
