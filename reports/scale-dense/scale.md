# Trade tape scaling on one host

[Hardware and topology](manifest.json) · [Raw measurements](scale.jsonl)

At fixed input size, the median two-GPU speedup was **1.309×** with **65.5%** parallel efficiency. At fixed trades per GPU, the median latency changed by **+3.0%** when doubling total trades.

![Strong and weak scaling latencies](scale.svg)

| Case | GPUs | Trades | Trades per GPU | Median (ms) | p95 (ms) | Rank medians (ms) | Median slowest rank (ms) |
|---|---:|---:|---:|---:|---:|---|---:|
| Single | 1 | 1,048,576 | 1,048,576 | 9.7034 | 50.811 | 8.8869 | 8.8869 |
| Strong | 2 | 1,048,576 | 524,288 | 7.4103 | 30.097 | 5.646, 6.0374 | 6.3479 |
| Weak | 2 | 2,097,152 | 1,048,576 | 9.9956 | 37.178 | 8.5145, 9.1305 | 9.1305 |

## Cost of returning portfolio groups

The same workers alternated [Python tuples](control.jsonl) and two dense int64 columns per rank in shuffled order. Both paths return every group, merge and then apply the global limit. Ratios divide the tuple median by the dense median. The chart above uses dense results only.

| Case | Tuples ms | Tuples p95 ms | Dense ms | Dense p95 ms | Speedup |
|---|---:|---:|---:|---:|---:|
| Single | 18.1032 | 46.1195 | 9.7034 | 50.8107 | 1.866× |
| Strong | 14.2952 | 43.8557 | 7.4103 | 30.0967 | 1.929× |
| Weak | 16.5831 | 48.7420 | 9.9956 | 37.1780 | 1.659× |

## Variability

| Layout | Case | Mean ms | Sample SD ms |
|---|---|---:|---:|
| Dense | Single | 17.7283 | 14.2002 |
| Dense | Strong | 11.1486 | 8.0078 |
| Dense | Weak | 16.0382 | 13.5950 |
| Tuples | Single | 21.7434 | 11.7894 |
| Tuples | Strong | 20.6400 | 11.3223 |
| Tuples | Weak | 22.4695 | 10.4990 |

## What the clock includes

The generator targets 50% timestamp selectivity and draws 80% of trades from the hottest 1% of symbols. The remaining draws cover all symbols. Both T4s communicate through the host coordinator. See the manifest for the physical topology probe.

Each worker process starts with a disjoint host trade slice and a full copy of the 262,144 labels. Generation, partitioning, replication, and host registration precede timing. The same one-GPU measurement is the baseline for both comparisons.

The host clock covers dispatch, device allocation, uploads, dense aggregation, returning all local groups through process pipes, the global host merge, ordering, and limit. Rank intervals cover each native call and its Python result conversion. They exclude pipe transfers. The slowest rank is selected within each round before taking the median.

Five warmups precede 30 measured rounds per case. Seed 42 shuffles case order within each round. Every result is checked against single-threaded DuckDB outside the measured interval. The p95 is the 29th sorted observation.

Strong speedup divides the single-GPU median by the two-GPU median on the identical input. Efficiency divides that ratio by two. Weak scaling keeps the trade count per GPU and replicated label count fixed. These runs do not measure inter-host exchange.
