# 015 · Compare engines from host columns to checked results

Accepted · 2026-12-20

## Context

Comparing resident kernel time with SQL execution time mixes different costs. Changing the join order or eliminating expansion can also change more than the scheduling policy. Keep [E2](013-runtime-comparisons.md) and these analytics comparisons separate.

## Workloads

The [generator](../../bench/engines/datasets.py) uses seeded NumPy draws. Each tape contains 1,048,576 trades across 65,536 symbols, with correlated integer tick prices by symbol and quantities from 1 to 1,000. Selectivity is the probability of a timestamp in [100, 110). Skew is the probability of sampling from the first 1% of symbols. Other draws sample the entire universe. Within each symbol, duplication is the chance of copying its first portfolio for each additional label. Random portfolio collisions can add further duplicates.

| Tape | Seed | Selectivity | Skew | Portfolios | Labels per symbol | Duplication |
|---|---:|---:|---:|---:|---:|---:|
| Default | 42 | 50% | 80% | 4,096 | 4 | 10% |
| Selective | 73 | 5% | 20% | 1,024 | 2 | 0% |
| Hot | 137 | 90% | 98% | 8,192 | 8 | 40% |

Use 1,048,576 and 4,194,304 synthetic line items with four lines per order on average and ten orders per customer on average. Sample zero-based foreign keys with replacement, five segment codes, five priority codes, integer prices and quantities, and discounts between 0 and 10 percentage points. Ship dates follow order dates by 1–121 days. Store actual calendar dates as YYYYMMDD integers.

The [Q6 derivative](../../queries/q6_derived.sql) uses a 1994 date window and returns zero for an empty sum. The [Q3 derivative](../../queries/q3_derived.sql) uses numeric segment 1, a strict 1995-03-15 cutoff and an order-ID tie breaker. Revenue units are cents times percentage points. See [014](014-analytics.md) for differences from general SQL execution. The data and queries are synthetic and do not use the official TPC-H generator or reporting rules.

## Decision

Start from host memory with inputs registered, use matched integer expressions, include uploads and conversion to host tuples, and verify every output against original DuckDB SQL. DuckDB uses four threads, prepared SQL and registered NumPy columns. WarpDB runs compiled plans over registered or borrowed columns. cuDF runs dataframe expressions and constructs device tables within the timed call. Report resident cuDF separately. Exclude generation, planning, registration and oracle work. Record one first call and use five warmups followed by 30 interleaved rounds per plan. Compare both join rewrites on all engines, disclosing the lower median as a retrospective best.

For scaling, use one or two persistent worker processes on a pair of T4s. Partition trades across host workers and replicate labels before measuring. Return all groups over process pipes to the same host merge and global limit for each configuration. Time dispatch, query, partial movement and merge together. Keep total trades fixed for strong scaling and per-rank trades fixed for weak scaling.

Record the visible PCI bus IDs and attempt `nvidia-smi topo -m`. If the worker hides the physical fabric, preserve the failed probe in the manifest. Host process pipes define the transport here. Inferring a particular GPU interconnect from bus IDs would overstate the evidence.

Use a [CPU replay](../../bench/engines/verify.py) to regenerate the exact benchmark columns, validate the complete timing matrix and independently recheck both query formulations against the published answers.

## Tradeoffs

The comparisons measure different engine APIs with real transfer and dispatch costs. They do not isolate GPU hardware capability. Typed plans exploit validated domains and functional dependencies. The synthetic distributions do not predict performance on an arbitrary dataset. The scaling run excludes host shard preparation and does not exercise an inter-host network.
