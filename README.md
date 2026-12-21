# WarpDB

WarpDB is a C++23 and CUDA columnar query engine for filtering, joining and aggregating data on NVIDIA GPUs. It runs the same join with direct CUDA launches, CUDA Graph replay or persistent workers. A CPU reference checks exact answers, including duplicate matches and ties.

[Specification](SPEC.md) · [Engine benchmarks](reports/grouped/README.md) · [Historical trades](reports/market/README.md) · [GPU scaling](reports/symbols/README.md) · [Multi-host scaling](reports/holdout/README.md) · [Trade layouts](reports/price_local/README.md) · [Scheduling experiments](reports/e2/README.md) · [GPU timeline](reports/instrumented/README.md)

## WarpDB vs. DuckDB and cuDF

![Matplotlib plot of median latency for seven analytical queries on one T4 and four CPU cores](reports/grouped/comparison.png)

On **1,048,576 trades**, WarpDB returned the ten highest-turnover portfolios in **1.32 ms**. DuckDB took **21.10 ms** and cuDF took **40.15 ms**. WarpDB had the lowest median across all seven generated workloads in this run. Its smallest relative lead was the 4,194,304-line scan at 3.43 ms versus 6.70 ms for DuckDB.

Across the seven inputs, WarpDB’s [median speedups](reports/grouped/README.md#speedup-of-the-plans-above) ranged from **1.95× to 15.96× over DuckDB** and **9.70× to 30.36× over cuDF**.

### What the timer includes

The chart measures registered host input to host-readable results on one Modal T4 and four CPU cores. WarpDB uploads the complete packed input on each call. DuckDB 2.0.1 runs prepared SQL with four threads. cuDF 25.10 constructs GPU dataframes and evaluates Python dataframe expressions. The trade rows show each competitor’s faster tested plan. Five warmups precede 30 shuffled rounds. All results must match DuckDB exactly.

WarpDB uses compiled plans on immutable snapshots. [Trade prices](docs/decisions/025-delta-tape.md) are encoded relative to the minimum for each symbol. [Grouped orders](docs/decisions/027-grouped-orders.md) store each order’s lines together. The [five-byte scan](docs/decisions/023-fast-scan.md) requires quantity and integer unit price to reconstruct the full line price exactly. These synthetic integer queries have bounded domains and no official TPC-H standing.

**Setup matters for one-off queries.** WarpDB’s registration, allocation and packing are excluded from the chart. Grouping 4,194,304 order lines took 104.44 ms of pinned preparation. Repeated queries then took 4.44 ms including upload, or 0.198 ms on a separately prepared GPU snapshot. Grouping can also hurt. On the selective trade tape, a resident query took 0.226 ms grouped versus 0.176 ms in the compact layout.

The [full report](reports/grouped/README.md) includes all 77 configurations, p95, first calls and preparation costs. The [per-call allocation benchmark](reports/engines/README.md) measures a different usage pattern.

## Execution

- **Skewed joins** · Splitting 1,048,576 matches into fixed output tiles cut median expansion from 1.317 ms to 0.078 ms on the [concentrated input](reports/e1/e1.md). Fusing expansion and grouping avoided a 16-byte write per pair. Persistent modes are opt-in. Neither met the [full-query routing thresholds](reports/e2/holdout.md).
- **SQL and streaming** · The SQL frontend accepts the [turnover query](queries/turnover.sql) with configurable aliases, time bounds and limit. The [streaming path](reports/streaming.json) partitions inputs to fit a bounded GPU arena. The order benchmarks use dedicated typed plans.
- **Distributed queries** · Two ranks can broadcast labels or repartition by key over [NCCL or TCP](reports/dual/README.md). The coordinator restarts both ranks against a fixed snapshot after a worker failure and publishes a single [result](reports/recovery/README.md).

## Scaling across GPUs

![Median latency for 8,388,608 trades on one to eight H100s, comparing replicated and partitioned labels](reports/symbols/placement.png)

On **8,388,608 trades** with host input, eight H100s took **0.394 ms** versus **0.926 ms** on one GPU with replicated labels, a **2.35× speedup**. With ungrouped resident input, eight achieved **3.09×** on the same worker.

The lowest median was **69.3 µs on four H100s** with trades grouped by symbol and labels partitioned. Eight took 104.1 µs with the same layout. The four-GPU snapshot took 418 ms to prepare. For 1,048,576 trades, a single H100 with grouped resident input finished in 57.8 µs.

Replicating labels gives each GPU a contiguous slice of trades and a full label table. Partitioning assigns each symbol’s trades and labels to one GPU. NCCL sums the 4,096 portfolio totals and counts on GPU zero before the final top ten. The query clock covers CUDA Graph replay, any pinned transfers, reduction, ranking and retrieval. Partitioning happens during setup. The panels use different vertical scales.

The [scaling report](reports/symbols/README.md) compares symbol partitions with replicated labels and direct launches on one host. The [two-host test](reports/recovery/README.md) verifies broadcast, shuffle and recovery through a queue relay.

## Scaling across hosts

![Single-query speedup and batch throughput across eight A10 hosts on 201,326,592 trades](reports/holdout/scaling.png)

The [multi-host benchmark](reports/holdout/README.md) uses price deltas for pinned input and groups resident trades by symbol. It splits **201,326,592 trades** across up to eight Linux hosts in one Modal region, with one A10 per host. Every query scans all eight blocks and returns the ten highest-turnover portfolios. Pinned input crosses the host-to-GPU link on every call. Grouped resident input stays on the GPU.

Each worker has a copy of the symbol labels. The coordinator scans its own shard while peers compute theirs. In the chart, each peer returns 4,096 sums and counts over private TCP. For batches, the coordinator reads and merges each result while the GPUs work on subsequent queries. This raised eight-host resident throughput from **881.7 to 1,223.6 queries/s**.

[Smaller replies](reports/holdout/README.md#effect-of-overlapping-work) send the 1,024 highest local totals and an upper bound on the rest. If an omitted portfolio could affect the answer, WarpDB repeats the request with full replies. The candidate count was tuned on a [separate snapshot](reports/certified/README.md). The table uses smaller replies and compares against the faster one-host plan for each placement and batch size.

| Input | One host | Eight hosts | Latency speedup | Queries/s on one host | Queries/s on eight hosts | Throughput gain |
|---|---:|---:|---:|---:|---:|---:|
| Pinned | 41.85 ms | 7.22 ms | **5.80×** | 23.9 | 181.7 | **7.59×** |
| GPU resident | 3.70 ms | 2.49 ms | **1.48×** | 271.3 | 1,313.2 | **4.84×** |

The chart and table use individual requests for latency and batches of eight for throughput. In a [batch-size sweep](reports/depth/README.md), eight hosts reached **7.83× throughput** on pinned input (32 queries in 170.55 ms) and **6.76×** on resident input (128 queries in 69.96 ms, or **1,829.6 queries/s**).

The timings include dispatch, authentication, transfers during execution and global ranking. The shards and connections are ready before timing. [Smaller inputs](reports/hosts/README.md) can favor one machine. On 25,165,824 GPU-resident trades, one host took 0.52 ms versus 1.91 ms on four.

## Local GPU execution and transfer

![Single-query and batch speedups for time partitions and price runs on one A10](reports/price_local/speedup.png)

On [one A10](reports/price_local/README.md), grouping trades by time, symbol and price cut the upload from **966.0 to 176.4 MiB per query**. The baselines use per-symbol price deltas for pinned input and symbol grouping for resident input. The effective upload rate stayed near 24 GB/s across the full request. Moving 82% fewer bytes accounts for most of the pinned speedup.

| Input | Baseline | Time partitions | Time partitions with price runs | Speedup over baseline |
|---|---:|---:|---:|---:|
| Pinned | 41.83 ms | 11.61 ms | **7.60 ms** | **5.50×** |
| GPU resident | 3.692 ms | 0.737 ms | **0.602 ms** | **6.14×** |

Each query ranks the top ten portfolios for ticks 100 through 109 on an immutable snapshot of **201,326,592 trades**. [Time partitions](reports/local/README.md) let the GPU skip trades outside this interval. For busy symbols, [price runs](docs/decisions/045-price-runs.md) share one price across many trades and pack six quantities into each 64-bit word. Each execution recomputes turnover and counts every matching label, including duplicates.

The medians cover execution through final ranking over 30 interleaved rounds. Packing the price runs and preparing the plan took about **4.1 seconds** outside the timer. Relative to the baseline, the [estimated break-even point](reports/price_local/README.md#one-host-preparation) was **85 pinned queries** or **782 resident queries** on the same snapshot.

**When to use eight hosts.** In the [matched scaling run](reports/prices/README.md), pinned latency with price runs fell from **7.60 ms to 2.60 ms** across eight A10s. For resident data, a single query was faster on one host (0.61 ms versus 1.96 ms with the same plan). The slowest worker took a median of just 0.18 ms locally. Dispatch and collecting replies dominated the request. In batches of eight resident queries with price runs, one host processed **1,714 queries/s** and eight hosts processed **2,267 queries/s**. Time partitions alone reached **2,290 queries/s** across eight hosts.

## Historical market data

WarpDB ranked the ten highest-turnover pairs out of 12 USDT markets from noon to midnight UTC. The [two daily snapshots](reports/market/README.md) contain **12,703,617 individual trades**. The exchange provides prices and quantities without portfolio assignments, so this query groups by trading pair.

### One query including setup

![Median one-off latency on four CPU cores and one A10](reports/overlap/comparison.png)

All engines start with the same decoded full-day columns in a warm process. The [one-off measurements](reports/overlap/README.md) include binding, filtering, allocation, transfers, ranking and cleanup on every call. Downloading and parsing the exchange files are outside the clock. The table shows medians over 30 shuffled rounds with four CPU cores and one A10. DuckDB's fastest plan used perfect hashing with an 8-bit grouping key. cuDF's fastest plan filtered on the GPU.

| Date in 2024 | WarpDB CPU | WarpDB GPU | DuckDB | cuDF |
|---|---:|---:|---:|---:|
| Jan 11 | **4.494 ms** | 10.454 ms | 14.768 ms | 47.998 ms |
| Jan 14 | **2.225 ms** | 5.254 ms | 7.596 ms | 26.431 ms |

**For one request, the four-thread CPU scan was fastest.** It beat DuckDB by 3.29–3.41× and cuDF by 10.68–11.88×. The GPU path beat DuckDB by 1.41–1.45×. Each WarpDB path finished ahead of the fastest DuckDB plan in all 60 measured rounds across the two dates.

The [CPU scan](src/cpu/market_once.cpp) combines filtering and aggregation in a single pass, with a scalar retry for mixed or unusually large values. The [GPU path](src/cuda/analytics/market_once.cu) overlaps CPU validation with uploads and reduction on the A10. Both [entry points](include/engine/market_once.hpp) check values and overflow. The source rows are grouped by pair. Heavily interleaved rows can require extra work. The [separate bulk transfer run](reports/once/README.md) shows where the GPU lost to DuckDB before overlap.

### Repeated queries on prepared inputs

![Median host-input latency for spot turnover on January 11 and 14, 2024](reports/market/comparison.png)

| Date in 2024 | Full day | Trades in window | WarpDB | DuckDB | cuDF |
|---|---:|---:|---:|---:|---:|
| Jan 11 | 8,758,816 | 5,315,708 | **1.866 ms** | 6.815 ms | 19.740 ms |
| Jan 14 | 3,944,801 | 2,455,688 | **0.805 ms** | 3.604 ms | 11.400 ms |

On one A10 and four CPU cores, WarpDB was **3.65–4.48× faster than DuckDB** and **10.58–14.16× faster than cuDF** by median host-input latency. All engines could skip the morning. The fastest DuckDB plan used a materialized afternoon table. The fastest host-input cuDF plan built a dataframe from afternoon columns on each call. WarpDB uploaded packed price runs, including a [wider format for large orders](docs/decisions/048-historical-market.md). Each of 30 shuffled rounds included host ranking. All 12 sums and counts matched the original decimal records.

For a reusable GPU snapshot, [histogram construction](src/cuda/analytics/market_histogram.hpp) delivered a **2.70× speedup** over sorting for [setup plus one execution](reports/overlap/README.md) on both days. On Jan 11 this took 279 ms versus 753 ms. For one request the direct paths avoid that work entirely.

With data already on the GPU, WarpDB took 0.547 and 0.226 ms versus 8.122 and 5.739 ms for cuDF. These [prepared timings](reports/market/README.md#timing-and-correctness) exclude the cost of building each layout. Use the one-off comparison above when starting with a new day of data.

**Data source** · [Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) · [File format](https://github.com/binance/binance-public-data#trades) · [24 archive checksums](bench/engines/market_archives.py). We converted exchange records to exact fixed-point units and aggregated turnover by pair. Data derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).

## Run locally

Use CMake 3.25+, Make, Clang or GCC with C++23 and 128-bit integer support, and Python 3.12. The CPU build requires no CUDA toolkit.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt numpy==2.2.6
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
.venv/bin/python tools/sql.py --sql-file queries/turnover.sql --explain
```

The small fixture returns portfolios 7 and 9 with turnover of 940 and 540. Rebuild the benchmark inputs and verify the published answers with single-threaded DuckDB.

```sh
.venv/bin/python -m bench.engines.verify reports/grouped
.venv/bin/python -m bench.engines.verify_teams reports/symbols
for run in hosts blocks certified holdout depth local price_local prices; do
    .venv/bin/python -m bench.engines.host_evidence "reports/$run"
done
```

To verify the historical results, download and check the pinned archives, then recompute both days locally. This command caches the ZIP files under `build/market/`.

```sh
.venv/bin/python -m bench.engines.market_evidence reports/market
.venv/bin/python -m bench.engines.once_evidence reports/once
.venv/bin/python -m bench.engines.once_evidence reports/overlap
```

## Reproduce the GPU measurements

Regenerate the [Matplotlib plots](bench/engines/figures.py) from the saved results locally.

```sh
.venv/bin/python -m pip install -r requirements-plots.txt
.venv/bin/python -m bench.engines.fast_report reports/grouped
.venv/bin/python -m bench.engines.market_report reports/market
.venv/bin/python -m bench.engines.once_report reports/once
.venv/bin/python -m bench.engines.once_report reports/overlap
.venv/bin/python -m bench.engines.team_report reports/symbols
.venv/bin/python -m bench.engines.host_report reports/hosts
for run in blocks certified holdout; do
    .venv/bin/python -m bench.engines.block_report "reports/$run"
done
.venv/bin/python -m bench.engines.depth_report reports/depth
for run in local price_local prices; do
    .venv/bin/python -m bench.engines.window_report "reports/$run"
done
```

For fresh measurements, use a clean checkout and an authenticated Modal account. These commands incur charges and require new output directories. The synthetic engine comparison requests one T4. Each historical comparison requests one A10 and downloads the pinned archives on the worker. The scaling suite requests eight GPUs on a single host and records the actual model. The multi-host runs request A10 candidates in US West and release unused workers before building. Check the recorded host count in each manifest.

```sh
.venv/bin/python -m pip install -r requirements-modal.txt -r requirements-plots.txt
.venv/bin/modal run -m tools.modal_perf --suite grouped --output /tmp/warpdb-grouped
.venv/bin/modal run -m tools.modal_perf --suite market --output /tmp/warpdb-market
.venv/bin/modal run -m tools.modal_perf --suite once --output /tmp/warpdb-once
.venv/bin/modal run -m tools.modal_perf --suite symbols --output /tmp/warpdb-symbols
.venv/bin/modal run -m tools.modal_hosts --hosts 4 --candidates 8 --output /tmp/warpdb-hosts
.venv/bin/modal run -m tools.modal_hosts --blocks --hosts 8 --candidates 10 --output /tmp/warpdb-blocks
.venv/bin/modal run -m tools.modal_hosts --blocks --holdout --hosts 8 --candidates 9 --output /tmp/warpdb-holdout
.venv/bin/modal run -m tools.modal_hosts --blocks --holdout --sweep --hosts 8 --candidates 10 --output /tmp/warpdb-depth
.venv/bin/modal run -m tools.modal_hosts --window --hosts 1 --output /tmp/warpdb-local
.venv/bin/modal run -m tools.modal_hosts --prices --holdout --hosts 1 --output /tmp/warpdb-price-local
.venv/bin/modal run -m tools.modal_hosts --prices --holdout --hosts 8 --candidates 9 --output /tmp/warpdb-prices
```

See the [workload parameters](docs/decisions/015-engine-comparison.md) for the input distributions, the [profiling guide](SPEC.md#profiling) for phase timing and CUPTI capture, and the [exchange checks](SPEC.md#gpu-exchange-checks) for multi-host execution.
