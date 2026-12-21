# WarpDB

WarpDB is a C++23 and CUDA columnar query engine for filtering, joining and aggregating data on NVIDIA GPUs. It runs the same join with direct CUDA launches, CUDA Graph replay or persistent workers. A CPU reference checks exact answers, including duplicate matches and ties.

[Specification](SPEC.md) · [Engine benchmarks](reports/compact/README.md) · [Scheduling experiments](reports/e2/README.md) · [GPU timeline](reports/instrumented/README.md)

## WarpDB vs. DuckDB and cuDF

![Median host-to-host latency in milliseconds on seven generated workloads](reports/compact/comparison.svg)

WarpDB had the lowest median on all seven generated workloads in this run. On **1,048,576 trades** at 50% target selectivity, the median was **4.89 ms** for WarpDB, **18.96 ms** for DuckDB and **35.31 ms** for cuDF. WarpDB aggregates by symbol before joining, preserving the contribution of every repeated label.

The closest result was the 4,194,304-row scan. Packing each row into eight bytes cut the upload from 64 to 32 MiB and the median from 11.03 to 5.87 ms. DuckDB took 6.15 ms and had lower p95 latency at 6.51 ms versus 7.23 ms. The gap is small enough to warrant caution given [timing variation across workers](reports/labels/README.md).

### What the timer includes

The benchmark uses one Modal T4 and four CPU cores. DuckDB 2.0.1 uses four threads and prepared SQL. cuDF 25.10 uses Python dataframe operations. WarpDB runs compiled plans on a fixed snapshot with [bounded integer keys](docs/decisions/014-analytics.md). Q6 uses [lossless packing](docs/decisions/020-compact-scan.md) at both sizes. These synthetic integer derivatives have no official TPC-H standing.

- **Host input** · Each timed WarpDB call uploads all projected fields from pinned host memory, computes the result and returns host values. Streams and working memory are reused. Preparing the trade snapshot took 12.58 ms once after registration. Packing and preparing the large scan took 22.03 ms.
- **GPU input** · When the trade columns were already on the GPU, the same query took 0.492 ms after 5.31 ms of setup. These results are separate from the chart.

Generation, registration and setup are excluded from query medians. Five warmups precede 30 shuffled measurements. Trade rows show each competitor's faster tested plan. The [full report](reports/compact/README.md) lists all plans, first calls, p95, setup and resident results. See also the [unpacked comparison](reports/reuse/README.md) and [per-call allocation benchmark](reports/engines/README.md).

## Execution

- **Skewed joins** · Splitting 1,048,576 matches into fixed output tiles cut median expansion from 1.317 ms to 0.078 ms on the [concentrated input](reports/e1/e1.md). Fusing expansion and grouping avoided a 16-byte write per pair. Persistent modes are opt-in. Neither met the [full-query routing thresholds](reports/e2/holdout.md).
- **SQL and streaming** · The SQL frontend accepts the [turnover query](queries/turnover.sql) with configurable aliases, time bounds and limit. The [streaming path](reports/streaming.json) partitions inputs to fit a bounded GPU arena. The order benchmarks use dedicated typed plans.
- **Distributed queries** · Two ranks can broadcast labels or repartition by key over [NCCL or TCP](reports/dual/README.md). The coordinator restarts both ranks against a fixed snapshot after a worker failure and publishes a single [result](reports/recovery/README.md).

## Scaling across two GPUs

With host input, two T4s processed 1,048,576 trades in **3.21 ms** versus **5.18 ms** on one T4, a **1.62× speedup**. With device-resident input, one T4 finished in 0.84 ms and two took 0.88 ms.

The [scaling benchmark](reports/shards/README.md) starts with partitioned trades and replicated labels on one host. Each rank returns all 4,096 portfolio totals directly. Timing includes dispatch, input transfers for the pinned path, process pipes, the final merge and ordering. The [two-host recovery test](reports/recovery/README.md) uses a private queue relay and measures correctness separately.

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

The small fixture returns portfolios 7 and 9 with turnover of 940 and 540. To regenerate all seven benchmark inputs and check the published answers with single-threaded DuckDB, run the offline verifier.

```sh
.venv/bin/python -m bench.engines.verify reports/compact
```

## Reproduce the GPU measurements

Use a clean checkout and an authenticated Modal account. Each command creates a new output directory and incurs GPU charges. The `shards` and `scale` runs request two T4s. The other runs request one each.

```sh
.venv/bin/python -m pip install -r requirements-modal.txt
.venv/bin/modal run -m tools.modal_perf --suite compact --output /tmp/warpdb-compact
.venv/bin/modal run -m tools.modal_perf --suite reuse --output /tmp/warpdb-reuse
.venv/bin/modal run -m tools.modal_perf --suite shards --output /tmp/warpdb-shards
.venv/bin/modal run -m tools.modal_perf --suite engines --output /tmp/warpdb-engines
.venv/bin/modal run -m tools.modal_perf --suite e2 --output /tmp/warpdb-e2
.venv/bin/modal run -m tools.modal_perf --suite scale --output /tmp/warpdb-scale
.venv/bin/modal run -m tools.modal_perf --suite labels --output /tmp/warpdb-labels
```

See the [workload parameters](docs/decisions/015-engine-comparison.md) for the input distributions, the [profiling guide](SPEC.md#profiling) for phase timing and CUPTI capture, and the [exchange checks](SPEC.md#gpu-exchange-checks) for multi-host execution.
