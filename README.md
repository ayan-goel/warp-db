# WarpDB

WarpDB is a C++23 and CUDA columnar query engine for filtering, joining and aggregating data on NVIDIA GPUs. It runs the same join with direct CUDA launches, CUDA Graph replay or persistent workers. A CPU reference checks exact answers, including duplicate matches and ties.

[Specification](SPEC.md) · [Engine benchmarks](reports/engines/README.md) · [Scheduling experiments](reports/e2/README.md) · [GPU timeline](reports/instrumented/README.md)

## WarpDB vs. DuckDB and cuDF

![Median host-to-host latency in milliseconds on seven generated workloads](reports/engines/comparison.svg)

On **1,048,576 trades** targeting 50% timestamp selectivity, WarpDB took **7.443 ms** at the median, DuckDB took **23.995 ms** and cuDF took **46.343 ms**. Aggregating trades by symbol before joining the portfolio labels cut WarpDB's own median from 16.20 ms to 7.44 ms. Every repeated label still contributes to the answer.

The same WarpDB symbol plan took **13.58 ms** on another T4 allocation in the [duplicate-label experiment](reports/labels/README.md). The chart compares engines on a shared worker. Absolute timings varied across workers.

- **Trade tapes** · WarpDB led all three medians. DuckDB had lower p95 latency on all three, including 27.48 ms versus WarpDB's 34.78 ms on the default tape.
- **Filter and reduction** · DuckDB led at both sizes. With 4,194,304 line items, DuckDB took 6.46 ms versus WarpDB's 15.43 ms.
- **Three-table join** · WarpDB led at 1,048,576 line items. At four times the size, DuckDB and WarpDB were close at 20.69 and 20.97 ms.

### How to read the comparison

The benchmark uses one Modal T4 and four CPU cores. DuckDB 2.0.1 uses four threads and prepared SQL. cuDF 25.10 uses Python dataframe operations. WarpDB runs compiled plans with bounded integer keys. The synthetic order workloads adapt TPC-H Q6 and Q3 to integer arithmetic and generated dates. These measurements have no official TPC-H standing.

Each timer starts with registered host columns and ends with host-readable results. GPU transfers and synchronization count. Input generation, host registration and plan preparation are excluded. Each configuration has five warmups and 30 measured calls in shuffled rounds. The chart selects each engine's faster measured trade plan per input. The [full report](reports/engines/README.md) includes both plans, first calls, p95, resident cuDF timings, exact answers and raw samples.

## Execution

- **Skewed joins** · Splitting 1,048,576 matches into fixed output tiles cut median expansion from 1.317 ms to 0.078 ms on the [concentrated input](reports/e1/e1.md). Fusing expansion and grouping avoided a 16-byte write per pair. Persistent modes are opt-in. Neither met the [full-query routing thresholds](reports/e2/holdout.md).
- **SQL and streaming** · The SQL frontend accepts the [turnover query](queries/turnover.sql) with configurable aliases, time bounds and limit. The [streaming path](reports/streaming.json) partitions inputs to fit a bounded GPU arena. The order benchmarks use dedicated typed plans.
- **Distributed queries** · Two ranks can broadcast labels or repartition by key over [NCCL or TCP](reports/dual/README.md). The coordinator restarts both ranks against a fixed snapshot after a worker failure and publishes a single [result](reports/recovery/README.md).

## Scaling across two GPUs

On one host, two T4s processed 1,048,576 trades in **7.41 ms** versus **9.70 ms** with one T4, a **1.31× speedup**. Doubling the trades to keep work per GPU constant raised the median to 10.00 ms.

The [scaling benchmark](reports/scale-dense/scale.md) starts with partitioned host inputs and includes dispatch, uploads, returning all 4,096 portfolio totals per rank and the final merge. Sending dense arrays cut the two-GPU median from 14.30 ms with Python tuples to 7.41 ms. This coordinated run has a different timing boundary from the single-process engine comparison.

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
.venv/bin/python -m bench.engines.verify reports/engines
```

## Reproduce the GPU measurements

Use a clean checkout and an authenticated Modal account. Each command creates a new output directory and incurs GPU charges. The scaling run requests two T4s. The other runs request one each.

```sh
.venv/bin/python -m pip install -r requirements-modal.txt
.venv/bin/modal run -m tools.modal_perf --suite engines --output /tmp/warpdb-engines
.venv/bin/modal run -m tools.modal_perf --suite e2 --output /tmp/warpdb-e2
.venv/bin/modal run -m tools.modal_perf --suite scale --output /tmp/warpdb-scale
.venv/bin/modal run -m tools.modal_perf --suite labels --output /tmp/warpdb-labels
```

See the [workload parameters](docs/decisions/015-engine-comparison.md) for the input distributions, the [profiling guide](SPEC.md#profiling) for phase timing and CUPTI capture, and the [exchange checks](SPEC.md#gpu-exchange-checks) for multi-host execution.
