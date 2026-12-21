# WarpDB

WarpDB is a C++23 and CUDA columnar query engine for filtering, joining and aggregating data on NVIDIA GPUs. It runs the same join with direct CUDA launches, CUDA Graph replay or persistent workers. A CPU reference checks exact answers, including duplicate matches and ties.

[Specification](SPEC.md) · [Engine benchmarks](reports/grouped/README.md) · [GPU scaling](reports/symbols/README.md) · [Multi-host scaling](reports/holdout/README.md) · [Scheduling experiments](reports/e2/README.md) · [GPU timeline](reports/instrumented/README.md)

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

The [multi-host benchmark](reports/holdout/README.md) splits **201,326,592 trades** across eight Linux hosts in one Modal region, each with one A10. The chart compares single queries and batches of eight separately against the faster matching one-host implementation. Every query scans all eight trade blocks and returns the ten highest-turnover portfolios.

With full packed replies, eight hosts reduced pinned latency from **41.85 to 7.48 ms** and raised throughput from **23.9 to 180.2 queries/s**. For resident input, eight hosts handled **1,223.6 queries/s**. Four hosts had slightly lower median resident latency than eight (2.59 vs 2.66 ms).

[Smaller replies](reports/holdout/README.md#effect-of-overlapping-work) send 1,024 local candidates and a bound on all omitted portfolios. If the bound leaves any doubt about the answer, the coordinator reruns the batch with full replies. On the same eight hosts this path achieved **7.22 ms** per pinned request and **181.7 queries/s** in batches. Resident input reached **2.49 ms** and **1,313.2 queries/s**. The candidate budget was chosen on a [separate snapshot](reports/certified/README.md).

Each host has the same symbol labels. The coordinator runs its own shard while peers compute theirs. It receives 4,096 totals and counts per peer over private TCP and ranks the combined results. For batches it reads and merges replies while the GPUs work on subsequent queries. Pinned input crosses the host-to-GPU link every time. Grouped resident input stays on the GPU.

The timer includes dispatch, transfers during execution, authentication and final ranking. It excludes data generation, initial distribution, connection setup and snapshot preparation. These are repeated queries on fixed shards. [Smaller inputs](reports/hosts/README.md) can favor one machine. On 25,165,824 GPU-resident trades, one host took 0.52 ms versus 1.91 ms on four.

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
for run in hosts blocks certified holdout; do
    .venv/bin/python -m bench.engines.host_evidence "reports/$run"
done
```

## Reproduce the GPU measurements

Regenerate the [Matplotlib plots](bench/engines/figures.py) from the saved results locally.

```sh
.venv/bin/python -m pip install -r requirements-plots.txt
.venv/bin/python -m bench.engines.fast_report reports/grouped
.venv/bin/python -m bench.engines.team_report reports/symbols
.venv/bin/python -m bench.engines.host_report reports/hosts
for run in blocks certified holdout; do
    .venv/bin/python -m bench.engines.block_report "reports/$run"
done
```

For fresh measurements, use a clean checkout and an authenticated Modal account. These commands incur charges and require new output directories. The engine comparison requests one T4. The scaling suite requests eight GPUs on a single host and records the actual model. The multi-host runs request A10 candidates in US West and release unused workers before building. Check the recorded host count in each manifest.

```sh
.venv/bin/python -m pip install -r requirements-modal.txt -r requirements-plots.txt
.venv/bin/modal run -m tools.modal_perf --suite grouped --output /tmp/warpdb-grouped
.venv/bin/modal run -m tools.modal_perf --suite symbols --output /tmp/warpdb-symbols
.venv/bin/modal run -m tools.modal_hosts --hosts 4 --candidates 8 --output /tmp/warpdb-hosts
.venv/bin/modal run -m tools.modal_hosts --blocks --hosts 8 --candidates 10 --output /tmp/warpdb-blocks
.venv/bin/modal run -m tools.modal_hosts --blocks --holdout --hosts 8 --candidates 9 --output /tmp/warpdb-holdout
```

See the [workload parameters](docs/decisions/015-engine-comparison.md) for the input distributions, the [profiling guide](SPEC.md#profiling) for phase timing and CUPTI capture, and the [exchange checks](SPEC.md#gpu-exchange-checks) for multi-host execution.
