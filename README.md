# WarpDB

WarpDB is a columnar query engine for studying how GPUs handle uneven join workloads. It runs the reference join expansion three ways, using direct CUDA launches, CUDA Graph replay, and a persistent kernel whose thread blocks claim work as they finish.

**Status** · The [CPU reference](SPEC.md#cpu-commands) and [six CUDA expansion configurations](SPEC.md#gpu-query-commands) agree on the reference and skew workloads. [The profiler](reports/instrumented/README.md) captured all seven phases and 62 CUPTI activities on Modal. Nsight is deferred until before final release. [SPEC.md](SPEC.md) is the source of truth.

## Run the CPU reference

Use CMake 3.25+, Make, a C++23 compiler with 128-bit integer support (Clang or GCC), and Python 3.11+ for the DuckDB tests. No CUDA toolkit is needed.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
./build/cpu/query --fixture trades-small
```

The [reference query](queries/turnover.sql) returns two portfolios. The repeated label counts twice for portfolio 7.

| Portfolio | Turnover | Matches |
| ---: | ---: | ---: |
| 7 | 940 | 4 |
| 9 | 540 | 2 |

## Run SQL and inspect the plan

```sh
.venv/bin/python tools/sql.py --sql-file queries/turnover.sql --explain
.venv/bin/python -m cluster local --engine build/cpu/rank_engine --exchange shuffle --inject-failure
```

The SQL frontend accepts the reference shape with different aliases, timestamps and limits. Use `--explain json` for the plan, estimates, observed counts and rows. The [streaming GPU run](reports/streaming.json) processed 10 MiB of input with an 8 MiB arena. The second command rehearses the two-rank retry over CPU loopback.

The [two-GPU checks](reports/dual/README.md) passed all 16 combinations of input, transport and exchange on paired T4s. The [two-host test](reports/recovery/README.md) recovered from an injected worker exit on separate T4 and A10 hosts using a private Modal queue. Both ranks restarted and the coordinator published one answer. See [the launcher instructions](SPEC.md#gpu-exchange-checks) to reproduce the checks.

## The first experiment

Can a GPU redistribute join work fast enough to pay for the extra scheduling and synchronization?

The benchmark joins trades to portfolio labels and sums turnover by portfolio. Each input has 65,536 trades and produces 1,048,576 matches. The experiment varies how many trades account for those matches.

| Distribution | Trades with matches | Matches per matching trade |
| --- | ---: | ---: |
| Uniform | 65,536 | 16 |
| Concentrated | 1,024 | 1,024 |
| Single key | 1 | 1,048,576 |

All three inputs must return the same portfolio totals. The first comparison assigns workers either a fixed number of trades or a fixed number of matching pairs. The second lets persistent workers claim batches of pairs as they finish. This separates the benefit of splitting the work from the cost of scheduling it.

Run a single input on the CPU to check its answer. Omit the seed to keep trades in symbol order.

```sh
./build/cpu/query --fixture join-skew --distribution concentrated --shuffle-seed 42
```

## First GPU check

The full query and replay tests passed on a Modal T4. With the virtual environment above and an authenticated Modal account, the following command sequence requests one T4 and can incur charges.

```sh
.venv/bin/python -m pip install -r requirements-modal.txt
.venv/bin/modal run tools/modal_smoke.py
```

The [launcher](tools/modal_smoke.py) builds the CPU and CUDA targets, runs CTest, then checks bounded cases with Compute Sanitizer.

### First T4 results

With one trade owning all matches, median expansion dropped from 228.71 ms with row assignment to 0.081 ms with fixed output tiles. Persistent workers took 0.082 ms. These [900 verified timings](reports/e1/e1.md) isolate expansion and omit query setup, transfers, and final ordering.

The [complete query comparison](reports/comparison/README.md) includes transfers, graph construction, and a [task-graph backend](docs/decisions/007-task-graph.md) with work stealing. The fastest mode varied across inputs, so dynamic scheduling remains opt-in.

![Median end-to-end query time on one Tesla T4](reports/comparison/latency.svg)

### Where did the time go?

The [instrumented run](reports/instrumented/README.md) records seven phases, arena usage, task counts and a separate persistent-query timeline. Open the chart to inspect individual activity durations.

![GPU activity on the concentrated input](reports/instrumented/timeline.svg)

## Release scope

| Release | Scope |
| --- | --- |
| R0 | Build the CPU reference and check answers independently with DuckDB. |
| R1 | Run the complete query with conventional CUDA kernels on one GPU. |
| R2 | Compare all three execution modes and publish raw timings, including cases where conventional execution wins. |
| R3 | Add SQL binding, query plans with cost estimates, and processing for inputs larger than GPU memory. |
| R4 | Distribute queries across GPUs and hosts, then test recovery from worker failure. |

The target is C++23 on the host and CUDA C++20 on the device. CPU tests run locally. GPU testing, profiling, and benchmarking run on [Modal](docs/decisions/002-modal-gpu-testing.md).

## Project documents

- [Specification](SPEC.md) · Reference query, architecture, experiments, and release criteria
- [Progress](docs/progress.md) · Completed work, verification, and next milestone
- [Decisions](docs/decisions/) · Design choices and their tradeoffs
- [Agent instructions](AGENTS.md) · Workflow, code quality, and testing rules
