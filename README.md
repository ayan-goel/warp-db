# WarpDB

WarpDB is a planned columnar query engine for studying how GPUs handle uneven join workloads. It will run the same physical plan three ways, using direct CUDA launches, CUDA Graph replay, and a persistent kernel whose thread blocks claim work as they finish.

**Status** · Design only. The [engineering specification](SPEC.md) is the source of truth. There is no build or benchmark result yet.

## The first experiment

Can a GPU redistribute join work fast enough to pay for the extra scheduling and synchronization?

The benchmark joins trades to portfolio labels and sums turnover by portfolio. Each input has 65,536 trades and produces 1,048,576 matches. The experiment varies how many trades account for those matches.

| Distribution | Trades with matches | Matches per matching trade |
| --- | ---: | ---: |
| Uniform | 65,536 | 16 |
| Concentrated | 1,024 | 1,024 |
| Single key | 1 | 1,048,576 |

All three inputs must return the same portfolio totals. The first comparison assigns workers either a fixed number of trades or a fixed number of matching pairs. The second lets persistent workers claim batches of pairs as they finish. This separates the benefit of splitting the work from the cost of scheduling it.

## Roadmap

| Release | Planned work |
| --- | --- |
| R0 | Build the CPU reference and check answers independently with DuckDB. |
| R1 | Run the complete query with conventional CUDA kernels on one GPU. |
| R2 | Compare all three execution modes and publish raw timings, including cases where conventional execution wins. |
| R3 | Add SQL binding, query plans with cost estimates, and processing for inputs larger than GPU memory. |
| R4 | Distribute queries across GPUs and hosts, then test recovery from worker failure. |

The target is C++23 on the host and CUDA C++20 on the device. CPU tests will run locally. GPU testing, profiling, and benchmarking will run on [Modal](docs/decisions/002-modal-gpu-testing.md).

## Project documents

- [Specification](SPEC.md) · Reference query, architecture, experiments, and release criteria
- [Progress](docs/progress.md) · Completed work, verification, and next milestone
- [Decisions](docs/decisions/) · Design choices and their tradeoffs
- [Agent instructions](AGENTS.md) · Workflow, code quality, and testing rules
