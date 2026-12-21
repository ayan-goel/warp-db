# Single-host scaling with NCCL

[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · [Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)

One worker with 4 Tesla T4 GPUs and direct CUDA launches, using the same prefix of devices at each size. All times are milliseconds. Each GPU receives disjoint trades and replicates the 262,144 labels. The tape targets 50% selectivity and samples 80% of trades from the hottest 1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. Every timed result matches DuckDB. All slots are checked outside timing.

## Strong and weak scaling

Strong speedup divides the one-GPU median by the median at the stated device count. Weak scaling keeps 1,048,576 trades per device. The host clock includes dispatch, pinned uploads where applicable, GPU work, reduction and returning the final ten rows. Resident queries skip input transfers. Setup includes host partitioning, creating the snapshot and any initial communicator construction. It is excluded from timed calls.

| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 1.5969 | 1.000× | 100.0% | 11.0645 | 1.000× | 100.0% | 1.5969 | +0.0% |
| pinned | 2 | 1.0074 | 1.585× | 79.3% | 5.8803 | 1.882× | 94.1% | 1.7067 | +6.9% |
| pinned | 4 | 0.7276 | 2.195× | 54.9% | 3.3164 | 3.336× | 83.4% | 1.8391 | +15.2% |
| resident | 1 | 0.1187 | 1.000× | 100.0% | 0.4281 | 1.000× | 100.0% | 0.1187 | +0.0% |
| resident | 2 | 0.1687 | 0.704× | 35.2% | 0.4029 | 1.063× | 53.1% | 0.2111 | +77.9% |
| resident | 4 | 0.2044 | 0.581× | 14.5% | 0.4374 | 0.979× | 24.5% | 0.3132 | +163.8% |

## Prior coordinator on the same allocation

The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first in a separate process on the same worker. These changes include layout, local scheduling, reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.

| Placement | GPUs | Process pipes ms | Device path ms | Speedup |
|---|---:|---:|---:|---:|
| pinned | 1 | 5.2275 | 1.5969 | 3.27× |
| pinned | 2 | 3.2516 | 1.0074 | 3.23× |
| resident | 1 | 0.8506 | 0.1187 | 7.16× |
| resident | 2 | 0.8796 | 0.1687 | 5.21× |

## Per-configuration statistics

Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered sample. Slowest is the median over five separate event measurements of the maximum rank time before reduction. These measurements do not establish inter-host scaling.

| Key | Median | p95 | Mean | SD | Slowest | First | Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned | 1.5969 | 1.6426 | 1.6022 | 0.0230 | 1.5748 | 1.6835 | 307.2579 |
| 1/1/resident | 0.1187 | 0.1238 | 0.1210 | 0.0157 | 0.1085 | 0.2579 | 19.1034 |
| 1/2/pinned | 1.0074 | 1.0302 | 1.0071 | 0.0160 | 0.9032 | 1.0853 | 723.7939 |
| 1/2/resident | 0.1687 | 0.1942 | 0.1638 | 0.0204 | 0.0924 | 0.2692 | 22.3088 |
| 1/4/pinned | 0.7276 | 0.8596 | 0.7438 | 0.0531 | 0.5553 | 0.7929 | 1451.6224 |
| 1/4/resident | 0.2044 | 0.2195 | 0.2103 | 0.0261 | 0.0700 | 0.3508 | 103.8208 |
| 2/2/pinned | 1.7067 | 1.7564 | 1.7115 | 0.0217 | 1.5904 | 1.8294 | 47.6541 |
| 2/2/resident | 0.2111 | 0.2555 | 0.2056 | 0.0296 | 0.1495 | 53.1262 | 80.0335 |
| 4/4/pinned | 1.8391 | 1.9327 | 1.8570 | 0.0518 | 1.5958 | 1.9200 | 76.5625 |
| 4/4/resident | 0.3132 | 0.3360 | 0.3184 | 0.0271 | 0.1803 | 754.8054 | 74.6080 |
| 8/1/pinned | 11.0645 | 11.1481 | 11.2417 | 0.9370 | 11.0718 | 11.1847 | 199.8027 |
| 8/1/resident | 0.4281 | 0.4524 | 0.4362 | 0.0347 | 0.5798 | 1.0807 | 207.6098 |
| 8/2/pinned | 5.8803 | 5.9412 | 5.8868 | 0.0433 | 5.6811 | 5.9884 | 181.4282 |
| 8/2/resident | 0.4029 | 0.5097 | 0.4056 | 0.0702 | 0.4416 | 0.6843 | 231.9615 |
| 8/4/pinned | 3.3164 | 3.4422 | 3.3281 | 0.0657 | 2.9612 | 3.4141 | 226.1347 |
| 8/4/resident | 0.4374 | 0.4566 | 0.4517 | 0.0734 | 0.3040 | 0.4847 | 184.7218 |
