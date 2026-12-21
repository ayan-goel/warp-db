# Single-host scaling with NCCL

[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · [Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)

One worker with 8 NVIDIA A100-SXM4-80GB GPUs and direct CUDA launches, using the same prefix of devices at each size. All times are milliseconds. Each GPU receives disjoint trades and replicates the 262,144 labels. The tape targets 50% selectivity and samples 80% of trades from the hottest 1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. Every timed result matches DuckDB. All slots are checked outside timing.

## Strong and weak scaling

Strong speedup divides the one-GPU median by the median at the stated device count. Weak scaling keeps 1,048,576 trades per device. The host clock includes dispatch, pinned uploads where applicable, GPU work, reduction and returning the final ten rows. Resident queries skip input transfers. Setup includes host partitioning, creating the snapshot and any initial communicator construction. It is excluded from timed calls.

| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 0.4715 | 1.000× | 100.0% | 2.9284 | 1.000× | 100.0% | 0.4715 | +0.0% |
| pinned | 2 | 0.3284 | 1.436× | 71.8% | 1.6619 | 1.762× | 88.1% | 0.5197 | +10.2% |
| pinned | 4 | 0.2740 | 1.721× | 43.0% | 1.0829 | 2.704× | 67.6% | 0.6298 | +33.6% |
| pinned | 8 | 0.3044 | 1.549× | 19.4% | 0.7496 | 3.907× | 48.8% | 0.7496 | +59.0% |
| resident | 1 | 0.1536 | 1.000× | 100.0% | 0.4882 | 1.000× | 100.0% | 0.1536 | +0.0% |
| resident | 2 | 0.1380 | 1.113× | 55.7% | 0.4821 | 1.013× | 50.6% | 0.1848 | +20.3% |
| resident | 4 | 0.1256 | 1.223× | 30.6% | 0.2503 | 1.951× | 48.8% | 0.2162 | +40.7% |
| resident | 8 | 0.1510 | 1.017× | 12.7% | 0.2480 | 1.969× | 24.6% | 0.2480 | +61.5% |

## Prior coordinator on the same allocation

The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first in a separate process on the same worker. These changes include layout, local scheduling, reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.

| Placement | GPUs | Process pipes ms | Device path ms | Speedup |
|---|---:|---:|---:|---:|
| pinned | 1 | 1.9198 | 0.4715 | 4.07× |
| pinned | 2 | 1.4704 | 0.3284 | 4.48× |
| resident | 1 | 0.8471 | 0.1536 | 5.52× |
| resident | 2 | 0.9303 | 0.1380 | 6.74× |

## Per-configuration statistics

Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered sample. Slowest is the median over five separate event measurements of the maximum rank time before reduction. These measurements do not establish inter-host scaling.

| Key | Median | p95 | Mean | SD | Slowest | First | Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned | 0.4715 | 0.4936 | 0.4744 | 0.0085 | 0.4464 | 0.4936 | 332.5994 |
| 1/1/resident | 0.1536 | 0.1902 | 0.1600 | 0.0144 | 0.1419 | 0.1920 | 14.2902 |
| 1/2/pinned | 0.3284 | 0.3433 | 0.3287 | 0.0088 | 0.2567 | 0.3593 | 580.7270 |
| 1/2/resident | 0.1380 | 0.1483 | 0.1358 | 0.0096 | 0.0835 | 0.1570 | 12.7994 |
| 1/4/pinned | 0.2740 | 0.2990 | 0.2768 | 0.0131 | 0.1637 | 0.3790 | 649.2282 |
| 1/4/resident | 0.1256 | 0.1395 | 0.1288 | 0.0095 | 0.0522 | 92.5971 | 19.5478 |
| 1/8/pinned | 0.3044 | 0.3313 | 0.3093 | 0.0219 | 0.1289 | 0.3910 | 1744.8903 |
| 1/8/resident | 0.1510 | 0.1642 | 0.1520 | 0.0071 | 0.0358 | 0.2066 | 32.9602 |
| 2/2/pinned | 0.5197 | 0.5312 | 0.5167 | 0.0098 | 0.4329 | 0.5539 | 36.2972 |
| 2/2/resident | 0.1848 | 0.2074 | 0.1854 | 0.0154 | 0.1372 | 0.2202 | 30.7430 |
| 4/4/pinned | 0.6298 | 0.6651 | 0.6402 | 0.0468 | 0.4653 | 0.6842 | 60.5377 |
| 4/4/resident | 0.2162 | 0.2242 | 0.2159 | 0.0048 | 0.1403 | 0.2476 | 54.0982 |
| 8/1/pinned | 2.9284 | 2.9870 | 2.9402 | 0.0354 | 2.9206 | 2.9677 | 122.9122 |
| 8/1/resident | 0.4882 | 0.6055 | 0.5105 | 0.0479 | 0.5596 | 0.6032 | 127.8385 |
| 8/2/pinned | 1.6619 | 1.7154 | 1.6632 | 0.0233 | 1.5213 | 57.3256 | 120.9543 |
| 8/2/resident | 0.4821 | 0.5297 | 0.4744 | 0.0487 | 0.4601 | 0.5315 | 123.7568 |
| 8/4/pinned | 1.0829 | 1.1019 | 1.0864 | 0.0144 | 0.8462 | 1.1431 | 127.7202 |
| 8/4/resident | 0.2503 | 0.3061 | 0.2616 | 0.0235 | 0.2463 | 0.3212 | 131.3301 |
| 8/8/pinned | 0.7496 | 0.7766 | 0.7535 | 0.0125 | 0.4710 | 0.9178 | 104.2752 |
| 8/8/resident | 0.2480 | 0.2646 | 0.2496 | 0.0110 | 0.1399 | 3066.6858 | 111.5196 |
