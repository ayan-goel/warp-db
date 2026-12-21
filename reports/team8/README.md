# Single-host scaling with NCCL

[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · [Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)

One worker with 8 NVIDIA A100-SXM4-80GB GPUs and CUDA Graph replay, using the same prefix of devices at each size. All times are milliseconds. Each GPU receives disjoint trades and replicates the 262,144 labels. The tape targets 50% selectivity and samples 80% of trades from the hottest 1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. Every timed result matches DuckDB. All slots are checked outside timing.

## Strong and weak scaling

Strong speedup divides the one-GPU median by the median at the stated device count. Weak scaling keeps 1,048,576 trades per device. The host clock includes dispatch, pinned uploads where applicable, GPU work, reduction and returning the final ten rows. Resident queries skip input transfers. Setup includes host partitioning, creating the snapshot and any initial communicator construction. It is excluded from timed calls.

| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 0.3136 | 1.000× | 100.0% | 1.8208 | 1.000× | 100.0% | 0.3136 | +0.0% |
| pinned | 2 | 0.2338 | 1.341× | 67.0% | 1.0675 | 1.706× | 85.3% | 0.3650 | +16.4% |
| pinned | 4 | 0.2089 | 1.501× | 37.5% | 0.7138 | 2.551× | 63.8% | 0.4149 | +32.3% |
| pinned | 8 | 0.2270 | 1.381× | 17.3% | 0.5056 | 3.601× | 45.0% | 0.5056 | +61.2% |
| resident | 1 | 0.1526 | 1.000× | 100.0% | 0.7363 | 1.000× | 100.0% | 0.1526 | +0.0% |
| resident | 2 | 0.1320 | 1.156× | 57.8% | 0.4159 | 1.770× | 88.5% | 0.1896 | +24.3% |
| resident | 4 | 0.1097 | 1.391× | 34.8% | 0.2997 | 2.457× | 61.4% | 0.1991 | +30.5% |
| resident | 8 | 0.1226 | 1.245× | 15.6% | 0.2131 | 3.456× | 43.2% | 0.2131 | +39.6% |

## Rank submission

Compare local launches with CUDA Graph replay using the same snapshot, buffers and communicator. Setup is shared. Only local work is captured. Both paths perform the same NCCL reduction and rank the combined totals on GPU zero. The scaling table above always uses replay.

| Key | Direct ms | Replay ms | Direct / replay |
|---|---:|---:|---:|
| 1/1/pinned | 0.3369 | 0.3136 | 1.075× |
| 1/1/resident | 0.1515 | 0.1526 | 0.993× |
| 1/2/pinned | 0.2724 | 0.2338 | 1.165× |
| 1/2/resident | 0.1441 | 0.1320 | 1.092× |
| 1/4/pinned | 0.2549 | 0.2089 | 1.221× |
| 1/4/resident | 0.1336 | 0.1097 | 1.218× |
| 1/8/pinned | 0.3196 | 0.2270 | 1.408× |
| 1/8/resident | 0.1696 | 0.1226 | 1.383× |
| 2/2/pinned | 0.4140 | 0.3650 | 1.134× |
| 2/2/resident | 0.1952 | 0.1896 | 1.029× |
| 4/4/pinned | 0.5089 | 0.4149 | 1.227× |
| 4/4/resident | 0.2210 | 0.1991 | 1.110× |
| 8/1/pinned | 1.9566 | 1.8208 | 1.075× |
| 8/1/resident | 0.7393 | 0.7363 | 1.004× |
| 8/2/pinned | 1.2114 | 1.0675 | 1.135× |
| 8/2/resident | 0.4192 | 0.4159 | 1.008× |
| 8/4/pinned | 0.8629 | 0.7138 | 1.209× |
| 8/4/resident | 0.3077 | 0.2997 | 1.027× |
| 8/8/pinned | 0.6923 | 0.5056 | 1.369× |
| 8/8/resident | 0.2610 | 0.2131 | 1.225× |

## Prior coordinator on the same allocation

The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first in a separate process on the same worker. These changes include layout, local scheduling, reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.

| Placement | GPUs | Process pipes ms | Device path ms | Speedup |
|---|---:|---:|---:|---:|
| pinned | 1 | 1.8909 | 0.3136 | 6.03× |
| pinned | 2 | 1.4765 | 0.2338 | 6.31× |
| resident | 1 | 0.8347 | 0.1526 | 5.47× |
| resident | 2 | 0.8968 | 0.1320 | 6.79× |

## Per-configuration statistics

Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered sample. Slowest is the median over five separate event measurements of the maximum rank time before reduction. These measurements do not establish inter-host scaling.

| Key | Median | p95 | Mean | SD | Slowest | First | Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned | 0.3136 | 0.3175 | 0.3131 | 0.0040 | 0.2820 | 0.3357 | 331.5623 |
| 1/1/direct-pinned | 0.3369 | 0.3426 | 0.3372 | 0.0032 | 0.3076 | 0.3593 | 331.5623 |
| 1/1/resident | 0.1526 | 0.1542 | 0.1515 | 0.0027 | 0.1446 | 0.1881 | 12.3831 |
| 1/1/direct-resident | 0.1515 | 0.1560 | 0.1523 | 0.0022 | 0.1410 | 0.2203 | 12.3831 |
| 1/2/pinned | 0.2338 | 0.2427 | 0.2357 | 0.0051 | 0.1769 | 0.2779 | 568.8627 |
| 1/2/direct-pinned | 0.2724 | 0.2766 | 0.2711 | 0.0042 | 0.1884 | 0.3008 | 568.8627 |
| 1/2/resident | 0.1320 | 0.1362 | 0.1301 | 0.0047 | 0.0802 | 0.1491 | 13.0495 |
| 1/2/direct-resident | 0.1441 | 0.1473 | 0.1414 | 0.0051 | 0.0829 | 0.1546 | 13.0495 |
| 1/4/pinned | 0.2089 | 0.2182 | 0.2087 | 0.0051 | 0.1167 | 0.2456 | 597.6412 |
| 1/4/direct-pinned | 0.2549 | 0.2594 | 0.2544 | 0.0040 | 0.1258 | 122.8597 | 597.6412 |
| 1/4/resident | 0.1097 | 0.1181 | 0.1108 | 0.0037 | 0.0471 | 0.1674 | 30.4761 |
| 1/4/direct-resident | 0.1336 | 0.1415 | 0.1352 | 0.0041 | 0.0512 | 0.2005 | 30.4761 |
| 1/8/pinned | 0.2270 | 0.2403 | 0.2271 | 0.0065 | 0.0873 | 0.3498 | 1830.3456 |
| 1/8/direct-pinned | 0.3196 | 0.3311 | 0.3198 | 0.0078 | 0.0983 | 0.3825 | 1830.3456 |
| 1/8/resident | 0.1226 | 0.1276 | 0.1227 | 0.0032 | 0.0322 | 0.1869 | 32.7495 |
| 1/8/direct-resident | 0.1696 | 0.1872 | 0.1714 | 0.0063 | 0.0380 | 0.1956 | 32.7495 |
| 2/2/pinned | 0.3650 | 0.3750 | 0.3664 | 0.0059 | 0.2918 | 0.3943 | 40.2088 |
| 2/2/direct-pinned | 0.4140 | 0.4275 | 0.4146 | 0.0057 | 0.3155 | 0.4324 | 40.2088 |
| 2/2/resident | 0.1896 | 0.1938 | 0.1858 | 0.0080 | 0.1341 | 0.2105 | 26.9113 |
| 2/2/direct-resident | 0.1952 | 0.2047 | 0.1940 | 0.0084 | 0.1372 | 0.2098 | 26.9113 |
| 4/4/pinned | 0.4149 | 0.4290 | 0.4163 | 0.0067 | 0.2857 | 0.4846 | 66.7400 |
| 4/4/direct-pinned | 0.5089 | 0.5202 | 0.5097 | 0.0051 | 0.3103 | 0.5680 | 66.7400 |
| 4/4/resident | 0.1991 | 0.2037 | 0.1991 | 0.0026 | 0.1341 | 0.2350 | 55.1906 |
| 4/4/direct-resident | 0.2210 | 0.2292 | 0.2217 | 0.0033 | 0.1382 | 0.2595 | 55.1906 |
| 8/1/pinned | 1.8208 | 1.8399 | 1.8243 | 0.0086 | 1.8062 | 1.9099 | 134.8102 |
| 8/1/direct-pinned | 1.9566 | 1.9689 | 1.9578 | 0.0063 | 1.9471 | 2.0287 | 134.8102 |
| 8/1/resident | 0.7363 | 0.7387 | 0.7359 | 0.0024 | 0.8710 | 0.9187 | 132.9388 |
| 8/1/direct-resident | 0.7393 | 0.7426 | 0.7388 | 0.0031 | 0.8715 | 0.9204 | 132.9388 |
| 8/2/pinned | 1.0675 | 1.0743 | 1.0651 | 0.0079 | 0.9510 | 1.1472 | 136.7399 |
| 8/2/direct-pinned | 1.2114 | 1.2308 | 1.2110 | 0.0109 | 1.0239 | 1.2251 | 136.7399 |
| 8/2/resident | 0.4159 | 0.4190 | 0.4147 | 0.0033 | 0.4538 | 57.3287 | 132.5004 |
| 8/2/direct-resident | 0.4192 | 0.4219 | 0.4183 | 0.0030 | 0.4569 | 0.5219 | 132.5004 |
| 8/4/pinned | 0.7138 | 0.7233 | 0.7145 | 0.0055 | 0.5377 | 0.7989 | 114.1011 |
| 8/4/direct-pinned | 0.8629 | 0.8772 | 0.8629 | 0.0068 | 0.5674 | 0.8914 | 114.1011 |
| 8/4/resident | 0.2997 | 0.3054 | 0.2915 | 0.0132 | 0.2436 | 0.3252 | 96.9874 |
| 8/4/direct-resident | 0.3077 | 0.3169 | 0.3014 | 0.0136 | 0.2447 | 0.3171 | 96.9874 |
| 8/8/pinned | 0.5056 | 0.5212 | 0.5066 | 0.0074 | 0.3072 | 2605.6242 | 113.4880 |
| 8/8/direct-pinned | 0.6923 | 0.7071 | 0.6919 | 0.0079 | 0.3236 | 0.7567 | 113.4880 |
| 8/8/resident | 0.2131 | 0.2197 | 0.2132 | 0.0035 | 0.1352 | 0.2506 | 108.0775 |
| 8/8/direct-resident | 0.2610 | 0.2686 | 0.2611 | 0.0045 | 0.1382 | 0.3036 | 108.0775 |
