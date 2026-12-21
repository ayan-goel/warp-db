# Single-host scaling with NCCL

[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · [Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)

![Scaling relative to one GPU](scaling.png)

One worker with 8 NVIDIA A100-SXM4-80GB GPUs and CUDA Graph replay, using the same prefix of devices at each size. All times are milliseconds. Each GPU receives disjoint trades and replicates the 262,144 labels. The tape targets 50% selectivity and samples 80% of trades from the hottest 1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. Every timed result matches DuckDB. All slots are checked outside timing.

## Strong and weak scaling

Strong speedup divides the one-GPU median by the median at the stated device count. Weak scaling keeps 1,048,576 trades per device. The host clock includes dispatch, pinned uploads where applicable, GPU work, reduction and returning the final ten rows. Resident queries skip input transfers. Setup includes host partitioning, creating the snapshot and any initial communicator construction. It is excluded from timed calls. Grouped is an alternative resident plan with trades laid out by symbol. Both resident plans evaluate every trade and label on every call.

| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 0.3198 | 1.000× | 100.0% | 1.7765 | 1.000× | 100.0% | 0.3198 | +0.0% |
| pinned | 2 | 0.2317 | 1.380× | 69.0% | 1.0318 | 1.722× | 86.1% | 0.3521 | +10.1% |
| pinned | 4 | 0.1992 | 1.605× | 40.1% | 0.6788 | 2.617× | 65.4% | 0.4184 | +30.8% |
| pinned | 8 | 0.2225 | 1.438× | 18.0% | 0.5136 | 3.459× | 43.2% | 0.5136 | +60.6% |
| resident | 1 | 0.1514 | 1.000× | 100.0% | 0.7339 | 1.000× | 100.0% | 0.1514 | +0.0% |
| resident | 2 | 0.1212 | 1.249× | 62.5% | 0.4460 | 1.646× | 82.3% | 0.1723 | +13.8% |
| resident | 4 | 0.1098 | 1.380× | 34.5% | 0.3043 | 2.412× | 60.3% | 0.1959 | +29.4% |
| resident | 8 | 0.1162 | 1.303× | 16.3% | 0.2116 | 3.469× | 43.4% | 0.2116 | +39.7% |
| grouped | 1 | 0.0844 | 1.000× | 100.0% | 0.1311 | 1.000× | 100.0% | 0.0844 | +0.0% |
| grouped | 2 | 0.0881 | 0.959× | 47.9% | 0.1233 | 1.063× | 53.1% | 0.0962 | +13.9% |
| grouped | 4 | 0.0934 | 0.904× | 22.6% | 0.1198 | 1.094× | 27.4% | 0.1108 | +31.2% |
| grouped | 8 | 0.1173 | 0.720× | 9.0% | 0.1265 | 1.037× | 13.0% | 0.1265 | +49.8% |

## Rank submission

Compare local launches with CUDA Graph replay using the same snapshot, buffers and communicator. Setup is shared. Only local work is captured. Both paths perform the same NCCL reduction and rank the combined totals on GPU zero. The scaling table above always uses replay.

| Key | Direct ms | Replay ms | Direct / replay |
|---|---:|---:|---:|
| 1/1/pinned | 0.3432 | 0.3198 | 1.073× |
| 1/1/resident | 0.1548 | 0.1514 | 1.022× |
| 1/1/grouped | 0.0877 | 0.0844 | 1.039× |
| 1/2/pinned | 0.2637 | 0.2317 | 1.138× |
| 1/2/resident | 0.1293 | 0.1212 | 1.067× |
| 1/2/grouped | 0.0999 | 0.0881 | 1.134× |
| 1/4/pinned | 0.2396 | 0.1992 | 1.203× |
| 1/4/resident | 0.1308 | 0.1098 | 1.191× |
| 1/4/grouped | 0.1240 | 0.0934 | 1.327× |
| 1/8/pinned | 0.3090 | 0.2225 | 1.389× |
| 1/8/resident | 0.1617 | 0.1162 | 1.391× |
| 1/8/grouped | 0.1781 | 0.1173 | 1.518× |
| 2/2/pinned | 0.3932 | 0.3521 | 1.117× |
| 2/2/resident | 0.1779 | 0.1723 | 1.033× |
| 2/2/grouped | 0.1082 | 0.0962 | 1.125× |
| 4/4/pinned | 0.4924 | 0.4184 | 1.177× |
| 4/4/resident | 0.2144 | 0.1959 | 1.095× |
| 4/4/grouped | 0.1403 | 0.1108 | 1.266× |
| 8/1/pinned | 1.9108 | 1.7765 | 1.076× |
| 8/1/resident | 0.7365 | 0.7339 | 1.004× |
| 8/1/grouped | 0.1355 | 0.1311 | 1.034× |
| 8/2/pinned | 1.1624 | 1.0318 | 1.127× |
| 8/2/resident | 0.4532 | 0.4460 | 1.016× |
| 8/2/grouped | 0.1355 | 0.1233 | 1.099× |
| 8/4/pinned | 0.8078 | 0.6788 | 1.190× |
| 8/4/resident | 0.3237 | 0.3043 | 1.064× |
| 8/4/grouped | 0.1513 | 0.1198 | 1.263× |
| 8/8/pinned | 0.6868 | 0.5136 | 1.337× |
| 8/8/resident | 0.2542 | 0.2116 | 1.202× |
| 8/8/grouped | 0.1865 | 0.1265 | 1.475× |

## Prior coordinator on the same allocation

The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first in a separate process on the same worker. These changes include layout, local scheduling, reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.

| Placement | GPUs | Process pipes ms | Device path ms | Speedup |
|---|---:|---:|---:|---:|
| pinned | 1 | 1.9279 | 0.3198 | 6.03× |
| pinned | 2 | 1.4671 | 0.2317 | 6.33× |
| resident | 1 | 0.8433 | 0.1514 | 5.57× |
| resident | 2 | 0.9429 | 0.1212 | 7.78× |

## Per-configuration statistics

Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered sample. Slowest is the median over five separate event measurements of the maximum rank time before reduction. These measurements do not establish inter-host scaling.

| Key | Median | p95 | Mean | SD | Slowest | First | Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned | 0.3198 | 0.3356 | 0.3202 | 0.0064 | 0.2794 | 0.3373 | 383.9627 |
| 1/1/direct-pinned | 0.3432 | 0.3490 | 0.3435 | 0.0043 | 0.3013 | 0.3663 | 383.9627 |
| 1/1/resident | 0.1514 | 0.1537 | 0.1510 | 0.0024 | 0.1185 | 0.1828 | 13.4481 |
| 1/1/direct-resident | 0.1548 | 0.1573 | 0.1536 | 0.0034 | 0.1135 | 0.1861 | 13.4481 |
| 1/1/grouped | 0.0844 | 0.0855 | 0.0829 | 0.0035 | 0.0438 | 0.0999 | 15.7373 |
| 1/1/direct-grouped | 0.0877 | 0.0912 | 0.0865 | 0.0034 | 0.0415 | 0.1008 | 15.7373 |
| 1/2/pinned | 0.2317 | 0.2416 | 0.2329 | 0.0050 | 0.1669 | 0.2487 | 586.2054 |
| 1/2/direct-pinned | 0.2637 | 0.2730 | 0.2640 | 0.0055 | 0.1905 | 0.2793 | 586.2054 |
| 1/2/resident | 0.1212 | 0.1363 | 0.1241 | 0.0061 | 0.0768 | 0.1465 | 13.1610 |
| 1/2/direct-resident | 0.1293 | 0.1397 | 0.1309 | 0.0054 | 0.0799 | 0.1574 | 13.1610 |
| 1/2/grouped | 0.0881 | 0.0950 | 0.0898 | 0.0039 | 0.0373 | 0.1174 | 17.8604 |
| 1/2/direct-grouped | 0.0999 | 0.1091 | 0.1014 | 0.0043 | 0.0399 | 59.6270 | 17.8604 |
| 1/4/pinned | 0.1992 | 0.2060 | 0.1986 | 0.0051 | 0.1167 | 0.2318 | 607.4393 |
| 1/4/direct-pinned | 0.2396 | 0.2467 | 0.2404 | 0.0044 | 0.1290 | 0.2665 | 607.4393 |
| 1/4/resident | 0.1098 | 0.1134 | 0.1098 | 0.0021 | 0.0471 | 0.1399 | 24.0988 |
| 1/4/direct-resident | 0.1308 | 0.1343 | 0.1303 | 0.0040 | 0.0502 | 0.1374 | 24.0988 |
| 1/4/grouped | 0.0934 | 0.0976 | 0.0936 | 0.0021 | 0.0320 | 96.8090 | 25.6669 |
| 1/4/direct-grouped | 0.1240 | 0.1321 | 0.1237 | 0.0052 | 0.0348 | 0.1393 | 25.6669 |
| 1/8/pinned | 0.2225 | 0.2291 | 0.2223 | 0.0053 | 0.0870 | 0.2872 | 1710.3379 |
| 1/8/direct-pinned | 0.3090 | 0.3195 | 0.3091 | 0.0065 | 0.0983 | 0.3821 | 1710.3379 |
| 1/8/resident | 0.1162 | 0.1251 | 0.1170 | 0.0039 | 0.0334 | 0.2821 | 33.0658 |
| 1/8/direct-resident | 0.1617 | 0.1828 | 0.1644 | 0.0122 | 0.0338 | 0.2166 | 33.0658 |
| 1/8/grouped | 0.1173 | 0.1241 | 0.1173 | 0.0035 | 0.0285 | 0.2000 | 48.2665 |
| 1/8/direct-grouped | 0.1781 | 0.2007 | 0.1815 | 0.0103 | 0.0287 | 2992.9566 | 48.2665 |
| 2/2/pinned | 0.3521 | 0.3642 | 0.3519 | 0.0052 | 0.2836 | 0.3796 | 40.7657 |
| 2/2/direct-pinned | 0.3932 | 0.4017 | 0.3947 | 0.0044 | 0.3092 | 0.4139 | 40.7657 |
| 2/2/resident | 0.1723 | 0.1945 | 0.1730 | 0.0121 | 0.1341 | 0.2094 | 28.5452 |
| 2/2/direct-resident | 0.1779 | 0.1956 | 0.1800 | 0.0094 | 0.1362 | 0.2100 | 28.5452 |
| 2/2/grouped | 0.0962 | 0.1036 | 0.0978 | 0.0048 | 0.0438 | 0.1252 | 35.8747 |
| 2/2/direct-grouped | 0.1082 | 0.1168 | 0.1092 | 0.0051 | 0.0471 | 0.1359 | 35.8747 |
| 4/4/pinned | 0.4184 | 0.4415 | 0.4204 | 0.0107 | 0.3082 | 0.4753 | 66.9507 |
| 4/4/direct-pinned | 0.4924 | 0.5017 | 0.4929 | 0.0054 | 0.3246 | 0.5354 | 66.9507 |
| 4/4/resident | 0.1959 | 0.1992 | 0.1957 | 0.0016 | 0.1341 | 0.2264 | 54.0296 |
| 4/4/direct-resident | 0.2144 | 0.2233 | 0.2156 | 0.0042 | 0.1382 | 0.2554 | 54.0296 |
| 4/4/grouped | 0.1108 | 0.1160 | 0.1115 | 0.0028 | 0.0444 | 0.1465 | 72.8454 |
| 4/4/direct-grouped | 0.1403 | 0.1501 | 0.1414 | 0.0036 | 0.0481 | 0.1664 | 72.8454 |
| 8/1/pinned | 1.7765 | 1.7936 | 1.7799 | 0.0065 | 1.7361 | 1.8292 | 138.8074 |
| 8/1/direct-pinned | 1.9108 | 1.9320 | 1.9129 | 0.0091 | 1.8684 | 1.9617 | 138.8074 |
| 8/1/resident | 0.7339 | 0.7362 | 0.7338 | 0.0020 | 0.7037 | 1.0395 | 129.7985 |
| 8/1/direct-resident | 0.7365 | 0.7408 | 0.7365 | 0.0028 | 0.6996 | 0.9160 | 129.7985 |
| 8/1/grouped | 0.1311 | 0.1357 | 0.1299 | 0.0043 | 0.0969 | 0.1517 | 182.9631 |
| 8/1/direct-grouped | 0.1355 | 0.1427 | 0.1351 | 0.0049 | 0.0924 | 0.1591 | 182.9631 |
| 8/2/pinned | 1.0318 | 1.0472 | 1.0331 | 0.0081 | 0.9380 | 1.1046 | 139.8146 |
| 8/2/direct-pinned | 1.1624 | 1.1820 | 1.1626 | 0.0109 | 1.0189 | 1.2059 | 139.8146 |
| 8/2/resident | 0.4460 | 0.5106 | 0.4508 | 0.0326 | 0.4516 | 0.5262 | 132.5949 |
| 8/2/direct-resident | 0.4532 | 0.5169 | 0.4558 | 0.0310 | 0.4547 | 0.5373 | 132.5949 |
| 8/2/grouped | 0.1233 | 0.1371 | 0.1260 | 0.0052 | 0.0717 | 0.1440 | 175.9582 |
| 8/2/direct-grouped | 0.1355 | 0.1434 | 0.1363 | 0.0041 | 0.0768 | 0.1543 | 175.9582 |
| 8/4/pinned | 0.6788 | 0.6977 | 0.6809 | 0.0080 | 0.5386 | 0.7331 | 146.2606 |
| 8/4/direct-pinned | 0.8078 | 0.8181 | 0.8082 | 0.0048 | 0.5714 | 0.8385 | 146.2606 |
| 8/4/resident | 0.3043 | 0.3134 | 0.3054 | 0.0040 | 0.2417 | 0.3351 | 142.6209 |
| 8/4/direct-resident | 0.3237 | 0.3317 | 0.3246 | 0.0040 | 0.2458 | 0.3417 | 142.6209 |
| 8/4/grouped | 0.1198 | 0.1277 | 0.1201 | 0.0061 | 0.0512 | 0.1461 | 177.4428 |
| 8/4/direct-grouped | 0.1513 | 0.1591 | 0.1501 | 0.0070 | 0.0563 | 0.1634 | 177.4428 |
| 8/8/pinned | 0.5136 | 0.5315 | 0.5151 | 0.0102 | 0.3072 | 1.1971 | 132.4670 |
| 8/8/direct-pinned | 0.6868 | 0.7016 | 0.6875 | 0.0068 | 0.3246 | 0.8054 | 132.4670 |
| 8/8/resident | 0.2116 | 0.2178 | 0.2115 | 0.0041 | 0.1352 | 0.2559 | 107.5829 |
| 8/8/direct-resident | 0.2542 | 0.2664 | 0.2537 | 0.0064 | 0.1382 | 0.3002 | 107.5829 |
| 8/8/grouped | 0.1265 | 0.1307 | 0.1256 | 0.0042 | 0.0440 | 0.1980 | 149.0157 |
| 8/8/direct-grouped | 0.1865 | 0.2036 | 0.1860 | 0.0090 | 0.0481 | 0.2205 | 149.0157 |
