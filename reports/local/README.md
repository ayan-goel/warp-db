# Time partitions on 201,326,592 trades

[Hardware and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Transfer method](../../docs/decisions/043-window-transfer.md)

Each host uses one NVIDIA A10. Eight blocks with trade seeds 42 through 49 share one label relation. Each query ranks the top ten portfolios for timestamps from 100 through 109. Every timed result matches the combined DuckDB reference.

The pinned baseline uploads per-symbol price deltas. The resident baseline groups trades by symbol. The new layouts partition by time, then symbol. The chart compares reducing by symbol before joining labels (pruned and window) with adding contributions directly to portfolios (direct). Both read only the selected time partition on the GPU. The full-upload control is measured for single queries on one host only.

![Layout speedups for single queries and batch throughput](speedup.png)

Ratios compare each layout with its baseline at the same placement, host count and request size. One host uses the faster median of CPU staging and dense GPU reduction for each layout and request size. Throughput is eight divided by median batch seconds. The clock includes execution through final ranking and excludes setup and initial distribution.

## Matched comparisons

| Hosts | Layout | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pinned-base | 41.8250 | 1.00× | 334.1451 | 23.9 | 1.00× |
| 1 | pinned-full | 23.2051 | 1.80× | — | — | — |
| 1 | pinned-pruned | 12.0473 | 3.47× | 95.9498 | 83.4 | 3.48× |
| 1 | pinned-direct | 11.6084 | 3.60× | 92.7436 | 86.3 | 3.60× |
| 1 | resident-base | 3.6886 | 1.00× | 29.4426 | 271.7 | 1.00× |
| 1 | resident-window | 0.8112 | 4.55× | 6.3492 | 1,260.0 | 4.64× |
| 1 | resident-direct | 0.7388 | 4.99× | 5.7395 | 1,393.9 | 5.13× |

## Host-to-device traffic

MiB across all eight blocks, including labels. Resident layouts load the entire image once during setup. Pinned layouts copy the full image or the selected time partition on each execution. The figures exclude replies and scratch space. The effective rate divides the uploaded bytes by the complete one-host single-query median, including compute and ranking. It measures useful traffic per second across the query and does not isolate PCIe bandwidth.

| Layout | Image MiB | Setup upload MiB | Upload per execution MiB | Effective GB/s |
|---|---:|---:|---:|---:|
| pinned-base | 966.000 | 0.000 | 966.000 | 24.22 |
| pinned-full | 537.809 | 0.000 | 537.809 | 24.30 |
| pinned-pruned | 537.809 | 0.000 | 270.915 | 23.58 |
| pinned-direct | 537.809 | 0.000 | 270.915 | 24.47 |
| resident-base | 1544.000 | 1544.000 | 0.000 | — |
| resident-window | 537.809 | 537.809 | 0.000 | — |
| resident-direct | 537.809 | 537.809 | 0.000 | — |

## One-host preparation

These estimates use the observed preparation time of the plan with the lower single-query median. Divide additional setup by the saving per query and round up. Estimates exclude common registration, assume an unchanged input and use a single setup observation per plan.

| Layout | Reduction | Setup ms | Estimated queries to recover extra setup |
|---|---|---:|---:|
| pinned-base | cpu | 1,247.1 | — |
| pinned-full | cpu | 3,186.4 | 105 |
| pinned-pruned | cpu | 3,182.1 | 65 |
| pinned-direct | dense | 3,157.1 | 64 |
| resident-base | dense | 1,859.9 | — |
| resident-window | dense | 3,253.7 | 485 |
| resident-direct | dense | 3,212.3 | 459 |

## All configurations

Keys give trade count in units of 1,048,576, hosts, layout, reduction and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in ms. The p95 is the 29th sorted sample. Rank is the median slowest local execution interval. Merge covers CPU selection. Setup is the maximum local preparation time. First is the initial timed request after validation.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned-base/cpu/1 | 41.8250 | 41.9120 | 41.8319 | 0.0430 | 41.7970 | 0.0229 | 1247.1124 | 41.7733 |
| 192/1/pinned-base/cpu/8 | 334.1451 | 334.6770 | 334.2101 | 0.2021 | 334.0094 | 0.1386 | 1247.1124 | 334.2350 |
| 192/1/pinned-base/dense/1 | 44.7238 | 44.7888 | 44.7109 | 0.0532 | 44.6875 | 0.0251 | 1247.2711 | 44.6693 |
| 192/1/pinned-base/dense/8 | 357.7479 | 357.9635 | 357.5712 | 0.3617 | 357.5917 | 0.1486 | 1247.2711 | 357.7337 |
| 192/1/pinned-direct/cpu/1 | 12.3624 | 12.4051 | 12.3576 | 0.0288 | 12.3383 | 0.0205 | 3157.1058 | 12.3252 |
| 192/1/pinned-direct/cpu/8 | 98.3890 | 98.5147 | 98.3955 | 0.0637 | 98.2588 | 0.1195 | 3157.1058 | 98.3956 |
| 192/1/pinned-direct/dense/1 | 11.6084 | 11.6218 | 11.6087 | 0.0064 | 11.5845 | 0.0186 | 3157.1433 | 11.5966 |
| 192/1/pinned-direct/dense/8 | 92.7436 | 92.8519 | 92.7486 | 0.0531 | 92.6105 | 0.1198 | 3157.1433 | 92.7096 |
| 192/1/pinned-full/cpu/1 | 23.2051 | 23.2462 | 23.2125 | 0.0262 | 23.1792 | 0.0209 | 3186.3614 | 23.2143 |
| 192/1/pinned-full/dense/1 | 23.5945 | 23.6227 | 23.5880 | 0.0305 | 23.5673 | 0.0224 | 3186.4097 | 23.6143 |
| 192/1/pinned-pruned/cpu/1 | 12.0473 | 12.1215 | 12.0462 | 0.0398 | 12.0225 | 0.0203 | 3182.1395 | 12.0517 |
| 192/1/pinned-pruned/cpu/8 | 95.9498 | 96.3906 | 95.9728 | 0.2339 | 95.8224 | 0.1235 | 3182.1395 | 95.8671 |
| 192/1/pinned-pruned/dense/1 | 12.0931 | 12.1182 | 12.0898 | 0.0274 | 12.0666 | 0.0222 | 3182.1911 | 12.0921 |
| 192/1/pinned-pruned/dense/8 | 96.2726 | 96.5300 | 96.2795 | 0.1446 | 96.1488 | 0.1221 | 3182.1911 | 96.6477 |
| 192/1/resident-base/cpu/1 | 4.0338 | 4.0897 | 4.0330 | 0.0340 | 4.0099 | 0.0195 | 1859.8471 | 4.0172 |
| 192/1/resident-base/cpu/8 | 31.7312 | 31.8220 | 31.7343 | 0.0541 | 31.6024 | 0.1174 | 1859.8471 | 32.0389 |
| 192/1/resident-base/dense/1 | 3.6886 | 3.6945 | 3.6879 | 0.0048 | 3.6663 | 0.0184 | 1859.8813 | 3.6878 |
| 192/1/resident-base/dense/8 | 29.4426 | 29.4889 | 29.4446 | 0.0219 | 29.3180 | 0.1169 | 1859.8813 | 29.4645 |
| 192/1/resident-direct/cpu/1 | 1.0243 | 1.0686 | 1.0213 | 0.0303 | 1.0007 | 0.0195 | 3211.6900 | 0.9932 |
| 192/1/resident-direct/cpu/8 | 7.5434 | 7.7297 | 7.5606 | 0.0852 | 7.4081 | 0.1192 | 3211.6900 | 7.5874 |
| 192/1/resident-direct/dense/1 | 0.7388 | 0.7454 | 0.7382 | 0.0063 | 0.7155 | 0.0180 | 3212.3268 | 0.7372 |
| 192/1/resident-direct/dense/8 | 5.7395 | 5.7866 | 5.7398 | 0.0256 | 5.6110 | 0.1193 | 3212.3268 | 5.7818 |
| 192/1/resident-window/cpu/1 | 1.1159 | 1.1747 | 1.1143 | 0.0334 | 1.0881 | 0.0198 | 3253.7056 | 1.0975 |
| 192/1/resident-window/cpu/8 | 8.4210 | 8.5715 | 8.4196 | 0.0638 | 8.2900 | 0.1177 | 3253.7056 | 8.4769 |
| 192/1/resident-window/dense/1 | 0.8112 | 0.8254 | 0.8131 | 0.0066 | 0.7892 | 0.0181 | 3253.7391 | 0.8192 |
| 192/1/resident-window/dense/8 | 6.3492 | 6.4087 | 6.3545 | 0.0264 | 6.2251 | 0.1184 | 3253.7391 | 6.3821 |
