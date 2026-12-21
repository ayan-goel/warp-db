# Time partitions on 201,326,592 trades

[Hardware and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Transfer method](../../docs/decisions/043-window-transfer.md)

Each host uses one NVIDIA A10. Eight blocks with trade seeds 50 through 57 share one label relation. Each query ranks the top ten portfolios for timestamps from 100 through 109. Every timed result matches the combined DuckDB reference.

The pinned baseline uploads per-symbol price deltas. The resident baseline groups trades by symbol. The new layouts partition by time, then symbol. The chart compares direct portfolio updates on time bins (direct) and on [price runs](../../docs/decisions/045-price-runs.md) within time bins (fused). The table also reports the price layout with an intermediate symbol reduction (price). All three read the selected partition only. Price runs keep exact ticks in a separate column that the aligned query can skip.

![Layout speedups for single queries and batch throughput](speedup.png)

Ratios compare each layout with its baseline at the same placement, host count and request size. One host uses the faster median of CPU staging and dense GPU reduction for each layout and request size. Throughput is eight divided by median batch seconds. The clock includes execution through final ranking and excludes setup and initial distribution.

## Matched comparisons

| Hosts | Layout | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pinned-base | 41.8289 | 1.00× | 334.3940 | 23.9 | 1.00× |
| 1 | pinned-direct | 11.6132 | 3.60× | 92.8050 | 86.2 | 3.60× |
| 1 | pinned-price | 7.7792 | 5.38× | 62.0936 | 128.8 | 5.39× |
| 1 | pinned-fused | 7.6031 | 5.50× | 60.7248 | 131.7 | 5.51× |
| 1 | resident-base | 3.6923 | 1.00× | 29.4949 | 271.2 | 1.00× |
| 1 | resident-direct | 0.7367 | 5.01× | 5.7389 | 1,394.0 | 5.14× |
| 1 | resident-price | 0.7422 | 4.98× | 5.7953 | 1,380.4 | 5.09× |
| 1 | resident-fused | 0.6018 | 6.14× | 4.6620 | 1,716.0 | 6.33× |

## Host-to-device traffic

MiB across all eight blocks, including labels. Resident layouts load the entire image once during setup. Pinned layouts copy the full image or the selected time partition on each execution. The figures exclude replies and scratch space. The effective rate divides the uploaded bytes by the complete one-host single-query median, including compute and ranking. It measures useful traffic per second across the query and does not isolate PCIe bandwidth.

| Layout | Image MiB | Setup upload MiB | Upload per execution MiB | Effective GB/s |
|---|---:|---:|---:|---:|
| pinned-base | 966.000 | 0.000 | 966.000 | 24.22 |
| pinned-direct | 537.810 | 0.000 | 270.915 | 24.46 |
| pinned-price | 425.687 | 0.000 | 176.351 | 23.77 |
| pinned-fused | 425.687 | 0.000 | 176.351 | 24.32 |
| resident-base | 1544.000 | 1544.000 | 0.000 | — |
| resident-direct | 537.810 | 537.810 | 0.000 | — |
| resident-price | 425.687 | 425.687 | 0.000 | — |
| resident-fused | 425.687 | 425.687 | 0.000 | — |

## One-host preparation

These estimates use the observed preparation time of the plan with the lower single-query median. Divide additional setup by the saving per query and round up. Estimates exclude common registration, assume an unchanged input and use a single setup observation per plan.

| Layout | Reduction | Setup ms | Estimated queries to recover extra setup |
|---|---|---:|---:|
| pinned-base | cpu | 1,214.8 | — |
| pinned-direct | dense | 3,031.6 | 61 |
| pinned-price | dense | 4,098.2 | 85 |
| pinned-fused | dense | 4,102.3 | 85 |
| resident-base | dense | 1,712.9 | — |
| resident-direct | dense | 3,051.3 | 453 |
| resident-price | dense | 4,058.3 | 796 |
| resident-fused | dense | 4,127.6 | 782 |

## All configurations

Keys give trade count in units of 1,048,576, hosts, layout, reduction and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in ms. The p95 is the 29th sorted sample. Rank is the median slowest local execution interval. Merge covers CPU selection. Setup is the maximum local preparation time. First is the initial timed request after validation.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned-base/cpu/1 | 41.8289 | 41.8997 | 41.8344 | 0.0295 | 41.8031 | 0.0217 | 1214.8405 | 41.8175 |
| 192/1/pinned-base/cpu/8 | 334.3940 | 334.6049 | 334.4117 | 0.0902 | 334.2559 | 0.1382 | 1214.8405 | 334.7804 |
| 192/1/pinned-base/dense/1 | 44.7636 | 45.0241 | 44.7922 | 0.1148 | 44.7308 | 0.0246 | 1214.9914 | 44.7378 |
| 192/1/pinned-base/dense/8 | 357.8725 | 358.1979 | 357.8671 | 0.2367 | 357.7059 | 0.1272 | 1214.9914 | 357.9664 |
| 192/1/pinned-direct/cpu/1 | 12.3295 | 12.4024 | 12.3348 | 0.0332 | 12.3053 | 0.0203 | 3031.5245 | 12.4168 |
| 192/1/pinned-direct/cpu/8 | 98.0837 | 98.1706 | 98.0944 | 0.0537 | 97.9599 | 0.1152 | 3031.5245 | 98.1551 |
| 192/1/pinned-direct/dense/1 | 11.6132 | 11.6249 | 11.6142 | 0.0055 | 11.5902 | 0.0184 | 3031.6479 | 11.6281 |
| 192/1/pinned-direct/dense/8 | 92.8050 | 92.8540 | 92.8077 | 0.0213 | 92.6831 | 0.1160 | 3031.6479 | 92.8055 |
| 192/1/pinned-fused/cpu/1 | 8.2602 | 8.3152 | 8.2667 | 0.0266 | 8.2350 | 0.0198 | 4102.2855 | 8.2627 |
| 192/1/pinned-fused/cpu/8 | 65.6639 | 65.7698 | 65.6768 | 0.0691 | 65.5333 | 0.1176 | 4102.2855 | 65.6634 |
| 192/1/pinned-fused/dense/1 | 7.6031 | 7.6167 | 7.6080 | 0.0232 | 7.5793 | 0.0184 | 4102.3286 | 7.6021 |
| 192/1/pinned-fused/dense/8 | 60.7248 | 60.7600 | 60.7264 | 0.0158 | 60.6030 | 0.1162 | 4102.3286 | 60.7604 |
| 192/1/pinned-price/cpu/1 | 8.0290 | 8.0622 | 8.0275 | 0.0229 | 8.0026 | 0.0202 | 4098.1487 | 8.0959 |
| 192/1/pinned-price/cpu/8 | 63.8710 | 63.9390 | 63.8702 | 0.0405 | 63.7461 | 0.1176 | 4098.1487 | 63.8790 |
| 192/1/pinned-price/dense/1 | 7.7792 | 8.0446 | 7.7976 | 0.0791 | 7.7525 | 0.0202 | 4098.1916 | 7.7861 |
| 192/1/pinned-price/dense/8 | 62.0936 | 62.4842 | 62.1256 | 0.1159 | 61.9666 | 0.1174 | 4098.1916 | 62.1072 |
| 192/1/resident-base/cpu/1 | 3.9949 | 4.0266 | 3.9946 | 0.0201 | 3.9710 | 0.0190 | 1712.8421 | 4.0140 |
| 192/1/resident-base/cpu/8 | 31.5094 | 31.5909 | 31.5181 | 0.0376 | 31.3903 | 0.1157 | 1712.8421 | 31.4882 |
| 192/1/resident-base/dense/1 | 3.6923 | 3.7122 | 3.6947 | 0.0072 | 3.6704 | 0.0176 | 1712.8792 | 3.7192 |
| 192/1/resident-base/dense/8 | 29.4949 | 29.5282 | 29.4959 | 0.0182 | 29.3711 | 0.1159 | 1712.8792 | 29.4637 |
| 192/1/resident-direct/cpu/1 | 0.9795 | 1.0381 | 0.9782 | 0.0332 | 0.9527 | 0.0191 | 3051.2364 | 0.9685 |
| 192/1/resident-direct/cpu/8 | 7.2725 | 7.3427 | 7.2725 | 0.0421 | 7.1547 | 0.1131 | 3051.2364 | 7.3627 |
| 192/1/resident-direct/dense/1 | 0.7367 | 0.7452 | 0.7366 | 0.0058 | 0.7145 | 0.0173 | 3051.2729 | 0.7392 |
| 192/1/resident-direct/dense/8 | 5.7389 | 5.8161 | 5.7467 | 0.0426 | 5.6186 | 0.1148 | 3051.2729 | 5.7362 |
| 192/1/resident-fused/cpu/1 | 0.8301 | 0.8756 | 0.8307 | 0.0259 | 0.8049 | 0.0193 | 4127.5923 | 0.8465 |
| 192/1/resident-fused/cpu/8 | 6.1657 | 6.3437 | 6.1895 | 0.0806 | 6.0416 | 0.1160 | 4127.5923 | 6.1294 |
| 192/1/resident-fused/dense/1 | 0.6018 | 0.6130 | 0.6015 | 0.0069 | 0.5803 | 0.0165 | 4127.6258 | 0.6176 |
| 192/1/resident-fused/dense/8 | 4.6620 | 4.7252 | 4.6825 | 0.0737 | 4.5483 | 0.1105 | 4127.6258 | 4.6683 |
| 192/1/resident-price/cpu/1 | 0.9525 | 0.9998 | 0.9544 | 0.0260 | 0.9282 | 0.0191 | 4058.2653 | 0.9684 |
| 192/1/resident-price/cpu/8 | 7.2404 | 7.5157 | 7.2636 | 0.0866 | 7.1191 | 0.1130 | 4058.2653 | 7.5009 |
| 192/1/resident-price/dense/1 | 0.7422 | 0.7542 | 0.7428 | 0.0063 | 0.7192 | 0.0175 | 4058.3014 | 0.7375 |
| 192/1/resident-price/dense/8 | 5.7953 | 5.9611 | 5.8185 | 0.0883 | 5.6745 | 0.1153 | 4058.3014 | 5.7863 |
