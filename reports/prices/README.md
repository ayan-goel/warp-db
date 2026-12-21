# Time partitions on 201,326,592 trades

[Hardware and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Transfer method](../../docs/decisions/043-window-transfer.md)

Each host uses one NVIDIA A10. Eight blocks with trade seeds 50 through 57 share one label relation. Each query ranks the top ten portfolios for timestamps from 100 through 109. Every timed result matches the combined DuckDB reference.

The pinned baseline uploads per-symbol price deltas. The resident baseline groups trades by symbol. The new layouts partition by time, then symbol. The chart compares direct portfolio updates on time bins (direct) and on [price runs](../../docs/decisions/045-price-runs.md) within time bins (fused). The table also reports the price layout with an intermediate symbol reduction (price). All three read the selected partition only. Price runs keep exact ticks in a separate column that the aligned query can skip.

![Layout speedups for single queries and batch throughput](speedup.png)

Ratios compare each layout with its baseline at the same placement, host count and request size. One host uses the faster median of CPU staging and dense GPU reduction for each layout and request size. Throughput is eight divided by median batch seconds. The clock includes execution through final ranking and excludes setup and initial distribution.

The 8-host comparison includes network exchange. It uses certified replies for single queries and overlaps certified replies with execution for batches. If a bound is inconclusive, the timed request repeats with all packed slots. The detailed table includes the packed controls.

## Matched comparisons

| Hosts | Layout | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pinned-base | 41.8198 | 1.00× | 333.9263 | 24.0 | 1.00× |
| 1 | pinned-direct | 11.5963 | 3.61× | 92.7134 | 86.3 | 3.60× |
| 1 | pinned-price | 7.7907 | 5.37× | 62.1673 | 128.7 | 5.37× |
| 1 | pinned-fused | 7.6038 | 5.50× | 60.6625 | 131.9 | 5.50× |
| 1 | resident-base | 3.6982 | 1.00× | 29.4723 | 271.4 | 1.00× |
| 1 | resident-direct | 0.7415 | 4.99× | 5.7390 | 1,394.0 | 5.14× |
| 1 | resident-price | 0.7497 | 4.93× | 5.7969 | 1,380.1 | 5.08× |
| 1 | resident-fused | 0.6110 | 6.05× | 4.6681 | 1,713.8 | 6.31× |
| 8 | pinned-base | 6.8501 | 1.00× | 44.0033 | 181.8 | 1.00× |
| 8 | pinned-direct | 3.4505 | 1.99× | 14.4234 | 554.7 | 3.05× |
| 8 | pinned-price | 2.8342 | 2.42× | 10.0552 | 795.6 | 4.38× |
| 8 | pinned-fused | 2.6017 | 2.63× | 10.1477 | 788.4 | 4.34× |
| 8 | resident-base | 2.0774 | 1.00× | 5.8612 | 1,364.9 | 1.00× |
| 8 | resident-direct | 2.0250 | 1.03× | 3.4934 | 2,290.0 | 1.68× |
| 8 | resident-price | 1.9086 | 1.09× | 3.7018 | 2,161.1 | 1.58× |
| 8 | resident-fused | 1.9598 | 1.06× | 3.5289 | 2,267.0 | 1.66× |

## Host-to-device traffic

MiB across all eight blocks, including labels. Resident layouts load the entire image once during setup. Pinned layouts copy the full image or the selected time partition on each execution. The figures exclude replies and scratch space. The effective rate divides the uploaded bytes by the complete one-host single-query median, including compute and ranking. It measures useful traffic per second across the query and does not isolate PCIe bandwidth.

| Layout | Image MiB | Setup upload MiB | Upload per execution MiB | Effective GB/s |
|---|---:|---:|---:|---:|
| pinned-base | 966.000 | 0.000 | 966.000 | 24.22 |
| pinned-direct | 537.810 | 0.000 | 270.915 | 24.50 |
| pinned-price | 425.687 | 0.000 | 176.351 | 23.74 |
| pinned-fused | 425.687 | 0.000 | 176.351 | 24.32 |
| resident-base | 1544.000 | 1544.000 | 0.000 | — |
| resident-direct | 537.810 | 537.810 | 0.000 | — |
| resident-price | 425.687 | 425.687 | 0.000 | — |
| resident-fused | 425.687 | 425.687 | 0.000 | — |

## One-host preparation

These estimates use the observed preparation time of the plan with the lower single-query median. Divide additional setup by the saving per query and round up. Estimates exclude common registration, assume an unchanged input and use a single setup observation per plan.

| Layout | Reduction | Setup ms | Estimated queries to recover extra setup |
|---|---|---:|---:|
| pinned-base | cpu | 1,215.2 | — |
| pinned-direct | dense | 2,847.5 | 55 |
| pinned-price | dense | 3,950.5 | 81 |
| pinned-fused | dense | 3,960.7 | 81 |
| resident-base | dense | 1,734.9 | — |
| resident-direct | dense | 2,911.2 | 398 |
| resident-price | dense | 3,951.7 | 752 |
| resident-fused | dense | 3,996.3 | 733 |

## Fallbacks

| Key | Repeated requests |
|---|---:|
| 192/8/pinned-base/cert/1 | 0/30 |
| 192/8/pinned-base/stream-cert/8 | 0/30 |
| 192/8/pinned-direct/cert/1 | 0/30 |
| 192/8/pinned-direct/stream-cert/8 | 0/30 |
| 192/8/pinned-fused/cert/1 | 0/30 |
| 192/8/pinned-fused/stream-cert/8 | 0/30 |
| 192/8/pinned-price/cert/1 | 0/30 |
| 192/8/pinned-price/stream-cert/8 | 0/30 |
| 192/8/resident-base/cert/1 | 0/30 |
| 192/8/resident-base/stream-cert/8 | 0/30 |
| 192/8/resident-direct/cert/1 | 0/30 |
| 192/8/resident-direct/stream-cert/8 | 0/30 |
| 192/8/resident-fused/cert/1 | 0/30 |
| 192/8/resident-fused/stream-cert/8 | 0/30 |
| 192/8/resident-price/cert/1 | 0/30 |
| 192/8/resident-price/stream-cert/8 | 0/30 |

## All configurations

Keys give trade count in units of 1,048,576, hosts, layout, reduction and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in ms. The p95 is the 29th sorted sample. Rank is the median slowest local execution interval. Merge covers CPU selection. Setup is the maximum local preparation time. First is the initial timed request after validation.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned-base/cpu/1 | 41.8198 | 41.8876 | 41.8223 | 0.0457 | 41.7863 | 0.0267 | 1215.1826 | 41.7695 |
| 192/1/pinned-base/cpu/8 | 333.9263 | 334.1810 | 333.9289 | 0.1392 | 333.7590 | 0.1493 | 1215.1826 | 334.1835 |
| 192/1/pinned-base/dense/1 | 44.4870 | 44.7870 | 44.4255 | 0.3024 | 44.4513 | 0.0297 | 1215.3223 | 44.7655 |
| 192/1/pinned-base/dense/8 | 355.8236 | 357.8293 | 355.6923 | 1.9194 | 355.6740 | 0.1549 | 1215.3223 | 357.6626 |
| 192/1/pinned-direct/cpu/1 | 12.3622 | 12.4189 | 12.3657 | 0.0388 | 12.3310 | 0.0251 | 2847.4027 | 12.4240 |
| 192/1/pinned-direct/cpu/8 | 98.1433 | 98.2838 | 98.1465 | 0.1031 | 98.0094 | 0.1376 | 2847.4027 | 98.3661 |
| 192/1/pinned-direct/dense/1 | 11.5963 | 11.6466 | 11.5971 | 0.0273 | 11.5654 | 0.0221 | 2847.5041 | 11.6181 |
| 192/1/pinned-direct/dense/8 | 92.7134 | 92.8291 | 92.6439 | 0.1621 | 92.5877 | 0.1340 | 2847.5041 | 92.4198 |
| 192/1/pinned-fused/cpu/1 | 8.3106 | 8.4180 | 8.3240 | 0.0415 | 8.2816 | 0.0245 | 3960.7016 | 8.3242 |
| 192/1/pinned-fused/cpu/8 | 65.7433 | 65.8837 | 65.7368 | 0.0848 | 65.6083 | 0.1331 | 3960.7016 | 65.7987 |
| 192/1/pinned-fused/dense/1 | 7.6038 | 7.6451 | 7.6066 | 0.0221 | 7.5767 | 0.0254 | 3960.7384 | 7.6543 |
| 192/1/pinned-fused/dense/8 | 60.6625 | 60.7719 | 60.6234 | 0.1030 | 60.5300 | 0.1323 | 3960.7384 | 60.7191 |
| 192/1/pinned-price/cpu/1 | 8.0797 | 8.3115 | 8.0990 | 0.0902 | 8.0478 | 0.0254 | 3950.4510 | 8.1030 |
| 192/1/pinned-price/cpu/8 | 63.9576 | 64.2293 | 63.9870 | 0.1094 | 63.8215 | 0.1325 | 3950.4510 | 63.9559 |
| 192/1/pinned-price/dense/1 | 7.7907 | 7.8346 | 7.7980 | 0.0215 | 7.7598 | 0.0245 | 3950.4906 | 7.8236 |
| 192/1/pinned-price/dense/8 | 62.1673 | 62.4412 | 62.2110 | 0.1425 | 62.0323 | 0.1366 | 3950.4906 | 62.0890 |
| 192/1/resident-base/cpu/1 | 4.0544 | 4.0853 | 4.0535 | 0.0263 | 4.0236 | 0.0239 | 1734.9118 | 3.9796 |
| 192/1/resident-base/cpu/8 | 31.7261 | 31.7959 | 31.7077 | 0.0738 | 31.5892 | 0.1318 | 1734.9118 | 33.0692 |
| 192/1/resident-base/dense/1 | 3.6982 | 3.7337 | 3.7041 | 0.0142 | 3.6736 | 0.0211 | 1734.9481 | 3.6854 |
| 192/1/resident-base/dense/8 | 29.4723 | 29.5284 | 29.4755 | 0.0266 | 29.3348 | 0.1301 | 1734.9481 | 29.4467 |
| 192/1/resident-direct/cpu/1 | 1.0232 | 1.0764 | 1.0297 | 0.0351 | 0.9929 | 0.0240 | 2911.1853 | 0.9560 |
| 192/1/resident-direct/cpu/8 | 7.4381 | 7.5930 | 7.4368 | 0.0754 | 7.3013 | 0.1294 | 2911.1853 | 7.3287 |
| 192/1/resident-direct/dense/1 | 0.7415 | 0.7729 | 0.7462 | 0.0167 | 0.7168 | 0.0199 | 2911.2203 | 0.7350 |
| 192/1/resident-direct/dense/8 | 5.7390 | 5.7736 | 5.7369 | 0.0213 | 5.6065 | 0.1232 | 2911.2203 | 5.9083 |
| 192/1/resident-fused/cpu/1 | 0.8828 | 0.9239 | 0.8777 | 0.0387 | 0.8556 | 0.0231 | 3996.2919 | 0.8452 |
| 192/1/resident-fused/cpu/8 | 6.2121 | 6.5227 | 6.2449 | 0.1246 | 6.0832 | 0.1245 | 3996.2919 | 6.2004 |
| 192/1/resident-fused/dense/1 | 0.6110 | 0.6392 | 0.6123 | 0.0148 | 0.5847 | 0.0189 | 3996.3262 | 0.6192 |
| 192/1/resident-fused/dense/8 | 4.6681 | 4.7867 | 4.6744 | 0.0429 | 4.5324 | 0.1237 | 3996.3262 | 4.6880 |
| 192/1/resident-price/cpu/1 | 1.0208 | 1.0638 | 1.0154 | 0.0322 | 0.9871 | 0.0245 | 3951.6263 | 1.0112 |
| 192/1/resident-price/cpu/8 | 7.4246 | 7.6098 | 7.4269 | 0.0904 | 7.2749 | 0.1310 | 3951.6263 | 7.3460 |
| 192/1/resident-price/dense/1 | 0.7497 | 0.7828 | 0.7552 | 0.0161 | 0.7258 | 0.0206 | 3951.6615 | 0.7496 |
| 192/1/resident-price/dense/8 | 5.7969 | 5.8475 | 5.8036 | 0.0285 | 5.6667 | 0.1285 | 3951.6615 | 5.7985 |
| 192/8/pinned-base/cert/1 | 6.8501 | 7.6734 | 6.9574 | 0.3104 | 5.3038 | 0.0489 | 320.0253 | 7.3990 |
| 192/8/pinned-base/packed/1 | 7.4441 | 7.9083 | 7.4607 | 0.2619 | 5.2666 | 0.0533 | 319.9912 | 6.9303 |
| 192/8/pinned-base/stream-cert/8 | 44.0033 | 44.4973 | 44.0128 | 0.2968 | 41.9694 | 0.3848 | 320.0253 | 43.7360 |
| 192/8/pinned-base/stream/8 | 44.4056 | 46.0935 | 44.5907 | 0.5835 | 41.7960 | 0.4238 | 319.9912 | 44.2600 |
| 192/8/pinned-direct/cert/1 | 3.4505 | 4.1120 | 3.4539 | 0.5533 | 1.6161 | 0.0514 | 439.0870 | 3.7037 |
| 192/8/pinned-direct/packed/1 | 3.8416 | 4.2539 | 3.7872 | 0.2813 | 1.5987 | 0.0538 | 439.0787 | 3.9025 |
| 192/8/pinned-direct/stream-cert/8 | 14.4234 | 14.8232 | 14.4156 | 0.2772 | 12.4724 | 0.3883 | 439.0870 | 14.1959 |
| 192/8/pinned-direct/stream/8 | 14.7546 | 15.2495 | 14.7706 | 0.2252 | 12.3059 | 0.4056 | 439.0787 | 14.4785 |
| 192/8/pinned-fused/cert/1 | 2.6017 | 3.3607 | 2.7257 | 0.3165 | 1.0982 | 0.0496 | 596.9395 | 4.0607 |
| 192/8/pinned-fused/packed/1 | 3.2029 | 3.6910 | 3.1926 | 0.3139 | 1.0785 | 0.0511 | 596.9358 | 3.2827 |
| 192/8/pinned-fused/stream-cert/8 | 10.1477 | 10.7706 | 10.2679 | 0.3328 | 8.3941 | 0.3899 | 596.9395 | 10.2979 |
| 192/8/pinned-fused/stream/8 | 10.5091 | 12.8947 | 10.7155 | 0.6389 | 8.2056 | 0.4012 | 596.9358 | 10.6472 |
| 192/8/pinned-price/cert/1 | 2.8342 | 3.1768 | 2.7876 | 0.2701 | 1.0788 | 0.0517 | 554.4735 | 2.5353 |
| 192/8/pinned-price/packed/1 | 3.1423 | 3.5289 | 3.1291 | 0.3155 | 1.0489 | 0.0526 | 554.4689 | 3.3864 |
| 192/8/pinned-price/stream-cert/8 | 10.0552 | 10.6045 | 10.1174 | 0.2951 | 8.1580 | 0.3880 | 554.4735 | 9.8163 |
| 192/8/pinned-price/stream/8 | 10.3744 | 10.9655 | 10.4951 | 0.4201 | 8.0136 | 0.4172 | 554.4689 | 10.7234 |
| 192/8/resident-base/cert/1 | 2.0774 | 2.9696 | 2.2118 | 0.3904 | 0.5704 | 0.0477 | 272.3496 | 2.0579 |
| 192/8/resident-base/packed/1 | 2.4932 | 3.5306 | 2.6554 | 0.5858 | 0.5425 | 0.0529 | 272.3460 | 2.7057 |
| 192/8/resident-base/stream-cert/8 | 5.8612 | 6.9332 | 6.0868 | 0.6153 | 4.1888 | 0.3691 | 272.3496 | 5.9744 |
| 192/8/resident-base/stream/8 | 6.6731 | 7.1521 | 6.6548 | 0.2990 | 3.9767 | 0.3466 | 272.3460 | 7.1361 |
| 192/8/resident-direct/cert/1 | 2.0250 | 2.4538 | 1.9514 | 0.2831 | 0.1999 | 0.0504 | 432.7480 | 1.5623 |
| 192/8/resident-direct/packed/1 | 2.2315 | 2.7540 | 2.2308 | 0.2762 | 0.1709 | 0.0522 | 432.7440 | 2.3667 |
| 192/8/resident-direct/stream-cert/8 | 3.4934 | 4.3428 | 3.6546 | 0.3775 | 1.1062 | 0.2779 | 432.7480 | 4.2220 |
| 192/8/resident-direct/stream/8 | 6.0268 | 6.6327 | 6.0931 | 0.3192 | 0.9487 | 0.3325 | 432.7440 | 5.9719 |
| 192/8/resident-fused/cert/1 | 1.9598 | 2.4588 | 1.9297 | 0.3668 | 0.1768 | 0.0516 | 559.8057 | 2.2625 |
| 192/8/resident-fused/packed/1 | 2.0308 | 2.8328 | 2.1662 | 0.3074 | 0.1413 | 0.0534 | 559.8028 | 2.9764 |
| 192/8/resident-fused/stream-cert/8 | 3.5289 | 4.2708 | 3.6347 | 0.3273 | 0.9494 | 0.2755 | 559.8057 | 3.9547 |
| 192/8/resident-fused/stream/8 | 6.0044 | 6.8838 | 6.0342 | 0.4042 | 0.8070 | 0.3259 | 559.8028 | 5.5222 |
| 192/8/resident-price/cert/1 | 1.9086 | 2.3081 | 1.8766 | 0.2966 | 0.1876 | 0.0512 | 571.5801 | 1.9514 |
| 192/8/resident-price/packed/1 | 2.0822 | 2.8630 | 2.1750 | 0.2978 | 0.1628 | 0.0550 | 571.5769 | 1.9589 |
| 192/8/resident-price/stream-cert/8 | 3.7018 | 4.2437 | 3.7141 | 0.3406 | 1.0864 | 0.2742 | 571.5801 | 6.5870 |
| 192/8/resident-price/stream/8 | 6.0260 | 6.7310 | 6.0749 | 0.4281 | 0.9380 | 0.3197 | 571.5769 | 5.5978 |
