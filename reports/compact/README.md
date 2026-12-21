# Repeated queries on a fixed snapshot

[Hardware](manifest.json) · [Inputs and answers](cases.json) · [Raw samples](engines.jsonl) · [Protocol](../../docs/decisions/018-prepared.md)

All values are milliseconds. Each invocation recomputes its result. The baseline allocates resources and uploads host columns each time. The pinned plan reuses a stream and scratch space but uploads its full page-locked snapshot on every call. The resident plan keeps input columns on the GPU. Both return host results. Setup is measured once after common host registration and excluded from the query medians.

## WarpDB latency by input location

| Workload | Baseline | Pinned | Pinned speedup | Resident | Pinned setup | Resident setup |
|---|---:|---:|---:|---:|---:|---:|
| Trade tape | 6.0228 | 4.8874 | 1.23× | 0.4919 | 12.583 | 5.313 |
| Selective tape | 5.4672 | 4.4954 | 1.22× | 0.2997 | 11.167 | 5.056 |
| Hot tape | 6.5336 | 5.1901 | 1.26× | 0.4119 | 12.039 | 5.575 |
| Q6-derived · 1× | 3.5567 | 2.8074 | 1.27× | 0.1154 | 6.907 | 3.320 |
| Q6-derived · 4× | 12.0520 | 11.0301 | 1.09× | 0.3005 | 27.693 | 16.012 |
| Q3-derived · 1× | 4.6501 | 3.6427 | 1.28× | 0.5660 | 8.071 | 4.836 |
| Q3-derived · 4× | 15.7181 | 13.9001 | 1.13× | 1.7837 | 33.270 | 16.819 |

## Lossless scan input

The [packed scan](../../docs/decisions/020-compact-scan.md) transfers eight bytes per item instead of sixteen. The chart uses packed input for both Q6 sizes and ordinary pinned input for the other cases. Setup includes encoding the entire snapshot.

| Scan | Upload MiB | Pinned ms | Compact ms | Speedup | Compact setup ms |
|---|---:|---:|---:|---:|---:|
| Q6-derived · 1× | 8 | 2.8074 | 1.5121 | 1.86× | 7.293 |
| Q6-derived · 4× | 32 | 11.0301 | 5.8685 | 1.88× | 22.033 |

## Engine comparison

![Pinned host query medians](comparison.svg)

One T4 and four CPU cores on Modal. DuckDB uses four threads. WarpDB uses compiled queries, DuckDB uses prepared SQL and cuDF uses dataframe expressions. Tape rows use symbol preaggregation for WarpDB and the lower observed median across both plans for each competitor. The last two columns have GPU input already loaded. Compare them separately from the first three columns. No general SQL or official TPC-H performance claim applies.

| Workload | Pinned WarpDB | DuckDB | cuDF host | Resident WarpDB | Resident cuDF |
|---|---:|---:|---:|---:|---:|
| Trade tape | 4.8874 | 18.9592 | 35.3143 | 0.4919 | 24.8516 |
| Selective tape | 4.4954 | 11.4161 | 22.9298 | 0.2997 | 12.4890 |
| Hot tape | 5.1901 | 13.4184 | 33.4378 | 0.4119 | 20.9051 |
| Q6-derived · 1× | 1.5121 | 2.7778 | 13.0197 | 0.1154 | 6.7022 |
| Q6-derived · 4× | 5.8685 | 6.1490 | 29.1408 | 0.3005 | 11.6415 |
| Q3-derived · 1× | 3.6427 | 9.8781 | 27.8273 | 0.5660 | 15.9998 |
| Q3-derived · 4× | 13.9001 | 21.4919 | 52.0951 | 1.7837 | 21.4962 |

## Per-plan statistics

The first call for each plan shares process state. Five warmups precede 30 measured rounds shuffled with seed 42. Every result must equal the original DuckDB query. The median limits the influence of outliers. The p95 is observation 29 in sorted order. SD is the sample standard deviation. Unmarked trade plans aggregate by symbol. Rows marked join use the original join first.

| Input | Plan | Median | p95 | Mean | SD | First |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 6.0228 | 39.5673 | 13.0314 | 11.5655 | 9.0654 |
| Trade tape | DuckDB | 18.9592 | 21.5820 | 19.1312 | 1.5764 | 22.2902 |
| Trade tape | cuDF | 35.3143 | 148.5213 | 59.6511 | 42.4031 | 281.4796 |
| Trade tape | cuDF resident | 24.8516 | 108.8395 | 41.6279 | 36.3217 | 38.0076 |
| Trade tape | WarpDB join | 14.0147 | 30.9828 | 17.1841 | 7.6605 | 15.5782 |
| Trade tape | DuckDB join | 66.8328 | 76.2258 | 67.7483 | 4.6547 | 77.5626 |
| Trade tape | cuDF join | 38.4016 | 137.1474 | 54.6630 | 34.1324 | 67.8034 |
| Trade tape | cuDF resident join | 28.6493 | 264.6748 | 58.9947 | 65.3807 | 24.9253 |
| Trade tape | WarpDB pinned | 4.8874 | 9.9094 | 5.6417 | 1.6743 | 4.8303 |
| Trade tape | WarpDB resident | 0.4919 | 0.5412 | 0.4939 | 0.0281 | 3.9203 |
| Selective tape | WarpDB | 5.4672 | 25.8717 | 9.3700 | 8.0866 | 7.1679 |
| Selective tape | DuckDB | 11.9171 | 15.3107 | 12.2441 | 1.3822 | 14.9143 |
| Selective tape | cuDF | 27.4178 | 118.1711 | 43.6397 | 36.1300 | 22.4871 |
| Selective tape | cuDF resident | 13.2377 | 58.3198 | 19.7856 | 15.3999 | 11.2790 |
| Selective tape | WarpDB join | 9.4004 | 27.5193 | 13.0723 | 9.8991 | 12.4610 |
| Selective tape | DuckDB join | 11.4161 | 13.4374 | 11.4117 | 1.1196 | 11.9932 |
| Selective tape | cuDF join | 22.9298 | 129.2632 | 41.2320 | 39.0927 | 22.1743 |
| Selective tape | cuDF resident join | 12.4890 | 43.4319 | 18.3131 | 14.7030 | 12.6673 |
| Selective tape | WarpDB pinned | 4.4954 | 8.5380 | 5.2111 | 1.3703 | 4.4462 |
| Selective tape | WarpDB resident | 0.2997 | 0.3474 | 0.3009 | 0.0282 | 0.3951 |
| Hot tape | WarpDB | 6.5336 | 26.1118 | 9.4789 | 7.4064 | 6.2631 |
| Hot tape | DuckDB | 13.4184 | 16.7404 | 13.6728 | 1.4080 | 12.7698 |
| Hot tape | cuDF | 33.4378 | 115.8928 | 49.8389 | 32.5361 | 36.0101 |
| Hot tape | cuDF resident | 20.9051 | 117.8524 | 34.7341 | 34.0953 | 58.8083 |
| Hot tape | WarpDB join | 12.1148 | 23.9419 | 15.0823 | 8.9689 | 14.2099 |
| Hot tape | DuckDB join | 194.7092 | 223.1210 | 198.0963 | 11.9656 | 200.1308 |
| Hot tape | cuDF join | 48.3448 | 177.9676 | 69.8655 | 44.2787 | 46.7210 |
| Hot tape | cuDF resident join | 33.9188 | 168.9471 | 54.4341 | 39.1638 | 46.5333 |
| Hot tape | WarpDB pinned | 5.1901 | 10.2366 | 5.9706 | 1.6669 | 5.2137 |
| Hot tape | WarpDB resident | 0.4119 | 0.5026 | 0.4243 | 0.0992 | 0.5704 |
| Q6-derived · 1× | WarpDB | 3.5567 | 24.5821 | 6.5637 | 7.3128 | 25.4696 |
| Q6-derived · 1× | DuckDB | 2.7778 | 3.3161 | 2.7691 | 0.3158 | 2.7586 |
| Q6-derived · 1× | cuDF | 13.0197 | 86.4083 | 21.0878 | 21.5252 | 105.0241 |
| Q6-derived · 1× | cuDF resident | 6.7022 | 8.5898 | 7.0118 | 1.0241 | 49.1196 |
| Q6-derived · 1× | WarpDB pinned | 2.8074 | 3.3917 | 2.9139 | 0.2041 | 2.9205 |
| Q6-derived · 1× | WarpDB resident | 0.1154 | 0.1400 | 0.1134 | 0.0139 | 0.1444 |
| Q6-derived · 1× | WarpDB compact | 1.5121 | 2.0256 | 1.6473 | 0.2538 | 1.5025 |
| Q3-derived · 1× | WarpDB | 4.6501 | 6.9894 | 5.2060 | 1.9599 | 4.7569 |
| Q3-derived · 1× | DuckDB | 9.8781 | 11.6560 | 9.8609 | 0.8104 | 10.5752 |
| Q3-derived · 1× | cuDF | 27.8273 | 120.7303 | 52.6772 | 44.7365 | 48.2481 |
| Q3-derived · 1× | cuDF resident | 15.9998 | 101.6018 | 28.9542 | 33.9570 | 16.9908 |
| Q3-derived · 1× | WarpDB pinned | 3.6427 | 4.5264 | 3.7773 | 0.3700 | 3.6752 |
| Q3-derived · 1× | WarpDB resident | 0.5660 | 0.6406 | 0.5479 | 0.0681 | 0.4247 |
| Q6-derived · 4× | WarpDB | 12.0520 | 39.7241 | 15.0426 | 8.2563 | 16.1667 |
| Q6-derived · 4× | DuckDB | 6.1490 | 6.5101 | 6.1839 | 0.2949 | 7.4699 |
| Q6-derived · 4× | cuDF | 29.1408 | 137.3307 | 49.1831 | 35.8853 | 173.9395 |
| Q6-derived · 4× | cuDF resident | 11.6415 | 101.6765 | 24.5854 | 29.4550 | 17.3668 |
| Q6-derived · 4× | WarpDB pinned | 11.0301 | 12.6842 | 11.3970 | 0.6673 | 11.1226 |
| Q6-derived · 4× | WarpDB resident | 0.3005 | 0.3567 | 0.3087 | 0.0353 | 0.3924 |
| Q6-derived · 4× | WarpDB compact | 5.8685 | 7.2338 | 6.1930 | 0.7647 | 5.6454 |
| Q3-derived · 4× | WarpDB | 15.7181 | 50.1800 | 21.0738 | 10.5294 | 30.8994 |
| Q3-derived · 4× | DuckDB | 21.4919 | 23.9625 | 21.3454 | 1.3533 | 22.2652 |
| Q3-derived · 4× | cuDF | 52.0951 | 165.2460 | 71.7939 | 40.7251 | 103.8363 |
| Q3-derived · 4× | cuDF resident | 21.4962 | 114.1553 | 39.0673 | 32.7116 | 105.6880 |
| Q3-derived · 4× | WarpDB pinned | 13.9001 | 15.8690 | 14.3462 | 0.8352 | 13.9060 |
| Q3-derived · 4× | WarpDB resident | 1.7837 | 2.1185 | 1.8466 | 0.1465 | 1.7346 |
