# Pipelined queries on one T4

[Raw samples](engines.jsonl) · [Inputs and answers](cases.json) · [Hardware](manifest.json) · [Reproduction](../../SPEC.md#pipelined-analytics)

![Median query time](comparison.svg)

The host comparison starts with registered inputs and ends with host-readable results. WarpDB uploads its entire packed input on every call. cuDF creates GPU dataframes each time. DuckDB executes prepared SQL on four CPU threads. Each competitor uses its lower observed median across two trade plans. WarpDB uses the same forced plan for each tape. The last two columns start with data on the GPU. All numbers are milliseconds.

| Workload | WarpDB pinned | DuckDB | cuDF | WarpDB resident | cuDF resident |
|---|---:|---:|---:|---:|---:|
| Trade tape | 1.2779 | 21.0743 | 37.5239 | 0.2927 | 23.6556 |
| Selective tape | 1.1004 | 11.0067 | 22.7657 | 0.1745 | 13.2424 |
| Hot tape | 1.4085 | 13.5796 | 35.1017 | 0.3092 | 21.0219 |
| Q6-derived · 1× | 0.9078 | 2.9622 | 17.3266 | 0.0689 | 7.5797 |
| Q6-derived · 4× | 3.4280 | 6.3880 | 30.5368 | 0.1324 | 14.1876 |
| Q3-derived · 1× | 1.7388 | 10.5254 | 29.9507 | 0.2582 | 18.4048 |
| Q3-derived · 4× | 6.2627 | 20.5431 | 78.3215 | 0.3391 | 23.8146 |

## Same-worker WarpDB comparison

Old pinned uses the eight-byte scan and ordinary pinned columns for the other queries. Resident compares against the earlier resident path. Ratios divide the prior median by the new median. One-time costs include layout validation, encoding and allocation after common input registration. Resident setup also includes upload. Plans recompute all filters, joins, reductions and ordering on each call.

| Workload | Prior pinned | New pinned | Speedup | Prior resident | New resident | Speedup | New setup pinned / resident |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trade tape | 4.9051 | 1.2779 | 3.84× | 0.4960 | 0.2927 | 1.69× | 20.96 / 12.09 |
| Selective tape | 4.4849 | 1.1004 | 4.08× | 0.2848 | 0.1745 | 1.63× | 9.97 / 8.75 |
| Hot tape | 5.2697 | 1.4085 | 3.74× | 0.4527 | 0.3092 | 1.46× | 11.34 / 9.17 |
| Q6-derived · 1× | 1.4464 | 0.9078 | 1.59× | 0.1200 | 0.0689 | 1.74× | 12.89 / 13.39 |
| Q6-derived · 4× | 5.5331 | 3.4280 | 1.61× | 0.2918 | 0.1324 | 2.20× | 44.44 / 53.48 |
| Q3-derived · 1× | 3.6556 | 1.7388 | 2.10× | 0.6218 | 0.2582 | 2.41× | 34.64 / 12.84 |
| Q3-derived · 4× | 13.8801 | 6.2627 | 2.22× | 1.7636 | 0.3391 | 5.20× | 39.00 / 45.62 |

## All observations by plan

Synthetic inputs with checked, bounded integer domains. These are compiled plans and derived analytical workloads. No official TPC-H claims apply. Unmarked tape plans group trades before joining. Rows marked join use the original order. First calls share a process. Five warmups precede 30 interleaved rounds shuffled with seed 42. All answers must agree with the original DuckDB query. The p95 is the 29th sorted measurement.

| Workload | Plan | Median | p95 | Mean | Sample SD | First |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 10.7986 | 31.6274 | 14.4080 | 8.6652 | 7.2371 |
| Trade tape | DuckDB | 21.0743 | 23.9402 | 21.3025 | 1.2398 | 22.1632 |
| Trade tape | cuDF | 60.6121 | 253.4379 | 90.8484 | 74.8984 | 46.1076 |
| Trade tape | cuDF resident | 23.6556 | 156.2796 | 46.5337 | 44.4069 | 22.5997 |
| Trade tape | WarpDB join | 15.9174 | 36.7652 | 19.4844 | 6.7364 | 17.8106 |
| Trade tape | DuckDB join | 68.2369 | 72.0215 | 68.2011 | 2.1381 | 60.4211 |
| Trade tape | cuDF join | 37.5239 | 268.2589 | 79.1416 | 77.4230 | 307.0269 |
| Trade tape | cuDF resident join | 37.1557 | 145.9003 | 56.0122 | 41.8132 | 68.6295 |
| Trade tape | WarpDB pinned | 4.9051 | 9.9757 | 5.8377 | 1.8343 | 7.4605 |
| Trade tape | WarpDB resident | 0.4960 | 0.5474 | 0.5008 | 0.0347 | 0.5025 |
| Trade tape | WarpDB fast pinned | 1.2779 | 2.0680 | 1.4279 | 0.3447 | 1.2369 |
| Trade tape | WarpDB fast resident | 0.2927 | 0.3375 | 0.2936 | 0.0250 | 0.5909 |
| Selective tape | WarpDB | 6.8709 | 22.4648 | 10.7643 | 6.6106 | 25.1104 |
| Selective tape | DuckDB | 11.9048 | 13.8561 | 11.8923 | 1.0965 | 11.4962 |
| Selective tape | cuDF | 25.5117 | 96.9327 | 41.1208 | 32.2351 | 104.1064 |
| Selective tape | cuDF resident | 15.8448 | 69.1161 | 27.0975 | 21.6928 | 79.0357 |
| Selective tape | WarpDB join | 11.0984 | 42.0227 | 16.2820 | 10.7361 | 31.9966 |
| Selective tape | DuckDB join | 11.0067 | 13.6915 | 11.3376 | 1.2615 | 10.1551 |
| Selective tape | cuDF join | 22.7657 | 143.1671 | 48.5013 | 45.0445 | 67.2866 |
| Selective tape | cuDF resident join | 13.2424 | 84.7161 | 28.7335 | 26.9608 | 17.2945 |
| Selective tape | WarpDB pinned | 4.4849 | 8.5909 | 5.2618 | 1.4907 | 4.5925 |
| Selective tape | WarpDB resident | 0.2848 | 0.3093 | 0.2846 | 0.0153 | 0.3023 |
| Selective tape | WarpDB fast pinned | 1.1004 | 1.9983 | 1.3292 | 0.3711 | 1.0600 |
| Selective tape | WarpDB fast resident | 0.1745 | 0.2060 | 0.1756 | 0.0173 | 0.2475 |
| Hot tape | WarpDB | 7.9860 | 28.0642 | 12.4081 | 9.1190 | 8.2408 |
| Hot tape | DuckDB | 13.5796 | 16.3148 | 13.6333 | 1.2817 | 13.3968 |
| Hot tape | cuDF | 35.1017 | 168.8223 | 66.3215 | 46.1153 | 170.2033 |
| Hot tape | cuDF resident | 21.0219 | 138.8573 | 53.3192 | 48.3109 | 112.8642 |
| Hot tape | WarpDB join | 14.9708 | 33.0622 | 18.2007 | 6.9124 | 16.8757 |
| Hot tape | DuckDB join | 198.9609 | 208.6136 | 198.0362 | 7.0860 | 204.9564 |
| Hot tape | cuDF join | 67.6827 | 237.8107 | 91.1596 | 61.7734 | 61.5460 |
| Hot tape | cuDF resident join | 48.5771 | 228.5982 | 74.6779 | 61.6803 | 204.8745 |
| Hot tape | WarpDB pinned | 5.2697 | 10.4261 | 6.3683 | 1.9681 | 5.2059 |
| Hot tape | WarpDB resident | 0.4527 | 0.6531 | 0.4717 | 0.0881 | 0.5518 |
| Hot tape | WarpDB fast pinned | 1.4085 | 2.1688 | 1.6117 | 0.5500 | 1.2148 |
| Hot tape | WarpDB fast resident | 0.3092 | 0.4610 | 0.3184 | 0.0826 | 0.4297 |
| Q6-derived · 1× | WarpDB | 4.2935 | 41.0724 | 9.0382 | 10.9281 | 16.2553 |
| Q6-derived · 1× | DuckDB | 2.9622 | 3.3258 | 2.9362 | 0.2523 | 2.9319 |
| Q6-derived · 1× | cuDF | 17.3266 | 107.8756 | 41.1750 | 37.3350 | 50.1754 |
| Q6-derived · 1× | cuDF resident | 7.5797 | 51.0133 | 15.7277 | 16.7582 | 41.5039 |
| Q6-derived · 1× | WarpDB pinned | 2.8253 | 3.4482 | 2.9718 | 0.2483 | 3.4284 |
| Q6-derived · 1× | WarpDB resident | 0.1200 | 0.1517 | 0.1275 | 0.0158 | 0.1655 |
| Q6-derived · 1× | WarpDB compact | 1.4464 | 2.0448 | 1.5405 | 0.2026 | 1.5730 |
| Q6-derived · 1× | WarpDB fast pinned | 0.9078 | 1.5550 | 1.0745 | 0.2698 | 1.1429 |
| Q6-derived · 1× | WarpDB fast resident | 0.0689 | 0.1083 | 0.0723 | 0.0148 | 0.0642 |
| Q3-derived · 1× | WarpDB | 5.0638 | 26.2313 | 8.2141 | 7.8549 | 4.4296 |
| Q3-derived · 1× | DuckDB | 10.5254 | 12.6159 | 10.4510 | 1.1589 | 11.6824 |
| Q3-derived · 1× | cuDF | 29.9507 | 173.0003 | 61.7936 | 54.5075 | 102.9033 |
| Q3-derived · 1× | cuDF resident | 18.4048 | 125.9289 | 37.7196 | 37.8512 | 17.2830 |
| Q3-derived · 1× | WarpDB pinned | 3.6556 | 4.5099 | 3.7649 | 0.2944 | 4.5120 |
| Q3-derived · 1× | WarpDB resident | 0.6218 | 0.6602 | 0.6242 | 0.0364 | 0.8596 |
| Q3-derived · 1× | WarpDB fast pinned | 1.7388 | 2.3040 | 1.8032 | 0.2096 | 1.9277 |
| Q3-derived · 1× | WarpDB fast resident | 0.2582 | 0.2842 | 0.2605 | 0.0123 | 0.2563 |
| Q6-derived · 4× | WarpDB | 12.1452 | 20.9289 | 15.1523 | 7.5062 | 17.6340 |
| Q6-derived · 4× | DuckDB | 6.3880 | 7.6581 | 6.5970 | 0.5028 | 6.8238 |
| Q6-derived · 4× | cuDF | 30.5368 | 217.3544 | 61.8242 | 58.6903 | 93.4548 |
| Q6-derived · 4× | cuDF resident | 14.1876 | 87.2123 | 28.0812 | 24.8464 | 19.7793 |
| Q6-derived · 4× | WarpDB pinned | 11.0049 | 12.4548 | 11.4536 | 0.6905 | 13.6621 |
| Q6-derived · 4× | WarpDB resident | 0.2918 | 0.3605 | 0.2963 | 0.0347 | 0.3830 |
| Q6-derived · 4× | WarpDB compact | 5.5331 | 7.1207 | 5.8253 | 0.6389 | 5.6849 |
| Q6-derived · 4× | WarpDB fast pinned | 3.4280 | 5.0394 | 3.8886 | 0.7411 | 4.5924 |
| Q6-derived · 4× | WarpDB fast resident | 0.1324 | 0.1662 | 0.1586 | 0.1452 | 0.1374 |
| Q3-derived · 4× | WarpDB | 15.2821 | 44.2788 | 20.6521 | 9.6754 | 19.4050 |
| Q3-derived · 4× | DuckDB | 20.5431 | 22.4610 | 20.5452 | 1.2011 | 22.9104 |
| Q3-derived · 4× | cuDF | 78.3215 | 193.7085 | 96.7678 | 59.2102 | 113.0485 |
| Q3-derived · 4× | cuDF resident | 23.8146 | 125.9107 | 43.4427 | 37.8474 | 19.5124 |
| Q3-derived · 4× | WarpDB pinned | 13.8801 | 15.8376 | 14.1329 | 0.6780 | 15.8220 |
| Q3-derived · 4× | WarpDB resident | 1.7636 | 2.0962 | 1.8199 | 0.1410 | 1.7570 |
| Q3-derived · 4× | WarpDB fast pinned | 6.2627 | 7.8309 | 6.4273 | 0.5235 | 6.2880 |
| Q3-derived · 4× | WarpDB fast resident | 0.3391 | 0.3831 | 0.3399 | 0.0285 | 0.3110 |
