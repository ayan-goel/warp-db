# Pipelined queries on one T4

[Raw samples](engines.jsonl) · [Inputs and answers](cases.json) · [Hardware](manifest.json) · [Reproduction](../../SPEC.md#grouped-snapshots)

![Median query time](comparison.png)

The host comparison starts with registered inputs and ends with host-readable results. WarpDB uploads its entire packed input on every call. cuDF creates GPU dataframes each time. DuckDB executes prepared SQL on four CPU threads. Each competitor uses its lower observed median across two trade plans. WarpDB uses the same forced plan for each tape. The last two columns start with data on the GPU. All numbers are milliseconds. The host comparison fixes grouped orders for Q3, price offsets for the tapes and the five-byte scan for Q6. The resident comparison uses grouped orders and grouped trades. The compact controls are also shown below.

| Workload | WarpDB pinned | DuckDB | cuDF | WarpDB resident | cuDF resident |
|---|---:|---:|---:|---:|---:|
| Trade tape | 1.3226 | 21.1024 | 40.1481 | 0.2576 | 26.0695 |
| Selective tape | 1.0960 | 11.4334 | 28.0822 | 0.2261 | 13.0594 |
| Hot tape | 1.4088 | 13.7014 | 38.8837 | 0.2335 | 23.4858 |
| Q6-derived · 1× | 0.9062 | 2.7627 | 14.9065 | 0.0613 | 7.1590 |
| Q6-derived · 4× | 3.4306 | 6.7048 | 33.2633 | 0.1297 | 11.6152 |
| Q3-derived · 1× | 1.2513 | 9.5604 | 31.8465 | 0.1906 | 17.6978 |
| Q3-derived · 4× | 4.4363 | 21.6714 | 83.3051 | 0.1984 | 28.8322 |

## Speedup of the plans above

Each entry divides the baseline median by the corresponding WarpDB median. The first three columns include uploads. The last compares GPU-resident WarpDB layouts. Prior pinned uses the eight-byte scan for Q6 and ordinary pinned columns for trades and Q3. Setup is excluded throughout.

| Workload | vs. DuckDB | vs. cuDF | vs. prior pinned | vs. prior resident |
|---|---:|---:|---:|---:|
| Trade tape | 15.96× | 30.36× | 3.76× | 1.91× |
| Selective tape | 10.43× | 25.62× | 4.11× | 1.32× |
| Hot tape | 9.73× | 27.60× | 3.73× | 2.16× |
| Q6-derived · 1× | 3.05× | 16.45× | 1.58× | 1.80× |
| Q6-derived · 4× | 1.95× | 9.70× | 1.61× | 2.31× |
| Q3-derived · 1× | 7.64× | 25.45× | 2.92× | 3.16× |
| Q3-derived · 4× | 4.89× | 18.78× | 3.13× | 8.82× |

## Grouped layouts

Both methods run on the same worker in shuffled rounds. Speedup divides the compact median by the grouped median. Setup includes grouping, allocation and initial upload for resident data. Cases below 1× favor compact.

| Workload | Placement | Compact ms | Grouped ms | Speedup | Grouped setup ms |
|---|---|---:|---:|---:|---:|
| Trade tape | resident | 0.2795 | 0.2576 | 1.08× | 16.70 |
| Selective tape | resident | 0.1757 | 0.2261 | 0.78× | 17.84 |
| Hot tape | resident | 0.3347 | 0.2335 | 1.43× | 14.01 |
| Q3-derived · 1× | pinned | 1.7557 | 1.2513 | 1.40× | 21.57 |
| Q3-derived · 1× | resident | 0.2532 | 0.1906 | 1.33× | 34.94 |
| Q3-derived · 4× | pinned | 6.2818 | 4.4363 | 1.42× | 104.44 |
| Q3-derived · 4× | resident | 0.3158 | 0.1984 | 1.59× | 105.49 |

## Same-worker WarpDB comparison

Here the new columns refer to the compact paths, before grouping. Old pinned uses the eight-byte scan and ordinary pinned columns for the other queries. Resident compares against the earlier resident path. Ratios divide the prior median by the new median. One-time costs include layout validation, encoding and allocation after common input registration. Resident setup also includes upload. Plans recompute all filters, joins, reductions and ordering on each call.

| Workload | Prior pinned | New pinned | Speedup | Prior resident | New resident | Speedup | New setup pinned / resident |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trade tape | 4.9713 | 1.3226 | 3.76× | 0.4914 | 0.2795 | 1.76× | 27.43 / 9.09 |
| Selective tape | 4.5042 | 1.0960 | 4.11× | 0.2977 | 0.1757 | 1.69× | 25.42 / 13.16 |
| Hot tape | 5.2561 | 1.4088 | 3.73× | 0.5048 | 0.3347 | 1.51× | 10.68 / 8.80 |
| Q6-derived · 1× | 1.4307 | 0.9062 | 1.58× | 0.1105 | 0.0613 | 1.80× | 12.58 / 13.25 |
| Q6-derived · 4× | 5.5371 | 3.4306 | 1.61× | 0.2990 | 0.1297 | 2.31× | 52.50 / 48.60 |
| Q3-derived · 1× | 3.6535 | 1.7557 | 2.08× | 0.6017 | 0.2532 | 2.38× | 22.32 / 26.86 |
| Q3-derived · 4× | 13.9059 | 6.2818 | 2.21× | 1.7502 | 0.3158 | 5.54× | 39.75 / 56.36 |

## All observations by plan

Synthetic inputs with checked, bounded integer domains. These are compiled plans and derived analytical workloads. No official TPC-H claims apply. Unmarked tape plans group trades before joining. Rows marked join use the original order. First calls share a process. Five warmups precede 30 interleaved rounds shuffled with seed 42. All answers must agree with the original DuckDB query. The p95 is the 29th sorted measurement.

| Workload | Plan | Median | p95 | Mean | Sample SD | First |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 7.4401 | 32.5963 | 12.4436 | 9.2412 | 8.0518 |
| Trade tape | DuckDB | 21.1024 | 25.3349 | 21.2034 | 1.5689 | 20.2608 |
| Trade tape | cuDF | 49.0898 | 204.0413 | 77.2658 | 58.6046 | 114.7617 |
| Trade tape | cuDF resident | 26.0695 | 106.4871 | 44.9852 | 33.7145 | 21.1128 |
| Trade tape | WarpDB join | 16.9941 | 28.9164 | 18.5030 | 3.8370 | 23.6480 |
| Trade tape | DuckDB join | 71.5594 | 79.8158 | 72.2320 | 4.5829 | 62.3745 |
| Trade tape | cuDF join | 40.1481 | 169.7226 | 69.2814 | 52.4594 | 39.1835 |
| Trade tape | cuDF resident join | 30.3675 | 135.8404 | 50.8366 | 40.6388 | 289.2546 |
| Trade tape | WarpDB pinned | 4.9713 | 9.4506 | 5.3255 | 1.1665 | 7.0358 |
| Trade tape | WarpDB resident | 0.4914 | 0.5456 | 0.4944 | 0.0269 | 0.5176 |
| Trade tape | WarpDB fast pinned | 1.3226 | 2.0571 | 1.3870 | 0.3090 | 1.1458 |
| Trade tape | WarpDB fast resident | 0.2795 | 0.3429 | 0.2819 | 0.0335 | 0.3806 |
| Trade tape | WarpDB grouped resident | 0.2576 | 0.2830 | 0.2532 | 0.0218 | 1.0467 |
| Selective tape | WarpDB | 7.3348 | 33.6606 | 10.5990 | 7.5673 | 6.5304 |
| Selective tape | DuckDB | 11.7358 | 14.2536 | 11.8910 | 1.3223 | 13.5172 |
| Selective tape | cuDF | 30.8558 | 133.4188 | 55.7299 | 40.9987 | 25.9810 |
| Selective tape | cuDF resident | 14.5279 | 102.4246 | 29.2006 | 37.7954 | 39.2240 |
| Selective tape | WarpDB join | 11.1526 | 21.3019 | 13.1704 | 4.3420 | 11.3806 |
| Selective tape | DuckDB join | 11.4334 | 13.7287 | 11.5776 | 1.3299 | 10.0514 |
| Selective tape | cuDF join | 28.0822 | 128.6293 | 45.5893 | 35.4917 | 21.2455 |
| Selective tape | cuDF resident join | 13.0594 | 69.8006 | 19.8178 | 18.2606 | 127.9440 |
| Selective tape | WarpDB pinned | 4.5042 | 8.2542 | 4.8981 | 0.9966 | 4.5503 |
| Selective tape | WarpDB resident | 0.2977 | 0.3357 | 0.2968 | 0.0224 | 0.2848 |
| Selective tape | WarpDB fast pinned | 1.0960 | 2.0036 | 1.2727 | 0.3471 | 1.0496 |
| Selective tape | WarpDB fast resident | 0.1757 | 0.2204 | 0.1786 | 0.0237 | 0.1736 |
| Selective tape | WarpDB grouped resident | 0.2261 | 0.2596 | 0.2229 | 0.0214 | 0.2838 |
| Hot tape | WarpDB | 7.6899 | 24.4169 | 10.0269 | 5.3266 | 8.3297 |
| Hot tape | DuckDB | 13.7014 | 15.5376 | 13.9463 | 0.9035 | 12.6768 |
| Hot tape | cuDF | 38.8837 | 161.8118 | 58.2353 | 40.4718 | 125.2372 |
| Hot tape | cuDF resident | 23.4858 | 115.5904 | 46.0711 | 37.0894 | 22.3596 |
| Hot tape | WarpDB join | 15.8317 | 22.8374 | 16.7789 | 3.1933 | 17.3648 |
| Hot tape | DuckDB join | 206.2356 | 217.8196 | 205.8377 | 8.0172 | 193.9065 |
| Hot tape | cuDF join | 114.9839 | 199.2741 | 113.0037 | 47.2986 | 54.0366 |
| Hot tape | cuDF resident join | 39.9270 | 125.8533 | 59.7151 | 42.4969 | 103.4439 |
| Hot tape | WarpDB pinned | 5.2561 | 9.7523 | 5.7799 | 1.2444 | 5.2737 |
| Hot tape | WarpDB resident | 0.5048 | 0.6159 | 0.5092 | 0.0565 | 0.6547 |
| Hot tape | WarpDB fast pinned | 1.4088 | 2.1335 | 1.5584 | 0.3660 | 1.2538 |
| Hot tape | WarpDB fast resident | 0.3347 | 0.4308 | 0.3370 | 0.0496 | 0.4326 |
| Hot tape | WarpDB grouped resident | 0.2335 | 0.2824 | 0.2333 | 0.0316 | 0.3334 |
| Q6-derived · 1× | WarpDB | 4.4916 | 27.1550 | 8.1962 | 8.6863 | 4.4323 |
| Q6-derived · 1× | DuckDB | 2.7627 | 2.9432 | 2.7552 | 0.1271 | 2.9434 |
| Q6-derived · 1× | cuDF | 14.9065 | 108.4796 | 32.6864 | 33.4329 | 119.8156 |
| Q6-derived · 1× | cuDF resident | 7.1590 | 51.6556 | 15.6539 | 16.1781 | 56.7691 |
| Q6-derived · 1× | WarpDB pinned | 2.8007 | 3.4481 | 2.9565 | 0.2527 | 3.3538 |
| Q6-derived · 1× | WarpDB resident | 0.1105 | 0.1427 | 0.1158 | 0.0163 | 0.2287 |
| Q6-derived · 1× | WarpDB compact | 1.4307 | 1.9761 | 1.5170 | 0.1878 | 1.5745 |
| Q6-derived · 1× | WarpDB fast pinned | 0.9062 | 1.5463 | 1.0672 | 0.2626 | 1.0660 |
| Q6-derived · 1× | WarpDB fast resident | 0.0613 | 0.0900 | 0.0662 | 0.0130 | 0.0584 |
| Q3-derived · 1× | WarpDB | 5.6128 | 27.7267 | 7.9763 | 6.5734 | 5.2892 |
| Q3-derived · 1× | DuckDB | 9.5604 | 11.7948 | 9.7728 | 1.0981 | 9.9158 |
| Q3-derived · 1× | cuDF | 31.8465 | 174.0148 | 61.7221 | 51.4166 | 124.8306 |
| Q3-derived · 1× | cuDF resident | 17.6978 | 117.3211 | 30.6482 | 29.4711 | 19.9419 |
| Q3-derived · 1× | WarpDB pinned | 3.6535 | 4.4562 | 3.7301 | 0.2288 | 4.4195 |
| Q3-derived · 1× | WarpDB resident | 0.6017 | 0.6544 | 0.6137 | 0.0241 | 0.7253 |
| Q3-derived · 1× | WarpDB fast pinned | 1.7557 | 2.5886 | 1.8301 | 0.2565 | 1.9775 |
| Q3-derived · 1× | WarpDB fast resident | 0.2532 | 0.2868 | 0.2601 | 0.0156 | 0.2148 |
| Q3-derived · 1× | WarpDB grouped resident | 0.1906 | 0.2235 | 0.1998 | 0.0230 | 0.5760 |
| Q3-derived · 1× | WarpDB grouped pinned | 1.2513 | 2.0944 | 1.4432 | 0.3442 | 1.2044 |
| Q6-derived · 4× | WarpDB | 15.7869 | 30.4909 | 18.1211 | 6.6138 | 11.9664 |
| Q6-derived · 4× | DuckDB | 6.7048 | 7.5086 | 6.7550 | 0.4186 | 7.5423 |
| Q6-derived · 4× | cuDF | 33.2633 | 110.6837 | 43.4865 | 26.8815 | 74.9589 |
| Q6-derived · 4× | cuDF resident | 11.6152 | 82.8921 | 30.4879 | 29.1909 | 57.5782 |
| Q6-derived · 4× | WarpDB pinned | 11.0131 | 12.4736 | 11.3635 | 0.6792 | 13.6611 |
| Q6-derived · 4× | WarpDB resident | 0.2990 | 0.3535 | 0.2996 | 0.0310 | 0.3862 |
| Q6-derived · 4× | WarpDB compact | 5.5371 | 8.0465 | 5.8293 | 0.7926 | 5.6867 |
| Q6-derived · 4× | WarpDB fast pinned | 3.4306 | 5.0210 | 3.8421 | 0.7354 | 3.5845 |
| Q6-derived · 4× | WarpDB fast resident | 0.1297 | 0.1589 | 0.1308 | 0.0212 | 0.1370 |
| Q3-derived · 4× | WarpDB | 19.2104 | 34.6527 | 21.2648 | 7.1828 | 14.8035 |
| Q3-derived · 4× | DuckDB | 21.6714 | 24.1945 | 21.9395 | 1.3167 | 21.5706 |
| Q3-derived · 4× | cuDF | 83.3051 | 234.0822 | 95.2008 | 56.1466 | 49.4778 |
| Q3-derived · 4× | cuDF resident | 28.8322 | 104.4978 | 46.9425 | 36.3316 | 20.4422 |
| Q3-derived · 4× | WarpDB pinned | 13.9059 | 15.8241 | 14.1270 | 0.6006 | 15.8899 |
| Q3-derived · 4× | WarpDB resident | 1.7502 | 2.0993 | 1.8080 | 0.1205 | 1.7410 |
| Q3-derived · 4× | WarpDB fast pinned | 6.2818 | 8.1812 | 6.4685 | 0.5808 | 6.3092 |
| Q3-derived · 4× | WarpDB fast resident | 0.3158 | 0.4274 | 0.3369 | 0.0335 | 0.3290 |
| Q3-derived · 4× | WarpDB grouped resident | 0.1984 | 0.2378 | 0.2026 | 0.0209 | 0.2191 |
| Q3-derived · 4× | WarpDB grouped pinned | 4.4363 | 6.3590 | 4.9054 | 0.8153 | 4.4187 |
