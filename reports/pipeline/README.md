# Pipelined queries on one T4

[Raw samples](engines.jsonl) · [Inputs and answers](cases.json) · [Hardware](manifest.json) · [Reproduction](../../SPEC.md#pipelined-analytics)

![Median query time](comparison.svg)

The host comparison starts with registered inputs and ends with host-readable results. WarpDB uploads its entire packed input on every call. cuDF creates GPU dataframes each time. DuckDB executes prepared SQL on four CPU threads. Each competitor uses its lower observed median across two trade plans. WarpDB uses the same forced plan for each tape. The last two columns start with data on the GPU. All numbers are milliseconds.

| Workload | WarpDB pinned | DuckDB | cuDF | WarpDB resident | cuDF resident |
|---|---:|---:|---:|---:|---:|
| Trade tape | 1.7899 | 20.5433 | 70.2011 | 0.2814 | 53.3685 |
| Selective tape | 1.6132 | 11.4117 | 31.2230 | 0.1755 | 19.6407 |
| Hot tape | 2.0523 | 13.5822 | 47.2212 | 0.4017 | 33.2373 |
| Q6-derived · 1× | 0.9096 | 3.0611 | 38.2156 | 0.0686 | 8.7703 |
| Q6-derived · 4× | 3.4326 | 7.1180 | 90.1780 | 0.1325 | 19.6756 |
| Q3-derived · 1× | 1.7423 | 10.2281 | 32.1126 | 0.2640 | 19.3494 |
| Q3-derived · 4× | 6.2939 | 20.2273 | 75.8556 | 0.3401 | 27.8473 |

## Same-worker WarpDB comparison

Old pinned uses the eight-byte scan and ordinary pinned columns for the other queries. Resident compares against the earlier resident path. Ratios divide the prior median by the new median. One-time costs include layout validation, encoding and allocation after common input registration. Resident setup also includes upload. Plans recompute all filters, joins, reductions and ordering on each call.

| Workload | Prior pinned | New pinned | Speedup | Prior resident | New resident | Speedup | New setup pinned / resident |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trade tape | 4.8751 | 1.7899 | 2.72× | 0.4996 | 0.2814 | 1.78× | 7.58 / 31.35 |
| Selective tape | 4.4907 | 1.6132 | 2.78× | 0.2912 | 0.1755 | 1.66× | 39.77 / 30.12 |
| Hot tape | 5.5041 | 2.0523 | 2.68× | 0.5922 | 0.4017 | 1.47× | 65.00 / 59.05 |
| Q6-derived · 1× | 1.4526 | 0.9096 | 1.60× | 0.1238 | 0.0686 | 1.81× | 11.89 / 12.94 |
| Q6-derived · 4× | 5.5498 | 3.4326 | 1.62× | 0.2970 | 0.1325 | 2.24× | 42.85 / 72.82 |
| Q3-derived · 1× | 3.6513 | 1.7423 | 2.10× | 0.6245 | 0.2640 | 2.37× | 71.95 / 13.53 |
| Q3-derived · 4× | 13.9091 | 6.2939 | 2.21× | 1.7637 | 0.3401 | 5.19× | 39.02 / 46.34 |

## All observations by plan

Synthetic inputs with checked, bounded integer domains. These are compiled plans and derived analytical workloads. No official TPC-H claims apply. Unmarked tape plans group trades before joining. Rows marked join use the original order. First calls share a process. Five warmups precede 30 interleaved rounds shuffled with seed 42. All answers must agree with the original DuckDB query. The p95 is the 29th sorted measurement.

| Workload | Plan | Median | p95 | Mean | Sample SD | First |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 11.7176 | 36.2145 | 16.3326 | 10.7706 | 5.7697 |
| Trade tape | DuckDB | 20.5433 | 23.5136 | 20.5499 | 1.4161 | 21.9368 |
| Trade tape | cuDF | 76.9696 | 329.2261 | 120.0660 | 116.1760 | 143.3047 |
| Trade tape | cuDF resident | 53.3685 | 171.0324 | 78.3445 | 81.2061 | 75.8836 |
| Trade tape | WarpDB join | 17.5355 | 39.8569 | 24.0438 | 12.4647 | 16.4303 |
| Trade tape | DuckDB join | 71.5825 | 78.5805 | 72.3051 | 3.3250 | 77.1822 |
| Trade tape | cuDF join | 70.2011 | 359.1106 | 114.7469 | 99.0984 | 504.9582 |
| Trade tape | cuDF resident join | 85.4025 | 270.4815 | 105.8867 | 85.1182 | 35.6412 |
| Trade tape | WarpDB pinned | 4.8751 | 9.9556 | 5.6979 | 1.7105 | 8.3054 |
| Trade tape | WarpDB resident | 0.4996 | 0.5318 | 0.4883 | 0.0365 | 0.5131 |
| Trade tape | WarpDB fast pinned | 1.7899 | 3.6005 | 2.1499 | 0.6718 | 1.6809 |
| Trade tape | WarpDB fast resident | 0.2814 | 0.3269 | 0.2819 | 0.0307 | 0.8615 |
| Selective tape | WarpDB | 9.0433 | 46.8609 | 15.7430 | 14.0684 | 8.7573 |
| Selective tape | DuckDB | 11.5320 | 13.2566 | 11.6119 | 0.9321 | 12.0821 |
| Selective tape | cuDF | 36.8255 | 151.5958 | 60.3925 | 46.9949 | 132.7656 |
| Selective tape | cuDF resident | 19.6407 | 149.9287 | 48.6509 | 48.3939 | 16.1576 |
| Selective tape | WarpDB join | 12.0950 | 42.2225 | 19.5200 | 12.7754 | 17.7194 |
| Selective tape | DuckDB join | 11.4117 | 14.0233 | 11.5565 | 1.2254 | 10.8500 |
| Selective tape | cuDF join | 31.2230 | 156.7920 | 61.9582 | 50.0412 | 23.4999 |
| Selective tape | cuDF resident join | 26.6712 | 98.2235 | 38.5795 | 28.3735 | 15.0897 |
| Selective tape | WarpDB pinned | 4.4907 | 8.5657 | 5.1841 | 1.3918 | 4.5317 |
| Selective tape | WarpDB resident | 0.2912 | 0.3114 | 0.2895 | 0.0200 | 0.2944 |
| Selective tape | WarpDB fast pinned | 1.6132 | 3.5104 | 2.0186 | 0.7030 | 1.5680 |
| Selective tape | WarpDB fast resident | 0.1755 | 0.2010 | 0.1768 | 0.0182 | 0.2383 |
| Hot tape | WarpDB | 17.0412 | 51.9279 | 20.0933 | 13.1896 | 7.4419 |
| Hot tape | DuckDB | 13.5822 | 15.2221 | 13.6387 | 0.9713 | 13.4310 |
| Hot tape | cuDF | 47.2212 | 248.3704 | 91.4345 | 81.5965 | 41.5670 |
| Hot tape | cuDF resident | 33.2373 | 228.2797 | 81.4624 | 79.9339 | 58.3802 |
| Hot tape | WarpDB join | 17.1848 | 45.1631 | 22.3579 | 9.5331 | 16.9747 |
| Hot tape | DuckDB join | 217.1425 | 235.0269 | 216.8976 | 10.6329 | 214.8967 |
| Hot tape | cuDF join | 81.3459 | 286.9486 | 130.0562 | 87.2335 | 338.0050 |
| Hot tape | cuDF resident join | 105.1920 | 237.1772 | 113.1458 | 77.9801 | 242.3807 |
| Hot tape | WarpDB pinned | 5.5041 | 10.4181 | 6.2994 | 1.7201 | 5.2912 |
| Hot tape | WarpDB resident | 0.5922 | 0.6540 | 0.5482 | 0.1065 | 0.6434 |
| Hot tape | WarpDB fast pinned | 2.0523 | 3.7639 | 2.4903 | 0.7526 | 1.8670 |
| Hot tape | WarpDB fast resident | 0.4017 | 0.4581 | 0.3663 | 0.0779 | 0.4845 |
| Q6-derived · 1× | WarpDB | 5.2977 | 37.6596 | 9.0203 | 9.3317 | 4.6432 |
| Q6-derived · 1× | DuckDB | 3.0611 | 3.6888 | 3.2127 | 0.5915 | 2.9895 |
| Q6-derived · 1× | cuDF | 38.2156 | 161.5941 | 59.6489 | 49.4058 | 47.3626 |
| Q6-derived · 1× | cuDF resident | 8.7703 | 54.1631 | 16.6033 | 16.0140 | 14.9345 |
| Q6-derived · 1× | WarpDB pinned | 2.8282 | 3.4333 | 2.9602 | 0.2432 | 3.4302 |
| Q6-derived · 1× | WarpDB resident | 0.1238 | 0.1630 | 0.1331 | 0.0413 | 0.1716 |
| Q6-derived · 1× | WarpDB compact | 1.4526 | 2.0418 | 1.5369 | 0.1954 | 1.5553 |
| Q6-derived · 1× | WarpDB fast pinned | 0.9096 | 1.5443 | 1.0709 | 0.2625 | 1.0099 |
| Q6-derived · 1× | WarpDB fast resident | 0.0686 | 0.1091 | 0.0741 | 0.0169 | 0.0641 |
| Q3-derived · 1× | WarpDB | 5.7058 | 41.5961 | 11.9158 | 11.8920 | 18.7837 |
| Q3-derived · 1× | DuckDB | 10.2281 | 12.1228 | 10.3968 | 1.0183 | 12.2982 |
| Q3-derived · 1× | cuDF | 32.1126 | 188.5270 | 63.7764 | 61.7349 | 91.8201 |
| Q3-derived · 1× | cuDF resident | 19.3494 | 182.0089 | 45.2936 | 50.6149 | 18.7929 |
| Q3-derived · 1× | WarpDB pinned | 3.6513 | 4.4627 | 3.7647 | 0.2810 | 4.4260 |
| Q3-derived · 1× | WarpDB resident | 0.6245 | 0.6580 | 0.6379 | 0.0894 | 0.9377 |
| Q3-derived · 1× | WarpDB fast pinned | 1.7423 | 2.3178 | 1.8051 | 0.1972 | 1.9625 |
| Q3-derived · 1× | WarpDB fast resident | 0.2640 | 0.2938 | 0.2666 | 0.0170 | 0.2584 |
| Q6-derived · 4× | WarpDB | 15.8455 | 44.0505 | 19.2457 | 9.3309 | 34.8634 |
| Q6-derived · 4× | DuckDB | 7.1180 | 8.2737 | 7.1844 | 0.6190 | 6.4468 |
| Q6-derived · 4× | cuDF | 90.1780 | 269.3440 | 103.1650 | 71.1115 | 143.0005 |
| Q6-derived · 4× | cuDF resident | 19.6756 | 146.9314 | 48.2437 | 47.4878 | 22.8480 |
| Q6-derived · 4× | WarpDB pinned | 11.0309 | 13.0977 | 11.5333 | 0.7585 | 13.6112 |
| Q6-derived · 4× | WarpDB resident | 0.2970 | 0.3682 | 0.3021 | 0.0338 | 0.3892 |
| Q6-derived · 4× | WarpDB compact | 5.5498 | 7.6239 | 5.8937 | 0.7112 | 5.7054 |
| Q6-derived · 4× | WarpDB fast pinned | 3.4326 | 5.4091 | 3.9713 | 0.8071 | 4.5996 |
| Q6-derived · 4× | WarpDB fast resident | 0.1325 | 0.1661 | 0.1355 | 0.0213 | 0.1325 |
| Q3-derived · 4× | WarpDB | 18.9926 | 48.9682 | 26.8078 | 12.8412 | 38.3766 |
| Q3-derived · 4× | DuckDB | 20.2273 | 22.9297 | 20.2636 | 1.4684 | 20.2242 |
| Q3-derived · 4× | cuDF | 75.8556 | 266.0679 | 112.5592 | 67.5004 | 161.0674 |
| Q3-derived · 4× | cuDF resident | 27.8473 | 199.0802 | 60.6885 | 56.3788 | 115.2763 |
| Q3-derived · 4× | WarpDB pinned | 13.9091 | 16.1963 | 14.2235 | 0.7482 | 17.2286 |
| Q3-derived · 4× | WarpDB resident | 1.7637 | 2.1183 | 1.8323 | 0.1468 | 2.0351 |
| Q3-derived · 4× | WarpDB fast pinned | 6.2939 | 7.8397 | 6.4490 | 0.5099 | 6.3067 |
| Q3-derived · 4× | WarpDB fast resident | 0.3401 | 0.3915 | 0.3684 | 0.1574 | 0.3569 |
