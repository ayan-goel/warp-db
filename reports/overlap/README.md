# One-off spot turnover

[Hardware and build](manifest.json) · [Inputs, answers and SQL plans](cases.json) · [Request timings](samples.jsonl) · [Design](../../docs/decisions/049-one-off-market.md)

Rank the ten largest afternoon turnovers among 12 USDT pairs. Start from the same four full-day host columns in a warm process. Pay for every request's binding, selection, allocation, transfers, aggregation, ranking and cleanup. Only the source data, engine runtimes and connection persist. Common archive I/O and decimal conversion are excluded.

![One-off setup-inclusive comparison](comparison.png)

One NVIDIA A10, four CPU cores, DuckDB 2.0.1 and cuDF 25.10.00. DuckDB registers and releases a view on each request. Compare ordinary SQL with an unsigned byte grouping key. cuDF either filters on the GPU or selects rows on the host before building its dataframe. The chart takes the lower median per competitor per day.

WarpDB CPU scans the columns in one pass using one or four threads. WarpDB GPU validates and locates contiguous ranges on the CPU and reduces on the GPU. The two packed GPU controls each build a reusable plan for one execution. This differs from the [prepared benchmark](../market/README.md), which times subsequent calls.

All 12 sums and counts must match the original decimal records after every request. First is the initial call for that day and plan. Five warmup rounds precede 30 measured rounds in shuffled order. All calls use fresh bindings. SD is sample standard deviation.

WarpDB GPU submits verified chunks of up to 262,144 rows. WarpDB bulk waits for each third of the day before submission. The two variants use the same reduction. The [earlier run](../once/README.md) used bulk validation only.

## 2024-01-11

Read 8,758,816 trades. The afternoon contains 5,315,708. Both packed plans build 61.27 MiB and upload 17.59 MiB per request.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms |
|---|---:|---:|---:|---:|---:|
| WarpDB CPU 4 | 4.494 | 5.374 | 4.668 | 0.370 | 6.963 |
| WarpDB CPU 1 | 14.660 | 16.400 | 14.891 | 0.883 | 18.666 |
| WarpDB GPU | 10.454 | 12.428 | 10.531 | 1.048 | 12.287 |
| WarpDB histogram | 279.276 | 290.695 | 279.378 | 7.272 | 282.942 |
| WarpDB sort | 753.419 | 779.830 | 755.376 | 13.261 | 753.153 |
| DuckDB regular | 20.724 | 22.260 | 20.878 | 0.673 | 21.647 |
| DuckDB narrow | 14.768 | 15.839 | 14.713 | 0.537 | 14.822 |
| cuDF full | 47.998 | 57.517 | 49.280 | 4.042 | 181.750 |
| cuDF filtered | 65.197 | 73.343 | 65.394 | 3.634 | 65.217 |
| WarpDB bulk | 13.727 | 15.352 | 14.063 | 0.736 | 14.293 |

### Matched requests

| Plan | Control | Median speedup | Faster rounds |
|---|---|---:|---:|
| WarpDB CPU 4 | DuckDB narrow | 3.29× | 30/30 |
| WarpDB CPU 4 | cuDF full | 10.68× | 30/30 |
| WarpDB GPU | DuckDB narrow | 1.41× | 30/30 |
| WarpDB GPU | cuDF full | 4.59× | 30/30 |
| WarpDB histogram | WarpDB sort | 2.70× | 30/30 |
| WarpDB GPU | WarpDB bulk | 1.31× | 30/30 |

### Packed GPU setup

| Builder | Median registration ms | Median preparation ms |
|---|---:|---:|
| WarpDB histogram | 92.382 | 183.617 |
| WarpDB sort | 92.655 | 656.032 |

Registration validates and owns the tape. Preparation includes layout construction, allocation and graph capture. Each row above is timed inside a complete request. The individual phase medians need not add up to the total median.

## 2024-01-14

Read 3,944,801 trades. The afternoon contains 2,455,688. Both packed plans build 26.25 MiB and upload 7.10 MiB per request.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms |
|---|---:|---:|---:|---:|---:|
| WarpDB CPU 4 | 2.225 | 3.177 | 2.349 | 0.419 | 2.089 |
| WarpDB CPU 1 | 5.952 | 7.233 | 6.131 | 0.431 | 5.448 |
| WarpDB GPU | 5.254 | 6.504 | 5.397 | 0.667 | 5.257 |
| WarpDB histogram | 112.345 | 124.333 | 114.136 | 4.894 | 130.113 |
| WarpDB sort | 303.517 | 315.696 | 304.534 | 6.120 | 298.814 |
| DuckDB regular | 10.928 | 11.690 | 10.823 | 0.479 | 11.104 |
| DuckDB narrow | 7.596 | 8.390 | 7.734 | 0.397 | 6.948 |
| cuDF full | 26.431 | 36.959 | 27.485 | 3.506 | 26.502 |
| cuDF filtered | 28.164 | 33.833 | 28.865 | 2.323 | 25.427 |
| WarpDB bulk | 6.727 | 8.014 | 7.009 | 1.677 | 6.128 |

### Matched requests

| Plan | Control | Median speedup | Faster rounds |
|---|---|---:|---:|
| WarpDB CPU 4 | DuckDB narrow | 3.41× | 30/30 |
| WarpDB CPU 4 | cuDF full | 11.88× | 30/30 |
| WarpDB GPU | DuckDB narrow | 1.45× | 30/30 |
| WarpDB GPU | cuDF full | 5.03× | 30/30 |
| WarpDB histogram | WarpDB sort | 2.70× | 30/30 |
| WarpDB GPU | WarpDB bulk | 1.28× | 27/30 |

### Packed GPU setup

| Builder | Median registration ms | Median preparation ms |
|---|---:|---:|
| WarpDB histogram | 30.628 | 79.938 |
| WarpDB sort | 31.029 | 269.654 |

Registration validates and owns the tape. Preparation includes layout construction, allocation and graph capture. Each row above is timed inside a complete request. The individual phase medians need not add up to the total median.

## Data source

[Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) for January 11 and 14, 2024. Converted to exact fixed-point units and grouped by pair. See the [archive checksums](../../bench/engines/market_archives.py) and [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). Data derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
