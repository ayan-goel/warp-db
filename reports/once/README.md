# One-off spot turnover

[Hardware and build](manifest.json) · [Inputs, answers and SQL plans](cases.json) · [Request timings](samples.jsonl) · [Design](../../docs/decisions/049-one-off-market.md)

Rank the ten largest afternoon turnovers among 12 USDT pairs. Start from the same four full-day host columns in a warm process. Pay for every request's binding, selection, allocation, transfers, aggregation, ranking and cleanup. Only the source data, engine runtimes and connection persist. Common archive I/O and decimal conversion are excluded.

![One-off setup-inclusive comparison](comparison.png)

One NVIDIA A10, four CPU cores, DuckDB 2.0.1 and cuDF 25.10.00. DuckDB registers and releases a view on each request. Compare ordinary SQL with an unsigned byte grouping key. cuDF either filters on the GPU or selects rows on the host before building its dataframe. The chart takes the lower median per competitor per day.

WarpDB CPU scans the columns in one pass using one or four threads. WarpDB GPU validates and locates contiguous ranges on the CPU and reduces on the GPU. The two packed GPU controls each build a reusable plan for one execution. This differs from the [prepared benchmark](../market/README.md), which times subsequent calls.

All 12 sums and counts must match the original decimal records after every request. First is the initial call for that day and plan. Five warmup rounds precede 30 measured rounds in shuffled order. All calls use fresh bindings. SD is sample standard deviation.

## 2024-01-11

Read 8,758,816 trades. The afternoon contains 5,315,708. Both packed plans build 61.27 MiB and upload 17.59 MiB per request.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms |
|---|---:|---:|---:|---:|---:|
| WarpDB CPU 4 | 4.722 | 8.036 | 5.213 | 2.219 | 4.738 |
| WarpDB CPU 1 | 14.249 | 15.192 | 14.359 | 0.555 | 15.552 |
| WarpDB GPU | 14.706 | 15.154 | 14.696 | 0.317 | 16.144 |
| WarpDB histogram | 272.926 | 281.315 | 272.244 | 5.333 | 292.245 |
| WarpDB sort | 721.295 | 751.161 | 723.063 | 12.017 | 741.288 |
| DuckDB regular | 20.585 | 22.634 | 20.677 | 0.839 | 20.983 |
| DuckDB narrow | 14.374 | 14.999 | 14.410 | 0.329 | 15.969 |
| cuDF full | 47.850 | 50.836 | 48.253 | 2.175 | 156.232 |
| cuDF filtered | 61.491 | 64.272 | 61.245 | 2.212 | 65.601 |

### Matched requests

| Plan | Control | Median speedup | Faster rounds |
|---|---|---:|---:|
| WarpDB CPU 4 | DuckDB narrow | 3.04× | 29/30 |
| WarpDB CPU 4 | cuDF full | 10.13× | 30/30 |
| WarpDB GPU | DuckDB narrow | 0.98× | 7/30 |
| WarpDB GPU | cuDF full | 3.25× | 30/30 |
| WarpDB histogram | WarpDB sort | 2.64× | 30/30 |

### Packed GPU setup

| Builder | Median registration ms | Median preparation ms |
|---|---:|---:|
| WarpDB histogram | 89.106 | 180.824 |
| WarpDB sort | 89.086 | 628.960 |

Registration validates and owns the tape. Preparation includes layout construction, allocation and graph capture. Each row above is timed inside a complete request. The individual phase medians need not add up to the total median.

## 2024-01-14

Read 3,944,801 trades. The afternoon contains 2,455,688. Both packed plans build 26.25 MiB and upload 7.10 MiB per request.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms |
|---|---:|---:|---:|---:|---:|
| WarpDB CPU 4 | 2.237 | 3.433 | 2.369 | 0.421 | 2.286 |
| WarpDB CPU 1 | 6.380 | 7.235 | 6.328 | 0.574 | 6.584 |
| WarpDB GPU | 7.092 | 7.675 | 7.210 | 1.235 | 7.544 |
| WarpDB histogram | 110.782 | 120.084 | 111.534 | 3.615 | 126.662 |
| WarpDB sort | 295.307 | 309.400 | 296.561 | 5.513 | 296.118 |
| DuckDB regular | 10.944 | 11.448 | 10.885 | 0.464 | 10.811 |
| DuckDB narrow | 7.952 | 8.428 | 8.026 | 0.391 | 8.783 |
| cuDF full | 26.263 | 35.009 | 26.670 | 2.930 | 26.047 |
| cuDF filtered | 27.285 | 31.821 | 28.325 | 4.876 | 27.944 |

### Matched requests

| Plan | Control | Median speedup | Faster rounds |
|---|---|---:|---:|
| WarpDB CPU 4 | DuckDB narrow | 3.55× | 30/30 |
| WarpDB CPU 4 | cuDF full | 11.74× | 30/30 |
| WarpDB GPU | DuckDB narrow | 1.12× | 29/30 |
| WarpDB GPU | cuDF full | 3.70× | 30/30 |
| WarpDB histogram | WarpDB sort | 2.67× | 30/30 |

### Packed GPU setup

| Builder | Median registration ms | Median preparation ms |
|---|---:|---:|
| WarpDB histogram | 30.644 | 78.669 |
| WarpDB sort | 30.960 | 262.749 |

Registration validates and owns the tape. Preparation includes layout construction, allocation and graph capture. Each row above is timed inside a complete request. The individual phase medians need not add up to the total median.

## Data source

[Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) for January 11 and 14, 2024. Converted to exact fixed-point units and grouped by pair. See the [archive checksums](../../bench/engines/market_archives.py) and [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). Data derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
