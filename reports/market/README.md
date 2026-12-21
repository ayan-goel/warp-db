# Historical spot turnover

[Hardware and revision](manifest.json) · [Source counts, totals and setup](cases.json) · [Individual timings](samples.jsonl) · [Method](../../docs/decisions/048-historical-market.md)

Rank the ten busiest pairs among 12 USDT spot markets by the sum of price times quantity from noon to midnight UTC. Both dates include every individual execution in each archive. The source has no portfolio labels. Pair IDs follow alphabetical order.

![Median host-input latency for WarpDB, DuckDB and cuDF](comparison.png)

## Host input to host results

The chart uses the lowest measured median for each engine on each date. Speedups divide the competitor median by WarpDB pinned latency.

| UTC date | WarpDB ms | DuckDB plan | DuckDB ms | Speedup | cuDF plan | cuDF ms | Speedup |
|---|---:|---|---:|---:|---|---:|---:|
| 2024-01-11 | 1.8660 | DuckDB table | 6.8155 | 3.65× | cuDF partition | 19.7405 | 10.58× |
| 2024-01-14 | 0.8052 | DuckDB table | 3.6040 | 4.48× | cuDF partition | 11.4000 | 14.16× |

## Timing and correctness

One Modal A10 and four CPU cores. DuckDB 2.0.1 uses four threads and prepared SQL over registered full-day columns, afternoon columns or a materialized afternoon table. cuDF 25.10.00 uses Python dataframe operations on the full day or the afternoon. Host runs include cuDF construction and upload on every call. Resident runs keep GPU data between calls.

WarpDB uses time partitions, packed quantities by price and a fused CUDA Graph. The clock includes any per-call upload, aggregation, GPU completion and ranking on the host with ties broken by pair ID. Every call must match all 12 counts and totals computed in decimal from the original files. Five warmups follow the first call. The next 30 rounds shuffle the plans with a fixed seed. SD is the sample standard deviation.

Setup is a single observation per plan. It includes WarpDB registration and packing, DuckDB preparation and table creation where used, cuDF resident uploads and any explicit afternoon selection. DuckDB view registration, common download, decompression, parsing, unit conversion and validation are excluded. Full-day host cuDF needs no separate setup. No plan caches the answer.

## 2024-01-11

5,315,708 of 8,758,816 trades qualified. WarpDB packed 61.27 MiB and uploaded 17.59 MiB per pinned execution. The resident plan uploaded the entire image once.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms | Setup ms |
|---|---:|---:|---:|---:|---:|---:|
| WarpDB pinned | 1.8660 | 2.2400 | 1.7571 | 0.4583 | 2.2030 | 722.2535 |
| WarpDB resident | 0.5474 | 0.5545 | 0.5427 | 0.0125 | 0.5240 | 714.1423 |
| DuckDB full | 17.9751 | 18.3246 | 18.0425 | 0.3094 | 18.0563 | 1.0181 |
| DuckDB partition | 14.6790 | 15.0701 | 14.7177 | 0.3182 | 14.8555 | 35.7212 |
| DuckDB table | 6.8155 | 6.9903 | 6.8201 | 0.0918 | 7.2827 | 85.9316 |
| cuDF full | 44.2166 | 48.5768 | 45.0788 | 2.9978 | 48.0484 | 0.0000 |
| cuDF partition | 19.7405 | 24.1154 | 20.3533 | 1.4128 | 122.5929 | 34.9893 |
| cuDF resident full | 16.0894 | 19.2210 | 16.6443 | 1.2412 | 42.2775 | 28.0212 |
| cuDF resident partition | 8.1218 | 10.3033 | 8.3954 | 0.7089 | 8.2100 | 44.6073 |

Estimated break-even against the materialized DuckDB table is **129 queries**. Divide 636.322 ms of extra pinned setup by 4.9495 ms saved per call and round up. This assumes repeated execution on one unchanged snapshot and uses one setup observation per plan.

## 2024-01-14

2,455,688 of 3,944,801 trades qualified. WarpDB packed 26.25 MiB and uploaded 7.10 MiB per pinned execution. The resident plan uploaded the entire image once.

| Plan | Median ms | p95 ms | Mean ms | SD ms | First ms | Setup ms |
|---|---:|---:|---:|---:|---:|---:|
| WarpDB pinned | 0.8052 | 0.9494 | 0.7426 | 0.2074 | 0.9990 | 302.3525 |
| WarpDB resident | 0.2255 | 0.2314 | 0.2218 | 0.0116 | 0.2013 | 289.3177 |
| DuckDB full | 8.9748 | 9.1570 | 8.9739 | 0.1614 | 9.1902 | 1.0758 |
| DuckDB partition | 7.3715 | 7.7924 | 7.3855 | 0.1898 | 8.4501 | 13.5350 |
| DuckDB table | 3.6040 | 3.8605 | 3.6330 | 0.1758 | 3.7541 | 55.9114 |
| cuDF full | 24.4720 | 27.4599 | 25.0144 | 1.6648 | 26.3566 | 0.0000 |
| cuDF partition | 11.4000 | 14.4166 | 11.9451 | 1.6674 | 12.2955 | 12.6069 |
| cuDF resident full | 10.1808 | 12.9337 | 10.5098 | 0.9189 | 10.5387 | 10.3813 |
| cuDF resident partition | 5.7392 | 6.6776 | 5.8834 | 0.4750 | 5.7399 | 17.2657 |

Estimated break-even against the materialized DuckDB table is **89 queries**. Divide 246.441 ms of extra pinned setup by 2.7988 ms saved per call and round up. This assumes repeated execution on one unchanged snapshot and uses one setup observation per plan.

## Data attribution

Source · [Binance Vision daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) ([field definitions](https://github.com/binance/binance-public-data#trades), [archive checksums](../../bench/engines/market_archives.py)). We converted timestamps to milliseconds since midnight and prices and quantities to fixed-point integers, then computed turnover in ten-millionths of USDT. Data derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).
