# Host-to-host query latency

[Hardware and build](manifest.json) · [Inputs and exact answers](cases.json) · [Verified samples](engines.jsonl) · [Reproduction](../../SPEC.md#engine-comparisons)

![Engine medians](comparison.svg)

The table uses the lower observed median of two explicit trade plans per engine. Q3 and Q6 have one plan each. These are retrospective comparisons on generated inputs. There is no automatic plan selection.

| Workload | WarpDB ms | DuckDB ms | cuDF ms | Fastest median |
|---|---:|---:|---:|---|
| Trade tape | 7.443 | 23.995 | 46.343 | WarpDB |
| Selective tape | 7.211 | 13.138 | 41.903 | WarpDB |
| Hot tape | 9.136 | 14.154 | 94.431 | WarpDB |
| Q6-derived · 1× | 4.420 | 3.109 | 15.007 | DuckDB |
| Q6-derived · 4× | 15.426 | 6.461 | 39.563 | DuckDB |
| Q3-derived · 1× | 5.777 | 10.647 | 34.664 | WarpDB |
| Q3-derived · 4× | 20.965 | 20.691 | 88.709 | DuckDB |

## Method

One T4, four CPU cores, DuckDB 2.0.1 with four threads and cuDF 25.10.00. Times start with host columns available and end with Python integer results. They include GPU allocation, upload, computation, synchronization and result retrieval. The resident cuDF rows below start with device tables and are excluded from the chart.

WarpDB uses typed, compiled plans. DuckDB executes prepared SQL over registered NumPy arrays. cuDF executes Python dataframe expressions. Input generation, engine startup, host registration, SQL preparation and validation are outside the timer. cuDF dataframe construction from host columns is included except for the separately labeled resident measurements. All methods run in one process and can reuse runtime caches.

Each plan has a recorded first call followed by five warmups. Thirty shuffled rounds use seed 42. Every invocation must return the same exact answer as the original DuckDB query. First calls share process state. Standard deviation is the sample standard deviation. The p95 is the 29th ordered observation.

Trade inputs have 1,048,576 trades. The default, selective and hot cases target 50%, 5% and 90% timestamp selectivity. The unmarked plans aggregate by symbol before the label join. Rows marked join use the original join followed by grouping. The Q6 and Q3 derivatives use 1,048,576 and 4,194,304 line items. WarpDB exploits dense zero-based IDs for Q3. These are custom workloads with integer arithmetic and synthetic dates. See the [schema and assumptions](../../docs/decisions/014-analytics.md).

## All measured plans

| Input | Engine | Median ms | p95 ms | Mean ms | SD ms | First ms |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 7.443 | 34.783 | 10.452 | 7.768 | 27.737 |
| Trade tape | DuckDB | 23.995 | 27.476 | 24.043 | 2.410 | 20.253 |
| Trade tape | cuDF | 46.343 | 250.860 | 83.198 | 73.909 | 35.455 |
| Trade tape | cuDF resident | 43.257 | 166.672 | 66.089 | 50.952 | 24.669 |
| Trade tape | WarpDB join | 16.204 | 33.552 | 19.857 | 6.593 | 15.504 |
| Trade tape | DuckDB join | 81.869 | 87.592 | 81.184 | 5.553 | 71.476 |
| Trade tape | cuDF join | 65.429 | 263.950 | 103.614 | 81.453 | 435.458 |
| Trade tape | cuDF resident join | 29.855 | 190.722 | 68.920 | 61.567 | 25.773 |
| Selective tape | WarpDB | 7.211 | 28.870 | 10.011 | 6.982 | 48.153 |
| Selective tape | DuckDB | 13.459 | 17.075 | 13.906 | 1.654 | 14.164 |
| Selective tape | cuDF | 42.658 | 133.852 | 58.543 | 40.865 | 38.919 |
| Selective tape | cuDF resident | 21.511 | 96.222 | 35.649 | 33.563 | 52.947 |
| Selective tape | WarpDB join | 13.095 | 34.735 | 16.954 | 8.246 | 14.844 |
| Selective tape | DuckDB join | 13.138 | 18.511 | 13.362 | 1.822 | 11.949 |
| Selective tape | cuDF join | 41.903 | 139.490 | 56.222 | 41.889 | 48.491 |
| Selective tape | cuDF resident join | 15.333 | 73.163 | 22.861 | 17.478 | 15.043 |
| Hot tape | WarpDB | 9.136 | 26.023 | 13.214 | 7.235 | 10.719 |
| Hot tape | DuckDB | 14.154 | 17.328 | 14.486 | 1.167 | 13.400 |
| Hot tape | cuDF | 94.431 | 179.472 | 93.686 | 49.622 | 282.105 |
| Hot tape | cuDF resident | 49.420 | 188.692 | 83.586 | 77.557 | 148.187 |
| Hot tape | WarpDB join | 16.820 | 35.099 | 20.615 | 8.898 | 21.228 |
| Hot tape | DuckDB join | 228.336 | 236.187 | 226.209 | 8.800 | 232.091 |
| Hot tape | cuDF join | 113.230 | 366.406 | 146.670 | 99.899 | 317.197 |
| Hot tape | cuDF resident join | 43.553 | 208.994 | 77.861 | 57.851 | 175.482 |
| Q6-derived · 1× | WarpDB | 4.420 | 19.113 | 6.569 | 5.076 | 5.254 |
| Q6-derived · 1× | DuckDB | 3.109 | 3.365 | 3.120 | 0.162 | 3.154 |
| Q6-derived · 1× | cuDF | 15.007 | 127.988 | 33.055 | 36.591 | 44.729 |
| Q6-derived · 1× | cuDF resident | 7.019 | 13.003 | 8.016 | 2.026 | 9.375 |
| Q3-derived · 1× | WarpDB | 5.777 | 26.165 | 9.658 | 8.512 | 5.960 |
| Q3-derived · 1× | DuckDB | 10.647 | 13.047 | 10.973 | 1.151 | 11.377 |
| Q3-derived · 1× | cuDF | 34.664 | 232.370 | 74.803 | 68.495 | 84.911 |
| Q3-derived · 1× | cuDF resident | 19.327 | 64.246 | 27.717 | 16.860 | 17.764 |
| Q6-derived · 4× | WarpDB | 15.426 | 32.871 | 17.345 | 6.231 | 32.452 |
| Q6-derived · 4× | DuckDB | 6.461 | 7.509 | 6.590 | 0.403 | 6.342 |
| Q6-derived · 4× | cuDF | 39.563 | 205.432 | 77.050 | 58.380 | 172.183 |
| Q6-derived · 4× | cuDF resident | 12.485 | 146.291 | 27.324 | 40.122 | 36.982 |
| Q3-derived · 4× | WarpDB | 20.965 | 40.362 | 24.559 | 7.889 | 32.129 |
| Q3-derived · 4× | DuckDB | 20.691 | 22.872 | 20.885 | 1.263 | 24.448 |
| Q3-derived · 4× | cuDF | 88.709 | 236.866 | 111.866 | 62.373 | 264.028 |
| Q3-derived · 4× | cuDF resident | 31.302 | 159.965 | 56.003 | 43.335 | 62.304 |
