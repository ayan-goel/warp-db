# E2 · Join materialization and task scheduling

[Pipeline samples](pipeline.jsonl) · [Task samples](dag.jsonl) · [All configurations and statistics](ablations.csv)

Each cell has 30 verified measurements after five warmups. The tables use 128 threads, 4,096 matches per tile and occupancy-derived persistent grids. Direct launches use one block per tile. The CSV includes the geometry sweeps, single-worker tests, median, nearest-rank p95, mean and min–max spread. All times are milliseconds.

Each timing cell shows **device median / device p95 / host median**. Ratios divide the first device median by the second. Above 1× favors the second method. These stage measurements do not establish an end-to-end routing decision.

## Join expansion and grouping

Separate launches write and consume row pairs. Combined dispatch does the same work in one persistent kernel with a block barrier per tile. That comparison includes cache locality and scheduling effects alongside launch count. Fusion avoids the pair buffer. Host time spans submission through synchronization. Input setup, clearing aggregates and validation are outside the interval.

| Input | Backend | Separate | Fused | Combined | Separate / fused | Separate / combined |
|---|---|---:|---:|---:|---:|---:|
| 1× uniform | direct | 0.27224 / 0.28038 / 0.27753 | 0.094128 / 0.10429 / 0.099215 | — | 2.892× | — |
| 1× uniform | persistent | 0.26389 / 0.27034 / 0.26864 | 0.09528 / 0.10397 / 0.1006 | 0.25794 / 0.2647 / 0.26322 | 2.770× | 1.023× |
| 1× concentrated | direct | 0.29486 / 0.3031 / 0.30052 | 0.07944 / 0.088064 / 0.084283 | — | 3.712× | — |
| 1× concentrated | persistent | 0.25022 / 0.25808 / 0.25589 | 0.08016 / 0.087872 / 0.086298 | 0.2463 / 0.25462 / 0.25177 | 3.122× | 1.016× |
| 1× concentrated held out | direct | 0.30997 / 0.31757 / 0.31589 | 0.11554 / 0.12349 / 0.12115 | — | 2.683× | — |
| 1× concentrated held out | persistent | 0.27187 / 0.2793 / 0.27686 | 0.11965 / 0.12947 / 0.12509 | 0.26814 / 0.27699 / 0.27369 | 2.272× | 1.014× |
| 2× uniform | direct | 0.53126 / 0.5408 / 0.53662 | 0.18323 / 0.19158 / 0.18864 | — | 2.899× | — |
| 2× uniform | persistent | 0.50707 / 0.51462 / 0.51237 | 0.18562 / 0.1945 / 0.19072 | 0.50541 / 0.50995 / 0.51074 | 2.732× | 1.003× |
| 2× concentrated | direct | 0.57344 / 0.58045 / 0.57891 | 0.14965 / 0.15613 / 0.15497 | — | 3.832× | — |
| 2× concentrated | persistent | 0.48778 / 0.49709 / 0.49324 | 0.15189 / 0.15974 / 0.15714 | 0.48326 / 0.49136 / 0.48848 | 3.211× | 1.009× |
| 2× concentrated held out | direct | 0.59981 / 0.6041 / 0.60506 | 0.20874 / 0.21722 / 0.21413 | — | 2.874× | — |
| 2× concentrated held out | persistent | 0.52267 / 0.52886 / 0.52812 | 0.21003 / 0.22118 / 0.21533 | 0.51286 / 0.52477 / 0.5186 | 2.489× | 1.019× |
| 4× uniform | direct | 1.0476 / 1.0588 / 1.0535 | 0.36157 / 0.37104 / 0.36711 | — | 2.898× | — |
| 4× uniform | persistent | 1.0128 / 1.0228 / 1.0182 | 0.36518 / 0.37507 / 0.37043 | 1.0189 / 1.0304 / 1.0246 | 2.773× | 0.994× |
| 4× concentrated | direct | 1.1264 / 1.137 / 1.1329 | 0.28894 / 0.29702 / 0.29538 | — | 3.898× | — |
| 4× concentrated | persistent | 0.93798 / 0.95062 / 0.94451 | 0.2941 / 0.30339 / 0.29995 | 0.93136 / 0.9401 / 0.93746 | 3.189× | 1.007× |
| 4× concentrated held out | direct | 1.1458 / 1.1547 / 1.1525 | 0.35221 / 0.3608 / 0.35818 | — | 3.253× | — |
| 4× concentrated held out | persistent | 0.98422 / 0.99565 / 0.98969 | 0.35448 / 0.36371 / 0.36143 | 0.96979 / 0.98099 / 0.97609 | 2.777× | 1.015× |

## Scheduling the same task graph

All policies use the same 49 tasks on concentrated inputs. Device time covers the worker kernel. The host stage includes graph setup and completion checks. Held-out rows shuffle probes with seed 2027 and preserve all matches.

| Input | Counter | Hints | Stealing | Counter / hints | Counter / stealing |
|---|---:|---:|---:|---:|---:|
| 1× ordered | 0.20021 / 0.20262 / 0.23331 | 0.20102 / 0.20413 / 0.23878 | 0.20286 / 0.2079 / 0.24792 | 0.996× | 0.987× |
| 1× held out | 0.49098 / 0.52019 / 0.52261 | 0.49562 / 0.5072 / 0.53337 | 0.49224 / 0.50643 / 0.54093 | 0.991× | 0.997× |
| 2× ordered | 0.24091 / 0.24266 / 0.27558 | 0.24198 / 0.2449 / 0.27986 | 0.24574 / 0.24781 / 0.28813 | 0.996× | 0.980× |
| 2× held out | 0.70013 / 0.71747 / 0.73574 | 0.69858 / 0.71901 / 0.74003 | 0.70381 / 0.71955 / 0.75289 | 1.002× | 0.995× |
| 4× ordered | 0.36202 / 0.36454 / 0.39562 | 0.36064 / 0.36294 / 0.39809 | 0.36275 / 0.36659 / 0.40975 | 1.004× | 0.998× |
| 4× held out | 0.69995 / 0.71635 / 0.733 | 0.69747 / 0.72339 / 0.73867 | 0.69427 / 0.72054 / 0.74235 | 1.004× | 1.008× |
