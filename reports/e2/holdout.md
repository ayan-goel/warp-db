# E1 · Held-out probe order

[Raw query timings](holdout.jsonl)

**Keep automatic routing disabled.** 0 of 14 comparisons met both numerical thresholds. This probe order was held out from the original tile sweep. Other diagnostics share this seed and all inputs use the same query shape. A default change still requires independent query shapes and the remaining correctness checks.

## Routing thresholds

Each baseline has the lowest median among rows, tiles, graph and grid-stride on that input. Speedup is baseline median divided by candidate median. A pass requires at least 10% lower median and at most 5% higher p95 versus that same baseline. Positive time changes indicate regressions. These descriptive comparisons cannot resolve differences within timing noise.

| Input | Baseline | Candidate | Speedup | Median change | p95 change | Thresholds |
|---|---|---|---:|---:|---:|---|
| Uniform 1× | Tiles | Persistent | 1.0023× | -0.23% | +4.23% | Fail |
| Uniform 1× | Tiles | Tasks | 0.9402× | +6.36% | +7.04% | Fail |
| Uniform 2× | Graph | Persistent | 0.9854× | +1.48% | -32.46% | Fail |
| Uniform 2× | Graph | Tasks | 0.9187× | +8.85% | -11.63% | Fail |
| Uniform 4× | Graph | Persistent | 0.9470× | +5.60% | -12.11% | Fail |
| Uniform 4× | Graph | Tasks | 0.9366× | +6.76% | -23.54% | Fail |
| Concentrated 1× | Tiles | Persistent | 0.9773× | +2.32% | +27.05% | Fail |
| Concentrated 1× | Tiles | Tasks | 0.8955× | +11.67% | +95.09% | Fail |
| Concentrated 2× | Grid-stride | Persistent | 0.9637× | +3.77% | +15.38% | Fail |
| Concentrated 2× | Grid-stride | Tasks | 0.9679× | +3.31% | -2.49% | Fail |
| Concentrated 4× | Grid-stride | Persistent | 0.9880× | +1.22% | +27.12% | Fail |
| Concentrated 4× | Grid-stride | Tasks | 0.9306× | +7.46% | +15.28% | Fail |
| Single key 1× | Graph | Persistent | 0.9588× | +4.30% | -12.73% | Fail |
| Single key 1× | Graph | Tasks | 0.9836× | +1.66% | +2.67% | Fail |

## End-to-end query latency

The 1× input has 65,536 trades and 1,048,576 labels. Both tables scale together. Every input uses shuffle seed 2027, 128 threads per block and 4,096 matches per output tile where applicable. Timings include allocation, transfers, schedule setup, GPU work, synchronization and teardown. Graph mode captures and instantiates the graph on each call. CPU checks run outside the interval.

All times are milliseconds. Cold is the first call per configuration in a shared process. Five warmups precede 30 interleaved measured calls. The median limits outlier influence, p95 is the 29th sorted observation and the range spans the minimum and maximum.

| Input | Mode | Cold | Median | p95 | Mean | Range |
|---|---|---:|---:|---:|---:|---:|
| Uniform 1× | Rows | 9.7086 | 10.01 | 32.178 | 14.364 | 7.7532–49.801 |
| Uniform 1× | Tiles | 8.8344 | 8.9678 | 24.666 | 13.395 | 6.7341–64.029 |
| Uniform 1× | Graph | 8.8531 | 9.117 | 21.879 | 10.533 | 6.8524–25.538 |
| Uniform 1× | Grid-stride | 8.8915 | 9.107 | 38.343 | 13.891 | 6.8655–45.006 |
| Uniform 1× | Persistent | 8.8238 | 8.9472 | 25.709 | 12.573 | 6.8661–46.091 |
| Uniform 1× | Tasks | 5.4179 | 9.5381 | 26.404 | 12.969 | 7.9041–48.639 |
| Uniform 2× | Rows | 19.631 | 19.831 | 41.662 | 24.644 | 19.519–44.604 |
| Uniform 2× | Tiles | 18.707 | 20.499 | 50.06 | 24.212 | 17.616–60.316 |
| Uniform 2× | Graph | 17.727 | 17.996 | 48.435 | 24.302 | 17.663–74.77 |
| Uniform 2× | Grid-stride | 17.682 | 19.021 | 43.06 | 21.949 | 17.638–43.961 |
| Uniform 2× | Persistent | 48.916 | 18.263 | 32.713 | 20.463 | 17.659–33.077 |
| Uniform 2× | Tasks | 19.721 | 19.589 | 42.8 | 23.296 | 18.612–45.39 |
| Uniform 4× | Rows | 47.521 | 41.996 | 61.898 | 45.296 | 38.963–69.784 |
| Uniform 4× | Tiles | 35.8 | 39.327 | 52.801 | 40.341 | 35.087–56.978 |
| Uniform 4× | Graph | 36.595 | 36.807 | 75.499 | 40.949 | 34.971–89.888 |
| Uniform 4× | Grid-stride | 35.13 | 37.749 | 56.446 | 42.304 | 35.078–65.299 |
| Uniform 4× | Persistent | 41.791 | 38.866 | 66.357 | 43.477 | 35.086–76.632 |
| Uniform 4× | Tasks | 26.565 | 39.297 | 57.728 | 42.943 | 36.952–70.504 |
| Concentrated 1× | Rows | 9.5671 | 9.4175 | 22.692 | 13.159 | 7.8237–37.902 |
| Concentrated 1× | Tiles | 8.8771 | 8.8664 | 16.051 | 10.233 | 6.8534–42.656 |
| Concentrated 1× | Graph | 9.0182 | 9.0145 | 21.961 | 12.52 | 6.7709–65.757 |
| Concentrated 1× | Grid-stride | 8.8756 | 8.9578 | 34.19 | 13.402 | 6.8704–41.682 |
| Concentrated 1× | Persistent | 9.0091 | 9.0724 | 20.394 | 10.758 | 6.837–28.372 |
| Concentrated 1× | Tasks | 170.8 | 9.901 | 31.314 | 13.72 | 7.9038–33.371 |
| Concentrated 2× | Rows | 21.116 | 19.076 | 35.241 | 23.015 | 17.97–38.65 |
| Concentrated 2× | Tiles | 17.884 | 18.754 | 28.362 | 21.185 | 17.36–39.387 |
| Concentrated 2× | Graph | 17.432 | 18.171 | 37.589 | 21.275 | 17.367–41.071 |
| Concentrated 2× | Grid-stride | 39.587 | 17.742 | 30.576 | 20.56 | 17.387–41.165 |
| Concentrated 2× | Persistent | 17.37 | 18.41 | 35.28 | 21.007 | 17.371–39.889 |
| Concentrated 2× | Tasks | 9.0526 | 18.33 | 29.813 | 21.538 | 18.239–42.331 |
| Concentrated 4× | Rows | 35.483 | 37.249 | 53.643 | 39.937 | 35.389–66.226 |
| Concentrated 4× | Tiles | 39.896 | 35.875 | 56.648 | 39.153 | 34.367–63.157 |
| Concentrated 4× | Graph | 34.508 | 35.754 | 61.612 | 41.307 | 34.366–74.159 |
| Concentrated 4× | Grid-stride | 36.638 | 35.02 | 48.265 | 37.259 | 34.356–52.181 |
| Concentrated 4× | Persistent | 34.778 | 35.447 | 61.356 | 39.174 | 33.159–69.881 |
| Concentrated 4× | Tasks | 16.874 | 37.632 | 55.642 | 41.74 | 36.006–84.909 |
| Single key 1× | Rows | 231.32 | 236.85 | 248.61 | 237.74 | 229.08–261.98 |
| Single key 1× | Tiles | 8.8288 | 9.5112 | 21.591 | 12.058 | 8.8117–26.257 |
| Single key 1× | Graph | 13.707 | 9.0283 | 29.325 | 12.144 | 8.7873–32.41 |
| Single key 1× | Grid-stride | 8.8292 | 9.1854 | 32.119 | 13.763 | 6.8597–47.747 |
| Single key 1× | Persistent | 11.705 | 9.4167 | 25.59 | 12.901 | 8.1424–42.779 |
| Single key 1× | Tasks | 10.018 | 9.1784 | 30.109 | 13.261 | 9.0349–36.826 |
