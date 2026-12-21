# E1 · End-to-end query latency

[Raw samples](latency.jsonl) · [Run manifest](manifest.json)

Each query starts with 65,536 trades and 1,048,576 labels in host memory. The six modes change how the GPU expands 1,048,576 matches. The host clock includes allocation, transfers, selection, probing, schedule construction, expansion, finalization, synchronization and teardown. Input generation, checksums and CPU verification are outside the interval.

Graph mode captures and instantiates a graph for each query and replays it once. Its time includes that setup. Reusing a graph across queries would require a separate measurement.

![Median query latency](latency.svg)

## Comparison with the fastest conventional mode

For each input, the baseline has the lowest median among rows, tiles, graph and grid-stride. Speedup divides that median by the candidate median. Values below 1× indicate a slowdown. Positive p95 changes mean higher tail latency relative to the same baseline.

| Input | Baseline | Median (ms) | Persistent | p95 change | Tasks | p95 change |
|---|---|---:|---:|---:|---:|---:|
| Ordered · Uniform | Graph | 8.3608 | 1.0906× | -8.33% | 0.9008× | -6.37% |
| Ordered · Concentrated | Tiles | 10.898 | 1.0734× | +20.67% | 1.0989× | -12.98% |
| Ordered · Single key | Grid-stride | 7.244 | 0.9210× | +44.43% | 0.9000× | +92.45% |
| Shuffled · Uniform | Tiles | 7.1314 | 0.9140× | -16.58% | 0.8453× | +6.83% |
| Shuffled · Concentrated | Grid-stride | 7.1834 | 0.8056× | +104.47% | 0.7261× | +53.17% |
| Shuffled · Single key | Grid-stride | 8.1841 | 1.1656× | -16.29% | 0.8745× | -11.66% |

These are descriptive ratios on the same six workloads used to select the baselines. Small differences may reflect run-to-run noise. Automatic routing requires independent held-out inputs, all correctness checks, at least 10% lower median latency and at most 5% p95 regression. This run alone cannot qualify a default policy.

## Verified samples

All times are milliseconds. Cold is the first call per configuration in one shared process. It excludes Modal worker startup. After five warmups, each configuration contributes 30 measured calls in randomized mode order. The p95 is the 29th sorted observation.

| Input | Mode | Cold | Median | p95 | Mean | Range |
|---|---|---:|---:|---:|---:|---:|
| Ordered · Uniform | Rows | 374.53 | 9.3941 | 50.445 | 16.135 | 7.9006–53.124 |
| Ordered · Uniform | Tiles | 10.693 | 8.5333 | 37.045 | 14.595 | 6.7407–56.295 |
| Ordered · Uniform | Graph | 9.2396 | 8.3608 | 29.758 | 12.239 | 6.853–36.459 |
| Ordered · Uniform | Grid-stride | 15.684 | 8.4269 | 42.819 | 12.262 | 6.8125–44.108 |
| Ordered · Uniform | Persistent | 8.8013 | 7.666 | 27.279 | 11.617 | 6.7042–64.399 |
| Ordered · Uniform | Tasks | 9.6841 | 9.2812 | 27.862 | 11.901 | 7.7501–36.53 |
| Ordered · Concentrated | Rows | 5.8396 | 11.25 | 57.215 | 16.406 | 7.9104–65.212 |
| Ordered · Concentrated | Tiles | 6.9503 | 10.898 | 36.705 | 15.105 | 6.6962–55.956 |
| Ordered · Concentrated | Graph | 7.068 | 12.607 | 51.639 | 17.026 | 6.7835–65.806 |
| Ordered · Concentrated | Grid-stride | 6.8018 | 14.591 | 56.609 | 18.646 | 6.8496–60.105 |
| Ordered · Concentrated | Persistent | 6.8711 | 10.153 | 44.291 | 15.841 | 6.6819–50.878 |
| Ordered · Concentrated | Tasks | 6.8774 | 9.9172 | 31.941 | 13.385 | 6.7716–35.982 |
| Ordered · Single key | Rows | 235.73 | 244.66 | 272.29 | 246.96 | 236.31–281.59 |
| Ordered · Single key | Tiles | 6.939 | 8.0056 | 39.09 | 13.282 | 6.8563–40.309 |
| Ordered · Single key | Graph | 7.083 | 8.6175 | 34.271 | 15.397 | 6.7964–58.137 |
| Ordered · Single key | Grid-stride | 6.7783 | 7.244 | 22.617 | 10.203 | 6.7903–25.191 |
| Ordered · Single key | Persistent | 6.9565 | 7.8655 | 32.665 | 12.64 | 6.8385–37.368 |
| Ordered · Single key | Tasks | 6.8015 | 8.0488 | 43.525 | 13.412 | 6.7697–45.589 |
| Shuffled · Uniform | Rows | 5.6776 | 8.0064 | 31.484 | 12.307 | 7.6328–36.637 |
| Shuffled · Uniform | Tiles | 6.8512 | 7.1314 | 42.032 | 12.678 | 6.7479–47.274 |
| Shuffled · Uniform | Graph | 8.1796 | 7.8225 | 34.793 | 12.184 | 6.7947–46.306 |
| Shuffled · Uniform | Grid-stride | 11.169 | 7.3081 | 23.261 | 11.064 | 6.7014–29.185 |
| Shuffled · Uniform | Persistent | 9.684 | 7.8027 | 35.064 | 12.64 | 6.7257–57.583 |
| Shuffled · Uniform | Tasks | 10.328 | 8.4366 | 44.904 | 12.836 | 7.846–45.402 |
| Shuffled · Concentrated | Rows | 12.641 | 9.4345 | 46.325 | 13.777 | 7.7592–49.892 |
| Shuffled · Concentrated | Tiles | 6.9364 | 8.929 | 25.909 | 11.364 | 6.8005–39.792 |
| Shuffled · Concentrated | Graph | 7.0941 | 9.5768 | 34.673 | 12.821 | 6.8663–44.977 |
| Shuffled · Concentrated | Grid-stride | 10.3 | 7.1834 | 26.248 | 10.817 | 6.7814–40.759 |
| Shuffled · Concentrated | Persistent | 6.8605 | 8.9172 | 53.67 | 16.671 | 6.7896–55.78 |
| Shuffled · Concentrated | Tasks | 9.0296 | 9.8929 | 40.204 | 15.843 | 7.8514–52.351 |
| Shuffled · Single key | Rows | 267.02 | 237.22 | 250.84 | 238.32 | 231.2–251.79 |
| Shuffled · Single key | Tiles | 28.289 | 8.2255 | 43.012 | 15.829 | 6.8663–45.258 |
| Shuffled · Single key | Graph | 38.107 | 8.4733 | 34.789 | 12.541 | 6.7874–39.732 |
| Shuffled · Single key | Grid-stride | 11.677 | 8.1841 | 37.77 | 13.311 | 6.8557–55.188 |
| Shuffled · Single key | Persistent | 10.656 | 7.0215 | 31.616 | 10.888 | 6.8069–33.095 |
| Shuffled · Single key | Tasks | 8.5162 | 9.3582 | 33.366 | 14.172 | 6.7933–68.851 |
