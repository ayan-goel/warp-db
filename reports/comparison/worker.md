# E1 · Block finish times

[Raw block intervals](worker.jsonl)

Each ordered input has one instrumented launch per mode. Rows assigns one probe per lane. Tiles assigns 4,096 matching pairs per block. Both use 128 threads per block and verify all 1,024 portfolio aggregates after each launch.

![Finish times by block rank](worker.svg)

Finish times include any wait for a block to start. Each launch uses its earliest observed block start as time zero. Duration measures the interval between a block’s own start and end. All table values are in microseconds.

| Input | Mode | Blocks | First finish | Median finish | p95 finish | Last finish | Median duration |
|---|---|---:|---:|---:|---:|---:|---:|
| Uniform | Rows | 512 | 323.232 | 441.008 | 628.416 | 636.320 | 355.072 |
| Uniform | Tiles | 256 | 81.952 | 87.520 | 89.760 | 92.096 | 87.520 |
| Concentrated | Rows | 512 | 1.056 | 1.328 | 1.888 | 1,291.360 | 1.184 |
| Concentrated | Tiles | 256 | 66.336 | 70.624 | 72.320 | 72.640 | 70.528 |
| Single key | Rows | 512 | 0.000 | 0.000 | 1.536 | 237,426.656 | 0.000 |
| Single key | Tiles | 256 | 67.616 | 73.104 | 73.760 | 75.328 | 73.104 |

The p95 is the nearest-rank value across blocks in one launch. Reading the GPU global timer and adding block barriers can change execution time. Use these traces to inspect the distribution of work. Speedup estimates require separate repeated timing runs.
