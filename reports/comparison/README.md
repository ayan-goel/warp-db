# WarpDB on one Tesla T4

The strongest result in these tests came from splitting long joins into fixed batches of matching pairs. **Keep dynamic scheduling opt-in.** The best schedule for a whole query changed with probe order, and these six workloads also informed the configuration choices.

## What changed when we split the join?

In the [single-key trace](worker.md), one block of the row-based kernel finished about 237 ms after the first block started. With 4,096 matches per tile, every block finished within 76 µs. Each trace is one instrumented launch. The [repeated expansion measurements](../e1/e1.md) show the same imbalance without per-block timers.

![Block completion distributions](worker.svg)

## Did scheduling improve the complete query?

![Median full-query latency on a Tesla T4](latency.svg)

For ordered single-key input, the median fell from 244.66 ms with row assignment to 7.24 ms with a grid-stride loop. Persistent workers took 7.87 ms. Shuffling those trades put persistent workers first at 7.02 ms. Setup and transfers are included, and the [tail latencies](latency.md) vary substantially. These observations do not justify changing the default.

## Reproduce and inspect

- [Full-query timings](latency.md) include 1,080 measured queries and 36 first calls. Graph execution includes capture and instantiation on each call.
- [Tile and worker sweep](tiles.md) covers 96 configurations with 30 measurements each. The lowest expansion medians for ordered uniform and concentrated inputs used grid-stride execution with 4,096 matches per tile.
- [Worker diagnostics](worker.md) contain 2,304 block intervals across six launches.
- The [run manifest](manifest.json) records the source commit, compiler flags and hardware. The tile sweep overrides the manifest's default block and tile sizes in each record.

With the [Modal environment](../../README.md#reproduce-the-gpu-measurements) configured, use a new output directory. This command requests a GPU.

```sh
.venv/bin/modal run tools/modal_smoke.py --suite comparison --output reports/reproduction
```
