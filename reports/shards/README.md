# Direct portfolio totals on two T4s

[Environment](manifest.json) · [Setup](setup.json) · [Original dense](dense.jsonl) · [Pinned](pinned.jsonl) · [Resident](resident.jsonl) · [Method](../../docs/decisions/019-direct-partials.md)

The coordinator starts with partitioned trades and replicated labels on one host. It times dispatch through the final host top ten. The original path sorts local rows before packing them. Both prepared paths send unsorted sums and counts directly. Pinned input is uploaded each time. Resident input stays on the GPU between calls. All three paths send the same number of portfolio totals through process pipes.

| Path | One GPU ms | Two GPUs ms | Strong speedup | Efficiency | Weak ms | Weak latency change |
|---|---:|---:|---:|---:|---:|---:|
| dense | 7.6916 | 5.5157 | 1.394× | 69.7% | 8.1303 | +5.7% |
| pinned | 5.1849 | 3.2101 | 1.615× | 80.8% | 5.3298 | +2.8% |
| resident | 0.8394 | 0.8785 | 0.955× | 47.8% | 0.9369 | +11.6% |

The single and strong runs use the same 1,048,576 trades. Weak scaling doubles the trades to 2,097,152. Each rank keeps 262,144 labels. The default tape targets 50% selectivity and draws 80% of trades from the first 1% of symbols. This measures one host with two workers, with no inter-host transport.

All local totals are checked against the original dense path before measurement. Every final answer must match single-threaded DuckDB. Five warmups precede 30 shuffled rounds per configuration. The p95 is observation 29 in sorted order. Each incremental setup time is for one snapshot after host registration. Rank times end before IPC. Slowest uses the larger rank interval per round.

| Path | Case | Median ms | p95 ms | Mean ms | SD ms | Rank medians ms | Slowest median ms | Rank setup ms |
|---|---|---:|---:|---:|---:|---|---:|---|
| dense | single | 7.6916 | 32.7946 | 13.1303 | 8.6783 | 7.0856 | 7.0856 | — |
| dense | strong | 5.5157 | 53.8649 | 12.5389 | 15.2072 | 4.6897, 4.8995 | 4.8995 | — |
| dense | weak | 8.1303 | 28.9656 | 11.9598 | 6.8368 | 7.3257, 7.4354 | 7.4354 | — |
| pinned | single | 5.1849 | 5.5089 | 5.2234 | 0.1227 | 4.5878 | 4.5878 | 16.1769 |
| pinned | strong | 3.2101 | 3.6973 | 3.3060 | 0.2420 | 2.5155, 2.5605 | 2.5605 | 46.6803, 5.7594 |
| pinned | weak | 5.3298 | 5.8431 | 5.4420 | 0.2510 | 4.5944, 4.6542 | 4.6542 | 15.5910, 11.6763 |
| resident | single | 0.8394 | 0.9182 | 0.8437 | 0.0406 | 0.2315 | 0.2315 | 18.6533 |
| resident | strong | 0.8785 | 1.0456 | 0.8879 | 0.0680 | 0.1709, 0.2094 | 0.2094 | 11.8836, 4.3906 |
| resident | weak | 0.9369 | 1.1235 | 0.9619 | 0.0912 | 0.2334, 0.2855 | 0.2855 | 6.6402, 6.5076 |
