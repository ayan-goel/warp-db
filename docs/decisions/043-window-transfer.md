# 043 · Share rank replay across physical layouts

Accepted · 2026-12-21

## Context

The baseline [bank](035-host-bank.md) borrows an existing CUDA graph from each block. The new [time layout](041-window-pack.md) needs the same merge, download and checked network encoding to isolate local work.

## Decision

Make graph capture generic over the rank source. Borrow the stable stream, graph and dense output pointer with the original device and lifetime checks. Build the entire image on the host. Place the selected directory, its words and the labels first. Append the other complete partitions. Record both byte lengths during preparation. The pinned full control copies all bytes on each replay. The pruned path copies exactly the prefix. The resident path copies the whole image once and reads the selected partition on each execution. All three recompute the query.

For the two-stage kernel, upload roughly 2 MiB of words per tile. End on complete segments so the compute stream can overlap aggregation with later copies. Wait until all labels have arrived before the join. The fused kernel needs the labels on the first segment, so initially use one transfer. Keep the order and counts of duplicates. A separate test exercises outputs from mixed layouts in one bank.

## Alternatives and tradeoffs

Precomputing sums while partitioning would eliminate the repeated scan and change the workload. A narrower time predicate would need per-row filtering or a different layout. Unsupported input shapes fail preparation explicitly. The earlier compact plans remain available. Full-image uploads distinguish the cost of moving the compressed snapshot from the additional saving of skipping partitions.
