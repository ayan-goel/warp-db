# 030 · Partition both tape tables by symbol

Accepted · 2026-12-21

## Context

The [device reduction](024-device-reduction.md) splits trades by position and copies all labels to every worker. With more workers, each still processes the full label table and allocates the full symbol domain. Both tables use the same integer symbol key.

## Decision

Offer a second placement. Register the complete tape first so the global arithmetic bound covers all portfolio totals. For each symbol ID, send every trade and label to the rank given by the remainder after division by the worker count. Use the quotient as the local symbol ID. The quotient and rank recover the original key, so distinct symbols never join accidentally. Each input row has exactly one owner.

Count rows per rank before reserving storage, then append in input order. Preserve the original trade IDs, all projected values and all duplicate labels. A rank's symbol domain includes every assigned dictionary slot, even unused ones. Portfolio IDs and capacity remain global. Sum the complete portfolio arrays before ranking the winners.

Use the same one-to-eight worker limit as the collective team. Reject an empty trade or label table on any worker because the compact kernels require both. Keep partitioning in preparation time and compare placements with the same input and number of workers.

## Alternatives and tradeoffs

Position-based slicing balances the trade row count even for a single hot symbol. Symbol partitioning removes label replication and reduces per-rank dictionary sizes, but a single hot symbol can dominate one worker. Preparing all shards together requires a temporary second copy of both tables on the host. No inter-worker row exchange occurs during query execution.
