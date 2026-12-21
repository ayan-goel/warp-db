# 016 · Exchange dense portfolio totals between local ranks

Accepted · 2026-12-20

## Context

In the [two-T4 baseline](../../reports/scale/scale.md), the median elapsed time minus the slowest rank within each round grew from 4.41 ms to 7.15 ms at fixed size. This interval includes IPC, coordination and the host merge. It does not isolate any one of them. Both ranks produced all 4,096 possible portfolios.

## Decision

Pack the native result into a pair of signed 64-bit values per portfolio in key order. A rank sends 65,536 bytes of array data plus framing through its process pipe. Check for duplicate keys, invalid counts and overflow. Merge by array addition and use the nonzero counts to preserve groups with zero turnover. Apply a stable descending turnover sort to ascending portfolio IDs before the final limit.

Compare the tuple and dense paths within one worker allocation. Shuffle all six configurations each round. Keep identical partitioning, registration, native calls, result checks and time boundaries. Validate the input hashes across both sets of measurements. Store the earlier baseline separately to avoid treating differences across hosts as measured optimization effects.

## Tradeoffs

A list of tuples can be smaller when few portfolios are populated. A rank-local top ten is unsafe because a portfolio outside both lists can win after merging. This specialization is limited to bounded, dense portfolio domains on one host. The general distributed exchange protocol is unchanged.
