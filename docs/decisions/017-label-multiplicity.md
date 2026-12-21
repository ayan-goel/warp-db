# 017 · Combine repeated labels within warp boundaries

Accepted · 2026-12-20

## Context

The [symbol plan](014-analytics.md) avoids materializing trade pairs but still adds one partial for every active label. Repeated labels can share that work if their full multiplicity contributes to the answer.

## Decision

Match the combined symbol and portfolio key among the valid lanes of each warp. The first matching lane applies the partial sum and count multiplied by the number of peers. The registration bound covers the full contribution. Equal keys in different warps produce independent partials. The generated inputs place each symbol's two, four or eight labels within a single warp.

Run a separate WarpDB experiment with the original join, symbol partials and weighted labels on identical snapshots. Check all three against DuckDB. Count logical matches, label scans and effective portfolio updates by reconstructing warp boundaries on the CPU. Keep this third plan outside the two-plan engine comparison.

## Tradeoffs

A global grouping pass could combine duplicates across warps on arbitrarily ordered inputs at the cost of sorting or hashing. Local cooperation avoids another intermediate allocation. Every lane still reads its label and duplicate detection can outweigh fewer updates. The combined plan is opt-in. In the [paired run](../../reports/labels/README.md) it improved the hot-tape median from 15.65 to 14.85 ms while p95 rose from 29.08 to 35.22 ms. The selective median regressed by 6.6%. The simple symbol plan took 13.58 ms on the default tape here versus 7.44 ms on the separate engine-comparison worker. Compare within allocations because the run-to-run shift exceeds the difference between these plans.
