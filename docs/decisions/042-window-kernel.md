# 042 · Reduce packed time buckets by symbol or directly by portfolio

Accepted · 2026-12-21

## Context

The [grouped scan](028-grouped-trades.md) reads eight bytes per trade and tests the timestamp on every row. The [bucket layout](041-window-pack.md) preserves every trade but places the entire interval from 100 inclusive to 110 exclusive in a single bucket. The [scan](../../src/cuda/analytics/window_kernels.cuh) can skip other buckets for that exact query. Different time bounds require a compatible plan or explicit checks on boundary buckets.

## Decision

Assign one warp to each segment. A warp loads up to eight rounds of 32 words, each with three consecutive trades. Runs of at most 96 trades need only the first round. Every lane participates in both sums, including lanes beyond the segment. The encoder zeroes unused slots, so padding adds no quantity. Count actual trades from the segment length to include zero-quantity matches.

For each trade with quantity q and price equal to a common base plus delta d, sum q and d × q independently. Both fit in 32 bits because a segment holds at most 768 trades and 768 × 1,023 × 127 is below 2²⁷. Use native warp integer reductions on SM80 and later, or XOR shuffles on older GPUs. Multiply the total quantity by the base in 64 bits and add the weighted deltas. The tape constructor checks aggregate bounds.

Compare two ways to apply labels. The staged path merges segments into a zeroed symbol table, then assigns a GPU thread to each label. The direct path lets lanes in each warp apply consecutive labels to that segment's totals. Lanes step by 32 for larger fanouts. Both update a zeroed portfolio array and preserve every duplicate label. Local results are complete arrays for the subsequent global reduction.

## Alternatives and tradeoffs

Direct updates remove a kernel launch and the symbol table pass. A hot symbol split across many segments incurs repeated label lookups and portfolio atomics. Staging instead adds two atomic operations per segment, scratch storage and another launch, but visits each physical label only once. Compare the two on the same prepared inputs with setup costs reported separately.
