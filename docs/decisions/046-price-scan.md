# 046 · Reduce constant-price segments in one warp

Accepted · 2026-12-21

## Context

The [window scan](042-window-kernel.md) handles all rows as price deltas, even in hot symbols with many repeated prices. The [price encoder](../../src/cuda/analytics/price_pack.hpp) groups those rows by exact price. Each marked descriptor carries a common price, a symbol, a word offset and a physical row count. The complete time offsets remain in the snapshot. The exact ten-tick query needs only the matching bucket.

## Decision

Use [one warp per descriptor](../../src/cuda/analytics/price_kernels.cuh). The high bit of the price field selects the decoder for every lane in the warp. Unmarked segments retain the original delta reduction. A marked segment holds at most 192 trades, so each lane reads at most one word. Add two triples of 10-bit quantities per word, then reduce the quantities across the warp. The encoder fills unused slots with zeros. The largest segment quantity is 196,416 and fits in 32 bits. Widen to 64 bits before multiplying by the 20-bit price.

Both decoders share the original symbol accumulation and direct portfolio paths. Use physical row counts for matches, including trades with zero quantity. Every duplicate label contributes separately. The staged path applies labels after the last segment completes, including any outstanding upload tiles.

## Alternatives and tradeoffs

Separate launches for hot and cold runs would require extra boundaries within transfer tiles. Keeping one launch permits a uniform branch per warp, with the cost of compiling both decoders into one kernel. Price grouping reduces per-trade arithmetic and payload on hot runs but can increase the number of descriptors and atomic updates. Compare both paths with the original scan under the same placement and query.
