# 041 · Pack three trades per word in time and symbol order

Accepted · 2026-12-21

## Context

The [five-byte price-delta layout](025-delta-tape.md) carries a symbol ID with every trade. In the [batch sweep](../../reports/depth/README.md), worker execution occupied most of the elapsed time. Grouping rows by time and symbol allows a smaller representation and makes whole time intervals independently accessible.

## Decision

Build a [read-only image](../../src/cuda/analytics/window_pack.hpp) with four ten-tick buckets covering ticks 90 through 129. Within each bucket, group trades by symbol and retain their original relative order within each symbol. The first pass counts rows and finds minimum prices. The second scatters rows directly into preallocated words. All buckets retain the input columns required by the query. Preparation evaluates no joins, turnover sums or rankings.

Each 64-bit word stores up to three 21-bit rows. Each row contains a ten-bit quantity, a seven-bit price offset and a four-bit tick relative to the bucket start, in that order from the least significant bit. The segment directory stores a bucket-local word offset, live row count, minimum price and symbol. Each segment covers at most 768 rows, or 256 words. Zero-fill unused slots. A zero quantity is valid, so count only live rows. Preserve repeated labels as separate 16-bit portfolio IDs and infer their symbols from fixed fanout and validated input order.

Use the [compact tape](021-fast-tape.md) admission limits, including nonempty relations and at most 65,536 symbols and portfolios. Reject unsupported timestamps, quantities, prices above 20 bits, within-bucket symbol price spans exceeding 127 ticks and irregular labels. Apply these checks to the entire image, even if one execution reads only a single bucket. A bucket with no trades is valid.

## Alternatives and tradeoffs

The original layout allows wider price variation and avoids the scatter. The new one costs two passes, a directory and at most two padding slots per symbol per bucket. Count those bytes and the labels in transfer comparisons. Separate full uploads from time pruning when reporting timings. The [CPU round-trip checks](../../tests/window_pack.cpp) decode every projected row and label, including buckets outside the query, split symbols, zero quantities and padding.
