# 045 · Share prices across quantities in long symbol runs

Accepted · 2026-12-21

## Context

The [time and symbol layout](041-window-pack.md) encodes the price delta and tick in each trade. An aligned ten-tick query can determine membership from the bucket alone. Within long symbol runs the seven-bit price offset limits the number of distinct prices to 128. Grouping by exact price lets a warp read more quantities per word.

## Decision

For the opt-in [price encoder](../../src/cuda/analytics/price_pack.hpp), first construct the complete window image. In each bucket, retain the original representation for symbols with fewer than 4,096 rows. For longer runs, count price offsets and scatter trades stably in ascending price order. The threshold bounds directory growth relative to the number of trades. Even with 128 distinct prices, the average run at the cutoff contains 32 trades. Each run occupies one or more segments of up to 192 trades, six ten-bit quantities per word and at most 32 words per segment. Store the exact price in the segment base and set its high bit to identify the encoding. Zero-fill unused slots and preserve the live row count because zero quantities are valid.

Preserve the four-bit tick of every reordered trade in a separate stream for its bucket. Consecutive ticks share a byte, starting at the low nibble. Only the final byte in each bucket can have padding. The complete image includes all tick bytes. A query covering a whole bucket can omit them from its active transfer. Keep every label, including duplicates. Preparation computes no products, turnover sums or rankings.

## Alternatives and tradeoffs

Grouping every symbol by price would introduce many small segments and partially filled words. Retaining the original encoding for short runs avoids that cost. The extra histogram and scatter, temporary bucket storage, 16-byte descriptors and partial words all count toward setup or storage. An unaligned predicate would need the tick stream to check individual trades. The [CPU tests](../../tests/price_pack.cpp) compare a full decode with an independent stable sort across bucket boundaries, the 4,096-row cutoff, mixed encodings and odd-length tick streams.
