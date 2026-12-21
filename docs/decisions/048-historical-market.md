# 048 · Compare exact turnover on exchange trades

Accepted · 2026-12-21

## Context

The generated tape uses small quantities and bounded price spans. [Binance Vision](https://github.com/binance/binance-public-data#trades) publishes individual spot executions, including larger orders and prices outside the synthetic range. The archives contain no portfolio assignments. Restrict the historical comparison to observable trading pairs.

## Decision

Use the [daily spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) for 12 USDT pairs on a Thursday and Sunday, 11 and 14 January 2024. Use every record once per day. Check the [archive digests](../../bench/engines/market_archives.py) against the exchange's SHA-256 files before pinning them. Keep archives outside Git. The [loader](../../bench/engines/market_data.py) checks unique trade IDs per file, day boundaries and exact fixed-point representability. Store milliseconds after UTC midnight and exact price and size units per pair. Each product is in ten-millionths of a USDT. Verify every group against a separate DuckDB sum of the original decimal operands.

Rank the ten pairs with highest traded value from noon inclusive until midnight exclusive. Break ties by ascending pair ID in alphabetic order. Every plan ranks at most 12 host totals and checks all sums and counts. DuckDB and cuDF group by pair directly. WarpDB uses one identity label per pair to reuse the fused output path. No fictional accounts or synthetic fills enter the benchmark.

The [market encoder](../../src/cuda/analytics/market_pack.hpp) separates the two half days and groups each pair by price and quantity width. Retain the original millisecond for every row in a side column. The selected upload includes descriptors, words and labels. Small sizes retain the [six-per-word encoding](045-price-runs.md). Larger ones use two 32-bit slots and a 64-bit warp sum. Reserve two high price bits for decoder selection and reject values outside the 30-bit field. The registered tape proves the signed aggregate bound. CUDA Graph replay recomputes every quantity sum and product.

## Alternatives and tradeoffs

Clipping order sizes or rounding ticks would change the answer. Splitting orders would change the count. Sorting and packing are expensive setup steps. Compare five warmups and 30 interleaved rounds after one separate first call. Give both competitors a prepared afternoon partition as well as a full-day control. DuckDB can also materialize the partition. Charge cuDF frame construction on each host call. Separate resident results, include GPU completion, and report setup independently. The workload measures repeated queries over a prepared interval. The two days illustrate different volumes. A broader market study would require more dates and venues.

## Reporting

Use the lowest measured host-input median per engine and day in the [comparison](../../reports/market/README.md). Show both resident plans in each detailed table alongside first calls and setup. Estimate repeated requests to recover WarpDB's extra preparation by dividing the difference in observed setup times by the median saving versus DuckDB's afternoon table. Round up to a whole query. A single setup observation limits precision. Verify encoded bytes by grouping the uncompressed rows in SQL by half day, symbol, exact price and quantity width.

[Source terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) · Binance Vision. The published data derivatives from this non-commercial benchmark are attributed to Binance Vision under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
