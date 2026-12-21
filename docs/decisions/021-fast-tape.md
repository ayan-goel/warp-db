# 021 · Compact trade transfer and bounded portfolio ranking

Accepted · 2026-12-21. [Decision 025](025-delta-tape.md) adds a narrower representation for eligible pinned snapshots.

## Context

The [prepared tape](018-prepared.md) transfers 24 bytes per trade and eight per label. Its final sort requires the host to read the number of matched portfolios before ordering. The [direct rank output](019-direct-partials.md) already preserves sums and counts before the global limit.

## Decision

Use an opt-in prepared plan for the same half-open timestamp interval [100, 110) and top ten. Encode one 64-bit word per trade, using 16 bits for the symbol, 12 for quantity, 20 for price and 16 for the timestamp delta from the minimum. A label uses two 16-bit keys. Preserve the projected fields for every input row, including excluded trades and duplicate labels. Filtering, multiplication and aggregation execute on the GPU.

Require nonempty registered tables, at most 65,536 symbols and portfolios each, prices up to 1,048,575 ticks, quantities up to 4,095 and timestamp spans up to 65,535. Reject unsupported inputs before execution. Use the existing wider plan for those inputs. Bound transfer staging at 256 MiB per prepared partition and check the device budget before allocation.

For host inputs, upload batches of up to 262,144 trades. Stream events protect input reuse and allow transfer of the next batch or labels during aggregation. Resident plans upload at preparation, release staging and aggregate all trades in one launch. Every execution resets the sums and counts.

Expose contiguous 64-bit sums followed by counts on the owning stream. Combine all portfolio slots on the root before applying the limit. One validated whole-tape bound must cover every shard. Each 256-lane block sends at most ten portfolio IDs to the next selection pass. A discarded portfolio already has ten strictly preferred competitors by turnover descending and portfolio ID ascending. Zero counts alone indicate absence. Download one fixed-size result after the final pass.

## Tradeoffs

The compact encoding exchanges registration work for reduced traffic. Jobs with few calls may favor ordinary columns. Multiple streams add event and launch overhead, so the resident path skips their transfer dependencies. The ranking scratch is bounded by the portfolio domain and the fixed limit. A wider schema or another limit needs a different plan.
