# 025 · Transfer per-symbol price deltas for pinned trade snapshots

Accepted · 2026-12-21

## Context

The [compact tape](021-fast-tape.md) moves eight bytes per trade and four per label. A narrow range of prices within each symbol and a fixed number of consecutive labels allow a smaller lossless transfer.

## Decision

For pinned input only, use a four-byte minimum price per symbol and five bytes per trade. Each batch stores contiguous 32-bit metadata followed by one byte of price offset per row. Metadata holds the original 16-bit symbol ID, 10-bit quantity and five-bit timestamp offset. The high bit is unused. Every price remains in the original 20-bit domain. The GPU decodes each row before multiplication and grouping. Every query retransfers the minimum prices, all encoded rows and all labels.

Encode labels as 16-bit portfolio IDs if symbol IDs in input order match the row index divided by the constant number of labels per symbol. This preserves every label and duplicate even when no trades match it.

Keep the original allocation bounds. Choose the original format for resident plans and when the dictionary and encoded trades exceed the original trade buffer. Use the original format for inconsistent label order, time span over 31 ticks, per-symbol price span over 255 ticks or quantity over 1,023. A failed check rewrites the entire buffer with the original format and its bounds checks before any upload.

## Tradeoffs

Reduced upload traffic costs one extra preparation pass and a dictionary lookup per matching trade. The default generated tape requires 5.75 MiB of transfers per call, down from 9 MiB. These sizes follow from the encoding and do not measure device memory traffic. Staging capacity is unchanged.
