# 028 · Group resident trades by symbol

Accepted · 2026-12-21

## Context

The [compact trade plan](021-fast-tape.md) applies two atomic updates per qualifying trade. Many threads update the same few locations when trades concentrate in hot symbols. A resident snapshot can reuse a physical ordering across calls.

## Decision

Offer a separate resident plan. During preparation, count physical rows per symbol and prefix-sum those lengths to scatter every eight-byte trade into a contiguous run. Keep the complete label table in its original order. The directory stores only run locations, symbol IDs, lengths and split flags. It contains no filtered counts or turnover values.

Use eight lanes for runs up to 64 rows. Give longer runs one warp per chunk of up to 256 rows. Every lane examines up to eight rows, applying the timestamp predicate and computing turnover during execution. A symbol with one chunk has a single writer. For a split symbol, every chunk including the tail merges its sum and count atomically. All totals start at zero on each execution. Portfolio aggregation, collective reduction and top ten selection use the existing compact plan.

The directory requires at most eight bytes times the number of symbols plus eight bytes per 256 trades, rounded down. Include that bound in device admission. Count the extra host pass, scatter and directory upload in preparation time.

## Alternatives and tradeoffs

Keep the direct compact resident plan as a comparison. It avoids preparation overhead and may suit fewer calls or less skew. A warp per symbol without splitting leaves most lanes idle for short runs and serializes very long runs. Chunking trades some additional merging for parallel work on the hottest symbols. Pinned snapshots retain their [price offset encoding](025-delta-tape.md).
