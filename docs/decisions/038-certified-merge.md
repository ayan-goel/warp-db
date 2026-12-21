# 038 · Certify the global top ten from sparse rank summaries

Accepted · 2026-12-21

## Context

Each [packed GPU reduction](035-host-bank.md) returns 4,096 complete local portfolio slots. Sending all of them costs 32 KiB per peer per execution. A global winner can miss every local top ten, so limiting the partial results without a bound could change the result.

## Decision

Each worker, including the coordinator, [selects](../../src/plan/host_certificate.cpp) the 1,024 largest local turnover amounts with smaller portfolio IDs winning ties. The quarter-domain budget leaves room for variation in local rankings while shrinking the payload. A histogram identifies the bucket containing the first omitted key. Exact selection within that bucket determines its amount.

The summary contains 64 bitmap words, one maximum omitted amount and the 1,024 packed slots in portfolio ID order. This costs 8,712 bytes before framing. The coordinator checks bitmap populations, slot consistency and bounds. It assumes authenticated workers compute honest bounds on the same snapshot. A summary alone cannot prove the contents of an omitted slot.

For each portfolio, add every reported amount and substitute the corresponding worker's maximum omitted amount for every missing contribution. This gives an upper bound. Only portfolios present everywhere have exact totals and counts. Rank these by descending total and ascending ID. Publish ten rows only when the tenth amount strictly exceeds every incomplete portfolio's bound. Equality requires a full merge because the missing terms can affect tie order or counts.

The [interface](../../include/engine/host_certificate.hpp) returns zero for an inconclusive certificate. Obtain the original packed slots and [merge all groups](033-host-merge.md) in that case. Reject malformed summaries. Neither failure nor uncertainty publishes a partial answer.

## Alternatives and tradeoffs

Always exchanging full contributions avoids selection work and a possible second exchange. The sparse path reduces first-round payload by 73.4% but adds CPU work and can send more bytes overall if many local rankings disagree. The first [block experiment](../../reports/blocks/manifest.json) showed a faster single-host pinned control with CPU staging. Extend [037](037-multi-block-measurement.md) by timing its eight-query batch too. Compare against the faster one-host plan for each placement and batch size. Interleave both distributed codecs on the same hosts. Any inconclusive certificate triggers a full packed rerun of the immutable batch. Time both attempts together and count these fallbacks.
