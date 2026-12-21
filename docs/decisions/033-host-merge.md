# 033 · Finalize dense portfolio groups on the coordinator

Accepted · 2026-12-21

## Context

A portfolio can receive contributions from many workers. Its global turnover can win even if none of the local top tens contain that portfolio. The [single-host collective](024-device-reduction.md) combines all groups on the GPU. A host-staged transport already delivers the rank buffers to CPU memory.

## Decision

Use [one CPU pass](../../src/plan/host_merge.cpp) to reduce one to eight complete rank buffers over up to 65,536 portfolio IDs. Each dense buffer contains all unsigned 64-bit sums followed by all unsigned 64-bit counts. Each packed buffer contains one word per portfolio, with a 48-bit sum and a 16-bit count. Unpack each contribution before adding. A local packed maximum still permits the sum of eight ranks in 51 bits and the combined count in 19 bits.

Require the exact number of input words and ten output slots. Reject an amount with no matches, turnover beyond signed 64-bit range or a count beyond unsigned 64-bit range. Never write to the caller’s output on failure. Treat a positive count with zero turnover as a real portfolio.

Process 128 portfolio IDs at a time using two stack arrays for the totals. Each rank adds a contiguous span to that tile before selection. Visit IDs in ascending order and insert each eligible complete group ahead of strictly smaller amounts in a ten-element list. This preserves the smaller ID on ties.

## Alternatives and tradeoffs

A full sort requires storage proportional to the portfolio domain. The small ordered list bounds the additional work to ten shifts per candidate. Tiling costs 2 KiB of aggregate scratch and keeps independent additions adjacent for compiler vectorization. Host finishing still requires transferring every portfolio slot. The coordinator must validate query identity and shard completeness before calling the [merge interface](../../include/engine/host_merge.hpp).

The [CPU tests](../../tests/host_merge.cpp) compare both layouts against full sorting for all supported widths, including tile tails, global winners missing from local top tens and invalid late contributions.
