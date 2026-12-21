# 022 · Compact order joins and rank only matched orders

Accepted · 2026-12-21

## Context

The [prepared Q3 plan](018-prepared.md) uploads four 32-bit values per line, two per order and one per customer. It also runs ten block reductions across every order even when few orders qualify. The [four-million-line baseline](../../reports/compact/README.md) measured 13.90 ms from pinned host input and 1.78 ms from device input.

## Decision

Use a separate prepared snapshot for the following checked field ranges. Keep all input rows. The host encodes fields and validates keys once during preparation. Each query evaluates both joins, both date predicates, the segment predicate, the full revenue calculation and the final ordering on the GPU.

| Stored fields | Width | Limits |
|---|---:|---|
| Segment | 1 byte per customer | 0–255 |
| Customer ID and order date | 4 bytes per order | 19-bit buyer and 13-bit date |
| Order ID, price, discount and ship date | 8 bytes per line | 20-bit order, 24-bit price, 7-bit discount and 13-bit date |

Store year relative to 1990 in four bits, month in four and day in five. Accept years 1990–2005, months 1–12 and days 1–31. Preserve the previous bounds of ten million cents and 100 discount points. Validate every dense foreign key before packing, including those filtered out by the query. Preserve the host priority vector for the final ten-row gather. The transfer uses an eight-byte-aligned header followed by the line array. Limit the complete staging buffer to 256 MiB.

In pinned mode upload the dimensions first, then submit 2 MiB slices of line items on a copy stream. A compute stream waits on a CUDA event for each slice so later copies can overlap earlier aggregation. Resident mode uploads once and launches one aggregation kernel per query. Both modes recompute all order totals.

An unsigned 64-bit accumulator uses its bottom bit to record zero-valued contributions. Positive contributions add twice the revenue. The [existing signed result bound](014-analytics.md) leaves space for the bit. Only the first atomic transition from zero appends the order ID to a list. After all lines finish, each active block ranks up to 256 candidates, and later passes combine ten winners per block. The count stays on the device. The total order of revenue descending, date ascending and order ID ascending resolves ties independently of atomic arrival order.

## Tradeoffs

The active list requires one additional index slot per order and may contend when most orders match. The prior prepared plan supports inputs outside this compact layout. A global sort would avoid the repeated top-ten passes but would move more intermediate data. The new layout keeps the full device input allocated even when uploads are chunked, so it does not extend the streaming memory limit.
