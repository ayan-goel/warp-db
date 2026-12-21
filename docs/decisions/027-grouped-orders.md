# 027 · Group analytical line items by order at registration

Accepted · 2026-12-21

## Context

The [packed Q3 implementation](022-fast-orders.md) carries an order ID on every line, updates groups atomically and compacts the matched order IDs. For repeated reads of the same snapshot, physical grouping can remove repeated IDs and give one thread exclusive ownership of each sum.

## Decision

Count the lines per order and prefix-sum the counts during preparation. Scatter each physical line into its order's interval, preserving duplicates. The host does no filtering, dimension lookup or revenue arithmetic. Physical order implies the foreign key. Keep the order and customer layouts from decision 022. Store a one-byte count per order and a four-byte starting offset per 32 orders. Each line retains 24 price bits, four discount bits and a 12-bit year, month and day code. Reject quantities of more than 255 lines per order, discounts outside 0–15 and ship dates outside 1992–1999. Preserve the ten-million-cent price bound.

The transfer size is the dimension header rounded up to eight-byte alignment, plus four bytes per warp of orders, one byte per order and five bytes per line. Pinned mode moves the entire input each call in batches of 65,536 orders. The first transfer includes the dimensions. Every subsequent transfer contains only complete line ranges. CUDA events allow copying the next range while processing the current one. Resident mode transfers once during preparation. Both modes retain private priority values for the final gather.

On each invocation the GPU reconstructs the spans by warp-level prefix scans, evaluates all predicates and computes each order's revenue in one lane. Each block passes up to ten candidates. Sparse blocks forward all live rows without ranking. Dense blocks and the final merge apply the full revenue, date and order-ID comparator. Empty sentinels follow matched zero-valued orders.

## Tradeoffs

Registration requires an extra linear pass and temporary prefix offsets. This is a repeated-query plan with an explicit setup cost. Unequal counts increase warp divergence. The original packed plan accepts larger groups and a wider discount and date domain. Grouping preserves the projected line multiset for the analytical query and does not retain an independent physical input order.
