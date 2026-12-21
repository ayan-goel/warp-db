# 020 · Reduce the bytes transferred for the derived Q6 scan

Accepted · 2026-12-20

## Context

In the [prepared comparison](../../reports/reuse/README.md), scanning four million rows took 11.08 ms with repeated pinned uploads and 0.31 ms on device-resident columns. The host path transferred 64 MiB for a small amount of arithmetic.

## Decision

During preparation encode each row in eight bytes of pinned host storage. Preserve 32 bits of price, a 16-bit offset from the minimum integer ship-date code, and eight bits each of discount points and quantity. Check the date range, quantity, price and discount before conversion. Preserve every row. The GPU decodes the fields before running the same predicate and reduction. Preparation cost includes the minimum search and encoding. Transfer every byte per execution.

Use this layout for both Q6 sizes in the compact comparison, irrespective of measured times. Keep the previous pinned layout in the same timing matrix. Retain all other queries, both competitors and all device-resident controls unchanged.

## Tradeoffs

This optional layout requires a date-code span of at most 65,535 and quantities between 0 and 255. Outside those bounds use ordinary columns. Repeated scans can amortize encoding. Precomputing the qualifying rows would change the measured work and prevent a direct comparison.
