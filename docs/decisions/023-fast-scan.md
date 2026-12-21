# 023 · Transfer five bytes per line and overlap scan chunks

Accepted · 2026-12-21

## Context

The [eight-byte scan](020-compact-scan.md) transfers 32 MiB for 4,194,304 lines. The [generator](../../bench/engines/datasets.py) sets the price of a line to quantity times integer unit price. This permits a smaller checked representation without omitting rows or evaluating any query predicates during setup.

## Decision

Encode the projected fields in 40 bits per line. Allocate 18 bits to unit price, six to quantity, four to discount points and twelve to the date. Reject quantities outside 1–63, discounts outside 0–15, prices outside 0–10,000,000 cents, nonintegral unit prices and units above 262,143 cents. Date codes cover years 1992–2002 with twelve months and 31 positions per month. Calendar gaps preserve the ordering of integer date codes. These range checks do not validate civil dates.

Each 256-line tile contains 256 aligned words and 256 high date bytes. Initialize the final partial tile completely. Transfer 5 MiB and 20 MiB respectively for the two published input sizes. Every invocation decodes the fields, applies the original Q6-derived predicates and sums exact revenue on the GPU. The host reads at most two 64-bit partials and adds them.

For pinned snapshots, alternate 524,288-row chunks between two nonblocking streams. Each owns a device buffer and a sum, so an upload in one stream can overlap computation in the other. Use a final event to join them before the host read. For resident snapshots, load the whole encoded input once and scan it in a single stream. Bound page-locked storage to 256 MiB in both modes, including the temporary resident loading buffer.

## Tradeoffs

The smaller layout adds integer division and checks during preparation. The [original compact plan](020-compact-scan.md) supports more general prices and quantities. An invalid fast input raises an error, leaving the choice of another plan to the caller. Engine timing must disclose the preparation cost. Stream overlap depends on hardware and scheduling, so paired timings measure the combined effect of packing and submission changes.
