# 005 · Stable selection in a single-stream arena

Accepted · 2026-12-20

Allocate a bounded region once and align each view to 128 bytes. A checked host layout accounts for padding separately from requested payload. Wait for the owning stream before resetting the cursor. Multi-stream reuse would require tracking every consumer.

Cache a ballot per warp, then scan the selected count per 128-thread block with a custom shared-memory tree. Recursively scan block totals and add block prefixes. The terminal offset gives cardinality even for empty inputs. Callers must bound totals before scanning. CUB provides an independent test baseline.

Scatter using block, warp and lane prefixes to preserve input order. Reserve output for the full input to avoid a host allocation decision after filtering. Check both halves of the signed product before publishing output. One synchronization returns cardinality and error status. This spends extra device memory to avoid an intermediate host round trip.
