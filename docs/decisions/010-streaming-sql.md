# 010 · Bind the turnover query and bound device residency

Accepted · 2026-12-20

## Context

The reference query needs alias, timestamp and limit changes without allowing arbitrary SQL. A partition with just one symbol cannot be split further by hashing. Applying a local limit loses groups that win only after merging.

## Decision

Use DuckDB's pinned syntax serializer and compare the entire AST against the reference shape. Resolve qualified columns, output names and order keys, validate literal types and bounds, then pass only typed values to the executor. Run the independent SQL oracle separately. The original [typed CPU plan](003-cpu-reference.md) still has no parser dependency. The Python frontend depends on the serializer schema and rejects unsupported constructs.

For explicit streaming, filter and validate products on the host before partition pruning. Split host row IDs by successive bits of the same unsigned multiplicative hash on each relation. The 192 bytes per combined row estimate controls initial sizing. The device arena enforces the byte bound and a capacity rejection triggers a smaller partition. After 32 bits, split the longer axis of the Cartesian product. Fail if one pair cannot fit.

Run the requested GPU backend per nonempty batch. Keep every local group, merge with checked counts and wide host sums, then apply the global ordering and limit once. Explain reports logical cardinalities once per query and device maxima across successful batches. Scratch counts scan and CUB temporary storage.

## Tradeoffs

Serial execution simplifies ownership and budget accounting. The host holds inputs, indices and distinct groups. Rebuilding per batch costs time. Pinned double buffering, caching a resident build side and file-backed spill remain future work. Conservative per-batch overflow checks may reject otherwise representable totals.
