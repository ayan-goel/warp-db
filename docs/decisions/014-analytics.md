# 014 · Use typed integer analytics and dense-key preaggregation

Accepted · 2026-12-20

## Context

The [phase trace](../../reports/instrumented/README.md) put label build, probe and scan first among the measured intervals. Sorting and materializing match ranges may be unnecessary for a bounded symbol domain with distributive aggregates.

## Decision

Offer a separate registered trade plan. Validate ownership, nonnegative products, dense key bounds and the worst-case sum at registration. Preserve the immutable host snapshot. Each call uploads source columns, sums and counts selected trades by symbol, then contributes each partial once per physical label. Keep repeated labels and zero-turnover groups. Reuse the existing final ordering. Keep the original sort and probe path as the reference baseline.

For the two [TPC-H-derived workloads](https://www.tpc.org/tpc_documents_current_versions/pdf/tpc-h_v3.0.1.pdf), store integer dates and prices in cents with integer discount points. Q6 uses a fused predicate and block reduction. Q3 joins dense zero-based keys by indexed lookup, keeps an explicit presence flag for zero sums, and reduces per-block winners to ten before reading their order priorities. Validate every foreign key and reject products outside the supported domain.

Use NumPy 2.2.6 on both Modal data generators. The initial NumPy 2.3.5 pin exceeded the upper bound for the Numba version required by the pinned cuDF release.

## Tradeoffs

These are compiled physical plans with typed C interfaces. They trade SQL generality for checked layout and arithmetic assumptions. The benchmark must disclose that general-purpose engines plan equivalent expressions themselves. The tests are derived from query shapes and use independent synthetic data. No official TPC-H score or compliance claim applies.
