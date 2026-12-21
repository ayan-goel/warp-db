# 049 · Execute a single turnover request from borrowed columns

Accepted · 2026-12-21

## Context

[The price layout](048-historical-market.md) prepares a private snapshot and sorts every trade even if the caller needs one answer. On the January 11 input it took 722 ms to register and prepare for a 1.866 ms median query. The timing of a fresh request needs to include all of that work.

## Decision

Use the same two days, exact numerical units and 12 keys. Start from the same decoded host columns in a warm process. Include binding, all selection, execution, host ranking and release. Only libraries, the GPU context, the unbound DuckDB connection and the original columns survive between calls. Exclude common download, decompression, decimal conversion and verification. Reissue each plan in 30 shuffled rounds with a separate first call and five warmups. Save every observation. Verify even the two omitted pairs.

- [CPU](../../src/cpu/market_once.cpp) borrows the columns synchronously. Validate and reduce blocks of one pair without indexed writes. Recheck mixed or large blocks with exact scalar arithmetic. Merge private 128-bit accumulators and reject overflow. Include the lifetime of all threads. Test one and four threads.
- [CUDA](../../src/cuda/analytics/market_once.cu) validates each strip on the CPU, finds consecutive eligible rows and sends only their price and quantity when feasible. Fragmented strips transfer the original columns for device filtering. Allocate staging on every call. The GPU computes every selected product and detects overflow before publishing output.
- [Reusable layout](../../src/cuda/analytics/market_histogram.hpp) checks for ordered pair and half-day runs. Assign exact price and width bins, pad their last words and scatter trades directly. Limit scratch to 16 MiB per range and fall back to sorting for sparse or unordered data. Compare with forced sorting. Include registration, packing, graph creation, one execution and destruction for both.
- [Competitors](../../bench/engines/once_plans.py) get the full day too. Register and unregister DuckDB views per request, comparing ordinary group keys with an unsigned byte cast that permits perfect hashing. Compare cuDF filtering on device with host selection before upload. Use the fastest median per competitor on each day.

## Overlap control

On the [first worker](../../reports/once/README.md), waiting for a full third of the input before submitting a strip left GPU latency near DuckDB. On the next worker compare that bulk policy with 262,144-row chunks distributed round-robin across three validators. Each release publishes one immutable directory and the submitter acquires it before reading. The submitter can copy selected rows while the validators scan later chunks. More frequent launches trade off against shorter startup and earlier transfers. Use native host instructions for both policies. Keep both in the same shuffled schedule.

## Tradeoffs

The direct paths specialize in one query and hold no reusable index. They do not assume ordering, but mixed keys can defeat vectorization and increase traffic. Multiple calls on an immutable snapshot can still benefit from prepared GPU data. Keep the two timing protocols separate. A fresh request measures neither a new OS process nor the cost of reading CSV files.
