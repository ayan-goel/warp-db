# 019 · Export unsorted per-rank aggregates directly

Accepted · 2026-12-20

## Context

The [first dense exchange](016-portfolio-exchange.md) removes Python tuple construction from the timed path. Each rank still compacts and sorts every portfolio on the GPU, downloads its ID and amounts, then scatters the rows into a dense matrix on the CPU. Only the final merged order matters.

## Decision

Add a rank output to the [prepared trade plan](018-prepared.md). Select the rank's GPU before allocating its bound snapshot. Export contiguous sums and counts for every portfolio, including empty slots. Use the existing host reduction and deterministic top ten. Never truncate rank-local results. Run pinned and resident plans against the original dense exchange on the same two devices. Verify every partial slot against the original before timing, then check every final result against DuckDB.

## Tradeoffs

Moving two 64-bit values per possible portfolio suits these dense IDs. A sparse domain or a larger rank count may benefit from another representation. The measured difference combines resource reuse, transfer policy and removal of ranking. The scaling experiment uses local process pipes and prepartitioned inputs. It does not measure NCCL or a physical network.
