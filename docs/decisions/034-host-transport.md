# 034 · Measure real multi-host queries over private TCP

Accepted · 2026-12-21

## Context

The [two-host test](012-gpu-transport.md) verifies recovery using a queue relay on heterogeneous GPUs. The repeated-query experiment needs independent, comparable Linux workers and a direct path. An initial A10 probe in US West found two distinct boot identities for four containers. A single read also returned only part of a frame.

## Decision

Use [Modal private IPv6 networking](https://modal.com/docs/guide/private-networking) in US West and one A10 per active host. Request up to ten candidates for at most eight active hosts (see [037](037-multi-block-measurement.md)). Select a power of two with different boot digests and GPU UUIDs. Release unselected candidates before compilation. Retain the same rank zero, GPUs, region and snapshots across comparisons. Check worker identity again on exit. Fail on a missing private link, separate from the queue-backed recovery test.

Use the ephemeral queue only for placement and connection setup. Bind the listener to its private address. Keep one ordered connection per peer. A fresh session key authenticates each frame including its direction, rank, sequence, size and contents. Bound lengths and read through short receives. Never record secrets or addresses in benchmark output. Abort on disconnect, invalid metadata or any answer mismatch. These fixed-snapshot timing sessions do not retry failed queries.

Each worker independently builds the [same dataset](032-host-data.md) and loads only the assigned trades plus replicated labels into its rank plan. Exclude generation, CPU verification, registration and snapshot preparation from timed execution. Rank zero sends the request before starting its own GPU work. Collect and [merge](033-host-merge.md) all portfolios on rank zero. Compare the [dense and packed formats](031-host-rank.md) and a batch of eight full queries with one dispatch. Send each partial as it completes. One host uses the pinned or grouped resident plan and ranks on device. All plans recompute the complete answer on every call.

## Tradeoffs

A 32 KiB partial reduces bytes per peer but adds encoding. Batching amortizes dispatch and overlaps replies with later computations. Report full batch duration and queries per second separately from single-query latency. First calls share allocations. Use five warmups and 30 shuffled rounds within each input size. The coordinator clock includes request transmission through host results, including authentication and merging. The local GPU call durations include synchronization and downloads. They are measured on each machine independently and can overlap. No cross-clock subtraction or inferred hardware link speed is valid.

The single-device baseline includes no communication. Pre-generated shards avoid measuring initial data distribution or a general shuffle. Replicating the global fixture for validation uses additional host memory during preparation. This experiment does not establish cross-host GPU-direct transport or failure recovery.
