# 007 · Keep dependencies separate from ready hints

Accepted · 2026-12-20

Use a bounded graph for the expansion stage. The host checks disjoint, complete tile ownership, validates edges, and rejects cycles before submission. Empty tasks act as barriers. Each parent publishes readiness exactly once, then exposes its remaining tiles through a checked cursor. Helpers claim one tile at a time. The last completion releases successors. No block waits while holding work that depends on another block.

Use device-scoped acquire and release operations to publish writes through the predecessor counters. Queue entries are hints. A worker tries its shard, samples a peer, then scans task states. This adds scan overhead under contention but preserves progress with absent or one-slot queues. Ring slots use distinct free and full generations even at capacity one.

The query uses eight tiles per parent plus a final barrier. Four shards with eight hints each and 32 worker blocks are initial experiment settings. They are not calibrated defaults. The audit path adds predecessor markers and completion checks for testing. General multi-operator dependency graphs remain future work.
