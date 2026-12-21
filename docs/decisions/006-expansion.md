# 006 · Change scheduling at one join boundary

Accepted · 2026-12-20

Use CUB signed radix sort to group original label row IDs. A custom binary search obtains equal-key ranges and the hierarchical scan assigns every pair an output position. This preserves duplicate rows and avoids hashing a sentinel key. Build a dense portfolio dictionary via CUB sort and unique. Stable CUB selection of nonempty slots and descending signed radix sort preserve ascending portfolio order on ties. Label counts above INT_MAX are rejected at the CUB boundary.

The host reads four intermediate results for nonempty queries. Selection returns a count and error flag, the scan returns the exact match total, and grouping returns dictionary and live group sizes. Aggregate directly with 64-bit atomics. Reject inputs if any selected product times total matches falls outside signed 64 bits. This conservative check can reject cancellation cases accepted by the CPU. Only diagnostics materialize pairs and retrieve traces. A small initial reservation of 8 MiB plus 256 bytes per input row is capped by the 70% device budget. Explicit budgets override that reservation. Arena exhaustion fails the query.

Compare static rows, static tiles, grid-stride tiles, graph replay of static tiles, and a persistent atomic tile cursor at the same expansion boundary. All other operators remain direct. The graph binds addresses and shape at capture. The query command constructs a fresh schedule while the replay test reuses one with changed payloads. Clear aggregates between submissions and reset the persistent cursor on the execution stream. Blocks synchronize before reusing shared state. No worker depends on another resident block.
