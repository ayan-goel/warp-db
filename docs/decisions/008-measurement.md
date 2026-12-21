# 008 · Separate complete query timings from worker instrumentation

Accepted · 2026-12-20

The expansion benchmark reuses prebuilt match ranges. It cannot answer whether a scheduling change improves a complete query. Use a monotonic clock around the public executor with host inputs ready, including the per-call allocations, graph creation, transfers, ordering and synchronization. Retain first calls separately because process initialization can affect them. Interleave modes with a fixed seed to distribute time-dependent variation. Verify output outside the timed interval.

Run the tile and worker-count sweep on the same device data within each distribution. The one-worker case checks progress and exposes dispatch costs. It is not the latency baseline. Compare 128 and 256 threads per block at each tile size.

Collect per-block timestamps in separate instrumented launches. The reads and barriers perturb the workload, so use these records to explain skew and retain uninstrumented samples for speed comparisons. Keep automatic routing off until held-out evidence meets section 10.
