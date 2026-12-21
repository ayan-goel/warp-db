# 026 · Replay local rank work on the owning device

Accepted · 2026-12-21

## Context

The [four-T4 run](../../reports/team4/README.md) spent 0.204 ms end to end for 1,048,576 resident trades. Separate event probes measured 0.070 ms for the slowest local GPU before reduction. Repeated submission, cross-device reduction and final ranking can consume much of the time for small shards.

## Decision

Capture the local work on each [collective](024-device-reduction.md) member once during snapshot construction. The original compute stream starts capture. The copy stream joins through the dependency protecting reusable buffers and rejoins compute after the last upload. Only pinned plans include uploads. Retain the snapshot, streams and device buffers for the lifetime of the graph.

Keep NCCL and final selection outside capture. This preserves the ordered group submissions across devices and allows both execution paths to share one communicator. Interleave replay and direct launches on identical buffers. Select the method before starting the query clock. Charge graph construction to the shared setup and include every graph launch in the observations. Verify all slots for each method and check every returned top ten.

## Tradeoffs

Graph construction adds an up-front cost. Capturing NCCL could further reduce dispatch work but would also couple the lifetime and launch order of graphs across devices. Keep direct submission available. Report both methods even when replay loses.
