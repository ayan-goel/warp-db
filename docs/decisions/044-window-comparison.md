# 044 · Measure layout and transfer savings on the same workers

Accepted · 2026-12-21

## Context

The [batch measurements](040-batch-depth.md) found that local execution consumed nearly the whole critical path on large requests. The [time layout](041-window-pack.md) changes both GPU access and transfer volume. Results from different workers cannot isolate these effects.

## Decision

Use the [private host launcher](034-host-transport.md) with a local one-A10 option. Compare immutable snapshots of all eight blocks. Keep the pinned five-byte delta and grouped resident eight-byte controls. Add the full-image upload, a pruned upload with the same two-stage kernel, a pruned direct-to-portfolio kernel and both resident variants. Record complete and selected input sizes per block, including dictionary or directory metadata, padding and labels. Replay the sizes from independent CPU histograms. Include each re-upload and final host merge in wall time.

Use one local worker on seeds 42 through 49 to compare plans. Repeat with seeds 50 through 57 and a full distributed team, retaining a matched one-host reference. Use both staged host and dense GPU reductions locally and take the lower median separately for each layout and batch size. Use packed and certified distributed replies with unchanged fallback semantics. Compare the same host count and network method across layouts. Time single requests and batches of eight. The full pinned control only needs the single-request local measurement to isolate pruning.

## Alternatives and tradeoffs

The chart compares the best measured local combinations, so separate rows show each reduction. Report preparation costs separately. Calculating a break-even point from the setup difference and per-call medians is an estimate for repeated use of a fixed snapshot. It excludes data loading and registration common to all plans. Pruning relies on an exactly aligned time predicate. The benchmark measures no arbitrary SQL speedup.
