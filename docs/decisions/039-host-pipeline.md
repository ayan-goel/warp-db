# 039 · Process remote replies during local GPU execution

Accepted · 2026-12-21

## Context

The [block suite](037-multi-block-measurement.md) computes eight complete results per throughput request. A worker already sends each result as it finishes. The coordinator's sequential receive loop waits until all eight local results are available. This leaves reception, authentication and global ranking on the critical path.

## Decision

Add two batch controls using the same GPU plans, one with all 4,096 packed slots per host and one with [certified replies](038-certified-merge.md). Keep CUDA calls on the coordinator's main thread. Give one helper thread exclusive access to the incoming streams until the batch is done. Read the next result from each peer, wait for the corresponding local result, then merge it immediately. Keep publication ordered. A failed local computation releases the helper. A failed verification rejects the request. Charge the entire repeat to the timer if certification is inconclusive.

Use a second input with trade seeds 50 through 57, preserving the original label relation. No tuning of the 1,024-entry candidate budget on these blocks. Time staged and dense one-host controls for both batch sizes, all earlier multi-host controls, and both pipelined modes on the same placement. Compare individual medians with individual medians and batch rates with batch rates. Use all-slot pipelining as the throughput comparison independent of certification. Report both codecs with and without overlap.

## Alternatives and tradeoffs

Running one receiver per rank would multiply thread wakeups and put additional load on the four CPU cores. Ordered reads on one receiver can stall behind a late peer. Local CUDA execution can still proceed independently. A receive error aborts the experimental session. Recovery would require a separate protocol.
