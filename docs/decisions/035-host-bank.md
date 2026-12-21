# 035 · Combine multiple tape chunks on each GPU before host exchange

Accepted · 2026-12-21

## Context

A single compact tape has a bounded staging allocation. Sending one [portfolio fragment](031-host-rank.md) after every chunk of a larger query would multiply both synchronization and network traffic. Each chunk already has a persistent rank graph and device storage for its complete portfolio totals.

## Decision

A worker borrows one to eight distinct dense rank plans with the same portfolio domain and device. The caller keeps them alive and exclusively available until the bank is released. Every execution launches all local graphs on their existing streams. Events join the other streams to the first. One kernel sums all chunk totals by portfolio, and one download into pinned memory precedes the host wait. The result has one slot for every portfolio, including empty slots. Only the global merge applies the limit.

The dense output uses 64-bit unsigned sums followed by counts. The optional packed bank output uses 45 low bits for turnover and 19 high bits for count. This differs from the single-tape codec because several chunks can contribute to one portfolio. For 4,096 portfolios the dense and packed payloads are 65,536 and 32,768 bytes respectively. Both include an additional 128 bytes of block status in the local download only.

Check every addition before accumulating. Reject values over the nonnegative signed 64-bit range for dense output, or the field maxima for packed output. A failing block invalidates the entire result before writing to caller memory. The receiver must unpack before adding and check the global bound independently.

## Alternatives and tradeoffs

Sequential host accumulation needs fewer prepared plans but incurs one wait and one transfer per chunk. Independent streams permit overlapping the local uploads and computation while retaining each chunk's working set. The eight-plan cap bounds kernel parameters and event storage. Packing reduces network bytes at the cost of a narrower admissible aggregate range. Keep the dense option for larger totals.
