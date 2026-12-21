# 047 · Keep worker assignment in the cloud

Accepted · 2026-12-21

## Context

The local client disconnected during a multi-host run. GPU workers timed out while waiting for private queue assignments. A separate GPU acceptance run stopped after compilation. Neither produced usable timing data.

## Decision

Run candidate selection, key generation, assignment, cancellation and result collection in a bounded CPU function in the same Modal application. Run the client with the detach flag so a missed heartbeat does not stop the application. Keep the independent worker and queue deadlines. The coordinator GPU still owns the query clock and all reply processing. The CPU function returns results to the launcher for local validation and storage. Failure before collection still leaves no publishable measurements.

## Alternatives and tradeoffs

Longer worker timeouts would pay for idle GPUs during a client outage. A CPU coordinator adds startup and a second result transfer outside the timed region. Until a run has returned, check the application state and usage before retrying. Detached jobs can outlive their client.
