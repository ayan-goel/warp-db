# 047 · Choose the worker assignment path

Accepted · 2026-12-21

## Context

The local client disconnected during a multi-host run. GPU workers timed out while waiting for private queue assignments. A separate GPU acceptance run stopped after compilation. Neither produced usable timing data.

## Decision

Dispatch a single worker directly without a queue. For multiple workers use the original connected client by default. Two detached runs with remote assignment reached worker setup and were canceled before returning data. The cause remains unconfirmed.

With the experimental `--remote-assignment` option, run candidate selection, key generation, assignment, cancellation and result collection in a bounded CPU function in the same Modal application. Run the client with the detach flag so a missed heartbeat does not stop the application. Keep the independent worker and queue deadlines. The coordinator GPU still owns the query clock and all reply processing. The CPU function returns results to the launcher for local validation and storage. Failure before collection still leaves no publishable measurements.

## Alternatives and tradeoffs

Longer worker timeouts would pay for idle GPUs during a client outage. A CPU coordinator adds startup and a second result transfer outside the timed region. Until a run has returned, check the application state and usage before retrying. Detached jobs can outlive their client.
