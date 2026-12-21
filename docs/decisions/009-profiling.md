# 009 · Profile the executor independently

Accepted · 2026-12-20

Both [Nsight attempts](../progress.md#2026-12-20--m6-profiling-blocker) failed on Modal. The project owner approved deferring those captures until before final release so SQL and distributed validation can proceed.

Use seven stream intervals and corresponding host timestamps on a separate concentrated E1 run. Phase markers start after arena creation. Total wall time includes setup and teardown. Report arena usage at each boundary and counters returned by the task scheduler. Time can include host launch gaps, input copies and synchronization. Do not infer kernel utilization from these intervals.

Try the [CUPTI Activity API](https://docs.nvidia.com/cupti/12.8.1/api/group__CUPTI__ACTIVITY__API.html) in a separate process and preserve failures. Accept a capture only after query verification, worker and transfer checks and zero lost records. This avoids adding CUPTI to the execution library. Render a separate SVG timeline from validated CUPTI records using the first device activity as time zero. Preserve exact widths in the hover text for events narrower than a pixel. Blank intervals alone cannot establish why the stream was idle. Defer hardware counter analysis such as warp stalls and achieved occupancy. Continue using the uninstrumented measurements in [008](008-measurement.md) for comparisons.
