# WarpDB progress

**Current stage** · One-off CPU and GPU comparisons verified

## 2026-12-21 · Measure incremental GPU submission against DuckDB

The [second Modal worker](https://modal.com/apps/ayan-goel/main/ap-TPCi00dJOHf5qNOkRALEi5) ran the updated CPU and GPU checks and passed all eight sanitizer invocations. The CLI timed out waiting for final log lines after the complete result arrived. Released the detached worker and verified all WarpDB jobs stopped. The [second comparison](../reports/overlap/README.md) includes 600 measured and 120 initial or warmup requests. Local replay reproduced the source hashes, all pair totals and both encoded lengths on both days. DuckDB used perfect hashing on the narrow key. All 52 local benchmark tests passed.

Both direct paths beat the fastest DuckDB control in all 60 rounds. The [CPU and GPU policies](decisions/049-one-off-market.md) use explicit selection. The four-thread CPU scan was fastest for both dates. The [README](../README.md#historical-market-data) separates one-off from prepared performance and includes both GPU and CPU timings. The measurements start after decoding and use data grouped by instrument. Further generalization needs different physical orderings and volumes.

## 2026-12-21 · Verify one-off results and pipeline GPU validation

The [first worker](https://modal.com/apps/ayan-goel/main/ap-6mtEvfPci8l7Z5D3T1Pny7) passed the CPU tests, four CUDA suites and eight Compute Sanitizer checks. Replayed both days of the [first comparison](../reports/once/README.md). All 540 post-warmup observations matched, with 108 first or warmup calls also verified. The CPU medians were 4.722 and 2.237 ms. Bulk GPU reduction trailed DuckDB on January 11. The detached container was released after verification. Added [incremental validation](decisions/049-one-off-market.md) and tests of late sparse and unordered fallback. Both CPU builds passed 18 tests each. Next check the two GPU policies on a single worker.

## 2026-12-21 · Eliminate snapshot creation for single requests

Added [direct CPU and GPU scans and a faster reusable builder](decisions/049-one-off-market.md). CPU release and sanitizer builds each passed all 18 tests. The direct CPU scan agreed with both historical decimal references locally. Added DuckDB narrow-key and cuDF host selection controls. Next verify CUDA, run the matched suite, and replay all source counts and timings.

## 2026-12-21 · Publish two days of individual spot trades

The [Modal A10 run](https://modal.com/apps/ayan-goel/main/ap-BLibvYhqHmBqQZwD5MNhcV) passed all three rank suites and eight Compute Sanitizer checks. The client timed out waiting for the last log lines after returning the complete [comparison](../reports/market/README.md). The worker was stopped and verified inactive. All 49 benchmark tests passed. Local replay of all 24 checksum-pinned archives matched the source counts, all decimal turnover and match counts, and the independently reconstructed image and upload sizes. The [validator](../bench/engines/market_evidence.py) checked the schedule and input hashes for 540 measured samples across nine plans and two days.

Under the [historical protocol](decisions/048-historical-market.md), the pinned medians were 1.8660 ms on Jan 11 and 0.8052 ms on Jan 14. DuckDB's materialized partition was faster for a single request including setup. WarpDB's estimated crossover was 129 and 89 repeated calls respectively. Added [source attribution and reproduction commands](../README.md#historical-market-data) and a Matplotlib chart. These two dates cover a fixed half-day predicate on one GPU. A broader generalization would need more dates, venues and query windows.

## 2026-12-21 · Preserve exchange quantities and prices

Verified all 24 Binance Vision archive checksums for the [historical benchmark](decisions/048-historical-market.md). Loaded 8,758,816 and 3,944,801 individual trades. All three DuckDB plans reproduced the original decimal totals and counts on both dates. Added wide quantity segments and retained exact exchange milliseconds. Both CPU builds passed 17/17 including 1,000 seeded round trips. Next check CUDA, Compute Sanitizer and all nine plans on the same A10.

## 2026-12-21 · Measure the trade layout and transfer limits

[Single A10](https://modal.com/apps/ayan-goel/main/ap-yE8FgGIEJYC2jqmWKdw0Al) · [Eight A10 hosts](https://modal.com/apps/ayan-goel/main/ap-oZaCcDeJ5LF89GwYro1dct)

Direct dispatch and the connected team launcher both completed. The [standalone comparison](../reports/price_local/README.md) recorded 960 observations. The [matched scaling comparison](../reports/prices/README.md) recorded 1,920. Both refreshed CPU builds passed 16/16 tests each. All 43 local benchmark tests passed. Regenerating the three reports and their Matplotlib figures reproduced identical files. Replayed both comparisons and the 780 observations from the [first input](../reports/local/README.md) against independent CPU inputs, ordered DuckDB results, byte counts and any certificate decisions. All 480 timed certified requests succeeded without fallback.

The [transfer accounting](decisions/044-window-comparison.md) shows 24.22 GB/s effective for the pinned baseline and 24.32 GB/s with price runs. Shrinking the upload from 966 to 176.351 MiB cut single-host latency 5.50×. Resident execution improved 6.14×. On eight hosts, resident fused execution took 1.96 ms end to end with a median maximum local time of 0.18 ms. Network and coordinator work now limit single-request scaling. The measurements do not isolate physical link saturation. Next separate dispatch and reply time before changing distributed scheduling. Hardware counter work remains deferred as described in the [profiling decision](decisions/009-profiling.md).

## 2026-12-21 · Separate one-host dispatch from team placement

[Acceptance](https://modal.com/apps/ayan-goel/main/ap-i1KYyT8Oc5OWBn5SRHwD8c) passed 38 CUDA-build tests and 38 Compute Sanitizer checks. The local sanitizer rerun passed 16 tests, and cluster and profile checks passed. Seven layout tests cover independent byte reconstruction. Two eight-host runs ([first](https://modal.com/apps/ayan-goel/main/ap-Ya4BMDPGnaniX7q3Sk5DzG), [second](https://modal.com/apps/ayan-goel/main/ap-WhOKqDjlgG0HozZcXnOHbR)) were canceled after placement. Neither returned a measurement. Updated [assignment](decisions/047-remote-rendezvous.md) to isolate single-host work and restore connected team launches. Next collect both matrices and replay the evidence.

## 2026-12-21 · Isolate placement from the local client

The [first price comparison](https://modal.com/apps/ayan-goel/main/ap-hdmXx6GeSfGPsuPDqV20BV) expired at assignment and the [test driver](https://modal.com/apps/ayan-goel/main/ap-F7hZbGKRvt1dCEVxkPNpUR) lost its client after compilation. Both stopped. The local CPU build passed 16 tests. Its sanitizer build timed out during the relay check after a 900-second clock gap. Retry without changing the deadlines. Moved [assignment into Modal](decisions/047-remote-rendezvous.md) and added a setup estimate to the [local report](../reports/local/README.md). Next check detached runs.

## 2026-12-21 · Verify time partitions and add skew-aware price grouping

[Single A10](https://modal.com/apps/ayan-goel/main/ap-7El2pD1td5U8swDZ5NcASJ) · [Acceptance](https://modal.com/apps/ayan-goel/main/ap-uL36ySBkdr1FUzFeuy01Pc)

The [local comparison](../reports/local/README.md) passed all 780 observations and offline replay including transfer sizes. Pinned latency fell from 41.8250 to 11.6084 ms with the direct kernel. Resident latency fell from 3.6886 to 0.7388 ms. The CUDA suite passed 36 tests and 34 sanitizer checks. The full-image control confirmed an additional saving from partition pruning. Added [price runs](decisions/045-price-runs.md) and their [GPU decoder](decisions/046-price-scan.md). Local optimized and sanitized price round trips passed. Next compare with the direct kernel and original layouts on a separate snapshot and check distributed gains.

## 2026-12-21 · Add same-host and cross-host controls

Implemented the [window comparison](decisions/044-window-comparison.md) and offline checks of directory sizes, ownership and timing coverage. All five layout evidence tests passed. Both fresh CPU builds passed 15/15 tests each. CUDA compilation completed on an A10. Next verify the full suite, run the timing matrix and replay both snapshots.

## 2026-12-21 · Integrate partitioned trade scans

Added a [lossless encoder](decisions/041-window-pack.md), two [warp reductions](decisions/042-window-kernel.md) and [full, pruned and resident inputs](decisions/043-window-transfer.md). CPU round trips passed optimized and sanitizer checks. Independent arithmetic emulation matched all segment lengths from 1 to 768. Added GPU cases for boundary values, mixed banks, invalid inputs, overflow and 1,000 seeds. Next verify CUDA execution and compare against prior layouts on the same A10.

## 2026-12-21 · Label host charts by hardware

Use one hardware label in [the scaling chart](../reports/holdout/scaling.png) and its two related plots per [decision 029](decisions/029-benchmark-publication.md). Regenerate from unchanged samples and keep the baseline and request sizes in text. Continue the new local trade paths.

## 2026-12-21 · Simplify the comparison plot

Keep the timing boundary on the [first README plot](../reports/grouped/comparison.png). [Decision 029](decisions/029-benchmark-publication.md) keeps the hardware and measurement details in the surrounding text. Rebuilt the Matplotlib plot from the existing samples. No measurements changed. Next test compact time partitions against the existing trade paths.

## 2026-12-21 · Publish batch turnaround and the observed limits of overlap

The [eight-host depth sweep](https://modal.com/apps/ayan-goel/main/ap-zXCmTwyEWt2v1EWgV2SVoH) passed four sanitizer checks, 600 observations and independent replay. The [comparison](../reports/depth/README.md) shows 187.6 queries/s on pinned batches of 32 (7.83×) and 1,829.6 queries/s on resident batches of 128 (6.76×). The [local execution interval](decisions/040-batch-depth.md#measurement) is close to total turnaround for both, limiting additional gains from exchange overlap.

All five distributed runs together contain 6,300 timed requests covering 46,200 query executions. Verified each manifest revision, block and shard identities, answers and certificate decisions. An additional native replay of both large datasets at widths two, four and eight matched independent sorted IDs, cutoffs, payloads and complete answers. Rebuilt all README charts from raw data. The CPU and sanitizer builds passed 14 tests each and 36 local Python tests passed. Shared the configuration table formatter across the three host reports.

Further gains on these long batches require faster local processing or transfer. For individual requests the private link still matters. The results cover prepared data and one fixed analytical query. Cold redistribution and failure recovery have separate timing boundaries.

## 2026-12-21 · Validate tuning and holdout across eight hosts

[Certified run](https://modal.com/apps/ayan-goel/main/ap-0wTcPy0wkYcUjL5xgoljGl) · [Holdout](https://modal.com/apps/ayan-goel/main/ap-YAqHaZqDBnyO7U3zLhMH7L) · [A10 acceptance](https://modal.com/apps/ayan-goel/main/ap-NtLHW39iQmIyNrwSazuduy)

The [tuning run](../reports/certified/README.md) passed 1,320 observations. The [holdout](../reports/holdout/README.md) passed 1,680. Local reconstruction confirmed all four runs including whether every certificate needed fallback. None did on these snapshots. The holdout reached 181.7 pinned and 1,313.2 resident queries/s with eight hosts, candidate summaries and overlapping replies. The full packed control reached 180.2 and 1,223.6. The A10 suite passed 34 tests and 30 sanitizer checks. All four bank sanitizer checks also passed on each run. Added the [batch-depth sweep](decisions/040-batch-depth.md) and local control matrix tests. Next check longer batches and their wall times.

## 2026-12-21 · Overlap reply processing with coordinator GPU work

Added a [single receiver and per-query merge](decisions/039-host-pipeline.md) for batches, with and without candidate summaries. Preserved sequential comparisons. Fixed the holdout before measurement at seeds 50 through 57. The [block report](../reports/blocks/README.md) documents the original dense baseline and staged control. Both local builds passed 14/14 CPU tests on the certificate implementation. The 31 local Python tests passed, including ordered overlap and fallback. Next run the independent snapshot and validate all distributions and answers.

## 2026-12-21 · Measure eight A10 hosts and reduce network traffic

[Eight hosts](https://modal.com/apps/ayan-goel/main/ap-kv8JWnMhyRRxXkuhq7mki3) completed [900 observations](../reports/blocks/samples.jsonl). Offline replay verified all 30 configurations. The new bank passed four sanitizer checks. Both CPU presets passed 13/13 tests and [GPU acceptance](https://modal.com/apps/ayan-goel/main/ap-PU0HkppBmU9FhJr9X1T8Bb) passed 33/33 tests and 30 sanitizer checks. One-host CPU staging beat GPU reduction for pinned latency (41.85 vs 44.76 ms). Eight hosts took 7.50 ms with packed replies. Resident latency stopped improving beyond two hosts.

Added [certified replies](decisions/038-certified-merge.md) and an extra one-host staged throughput control. A local analysis of these eight blocks found one global winner ranked 674th on one host. The 1,024-slot setting was chosen with knowledge of this fixture. It is a workload-specific experiment. Native adversarial and randomized checks and 14 Python host tests passed including full-batch fallback. Next compare both reply formats on the same hosts.

## 2026-12-21 · Scale the trade comparison beyond one rank plan

[Four A10 hosts](https://modal.com/apps/ayan-goel/main/ap-2h9YoL4xzOOP74PkDjOr3L) passed 1,800 observations and independent replay. At 25,165,824 trades, the [pinned comparison](../reports/hosts/README.md) reached 1.86× lower median latency and 3.10× batch throughput. Individual resident requests slowed down. The [A10 suite](https://modal.com/apps/ayan-goel/main/ap-4DUL6LyzAoo61hY581LkyN) passed 32 CTests and 30 sanitizer checks. Both local CPU presets passed 13 tests each.

Added [GPU-local reduction](decisions/035-host-bank.md), [independent blocks](decisions/036-block-data.md) and a [matched control](decisions/037-multi-block-measurement.md). The block generator passed five local tests. Next check the new GPU path, widened merge and fixed-workload scaling on separate hosts.

## 2026-12-21 · Select real hosts and connect their GPU workers

Implemented [worker selection, repeated queries and validation](decisions/034-host-transport.md). Both CPU builds passed 13 tests and the two Python input and evidence suites passed ten. The [T4 request](https://modal.com/apps/ayan-goel/main/ap-fRSeTqPp54zXqfFHbaOfhn) remained unallocated and was released. Use the same full test driver on the A10s available for the performance runs. Collect new host and timing evidence before claiming speedups.

## 2026-12-21 · Prepare the cross-host data path

The [east T4 probe](https://modal.com/apps/ayan-goel/main/ap-cK5jjbykk63UBO4i7AFV56) timed out. Two US West A10 workers connected directly, but the [first check](https://modal.com/apps/ayan-goel/main/ap-p95KmkDOzFeV3A8tM7vNKM) assumed one receive filled an entire frame. A [four-container probe](https://modal.com/apps/ayan-goel/main/ap-RrCDKR3w5j2MlyXJZDYvyw) read until complete and found just two distinct Linux boot identities. Select one worker per distinct host and GPU for timing.

Added [dense and packed GPU output](decisions/031-host-rank.md), [snapshot checks](decisions/032-host-data.md) and [global selection](decisions/033-host-merge.md). Standalone merge, sanitizer and CPU data checks passed. The 25,165,824-trade input reaches 125,315 matches on a portfolio globally, but no two-way shard exceeds 62,881. Next run the GPU gates and benchmark the same snapshots across private links.

## 2026-12-21 · Simplify the GPU count chart

Removed the workload, repetitions and timing direction from the [second README chart](../reports/symbols/placement.png) per request. Regenerated it from the saved H100 timings and verified the hardware label, annotations and plotted curves. The [plotting decision](decisions/029-benchmark-publication.md) records the change. Next check direct private connectivity before launching the cross-host benchmarks.

## 2026-12-21 · Publish scaling and competitive benchmarks

The [H100 experiment](https://modal.com/apps/ayan-goel/main/ap-97ZBX2f1YUF7nuyBAQLI8W) checked all sums and counts outside the timer and every timed top ten. The [90 configurations](../reports/symbols/README.md) contain 2,700 interleaved measurements plus 270 process controls. With 8,388,608 trades, four grouped GPUs partitioned by symbol had a 69.3 µs median after 418.3 ms preparation. Eight took 104.1 µs even though the slowest local event interval fell from 17.8 to 15.8 µs. More GPUs added end-to-end overhead. On the same worker, replicated labels won at eight GPUs for pinned and ordinary resident input. The topology query failed, so no physical link or bandwidth explanation is inferred.

Published the [T4 comparisons](../reports/grouped/README.md) and [H100 curves](../reports/symbols/README.md) from the validated records. The Matplotlib images and report text reproduced byte for byte locally. All eight new benchmark manifests reference commits in the repository. Kept the runtime Python visible in language statistics and excluded the [benchmark harness](decisions/029-benchmark-publication.md) only. The Modal upload filter retained all 163 matching source files and rejected local experiments.

**Verification** · Both local CPU presets passed 12/12 tests. All 12 benchmark unit tests and 16 archived exchange checks passed. Single-threaded DuckDB reproduced all seven competitive cases and all four scaling input sizes. The [complete Modal T4 run](https://modal.com/apps/ayan-goel/main/ap-jdE9Q7UqXsyhw1b6J69TPd) passed 30/30 tests, streaming SQL verification and 30 quick sanitizer checks with no reported errors, hazards or leaks. The meter read $2.98 cumulative and $0 billed after credits with all WarpDB apps stopped.

**Limits** · These are repeated queries on fixed snapshots. Reordering and sharding increase setup time. No automatic routing change follows from these comparisons. Further attribution of the coordination overhead needs separate phase measurements. Direct multi-host performance and the deferred Nsight work remain outside these results.

## 2026-12-21 · Remove label replication from symbol partitions

The [eight-A100 run](https://modal.com/apps/ayan-goel/main/ap-lsi2HYFRIiss20UAf0nuES) matched DuckDB for [60 configurations](../reports/rank8/README.md), including offline checks of the four input hashes and top tens. Grouping cut the one-device resident median 5.60× on the large tape. Eight GPUs lost to four there. Added [symbol partitioning](decisions/030-symbol-shards.md) to evaluate the cost of redundant label processing. Standalone CPU checks passed nonuniform symbols, tied outcomes, duplicate labels and empty-shard rejection.

The [single T4](https://modal.com/apps/ayan-goel/main/ap-SsBJGBTCQD2U0CiEDsQDx1) passed seven drivers and all 16 quick Compute Sanitizer checks. Offline verification matched all seven [grouped inputs and answers](../reports/grouped/README.md) and validated 77 configurations. Grouped orders improved both scales and placements. Grouped trades lost on the selective resident tape. No automatic routing change.

Applied the [scratch-file exclusions](decisions/029-benchmark-publication.md) to Modal uploads as well as Git. Check the complete CPU and GPU builds and publish the paired results next.

## 2026-12-21 · Add grouped plans and reproducible plots

Added [grouped orders](decisions/027-grouped-orders.md) and [grouped resident trades](decisions/028-grouped-trades.md) alongside the compact controls. Host syntax checks passed. A standalone CPU layout check compared 1,000 grouped tapes with the original sorted records. GPU results are pending. The rank suite interleaves direct and replay dispatch for all three placements.

The [publication rules](decisions/029-benchmark-publication.md) use Matplotlib for README figures and keep the Python benchmark harness reproducible. Local attribute checks excluded only Python under `bench/` from GitHub language detection. Scratch scripts, local notebooks and generated inputs matched the ignore rules. Next verify both matrices, render the plots and check the hosted revision.

## 2026-12-21 · Validate price offsets and replay

The [T4 run](https://modal.com/apps/ayan-goel/main/ap-wYxtJoQWPHy6YvZGMPKE1f) passed six drivers, 12 quick sanitizer runs and [70 configurations](../reports/fast/README.md). The [eight A100s](https://modal.com/apps/ayan-goel/main/ap-GXW52W7uCOEtyhZuInfsUq) ran [40 configurations](../reports/team8/README.md). Graphs reduced median time for 19 of 20 pairs. At one device and 1,048,576 resident trades the graph median was 0.1526 ms versus 0.1515 ms direct. Separate full-array audits passed before timed rounds.

Both CPU presets passed 11/11. Offline verification matched all four scaling inputs and seven comparison cases. The evidence test suite passed five checks including rejecting corrupt rank diagnostics and dropped observations. The topology probe failed again. The cumulative Modal meter read $1.78 after both workers stopped. Next test whether grouping can avoid contention.

## 2026-12-21 · Measure direct launches through eight GPUs

Both local CPU presets passed 11/11 tests. The [single T4](https://modal.com/apps/ayan-goel/main/ap-E0cD3M9jqLQn2lMMBRtgQW) passed the six GPU drivers, four Compute Sanitizer tools on quick cases for each new layout, and all [70 configurations](../reports/pipeline/README.md). The offline DuckDB replay matched all seven input hashes and answers.

The [four T4s](https://modal.com/apps/ayan-goel/main/ap-kQGGZfo13HqjyBJMuLRIV4) and [eight A100s](https://modal.com/apps/ayan-goel/main/ap-m0yvTKVMh21FBjYvwFmzrq) returned correct complete arrays and ordered results. Local replay matched the checksums and winners of all [16 T4](../reports/team4/README.md) and [20 A100](../reports/team8-direct/README.md) configurations. The T4 resident path lost at four devices on both fixed inputs. The GPU topology probes failed, so we make no link bandwidth claims.

Added [price offsets](decisions/025-delta-tape.md) and [rank graphs](decisions/026-rank-graphs.md) to test the remaining transfer and launch costs. Repeat the T4 and eight-device experiments and record regressions as well as wins.

## 2026-12-21 · Widen the eight-device hardware choices

The first [eight-device request](https://modal.com/apps/ayan-goel/main/ap-tWUGOJJitQhzNbSlZjlbWe) remained queued for several minutes. Added two full-host alternatives to [ADR 024](decisions/024-device-reduction.md) and the runner. Added an [offline verifier](../bench/engines/verify_teams.py) for the input digests and ordered answers. Results are pending.

## 2026-12-21 · Accept native streams when recording events

The [second compile](https://modal.com/apps/ayan-goel/main/ap-Q1Pul767mDuCnL2iFFSVBC) reached the collective C++ target and rejected a borrowed stream argument. Added an explicit overload for native CUDA streams, retaining the owning wrapper interface. No results were produced.

## 2026-12-21 · Strong and weak scaling protocol

The local single-threaded full-group DuckDB query returned the same winners as the original limited query. The [collective runner](../bench/engines/teams.py) checks the entire reduced array in separate diagnostic rounds and each ordered answer during timing. The [report](../bench/engines/team_report.py) validates device counts, checksums, plan coverage and the same-worker process controls. Run the largest allocation first and report any unavailable sizes.

## 2026-12-21 · Expose borrowed CUDA events

The [first build](https://modal.com/apps/ayan-goel/main/ap-NMTbOTOqcIrXp4TzF4mMao) stopped during compilation. The stream dependency calls required a native event accessor. Added a borrowed handle following the stream ownership pattern. No timings were recorded.

## 2026-12-21 · Compact uploads and GPU ranking

Added forced trade, order and scan layouts with explicit domain checks and overlapping uploads. The [device reduction](decisions/024-device-reduction.md) combines the full arrays of portfolio sums and counts across GPUs before the global top ten. Host syntax checks passed for all three new test drivers and the C ABI. Run the randomized CUDA drivers, sanitizer cases and matched engine comparison on Modal, then check scaling on a single multi-GPU host.

## 2026-12-21 · Compact scan results and verification

The [compact run](https://modal.com/apps/ayan-goel/main/ap-xrapWPaPGZrjtEBLaknXs2) passed randomized comparisons, the prepared-plan tests and four bounded sanitizer tools. Rebuilt the seven datasets locally and rechecked [56 configurations](../reports/compact/README.md) with 1,680 timed observations. The eight-byte representation reduced the large scan from 11.03 to 5.87 ms after setup. DuckDB measured 6.15 ms and had better tail latency. WarpDB led all seven host-input medians in this allocation. Timing variation and the compiled queries limit generalization.

A clean checkout passed all 11 CPU tests in release and ASan/UBSan. Eleven Python tests passed, including matching input hashes, negative preparation costs and full rank group counts. Rechecked 19 distributed records against the CPU executable. All jobs stopped with the meter showing $0.79 before credits and $0 billed.

Next, profile coordinator overhead on the resident path, where the [two-GPU measurement](../reports/shards/README.md) regresses. Direct networking between comparable hosts, full-host loss recovery, larger rank counts, file ingestion, broader SQL and final Nsight profiling remain outside these results.

## 2026-12-20 · Halve scan input transfers

[Decision 020](decisions/020-compact-scan.md) defines the 32 MiB upload for 4,194,304 rows. The CUDA driver compares the packed result to an independent scalar sum on every nonempty generated case. Added failure checks for quantities, date spans and discounts that cannot be encoded. Host syntax checks passed and the prior report regenerated unchanged. Rerun the full comparison with this additional plan.

## 2026-12-20 · Repeated-query performance and local scaling

Rechecked [all 54 configurations](../reports/reuse/README.md), including 1,620 timed observations, against seven reconstructed datasets and single-threaded DuckDB. Pinned uploads with resource reuse lowered all seven medians by factors of 1.35–2.11. The four-million-line Q6 derivative took 11.08 ms from pinned input versus 0.308 ms from resident input and 6.87 ms for DuckDB. Investigate a smaller transfer representation for this scan.

The [two-T4 job](https://modal.com/apps/ayan-goel/main/ap-zJZSyZokSGr06u1DHDvYNr) passed the prepared tests, randomized tape checks and four sanitizer tools. [All 270 measured queries](../reports/shards/README.md) matched the reference. Pinned input scaled from 5.185 to 3.210 ms. Resident input regressed from 0.839 to 0.879 ms. Keep both boundaries visible and avoid a general two-GPU routing rule.

## 2026-12-20 · Eliminate local sorting before the global merge

The [single-device job](https://modal.com/apps/ayan-goel/main/ap-6zU35zm5OlMOnibOCHwwul) passed the randomized CUDA drivers, prepared-plan tests and four Compute Sanitizer checks. A clean archive passed all 11 CPU tests in release and ASan/UBSan. The interleaved engine measurements are running.

Added [direct rank output](decisions/019-direct-partials.md) and a test for the empty, zero-turnover and duplicate-label slots. The C++ host syntax check passed. Use the two-device matched run to verify device behavior and scaling.

## 2026-12-20 · Reuse allocation and separate transfer costs

Pushed the nine E2 and E3 commits through `7dd9797`. The offline verifier accepted all 16 two-GPU and three two-host records. Separate-host traffic ran over the private relay, which establishes recovery on worker exit and leaves direct network scaling unmeasured.

Added [prepared plans](decisions/018-prepared.md) for all seven benchmark inputs. Tests cover released or mutated sources, repeated queries, output capacity and invalid input. The host C++ syntax check and six local data and evidence tests passed. Run the CUDA checks, Compute Sanitizer and a single interleaved comparison before making performance claims.

## 2026-12-20 · Weighted labels and final evidence checks

The [label job](https://modal.com/apps/ayan-goel/main/ap-iI6H8fOPLRn0XARbZbQurY) passed 1,000 randomized checks for both dense paths, four bounded Compute Sanitizer tools and 279 recorded query calls. The [label report](../reports/labels/README.md) separates logical pairs, active labels and weighted updates. Fewer updates gave mixed results, including a slower selective median and worse hot-tape p95. [Decision 017](decisions/017-label-multiplicity.md) keeps the variant opt-in. The same default tape had materially different times on separate workers. The [three-engine comparison](../reports/engines/README.md) uses only the shared allocation.

Updated inbound setup links in the specification and earlier reports to match the product README. The final source archive passed all 11 CPU tests in release and sanitizer configurations. Nine Python tests cover the data, numerical references, warp boundaries, dense exchange and corrupted records. The engine verifier replayed all input checksums and answers. All WarpDB Modal apps stopped. The meter read $0.69 before credits and $0 billed. The physical two-GPU link is unavailable through the topology probe. Repeat measurements across hosts before generalizing performance. Nsight remains deferred per [decision 009](decisions/009-profiling.md).

## 2026-12-20 · Count label multiplicity before updating portfolios

Added the [weighted label variant](decisions/017-label-multiplicity.md) and a matched three-plan experiment. Local reconstruction predicts 88,566 weighted contributions for 7,552,136 logical matches on the hot tape. Check the CUDA implementation against 1,000 nested-loop seeds and bounded sanitizer cases, then measure all three input distributions.

## 2026-12-20 · Paired measurements and reader documentation

The [paired two-T4 job](https://modal.com/apps/ayan-goel/main/ap-FvTVcL6kGZyPKKsAKoACvK) returned 180 exact results. [Dense totals](../reports/scale-dense/scale.md) reduced the two-rank median from 14.295 to 7.410 ms. Strong speedup was 1.309× and doubling work at constant rows per GPU raised latency 3.0%. The single-rank p95 regressed from 46.12 to 50.81 ms. The physical PCIe fabric was hidden. The comparison uses process pipes on one host.

Rebuilt all 270 scaling input hashes and the seven engine datasets locally. Eight Python tests passed including damaged evidence and malformed partials. A clean archive passed 11 CPU tests each in release and ASan/UBSan, plus 16 recorded two-GPU checks. Regenerated and visually inspected the engine and scaling plots. The [README](../README.md) presents product behavior, tradeoffs, benchmark results and reproduction commands. All jobs stopped with $0.68 metered and $0 billed at this check.

The engine comparison combines trades by symbol. Check the separate build-label multiplicity variant in section 5 without changing the shared comparison matrix.

## 2026-12-20 · Local coordination cost

The [two-T4 retry](https://modal.com/apps/ayan-goel/main/ap-X5fPKrOcjM3zH4aHLjvUUV) captured PCI bus IDs with no physical link visibility. [All 90 trials](../reports/scale/scale.md) matched DuckDB. Strong scaling regressed from 13.58 to 14.51 ms despite faster rank computation. [Decision 016](decisions/016-portfolio-exchange.md) defines a matched experiment for reducing result conversion and coordination overhead. Three CPU tests checked merging, tie order, invalid keys, zero-value groups and overflow. Measure both layouts on the same two GPUs.

## 2026-12-20 · Measured scheduler controls and equivalent queries

The [E2 job](https://modal.com/apps/ayan-goel/main/ap-1TT1jONhPJc3EO7laEGGDK) passed 24 tests and 16 bounded Compute Sanitizer runs. The [six comparisons](../reports/e2/README.md) include 9,810 stage samples and 1,302 full-query records. None of 14 persistent comparisons cleared both routing thresholds.

The [engine job](https://modal.com/apps/ayan-goel/main/ap-u99lG23kIcSpYdOtWioN44) completed all [40 configurations](../reports/engines/README.md). A fresh local single-threaded DuckDB replay reproduced all seven input hashes and exact outputs. Early aggregation reduced the default trade median from 16.204 ms to 7.443 ms. DuckDB led both filter and reduction cases. WarpDB's trade p95 exceeded DuckDB's on every tape.

The [first scaling job](https://modal.com/apps/ayan-goel/main/ap-o2OMRrqh7MhrewOPVZ8gqd) stopped before measurements when `nvidia-smi topo -m` exited 255. Preserve the diagnostic and bus IDs per [decision 015](decisions/015-engine-comparison.md), then retry on two T4s.

## 2026-12-20 · Competitive benchmark protocol

Implemented deterministic trade and order generators, Python-to-CUDA bindings, equivalent DuckDB SQL and cuDF operations, plus a coordinated scaling run. [Decision 015](decisions/015-engine-comparison.md) defines the timing boundaries. Three CPU test groups passed, and both trade query formulations agreed on all three full-size datasets. An uncommitted checkout prevented one measurement launch, so subsequent measurements run from isolated clean copies. The E2 build passed all 24 CPU and CUDA tests. Timings and sanitizer checks are pending.

## 2026-12-20 · CUDA image compatibility

The [first image build](https://modal.com/apps/ayan-goel/main/ap-GtXtsuZmTS70CGPKDSuUgH) stopped before measurement. The pinned cuDF version selects Numba 0.61.2, which requires NumPy below 2.3. Aligned both Modal data generators on NumPy 2.2.6 in [decision 014](decisions/014-analytics.md).

## 2026-12-20 · Performance experiments and analytics kernels

Added [scheduler, dispatch and materialization controls](decisions/013-runtime-comparisons.md), a held-out query matrix and [three typed CUDA workloads](decisions/014-analytics.md). Eleven CPU tests passed, including invalid dense domains and aggregation overflow. The CUDA build, randomized checks, Compute Sanitizer and benchmark results require Modal.

## 2026-12-20 · Two-host recovery verified

The [two-host run](../reports/recovery/README.md) executed broadcast, shuffle and injected-failure shuffle on separate T4 and A10 hosts. The IPv6 probe failed, so the run used the ephemeral queue route in [decision 012](decisions/012-gpu-transport.md). Both processes restarted under the same query ID and snapshot. Only attempt two published the recovery result. Direct cross-host TCP and loss of an entire host remain unverified.

A fresh Git archive passed all ten CPU tests in release and ASan/UBSan builds, including the queue relay. The [offline verifier](../bench/verify_cluster.py) passed all 19 GPU exchange cases against the CPU executable and rejected seven deliberately corrupted recovery records. All WarpDB jobs stopped. The latest billing summary showed about $0.71 metered and $0 billed after credits.

The exit tests establish correctness for the stated fixtures. General SQL planning, pinned overlap, adaptive skew replication, additional E2 ablations and held-out routing tests remain open. Keep automatic routing disabled and defer Nsight as agreed.

## 2026-12-20 · Private connectivity fallback

The [second two-host job](https://modal.com/apps/ayan-goel/main/ap-P4xB5o4QApbtOYZj5MBq4m) built the rank binaries twice but timed out at registration on both attempts. No answer was published. Added a private reachability probe and [queue relay](decisions/012-gpu-transport.md). A local test using two CPU ranks and in-memory channels propagated the rank exit and returned the exact reference answer on attempt two.

## 2026-12-20 · Limit idle GPU time

The [first paired-host attempt](https://modal.com/apps/ayan-goel/main/ap-F6UKShDno2oYPBzsMBYwME) acquired the T4 but reported unavailable L4 capacity. Stopped the idle worker. [Decision 012](decisions/012-gpu-transport.md) now allows A10, L4 or L40S for rank one and defers starting rank zero until the other worker starts. The topology and correctness checks are unchanged.

## 2026-12-20 · CUPTI timeline

Rendered the [62-event activity timeline](../reports/instrumented/timeline.svg) from the checked capture and inspected the result. [Decision 009](decisions/009-profiling.md) records the time origin and display limits. The renderer withheld charts for dropped and incomplete records. The offline distributed verifier also rejected seven corrupted copies of the paired GPU evidence.

## 2026-12-20 · Two T4s verified

[The paired run](../reports/dual/README.md) checked all four fixtures on two T4 GPUs. Both strategies passed under host relay and NCCL. [Independent replay](../bench/verify_cluster.py) agreed with the CPU reference and the expected transfer volumes. Modal reported a generic hostname. The two-host launcher checks the registered boot digests instead, as recorded in [decision 012](decisions/012-gpu-transport.md).

## 2026-12-20 · Modal placement adjustment

The [first launch](https://modal.com/apps/ayan-goel/main/ap-iSNDNxKtNvpjetquccBl6G) failed before execution because Modal rejected the AWS provider constraint. Removed it from the private worker definitions while retaining the shared region. See [decision 012](decisions/012-gpu-transport.md).

## 2026-12-20 · Transport integration and sanitizer checks

All 30 bounded Compute Sanitizer invocations in the [single-T4 run](https://modal.com/apps/ayan-goel/main/ap-20yBNKtSJu1eQI5l0CZi1J) completed with zero reported errors or hazards. This covers memcheck, initcheck, racecheck and synccheck for streaming and GPU partitioning.

Added an optional one-host NCCL helper and [two GPU validation topologies](decisions/012-gpu-transport.md). Both CPU presets passed nine tests each. The loopback suite includes a file-copy stand-in for the NCCL handshake. Native peer transfer and separate-host execution still require Modal.

## 2026-12-20 · CUPTI capture, streaming SQL and rank exchange

The [profiling run](https://modal.com/apps/ayan-goel/main/ap-cSnoY3o5LV5SbjDymCftwR) passed 14 tests and captured [62 activities](../reports/instrumented/README.md) without drops or invalid records. Build, probe and scan were the longest measured stream interval across the four diagnostic launches. Nsight remains deferred. Automatic routing stays disabled.

[Decision 010](decisions/010-streaming-sql.md) records the SQL binder and serial device-bounded execution. The [Modal smoke run](https://modal.com/apps/ayan-goel/main/ap-20yBNKtSJu1eQI5l0CZi1J) passed all 18 tests, including the [32-batch SQL check](../reports/streaming.json), hot-key splits, global ordering, overflow and 1,000 GPU partition seeds. The sanitizer run was still in progress at this checkpoint.

[Decision 011](decisions/011-rank-exchange.md) records the bounded host relay, owner reduction and whole-query retry. Both CPU builds passed all nine tests with loopback enabled. The local sandbox blocked loopback sockets on the first pass. The next gates are a two-device comparison with a single GPU and a two-host injected failure.

## 2026-12-20 · Independent profiling

Added opt-in stream markers and host timestamps, memory and scheduler counters, and a separate CUPTI Activity executable. [Decision 009](decisions/009-profiling.md) records the revised milestone. Seven CPU tests passed and the phase driver passed host syntax checking. CUDA compilation and captures are next.

## 2026-12-20 · M6 profiling blocker

The [second capture](https://modal.com/apps/ayan-goel/main/ap-awGTnnuUFT8qfhfxC6yttX) compiled with CUDA 12.8.93 and verified the concentrated query. Changing the profiler packages to CUDA 13.2 reproduced both failures.

- [Nsight Systems 2025.6.3](../reports/profile-13/nsys.log) failed during GPU timestamp conversion. No usable timeline was saved.
- [Nsight Compute 2026.1.1](../reports/profile-13/ncu.log) could not initialize the counter library and reported `LibraryNotLoaded`. No hardware-counter data was collected.

A working profiler environment or an explicit change to the M6 exit criteria is needed. The [measured latency and worker traces](../reports/comparison/README.md) remain valid for their stated intervals. A complete phase breakdown, remaining E2 comparisons and independent holdout validation are still outstanding. No automatic routing threshold has been changed.

All eight Modal apps stopped. The CPU build from a clean Git archive and the local ASan/UBSan build each passed seven tests. The final GPU comparison build passed all 14 tests. The graph, replay and query sanitizer checks were run before the 256-thread extension.

## 2026-12-20 · M6 profiler compatibility

The [first capture](https://modal.com/apps/ayan-goel/main/ap-ENvezKGNnics4wCEpBwkh7) verified the query. [Nsight Systems](../reports/profile/nsys.log) failed converting GPU timestamps. [Nsight Compute](../reports/profile/ncu.log) returned `LibraryNotLoaded`. The launcher now separates CUDA 13.2 profiling tools from the CUDA 12.8 compiler to check whether a tools update resolves either failure.

## 2026-12-20 · M6 full-query comparisons

The [T4 run](https://modal.com/apps/ayan-goel/main/ap-gPyfZkKX2bUwuOB5nwHIhY) at `3d6345c` passed all 14 tests including the follow-up graph checks and 256-thread replay. The [comparison](../reports/comparison/README.md) records 1,080 measured full queries, 36 first calls, 2,880 tile sweep samples and 2,304 per-block intervals. All measured results were verified. Recomputed medians independently from the raw records. Grid-stride had the lowest ordered single-key median. Persistent counter workers won the shuffled single-key case. The sampled inputs are not independent holdouts, so automatic routing remains disabled.

## 2026-12-20 · M6 profiler setup

Added a [separate profiling command](../SPEC.md#profiling) to keep probe overhead out of the timing runs. The local CLI loaded successfully. The hardware run must verify timeline and counter access independently.

## 2026-12-20 · M6 measurement paths

Added a [full-query timer, block size sweep and diagnostic worker trace](decisions/008-measurement.md). The CUDA schedule accepts 128 and 256 threads, with occupancy and graph binding based on the selected size. The comparison runs five warmups and 30 measured repetitions per configuration. Hardware results are pending.

## 2026-12-20 · M5 dependency workers

Added [validated task graphs](decisions/007-task-graph.md), bounded hints, shard stealing and split ranges. The [T4 run](https://modal.com/apps/ayan-goel/main/ap-bHEdpxlWAvDapb5DnFx3ff) passed all 14 tests, including 100 randomized GPU graphs, chains, diamonds, high fan-in, one worker, disabled hints, single-slot queues and delayed publication. The graph suite checked physical pair positions and exactly-once completion. All four sanitizer tools reported clean short graph cases. Local release and sanitizer builds passed all seven CPU tests including 1,000 randomized DAGs.

Added follow-up tests for corrupted graph metadata, empty barriers and an explicit single-worker CLI invocation. These cases await the next GPU run.

## 2026-12-20 · E1 expansion results

The [Modal run](https://modal.com/apps/ayan-goel/main/ap-8GWrc4WoA24NihlrjPLhqT) at `d0fecd4` passed all 12 tests. The [report](../reports/e1/e1.md) includes 900 verified samples on one T4 running CUDA 12.8.93. For ordered single-key input, median expansion took 228.71 ms assigning each trade to one thread, 0.080848 ms using static tiles, and 0.082256 ms using persistent workers. The fastest conventional mode had a lower median than the persistent counter on all six inputs. The schedule comparison excludes query preparation and finalization. Keep routing unchanged.

## 2026-12-20 · Controlled E1 harness

Added an opt-in [Modal benchmark](../SPEC.md#initial-e1-comparison) and offline report generator. The five expansion modes reuse input buffers and run in seeded, interleaved order. Schedule preparation and verification stay outside the CUDA event interval. Synthetic report validation passed. Hardware timing is pending.

## 2026-12-20 · M2–M4 full query and replay

[Modal validation](https://modal.com/apps/ayan-goel/main/ap-n94hFHIhDXehYBcrvoufRn) passed all 12 CTest suites on the T4 with CUDA 12.8.1. The [expansion stage](decisions/006-expansion.md) was tested in row, tiled, graph, grid-stride, persistent and one-block persistent configurations. Each ran 100 seeded random plans and all six ordered/shuffled E1 cases. DuckDB checked the small query and all 1,024 E1 groups against the CPU and GPU modes. Replays with changed payloads matched the CPU.

Short query and replay cases passed memcheck, initcheck, racecheck and synccheck. All six local CPU suites passed in release and with ASan/UBSan. These results establish correctness on the tested cases. They do not establish a speedup.

## 2026-12-20 · M1 selection and scan verified

[Transfer validation](https://modal.com/apps/ayan-goel/main/ap-e0VomtcR1TKXC0m39BzyAT) passed all six tests and leak checking. The [M1 run](https://modal.com/apps/ayan-goel/main/ap-tgwMzhRBa7NMWW1TPO9pEb) passed all ten CTest suites on a Tesla T4 with 40 SMs, driver 620.70.10 and the CUDA 12.8.1 development image. All six local CPU suites passed.

Verified the [arena and stable selection design](decisions/005-selection.md) with tail, capacity, overflow, 64-bit prefix, and multilevel cases. Scan and selection each included 1,000 deterministic randomized inputs. Short scan and selection cases passed memcheck, initcheck, racecheck and synccheck. The transfer and arena passed memcheck. No speed comparison was made.

## 2026-12-20 · M1 transfer test prepared

Added an opt-in CUDA preset, device buffer and stream/event owners, and a [Modal smoke test](decisions/004-cuda-smoke.md) covering 0, 1, 31, 32, 33, 127, 128, and 129 words. It uses changed input for the second pass at each nonempty size.

**Local checks** · The five CPU suites still pass in Release and under both sanitizers. Modal SDK 1.7.1 loaded the launcher. Mocked subprocess checks verified command order and failure propagation.

**Pending** · This Mac lacks `nvcc`. No Modal job was submitted. CUDA compilation, the device round trip, and Compute Sanitizer remain unverified. M1 still requires the device arena and stable filter, scan, and projection operators after the transfer check.

## 2026-12-20 · M0 CPU reference

Implemented [the typed CPU plan](decisions/003-cpu-reference.md), two duplicate-preserving join strategies, checked integer aggregation, the JSON query command, and deterministic E1 fixtures. The [CPU instructions](../README.md#run-locally) reproduce the build and checks.

**Verification** · All five CTest suites passed in Release and under AddressSanitizer plus UndefinedBehaviorSanitizer on macOS arm64 with Apple Clang 21, CMake 4.0.3, Python 3.14.4, and DuckDB 2.0.1.

- The small fixture produced portfolios 7 and 9 with turnover 940 and 540, match counts 4 and 2, and offsets `[0, 2, 4, 6, 6]`.
- Both CPU strategies matched an independent label-first oracle on 1,000 seeded plans each. Fixed cases covered arithmetic limits, empty inputs, duplicate pairs, sparse offsets, ties, and invalid requests.
- DuckDB independently reproduced the reference answer and all three full-size E1 distributions. The CPU returned all 1,024 expected groups for ordered and seed-42 shuffled probes. Each input had exactly 1,048,576 matches. Per-probe counts and offsets were checked separately.

No CUDA compilation, GPU tests, or performance measurements were performed in M0.

## 2026-12-20 · Project documentation

- Preserved the supplied specification as [SPEC.md](../SPEC.md) and established it as the [source of truth](decisions/001-specification-and-history.md).
- Added the [project overview](../README.md) and [agent instructions](../AGENTS.md) for maintaining the specification, progress log, and decision records together.
- Selected [Modal for GPU testing](decisions/002-modal-gpu-testing.md) and clarified which tests run locally and how to record the GPU environment.

**Verification** · The renamed file matched the original byte for byte before the documentation edits. All 43 internal links resolved. Each workload in the README accounts for 1,048,576 matches, consistent with E1. No engine code, build configuration, or GPU jobs were created.

**Next milestone** · [M0](../SPEC.md#12-build-sequence-and-release-criteria) covers the CPU build, typed columns, fixture, and generator. Its exit test requires independent verification of the reference query and all three skew distributions.
