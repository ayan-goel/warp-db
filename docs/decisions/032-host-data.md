# 032 · Reproduce trade snapshots across hosts

Accepted · 2026-12-21

## Context

The [single-host benchmark](024-device-reduction.md) changes trade volume while keeping its label table fixed. Distributed timing comparisons require the same logical input and an independent way to detect dropped, duplicated or incorrectly reduced groups. An ordered top ten alone can hide errors in thousands of other groups.

## Decision

Generate the [fixed tape](../../bench/engines/host_data.py) at each host outside the query clock. Use the default seed and the labels from the 1,048,576-trade generator at every scale. Bind each scale to a checksum covering all columns. Split contiguous trades by rank and replicate the full label table, including duplicates. Changing the number of hosts reuses the global snapshot and expected result. The benchmark measures repeated queries on available shards and excludes initial data distribution.

Bound the entire tape before comparing shard sums. Check that the product of the maximum price, maximum quantity, largest label multiplicity and number of trades fits signed 64-bit arithmetic. Require nonnegative inputs. Compute the sum of all price-quantity products in bounded batches and multiply by the largest label multiplicity, matching native registration. This independent check covers contributions split across machines.

Run the [original join](../../queries/turnover.sql) in single-threaded DuckDB without its final limit. Keep the first ten ordered rows and all 4,096 turnover and count pairs. Run the same reference separately on each local shard before measurement. For packed transfers check that each local turnover fits 48 bits and each local count fits 16 bits. Unpack the fields before adding across hosts.

## Alternatives and tradeoffs

Generating complete input independently on each host costs setup memory and time. It avoids transferring source data during the timing experiment and makes a CPU-only replay possible. A stream of independent per-host generators would change the benchmark input when the number of hosts changes.

A single 64-bit word per portfolio suffices for the tested two-way shards, but narrowing the merged array would lose information. At 25,165,824 trades the largest local counts are 62,434 and 62,881. The largest merged count is 125,315. Preserve the full-width final totals and reject packed partials that exceed either field.
