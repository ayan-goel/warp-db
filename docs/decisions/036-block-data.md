# 036 · Bound multi-host inputs with independent trade blocks

Accepted · 2026-12-21 · [039](039-host-pipeline.md) adds a second set of trade seeds.

## Context

The [cross-host tape](032-host-data.md) uses a fixed label table and a registered trade snapshot. Scaling beyond one prepared allocation requires a larger logical query without retaining all input columns on the host. Repeating a query over one snapshot measures batch throughput, while this workload must return one global answer over distinct trades.

## Decision

Generate up to eight [blocks](../../bench/engines/block_data.py) of 25,165,824 trades each. Block indices start at zero and use seed 42 plus the index. Every block uses the same 262,144 labels from the original generator with seed 42 and 1,048,576 trades. Block zero thus reproduces the original 24× host benchmark. The full input contains 201,326,592 trades and one logical label relation. Repeating a physical label inside that relation still counts every match.

Generate, validate and register one block at a time. Release its host columns before generating another. Record its checksum and retain the complete DuckDB totals. The original join distributes over concatenated trade rows because each trade belongs to exactly one block and joins against the same labels. Add the complete per-portfolio arrays before ranking. Reject amounts beyond signed 64-bit range, counts beyond unsigned 64-bit range or nonzero amounts with no matches. Keep matched zero amounts and sort ties by ascending portfolio ID.

## Validation and tradeoffs

Summing the eight whole-block turnover bounds gives 40,399,264,434,060,604, within signed 64-bit arithmetic. Every four-block subset of this fixture fits 45 turnover bits and 19 count bits per portfolio. Across the 70 subsets, the maxima were 32,224,546,407,427 and 504,777. The global maxima were 50,699,970,000,917 and 1,005,973. These require 46 and 20 bits respectively. Unpack any narrowed representation before the global sum and recheck the bounds if the inputs change.

This method trades additional setup work for bounded host memory. A single materialized join over all eight blocks would require retaining much larger input columns. The [CPU tests](../../tests/block_data_test.py) compare a smaller concatenated query directly with the blockwise oracle and cover ties, overflow and winners absent from all local top tens.
