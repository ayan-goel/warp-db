# 003 · Verify one typed CPU plan against independent SQL

Accepted · 2026-12-20

## Context

The reference join must preserve identical labels, expose incorrect offsets, and run at the full E1 size. A nested loop over 65,536 trades and 1,048,576 labels would compare over 68 billion pairs per case.

## Decision

- Keep the schema in typed, contiguous column vectors. Validate their lengths before indexing. The fixed turnover plan exposes the half-open timestamp window and limit. General SQL binding remains in R3.
- Keep a nested loop for small inputs. For E1, index every label row by symbol, retaining input order and duplicates. Both paths stream contributions into groups. Store selected row positions, counts, and offsets for diagnostics. Only capture individual pairs on request.
- Check selected products as signed 64-bit values. Accumulate in signed 128 bits, then check every final sum before ordering and limiting. The checked unsigned 64-bit match count bounds the widest possible sum. This permits intermediate cancellation and requires a compiler with wide integer support.
- Generate E1 in probe order by default. A supplied seed drives Fisher–Yates with explicit rejection sampling and MT19937-64 so library shuffle implementations cannot change test inputs. Use symbol plus one as the trade ID through permutations.
- Keep DuckDB in a separate Python test process. Run the [SQL](../../queries/turnover.sql) on independently constructed tables and compare ordered rows with the CPU command. Check intermediate traces against a label-first implementation for small randomized inputs and exact fanouts for E1.

## Tradeoffs

The index uses additional host memory proportional to the build side. The fixed plan avoids a parser dependency but cannot execute arbitrary SQL. The independent test process adds a Python dependency only for validation and can catch bugs shared by both C++ strategies.
