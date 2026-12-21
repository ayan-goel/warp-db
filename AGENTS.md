# Working on WarpDB

Read [SPEC.md](SPEC.md) first. It is the source of truth for the project. Check the [progress log](docs/progress.md) and relevant [decision records](docs/decisions/) before starting work. Stay within the requested scope. A planned milestone is not authorization to start building it.

## Keep the record current

For every change, update **both `SPEC.md` and `docs/` in the same commit**.

1. Update the affected specification sections. If the design is unchanged, update implementation or verification status while preserving the contract.
2. Add a dated entry to [docs/progress.md](docs/progress.md) with the work completed, checks and outcomes, gaps, and next step. Link relevant decisions and evidence.
3. Record every new or changed design choice in `docs/decisions/NNN-short-title.md`. Include the date, status, context, decision, alternatives, and tradeoffs. When replacing a decision, link the records in both directions and mark the old one superseded. Preserve the reasoning.
4. Keep [README.md](README.md) accurate when project status, setup, or usage changes. Check links and verify that the documentation distinguishes proposed work from measured results.

## Write clean, readable, modular code

- Give each file one clear responsibility. Keep files short and split growing modules along responsibility boundaries before they become hard to review.
- Use descriptive names, small functions, and explicit interfaces. Make ownership, lifetimes, and failure paths easy to follow.
- Keep CPU interfaces independent of CUDA. Follow the milestone order and correctness criteria in [section 12](SPEC.md#12-build-sequence-and-release-criteria).

## Comment only where it helps

- Use brief comments to explain why a decision is necessary, what invariant it protects, or what would break if it changed. Skip obvious operations and comments that repeat the code.
- Document non-obvious bounds, ownership transfers, synchronization, task state transitions, and failure handling where they occur. Mark critical invariants explicitly.
- Explain the assumptions and tradeoffs behind optimizations. For benchmarks, explain how comparisons control noise and why the statistic or threshold matters.
- Open a proposed code diff with a short summary comment covering the change, expected impact, safety assumptions, and checks actually run.
- Remove stale comments and commented-out code. Avoid speculative claims and unrequested TODOs.

## Verify changes

- Run CPU-only checks locally without a CUDA toolkit. **Use Modal for all GPU testing**, including CUDA integration tests, Compute Sanitizer, profiling, and benchmarks.
- Check results against the independent references in [section 9](SPEC.md#9-correctness-and-failure-handling) before collecting timings. Follow [section 10](SPEC.md#10-experiments-and-profiling) for comparable runs and reproducible evidence.
- Record the actual hardware, software environment, inputs, and results. Report failed or skipped checks explicitly. A CPU check cannot establish GPU correctness.
