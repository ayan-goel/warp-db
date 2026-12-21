# WarpDB progress

**Current stage** · M0 complete. Next is the first CUDA round trip on Modal.

## 2026-12-20 · M0 CPU reference

Implemented [the typed CPU plan](decisions/003-cpu-reference.md), two duplicate-preserving join strategies, checked integer aggregation, the JSON query command, and deterministic E1 fixtures. The [CPU instructions](../README.md#run-the-cpu-reference) reproduce the build and checks.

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
