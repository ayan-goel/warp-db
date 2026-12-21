# WarpDB progress

**Current stage** · Design only. No implementation milestone has started.

## 2026-12-20 · Project documentation

- Preserved the supplied specification as [SPEC.md](../SPEC.md) and established it as the [source of truth](decisions/001-specification-and-history.md).
- Added the [project overview](../README.md) and [agent instructions](../AGENTS.md) for maintaining the specification, progress log, and decision records together.
- Selected [Modal for GPU testing](decisions/002-modal-gpu-testing.md) and clarified which tests run locally and how to record the GPU environment.

**Verification** · The renamed file matched the original byte for byte before the documentation edits. All 43 internal links resolved. Each workload in the README accounts for 1,048,576 matches, consistent with E1. No engine code, build configuration, or GPU jobs were created.

**Next milestone** · [M0](../SPEC.md#12-build-sequence-and-release-criteria) covers the CPU build, typed columns, fixture, and generator. Its exit test requires independent verification of the reference query and all three skew distributions.
