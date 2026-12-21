# 002 · Run GPU tests on Modal

Accepted · 2026-12-20

## Context

The CPU reference must be usable on a development machine without CUDA. Validating device synchronization, memory access, and scheduling costs requires real NVIDIA hardware.

## Decision

Run CPU-only checks locally. Use [Modal](https://modal.com/) for GPU correctness tests, integration tests, Compute Sanitizer, profiling, and benchmarks. Record the actual worker configuration with each benchmark as specified in the [timing protocol](../../SPEC.md#timing-and-reporting-protocol).

## Tradeoffs

Requiring a local NVIDIA GPU would tie development to a particular machine. Modal separates GPU testing from local development, but worker startup can affect elapsed time and hardware can vary. Record startup separately and compare execution modes on the same hardware configuration.

If a required tool or topology is unavailable, record the gap. The distributed release still needs a [two-host recovery test](../../SPEC.md#two-host-demonstration-for-r4).
