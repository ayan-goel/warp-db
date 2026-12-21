# 004 · Isolate CUDA validation from CPU builds

Accepted · 2026-12-20 · Hardware validation pending

## Context

The first M1 check must distinguish build, transfer, kernel launch, and synchronization failures before any query operator relies on them. CPU developers must retain a toolkit-free build.

## Decision

Enable CUDA only in the `cuda-release` preset. Compile for the GPU visible to the worker. Use a [Modal function](../../tools/modal_smoke.py) requesting one T4 and the CUDA 12.8.1 development image on Ubuntu 24.04. The image choice follows [Modal’s CUDA guidance](https://modal.com/docs/guide/cuda). Keep the source upload limited to build files, source, and tests. Run CTest and Compute Sanitizer memcheck, propagating nonzero exits.

Use single-owner buffers, streams, and events for the first transfer. A tiny kernel inverts 64-bit words, making stale input detectable. Repeat with changed data on the same allocation and check every returned word. Check the elapsed event interval for validity only.

## Tradeoffs

Native compilation ties the build to its worker. The T4 is an initial test choice, not a hardware requirement. Compiling on that worker uses GPU allocation time but keeps host and device tools in one environment. The small buffers use pageable host memory and per-test allocations. The arena, pinned streaming buffers, and timing protocol for actual comparisons remain separate work.
