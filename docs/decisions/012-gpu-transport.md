# 012 · Compare paired GPUs and verify separate Linux workers

Accepted · 2026-12-20

## Context

The [host relay](011-rank-exchange.md) checks exchange semantics, but cannot establish GPU peer transfer or host separation. A successful local retry leaves the separate-host requirement open.

## Decision

Request [two T4 devices](https://modal.com/docs/guide/gpu) on one Modal worker. Compare broadcast and shuffle against a CPU-verified single-GPU query on all four fixtures. When CMake detects the NCCL headers and library, repeat these checks with the native peer transport. Preserve the detected build targets and the transport of each run. Explicit NCCL requests fail if the helper is missing.

A private temporary directory provides the NCCL rendezvous per attempt and exchange on one host. Local spans stay local. Remote records use [grouped peer sends and receives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html) with a 256 KiB limit per direction. Compare negotiated counts, digests and partition ownership after unpacking. Staging and per-stage communicator creation affect timings. The implementation makes no throughput or direct device-residency claims.

For the separate-host test, request a T4 and one of A10, L4 or L40S in the same region on [Modal private networking](https://modal.com/docs/guide/private-networking). The observed hostname on the T4 worker was simply `modal`. Check distinct Linux boot digests and GPU models, and compare the registered rank digests against that topology. Hostnames are informational. Probe private IPv6 reachability before compiling. A [two-host attempt](https://modal.com/apps/ayan-goel/main/ap-P4xB5o4QApbtOYZj5MBq4m) timed out at registration. On a failed probe, carry the authenticated byte stream between loopback sockets using an [ephemeral Modal queue](https://modal.com/docs/reference/modal.Queue). Preserve ordered EOF to propagate rank exits. Isolate each direction and attempt in a fresh FIFO partition. Record the route, keep session keys out of reports and never count queue traffic as a direct link measurement. A fresh host relay session runs each test. Verify broadcast, shuffle and a second shuffle with an injected rank exit against the same concentrated reference. Require new rank processes, the same shard digests, and one published result on attempt two.

## Tradeoffs

This avoids reserving full multi-GPU nodes just to test a two-rank protocol. The first launcher [failed during setup](https://modal.com/apps/ayan-goel/main/ap-iSNDNxKtNvpjetquccBl6G) because provider pinning was unavailable. Specify the region alone and verify the selected private route. An L4-only request stalled on capacity. Wait for the second worker to start before requesting the T4 and accept [GPU fallbacks](https://modal.com/docs/guide/gpu#gpu-fallbacks) for that second worker. Different GPU types rule out using these records as scaling benchmarks. The current NCCL helper needs a shared local directory. Cross-host data uses the host relay.
