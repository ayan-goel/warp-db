# Two GPUs on one Modal host

[Raw validation records](validation.json) · [Modal run](https://modal.com/apps/ayan-goel/main/ap-CudEn5geKjPQZeBn0yPrLD) · [Reproduction](../../SPEC.md#gpu-exchange-checks)

All 16 executions agreed with a single T4 running the complete query and the CPU reference. The two workers used separate Tesla T4 devices on one Linux host. CUDA 12.8.93 compiled the native helper. NCCL reported version code 22501.

| Fixture | TCP broadcast | TCP shuffle | NCCL broadcast | NCCL shuffle |
|---|---|---|---|---|
| Trades small | Pass | Pass | Pass | Pass |
| Uniform | Pass | Pass | Pass | Pass |
| Concentrated | Pass | Pass | Pass | Pass |
| Single key | Pass | Pass | Pass | Pass |

Each E1 broadcast sent 8 MiB of label payload between the GPUs through NCCL. Shuffle sent 4 MiB of input between peers. With ordered probes and the two-way hash, the trades were already on the owning device. These counts exclude local copies and the subsequent partial-group exchange.

The host relay also handles local partitions. The NCCL helper stages chunks through host memory and creates a new communicator per exchange. Each configuration ran once for correctness. Elapsed times include process startup and validation, so these records cannot establish a speedup.
