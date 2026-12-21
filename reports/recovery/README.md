# Two-host recovery on Modal

[Validation records](validation.json) · [Modal run](https://modal.com/apps/ayan-goel/main/ap-QHAfttlNqWQStcdJYfkRP3) · [Launcher](../../tools/modal_cluster.py)

One Tesla T4 and one NVIDIA A10 on distinct Linux workers ran the concentrated join. Each host exposed a single CUDA device. Both hostnames were `modal`. The Linux boot digests and device UUIDs differed, and each rank registered the boot digest of its assigned host.

The private IPv6 probe failed. The [queue relay](../../docs/decisions/012-gpu-transport.md) carried authenticated frames between loopback connections on the two hosts. It also forwarded the worker disconnect. All runs used this route.

| Run | Input payload | Input frames | Published attempt |
|---|---:|---:|---:|
| Broadcast | 18 MiB | 72 | 1 |
| Shuffle | 10 MiB | 40 | 1 |
| Shuffle with injected exit | 10 MiB | 40 | 2 |

Payload counts describe the successful input exchange, including local spans. Every run also exchanged 40,960 bytes of partial groups. The records include host staging, validation and queue delays. They establish correctness and recovery only.

## Failure trace

For query `8086978584879421320`, rank 1 exited after both input counts arrived and before the first payload round. The coordinator closed the failed connections and discarded attempt 1. The supervisors started both rank processes again.

| Rank | GPU | Attempt 1 PID | Attempt 2 PID |
|---|---|---:|---:|
| 0 | Tesla T4 | 640 | 648 |
| 1 | NVIDIA A10 | 633 | 640 |

The second attempt kept the query ID and all four shard digests. Each owner checked its complete groups before applying the limit. The coordinator published one result with portfolio IDs 0 through 9, each with turnover and count of 1,024. The single-GPU run and CPU reference agreed. This test exercises a worker process exit while its supervisor remains alive. Replacing a lost host and direct cross-host GPU transfer remain unverified.

## Recheck without GPUs

After the [CPU build](../../README.md#run-the-cpu-reference), run the following from the repository root.

```sh
.venv/bin/python bench/verify_cluster.py reports/dual/validation.json reports/recovery/validation.json
```

The verifier also compares the concentrated shard digests across the one-host and two-host records. See [GPU exchange checks](../../SPEC.md#gpu-exchange-checks) for a fresh Modal run.
