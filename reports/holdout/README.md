# Distributed turnover on 201,326,592 trades

[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Method](../../docs/decisions/037-multi-block-measurement.md)

Eight equal trade blocks are split evenly across up to 8 distinct Linux hosts in us-west, each with one NVIDIA A10. Pinned runs upload trades on every query. Resident runs scan trades grouped by symbol in GPU memory. Trade seeds range from 50 through 57. Each host checks local portfolios against DuckDB before timing. Every timed top ten matches the combined reference.

The coordinator measures dispatch through CPU ranking, including its own GPU work and private TCP exchange. Initial distribution, connection setup, registration and layout preparation are excluded. The one-host baseline uses whichever local reduction has the lower median for each placement and batch size, staged CPU or dense GPU. Ratios use median times. Throughput is eight full queries divided by median batch seconds.

The chart uses all 4,096 packed slots for each single query and overlaps reception and ranking with GPU execution in batches. Both paths include the complete exchange.

![Pipelined query speedups by placement and host count](scaling.png)

## Packed replies

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.8459 | 1.00× | 334.1651 | 23.9 | 1.00× |
| pinned | 2 | 23.9285 | 1.75× | 178.6728 | 44.8 | 1.87× |
| pinned | 4 | 12.5198 | 3.34× | 89.5659 | 89.3 | 3.73× |
| pinned | 8 | 7.4806 | 5.59× | 47.0555 | 170.0 | 7.10× |
| resident | 1 | 3.7013 | 1.00× | 29.4838 | 271.3 | 1.00× |
| resident | 2 | 3.3770 | 1.10× | 16.8281 | 475.4 | 1.75× |
| resident | 4 | 2.5934 | 1.43× | 10.7113 | 746.9 | 2.75× |
| resident | 8 | 2.6628 | 1.39× | 9.0731 | 881.7 | 3.25× |

## Where blocks are combined

Single queries use the same GPU scans. The staged path downloads each block sequentially and sums on the CPU. The GPU path combines local blocks before one download. Both send 64 KiB per peer. Packing halves the payload to 32 KiB.

| Input | Hosts | Staged ms | GPU dense ms | Staged / dense | Packed ms | Dense / packed |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.8459 | 44.7877 | 0.934× | — | — |
| pinned | 2 | 23.0697 | 24.0344 | 0.960× | 23.9285 | 1.004× |
| pinned | 4 | 12.7231 | 12.7272 | 1.000× | 12.5198 | 1.017× |
| pinned | 8 | 7.8566 | 7.9177 | 0.992× | 7.4806 | 1.058× |
| resident | 1 | 4.0495 | 3.7013 | 1.094× | — | — |
| resident | 2 | 3.8503 | 3.5091 | 1.097× | 3.3770 | 1.039× |
| resident | 4 | 2.9995 | 2.8491 | 1.053× | 2.5934 | 1.099× |
| resident | 8 | 3.0230 | 3.0399 | 0.994× | 2.6628 | 1.142× |

## Certified replies

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.8459 | 1.00× | 334.1651 | 23.9 | 1.00× |
| pinned | 2 | 24.0202 | 1.74× | 178.7927 | 44.7 | 1.87× |
| pinned | 4 | 12.3421 | 3.39× | 89.3385 | 89.5 | 3.74× |
| pinned | 8 | 7.2201 | 5.80× | 45.0111 | 177.7 | 7.42× |
| resident | 1 | 3.7013 | 1.00× | 29.4838 | 271.3 | 1.00× |
| resident | 2 | 3.2412 | 1.14× | 16.7258 | 478.3 | 1.76× |
| resident | 4 | 2.5439 | 1.45× | 10.0840 | 793.3 | 2.92× |
| resident | 8 | 2.4942 | 1.48× | 7.1035 | 1,126.2 | 4.15× |

## Cost of certification

Each peer sends [1,024 candidates and a bound](../../docs/decisions/038-certified-merge.md) on omitted portfolios in an 8,712-byte payload. If the coordinator cannot prove the top ten, the entire request runs again with packed replies inside the same timer. Fallbacks count timed requests per configuration.

| Input | Hosts | Queries per request | Packed ms | Certified ms | Packed / certified | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 2 | 1 | 23.9285 | 24.0202 | 0.996× | 0/30 |
| pinned | 2 | 8 | 178.6728 | 178.7927 | 0.999× | 0/30 |
| resident | 2 | 1 | 3.3770 | 3.2412 | 1.042× | 0/30 |
| resident | 2 | 8 | 16.8281 | 16.7258 | 1.006× | 0/30 |
| pinned | 4 | 1 | 12.5198 | 12.3421 | 1.014× | 0/30 |
| pinned | 4 | 8 | 89.5659 | 89.3385 | 1.003× | 0/30 |
| resident | 4 | 1 | 2.5934 | 2.5439 | 1.019× | 0/30 |
| resident | 4 | 8 | 10.7113 | 10.0840 | 1.062× | 0/30 |
| pinned | 8 | 1 | 7.4806 | 7.2201 | 1.036× | 0/30 |
| pinned | 8 | 8 | 47.0555 | 45.0111 | 1.045× | 0/30 |
| resident | 8 | 1 | 2.6628 | 2.4942 | 1.068× | 0/30 |
| resident | 8 | 8 | 9.0731 | 7.1035 | 1.277× | 0/30 |

## Packed replies with pipelined batches

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.8459 | 1.00× | 334.1651 | 23.9 | 1.00× |
| pinned | 2 | 23.9285 | 1.75× | 179.3223 | 44.6 | 1.86× |
| pinned | 4 | 12.5198 | 3.34× | 89.4294 | 89.5 | 3.74× |
| pinned | 8 | 7.4806 | 5.59× | 44.3948 | 180.2 | 7.53× |
| resident | 1 | 3.7013 | 1.00× | 29.4838 | 271.3 | 1.00× |
| resident | 2 | 3.3770 | 1.10× | 16.7583 | 477.4 | 1.76× |
| resident | 4 | 2.5934 | 1.43× | 9.6647 | 827.8 | 3.05× |
| resident | 8 | 2.6628 | 1.39× | 6.5379 | 1,223.6 | 4.51× |

## Effect of overlapping work

[One receiver](../../docs/decisions/039-host-pipeline.md) authenticates replies and merges each complete result while the GPU works on the next query. Each comparison holds the wire format and batch size constant. Fallback counts include only the pipelined runs.

| Input | Hosts | Format | Sequential ms | Overlapped ms | Gain | Queries/s | Fallbacks |
|---|---:|---|---:|---:|---:|---:|---:|
| pinned | 2 | cert | 178.7927 | 178.9067 | 0.999× | 44.7 | 0/30 |
| pinned | 2 | packed | 178.6728 | 179.3223 | 0.996× | 44.6 | — |
| resident | 2 | cert | 16.7258 | 16.5693 | 1.009× | 482.8 | 0/30 |
| resident | 2 | packed | 16.8281 | 16.7583 | 1.004× | 477.4 | — |
| pinned | 4 | cert | 89.3385 | 89.3823 | 1.000× | 89.5 | 0/30 |
| pinned | 4 | packed | 89.5659 | 89.4294 | 1.002× | 89.5 | — |
| resident | 4 | cert | 10.0840 | 9.5797 | 1.053× | 835.1 | 0/30 |
| resident | 4 | packed | 10.7113 | 9.6647 | 1.108× | 827.8 | — |
| pinned | 8 | cert | 45.0111 | 44.0259 | 1.022× | 181.7 | 0/30 |
| pinned | 8 | packed | 47.0555 | 44.3948 | 1.060× | 180.2 | — |
| resident | 8 | cert | 7.1035 | 6.0920 | 1.166× | 1,313.2 | 0/30 |
| resident | 8 | packed | 9.0731 | 6.5379 | 1.388× | 1,223.6 | — |

## All configurations

Keys give trade count in units of 1,048,576, hosts, input, reduction format and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in milliseconds. The p95 is the 29th sorted sample. Rank shows the median slowest local execution time. Merge shows median coordinator CPU selection time. Setup is the maximum local plan preparation time across hosts. First is the first timed request after correctness checks. Plans share allocations.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned/cpu/1 | 41.8459 | 41.9046 | 41.8505 | 0.0438 | 41.8111 | 0.0272 | 1214.9187 | 41.9015 |
| 192/1/pinned/cpu/8 | 334.1651 | 334.5555 | 334.2026 | 0.1868 | 334.0111 | 0.1444 | 1214.9187 | 334.3449 |
| 192/1/pinned/dense/1 | 44.7877 | 44.8597 | 44.7916 | 0.0533 | 44.7484 | 0.0309 | 1215.1196 | 44.7667 |
| 192/1/pinned/dense/8 | 357.9852 | 358.3654 | 358.3336 | 2.0809 | 357.8140 | 0.1560 | 1215.1196 | 357.7577 |
| 192/1/resident/cpu/1 | 4.0495 | 4.1017 | 4.0502 | 0.0306 | 4.0178 | 0.0260 | 1781.3947 | 4.0652 |
| 192/1/resident/cpu/8 | 31.6486 | 31.9512 | 31.6800 | 0.1151 | 31.5121 | 0.1292 | 1781.3947 | 31.6841 |
| 192/1/resident/dense/1 | 3.7013 | 3.7256 | 3.7071 | 0.0179 | 3.6729 | 0.0238 | 1781.4358 | 3.7067 |
| 192/1/resident/dense/8 | 29.4838 | 29.5278 | 29.4820 | 0.0218 | 29.3472 | 0.1267 | 1781.4358 | 29.4696 |
| 192/2/pinned/cert/1 | 24.0202 | 24.3589 | 23.9608 | 0.2745 | 22.2441 | 0.0531 | 685.6013 | 24.3077 |
| 192/2/pinned/cert/8 | 178.7927 | 180.3890 | 179.0202 | 0.8039 | 177.6795 | 0.1701 | 685.6013 | 179.4187 |
| 192/2/pinned/cpu/1 | 23.0697 | 23.6031 | 23.1007 | 0.3066 | 20.9858 | 0.0408 | 685.5291 | 22.7743 |
| 192/2/pinned/dense/1 | 24.0344 | 24.9457 | 24.1158 | 0.3760 | 22.2191 | 0.0413 | 685.6949 | 24.0467 |
| 192/2/pinned/packed/1 | 23.9285 | 24.7223 | 24.0072 | 0.3922 | 22.2213 | 0.0366 | 685.5584 | 24.6002 |
| 192/2/pinned/packed/8 | 178.6728 | 181.2267 | 179.4460 | 2.2350 | 177.5249 | 0.1600 | 685.5584 | 180.1971 |
| 192/2/pinned/stream-cert/8 | 178.9067 | 179.9641 | 178.8439 | 0.6989 | 177.8298 | 0.3291 | 685.6013 | 177.9239 |
| 192/2/pinned/stream/8 | 179.3223 | 184.9608 | 179.7708 | 2.5208 | 177.6404 | 0.2742 | 685.5584 | 178.0983 |
| 192/2/resident/cert/1 | 3.2412 | 3.8084 | 3.2758 | 0.2364 | 1.8918 | 0.0400 | 920.8013 | 3.3606 |
| 192/2/resident/cert/8 | 16.7258 | 17.4288 | 16.8697 | 0.3690 | 14.9478 | 0.1676 | 920.8013 | 16.9769 |
| 192/2/resident/cpu/1 | 3.8503 | 4.3560 | 3.8540 | 0.3565 | 2.0599 | 0.0424 | 920.7716 | 3.9313 |
| 192/2/resident/dense/1 | 3.5091 | 4.2040 | 3.6863 | 0.3843 | 1.8722 | 0.0404 | 920.8101 | 3.6909 |
| 192/2/resident/packed/1 | 3.3770 | 4.0304 | 3.4610 | 0.2980 | 1.8706 | 0.0360 | 920.7940 | 3.5287 |
| 192/2/resident/packed/8 | 16.8281 | 17.4248 | 16.8975 | 0.2793 | 14.7981 | 0.1489 | 920.7940 | 16.9245 |
| 192/2/resident/stream-cert/8 | 16.5693 | 17.0440 | 16.6175 | 0.2548 | 14.9540 | 0.2525 | 920.8013 | 16.9474 |
| 192/2/resident/stream/8 | 16.7583 | 17.1889 | 16.8217 | 0.2393 | 14.8102 | 0.2499 | 920.7940 | 17.2813 |
| 192/4/pinned/cert/1 | 12.3421 | 12.8178 | 12.4050 | 0.2305 | 10.9772 | 0.0463 | 418.7525 | 12.8335 |
| 192/4/pinned/cert/8 | 89.3385 | 90.9678 | 89.5137 | 0.5471 | 87.4874 | 0.1903 | 418.7525 | 89.8012 |
| 192/4/pinned/cpu/1 | 12.7231 | 13.1157 | 12.7374 | 0.2082 | 10.5578 | 0.0550 | 418.7450 | 12.8383 |
| 192/4/pinned/dense/1 | 12.7272 | 13.3176 | 12.7859 | 0.2771 | 10.9441 | 0.0544 | 418.7842 | 12.9369 |
| 192/4/pinned/packed/1 | 12.5198 | 13.1688 | 12.5284 | 0.2400 | 10.9472 | 0.0403 | 418.7465 | 12.6044 |
| 192/4/pinned/packed/8 | 89.5659 | 90.0613 | 89.6442 | 0.2654 | 87.3235 | 0.1904 | 418.7465 | 89.8722 |
| 192/4/pinned/stream-cert/8 | 89.3823 | 89.9450 | 89.4150 | 0.3477 | 87.5145 | 0.3559 | 418.7525 | 89.5469 |
| 192/4/pinned/stream/8 | 89.4294 | 89.9708 | 89.4899 | 0.2470 | 87.3469 | 0.3141 | 418.7465 | 90.9672 |
| 192/4/resident/cert/1 | 2.5439 | 3.2460 | 2.5377 | 0.3277 | 1.0146 | 0.0445 | 517.8907 | 3.2725 |
| 192/4/resident/cert/8 | 10.0840 | 10.4492 | 10.0436 | 0.2816 | 7.7048 | 0.1817 | 517.8907 | 10.2457 |
| 192/4/resident/cpu/1 | 2.9995 | 3.4453 | 3.0700 | 0.2436 | 1.0995 | 0.0536 | 517.8487 | 2.8044 |
| 192/4/resident/dense/1 | 2.8491 | 3.3818 | 2.8945 | 0.2012 | 0.9848 | 0.0531 | 517.8945 | 3.0083 |
| 192/4/resident/packed/1 | 2.5934 | 3.2122 | 2.7005 | 0.3787 | 0.9744 | 0.0384 | 517.8820 | 3.9199 |
| 192/4/resident/packed/8 | 10.7113 | 11.3007 | 10.7278 | 0.2564 | 7.5756 | 0.1913 | 517.8820 | 11.0297 |
| 192/4/resident/stream-cert/8 | 9.5797 | 9.8294 | 9.4902 | 0.2777 | 7.7094 | 0.3288 | 517.8907 | 9.6086 |
| 192/4/resident/stream/8 | 9.6647 | 10.1207 | 9.6950 | 0.2765 | 7.5650 | 0.2909 | 517.8820 | 9.9389 |
| 192/8/pinned/cert/1 | 7.2201 | 7.9818 | 7.2635 | 0.3220 | 5.3277 | 0.0493 | 309.4899 | 6.8037 |
| 192/8/pinned/cert/8 | 45.0111 | 45.7512 | 45.1104 | 0.4067 | 41.9422 | 0.2484 | 309.4899 | 45.4943 |
| 192/8/pinned/cpu/1 | 7.8566 | 8.2858 | 7.8934 | 0.2433 | 5.3185 | 0.0826 | 309.4068 | 8.1385 |
| 192/8/pinned/dense/1 | 7.9177 | 8.6449 | 7.9773 | 0.4127 | 5.2935 | 0.0838 | 309.5764 | 7.8186 |
| 192/8/pinned/packed/1 | 7.4806 | 8.0510 | 7.4566 | 0.2854 | 5.2901 | 0.0498 | 309.4454 | 7.2450 |
| 192/8/pinned/packed/8 | 47.0555 | 47.7042 | 47.1392 | 0.3892 | 41.7795 | 0.2983 | 309.4454 | 47.1781 |
| 192/8/pinned/stream-cert/8 | 44.0259 | 44.4908 | 44.0831 | 0.3998 | 41.9416 | 0.3750 | 309.4899 | 43.9584 |
| 192/8/pinned/stream/8 | 44.3948 | 44.8987 | 44.3636 | 0.2983 | 41.7847 | 0.4192 | 309.4454 | 44.5821 |
| 192/8/resident/cert/1 | 2.4942 | 2.8948 | 2.4831 | 0.2717 | 0.5898 | 0.0502 | 258.4155 | 2.4170 |
| 192/8/resident/cert/8 | 7.1035 | 7.4954 | 7.1442 | 0.1747 | 4.1403 | 0.2443 | 258.4155 | 7.0414 |
| 192/8/resident/cpu/1 | 3.0230 | 3.4999 | 3.0855 | 0.3886 | 0.5852 | 0.0818 | 258.3922 | 2.9866 |
| 192/8/resident/dense/1 | 3.0399 | 3.5798 | 3.0560 | 0.2332 | 0.5729 | 0.0828 | 258.4178 | 2.8096 |
| 192/8/resident/packed/1 | 2.6628 | 3.1730 | 2.7061 | 0.3274 | 0.5636 | 0.0518 | 258.4121 | 2.9354 |
| 192/8/resident/packed/8 | 9.0731 | 9.4070 | 9.1196 | 0.1725 | 3.9832 | 0.2871 | 258.4121 | 9.6117 |
| 192/8/resident/stream-cert/8 | 6.0920 | 6.4591 | 6.0196 | 0.2931 | 4.1776 | 0.3616 | 258.4155 | 6.3404 |
| 192/8/resident/stream/8 | 6.5379 | 7.2815 | 6.6086 | 0.3544 | 3.9949 | 0.3570 | 258.4121 | 6.7951 |
