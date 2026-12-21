# Distributed turnover on 201,326,592 trades

[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Method](../../docs/decisions/037-multi-block-measurement.md)

Eight equal trade blocks are split evenly across up to 8 distinct Linux hosts in us-west, each with one NVIDIA A10. Pinned runs upload trades on every query. Resident runs scan trades grouped by symbol in GPU memory. Trade seeds range from 42 through 49. Each host checks local portfolios against DuckDB before timing. Every timed top ten matches the combined reference.

The coordinator measures dispatch through CPU ranking, including its own GPU work and private TCP exchange. Initial distribution, connection setup, registration and layout preparation are excluded. The one-host baseline uses dense GPU reduction for each placement and batch size, even where the staged control is faster. Ratios use median times. Throughput is eight full queries divided by median batch seconds.

![Packed query speedups by placement and host count](scaling.png)

## Packed replies

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 44.7630 | 1.00× | 357.9036 | 22.4 | 1.00× |
| pinned | 2 | 23.0901 | 1.94× | 178.7394 | 44.8 | 2.00× |
| pinned | 4 | 12.9127 | 3.47× | 90.3655 | 88.5 | 3.96× |
| pinned | 8 | 7.5034 | 5.97× | 46.8131 | 170.9 | 7.65× |
| resident | 1 | 3.6957 | 1.00× | 29.4217 | 271.9 | 1.00× |
| resident | 2 | 2.5134 | 1.47× | 16.0373 | 498.8 | 1.83× |
| resident | 4 | 2.5527 | 1.45× | 10.1875 | 785.3 | 2.89× |
| resident | 8 | 2.6585 | 1.39× | 8.7347 | 915.9 | 3.37× |

## Where blocks are combined

Single queries use the same GPU scans. The staged path downloads each block sequentially and sums on the CPU. The GPU path combines local blocks before one download. Both send 64 KiB per peer. Packing halves the payload to 32 KiB.

| Input | Hosts | Staged ms | GPU dense ms | Staged / dense | Packed ms | Dense / packed |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.8524 | 44.7630 | 0.935× | — | — |
| pinned | 2 | 22.1258 | 23.2593 | 0.951× | 23.0901 | 1.007× |
| pinned | 4 | 12.8286 | 13.0254 | 0.985× | 12.9127 | 1.009× |
| pinned | 8 | 7.9484 | 7.8973 | 1.006× | 7.5034 | 1.052× |
| resident | 1 | 4.0551 | 3.6957 | 1.097× | — | — |
| resident | 2 | 2.9846 | 2.7362 | 1.091× | 2.5134 | 1.089× |
| resident | 4 | 2.9688 | 2.8105 | 1.056× | 2.5527 | 1.101× |
| resident | 8 | 3.0378 | 3.0876 | 0.984× | 2.6585 | 1.161× |

## All configurations

Keys give trade count in units of 1,048,576, hosts, input, reduction format and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in milliseconds. The p95 is the 29th sorted sample. Rank shows the median slowest local execution time. Merge shows median coordinator CPU selection time. Setup is the maximum local plan preparation time across hosts. First is the first timed request after correctness checks. Plans share allocations.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned/cpu/1 | 41.8524 | 42.2900 | 41.9360 | 0.2330 | 41.8196 | 0.0265 | 1240.3927 | 41.8603 |
| 192/1/pinned/dense/1 | 44.7630 | 44.8694 | 44.7793 | 0.0666 | 44.7243 | 0.0305 | 1240.5711 | 44.7029 |
| 192/1/pinned/dense/8 | 357.9036 | 358.3351 | 357.8239 | 0.2731 | 357.7503 | 0.1490 | 1240.5711 | 357.7812 |
| 192/1/resident/cpu/1 | 4.0551 | 4.1323 | 4.0602 | 0.0327 | 4.0248 | 0.0244 | 1861.9278 | 4.0314 |
| 192/1/resident/dense/1 | 3.6957 | 3.7237 | 3.6967 | 0.0117 | 3.6684 | 0.0219 | 1861.9775 | 3.7089 |
| 192/1/resident/dense/8 | 29.4217 | 29.5923 | 29.4409 | 0.0551 | 29.2931 | 0.1245 | 1861.9775 | 29.4362 |
| 192/2/pinned/cpu/1 | 22.1258 | 23.0044 | 22.2074 | 0.3352 | 21.0102 | 0.0412 | 713.6978 | 22.6232 |
| 192/2/pinned/dense/1 | 23.2593 | 24.0387 | 23.3912 | 0.4798 | 22.2214 | 0.0408 | 713.7674 | 23.3502 |
| 192/2/pinned/packed/1 | 23.0901 | 23.8787 | 23.1534 | 0.3769 | 22.2190 | 0.0344 | 713.7285 | 23.6286 |
| 192/2/pinned/packed/8 | 178.7394 | 180.6156 | 179.4360 | 2.8960 | 177.6260 | 0.1601 | 713.7285 | 179.2467 |
| 192/2/resident/cpu/1 | 2.9846 | 4.0573 | 3.1431 | 0.4048 | 2.0726 | 0.0432 | 983.1524 | 2.9809 |
| 192/2/resident/dense/1 | 2.7362 | 3.6030 | 2.8961 | 0.3479 | 1.8879 | 0.0416 | 983.1877 | 2.6466 |
| 192/2/resident/packed/1 | 2.5134 | 3.8932 | 9.4554 | 37.0706 | 1.8694 | 0.0324 | 983.1772 | 3.7587 |
| 192/2/resident/packed/8 | 16.0373 | 16.7760 | 16.1508 | 0.3015 | 14.8009 | 0.1528 | 983.1772 | 16.1890 |
| 192/4/pinned/cpu/1 | 12.8286 | 13.2877 | 12.9023 | 0.2788 | 10.5727 | 0.0561 | 440.6546 | 12.6803 |
| 192/4/pinned/dense/1 | 13.0254 | 13.6066 | 13.1059 | 0.2592 | 10.9557 | 0.0553 | 440.6673 | 13.2984 |
| 192/4/pinned/packed/1 | 12.9127 | 13.2327 | 12.8790 | 0.3324 | 10.9504 | 0.0403 | 440.6332 | 12.6360 |
| 192/4/pinned/packed/8 | 90.3655 | 91.7977 | 90.8359 | 2.0663 | 87.4693 | 0.1992 | 440.6332 | 90.9002 |
| 192/4/resident/cpu/1 | 2.9688 | 3.9842 | 3.1514 | 0.4245 | 1.0863 | 0.0557 | 535.0444 | 3.5087 |
| 192/4/resident/dense/1 | 2.8105 | 4.4544 | 3.0474 | 0.5409 | 0.9840 | 0.0566 | 535.0878 | 4.2623 |
| 192/4/resident/packed/1 | 2.5527 | 3.9171 | 2.8239 | 0.5738 | 0.9749 | 0.0399 | 535.0617 | 3.4470 |
| 192/4/resident/packed/8 | 10.1875 | 12.6519 | 10.5034 | 0.6960 | 7.5779 | 0.1988 | 535.0617 | 10.3241 |
| 192/8/pinned/cpu/1 | 7.9484 | 8.5559 | 8.0328 | 0.5899 | 5.3141 | 0.0842 | 356.1672 | 7.5440 |
| 192/8/pinned/dense/1 | 7.8973 | 8.5029 | 7.8776 | 0.3443 | 5.2911 | 0.0826 | 356.3124 | 8.2480 |
| 192/8/pinned/packed/1 | 7.5034 | 8.1826 | 7.5170 | 0.3552 | 5.2897 | 0.0527 | 356.1758 | 7.3386 |
| 192/8/pinned/packed/8 | 46.8131 | 48.0803 | 46.9939 | 0.6177 | 41.8272 | 0.2990 | 356.1758 | 47.2763 |
| 192/8/resident/cpu/1 | 3.0378 | 3.6578 | 3.1138 | 0.3465 | 0.5843 | 0.0836 | 271.6484 | 4.1376 |
| 192/8/resident/dense/1 | 3.0876 | 4.1264 | 9.8764 | 36.9918 | 0.5691 | 0.0841 | 271.6823 | 2.7855 |
| 192/8/resident/packed/1 | 2.6585 | 3.1540 | 2.6685 | 0.3069 | 0.5589 | 0.0528 | 271.6677 | 2.6368 |
| 192/8/resident/packed/8 | 8.7347 | 9.5967 | 8.8671 | 0.3819 | 3.9959 | 0.3014 | 271.6677 | 8.6886 |
