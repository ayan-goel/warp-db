# E2 · Tile size and worker count

[Raw timings](tiles.jsonl)

Both inputs produce 1,048,576 matches from 65,536 ordered probes. Uniform work spans all probes. Concentrated work falls on the first 1,024. Each configuration reuses the same match ranges for its input and checks all 1,024 portfolios.

CUDA events measure expansion and aggregation in milliseconds, including the persistent cursor reset. Setup, aggregate clearing, and result transfers are outside the interval. Occupancy uses a worker grid sized for the compiled kernel.

After five warmups, each configuration contributes 30 verified measurements. Seed 42 randomizes the order within each round. The median describes typical latency and p95 is the 29th sorted observation.

## 128 threads per block

| Matches per tile | Mode | Grid | Uniform median | Uniform p95 | Concentrated median | Concentrated p95 |
|---:|---|---|---:|---:|---:|---:|
| 256 | tiles | One block per tile | 0.11402 | 0.11587 | 0.078736 | 0.080128 |
| 256 | graph | One block per tile | 0.11336 | 0.11731 | 0.079328 | 0.082688 |
| 256 | grid-stride | One worker | 17.676 | 17.689 | 11.627 | 11.633 |
| 256 | persistent | One worker | 18.77 | 18.776 | 12.704 | 12.712 |
| 256 | grid-stride | Occupancy | 0.11666 | 0.11789 | 0.079872 | 0.081312 |
| 256 | persistent | Occupancy | 0.11902 | 0.12186 | 0.083728 | 0.086016 |
| 1,024 | tiles | One block per tile | 0.10582 | 0.10816 | 0.08192 | 0.083584 |
| 1,024 | graph | One block per tile | 0.10528 | 0.10672 | 0.082464 | 0.08576 |
| 1,024 | grid-stride | One worker | 13.207 | 13.216 | 8.0262 | 8.0302 |
| 1,024 | persistent | One worker | 13.474 | 13.486 | 8.2865 | 8.2921 |
| 1,024 | grid-stride | Occupancy | 0.10685 | 0.11005 | 0.083776 | 0.086016 |
| 1,024 | persistent | Occupancy | 0.10835 | 0.11059 | 0.084608 | 0.086016 |
| 4,096 | tiles | One block per tile | 0.09296 | 0.094464 | 0.077744 | 0.080832 |
| 4,096 | graph | One block per tile | 0.09376 | 0.095776 | 0.077712 | 0.079872 |
| 4,096 | grid-stride | One worker | 12.284 | 12.294 | 7.2724 | 7.2847 |
| 4,096 | persistent | One worker | 12.334 | 12.348 | 7.32 | 7.3391 |
| 4,096 | grid-stride | Occupancy | 0.092288 | 0.09408 | 0.077344 | 0.07888 |
| 4,096 | persistent | Occupancy | 0.094064 | 0.095328 | 0.077952 | 0.080192 |
| 16,384 | tiles | One block per tile | 0.20275 | 0.20413 | 0.12288 | 0.124 |
| 16,384 | graph | One block per tile | 0.20296 | 0.20502 | 0.1233 | 0.12525 |
| 16,384 | grid-stride | One worker | 11.908 | 11.918 | 6.9081 | 6.9132 |
| 16,384 | persistent | One worker | 11.912 | 11.919 | 6.9107 | 6.9161 |
| 16,384 | grid-stride | Occupancy | 0.20304 | 0.20474 | 0.1241 | 0.1249 |
| 16,384 | persistent | Occupancy | 0.23125 | 0.23261 | 0.16179 | 0.16474 |

## 256 threads per block

| Matches per tile | Mode | Grid | Uniform median | Uniform p95 | Concentrated median | Concentrated p95 |
|---:|---|---|---:|---:|---:|---:|
| 256 | tiles | One block per tile | 0.16552 | 0.16595 | 0.094512 | 0.096256 |
| 256 | graph | One block per tile | 0.16512 | 0.1681 | 0.094352 | 0.096448 |
| 256 | grid-stride | One worker | 15.63 | 15.639 | 8.4719 | 8.4786 |
| 256 | persistent | One worker | 16.727 | 16.734 | 9.5368 | 9.5444 |
| 256 | grid-stride | Occupancy | 0.1651 | 0.16621 | 0.09216 | 0.093376 |
| 256 | persistent | Occupancy | 0.17261 | 0.17434 | 0.1028 | 0.10458 |
| 1,024 | tiles | One block per tile | 0.11262 | 0.11469 | 0.076112 | 0.077824 |
| 1,024 | graph | One block per tile | 0.11264 | 0.1144 | 0.07696 | 0.077952 |
| 1,024 | grid-stride | One worker | 9.9838 | 9.9945 | 4.7967 | 4.8006 |
| 1,024 | persistent | One worker | 10.259 | 10.268 | 5.068 | 5.0729 |
| 1,024 | grid-stride | Occupancy | 0.11317 | 0.11587 | 0.079728 | 0.08192 |
| 1,024 | persistent | Occupancy | 0.11672 | 0.11818 | 0.080944 | 0.083296 |
| 4,096 | tiles | One block per tile | 0.10238 | 0.10406 | 0.076528 | 0.080672 |
| 4,096 | graph | One block per tile | 0.10242 | 0.10717 | 0.07712 | 0.081056 |
| 4,096 | grid-stride | One worker | 8.5853 | 8.6 | 4.0215 | 4.053 |
| 4,096 | persistent | One worker | 8.656 | 8.6656 | 4.0887 | 4.106 |
| 4,096 | grid-stride | Occupancy | 0.10181 | 0.10419 | 0.075776 | 0.077824 |
| 4,096 | persistent | Occupancy | 0.10434 | 0.10598 | 0.079344 | 0.080192 |
| 16,384 | tiles | One block per tile | 0.14531 | 0.14576 | 0.081664 | 0.082688 |
| 16,384 | graph | One block per tile | 0.14541 | 0.15216 | 0.081792 | 0.084128 |
| 16,384 | grid-stride | One worker | 8.0774 | 8.0896 | 3.6504 | 3.6541 |
| 16,384 | persistent | One worker | 8.1 | 8.115 | 3.6659 | 3.6693 |
| 16,384 | grid-stride | Occupancy | 0.14541 | 0.14698 | 0.08128 | 0.083072 |
| 16,384 | persistent | Occupancy | 0.15957 | 0.16077 | 0.095376 | 0.096352 |
