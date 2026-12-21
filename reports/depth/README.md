# Distributed throughput by batch size

[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Protocol](../../docs/decisions/040-batch-depth.md)

One host and 8 distinct NVIDIA A10 hosts run identical batches. Each query joins 201,326,592 trades (seeds 50 through 57) against replicated labels and ranks the global portfolios. Pinned input uploads every time. Grouped resident data stays on each GPU. Every answer matches the combined DuckDB reference.

The coordinator sends one request per batch, scans its shard and receives one reply per peer per query. It overlaps private TCP reception and global ranking with local execution. The clock includes all transfers during execution and any full rerun needed to prove the top ten. Data generation, distribution and plan setup are excluded.

![Throughput gains on the same batches across hosts](throughput.png)

The dashed line indicates linear scaling. Each bar compares to the faster one-host plan at the same placement and batch size. Rate is the query count divided by the median time to the last answer. For individual latency see the [single-query comparison](../holdout/README.md).

| Input | Queries | Reply | One host ms | Team ms | Team p95 ms | Queries/s | Gain | Fallbacks |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pinned | 8 | packed | 334.059 | 44.288 | 46.553 | 180.6 | 7.54× | — |
| pinned | 8 | certified | 334.059 | 44.086 | 44.716 | 181.5 | 7.58× | 0/30 |
| pinned | 32 | packed | 1335.658 | 170.935 | 172.186 | 187.2 | 7.81× | — |
| pinned | 32 | certified | 1335.658 | 170.547 | 172.828 | 187.6 | 7.83× | 0/30 |
| resident | 8 | packed | 29.521 | 6.983 | 7.803 | 1,145.7 | 4.23× | — |
| resident | 8 | certified | 29.521 | 6.016 | 6.802 | 1,329.8 | 4.91× | 0/30 |
| resident | 32 | packed | 118.174 | 21.324 | 23.009 | 1,500.6 | 5.54× | — |
| resident | 32 | certified | 118.174 | 18.959 | 20.116 | 1,687.9 | 6.23× | 0/30 |
| resident | 128 | packed | 472.938 | 82.345 | 86.829 | 1,554.4 | 5.74× | — |
| resident | 128 | certified | 472.938 | 69.960 | 70.827 | 1,829.6 | 6.76× | 0/30 |

## All configurations

Key fields identify multiples of 1,048,576 trades, hosts, placement, plan and query count. The one-host controls stage each block through the CPU or combine them on the GPU. Distributed plans use packed replies (stream) or certified replies (stream-cert). Five warmups precede 30 shuffled rounds. Times are milliseconds per batch. The 29th sorted time is p95. Rank is the median of the largest local execution interval in each round. Merge covers the coordinator's CPU selections. These intervals overlap. Setup is the maximum plan preparation time across ranks. First is the first timed request.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned/cpu/32 | 1335.6579 | 1338.3368 | 1336.1043 | 1.6354 | 1335.0576 | 0.5593 | 1252.1511 | 1335.4966 |
| 192/1/pinned/cpu/8 | 334.0593 | 334.4314 | 334.1376 | 0.4280 | 333.8949 | 0.1571 | 1252.1511 | 334.0726 |
| 192/1/pinned/dense/32 | 1432.1859 | 1434.0564 | 1432.3541 | 1.0277 | 1431.5997 | 0.5662 | 1252.4080 | 1433.2067 |
| 192/1/pinned/dense/8 | 358.0519 | 360.4935 | 358.2104 | 0.7069 | 357.8714 | 0.1548 | 1252.4080 | 358.3795 |
| 192/1/resident/cpu/128 | 504.0385 | 504.8496 | 504.0509 | 0.4645 | 501.9067 | 2.0924 | 1916.3676 | 503.7805 |
| 192/1/resident/cpu/32 | 126.0796 | 126.4115 | 126.1031 | 0.2926 | 125.5324 | 0.5253 | 1916.3676 | 126.0236 |
| 192/1/resident/cpu/8 | 31.5989 | 31.8058 | 31.6250 | 0.0996 | 31.4528 | 0.1406 | 1916.3676 | 31.6577 |
| 192/1/resident/dense/128 | 472.9377 | 473.8569 | 473.0027 | 0.3845 | 470.7953 | 2.0918 | 1916.4227 | 472.0252 |
| 192/1/resident/dense/32 | 118.1736 | 118.3757 | 118.1864 | 0.1645 | 117.6418 | 0.5347 | 1916.4227 | 118.0841 |
| 192/1/resident/dense/8 | 29.5208 | 29.5910 | 29.5196 | 0.0540 | 29.3712 | 0.1333 | 1916.4227 | 29.5252 |
| 192/8/pinned/stream-cert/32 | 170.5473 | 172.8279 | 171.1287 | 2.6559 | 167.4413 | 1.5102 | 325.2654 | 170.1256 |
| 192/8/pinned/stream-cert/8 | 44.0860 | 44.7157 | 44.0906 | 0.3956 | 41.9236 | 0.4059 | 325.2654 | 44.5433 |
| 192/8/pinned/stream/32 | 170.9351 | 172.1861 | 171.0365 | 0.5855 | 166.8907 | 1.7930 | 325.2253 | 171.9959 |
| 192/8/pinned/stream/8 | 44.2876 | 46.5530 | 44.5385 | 0.8285 | 41.7887 | 0.4499 | 325.2253 | 44.2515 |
| 192/8/resident/stream-cert/128 | 69.9602 | 70.8267 | 70.0460 | 0.4982 | 67.5475 | 5.7308 | 262.4083 | 70.4875 |
| 192/8/resident/stream-cert/32 | 18.9586 | 20.1157 | 19.1321 | 0.6720 | 16.7229 | 1.4466 | 262.4083 | 18.5196 |
| 192/8/resident/stream-cert/8 | 6.0159 | 6.8016 | 6.0548 | 0.3540 | 4.2046 | 0.3673 | 262.4083 | 5.7249 |
| 192/8/resident/stream/128 | 82.3455 | 86.8289 | 82.2173 | 2.6691 | 68.5226 | 6.1138 | 262.4022 | 84.5327 |
| 192/8/resident/stream/32 | 21.3243 | 23.0089 | 21.3390 | 1.1345 | 15.9473 | 1.4916 | 262.4022 | 21.5620 |
| 192/8/resident/stream/8 | 6.9826 | 7.8026 | 7.0458 | 0.7640 | 4.0100 | 0.3650 | 262.4022 | 7.2494 |
