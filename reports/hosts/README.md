# Distributed trade queries over private TCP

[Host identities and build](manifest.json) · [Shards, setup and answers](cases.json) · [Raw timings](samples.jsonl) · [Protocol](../../docs/decisions/034-host-transport.md)

4 distinct Linux hosts in us-west, each with one NVIDIA A10. One host runs the complete query on its GPU. With multiple hosts, rank zero dispatches over persistent private IPv6 connections and computes its own shard. Each peer sends all 4,096 portfolios. Rank zero combines complete sums and counts on the CPU before ordering. Every timed answer matches DuckDB.

Pinned queries upload each shard every time. Resident queries use trades grouped by symbol in GPU memory. Each host generates an identical snapshot and verifies its own contiguous trade shard independently. Data generation, initial distribution, connection setup, registration and layout preparation are outside the timer. This measures repeated queries on available shards with replicated labels. It does not measure a cold shuffle.

## Fixed trade counts

A single request includes all network round trips, GPU work and final ranking. For throughput the coordinator asks for eight separate full executions in one request. Each host recomputes its partials eight times. Throughput is eight divided by median batch duration in seconds. Ratios use the corresponding one-host path for the same placement, input and batch size. All distributed rows in this table use packed replies.

| Trades | Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | pinned | 1 | 0.3341 | 1.00× | 2.5123 | 3,184.3 | 1.00× |
| 1,048,576 | pinned | 2 | 1.4107 | 0.24× | 3.0909 | 2,588.2 | 0.81× |
| 1,048,576 | pinned | 4 | 1.5289 | 0.22× | 3.7432 | 2,137.2 | 0.67× |
| 1,048,576 | resident | 1 | 0.0982 | 1.00× | 0.6727 | 11,892.7 | 1.00× |
| 1,048,576 | resident | 2 | 1.3008 | 0.08× | 2.1148 | 3,782.9 | 0.32× |
| 1,048,576 | resident | 4 | 1.4517 | 0.07× | 3.1758 | 2,519.0 | 0.21× |
| 8,388,608 | pinned | 1 | 1.8785 | 1.00× | 14.8676 | 538.1 | 1.00× |
| 8,388,608 | pinned | 2 | 2.2730 | 0.83× | 9.3338 | 857.1 | 1.59× |
| 8,388,608 | pinned | 4 | 1.9624 | 0.96× | 6.9317 | 1,154.1 | 2.14× |
| 8,388,608 | resident | 1 | 0.2313 | 1.00× | 1.7163 | 4,661.3 | 1.00× |
| 8,388,608 | resident | 2 | 1.4274 | 0.16× | 2.6835 | 2,981.2 | 0.64× |
| 8,388,608 | resident | 4 | 1.5868 | 0.15× | 3.5176 | 2,274.3 | 0.49× |
| 25,165,824 | pinned | 1 | 5.4118 | 1.00× | 43.1401 | 185.4 | 1.00× |
| 25,165,824 | pinned | 2 | 4.0481 | 1.34× | 23.2119 | 344.7 | 1.86× |
| 25,165,824 | pinned | 4 | 2.9142 | 1.86× | 13.9101 | 575.1 | 3.10× |
| 25,165,824 | resident | 1 | 0.5197 | 1.00× | 4.0191 | 1,990.5 | 1.00× |
| 25,165,824 | resident | 2 | 1.5813 | 0.33× | 4.0133 | 1,993.4 | 1.00× |
| 25,165,824 | resident | 4 | 1.9081 | 0.27× | 4.0937 | 1,954.2 | 0.98× |

## Weak scaling

Each active machine owns 1,048,576 trades and the full label table. The comparison keeps placement and query shape fixed as the dataset grows.

| Input | Hosts | Single ms | Latency change | Queries/s in batches |
|---|---:|---:|---:|---:|
| pinned | 1 | 0.3341 | +0.0% | 3,184.3 |
| pinned | 2 | 1.5417 | +361.5% | 1,990.1 |
| pinned | 4 | 1.7113 | +412.3% | 1,551.0 |
| resident | 1 | 0.0982 | +0.0% | 11,892.7 |
| resident | 2 | 1.3179 | +1241.5% | 3,531.7 |
| resident | 4 | 1.5008 | +1427.6% | 2,406.4 |

## Reply size

Single-query comparisons differ only in export, exchange and decoding of the same partials. Each peer sends 64 KiB dense or 32 KiB packed plus framing and diagnostics. The packed format checks a 48-bit sum and 16-bit count locally. Both are widened before merging.

| Trades | Input | Hosts | Dense ms | Packed ms | Dense / packed |
|---:|---|---:|---:|---:|---:|
| 1,048,576 | pinned | 2 | 1.6143 | 1.4107 | 1.144× |
| 1,048,576 | resident | 2 | 1.4993 | 1.3008 | 1.153× |
| 1,048,576 | pinned | 4 | 1.8048 | 1.5289 | 1.180× |
| 1,048,576 | resident | 4 | 1.6935 | 1.4517 | 1.167× |
| 2,097,152 | pinned | 2 | 1.7123 | 1.5417 | 1.111× |
| 2,097,152 | resident | 2 | 1.4829 | 1.3179 | 1.125× |
| 25,165,824 | pinned | 2 | 4.3473 | 4.0481 | 1.074× |
| 25,165,824 | resident | 2 | 1.8882 | 1.5813 | 1.194× |
| 25,165,824 | pinned | 4 | 3.1685 | 2.9142 | 1.087× |
| 25,165,824 | resident | 4 | 2.0402 | 1.9081 | 1.069× |
| 4,194,304 | pinned | 4 | 1.9423 | 1.7113 | 1.135× |
| 4,194,304 | resident | 4 | 1.7456 | 1.5008 | 1.163× |
| 8,388,608 | pinned | 2 | 2.5476 | 2.2730 | 1.121× |
| 8,388,608 | resident | 2 | 1.6248 | 1.4274 | 1.138× |
| 8,388,608 | pinned | 4 | 2.2747 | 1.9624 | 1.159× |
| 8,388,608 | resident | 4 | 1.8384 | 1.5868 | 1.159× |

## All configurations

Key fields are multiples of 1,048,576 trades, host count, input placement, reply format and executions per request. Five warmups precede 30 interleaved rounds per size. The p95 is observation 29 in sorted order. Times in milliseconds cover the full batch. Rank is the median slowest local call time summed over the batch. Merge is the final CPU selection. These intervals overlap communication. Setup is the maximum rank plan preparation time, shared between batch sizes. First is the first timed request after local correctness checks.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned/single/1 | 0.3341 | 0.3405 | 0.3319 | 0.0074 | 0.3341 | 0.0000 | 119.9600 | 0.3368 |
| 1/1/pinned/single/8 | 2.5123 | 2.5258 | 2.5099 | 0.0128 | 2.5123 | 0.0000 | 119.9600 | 2.5109 |
| 1/1/resident/single/1 | 0.0982 | 0.1121 | 0.0983 | 0.0082 | 0.0982 | 0.0000 | 12.2125 | 0.0901 |
| 1/1/resident/single/8 | 0.6727 | 0.6888 | 0.6709 | 0.0127 | 0.6727 | 0.0000 | 12.2125 | 0.6535 |
| 1/2/pinned/dense/1 | 1.6143 | 2.0057 | 1.6641 | 0.1900 | 0.1990 | 0.0370 | 156.1567 | 1.8865 |
| 1/2/pinned/packed/1 | 1.4107 | 1.4991 | 1.4175 | 0.0431 | 0.1936 | 0.0308 | 4.5654 | 1.5883 |
| 1/2/pinned/packed/8 | 3.0909 | 3.1956 | 3.0938 | 0.0626 | 1.4124 | 0.1460 | 4.5654 | 3.0434 |
| 1/2/resident/dense/1 | 1.4993 | 1.9318 | 1.5411 | 0.1751 | 0.0694 | 0.0372 | 6.1742 | 2.3881 |
| 1/2/resident/packed/1 | 1.3008 | 1.7779 | 1.3475 | 0.1798 | 0.0652 | 0.0288 | 5.7566 | 1.3991 |
| 1/2/resident/packed/8 | 2.1148 | 2.2798 | 2.1176 | 0.0871 | 0.3917 | 0.1523 | 5.7566 | 2.8296 |
| 1/4/pinned/dense/1 | 1.8048 | 1.8907 | 1.7985 | 0.0617 | 0.1559 | 0.0537 | 165.7609 | 2.0487 |
| 1/4/pinned/packed/1 | 1.5289 | 1.6510 | 1.5395 | 0.0842 | 0.1616 | 0.0353 | 2.9823 | 1.6463 |
| 1/4/pinned/packed/8 | 3.7432 | 3.8793 | 3.7500 | 0.0938 | 0.9810 | 0.1910 | 2.9823 | 3.7301 |
| 1/4/resident/dense/1 | 1.6935 | 1.8724 | 1.7148 | 0.0740 | 0.0890 | 0.0521 | 4.3958 | 1.8910 |
| 1/4/resident/packed/1 | 1.4517 | 2.0672 | 1.5112 | 0.2105 | 0.0649 | 0.0357 | 4.0615 | 1.5451 |
| 1/4/resident/packed/8 | 3.1758 | 3.3468 | 3.1707 | 0.1194 | 0.3247 | 0.1930 | 4.0615 | 3.1707 |
| 2/2/pinned/dense/1 | 1.7123 | 2.1026 | 1.7458 | 0.1167 | 0.3092 | 0.0364 | 8.0032 | 1.6412 |
| 2/2/pinned/packed/1 | 1.5417 | 1.7056 | 1.5386 | 0.0647 | 0.3043 | 0.0285 | 6.9860 | 1.5883 |
| 2/2/pinned/packed/8 | 4.0198 | 4.3967 | 4.1004 | 0.2737 | 2.3232 | 0.1379 | 6.9860 | 4.1206 |
| 2/2/resident/dense/1 | 1.4829 | 1.8476 | 1.5194 | 0.1310 | 0.0842 | 0.0359 | 10.1433 | 3.0766 |
| 2/2/resident/packed/1 | 1.3179 | 1.5867 | 1.3372 | 0.0827 | 0.0834 | 0.0339 | 9.7400 | 1.6860 |
| 2/2/resident/packed/8 | 2.2652 | 2.6284 | 2.3107 | 0.1576 | 0.5485 | 0.1494 | 9.7400 | 2.6164 |
| 24/1/pinned/single/1 | 5.4118 | 5.4444 | 5.4129 | 0.0127 | 5.4118 | 0.0000 | 132.3711 | 5.4156 |
| 24/1/pinned/single/8 | 43.1401 | 43.5149 | 43.2116 | 0.3127 | 43.1401 | 0.0000 | 132.3711 | 43.1774 |
| 24/1/resident/single/1 | 0.5197 | 0.5405 | 0.5188 | 0.0104 | 0.5197 | 0.0000 | 222.7925 | 0.5137 |
| 24/1/resident/single/8 | 4.0191 | 4.0418 | 4.0207 | 0.0264 | 4.0191 | 0.0000 | 222.7925 | 3.9996 |
| 24/2/pinned/dense/1 | 4.3473 | 5.7145 | 4.5791 | 0.5970 | 2.6717 | 0.0382 | 73.9831 | 4.2104 |
| 24/2/pinned/packed/1 | 4.0481 | 4.7228 | 4.1308 | 0.2683 | 2.6660 | 0.0279 | 67.0930 | 4.2835 |
| 24/2/pinned/packed/8 | 23.2119 | 23.6916 | 23.3172 | 0.2919 | 21.1744 | 0.1470 | 67.0930 | 23.1735 |
| 24/2/resident/dense/1 | 1.8882 | 2.5108 | 1.9681 | 0.2989 | 0.2937 | 0.0376 | 118.0484 | 2.8109 |
| 24/2/resident/packed/1 | 1.5813 | 2.1269 | 1.7011 | 0.2374 | 0.2926 | 0.0303 | 128.5075 | 2.0054 |
| 24/2/resident/packed/8 | 4.0133 | 4.5032 | 4.0811 | 0.2035 | 2.2102 | 0.1374 | 128.5075 | 4.0843 |
| 24/4/pinned/dense/1 | 3.1685 | 3.7965 | 3.2790 | 0.2672 | 1.4065 | 0.0530 | 44.5160 | 3.2362 |
| 24/4/pinned/packed/1 | 2.9142 | 3.4134 | 3.0047 | 0.2543 | 1.4134 | 0.0345 | 37.1421 | 2.7537 |
| 24/4/pinned/packed/8 | 13.9101 | 14.4512 | 14.0056 | 0.2637 | 10.9046 | 0.1816 | 37.1421 | 13.9596 |
| 24/4/resident/dense/1 | 2.0402 | 2.7311 | 2.1222 | 0.3374 | 0.2146 | 0.0497 | 60.4100 | 2.5908 |
| 24/4/resident/packed/1 | 1.9081 | 2.3910 | 1.9108 | 0.3082 | 0.2076 | 0.0348 | 60.9372 | 2.0806 |
| 24/4/resident/packed/8 | 4.0937 | 4.5306 | 4.1750 | 0.1760 | 1.3187 | 0.1807 | 60.9372 | 4.1073 |
| 4/4/pinned/dense/1 | 1.9423 | 2.4237 | 1.9861 | 0.1528 | 0.3162 | 0.0485 | 7.9864 | 2.6528 |
| 4/4/pinned/packed/1 | 1.7113 | 2.6714 | 1.7874 | 0.2743 | 0.3334 | 0.0365 | 7.2196 | 2.0940 |
| 4/4/pinned/packed/8 | 5.1579 | 5.6810 | 5.2386 | 0.4060 | 2.3236 | 0.1878 | 7.2196 | 5.3768 |
| 4/4/resident/dense/1 | 1.7456 | 2.2099 | 1.8172 | 0.2001 | 0.1069 | 0.0495 | 11.2290 | 2.5183 |
| 4/4/resident/packed/1 | 1.5008 | 2.2520 | 1.5937 | 0.2425 | 0.1081 | 0.0337 | 10.5277 | 1.7702 |
| 4/4/resident/packed/8 | 3.3245 | 3.7174 | 3.3652 | 0.1866 | 0.5908 | 0.1883 | 10.5277 | 3.4443 |
| 8/1/pinned/single/1 | 1.8785 | 1.8986 | 1.8777 | 0.0092 | 1.8785 | 0.0000 | 45.4330 | 1.8843 |
| 8/1/pinned/single/8 | 14.8676 | 14.9348 | 14.8745 | 0.0270 | 14.8676 | 0.0000 | 45.4330 | 14.8671 |
| 8/1/resident/single/1 | 0.2313 | 0.2407 | 0.2299 | 0.0072 | 0.2313 | 0.0000 | 73.5909 | 0.2189 |
| 8/1/resident/single/8 | 1.7163 | 1.7466 | 1.7167 | 0.0207 | 1.7163 | 0.0000 | 73.5909 | 1.7103 |
| 8/2/pinned/dense/1 | 2.5476 | 3.0477 | 2.5933 | 0.2210 | 0.9523 | 0.0435 | 27.0434 | 2.7480 |
| 8/2/pinned/packed/1 | 2.2730 | 2.8234 | 2.3222 | 0.2091 | 0.9475 | 0.0313 | 25.4258 | 2.5495 |
| 8/2/pinned/packed/8 | 9.3338 | 9.7746 | 9.3682 | 0.2041 | 7.4698 | 0.1543 | 25.4258 | 9.6106 |
| 8/2/resident/dense/1 | 1.6248 | 2.2787 | 1.7429 | 0.2895 | 0.1369 | 0.0422 | 40.5770 | 2.6723 |
| 8/2/resident/packed/1 | 1.4274 | 1.9635 | 1.4988 | 0.2296 | 0.1380 | 0.0292 | 39.6980 | 1.4447 |
| 8/2/resident/packed/8 | 2.6835 | 3.1536 | 2.7427 | 0.1781 | 0.9808 | 0.1534 | 39.6980 | 2.8368 |
| 8/4/pinned/dense/1 | 2.2747 | 2.7916 | 2.3450 | 0.2177 | 0.5534 | 0.0558 | 13.7133 | 2.3929 |
| 8/4/pinned/packed/1 | 1.9624 | 2.6176 | 2.1029 | 0.2671 | 0.5502 | 0.0359 | 12.7817 | 1.9208 |
| 8/4/pinned/packed/8 | 6.9317 | 7.6415 | 7.0498 | 0.2654 | 4.0715 | 0.2049 | 12.7817 | 7.4045 |
| 8/4/resident/dense/1 | 1.8384 | 2.7130 | 2.0019 | 0.3505 | 0.1356 | 0.0527 | 19.9008 | 2.1852 |
| 8/4/resident/packed/1 | 1.5868 | 2.1323 | 1.6843 | 0.2777 | 0.1339 | 0.0392 | 18.5900 | 1.8882 |
| 8/4/resident/packed/8 | 3.5176 | 4.1593 | 3.6382 | 0.2616 | 0.7236 | 0.2023 | 18.5900 | 3.6877 |
