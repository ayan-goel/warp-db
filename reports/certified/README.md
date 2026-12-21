# Distributed turnover on 201,326,592 trades

[Hosts and build](manifest.json) · [Inputs and answers](cases.json) · [Samples](samples.jsonl) · [Method](../../docs/decisions/037-multi-block-measurement.md)

Eight equal trade blocks are split evenly across up to 8 distinct Linux hosts in us-west, each with one NVIDIA A10. Pinned runs upload trades on every query. Resident runs scan trades grouped by symbol in GPU memory. Trade seeds range from 42 through 49. Each host checks local portfolios against DuckDB before timing. Every timed top ten matches the combined reference.

The coordinator measures dispatch through CPU ranking, including its own GPU work and private TCP exchange. Initial distribution, connection setup, registration and layout preparation are excluded. The one-host baseline uses whichever local reduction has the lower median for each placement and batch size, staged CPU or dense GPU. Ratios use median times. Throughput is eight full queries divided by median batch seconds.

![Certified query speedups by placement and host count](scaling.png)

## Packed replies

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.7738 | 1.00× | 333.9083 | 24.0 | 1.00× |
| pinned | 2 | 22.6961 | 1.84× | 178.3311 | 44.9 | 1.87× |
| pinned | 4 | 12.7629 | 3.27× | 90.2725 | 88.6 | 3.70× |
| pinned | 8 | 7.3403 | 5.69× | 46.7372 | 171.2 | 7.14× |
| resident | 1 | 3.7015 | 1.00× | 29.4560 | 271.6 | 1.00× |
| resident | 2 | 2.4865 | 1.49× | 15.9282 | 502.3 | 1.85× |
| resident | 4 | 2.6280 | 1.41× | 10.1437 | 788.7 | 2.90× |
| resident | 8 | 2.5820 | 1.43× | 8.9255 | 896.3 | 3.30× |

## Where blocks are combined

Single queries use the same GPU scans. The staged path downloads each block sequentially and sums on the CPU. The GPU path combines local blocks before one download. Both send 64 KiB per peer. Packing halves the payload to 32 KiB.

| Input | Hosts | Staged ms | GPU dense ms | Staged / dense | Packed ms | Dense / packed |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.7738 | 44.6627 | 0.935× | — | — |
| pinned | 2 | 21.7400 | 22.9142 | 0.949× | 22.6961 | 1.010× |
| pinned | 4 | 12.5154 | 12.9047 | 0.970× | 12.7629 | 1.011× |
| pinned | 8 | 7.7700 | 7.7371 | 1.004× | 7.3403 | 1.054× |
| resident | 1 | 4.0387 | 3.7015 | 1.091× | — | — |
| resident | 2 | 2.9009 | 2.6757 | 1.084× | 2.4865 | 1.076× |
| resident | 4 | 3.0812 | 2.8076 | 1.097× | 2.6280 | 1.068× |
| resident | 8 | 3.0618 | 2.9887 | 1.024× | 2.5820 | 1.158× |

## Certified replies

| Input | Hosts | Single ms | Speedup | Batch ms | Queries/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 41.7738 | 1.00× | 333.9083 | 24.0 | 1.00× |
| pinned | 2 | 22.4956 | 1.86× | 178.2246 | 44.9 | 1.87× |
| pinned | 4 | 12.5579 | 3.33× | 89.6773 | 89.2 | 3.72× |
| pinned | 8 | 6.9816 | 5.98× | 44.8612 | 178.3 | 7.44× |
| resident | 1 | 3.7015 | 1.00× | 29.4560 | 271.6 | 1.00× |
| resident | 2 | 2.2593 | 1.64× | 15.7127 | 509.1 | 1.87× |
| resident | 4 | 2.4500 | 1.51× | 9.8645 | 811.0 | 2.99× |
| resident | 8 | 2.3107 | 1.60× | 6.9751 | 1,146.9 | 4.22× |

## Cost of certification

Each peer sends [1,024 candidates and a bound](../../docs/decisions/038-certified-merge.md) on omitted portfolios in an 8,712-byte payload. If the coordinator cannot prove the top ten, the entire request runs again with packed replies inside the same timer. Fallbacks count timed requests per configuration.

| Input | Hosts | Queries per request | Packed ms | Certified ms | Packed / certified | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| pinned | 2 | 1 | 22.6961 | 22.4956 | 1.009× | 0/30 |
| pinned | 2 | 8 | 178.3311 | 178.2246 | 1.001× | 0/30 |
| resident | 2 | 1 | 2.4865 | 2.2593 | 1.101× | 0/30 |
| resident | 2 | 8 | 15.9282 | 15.7127 | 1.014× | 0/30 |
| pinned | 4 | 1 | 12.7629 | 12.5579 | 1.016× | 0/30 |
| pinned | 4 | 8 | 90.2725 | 89.6773 | 1.007× | 0/30 |
| resident | 4 | 1 | 2.6280 | 2.4500 | 1.073× | 0/30 |
| resident | 4 | 8 | 10.1437 | 9.8645 | 1.028× | 0/30 |
| pinned | 8 | 1 | 7.3403 | 6.9816 | 1.051× | 0/30 |
| pinned | 8 | 8 | 46.7372 | 44.8612 | 1.042× | 0/30 |
| resident | 8 | 1 | 2.5820 | 2.3107 | 1.117× | 0/30 |
| resident | 8 | 8 | 8.9255 | 6.9751 | 1.280× | 0/30 |

## All configurations

Keys give trade count in units of 1,048,576, hosts, input, reduction format and queries per request. Five warmups precede 30 interleaved rounds. Times cover the whole request in milliseconds. The p95 is the 29th sorted sample. Rank shows the median slowest local execution time. Merge shows median coordinator CPU selection time. Setup is the maximum local plan preparation time across hosts. First is the first timed request after correctness checks. Plans share allocations.

| Key | Median | p95 | Mean | SD | Rank | Merge | Setup | First |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 192/1/pinned/cpu/1 | 41.7738 | 41.9694 | 41.8014 | 0.0868 | 41.7388 | 0.0261 | 1249.8494 | 41.9213 |
| 192/1/pinned/cpu/8 | 333.9083 | 335.2056 | 333.9175 | 0.4813 | 333.7295 | 0.1616 | 1249.8494 | 333.6048 |
| 192/1/pinned/dense/1 | 44.6627 | 44.7416 | 44.6718 | 0.0789 | 44.6126 | 0.0321 | 1250.0441 | 44.6036 |
| 192/1/pinned/dense/8 | 357.0054 | 357.6044 | 357.2656 | 1.3010 | 356.8497 | 0.1680 | 1250.0441 | 356.8772 |
| 192/1/resident/cpu/1 | 4.0387 | 4.1544 | 4.0507 | 0.0484 | 4.0080 | 0.0263 | 1807.0439 | 4.0322 |
| 192/1/resident/cpu/8 | 31.4833 | 31.8105 | 31.6254 | 0.4667 | 31.3394 | 0.1400 | 1807.0439 | 31.4051 |
| 192/1/resident/dense/1 | 3.7015 | 3.7228 | 3.7054 | 0.0110 | 3.6722 | 0.0246 | 1807.0901 | 3.7023 |
| 192/1/resident/dense/8 | 29.4560 | 29.5017 | 29.4624 | 0.0268 | 29.3129 | 0.1366 | 1807.0901 | 29.4457 |
| 192/2/pinned/cert/1 | 22.4956 | 23.0204 | 22.5773 | 0.2303 | 22.2200 | 0.0396 | 701.2891 | 22.6549 |
| 192/2/pinned/cert/8 | 178.2246 | 179.0054 | 178.2577 | 0.3921 | 177.6879 | 0.1742 | 701.2891 | 178.3396 |
| 192/2/pinned/cpu/1 | 21.7400 | 22.4617 | 21.8435 | 0.2365 | 20.9383 | 0.0404 | 701.2188 | 22.3208 |
| 192/2/pinned/dense/1 | 22.9142 | 23.3876 | 22.9762 | 0.2255 | 22.1813 | 0.0428 | 701.2807 | 23.8616 |
| 192/2/pinned/packed/1 | 22.6961 | 23.0916 | 22.7626 | 0.3778 | 22.1902 | 0.0360 | 701.2538 | 23.5749 |
| 192/2/pinned/packed/8 | 178.3311 | 178.8959 | 178.3283 | 0.2569 | 177.4334 | 0.1603 | 701.2538 | 178.3608 |
| 192/2/resident/cert/1 | 2.2593 | 2.6665 | 2.3075 | 0.1287 | 1.8890 | 0.0372 | 904.6589 | 2.4390 |
| 192/2/resident/cert/8 | 15.7127 | 16.2033 | 15.7739 | 0.2247 | 14.9251 | 0.1676 | 904.6589 | 15.8933 |
| 192/2/resident/cpu/1 | 2.9009 | 3.2309 | 2.9249 | 0.1885 | 2.0671 | 0.0413 | 904.6185 | 2.8725 |
| 192/2/resident/dense/1 | 2.6757 | 3.3381 | 2.7898 | 0.2515 | 1.8737 | 0.0435 | 904.6679 | 2.5621 |
| 192/2/resident/packed/1 | 2.4865 | 2.7401 | 2.4972 | 0.1045 | 1.8660 | 0.0319 | 904.6509 | 2.6392 |
| 192/2/resident/packed/8 | 15.9282 | 16.1549 | 15.9376 | 0.1332 | 14.7863 | 0.1579 | 904.6509 | 15.8924 |
| 192/4/pinned/cert/1 | 12.5579 | 13.0443 | 12.5487 | 0.2599 | 10.9779 | 0.0435 | 425.1482 | 12.5915 |
| 192/4/pinned/cert/8 | 89.6773 | 90.4274 | 89.7415 | 0.3259 | 87.4078 | 0.2076 | 425.1482 | 89.7935 |
| 192/4/pinned/cpu/1 | 12.5154 | 13.3396 | 12.6150 | 0.3388 | 10.5802 | 0.0583 | 425.1540 | 12.7750 |
| 192/4/pinned/dense/1 | 12.9047 | 13.8877 | 13.0213 | 0.3414 | 10.9509 | 0.0588 | 425.1769 | 12.7781 |
| 192/4/pinned/packed/1 | 12.7629 | 12.9703 | 12.7381 | 0.1713 | 10.9423 | 0.0432 | 425.1430 | 12.9497 |
| 192/4/pinned/packed/8 | 90.2725 | 90.7829 | 90.2564 | 0.3030 | 87.2724 | 0.2261 | 425.1430 | 90.4117 |
| 192/4/resident/cert/1 | 2.4500 | 2.9560 | 2.5118 | 0.2848 | 1.0309 | 0.0441 | 438.2152 | 4.1667 |
| 192/4/resident/cert/8 | 9.8645 | 10.3659 | 9.8384 | 0.2692 | 7.7164 | 0.1983 | 438.2152 | 9.7181 |
| 192/4/resident/cpu/1 | 3.0812 | 3.7016 | 3.1182 | 0.3613 | 1.1132 | 0.0600 | 438.2546 | 2.7197 |
| 192/4/resident/dense/1 | 2.8076 | 3.4373 | 2.8289 | 0.2452 | 0.9910 | 0.0580 | 438.2354 | 3.3628 |
| 192/4/resident/packed/1 | 2.6280 | 3.1981 | 2.6906 | 0.2729 | 0.9764 | 0.0486 | 438.2061 | 2.9527 |
| 192/4/resident/packed/8 | 10.1437 | 11.1585 | 10.2915 | 0.3971 | 7.5735 | 0.2195 | 438.2061 | 10.1455 |
| 192/8/pinned/cert/1 | 6.9816 | 7.3135 | 7.0219 | 0.2274 | 5.3275 | 0.0562 | 300.3090 | 6.7417 |
| 192/8/pinned/cert/8 | 44.8612 | 45.1530 | 44.8553 | 0.2108 | 41.9772 | 0.2618 | 300.3090 | 45.1098 |
| 192/8/pinned/cpu/1 | 7.7700 | 8.2705 | 7.8089 | 0.2983 | 5.3213 | 0.0878 | 300.2569 | 7.6871 |
| 192/8/pinned/dense/1 | 7.7371 | 8.2885 | 7.7318 | 0.2764 | 5.2941 | 0.0908 | 300.4402 | 8.5905 |
| 192/8/pinned/packed/1 | 7.3403 | 7.9339 | 7.3585 | 0.2660 | 5.2929 | 0.0593 | 300.2767 | 7.5101 |
| 192/8/pinned/packed/8 | 46.7372 | 47.1053 | 46.7337 | 0.2831 | 41.7830 | 0.3184 | 300.2767 | 47.1665 |
| 192/8/resident/cert/1 | 2.3107 | 2.5394 | 2.2512 | 0.2117 | 0.5961 | 0.0516 | 232.9973 | 3.0874 |
| 192/8/resident/cert/8 | 6.9751 | 7.3190 | 6.9834 | 0.2004 | 4.1197 | 0.2576 | 232.9973 | 7.0658 |
| 192/8/resident/cpu/1 | 3.0618 | 3.4910 | 3.0714 | 0.2401 | 0.6071 | 0.0860 | 232.9618 | 3.2962 |
| 192/8/resident/dense/1 | 2.9887 | 3.7278 | 3.0600 | 0.3300 | 0.5688 | 0.0853 | 232.9953 | 3.1571 |
| 192/8/resident/packed/1 | 2.5820 | 3.2441 | 2.6597 | 0.4092 | 0.5630 | 0.0589 | 232.9890 | 3.6435 |
| 192/8/resident/packed/8 | 8.9255 | 9.6838 | 8.9514 | 0.4312 | 3.9824 | 0.3286 | 232.9890 | 8.9488 |
