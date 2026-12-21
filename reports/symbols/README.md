# Single-host scaling with NCCL

[Hardware](manifest.json) · [Inputs, setup and rank diagnostics](teams.json) · [Raw timings](team.jsonl) · [Method](../../docs/decisions/024-device-reduction.md)

![Scaling relative to one GPU](scaling.png)

![Latency by label placement](placement.png)

One worker with 8 NVIDIA H100 80GB HBM3 GPUs and CUDA Graph replay, using the same prefix of devices at each size. All times are milliseconds. Symbol plans split trades and all 262,144 labels by symbol. The controls split trades by row and replicate all labels. The tape targets 50% selectivity and samples 80% of trades from the hottest 1% of symbols. Only rank zero orders portfolios after the 4,096 sums and counts are reduced. Every timed result matches DuckDB. All slots are checked outside timing. The chart uses [symbol partitioning](../../docs/decisions/030-symbol-shards.md). All symbol plans use replay. Direct comparisons use replicated labels.

## Strong and weak scaling

Strong speedup divides the one-GPU median by the median at the stated device count. Weak scaling keeps 1,048,576 trades per device on average. The host clock includes dispatch, pinned uploads where applicable, GPU work, reduction and returning the final ten rows. Resident queries skip input transfers. Setup includes host partitioning, creating the snapshot and any initial communicator construction. It is excluded from timed calls. Grouped is an alternative resident plan with trades laid out by symbol. Both resident plans evaluate every trade and label on every call.

| Placement | GPUs | 1M ms | Speedup | Efficiency | 8M ms | Speedup | Efficiency | Weak ms | Weak change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pinned | 1 | 0.1794 | 1.000× | 100.0% | 0.9257 | 1.000× | 100.0% | 0.1794 | +0.0% |
| pinned | 2 | 0.1861 | 0.964× | 48.2% | 0.8718 | 1.062× | 53.1% | 0.2826 | +57.5% |
| pinned | 4 | 0.1516 | 1.183× | 29.6% | 0.5390 | 1.718× | 42.9% | 0.3179 | +77.2% |
| pinned | 8 | 0.1689 | 1.062× | 13.3% | 0.3937 | 2.351× | 29.4% | 0.3937 | +119.5% |
| resident | 1 | 0.0830 | 1.000× | 100.0% | 0.3520 | 1.000× | 100.0% | 0.0830 | +0.0% |
| resident | 2 | 0.0715 | 1.161× | 58.0% | 0.2113 | 1.666× | 83.3% | 0.0969 | +16.7% |
| resident | 4 | 0.0691 | 1.201× | 30.0% | 0.1396 | 2.522× | 63.0% | 0.1030 | +24.1% |
| resident | 8 | 0.1038 | 0.800× | 10.0% | 0.1140 | 3.089× | 38.6% | 0.1140 | +37.2% |
| grouped | 1 | 0.0578 | 1.000× | 100.0% | 0.0848 | 1.000× | 100.0% | 0.0578 | +0.0% |
| grouped | 2 | 0.0624 | 0.925× | 46.3% | 0.0795 | 1.067× | 53.3% | 0.0691 | +19.7% |
| grouped | 4 | 0.0692 | 0.834× | 20.9% | 0.0772 | 1.099× | 27.5% | 0.0708 | +22.5% |
| grouped | 8 | 0.1046 | 0.552× | 6.9% | 0.1051 | 0.807× | 10.1% | 0.1051 | +82.0% |
| symbol-pinned | 1 | 0.1771 | 1.000× | 100.0% | 0.9239 | 1.000× | 100.0% | 0.1771 | +0.0% |
| symbol-pinned | 2 | 0.1780 | 0.995× | 49.8% | 0.8512 | 1.085× | 54.3% | 0.2749 | +55.2% |
| symbol-pinned | 4 | 0.1620 | 1.094× | 27.3% | 0.5601 | 1.650× | 41.2% | 0.3361 | +89.7% |
| symbol-pinned | 8 | 0.1579 | 1.122× | 14.0% | 0.4236 | 2.181× | 27.3% | 0.4236 | +139.2% |
| symbol-resident | 1 | 0.0824 | 1.000× | 100.0% | 0.3545 | 1.000× | 100.0% | 0.0824 | +0.0% |
| symbol-resident | 2 | 0.0876 | 0.941× | 47.0% | 0.3021 | 1.173× | 58.7% | 0.1186 | +44.0% |
| symbol-resident | 4 | 0.0936 | 0.880× | 22.0% | 0.3202 | 1.107× | 27.7% | 0.1888 | +129.3% |
| symbol-resident | 8 | 0.1068 | 0.771× | 9.6% | 0.2314 | 1.532× | 19.2% | 0.2314 | +180.9% |
| symbol-grouped | 1 | 0.0580 | 1.000× | 100.0% | 0.0857 | 1.000× | 100.0% | 0.0580 | +0.0% |
| symbol-grouped | 2 | 0.0620 | 0.935× | 46.7% | 0.0719 | 1.192× | 59.6% | 0.0620 | +6.9% |
| symbol-grouped | 4 | 0.0696 | 0.833× | 20.8% | 0.0693 | 1.236× | 30.9% | 0.0700 | +20.7% |
| symbol-grouped | 8 | 0.1048 | 0.553× | 6.9% | 0.1041 | 0.824× | 10.3% | 0.1041 | +79.6% |

## Rank submission

Compare local launches with CUDA Graph replay using the same snapshot, buffers and communicator. Setup is shared. Only local work is captured. Both paths perform the same NCCL reduction and rank the combined totals on GPU zero. The scaling table above always uses replay.

| Key | Direct ms | Replay ms | Direct / replay |
|---|---:|---:|---:|
| 1/1/pinned | 0.1967 | 0.1794 | 1.097× |
| 1/1/resident | 0.0892 | 0.0830 | 1.074× |
| 1/1/grouped | 0.0641 | 0.0578 | 1.110× |
| 1/2/pinned | 0.2050 | 0.1861 | 1.101× |
| 1/2/resident | 0.0816 | 0.0715 | 1.140× |
| 1/2/grouped | 0.0779 | 0.0624 | 1.248× |
| 1/4/pinned | 0.1910 | 0.1516 | 1.260× |
| 1/4/resident | 0.0921 | 0.0691 | 1.333× |
| 1/4/grouped | 0.1025 | 0.0692 | 1.480× |
| 1/8/pinned | 0.2531 | 0.1689 | 1.498× |
| 1/8/resident | 0.1507 | 0.1038 | 1.451× |
| 1/8/grouped | 0.1695 | 0.1046 | 1.620× |
| 2/2/pinned | 0.3037 | 0.2826 | 1.075× |
| 2/2/resident | 0.1061 | 0.0969 | 1.095× |
| 2/2/grouped | 0.0776 | 0.0691 | 1.123× |
| 4/4/pinned | 0.3810 | 0.3179 | 1.199× |
| 4/4/resident | 0.1250 | 0.1030 | 1.213× |
| 4/4/grouped | 0.1003 | 0.0708 | 1.417× |
| 8/1/pinned | 1.0343 | 0.9257 | 1.117× |
| 8/1/resident | 0.3572 | 0.3520 | 1.015× |
| 8/1/grouped | 0.0881 | 0.0848 | 1.039× |
| 8/2/pinned | 0.9150 | 0.8718 | 1.050× |
| 8/2/resident | 0.2209 | 0.2113 | 1.045× |
| 8/2/grouped | 0.0937 | 0.0795 | 1.179× |
| 8/4/pinned | 0.6487 | 0.5390 | 1.204× |
| 8/4/resident | 0.1598 | 0.1396 | 1.145× |
| 8/4/grouped | 0.1095 | 0.0772 | 1.419× |
| 8/8/pinned | 0.5467 | 0.3937 | 1.389× |
| 8/8/resident | 0.1587 | 0.1140 | 1.393× |
| 8/8/grouped | 0.1690 | 0.1051 | 1.608× |

## Prior coordinator on the same allocation

The [pinned](pinned.jsonl) and [resident](resident.jsonl) process controls ran first in a separate process on the same worker. These changes include layout, local scheduling, reduction and ranking. The ratios do not isolate NCCL. All rows use 1,048,576 trades.

| Placement | GPUs | Process pipes ms | Device path ms | Speedup |
|---|---:|---:|---:|---:|
| pinned | 1 | 1.2783 | 0.1794 | 7.13× |
| pinned | 2 | 1.3813 | 0.1861 | 7.42× |
| resident | 1 | 0.7892 | 0.0830 | 9.50× |
| resident | 2 | 0.8582 | 0.0715 | 12.00× |

## Per-configuration statistics

Keys are multiples of 1,048,576 trades, GPU count and placement. Each configuration has a first call, five warmups and 30 interleaved observations. The p95 is the 29th ordered sample. Slowest is the median over five separate event measurements of the maximum rank time before reduction. These measurements do not establish inter-host scaling.

| Key | Median | p95 | Mean | SD | Slowest | First | Setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/1/pinned | 0.1794 | 0.1838 | 0.1776 | 0.0046 | 0.1446 | 0.1764 | 482.3087 |
| 1/1/direct-pinned | 0.1967 | 0.2014 | 0.1971 | 0.0029 | 0.1632 | 0.2079 | 482.3087 |
| 1/1/resident | 0.0830 | 0.0851 | 0.0849 | 0.0106 | 0.0533 | 0.0910 | 15.2384 |
| 1/1/direct-resident | 0.0892 | 0.0906 | 0.0886 | 0.0014 | 0.0544 | 0.0932 | 15.2384 |
| 1/1/grouped | 0.0578 | 0.0603 | 0.0579 | 0.0015 | 0.0207 | 0.0650 | 32.8667 |
| 1/1/direct-grouped | 0.0641 | 0.0695 | 0.0633 | 0.0036 | 0.0244 | 0.0616 | 32.8667 |
| 1/1/symbol-pinned | 0.1771 | 0.1789 | 0.1761 | 0.0065 | 0.1440 | 0.1820 | 9.9206 |
| 1/1/symbol-resident | 0.0824 | 0.0841 | 0.0827 | 0.0012 | 0.0521 | 0.0902 | 8.6081 |
| 1/1/symbol-grouped | 0.0580 | 0.0594 | 0.0582 | 0.0008 | 0.0218 | 0.0606 | 36.9621 |
| 1/2/pinned | 0.1861 | 0.1921 | 0.1855 | 0.0046 | 0.1297 | 0.1905 | 1165.3092 |
| 1/2/direct-pinned | 0.2050 | 0.2088 | 0.2039 | 0.0040 | 0.1329 | 69.9102 | 1165.3092 |
| 1/2/resident | 0.0715 | 0.0788 | 0.0731 | 0.0033 | 0.0319 | 0.0835 | 15.1538 |
| 1/2/direct-resident | 0.0816 | 0.0871 | 0.0823 | 0.0035 | 0.0339 | 0.0923 | 15.1538 |
| 1/2/grouped | 0.0624 | 0.0675 | 0.0630 | 0.0025 | 0.0184 | 0.0763 | 45.7121 |
| 1/2/direct-grouped | 0.0779 | 0.0834 | 0.0780 | 0.0029 | 0.0212 | 0.0776 | 45.7121 |
| 1/2/symbol-pinned | 0.1780 | 0.1870 | 0.1809 | 0.0107 | 0.1193 | 0.1941 | 79.0736 |
| 1/2/symbol-resident | 0.0876 | 0.0899 | 0.0871 | 0.0017 | 0.0416 | 0.0928 | 38.3280 |
| 1/2/symbol-grouped | 0.0620 | 0.0659 | 0.0621 | 0.0018 | 0.0160 | 0.0755 | 66.1524 |
| 1/4/pinned | 0.1516 | 0.1593 | 0.1522 | 0.0026 | 0.0852 | 0.1765 | 1060.2566 |
| 1/4/direct-pinned | 0.1910 | 0.1984 | 0.1920 | 0.0041 | 0.0871 | 0.2303 | 1060.2566 |
| 1/4/resident | 0.0691 | 0.0715 | 0.0689 | 0.0021 | 0.0207 | 0.0863 | 21.6621 |
| 1/4/direct-resident | 0.0921 | 0.0969 | 0.0924 | 0.0035 | 0.0232 | 0.1165 | 21.6621 |
| 1/4/grouped | 0.0692 | 0.0727 | 0.0691 | 0.0022 | 0.0174 | 0.0891 | 51.4645 |
| 1/4/direct-grouped | 0.1025 | 0.1080 | 0.1026 | 0.0033 | 0.0198 | 0.1169 | 51.4645 |
| 1/4/symbol-pinned | 0.1620 | 0.1710 | 0.1635 | 0.0043 | 0.0852 | 0.1889 | 42.1380 |
| 1/4/symbol-resident | 0.0936 | 0.0960 | 0.0920 | 0.0033 | 0.0437 | 0.1096 | 41.1908 |
| 1/4/symbol-grouped | 0.0696 | 0.0750 | 0.0701 | 0.0019 | 0.0140 | 0.1147 | 48.7891 |
| 1/8/pinned | 0.1689 | 0.1759 | 0.1686 | 0.0050 | 0.0617 | 0.2150 | 2637.4350 |
| 1/8/direct-pinned | 0.2531 | 0.2667 | 0.2534 | 0.0082 | 0.0700 | 0.3009 | 2637.4350 |
| 1/8/resident | 0.1038 | 0.1149 | 0.1045 | 0.0072 | 0.0152 | 0.1411 | 45.0279 |
| 1/8/direct-resident | 0.1507 | 0.1560 | 0.1506 | 0.0041 | 0.0196 | 0.1893 | 45.0279 |
| 1/8/grouped | 0.1046 | 0.1118 | 0.1038 | 0.0043 | 0.0146 | 0.1480 | 57.4181 |
| 1/8/direct-grouped | 0.1695 | 0.1772 | 0.1700 | 0.0044 | 0.0187 | 2656.2226 | 57.4181 |
| 1/8/symbol-pinned | 0.1579 | 0.1729 | 0.1610 | 0.0111 | 0.0512 | 0.2251 | 52.8511 |
| 1/8/symbol-resident | 0.1068 | 0.1142 | 0.1066 | 0.0046 | 0.0285 | 0.1527 | 38.8457 |
| 1/8/symbol-grouped | 0.1048 | 0.1095 | 0.1038 | 0.0040 | 0.0128 | 0.1536 | 55.7847 |
| 2/2/pinned | 0.2826 | 0.2896 | 0.2835 | 0.0037 | 0.2242 | 0.2874 | 43.0205 |
| 2/2/direct-pinned | 0.3037 | 0.3098 | 0.3033 | 0.0044 | 0.2228 | 0.3149 | 43.0205 |
| 2/2/resident | 0.0969 | 0.1003 | 0.0970 | 0.0014 | 0.0533 | 0.1064 | 30.7023 |
| 2/2/direct-resident | 0.1061 | 0.1081 | 0.1063 | 0.0014 | 0.0548 | 0.1123 | 30.7023 |
| 2/2/grouped | 0.0691 | 0.0711 | 0.0671 | 0.0042 | 0.0219 | 0.0788 | 89.0146 |
| 2/2/direct-grouped | 0.0776 | 0.0830 | 0.0784 | 0.0025 | 0.0244 | 0.0911 | 89.0146 |
| 2/2/symbol-pinned | 0.2749 | 0.2814 | 0.2755 | 0.0021 | 0.2099 | 0.3106 | 58.1719 |
| 2/2/symbol-resident | 0.1186 | 0.1218 | 0.1171 | 0.0033 | 0.0734 | 0.1307 | 62.8728 |
| 2/2/symbol-grouped | 0.0620 | 0.0637 | 0.0619 | 0.0011 | 0.0172 | 0.0763 | 112.2684 |
| 4/4/pinned | 0.3179 | 0.3246 | 0.3184 | 0.0041 | 0.2222 | 0.3893 | 72.8614 |
| 4/4/direct-pinned | 0.3810 | 0.3909 | 0.3820 | 0.0041 | 0.2243 | 0.3962 | 72.8614 |
| 4/4/resident | 0.1030 | 0.1054 | 0.1027 | 0.0023 | 0.0526 | 0.1278 | 61.4018 |
| 4/4/direct-resident | 0.1250 | 0.1317 | 0.1264 | 0.0086 | 0.0545 | 0.1333 | 61.4018 |
| 4/4/grouped | 0.0708 | 0.0770 | 0.0714 | 0.0031 | 0.0214 | 0.1023 | 163.9215 |
| 4/4/direct-grouped | 0.1003 | 0.1068 | 0.1009 | 0.0035 | 0.0246 | 0.1152 | 163.9215 |
| 4/4/symbol-pinned | 0.3361 | 0.3454 | 0.3360 | 0.0047 | 0.2224 | 0.3708 | 132.0853 |
| 4/4/symbol-resident | 0.1888 | 0.1955 | 0.1909 | 0.0034 | 0.1423 | 0.2142 | 133.0057 |
| 4/4/symbol-grouped | 0.0700 | 0.0757 | 0.0703 | 0.0019 | 0.0165 | 0.0998 | 216.5575 |
| 8/1/pinned | 0.9257 | 0.9331 | 0.9263 | 0.0034 | 0.8955 | 0.9363 | 168.3005 |
| 8/1/direct-pinned | 1.0343 | 1.0437 | 1.0351 | 0.0043 | 0.9984 | 1.0388 | 168.3005 |
| 8/1/resident | 0.3520 | 0.3566 | 0.3526 | 0.0026 | 0.3215 | 0.3604 | 151.8740 |
| 8/1/direct-resident | 0.3572 | 0.3603 | 0.3563 | 0.0033 | 0.3224 | 0.3566 | 151.8740 |
| 8/1/grouped | 0.0848 | 0.0868 | 0.0850 | 0.0013 | 0.0520 | 0.2408 | 361.3983 |
| 8/1/direct-grouped | 0.0881 | 0.0924 | 0.0874 | 0.0030 | 0.0542 | 0.0919 | 361.3983 |
| 8/1/symbol-pinned | 0.9239 | 0.9325 | 0.9251 | 0.0036 | 0.8916 | 0.9535 | 137.8412 |
| 8/1/symbol-resident | 0.3545 | 0.3563 | 0.3531 | 0.0033 | 0.3214 | 0.3615 | 134.2351 |
| 8/1/symbol-grouped | 0.0857 | 0.0872 | 0.0855 | 0.0017 | 0.0517 | 0.0946 | 336.9104 |
| 8/2/pinned | 0.8718 | 0.8834 | 0.8713 | 0.0086 | 0.7600 | 0.8871 | 148.0929 |
| 8/2/direct-pinned | 0.9150 | 0.9485 | 0.9167 | 0.0164 | 0.7588 | 0.9676 | 148.0929 |
| 8/2/resident | 0.2113 | 0.2134 | 0.2115 | 0.0020 | 0.1682 | 0.2241 | 138.5684 |
| 8/2/direct-resident | 0.2209 | 0.2244 | 0.2213 | 0.0019 | 0.1712 | 0.2545 | 138.5684 |
| 8/2/grouped | 0.0795 | 0.0806 | 0.0796 | 0.0011 | 0.0314 | 0.0948 | 360.0549 |
| 8/2/direct-grouped | 0.0937 | 0.0966 | 0.0923 | 0.0038 | 0.0348 | 0.0989 | 360.0549 |
| 8/2/symbol-pinned | 0.8512 | 0.8611 | 0.8523 | 0.0046 | 0.7531 | 0.8606 | 227.8432 |
| 8/2/symbol-resident | 0.3021 | 0.3050 | 0.3012 | 0.0028 | 0.2554 | 0.3199 | 212.2811 |
| 8/2/symbol-grouped | 0.0719 | 0.0796 | 0.0726 | 0.0025 | 0.0250 | 0.0859 | 425.8470 |
| 8/4/pinned | 0.5390 | 0.5450 | 0.5378 | 0.0051 | 0.4016 | 128.0208 | 122.5442 |
| 8/4/direct-pinned | 0.6487 | 0.6621 | 0.6495 | 0.0074 | 0.4109 | 0.6508 | 122.5442 |
| 8/4/resident | 0.1396 | 0.1455 | 0.1409 | 0.0036 | 0.0914 | 0.1579 | 104.8548 |
| 8/4/direct-resident | 0.1598 | 0.1657 | 0.1606 | 0.0032 | 0.0934 | 0.1738 | 104.8548 |
| 8/4/grouped | 0.0772 | 0.0809 | 0.0769 | 0.0028 | 0.0240 | 0.0995 | 293.4212 |
| 8/4/direct-grouped | 0.1095 | 0.1147 | 0.1088 | 0.0038 | 0.0277 | 0.1310 | 293.4212 |
| 8/4/symbol-pinned | 0.5601 | 0.5660 | 0.5598 | 0.0043 | 0.4150 | 0.6161 | 249.9371 |
| 8/4/symbol-resident | 0.3202 | 0.3221 | 0.3199 | 0.0019 | 0.2730 | 0.3294 | 235.3308 |
| 8/4/symbol-grouped | 0.0693 | 0.0751 | 0.0700 | 0.0022 | 0.0178 | 0.1030 | 418.3149 |
| 8/8/pinned | 0.3937 | 0.3990 | 0.3932 | 0.0045 | 0.2284 | 0.4645 | 171.3967 |
| 8/8/direct-pinned | 0.5467 | 0.5541 | 0.5461 | 0.0054 | 0.2391 | 0.6070 | 171.3967 |
| 8/8/resident | 0.1140 | 0.1174 | 0.1135 | 0.0027 | 0.0536 | 0.1546 | 111.0092 |
| 8/8/direct-resident | 0.1587 | 0.1645 | 0.1582 | 0.0041 | 0.0558 | 0.1683 | 111.0092 |
| 8/8/grouped | 0.1051 | 0.1143 | 0.1059 | 0.0098 | 0.0219 | 0.1873 | 300.8041 |
| 8/8/direct-grouped | 0.1690 | 0.1775 | 0.1680 | 0.0055 | 0.0259 | 0.1961 | 300.8041 |
| 8/8/symbol-pinned | 0.4236 | 0.4382 | 0.4258 | 0.0073 | 0.2438 | 0.5107 | 277.2883 |
| 8/8/symbol-resident | 0.2314 | 0.2342 | 0.2313 | 0.0026 | 0.1686 | 0.2663 | 268.2723 |
| 8/8/symbol-grouped | 0.1041 | 0.1090 | 0.1034 | 0.0040 | 0.0158 | 0.1494 | 428.5099 |
