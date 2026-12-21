# Repeated queries on a fixed snapshot

[Hardware](manifest.json) · [Inputs and answers](cases.json) · [Raw samples](engines.jsonl) · [Protocol](../../docs/decisions/018-prepared.md)

All values are milliseconds. Each invocation recomputes its result. The baseline allocates resources and uploads host columns each time. The pinned plan reuses a stream and scratch space but uploads its full page-locked snapshot on every call. The resident plan keeps input columns on the GPU. Both return host results. Setup is measured once after common host registration and excluded from the query medians.

## WarpDB latency by input location

| Workload | Baseline | Pinned | Pinned speedup | Resident | Pinned setup | Resident setup |
|---|---:|---:|---:|---:|---:|---:|
| Trade tape | 10.3747 | 4.9206 | 2.11× | 0.5246 | 22.317 | 24.662 |
| Selective tape | 8.5807 | 4.5205 | 1.90× | 0.3136 | 12.665 | 6.383 |
| Hot tape | 10.2796 | 5.5339 | 1.86× | 0.6268 | 44.812 | 7.491 |
| Q6-derived · 1× | 4.9852 | 2.8378 | 1.76× | 0.1439 | 19.195 | 4.177 |
| Q6-derived · 4× | 15.1449 | 11.0775 | 1.37× | 0.3079 | 29.191 | 11.793 |
| Q3-derived · 1× | 6.2576 | 3.6802 | 1.70× | 0.6403 | 16.044 | 5.148 |
| Q3-derived · 4× | 19.6808 | 14.5835 | 1.35× | 2.2734 | 73.715 | 21.623 |

## Engine comparison

![Pinned host query medians](comparison.svg)

One T4 and four CPU cores on Modal. DuckDB uses four threads. WarpDB uses compiled queries, DuckDB uses prepared SQL and cuDF uses dataframe expressions. Tape rows use symbol preaggregation for WarpDB and the lower observed median across both plans for each competitor. The last two columns have GPU input already loaded. Compare them separately from the first three columns. No general SQL or official TPC-H performance claim applies.

| Workload | Pinned WarpDB | DuckDB | cuDF host | Resident WarpDB | Resident cuDF |
|---|---:|---:|---:|---:|---:|
| Trade tape | 4.9206 | 21.7871 | 108.1859 | 0.5246 | 68.9058 |
| Selective tape | 4.5205 | 13.1945 | 32.8940 | 0.3136 | 14.6109 |
| Hot tape | 5.5339 | 13.8565 | 67.1179 | 0.6268 | 31.1448 |
| Q6-derived · 1× | 2.8378 | 3.2440 | 20.1102 | 0.1439 | 8.7273 |
| Q6-derived · 4× | 11.0775 | 6.8675 | 52.0324 | 0.3079 | 11.0436 |
| Q3-derived · 1× | 3.6802 | 11.5984 | 85.8076 | 0.6403 | 19.9088 |
| Q3-derived · 4× | 14.5835 | 21.5136 | 166.8061 | 2.2734 | 31.3123 |

## Per-plan statistics

The first call for each plan shares process state. Five warmups precede 30 measured rounds shuffled with seed 42. Every result must equal the original DuckDB query. The median limits the influence of outliers. The p95 is observation 29 in sorted order. SD is the sample standard deviation. Unmarked trade plans aggregate by symbol. Rows marked join use the original join first.

| Input | Plan | Median | p95 | Mean | SD | First |
|---|---|---:|---:|---:|---:|---:|
| Trade tape | WarpDB | 10.3747 | 43.9831 | 18.5556 | 16.0211 | 27.3414 |
| Trade tape | DuckDB | 21.7871 | 25.4500 | 22.3300 | 2.4095 | 21.0186 |
| Trade tape | cuDF | 108.1859 | 260.3455 | 120.1569 | 81.0063 | 381.6071 |
| Trade tape | cuDF resident | 104.7890 | 284.1964 | 103.0754 | 73.7961 | 27.4113 |
| Trade tape | WarpDB join | 19.9589 | 66.0404 | 26.5934 | 15.0005 | 32.5487 |
| Trade tape | DuckDB join | 76.8402 | 91.3489 | 76.9509 | 8.1211 | 80.3099 |
| Trade tape | cuDF join | 108.6212 | 323.3471 | 131.4296 | 96.0952 | 72.3896 |
| Trade tape | cuDF resident join | 68.9058 | 230.3922 | 93.5920 | 69.7393 | 28.8061 |
| Trade tape | WarpDB pinned | 4.9206 | 9.9668 | 5.6624 | 1.6574 | 4.8266 |
| Trade tape | WarpDB resident | 0.5246 | 0.6658 | 0.5525 | 0.1476 | 3.7743 |
| Selective tape | WarpDB | 8.5807 | 29.4013 | 11.6326 | 7.4312 | 6.1008 |
| Selective tape | DuckDB | 13.4912 | 16.7890 | 13.4728 | 1.4409 | 13.5629 |
| Selective tape | cuDF | 56.5515 | 168.2900 | 71.5951 | 49.0304 | 169.0600 |
| Selective tape | cuDF resident | 18.2430 | 80.4465 | 31.2695 | 24.3503 | 71.0451 |
| Selective tape | WarpDB join | 13.6165 | 40.5302 | 18.0727 | 9.7364 | 11.7992 |
| Selective tape | DuckDB join | 13.1945 | 16.2333 | 13.5632 | 1.6138 | 12.9699 |
| Selective tape | cuDF join | 32.8940 | 159.5844 | 61.4509 | 49.2025 | 71.0293 |
| Selective tape | cuDF resident join | 14.6109 | 121.6322 | 34.8192 | 39.1300 | 55.5242 |
| Selective tape | WarpDB pinned | 4.5205 | 8.5040 | 5.1309 | 1.3519 | 4.4596 |
| Selective tape | WarpDB resident | 0.3136 | 0.3884 | 0.3199 | 0.0323 | 0.5049 |
| Hot tape | WarpDB | 10.2796 | 33.0929 | 15.1184 | 10.8551 | 24.9105 |
| Hot tape | DuckDB | 13.8565 | 17.2886 | 14.2719 | 1.2796 | 14.3283 |
| Hot tape | cuDF | 67.1179 | 301.1844 | 93.3082 | 82.5679 | 190.8310 |
| Hot tape | cuDF resident | 31.1448 | 188.1740 | 67.9810 | 70.0587 | 151.4234 |
| Hot tape | WarpDB join | 18.0853 | 64.6464 | 24.3531 | 16.3998 | 27.8641 |
| Hot tape | DuckDB join | 207.3136 | 238.8356 | 206.6811 | 12.3381 | 218.1672 |
| Hot tape | cuDF join | 139.9029 | 285.1127 | 143.5046 | 85.6748 | 189.4545 |
| Hot tape | cuDF resident join | 97.2060 | 252.1236 | 114.9713 | 70.5832 | 58.0382 |
| Hot tape | WarpDB pinned | 5.5339 | 10.4086 | 6.5816 | 1.6810 | 5.3092 |
| Hot tape | WarpDB resident | 0.6268 | 0.6616 | 0.6099 | 0.0476 | 0.7174 |
| Q6-derived · 1× | WarpDB | 4.9852 | 53.5818 | 10.3227 | 13.5116 | 19.1180 |
| Q6-derived · 1× | DuckDB | 3.2440 | 3.5703 | 3.2046 | 0.2851 | 3.2584 |
| Q6-derived · 1× | cuDF | 20.1102 | 166.9515 | 46.2871 | 46.4790 | 189.2634 |
| Q6-derived · 1× | cuDF resident | 8.7273 | 60.5132 | 17.0643 | 17.8061 | 10.8931 |
| Q6-derived · 1× | WarpDB pinned | 2.8378 | 3.4214 | 2.9921 | 0.2375 | 2.9540 |
| Q6-derived · 1× | WarpDB resident | 0.1439 | 0.1752 | 0.1467 | 0.0251 | 0.1291 |
| Q3-derived · 1× | WarpDB | 6.2576 | 49.3906 | 12.0364 | 12.5805 | 4.5552 |
| Q3-derived · 1× | DuckDB | 11.5984 | 14.5529 | 11.6478 | 1.5257 | 10.1582 |
| Q3-derived · 1× | cuDF | 85.8076 | 233.4567 | 98.6657 | 74.7483 | 63.6315 |
| Q3-derived · 1× | cuDF resident | 19.9088 | 178.6200 | 48.7731 | 50.7079 | 16.7008 |
| Q3-derived · 1× | WarpDB pinned | 3.6802 | 4.4927 | 3.8536 | 0.3327 | 3.8174 |
| Q3-derived · 1× | WarpDB resident | 0.6403 | 0.6817 | 0.6382 | 0.0288 | 0.6035 |
| Q6-derived · 4× | WarpDB | 15.1449 | 16.3283 | 16.4021 | 10.0994 | 17.1156 |
| Q6-derived · 4× | DuckDB | 6.8675 | 7.5588 | 6.8726 | 0.4014 | 7.8431 |
| Q6-derived · 4× | cuDF | 52.0324 | 191.7900 | 77.5949 | 57.6023 | 103.6241 |
| Q6-derived · 4× | cuDF resident | 11.0436 | 120.6838 | 30.2408 | 40.7638 | 17.6041 |
| Q6-derived · 4× | WarpDB pinned | 11.0775 | 12.4282 | 11.5233 | 0.6090 | 11.1547 |
| Q6-derived · 4× | WarpDB resident | 0.3079 | 0.3679 | 0.3123 | 0.0357 | 0.3660 |
| Q3-derived · 4× | WarpDB | 19.6808 | 34.3605 | 22.8392 | 7.2795 | 15.6673 |
| Q3-derived · 4× | DuckDB | 21.5136 | 24.3663 | 21.8873 | 1.6841 | 24.7713 |
| Q3-derived · 4× | cuDF | 166.8061 | 397.1663 | 174.2775 | 101.8359 | 114.4357 |
| Q3-derived · 4× | cuDF resident | 31.3123 | 225.4488 | 79.4679 | 72.1741 | 200.2341 |
| Q3-derived · 4× | WarpDB pinned | 14.5835 | 18.0360 | 15.0181 | 1.3492 | 13.9248 |
| Q3-derived · 4× | WarpDB resident | 2.2734 | 2.7185 | 2.2671 | 0.2898 | 1.7541 |
