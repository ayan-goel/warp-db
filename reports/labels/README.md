# Multiplicity on the trade tape

[Raw samples](labels.jsonl) · [Run manifest](manifest.json) · [Method](../../docs/decisions/017-label-multiplicity.md)

The original join visits every logical match. The symbol plan groups selected trades before visiting the label array. The combined plan also groups identical labels within each warp. Both scan all labels. Counts below are derived from the input columns and warp boundaries, independent of the timer. An update adds both turnover and count.

| Tape | Logical matches | Labels scanned | Symbol updates to portfolios | Combined updates to portfolios |
|---|---:|---:|---:|---:|
| tape | 2,100,176 | 262,144 | 209,960 | 194,345 |
| selective | 104,604 | 131,072 | 62,422 | 62,390 |
| hot | 7,552,136 | 524,288 | 136,480 | 88,566 |

## Host-to-host milliseconds

One T4, five warmups and 30 interleaved measurements per plan after the first call. All calls include transfer and host result materialization. All answers match DuckDB. First calls share runtime state. The p95 is observation 29 in sorted order.

| Tape | Plan | Median | p95 | Mean | Sample SD | First |
|---|---|---:|---:|---:|---:|---:|
| tape | join | 20.2479 | 39.7558 | 23.6871 | 9.5619 | 20.7551 |
| tape | symbol | 13.5848 | 35.8654 | 16.5039 | 9.2116 | 511.8749 |
| tape | combined | 13.3666 | 32.0337 | 14.7109 | 7.5759 | 19.5378 |
| selective | join | 13.4535 | 27.6236 | 14.8187 | 5.6541 | 23.4947 |
| selective | symbol | 11.2136 | 36.5123 | 14.0669 | 9.7455 | 11.9452 |
| selective | combined | 11.9536 | 29.1402 | 12.8770 | 6.6887 | 13.6400 |
| hot | join | 16.6167 | 42.8613 | 21.2871 | 10.3238 | 14.0328 |
| hot | symbol | 15.6507 | 29.0810 | 16.0669 | 7.4398 | 13.3713 |
| hot | combined | 14.8516 | 35.2168 | 15.8175 | 8.1874 | 15.1741 |
