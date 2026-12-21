# E1 · Concentrated join profile

[phases.jsonl](phases.jsonl) · [cupti.jsonl](cupti.jsonl) · [manifest.json](manifest.json)

One verified query per mode follows one warmup. Each query selects 65,536 trades, expands 1,048,576 matches and produces 1,024 groups before the limit. These instrumented samples show where time was spent in this run. They cannot establish speedups or characterize variability.

## Wall time and device arena

| Mode | Wall ms | Requested bytes | Peak bytes | Reserved bytes |
|---|---:|---:|---:|---:|
| direct | 8.8031 | 67,761,257 | 67,762,160 | 293,601,280 |
| graph | 8.9104 | 67,761,257 | 67,762,160 | 293,601,280 |
| persistent | 12.9855 | 67,761,265 | 67,762,288 | 293,601,280 |
| tasks | 9.3296 | 67,763,825 | 67,765,616 | 293,601,280 |

Requested bytes exclude alignment padding. Peak includes padding. The reservation also holds unused capacity. Allocations outside the arena are excluded.

## Phase intervals

### Host (ms)

| Phase | Direct | Graph | Persistent | Tasks |
|---|---:|---:|---:|---:|
| Selection and projection | 0.9575 | 0.9971 | 0.9747 | 1.3580 |
| Build, probe and scan | 3.9100 | 3.9059 | 3.9052 | 3.9026 |
| Sum validation | 0.1270 | 0.1441 | 0.1316 | 0.1304 |
| Group dictionary | 2.9032 | 2.8910 | 2.9065 | 2.0992 |
| Schedule setup | 0.0017 | 0.0361 | 0.0026 | 0.0073 |
| Expansion | 0.0050 | 0.0148 | 0.0060 | 0.3744 |
| Ordering and download | 0.1940 | 0.1477 | 0.1965 | 0.0638 |

The longest recorded host intervals were build, probe and scan (4 of 4).

### CUDA stream (ms)

| Phase | Direct | Graph | Persistent | Tasks |
|---|---:|---:|---:|---:|
| Selection and projection | 0.9579 | 0.9971 | 0.9745 | 1.3577 |
| Build, probe and scan | 3.9102 | 3.9060 | 3.9049 | 3.9028 |
| Sum validation | 0.1272 | 0.1443 | 0.1315 | 0.1306 |
| Group dictionary | 2.9530 | 2.9432 | 2.9579 | 2.1518 |
| Schedule setup | 0.0016 | 0.0007 | 0.0020 | 0.0017 |
| Expansion | 0.0883 | 0.0881 | 0.0893 | 0.3275 |
| Ordering and download | 0.0611 | 0.0577 | 0.0628 | 0.0639 |

The longest recorded CUDA stream intervals were build, probe and scan (4 of 4).

Host times include submission and synchronization. CUDA events include stream idle gaps while the host prepares work. These timelines overlap. Wall time also covers setup and cleanup outside the marked phases.

## Task execution

The task runtime completed 33 tasks and 256 tiles. It recorded 308 fallback scans, 0 steals and 28 failed hint pushes. Task expansion includes graph upload and scheduler accounting. These counters depend on execution order.

## CUPTI activity

One separate persistent query passed CPU verification. Event durations can overlap and exclude host work. Their sum is not wall time.

| Activity | Events | Total ms | Bytes |
|---|---:|---:|---:|
| Host to device | 6 | 1.899147 | 9,961,472 |
| Memory sets | 17 | 0.021341 | 2,285,852 |
| Other kernels | 32 | 0.895975 | 0 |
| Device to host | 6 | 0.006333 | 276 |
| Persistent expansion | 1 | 0.086218 | 0 |

![CUDA kernel and copy intervals](timeline.svg)

Phase events and activity timestamps cannot establish hardware occupancy, memory throughput or warp stall causes.
