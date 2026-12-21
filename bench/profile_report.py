"""Report concentrated E1 phase timings and optional CUPTI activity."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .timeline import render
else:
    from timeline import render


MODES = ("direct", "graph", "persistent", "tasks")
PHASES = {
    "select_project": "Selection and projection",
    "build_probe_scan": "Build, probe and scan",
    "validate_sums": "Sum validation",
    "group_dictionary": "Group dictionary",
    "schedule_setup": "Schedule setup",
    "expand": "Expansion",
    "order_download": "Ordering and download",
}


def records(path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {number} expected a JSON object")
            yield row


def count(row, key):
    value = row[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {key}")
    return value


def millis(row, key):
    value = row[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {key}")
    return value


def phases(path):
    runs = {}
    for row in records(path):
        mode = row["mode"]
        if mode not in MODES or mode in runs or row["verified"] is not True:
            raise ValueError("unknown, duplicate or unverified phase run")
        if (row["selected"], row["matches"], row["groups"]) != (65_536, 1_048_576, 1_024):
            raise ValueError(f"{mode} does not match the E1 workload")
        if not millis(row, "wall_ms") or [p["name"] for p in row["phases"]] != list(PHASES):
            raise ValueError(f"{mode} has an incomplete timeline")
        # Each phase borrows from the same bump arena. Without a stage reset,
        # the cursor cannot move backwards or exceed the reservation.
        live = 0
        for phase in row["phases"]:
            millis(phase, "host_ms")
            millis(phase, "stream_ms")
            if count(phase, "live_bytes") < live:
                raise ValueError(f"{mode} arena usage decreased")
            live = phase["live_bytes"]
        if not 0 < count(row, "requested_bytes") <= live == count(row, "peak_bytes") <= count(row, "reserved_bytes"):
            raise ValueError(f"{mode} has inconsistent arena accounting")
        counters = [count(row, k) for k in ("tasks", "tiles", "scans", "steals", "misses")]
        if (mode == "tasks" and not all(counters[:2])) or (mode != "tasks" and any(counters)):
            raise ValueError(f"{mode} has inconsistent task counters")
        runs[mode] = row
    if set(runs) != set(MODES):
        raise ValueError("expected one profile for each of the four modes")
    return [runs[mode] for mode in MODES]


def activity(path):
    rows = list(records(path))
    if not rows or rows[-1].get("kind") != "status":
        raise ValueError("missing capture status")
    status = rows.pop()
    # A process may emit events before discovering record loss or a query
    # mismatch. Only the final status can authorize a quantitative summary.
    if status.get("verified") is not True:
        raise ValueError("trace query verification unavailable or failed")
    if (status.get("captured") is not True or status["callback_error"] is not False or
            count(status, "events") != len(rows) or count(status, "dropped") or count(status, "invalid")):
        raise ValueError("capture failed or lost records")
    if (status["distribution"], status["mode"]) != ("concentrated", "persistent"):
        raise ValueError("unexpected CUPTI workload")

    groups = defaultdict(list)
    for event in rows:
        start = count(event, "start_ns")
        if not start or count(event, "end_ns") < start:
            raise ValueError("invalid activity interval")
        count(event, "bytes")
        kind, name = event["kind"], event["name"]
        if kind == "kernel":
            label = "Persistent expansion" if "workers" in name else "Other kernels"
        elif kind == "memcpy":
            label = {"HtoD": "Host to device", "DtoH": "Device to host"}.get(name, "Other copies")
        elif kind == "memset":
            label = "Memory sets"
        else:
            raise ValueError("unknown activity kind")
        groups[label].append(event)
    if not {"Persistent expansion", "Host to device", "Device to host", "Memory sets"} <= groups.keys():
        raise ValueError("missing required activities")
    lines = ["One separate persistent query passed CPU verification. Event durations "
             "can overlap and exclude host work. Their sum is not wall time.", "",
             "| Activity | Events | Total ms | Bytes |", "|---|---:|---:|---:|"]
    for label, events in groups.items():
        ns = sum(e["end_ns"] - e["start_ns"] for e in events)
        size = sum(e["bytes"] for e in events)
        lines.append(f"| {label} | {len(events)} | {ns / 1e6:.6f} | {size:,} |")
    try:
        chart = render(rows)
    except ValueError:
        # An unfamiliar copy direction need not invalidate the numeric table.
        return lines
    (path.parent / "timeline.svg").write_text(chart, encoding="utf-8")
    lines += ["", "![CUDA kernel and copy intervals](timeline.svg)"]
    return lines


def report(directory):
    runs = phases(directory / "phases.jsonl")
    links = [f"[{name}]({name})" for name in ("phases.jsonl", "cupti.jsonl", "manifest.json", "status.json",
                                              "nsys.log", "ncu.log") if (directory / name).is_file()]
    lines = [
        "# E1 · Concentrated join profile", "", " · ".join(links), "",
        "One verified query per mode follows one warmup. Each query selects 65,536 trades, "
        "expands 1,048,576 matches and produces 1,024 groups before the limit. These "
        "instrumented samples show where time was spent in this run. They cannot "
        "establish speedups or characterize variability.", "",
        "## Wall time and device arena", "",
        "| Mode | Wall ms | Requested bytes | Peak bytes | Reserved bytes |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(f"| {r['mode']} | {r['wall_ms']:.4f} | {r['requested_bytes']:,} | "
                     f"{r['peak_bytes']:,} | {r['reserved_bytes']:,} |")
    lines += ["", "Requested bytes exclude alignment padding. Peak includes padding. "
              "The reservation also holds unused capacity. Allocations outside the "
              "arena are excluded.", "", "## Phase intervals", ""]
    for metric, heading in (("host_ms", "Host"), ("stream_ms", "CUDA stream")):
        # Host submission can overlap earlier stream work. Compare phase
        # boundaries within one clock rather than adding the two timelines.
        lines += [f"### {heading} (ms)", "", "| Phase | Direct | Graph | Persistent | Tasks |",
                  "|---|---:|---:|---:|---:|"]
        for i, title in enumerate(PHASES.values()):
            values = " | ".join(f"{r['phases'][i][metric]:.4f}" for r in runs)
            lines.append(f"| {title} | {values} |")
        largest = Counter(max(r["phases"], key=lambda p: p[metric])["name"] for r in runs)
        leaders = ", ".join(f"{PHASES[k].lower()} ({n} of 4)" for k, n in largest.most_common())
        lines += ["", f"The longest recorded {heading.replace("Host", "host")} intervals were {leaders}.", ""]
    tasks = runs[-1]
    lines += ["Host times include submission and synchronization. CUDA events include "
              "stream idle gaps while the host prepares work. These timelines overlap. "
              "Wall time also covers setup and cleanup outside the marked phases.", "",
              "## Task execution", "",
              f"The task runtime completed {tasks['tasks']:,} tasks and {tasks['tiles']:,} tiles. "
              f"It recorded {tasks['scans']:,} fallback scans, {tasks['steals']:,} steals and "
              f"{tasks['misses']:,} failed hint pushes. Task expansion includes graph upload "
              "and scheduler accounting. These counters depend on execution order.", "",
              "## CUPTI activity", ""]
    path = directory / "cupti.jsonl"
    manifest = directory / "manifest.json"
    status = json.loads(manifest.read_text()).get("cupti_exit") if manifest.is_file() else None
    if status is not None and status != 0:
        lines.append(f"Capture incomplete (exit {status}). See [the log](manifest.json) for details.")
    elif path.is_file():
        try:
            lines += activity(path)
        except (ValueError, KeyError, TypeError) as error:
            lines.append(f"Capture incomplete ({error}). Activity totals are unavailable.")
    else:
        lines.append("No CUPTI trace was supplied. Activity totals are unavailable.")
    lines += ["", "Phase events and activity timestamps cannot establish hardware "
              "occupancy, memory throughput or warp stall causes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    try:
        text = report(directory)
        (directory / "README.md").write_text(text, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
