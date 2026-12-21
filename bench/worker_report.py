"""Render the per-block finish distribution for the ordered E1 diagnostics."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import median
from urllib.parse import quote


SKEW = {"uniform": "Uniform", "concentrated": "Concentrated", "single-key": "Single key"}
MODES = {"rows": ("Rows", 512, "#215ab0"), "tiles": ("Tiles", 256, "#bf4b28")}


def load(path):
    groups = {key: {} for key in product(SKEW, MODES)}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                mode = row["mode"]
                group = groups[row["distribution"], mode]
                block, start, end = row["block"], row["start_ns"], row["end_ns"]
                if any(type(v) is not int for v in (block, start, end)):
                    raise ValueError("expected integer block and timestamp values")
                if not 0 <= block < MODES[mode][1] or block in group:
                    raise ValueError("invalid or duplicate block")
                if not 0 <= start <= end < 2**64:
                    raise ValueError("invalid block interval")
                group[block] = (start, end)
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"{path} line {number} — {error}") from error

    distributions = {}
    for key, blocks in groups.items():
        # Missing a single late block could erase the entire long tail.
        if len(blocks) != MODES[key[1]][1]:
            raise ValueError(f"incomplete trace for {key}")
        # Subtract the launch's earliest start before converting to microseconds.
        # Per-block durations alone would hide late starts in subsequent waves.
        origin = min(start for start, _ in blocks.values())
        finish = sorted((end - origin) / 1000 for _, end in blocks.values())
        duration = median(end - start for start, end in blocks.values()) / 1000
        distributions[key] = finish, duration
    return distributions


def chart(groups):
    # The single-key tail can dwarf the other launches. Use one transformed
    # scale that also accepts ties and zero intervals at device clock resolution.
    top = max(1, max(values[-1] for values, _ in groups.values()))

    def y(us):
        return 382 - 247 * math.log1p(us) / math.log1p(top)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 493" role="img">',
        '<title>Block finish times, earliest to latest, for ordered E1 queries</title>',
        '<rect width="1150" height="493" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#17334d">',
        '<text x="28" y="36" font-size="24" font-weight="bold">When did each block finish?</text>',
        '<text x="28" y="66">Microseconds after the first block started · log(1 + µs) scale</text>',
    ]
    for i, (label, blocks, color) in enumerate(MODES.values()):
        x = 738 + 200 * i
        svg.append(f'<path d="M{x} 49h28" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{x+36}" y="54">{label} · {blocks} blocks</text>')

    for col, (key, title) in enumerate(SKEW.items()):
        left = 86 + col * 375
        svg.append(f'<text x="{left+137}" y="108" text-anchor="middle" font-weight="bold">{title}</text>')
        previous = 500
        ticks = [0] + [m * 10**p for p in range(-1, 1 + int(math.log10(top))) for m in (1, 2, 5)]
        for tick in ticks:
            h = y(tick)
            if tick > top or previous - h < 26:
                continue
            previous = h
            svg.append(f'<path d="M{left} {h:.1f}h274" stroke="#d7e0eb"/>')
            svg.append(f'<text x="{left-9}" y="{h+5:.1f}" text-anchor="end">{tick:g}</text>')
        for rank in (0, 25, 50, 75, 100):
            svg.append(f'<text x="{left+rank*2.74}" y="412" text-anchor="middle">{rank}%</text>')
        for mode, (_, _, color) in MODES.items():
            finish, _ = groups[key, mode]
            points = " ".join(f"{left + 274*i/(len(finish)-1):.1f},{y(t):.1f}"
                              for i, t in enumerate(finish))
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>')
            svg.append(f'<circle cx="{left+274}" cy="{y(finish[-1]):.1f}" r="5" fill="{color}"/>')
    svg.append('<text x="575" y="460" text-anchor="middle">Block rank by finish time · first to last</text>')
    return "\n".join(svg + ["</g></svg>", ""])


def report(groups, path):
    lines = [
        "# E1 · Block finish times", "", f"[Raw block intervals]({quote(path.name)})", "",
        "Each ordered input has one instrumented launch per mode. Rows assigns one "
        "probe per lane. Tiles assigns 4,096 matching pairs per block. Both use 128 "
        "threads per block and verify all 1,024 portfolio aggregates after each launch.", "",
        f"![Finish times by block rank]({quote(path.with_suffix('.svg').name)})", "",
        "Finish times include any wait for a block to start. Each launch uses its "
        "earliest observed block start as time zero. Duration measures the interval "
        "between a block’s own start and end. All table values are in microseconds.", "",
        "| Input | Mode | Blocks | First finish | Median finish | p95 finish | Last finish | Median duration |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (skew, mode), (times, duration) in groups.items():
        # The median summarizes typical blocks, while nearest-rank p95 and
        # the maximum distinguish a broad tail from one unusually late block.
        tail = times[math.ceil(0.95 * len(times)) - 1]
        lines.append(f"| {SKEW[skew]} | {MODES[mode][0]} | {len(times)} | {times[0]:,.3f} | "
                     f"{median(times):,.3f} | {tail:,.3f} | {times[-1]:,.3f} | {duration:,.3f} |")
    lines.extend(["", "The p95 is the nearest-rank value across blocks in one launch. "
                  "Reading the GPU global timer and adding block barriers can change "
                  "execution time. Use these traces to inspect the distribution of "
                  "work. Speedup estimates require separate repeated timing runs.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    path = parser.parse_args().jsonl
    if path.suffix != ".jsonl":
        parser.error("expected a .jsonl file")
    try:
        groups = load(path)
        path.with_suffix(".svg").write_text(chart(groups), encoding="utf-8")
        path.with_suffix(".md").write_text(report(groups, path), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
