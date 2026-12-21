"""Render a checked persistent E1 CUPTI capture without a profiling service."""

from html import escape
import math


LANES = {
    "HtoD": ("Upload", "#1268b2"),
    "memset": ("Reset", "#997324"),
    "kernel": ("Kernels", "#098474"),
    "workers": ("Expansion", "#bd4e20"),
    "DtoH": ("Download", "#6557af"),
}


def lane(event):
    if event["kind"] == "kernel":
        return "workers" if "workers" in event["name"] else "kernel"
    return event["name"]


def render(events):
    origin = min(e["start_ns"] for e in events)
    duration = (max(e["end_ns"] for e in events) - origin) / 1e6
    if duration <= 0 or any(lane(e) not in LANES for e in events):
        raise ValueError("unsupported activity lanes or time range")
    tick = 10 ** math.floor(math.log10(duration / 5))
    while duration / tick > 10:
        tick *= 2
    scale = 882 / duration
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 390" role="img">',
           '<title>Persistent query activities on concentrated E1</title>',
           '<rect width="1120" height="390" rx="14" fill="#f7f9fc"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#14293e">']

    def label(x, y, value, size=15, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(value)}</text>')

    label(28, 42, "Concentrated join on one GPU", 25, 700)
    label(28, 71, f"{len(events)} CUPTI events   /   {duration:.3f} ms from first activity "
                  "to last   /   Persistent expansion", 16)
    for i in range(math.floor(duration / tick) + 1):
        x = 124 + i * tick * scale
        svg.append(f'<path stroke="#cbd5e1" d="M{x} 114v191"/>')
        label(x, 105, f"{i * tick:g} ms", 13, anchor="middle")
    label(1092, 105, "Sum", 13, 600, "end")

    for i, (key, (name, color)) in enumerate(LANES.items()):
        y = 119 + 39 * i
        label(28, y + 18, name, 15, 600)
        svg.append(f'<rect x="124" y="{y}" width="882" height="25" fill="#e5ecf3"/>')
        total = 0
        for e in events:
            if lane(e) != key:
                continue
            start = (e["start_ns"] - origin) / 1e6
            elapsed = (e["end_ns"] - e["start_ns"]) / 1e6
            total += elapsed
            title = f'{e["name"]} · {start:.6f} ms · {elapsed * 1000:.3f} µs · stream {e["stream"]}'
            # Keep subpixel events visible. Totals always use raw nanoseconds.
            width = max(elapsed * scale, 1.2)
            svg.append(f'<rect x="{124 + start * scale:.3f}" y="{y}" width="{width:.3f}" '
                       f'height="25" fill="{color}"><title>{escape(title)}</title></rect>')
        label(1092, y + 18, f"{total:.3f} ms", 14, 500, "end")
    label(28, 342, "Light bars show time outside each activity type. The trace cannot identify the cause of a gap.", 15)
    label(28, 366, "Short events use a minimum visible width. Hover in the standalone SVG for exact durations.", 14)
    return "\n".join([*svg, "</g></svg>", ""])
