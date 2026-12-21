"""Fixed-column latency chart with row-local scales."""

from html import escape


def draw(path, labels, values, pinned=False, compact=False, fast=False):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 528" role="img">',
           '<title>Median query time in milliseconds by engine</title>',
           '<rect width="1040" height="528" fill="#f7f9fc" rx="14"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#162d41">']

    def text(x, y, label, size=16, weight=400, align="start", color="#162d41"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
                   f'fill="{color}" font-weight="{weight}">{escape(label)}</text>')

    text(28, 41, "Median query time", 25, 700)
    text(1010, 40, "Milliseconds   /   Lower is faster", 16, 500, "end")
    text(28, 70, "Host columns to host results    ·    30 rounds    ·    One T4    ·    Four CPU cores", 16)
    colors = ("#08695f", "#755021", "#4758aa")
    name = "WarpDB · pinned" if pinned else "WarpDB"
    for col, engine in enumerate((name, "DuckDB", "cuDF")):
        text(230 + col * 266, 110, engine, 18, 700, color=colors[col])
    text(28, 110, "Workload", 16, 600)
    for index, (case, name) in enumerate(labels.items()):
        y = 145 + index * 49
        row = values[case]
        svg.append(f'<path d="M28 {y-23}h984" stroke="#dbe3ed"/>')
        text(28, y + 6, name)
        for j, value in enumerate(row):
            x = 230 + 266 * j
            length = 156 * value / max(row)
            svg.append(f'<rect x="{x}" y="{y-6}" width="{length:.2f}" height="13" '
                       f'rx="3" fill="{colors[j]}"/>')
            text(x + 236, y + 6, f"{value:.3f}", 17, 700 if value == min(row) else 400, "end")
    text(28, 485, "Bars share a scale within each row. Bold numbers mark the lowest median.", 15)
    note = ("Pinned input is uploaded on every call. Trade rows use each competitor’s faster plan. Setup is excluded."
            if pinned else "Trade rows show each engine’s faster tested plan. The two order workloads use custom integer queries.")
    if compact:
        note = "WarpDB uploads pinned columns on every call, packed for Q6. Setup is excluded. Competitors use their faster trade plan."
    if fast:
        note = "WarpDB transfers packed input on every call. Setup is excluded. Competitors use their faster trade plan."
    text(28, 508, note, 15)
    path.write_text("\n".join([*svg, "</g></svg>", ""]))
