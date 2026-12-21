"""Bind layout timings to identical block membership and encoded byte counts."""

import re

from .block_data import BLOCKS, ROWS
from .block_evidence import SCALE, digest, ownership
from .host_evidence import WIDTHS

BASE_BYTES = {
    "pinned-base": 5 * ROWS + 4 * 65536 + 2 * 262144,
    "resident-base": 8 * ROWS + 4 * 262144,
}


def layouts(prices=False):
    if prices:
        for place in ("pinned", "resident"):
            for variant in ("base", "direct", "price", "fused"):
                yield f"{place}-{variant}"
        return
    yield from ("pinned-base", "pinned-full", "pinned-pruned", "pinned-direct",
                "resident-base", "resident-window", "resident-direct")


def variants(width, layout):
    if type(width) is not int or width not in WIDTHS or (layout not in layouts() and layout not in layouts(True)):
        raise ValueError("invalid window configuration")
    if width == 1:
        for batch in ((1,) if layout == "pinned-full" else (1, 8)):
            yield "cpu", batch
            yield "dense", batch
    elif layout != "pinned-full":
        yield from (("packed", 1), ("cert", 1), ("stream", 8), ("stream-cert", 8))


def validate_sizes(sizes, layout):
    if not isinstance(sizes, list) or len(sizes) != BLOCKS:
        raise ValueError("missing window sizes")
    for pair in sizes:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair):
            raise ValueError("invalid byte count")
        # The controls have no separately addressable time partition. Every
        # optimized plan must report the same full and active image sizes.
        if layout in BASE_BYTES:
            if pair != [BASE_BYTES[layout]] * 2:
                raise ValueError("incorrect baseline size")
        elif not 0 < pair[1] < pair[0] < BASE_BYTES["pinned-base"]:
            raise ValueError("invalid window image sizes")


def validate_windows(meta, cases):
    width = meta.get("width")
    if (meta.get("window") is not True or type(width) is not int or width not in WIDTHS
            or type(meta.get("seed")) is not int or meta["seed"] not in (42, 50)
            or meta.get("scales") != [SCALE] or type(meta["scales"][0]) is not int):
        raise ValueError("wrong window experiment")

    # Keep the single-host control even in distributed runs. Intermediate
    # widths would introduce measurements outside the paired schedule.
    if not isinstance(cases, dict) or not cases or not all(isinstance(r, dict) for r in cases.values()):
        raise ValueError("invalid window cases")
    blocks = next(iter(cases.values())).get("blocks")
    if (not isinstance(blocks, list) or len(blocks) != BLOCKS
            or not all(isinstance(b, str) and re.fullmatch("[0-9a-f]{64}", b) for b in blocks)
            or len(set(blocks)) != BLOCKS):
        raise ValueError("invalid window block digests")
    if type(meta.get("prices", False)) is not bool:
        raise ValueError("invalid price-run flag")
    expected, sizes, checksum = {}, {}, digest(blocks)
    for w in ((1,) if width == 1 else (1, width)):
        shards = [digest([blocks[i] for i in ownership(w, rank)]) for rank in range(w)]
        for layout in layouts(meta.get("prices", False)):
            for codec, batch in variants(w, layout):
                key = f"{SCALE}/{w}/{layout}/{codec}/{batch}"
                expected[key] = SCALE, w
                row = cases.get(key)
                if row is None:
                    raise ValueError(f"missing window measurement for {key}")
                if (row.get("blocks") != blocks or row.get("checksum") != checksum
                        or row.get("shards") != shards):
                    raise ValueError(f"incorrect window ownership for {key}")
                validate_sizes(row.get("sizes"), layout)
                if layout not in BASE_BYTES:
                    prices = layout.endswith(("-price", "-fused"))
                    if sizes.setdefault(prices, row["sizes"]) != row["sizes"]:
                        raise ValueError(f"mixed window images for {key}")
    if cases.keys() != expected.keys():
        raise ValueError("unexpected window configuration")
    return expected
