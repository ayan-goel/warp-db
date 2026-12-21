"""Replay block membership and the decision to fetch complete rank replies."""

import hashlib

import numpy as np

from .block_data import BLOCKS, block, combine
from .host_evidence import WIDTHS

SCALE = BLOCKS * 24


def digest(parts):
    # The digest commits to ordered block membership, including block count
    # through the fixed length of each individual SHA-256 digest.
    return hashlib.sha256(b"".join(bytes.fromhex(part) for part in parts)).hexdigest()


def ownership(width, rank):
    size = BLOCKS // width
    return range(size * rank, size * (rank + 1))


def variants(width, certified, pipeline, sweep=None):
    if sweep:
        # Changing batch depth changes both throughput and turnaround.
        # Repeat the eight-query control on the same machines as longer runs.
        sizes = (8, 32) if sweep == "pinned" else (8, 32, 128)
        for batch in sizes:
            for codec in (("cpu", "dense") if width == 1 else ("stream", "stream-cert")):
                yield codec, batch
        return
    yield "cpu", 1
    yield "dense", 1
    if width > 1:
        yield "packed", 1
    yield "packed" if width > 1 else "dense", 8
    if certified and width == 1:
        yield "cpu", 8
    if certified and width > 1:
        yield "cert", 1
        yield "cert", 8
        if pipeline:
            yield "stream", 8
            yield "stream-cert", 8


def validate_blocks(meta, cases):
    expected = {}
    if meta["blocks"] is not True or meta["scales"] != [SCALE]:
        raise ValueError("wrong multi-block experiment")
    parts = next(iter(cases.values()), {}).get("blocks", [])
    if (len(parts) != BLOCKS or len(set(parts)) != BLOCKS
            or any(len(value) != 64 for value in parts)):
        raise ValueError("missing block digests")
    sweep = meta.get("sweep", False)
    if type(sweep) is not bool or (sweep and not meta.get("pipeline")):
        raise ValueError("invalid batch sweep")
    for w in ((1, meta["width"]) if sweep else WIDTHS):
        if w > meta["width"]:
            continue
        subset = [digest([parts[i] for i in ownership(w, rank)]) for rank in range(w)]
        for mode in ("pinned", "resident"):
            for codec, count in variants(w, meta.get("certified", False), meta.get("pipeline", False),
                                         mode if sweep else None):
                key = f"{SCALE}/{w}/{mode}/{codec}/{count}"
                row = cases[key]
                if (row["blocks"] != parts or row["checksum"] != digest(parts)
                        or row["shards"] != subset):
                    raise ValueError("different block assignment")
                expected[key] = SCALE, w
    return expected


def requires_fallback(ranks):
    # Independent full sort instead of the native histogram. Stable order
    # preserves the smaller ID on ties without sorting by packed counts.
    sums = ranks[:, 0].astype(np.int64)
    order = np.argsort(-sums, kind="stable")
    present = np.zeros_like(sums, dtype=bool)
    np.put_along_axis(present, order[:, :1024], True, axis=1)
    cutoff = np.take_along_axis(sums, order[:, 1024:1025], axis=1)
    upper = np.where(present, sums, cutoff).sum(axis=0)
    complete = present.all(axis=0)
    exact = upper[complete & ranks[:, 1].any(axis=0)]
    return len(exact) < 10 or bool(np.sort(exact)[-10] <= upper[~complete].max())


def window_sizes(tables):
    # Reconstruct the directory and word padding from symbol counts alone,
    # independent of the native scatter and its transfer descriptors.
    trades = tables["trades"]
    buckets = (trades["ts"] - 90) // 10
    ids = buckets * 65536 + trades["symbol_id"]
    counts = np.bincount(ids, minlength=4 * 65536).reshape(4, -1)
    sizes = (8 * ((counts + 2) // 3) + 16 * ((counts + 767) // 768)).sum(axis=1)
    labels = 2 * len(tables["labels"]["symbol_id"])
    return [int(sizes.sum()) + labels, int(sizes[1]) + labels]


def price_sizes(tables):
    trades = tables["trades"]
    labels = 2 * len(tables["labels"]["symbol_id"])
    full, active = labels, labels
    # Derive price frequencies independently of the encoder. A checked
    # 7-bit span makes low price bits unique within a symbol and bucket.
    bins = (trades["ts"] - 90) // 10
    for b in range(4):
        mask = bins == b
        symbols = trades["symbol_id"][mask]
        counts = np.bincount(symbols, minlength=65536)
        cold = counts[counts < 4096]
        size = (8 * ((cold + 2) // 3) + 16 * ((cold + 767) // 768)).sum()
        hot = counts[symbols] >= 4096
        prices = trades["price_ticks"][mask][hot]
        n = np.bincount(symbols[hot] * 128 + (prices & 127))
        size += (8 * ((n + 5) // 6) + 16 * ((n + 191) // 192)).sum()
        full += int(size) + (len(prices) + 1) // 2
        if b == 1:
            active += int(size)
    return [full, active]


def verify_blocks(cases, samples, seed):
    sizes, prices = [], []
    with_prices = any("-price/" in name for name in cases)
    totals, digests = [], []
    for index in range(BLOCKS):
        data = block(index, seed)
        digests.append(data.checksum)
        totals.append(data.totals)
        if "sizes" in next(iter(cases.values())):
            sizes.append(window_sizes(data.tables))
        if with_prices:
            prices.append(price_sizes(data.tables))
        del data
    winners = [list(row) for row in combine(totals)[0]]
    decisions = {}
    for key, case in cases.items():
        if case["blocks"] != digests or case["answer"] != winners:
            raise ValueError("block inputs or winners do not reproduce")
        lengths = prices if "-price/" in key or "-fused/" in key else sizes
        if sizes and "-base/" not in key and case["sizes"] != lengths:
            raise ValueError("encoded transfer sizes do not reproduce")
        width = len(case["shards"])
        if width == 1:
            continue
        if width not in decisions:
            ranks = np.stack([combine([totals[i] for i in ownership(width, rank)])[1]
                              for rank in range(width)])
            if ranks[:, 0].max() >= 1 << 45 or ranks[:, 1].max() >= 1 << 19:
                raise ValueError("rank totals exceed the block codec")
            decisions[width] = requires_fallback(ranks)
        if "cert/" in key and any(row["fallback"] != decisions[width] for row in samples[key]):
            raise ValueError(f"certificate outcome does not reproduce for {key}")
