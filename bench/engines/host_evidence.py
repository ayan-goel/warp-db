"""Validate host timings and recompute the original joins without a GPU."""

import argparse
import json
from math import isfinite
from pathlib import Path
import re

ROUNDS = 30
WIDTHS = (1, 2, 4, 8)
STRONG = (1, 8, 24)


def matrix(width):
    # Include a matched single-host reference at each fixed size. Weak
    # scaling adds only the cells with one million trades per host.
    for n in sorted(set(STRONG).union(r for r in WIDTHS if r <= width)):
        for r in WIDTHS:
            if r > width or (n not in STRONG and n != r):
                continue
            plans = (("single", 1), ("single", 8)) if r == 1 else (
                ("dense", 1), ("packed", 1), ("packed", 8))
            for place in ("pinned", "resident"):
                for codec, batch in plans:
                    yield f"{n}/{r}/{place}/{codec}/{batch}", (n, r)


def validate_nodes(meta):
    width, nodes = meta["width"], meta["nodes"]
    if (type(meta["seed"]) is not int or type(meta["warmups"]) is not int or meta["warmups"] != 5
            or type(meta["rounds"]) is not int or meta["rounds"] != ROUNDS):
        raise ValueError("unexpected experiment schedule")
    if (type(meta.get("certified", False)) is not bool or (meta.get("certified") and not meta.get("blocks"))
            or type(meta.get("blocks", False)) is not bool):
        raise ValueError("invalid experiment flags")
    if (type(meta.get("sweep", False)) is not bool or (meta.get("sweep") and not meta.get("pipeline"))
            or type(meta.get("pipeline", False)) is not bool
            or (meta.get("pipeline") and not meta.get("certified"))
            or meta["seed"] not in ((42, 50) if meta.get("pipeline") else (42,))):
        raise ValueError("invalid pipeline or seed")
    window = meta.get("window", False)
    if meta.get("prices") and not window:
        raise ValueError("price runs need a window schedule")
    if type(window) is not bool or (window and (not meta.get("pipeline") or meta.get("sweep"))):
        raise ValueError("invalid window comparison")
    if (type(width) is not int or width not in (WIDTHS if window else WIDTHS[1:]) or len(nodes) != width
            or meta["route"] != ("local" if width == 1 else "i6pn") or not re.fullmatch("[0-9a-f]{40}", meta["commit"])):
        raise ValueError("invalid host manifest")

    # Independent processes alone cannot establish separate machines.
    # Match GPU model and region to keep the host-count comparison meaningful.
    for i, node in enumerate(nodes):
        if (type(node["rank"]) is not int or node["rank"] != i
                or not re.fullmatch("[0-9a-f]{64}", node["boot_digest"])
                or not all(isinstance(node[k], str) and node[k].strip()
                           for k in ("gpu_uuid", "model", "region"))):
            raise ValueError(f"invalid host identity for rank {i}")
    for field, expected in (("boot_digest", width), ("gpu_uuid", width), ("model", 1), ("region", 1)):
        if len({node[field] for node in nodes}) != expected:
            raise ValueError(f"unexpected host distribution for {field}")


def elapsed(ms, allow_zero=False):
    return type(ms) in (float, int) and isfinite(ms) and (ms >= 0 if allow_zero else ms > 0)


def intervals(times, hosts):
    return isinstance(times, list) and len(times) == hosts and all(map(elapsed, times))


def valid_answer(rows):
    if not isinstance(rows, list) or len(rows) != 10:
        return False
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or any(type(v) is not int for v in row)
                or not 0 <= row[0] < 4096 or not 0 <= row[1] < 2**63 or not 0 < row[2] < 2**64):
            return False
    return len({r[0] for r in rows}) == 10 and sorted(rows, key=lambda r: (-r[1], r[0])) == rows


def validate_cases(meta, cases):
    if meta.get("window"):
        from .window_evidence import validate_windows
        expected = validate_windows(meta, cases)
    elif meta.get("blocks"):
        from .block_evidence import validate_blocks
        expected = validate_blocks(meta, cases)
    else:
        expected = dict(matrix(meta["width"]))
    scales = meta["scales"]
    if (scales != sorted({n for n, _ in expected.values()}) or any(type(n) is not int for n in scales)
            or set(cases) != set(expected)):
        raise ValueError("incomplete host comparison matrix")

    inputs, partitions = {}, {}
    for key, (scale, width) in expected.items():
        case = cases[key]
        digest, answer, shards = case["checksum"], case["answer"], case["shards"]
        if (not isinstance(shards, list) or len(shards) != width or len(set(shards)) != width
                or not all(re.fullmatch("[0-9a-f]{64}", h) for h in [digest, *shards])
                or (width == 1 and shards[0] != digest)
                or not valid_answer(answer) or not intervals(case["setup_ms"], width)
                or not elapsed(case["first_ms"])):
            raise ValueError(f"invalid setup for {key}")
        if (inputs.setdefault(scale, (digest, answer)) != (digest, answer)
                or partitions.setdefault((scale, width), shards) != shards):
            raise ValueError(f"mixed host snapshots for {key}")
    return expected


def unique_fields(pairs):
    # JSON normally overwrites duplicate keys, hiding a second observation
    # or replacing an earlier answer before the matrix can be checked.
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def load(root):
    try:
        meta = json.loads((root / "manifest.json").read_text(), object_pairs_hook=unique_fields)
        validate_nodes(meta)
        cases = json.loads((root / "cases.json").read_text(), object_pairs_hook=unique_fields)
        expected = validate_cases(meta, cases)
        samples = {key: [None] * ROUNDS for key in cases}
        with (root / "samples.jsonl").open() as log:
            for line in log:
                row = json.loads(line, object_pairs_hook=unique_fields)
                key, i = row["key"], row["iteration"]
                # Rank intervals can overlap. Only the coordinator measures
                # wall time for the entire batch, including the final merge.
                if (type(i) is not int or i not in range(ROUNDS) or samples[key][i] is not None
                        or row["verified"] is not True or row["checksum"] != cases[key]["checksum"]
                        or not elapsed(row["ms"]) or not intervals(row["rank_ms"], expected[key][1])
                        or not elapsed(row["merge_ms"], allow_zero=True)):
                    raise ValueError(f"invalid host measurement for {key}")
                if "cert/" in key and type(row.get("fallback")) is not bool:
                    raise ValueError("missing certificate outcome")
                samples[key][i] = row
        if any(None in series for series in samples.values()):
            raise ValueError("missing host timings")
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("malformed host evidence") from exc
    return meta, cases, samples


def replay(scale, width, cases):
    from .datasets import checksum
    from .host_data import snapshot

    data = snapshot(scale, 1)
    winners = [list(row) for row in data.answer]
    partitions = {}
    for key, (n, ranks) in matrix(width):
        if n != scale:
            continue
        if ranks not in partitions:
            plan = data.with_width(ranks)
            partitions[ranks] = [checksum(plan.shard(rank)) for rank in range(ranks)]
        case = cases[key]
        if (case["checksum"] != data.checksum or case["answer"] != winners
                or case["shards"] != partitions[ranks]):
            raise ValueError(f"cannot reproduce host input, shards or answer for {key}")


def verify(root):
    meta, cases, samples = load(root)
    for scale in meta["scales"]:
        if meta.get("blocks"):
            from .block_evidence import verify_blocks
            verify_blocks(cases, samples, meta["seed"])
        else:
            replay(scale, meta["width"], cases)
        print(f"{scale << 20:,} trades match global and per-rank checksums and ordered winners")
    print(f"{len(samples)} configurations have {ROUNDS} verified observations each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
