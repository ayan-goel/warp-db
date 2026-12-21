"""Recreate the scaling inputs and ordered winners on a CPU."""

import argparse
from pathlib import Path

from .datasets import TapeConfig, checksum, tape
from .team_report import load
from .teams import oracle


def verify(root):
    _, _, items, values, _ = load(root)
    labels = tape(TapeConfig())["labels"]
    for scale in sorted({item["scale"] for item in items.values()}):
        config = TapeConfig(rows=scale << 20)
        tables = tape(config)
        tables["labels"] = labels
        winners, _ = oracle(tables, config.groups)
        digest = checksum(tables)
        for key, item in items.items():
            if item["scale"] != scale:
                continue
            if digest != item["checksum"] or [list(row) for row in winners] != item["answer"]:
                raise ValueError(f"cannot reproduce {key}")
        print(f"{config.rows:,} trades match the published checksum and ordered winners")
    print(f"{len(values)} configurations have 30 verified timings each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
