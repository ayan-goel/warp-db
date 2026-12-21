"""Independent oracle for large trade queries assembled one block at a time."""

import numpy as np

from .datasets import TapeConfig, checksum, tape
from .host_data import Snapshot, turnover_bound
from .teams import oracle

ROWS = 24 << 20
BLOCKS = 8
GROUPS = 4096


def block(index, seed=42):
    if type(index) is not int or index not in range(BLOCKS):
        raise ValueError("invalid trade block index")
    # Vary only the trades. A single fixed label relation preserves join
    # multiplicity when independently generated blocks are concatenated.
    config = TapeConfig(rows=ROWS, seed=seed + index)
    tables = tape(config)
    tables["labels"] = tape(TapeConfig())["labels"]
    bound = turnover_bound(tables)
    answer, totals = oracle(tables, config.groups)
    return Snapshot(1, tables, checksum(tables), answer, totals, bound)


def combine(partials):
    if not 1 <= len(partials) <= BLOCKS:
        raise ValueError("expected one to eight blocks")
    totals = np.zeros((2, GROUPS), dtype=np.uint64)
    limits = np.array([[2**63 - 1], [2**64 - 1]], dtype=np.uint64)
    for values in partials:
        if not isinstance(values, np.ndarray) or values.dtype != totals.dtype or values.shape != totals.shape:
            raise ValueError("expected two dense rows of unsigned 64-bit values")
        # Check before addition. Wrapped sums or counts can reorder the
        # top ten or turn a contributing portfolio into an empty one.
        if np.any(values > limits - totals):
            raise OverflowError("block reduction exceeds the portfolio result domain")
        if np.any((values[1] == 0) & (values[0] != 0)):
            raise ValueError("nonempty turnover requires at least one match")
        totals += values

    # Keep every group until after the global sum. A tied group with
    # smaller ID wins, including ties between matched zero-valued rows.
    rows = [(int(i), int(totals[0, i]), int(totals[1, i])) for i in np.flatnonzero(totals[1])]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows[:10], totals
