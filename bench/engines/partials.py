"""Host-side group exchange for the bounded portfolio benchmark."""

import numpy as np

from .native import Group


def pack(buffer, count, groups):
    # The native result has one row per present key. Scatter just the two
    # aggregates so no ctypes padding or Python per-row objects cross the pipe.
    rows = np.frombuffer(buffer, dtype=np.dtype(Group), count=count)
    ids = rows["portfolio"]
    if np.any(ids < 0) or np.any(ids >= groups) or np.any(rows["matches"] == 0):
        raise ValueError("invalid portfolio or empty group")
    if np.any(rows["turnover"] < 0) or np.any(rows["matches"] > np.iinfo(np.int64).max):
        raise ValueError("partial outside the nonnegative signed domain")
    out = np.zeros((groups, 2), dtype=np.int64)
    out[ids, 0] = rows["turnover"]
    out[ids, 1] = rows["matches"]
    if np.count_nonzero(out[:, 1]) != count:
        raise ValueError("duplicate local group")
    return out


def merge_dense(partials):
    total = np.zeros_like(partials[0])
    for block in partials:
        # Registration bounds each rank separately. Check the cross-rank sum
        # before adding so signed wrap cannot silently reorder the winners.
        if (block.dtype != np.int64 or block.shape != total.shape or np.any(block < 0)
                or np.any(block > np.iinfo(np.int64).max - total)):
            raise ValueError("incompatible or overflowing partials")
        total += block
    # A nonempty group can have zero turnover. Stable sorting preserves
    # ascending portfolio IDs on ties because flatnonzero enumerates in order.
    ids = np.flatnonzero(total[:, 1])
    winners = ids[np.argsort(-total[ids, 0], kind="stable")[:10]]
    return [(int(i), int(total[i, 0]), int(total[i, 1])) for i in winners]


def merge_rows(partials):
    # Truncating before this merge could omit a portfolio that wins globally
    # through contributions on both ranks.
    groups = {}
    for rows in partials:
        for portfolio, turnover, matches in rows:
            total, count = groups.get(portfolio, (0, 0))
            groups[portfolio] = (total + turnover, count + matches)
    rows = [(portfolio, *values) for portfolio, values in groups.items()]
    return sorted(rows, key=lambda row: (-row[1], row[0]))[:10]
