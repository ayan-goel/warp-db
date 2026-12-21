"""Fixed trade snapshots and independent DuckDB checks for separate GPU hosts."""

from dataclasses import dataclass, replace

import numpy as np

from .datasets import TapeConfig, checksum, tape
from .teams import oracle

SCALES = (1, 2, 4, 8, 16, 24)
WIDTHS = (1, 2, 4, 8)


def check_width(width):
    if type(width) is not int or width not in WIDTHS:
        raise ValueError("unsupported host count")


def turnover_bound(tables):
    trades = tables["trades"]
    prices, quantities = trades["price_ticks"], trades["qty"]
    fanout = int(np.bincount(tables["labels"]["symbol_id"]).max())
    # Prove every nonnegative subtotal fits before using NumPy's fixed-width
    # reduction. The final bound mirrors Tape::Tape across all hosts.
    limit = len(prices) * int(prices.max()) * int(quantities.max()) * fanout
    if prices.min() < 0 or quantities.min() < 0 or limit > (1 << 63) - 1:
        raise OverflowError("cannot prove the full tape fits signed turnover")
    # Limit the temporary product column to 8 MiB on the largest snapshot.
    batch = 1 << 20
    return fanout * sum(int((prices[i:i + batch] * quantities[i:i + batch]).sum())
                        for i in range(0, len(prices), batch))


def check_packed(totals):
    # Only local partials cross the network packed. A global count can
    # exceed 16 bits, so the receiver must unpack before adding ranks.
    if totals[0].max() >= 1 << 48 or totals[1].max() >= 1 << 16:
        raise OverflowError("rank partial exceeds 48-bit turnover or 16-bit count")


@dataclass(frozen=True)
class Snapshot:
    width: int
    tables: dict
    checksum: str
    answer: list[tuple]
    totals: np.ndarray
    bound: int

    def __post_init__(self):
        check_width(self.width)

    def with_width(self, width):
        return replace(self, width=width)

    def shard(self, rank):
        if type(rank) is not int or not 0 <= rank < self.width:
            raise ValueError("rank outside snapshot")
        # Contiguous trade slices share the host columns. All ranks retain
        # the complete labels so duplicates make exactly one contribution.
        trades = self.tables["trades"]
        n = len(trades["symbol_id"])
        first, end = rank * n // self.width, (rank + 1) * n // self.width
        return {"trades": {k: v[first:end] for k, v in trades.items()},
                "labels": self.tables["labels"]}

    def local_totals(self, rank, packed=False):
        tables = self.shard(rank)
        totals = self.totals if self.width == 1 else oracle(tables, self.totals.shape[1])[1]
        if packed:
            check_packed(totals)
        return totals


def snapshot(scale, width):
    check_width(width)
    if type(scale) is not int or scale not in SCALES:
        raise ValueError("unsupported tape scale")
    config = TapeConfig(rows=scale << 20)
    tables = tape(config)
    # Pin label generation to the original one-million-row RNG sequence.
    # Otherwise larger trade counts would also change the joined portfolios.
    if scale != 1:
        tables["labels"] = tape(TapeConfig())["labels"]
    bound = turnover_bound(tables)
    answer, totals = oracle(tables, config.groups)
    return Snapshot(width, tables, checksum(tables), answer, totals, bound)
