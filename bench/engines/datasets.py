"""Deterministic fixed-width inputs for the engine comparisons."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TapeConfig:
    rows: int = 1 << 20
    symbols: int = 65536
    groups: int = 4096
    fanout: int = 4
    selectivity: float = 0.5
    skew: float = 0.8
    duplication: float = 0.1
    seed: int = 42


def tape(config):
    c = config
    if min(c.rows, c.symbols, c.groups, c.fanout) < 1 or not all(
            0 <= p <= 1 for p in (c.selectivity, c.skew, c.duplication)):
        raise ValueError("expected positive counts and probabilities in [0, 1]")
    if c.rows > 2**31 - 1 or c.symbols * c.fanout > 2**31 - 1:
        raise ValueError("input exceeds the signed 32-bit row domain")
    rng = np.random.default_rng(c.seed)
    # A configurable fraction of orders land in the hottest 1% of symbols.
    # The remaining orders sample the whole universe, including that hot set.
    ids = rng.integers(0, c.symbols, c.rows, dtype=np.int32)
    hot = rng.random(c.rows) < c.skew
    ids[hot] = rng.integers(0, max(1, c.symbols // 100), hot.sum(), dtype=np.int32)
    timestamps = rng.integers(100, 110, c.rows, dtype=np.int64)
    timestamps[rng.random(c.rows) >= c.selectivity] += 10
    # Symbol-specific base prices give repeated trades correlated values.
    prices = rng.integers(1000, 200000, c.symbols, dtype=np.int64)[ids]
    prices += rng.integers(-50, 51, c.rows, dtype=np.int64)
    trades = dict(symbol_id=ids, ts=timestamps, price_ticks=prices,
                  qty=rng.integers(1, 1001, c.rows, dtype=np.int32))
    portfolios = rng.integers(0, c.groups, (c.symbols, c.fanout), dtype=np.int32)
    duplicates = rng.random((c.symbols, c.fanout - 1)) < c.duplication
    np.copyto(portfolios[:, 1:], portfolios[:, :1], where=duplicates)
    labels = dict(symbol_id=np.repeat(np.arange(c.symbols, dtype=np.int32), c.fanout),
                  portfolio_id=portfolios.ravel())
    return {"trades": trades, "labels": labels}


def commerce(rows, seed=42):
    if not 1 <= rows < 2**31:
        raise ValueError("line count must fit the dense row domain")
    rng = np.random.default_rng(seed)
    orders = max(1, rows // 4)
    customers = max(1, orders // 10)

    def integers(high, n, low=0):
        return rng.integers(low, high, n, dtype=np.int32)

    # Add shipping delays in days before encoding dates. Arithmetic on a
    # YYYYMMDD integer alone would create invalid month-end dates.
    days = np.arange(np.datetime64("1992-01-01"), np.datetime64("1999-01-01"))
    calendar = np.asarray([int(str(day).replace("-", "")) for day in days], dtype=np.int32)
    placed = integers(len(days) - 121, orders)
    parent = integers(orders, rows)
    shipped = placed[parent] + integers(122, rows, 1)
    qty = integers(51, rows, 1)
    return {
        "customers": dict(customer_id=np.arange(customers, dtype=np.int32),
                          segment=integers(5, customers)),
        "orders": dict(order_id=np.arange(orders, dtype=np.int32),
                       customer_id=integers(customers, orders), order_date=calendar[placed],
                       priority=integers(5, orders)),
        "lineitems": dict(order_id=parent, ship_date=calendar[shipped],
                          price_cents=qty * integers(200001, rows, 100),
                          discount_pct=integers(11, rows), quantity=qty),
    }


def checksum(tables):
    digest = hashlib.sha256()
    for name, columns in sorted(tables.items()):
        for key, array in sorted(columns.items()):
            digest.update(f"{name}.{key}/{array.dtype.str}/{array.size}/".encode())
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("tape", "commerce"))
    parser.add_argument("output", type=Path)
    for name, value in asdict(TapeConfig()).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    args = parser.parse_args()
    config = TapeConfig(**{k: getattr(args, k) for k in asdict(TapeConfig())})
    data = tape(config) if args.kind == "tape" else commerce(config.rows, config.seed)
    with args.output.open("xb") as f:
        np.savez(f, **{f"{table}.{key}": col for table, cols in data.items() for key, col in cols.items()})
    print(json.dumps({"kind": args.kind, "sha256": checksum(data)}))


if __name__ == "__main__":
    main()
