"""Load individual trades at exact fixed-point precision from Binance Vision."""

from datetime import date
from decimal import Decimal
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import duckdb
import numpy as np

from .datasets import checksum
from .market_archives import ARCHIVES

BASE = "https://data.binance.vision/data/spot/daily/trades"
DAYS = ("2024-01-11", "2024-01-14")
NOON = 43_200_000
SCALE = 10_000_000
# Lots per base token. Use the reciprocal factor for price, so every
# product has the same USDT scale without rounding either operand.
LOTS = dict(ADA=10, AVAX=100, BCH=1000, BNB=1000, BTC=100000, DOGE=1,
            DOT=100, ETH=10000, LINK=100, LTC=1000, SOL=100, XRP=10)


def archive(root, pair, day):
    name = f"{pair}-trades-{day}.zip"
    expected = ARCHIVES[name]
    path = root / name
    if not path.exists():
        root.mkdir(exist_ok=True, parents=True)
        with urlopen(f"{BASE}/{pair}/{name}", timeout=45) as src, path.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    # A revised archive changes the workload. Refuse it even if the current
    # upstream checksum also changed since the published comparison.
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"archive checksum mismatch for {name}")
    return path


def normalize(db, path, day, lots):
    start = (date.fromisoformat(day) - date(1970, 1, 1)).days * NOON * 2
    price_scale = SCALE // lots
    with TemporaryDirectory() as work, ZipFile(path) as z:
        csv = Path(work) / path.with_suffix(".csv").name
        if z.namelist() != [csv.name]:
            raise ValueError("expected one daily trade CSV")
        with z.open(csv.name) as src, csv.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        db.execute("""
            CREATE OR REPLACE TEMP TABLE raw AS
            SELECT id, price, qty, stamp FROM read_csv(?, header=false, auto_detect=false,
              columns={'id':'BIGINT','price':'DECIMAL(24,8)','qty':'DECIMAL(24,8)',
                       'quote':'VARCHAR','stamp':'BIGINT','maker':'BOOLEAN','best':'BOOLEAN'})
        """, [str(csv)])
    # Evaluate the exchange decimals before conversion. This independent
    # reference catches unit mistakes even if all three integer plans agree.
    n, ids, valid, total, matches = db.execute(f"""
        SELECT count(*), count(DISTINCT id), count(*) FILTER (WHERE
            stamp >= {start} AND stamp < {start + 2 * NOON} AND price > 0 AND qty > 0
            AND price * {price_scale} = trunc(price * {price_scale})
            AND qty * {lots} = trunc(qty * {lots})),
            sum(price * qty) FILTER (WHERE stamp >= {start + NOON}),
            count(*) FILTER (WHERE stamp >= {start + NOON}) FROM raw
    """).fetchone()
    if not matches or ids != n or valid != n:
        raise ValueError(f"unexpected IDs, units or day in {path.name}")
    values = db.execute(f"""
        SELECT stamp - {start} AS ts, (price * {price_scale})::BIGINT AS price_ticks,
               (qty * {lots})::INTEGER AS qty FROM raw ORDER BY id
    """).fetchnumpy()
    amount = Decimal(total) * SCALE
    if amount != int(amount):
        raise ValueError("fractional turnover after scaling")
    return values, [int(amount), matches]


def snapshot(root, day):
    blocks, expected, counts = [], [], {}
    with duckdb.connect(config={"threads": 1}) as db:
        for symbol, (token, lots) in enumerate(LOTS.items()):
            pair = token + "USDT"
            data, totals = normalize(db, archive(root, pair, day), day, lots)
            counts[pair] = len(data["ts"])
            data["symbol_id"] = np.full(counts[pair], symbol, dtype=np.int32)
            blocks.append(data)
            expected.append([symbol, *totals])
    trades = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    meta = dict(rows=sum(counts.values()), counts=counts, checksum=checksum({"trades": trades}),
                selected=sum(row[2] for row in expected), totals=expected)
    return trades, meta
