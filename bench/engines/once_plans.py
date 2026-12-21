"""One use of borrowed, decoded full-day columns. No plan survives a call."""

from contextlib import ExitStack
import ctypes as c
from time import perf_counter_ns

from .market_data import NOON
from .market_plans import PAIR_COUNT, bind, gpu_groups, selected, warp
from .native import checked

PLANS = ("WarpDB CPU 4", "WarpDB CPU 1", "WarpDB GPU", "WarpDB histogram", "WarpDB sort",
         "DuckDB regular", "DuckDB narrow", "cuDF full", "cuDF filtered")


BULK = "WarpDB bulk"


def configure(lib):
    args = [c.c_uint64, *([c.c_void_p] * 5)]
    lib.warpdb_market_cpu.argtypes = [*args, c.c_uint]
    lib.warpdb_market_gpu.argtypes = args
    lib.warpdb_market_bulk.argtypes = args


def direct(lib, trades, threads=4):
    arrays = checked(trades, ("symbol_id", "ts", "price_ticks", "qty"), ("ts", "price_ticks"))
    buf = (c.c_uint64 * (2 * PAIR_COUNT))()
    if threads == -1:
        count = lib.warpdb_market_bulk(*arrays, buf)
    elif threads:
        count = lib.warpdb_market_cpu(*arrays, buf, threads)
    else:
        count = lib.warpdb_market_gpu(*arrays, buf)
    if count != PAIR_COUNT:
        raise ValueError("market scan failed")
    return [(i, buf[i], buf[i + count]) for i in range(count) if buf[i + count]]


def sql(narrow):
    # The twelve valid keys fit in an unsigned byte. Give DuckDB the
    # option of a perfect hash while retaining its unmodified SQL plan.
    key = "symbol_id::UTINYINT" if narrow else "symbol_id"
    return (f"SELECT {key}, sum(price_ticks * qty), count(*) FROM trades "
            f"WHERE ts >= {NOON} GROUP BY 1")


def query(db, data, narrow):
    db.register("trades", data)
    try:
        return db.execute(sql(narrow)).fetchall()
    finally:
        db.unregister("trades")


def packed(data, force_sort):
    with ExitStack() as stack:
        start = perf_counter_ns()
        tape = bind(data)
        stack.callback(tape.close)
        bound = perf_counter_ns()
        run, sizes = warp(stack, tape, False, force_sort)
        ready = perf_counter_ns()
        rows = run()
    return rows, dict(registration_ms=(bound-start)/1e6, preparation_ms=(ready-bound)/1e6, sizes=sizes)


def execute(label, db, lib, data):
    if label in ("WarpDB histogram", "WarpDB sort"):
        return packed(data, label == "WarpDB sort")
    if label in ("WarpDB CPU 4", "WarpDB CPU 1", "WarpDB GPU", BULK):
        threads = {"WarpDB CPU 4": 4, "WarpDB CPU 1": 1, "WarpDB GPU": 0, BULK: -1}
        return direct(lib, data, threads[label]), {}
    if label in ("DuckDB regular", "DuckDB narrow"):
        return query(db, data, label == "DuckDB narrow"), {}
    if label in ("cuDF full", "cuDF filtered"):
        import cudf
        full = label == "cuDF full"
        frame = cudf.DataFrame(data if full else selected(data))
        return gpu_groups(frame, full), {}
    raise ValueError(label)
