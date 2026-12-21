"""Exact per-pair turnover and count, with bounded host ranking for every engine."""

import ctypes as c
from time import perf_counter_ns

import numpy as np

from .market_data import LOTS, NOON
from .native import Native

PAIR_COUNT = len(LOTS)
PLANS = ("WarpDB pinned", "WarpDB resident", "DuckDB full", "DuckDB partition",
         "DuckDB table", "cuDF full", "cuDF partition", "cuDF resident full", "cuDF resident partition")


def rank(rows):
    return sorted(rows, key=lambda row: (-row[1], row[0]))[:10]


def selected(data):
    mask = data["ts"] >= NOON
    return {k: v[mask] for k, v in data.items() if k != "ts"}


def duck(db, relation, name, full=False):
    # Materialized DuckDB tables can choose a perfect hash on small key
    # domains. Keep that plan alongside the zero-copy registered columns.
    where = f"WHERE ts >= {NOON}" if full else ""
    db.execute(f"""PREPARE {name} AS SELECT symbol_id, sum(price_ticks * qty), count(*)
                   FROM {relation} {where} GROUP BY symbol_id""")
    return lambda: db.execute(f"EXECUTE {name}").fetchall()


def gpu_groups(frame, full):
    batch = frame[frame.ts >= NOON] if full else frame
    import cudf
    values = cudf.DataFrame({"symbol_id": batch.symbol_id, "turnover": batch.price_ticks * batch.qty})
    groups = values.groupby("symbol_id", sort=False).turnover.agg(["sum", "count"])
    return groups.reset_index().to_numpy().tolist()


def bind(trades):
    ids = np.arange(PAIR_COUNT, dtype=np.int32)
    labels = dict(symbol_id=ids, portfolio_id=ids)
    return Native().bind_tape(dict(trades=trades, labels=labels), PAIR_COUNT, PAIR_COUNT)


def warp(stack, tape, resident, force_sort=False):
    lib = tape.lib
    create = lib.prepare_sorted_market if force_sort else lib.prepare_market
    create.argtypes = [c.c_void_p, c.c_bool, c.POINTER(c.c_void_p),
                                   c.POINTER(c.c_size_t), c.c_size_t]
    lib.execute_prepared.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
    lib.release_prepared.argtypes = [c.c_void_p]
    lib.release_prepared.restype = None
    handle, sizes = c.c_void_p(), (c.c_size_t * 2)()
    if create(tape.handle, resident, c.byref(handle), sizes, len(sizes)):
        raise RuntimeError(lib.warpdb_error().decode())
    stack.callback(lib.release_prepared, handle)
    buf = (c.c_uint64 * (2 * PAIR_COUNT))()

    def execute():
        if lib.execute_prepared(handle, buf, c.sizeof(buf)) != PAIR_COUNT:
            raise RuntimeError(lib.warpdb_error().decode())
        return [(i, buf[i], buf[i + PAIR_COUNT]) for i in range(PAIR_COUNT) if buf[i + PAIR_COUNT]]

    return execute, list(sizes)


def prepare(stack, db, trades):
    import cudf
    from cupy.cuda.runtime import deviceSynchronize

    costs, plans = {}, {}

    def setup(name, create):
        deviceSynchronize()
        start = perf_counter_ns()
        result = create()
        deviceSynchronize()
        costs[name] = (perf_counter_ns() - start) / 1e6
        return result

    tape = setup("Registration", lambda: bind(trades))
    stack.callback(tape.close)
    sizes = None
    for mode in ("WarpDB pinned", "WarpDB resident"):
        plans[mode], lengths = setup(mode, lambda: warp(stack, tape, mode.endswith("resident")))
        if sizes and lengths != sizes:
            raise ValueError("inconsistent packed image")
        sizes = lengths

    half = setup("Partition", lambda: selected(trades))
    for name, data in (("full", trades), ("partition", half)):
        relation = f"trades_{name}"
        db.register(relation, data)
        plans[f"DuckDB {name}"] = setup(f"DuckDB {name}", lambda: duck(db, relation, "q_" + name, name == "full"))
        plans[f"cuDF {name}"] = lambda d=data, f=name == "full": gpu_groups(cudf.DataFrame(d), f)
        label = f"cuDF resident {name}"
        frame = setup(label, lambda: cudf.DataFrame(data))
        plans[label] = lambda d=frame, f=name == "full": gpu_groups(d, f)

    def table():
        db.execute("CREATE TABLE afternoon AS SELECT * FROM trades_partition")
        return duck(db, "afternoon", "q_table")

    plans["DuckDB table"] = setup("DuckDB table", table)
    return plans, costs, sizes
