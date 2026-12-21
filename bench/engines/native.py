"""Checked bindings to WarpDB's compiled analytics plans."""

import ctypes as c
from pathlib import Path

import numpy as np


def view(name, fields):
    return type(name, (c.Structure,), {"_fields_": [("size", c.c_uint64)] +
                 [(key, c.c_void_p) for key in fields.split()]})


Customers = view("Customers", "segment")
Orders = view("Orders", "customer_id order_date priority")
Lines = view("Lines", "order_id ship_date price_cents discount_pct quantity")


class Columns(c.Structure):
    _fields_ = [("rows", c.c_uint64), ("symbol", c.c_void_p),
                ("ts", c.c_void_p), ("price", c.c_void_p), ("qty", c.c_void_p),
                ("labels", c.c_uint64), ("build", c.c_void_p), ("portfolio", c.c_void_p)]


class Revenue(c.Structure):
    _fields_ = [("order_id", c.c_int32), ("date", c.c_int32),
                ("priority", c.c_int32), ("revenue", c.c_int64)]


class Group(c.Structure):
    _fields_ = [("portfolio", c.c_int32), ("turnover", c.c_int64), ("matches", c.c_uint64)]


def checked(table, fields, wide=()):
    arrays = [table[key] for key in fields]
    for name, col in zip(fields, arrays):
        dtype = np.int64 if name in wide else np.int32
        if (col.dtype != dtype or col.ndim != 1 or not col.flags.c_contiguous or
                not col.flags.aligned or len(col) != len(arrays[0])):
            raise ValueError(f"invalid native input column {name}")
    return (len(arrays[0]), *(a.ctypes.data for a in arrays))


class RegisteredTape:
    def __init__(self, lib, tables, symbols, groups):
        trades = checked(tables["trades"], ["symbol_id", "ts", "price_ticks", "qty"], ("ts", "price_ticks"))
        labels = checked(tables["labels"], ["symbol_id", "portfolio_id"])
        self.lib = lib
        self.handle = lib.tape_bind(Columns(*trades, *labels), symbols, groups)
        if not self.handle:
            raise ValueError(lib.tape_error().decode())

    def run_buffer(self, limit, device, dense, combine=False):
        if not self.handle or not 1 <= limit <= 1 << 20:
            raise ValueError("invalid tape handle or limit")
        out = (Group * limit)()
        if combine and not dense:
            raise ValueError("label grouping requires the symbol plan")
        mode = 2 if combine else int(dense)
        count = self.lib.tape_run(self.handle, device, mode, out, limit)
        if count < 0:
            raise RuntimeError(self.lib.tape_error().decode())
        return out, count

    def run(self, limit=10, device=0, dense=True, combine=False):
        out, count = self.run_buffer(limit, device, dense, combine)
        return [(r.portfolio, r.turnover, r.matches) for r in out[:count]]

    def close(self):
        if self.handle:
            self.lib.tape_free(self.handle)
            self.handle = None


class Native:
    def __init__(self):
        lib = c.CDLL(str(Path("build/cuda-release/libwarpdb_analytics.so").resolve()))
        self.lib = lib
        lib.tape_bind.argtypes = [Columns, c.c_uint, c.c_uint]
        lib.tape_bind.restype = c.c_void_p
        lib.tape_run.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(Group), c.c_uint]
        lib.tape_free.argtypes = [c.c_void_p]
        lib.tape_free.restype = None
        lib.tape_error.restype = lib.warpdb_error.restype = c.c_char_p
        lib.warpdb_q3.argtypes = [Customers, Orders, Lines, c.POINTER(Revenue)]
        lib.warpdb_q6.argtypes = [Lines, c.POINTER(c.c_int64)]

    def bind_tape(self, tables, symbols, groups):
        return RegisteredTape(self.lib, tables, symbols, groups)

    @staticmethod
    def views(kind, tables):
        customers = orders = None
        def borrow(cls, table):
            return cls(*checked(tables[table], [k for k, _ in cls._fields_[1:]]))

        lines = borrow(Lines, "lineitems")
        if kind == "q3":
            customers = borrow(Customers, "customers")
            orders = borrow(Orders, "orders")
            # Indexed joins require implicit IDs to agree with the SQL keys.
            for name, key in (("orders", "order_id"), ("customers", "customer_id")):
                ids = tables[name][key]
                if not np.array_equal(ids, np.arange(len(ids), dtype=np.int32)):
                    raise ValueError("non-dense primary keys")
        elif kind != "q6":
            raise ValueError(kind)

        return customers, orders, lines

    def bind(self, kind, tables):
        customers, orders, lines = self.views(kind, tables)
        # Bind the host owner for the lifetime of the borrowed pointers.
        def execute(_owner=tables):
            if kind == "q6":
                value = c.c_int64()
                if self.lib.warpdb_q6(lines, c.byref(value)) != 1:
                    raise RuntimeError(self.lib.warpdb_error().decode())
                return [(value.value,)]
            output = (Revenue * 10)()
            count = self.lib.warpdb_q3(customers, orders, lines, output)
            if count < 0:
                raise RuntimeError(self.lib.warpdb_error().decode())
            return [(r.order_id, r.date, r.priority, r.revenue) for r in output[:count]]

        return execute
