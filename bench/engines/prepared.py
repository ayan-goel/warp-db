"""Own a CUDA query snapshot until its single-threaded caller closes it."""

import ctypes as c

from .native import Customers, Group, Lines, Orders, Revenue


class Prepared:
    def __init__(self, engine, kind, tables, tape, resident, compact=False, fast=False):
        lib = self.lib = engine.lib
        self.handle = c.c_void_p()
        self.kind = kind
        result = [c.c_bool, c.POINTER(c.c_void_p)]
        lib.prepare_turnover.argtypes = [c.c_void_p, *result]
        lib.prepare_orders.argtypes = [Customers, Orders, Lines, *result]
        lib.prepare_compact_scan.argtypes = [Lines, c.POINTER(c.c_void_p)]
        lib.prepare_scan.argtypes = [Lines, *result]
        lib.execute_prepared.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        lib.release_prepared.argtypes = [c.c_void_p]
        lib.release_prepared.restype = None

        lib.fast_scan.argtypes = lib.prepare_scan.argtypes
        lib.fast_orders.argtypes = lib.prepare_orders.argtypes
        lib.fast_tape.argtypes = lib.prepare_turnover.argtypes
        args = resident, c.byref(self.handle)
        if kind == "tape":
            rc = (lib.fast_tape if fast else lib.prepare_turnover)(tape.handle, *args)
        else:
            buyers, orders, lines = engine.views(kind, tables)
            if kind == "q3":
                rc = (lib.fast_orders if fast else lib.prepare_orders)(buyers, orders, lines, *args)
            elif compact:
                rc = lib.prepare_compact_scan(lines, c.byref(self.handle))
            else:
                rc = (lib.fast_scan if fast else lib.prepare_scan)(lines, *args)
        if rc != 0:
            raise RuntimeError(lib.warpdb_error().decode())

    def run(self):
        if not self.handle:
            raise RuntimeError("closed snapshot")
        if self.kind == "q6":
            output = c.c_int64()
        else:
            output = ((Group if self.kind == "tape" else Revenue) * 10)()
        count = self.lib.execute_prepared(self.handle, c.byref(output), c.sizeof(output))
        if count < 0:
            raise RuntimeError(self.lib.warpdb_error().decode())
        if self.kind == "q6":
            return [(output.value,)]
        if self.kind == "q3":
            return [(r.order_id, r.date, r.priority, r.revenue) for r in output[:count]]
        return [(r.portfolio, r.turnover, r.matches) for r in output[:count]]

    def close(self):
        if self.handle:
            self.lib.release_prepared(self.handle)
            self.handle = None
