"""Single-thread CPU IQ2 kernel: cycles per (row, block) by variant and width."""
import time, ctypes as c
import numpy as np
from engine import Engine
from wide_tools import Prepared
e = Engine(threads=1); lib = e.lib
lib.wide_rows_v.argtypes = [c.c_int, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t]
w = np.ascontiguousarray(e.t['blk.10.ffn_gate.weight'][2][:1024]); rows, rb = w.shape; nb = rb // 66
rng = np.random.default_rng(0)
GHZ = 4.0
for cols in (1, 2, 9, 13):
    prep = Prepared(e.q8(rng.standard_normal((cols, 8192)).astype(np.float32)))
    y = np.empty((cols, rows), np.float32)
    out = []
    for v in range(7):
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            lib.wide_rows_v(v, nb * 256, rows, w.ctypes.data, prep.act.ctypes.data, cols, prep.fixoff.ctypes.data, prep.fixpos.ctypes.data, y.ctypes.data, rows)
            best = min(best, time.perf_counter() - t0)
        out.append(round(best * GHZ * 1e9 / (rows * nb), 0))
    print('cols', cols, 'cycles per row-block @4GHz by variant [4x2,2x4,2x5,3x3,1x8,2x6,4x3]:', out, flush=True)
