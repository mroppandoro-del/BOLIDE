"""Wide exact Q5_K CPU kernel (q5k_rows) vs stock GGML vec_dot on output.weight: exactness and speed."""
import time, ctypes as c
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from engine import Engine
e = Engine(threads=12); lib = e.lib
lib.q5k_rows.argtypes = [c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]; lib.q5k_rows.restype = None
kind, shape, w = e.t['output.weight']; n, rows = shape
pool = ThreadPoolExecutor(12)
for cols in (1, 2, 9, 13):
    X = (np.random.default_rng(cols).standard_normal((cols, n)) * 3).astype(np.float32)
    t0 = time.perf_counter(); ref = e.mm('output.weight', X); t_ref = time.perf_counter() - t0
    q = e.q8(X); y = np.empty((cols, rows), np.float32)
    step = -(-rows // 12); step = -(-step // 4) * 4
    def job(lo, hi): lib.q5k_rows(n, hi - lo, w.ctypes.data + lo * w.strides[0], q.ctypes.data, cols, y.ctypes.data + 4 * lo, rows)
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for f in [pool.submit(job, lo, min(rows, lo + step)) for lo in range(0, rows, step)]: f.result()
        best = min(best, time.perf_counter() - t0)
    eq = np.array_equal(y.view('u4'), ref.view('u4'))
    print(f'cols {cols:2d}: {"BIT-EXACT" if eq else "DIFFERS %d" % int((y != ref).sum())}  wide {best * 1e3:.1f} ms  stock {t_ref * 1e3:.1f} ms', flush=True)
