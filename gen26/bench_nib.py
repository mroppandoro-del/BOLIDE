"""NIB-format CPU kernel vs IQ2_XXS wide kernel: bit-exactness and speed on a real 70B matrix."""
import time, ctypes as c
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from engine import Engine
from wide_tools import Prepared
e = Engine(threads=12)
lib = e.lib
lib.iq2_to_nib.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p]; lib.iq2_to_nib.restype = c.c_int
lib.wide_nib_rows_v.argtypes = [c.c_int, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t]
lib.wide_nib_rows_v.restype = None
w = np.ascontiguousarray(e.t['blk.10.ffn_gate.weight'][2])
cr = int(w.shape[0] * 0.2) // 64 * 64; w = w[:cr]; nb = w.shape[1] // 66
t0 = time.perf_counter(); nib = np.empty((cr, nb * 138), np.uint8); bad = lib.iq2_to_nib(w.ctypes.data, cr, nb, nib.ctypes.data)
print('convert', round(time.perf_counter() - t0, 3), 's bad', bad, flush=True)
rng = np.random.default_rng(0)
pool = ThreadPoolExecutor(12)
for cols in (2, 9, 13):
    q = e.q8((rng.standard_normal((cols, 8192)) * 2).astype(np.float32))
    prep = Prepared(q)
    ref = np.empty((cols, cr), np.float32); prep.run(lib, w, ref, 0, cr, cr)
    for variant in range(5):
        y = np.empty((cols, cr), np.float32)
        def job(lo, hi):
            lib.wide_nib_rows_v(variant, nb * 256, hi - lo, nib.ctypes.data + lo * nib.strides[0], prep.act.ctypes.data, cols,
                                prep.fixoff.ctypes.data, prep.fixpos.ctypes.data, y.ctypes.data + 4 * lo, cr)
        step = -(-cr // 12); step = -(-step // 4) * 4
        for rep in range(3):
            t0 = time.perf_counter()
            for f in [pool.submit(job, lo, min(cr, lo + step)) for lo in range(0, cr, step)]: f.result()
            dt = time.perf_counter() - t0
        exact = np.array_equal(y.view('u4'), ref.view('u4'))
        t1 = time.perf_counter()
        for f in [pool.submit(prep.run, lib, w, ref, lo, min(cr, lo + step), cr) for lo in range(0, cr, step)]: f.result()
        dref = time.perf_counter() - t1
        print(f'cols {cols} variant {variant}: nib {dt * 1e3:.2f} ms  iq2 {dref * 1e3:.2f} ms  exact {exact}', flush=True)
