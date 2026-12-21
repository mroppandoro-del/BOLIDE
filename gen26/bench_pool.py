"""Rust worker pool (share_run) vs Python thread pool for one CPU-share group: exactness and time."""
import time, ctypes as c
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from engine import Engine
from wide_tools import Prepared
class Task(c.Structure):
    _fields_ = [('n', c.c_size_t), ('rows', c.c_size_t), ('p', c.c_void_p), ('row_bytes', c.c_size_t), ('y', c.c_void_p), ('ld', c.c_size_t), ('kind', c.c_int)]
e = Engine(threads=12); lib = e.lib
lib.share_run.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p, c.c_int, c.c_size_t]
lib.share_run.restype = None
names = ['blk.10.ffn_gate.weight', 'blk.10.ffn_up.weight']
rng = np.random.default_rng(0)
pool = ThreadPoolExecutor(12)
for cols in (2, 9, 13):
    q = e.q8(rng.standard_normal((cols, 8192)).astype(np.float32)); prep = Prepared(q)
    ws = [e.t[nm][2] for nm in names]; cr = int(ws[0].shape[0] * 0.25) // 64 * 64
    ys = [np.empty((cols, cr), np.float32) for _ in ws]; refs = [np.empty((cols, cr), np.float32) for _ in ws]
    step = -(-cr // 12); step = -(-step // 4) * 4
    t0 = time.perf_counter()
    for _ in range(5):
        fs = [pool.submit(prep.run, lib, w, r, lo, min(cr, lo + step), cr) for w, r in zip(ws, refs) for lo in range(0, cr, step)]
        for f in fs: f.result()
    tp = (time.perf_counter() - t0) / 5
    import sys
    for threads, chunk, variant in [tuple(int(v) for v in sys.argv[1:4])]:
        tasks = (Task * len(ws))(*[Task(8192, cr, w.ctypes.data, w.shape[1], y.ctypes.data, cr, 0) for w, y in zip(ws, ys)])
        lib.share_run(tasks, len(ws), chunk, prep.act.ctypes.data, q.ctypes.data, cols, prep.fixoff.ctypes.data, prep.fixpos.ctypes.data, variant, threads)
        t0 = time.perf_counter()
        for _ in range(5):
            lib.share_run(tasks, len(ws), chunk, prep.act.ctypes.data, q.ctypes.data, cols, prep.fixoff.ctypes.data, prep.fixpos.ctypes.data, variant, threads)
        tr = (time.perf_counter() - t0) / 5
        ok = all(np.array_equal(y.view('u4'), r.view('u4')) for y, r in zip(ys, refs))
        mb = 2 * cr * ws[0].shape[1] / 1e6
        print(f'cols {cols:2d} {mb:.0f} MB: python pool {tp * 1e3:.2f} ms ({mb / tp / 1e3:.2f} GB/s) | rust t{threads} c{chunk} v{variant} {tr * 1e3:.2f} ms ({mb / tr / 1e3:.2f} GB/s) exact {ok}', flush=True)
        break   # the pool's thread count is fixed at first use
