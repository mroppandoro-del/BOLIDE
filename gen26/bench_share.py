"""CPU share kernel alone: one ffn_gate CPU share (20% rows) at 9 columns, threads x calls."""
import time, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from engine import Engine
from wide_tools import Prepared
e = Engine(threads=8)
w = e.t['blk.10.ffn_gate.weight'][2]
cr = int(w.shape[0] * 0.2) // 64 * 64
rng = np.random.default_rng(0)
X = rng.standard_normal((9, 8192)).astype(np.float32)
q = e.q8(X)
for cols in (2, 9, 13):
    prep = Prepared(q[:cols])
    y = np.empty((cols, cr), np.float32)
    for threads in (1, 8, 12):
        pool = ThreadPoolExecutor(threads)
        step = -(-cr // threads); step = -(-step // 4) * 4
        for rep in range(3):
            t0 = time.perf_counter()
            fs = [pool.submit(prep.run, e.lib, w, y, lo, min(cr, lo + step), cr) for lo in range(0, cr, step)]
            for f in fs: f.result()
            dt = time.perf_counter() - t0
        mb = cr * w.shape[1] / 1e6
        print(f'cols {cols} threads {threads}: {dt * 1e3:.2f} ms for {mb:.1f} MB -> {mb / 1e3 / dt:.2f} GB/s', flush=True)
