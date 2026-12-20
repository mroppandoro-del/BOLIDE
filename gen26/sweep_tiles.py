"""Pick the register tiling: time each variant on one 70B matrix, single and multi-thread."""
import sys, time, statistics, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from wide_tools import kernel, tensors, random_q8, Prepared, reference
lib = kernel()
name = sys.argv[1] if len(sys.argv) > 1 else 'blk.13.ffn_up.weight'
w = np.ascontiguousarray(tensors([name])[name])
rows, n = w.shape[0], w.shape[1] // 66 * 256
for threads in (1, 8):
    pool = ThreadPoolExecutor(threads)
    sub = rows if threads > 1 else 2048
    step = -(-sub // threads); step = -(-step // 12) * 12
    parts = [(lo, min(sub, lo + step)) for lo in range(0, sub, step)]
    for cols in (8, 32, 64):
        q = random_q8(cols, n, cols, extremes=False); ref = reference(lib, w[:sub], q); prep = Prepared(q)
        y = np.empty((cols, sub), np.float32); out = {}
        for v in range(7):
            ts = []
            for i in range(4):
                y.fill(np.nan); t = time.perf_counter()
                for f in [pool.submit(prep.run, lib, w, y, lo, hi, sub, v) for lo, hi in parts]: f.result()
                ts.append(time.perf_counter() - t)
                assert np.array_equal(y.view('u4'), ref.view('u4')), (v, cols)
            out[v] = round(statistics.median(ts[1:]) * 1e3 / cols, 3)
        # Integer work per column: rows*n/32 groups. Report giga group-ops/s per thread.
        print(json.dumps(dict(threads=threads, rows=sub, cols=cols, ms_per_col=out,
              best=min(out, key=out.get), ggroups_per_s_per_thread=round(sub * n / 32 / (min(out.values()) * 1e-3) / 1e9 / threads, 3))), flush=True)
