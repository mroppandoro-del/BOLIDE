"""iGPU IQ2 rows vs the exact CPU kernel: bit-exactness, throughput, and throughput while the CPU share runs."""
import time, threading, ctypes as c
import numpy as np
from engine import Engine
from wide_tools import Prepared
from igpu import IGpu
e = Engine(threads=12); lib = e.lib
ig = IGpu()
w = np.ascontiguousarray(e.t['blk.10.ffn_gate.weight'][2][:2880]); rows, rb = w.shape; nb = rb // 66
wbuf = ig.buffer(w, copy=True)
rng = np.random.default_rng(0)
for cols in (2, 9):
    q = e.q8((rng.standard_normal((cols, 8192)) * 2).astype(np.float32))
    ref = np.empty((cols, rows), np.float32); Prepared(q).run(lib, w, ref, 0, rows, rows)
    af = np.ascontiguousarray(q[:, :, 4:260].view(np.int8).astype(np.float32).reshape(cols, nb * 256))
    dyv = np.ascontiguousarray(q[:, :, 0:4].view(np.float32).reshape(cols, nb))
    abuf, dbuf = ig.buffer(af, copy=True), ig.buffer(dyv, copy=True)
    y = np.empty((cols, rows), np.float32); ybuf = ig.buffer(nbytes=y.nbytes)
    for local in (64, 256):
        ig.run(wbuf, nb, rows, abuf, dbuf, ybuf, rows, cols, local); ig.finish()
        t0 = time.perf_counter()
        for _ in range(5): ig.run(wbuf, nb, rows, abuf, dbuf, ybuf, rows, cols, local)
        ig.finish(); dt = (time.perf_counter() - t0) / 5
        ig.read(ybuf, y)
        ok = np.array_equal(y.view('u4'), ref.view('u4'))
        print(f'cols {cols} local {local}: {dt * 1e3:.2f} ms for {w.nbytes / 1e6:.1f} MB -> {w.nbytes / dt / 1e9:.2f} GB/s  exact {ok}', flush=True)
# concurrency: CPU share (pool) on another gate share while the iGPU runs
class Task(c.Structure):
    _fields_ = [('n', c.c_size_t), ('rows', c.c_size_t), ('p', c.c_void_p), ('row_bytes', c.c_size_t), ('y', c.c_void_p), ('ld', c.c_size_t), ('kind', c.c_int)]
lib.share_run.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p, c.c_int, c.c_size_t]
w2 = e.t['blk.11.ffn_up.weight'][2]; cr = 7680
prep = Prepared(q); y2 = np.empty((9, cr), np.float32)
tasks = (Task * 1)(Task(8192, cr, w2.ctypes.data, w2.shape[1], y2.ctypes.data, cr, 0))
run_cpu = lambda: lib.share_run(tasks, 1, 32, prep.act.ctypes.data, None, 9, prep.fixoff.ctypes.data, prep.fixpos.ctypes.data, 0, 16)
run_cpu()
t0 = time.perf_counter(); [run_cpu() for _ in range(10)]; tc = (time.perf_counter() - t0) / 10
print(f'CPU alone: {tc * 1e3:.2f} ms ({cr * 2112 / tc / 1e9:.2f} GB/s)', flush=True)
stop = False
def gpu_loop():
    n = 0
    while not stop: ig.run(wbuf, nb, rows, abuf, dbuf, ybuf, rows, 9, 16); ig.finish(); n += 1
    box.append(n)
box = []; th = threading.Thread(target=gpu_loop); t0 = time.perf_counter(); th.start()
time.sleep(0.3); t1 = time.perf_counter(); [run_cpu() for _ in range(10)]; tcg = (time.perf_counter() - t1) / 10
stop = True; th.join(); tt = time.perf_counter() - t0
print(f'CPU with iGPU busy: {tcg * 1e3:.2f} ms ({cr * 2112 / tcg / 1e9:.2f} GB/s); iGPU did {box[0]} runs in {tt:.2f} s ({box[0] * w.nbytes / tt / 1e9:.2f} GB/s)', flush=True)
