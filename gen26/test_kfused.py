"""Fused K-quant kernels (kfused_q2k / kfused_q4k) vs stock GGML vec_dot: exactness and time vs kdec+kwide."""
import ctypes as c, time
import numpy as np
from wide_tools import ROOT
from gpu_wide import compile_module, ptr, check, cu, rt, dmalloc, h2d, P, S, I
from gpu_v3 import lane_major
from engine import Engine

e = Engine(threads=8)
mod, _ = compile_module((ROOT / 'gen26/kquant.cu').read_bytes(), b'kquant.cu')
fn = lambda name: ptr(cu.cuModuleGetFunction, mod, name.encode())
SUF = {'Q2_K': 'q2k', 'Q4_K': 'q4k'}
names = ['blk.13.attn_v.weight'] + [k for k, v in e.t.items() if v[0] == 'Q2_K' and k.endswith('ffn_down.weight')][:1]
ok = True


def timed(f, n=20):
    f(); check(rt.cudaDeviceSynchronize())
    for _ in range(10): f()
    check(rt.cudaDeviceSynchronize()); t0 = time.perf_counter()
    for _ in range(n): f()
    check(rt.cudaDeviceSynchronize()); return (time.perf_counter() - t0) / n * 1e3


for name in names:
    kind, shape, w = e.t[name]; n, rows = shape
    rows_t = min(rows, 2112 if kind == 'Q2_K' else 1024)
    wt = np.ascontiguousarray(w[:rows_t]); nb = n // 256; blocks = rows_t * nb
    dw = dmalloc(wt.nbytes); h2d(dw, wt)
    kq, ks, km, kd = dmalloc(blocks * 256), dmalloc(blocks * 64), dmalloc(blocks * 64), dmalloc(blocks * 8)
    for cols in (1, 2, 4, 9, 13, 16):
        x = np.random.default_rng(cols).normal(size=(cols, n)).astype(np.float32); q = e.q8(x)
        ref = np.empty((cols, rows_t), np.float32)
        e.lib.vec_rows(e.dot[kind], n, rows_t, wt.ctypes.data, wt.shape[1], q.ctypes.data, nb * 292, cols, ref.ctypes.data, rows_t)
        xa_h, xd_h = lane_major(q); xb_h = np.ascontiguousarray(np.ascontiguousarray(q[:, :, 260:292]).view(np.int16).astype(np.int32))
        xa, xd, xb = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes), dmalloc(xb_h.nbytes); h2d(xa, xa_h); h2d(xd, xd_h); h2d(xb, xb_h)
        dy = dmalloc(4 * rows_t * cols)
        MR, MC = 2, min(cols, 16)
        a1 = [P(dw.value), P(xa.value), P(xd.value), P(xb.value), P(dy.value), I(nb), I(rows_t), I(cols), I(rows_t)]
        p1 = (P * 9)(*(c.addressof(v) for v in a1)); f1 = fn(f'kfused_{SUF[kind]}_{MR}_{MC}')
        fused = lambda: check(cu.cuLaunchKernel(f1, -(-rows_t // (32 * MR)), -(-cols // MC), 1, 256, 1, 1, 0, None, p1, None))
        check(rt.cudaMemset(dy, 0, S(4 * rows_t * cols))); fused(); check(rt.cudaDeviceSynchronize(), name)
        y = np.empty((cols, rows_t), np.float32); check(rt.cudaMemcpy(P(y.ctypes.data), dy, S(y.nbytes), 2))
        eq = np.array_equal(y.view('u4'), ref.view('u4')); ok &= eq
        a2 = [P(dw.value), P(kq.value), P(ks.value), P(km.value), P(kd.value), I(blocks)]; p2 = (P * 6)(*(c.addressof(v) for v in a2))
        a3 = [P(kq.value), P(ks.value), P(km.value), P(kd.value), P(xa.value), P(xd.value), P(xb.value), P(dy.value), I(nb), I(rows_t), I(cols), I(rows_t)]
        p3 = (P * 12)(*(c.addressof(v) for v in a3))
        f2, f3 = fn('kdec_' + SUF[kind]), fn('kwide_' + SUF[kind])
        old = lambda: (check(cu.cuLaunchKernel(f2, -(-blocks * 64 // 256), 1, 1, 256, 1, 1, 0, None, p2, None)),
                       check(cu.cuLaunchKernel(f3, -(-rows_t // 16), -(-cols // 16), 1, 256, 1, 1, 0, None, p3, None)))
        print(f'{name:24s} {kind} cols={cols:2d} {"BIT-EXACT" if eq else "DIFFERS"}  fused {timed(fused):.3f} ms  dec+kwide {timed(old):.3f} ms  ({wt.nbytes / 1e6:.1f} MB)', flush=True)
        for d in (xa, xd, xb, dy): rt.cudaFree(d)
print('ALL EXACT' if ok else 'MISMATCHES')
