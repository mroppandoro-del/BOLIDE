"""Fused v4 (raw IQ2) vs v3 (decode + product): exactness and time per 60 MB matrix."""
import ctypes as c, numpy as np
from wide_tools import kernel, tensors, random_q8, reference
from gpu_v3 import V3, lane_major, timed
from gpu_wide import check, rt, dmalloc, h2d, ptr, cu, P, S, I
lib = kernel(); g = V3()
for name in ('blk.13.ffn_down.weight', 'blk.13.ffn_up.weight'):
    w = np.ascontiguousarray(tensors([name])[name]); rows, rb = w.shape; nb = rb // 66; blocks = rows * nb
    dw = dmalloc(w.nbytes); h2d(dw, w); wq, ws, wd = dmalloc(blocks * 256), dmalloc(blocks * 32), dmalloc(blocks * 4)
    dec = timed(lambda: g.decode(dw, wq, ws, wd, blocks))
    dec = timed(lambda: g.decode(dw, wq, ws, wd, blocks))
    for cols in (4, 9, 16):
        q = random_q8(cols, rb // 66 * 256, cols, extremes=False); ref = reference(lib, w, q)
        xa_h, xd_h = lane_major(q); xa, xd = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes); h2d(xa, xa_h); h2d(xd, xd_h)
        y = dmalloc(4 * rows * cols); out = np.empty((cols, rows), np.float32); res = {}
        cfg3 = (4, 8, 16) if cols <= 16 else (4, 8, 8)
        res['v3_dec+gemm'] = dec + timed(lambda: g.gemm(*cfg3, wq, ws, wd, xa, xd, y, nb, rows, cols))
        for MR, MC, RS, QB in ((4, 4, 32, 0), (4, 16, 32, 0), (4, 16, 32, 2), (4, 16, 32, 4), (2, 16, 32, 4), (4, 4, 32, 4), (2, 16, 32, 8)):
            if (MC > 4) == (cols <= 4): continue
            f = g.f(f'wide4_{MR}_{MC}_{RS}' if not QB else f'wide5_{MR}_{MC}_{RS}_{QB}')
            args = [P(dw.value), P(xa.value), P(xd.value), P(y.value), P(g.lut.value), I(nb), I(rows), I(cols), I(rows)]
            prm = (P * 9)(*(c.addressof(v) for v in args))
            launch = lambda f=f, prm=prm, MR=MR, MC=MC, RS=RS, QB=QB: check(cu.cuLaunchKernel(f, -(-rows // (RS * MR)), -(-cols // ((32 // RS) * MC)), 1, 256, 1, 1, 0, None, prm, None))
            check(rt.cudaMemset(y, 0, S(out.nbytes))); launch(); check(rt.cudaDeviceSynchronize())
            check(rt.cudaMemcpy(P(out.ctypes.data), y, S(out.nbytes), 2))
            assert np.array_equal(out.view('u4'), ref.view('u4')), ('v4 not exact', MR, MC, RS, cols)
            res[f'v{5 if QB else 4}_{MR}x{MC}q{QB}'] = timed(launch)
        best = min(res, key=res.get)
        print(f'{name:22s} cols={cols:2d} best={best:14s} {res[best]:6.2f} ms  v3={res["v3_dec+gemm"]:6.2f}  ' + ' '.join(f'{k}={v:.2f}' for k, v in res.items() if k[:2] in ('v4', 'v5')), flush=True)
        for d in (xa, xd, y): rt.cudaFree(d)
    for d in (dw, wq, ws, wd): rt.cudaFree(d)
