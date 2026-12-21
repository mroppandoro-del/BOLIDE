"""Fused IQ2 tiles at tree widths (exact-checked): time per real 70B matrix."""
import ctypes as c, sys, numpy as np
from wide_tools import kernel, tensors, random_q8, reference
from gpu_v3 import V3, lane_major, timed
from gpu_wide import check, rt, dmalloc, h2d, cu, P, S, I
lib = kernel(); g = V3()
CFG = [('wide5', 4, 16, 32, 2), ('wide5', 4, 9, 32, 2), ('wide5', 2, 9, 32, 4), ('wide5', 2, 9, 32, 2), ('wide5', 4, 9, 32, 4),
       ('wide5L', 4, 9, 32, 2), ('wide5L', 2, 9, 32, 4), ('wide5L', 2, 9, 32, 2)]
CFG13 = [('wide5', 4, 16, 32, 2), ('wide5', 4, 13, 32, 2), ('wide5', 2, 13, 32, 4), ('wide5L', 4, 13, 32, 2), ('wide5L', 2, 13, 32, 4)]
import time as _t
for name in ("blk.13.ffn_up.weight", "blk.13.ffn_down.weight"):
    w = np.ascontiguousarray(tensors([name])[name])[:7552]; rows, rb = w.shape; nb = rb // 66
    if 'down' in name: w = np.ascontiguousarray(tensors([name])[name])[:2112]; rows = w.shape[0]
    dw = dmalloc(w.nbytes); h2d(dw, w)
    for cols, cfgs in ((9, CFG), (13, CFG13)):
        q = random_q8(cols, nb * 256, cols, extremes=False); ref = reference(lib, w, q)
        xa_h, xd_h = lane_major(q); xa, xd = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes); h2d(xa, xa_h); h2d(xd, xd_h)
        y = dmalloc(4 * rows * cols); out = np.empty((cols, rows), np.float32); res = {}
        for kn, MR, MC, RS, QB in cfgs + cfgs[:1]:
            f = g.f(f'{kn}_{MR}_{MC}_{RS}_{QB}')
            args = [P(dw.value), P(xa.value), P(xd.value), P(y.value), P(g.lut.value), I(nb), I(rows), I(cols), I(rows)]
            prm = (P * 9)(*(c.addressof(v) for v in args))
            launch = lambda f=f, prm=prm, MR=MR, MC=MC, RS=RS: check(cu.cuLaunchKernel(f, -(-rows // (RS * MR)), -(-cols // ((32 // RS) * MC)), 1, 256, 1, 1, 0, None, prm, None))
            check(rt.cudaMemset(y, 0, S(out.nbytes))); launch(); check(rt.cudaDeviceSynchronize())
            check(rt.cudaMemcpy(P(out.ctypes.data), y, S(out.nbytes), 2))
            assert np.array_equal(out.view('u4'), ref.view('u4')), ('not exact', kn, MR, MC, cols)
            for _ in range(30): launch()
            check(rt.cudaDeviceSynchronize())
            res[f'{kn}_{MR}x{MC}q{QB}'] = timed(launch)
        print(f'{name:22s} rows={rows} cols={cols} ' + ' '.join(f'{k}={v:.3f}' for k, v in sorted(res.items(), key=lambda kv: kv[1])), flush=True)
        for d in (xa, xd, y): rt.cudaFree(d)
