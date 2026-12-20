"""Exactness of the CUDA K-quant kernels (kquant.cu) against stock GGML vec_dot on real 70B tensors."""
import ctypes as c, sys
import numpy as np
from wide_tools import kernel, ROOT
from gpu_wide import compile_module, ptr, check, cu, rt, dmalloc, h2d, P, S, I
from gpu_v3 import lane_major
import ggml_ref as R
from engine import Engine, Traits

BS = {'Q2_K': 84, 'Q4_K': 144, 'Q5_K': 176}
SUF = {'Q2_K': 'q2k', 'Q4_K': 'q4k', 'Q5_K': 'q5k'}


def main():
    e = Engine(threads=8)
    mod, _ = compile_module((ROOT / 'gen26/kquant.cu').read_bytes(), b'kquant.cu')
    fn = lambda name: ptr(cu.cuModuleGetFunction, mod, name.encode())
    names = ['blk.13.attn_v.weight', 'output.weight']
    names += [k for k, v in e.t.items() if v[0] == 'Q2_K' and k.endswith('ffn_down.weight')][:1]
    ok = True
    for name in names:
        kind, shape, w = e.t[name]
        n, rows = shape
        rows_t = min(rows, 4096)
        wt = np.ascontiguousarray(w[:rows_t]); nb = n // 256; blocks = rows_t * nb
        for cols in (1, 3, 8, 16):
            x = np.random.default_rng(cols).normal(size=(cols, n)).astype(np.float32)
            q = e.q8(x)
            ref = np.empty((cols, rows_t), np.float32)
            e.lib.vec_rows(e.dot[kind], n, rows_t, wt.ctypes.data, wt.shape[1], q.ctypes.data, nb * 292, cols, ref.ctypes.data, rows_t)
            dw = dmalloc(wt.nbytes); h2d(dw, wt)
            kq, ks, km, kd = dmalloc(blocks * 256), dmalloc(blocks * 64), dmalloc(blocks * 64), dmalloc(blocks * 8)
            args = [P(dw.value), P(kq.value), P(ks.value), P(km.value), P(kd.value), I(blocks)]
            prm = (P * 6)(*(c.addressof(v) for v in args))
            check(cu.cuLaunchKernel(fn('kdec_' + SUF[kind]), -(-blocks * 64 // 256), 1, 1, 256, 1, 1, 0, None, prm, None))
            xa_h, xd_h = lane_major(q)
            xb_h = np.ascontiguousarray(q[:, :, 260:292]).view(np.int16).astype(np.int32)
            xa, xd, xb = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes), dmalloc(xb_h.nbytes)
            h2d(xa, xa_h); h2d(xd, xd_h); h2d(xb, np.ascontiguousarray(xb_h))
            dy = dmalloc(4 * rows_t * cols)
            args = [P(kq.value), P(ks.value), P(km.value), P(kd.value), P(xa.value), P(xd.value), P(xb.value), P(dy.value),
                    I(nb), I(rows_t), I(cols), I(rows_t)]
            prm = (P * 12)(*(c.addressof(v) for v in args))
            check(cu.cuLaunchKernel(fn('kwide_' + SUF[kind]), -(-rows_t // 16), -(-cols // 16), 1, 256, 1, 1, 0, None, prm, None))
            check(rt.cudaDeviceSynchronize(), name)
            y = np.empty((cols, rows_t), np.float32)
            check(rt.cudaMemcpy(P(y.ctypes.data), dy, S(y.nbytes), 2))
            eq = np.array_equal(y.view('u4'), ref.view('u4'))
            ok &= eq
            bad = int((y.view('u4') != ref.view('u4')).sum())
            print(f'{name:26s} {kind} cols={cols:2d}: {"BIT-EXACT" if eq else f"{bad} differ, max|diff| {np.max(np.abs(y - ref)):.3g}"}', flush=True)
            for d in (dw, kq, ks, km, kd, xa, xd, xb, dy): rt.cudaFree(d)
    print('ALL EXACT' if ok else 'MISMATCHES')


if __name__ == '__main__':
    main()
