"""Launch helpers for the exact GPU glue kernels (glue.cu)."""
import ctypes as c
import numpy as np
from gpu_wide import check, rt, cu, dmalloc, P, S, I, compile_module, ptr
from wide_tools import ROOT

F = c.c_float


class Glue:
    def __init__(self):
        self.mod, _ = compile_module((ROOT / 'gen26/glue.cu').read_bytes(), b'glue.cu')
        self.fns = {}
        self.attn_v2 = True      # attn2 (shared K/V tiles per KV head); False: the original attn

    def f(self, name):
        if name not in self.fns: self.fns[name] = ptr(cu.cuModuleGetFunction, self.mod, name.encode())
        return self.fns[name]

    def launch(self, name, grid, block, args, stream=None, shared=0):
        vals = [a if isinstance(a, (P, I, F, c.c_longlong)) else P(a.value) for a in args]
        prm = (P * len(vals))(*(c.addressof(v) for v in vals))
        g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        check(cu.cuLaunchKernel(self.f(name), g[0], g[1], g[2], block, 1, 1, shared, stream, prm, None), name)

    def q8_rows(self, X, W, mode, eps, n, cols, H, q8, xa, xd, xb, stream=None, act=None):
        self.launch('q8_rows', cols, 256, [X, W if W is not None else P(0), I(mode), F(eps), I(n), H, q8, xa, xd, xb,
                                           act if act is not None else P(0)], stream)

    def rope_kv(self, Q, Kn, Vn, cs, dst, cols, n_head, n_kv, hd, Kc, Vc, ctx, stream=None):
        self.launch('rope_kv', cols, 256, [Q, Kn, Vn, cs, dst, I(n_head), I(n_kv), I(hd), Kc, Vc, I(ctx)], stream)

    def attn(self, Q, Kc, Vc, rows, offs, cols, n_head, n_kv, hd, ctx, lpmax, scale, out, stream=None):
        G = n_head // n_kv
        if self.attn_v2 and hd % 32 == 0 and (hd // 2) % 2 == 0 and n_head % n_kv == 0 and G <= 32:   # attn2: shared K/V tiles
            shared = 32 * (hd + 2) * 2 + 32 * 34 * 2 + 32 * 4 + G * (hd + lpmax + lpmax // 8) * 4
            self.launch('attn2', cols * n_kv, 32 * G,
                        [Q, Kc, Vc, rows, offs, I(cols), I(n_head), I(n_kv), I(hd), I(ctx), I(lpmax), F(scale), out], stream, shared)
            return
        WPC = 4
        shared = WPC * (hd + lpmax + lpmax // 8) * 4
        self.launch('attn', -(-cols * n_head // WPC), 32 * WPC,
                    [Q, Kc, Vc, rows, offs, I(cols), I(n_head), I(n_kv), I(hd), I(ctx), I(lpmax), F(scale), out], stream, shared)

    def copy(self, dst, src, nbytes, stream=None):
        self.launch('copy_bytes', max(1, min(64, -(-nbytes // 4096))), 256, [dst, src, c.c_longlong(nbytes)], stream)

    def merge(self, Y, ld, src, cr, cols, stream=None):
        self.launch('merge_cols', (max(1, min(32, -(-cr // 256))), cols, 1), 256, [Y, I(ld), src, I(cr), I(cols)], stream)

    def add(self, X, Y, n, stream=None):
        self.launch('add_inplace', -(-n // 256), 256, [X, Y, I(n)], stream)


def up(arr, d=None):
    arr = np.ascontiguousarray(arr)
    d = d or dmalloc(max(arr.nbytes, 4))
    check(rt.cudaMemcpy(d, P(arr.ctypes.data), S(arr.nbytes), 1))
    return d


def down(d, shape, dtype):
    out = np.empty(shape, dtype)
    check(rt.cudaMemcpy(P(out.ctypes.data), d, S(out.nbytes), 2))
    return out
