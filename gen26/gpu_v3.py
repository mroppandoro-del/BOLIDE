"""Gen 26 v3: decode-once + sync-free exact wide kernel, VRAM-resident timing and exactness."""
import json, time, statistics, argparse, ctypes as c
import numpy as np
from wide_tools import kernel, tensors, random_q8, reference, ROOT
from gpu_wide import compile_module, ptr, check, cu, rt, dmalloc, h2d, tables, P, S, I


def lane_major(q):
    """q8_K [col][b][292] -> xa int32 [col][b][k][j] (bytes 4k..4k+3 of group j), xd f32 [col][b]."""
    cols, nb, _ = q.shape
    qs = np.ascontiguousarray(q[:, :, 4:260]).view(np.int32).reshape(cols, nb, 8, 8)  # [col][b][j][k]
    xa = np.ascontiguousarray(qs.transpose(0, 1, 3, 2))
    xd = np.ascontiguousarray(q[:, :, 0:4]).view(np.float32).reshape(cols, nb)
    return xa, np.ascontiguousarray(xd)


class V3:
    def __init__(self):
        self.mod, _ = compile_module((ROOT / 'gen26/wide.cu').read_bytes(), b'wide.cu')
        t = tables(); self.lut = dmalloc(t.nbytes); h2d(self.lut, t); self.fns = {}

    def f(self, name):
        if name not in self.fns: self.fns[name] = ptr(cu.cuModuleGetFunction, self.mod, name.encode())
        return self.fns[name]

    def decode(self, dw, wq, ws, wd, blocks, stream=None):
        args = [P(dw.value), P(wq.value), P(ws.value), P(wd.value), P(self.lut.value), I(blocks)]
        prm = (P * 6)(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self.f('iq2_decode'), -(-blocks * 64 // 256), 1, 1, 256, 1, 1, 0, stream, prm, None), 'decode')

    def gemm(self, MR, MC, RS, wq, ws, wd, xa, xd, y, nb, nr, cols, stream=None, ld=None):
        CS = 32 // RS
        args = [P(wq.value), P(ws.value), P(wd.value), P(xa.value), P(xd.value), P(y.value), I(nb), I(nr), I(cols), I(ld or nr)]
        prm = (P * 10)(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self.f(f'wide3_{MR}_{MC}_{RS}'), -(-nr // (RS * MR)), -(-cols // (CS * MC)), 1,
                                256, 1, 1, 0, stream, prm, None), f'gemm {MR},{MC},{RS}')


def timed(fn, reps=6):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); check(rt.cudaDeviceSynchronize()); ts.append(time.perf_counter() - t)
    return statistics.median(ts[1:]) * 1e3


CONFIGS = [(4, 8, 8), (2, 8, 8), (4, 4, 8), (4, 16, 16), (8, 8, 16), (4, 8, 16), (2, 16, 8), (8, 4, 8)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cols', type=int, nargs='+', default=[8, 16, 32, 64])
    a = ap.parse_args()
    lib = kernel(); g = V3()
    names = ['blk.13.ffn_up.weight', 'blk.13.ffn_down.weight']
    for name, w in {k: np.ascontiguousarray(v) for k, v in tensors(names).items()}.items():
        rows, n = w.shape[0], w.shape[1] // 66 * 256
        nb = n // 256; blocks = rows * nb
        dw = dmalloc(w.nbytes); h2d(dw, w)
        wq, ws, wd = dmalloc(blocks * 256), dmalloc(blocks * 32), dmalloc(blocks * 4)
        dec_ms = timed(lambda: g.decode(dw, wq, ws, wd, blocks))
        for cols in a.cols:
            q = random_q8(cols, n, seed=cols + 1000, extremes=False); ref = reference(lib, w, q)
            xa_h, xd_h = lane_major(q)
            xa, xd = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes); h2d(xa, xa_h); h2d(xd, xd_h)
            dy = dmalloc(4 * rows * cols); y = np.empty((cols, rows), np.float32); res = {}
            for MR, MC, RS in CONFIGS:
                if (32 // RS) * MC > max(8, 2 * cols): continue
                fn = lambda MR=MR, MC=MC, RS=RS: g.gemm(MR, MC, RS, wq, ws, wd, xa, xd, dy, nb, rows, cols)
                check(rt.cudaMemset(dy, 0, S(y.nbytes))); fn(); check(rt.cudaDeviceSynchronize())
                check(rt.cudaMemcpy(P(y.ctypes.data), dy, S(y.nbytes), 2))
                if not np.array_equal(y.view('u4'), ref.view('u4')):
                    raise SystemExit(f'NOT EXACT v3 {MR},{MC},{RS} {name} cols={cols}: {(y.view("u4") != ref.view("u4")).sum()}')
                res[f'{MR}x{MC}r{RS}'] = round(timed(fn), 3)
            best = min(res, key=res.get)
            print(json.dumps(dict(matrix=name, cols=cols, decode_ms=round(dec_ms, 3), gemm_ms=res, best=best,
                  pass_ms=round(dec_ms + res[best], 3), ms_per_col=round((dec_ms + res[best]) / cols, 4),
                  pcie_ms_12GBps=round(w.nbytes / 12e6, 2), bit_exact=True)), flush=True)
            for d in (xa, xd, dy): rt.cudaFree(d)
        for d in (dw, wq, ws, wd): rt.cudaFree(d)


if __name__ == '__main__': main()
