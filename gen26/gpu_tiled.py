"""Gen 26 tiled exact CUDA kernel (wide.cu) versus the Gen 25 multi-column kernel, VRAM-resident."""
import json, time, statistics, argparse, ctypes as c
import numpy as np
from wide_tools import kernel, tensors, random_q8, reference, ROOT
from gpu_wide import Wide, compile_module, ptr, check, cu, rt, dmalloc, h2d, P, S, I

class Tiled:
    def __init__(self, lut):
        self.mod, _ = compile_module((ROOT / 'gen26/wide.cu').read_bytes(), b'wide.cu')
        self.lut, self.fns = lut, {}
    def launch(self, MR, MC, w, x, y, n, nr, cols, stream=None, QB=0):
        key = (MR, MC, QB)
        if key not in self.fns:
            name = f'wide2_{MR}_{MC}_{QB}' if QB else f'wide_{MR}_{MC}'
            self.fns[key] = ptr(cu.cuModuleGetFunction, self.mod, name.encode())
        args = [P(w.value), P(x.value), P(y.value), P(self.lut.value), I(n), I(nr), I(cols)]
        params = (P * len(args))(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self.fns[key], -(-nr // (8 * MR)), -(-cols // (4 * MC)), 1, 256, 1, 1, 0, stream, params, None), str(key))

def timed(fn, reps=6):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); check(rt.cudaDeviceSynchronize()); ts.append(time.perf_counter() - t)
    return statistics.median(ts[1:]) * 1e3

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cols', type=int, nargs='+', default=[1, 4, 8, 16, 32, 64])
    a = ap.parse_args()
    lib = kernel(); old = Wide(); new = Tiled(old.lut)
    names = ['blk.13.ffn_up.weight', 'blk.13.ffn_down.weight']
    for name, w in {k: np.ascontiguousarray(v) for k, v in tensors(names).items()}.items():
        rows, n = w.shape[0], w.shape[1] // 66 * 256
        dw = dmalloc(w.nbytes); h2d(dw, w)
        for cols in a.cols:
            q = random_q8(cols, n, seed=cols + 1000, extremes=False); ref = reference(lib, w, q)
            dx = dmalloc(q.nbytes); h2d(dx, q); dy = dmalloc(4 * rows * cols)
            y = np.empty((cols, rows), np.float32); res = {}
            variants = [('gen25_32x8', lambda: old.launch(32, 8, dw, dx, dy, n, rows, cols))]
            for MR, MC in ((2, 8), (2, 4)):
                if 4 * MC > max(4, 2 * cols): continue
                variants.append((f'tile{MR}x{MC}', lambda MR=MR, MC=MC: new.launch(MR, MC, dw, dx, dy, n, rows, cols)))
            for MR, MC, QB in ((2, 8, 2), (2, 8, 1), (4, 8, 1), (4, 4, 2), (4, 16, 1), (8, 8, 1), (2, 4, 2)):
                if 4 * MC > max(4, 2 * cols): continue
                variants.append((f'v2_{MR}x{MC}q{QB}', lambda MR=MR, MC=MC, QB=QB: new.launch(MR, MC, dw, dx, dy, n, rows, cols, QB=QB)))
            for MR, MC in ():
                if 4 * MC > max(4, 2 * cols) and (MR, MC) != (1, 1): continue
                variants.append((f'tile{MR}x{MC}', lambda MR=MR, MC=MC: new.launch(MR, MC, dw, dx, dy, n, rows, cols)))
            for label, fn in variants:
                check(rt.cudaMemset(dy, 0, S(y.nbytes))); fn(); check(rt.cudaDeviceSynchronize(), label)
                check(rt.cudaMemcpy(P(y.ctypes.data), dy, S(y.nbytes), 2))
                if not np.array_equal(y.view('u4'), ref.view('u4')):
                    raise SystemExit(f'NOT EXACT {label} {name} cols={cols}: {(y.view("u4") != ref.view("u4")).sum()} values')
                res[label] = round(timed(fn), 3)
            best = min(res, key=res.get)
            print(json.dumps(dict(matrix=name, cols=cols, vram_pass_ms=res, best=best, best_ms=res[best],
                  ms_per_col=round(res[best] / cols, 4), pcie_ms_12GBps=round(w.nbytes / 12e6, 2), bit_exact=True)), flush=True)
            for d in (dx, dy): rt.cudaFree(d)
        rt.cudaFree(dw)

if __name__ == '__main__': main()
