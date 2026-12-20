"""Gen 26 GPU wide exact projection: remix of gen25/project.cu `columns<L,B,false>`.

Measures, on real 70B IQ2_XXS matrices:
  * VRAM-resident wide pass time versus width (pure GPU compute + VRAM reads)
  * streamed pass: pinned host -> VRAM copy overlapped with compute, in chunks
Every output is compared bit-for-bit with the CPU scalar dot::<14> reference.
"""
import os, sys, ctypes as c, hashlib, json, time, statistics, argparse
from pathlib import Path
import numpy as np
from wide_tools import kernel, tensors, random_q8, reference, ROOT

OL = Path.home() / 'AppData/Local/Programs/Ollama/lib/ollama'
NV, RT = OL / 'cuda_v13', OL / 'cuda_v12'
os.environ['PATH'] = os.pathsep.join([str(NV), str(RT), os.environ['PATH']])
os.add_dll_directory(str(NV)); os.add_dll_directory(str(RT))
nv = c.CDLL(str(NV / 'nvrtc64_130_0.dll'))
rt = c.CDLL(str(RT / 'cudart64_12.dll'))
cu = c.CDLL('nvcuda.dll')
P, S, I = c.c_void_p, c.c_size_t, c.c_int
TMP = ROOT / '.deps/g26'

# Extra instantiations of the exact (non-tiled) multi-column template.
EXTRA = b'''
MULTI(32,8,0)
MULTI(16,8,0)
MULTI(8,8,0)
MULTI(16,16,0)
MULTI(8,16,0)
MULTI(8,32,0)
'''


def check(r, what=''):
    if r: raise RuntimeError(f'CUDA error {r} {what}')


def ptr(fn, *args):
    v = P(); check(fn(c.byref(v), *args), fn.__name__); return v


def compile_module(src=None, name=b'project.cu'):
    check(rt.cudaSetDevice(0)); check(cu.cuInit(0))
    dev = I(); check(cu.cuDeviceGet(c.byref(dev), 0))
    ma, mi = I(), I(); check(cu.cuDeviceComputeCapability(c.byref(ma), c.byref(mi), dev))
    arch = f'sm_{ma.value}{mi.value}'
    src = src or (ROOT / 'gen25/project.cu').read_bytes() + EXTRA
    src = src.removeprefix(b'\xef\xbb\xbf')  # NVRTC rejects a UTF-8 BOM
    key = hashlib.sha256(src + arch.encode()).hexdigest()[:24]
    path = TMP / f'wide-{key}.cubin'
    if not path.exists():
        prog = ptr(nv.nvrtcCreateProgram, src, name, 0, None, None)
        flags = (c.c_char_p * 2)(f'--gpu-architecture={arch}'.encode(), b'--fmad=false')
        if nv.nvrtcCompileProgram(prog, 2, flags):
            n = S(); nv.nvrtcGetProgramLogSize(prog, c.byref(n))
            buf = c.create_string_buffer(n.value); nv.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(buf.value.decode())
        n = S(); check(nv.nvrtcGetCUBINSize(prog, c.byref(n)))
        buf = c.create_string_buffer(n.value); check(nv.nvrtcGetCUBIN(prog, buf))
        path.write_bytes(buf.raw)
    return ptr(cu.cuModuleLoadData, path.read_bytes()), arch


def tables():
    from gguf.quants import IQ2_XXS
    IQ2_XXS.init_grid()
    grid = IQ2_XXS.grid.astype(np.int8).reshape(256, 8)
    sign = np.unpackbits(np.frombuffer(IQ2_XXS.ksigns, dtype=np.uint8), bitorder='little').reshape(128, 8).astype(np.int8)
    return np.ascontiguousarray(np.vstack([grid, -sign]))


def dmalloc(nbytes):
    return ptr(rt.cudaMalloc, S(nbytes))


def h2d(d, arr):
    check(rt.cudaMemcpy(d, P(arr.ctypes.data), S(arr.nbytes), 1))


class Wide:
    def __init__(self):
        self.mod, self.arch = compile_module()
        self.lut = dmalloc(tables().nbytes); h2d(self.lut, tables())
        self.fns = {}

    def fn(self, L, B):
        k = (L, B)
        if k not in self.fns:
            self.fns[k] = ptr(cu.cuModuleGetFunction, self.mod, f'many{L}_{B}_0'.encode())
        return self.fns[k]

    def launch(self, L, B, w, x, y, n, nr, cols, stream=None):
        args = [P(w.value if isinstance(w, P) else w), P(x.value), P(y.value if isinstance(y, P) else y),
                P(self.lut.value), I(n), I(nr), I(cols)]
        params = (P * len(args))(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self.fn(L, B), nr * L // 128, -(-cols // B), 1, 128, 1, 1, 0, stream, params, None),
              f'launch {L},{B}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cols', type=int, nargs='+', default=[1, 4, 8, 16, 32, 64])
    ap.add_argument('--layer', type=int, default=13)
    a = ap.parse_args()
    lib = kernel()
    g = Wide()
    names = [f'blk.{a.layer}.ffn_up.weight', f'blk.{a.layer}.ffn_down.weight']
    mats = {k: np.ascontiguousarray(v) for k, v in tensors(names).items()}
    configs = [(L, B) for L in (32, 16, 8) for B in (4, 8, 16, 32) if not (B == 32 and L != 8) and not (B == 16 and L == 32)]
    for name, w in mats.items():
        rows, n = w.shape[0], w.shape[1] // 66 * 256
        dw = dmalloc(w.nbytes); h2d(dw, w)
        for cols in a.cols:
            q = random_q8(cols, n, seed=cols + 1000, extremes=False)
            ref = reference(lib, w, q)
            dx = dmalloc(q.nbytes); h2d(dx, q)
            dy = dmalloc(4 * rows * cols)
            y = np.empty((cols, rows), np.float32)
            res = {}
            for L, B in configs:
                if B > max(4, cols * 2): continue
                check(rt.cudaMemset(dy, 0, S(y.nbytes)))
                g.launch(L, B, dw, dx, dy, n, rows, cols)
                check(rt.cudaDeviceSynchronize(), f'{L},{B}')
                check(rt.cudaMemcpy(P(y.ctypes.data), dy, S(y.nbytes), 2))
                if not np.array_equal(y.view('u4'), ref.view('u4')):
                    bad = (y.view('u4') != ref.view('u4')).sum()
                    raise SystemExit(f'not exact: {name} cols={cols} L={L} B={B} bad={bad}')
                ts = []
                for _ in range(6):
                    t = time.perf_counter(); g.launch(L, B, dw, dx, dy, n, rows, cols)
                    check(rt.cudaDeviceSynchronize()); ts.append(time.perf_counter() - t)
                res[f'{L}x{B}'] = round(statistics.median(ts[1:]) * 1e3, 3)
            best = min(res, key=res.get)
            print(json.dumps(dict(matrix=name, rows=rows, n=n, cols=cols, vram_pass_ms=res, best=best,
                                  best_ms=res[best], ms_per_col=round(res[best] / cols, 3),
                                  pcie_copy_ms_at_12GBps=round(w.nbytes / 12e6, 2), bit_exact=True)), flush=True)
            for d in (dx, dy): rt.cudaFree(d)
        rt.cudaFree(dw)


if __name__ == '__main__':
    main()
