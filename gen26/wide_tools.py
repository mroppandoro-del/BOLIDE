"""Shared helpers for the Gen 26 wide exact kernel: loading, activation prep, reference."""
import sys, ctypes as c
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gen25'), str(ROOT / 'gen23'), str(ROOT / '.deps')]
from gguf.quants import IQ2_XXS

P, Z, I = c.c_void_p, c.c_size_t, c.c_int
DLL = ROOT / '.deps/g26/wide.dll'
MODEL = ROOT / '.deps/70b/Llama-3.3-70B-Instruct-IQ2_XXS.gguf'


def kernel():
    lib = c.CDLL(str(DLL))
    IQ2_XXS.init_grid()
    grid = np.ascontiguousarray(IQ2_XXS.grid.astype('i1'))
    lib.setup.argtypes = [P]
    lib.setup(grid.ctypes.data)
    lib._grid = grid
    lib.wide_rows.argtypes = [Z, Z, P, P, Z, P, P, P, Z]
    lib.wide_rows.restype = None
    lib.wide_rows_v.argtypes = [I, Z, Z, P, P, Z, P, P, P, Z]
    lib.wide_rows_v.restype = None
    lib.bench_rows.argtypes = [I, P, Z, Z, P, P, P]
    lib.bench_rows.restype = None
    lib.batch_rows.argtypes = [I, Z, Z, P, P, P, Z, Z, Z, Z]
    lib.batch_rows.restype = None
    return lib


def tensors(names, path=MODEL):
    """Memory-map IQ2_XXS tensors from the GGUF without loading the runtime."""
    from layout import inspect
    entries = []
    info = inspect(path, tensors=entries)
    out = {}
    for name, kind, shape, offset, size in entries:
        if name in names:
            assert kind == 'IQ2_XXS', (name, kind)
            n, rows = shape
            out[name] = np.memmap(path, dtype=np.uint8, mode='r', offset=info['header'] + offset,
                                  shape=(rows, n // 256 * 66))
    return out


def random_q8(cols, n, seed, extremes=True):
    """Valid q8_K bytes (292 per 256 values): f32 d, 256 int8 qs, 16 int16 bsums.
    IQ2 dot products ignore bsums. Includes -128 values to exercise the sign quirk."""
    rng = np.random.default_rng(seed)
    nb = n // 256
    q = np.zeros((cols, nb, 292), np.uint8)
    d = (rng.random((cols, nb)) * 0.02 + 1e-4).astype(np.float32)
    d *= np.where(rng.random((cols, nb)) < 0.5, -1, 1).astype(np.float32)
    q[:, :, 0:4] = d.view(np.uint8).reshape(cols, nb, 4)
    qs = np.clip(np.round(rng.normal(scale=45, size=(cols, nb, 256))), -127, 127).astype(np.int8)
    if extremes:
        pos = rng.integers(0, 256, size=(cols, nb))
        hit = rng.random((cols, nb)) < 0.6
        ci, bi = np.nonzero(hit)
        qs[ci, bi, pos[ci, bi]] = -128
        many = rng.random((cols, nb)) < 0.05
        ci, bi = np.nonzero(many)
        qs[ci, bi, :8] = -128
    q[:, :, 4:260] = qs.view(np.uint8)
    return q


AS, QO = 320, 32      # act block stride and qs offset (wide.rs AS / QO): 32-byte aligned qs loads


def aligned_act(nb, cols):
    """Zeroed uint8 array [nb][cols][AS] whose data starts on a 64-byte boundary."""
    raw = np.zeros(nb * cols * AS + 64, np.uint8)
    off = (-raw.ctypes.data) % 64
    return raw[off:off + nb * cols * AS].reshape(nb, cols, AS)


class Prepared:
    """Block-major biased activations plus the CSR list of -128 positions."""
    def __init__(self, q):
        cols, nb, _ = q.shape
        self.cols, self.nb = cols, nb
        a = aligned_act(nb, cols)                                    # [b][col][AS], 64-byte aligned
        a[:, :, 0:4] = q.transpose(1, 0, 2)[:, :, 0:4]
        a[:, :, QO:QO + 256] = q.transpose(1, 0, 2)[:, :, 4:260]
        a[:, :, QO + 256:QO + 288] = q.transpose(1, 0, 2)[:, :, 260:292]
        qs = a[:, :, QO:QO + 256].view(np.int8)
        if qs.min() > -128:                       # GGML's q8_K never emits -128; skip the scan
            self.fixoff = np.zeros(nb * cols + 1, np.uint32); self.fixpos = np.zeros(1, np.uint16)
            a[:, :, QO:QO + 256] ^= 0x80; self.act = a
            return
        hit = qs == -128
        counts = hit.sum(-1).reshape(-1)
        self.fixoff = np.zeros(nb * cols + 1, np.uint32)
        np.cumsum(counts, out=self.fixoff[1:])
        self.fixpos = np.nonzero(hit.reshape(nb * cols, 256))[1].astype(np.uint16)
        if self.fixpos.size == 0:
            self.fixpos = np.zeros(1, np.uint16)
        a[:, :, QO:QO + 256] ^= 0x80
        self.act = a

    def run(self, lib, w, y, lo, hi, ld, variant=None):
        n = w.shape[1] // 66 * 256
        if variant is not None:
            return lib.wide_rows_v(variant, n, hi - lo, w.ctypes.data + lo * w.strides[0], self.act.ctypes.data,
                                   self.cols, self.fixoff.ctypes.data, self.fixpos.ctypes.data, y.ctypes.data + 4 * lo, ld)
        lib.wide_rows(n, hi - lo, w.ctypes.data + lo * w.strides[0], self.act.ctypes.data, self.cols,
                      self.fixoff.ctypes.data, self.fixpos.ctypes.data, y.ctypes.data + 4 * lo, ld)


def reference(lib, w, q, mode=14):
    """Scalar dot::<M> per column: the verified single-token path."""
    rows, n = w.shape[0], w.shape[1] // 66 * 256
    cols = q.shape[0]
    y = np.empty((cols, rows), np.float32)
    wc = np.ascontiguousarray(w)
    for col in range(cols):
        qc = np.ascontiguousarray(q[col])
        lib.bench_rows(mode, None, n, rows, wc.ctypes.data, qc.ctypes.data, y[col].ctypes.data)
    return y
