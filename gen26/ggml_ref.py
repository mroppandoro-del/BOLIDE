"""Reference harness: run single ops through the vendored GGML (llama-cpp-python 0.3.18 build)."""
import os, ctypes as c
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / '.deps/ggufcpu/llama_cpp/lib'
os.add_dll_directory(str(LIB))
base = c.CDLL(str(LIB / 'ggml-base.dll'))
cpu = c.CDLL(str(LIB / 'ggml-cpu.dll'))
P, I, F, Z, L = c.c_void_p, c.c_int, c.c_float, c.c_size_t, c.c_int64


class Init(c.Structure):
    _fields_ = [('mem_size', Z), ('mem_buffer', P), ('no_alloc', c.c_bool)]


def fn(lib, name, res, *args):
    f = getattr(lib, name); f.restype = res; f.argtypes = list(args); return f


ggml_init = fn(base, 'ggml_init', P, Init)
ggml_free = fn(base, 'ggml_free', None, P)
new1 = fn(base, 'ggml_new_tensor_1d', P, P, I, L)
new2 = fn(base, 'ggml_new_tensor_2d', P, P, I, L, L)
new3 = fn(base, 'ggml_new_tensor_3d', P, P, I, L, L, L)
data = fn(base, 'ggml_get_data', P, P)
nbytes = fn(base, 'ggml_nbytes', Z, P)
soft_max_ext = fn(base, 'ggml_soft_max_ext', P, P, P, P, F, F)
rms_norm = fn(base, 'ggml_rms_norm', P, P, P, F)
swiglu_split = fn(base, 'ggml_swiglu_split', P, P, P, P)
rope_ext = fn(base, 'ggml_rope_ext', P, P, P, P, P, I, I, I, F, F, F, F, F, F)
mul_mat = fn(base, 'ggml_mul_mat', P, P, P, P)
get_rows = fn(base, 'ggml_get_rows', P, P, P, P)
new_graph = fn(base, 'ggml_new_graph', P, P)
expand = fn(base, 'ggml_build_forward_expand', None, P, P)
compute = fn(cpu, 'ggml_graph_compute_with_ctx', I, P, P, I)
cpu.ggml_cpu_init()

T = dict(f32=0, f16=1, i32=26, q2_k=10, q4_k=12, q5_k=13, iq2_xxs=16)


class Graph:
    def __init__(self, mb=512):
        self.ctx = ggml_init(Init(mb << 20, None, False))

    def tensor(self, kind, shape, arr=None):
        t = {1: new1, 2: new2, 3: new3}[len(shape)](self.ctx, T[kind], *shape)
        if arr is not None:
            arr = np.ascontiguousarray(arr)
            assert arr.nbytes == nbytes(t), (arr.nbytes, nbytes(t))
            c.memmove(data(t), arr.ctypes.data, arr.nbytes)
        return t

    def run(self, out, threads=4, dtype=np.float32, shape=None):
        g = new_graph(self.ctx); expand(g, out)
        if compute(self.ctx, g, threads): raise RuntimeError('ggml compute failed')
        n = nbytes(out)
        buf = (c.c_uint8 * n).from_address(data(out))
        return np.frombuffer(bytes(buf), dtype=dtype).reshape(shape) if shape else np.frombuffer(bytes(buf), dtype=dtype)

    def close(self):
        ggml_free(self.ctx)
