"""BOLIDE Gen 27 engine: exact, batch-invariant forward pass for Llama-family GGUFs (Llama 3.x, Qwen2.x) with K-quants.

forward(tokens, parents) evaluates new tokens after the committed prefix. parents[i] is the batch index of token i's
parent, -1 = the prefix, so a batch can be a chain or any tree. Every column equals a single-token decode of llama.cpp's
CPU backend (`ref`: 'old' = 49bfdde/MSVC, 'new' = b13602/clang; -fa off, f16 KV cache, --no-repack).

This module is the plain CPU path. It is slow (NumPy attention) and is the yardstick for the GPU path in gpu.py.
Weight products come from kwide.dll when it has been built, else from the reference DLL's own vec_dot, row by row.
"""
import ctypes as c, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import ops
from model import Model, ROOT
from scalar import DOT, GGML_ID, load, pack_q8k, quant_q8k

AS, QO = 320, 32
DLL = ROOT / '.deps/g27/kwide.dll'
P, Z, I = c.c_void_p, c.c_size_t, c.c_int


class Task(c.Structure): _fields_ = [('kind', I), ('n', Z), ('rows', Z), ('p', P), ('row_bytes', Z), ('y', P), ('ld', Z)]
class Group(c.Structure): _fields_ = [('seq', c.c_int32), ('ntasks', c.c_int32), ('tasks', P), ('act', P)]


def kwide():
    lib = c.CDLL(str(DLL))
    lib.kq_rows.argtypes = [I, I, Z, Z, P, P, Z, P, Z]; lib.kq_rows.restype = I
    lib.kq_run.argtypes = [P, Z, Z, P, Z, I, Z]; lib.kq_run.restype = None
    lib.pass_run.argtypes = [P, Z, P, P, Z, Z, I, Z, c.c_uint64]; lib.pass_run.restype = I; lib.pass_trace.restype = c.POINTER(c.c_uint64)
    return lib


def aligned(shape, dtype=np.uint8, align=64):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    raw = np.zeros(n + align, np.uint8); o = -raw.ctypes.data % align
    return raw[o:o + n].view(dtype).reshape(shape)


def act_layout(d, q, bs):
    """quant_q8k output for (cols, nb) -> the CPU kernels' [b][col][AS] block layout."""
    cols, nb = d.shape
    a = aligned((nb, cols, AS))
    a[..., 0:4] = np.ascontiguousarray(d.T)[..., None].view(np.uint8)
    a[..., QO:QO + 256] = q.transpose(1, 0, 2).view(np.uint8)
    a[..., QO + 256:QO + 288] = np.ascontiguousarray(bs.transpose(1, 0, 2).astype(np.int16)).view(np.uint8)
    return a


def layout_tree(parents, n_past):
    """-> positions, cache rows seen by each column (prefix, ancestors, itself)."""
    depth, chain = [], []
    for i, p in enumerate(parents):
        if not -1 <= p < i: raise ValueError(f'parent {p} of node {i} must come before it')
        depth.append(0 if p < 0 else depth[p] + 1); chain.append(([] if p < 0 else chain[p]) + [i])
    return [n_past + d for d in depth], [list(range(n_past)) + [n_past + j for j in ch] for ch in chain]


class Engine:
    def __init__(self, path, ref='new', ctx=1024, threads=8, products='auto'):
        assert ref in ('old', 'new')
        self.m, self.ref, self.fma, self.ctx, self.threads = Model(path), ref, int(ref == 'new'), ctx, threads
        m = self.m
        bad = {m.kind(n) for *_, n in m.order()} - {'Q4_K', 'Q5_K', 'Q6_K'}
        if bad: raise ValueError(f'no exact kernels for {bad} yet')
        use = products if products != 'auto' else ('kwide' if DLL.exists() else 'ggml')
        self.lib = kwide() if use == 'kwide' else None
        if use == 'ggml':                                  # needs the matching reference DLL in this process
            _, _, tr = load(ref); self.dot = {k: DOT(tr(GGML_ID[k]).contents.vec_dot) for k in ('Q4_K', 'Q5_K', 'Q6_K')}
            self.pool = ThreadPoolExecutor(threads)
        self.K = self.V = None                             # allocated by the CPU path only
        self.n_past, self._rope, self.gpu, self.trace = 0, {}, None, None

    def tr(self, name, x):
        if self.trace is not None: self.trace(name, np.array(x))
        return x

    def rope_cs(self, pos):
        for p in pos:
            if p not in self._rope: self._rope[p] = ops.rope_table(p, self.m.hd, self.m.base, self.m.rope_ff)
        return np.stack([self._rope[p] for p in pos])

    def mm(self, name, x):
        """x (cols, n) f32 -> (cols, rows): q8_K activations, exact K-quant rows."""
        kind, (n, rows), w = self.m.t[name]; cols = x.shape[0]
        d, q, bs = quant_q8k(x); y = np.empty((cols, rows), np.float32); w = np.asarray(w)
        if self.lib is not None:
            a = act_layout(d, q, bs)
            t = (Task * 1)(Task(GGML_ID[kind], n, rows, w.ctypes.data, w.shape[1], y.ctypes.data, rows))
            self.lib.kq_run(t, 1, 32, a.ctypes.data, cols, self.fma, self.threads)
            self._keep = (t, a)
            return y
        raw, f, base = pack_q8k(d, q, bs), self.dot[kind], w.ctypes.data
        def job(lo, hi):
            s = c.c_float()
            for i in range(cols):
                for r in range(lo, hi): f(n, c.addressof(s), 0, base + r * w.shape[1], 0, raw[i].ctypes.data, 0, 1); y[i, r] = s.value
        step = -(-rows // self.threads)
        for z in [self.pool.submit(job, lo, min(rows, lo + step)) for lo in range(0, rows, step)]: z.result()
        return y

    def forward(self, tokens, parents=None):
        parents = list(range(-1, len(tokens) - 1)) if parents is None else list(parents)
        if self.gpu is not None: return self.gpu.forward(tokens, parents)
        m, cols, P0, T = self.m, len(tokens), self.n_past, self.tr
        if P0 + cols > self.ctx: raise ValueError('context full')
        if self.K is None: self.K, self.V = (np.zeros((m.n_layer, self.ctx, m.n_kv, m.hd), np.float16) for _ in 'KV')
        pos, rows_of = layout_tree(parents, P0); cs = self.rope_cs(pos)
        x = T('embd', m.embed(tokens))
        for l in range(m.n_layer):
            pre = f'blk.{l}.'
            h = T(f'attn_norm-{l}', ops.rms_norm(x, m.eps) * m.vec(pre + 'attn_norm.weight'))
            out = {}
            for s, heads in (('q', m.n_head), ('k', m.n_kv), ('v', m.n_kv)):
                y = T(f'{s}_mm-{l}', self.mm(m.name(l, s), h)); b = m.maybe(pre + f'attn_{s}.bias')
                if b is not None: y = T(f'{s}_bias-{l}', y + b)
                y = y.reshape(cols, heads, m.hd)
                out[s] = y if s == 'v' else T(f'{s}_rope-{l}', ops.rope(y, cs, m.neox, self.fma))
            self.K[l][P0:P0 + cols], self.V[l][P0:P0 + cols] = out['k'], out['v']
            a = T(f'kqv-{l}', ops.attention(out['q'], self.K[l], self.V[l], rows_of, m.n_kv, self.ref))
            x = T(f'ffn_inp-{l}', x + T(f'o_mm-{l}', self.mm(m.name(l, 'o'), a)))
            h = T(f'ffn_norm-{l}', ops.rms_norm(x, m.eps) * m.vec(pre + 'ffn_norm.weight'))
            g, u = T(f'gate-{l}', self.mm(m.name(l, 'gate'), h)), T(f'up-{l}', self.mm(m.name(l, 'up'), h))
            x = T(f'l_out-{l}', x + T(f'down-{l}', self.mm(m.name(l, 'down'), T(f'swiglu-{l}', ops.swiglu(g, u)))))
        h = T('result_norm', ops.rms_norm(x, m.eps) * m.vec('output_norm.weight'))
        return T('result_output', self.mm(m.out_name, h))

    def commit(self, path):
        """Keep these batch columns (a root-to-leaf chain, in order) as committed tokens."""
        if self.gpu is not None: return self.gpu.commit(path)
        P0 = self.n_past; src = [P0 + b for b in path]; n = len(path)
        for A in (self.K, self.V): A[:, P0:P0 + n] = A[:, src]            # the right side is copied first
        self.n_past = P0 + n

    def rewind(self, n): self.n_past = n

    def enable_gpu(self, **kw):
        from gpu import GpuForward
        self.gpu = GpuForward(self, **kw); return self.gpu
