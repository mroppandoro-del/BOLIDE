"""ops.py against the GGML graph ops of both reference DLLs on small random tensors. No model, no GPU, a few seconds.

    python ops_check.py old
    python ops_check.py new
"""
import ctypes as c, sys
import numpy as np
import ops, scalar
from scalar import GGML_ID, load, random_blocks, unpack

P, I, F, Z, L = c.c_void_p, c.c_int, c.c_float, c.c_size_t, c.c_int64


class Init(c.Structure): _fields_ = [('mem_size', Z), ('mem_buffer', P), ('no_alloc', c.c_bool)]


class Ggml:
    """The few ggml calls needed to run one op."""
    def __init__(self, which, mb=64):
        self.base, self.cpu, _ = load(which)
        sig = dict(ggml_init=(P, Init), ggml_new_tensor_1d=(P, P, I, L), ggml_new_tensor_2d=(P, P, I, L, L),
                   ggml_new_tensor_3d=(P, P, I, L, L, L), ggml_get_data=(P, P), ggml_nbytes=(Z, P), ggml_new_graph=(P, P),
                   ggml_build_forward_expand=(None, P, P), ggml_rope_ext=(P, P, P, P, P, I, I, I, F, F, F, F, F, F),
                   ggml_rms_norm=(P, P, P, F), ggml_mul=(P, P, P, P), ggml_add=(P, P, P, P), ggml_swiglu_split=(P, P, P, P),
                   ggml_soft_max_ext=(P, P, P, P, F, F), ggml_mul_mat=(P, P, P, P), ggml_get_rows=(P, P, P, P),
                   ggml_free=(None, P))
        for k, v in sig.items():
            f = getattr(self.base, k); f.restype = v[0]; f.argtypes = list(v[1:]); setattr(self, k[5:], f)
        self.compute = self.cpu.ggml_graph_compute_with_ctx; self.compute.argtypes = [P, P, I]; self.compute.restype = I
        self.ctx = self.init(Init(mb << 20, None, False))

    def t(self, kind, arr, ne):
        x = getattr(self, f'new_tensor_{len(ne)}d')(self.ctx, {'I32': 26, **GGML_ID}[kind], *ne)
        arr = np.ascontiguousarray(arr); assert arr.nbytes == self.nbytes(x), (arr.nbytes, self.nbytes(x))
        c.memmove(self.get_data(x), arr.ctypes.data, arr.nbytes); return x

    def run(self, out, shape, threads=1):
        g = self.new_graph(self.ctx); self.build_forward_expand(g, out)
        assert self.compute(self.ctx, g, threads) == 0
        return np.frombuffer(bytes((c.c_uint8 * self.nbytes(out)).from_address(self.get_data(out))), np.float32).reshape(shape)


def dequant(kind, raw):
    """GGML's dequantize_row for the embedding lookup."""
    u = unpack(kind, raw)
    if kind in ('Q8_0', 'Q4_0'): y = u['q'].astype(np.float32) * u['d'][..., None]
    elif kind == 'Q6_K': y = (u['d'][..., None] * u['sc'].astype(np.float32))[..., None].repeat(16, -1).reshape(raw.shape[:-1] + (8, 32)) * (u['q'] - 32).astype(np.float32)
    else: y = (u['d'][..., None] * u['sc'].astype(np.float32))[..., None] * u['q'].astype(np.float32) - (u['dmin'][..., None] * u['mn'].astype(np.float32))[..., None]
    return y.reshape(raw.shape[0], -1)


def main(which):
    g, rng, bad = Ggml(which), np.random.default_rng(3), []
    def cmp(name, got, want, note=''):
        eq = np.array_equal(np.asarray(got, np.float32).view('u4'), want.view('u4')) if got.shape == want.shape else False
        print(f'{which} {name:34s} {"BIT-EXACT" if eq else "DIFFERS in %d of %d" % ((got.view("u4") != want.view("u4")).sum(), want.size)} {note}', flush=True)
        return eq
    # RoPE: Qwen2 (NEOX, base 1e6) and Llama 3 (NORM, base 5e5)
    for neox, base, hd, heads in ((True, 1e6, 128, 7), (True, 1e6, 64, 7), (False, 5e5, 128, 8)):
        x = rng.normal(size=(3, heads, hd)).astype(np.float32) * 3; pos = np.array([0, 17, 901], np.int32)
        r = g.run(g.rope_ext(g.ctx, g.t('F32', x, (hd, heads, 3)), g.t('I32', pos, (3,)), None, hd, 2 if neox else 0, 4096, base, 1.0, 0.0, 1.0, 32.0, 1.0), x.shape)
        cs = np.stack([ops.rope_table(p, hd, base) for p in pos])
        fl = [cmp(f'rope {"NEOX" if neox else "NORM"} hd={hd} fma={m}', ops.rope(x, cs, neox, m), r) for m in (0, 1)]
        if not fl[which == 'new']: bad.append('rope')
    # RMS norm followed by the weight multiply (the pair b13602 fuses), eps of Qwen2 and Llama 3
    for n, eps in ((3584, 1e-6), (3072, 1e-5), (896, 1e-6)):
        x = rng.normal(size=(2, n)).astype(np.float32); w = rng.random(n).astype(np.float32)
        r = g.run(g.mul(g.ctx, g.rms_norm(g.ctx, g.t('F32', x, (n, 2)), eps), g.t('F32', w, (n,))), x.shape)
        if not cmp(f'rms_norm*w n={n}', ops.rms_norm(x, eps) * w, r): bad.append('rms')
    # bias add (broadcast), SwiGLU
    x = rng.normal(size=(3, 512)).astype(np.float32) * 9; b = rng.normal(size=512).astype(np.float32)
    if not cmp('bias add', x + b, g.run(g.add(g.ctx, g.t('F32', x, (512, 3)), g.t('F32', b, (512,))), x.shape)): bad.append('add')
    x = rng.normal(size=(2, 18944)).astype(np.float32) * 6; u = rng.normal(size=(2, 18944)).astype(np.float32); x[0, :8] = [90, -90, 200, -200, 0, -0.0, 1e-30, 130]
    if not cmp('swiglu', ops.swiglu(x, u), g.run(g.swiglu_split(g.ctx, g.t('F32', x, (18944, 2)), g.t('F32', u, (18944, 2))), x.shape)): bad.append('swiglu')
    # softmax with a padded mask, f16 dot in both attention shapes
    x = rng.normal(size=(7, 256)).astype(np.float32) * 40; m = np.zeros((7, 256), np.float32); m[:, 77:] = -np.inf
    sc = np.float32(1) / np.sqrt(np.float32(128))
    if not cmp('softmax', ops.softmax(x, sc, m), g.run(g.soft_max_ext(g.ctx, g.t('F32', x, (256, 7)), g.t('F32', m, (256, 7)), float(sc), 0.0), x.shape)): bad.append('softmax')
    for n in (128, 64, 256):
        a = rng.normal(size=(5, n)).astype(np.float16); q = rng.normal(size=(1, n)).astype(np.float32)
        r = g.run(g.mul_mat(g.ctx, g.t('F16', a, (n, 5)), g.t('F32', q, (n, 1))), (1, 5))
        if not cmp(f'f16 mul_mat n={n}, one column', (ops.dot_f16_f32(a.astype(np.float32), q) if which == 'new' else ops.dot_f16(a.astype(np.float32), q.astype(np.float16).astype(np.float32)))[None], r): bad.append('f16')
    # embedding rows
    for kind in ('Q4_K', 'Q5_K', 'Q6_K', 'Q8_0', 'Q4_0'):
        n = 1024; w = random_blocks(kind, 3 * n // scalar.WEIGHTS[kind], rng).reshape(3, -1, scalar.BYTES[kind])
        r = g.run(g.get_rows(g.ctx, g.t(kind, w, (n, 3)), g.t('I32', np.array([2, 0], np.int32), (2,))), (2, n))
        if not cmp(f'get_rows {kind}', dequant(kind, w)[[2, 0]], r): bad.append('get_rows')
    print('ALL OPS MATCH' if not bad else f'MISMATCH: {bad}'); return len(bad)


if __name__ == '__main__': sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'old'))
