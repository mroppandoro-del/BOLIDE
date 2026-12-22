"""Exact per-layer CPU ops (everything except the weight matmuls) for Llama-family graphs, both reference builds.

REF 'old' = llama.cpp 49bfdde built by MSVC, 'new' = b13602 built by clang. The source of these ops is almost the
same; the compilers are not. clang fuses a*b+c in plain C into one FMA (-ffp-contract=on), MSVC does not:

  op                          old                              new
  RoPE rotate_pairs           round(x0*c) - round(x1*s)        fused, see `rope` (checked by ops_check.py)
  Q5_K summs                  round(dmin*sum) + summs          fma(dmin, sum, summs)
  Q6_K lanes                  (q-32) inside each lane          offset removed through bsums
  attention products          f16 x f16 (q and p rounded       f16 x f32, real FMAs, reduction (s0+s1)+(s2+s3) then
                              to f16), see `dot_f16`           (r0+r2)+(r1+r3), see `dot_f16_f32` (a source change)
  RMS norm, softmax, SwiGLU, add, q8_K: identical (intrinsics, or no a*b+c in f32)

Only NumPy is needed. The vector ops are written with exact FMAs and are slow; engine.py uses the Rust versions.
"""
import ctypes as c, os
import numpy as np
from scalar import fma32

_crt = c.CDLL('ucrtbase.dll' if os.name == 'nt' else 'libm.so.6')
for _n, _k in (('cosf', 1), ('sinf', 1), ('powf', 2)):
    _f = getattr(_crt, _n); _f.restype = c.c_float; _f.argtypes = [c.c_float] * _k
f32 = np.float32


def bits(u): return np.array(u, np.uint32).view(np.float32)[()]


def rms_scale(x, eps):
    """1/sqrt(mean + eps) with GGML's sequential double sum of f32 squares. x (rows, n)."""
    x = np.ascontiguousarray(x, np.float32)
    s = np.add.accumulate((x * x).astype(np.float64), axis=1)[:, -1]
    return (f32(1) / np.sqrt((s / x.shape[1]).astype(np.float32) + f32(eps))).astype(np.float32)


def rms_norm(x, eps): return np.asarray(x, np.float32) * rms_scale(x, eps)[:, None]


def rope_table(pos, hd, base, factors=None):
    """[cos0, sin0, cos1, sin1, ...] for one position (ggml_rope_cache_init: theta multiplied up step by step)."""
    scale = f32(_crt.powf(f32(base), f32(-2.0) / f32(hd)))
    theta, cs = f32(pos), np.empty(hd, np.float32)
    for i in range(hd // 2):
        t = theta if factors is None else f32(theta / f32(factors[i]))
        cs[2 * i], cs[2 * i + 1] = _crt.cosf(t), _crt.sinf(t)
        theta = f32(theta * scale)
    return cs


def rope(x, cs, neox, fma=0):
    """x (cols, heads, hd), cs (cols, hd). neox: pairs (i, i + hd/2) (Qwen2); else adjacent pairs (Llama GGUFs).
    fma=0: every product rounded. fma=1 (clang): a*b - c*d compiles to fma(a, b, -(c*d)), a*b + c*d to fma(a, b, c*d)."""
    hd = x.shape[-1]
    a, b = (slice(0, hd // 2), slice(hd // 2, hd)) if neox else (slice(0, hd, 2), slice(1, hd, 2))
    x0, x1, co, si = x[..., a], x[..., b], cs[:, None, 0::2], cs[:, None, 1::2]
    out = np.empty_like(x)
    if fma:
        out[..., a] = fma32(x0, co, -(x1 * si)); out[..., b] = fma32(x0, si, x1 * co)
    else:
        out[..., a] = x0 * co - x1 * si; out[..., b] = x0 * si + x1 * co
    return out


def expf(x):
    """ggml_v_expf, AVX2+FMA."""
    x = np.asarray(x, np.float32); r = bits(0x4b400000)
    z = fma32(x, bits(0x3fb8aa3b), r); n = z - r
    b = fma32(-n, bits(0x35bfbe8e), fma32(-n, bits(0x3f317200), x))
    e = (z.view(np.uint32) << np.uint32(23))
    k = (e + f32(1).view(np.uint32)).view(np.float32)
    u = b * b
    j = fma32(fma32(fma32(bits(0x3c072010), b, bits(0x3d2b9f17)), u, fma32(bits(0x3e2aaf33), b, bits(0x3efffedb))), u,
              bits(0x3f7ffff6) * b)
    y = fma32(j, k, k)
    g = np.where(n <= 0, np.uint32(0x82000000), np.uint32(0))
    s1 = (g + np.uint32(0x7f000000)).view(np.float32); s2 = (e - g).view(np.float32)
    an = np.abs(n)
    with np.errstate(all='ignore'):
        y = np.where(an > 126, fma32(s2, j, s2) * s1, y)
        return np.where(an > 192, s1 * s1, y).astype(np.float32)


def softmax(x, scale, mask=None):
    """x (rows, n), n a multiple of 8. Softmax with GGML's 8-lane chunk sums accumulated in double."""
    w = np.asarray(x, np.float32) * f32(scale)
    if mask is not None: w = w + mask
    y = expf(w - w.max(-1, keepdims=True))
    v = y.reshape(y.shape[0], -1, 8)
    ch = ((v[..., 0] + v[..., 4]) + (v[..., 2] + v[..., 6])) + ((v[..., 1] + v[..., 5]) + (v[..., 3] + v[..., 7]))
    s = (1.0 / np.add.accumulate(ch.astype(np.float64), axis=1)[:, -1]).astype(np.float32)
    return y * s[:, None]


def swiglu(gate, up):
    gate = np.asarray(gate, np.float32)
    return gate / (f32(1) + expf(f32(0) - gate)) * up


def dot_f16(a, b):
    """ggml_vec_dot_f16 (AVX2: 4 accumulators of 8 lanes) for f32 arrays holding exact f16 values; last dim % 32 == 0."""
    p = (a * b); p = p.reshape(p.shape[:-1] + (-1, 4, 8))
    s = np.add.accumulate(p, axis=-3)[..., -1, :, :]
    t = (s[..., 0, :] + s[..., 2, :]) + (s[..., 1, :] + s[..., 3, :])
    t = t[..., :4] + t[..., 4:]
    return (t[..., 0] + t[..., 1]) + (t[..., 2] + t[..., 3])


def dot_f16_f32(a, b):
    """ggml_vec_dot_f16_f32 of b13602 (AVX2): a holds f16 values, b plain f32; four 8-lane FMA accumulators."""
    a, b = np.broadcast_arrays(a, b)
    a = a.reshape(a.shape[:-1] + (-1, 4, 8)); b = b.reshape(a.shape)
    s = np.zeros(a.shape[:-3] + (4, 8), np.float32)
    for i in range(a.shape[-3]): s = fma32(a[..., i, :, :], b[..., i, :, :], s)
    t = (s[..., 0, :] + s[..., 1, :]) + (s[..., 2, :] + s[..., 3, :])
    t = t[..., :4] + t[..., 4:]
    return (t[..., 0] + t[..., 2]) + (t[..., 1] + t[..., 3])


def attention(q, K, V, rows_of, n_kv, ref='old'):
    """Single-token decode attention for every column. q (cols, heads, hd) after RoPE; K (ctx, n_kv, hd) f16;
    V (ctx, n_kv, hd) f16; rows_of[i] = cache rows column i attends to, in position order."""
    cols, H, hd = q.shape; g = H // n_kv
    out = np.empty((cols, H * hd), np.float32)
    new = ref == 'new'; dot = dot_f16_f32 if new else dot_f16
    scale = f32(1) / np.sqrt(f32(hd))
    for i, rows in enumerate(rows_of):
        L = len(rows); Lp = -(-L // 32) * 32
        k = np.zeros((Lp, n_kv, hd), np.float32); k[:L] = K[rows]
        v = np.zeros((Lp, n_kv, hd), np.float32); v[:L] = V[rows]
        qh = q[i] if new else q[i].astype(np.float16).astype(np.float32)
        kk = np.repeat(k.transpose(1, 0, 2), g, 0); vv = np.repeat(v.transpose(1, 2, 0), g, 0)      # [H][Lp][hd], [H][hd][Lp]
        s = dot(kk, qh[:, None, :])
        mask = np.zeros((1, Lp), np.float32); mask[:, L:] = -np.inf
        p = softmax(s, scale, mask)
        if not new: p = p.astype(np.float16).astype(np.float32)
        out[i] = dot(vv, p[:, None, :]).reshape(-1)
    return out
