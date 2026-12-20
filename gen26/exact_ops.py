"""BOLIDE engine ops that reproduce the llama.cpp 49bfdde CPU graph bit-for-bit.

numpy is used where IEEE elementwise semantics are enough (exact products, ordered adds);
the polynomial expf/SiLU go through Rust replicas in wide.dll (variant chosen by test_ops.py).
"""
import ctypes as c
import numpy as np
from wide_tools import kernel

_lib = kernel()
_lib.g_softmax_rows.argtypes = [c.c_int, c.c_size_t, c.c_size_t, c.c_void_p, c.c_float, c.c_void_p, c.c_size_t]
_lib.g_softmax_rows.restype = None
_lib.g_swiglu.argtypes = [c.c_int, c.c_size_t, c.c_void_p, c.c_void_p, c.c_void_p]
_lib.g_swiglu.restype = None
_crt = c.CDLL('ucrtbase.dll')
_crt.cosf.restype = c.c_float; _crt.cosf.argtypes = [c.c_float]
_crt.sinf.restype = c.c_float; _crt.sinf.argtypes = [c.c_float]
_crt.powf.restype = c.c_float; _crt.powf.argtypes = [c.c_float, c.c_float]
VARIANT = 0     # set by test_ops.py findings
ROPE_FMA = False


def rms_norm(x, eps):
    """x: (rows, n) f32. Sequential double sum of f32 squares, as ggml_compute_forward_rms_norm_f32."""
    x = np.ascontiguousarray(x, np.float32)
    sq = (x * x).astype(np.float64)
    s = np.add.accumulate(sq, axis=1)[:, -1]
    mean = (s / x.shape[1]).astype(np.float32)
    scale = (np.float32(1.0) / np.sqrt(mean + np.float32(eps))).astype(np.float32)
    return x * scale[:, None]


def softmax_rows(x, scale, mask=None):
    """x: (rows, n) f32 in place copy; mask additive f32 (rows, n) or None."""
    y = np.array(x, np.float32, order='C', copy=True)
    m = None if mask is None else np.ascontiguousarray(mask, np.float32)
    _lib.g_softmax_rows(VARIANT, y.shape[0], y.shape[1], y.ctypes.data, scale,
                        None if m is None else m.ctypes.data, 0 if m is None else m.shape[1])
    return y


def swiglu(x, g):
    x = np.ascontiguousarray(x, np.float32); g = np.ascontiguousarray(g, np.float32)
    y = np.empty_like(x)
    for r in range(x.shape[0]):
        _lib.g_swiglu(VARIANT, x.shape[1], y[r].ctypes.data, x[r].ctypes.data, g[r].ctypes.data)
    return y


_rope_cache = {}


def rope_cache(pos, n_dims, base, factors):
    key = (int(pos), n_dims, base)
    if key not in _rope_cache:
        theta_scale = _crt.powf(np.float32(base), np.float32(-2.0) / np.float32(n_dims))
        theta = np.float32(pos)
        cs = np.empty(n_dims, np.float32)
        for i0 in range(0, n_dims, 2):
            ff = np.float32(1.0) if factors is None else np.float32(factors[i0 // 2])
            t = np.float32(np.float32(1.0) * np.float32(theta / ff))
            cs[i0] = np.float32(_crt.cosf(t)) * np.float32(1.0)
            cs[i0 + 1] = np.float32(_crt.sinf(t)) * np.float32(1.0)
            theta = np.float32(theta * np.float32(theta_scale))
        _rope_cache[key] = cs
    return _rope_cache[key]


def _fma32(a, b, c_):
    # exact single-rounding fma for f32 via float64 is not always exact; only used when ROPE_FMA.
    return (a.astype(np.float64) * b.astype(np.float64) + c_.astype(np.float64)).astype(np.float32)


def rope_norm(x, positions, n_dims, base, factors):
    """x: (tokens, heads, head_dim) f32; GGML_ROPE_TYPE_NORMAL (adjacent pairs)."""
    out = np.array(x, np.float32, copy=True)
    for t, p in enumerate(positions):
        cs = rope_cache(p, n_dims, base, factors)
        cos, sin = cs[0::2], cs[1::2]
        x0, x1 = x[t, :, 0:n_dims:2], x[t, :, 1:n_dims:2]
        if ROPE_FMA:
            out[t, :, 0:n_dims:2] = _fma32(x0, cos, -(x1 * sin))
            out[t, :, 1:n_dims:2] = _fma32(x0, sin, (x1 * cos))
        else:
            out[t, :, 0:n_dims:2] = x0 * cos - x1 * sin
            out[t, :, 1:n_dims:2] = x0 * sin + x1 * cos
    return out


def dot_f16_order(prod):
    """Reduce exact f32 products like ggml_vec_dot_f16 (AVX: STEP 32, 4 accumulators of 8 lanes).
    prod: (..., n) f32 exact products of f16 values, n a multiple of 32 (zero padded). Returns f32."""
    n = prod.shape[-1]
    assert n % 32 == 0
    blk = prod.reshape(prod.shape[:-1] + (n // 32, 4, 8))
    acc = blk[..., 0, :, :].copy()
    for i in range(1, n // 32):
        acc = acc + blk[..., i, :, :]
    x0 = acc[..., 0, :] + acc[..., 2, :]
    x1 = acc[..., 1, :] + acc[..., 3, :]
    x0 = x0 + x1
    t0 = x0[..., 0:4] + x0[..., 4:8]
    return (t0[..., 0] + t0[..., 1]) + (t0[..., 2] + t0[..., 3])


def dot_tinyblas_order(prod):
    """Reduce exact f32 products like llamafile tinyBLAS<8, __m256> (used for F16 x F16 mul_mat on AVX2):
    one 8-lane accumulator over k in steps of 8, then hsum: (hi+lo), then (t0+t2)+(t1+t3)."""
    n = prod.shape[-1]
    assert n % 8 == 0
    blk = prod.reshape(prod.shape[:-1] + (n // 8, 8))
    acc = blk[..., 0, :].copy()
    for i in range(1, n // 8):
        acc = acc + blk[..., i, :]
    t = acc[..., 4:8] + acc[..., 0:4]
    return (t[..., 0] + t[..., 2]) + (t[..., 1] + t[..., 3])
