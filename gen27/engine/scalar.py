"""The exact scalar arithmetic of GGML's AVX2 dot products, written out in NumPy.

This file is the specification the CUDA (kq.cu) and Rust (kwide.rs) kernels must follow bit for bit. It was derived
from ggml/src/ggml-cpu/arch/x86/quants.c at two llama.cpp versions:

  old = 49bfdde   (llama-cpp-python 0.3.18 in .deps/ggufcpu, the Gen 26 reference)
  new = b13602    (.deps/llamacpp-b13602, the Gen 27 speed baseline)

Q2_K, Q4_K, Q8_0 and Q4_0 are the same in both. Two are not:

**Q5_K**: `summs += dmin * sum` is plain C. The old DLL (MSVC) rounds the product first; the new one (clang, default
-ffp-contract=on) fuses it into one FMA.

**Q6_K**: `old` removes the +32 offset inside each 32-bit lane
(lane k of group g sees sum (q-32)*a over bytes 4k..4k+3), `new` removes it through bsums, so lane k loses
32*(sc[2k]*bsum[2k] + sc[2k+1]*bsum[2k+1]). The total over the 8 lanes is equal, the lanes are not, and every lane is
rounded separately, so the last bits of the float result differ. Every kernel therefore takes a reference flag (0 = old, 1 = new).

`python scalar.py old` and `python scalar.py new` (separate processes: both DLL sets use the same names) check all of
it against the DLLs on random blocks (no model, no GPU, about two seconds).
"""
import ctypes as c, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BYTES = {'Q2_K': 84, 'Q4_K': 144, 'Q5_K': 176, 'Q6_K': 210, 'IQ2_XXS': 66, 'Q8_0': 34, 'Q4_0': 18}
WEIGHTS = {'Q2_K': 256, 'Q4_K': 256, 'Q5_K': 256, 'Q6_K': 256, 'IQ2_XXS': 256, 'Q8_0': 32, 'Q4_0': 32}
GGML_ID = {'F32': 0, 'F16': 1, 'Q4_0': 2, 'Q8_0': 8, 'Q2_K': 10, 'Q4_K': 12, 'Q5_K': 13, 'Q6_K': 14, 'Q8_K': 15, 'IQ2_XXS': 16}


def fma32(a, b, x):
    """Correctly rounded f32 a*b+x: the product is exact in f64, the sum is rounded to odd before the cast."""
    p = np.asarray(a, np.float32).astype(np.float64) * np.asarray(b, np.float32).astype(np.float64)
    x = np.asarray(x, np.float32).astype(np.float64)
    p, x = np.broadcast_arrays(p, x)
    with np.errstate(invalid='ignore'):
        s = p + x
        bb = s - p
        err = np.nan_to_num((p - (s - bb)) + (x - bb), nan=0.0)      # infinities need no correction
    even = (s.view(np.uint64) if s.ndim else np.atleast_1d(s).view(np.uint64)) & np.uint64(1) == 0
    fix = (err != 0) & even.reshape(s.shape)
    s = np.where(fix, np.nextafter(s, np.where(err > 0, np.inf, -np.inf)), s)
    return s.astype(np.float32)


def f16(b): return np.ascontiguousarray(b).view(np.float16)[..., 0].astype(np.float32)


def hsum8(a):
    """hsum_float_8: ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))"""
    return ((a[..., 0] + a[..., 4]) + (a[..., 2] + a[..., 6])) + ((a[..., 1] + a[..., 5]) + (a[..., 3] + a[..., 7]))


def scales_k4(s):
    """12 bytes -> 8 six-bit scales, 8 six-bit mins (get_scale_min_k4)."""
    s = s.astype(np.int32)
    sc = np.concatenate([s[..., 0:4] & 63, (s[..., 8:12] & 15) | ((s[..., 0:4] >> 6) << 4)], -1)
    mn = np.concatenate([s[..., 4:8] & 63, (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)], -1)
    return sc, mn


def unpack(kind, x):
    """x [..., block bytes] u8 -> dict: q [..., g, 32] ints (g = 8 groups of 32, value order), scales, mins, d, dmin."""
    if kind in ('Q4_K', 'Q5_K'):
        sc, mn = scales_k4(x[..., 4:16])
        qs = x[..., (16 if kind == 'Q4_K' else 48):].astype(np.int32).reshape(x.shape[:-1] + (4, 32))
        q = np.stack([qs & 15, qs >> 4], -2).reshape(x.shape[:-1] + (8, 32))
        if kind == 'Q5_K':
            qh = x[..., 16:48].astype(np.int32)[..., None, :]
            q = q + (((qh >> np.arange(8)[:, None]) & 1) << 4)
        return dict(q=q, sc=sc, mn=mn, d=f16(x[..., 0:2]), dmin=f16(x[..., 2:4]))
    if kind == 'Q6_K':
        ql = x[..., 0:128].astype(np.int32).reshape(x.shape[:-1] + (2, 2, 32))      # [n][lo/hi chunk][32]
        qh = x[..., 128:192].astype(np.int32).reshape(x.shape[:-1] + (2, 1, 32))
        shift = np.array([0, 2, 4, 6])[:, None]
        low = np.concatenate([ql & 15, ql >> 4], -2)                                # groups 4n+0..3
        q = (low | (((qh >> shift) & 3) << 4)).reshape(x.shape[:-1] + (8, 32))
        return dict(q=q, sc=x[..., 192:208].astype(np.int8).astype(np.int32), d=f16(x[..., 208:210]))
    if kind == 'Q8_0':
        return dict(q=x[..., 2:34].astype(np.int8).astype(np.int32), d=f16(x[..., 0:2]))
    if kind == 'Q4_0':
        b = x[..., 2:18].astype(np.int32)
        return dict(q=np.concatenate([b & 15, b >> 4], -1) - 8, d=f16(x[..., 0:2]))
    raise KeyError(kind)


def quant_q8k(x):
    """quantize_row_q8_K_ref. x [..., 256*nb] f32 -> (d f32 [..., nb], qs int8 [..., nb, 256], bsums int32 [..., nb, 16])"""
    x = np.asarray(x, np.float32).reshape(x.shape[:-1] + (-1, 256))
    i = np.argmax(np.abs(x), -1)                                    # first index of the largest |x|
    mx = np.take_along_axis(x, i[..., None], -1)[..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        isc = np.float32(-127.0) / mx
        q = np.minimum(127, np.rint(isc[..., None] * x))            # nearest_int: round half to even
        d = np.float32(1.0) / isc
    zero = mx == 0
    q = np.where(zero[..., None], 0, q).astype(np.int8); d = np.where(zero, np.float32(0), d).astype(np.float32)
    return d, q, q.astype(np.int32).reshape(q.shape[:-1] + (16, 16)).sum(-1)


def pack_q8k(d, q, bs):
    out = np.zeros(d.shape + (292,), np.uint8)
    out[..., 0:4] = d[..., None].view(np.uint8); out[..., 4:260] = q.view(np.uint8)
    out[..., 260:292] = np.ascontiguousarray(bs.astype(np.int16)).view(np.uint8)
    return out


def quant_q80(x):
    """quantize_row_q8_0 (AVX2): d = max/127 stored as f16, values rounded half to even with 127/max."""
    x = np.asarray(x, np.float32).reshape(x.shape[:-1] + (-1, 32))
    m = np.abs(x).max(-1)
    d = (m / np.float32(127.0)).astype(np.float16)
    with np.errstate(divide='ignore'): inv = np.where(m != 0, np.float32(127.0) / m, np.float32(0)).astype(np.float32)
    return d, np.rint(x * inv[..., None]).astype(np.int8)


def pack_q80(d, q):
    out = np.zeros(d.shape + (34,), np.uint8)
    out[..., 0:2] = d[..., None].view(np.uint8); out[..., 2:34] = q.view(np.uint8)
    return out


def lanes4(p): return p.reshape(p.shape[:-1] + (8, 4)).sum(-1)     # 32 products -> 8 int32 lanes (bytes 4k..4k+3)


def vec_dot(kind, w, act, ref='old'):
    """w [nb, block] u8, act from quant_q8k / quant_q80 for one column -> f32, as ggml_vec_dot_<kind> on AVX2."""
    u = unpack(kind, w)
    acc = np.zeros(8, np.float32)
    if kind in ('Q8_0', 'Q4_0'):
        d, a = act
        for b in range(w.shape[0]):
            dd = u['d'][b] * d[b].astype(np.float32)
            acc = fma32(dd, lanes4(u['q'][b] * a[b].astype(np.int32)).astype(np.float32), acc)
        return hsum8(acc)
    d, a, bs = act
    accm, summs = np.zeros(4, np.float32), np.float32(0)
    for b in range(w.shape[0]):
        ab = a[b].astype(np.int32).reshape(8, 32)
        if kind == 'Q6_K':
            s2 = u['sc'][b]                                          # 16 signed scales, one per 16 values
            per = np.repeat(s2.reshape(8, 2), 4, 1)                  # [g][lane]: lanes 0..3 first half, 4..7 second
            if ref == 'old': lane = (lanes4((u['q'][b] - 32) * ab) * per).sum(0)
            else:
                m = s2 * bs[b]
                lane = (lanes4(u['q'][b] * ab) * per).sum(0) - 32 * (m[0::2] + m[1::2])
            acc = fma32(d[b] * u['d'][b], lane.astype(np.float32), acc)
            continue
        lane = (lanes4(u['q'][b] * ab) * u['sc'][b][:, None]).sum(0)
        dm = -d[b] * u['dmin'][b]
        s32 = bs[b][0::2] + bs[b][1::2]
        mp = u['mn'][b] * s32; mp = mp[0::2] + mp[1::2]              # 4 int32 lanes
        if kind == 'Q4_K': accm = fma32(dm, mp.astype(np.float32), accm)
        elif ref == 'old': summs = np.float32(summs + np.float32(dm * np.float32(int(mp.sum()))))
        else: summs = np.float32(fma32(dm, np.float32(int(mp.sum())), summs))
        acc = fma32(d[b] * u['d'][b], lane.astype(np.float32), acc)
    if kind == 'Q4_K': return hsum8(acc) + ((accm[0] + accm[2]) + (accm[1] + accm[3]))
    if kind == 'Q5_K': return hsum8(acc) + summs
    return hsum8(acc)


# ---- check against the DLLs ---------------------------------------------------------------------------------------
class Traits(c.Structure):
    _fields_ = [('from_float', c.c_void_p), ('vec_dot', c.c_void_p), ('vec_dot_type', c.c_int), ('nrows', c.c_int64)]


def load(which):
    import os
    if which == 'old' and os.name != 'nt': raise SystemExit('the 49bfdde reference is the Windows (MSVC) build; no other platform has it')
    d = ROOT / ('.deps/ggufcpu/llama_cpp/lib' if which == 'old' else '.deps/llamacpp-b13602/bin')
    pre, ext = ('', '.dll') if os.name == 'nt' else ('lib', '.so')
    if os.name == 'nt': os.add_dll_directory(str(d))
    base = (c.WinDLL if os.name == 'nt' else c.CDLL)(str(d / f'{pre}ggml-base{ext}'), winmode=0x1100)
    cpu = c.CDLL(str(d / f'{pre}ggml-cpu{"" if which == "old" else "-haswell"}{ext}'), winmode=0x1100)
    cpu.ggml_cpu_init()
    f = cpu.ggml_get_type_traits_cpu; f.restype = c.POINTER(Traits); f.argtypes = [c.c_int]
    return base, cpu, f


DOT = c.CFUNCTYPE(None, c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int)
FROM = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)


def random_blocks(kind, n, rng):
    w = rng.integers(0, 256, size=(n, BYTES[kind]), dtype=np.uint8)
    d = (rng.random(n) * 0.01 + 1e-4).astype(np.float16)
    at = {'Q4_K': [0, 2], 'Q5_K': [0, 2], 'Q6_K': [208], 'Q8_0': [0], 'Q4_0': [0]}[kind]
    for o in at: w[:, o:o + 2] = (d * (1 + o)).astype(np.float16)[:, None].view(np.uint8)
    if kind == 'Q8_0': w[:, 2:][w[:, 2:] == 128] = 129               # the Q8_0 quantizer never emits -128
    return w


def main():
    rng, bad = np.random.default_rng(1), 0
    for which in sys.argv[1:2] or ('old',):
        _, _, tr = load(which)
        q8k = FROM(tr(15).contents.from_float); q80 = FROM(tr(8).contents.from_float)
        x = np.concatenate([rng.normal(size=1024), rng.normal(size=1024) * 1e-3, rng.standard_cauchy(1024)]).astype(np.float32)
        buf = np.zeros((x.size // 256, 292), np.uint8); q8k(x.ctypes.data, buf.ctypes.data, x.size)
        ok = np.array_equal(buf, pack_q8k(*quant_q8k(x))); bad += not ok; print(which, 'quantize q8_K', 'BIT-EXACT' if ok else 'DIFFERS')
        buf = np.zeros((x.size // 32, 34), np.uint8); q80(x.ctypes.data, buf.ctypes.data, x.size)
        ok = np.array_equal(buf, pack_q80(*quant_q80(x))); bad += not ok; print(which, 'quantize q8_0', 'BIT-EXACT' if ok else 'DIFFERS')
        for kind in ('Q4_K', 'Q5_K', 'Q6_K', 'Q8_0', 'Q4_0'):
            t = tr(GGML_ID[kind]).contents; dot = DOT(t.vec_dot); n = 2048; res = {}
            assert t.vec_dot_type == (8 if WEIGHTS[kind] == 32 else 15)
            for conv in (('old', 'new') if kind in ('Q5_K', 'Q6_K') else ('any',)):
                r2, same, N = np.random.default_rng(5), 0, 40
                for _ in range(N):
                    w = random_blocks(kind, n // WEIGHTS[kind], r2); v = (r2.normal(size=n) * 2).astype(np.float32)
                    act = quant_q80(v) if WEIGHTS[kind] == 32 else quant_q8k(v)
                    raw = pack_q80(*act) if WEIGHTS[kind] == 32 else pack_q8k(*act)
                    s = np.zeros(1, np.float32); dot(n, s.ctypes.data, 0, w.ctypes.data, 0, raw.ctypes.data, 0, 1)
                    same += int(np.float32(vec_dot(kind, w, act, conv)).tobytes() == s.tobytes())
                res[conv] = f'{same}/{N}'
            want = which if kind in ('Q5_K', 'Q6_K') else 'any'
            bad += res[want] != '40/40'
            print(which, kind, res, flush=True)
    print('SPEC MATCHES' if not bad else f'{bad} MISMATCHES'); return bad


if __name__ == '__main__': sys.exit(main())
