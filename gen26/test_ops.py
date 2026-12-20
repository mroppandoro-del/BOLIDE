"""Bit-exactness of BOLIDE engine ops against the vendored GGML ops (llama.cpp 49bfdde CPU)."""
import numpy as np
import exact_ops as E
import ggml_ref as R

rng = np.random.default_rng(5)
ok = True


def same(name, a, b):
    global ok
    eq = np.array_equal(np.asarray(a, np.float32).view('u4'), np.asarray(b, np.float32).view('u4'))
    if not eq:
        d = np.asarray(a, np.float32).view('u4') != np.asarray(b, np.float32).view('u4')
        print(f'  {name}: MISMATCH {d.sum()}/{d.size} max|diff| {np.max(np.abs(np.float64(a) - np.float64(b)))}')
        ok = False
    else:
        print(f'  {name}: bit-exact ({np.size(a)} values)')
    return eq


# softmax with scale and -inf mask, n multiple of 8 (llama.cpp pads n_kv)
g = R.Graph()
rows, n = 64, 264
x = (rng.normal(size=(rows, n)) * 30).astype(np.float32)
mask = np.zeros((rows, n), np.float32); mask[:, 200:] = -np.inf
scale = np.float32(1.0) / np.sqrt(np.float32(128.0))
tx = g.tensor('f32', (n, rows), x); tm = g.tensor('f32', (n, rows), mask)
ref = g.run(R.soft_max_ext(g.ctx, tx, tm, float(scale), 0.0), shape=(rows, n))
found = None
for v in (0, 1, 2):
    E.VARIANT = v
    got = E.softmax_rows(x, float(scale), mask)
    eq = np.array_equal(got.view('u4'), ref.view('u4'))
    print(f'softmax variant {v}: {"bit-exact" if eq else "differs"}')
    if eq and found is None: found = v
E.VARIANT = found if found is not None else 0
print('chosen variant', E.VARIANT)

# swiglu
n = 28672
a = (rng.normal(size=(2, n)) * 3).astype(np.float32); b = rng.normal(size=(2, n)).astype(np.float32)
ta = g.tensor('f32', (n, 2), a); tb = g.tensor('f32', (n, 2), b)
same('swiglu', E.swiglu(a, b), g.run(R.swiglu_split(g.ctx, ta, tb), shape=(2, n)))

# rms_norm
n = 8192
x = (rng.normal(size=(3, n)) * 2).astype(np.float32)
tx = g.tensor('f32', (n, 3), x)
same('rms_norm', E.rms_norm(x, 1e-5), g.run(R.rms_norm(g.ctx, tx, 1e-5), shape=(3, n)))

# rope, normal mode with freq factors, positions 0..
heads, hd, tok = 8, 128, 5
x = rng.normal(size=(tok, heads, hd)).astype(np.float32)
pos = np.array([0, 1, 7, 300, 4097], np.int32)
ff = (1.0 + rng.random(64) * 7).astype(np.float32)
tx = g.tensor('f32', (hd, heads, tok), x); tp = g.tensor('i32', (tok,), pos); tf = g.tensor('f32', (64,), ff)
ref = g.run(R.rope_ext(g.ctx, tx, tp, tf, 128, 0, 131072, 500000.0, 1.0, 0.0, 1.0, 32.0, 1.0), shape=(tok, heads, hd))
for fma in (False, True):
    E.ROPE_FMA = fma
    if same(f'rope (fma={fma})', E.rope_norm(x, pos, 128, 500000.0, ff), ref): break

# kq: k f16 [hd x L], q f32 [hd] (converted to f16), per head; L padded to 32 multiple
L = 96
k16 = rng.normal(size=(L, hd)).astype(np.float16); q = rng.normal(size=(4, hd)).astype(np.float32)
tk = g.tensor('f16', (hd, L), k16); tq = g.tensor('f32', (hd, 4), q)
ref = g.run(R.mul_mat(g.ctx, tk, tq), shape=(4, L))
prod = k16.astype(np.float32)[None, :, :] * q.astype(np.float16).astype(np.float32)[:, None, :]
same('kq f16 dot (tinyBLAS order)', E.dot_tinyblas_order(prod), ref)

# kqv: v f16 [L x hd] (rows = head dims), kq f32 [L] -> converted to f16
v16 = rng.normal(size=(hd, L)).astype(np.float16); p = rng.random((4, L)).astype(np.float32)
tv = g.tensor('f16', (L, hd), v16); tpb = g.tensor('f32', (L, 4), p)
ref = g.run(R.mul_mat(g.ctx, tv, tpb), shape=(4, hd))
prod = v16.astype(np.float32)[None, :, :] * p.astype(np.float16).astype(np.float32)[:, None, :]
same('kqv f16 dot (tinyBLAS order)', E.dot_tinyblas_order(prod), ref)

# Q2_K get_rows (token embedding) vs gguf numpy dequant
from wide_tools import MODEL
import sys
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize
r = GGUFReader(str(MODEL))
emb = next(t for t in r.tensors if t.name == 'token_embd.weight')
raw = np.asarray(emb.data)  # (rows, bytes)
ids = np.array([0, 1, 128000, 12345, 128255], np.int32)
te = g.tensor('q2_k', (8192, raw.shape[0]), raw); ti = g.tensor('i32', (len(ids),), ids)
ref = g.run(R.get_rows(g.ctx, te, ti), shape=(len(ids), 8192))
same('embedding Q2_K get_rows', dequantize(raw[ids], GGMLQuantizationType.Q2_K).reshape(len(ids), 8192), ref)
g.close()
print('ALL EXACT' if ok else 'SOME OPS DIFFER', '| softmax/swiglu variant', E.VARIANT, '| rope fma', E.ROPE_FMA)
