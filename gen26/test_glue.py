"""Bit-exactness of the GPU glue kernels (glue.cu) against the engine's exact CPU ops.
    python gen26/test_glue.py
"""
import json
import numpy as np
from engine import Engine
import exact_ops as E
from glue import Glue, up, down
from gpu_v3 import lane_major
from gpu_wide import dmalloc

e = Engine(threads=8)
g = Glue()
rng = np.random.default_rng(7)
res = {}


def q8_case(name, X, W, mode, n, U=None):
    cols = X.shape[0]
    if mode == 1: h = E.rms_norm(X, e.eps) * W
    elif mode == 2: h = E.swiglu(X, U)
    else: h = X.astype(np.float32)
    q = e.q8(h)
    xa, xd = lane_major(q)
    xb = np.ascontiguousarray(q[:, :, 260:292]).view(np.int16).astype(np.int32)
    nb = n // 256
    dX = up(X.astype(np.float32)); dW = up(W) if mode == 1 else (up(U.astype(np.float32)) if mode == 2 else None)
    dH = dmalloc(cols * n * 4); dq = dmalloc(cols * nb * 292); dxa = dmalloc(cols * nb * 256); dxd = dmalloc(cols * nb * 4)
    dxb = dmalloc(cols * nb * 64)
    g.q8_rows(dX, dW, mode, e.eps, n, cols, dH, dq, dxa, dxd, dxb)
    gh = down(dH, (cols, n), np.float32); gq = down(dq, q.shape, np.uint8)
    # stock quantize_row_q8_K leaves bsums uninitialized for an all-zero block (d = 0); they never matter
    # (every use is scaled by d = 0), so compare them only where d != 0
    zero = q[:, :, 0:4].view(np.float32)[..., 0] == 0
    q = q.copy(); q[zero, 260:292] = 0; gq[zero, 260:292] = 0
    xb = np.ascontiguousarray(q[:, :, 260:292]).view(np.int16).astype(np.int32)
    ok = (np.array_equal(gh.view(np.uint32), h.view(np.uint32)) and np.array_equal(gq, q)
          and np.array_equal(down(dxa, xa.shape, np.int32), xa) and np.array_equal(down(dxd, xd.shape, np.float32).view(np.uint32), xd.view(np.uint32))
          and np.array_equal(down(dxb, xb.shape, np.int32), xb))
    if not ok:
        print(name, 'h mism', int((gh.view(np.uint32) != h.view(np.uint32)).sum()), 'q mism', int((gq != q).sum()))
    res[name] = bool(ok)


cols = 9
w = e.norm_w('blk.3.attn_norm.weight')
X = (rng.standard_normal((cols, 8192)) * rng.choice([0.01, 0.3, 4.0], (cols, 1))).astype(np.float32)
X[0, :300] = 0; X[1, 5] = 80.0; X[1, 6] = -80.0
q8_case('q8_norm', X, w, 1, 8192)
q8_case('q8_copy', X, None, 0, 8192)
G = (rng.standard_normal((cols, 28672)) * 3).astype(np.float32); G[0, :10] = [0, -0.0, 88, -88, 100, -100, 1e-30, -1e-30, 20, -20]
U = rng.standard_normal((cols, 28672)).astype(np.float32)
q8_case('q8_swiglu', G, None, 2, 28672, U)

# RoPE + cache append, then attention over a tree
n_head, n_kv, hd, ctx = e.n_head, e.n_kv, e.hd, 512
P0 = 300
Kc = (rng.standard_normal((ctx, n_kv, hd)) * 2).astype(np.float16)
Vc = (rng.standard_normal((n_kv, hd, ctx))).astype(np.float16)
q = (rng.standard_normal((cols, n_head, hd)) * 3).astype(np.float32)
k = (rng.standard_normal((cols, n_kv, hd)) * 3).astype(np.float32)
v = rng.standard_normal((cols, n_kv, hd)).astype(np.float32)
parents = [-1, 0, 1, 1, 3, 4, -1, 6, 2]
depth = []
for i, p in enumerate(parents): depth.append(0 if p < 0 else depth[p] + 1)
chain = []
for i, p in enumerate(parents): chain.append(([] if p < 0 else chain[p]) + [i])
rows_of = [list(range(P0)) + [P0 + j for j in ch] for ch in chain]
pos = np.array([P0 + d for d in depth], np.int32)
qr = E.rope_norm(q, pos, hd, e.base, e.rope_ff); kr = E.rope_norm(k, pos, hd, e.base, e.rope_ff)
Kref, Vref = Kc.copy(), Vc.copy()
Kref[P0:P0 + cols] = kr.astype(np.float16); Vref[:, :, P0:P0 + cols] = v.astype(np.float16).transpose(1, 2, 0)
cs = np.stack([E.rope_cache(p, hd, e.base, e.rope_ff) for p in pos]).astype(np.float32)
dQ = up(q); dK = up(k); dV = up(v); dcs = up(cs); ddst = up(np.arange(P0, P0 + cols, dtype=np.int32))
dKc = up(Kc); dVc = up(Vc)
g.rope_kv(dQ, dK, dV, dcs, ddst, cols, n_head, n_kv, hd, dKc, dVc, ctx)
gq = down(dQ, q.shape, np.float32); gK = down(dKc, Kc.shape, np.float16); gV = down(dVc, Vc.shape, np.float16)
res['rope_q'] = bool(np.array_equal(gq.view(np.uint32), qr.view(np.uint32)))
res['kv_cache'] = bool(np.array_equal(gK.view(np.uint16), Kref.view(np.uint16)) and np.array_equal(gV.view(np.uint16), Vref.view(np.uint16)))

e.K[0][:ctx] = Kref; e.V[0][:, :, :ctx] = Vref
e.ctx_save = e.ctx
if e.ctx != ctx:   # engine attend() uses its own ctx stride: build reference with that layout
    Ve = np.zeros((n_kv, hd, e.ctx), np.float16); Ve[:, :, :ctx] = Vref; e.V[0] = Ve
    Ke = np.zeros((e.ctx, n_kv, hd), np.float16); Ke[:ctx] = Kref; e.K[0] = Ke
ref = e.attend(0, qr, rows_of)
flat = np.concatenate([np.asarray(r, np.int32) for r in rows_of]); offs = np.zeros(cols + 1, np.int32); np.cumsum([len(r) for r in rows_of], out=offs[1:])
lpmax = max(-(-len(r) // 32) * 32 for r in rows_of)
dout = dmalloc(cols * n_head * hd * 4)
scale = float(np.float32(1.0) / np.sqrt(np.float32(hd)))
g.attn(dQ, dKc, dVc, up(flat), up(offs), cols, n_head, n_kv, hd, ctx, lpmax, scale, dout)
ga = down(dout, ref.shape, np.float32)
res['attn'] = bool(np.array_equal(ga.view(np.uint32), ref.view(np.uint32)))
if not res['attn']:
    d = np.abs(ga - ref); print('attn mismatches', int((ga != ref).sum()), 'max abs', float(d.max()))
print(json.dumps(res))
