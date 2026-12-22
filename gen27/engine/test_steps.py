"""Bring-up of the Gen 27 engine in small steps. Each step compares bits with something already trusted and stops at the
first difference, so a failure points at one kernel. Steps 0a to 0c need no model and no GPU.

    python test_steps.py STEP MODEL.gguf [--ref old|new] [--data ref.npz|ref.json]

  0  scalar.py and ops.py against both GGML builds; kq.cu logic emulated in NumPy
  1  kwide.rs rows against the spec DLL's vec_dot on real tensors, widths 1 to 16 (build.ps1 first)
  2  kq.cu products against kwide.rs, same tensors and widths; prints ms and GB/s per width (feeds time_model.py)
  3  glue27.cu against ops.py: activations in 3 modes, RoPE + bias + cache, attention for contexts 1 to 480
  4  CPU engine against every intermediate of stock llama.cpp, one token at a time (--ref old --data from ref_dump.py old)
  5  CPU engine: chain and tree columns equal single tokens
  6  GPU engine against the CPU engine: every intermediate; widths 1, chain, tree; event handshake, then doorbells
  7  GPU engine greedy tokens against b13602's CPU backend, eight prompts (--ref new --data from ref_dump.py new)
  8  pass time by width and CPU share; draft step time; speculative decoding speed (generate.py)
"""
import argparse, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('model', nargs='?'); ap.add_argument('--ref', default='new'); ap.add_argument('--data')
ap.add_argument('--share', type=float, default=0.34); o = ap.parse_args()


def same(name, got, want):
    got, want = np.asarray(got, np.float32).reshape(-1), np.asarray(want, np.float32).reshape(-1)
    ok = got.shape == want.shape and np.array_equal(got.view('u4'), want.view('u4'))
    if ok: print(f'  {name}: exact'); return
    if got.shape != want.shape: raise SystemExit(f'STOP {name}: shape {got.shape} against {want.shape}')
    i = np.flatnonzero(got.view('u4') != want.view('u4'))
    raise SystemExit(f'STOP {name}: {i.size} of {want.size} differ, first at {i[:6]}: {got[i[:3]]} against {want[i[:3]]}, max |diff| {np.abs(got - want).max():.3g}')


def picks(m):
    """One tensor of every (type, width) pair, first 2048 rows."""
    seen = {}
    for _, s, n in m.order(): seen.setdefault((m.kind(n), m.t[n][1][0]), n)
    return list(seen.values())


def step0():
    for a in (['scalar.py', 'old'], ['scalar.py', 'new'], ['ops_check.py', 'old'], ['ops_check.py', 'new'], ['kq_emul.py']):
        r = subprocess.run([sys.executable, *a], cwd=HERE, capture_output=True, text=True); print(' '.join(a), 'OK' if r.returncode == 0 else r.stdout + r.stderr)
        if r.returncode: raise SystemExit('STOP')


def step1():
    from engine import act_layout, kwide
    from model import Model
    from scalar import DOT, GGML_ID, load, pack_q8k, quant_q8k
    import ctypes as c
    m, lib = Model(o.model), kwide(); _, _, tr = load(o.ref); rng = np.random.default_rng(0)
    for name in picks(m):
        kind, (n, rows), w = m.t[name]; rows = min(rows, 96); w = np.array(w[:rows]); f = DOT(tr(GGML_ID[kind]).contents.vec_dot)
        for cols in (1, 2, 3, 5, 8, 9, 13, 16):
            x = rng.normal(size=(cols, n)).astype(np.float32); d, q, b = quant_q8k(x); raw, a = pack_q8k(d, q, b), act_layout(d, q, b)
            y, z = np.empty((cols, rows), np.float32), np.empty((cols, rows), np.float32); s = c.c_float()
            assert lib.kq_rows(GGML_ID[kind], int(o.ref == 'new'), n, rows, w.ctypes.data, a.ctypes.data, cols, y.ctypes.data, rows) == 0
            for i in range(cols):
                for r in range(rows): f(n, c.addressof(s), 0, w[r].ctypes.data, 0, raw[i].ctypes.data, 0, 1); z[i, r] = s.value
            same(f'{name} {kind} cols={cols}', y, z)


def gpu_bits():
    import gpu
    return gpu, gpu.Kernels(int(o.ref == 'new'))


def pack_gpu(q8):
    d, q, bs = q8; cols, nb = d.shape
    words = np.ascontiguousarray(q).view(np.uint32).reshape(cols, nb, 8, 8).transpose(0, 1, 3, 2)
    p16 = lambda a, b: (a.astype(np.uint32) & 0xFFFF) | (b.astype(np.uint32) << np.uint32(16)); S = bs[..., 0::2] + bs[..., 1::2]
    xs = np.zeros((cols, nb, 8, 4), np.uint32); xs[..., 0] = p16(bs[..., 0::2], bs[..., 1::2]); T = p16(S[..., 0::2], S[..., 1::2])
    xs[..., 1] = np.concatenate([T, T], -1); xs[..., 2] = np.ascontiguousarray(d).view(np.uint32)[..., None]
    return np.ascontiguousarray(words), xs, np.ascontiguousarray(T)


def down(g, d, shape, dtype=np.float32):
    out = np.empty(shape, dtype); g.check(g.rt.cudaDeviceSynchronize()); g.check(g.rt.cudaMemcpy(g.P(out.ctypes.data), d, g.S(out.nbytes), 2)); return out


def up(g, a):
    a = np.ascontiguousarray(a); d = g.dmalloc(max(a.nbytes, 16)); g.check(g.rt.cudaMemcpy(d, g.P(a.ctypes.data), g.S(a.nbytes), 1)); return d


def step2():
    from engine import act_layout, kwide
    from model import Model
    from planes import to_planes
    from scalar import GGML_ID, quant_q8k
    g, k = gpu_bits(); m, lib = Model(o.model), kwide(); rng = np.random.default_rng(0)
    for name in picks(m):
        kind, (n, rows), w = m.t[name]; rows = min(rows, 8192); w = np.array(w[:rows]); nb = n // 256; dw = up(g, to_planes(kind, w))
        for cols in (1, 2, 3, 4, 5, 7, 9, 12, 13, 16):
            q8 = quant_q8k(rng.normal(size=(cols, n)).astype(np.float32)); xa, xs, xm = (up(g, a) for a in pack_gpu(q8)); dy = g.dmalloc(4 * cols * rows)
            run = lambda: k.product(kind, dw, rows, 0, xa, xs, xm, dy, nb, rows, cols, rows)
            run(); y = down(g, dy, (cols, rows)); z = np.empty_like(y); a = act_layout(*q8)
            lib.kq_rows(GGML_ID[kind], int(o.ref == 'new'), n, rows, w.ctypes.data, a.ctypes.data, cols, z.ctypes.data, rows)
            same(f'{name} {kind} cols={cols}', y, z)
            t0 = time.perf_counter(); [run() for _ in range(20)]; g.check(g.rt.cudaDeviceSynchronize()); dt = (time.perf_counter() - t0) / 20
            print(f'      {dt * 1e3:.3f} ms, {w.nbytes / dt / 1e9:.1f} GB/s of weights, {rows * n * cols / dt / 1e9:.0f} G weight-columns/s')
            for d in (xa, xs, xm, dy): g.rt.cudaFree(d)


def step3():
    import ops
    from engine import layout_tree
    from model import Model
    from scalar import quant_q8k
    g, k = gpu_bits(); m = Model(o.model); rng = np.random.default_rng(0); I, F = g.I, g.F; C = 5; new = int(o.ref == 'new')
    for mode, n in ((0, m.n_embd), (1, m.n_embd), (2, m.n_ff)):
        nb = n // 256; x = rng.normal(size=(C, n)).astype(np.float32) * 3; x[1, 256:512] = 0
        W = (rng.random(n) if mode == 1 else rng.normal(size=(C, n))).astype(np.float32)
        h = x if mode == 0 else ops.rms_norm(x, m.eps) * W if mode == 1 else ops.swiglu(x, W)
        H, xa, xd, xs, xm = (g.dmalloc(C * s) for s in (4 * n, 256 * nb, 4 * nb, 128 * nb, 16 * nb))
        k.run('q8_rows27', C, 256, up(g, x), up(g, W), I(mode), F(m.eps), I(n), H, xa, xd, xs, xm, 0, I(0))
        same(f'q8 mode {mode} values', down(g, H, (C, n)), h)
        for nm, d, want in zip(('xa', 'xs', 'xm'), (xa, xs, xm), pack_gpu(quant_q8k(h))):
            got = down(g, d, want.shape, np.uint32); assert np.array_equal(got, want), f'STOP {nm} mode {mode}'
        print('      records exact')
    ctx = 512; H = m.n_kv * m.hd; Kc, Vc = g.dmalloc(ctx * H * 2), g.dmalloc(ctx * H * 2)
    q, kk, v = (rng.normal(size=(C, n)).astype(np.float32) * 2 for n in (m.n_embd, H, H)); b = [rng.normal(size=n).astype(np.float32) for n in (m.n_embd, H, H)] if m.bias else [None] * 3
    pos = [0, 7, 100, 101, 480]; cs = np.stack([ops.rope_table(p, m.hd, m.base, m.rope_ff) for p in pos]); dq = up(g, q)
    k.run('rope_kv27', C, 256, dq, up(g, kk), up(g, v), *(up(g, z) if z is not None else 0 for z in b), up(g, cs), up(g, np.arange(3, 3 + C, dtype=np.int32)),
          I(m.n_head), I(m.n_kv), I(m.hd), I(int(m.neox)), Kc, Vc, I(ctx))
    add = lambda a, z, h: (a if z is None else a + z).reshape(C, h, m.hd)
    same('rope q', down(g, dq, q.shape), ops.rope(add(q, b[0], m.n_head), cs, m.neox, new))
    same('rope k', down(g, Kc, (ctx, H), np.float16)[3:3 + C], ops.rope(add(kk, b[1], m.n_kv), cs, m.neox, new).astype(np.float16))
    same('cache v', down(g, Vc, (H, ctx), np.float16)[:, 3:3 + C].T, add(v, b[2], m.n_kv).astype(np.float16))
    K, V = (rng.normal(size=(ctx, m.n_kv, m.hd)).astype(np.float16) for _ in 'KV'); dK, dV = up(g, K), up(g, V.reshape(ctx, H).T)
    fw = g.GpuForward.__new__(g.GpuForward); fw.m, fw.k, fw.ctx, fw.H = m, k, ctx, H
    for P0 in (0, 1, 31, 32, 160, 480):
        par = [-1, 0, 0, 1, 3]; _, rows = layout_tree(par, P0); flat = np.concatenate(rows).astype(np.int32); off = np.cumsum([0] + [len(r) for r in rows]).astype(np.int32)
        fw.Y, fw.Kc, fw.Vc, fw.A = {'q': up(g, q)}, dK, dV, g.dmalloc(C * m.n_embd * 4)
        fw.attention(C, 0, max(-(-len(r) // 32) * 32 for r in rows), up(g, flat), up(g, off))
        same(f'attention, prefix {P0}', down(g, fw.A, (C, m.n_embd)), ops.attention(q.reshape(C, m.n_head, m.hd), K, V, rows, m.n_kv, o.ref))


def step4():
    from engine import Engine
    z = np.load(o.data); toks = z['tokens'].tolist(); e = Engine(o.model, ref='old', ctx=512); b = int(e.m.bias)
    maps = {'embd': ('inp_embd', 0), **{f'{s}_mm': (f'{s.upper()}cur', 0) for s in 'qkv'}, **{f'{s}_bias': (f'{s.upper()}cur', 1) for s in 'qkv'},
            **{f'{s}_rope': (f'{s.upper()}cur', 1 + b) for s in 'qk'}, 'kqv': ('kqv_out', 0), 'gate': ('ffn_gate', 0), 'up': ('ffn_up', 0), 'swiglu': ('ffn_swiglu', 0), 'down': ('ffn_out', 0)}
    for i, t in enumerate(toks):
        if f'{i}/logits' not in z: break
        def trace(name, x):
            s, _, l = name.partition('-'); nm, j = maps.get(s, (s, 0)); key = f'{i}/{nm}{"-" + l if l else ""}/{j}'
            if key in z: same(f'token {i} {name}', x, z[key])
            elif s == 'embd': pass       # the callback never sees the lookup in this build; attn_norm-0 depends on every value of it
            elif s != 'o_mm': raise SystemExit(f'STOP {key} is not in the reference file')
        e.trace = trace; lg = e.forward([t]); e.commit([0]); same(f'token {i} logits', lg, z[f'{i}/logits'])


def chain_and_tree(e, toks):
    """Columns of a chain and of a tree with decoys against one-token passes of the same engine."""
    e.rewind(0); single = []
    for t in toks: single.append(e.forward([t])[0]); e.commit([0])
    e.rewind(0); same('chain', e.forward(toks), np.stack(single))
    e.rewind(0); e.forward(toks[:3]); e.commit([0, 1, 2]); tk, par, true, prev = [], [], [], -1
    for t in toks[3:]: tk += [(t + 17) % 1000, t]; par += [prev, prev]; prev = len(tk) - 1; true.append(prev)
    lg = e.forward(tk, par); same('tree path', lg[true], np.stack(single[3:])); e.commit(true)
    return single


TOKS = [791, 6864, 315, 9822, 374, 12366, 11, 323]


def step5():
    from engine import Engine
    chain_and_tree(Engine(o.model, ref=o.ref, ctx=512), TOKS)


def step6():
    from engine import Engine
    a = Engine(o.model, ref=o.ref, ctx=512); b = Engine(o.model, ref=o.ref, ctx=512); g = b.enable_gpu(share=o.share, share_out=o.share, doorbell=False); print(g.stats)
    want = {}; a.trace = lambda n, x: want.__setitem__(n, x)
    a.forward(TOKS); g.forward(TOKS, list(range(-1, len(TOKS) - 1)), trace=lambda n, x: same(n, x, want[n]))
    a.commit(list(range(len(TOKS)))); b.commit(list(range(len(TOKS)))); a.trace = None
    par = [-1, 0, 0, 1, 1, 3]; tk = [11, 22, 33, 44, 55, 66]; same('tree after a prefix', b.forward(tk, par), a.forward(tk, par))
    for p in (a, b): p.commit([0, 1, 3, 5])
    same('after commit', b.forward([77]), a.forward([77]))
    for bell in (False, True): print('doorbells' if bell else 'events'); g.doorbell = bell; chain_and_tree(b, TOKS)
    print('doorbell timeouts:', g.timeouts)


def step7():
    import generate
    generate.main([o.model, '--data', o.data, '--share', str(o.share), '--no-draft', '--ref', 'new'])


def step8():
    from engine import Engine
    e = Engine(o.model, ref=o.ref, ctx=1024); g = e.enable_gpu(share=0.2, share_out=0.2, max_share=0.6); print(g.stats); rng = np.random.default_rng(0)
    e.forward(rng.integers(1000, 9000, 16).tolist()); e.commit(list(range(16)))
    for cols in (1, 2, 3, 5, 7, 9, 13, 16):
        for sh in (0.2, 0.3, 0.4, 0.5, 0.6):
            g.share_for = lambda c, sh=sh: (sh, sh); ts = []
            for _ in range(6): t0 = time.perf_counter(); e.forward(rng.integers(1000, 9000, cols).tolist()); ts.append(time.perf_counter() - t0)
            print(f'cols {cols:2d} share {sh:.1f}: {np.median(ts[1:]) * 1e3:.1f} ms', flush=True)


{'0': step0, '1': step1, '2': step2, '3': step3, '4': step4, '5': step5, '6': step6, '7': step7, '8': step8}[o.step](); print(f'step {o.step} passed')
