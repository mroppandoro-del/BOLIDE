"""Hybrid GPU + CPU exact forward for the Gen 27 engine.

Every weight matmul is split by rows: the CPU computes rows [0, cr) with kwide.rs, the GPU rows [cr, rows) with kq.cu.
GPU rows are resident in VRAM as lane-major planes; whatever does not fit is streamed through a small ring, spread
evenly over the pass so that copies overlap the products of resident matrices. Everything else runs on the GPU.

For a model that nearly fits (Qwen2.5 7B Q4_K_M: 4.37 GB), a CPU share of about a third leaves nothing to stream.

Handshake per matmul group, `doorbell=True` (default): the pass is enqueued once. The GPU posts a flag in mapped host
memory when activations are there, a Rust thread (pass_run) computes the CPU rows and posts a second flag, and a one-thread
GPU kernel polls it. No launch waits for the CPU. `doorbell=False` is the Gen 26 handshake (event sync, launch after).

Checked by test_steps.py 6 on Qwen2.5 7B: every intermediate equals the CPU engine.
"""
import ctypes as c, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / 'gen26'))
from gpu_wide import check, rt, cu, dmalloc, compile_module, ptr, P, S, I
from gpu_exec import mk_event
from gpu_forward import pinned
from engine import AS, Group, Task, aligned, layout_tree
from planes import KT, PLANE, to_planes
from scalar import GGML_ID

F, Q = c.c_float, c.c_longlong
GROUPS = (('q', 'k', 'v'), ('o',), ('gate', 'up'), ('down',))


class Kernels:
    """glue (gen26/glue.cu + glue27.cu) and one kq.cu module per (type, MR, MC), compiled on first use and cached on disk."""
    def __init__(self, ref):
        self.ref = ref
        self.head = f'#define REFV {ref}\n'.encode()
        src = self.head + (HERE.parents[1] / 'gen26/glue.cu').read_bytes().removeprefix(b'\xef\xbb\xbf') + b'\n' + (HERE / 'glue27.cu').read_bytes()
        self.mod, _ = compile_module(src, b'glue27.cu')
        self.kq = (HERE / 'kq.cu').read_bytes(); self.fns, self.st = {}, None

    def fn(self, key):
        if key not in self.fns:
            mod, name = self.mod, key
            if isinstance(key, tuple):
                t, mr, mc = key; name = 'kf'
                mod, _ = compile_module(self.head + f'#define KT {t}\n#define MR {mr}\n#define MC {mc}\n'.encode() + self.kq, b'kq.cu')
            self.fns[key] = ptr(cu.cuModuleGetFunction, mod, name.encode())
        return self.fns[key]

    def run(self, key, grid, block, *args, shared=0):
        vals = [a if isinstance(a, (I, F, Q)) else P(a.value if isinstance(a, P) else a) for a in args]
        prm = (P * len(vals))(*(c.addressof(v) for v in vals)); g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        check(cu.cuLaunchKernel(self.fn(key), *g, block, 1, 1, shared, self.st, prm, None), str(key))

    def copy(self, dst, src, n): self.run('copy_bytes', max(1, min(64, -(-n // 4096))), 256, dst, src, Q(n))

    def product(self, kind, planes, R, r0, xa, xs, xm, y, nb, nr, cols, ld):
        mc = min(cols, 16); mr = 4 if mc <= 4 else 2
        self.run((KT[kind], mr, mc), (-(-nr // (32 * mr)), -(-cols // mc), 1), 256, planes, I(R), I(r0), xa, xs, xm, y, I(nb), I(nr), I(cols), I(ld))


class Ring:
    """Streamed chunks in pass order, repeated for ever: the first chunks of the next pass prefetch behind this one."""
    def __init__(self, items, slots, comp):
        self.items, self.comp, self.issued, self.used = items, comp, 0, 0
        if not items: return
        self.cs = P(); check(rt.cudaStreamCreate(c.byref(self.cs)))
        self.K = min(slots, max(2, len(items)))
        self.buf = [dmalloc(max(n for _, n in items)) for _ in range(self.K)]
        self.ready, self.free = [mk_event() for _ in range(self.K)], [mk_event() for _ in range(self.K)]
        self.pump()

    def pump(self):
        while self.issued - self.used < self.K:
            s = self.issued % self.K; h, n = self.items[self.issued % len(self.items)]
            if self.issued >= self.K: check(rt.cudaStreamWaitEvent(self.cs, self.free[s], 0))
            check(rt.cudaMemcpyAsync(self.buf[s], h, S(n), 1, self.cs)); check(rt.cudaEventRecord(self.ready[s], self.cs)); self.issued += 1

    def take(self):
        s = self.used % self.K; check(rt.cudaStreamWaitEvent(self.comp, self.ready[s], 0)); return self.buf[s]

    def release(self):
        check(rt.cudaEventRecord(self.free[self.used % self.K], self.comp)); self.used += 1; self.pump()


class GpuForward:
    def __init__(self, eng, share=0.34, share_out=0.34, max_share=0.5, share_for=None, ctx=None, max_cols=16, budget_gb=None,
                 reserve_gb=0.12, ring_slots=8, chunk_mb=16, doorbell=True, share_attn=False, threads=16):
        """share: CPU part of the FFN matrices' rows (attention matrices too with share_attn), share_out: of the output
        matrix; both are the smallest shares any pass may use. share_for(cols) -> (share, share_out) may raise them per width."""
        assert eng.lib is not None, 'build kwide.dll first'
        self.e, self.m, m = eng, eng.m, eng.m
        self.ctx, self.C, self.doorbell, self.threads = ctx or eng.ctx, max_cols, doorbell, threads
        self.share_for = share_for or (lambda cols: (share, share_out))
        self.k = k = Kernels(eng.fma); st = P(); check(rt.cudaStreamCreate(c.byref(st))); k.st = self.st = st
        C, L, E, FF, H = max_cols, m.n_layer, m.n_embd, m.n_ff, m.n_kv * m.hd
        self.H = H; big = max(E, FF); nb = big // 256
        self.Kc, self.Vc = dmalloc(L * self.ctx * H * 2), dmalloc(L * self.ctx * H * 2)
        for d in (self.Kc, self.Vc): check(rt.cudaMemset(d, 0, S(L * self.ctx * H * 2)))
        self.kvtmp = dmalloc(L * C * 2 * H * 2)
        self.X, self.A, self.Hs = dmalloc(C * E * 4), dmalloc(C * E * 4), dmalloc(C * big * 4)
        self.xa, self.xd, self.xs, self.xm = dmalloc(C * nb * 256), dmalloc(C * nb * 4), dmalloc(C * nb * 128), dmalloc(C * nb * 16)
        self.dact = dmalloc(C * nb * AS); self.hact = pinned((nb * C * AS,), np.uint8)
        self.rows = {s: m.t[m.name(0, s)][1][1] for s in ('q', 'k', 'v', 'o', 'gate', 'up', 'down')} | {'out': m.n_vocab}
        self.Y = {s: dmalloc(C * r * 4) for s, r in self.rows.items()}
        self.hy = {s: pinned((C * r,), np.float32) for s, r in self.rows.items() if share_attn or s in ('gate', 'up', 'down', 'out')}
        self.hlog = pinned((C * m.n_vocab,), np.float32)
        self.hmeta = pinned((2 * C + 1 + C * self.ctx,), np.int32); self.dmeta = dmalloc(self.hmeta[1].nbytes)
        self.hcs, self.dcs = pinned((C * m.hd,), np.float32), dmalloc(C * m.hd * 4)
        self.hX = pinned((C * E,), np.float32)
        self.flags = pinned((16,), np.int32); self.flags[1][:] = 0; self.seq = 0            # [0] ready, [4] done, [8] error
        self.vecs = {}
        for name, (kind, _, _) in m.t.items():
            if kind == 'F32' and name != 'rope_freqs.weight': self.vecs[name] = self.upload(m.vec(name))
        # ---- placement
        t0, G = time.perf_counter(), {}
        def cpu_rows(slot, sh):
            f = sh[1] if slot == 'out' else sh[0] if (share_attn or slot in ('gate', 'up', 'down')) else 0.0
            return self.rows[slot] if f >= 1 else int(self.rows[slot] * f) // 64 * 64
        self.cpu_rows, base = cpu_rows, (share, share_out)
        order = m.order()
        need = {n: (self.rows[s] - cpu_rows(s, base)) * (m.t[n][1][0] // 256) * PLANE[m.kind(n)] for _, s, n in order}
        if budget_gb is None:
            f, t = S(), S(); check(rt.cudaMemGetInfo(c.byref(f), c.byref(t))); budget_gb = f.value / 1e9 - reserve_gb
        budget, total = budget_gb * 1e9, sum(need.values())
        streamed = set()
        if total > budget:                                 # stream an evenly spaced subset of the FFN matrices
            budget -= ring_slots * chunk_mb * 1e6
            cand = [n for _, s, n in order if s in ('gate', 'up', 'down')]; over = total - budget; acc = 0.0
            if sum(need[n] for n in cand) < over: raise ValueError('VRAM budget too small: raise the CPU share')
            for n in cand:
                acc += need[n] * over / sum(need[x] for x in cand)
                if acc >= need[n] / 2 and sum(need[x] for x in streamed) < over: streamed.add(n); acc -= need[n]
            for n in reversed(cand):
                if sum(need[x] for x in streamed) >= over: break
                streamed.add(n)
        self.parts, self.host, items = {}, {}, []
        for _, s, n in order:
            kind, (w_in, rows), w = m.t[n]; cr, nbk = cpu_rows(s, base), w_in // 256
            top = rows if s == 'out' and share_out >= 1 else max(cr, int(rows * max_share) // 64 * 64) if cr else 0
            if top: a = aligned((top, w.shape[1])); a[:] = w[:top]; self.host[n] = a             # private copy of the CPU's rows
            if cr == rows: self.parts[n] = []; continue
            step = max(64, int(chunk_mb * 1e6 // (nbk * PLANE[kind])) // 64 * 64) if n in streamed else rows - cr
            self.parts[n] = ps = []
            for lo in range(cr, rows, step):
                hi = min(rows, lo + step); size = (hi - lo) * nbk * PLANE[kind]
                if n in streamed:
                    h = P(); check(rt.cudaHostAlloc(c.byref(h), S(size), 0)); view = np.ctypeslib.as_array(c.cast(h, c.POINTER(c.c_uint8)), shape=(size,))
                    to_planes(kind, np.asarray(w[lo:hi]), view); items.append((h, size)); ps.append((lo, hi, None))
                else: ps.append((lo, hi, self.upload(to_planes(kind, np.asarray(w[lo:hi])))))
        self.ring = Ring(items, ring_slots, st)
        self.stats = dict(load_s=time.perf_counter() - t0, resident_gb=(total - sum(need[n] for n in streamed)) / 1e9,
                          streamed_gb=sum(n for _, n in items) / 1e9, cpu_gb=sum(cpu_rows(s, base) * m.t[n][2].shape[1] for _, s, n in order) / 1e9)
        self.passes, self.timeouts = [], 0

    def upload(self, a):
        a = np.ascontiguousarray(a); d = dmalloc(a.nbytes); check(rt.cudaMemcpy(d, P(a.ctypes.data), S(a.nbytes), 1)); return d

    def at(self, d, off): return P(d.value + off)

    def q8(self, x, w, mode, n, cols, cpu):
        self.k.run('q8_rows27', cols, 256, x, w if w is not None else 0, I(mode), F(self.m.eps), I(n), self.Hs, self.xa, self.xd, self.xs, self.xm,
                   self.dact if cpu else 0, c.c_int(0))

    # ---- one group of matmuls on the activations just quantized
    def cpu_tasks(self, l, slots, cols, sh):
        out = []
        for s in slots:
            n = self.m.name(l, s) if s != 'out' else self.m.out_name; cr = self.cr(s, n, sh)
            if cr: a = self.host[n]; out.append(Task(GGML_ID[self.m.kind(n)], self.m.t[n][1][0], cr, a.ctypes.data, a.shape[1], self.hy[s][1].ctypes.data, cr))
        return out

    def cr(self, s, n, sh):
        """CPU rows of this tensor in this pass: streamed tensors keep the base share (their chunks are fixed)."""
        ps = self.parts[n]
        if not ps: return self.rows[s]
        base = ps[0][0]
        return base if base == 0 or ps[0][2] is None else min(self.host[n].shape[0], max(base, self.cpu_rows(s, sh)))

    def group(self, l, slots, n_in, cols, sh, tasks):
        k, nb = self.k, n_in // 256
        if tasks:
            self.seq += 1; seq = self.seq
            k.copy(self.hact[0], self.dact, cols * nb * AS)
            if self.doorbell: k.run('post_flag', 1, 1, self.flags[0], I(seq)); rt.cudaStreamQuery(self.st)      # query = submit now (WDDM batches launches)
            else: check(rt.cudaEventRecord(self.ev, self.st))
        merges = []
        for s in slots:
            n = self.m.name(l, s) if s != 'out' else self.m.out_name; rows, kind = self.rows[s], self.m.kind(n); cr = self.cr(s, n, sh)
            for lo, hi, d in self.parts[n]:
                a = max(lo, cr)
                if d is None: src = self.ring.take()
                elif a >= hi: continue
                else: src = d
                k.product(kind, src, hi - lo, a - lo, self.xa, self.xs, self.xm, self.at(self.Y[s], 4 * a), nb, hi - a, cols, rows)
                if d is None: self.ring.release()
            if cr: merges.append((s, rows, cr))
        if not tasks: return
        if self.doorbell: k.run('wait_flag', 1, 1, self.at(self.flags[0], 16), I(seq), self.at(self.flags[0], 32), Q(1_500_000_000))          # about 1 s
        else:
            rt.cudaStreamQuery(self.st); check(rt.cudaEventSynchronize(self.ev))
            arr = (Task * len(tasks))(*tasks); self._keep = arr
            self.e.lib.kq_run(arr, len(tasks), 32, self.hact[1].ctypes.data, cols, self.e.fma, self.threads)
        for s, rows, cr in merges:
            k.run('merge_cols', (max(1, min(32, -(-cr // 256))), cols, 1), 256, self.Y[s], I(rows), self.hy[s][0], I(cr), I(cols))

    def attention(self, cols, l, lpmax, d_flat, d_offs):
        m, G = self.m, self.m.n_head // self.m.n_kv
        fixed = 64 * (m.hd + 2) + 64 * 34 + 128; per = 4 * (m.hd + lpmax + lpmax // 8)
        hp = min(G, 32, (48 * 1024 - fixed) // per)
        if hp < 1: raise ValueError(f'context {lpmax} does not fit the attention kernel')
        parts = -(-G // hp); kv = l * self.ctx * self.H * 2
        self.k.run('attn27', cols * m.n_kv * parts, 32 * hp, self.Y['q'], self.at(self.Kc, kv), self.at(self.Vc, kv), d_flat, d_offs, I(cols), I(m.n_head), I(m.n_kv),
                   I(m.hd), I(self.ctx), I(lpmax), I(parts), F(float(np.float32(1) / np.sqrt(np.float32(m.hd)))), self.A, shared=fixed + hp * per)

    def forward(self, tokens, parents, trace=None):
        """trace(name, array): copies intermediates back (slow; test_steps.py)."""
        e, m, k, cols, P0, t0 = self.e, self.m, self.k, len(tokens), self.e.n_past, time.perf_counter()
        if cols > self.C: raise ValueError('too many columns')
        if P0 + cols > self.ctx: raise ValueError('context full')
        if not hasattr(self, 'ev'): self.ev = mk_event()
        self.warm(cols)
        pos, rows_of = layout_tree(parents, P0); E, FF, sh = m.n_embd, m.n_ff, self.share_for(cols)
        # CPU work list of the whole pass, handed to one Rust thread before anything is enqueued
        plan = [(l, g, self.cpu_tasks(l, g, cols, sh)) for l in range(m.n_layer) for g in GROUPS] + [(m.n_layer, ('out',), self.cpu_tasks(m.n_layer, ('out',), cols, sh))]
        worker = None
        if self.doorbell and any(t for *_, t in plan):
            arrs, gs, q = [], [], self.seq
            for *_, t in plan:
                if t: q += 1; a = (Task * len(t))(*t); arrs.append(a); gs.append(Group(q, len(t), c.addressof(a), self.hact[1].ctypes.data))
            ga = (Group * len(gs))(*gs); self._pass, res = (arrs, ga), [0]; fl = self.flags[1].ctypes.data
            def cpu_side():
                res[0] = e.lib.pass_run(ga, len(gs), fl, fl + 16, cols, 32, e.fma, self.threads, 1500)
                if res[0]: self.flags[1][8] = res[0]       # release every later wait_flag on the GPU
            worker = threading.Thread(target=cpu_side)
            worker.start()
        meta = self.hmeta[1]; flat = np.concatenate([np.asarray(r, np.int32) for r in rows_of]); off = np.cumsum([0] + [len(r) for r in rows_of])
        meta[:cols] = np.arange(P0, P0 + cols); meta[cols:2 * cols + 1] = off; meta[2 * cols + 1:2 * cols + 1 + flat.size] = flat
        k.copy(self.dmeta, self.hmeta[0], (2 * cols + 1 + flat.size) * 4)
        d_dst, d_offs, d_flat = (self.at(self.dmeta, 4 * o) for o in (0, cols, 2 * cols + 1))
        self.hcs[1][:cols * m.hd] = e.rope_cs(pos).reshape(-1); k.copy(self.dcs, self.hcs[0], cols * m.hd * 4)
        self.hX[1][:cols * E] = m.embed(tokens).reshape(-1); k.copy(self.X, self.hX[0], cols * E * 4)
        lpmax = max(-(-len(r) // 32) * 32 for r in rows_of); it = iter(plan)
        T = (lambda name, d, n: trace(name, self.fetch(d, (cols, n)))) if trace else (lambda *a: None)
        add = lambda y: k.run('add_inplace', -(-cols * E // 256), 256, self.X, y, I(cols * E))
        def grp(n_in): l, g, t = next(it); self.group(l, g, n_in, cols, sh, t)
        cpu = [bool(t) for *_, t in plan]; j = 0
        for l in range(m.n_layer):
            pre = f'blk.{l}.'; b = [self.vecs.get(pre + f'attn_{s}.bias', 0) for s in 'qkv']; kv = l * self.ctx * self.H * 2
            self.q8(self.X, self.vecs[pre + 'attn_norm.weight'], 1, E, cols, cpu[j]); T(f'attn_norm-{l}', self.Hs, E)
            grp(E)
            for s in 'qkv': T(f'{s}_mm-{l}', self.Y[s], self.rows[s])
            k.run('rope_kv27', cols, 256, self.Y['q'], self.Y['k'], self.Y['v'], *b, self.dcs, d_dst, I(m.n_head), I(m.n_kv), I(m.hd), I(int(m.neox)),
                  self.at(self.Kc, kv), self.at(self.Vc, kv), I(self.ctx)); T(f'q_rope-{l}', self.Y['q'], E)
            self.attention(cols, l, lpmax, d_flat, d_offs); T(f'kqv-{l}', self.A, E)
            self.q8(self.A, None, 0, E, cols, cpu[j + 1]); grp(E); T(f'o_mm-{l}', self.Y['o'], E)
            add(self.Y['o']); T(f'ffn_inp-{l}', self.X, E)
            self.q8(self.X, self.vecs[pre + 'ffn_norm.weight'], 1, E, cols, cpu[j + 2]); T(f'ffn_norm-{l}', self.Hs, E)
            grp(E)
            for s in ('gate', 'up'): T(f'{s}-{l}', self.Y[s], FF)
            self.q8(self.Y['gate'], self.Y['up'], 2, FF, cols, cpu[j + 3]); T(f'swiglu-{l}', self.Hs, FF)
            grp(FF); T(f'down-{l}', self.Y['down'], E)
            add(self.Y['down']); T(f'l_out-{l}', self.X, E); j += 4
        self.q8(self.X, self.vecs['output_norm.weight'], 1, E, cols, cpu[j]); T('result_norm', self.Hs, E)
        grp(E)
        k.copy(self.hlog[0], self.Y['out'], cols * m.n_vocab * 4); check(rt.cudaStreamSynchronize(self.st))
        if worker is not None:
            worker.join()
            if res[0] or self.flags[1][8]:                 # a doorbell was missed: this pass is void, redo it with event syncs
                self.timeouts += 1; self.flags[1][8] = 0; self.flags[1][0] = self.flags[1][4] = self.seq; self.doorbell = False
                print('gpu.py: doorbell timeout, falling back to event handshakes', file=sys.stderr)
                return self.forward(tokens, parents, trace)
        self.passes.append((cols, time.perf_counter() - t0))
        y = np.array(self.hlog[1][:cols * m.n_vocab]).reshape(cols, m.n_vocab)
        if trace: trace('result_output', y)
        return y

    def warm(self, cols):
        """Compile or load every kernel of this width before the CPU side starts waiting for doorbells."""
        mc = min(cols, 16)
        for t in {self.m.kind(n) for *_, n in self.m.order()}: self.k.fn((KT[t], 4 if mc <= 4 else 2, mc))
        for n in ('copy_bytes', 'merge_cols', 'add_inplace', 'q8_rows27', 'rope_kv27', 'attn27', 'post_flag', 'wait_flag'): self.k.fn(n)

    def fetch(self, d, shape):
        out = np.empty(shape, np.float32); check(rt.cudaStreamSynchronize(self.st))
        check(rt.cudaMemcpy(P(out.ctypes.data), d, S(out.nbytes), 4)); return out        # 4 = direction inferred from the pointers

    def commit(self, path):
        e, m, k, P0 = self.e, self.m, self.k, self.e.n_past
        mv = [(P0 + b, P0 + j) for j, b in enumerate(path) if b != j]
        if mv:                                             # K rows and V columns move through a temporary, so ranges may overlap
            n = len(mv); meta = self.hmeta[1]; meta[:n] = [a for a, _ in mv]; meta[n:2 * n] = [b for _, b in mv]
            k.copy(self.dmeta, self.hmeta[0], 8 * n)
            k.run('kv_gather', (n, m.n_layer, 1), 256, self.Kc, self.Vc, self.dmeta, I(n), I(self.H), I(self.ctx), self.kvtmp)
            k.run('kv_scatter', (n, m.n_layer, 1), 256, self.Kc, self.Vc, self.at(self.dmeta, 4 * n), I(n), I(self.H), I(self.ctx), self.kvtmp)
            check(rt.cudaStreamSynchronize(self.st))       # hmeta is reused by the next pass
        e.n_past = P0 + len(path)
