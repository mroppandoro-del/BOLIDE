"""GPU draft model for any architecture model.py reads (first target: Qwen2.5 0.5B, Q4_0 layers, Q8_0 head).

Reuses the tree builders and cache handling of gen26 GpuDraft (sync, forward_nodes_topk, tree_fast, ...); replaces its
constructor and forward pass, which assumed llama.* metadata, adjacent RoPE pairs, no biases and no Q4_0.
The embedding matrix stays in RAM unless it is also the output matrix (saves 77 MB of VRAM for the 0.5B).
"""
import ctypes as c, heapq, itertools, sys, time
import numpy as np
from gpu import Kernels, HERE, F, I, P, S, check, rt, cu, compile_module, dmalloc, pinned, ptr
from model import Model
from gpu_draft import GpuDraft

BS = {'Q8_0': 34, 'Q4_K': 144, 'Q5_K': 176, 'Q6_K': 210}
FN = {'Q8_0': 'gemv_q80', 'Q4_K': 'gemv_q4k', 'Q5_K': 'gemv_q5k', 'Q6_K': 'gemv_q6k'}


class QDraft(GpuDraft):
    def __init__(self, path, kernels, ctx=1024, max_cols=64):
        self.m = m = Model(path); self.st = P(); check(rt.cudaStreamCreate(c.byref(self.st)))
        self.k27 = Kernels.__new__(Kernels); self.k27.__dict__.update(kernels.__dict__, st=self.st)      # same module, own stream
        self.mod, _ = compile_module((HERE.parents[1] / 'gen26/draft.cu').read_bytes() + b'\n' + (HERE / 'draft27.cu').read_bytes(), b'draft27.cu')
        self.fns, self.ctx, self.max_cols, self.nv = {}, ctx, max_cols, m.n_vocab
        self.kvd = m.n_kv * m.hd; C, E, L = max_cols, m.n_embd, m.n_layer
        up = self.upload = lambda a: (lambda a, d: (check(rt.cudaMemcpy(d, P(a.ctypes.data), S(a.nbytes), 1)), d)[1])(np.ascontiguousarray(a), dmalloc(a.nbytes))
        self.w = {}
        for name, (kind, shape, data) in m.t.items():
            if name == 'rope_freqs.weight' or (name == 'token_embd.weight' and not m.tied): continue
            if kind == 'F32': self.w[name] = up(m.vec(name))
            elif kind == 'Q4_0':
                x = np.asarray(data).reshape(-1, 18); self.w[name] = (up(x[:, 2:]), up(x[:, :2]))
            elif kind in FN: self.w[name] = up(np.asarray(data))
            else: raise ValueError(f'draft type {kind} not supported')
        self.Kc, self.Vc = dmalloc(L * ctx * self.kvd * 2), dmalloc(L * ctx * self.kvd * 2)
        self.X, self.H, self.A, self.O = dmalloc(C * E * 4), dmalloc(C * max(E, m.n_ff) * 4), dmalloc(C * E * 4), dmalloc(C * E * 4)
        self.Q, self.K, self.V = dmalloc(C * E * 4), dmalloc(C * self.kvd * 4), dmalloc(C * self.kvd * 4)
        self.G, self.U = dmalloc(C * m.n_ff * 4), dmalloc(C * m.n_ff * 4)
        self.dlog, self.htk = dmalloc(16 * self.nv * 4), pinned((16 * 17,), np.float32)
        self.hlog, self.hlogs = pinned((self.nv,), np.float32), pinned((16, self.nv), np.float32)
        self.hX, self.hcs, self.dcs = pinned((C, E), np.float32), pinned((C, m.hd), np.float32), dmalloc(C * m.hd * 4)
        self.hmeta = pinned((2 * C + 1 + C * ctx,), np.int32); self.dmeta = dmalloc(self.hmeta[1].nbytes)
        self.n_past, self.cache, self._cs, self.step_s = 0, [], {}, 0.008

    def go(self, name, grid, block, *args):
        vals = [a if isinstance(a, (I, F)) else P(a.value) for a in args]; prm = (P * len(vals))(*(c.addressof(v) for v in vals))
        g = grid if isinstance(grid, tuple) else (grid, 1, 1); check(cu.cuLaunchKernel(self.f(name), *g, block, 1, 1, 0, self.st, prm, None), name)

    def mm(self, name, x, y, cols, ldx, ldy, rows=None):
        kind, (n, r), _ = self.m.t[name]; rows = rows or r; one = cols == 1
        tail = lambda nb: (I(nb), I(rows), I(cols), I(ldx), I(ldy))
        if kind == 'Q4_0':
            R, NC = (4, 1) if one else (2, 8)
            return self.go(f'gemv_q40_{NC}', (-(-rows // (8 * R)), -(-cols // NC), 1), 256, *self.w[name], x, y, *tail(n // 32))
        single = one and kind in ('Q4_K', 'Q6_K')
        self.go(FN[kind] + ('_1' if single else ''), (-(-rows // 16), 1 if single else -(-cols // 8), 1), 256, self.w[name], x, y, *tail(n // (32 if kind == 'Q8_0' else 256)))

    def _run(self, tokens, pos, slots, attend, all_logits, topk=0):
        import ops
        m, k, cols, E, FF = self.m, self.k27, len(tokens), self.m.n_embd, self.m.n_ff
        flat = np.concatenate(attend); meta = self.hmeta[1]
        meta[:cols] = slots; meta[cols:2 * cols + 1] = np.cumsum([0] + [len(a) for a in attend]); meta[2 * cols + 1:2 * cols + 1 + flat.size] = flat
        k.copy(self.dmeta, self.hmeta[0], (2 * cols + 1 + flat.size) * 4)
        dst, offs, rows = (P(self.dmeta.value + 4 * o) for o in (0, cols, 2 * cols + 1))
        for i, p in enumerate(pos):
            if p not in self._cs: self._cs[p] = ops.rope_table(p, m.hd, m.base, m.rope_ff)
            self.hcs[1][i] = self._cs[p]
        k.copy(self.dcs, self.hcs[0], cols * m.hd * 4)
        self.hX[1][:cols] = m.embed(tokens); k.copy(self.X, self.hX[0], cols * E * 4)
        lp = -(-max(len(a) for a in attend) // 32) * 32; G = m.n_head // m.n_kv
        fixed, per = 64 * (m.hd + 2) + 64 * 34 + 128, 4 * (m.hd + lp + lp // 8); hp = min(G, 32, (48 * 1024 - fixed) // per); parts = -(-G // hp)
        add = lambda: k.run('add_inplace', -(-cols * E // 256), 256, self.X, self.O, I(cols * E))
        norm = lambda x, w, n: self.go('rmsnorm_f32', n, 256, x, self.w[w], self.H, I(E), F(m.eps))
        for l in range(m.n_layer):
            pre = f'blk.{l}.'; kv = l * self.ctx * self.kvd * 2; Kl, Vl = P(self.Kc.value + kv), P(self.Vc.value + kv)
            norm(self.X, pre + 'attn_norm.weight', cols)
            for s, y, ld in (('q', self.Q, E), ('k', self.K, self.kvd), ('v', self.V, self.kvd)): self.mm(pre + f'attn_{s}.weight', self.H, y, cols, E, ld)
            k.run('rope_kv27', cols, 256, self.Q, self.K, self.V, *(self.w.get(pre + f'attn_{s}.bias', 0) for s in 'qkv'), self.dcs, dst,
                  I(m.n_head), I(m.n_kv), I(m.hd), I(int(m.neox)), Kl, Vl, I(self.ctx))
            k.run('attn27', cols * m.n_kv * parts, 32 * hp, self.Q, Kl, Vl, rows, offs, I(cols), I(m.n_head), I(m.n_kv), I(m.hd), I(self.ctx), I(lp), I(parts),
                  F(m.hd ** -0.5), self.A, shared=fixed + hp * per)
            self.mm(pre + 'attn_output.weight', self.A, self.O, cols, E, E); add()
            norm(self.X, pre + 'ffn_norm.weight', cols)
            self.mm(pre + 'ffn_gate.weight', self.H, self.G, cols, E, FF); self.mm(pre + 'ffn_up.weight', self.H, self.U, cols, E, FF)
            self.go('swiglu_f32', -(-cols * FF // 256), 256, self.G, self.U, self.H, I(cols * FF))
            self.mm(pre + 'ffn_down.weight', self.H, self.O, cols, FF, E); add()
        x, n = (self.X, cols) if all_logits else (P(self.X.value + (cols - 1) * E * 4), 1)
        norm(x, 'output_norm.weight', n)
        out = self.dlog if topk else self.hlogs[0] if all_logits else self.hlog[0]
        self.mm(m.out_name, self.H, out, n, E, self.nv)
        if topk: self.go('topk_lse', n, 1024, self.dlog, I(self.nv), I(topk), self.htk[0])
        check(rt.cudaStreamSynchronize(self.st))
        if topk: return self.htk[1][:n * (1 + 2 * topk)].reshape(n, 1 + 2 * topk).copy()
        return self.hlogs[1][:n] if all_logits else self.hlog[1]

    def tree_value(self, seq, max_nodes, sec_per_token, node_cost, k=3):
        """Best-first tree that stops when the next node stops paying for itself.

        A node with draft path probability p adds about p tokens to the pass and node_cost(nodes so far) + one draft step
        seconds. With r = seconds per token this session currently achieves, it raises tokens/s while p*r > its cost.
        On code almost every node qualifies, on a story only one or two do; no per-prompt setting is needed."""
        tie, heap, nodes, path = itertools.count(), [], [], {0: []}
        L = len(seq); base = np.arange(L, dtype=np.int32)
        def push(r, par, q):
            for j in range(k): heapq.heappush(heap, (-q * float(np.exp(float(r[1 + 2 * j]) - float(r[0]))), next(tie), int(r[2 + 2 * j]), par))
        if L > 1: self.sync(seq[:-1])
        push(self.forward_nodes_topk([seq[-1]], [L - 1], [L - 1], [base], k)[0], 0, 1.0); self.cache, self.n_past = list(seq), L
        while heap and len(nodes) < max_nodes:
            nv, _, t, par = heap[0]; i = len(nodes) + 1
            if -nv * sec_per_token <= node_cost(i): break
            heapq.heappop(heap); nodes.append((t, par)); path[i] = path[par] + [L + i - 1]
            # its children are worth a draft step only if the best of them could still join
            if i < max_nodes and -nv * sec_per_token > node_cost(i + 1) + self.step_s:
                t0 = time.perf_counter()
                push(self.forward_nodes_topk([t], [L - 1 + len(path[i])], [L + i - 1], [np.concatenate([base, path[i]]).astype(np.int32)], k)[0], i, -nv)
                self.step_s += 0.1 * (time.perf_counter() - t0 - self.step_s)
        return [t for t, _ in nodes], [p for _, p in nodes]
