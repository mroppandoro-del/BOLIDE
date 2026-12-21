"""GPU draft model: Llama 3.2 3B Q4_K_S held in VRAM, same interface as spec.Draft (sync / tree).

The draft only proposes tokens; the 70B verifies them exactly, so the draft may round differently from
llama.cpp (f32 activations, dequantize-on-the-fly kernels in draft.cu). Attention, RoPE and the f16 KV cache
reuse the glue.cu kernels. Logits of the last column are written straight into mapped host memory.
"""
import ctypes as c, sys
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize
import exact_ops as E
from glue import Glue
from gpu_wide import check, rt, cu, dmalloc, P, S, I, compile_module, ptr
from gpu_forward import pinned
from wide_tools import ROOT

F = c.c_float
GR = 2   # rows per warp in draft.cu gemv (#define GR)
ONE = {'Q4_K': 2, 'Q6_K': 2}   # single-column kernels: rows per warp (draft.cu gemv_*_1)
KIND = {'Q8_0': ('gemv_q80', 34), 'Q4_K': ('gemv_q4k', 144), 'Q5_K': ('gemv_q5k', 176), 'Q6_K': ('gemv_q6k', 210)}


class GpuDraft:
    def __init__(self, path, ctx=512, max_cols=64, stream=None):
        r = GGUFReader(str(path))
        f = lambda k: r.fields[k].parts[r.fields[k].data[0]].tolist()[0]
        self.n_layer = f('llama.block_count'); self.n_embd = f('llama.embedding_length')
        self.n_head = f('llama.attention.head_count'); self.n_kv = f('llama.attention.head_count_kv')
        self.ff = f('llama.feed_forward_length')
        self.hd = f('llama.attention.key_length') if 'llama.attention.key_length' in r.fields else self.n_embd // self.n_head
        self.eps = f('llama.attention.layer_norm_rms_epsilon'); self.base = f('llama.rope.freq_base')
        self.t = {t.name: (t.tensor_type.name, [int(s) for s in t.shape], np.asarray(t.data)) for t in r.tensors}
        self.rope_ff = np.ascontiguousarray(self.t['rope_freqs.weight'][2], np.float32) if 'rope_freqs.weight' in self.t else None
        self.nv = self.t['token_embd.weight'][1][1]
        self.ctx, self.max_cols = ctx, max_cols
        self.mod, _ = compile_module((ROOT / 'gen26/draft.cu').read_bytes(), b'draft.cu')
        self.gl = Glue()
        self.fns = {}
        self.st = stream
        if self.st is None:
            self.st = P(); check(rt.cudaStreamCreate(c.byref(self.st)))
        # weights to VRAM
        self.w = {}
        # matrices that share an input and a quant type are stored back to back, so a single-column step can
        # multiply them in one launch (self.fused); each keeps its own pointer for the per-matrix path
        groups, self.fused = [], {}
        for l in range(self.n_layer):
            pre = f'blk.{l}.'
            qkv = [pre + 'attn_q.weight', pre + 'attn_k.weight'] + ([pre + 'attn_v.weight'] if self.t[pre + 'attn_v.weight'][0] == self.t[pre + 'attn_q.weight'][0] else [])
            groups += [qkv, [pre + 'ffn_gate.weight', pre + 'ffn_up.weight']]
        grouped = {n for g in groups for n in g}
        for g in groups:
            if len({self.t[n][0] for n in g}) != 1:
                grouped -= set(g); continue
            arrs = [np.ascontiguousarray(self.t[n][2]) for n in g]
            d = dmalloc(sum(x.nbytes for x in arrs)); off = 0
            for n, x in zip(g, arrs):
                check(rt.cudaMemcpy(P(d.value + off), P(x.ctypes.data), S(x.nbytes), 1)); self.w[n] = P(d.value + off); off += x.nbytes
            self.fused[g[0]] = (d, sum(self.t[n][1][1] for n in g), len(g))
        for name, (kind, shape, data) in self.t.items():
            if name in ('rope_freqs.weight',) or name in grouped: continue
            arr = np.ascontiguousarray(data)
            if kind == 'F32': arr = arr.astype(np.float32)
            d = dmalloc(arr.nbytes); check(rt.cudaMemcpy(d, P(arr.ctypes.data), S(arr.nbytes), 1))
            self.w[name] = d
        self.kvd = self.n_kv * self.hd
        L = self.n_layer
        self.Kc = dmalloc(L * ctx * self.kvd * 2); self.Vc = dmalloc(L * self.kvd * ctx * 2)
        m, E_, FF = max_cols, self.n_embd, self.ff
        self.X = dmalloc(m * E_ * 4); self.H = dmalloc(m * FF * 4); self.A = dmalloc(m * E_ * 4)
        self.Q = dmalloc(m * E_ * 4); self.K = dmalloc(m * self.kvd * 4); self.V = dmalloc(m * self.kvd * 4)
        self.G = dmalloc(m * FF * 4); self.U = dmalloc(m * FF * 4); self.O = dmalloc(m * E_ * 4)
        self.hlog = pinned((self.nv,), np.float32)
        self.step_s = 0.012          # measured draft time per node (1B Q4_K_M, single-column kernels)
        self.head_rows = self.nv     # draft head: score only token ids < head_rows (the rest stay -inf)
        self.hlogs = pinned((16, self.nv), np.float32)     # logits of every node in forward_nodes
        self.dlog = dmalloc(16 * self.nv * 4); self.htk = pinned((16 * 17,), np.float32)
        self.hX = pinned((m, E_), np.float32)
        self.hmeta = pinned((4 * m + 2 * m * ctx + 16,), np.int32); self.dmeta = dmalloc(self.hmeta[1].nbytes)
        self.hcs = pinned((m, self.hd), np.float32); self.dcs = dmalloc(m * self.hd * 4)
        self._rope = {}
        self.n_past = 0
        self.cache = []
        self.one = True
        self.fuse = True               # single-column steps: q/k(/v) and gate/up in one launch each
        self.hlog[1][:] = -np.inf

    def f(self, name):
        if name not in self.fns: self.fns[name] = ptr(cu.cuModuleGetFunction, self.mod, name.encode())
        return self.fns[name]

    def launch(self, name, grid, block, args):
        vals = [a if isinstance(a, (P, I, F)) else P(a.value) for a in args]
        prm = (P * len(vals))(*(c.addressof(v) for v in vals))
        g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        check(cu.cuLaunchKernel(self.f(name), g[0], g[1], g[2], block, 1, 1, 0, self.st, prm, None), name)

    def mm(self, name, x, y, cols, ldx, ldy, rows=None):
        kind, shape, _ = self.t[name]
        fn, bs = KIND[kind]
        n, rows = shape[0], rows or shape[1]
        nblk = n // 32 if kind == 'Q8_0' else n // 256
        if cols == 1 and kind in ONE and self.one:     # single-column kernels
            self.launch(fn + '_1', (-(-rows // (8 * ONE[kind])), 1, 1), 256, [self.w[name], x, y, I(nblk), I(rows), I(cols), I(ldx), I(ldy)])
            return
        self.launch(fn, (-(-rows // (8 * GR)), -(-cols // 8), 1), 256, [self.w[name], x, y, I(nblk), I(rows), I(cols), I(ldx), I(ldy)])

    def rope_table(self, p):
        """cos/sin table for position p with this model's own rope factors (not exact_ops' shared cache)."""
        if p not in self._rope:
            crt = E._crt
            theta_scale = crt.powf(np.float32(self.base), np.float32(-2.0) / np.float32(self.hd))
            theta = np.float32(p); cs = np.empty(self.hd, np.float32)
            for i0 in range(0, self.hd, 2):
                ff = np.float32(1.0) if self.rope_ff is None else np.float32(self.rope_ff[i0 // 2])
                t = np.float32(theta / ff)
                cs[i0] = crt.cosf(t); cs[i0 + 1] = crt.sinf(t)
                theta = np.float32(theta * np.float32(theta_scale))
            self._rope[p] = cs
        return self._rope[p]

    def _forward(self, tokens):
        """Append a chain of tokens at n_past; returns logits after the last one (mapped host view)."""
        cols = len(tokens); P0 = self.n_past
        assert cols <= self.max_cols and P0 + cols <= self.ctx
        lg = self._run(tokens, list(range(P0, P0 + cols)), list(range(P0, P0 + cols)),
                       [np.arange(P0 + i + 1, dtype=np.int32) for i in range(cols)], all_logits=False)
        self.n_past = P0 + cols
        return lg

    def forward_nodes_topk(self, tokens, pos, slots, attend, k):
        """forward_nodes, but returns per node only (log-sum-exp, top-k logits, top-k ids), computed on the GPU."""
        return self._run(tokens, pos, slots, [np.asarray(a, np.int32) for a in attend], all_logits=True, topk=k)

    def forward_nodes(self, tokens, pos, slots, attend):
        """Tree nodes in one call: token i sits at rope position pos[i], writes KV slot slots[i] and attends to
        the slots in attend[i] (its prefix, its ancestors and itself). Leaves n_past and the cache list alone.
        Returns the logits of every node, shape (cols, n_vocab) (mapped host view)."""
        assert len(tokens) <= self.max_cols and max(slots) < self.ctx
        return self._run(tokens, pos, slots, [np.asarray(a, np.int32) for a in attend], all_logits=True)

    def _run(self, tokens, pos, slots, attend, all_logits, topk=0):
        cols = len(tokens)
        gl, st, E_ = self.gl, self.st, self.n_embd
        meta = self.hmeta[1]
        offs = np.zeros(cols + 1, np.int32); offs[1:] = np.cumsum([len(a) for a in attend])
        flat = np.concatenate(attend)
        meta[:cols] = np.asarray(slots, np.int32)
        meta[cols:2 * cols + 1] = offs
        meta[2 * cols + 1:2 * cols + 1 + flat.size] = flat
        gl.copy(self.dmeta, self.hmeta[0], (2 * cols + 1 + flat.size) * 4, st)
        d_dst, d_offs, d_flat = (P(self.dmeta.value + 4 * o) for o in (0, cols, 2 * cols + 1))
        for i in range(cols): self.hcs[1][i] = self.rope_table(pos[i])
        gl.copy(self.dcs, self.hcs[0], cols * self.hd * 4, st)
        kind, _, emb = self.t['token_embd.weight']
        self.hX[1][:cols] = dequantize(emb[np.asarray(tokens)], GGMLQuantizationType[kind]).reshape(cols, E_)
        gl.copy(self.X, self.hX[0], cols * E_ * 4, st)
        lpmax = -(-max(len(a) for a in attend) // 32) * 32
        scale = float(np.float32(1.0) / np.sqrt(np.float32(self.hd)))
        for l in range(self.n_layer):
            pre = f'blk.{l}.'
            self.launch('rmsnorm_f32', cols, 256, [self.X, self.w[pre + 'attn_norm.weight'], self.H, I(E_), F(self.eps)])
            fq = self.fused.get(pre + 'attn_q.weight') if (cols == 1 and self.fuse) else None
            if fq:     # one launch for q, k (and v): outputs land back to back in Q, then K and V point into it
                self.mm(pre + 'attn_q.weight', self.H, self.Q, 1, E_, fq[1], rows=fq[1])
                Kp = P(self.Q.value + E_ * 4)
                Vp = P(self.Q.value + (E_ + self.kvd) * 4) if fq[2] == 3 else self.V
                if fq[2] == 2: self.mm(pre + 'attn_v.weight', self.H, self.V, cols, E_, self.kvd)
            else:
                Kp, Vp = self.K, self.V
                self.mm(pre + 'attn_q.weight', self.H, self.Q, cols, E_, E_)
                self.mm(pre + 'attn_k.weight', self.H, self.K, cols, E_, self.kvd)
                self.mm(pre + 'attn_v.weight', self.H, self.V, cols, E_, self.kvd)
            Kl = P(self.Kc.value + l * self.ctx * self.kvd * 2); Vl = P(self.Vc.value + l * self.kvd * self.ctx * 2)
            gl.rope_kv(self.Q, Kp, Vp, self.dcs, d_dst, cols, self.n_head, self.n_kv, self.hd, Kl, Vl, self.ctx, st)
            gl.attn(self.Q, Kl, Vl, d_flat, d_offs, cols, self.n_head, self.n_kv, self.hd, self.ctx, lpmax, scale, self.A, st)
            self.mm(pre + 'attn_output.weight', self.A, self.O, cols, E_, E_)
            gl.add(self.X, self.O, cols * E_, st)
            self.launch('rmsnorm_f32', cols, 256, [self.X, self.w[pre + 'ffn_norm.weight'], self.H, I(E_), F(self.eps)])
            fg = self.fused.get(pre + 'ffn_gate.weight') if (cols == 1 and self.fuse) else None
            if fg:     # gate and up in one launch: up's outputs follow gate's in G
                self.mm(pre + 'ffn_gate.weight', self.H, self.G, 1, E_, fg[1], rows=fg[1])
                self.launch('swiglu_f32', -(-self.ff // 256), 256, [self.G, P(self.G.value + self.ff * 4), self.H, I(self.ff)])
            else:
                self.mm(pre + 'ffn_gate.weight', self.H, self.G, cols, E_, self.ff)
                self.mm(pre + 'ffn_up.weight', self.H, self.U, cols, E_, self.ff)
                self.launch('swiglu_f32', -(-cols * self.ff // 256), 256, [self.G, self.U, self.H, I(cols * self.ff)])
            self.mm(pre + 'ffn_down.weight', self.H, self.O, cols, self.ff, E_)
            gl.add(self.X, self.O, cols * E_, st)
        out = 'output.weight' if 'output.weight' in self.t else 'token_embd.weight'
        if all_logits:
            self.launch('rmsnorm_f32', cols, 256, [self.X, self.w['output_norm.weight'], self.H, I(E_), F(self.eps)])
            if topk:    # candidates computed on the GPU: per column (lse, top-k logits, ids); logits stay in VRAM
                self.mm(out, self.H, self.dlog, cols, E_, self.nv)
                self.launch('topk_lse', cols, 1024, [self.dlog, I(self.nv), I(topk), self.htk[0]])
                check(rt.cudaStreamSynchronize(st))
                return self.htk[1][:cols * (1 + 2 * topk)].reshape(cols, 1 + 2 * topk).copy()
            self.mm(out, self.H, self.hlogs[0], cols, E_, self.nv)
            check(rt.cudaStreamSynchronize(st))
            return self.hlogs[1][:cols]
        last = P(self.X.value + (cols - 1) * E_ * 4)
        self.launch('rmsnorm_f32', 1, 256, [last, self.w['output_norm.weight'], self.H, I(E_), F(self.eps)])
        self.mm(out, self.H, self.hlog[0], 1, E_, self.nv, rows=self.head_rows)
        check(rt.cudaStreamSynchronize(st))
        return self.hlog[1]

    def sync(self, seq):
        """Make the draft cache hold exactly seq; return logits after its last token."""
        n = 0
        while n < min(len(self.cache), len(seq) - 1) and self.cache[n] == seq[n]: n += 1
        self.cache = self.cache[:n]; self.n_past = n
        lg = None
        while n < len(seq):
            chunk = seq[n:n + self.max_cols]; lg = self._forward(chunk); self.cache += chunk; n += len(chunk)
        return lg

    def tree_budget(self, seq, budget, dmax=16, ksib=2):
        """Budgeted tree: the `budget` draft nodes with the highest path probability under the draft.
        The draft extends its top-1 chain; each level also offers its next `ksib` tokens as leaf
        siblings. A node's value is the draft probability of reaching it (product along its path);
        the top-`budget` values always form a chain prefix plus siblings hanging off that prefix.
        The chain stops early once its value can no longer make the top `budget`."""
        lg = self.sync(seq).copy()
        chain, sibs, P = [], [], 1.0
        for d in range(dmax):
            z = lg.astype(np.float64); z = np.exp(z - z.max()); z /= z.sum()
            t = int(np.argmax(lg))
            cand = np.argpartition(-z, ksib + 1)[:ksib + 1]
            cand = [int(s) for s in cand[np.argsort(-z[cand], kind='stable')] if int(s) != t][:ksib]
            sibs += [(P * z[s], d, s) for s in cand]
            P *= z[t]; chain.append((P, d, t))
            if sum(v > P for v, _, _ in chain[:-1] + sibs) >= budget: break
            if d < dmax - 1: lg = self._forward([t]).copy(); self.cache.append(t)
        pick = sorted(chain + sibs, key=lambda x: (-x[0], x[1]))[:budget]
        depth = 0                                   # chain prefix actually selected
        while depth < len(chain) and chain[depth] in pick: depth += 1
        keep_s = {(d, s) for v, d, s in pick if (v, d, s) in sibs and d <= depth}
        tokens, parents, cidx = [], [], [0]          # cidx[d] = index of the chain node feeding level d
        for d in range(depth + 1):
            par = cidx[d]
            if d < depth:
                tokens.append(chain[d][2]); parents.append(par); cidx.append(len(tokens))
            for v, dd, s in sibs:
                if dd == d and (d, s) in keep_s: tokens.append(s); parents.append(par)
        return tokens, parents

    def tree_best(self, seq, budget, k=3, temp=1.0):
        """Best-first tree: repeatedly add the candidate token with the highest path probability under the
        draft (probabilities raised to 1/temp), then run the draft on it to offer its top-k children.
        Any node can grow a subtree; the draft cache is re-synced to the branch being expanded."""
        import heapq
        def push(lg, par, P):
            z = lg.astype(np.float64) / temp; z = np.exp(z - z.max()); z /= z.sum()
            t = int(np.argmax(lg))
            top = np.argpartition(-z, k)[:k] if k < z.size else np.arange(z.size)
            for s in [t] + [int(s) for s in top[np.argsort(-z[top], kind='stable')] if int(s) != t][:k - 1]:
                heapq.heappush(heap, (-P * z[s], next(tie), s, par))
        heap, nodes, paths, tie = [], [], {0: []}, __import__('itertools').count()
        push(self.sync(seq), 0, 1.0)
        while len(nodes) < budget and heap:
            nv, _, s, par = heapq.heappop(heap)
            nodes.append((s, par)); idx = len(nodes); paths[idx] = paths[par] + [s]
            if len(nodes) < budget: push(self.sync(seq + paths[idx]), idx, -nv)
        return [t for t, _ in nodes], [p for _, p in nodes]

    def tree_adaptive(self, seq, max_nodes, node_cost, tok_s, k=3, min_nodes=1):
        """Best-first tree sized by value: the next best candidate (draft path probability p) joins only while
        p * tok_s >= node_cost[n] + draft cost, where node_cost[n] is the measured verify-time step from n to
        n+1 tree nodes (root included) and tok_s the time one committed token is worth."""
        import heapq, itertools
        tie = itertools.count()
        def push(lg, par, P):
            z = lg.astype(np.float64); z = np.exp(z - z.max()); z /= z.sum()
            t = int(np.argmax(lg))
            top = np.argpartition(-z, k)[:k]
            for s in [t] + [int(s) for s in top[np.argsort(-z[top], kind='stable')] if int(s) != t][:k - 1]:
                heapq.heappush(heap, (-P * z[s], next(tie), s, par))
        heap, nodes, paths = [], [], {0: []}
        push(self.sync(seq), 0, 1.0)
        while len(nodes) < max_nodes and heap:
            nv, _, s, par = heap[0]
            n = len(nodes) + 1                       # tree size now (root included)
            if len(nodes) >= min_nodes and -nv * tok_s < node_cost(n) + self.step_s: break
            heapq.heappop(heap)
            nodes.append((s, par)); idx = len(nodes); paths[idx] = paths[par] + [s]
            if len(nodes) < max_nodes: push(self.sync(seq + paths[idx]), idx, -nv)
        return [t for t, _ in nodes], [p for _, p in nodes]

    @staticmethod
    def lookup(seq, max_len, min_match=2, max_match=8):
        """Prompt lookup: the tokens that followed the most recent earlier occurrence of seq's longest suffix
        (min_match..max_match tokens). Returns up to max_len tokens, or []."""
        n = len(seq)
        for m in range(min(max_match, n - 1), min_match - 1, -1):
            suf = seq[n - m:]
            for i in range(n - m - 1, -1, -1):
                if seq[i:i + m] == suf:
                    return seq[i + m:i + m + max_len]
        return []

    def tree_lookup(self, seq, budget, extra, k=3, min_match=2):
        """Best-first tree of `budget` draft nodes, plus up to `extra` nodes from prompt lookup merged in as a
        chain from the root (shared prefixes reuse existing nodes; new tokens become new nodes)."""
        tokens, parents = self.tree_best(seq, budget, k=k)
        cont = self.lookup(seq, extra, min_match)
        cur, added = 0, 0
        for t in cont:
            kid = next((i + 1 for i, (tk, p) in enumerate(zip(tokens, parents)) if p == cur and tk == t), None)
            if kid is None:
                if added >= extra: break
                tokens.append(t); parents.append(cur); kid = len(tokens); added += 1
            cur = kid
        return tokens, parents

    def tree_fast(self, seq, budget, k=3):
        """tree_best with the same selection rule, built without re-syncing the cache: every node is one
        single-column step in its own KV slot (tree attention over seq and its ancestors), and the candidates
        come from the GPU (log-sum-exp and top-k per node)."""
        import heapq, itertools
        tie = itertools.count()
        L = len(seq)
        def push(r, par, P):
            lse = float(r[0])
            for j in range(k):
                heapq.heappush(heap, (-P * float(np.exp(np.float64(r[1 + 2 * j]) - lse)), next(tie), int(r[2 + 2 * j]), par))
        heap, nodes, path, val = [], [], {0: []}, {}
        base = np.arange(L, dtype=np.int32)
        self.sync(seq[:-1])
        r0 = self.forward_nodes_topk([seq[-1]], [L - 1], [L - 1], [base], k)[0]
        self.cache = list(seq); self.n_past = L
        push(r0, 0, 1.0)
        while len(nodes) < budget and heap:
            nv, _, s, par = heapq.heappop(heap)
            nodes.append((s, par)); idx = len(nodes); path[idx] = path[par] + [L + idx - 1]; val[idx] = -nv
            if len(nodes) < budget:
                r = self.forward_nodes_topk([s], [L - 1 + len(path[idx])], [L + idx - 1], [np.concatenate([base, path[idx]])], k)[0]
                push(r, idx, -nv)
        return [t for t, _ in nodes], [p for _, p in nodes]

    def tree_best_batched(self, seq, budget, k=3, m=3, temp=1.0):
        """Best-first tree grown m nodes per draft call: the m best candidates join the tree together and one
        batched draft call (tree attention: each node sees seq, its ancestors and itself) scores all of them.
        Nodes live in scratch KV slots after seq; the cache list is untouched."""
        import heapq, itertools
        tie = itertools.count()
        L = len(seq)
        def push(lg, par, P):
            z = lg.astype(np.float64) / temp; z = np.exp(z - z.max()); z /= z.sum()
            t = int(np.argmax(lg))
            top = np.argpartition(-z, k)[:k]
            for s in [t] + [int(s) for s in top[np.argsort(-z[top], kind='stable')] if int(s) != t][:k - 1]:
                heapq.heappush(heap, (-P * z[s], next(tie), s, par))
        heap, nodes, path, val = [], [], {0: []}, {0: 1.0}
        push(self.sync(seq), 0, 1.0)
        base = np.arange(L, dtype=np.int32)
        while len(nodes) < budget and heap:
            batch = []
            while heap and len(batch) < m and len(nodes) < budget:
                nv, _, s, par = heapq.heappop(heap)
                nodes.append((s, par)); idx = len(nodes)
                path[idx] = path[par] + [L + idx - 1]; val[idx] = -nv; batch.append(idx)
            if len(nodes) >= budget: break
            lg = self.forward_nodes([nodes[i - 1][0] for i in batch], [L - 1 + len(path[i]) for i in batch],
                                    [L + i - 1 for i in batch], [np.concatenate([base, path[i]]) for i in batch])
            for j, i in enumerate(batch): push(lg[j], i, val[i])
        return [t for t, _ in nodes], [p for _, p in nodes]

    def tree(self, seq, depth, width, min_p=0.0, min_depth=2, branch=None, branch_p=0.0, max_sib=3):
        """Same contract as spec.Draft.tree; with `branch`, only the first `branch` levels get siblings;
        with `branch_p`, a level gets its runner-up as a sibling only when the draft's top-1 probability is
        below branch_p (at most max_sib siblings per tree)."""
        lg = self.sync(seq).copy()
        tokens, parents, parent = [], [], 0
        nsib = 0
        for d in range(depth):
            wd = width if (branch is None or d < branch) else 1
            if branch_p > 0:
                z = lg.astype(np.float64); z = np.exp(z - z.max()); p1 = 1.0 / z.sum()
                wd = 2 if (p1 < branch_p and nsib < max_sib) else 1
                nsib += wd - 1
            top = np.argsort(-lg)[:wd] if wd > 1 else [int(np.argmax(lg))]
            base = len(tokens) + 1
            for t in top:
                tokens.append(int(t)); parents.append(parent)
            parent = base
            if min_p > 0 and d + 1 >= min_depth:
                z = lg - lg[top[0]]
                if 1.0 / np.exp(z.astype(np.float64)).sum() < min_p: break
            if d < depth - 1:
                lg = self._forward([int(top[0])]).copy(); self.cache.append(int(top[0]))
        return tokens, parents
