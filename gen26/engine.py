"""BOLIDE engine (Gen 26): Llama forward pass that reproduces llama.cpp 49bfdde CPU decoding
bit-for-bit (reference config: f16 KV cache, no flash attention, no weight repacking) and is
batch-invariant by construction: every column (token) is computed with exactly the arithmetic
of a single-token decode, so a wide or tree-shaped verification pass returns the same logits
as sequential decoding.

Columns: forward(tokens, parents) evaluates a batch of new tokens appended after the committed
cache. parents[i] is the batch index of token i's parent (-1 = attaches to the committed prefix).
Chains use parents = [-1, 0, 1, ...]; trees use any forest.
"""
import ctypes as c, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / 'gen23'), str(ROOT / '.deps')]
from wide_tools import kernel, Prepared, MODEL
import exact_ops as E
import ggml_ref as R
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize

TYPE = {'F32': 0, 'F16': 1, 'Q2_K': 10, 'Q4_K': 12, 'Q5_K': 13, 'IQ2_XXS': 16}
BLOCK = {'Q2_K': (256, 84), 'Q4_K': (256, 144), 'Q5_K': (256, 176), 'IQ2_XXS': (256, 66)}


class Traits(c.Structure):
    _fields_ = [('from_float', c.c_void_p), ('vec_dot', c.c_void_p), ('vec_dot_type', c.c_int), ('nrows', c.c_int64)]


class Engine:
    def __init__(self, path=MODEL, ctx=1024, threads=8):
        self.path, self.ctx, self.threads = Path(path), ctx, threads
        r = GGUFReader(str(self.path))
        f = lambda k: r.fields[k].parts[r.fields[k].data[0]].tolist()[0]
        self.n_layer = f('llama.block_count'); self.n_embd = f('llama.embedding_length')
        self.n_head = f('llama.attention.head_count'); self.n_kv = f('llama.attention.head_count_kv')
        self.hd = self.n_embd // self.n_head; self.eps = f('llama.attention.layer_norm_rms_epsilon')
        self.base = f('llama.rope.freq_base'); self.n_vocab = len(r.fields['tokenizer.ggml.tokens'].data)
        self.t = {}
        for t in r.tensors:
            self.t[t.name] = (t.tensor_type.name, [int(s) for s in t.shape], np.asarray(t.data))
        self.rope_ff = np.ascontiguousarray(self.t['rope_freqs.weight'][2], np.float32) if 'rope_freqs.weight' in self.t else None
        self.lib = kernel()
        self.lib.vec_rows.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p,
                                      c.c_size_t, c.c_size_t, c.c_void_p, c.c_size_t]
        tr = R.cpu.ggml_get_type_traits_cpu; tr.restype = c.POINTER(Traits); tr.argtypes = [c.c_int]
        self.lib.g_attn.argtypes = [c.c_size_t, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t,
                                    c.c_void_p, c.c_size_t, c.c_float, c.c_void_p, c.c_size_t]
        self.lib.g_attn.restype = None
        self.lib.g_attn_batch.argtypes = [c.c_size_t, c.c_size_t, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_void_p,
                                          c.c_size_t, c.c_void_p, c.c_void_p, c.c_float, c.c_void_p, c.c_size_t]
        self.lib.g_attn_batch.restype = None
        self.lib.g_quant_rows.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_size_t]
        self.lib.g_quant_rows.restype = None
        self.dot = {k: tr(v).contents.vec_dot for k, v in TYPE.items() if k in BLOCK}
        self.quant8 = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)(tr(15).contents.from_float)
        self.pool = ThreadPoolExecutor(threads)
        self.K = [np.zeros((ctx, self.n_kv, self.hd), np.float16) for _ in range(self.n_layer)]
        self.V = [np.zeros((self.n_kv, self.hd, ctx), np.float16) for _ in range(self.n_layer)]
        self.n_past = 0
        self.prof = {}
        self.gpu = None
        self.gf = None
        self.draft = None
        self.kq_gpu_min = 24          # K-quant matmuls go to the GPU only for passes at least this wide
        self.on_gpu = set()
        self.cpu_frac_for = lambda cols: None   # per-pass CPU share policy (None = base share)

    def enable_gpu(self, glue=False, glue_ctx=512, draft_path=None, **kw):
        from gpu_exec import GpuIQ2
        if draft_path is not None:     # GPU draft first; the 70B's VRAM residency gets what is left
            from gpu_draft import GpuDraft
            from gpu_wide import rt, check
            self.draft = GpuDraft(draft_path)
            free, total = c.c_size_t(), c.c_size_t(); check(rt.cudaMemGetInfo(c.byref(free), c.byref(total)))
            kw.setdefault('raw_slots', 32); kw.setdefault('dec_slots', 2); kw.setdefault('max_cols', 64)
            reserve = kw['raw_slots'] * 16e6 + 0.75e9          # ring + decode slots, glue buffers, KV cache, margin
            kw.setdefault('resident_gb', max(0.0, (free.value - reserve) / 1e9))
            kw['pin_skip'] = ('output.weight',)
        self.gpu = GpuIQ2(self, **kw)
        if glue:                       # v3 pipeline: GPU-resident forward (exact glue kernels, KV cache in VRAM)
            from gpu_forward import GpuForward
            self.gf = GpuForward(self, ctx=glue_ctx)
        return self.gpu

    def quant_order(self):
        """Every quantized matmul of a pass, in execution order (all go through the GPU executor)."""
        order = []
        for l in range(self.n_layer):
            for m in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'):
                order.append(f'blk.{l}.{m}.weight')
        return order + ['output.weight']

    def iq2_order(self):
        order = []
        for l in range(self.n_layer):
            for m in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'):
                k = f'blk.{l}.{m}.weight'
                if self.t[k][0] == 'IQ2_XXS': order.append(k)
        return order

    # ---- matmuls -------------------------------------------------------------------------
    def q8(self, X):
        cols, n = X.shape
        q = np.empty((cols, n // 256, 292), np.uint8)
        X = np.ascontiguousarray(X, np.float32)
        self.lib.g_quant_rows(c.cast(self.quant8, c.c_void_p), cols, n, X.ctypes.data, q.ctypes.data, (n // 256) * 292,
                              min(self.threads, cols))
        return q

    def mm(self, name, X):
        t0 = time.perf_counter()
        kind, shape, w = self.t[name]
        n, rows = shape
        q = self.q8(X)
        cols = X.shape[0]
        y = np.empty((cols, rows), np.float32)
        step = -(-rows // self.threads); step = -(-step // 4) * 4
        parts = [(lo, min(rows, lo + step)) for lo in range(0, rows, step)]
        if self.gpu is not None and name in self.on_gpu:
            self.prof['q8'] = self.prof.get('q8', 0) + time.perf_counter() - t0
            t1 = time.perf_counter(); pq = Prepared(q) if self.gpu.cpu_rows(name, self.gpu.pass_frac) else None
            self.prof['prep'] = self.prof.get('prep', 0) + time.perf_counter() - t1
            self.gpu.mm(name, q, pq, y, self.pool, self.lib)
            self.prof['gpu_mm'] = self.prof.get('gpu_mm', 0) + time.perf_counter() - t0
            return y
        if kind == 'IQ2_XXS':
            prep = Prepared(q)
            futs = [self.pool.submit(prep.run, self.lib, w, y, lo, hi, rows) for lo, hi in parts]
        else:
            rb = w.shape[1]
            def job(lo, hi):
                self.lib.vec_rows(self.dot[kind], n, hi - lo, w.ctypes.data + lo * rb, rb, q.ctypes.data,
                                  q.shape[1] * 292, cols, y.ctypes.data + 4 * lo, rows)
            futs = [self.pool.submit(job, lo, hi) for lo, hi in parts]
        for fu in futs: fu.result()
        self.prof[kind] = self.prof.get(kind, 0) + time.perf_counter() - t0
        return y

    def mm_many(self, names, X):
        """Several matmuls on the same input: quantize once; on the GPU path, one upload and one sync."""
        if self.gpu is None or not all(n in self.on_gpu for n in names):
            return [self.mm(n, X) for n in names]
        t0 = time.perf_counter()
        q = self.q8(X)
        cols = X.shape[0]
        need = any(self.gpu.cpu_rows(n, self.gpu.pass_frac) for n in names)
        pq = Prepared(q) if need else None
        ys = [np.empty((cols, self.t[n][1][1]), np.float32) for n in names]
        self.gpu.mm_many(names, q, pq, ys, self.pool, self.lib)
        self.prof['gpu_mm'] = self.prof.get('gpu_mm', 0) + time.perf_counter() - t0
        return ys

    def norm_w(self, name):
        return np.asarray(self.t[name][2], np.float32)

    # ---- attention -----------------------------------------------------------------------
    def attend(self, layer, q, rows_of):
        """Exact decode-path attention in Rust (same arithmetic as attend_ref)."""
        q = np.ascontiguousarray(q, np.float32)
        out = np.empty((q.shape[0], self.n_embd), np.float32)
        scale = float(np.float32(1.0) / np.sqrt(np.float32(self.hd)))
        K, V = self.K[layer], self.V[layer]
        flat = np.ascontiguousarray(np.concatenate([np.asarray(r, np.int64) for r in rows_of]))
        offs = np.zeros(len(rows_of) + 1, np.int64); np.cumsum([len(r) for r in rows_of], out=offs[1:])
        self.lib.g_attn_batch(len(rows_of), self.n_head, self.n_kv, self.hd, q.ctypes.data, K.ctypes.data, V.ctypes.data,
                              self.ctx, flat.ctypes.data, offs.ctypes.data, scale, out.ctypes.data, self.threads)
        return out

    def attend_ref(self, layer, q, rows_of):
        """q: (cols, n_head, hd) f32 after RoPE. rows_of[i]: cache rows column i attends to, in position order."""
        K, V = self.K[layer], self.V[layer]
        out = np.empty((q.shape[0], self.n_embd), np.float32)
        g = self.n_head // self.n_kv
        scale = float(np.float32(1.0) / np.sqrt(np.float32(self.hd)))
        for i, rows in enumerate(rows_of):
            L = len(rows); Lp = -(-L // 32) * 32   # llama.cpp pads n_kv to 256; zeros beyond L are exact no-ops
            idx = np.zeros(Lp, np.int64); idx[:L] = rows
            k = K[idx].astype(np.float32)                  # (Lp, n_kv, hd)
            if Lp > L: k[L:] = 0
            qh = q[i].astype(np.float16).astype(np.float32).reshape(self.n_kv, g, self.hd)
            prod = k.transpose(1, 0, 2)[:, None, :, :] * qh[:, :, None, :]   # (n_kv, g, Lp, hd) exact
            kq = E.dot_f16_order(prod).reshape(self.n_head, Lp)   # decode path: ggml_vec_dot_f16 (sgemm needs n>=2)
            mask = np.zeros((self.n_head, Lp), np.float32); mask[:, L:] = -np.inf
            p = E.softmax_rows(kq, scale, mask)
            p16 = p.astype(np.float16).astype(np.float32).reshape(self.n_kv, g, Lp)
            v = V[:, :, idx].astype(np.float32)            # (n_kv, hd, Lp)
            if Lp > L: v[:, :, L:] = 0
            prod = v[:, None, :, :] * p16[:, :, None, :]    # (n_kv, g, hd, Lp)
            out[i] = E.dot_f16_order(prod).reshape(self.n_embd)
        return out

    # ---- forward -------------------------------------------------------------------------
    def forward(self, tokens, parents=None):
        """Evaluate new tokens after the committed prefix. Returns logits (cols, vocab) f32.
        New K/V go to cache rows n_past+i; call commit() to keep a path."""
        cols = len(tokens)
        parents = list(range(-1, cols - 1)) if parents is None else list(parents)
        if self.gf is not None:
            return self.gf.forward(tokens, parents)
        P = self.n_past
        if P + cols > self.ctx: raise ValueError('context full')
        depth = []
        for i, p in enumerate(parents):
            assert p < i
            depth.append(0 if p < 0 else depth[p] + 1)
        chain = []
        for i, p in enumerate(parents):
            chain.append(([] if p < 0 else chain[p]) + [i])
        rows_of = [list(range(P)) + [P + j for j in ch] for ch in chain]
        pos = np.array([P + d for d in depth], np.int32)
        self.on_gpu = set()
        if self.gpu is not None and cols >= 2:
            order = [k for k in self.quant_order() if self.t[k][0] == 'IQ2_XXS' or cols >= self.kq_gpu_min or k in self.gpu.dev]
            self.on_gpu = set(order)
            self.gpu.begin_pass(order, self.cpu_frac_for(cols), cols)
        emb_kind, _, emb = self.t['token_embd.weight']
        x = dequantize(emb[np.asarray(tokens)], GGMLQuantizationType[emb_kind]).reshape(cols, self.n_embd).astype(np.float32)
        for l in range(self.n_layer):
            pre = f'blk.{l}.'
            h = E.rms_norm(x, self.eps) * self.norm_w(pre + 'attn_norm.weight')
            q, k, v = self.mm_many([pre + 'attn_q.weight', pre + 'attn_k.weight', pre + 'attn_v.weight'], h)
            q = q.reshape(cols, self.n_head, self.hd); k = k.reshape(cols, self.n_kv, self.hd); v = v.reshape(cols, self.n_kv, self.hd)
            q = E.rope_norm(q, pos, self.hd, self.base, self.rope_ff)
            k = E.rope_norm(k, pos, self.hd, self.base, self.rope_ff)
            self.K[l][P:P + cols] = k.astype(np.float16)
            self.V[l][:, :, P:P + cols] = v.astype(np.float16).transpose(1, 2, 0)
            t0 = time.perf_counter()
            a = self.attend(l, q, rows_of)
            self.prof['attn'] = self.prof.get('attn', 0) + time.perf_counter() - t0
            x = x + self.mm(pre + 'attn_output.weight', a)
            h = E.rms_norm(x, self.eps) * self.norm_w(pre + 'ffn_norm.weight')
            gt, up = self.mm_many([pre + 'ffn_gate.weight', pre + 'ffn_up.weight'], h)
            x = x + self.mm(pre + 'ffn_down.weight', E.swiglu(gt, up))
        h = E.rms_norm(x, self.eps) * self.norm_w('output_norm.weight')
        return self.mm('output.weight', h)

    def commit(self, batch_indices):
        """Keep the given batch columns (a root-to-leaf chain, in order) as the new committed tokens."""
        if self.gf is not None:
            return self.gf.commit(batch_indices)
        P = self.n_past
        for j, b in enumerate(batch_indices):
            if b != j:
                for l in range(self.n_layer):
                    self.K[l][P + j] = self.K[l][P + b]
                    self.V[l][:, :, P + j] = self.V[l][:, :, P + b]
        self.n_past = P + len(batch_indices)

    def rewind(self, n):
        self.n_past = n
