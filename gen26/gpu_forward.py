"""GPU-resident exact forward pass (Gen 26 v3 pipeline).

The residual stream, the f16 KV cache and every per-layer op (RMS norm, q8_K quantization, RoPE, attention,
SwiGLU, residual adds) stay on the GPU, computed by the exact kernels of glue.cu. The CPU only
  * computes its row share (`cpu_frac`) of the IQ2 matmuls with the AVX2 wide kernel: it waits until the
    GPU has quantized the activations, copies them down (a few KB per column), and sends its rows back
    while the GPU computes the rest;
  * enqueues work. Nothing else waits for the CPU, so a pass approaches max(PCIe stream, GPU compute).
Every op reproduces the llama.cpp 49bfdde CPU decode arithmetic, so logits stay bit-identical.
"""
import ctypes as c, time
import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize
import exact_ops as E
from glue import Glue
from gpu_exec import BLOCK, pinned_copy, mk_event
from gpu_wide import check, rt, dmalloc, P, S, I
from wide_tools import Prepared, AS


class ShareTask(c.Structure):
    _fields_ = [('n', c.c_size_t), ('rows', c.c_size_t), ('p', c.c_void_p), ('row_bytes', c.c_size_t), ('y', c.c_void_p),
                ('ld', c.c_size_t), ('kind', c.c_int)]


def pinned(shape, dtype):
    """Mapped page-locked host array: (device pointer, numpy view of the given dtype). GPU kernels read and
    write it directly over PCIe, so small transfers never wait behind the bulk weight copies."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    h = P(); check(rt.cudaHostAlloc(c.byref(h), S(max(n, 16)), 2), 'cudaHostAlloc mapped')
    d = P(); check(rt.cudaHostGetDevicePointer(c.byref(d), h, 0), 'cudaHostGetDevicePointer')
    raw = np.ctypeslib.as_array(c.cast(h, c.POINTER(c.c_uint8)), shape=(max(n, 16),))
    return d, raw[:n].view(dtype).reshape(shape)


class GpuForward:
    def __init__(self, eng, ctx=512, max_cols=64):
        self.e, self.g = eng, eng.gpu
        self.gl = Glue()
        self.ctx, self.max_cols = ctx, max_cols
        e = eng
        self.kvd = e.n_kv * e.hd
        L = e.n_layer
        self.Kc = dmalloc(L * ctx * self.kvd * 2); self.Vc = dmalloc(L * self.kvd * ctx * 2)
        check(rt.cudaMemset(self.Kc, 0, S(L * ctx * self.kvd * 2))); check(rt.cudaMemset(self.Vc, 0, S(L * ctx * self.kvd * 2)))
        self.kvtmp = dmalloc(L * max_cols * 2 * self.kvd * 2)
        F = e.n_embd; FF = e.t['blk.0.ffn_gate.weight'][1][1]
        self.FF = FF
        m = max_cols
        self.dX = dmalloc(m * F * 4); self.dA = dmalloc(m * F * 4); self.dH = dmalloc(m * FF * 4)
        self.dq8 = dmalloc(m * (FF // 256) * 292)
        self.Y = {s: dmalloc(m * n * 4) for s, n in
                  dict(q=F, k=self.kvd, v=self.kvd, o=F, gate=FF, up=FF, down=F).items()}
        self.norms = {}
        for l in range(L):
            for nm in ('attn_norm', 'ffn_norm'):
                k = f'blk.{l}.{nm}.weight'; w = e.norm_w(k); d = dmalloc(w.nbytes)
                check(rt.cudaMemcpy(d, P(w.ctypes.data), S(w.nbytes), 1)); self.norms[k] = d
        w = e.norm_w('output_norm.weight'); self.norms['output_norm.weight'] = d = dmalloc(w.nbytes)
        check(rt.cudaMemcpy(d, P(w.ctypes.data), S(w.nbytes), 1))
        self.hq8 = pinned((m, FF // 256, 292), np.uint8)
        self.hact = pinned((m, FF // 256, AS), np.uint8)    # CPU-kernel activations (mapped host copy)
        self.dact = dmalloc(m * (FF // 256) * AS)               # written by q8_rows in VRAM, then one coalesced copy
        self.fixoff = np.zeros(m * (FF // 256) + 1, np.uint32); self.fixpos = np.zeros(1, np.uint16)   # q8_K never emits -128
        self.hy = {}           # pinned CPU-share outputs per matmul slot
        for s in ('q', 'k', 'v', 'o', 'gate', 'up', 'down'):
            cr = max(self.g.cpu_rows(f'blk.{l}.{"attn_" + s if s in ("q", "k", "v") else ("attn_output" if s == "o" else "ffn_" + s)}.weight')
                     for l in range(L))
            self.hy[s] = pinned((m, max(cr, 1)), np.float32)
        self.hmeta = pinned((4 * m + 2 * m * ctx + 16,), np.int32)
        self.dmeta = dmalloc(self.hmeta[1].nbytes)
        self.hcs = pinned((m, e.hd), np.float32); self.dcs = dmalloc(m * e.hd * 4)
        self.hX = pinned((m, F), np.float32); self.hH = pinned((m, F), np.float32)
        self.capture, self.features = False, None
        self.eq = mk_event()
        import os
        self.share_threads = int(os.environ.get("BOLIDE_SHARE_THREADS", 16))   # persistent Rust workers incl. hyperthreads (fixed at first use)
        eng.lib.share_run.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_void_p, c.c_size_t, c.c_void_p,
                                      c.c_void_p, c.c_int, c.c_size_t]
        eng.lib.share_run.restype = None
        self.prof = {}

    # ---- one group of matmuls on the same quantized input ----------------------------------
    def group(self, slots, names, cols, n_in):
        g, e, T = self.g, self.e, time.perf_counter
        t0 = T()
        crs = [g.cpu_rows(n, g.pass_frac) for n in names]
        st = g.comp_s
        if any(crs):
            nb = n_in // 256
            self.gl.copy(self.hact[0], self.dact, cols * nb * AS, st)
            check(rt.cudaEventRecord(self.eq, st))
        for name, s, cr in zip(names, slots, crs):
            w = e.t[name][2]; rows, rb = w.shape
            nbk = rb // BLOCK[g.kind[name]]
            while g.n_use < len(g.sched) and g.sched[g.n_use][0] == name:
                g._pump()
                i = g.n_use; _, lo, hi = g.sched[i]
                out_ptr = P(self.Y[s].value + 4 * lo)
                if g.nd[i]:
                    d = g.dslot[i]
                    check(rt.cudaStreamWaitEvent(st, g.dec_ready[d], 0))
                    g._gemm(name, g.dec[d], nbk, hi - lo, cols, out_ptr, rows, st)
                    check(rt.cudaEventRecord(g.dec_free[d], st))
                else:
                    kind, src = g.raw_of[i]
                    if kind == 'ring':
                        check(rt.cudaStreamWaitEvent(st, g.raw_ready[src], 0))
                        g._fused(g.raw[src], nbk, hi - lo, cols, out_ptr, rows, st, g.kind[name])
                        check(rt.cudaEventRecord(g.raw_free[src], st)); g.raw_pending[src] = False
                    else:
                        g._fused(src, nbk, hi - lo, cols, out_ptr, rows, st, g.kind[name])
                g.n_use += 1
        g._pump()
        t1 = T(); self.prof['issue'] = self.prof.get('issue', 0) + t1 - t0
        if any(crs):
            check(rt.cudaEventSynchronize(self.eq))
            t2 = T(); self.prof['wait_q8'] = self.prof.get('wait_q8', 0) + t2 - t1
            nb = n_in // 256
            tasks = [ShareTask(n_in, cr, e.t[name][2].ctypes.data, e.t[name][2].shape[1], self.hy[s][1].ctypes.data, cr, 0)
                     for name, s, cr in zip(names, slots, crs) if cr]
            arr = (ShareTask * len(tasks))(*tasks)
            # one call: Rust persistent pool, 32-row chunks from an atomic counter (wide.rs share_run)
            e.lib.share_run(arr, len(tasks), 32, self.hact[1].ctypes.data, None, cols, self.fixoff.ctypes.data,
                            self.fixpos.ctypes.data, 0, self.share_threads)
            t3 = T(); self.prof['cpu_share'] = self.prof.get('cpu_share', 0) + t3 - t2
            key = slots[0]; self.prof['c_' + key] = self.prof.get('c_' + key, 0) + t3 - t2; self.prof['w_' + key] = self.prof.get('w_' + key, 0) + t2 - t1
            for name, s, cr in zip(names, slots, crs):
                if not cr: continue
                rows = e.t[name][2].shape[0]
                self.gl.merge(self.Y[s], rows, self.hy[s][0], cr, cols, st)

    # ---- forward -------------------------------------------------------------------------------
    def forward(self, tokens, parents):
        e, g, gl = self.e, self.g, self.gl
        T = time.perf_counter
        cols = len(tokens)
        assert cols <= self.max_cols
        P0 = e.n_past
        if P0 + cols > self.ctx: raise ValueError('context full')
        depth, chain = [], []
        for i, p in enumerate(parents):
            depth.append(0 if p < 0 else depth[p] + 1)
            chain.append(([] if p < 0 else chain[p]) + [i])
        rows_of = [list(range(P0)) + [P0 + j for j in ch] for ch in chain]
        pos = [P0 + d for d in depth]
        # every layer matmul runs here (resident or streamed through the ring); output.weight on the CPU
        order = [k for k in e.quant_order() if k != 'output.weight']
        e.on_gpu = set()
        g.begin_pass(order, e.cpu_frac_for(cols), cols)
        st = g.comp_s
        # per-pass metadata: dst rows, offsets, flat rows; RoPE tables
        meta = self.hmeta[1]
        flat = np.concatenate([np.asarray(r, np.int32) for r in rows_of])
        offs = np.zeros(cols + 1, np.int32); np.cumsum([len(r) for r in rows_of], out=offs[1:])
        o_dst, o_offs, o_flat = 0, cols, 2 * cols + 1
        meta[o_dst:o_dst + cols] = np.arange(P0, P0 + cols, dtype=np.int32)
        meta[o_offs:o_offs + cols + 1] = offs
        meta[o_flat:o_flat + flat.size] = flat
        nmeta = o_flat + flat.size
        gl.copy(self.dmeta, self.hmeta[0], nmeta * 4, st)
        d_dst, d_offs, d_flat = (P(self.dmeta.value + 4 * o) for o in (o_dst, o_offs, o_flat))
        for i, p in enumerate(pos): self.hcs[1][i] = E.rope_cache(p, e.hd, e.base, e.rope_ff)
        gl.copy(self.dcs, self.hcs[0], cols * e.hd * 4, st)
        emb_kind, _, emb = e.t['token_embd.weight']
        self.hX[1][:cols] = dequantize(emb[np.asarray(tokens)], GGMLQuantizationType[emb_kind]).reshape(cols, e.n_embd)
        gl.copy(self.dX, self.hX[0], cols * e.n_embd * 4, st)
        lpmax = max(-(-len(r) // 32) * 32 for r in rows_of)
        scale = float(np.float32(1.0) / np.sqrt(np.float32(e.hd)))
        F, FF, nX = e.n_embd, self.FF, cols * e.n_embd
        L = e.n_layer
        for l in range(L):
            pre = f'blk.{l}.'
            gl.q8_rows(self.dX, self.norms[pre + 'attn_norm.weight'], 1, e.eps, F, cols, self.dH, self.dq8, g.xa, g.xd, g.xb, st, self.dact)
            self.group(('q', 'k', 'v'), [pre + 'attn_q.weight', pre + 'attn_k.weight', pre + 'attn_v.weight'], cols, F)
            Kl = P(self.Kc.value + l * self.ctx * self.kvd * 2); Vl = P(self.Vc.value + l * self.kvd * self.ctx * 2)
            gl.rope_kv(self.Y['q'], self.Y['k'], self.Y['v'], self.dcs, d_dst, cols, e.n_head, e.n_kv, e.hd, Kl, Vl, self.ctx, st)
            gl.attn(self.Y['q'], Kl, Vl, d_flat, d_offs, cols, e.n_head, e.n_kv, e.hd, self.ctx, lpmax, scale, self.dA, st)
            gl.q8_rows(self.dA, None, 0, e.eps, F, cols, self.dH, self.dq8, g.xa, g.xd, g.xb, st, self.dact)
            self.group(('o',), [pre + 'attn_output.weight'], cols, F)
            gl.add(self.dX, self.Y['o'], nX, st)
            gl.q8_rows(self.dX, self.norms[pre + 'ffn_norm.weight'], 1, e.eps, F, cols, self.dH, self.dq8, g.xa, g.xd, g.xb, st, self.dact)
            self.group(('gate', 'up'), [pre + 'ffn_gate.weight', pre + 'ffn_up.weight'], cols, F)
            gl.q8_rows(self.Y['gate'], self.Y['up'], 2, e.eps, FF, cols, self.dH, self.dq8, g.xa, g.xd, g.xb, st, self.dact)
            self.group(('down',), [pre + 'ffn_down.weight'], cols, FF)
            gl.add(self.dX, self.Y['down'], nX, st)
        gl.q8_rows(self.dX, self.norms['output_norm.weight'], 1, e.eps, F, cols, self.dH, self.dq8, g.xa, g.xd, g.xb, st)
        if self.capture:     # research hook: the normed final hidden states (the output projection's input), f32 [cols][F]
            gl.copy(self.hH[0], self.dH, cols * F * 4, st); check(rt.cudaStreamSynchronize(st))
            self.features = np.array(self.hH[1][:cols])
        # output projection on the CPU: the GPU's q8_K of the normed state (identical to e.q8 of it) comes down
        # through mapped memory; wide exact Q5_K kernel (wide.rs q5k_rows) on the persistent pool
        nbo = F // 256
        gl.copy(self.hq8[0], self.dq8, cols * nbo * 292, st)
        t0 = T(); check(rt.cudaStreamSynchronize(st)); self.prof['tail_wait'] = self.prof.get('tail_wait', 0) + T() - t0
        t0 = T()
        kind, (n_o, rows_o), wo = e.t['output.weight']
        logits = np.empty((cols, rows_o), np.float32)
        if kind == 'Q5_K':
            task = (ShareTask * 1)(ShareTask(n_o, rows_o, wo.ctypes.data, wo.shape[1], logits.ctypes.data, rows_o, 2))
            e.lib.share_run(task, 1, 256, None, self.hq8[1].ctypes.data, cols, None, None, 0, self.share_threads)
        else:
            gl.copy(self.hH[0], self.dH, cols * F * 4, st); check(rt.cudaStreamSynchronize(st))
            logits = e.mm('output.weight', np.array(self.hH[1][:cols]))
        self.prof['output'] = self.prof.get('output', 0) + T() - t0
        return logits

    def commit(self, batch_indices):
        e = self.e
        P0 = e.n_past
        moves = [(P0 + b, P0 + j) for j, b in enumerate(batch_indices) if b != j]
        if moves:
            n = len(moves)
            src = np.array([m[0] for m in moves], np.int32); dst = np.array([m[1] for m in moves], np.int32)
            meta = self.hmeta[1]; meta[:n] = src; meta[n:2 * n] = dst
            st = self.g.comp_s
            self.gl.copy(self.dmeta, self.hmeta[0], 2 * n * 4, st)
            ds, dd = self.dmeta, P(self.dmeta.value + 4 * n)
            self.gl.launch('kv_gather', (n, e.n_layer, 1), 256, [self.Kc, self.Vc, ds, I(n), I(self.kvd), I(self.ctx), self.kvtmp], st)
            self.gl.launch('kv_scatter', (n, e.n_layer, 1), 256, [self.Kc, self.Vc, dd, I(n), I(self.kvd), I(self.ctx), self.kvtmp], st)
            check(rt.cudaStreamSynchronize(st))
        e.n_past = P0 + len(batch_indices)
