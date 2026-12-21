"""Streamed exact IQ2_XXS matmuls for the BOLIDE engine (GPU + CPU share), three-stream pipeline.

* GPU-share rows of the first layers stay resident in VRAM as raw IQ2 (no PCIe per pass).
* The rest lives in pinned host RAM (Windows caps pinning ~15 GiB, so only GPU-share rows are pinned)
  and streams through a large ring of raw slots on a copy stream, far ahead of compute.
* A decode stream expands raw IQ2 into lane-major int8 one small ring ahead of the product.
* The compute stream runs the exact wide3 product; the CPU computes `cpu_frac` of every matrix's
  rows with the exact AVX2 wide kernel at the same time.
"""
import ctypes as c, time
import numpy as np
from gpu_v3 import V3, lane_major
from gpu_wide import check, rt, dmalloc, P, S, I, compile_module, ptr, cu
from wide_tools import ROOT

BLOCK = {'IQ2_XXS': 66, 'Q2_K': 84, 'Q4_K': 144, 'Q5_K': 176}
KSUF = {'Q2_K': 'q2k', 'Q4_K': 'q4k', 'Q5_K': 'q5k'}
FUSED_KINDS = ('IQ2_XXS', 'Q2_K', 'Q4_K')   # straight from raw blocks for passes of <= fused_max columns


def pinned_copy(arr):
    h = P(); check(rt.cudaHostAlloc(c.byref(h), S(max(arr.nbytes, 1)), 0), 'cudaHostAlloc')
    view = np.ctypeslib.as_array(c.cast(h, c.POINTER(c.c_uint8)), shape=arr.shape)
    flat_src, flat_dst, step = arr.reshape(-1), view.reshape(-1), 64 << 20
    for o in range(0, arr.nbytes, step):
        flat_dst[o:o + step] = flat_src[o:o + step]
    return h, view


def mk_event():
    e = P(); check(rt.cudaEventCreateWithFlags(c.byref(e), 2)); return e


class GpuIQ2:
    def __init__(self, eng, chunk_mb=16, raw_slots=40, dec_slots=4, cpu_frac=0.2, resident_gb=1.8, max_cols=128, pin_skip=()):
        self.eng, self.cpu_frac = eng, cpu_frac
        self.g = V3()
        t0 = time.perf_counter()
        names = eng.quant_order()
        self.kind = {k: eng.t[k][0] for k in names}
        self.kmod, _ = compile_module((ROOT / 'gen26/kquant.cu').read_bytes(), b'kquant.cu')
        self.kfn = {}
        self.rows = {k: eng.t[k][2].shape[0] for k in names}
        self.rb = {k: eng.t[k][2].shape[1] for k in names}
        self.chunk_rows = {k: max(64, int(chunk_mb * 1e6 // self.rb[k]) // 64 * 64) for k in names}
        # Resident raw weights (device) for tensors in pass order until the budget is used.
        self.dev, budget = {}, int(resident_gb * 1e9)
        # K-quant weights first (then they cost no PCIe and run on the GPU for any width), then IQ2 in pass order
        # IQ2 residency goes to the LAST layers: the copy ring then streams from the first chunk of a pass while the
        # resident tail computes, and the next pass's first chunks prefetch behind it (see _pump).
        prio = [k for k in names if self.kind[k] != 'IQ2_XXS'] + [k for k in reversed(names) if self.kind[k] == 'IQ2_XXS']
        for k in prio:
            nbytes = (self.rows[k] - self.cpu_rows(k)) * self.rb[k]
            if nbytes > budget:
                if self.kind[k] == 'IQ2_XXS': break
                continue
            d = dmalloc(nbytes)
            w = eng.t[k][2]
            check(rt.cudaMemcpy(d, P(np.ascontiguousarray(w[self.cpu_rows(k):]).ctypes.data), S(nbytes), 1))
            self.dev[k] = d; budget -= nbytes
        self.host = {}
        for k in names:
            if k not in self.dev and k not in pin_skip:     # pin_skip: computed on the CPU from the mapped file
                self.host[k] = pinned_copy(eng.t[k][2][self.cpu_rows(k):])
        self.load_s = time.perf_counter() - t0
        slot_bytes = max(self.chunk_rows[k] * self.rb[k] for k in names)
        need = dict(wq=0, ws=0, wd=0, km=0)
        for k in names:
            b = self.chunk_rows[k] * self.rb[k] // BLOCK[self.kind[k]]
            iq = self.kind[k] == 'IQ2_XXS'
            need['wq'] = max(need['wq'], b * 256); need['ws'] = max(need['ws'], b * (32 if iq else 64))
            need['wd'] = max(need['wd'], b * (4 if iq else 8)); need['km'] = max(need['km'], 0 if iq else b * 64)
        self.raw = [dmalloc(slot_bytes) for _ in range(raw_slots)]
        self.dec = [{n: dmalloc(max(v, 4)) for n, v in need.items()} for _ in range(dec_slots)]
        self.copy_s, self.dec_s, self.comp_s = P(), P(), P()
        for s in (self.copy_s, self.dec_s, self.comp_s): check(rt.cudaStreamCreate(c.byref(s)))
        self.raw_ready = [mk_event() for _ in range(raw_slots)]; self.raw_free = [mk_event() for _ in range(raw_slots)]
        self.dec_ready = [mk_event() for _ in range(dec_slots)]; self.dec_free = [mk_event() for _ in range(dec_slots)]
        self.raw_used = [False] * raw_slots; self.dec_used = [False] * dec_slots
        self.raw_pending = [False] * raw_slots
        self.n_raw = 0
        self.pre, self.next_items, self.n_next = [], [], 0   # cross-pass prefetch
        self.prof_pre = 0
        self.match_tiles = True
        self.fused_max = 16 if dec_slots else 1 << 30   # v4 (4x16, one column slot) beats v3 decode+product up to 16
        # columns; with no decode slots every pass is fused (column tiles of 16, the same arithmetic)
        self.xa = dmalloc(max_cols * 28672); self.xd = dmalloc(max_cols * 112 * 4); self.xb = dmalloc(max_cols * 112 * 64)
        self.dy = dmalloc(max_cols * 128256 * 4)
        self.max_cols = max_cols
        self.iq2_kernel = 'wide6S'      # wide5L with sign masks by ALU instead of a shared-memory table (exact)
        self.sched, self.raw_of = [], []
        self.prof = {'gpu_wait': 0.0, 'cpu_share': 0.0}

    def cpu_rows(self, name, frac=None):
        """Rows computed by the CPU. frac=None: the base share fixed at load (pinned/resident layout)."""
        if self.kind.get(name, 'IQ2_XXS') != 'IQ2_XXS': return 0      # K-quants: all rows on the GPU
        base = self.cpu_frac
        if isinstance(base, dict):   # per matmul type, e.g. {'ffn_down': 0.35, 'default': 0.27}
            base = next((v for k, v in base.items() if k != 'default' and k in name), base.get('default', 0.2))
        f = base if frac is None else max(frac, base)
        return int(self.rows[name] * f) // 64 * 64

    def _kf(self, name):
        if name not in self.kfn: self.kfn[name] = ptr(cu.cuModuleGetFunction, self.kmod, name.encode())
        return self.kfn[name]

    def _decode(self, k, src, slot, blocks, stream):
        kind = self.kind[k]
        if kind == 'IQ2_XXS':
            return self.g.decode(src, slot['wq'], slot['ws'], slot['wd'], blocks, stream)
        args = [P(src.value), P(slot['wq'].value), P(slot['ws'].value), P(slot['km'].value), P(slot['wd'].value), I(blocks)]
        prm = (P * 6)(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self._kf('kdec_' + KSUF[kind]), -(-blocks * 64 // 256), 1, 1, 256, 1, 1, 0, stream, prm, None), 'kdec')

    def _gemm(self, k, slot, nb, nr, cols, y, ld, stream):
        kind = self.kind[k]
        if kind == 'IQ2_XXS':
            cfg = (4, 8, 16) if cols <= 16 else (4, 8, 8)
            return self.g.gemm(*cfg, slot['wq'], slot['ws'], slot['wd'], self.xa, self.xd, y, nb, nr, cols, stream, ld=ld)
        args = [P(slot['wq'].value), P(slot['ws'].value), P(slot['km'].value), P(slot['wd'].value), P(self.xa.value),
                P(self.xd.value), P(self.xb.value), P(y.value), I(nb), I(nr), I(cols), I(ld)]
        prm = (P * 12)(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(self._kf('kwide_' + KSUF[kind]), -(-nr // 16), -(-cols // 16), 1, 256, 1, 1, 0, stream, prm, None), 'kwide')

    # ---- schedule ---------------------------------------------------------------------------
    def begin_pass(self, order, frac=None, cols=None):
        self.pass_frac = frac
        self.fused = cols is not None and cols <= self.fused_max      # v4: IQ2 straight from raw, no decode stage
        self.sched = []
        for k in order:
            for lo in range(self.cpu_rows(k, frac), self.rows[k], self.chunk_rows[k]):
                self.sched.append((k, lo, min(self.rows[k], lo + self.chunk_rows[k])))
        self.raw_of = [None] * len(self.sched)
        self.nd = [not (self.fused and self.kind[k] in FUSED_KINDS) for k, _, _ in self.sched]
        self.dslot = [None] * len(self.sched)
        self.n_copy = self.n_dec = self.n_use = self.n_dslot = 0
        # adopt copies the previous pass already prefetched for this schedule
        j = 0
        while self.n_copy < len(self.sched):
            k, lo, hi = self.sched[self.n_copy]
            if k in self.dev:
                self.raw_of[self.n_copy] = ('dev', P(self.dev[k].value + (lo - self.cpu_rows(k)) * self.rb[k]))
            elif j < len(self.pre) and self.pre[j][:3] == (k, lo, hi):
                self.raw_of[self.n_copy] = ('ring', self.pre[j][3]); j += 1
            else: break
            self.n_copy += 1
        for *_, r in self.pre[j:]: self.raw_pending[r] = False        # stale prefetch: nobody consumes it
        self.prof_pre += j
        self.pre = []
        # the next pass most likely repeats this schedule: its ring items are prefetched once this pass's are queued
        self.next_items = [(k, lo, hi) for k, lo, hi in self.sched if k not in self.dev]
        self.n_next = 0
        self._pump()

    def _pump(self):
        R, D = len(self.raw), len(self.dec)
        # copies: a ring slot is reused only after its previous consumer has been enqueued
        while self.n_copy < len(self.sched):
            k, lo, hi = self.sched[self.n_copy]
            if k in self.dev:
                self.raw_of[self.n_copy] = ('dev', P(self.dev[k].value + (lo - self.cpu_rows(k)) * self.rb[k]))
            else:
                r = self.n_raw % R
                if self.raw_pending[r]: break
                if self.raw_used[r]: check(rt.cudaStreamWaitEvent(self.copy_s, self.raw_free[r], 0))
                h, _ = self.host[k]
                check(rt.cudaMemcpyAsync(self.raw[r], P(h.value + (lo - self.cpu_rows(k)) * self.rb[k]),
                                         S((hi - lo) * self.rb[k]), 1, self.copy_s))
                check(rt.cudaEventRecord(self.raw_ready[r], self.copy_s))
                self.raw_used[r] = True; self.raw_pending[r] = True
                self.raw_of[self.n_copy] = ('ring', r); self.n_raw += 1
            self.n_copy += 1
        if self.n_copy == len(self.sched):
            while self.n_next < len(self.next_items):
                k, lo, hi = self.next_items[self.n_next]
                r = self.n_raw % R
                if self.raw_pending[r]: break
                if self.raw_used[r]: check(rt.cudaStreamWaitEvent(self.copy_s, self.raw_free[r], 0))
                h, _ = self.host[k]
                check(rt.cudaMemcpyAsync(self.raw[r], P(h.value + (lo - self.cpu_rows(k)) * self.rb[k]),
                                         S((hi - lo) * self.rb[k]), 1, self.copy_s))
                check(rt.cudaEventRecord(self.raw_ready[r], self.copy_s))
                self.raw_used[r] = True; self.raw_pending[r] = True
                self.pre.append((k, lo, hi, r)); self.n_raw += 1; self.n_next += 1
        # decodes (only for items that need one) run up to D items ahead of the product
        while self.n_dec < self.n_copy and self.n_dec < self.n_use + D:
            i = self.n_dec
            if self.nd[i]:
                d = self.n_dslot % D; self.dslot[i] = d; self.n_dslot += 1
                k, lo, hi = self.sched[i]
                kind, src = self.raw_of[i]
                if kind == 'ring': check(rt.cudaStreamWaitEvent(self.dec_s, self.raw_ready[src], 0))
                if self.dec_used[d]: check(rt.cudaStreamWaitEvent(self.dec_s, self.dec_free[d], 0))
                slot = self.dec[d]
                self._decode(k, self.raw[src] if kind == 'ring' else src, slot, (hi - lo) * (self.rb[k] // BLOCK[self.kind[k]]), self.dec_s)
                if kind == 'ring':
                    check(rt.cudaEventRecord(self.raw_free[src], self.dec_s)); self.raw_pending[src] = False
                check(rt.cudaEventRecord(self.dec_ready[d], self.dec_s))
                self.dec_used[d] = True
            self.n_dec += 1

    def _fused(self, src, nb, nr, cols, y, ld, stream, kind='IQ2_XXS'):
        if kind != 'IQ2_XXS':           # fused exact K-quant product (kquant.cu kfused), width-matched
            MR, MC = 2, min(cols, 16)
            f = self._kf(f'kfused_{KSUF[kind]}_{MR}_{MC}')
            args = [P(src.value), P(self.xa.value), P(self.xd.value), P(self.xb.value), P(y.value), I(nb), I(nr), I(cols), I(ld)]
            prm = (P * 9)(*(c.addressof(v) for v in args))
            check(cu.cuLaunchKernel(f, -(-nr // (32 * MR)), -(-cols // MC), 1, 256, 1, 1, 0, stream, prm, None), 'kfused')
            return
        if cols <= 4: MR, MC, RS, QB = (2, 4, 32, 4) if (nb >= 64 and self.match_tiles) else (4, 4, 32, 4)
        elif not self.match_tiles: MR, MC, RS, QB = 4, 16, 32, 2         # best fixed v5 tilings (bench_v4.py)
        else:   # width-matched MC = cols (no duplicate columns), occupancy-capped (wide5L, 2 CTAs per SM);
            # long-K few-row chunks (ffn_down) and widths of 12+ get 2-row tiles (bench_tiles.py)
            MC = min(cols, 16)
            MR, MC, RS, QB = (2, MC, 32, 4) if (nb >= 64 or MC >= 12) else (4, MC, 32, 2)
            f = self.g.f(f'{self.iq2_kernel}_{MR}_{MC}_{RS}_{QB}')
            args = [P(src.value), P(self.xa.value), P(self.xd.value), P(y.value), P(self.g.lut.value), I(nb), I(nr), I(cols), I(ld)]
            prm = (P * 9)(*(c.addressof(v) for v in args))
            check(cu.cuLaunchKernel(f, -(-nr // (RS * MR)), -(-cols // ((32 // RS) * MC)), 1, 256, 1, 1, 0, stream, prm, None), 'wide5L')
            return
        f = self.g.f(f'wide5_{MR}_{MC}_{RS}_{QB}')
        args = [P(src.value), P(self.xa.value), P(self.xd.value), P(y.value), P(self.g.lut.value), I(nb), I(nr), I(cols), I(ld)]
        prm = (P * 9)(*(c.addressof(v) for v in args))
        check(cu.cuLaunchKernel(f, -(-nr // (RS * MR)), -(-cols // ((32 // RS) * MC)), 1, 256, 1, 1, 0, stream, prm, None), 'wide4')

    # ---- matmuls sharing one input (q/k/v, gate/up): one upload, one sync -------------------
    def mm_many(self, names, q, prep, ys, pool, lib):
        T = time.perf_counter
        t_a = T()
        cols = q.shape[0]
        assert cols <= self.max_cols
        futs, plan, off = [], [], 0
        for name, y in zip(names, ys):
            w = self.eng.t[name][2]
            rows, rb = w.shape
            cr = self.cpu_rows(name, self.pass_frac)
            if cr:
                step = -(-cr // self.eng.threads); step = -(-step // 4) * 4
                futs += [pool.submit(prep.run, lib, w, y, lo, min(cr, lo + step), rows) for lo in range(0, cr, step)]
            plan.append((name, w, rows, rb, cr, off)); off += cols * (rows - cr)
        t_b = T(); self.prof['submit'] = self.prof.get('submit', 0) + t_b - t_a
        xa, xd = lane_major(q)
        check(rt.cudaMemcpyAsync(self.xa, P(xa.ctypes.data), S(xa.nbytes), 1, self.comp_s))
        check(rt.cudaMemcpyAsync(self.xd, P(xd.ctypes.data), S(xd.nbytes), 1, self.comp_s))
        if any(self.kind[n] != 'IQ2_XXS' for n in names):
            xb = np.ascontiguousarray(np.ascontiguousarray(q[:, :, 260:292]).view(np.int16).astype(np.int32))
            check(rt.cudaMemcpyAsync(self.xb, P(xb.ctypes.data), S(xb.nbytes), 1, self.comp_s))
            self._xb_keep = xb
        t_c = T(); self.prof['upload'] = self.prof.get('upload', 0) + t_c - t_b
        for name, w, rows, rb, cr, base in plan:
            nb = rb // BLOCK[self.kind[name]]; gr = rows - cr
            while self.n_use < len(self.sched) and self.sched[self.n_use][0] == name:
                self._pump()
                i = self.n_use; _, lo, hi = self.sched[i]
                out_ptr = P(self.dy.value + 4 * (base + (lo - cr)))
                if self.nd[i]:
                    d = self.dslot[i]
                    check(rt.cudaStreamWaitEvent(self.comp_s, self.dec_ready[d], 0))
                    self._gemm(name, self.dec[d], nb, hi - lo, cols, out_ptr, gr, self.comp_s)
                    check(rt.cudaEventRecord(self.dec_free[d], self.comp_s))
                else:
                    kind, src = self.raw_of[i]
                    if kind == 'ring':
                        check(rt.cudaStreamWaitEvent(self.comp_s, self.raw_ready[src], 0))
                        self._fused(self.raw[src], nb, hi - lo, cols, out_ptr, gr, self.comp_s, self.kind[name])
                        check(rt.cudaEventRecord(self.raw_free[src], self.comp_s)); self.raw_pending[src] = False
                    else:
                        self._fused(src, nb, hi - lo, cols, out_ptr, gr, self.comp_s, self.kind[name])
                self.n_use += 1
        self._pump()
        self.prof['launch'] = self.prof.get('launch', 0) + T() - t_c
        out = np.empty(off, np.float32)
        t0 = T()
        check(rt.cudaMemcpyAsync(P(out.ctypes.data), self.dy, S(out.nbytes), 2, self.comp_s))
        check(rt.cudaStreamSynchronize(self.comp_s))
        self.prof['gpu_wait'] += T() - t0
        t0 = T()
        for f in futs: f.result()
        self.prof['cpu_share'] += T() - t0
        for (name, w, rows, rb, cr, o), y in zip(plan, ys):
            y[:, cr:] = out[o:o + cols * (rows - cr)].reshape(cols, rows - cr)
        return ys

    def mm(self, name, q, prep, y, pool, lib):
        return self.mm_many([name], q, prep, [y], pool, lib)[0]
