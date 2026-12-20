"""Measured wide verification pass over one real 70B layer with weights streamed from host RAM.

Weights live in pinned host memory (as they do for the ~15.6 GB that cannot fit the 4 GiB GPU).
Per pass and per IQ2_XXS matrix:
  GPU: chunked PCIe copy (copy stream) -> iq2_decode -> wide3 product (compute stream), double-buffered
  CPU: the Gen 26 wide AVX2 kernel computes a share of rows of every matrix at the same time
Every output column of every matrix is checked bit-for-bit against the scalar dot::<14> reference.
"""
import argparse, json, time, ctypes as c
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from wide_tools import kernel, tensors, random_q8, reference, Prepared
from gpu_v3 import V3, lane_major
from gpu_wide import check, rt, dmalloc, h2d, P, S, I

NAMES = ['attn_q', 'attn_k', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']


def pinned_copy(arr):
    h = P(); check(rt.cudaHostAlloc(c.byref(h), S(arr.nbytes), 0), 'hostalloc')
    c.memmove(h, arr.ctypes.data, arr.nbytes)
    view = np.ctypeslib.as_array(c.cast(h, c.POINTER(c.c_uint8)), shape=arr.shape)
    return h, view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=13)
    ap.add_argument('--cols', type=int, nargs='+', default=[16, 32, 64])
    ap.add_argument('--cpu-frac', type=float, nargs='+', default=[0.0, 0.1, 0.2])
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--chunk-mb', type=float, default=8)
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    lib = kernel(); g = V3()
    names = [f'blk.{a.layer}.{k}.weight' for k in NAMES]
    mats = tensors(names)
    host = {}
    for k in names:
        h, view = pinned_copy(np.ascontiguousarray(mats[k]))
        host[k] = (h, view)
    total = sum(v[1].nbytes for v in host.values())
    # Device ring: 2 slots sized for the largest chunk.
    max_row_bytes = max(v[1].shape[1] for v in host.values())
    chunk_rows = {k: max(32, int(a.chunk_mb * 1e6 // v[1].shape[1]) // 32 * 32) for k, v in host.items()}
    slot_bytes = max(chunk_rows[k] * host[k][1].shape[1] for k in names)
    slot_blocks = slot_bytes // 66
    slots = [dict(iq=dmalloc(slot_bytes), wq=dmalloc(slot_blocks * 256), ws=dmalloc(slot_blocks * 32),
                  wd=dmalloc(slot_blocks * 4)) for _ in range(2)]
    copy_s, comp_s = P(), P()
    check(rt.cudaStreamCreate(c.byref(copy_s))); check(rt.cudaStreamCreate(c.byref(comp_s)))
    ev = lambda: (lambda e: (check(rt.cudaEventCreateWithFlags(c.byref(e), 2)), e)[1])(P())
    copied, done = [ev(), ev()], [ev(), ev()]
    pool = ThreadPoolExecutor(a.threads)
    print(json.dumps(dict(layer=a.layer, iq2_mb=round(total / 1e6, 1), chunk_rows=chunk_rows,
                          pcie_floor_ms=round(total / 12e6, 1))), flush=True)

    for cols in a.cols:
        acts, refs, dev_out = {}, {}, {}
        for n in sorted({v[1].shape[1] // 66 * 256 for v in host.values()}):
            q = random_q8(cols, n, seed=n + cols, extremes=False)
            xa_h, xd_h = lane_major(q)
            xa, xd = dmalloc(xa_h.nbytes), dmalloc(xd_h.nbytes); h2d(xa, xa_h); h2d(xd, xd_h)
            acts[n] = (q, Prepared(q), xa, xd)
        for k in names:
            w = host[k][1]; n = w.shape[1] // 66 * 256
            refs[k] = reference(lib, w, acts[n][0])
            dev_out[k] = dmalloc(4 * w.shape[0] * cols)
        cfg = (4, 8, 16) if cols <= 16 else (4, 8, 8)   # best measured tile per width (gpu_v3.jsonl)
        for frac in a.cpu_frac:
            times = []
            for rep in range(a.reps + 1):
                outs = {k: np.full((cols, host[k][1].shape[0]), np.nan, np.float32) for k in names}
                t0 = time.perf_counter()
                # CPU share: first cpu_rows of each matrix, split over threads, all matrices queued.
                futs = []
                cpu_rows = {}
                for k in names:
                    w = host[k][1]; rows = w.shape[0]; n = w.shape[1] // 66 * 256
                    cr = int(rows * frac) // 32 * 32
                    cpu_rows[k] = cr
                    if cr:
                        step = -(-cr // a.threads); step = -(-step // 4) * 4
                        for lo in range(0, cr, step):
                            futs.append(pool.submit(acts[n][1].run, lib, w, outs[k], lo, min(cr, lo + step), rows, 0))
                # GPU share: remaining rows, chunked and double-buffered.
                i = 0
                for k in names:
                    h, w = host[k]; rows, rb = w.shape; n = rb // 66 * 256; nb = n // 256
                    _, _, xa, xd = acts[n]
                    for lo in range(cpu_rows[k], rows, chunk_rows[k]):
                        hi = min(rows, lo + chunk_rows[k]); s = slots[i % 2]; nbytes = (hi - lo) * rb
                        if i >= 2: check(rt.cudaStreamWaitEvent(copy_s, done[i % 2], 0))
                        check(rt.cudaMemcpyAsync(s['iq'], P(h.value + lo * rb), S(nbytes), 1, copy_s))
                        check(rt.cudaEventRecord(copied[i % 2], copy_s))
                        check(rt.cudaStreamWaitEvent(comp_s, copied[i % 2], 0))
                        g.decode(s['iq'], s['wq'], s['ws'], s['wd'], (hi - lo) * nb, comp_s)
                        g.gemm(*cfg, s['wq'], s['ws'], s['wd'], xa, xd, P(dev_out[k].value + 4 * lo), nb, hi - lo, cols,
                               comp_s, ld=rows)
                        check(rt.cudaEventRecord(done[i % 2], comp_s))
                        i += 1
                for f in futs: f.result()
                check(rt.cudaStreamSynchronize(comp_s))
                dt = time.perf_counter() - t0
                if rep: times.append(dt)
                # Verify every value: GPU rows from device, CPU rows from host buffers.
                for k in names:
                    rows = host[k][1].shape[0]; cr = cpu_rows[k]
                    full = np.empty((cols, rows), np.float32)
                    check(rt.cudaMemcpy(P(full.ctypes.data), dev_out[k], S(full.nbytes), 2))
                    full[:, :cr] = outs[k][:, :cr]
                    if not np.array_equal(full.view('u4'), refs[k].view('u4')):
                        bad = (full.view('u4') != refs[k].view('u4')).sum()
                        raise SystemExit(f'NOT EXACT {k} cols={cols} frac={frac}: {bad} values')
            ms = float(np.median(times) * 1e3)
            print(json.dumps(dict(layer=a.layer, cols=cols, cpu_frac=frac, threads=a.threads, pass_ms=round(ms, 2),
                                  ms_per_col=round(ms / cols, 3), effective_gbps=round(total / ms / 1e6, 2),
                                  bit_exact=True, reps=a.reps)), flush=True)
        for n, (_, _, xa, xd) in acts.items(): rt.cudaFree(xa); rt.cudaFree(xd)
        for d in dev_out.values(): rt.cudaFree(d)


if __name__ == '__main__':
    main()
