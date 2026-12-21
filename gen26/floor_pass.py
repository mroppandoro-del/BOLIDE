"""Floor of the streamed pass: every GPU-share matmul chunk issued back to back (no CPU share, no glue)."""
import time, sys
import numpy as np
from engine import Engine
from gpu_exec import BLOCK
from gpu_wide import check, rt, P
from gpu_exec import mk_event
ev = mk_event()
SYNC = int(sys.argv[1]) if len(sys.argv) > 1 else 0
e = Engine(threads=8); g = e.enable_gpu(cpu_frac=0.2)
order = [k for k in e.quant_order() if k != 'output.weight']
for cols in (2, 9):
    for rep in range(3):
        g.begin_pass(order, None, cols)
        t0 = time.perf_counter()
        st = g.comp_s
        while g.n_use < len(g.sched):
            g._pump()
            i = g.n_use; name, lo, hi = g.sched[i]
            rows, rb = e.t[name][2].shape; nbk = rb // BLOCK[g.kind[name]]
            out = P(g.dy.value + 4 * lo)
            if g.nd[i]:
                d = g.dslot[i]
                check(rt.cudaStreamWaitEvent(st, g.dec_ready[d], 0))
                g._gemm(name, g.dec[d], nbk, hi - lo, cols, out, rows, st)
                check(rt.cudaEventRecord(g.dec_free[d], st))
            else:
                kind, src = g.raw_of[i]
                if kind == 'ring':
                    check(rt.cudaStreamWaitEvent(st, g.raw_ready[src], 0))
                    g._fused(g.raw[src], nbk, hi - lo, cols, out, rows, st)
                    check(rt.cudaEventRecord(g.raw_free[src], st)); g.raw_pending[src] = False
                else:
                    g._fused(src, nbk, hi - lo, cols, out, rows, st)
            g.n_use += 1
            if SYNC and (i + 1) < len(g.sched) and g.sched[i + 1][0] != name and g.n_use % SYNC == 0:
                check(rt.cudaEventRecord(ev, st)); check(rt.cudaEventSynchronize(ev))
        g._pump()
        t1 = time.perf_counter()
        check(rt.cudaStreamSynchronize(st))
        print(cols, 'issue', round(t1 - t0, 3), 'total', round(time.perf_counter() - t0, 3), flush=True)
