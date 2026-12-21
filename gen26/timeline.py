"""GPU timeline of one verification pass: when the copy stream and the compute stream are busy.

Wraps the executor's CUDA calls with timing events (diagnostic only; the pass stays exact).
    python gen26/timeline.py [N ...]
"""
import sys, time, ctypes as c
import numpy as np
import gpu_exec
from gpu_wide import check, P
from engine import Engine

real_rt, real_cu = gpu_exec.rt, gpu_exec.cu
log = []          # (stream_tag, kind, nbytes, ev_start, ev_end)
klog = []         # (function handle, ev_start, ev_end)


def ev():
    e = P(); check(real_rt.cudaEventCreateWithFlags(c.byref(e), 0)); return e


pool, used = [ev() for _ in range(40000)], 0


def take():
    global used
    used += 1
    return pool[used - 1]


class RT:
    def __getattr__(self, k): return getattr(real_rt, k)

    def cudaMemcpyAsync(self, dst, src, n, kind, stream):
        a, b = take(), take()
        real_rt.cudaEventRecord(a, stream)
        r = real_rt.cudaMemcpyAsync(dst, src, n, kind, stream)
        real_rt.cudaEventRecord(b, stream)
        log.append((stream.value, 'copy%d' % kind, n.value if hasattr(n, 'value') else int(n), a, b))
        return r


class CU:
    def __getattr__(self, k): return getattr(real_cu, k)

    def cuLaunchKernel(self, f, gx, gy, gz, bx, by, bz, sh, stream, prm, extra):
        a, b = take(), take()
        real_rt.cudaEventRecord(a, stream)
        r = real_cu.cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, stream, prm, extra)
        real_rt.cudaEventRecord(b, stream)
        log.append((stream.value, 'kern', 0, a, b)); klog.append((f.value, a, b))
        return r


gpu_exec.rt, gpu_exec.cu = RT(), CU()
import glue as _glue, gpu_forward as _gf
_glue.cu = CU(); _gf.rt = RT()
import gpu_v3
gpu_v3_rt = getattr(gpu_v3, 'cu', None)

e = Engine(threads=8)
GLUE = '--glue' in sys.argv
from pathlib import Path
g = e.enable_gpu(cpu_frac=0.2, glue=GLUE or '--draftmode' in sys.argv, draft_path=(Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf') if '--draftmode' in sys.argv else None)
prefix = [128000, 791, 6864, 315, 9822, 374]
e.forward(prefix); e.commit(list(range(len(prefix))))
names = {g.copy_s.value: 'copy', g.dec_s.value: 'dec', g.comp_s.value: 'comp'}
for N in [int(a) for a in sys.argv[1:] if a.isdigit()] or [2, 9]:
    toks = [1000 + i for i in range(N)]; par = [-1] + list(range(N - 1))
    e.forward(toks, par)
    log.clear(); klog.clear(); used = 0
    base = take(); real_rt.cudaEventRecord(base, g.copy_s)
    t0 = time.perf_counter(); e.forward(toks, par); wall = time.perf_counter() - t0
    real_rt.cudaDeviceSynchronize()

    def ms(x):
        f = c.c_float(); check(real_rt.cudaEventElapsedTime(c.byref(f), base, x)); return f.value
    spans = {}
    for s, kind, n, a, b in log:
        spans.setdefault((names.get(s, '?'), kind), []).append((ms(a), ms(b), n))
    print(f'N={N} wall {wall:.3f}s')
    for (s, kind), v in sorted(spans.items()):
        v.sort()
        busy = sum(b - a for a, b, _ in v); nb = sum(n for *_, n in v)
        first, last = v[0][0], v[-1][1]
        # union of busy intervals
        un, cur = 0.0, None
        for a, b, _ in v:
            if cur is None or a > cur[1]:
                if cur: un += cur[1] - cur[0]
                cur = [a, b]
            else: cur[1] = max(cur[1], b)
        un += cur[1] - cur[0]
        gaps = sorted(((v[i + 1][0] - v[i][1]), v[i][1]) for i in range(len(v) - 1))[-3:]
        extra = f'  {nb / 1e9:.2f} GB, {nb / 1e6 / max(busy, 1e-9):.2f} GB/s while busy' if nb else ''
        print(f'  {s:4s} {kind:6s} n={len(v):5d} span {first:7.1f}..{last:7.1f} ms busy {un:7.1f} ms{extra}  top gaps {[(round(x, 1), round(t)) for x, t in gaps]}')

    fname = {}
    for fns in [g.g.fns, g.kfn] + ([e.gf.gl.fns] if e.gf is not None else []):
        for k, v in fns.items(): fname[v.value] = k
    agg = {}
    for fv, a, b in klog:
        nm = fname.get(fv, '?'); nm = nm.split('_')[0] + ('_' + nm.split('_')[1] if nm.startswith(('kwide', 'kdec')) else '')
        agg[nm] = agg.get(nm, 0.0) + ms(b) - ms(a)
    print('  kernel ms:', {k: round(v, 1) for k, v in sorted(agg.items(), key=lambda kv: -kv[1])})
