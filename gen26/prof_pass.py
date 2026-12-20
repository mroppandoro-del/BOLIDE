"""Profile one verification pass of N tree nodes (after a short committed prefix)."""
import sys, time, cProfile, pstats, io
import numpy as np
from engine import Engine
e = Engine(threads=8)
frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
e.enable_gpu(cpu_frac=frac)
prefix = [128000, 791, 6864, 315, 9822, 374]
e.forward(prefix); e.commit(list(range(len(prefix))))
import itertools
fracs = [float(f) for f in sys.argv[2].split(',')] if len(sys.argv) > 2 else [None]
for N, pf in itertools.product((2, 8, 16, 32), fracs):
    e.cpu_frac_for = lambda cols, pf=pf: pf
    toks = list(np.random.default_rng(N).integers(1000, 30000, N)); parents = [-1] + [max(0, (i - 1) // 2) for i in range(1, N)]
    e.forward(toks, parents)                     # warm
    e.prof.clear(); e.gpu.prof = {k: 0.0 for k in e.gpu.prof}
    t0 = time.perf_counter()
    e.forward(toks, parents)
    dt = time.perf_counter() - t0
    print(f'N={N:3d} frac={pf} pass {dt:6.2f}s  ' + ' '.join(f'{k}={v:.2f}' for k, v in e.prof.items()) + '  gpu ' + ' '.join(f'{k}={v:.2f}' for k, v in e.gpu.prof.items()), flush=True)
    if False:
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(14); print(s.getvalue()[:3500])
