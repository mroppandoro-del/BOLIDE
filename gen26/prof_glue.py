"""Pass time and CPU-side breakdown of the GPU-resident forward."""
import time, sys
from engine import Engine
e = Engine(threads=8); g = e.enable_gpu(cpu_frac=float(sys.argv[1]) if len(sys.argv) > 1 else 0.2, glue=True)
p = [128000, 791, 6864, 315, 9822, 374]; e.forward(p); e.commit(list(range(6)))
for N in (2, 9, 13):
    toks = [1000 + i for i in range(N)]; par = [-1] + list(range(N - 1))
    e.forward(toks, par); ts = []
    for _ in range(2):
        e.gf.prof.clear(); e.prof.clear()
        t0 = time.perf_counter(); e.forward(toks, par); ts.append(time.perf_counter() - t0)
    print(N, round(min(ts), 3), {k: round(v, 3) for k, v in e.gf.prof.items()}, {k: round(v, 3) for k, v in e.prof.items()}, flush=True)
