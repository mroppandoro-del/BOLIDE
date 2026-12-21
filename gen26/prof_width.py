import time, sys
from pathlib import Path
from engine import Engine
e = Engine(threads=12)
import sys
e.enable_gpu(cpu_frac=float(sys.argv[1]) if len(sys.argv) > 1 else 0.2, glue=True, draft_path=Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf')
p = [128000, 791, 6864, 315, 9822, 374]; e.forward(p); e.commit(list(range(6)))
for N in (9, 11, 12):
    toks = [1000 + i for i in range(N)]; par = [-1] + list(range(N - 1))
    e.forward(toks, par); best = None
    for _ in range(3):
        e.gf.prof.clear(); e.prof.clear(); t0 = time.perf_counter(); e.forward(toks, par); dt = time.perf_counter() - t0
        if best is None or dt < best[0]: best = (dt, dict(e.gf.prof), dict(e.prof))
    print(N, round(best[0], 3), {k: round(v, 3) for k, v in best[1].items()}, {k: round(v, 3) for k, v in best[2].items()}, flush=True)
