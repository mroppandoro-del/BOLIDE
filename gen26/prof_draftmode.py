import time, sys, ctypes as c
from pathlib import Path
from engine import Engine
from gpu_wide import rt, check
e = Engine(threads=8)
g = e.enable_gpu(cpu_frac=0.2, glue=True, draft_path=Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf')
free, total = c.c_size_t(), c.c_size_t(); check(rt.cudaMemGetInfo(c.byref(free), c.byref(total)))
print('resident GB', round(sum(1 for _ in g.dev) and 0, 1), 'dev tensors', len(g.dev), 'free MB', free.value // 1000000, flush=True)
p = [128000, 791, 6864, 315, 9822, 374]; e.forward(p); e.commit(list(range(6)))
for N in (2, 9):
    toks = [1000 + i for i in range(N)]; par = [-1] + list(range(N - 1))
    e.forward(toks, par); ts = []
    for _ in range(2):
        t0 = time.perf_counter(); e.forward(toks, par); ts.append(time.perf_counter() - t0)
    print('pass', N, round(min(ts), 3), flush=True)
t0 = time.perf_counter(); d = e.draft.tree(p, 8, 1); print('draft 8', round(time.perf_counter() - t0, 3), d, flush=True)
