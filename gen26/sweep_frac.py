"""Pass time vs CPU share and threads in the GPU-draft memory layout."""
import time, sys
from pathlib import Path
from engine import Engine
frac, threads = float(sys.argv[1]), int(sys.argv[2])
e = Engine(threads=threads)
e.enable_gpu(cpu_frac=frac, glue=True, draft_path=Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf')
p = [128000, 791, 6864, 315, 9822, 374]; e.forward(p); e.commit(list(range(6)))
out = []
for N in [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else (9, 13):
    toks = [1000 + i for i in range(N)]; par = [-1] + list(range(N - 1))
    e.forward(toks, par); ts = []
    for _ in range(3):
        t0 = time.perf_counter(); e.forward(toks, par); ts.append(time.perf_counter() - t0)
    out.append((N, round(min(ts), 3)))
print('frac', frac, 'threads', threads, out, flush=True)
