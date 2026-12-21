"""1B draft (GPU) speed and agreement with the 3B draft's greedy chains."""
import time
from pathlib import Path
import numpy as np
import engine
from gpu_draft import GpuDraft
d1 = GpuDraft(Path.home() / 'Downloads/draft1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf')
d3 = GpuDraft(Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf')
seqs = {'story': [128000, 12805, 5304, 264, 892], 'qa': [128000, 10445, 374, 279, 13180, 6437, 30]}
for name, seq in seqs.items():
    d1.tree(seq, 2, 1); d3.tree(seq, 2, 1)
    t0 = time.perf_counter(); a = d1.tree(seq + [1], 16, 1)[0]; t1 = (time.perf_counter() - t0) / 16
    t0 = time.perf_counter(); b = d3.tree(seq + [1], 16, 1)[0]; t3 = (time.perf_counter() - t0) / 16
    agree = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), 16)
    print(f'{name}: 1B {t1 * 1e3:.1f} ms/token, 3B {t3 * 1e3:.1f} ms/token, chains agree on first {agree} of 16', flush=True)
