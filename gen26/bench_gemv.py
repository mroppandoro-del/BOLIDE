import time, sys
import engine
from pathlib import Path
import numpy as np
from gpu_draft import GpuDraft
from gpu_wide import check, rt
gd = GpuDraft(Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf')
for name in ['blk.0.ffn_gate.weight', 'blk.0.ffn_down.weight', 'blk.0.attn_q.weight', 'token_embd.weight']:
    kind, shape, data = gd.t[name]
    n, rows = shape
    ldx = n
    for cols in (1, 8):
        gd.mm(name, gd.H, gd.G if rows <= 8192 else gd.hlog[0], cols, ldx, rows if rows <= 8192 else rows)
        check(rt.cudaStreamSynchronize(gd.st))
        R = 50 if rows <= 8192 else 5
        t0 = time.perf_counter()
        for _ in range(R): gd.mm(name, gd.H, gd.G if rows <= 8192 else gd.hlog[0], min(cols, 1 if rows > 8192 else cols), ldx, rows)
        check(rt.cudaStreamSynchronize(gd.st)); dt = (time.perf_counter() - t0) / R
        print(name, kind, 'cols', cols, f'{dt * 1e3:.3f} ms', f'{data.nbytes / dt / 1e9:.1f} GB/s', flush=True)
        if rows > 8192: break
