"""GPU draft vs stock llama.cpp draft: greedy chains and speed (the draft need not be bit-exact)."""
import sys, time
from pathlib import Path
import numpy as np
sys.argv = sys.argv[:1]
import spec
import llama_cpp
from engine import ROOT
from gpu_draft import GpuDraft
PATH = Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf'
cpu = spec.Draft(PATH, threads=6)
t0 = time.perf_counter(); gd = GpuDraft(PATH); print('load', round(time.perf_counter() - t0, 1), flush=True)
vocab = llama_cpp.llama_model_get_vocab(cpu.model)
for prompt in ['Once upon a time', 'def fibonacci(n):\n    """', 'Why is the sky blue?']:
    buf = (llama_cpp.llama_token * 512)(); n = llama_cpp.llama_tokenize(vocab, prompt.encode(), len(prompt.encode()), buf, 512, True, False)
    seq = list(buf[:n])
    a = cpu.tree(seq, 16, 1)[0]
    gd.tree(seq, 2, 1)
    t0 = time.perf_counter(); b = gd.tree(seq + [a[0]], 16, 1)[0]; tg = time.perf_counter() - t0
    t0 = time.perf_counter(); a2 = cpu.tree(seq + [a[0]], 16, 1)[0]; tc = time.perf_counter() - t0
    agree = next((i for i, (x, y) in enumerate(zip(a2, b)) if x != y), len(b))
    print(repr(prompt[:20]), 'agree first', agree, 'of 16 | gpu', round(tg / 16 * 1000, 1), 'ms/tok  cpu', round(tc / 16 * 1000, 1), 'ms/tok', flush=True)
