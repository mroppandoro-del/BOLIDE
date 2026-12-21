"""GpuDraft on a Q8_0 llama-architecture model (SmolLM 135M) vs llama.cpp: greedy chains must agree."""
import sys
from pathlib import Path
sys.argv = sys.argv[:1]
import spec, llama_cpp
from engine import ROOT
from gpu_draft import GpuDraft
PATH = ROOT / '.deps/smol-q8.gguf'
cpu = spec.Draft(PATH, threads=6); gd = GpuDraft(PATH)
vocab = llama_cpp.llama_model_get_vocab(cpu.model)
for prompt in ['Once upon a time', 'The capital of France is', 'def add(a, b):']:
    buf = (llama_cpp.llama_token * 256)(); n = llama_cpp.llama_tokenize(vocab, prompt.encode(), len(prompt.encode()), buf, 256, True, False)
    seq = list(buf[:n]); a = cpu.tree(seq, 16, 1)[0]; b = gd.tree(seq, 16, 1)[0]
    agree = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(b))
    print(repr(prompt), 'agree first', agree, 'of 16', flush=True)
import numpy as np
buf = (llama_cpp.llama_token * 256)(); p = 'Once upon a time'
n = llama_cpp.llama_tokenize(vocab, p.encode(), len(p.encode()), buf, 256, True, False); seq = list(buf[:n])
a = cpu.tree(seq, 16, 1)[0]
for i in range(16):
    lc = cpu.sync(seq + a[:i]).copy(); lg = gd.sync(seq + a[:i]).copy()
    tc, tg = int(np.argmax(lc)), int(np.argmax(lg))
    top = np.sort(lc)[-2:]
    if tc != tg:
        print('diverge at', i, 'cpu top2 margin', float(top[1] - top[0]), 'gpu picks cpu-rank', int((lc > lc[tg]).sum()), flush=True); break
