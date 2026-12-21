"""Collect 70B hidden states for training a feature-level draft head (research; the 70B stays exact).

For each document (local text: installed packages' long descriptions), the exact engine prefills up to
--doc tokens in 64-token chunks and records, per position t: the token x_t, the 70B's greedy choice
y_t = argmax logits_t, and the normed final hidden state h_t (the output projection's input, fp16).
Shards go to results/eagle/shard_*.npz.

usage: python gen26/eagle_collect.py --tokens 6000 [--start-doc 0]
"""
import argparse, glob, os, site, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'gen23'), str(HERE.parent / '.deps'), str(HERE.parent / '.deps/ggufcpu')]
sys.path.append(str(HERE.parent / '.deps/portable'))
DRAFT = Path.home() / 'Downloads/draft1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf'


def corpus():
    """Long descriptions of installed Python packages, deterministic order."""
    files = []
    for r in site.getsitepackages() + [site.getusersitepackages()]:
        files += glob.glob(os.path.join(r, '*.dist-info', 'METADATA'))
    docs = []
    for f in sorted(files):
        t = open(f, encoding='utf-8', errors='ignore').read()
        body = t.split('\n\n', 1)[1].strip() if '\n\n' in t else ''
        if len(body) > 2000: docs.append(body)
    return docs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=6000)
    ap.add_argument('--doc', type=int, default=448, help='max tokens per document (ctx 512)')
    ap.add_argument('--start-doc', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=64)
    a = ap.parse_args()
    import llama_cpp
    from engine import Engine
    llama_cpp.llama_backend_init()
    mp = llama_cpp.llama_model_default_params(); mp.vocab_only = True
    vocab = llama_cpp.llama_model_get_vocab(llama_cpp.llama_model_load_from_file(str(DRAFT).encode(), mp))
    e = Engine(threads=16)
    e.enable_gpu(cpu_frac=0.14, glue=True, draft_path=DRAFT)
    e.cpu_frac_for = lambda cols: 0.14 if cols > 16 else 0.27
    e.gf.capture = True
    out = HERE / 'results' / 'eagle'; out.mkdir(parents=True, exist_ok=True)
    docs = corpus()
    print(len(docs), 'documents', flush=True)
    done, t0 = 0, time.perf_counter()
    for di in range(a.start_doc, len(docs)):
        if done >= a.tokens: break
        text = docs[di].encode()
        buf = (llama_cpp.llama_token * 8192)()
        n = llama_cpp.llama_tokenize(vocab, text, len(text), buf, 8192, True, False)
        toks = list(buf[:max(0, min(n, a.doc))])
        if len(toks) < 64: continue
        e.rewind(0)
        H, Y = [], []
        for c0 in range(0, len(toks), a.chunk):
            chunk = toks[c0:c0 + a.chunk]
            lg = e.forward(chunk); e.commit(list(range(len(chunk))))
            H.append(e.gf.features.astype(np.float16)); Y.append(np.argmax(lg, axis=1).astype(np.int32))
        np.savez(out / f'shard_{di:04d}.npz', tokens=np.array(toks, np.int32), argmax=np.concatenate(Y), h=np.concatenate(H))
        done += len(toks)
        el = time.perf_counter() - t0
        print(f'doc {di} {len(toks)} tokens, total {done}, {done / el:.1f} tok/s', flush=True)
