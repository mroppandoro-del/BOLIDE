"""Reference logits from stock llama.cpp (llama-cpp-python 0.3.18, vendored in .deps/ggufcpu), CPU,
f16 KV cache, no flash attention, no weight repacking, one token per llama_decode call.
Saves prompt + greedy continuation token IDs and every logit vector for exact comparison."""
import argparse, sys, time, ctypes as c
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps/ggufcpu'))
sys.path.append(str(ROOT / '.deps/portable'))  # diskcache only; llama_cpp still resolves to 0.3.18
import llama_cpp
from llama_cpp import Llama

_default = llama_cpp.llama_model_default_params


def _no_repack():
    p = _default()
    p.use_extra_bufts = False
    return p


llama_cpp.llama_model_default_params = _no_repack
import llama_cpp.llama as _ll
_ll.llama_cpp.llama_model_default_params = _no_repack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(ROOT / '.deps/70b/Llama-3.3-70B-Instruct-IQ2_XXS.gguf'))
    ap.add_argument('--prompt', default='The capital of France is')
    ap.add_argument('--gen', type=int, default=8)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default=str(ROOT / 'gen26/results/ref_logits.npz'))
    a = ap.parse_args()
    llm = Llama(model_path=a.model, n_ctx=512, n_batch=1, n_ubatch=1, n_threads=a.threads, n_gpu_layers=0,
                flash_attn=False, verbose=False, logits_all=False)
    toks = llm.tokenize(a.prompt.encode(), add_bos=True)
    ctx = llm.ctx
    nv = llama_cpp.llama_n_vocab(llama_cpp.llama_model_get_vocab(llm.model))
    logits, seq = [], list(toks)
    t0 = time.perf_counter()
    batch = llama_cpp.llama_batch_init(1, 0, 1)
    def step(tok, pos):
        batch.n_tokens = 1
        batch.token[0] = tok; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1
        if llama_cpp.llama_decode(ctx, batch): raise RuntimeError('decode failed')
        p = llama_cpp.llama_get_logits_ith(ctx, 0)
        return np.ctypeslib.as_array(p, shape=(nv,)).copy()
    for i, t in enumerate(toks):
        logits.append(step(t, i))
    for g in range(a.gen):
        nxt = int(np.argmax(logits[-1])); seq.append(nxt)
        if g < a.gen - 1: logits.append(step(nxt, len(seq) - 1))
    dt = time.perf_counter() - t0
    np.savez(a.out, tokens=np.array(seq, np.int32), n_prompt=len(toks), logits=np.stack(logits))
    print('prompt', toks, 'continuation', seq[len(toks):], repr(llm.detokenize(seq[len(toks):]).decode(errors='replace')),
          f'{len(logits)} decode steps in {dt:.1f}s')


if __name__ == '__main__':
    main()
