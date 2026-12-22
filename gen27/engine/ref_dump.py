"""Reference data from stock llama.cpp on the CPU.

old: every named intermediate of the 49bfdde graph (llama-cpp-python 0.3.18, one token per decode, f16 KV, no flash
     attention, no repacking), captured with the scheduler's eval callback.      python ref_dump.py old MODEL OUT.npz [--gen 4]
new: greedy token ids of the b13602 server in the same configuration, eight bench prompts. The CPU tokens are the exact
     reference for the build whose speed we compare with.                         python ref_dump.py new MODEL OUT.json [--gen 128]
Loads the model: only run it when the PC is free.
"""
import argparse, ctypes as c, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
CPU_ARGS = ['-c', '1024', '-ngl', '0', '-dev', 'none', '--no-repack', '-fa', 'off', '-b', '32', '-ub', '1', '-t', '8']   # ub 1: prompt batches >= 2 use sgemm


def old(model, out, prompt, gen):
    sys.path.insert(0, str(ROOT / '.deps/ggufcpu')); sys.path.append(str(ROOT / '.deps/portable'))
    import llama_cpp as L
    base = c.CDLL(str(ROOT / '.deps/ggufcpu/llama_cpp/lib/ggml-base.dll'))
    for n, r in (('ggml_get_name', c.c_char_p), ('ggml_get_data', c.c_void_p), ('ggml_nbytes', c.c_size_t)):
        f = getattr(base, n); f.restype, f.argtypes = r, [c.c_void_p]
    names = {'inp_embd', 'attn_norm', 'Qcur', 'Kcur', 'Vcur', 'kqv_out', 'ffn_inp', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'l_out', 'result_norm', 'result_output'}
    seen, store = [], {}
    @L.llama_cpp.ggml_backend_sched_eval_callback
    def cb(t, ask, _):
        name = base.ggml_get_name(t).decode(); hit = name.rsplit('-', 1)[0] in names or name in names
        if ask: return hit
        if hit:
            n = base.ggml_nbytes(t)
            seen.append((name, np.frombuffer((c.c_uint8 * n).from_address(base.ggml_get_data(t)), np.float32).copy()))
        return True
    mp = L.llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = False
    L.llama_backend_init(); mdl = L.llama_model_load_from_file(str(model).encode(), mp); vocab = L.llama_model_get_vocab(mdl)
    cp = L.llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = cp.n_ubatch = 1; cp.n_threads = cp.n_threads_batch = 8
    cp.flash_attn_type = 0; cp.cb_eval = cb; cp.no_perf = True
    ctx = L.llama_init_from_model(mdl, cp); nv = L.llama_n_vocab(vocab)
    buf = (L.llama_token * 512)(); toks = list(buf[:L.llama_tokenize(vocab, prompt.encode(), len(prompt.encode()), buf, 512, True, True)]); n0 = len(toks)
    b, i = L.llama_batch_init(1, 0, 1), 0
    while i < n0 + gen:
        b.n_tokens = 1; b.token[0] = toks[i]; b.pos[0] = i; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1
        seen.clear(); assert L.llama_decode(ctx, b) == 0
        count = {}
        for name, a in seen: j = count.get(name, 0); count[name] = j + 1; store[f'{i}/{name}/{j}'] = a
        lg = np.ctypeslib.as_array(L.llama_get_logits_ith(ctx, 0), shape=(nv,)).copy(); store[f'{i}/logits'] = lg; i += 1
        if i == len(toks): toks.append(int(lg.argmax()))
    np.savez(out, tokens=np.array(toks, np.int32), n_prompt=n0, **store); print(f'{i} steps, {len(store)} arrays, prompt {toks[:n0]}, then {toks[n0:]}')


def new(model, out, gen):
    sys.path.insert(0, str(ROOT / 'gen27'))
    from bench import Server, PROMPTS, call
    res = {}
    with Server(model, CPU_ARGS, log=Path(out).with_suffix('.log')) as s:
        for k, p in PROMPTS.items():
            text = s.text(p); ids = call(s.port, '/tokenize', dict(content=text, add_special=True, parse_special=True))['tokens']
            r = s.run(text, gen); assert r['prompt_n'] == len(ids), (r['prompt_n'], len(ids))
            res[k] = dict(prompt=ids, ids=r['ids'], tps=r['tps']); print(k, len(ids), round(r['tps'], 2), flush=True)
    Path(out).write_text(json.dumps(res))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('which', choices=('old', 'new')); a.add_argument('model'); a.add_argument('out')
    a.add_argument('--gen', type=int, default=0); a.add_argument('--prompt', default='The capital of France is'); o = a.parse_args()
    old(o.model, o.out, o.prompt, o.gen or 4) if o.which == 'old' else new(o.model, o.out, o.gen or 128)
