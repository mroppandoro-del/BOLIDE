"""Exact tree speculation: 3B draft proposes a token tree, the BOLIDE engine verifies it in one
batch-invariant pass, the longest path matching the target's own greedy choices is committed.
Output is identical to greedy decoding of the target (checked against stock llama.cpp)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / '.deps/ggufcpu'))
sys.path.append(str(ROOT / '.deps/portable'))
import llama_cpp


def lookup(h, limit):
    """Prompt-lookup drafting (from Gen 23): continue the latest earlier occurrence of the last k tokens."""
    n = len(h)
    for k in range(min(16, n // 2), 3, -1):
        for i in range(n - k - 1, -1, -1):
            if h[i:i + k] == h[-k:]:
                return h[i + k:i + k + limit]
    return []


class Draft:
    """Stock llama.cpp draft model with explicit KV bookkeeping."""
    def __init__(self, path, threads=4, ctx=1024):
        llama_cpp.llama_backend_init()
        mp = llama_cpp.llama_model_default_params(); mp.n_gpu_layers = 0
        self.model = llama_cpp.llama_model_load_from_file(str(path).encode(), mp)
        cp = llama_cpp.llama_context_default_params()
        cp.n_ctx = ctx; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = threads; cp.n_threads_batch = threads
        self.ctx = llama_cpp.llama_init_from_model(self.model, cp)
        self.mem = llama_cpp.llama_get_memory(self.ctx)
        self.nv = llama_cpp.llama_n_vocab(llama_cpp.llama_model_get_vocab(self.model))
        self.batch = llama_cpp.llama_batch_init(512, 0, 1)
        self.cache = []

    def _decode(self, toks, start):
        b = self.batch; b.n_tokens = len(toks)
        for i, t in enumerate(toks):
            b.token[i] = t; b.pos[i] = start + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = int(i == len(toks) - 1)
        if llama_cpp.llama_decode(self.ctx, b): raise RuntimeError('draft decode failed')
        return np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(self.ctx, len(toks) - 1), shape=(self.nv,))

    def sync(self, seq):
        """Make the draft cache hold exactly seq; return logits after its last token."""
        n = 0
        while n < min(len(self.cache), len(seq) - 1) and self.cache[n] == seq[n]: n += 1
        llama_cpp.llama_memory_seq_rm(self.mem, 0, n, -1)
        self.cache = self.cache[:n]
        lg = None
        while n < len(seq):
            chunk = seq[n:n + 512]; lg = self._decode(chunk, n); self.cache += chunk; n += len(chunk)
        return lg

    def tree(self, seq, depth, width, min_p=0.0, min_depth=2):
        """Greedy chain of up to `depth` draft tokens after seq; each level also offers the next
        `width-1` most likely tokens as leaf siblings. With min_p > 0 the chain stops early once the
        draft's top-1 probability falls below min_p (after min_depth tokens).
        Returns (tokens, parents) without the root; parent indices refer to the verification batch (root = 0)."""
        lg = self.sync(seq).copy()
        tokens, parents, parent = [], [], 0
        for d in range(depth):
            top = np.argsort(-lg)[:width]
            base = len(tokens) + 1
            for j, t in enumerate(top):
                tokens.append(int(t)); parents.append(parent)
            parent = base
            if min_p > 0 and d + 1 >= min_depth:
                z = lg - lg[top[0]]
                if 1.0 / np.exp(z.astype(np.float64)).sum() < min_p: break
            if d < depth - 1:
                lg = self._decode([int(top[0])], len(self.cache)).copy(); self.cache.append(int(top[0]))
        return tokens, parents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', default='The capital of France is')
    ap.add_argument('--gen', type=int, default=24)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--width', type=int, default=2)
    ap.add_argument('--draft-threads', type=int, default=6)
    ap.add_argument('--lookup', action='store_true', help='try free prompt-lookup drafting before the 3B draft')
    ap.add_argument('--overlap', action='store_true', help='pre-draft the next chain while the target verifies')
    ap.add_argument('--gpu', type=float, default=-1, help='CPU share of IQ2 rows; <0 disables GPU')
    ap.add_argument('--draft', default=None, help='draft GGUF path (same tokenizer); default: the 3B Q4_K_S in Downloads')
    ap.add_argument('--gpu-draft', action='store_true', help='fastest measured setup: GPU-resident 70B forward + 3B draft in VRAM (use --gpu 0.27 --depth 8 --width 1)')
    ap.add_argument('--ref', default=str(ROOT / 'gen26/results/ref_logits_long.npz'))
    a = ap.parse_args()
    dpath = Path(a.draft) if a.draft else Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf'
    from engine import Engine
    eng = Engine(threads=12 if a.gpu_draft else 8)
    if a.gpu_draft:
        eng.enable_gpu(cpu_frac=a.gpu if a.gpu >= 0 else 0.27, glue=True, draft_path=dpath); draft = eng.draft
        llama_cpp.llama_backend_init()
        mp = llama_cpp.llama_model_default_params(); mp.vocab_only = True
        vocab = llama_cpp.llama_model_get_vocab(llama_cpp.llama_model_load_from_file(str(dpath).encode(), mp))
    else:
        draft = Draft(dpath, threads=a.draft_threads)
        if a.gpu >= 0: eng.enable_gpu(cpu_frac=a.gpu)
        vocab = llama_cpp.llama_model_get_vocab(draft.model)
    buf = (llama_cpp.llama_token * 512)()
    n = llama_cpp.llama_tokenize(vocab, a.prompt.encode(), len(a.prompt.encode()), buf, 512, True, False)
    prompt = list(buf[:n])
    t0 = time.perf_counter()
    lg = eng.forward(prompt); eng.commit(list(range(len(prompt))))
    nxt = int(np.argmax(lg[-1]))
    t_prefill = time.perf_counter() - t0
    out, passes = [], []
    t1 = time.perf_counter()
    import threading
    pre = None                                   # (seq it was drafted for, tokens, parents)
    while len(out) < a.gen:
        seq = prompt + out + [nxt]
        td = time.perf_counter()
        lk = lookup(seq, a.depth) if a.lookup else []
        if pre is not None and pre[0] == seq:
            dt, dp = pre[1], pre[2]; hit = True
        elif len(lk) >= max(2, a.depth // 2):
            dt, dp = list(lk), list(range(len(lk))); hit = 'lookup'   # chain: parent of token i is batch index i
        else:
            dt, dp = draft.tree(seq, a.depth, a.width); hit = False
        td = time.perf_counter() - td
        tokens, parents = [nxt] + dt, [-1] + dp
        pre, worker = None, None
        if a.overlap and a.width == 1:
            box = {}
            def predraft(seq=seq, chain=dt):
                # assume the whole chain is accepted; the bonus token is the draft's own next guess
                lg2 = draft.sync(seq + chain)
                g = int(np.argmax(lg2))
                s2 = seq + chain + [g]
                box['v'] = (s2,) + tuple(draft.tree(s2, a.depth, a.width))
            worker = threading.Thread(target=predraft); worker.start()
        tv = time.perf_counter()
        lg = eng.forward(tokens, parents)
        tv = time.perf_counter() - tv
        if worker is not None:
            worker.join(); pre = box.get('v')
        path, cur = [0], 0
        while True:
            want = int(np.argmax(lg[cur]))
            kids = [i for i, p in enumerate(parents) if p == cur and tokens[i] == want]
            if not kids: break
            cur = kids[0]; path.append(cur)
        eng.commit(path)
        out += [tokens[i] for i in path]
        nxt = want
        passes.append(dict(nodes=len(tokens), committed=len(path), draft_s=round(td, 2), verify_s=round(tv, 2), predraft_hit=hit))
        print(json.dumps(passes[-1]), flush=True)
    wall = time.perf_counter() - t1
    out = out[:a.gen]
    text = ''.join(bytes(llama_cpp.llama_token_get_text(vocab, t)).decode(errors='replace') for t in out)
    res = dict(prompt=a.prompt, tokens=out, passes=len(passes), tokens_per_pass=round(sum(p['committed'] for p in passes) / len(passes), 2),
               decode_tps=round(sum(p['committed'] for p in passes) / wall, 3), prefill_s=round(t_prefill, 1), text=text.replace('\u0120', ' ').replace('\u010a', '\\n'))
    if Path(a.ref).exists():
        ref = np.load(a.ref); want = [int(t) for t in ref['tokens'][int(ref['n_prompt']):]][:len(out)]
        res['matches_stock_greedy'] = out[:len(want)] == want; res['ref_len'] = len(want)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
