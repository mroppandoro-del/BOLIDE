"""Varied-prompt benchmark of exact tree speculation vs stock llama.cpp greedy decoding.

Stage 1 (--ref): stock llama.cpp (ref_llama.py settings) generates each continuation one token at a time
and records token IDs and wall time. Stage 2 (default): the BOLIDE engine + 3B draft regenerates every
continuation; tokens must match stage 1 exactly. Raw prompts (no chat template) keep both sides identical."""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROMPTS = {
    'story': 'Once upon a time, in a small village at the edge of a dark forest, there lived a',
    'code': 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    'explain': 'Photosynthesis is the process by which plants',
    'qa': 'Question: Why is the sky blue?\nAnswer:',
}
OUT = HERE / 'results'
TAG = ''          # '' for the 32-token suite, f'{gen}' otherwise (separate reference files)


def ref_stage(gen, only=None):
    old = OUT / f'bench_ref{TAG}.json'
    rows = json.loads(old.read_text()) if (only and old.exists()) else {}
    for name, prompt in PROMPTS.items():
        if only and name not in only: continue
        f = OUT / f'ref{TAG}_{name}.npz'
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(HERE / 'ref_llama.py'), '--prompt', prompt, '--gen', str(gen), '--out', str(f)],
                           capture_output=True, text=True, encoding='utf-8', env=dict(__import__('os').environ, PYTHONIOENCODING='utf-8'))
        line = [l for l in r.stdout.splitlines() if 'decode steps in' in l][-1]
        secs = float(line.rsplit('in ', 1)[1].rstrip('s'))
        steps = int(line.split(' decode steps')[0].rsplit(' ', 1)[1])
        rows[name] = dict(stock_s=secs, steps=steps, stock_tps=round(steps / secs, 3))
        print(json.dumps(dict(prompt=name, **rows[name])), flush=True)
    (OUT / f'bench_ref{TAG}.json').write_text(json.dumps(rows, indent=1))


ADAPTIVE = False
BRANCH = None
FOLLOW = 0
DRAFT = None
BRANCH_P = 0.0
BUDGET = 0
KSIB = 2
BEST = False
TEMP = 1.0
WIDE_FRAC = None
ADAPT = 0.0
# measured verify pass time (s) by tree nodes incl. root (wide6S, CPU share by width; sim_tree.py PASS table)
PASS_T = {1: 1.12, 9: 1.128, 10: 1.155, 13: 1.271, 16: 1.564, 17: 2.85}


def pass_t(n):
    ks = sorted(PASS_T); lo = max(k for k in ks if k <= n); hi = min(k for k in ks if k >= n)
    return PASS_T[lo] if lo == hi else PASS_T[lo] + (PASS_T[hi] - PASS_T[lo]) * (n - lo) / (hi - lo)


ADAPT_COST = lambda n: pass_t(n + 1) - pass_t(n)
COST = dict(t0=1.33, node=0.0575, draft=0.031)   # measured v3 + GPU draft: pass(N) ~ t0 + node*N, draft per token


def best_depth(alpha, dmax):
    """Chain depth maximizing expected committed tokens per second for per-token acceptance alpha."""
    best, arg = 0.0, 1
    for d in range(1, dmax + 1):
        e = sum(alpha ** i for i in range(d + 1))      # root token always commits, then d drafts in sequence
        rate = e / (COST['t0'] + COST['node'] * (d + 1) + COST['draft'] * d)
        if rate > best: best, arg = rate, d
    return arg


def spec_stage(gen, depth, width, gpu, min_p=0.0, overlap=False, glue=False, gpu_draft=False):
    import threading
    sys.argv = [sys.argv[0]]
    import spec
    from engine import Engine
    import llama_cpp
    dpath = Path(DRAFT) if DRAFT else Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf'
    eng = Engine(threads=THREADS)
    if WIDE_FRAC:      # per-width CPU share: {min_nodes: share}; the load-time base must be the smallest share
        steps = sorted((int(k), float(v)) for k, v in WIDE_FRAC.items())
        eng.cpu_frac_for = lambda cols, hi=gpu: next((v for k, v in reversed(steps) if cols >= k), hi)
        gpu = min([gpu] + [v for _, v in steps]) if not isinstance(gpu, dict) else gpu
    if gpu_draft:     # the 3B draft runs on the GPU (gpu_draft.py); llama.cpp only loads its vocabulary
        eng.enable_gpu(cpu_frac=gpu, glue=True, draft_path=dpath); draft = eng.draft
        llama_cpp.llama_backend_init()
        mp = llama_cpp.llama_model_default_params(); mp.vocab_only = True
        vocab = llama_cpp.llama_model_get_vocab(llama_cpp.llama_model_load_from_file(str(dpath).encode(), mp))
    else:
        draft = spec.Draft(dpath, threads=6)
        eng.enable_gpu(cpu_frac=gpu, glue=glue)
        vocab = llama_cpp.llama_model_get_vocab(draft.model)
    results = {}
    ref_meta = json.loads((OUT / f'bench_ref{TAG}.json').read_text()) if (OUT / f'bench_ref{TAG}.json').exists() else {}
    for name, prompt in PROMPTS.items():
        ref = np.load(OUT / f'ref{TAG}_{name}.npz')
        want = [int(t) for t in ref['tokens'][int(ref['n_prompt']):]]
        buf = (llama_cpp.llama_token * 1024)()
        n = llama_cpp.llama_tokenize(vocab, prompt.encode(), len(prompt.encode()), buf, 1024, True, False)
        toks = list(buf[:n])
        assert toks == [int(t) for t in ref['tokens'][:int(ref['n_prompt'])]], 'tokenization differs'
        eng.rewind(0)
        lg = eng.forward(toks); eng.commit(list(range(len(toks)))); nxt = int(np.argmax(lg[-1]))
        out, passes, t1 = [], [], time.perf_counter()
        pre = None
        succ, fail = 6.0, 1.0          # decayed acceptance counts (prior ~0.86) for --adaptive
        depths = []
        hits, tver = 0, 0.0
        while len(out) < gen:
            seq = toks + out + [nxt]
            d_use = depth
            if ADAPTIVE:
                d_use = best_depth(succ / (succ + fail), depth)
            if FOLLOW and passes:     # follow the last pass: its accepted drafts + FOLLOW, within [5, depth]
                d_use = max(5, min(depth, passes[-1] - 1 + FOLLOW))
            depths.append(d_use)
            if pre is not None and pre[0] == seq: dt, dp = pre[1], pre[2]; hits += 1
            elif ADAPT: dt, dp = draft.tree_adaptive(seq, BUDGET or 15, ADAPT_COST, 0.25 * ADAPT, k=KSIB)
            elif BUDGET and BEST: dt, dp = draft.tree_fast(seq, BUDGET, k=KSIB) if TEMP == 1.0 and hasattr(draft, 'tree_fast') else draft.tree_best(seq, BUDGET, k=KSIB, temp=TEMP)
            elif BUDGET: dt, dp = draft.tree_budget(seq, BUDGET, dmax=d_use, ksib=KSIB)
            else: dt, dp = draft.tree(seq, d_use, width, min_p, branch=BRANCH, branch_p=BRANCH_P) if (BRANCH or BRANCH_P) else draft.tree(seq, d_use, width, min_p)
            tokens, parents = [nxt] + dt, [-1] + dp
            pre, worker, box = None, None, {}
            if overlap and width == 1:
                def predraft(seq=seq, chain=dt):
                    lg2 = draft.sync(seq + chain); g = int(np.argmax(lg2)); s2 = seq + chain + [g]
                    box['v'] = (s2,) + tuple(draft.tree(s2, depth, width, min_p))
                worker = threading.Thread(target=predraft); worker.start()
            tv0 = time.perf_counter(); lg = eng.forward(tokens, parents); tver += time.perf_counter() - tv0
            if worker is not None: worker.join(); pre = box.get('v')
            path, cur = [0], 0
            while True:
                w = int(np.argmax(lg[cur]))
                kids = [i for i, p in enumerate(parents) if p == cur and tokens[i] == w]
                if not kids: break
                cur = kids[0]; path.append(cur)
            eng.commit(path); out += [tokens[i] for i in path]; nxt = w
            passes.append(len(path))
            acc_d = len(path) - 1                       # draft tokens accepted (root excluded)
            succ, fail = 0.7 * succ + acc_d, 0.7 * fail + (1.0 if acc_d < len(dt) else 0.0)
        wall = time.perf_counter() - t1
        produced = sum(passes)
        rm = ref_meta.get(name, {})
        results[name] = dict(exact=out[:gen] == want[:gen], tokens_per_pass=round(produced / len(passes), 2), passes=len(passes), predraft_hits=hits, verify_s=round(tver / len(passes), 3), mean_depth=round(float(np.mean(depths)), 2),
                             bolide_tps=round(produced / wall, 3), requested_tps=round(min(gen, produced) / wall, 3), stock_tps=rm.get('stock_tps'),
                             speedup=round((produced / wall) / rm['stock_tps'], 2) if rm.get('stock_tps') else None)
        print(json.dumps(dict(prompt=name, **results[name])), flush=True)
    tp = [r['bolide_tps'] for r in results.values()]
    rq = [r['requested_tps'] for r in results.values()]      # overshoot of the last pass excluded: use this for headlines
    summary = dict(depth=depth, width=width, min_p=min_p, overlap=overlap, glue=glue or gpu_draft, gpu_draft=gpu_draft, cpu_frac=gpu, threads=THREADS, adaptive=ADAPTIVE, branch=BRANCH, follow=FOLLOW, draft=DRAFT, branch_p=BRANCH_P, budget=BUDGET, ksib=KSIB, best=BEST, temp=TEMP, wide_frac=WIDE_FRAC, adapt=ADAPT, prompts=results, geo_mean_tps=round(float(np.exp(np.mean(np.log(tp)))), 3), geo_mean_requested_tps=round(float(np.exp(np.mean(np.log(rq)))), 3),
                   all_exact=all(r['exact'] for r in results.values()))
    (OUT / f'bench_spec{TAG and "_g" + TAG}_d{depth}w{width}p{min_p}{"o" if overlap else ""}{"g" if glue else ""}{"D" if gpu_draft else ""}{"A" if ADAPTIVE else ""}{f"b{BRANCH}" if BRANCH else ""}{f"f{FOLLOW}" if FOLLOW else ""}{"_" + Path(DRAFT).stem if DRAFT else ""}{f"_bp{BRANCH_P}" if BRANCH_P else ""}{f"_B{BUDGET}k{KSIB}" if BUDGET else ""}{"best" if BEST else ""}{"_wf" if WIDE_FRAC else ""}{f"_ad{ADAPT}" if ADAPT else ""}{f"t{TEMP}" if TEMP != 1.0 else ""}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='store_true')
    ap.add_argument('--only', default=None, help='with --ref: comma list of prompts to (re)run, merged into the saved timings')
    ap.add_argument('--gen', type=int, default=32)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--width', type=int, default=1)
    ap.add_argument('--gpu', type=lambda v: __import__('json').loads(v) if v.startswith('{') else float(v), default=0.2,
                    help='CPU share of IQ2 rows: a number, or JSON per matmul type')
    ap.add_argument('--minp', type=float, default=0.0)
    ap.add_argument('--overlap', action='store_true')
    ap.add_argument('--budget', type=int, default=0, help='budgeted tree: this many draft nodes by path probability (depth = max chain)')
    ap.add_argument('--wide-frac', type=json.loads, default=None, help='per-width CPU share, e.g. {"11":0.24,"13":0.22}')
    ap.add_argument('--adapt', type=float, default=0.0, help='value-sized best-first tree (max --budget nodes, default 15); token worth 0.25 s x this')
    ap.add_argument('--best', action='store_true', help='with --budget: best-first tree (any node may branch)')
    ap.add_argument('--temp', type=float, default=1.0, help='draft probability temperature for --best ranking')
    ap.add_argument('--ksib', type=int, default=2, help='sibling candidates per level for --budget')
    ap.add_argument('--branch-p', type=float, default=0.0, help='add the runner-up sibling where the draft top-1 prob < this')
    ap.add_argument('--draft', default=None, help='draft GGUF path (same tokenizer); default: the 3B Q4_K_S')
    ap.add_argument('--follow', type=int, default=0, help='next depth = last accepted drafts + FOLLOW (5..depth)')
    ap.add_argument('--branch', type=int, default=None, help='siblings (width) only on the first BRANCH levels')
    ap.add_argument('--adaptive', action='store_true', help='per-pass chain depth from the observed acceptance rate (max --depth)')
    ap.add_argument('--threads', type=int, default=8, help='CPU threads for the CPU row share')
    ap.add_argument('--glue', action='store_true', help='v3 pipeline: GPU-resident forward (gpu_forward.py)')
    ap.add_argument('--gpu-draft', action='store_true', help='run the 3B draft on the GPU (gpu_draft.py); implies --glue')
    a = ap.parse_args()
    TAG = '' if a.gen == 32 else str(a.gen)
    THREADS = a.threads
    ADAPTIVE = a.adaptive
    BRANCH = a.branch
    FOLLOW = a.follow
    DRAFT = a.draft
    BRANCH_P = a.branch_p
    BUDGET = a.budget
    KSIB = a.ksib
    BEST = a.best
    WIDE_FRAC = a.wide_frac
    ADAPT = a.adapt
    TEMP = a.temp
    ref_stage(a.gen, a.only and a.only.split(',')) if a.ref else spec_stage(a.gen, a.depth, a.width, a.gpu, a.minp, a.overlap, a.glue, a.gpu_draft)
