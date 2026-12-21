"""Replay simulator for draft-tree policies.

BOLIDE's verified output equals stock llama.cpp greedy decoding token for token, so the tokens a
70B pass accepts from any draft tree are fixed by the reference continuation (results/ref{gen}_*.npz):
the longest tree path that matches it. This script runs only the GPU draft, replays each policy
against the reference, and counts the exact passes and nodes the real engine would use. Time is
then modelled as  sum(pass_time(nodes) + measured draft time)  with pass_time measured on the
engine (PASS table, seconds, root included). Rank policies here; confirm winners with bench_spec.py.

usage: python sim_tree.py --gen 128 --draft PATH  chain:8 budget:8:2 best:8:3 best:9:3:0.8 ...
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'gen23'), str(HERE.parent / '.deps')]
PROMPTS = ('story', 'code', 'explain', 'qa')
TOK_S = 0.25      # seconds one committed token is worth (about pass time / tokens per pass)
# measured verify pass time (s) vs tree nodes incl. root: 1B Q4_K_M layout, cpu_frac 0.27, 16 share threads
# (9, 10, 13: aligned act layout; the others from the run before it)
PASS = {1: 1.12, 5: 1.10, 9: 1.137, 10: 1.153, 11: 1.274, 12: 1.286, 13: 1.388, 17: 2.85, 25: 3.02}


def pass_time(n):
    ks = sorted(PASS)
    if n in PASS: return PASS[n]
    lo = max(k for k in ks if k <= n); hi = min(k for k in ks if k >= n)
    return PASS[lo] + (PASS[hi] - PASS[lo]) * (n - lo) / (hi - lo)


def policy(draft, spec):
    kind, *a = spec.split(':')
    if kind == 'chain': d = int(a[0]); return lambda seq: draft.tree(seq, d, 1)
    if kind == 'budget': B, k = int(a[0]), int(a[1]); return lambda seq: draft.tree_budget(seq, B, dmax=24, ksib=k)
    if kind == 'best':
        B, k = int(a[0]), int(a[1]); t = float(a[2]) if len(a) > 2 else 1.0
        return lambda seq: draft.tree_best(seq, B, k=k, temp=t)
    if kind == 'adapt':        # adapt:MAX:k:scale  (scale multiplies the time a token is worth)
        M, k, sc = int(a[0]), int(a[1]), float(a[2])
        cost = lambda n: pass_time(n + 1) - pass_time(n)
        return lambda seq: draft.tree_adaptive(seq, M, cost, TOK_S * sc, k=k)
    if kind == 'look':         # look:B:k:EXTRA:MINMATCH
        B, k, X, mm = int(a[0]), int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 2
        return lambda seq: draft.tree_lookup(seq, B, X, k=k, min_match=mm)
    if kind == 'bestb':
        B, k, m = int(a[0]), int(a[1]), int(a[2])
        return lambda seq: draft.tree_best_batched(seq, B, k=k, m=m)
    raise ValueError(spec)


def replay(draft, pol, toks, want):
    out, nxt, passes, nodes, tdraft = [], want[0], [], [], 0.0
    while True:
        seq = toks + out + [nxt]
        t0 = time.perf_counter(); dt, dp = pol(seq); tdraft += time.perf_counter() - t0
        tokens, parents = [nxt] + dt, [-1] + dp
        j, cur, path = len(out) + 1, 0, [0]
        while j < len(want):
            kids = [i for i, p in enumerate(parents) if p == cur and tokens[i] == want[j]]
            if not kids: break
            cur = kids[0]; path.append(cur); j += 1
        out += [tokens[i] for i in path]; passes.append(len(path)); nodes.append(len(tokens))
        if j >= len(want): break
        nxt = want[j]
    assert out == want[:len(out)]
    return passes, nodes, tdraft


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', type=int, default=128)
    ap.add_argument('--draft', default=str(Path.home() / 'Downloads/draft1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf'))
    ap.add_argument('--head', type=int, default=0, help='draft head scores only token ids below this')
    ap.add_argument('--pass-table', default=None, help='JSON {nodes: seconds} merged into PASS (measured values only)')
    ap.add_argument('--flat', type=int, default=0, help='what-if: passes up to this many nodes cost the same as 9 nodes')
    ap.add_argument('policies', nargs='+')
    a = ap.parse_args()
    if a.pass_table:
        PASS.update({int(k): v for k, v in json.loads(a.pass_table).items()})
    if a.flat:
        for n in range(9, a.flat + 1): PASS[n] = PASS[9]
    from gpu_draft import GpuDraft
    draft = GpuDraft(a.draft)
    if a.head: draft.head_rows = a.head
    tag = '' if a.gen == 32 else str(a.gen)
    refs = {}
    for n in PROMPTS:
        r = np.load(HERE / f'results/ref{tag}_{n}.npz'); k = int(r['n_prompt'])
        refs[n] = ([int(t) for t in r['tokens'][:k]], [int(t) for t in r['tokens'][k:]])
    rows = []
    for spec in a.policies:
        pol = policy(draft, spec); per = {}
        replay(draft, pol, *refs['code'])          # warm-up (kernels, caches)
        for n, (toks, want) in refs.items():
            passes, nodes, tdraft = replay(draft, pol, toks, want)
            t = sum(pass_time(x) for x in nodes) + tdraft
            per[n] = dict(tok_per_pass=round(sum(passes) / len(passes), 2), passes=len(passes),
                          mean_nodes=round(float(np.mean(nodes)), 2), draft_s=round(tdraft / len(passes), 3),
                          model_tps=round(sum(passes) / t, 3))
        geo = float(np.exp(np.mean([np.log(v['model_tps']) for v in per.values()])))
        rows.append(dict(policy=spec, model_geo_tps=round(geo, 3), prompts=per))
        print(json.dumps(rows[-1]), flush=True)
    (HERE / f'results/sim_tree{tag}{f"_flat{a.flat}" if a.flat else ""}{f"_head{a.head}" if a.head else ""}.json').write_text(json.dumps(rows, indent=1))
