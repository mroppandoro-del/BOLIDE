"""Exact speculative decoding with the Gen 27 engine; output must equal the reference build's CPU tokens.

    python generate.py TARGET.gguf --data ref_new.json [--draft DRAFT.gguf | --no-draft] [--share 0.34] [--nodes 15]
Counts only the requested tokens (no overshoot) and reports prompt processing separately.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np


class PassCost:
    """Running estimate of pass seconds by width: seeded with a line, corrected by what each pass took."""
    def __init__(self, t1=0.06, per=0.006): self.t = {}; self.t1, self.per = t1, per
    def at(self, n):
        if n in self.t: return self.t[n]
        ks = sorted(self.t)
        if not ks: return self.t1 + self.per * (n - 1)
        near = min(ks, key=lambda x: abs(x - n)); return self.t[near] + self.per * (n - near)
    def add(self, n, s): self.t[n] = s if n not in self.t else 0.8 * self.t[n] + 0.2 * s
    def step(self, nodes): return max(0.0005, self.at(nodes + 1) - self.at(nodes))      # one more column (root included)


def run(e, draft, prompt, n, max_nodes, cost, ban=()):
    """ban: token ids never chosen (the reference runs with ignore_eos, which bans the end-of-generation ids)."""
    ban = list(ban)
    e.rewind(0); t0 = time.perf_counter(); C = e.gpu.C if e.gpu else 16
    for i in range(0, len(prompt), C): chunk = prompt[i:i + C]; lg = e.forward(chunk); e.commit(list(range(len(chunk))))
    lg[:, ban] = -np.inf; nxt, out, passes = int(lg[-1].argmax()), [], []; t1 = time.perf_counter(); rate = 0.06
    while len(out) < n:
        a = time.perf_counter()
        dt, dp = draft.tree_value(prompt + out + [nxt], max_nodes, rate, lambda nodes: cost.step(nodes) + draft.step_s) if draft else ([], [])
        tk, par = [nxt] + dt, [-1] + dp; b = time.perf_counter(); lg = e.forward(tk, par); lg[:, ban] = -np.inf; d = time.perf_counter(); cost.add(len(tk), d - b)
        path, cur = [0], 0
        while True:
            w = int(lg[cur].argmax()); kid = next((i for i, p in enumerate(par) if p == cur and tk[i] == w), None)
            if kid is None: break
            cur = kid; path.append(kid)
        e.commit(path); out += [tk[i] for i in path]; nxt = w; passes.append(len(path))
        rate = 0.8 * rate + 0.2 * (time.perf_counter() - a) / len(path)
    t2 = time.perf_counter()
    return out[:n], dict(tps=n / (t2 - t1), prompt_s=round(t1 - t0, 3), tokens_per_pass=round(sum(passes) / len(passes), 2), passes=len(passes))


def main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('--data', required=True); a.add_argument('--draft'); a.add_argument('--no-draft', action='store_true')
    a.add_argument('--share', type=float, default=0.34); a.add_argument('--nodes', type=int, default=15); a.add_argument('--gen', type=int, default=128); a.add_argument('--ref', default='new')
    a.add_argument('--out'); o = a.parse_args(argv)
    from engine import Engine
    e = Engine(o.model, ref=o.ref); draft = None
    data = json.loads(Path(o.data).read_text())
    if o.draft and not o.no_draft:                         # the draft takes its VRAM first, the target fills the rest
        from gpu import Kernels
        from qdraft import QDraft
        draft = QDraft(o.draft, Kernels(e.fma), ctx=e.ctx)
    g = e.enable_gpu(share=o.share, share_out=o.share); print(g.stats, flush=True)
    ban = e.m.eog(); print('end-of-generation ids', ban, flush=True)
    cost, res = PassCost(), {}; first = next(iter(data.values()))
    run(e, draft, first['prompt'], 24, o.nodes, cost, ban)      # warm-up: kernels compiled, pass costs measured
    for k, r in data.items():
        ids, s = run(e, draft, r['prompt'], o.gen, o.nodes, cost, ban); s['exact'] = ids == r['ids'][:o.gen]; res[k] = s; print(k, json.dumps(s), flush=True)
    s = dict(geo_tps=round(math.exp(sum(math.log(v['tps']) for v in res.values()) / len(res)), 3), exact=sum(v['exact'] for v in res.values()), of=len(res), stats=g.stats,
             timeouts=g.timeouts, prompts=res)
    if o.out: Path(o.out).write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != 'prompts'}))
    if s['exact'] != s['of']: raise SystemExit('tokens differ from the reference')


if __name__ == '__main__': main()
