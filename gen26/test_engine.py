"""BOLIDE engine vs stock llama.cpp logits (bit-exact), then batch invariance (wide chain, tree)."""
import sys, time, json
import numpy as np
from engine import Engine, ROOT

ref = np.load(ROOT / 'gen26/results/ref_logits.npz')
toks, refl = [int(t) for t in ref['tokens']], ref['logits']
steps = refl.shape[0]
e = Engine(threads=8)


def cmp(name, got, want):
    eq = np.array_equal(got.view('u4'), want.view('u4'))
    d = np.max(np.abs(got.astype(np.float64) - want)) if not eq else 0.0
    print(f'{name}: {"BIT-EXACT" if eq else f"differs, max|diff|={d:.3g}"}  argmax {int(got.argmax())}/{int(want.argmax())}', flush=True)
    return eq


mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
if '--gpu' in sys.argv:
    from pathlib import Path
    gx = e.enable_gpu(cpu_frac=float(sys.argv[sys.argv.index('--gpu') + 1]), glue='--glue' in sys.argv or '--draftmode' in sys.argv,
                      draft_path=(Path.home() / 'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf') if '--draftmode' in sys.argv else None)
    print(f'pinned IQ2 weights in {gx.load_s:.1f}s', flush=True)
results = {}
if mode in ('all', 'single'):
    e.rewind(0); t0 = time.perf_counter(); ok = True
    for i in range(steps):
        lg = e.forward([toks[i]])[0]; e.commit([0])
        ok &= cmp(f'single step {i:2d} (token {toks[i]})', lg, refl[i])
    results['single_exact'] = bool(ok); results['single_s_per_token'] = (time.perf_counter() - t0) / steps
    print('profile', {k: round(v, 2) for k, v in e.prof.items()}, flush=True)
if mode in ('all', 'wide'):
    e.rewind(0); e.prof.clear(); t0 = time.perf_counter()
    lg = e.forward(toks[:steps])
    results['wide_s'] = time.perf_counter() - t0
    for rep in range(2):
        e.rewind(0); e.prof.clear(); t0 = time.perf_counter(); lg2 = e.forward(toks[:steps])
        results[f'wide_s_rep{rep}'] = time.perf_counter() - t0
        assert np.array_equal(lg2.view('u4'), lg.view('u4'))
    ok = all(cmp(f'wide column {i:2d}', lg[i], refl[i]) for i in range(steps))
    results['wide_exact'] = bool(ok)
    print('profile', {k: round(v, 2) for k, v in e.prof.items()}, (e.gpu.prof if e.gpu else ''), flush=True)
if mode in ('all', 'tree'):
    # Prefix committed, then a tree: true continuation chain plus decoy branches at every level.
    n0 = len(toks) - 4
    e.rewind(0); e.forward(toks[:n0]); e.commit(list(range(n0)))
    cont = toks[n0:steps]
    tokens, parents, truth = [], [], []
    prev = -1
    for j, t in enumerate(cont):
        tokens += [t, (t + 17) % 128000]; parents += [prev, prev]
        truth.append(len(tokens) - 2); prev = len(tokens) - 2
    lg = e.forward(tokens, parents)
    ok = all(cmp(f'tree node {truth[j]:2d} (depth {j})', lg[truth[j]], refl[n0 + j]) for j in range(len(cont)))
    results['tree_exact'] = bool(ok)
print(json.dumps(results))
