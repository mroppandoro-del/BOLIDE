"""Measure one llama-server configuration on the eight prompts: decode tokens/s, first-token time and token IDs.

    python bench.py NAME MODEL.gguf [--reps 2] [--tokens 128] [--ref results/other.json] -- <llama-server args>

Greedy decoding. Speeds come from the server's own per-request timings. Results go to results/NAME.json.
"""
import argparse, json, math, subprocess, sys, time, urllib.request
from pathlib import Path
from prompts import PROMPTS
HERE = Path(__file__).resolve().parent
BIN = HERE.parent / '.deps/llamacpp-b13602/bin/llama-server.exe'


def call(port, path, body=None, timeout=1800):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', None if body is None else json.dumps(body).encode(),
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.load(f)


def vram():
    try: return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']).split()[0])
    except Exception: return None


class Server:
    def __init__(self, model, args, port=8127, log=None, wait=600):
        self.port, self.log = port, open(log or HERE / 'results/server.log', 'w', encoding='utf8', errors='replace')
        self.p = subprocess.Popen([str(BIN), '-m', str(model), '--host', '127.0.0.1', '--port', str(port), '-np', '1', '--no-ui', *args],
                                  stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            if self.p.poll() is not None: raise RuntimeError(f'server exited with {self.p.returncode}')
            try:
                if call(port, '/health', timeout=2).get('status') == 'ok': break
            except Exception: pass
            if time.time() - t0 > wait: self.stop(); raise RuntimeError('server did not start in time')
            time.sleep(0.3)
        self.load_s = time.time() - t0

    def text(self, prompt):
        return call(self.port, '/apply-template', {'messages': [{'role': 'user', 'content': prompt}]})['prompt']

    def run(self, text, tokens):
        r = call(self.port, '/completion', dict(prompt=text, n_predict=tokens, temperature=0, top_k=1, seed=1, ignore_eos=True,
                                                cache_prompt=False, return_tokens=True))
        t = r['timings']
        return dict(n=t['predicted_n'], ms=t['predicted_ms'], tps=t['predicted_per_second'], prompt_n=t['prompt_n'],
                    prompt_ms=t['prompt_ms'], draft_n=t.get('draft_n', 0), accepted=t.get('draft_n_accepted', 0), ids=r['tokens'])

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(20)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.log.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.stop()


def gmean(x): return math.exp(sum(map(math.log, x)) / len(x))


def measure(name, model, args, reps=2, tokens=128, ref=None, prompts=PROMPTS, quiet=False):
    runs = {}
    with Server(model, args, log=HERE / f'results/{name}.log') as s:
        s.run(s.text('Say hello.'), 16)
        for rep in range(reps):
            for k, p in prompts.items(): runs.setdefault(k, []).append(s.run(s.text(p), tokens))
        mem = vram(); load = s.load_s
    out = dict(name=name, model=Path(model).name, args=[str(a) for a in args], tokens=tokens, reps=reps, load_s=round(load, 1), vram_mb=mem)
    # per prompt: median of the repeats; overall: geometric mean of the prompts
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
    out['tps'] = {k: round(med([r['tps'] for r in v]), 3) for k, v in runs.items()}
    out['geo_tps'] = round(gmean(out['tps'].values()), 3)
    out['total_s'] = {k: round(med([(r['ms'] + r['prompt_ms']) / 1e3 for r in v]), 3) for k, v in runs.items()}
    dn, da = sum(r['draft_n'] for v in runs.values() for r in v), sum(r['accepted'] for v in runs.values() for r in v)
    out['accept'] = round(da / dn, 3) if dn else None
    out['stable'] = all(r['ids'] == v[0]['ids'] for v in runs.values() for r in v)
    out['ids'] = {k: v[0]['ids'] for k, v in runs.items()}
    if ref:
        other = json.loads((HERE / f'results/{ref}.json').read_text())
        out['ref'], out['same_as_ref'] = ref, sum(out['ids'][k] == other['ids'][k] for k in out['ids'])
        out['speedup'] = round(gmean([out['tps'][k] / other['tps'][k] for k in out['tps']]), 3)
    (HERE / f'results/{name}.json').write_text(json.dumps(out))
    if not quiet: print(json.dumps({k: v for k, v in out.items() if k not in ('ids', 'total_s', 'model')}), flush=True)
    return out


if __name__ == '__main__':
    argv = sys.argv[1:]; cut = argv.index('--') if '--' in argv else len(argv)
    a = argparse.ArgumentParser(); a.add_argument('name'); a.add_argument('model')
    a.add_argument('--reps', type=int, default=2); a.add_argument('--tokens', type=int, default=128); a.add_argument('--ref')
    o = a.parse_args(argv[:cut])
    measure(o.name, o.model, argv[cut + 1:], o.reps, o.tokens, o.ref)
