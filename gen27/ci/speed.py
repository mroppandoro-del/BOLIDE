"""CPU-only speed: stock llama-server against the setting the BOLIDE tool picks, interleaved, on a shared machine.

    python speed.py --row llama3.2-1b [--rounds 5] [--budget 420] [--minutes 60] [--out DIR]

1. `bolide.py tune` runs as a user would run it. It has its own prompts; the scored ones are truth/holdout.py.
2. Rounds of stock, bolide, control in turns, order reversed every round. `control` is stock again under another name:
   whatever it shows against stock is noise.
3. Every repeat is reported. A ratio is given only when its rounds agree (verdict()); otherwise the range is given and
   called unstable. Nothing is averaged over rounds, models or machines.

Measured: llama-server with the tool's flags. Not measured: the tool's proxy and its per-request draft control.
"""
import argparse, json, math, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path
from common import HERE, LLAMA, ROOT, SERVER, host, model_files, summary, table

sys.path.append(str(HERE.parent / 'truth'))
from holdout import PROMPTS

ENV = dict(os.environ, LLAMA_ARG_DEVICE='none')            # the macOS build has Metal; everything here is CPU only
STOCK = ['-c', '4096', '-np', '1']                         # as plan.stock() in the tool
MIN_TOKENS, MAX_TOKENS = 32, 96
RATIO_SPREAD, SPEED_SPREAD, NOISE = 1.05, 1.15, 1.03       # limits for calling a ratio stable
MARGIN = 1.02                                              # smallest difference called faster or slower, as in the tool


class Server:
    def __init__(self, model, args, log):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        self.path, self.log = Path(log), open(log, 'w', encoding='utf8', errors='replace')
        self.p = subprocess.Popen([str(SERVER), '-m', str(model), '--host', '127.0.0.1', '--port', str(self.port), '--no-ui', '-lv', '4', *args],
                                  stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=ENV)
        stop = time.time() + 600
        while True:
            if self.p.poll() is not None: self.log.close(); raise RuntimeError(f'llama-server ended with code {self.p.returncode}: {self.tail()}')
            try:
                if self.call('/health', timeout=2).get('status') == 'ok': break
            except (OSError, ValueError): pass
            if time.time() > stop: self.__exit__(); raise RuntimeError('llama-server did not start in 10 minutes')
            time.sleep(0.3)

    def tail(self): return ' / '.join(self.path.read_text('utf8', 'replace').splitlines()[-3:])

    def call(self, path, body=None, timeout=1800):
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', None if body is None else json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(r, timeout=timeout) as f: return json.load(f)

    def run(self, prompt, n, ignore_eos=True):
        text = self.call('/apply-template', {'messages': [{'role': 'user', 'content': prompt}]})['prompt']
        r = self.call('/completion', dict(prompt=text, n_predict=n, temperature=0, top_k=1, seed=1, ignore_eos=ignore_eos, cache_prompt=False, return_tokens=True)); t = r['timings']
        return dict(n=t['predicted_n'], tps=round(t['predicted_per_second'], 3), prompt_n=t['prompt_n'], prompt_ms=round(t['prompt_ms'], 1), ms=round(t['predicted_ms'], 1),
                    draft_n=t.get('draft_n', 0), accepted=t.get('draft_n_accepted', 0), ids=r['tokens'])

    def __enter__(self): return self

    def __exit__(self, *_):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(20)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.log.close()


def tune(model, budget, out):
    """The tool's own choice: the profile written by `bolide.py tune`."""
    cache = out / 'tool'; cache.mkdir(parents=True, exist_ok=True)
    with open(out / 'tune.log', 'w', encoding='utf8') as log:
        code = subprocess.run([sys.executable, str(HERE.parent / 'tool/bolide.py'), 'tune', str(model), '--server', str(SERVER), '--models', str(model.parent), '--budget', str(budget)],
                              env=dict(ENV, BOLIDE_CACHE=str(cache), PYTHONUTF8='1'), stdout=log, stderr=subprocess.STDOUT, timeout=3600).returncode
    text = (out / 'tune.log').read_text('utf8', 'replace'); print(text, flush=True)
    found = [p for p in cache.rglob('*.json') if '"config"' in p.read_text('utf8')]
    if code or len(found) != 1: raise RuntimeError(f'bolide.py tune ended with code {code} and {len(found)} profiles: {" / ".join(text.splitlines()[-2:])}')
    return json.loads(found[0].read_text('utf8'))


def one_round(base, other, key):
    """Geometric mean over the prompts of one round: other against base, both from the same few minutes."""
    f = {'decode': lambda v: 1 / v['tps'], 'total': lambda v: v['prompt_ms'] + v['ms']}[key]
    return math.exp(sum(math.log(f(base[k]) / f(other[k])) for k in base) / len(base))


def verdict(rounds, role):
    """Per-round ratios of `role` to stock and what may be said about them."""
    pairs = [(r['stock'], r[role]) for r in rounds]
    ratios = [one_round(a, b, 'decode') for a, b in pairs]; noise = [one_round(r['stock'], r['control'], 'decode') for r in rounds]
    spread = lambda v: max(v) / min(v)
    speed = max(spread([r[c][k]['tps'] for r in rounds]) for c in ('stock', role) for k in rounds[0]['stock'])
    why = []
    if len(rounds) < 3: why.append(f'only {len(rounds)} rounds')
    if spread(ratios) > RATIO_SPREAD: why.append(f'rounds differ by {spread(ratios):.2f}x')
    if speed > SPEED_SPREAD: why.append(f'one prompt varied by {speed:.2f}x between rounds')
    if max(max(noise), 1 / min(noise)) > NOISE: why.append(f'stock against itself gave {min(noise):.2f} to {max(noise):.2f}')
    d = dict(ratios=[round(x, 4) for x in ratios], total_ratios=[round(one_round(a, b, 'total'), 4) for a, b in pairs], control=[round(x, 4) for x in noise],
             ratio_spread=round(spread(ratios), 4), largest_prompt_spread=round(speed, 4), stable=not why, reasons=why)
    if why: d['text'] = f'NOT STABLE ({"; ".join(why)}). Range {min(ratios):.2f}x to {max(ratios):.2f}x; no single ratio is given.'
    else:
        call = 'faster in every round' if min(ratios) > max(noise + [MARGIN]) else 'slower in every round' if max(ratios) < min(noise + [1 / MARGIN]) else 'no difference beyond noise'
        d['text'] = f'Stable: {call}. Middle round {sorted(ratios)[(len(ratios) - 1) // 2]:.2f}x (range {min(ratios):.2f}x to {max(ratios):.2f}x).'
    return d


def report(d):
    h, rounds, lines = d['host'], d['rounds'], []
    lines += [f'### CPU speed: {d["row"]}, {h["platform"]}', '', f'{h["cpu"]}, {h["logical_cpus"]} logical CPUs, llama.cpp {LLAMA["tag"]}, image {h["image"] or "unknown"}. Shared virtual machine.', '']
    if d['error']: lines.append(f'**Stopped: {d["error"]}**')
    if d['tool']:
        c = d['tool']['config']; own = c['args'][len(STOCK):] if c['args'][:len(STOCK)] == STOCK else c['args']
        lines.append(f'BOLIDE chose `{c["name"]}`' + (f': `{" ".join(own)}`' + (f', draft {Path(c["draft"]).name}' if c['draft'] else '') if own else ', the stock settings. There is nothing to compare; only the noise check ran') + '.')
        t = d['tool']; tried = sorted(t['table'].items(), key=lambda x: -x[1]['speedup'])
        lines += ['', 'Tried while tuning (quick single runs, whole answers, on the tool\'s own prompts): ' + ', '.join(f'`{n}` {v["speedup"]:.2f}x' for n, v in tried) + '.']
        if t['failed']: lines.append('Did not run: ' + ', '.join(f'`{n}` ({str(e)[:80]})' for n, e in t['failed'].items()) + '.')
    if rounds:
        keys = list(rounds[0]['stock']); roles = [c for c in ('stock', 'bolide', 'control') if c in rounds[0]]
        ratio = lambda r, c: '' if c == 'stock' else f'{one_round(r["stock"], r[c], "decode"):.3f}x'
        lines += ['', 'Decode tokens per second, every repeat:', '', table(('setting', 'round', *keys, 'against stock, same round'),
                  [(c, i + 1, *(f'{r[c][k]["tps"]:.2f}' for k in keys), ratio(r, c)) for c in roles for i, r in enumerate(rounds)]), '',
                  'Spread (slowest to fastest repeat of the same prompt):', '', table(('setting', *keys), [(c, *(f'{max(v) / min(v):.2f}' for k in keys for v in [[r[c][k]['tps'] for r in rounds]])) for c in roles]), '']
        for role, v in d['verdicts'].items(): lines.append(f'**{role}: {v["text"]}** With prompt time, by round: {", ".join(f"{x:.2f}x" for x in v["total_ratios"])}.')
        if 'bolide' in roles:
            same = sum(rounds[0]['stock'][k]['ids'] == rounds[0]['bolide'][k]['ids'] for k in keys)
            lines.append(f'\nTexts equal to stock in round 1: {same} of {len(keys)}.')
    return '\n'.join(lines)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--row', required=True); a.add_argument('--rounds', type=int, default=5); a.add_argument('--budget', type=int, default=420)
    a.add_argument('--minutes', type=float, default=60, help='start no new round after this'); a.add_argument('--out', type=Path, default=HERE / 'out'); o = a.parse_args()
    t0 = time.time(); o.out.mkdir(parents=True, exist_ok=True); model = model_files(o.row)[0]; file = o.out / f'{o.row}.json'
    d = dict(row=o.row, model=model.name, llama=LLAMA['tag'], host=host(), tool=None, configs={}, threads={}, lengths=None, rounds=[], verdicts={}, error=None)
    save = lambda: file.write_text(json.dumps(d, indent=1), 'utf8')
    try:
        d['tool'] = tune(model, o.budget, o.out); c = d['tool']['config']; save()
        d['configs'] = dict(stock=STOCK, control=STOCK)
        if c['name'] != 'stock': d['configs'] = dict(stock=STOCK, bolide=[*c['args'], *(['-md', c['draft']] if c['draft'] else [])], control=STOCK)
        names = list(d['configs']); longest = 0
        for r in range(o.rounds):
            t1 = time.time()
            if r and t1 - t0 + longest > o.minutes * 60: print(f'time limit: stopping after {r} rounds'); break
            got = {}
            for name in names if r % 2 == 0 else names[::-1]:
                log = o.out / f'{o.row}-{name}-{r + 1}.log'
                with Server(model, d['configs'][name], log) as s:
                    if d['lengths'] is None:                # where stock itself ends each answer, so nobody is timed on text after it
                        d['lengths'] = {k: max(MIN_TOKENS, s.run(p, MAX_TOKENS, ignore_eos=False)['n']) for k, p in PROMPTS.items()}
                    s.run('Hi.', 8)
                    got[name] = {k: s.run(p, d['lengths'][k]) for k, p in PROMPTS.items()}
                m = re.search(r'n_threads\s*=\s*(\d+)', log.read_text('utf8', 'replace')); d['threads'][name] = m and int(m[1])
                print(r + 1, name, {k: v['tps'] for k, v in got[name].items()}, flush=True)
            d['rounds'].append({n: got[n] for n in names}); longest = max(longest, time.time() - t1); save()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as e: d['error'] = f'{type(e).__name__}: {e}'
    if d['rounds']: d['verdicts'] = {n: verdict(d['rounds'], n) for n in d['rounds'][0] if n != 'stock'}
    d['minutes'] = round((time.time() - t0) / 60, 1); save(); summary(report(d))
    sys.exit(bool(d['error']))


if __name__ == '__main__': main()
