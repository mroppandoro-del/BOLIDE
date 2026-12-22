"""Run llama-server, measure settings against stock and keep the winner. Apache 2.0."""
import atexit, http.client, io, json, math, re, socket, statistics, subprocess, time, urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
import control, hardware, plan

# Different from the project's benchmark prompts on purpose: tuning on the test set would flatter the score.
PROMPTS = {
    'prose': 'Describe an early morning at a fishing harbour, in a few paragraphs.',
    'code': 'Write a Python class for a bank account with deposit, withdraw and a transaction history. Include docstrings.',
    'edit': 'Correct the spelling and return the full text.\n\nThe comittee met on Tuesday to discus the new bridge. It will be 240 '
            'metres long and carry two lanes of trafic. Work begins in March and shoud take eighteen months. Residents asked about '
            'noise, and the enginer promised that no work would happen at night.',
    'advice': 'What should I check before buying a used car? Give me a short list with reasons.',
}
MARGIN = math.log(1.02)      # a setting must beat stock by at least 2% after allowing for noise


def free_port():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


class Server:
    """One llama-server process. post() is for one caller at a time."""
    conn = None

    def __init__(self, binary, model, cfg, log, extra=(), wait=900):
        self.port, self.log_path = free_port(), Path(log)
        self.free_before = (hardware.gpu() or {}).get('free')
        self.log = open(log, 'w', encoding='utf8', errors='replace')
        self.p = subprocess.Popen([str(binary), '-m', str(model), '--host', '127.0.0.1', '--port', str(self.port), *cfg.argv(), *extra],
                                  stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **hardware.QUIET)
        atexit.register(self.stop)
        stop = time.time() + wait
        try:
            while True:
                if self.p.poll() is not None: raise RuntimeError(f'llama-server stopped with code {self.p.returncode}; see {log}')
                try:
                    if self.post('/health', timeout=2).get('status') == 'ok': break
                except (OSError, ValueError): pass
                if time.time() > stop: raise RuntimeError(f'llama-server did not start in time; see {log}')
                time.sleep(0.25)
        except BaseException: self.stop(); raise
        self.free_after = (hardware.gpu() or {}).get('free')

    def open(self, path, body=None, timeout=3600):
        data = None if body is None else json.dumps(body).encode()
        return urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data, {'Content-Type': 'application/json'}), timeout=timeout)

    def post(self, path, body=None, timeout=3600):
        """One JSON call on a kept-alive connection: a new one per call would cost more than the call for two-token pieces."""
        data = None if body is None else json.dumps(body)
        for again in (True, False):
            try:
                if self.conn is None: self.conn = http.client.HTTPConnection('127.0.0.1', self.port)
                if self.conn.sock: self.conn.sock.settimeout(timeout)
                self.conn.timeout = timeout
                self.conn.request('POST' if body is not None else 'GET', path, data, {'Content-Type': 'application/json'})
                f = self.conn.getresponse(); raw = f.read(); break
            except (http.client.HTTPException, OSError) as e:
                self.conn.close(); self.conn = None
                if not again or isinstance(e, TimeoutError): raise OSError(f'{type(e).__name__}: {e}') from e   # retry once: an idle connection may have been closed
        if f.status >= 400: raise HTTPError(path, f.status, f.reason, f.headers, io.BytesIO(raw))
        return json.loads(raw)

    def template(self, body): return self.post('/apply-template', body)['prompt']

    def tokenize(self, text): return self.post('/tokenize', {'content': text, 'add_special': True, 'parse_special': True})['tokens']

    def detokenize(self, tokens): return self.post('/detokenize', {'tokens': tokens})['content']

    def run(self, prompt, tokens, timeout=3600):
        text = self.template({'messages': [{'role': 'user', 'content': prompt}]})
        r = self.post('/completion', dict(prompt=text, n_predict=tokens, temperature=0, top_k=1, seed=1, ignore_eos=True,
                                          cache_prompt=False, return_tokens=True), timeout)
        return dict(r['timings'], ids=r['tokens'])

    def pieces_ms(self, prompt, tokens):
        """Wall time per token when an answer is made of two-token pieces, which never draft."""
        ids = self.tokenize(self.template({'messages': [{'role': 'user', 'content': prompt}]}))
        body = dict(temperature=0, top_k=1, ignore_eos=True, return_tokens=True, n_predict=control.OFF)
        ids += self.post('/completion', dict(body, prompt=ids))['tokens']
        t = time.perf_counter()
        for _ in range(tokens // control.OFF): ids += self.post('/completion', dict(body, prompt=ids))['tokens']
        return (time.perf_counter() - t) * 1e3 / (tokens // control.OFF * control.OFF)

    @property
    def gpu_layers(self):
        """Layers in VRAM, from the log (needs -lv 4)."""
        m = re.search(r'offloaded (\d+)/\d+ layers to GPU', self.log_path.read_text('utf8', 'replace'))
        return int(m[1]) if m else None

    def stop(self):
        atexit.unregister(self.stop)
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(15)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.log.close()


class Tuner:
    """Successive halving. launch(cfg) is a context manager giving a server; only one runs at a time because VRAM holds only one."""
    def __init__(self, launch, budget=300, clock=time.monotonic, say=print):
        self.launch, self.clock, self.say = launch, clock, say
        self.stop_at, self.runs, self.configs, self.rows, self.ids = clock() + budget, {}, {}, {}, {}
        self.budget, self.launch_s, self.stock_ms, self.failed = budget, 0, 0, {}

    def left(self): return self.stop_at - self.clock()

    def trial(self, cfg, prompts, tokens, after=None, force=False):
        """Load one setting and time it on the prompts. False if it failed or if the time kept for the final would be used up."""
        if cfg.name in self.failed or not force and self.left() < 6 * self.launch_s: return False
        t0 = self.clock(); limit = 30 + 6 * tokens * self.stock_ms / 1e3 if self.stock_ms else 3600
        try:
            with self.launch(cfg) as s:
                if getattr(s, 'free_after', None) is not None and s.free_after < plan.FLOOR // 2 and cfg.name != 'stock':
                    raise RuntimeError(f'leaves only {s.free_after} MiB of VRAM')
                s.run('Hi.', 4)                                        # warm up
                for name in prompts:
                    r = s.run(PROMPTS[name], tokens, limit)
                    ms = r['predicted_ms'] / max(r['predicted_n'] - 1, 1)
                    self.runs.setdefault(cfg.name, {}).setdefault(name, []).append((tokens, math.log(r['prompt_ms'] + 256 * ms), ms))
                    self.rows.setdefault(cfg.name, []).append((*control.counts(r), r['predicted_ms']))
                    self.ids.setdefault((cfg.name, name), r['ids'])
                if after: after(s)
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            if cfg.name == 'stock': raise RuntimeError(f'stock llama-server does not run this model: {e}') from e
            self.failed[cfg.name] = str(e); self.runs.pop(cfg.name, None); self.say(f'  {cfg.name:28} rejected: {e}')
            return False
        if cfg.name == 'stock': self.stock_ms = self.ms('stock')
        self.configs[cfg.name] = cfg; self.launch_s = self.clock() - t0
        self.say(f'  {cfg.name:28} {1e3 / self.ms(cfg.name):7.2f} tokens/s' + (f'   {math.exp(self.score(cfg.name)[0]):5.2f}x stock' if 'stock' in self.runs else ''))
        return True

    def cell(self, name, prompt):
        """Runs of one prompt at its longest length only: acceptance changes along a text."""
        v = self.runs.get(name, {}).get(prompt, []); top = max((t for t, *_ in v), default=0)
        return [x for x in v if x[0] == top]

    def ms(self, name): return math.exp(statistics.fmean(math.log(statistics.median(m for *_, m in self.cell(name, p))) for p in self.runs[name]))

    def noise(self):
        """Spread of one measurement, from everything measured more than once. Never trusted below 2%."""
        dev = [(x - statistics.fmean(v)) ** 2 * len(v) / (len(v) - 1) for n in self.runs for p in self.runs[n]
               for v in [[y for _, y, _ in self.cell(n, p)]] if len(v) > 1 for x in v]
        return max(0.02, math.sqrt(statistics.fmean(dev)) if dev else 0.05)

    def score(self, name):
        """(log speedup of a 256-token answer against stock, its standard error)."""
        both = [p for p in self.runs[name] if p in self.runs['stock']]
        pick = lambda n, p: [y for _, y, _ in self.cell(n, p)]
        d = [statistics.median(pick('stock', p)) - statistics.median(pick(name, p)) for p in both]
        var = sum(1 / len(pick('stock', p)) + 1 / len(pick(name, p)) for p in both) / len(both) ** 2
        return statistics.fmean(d), self.noise() * math.sqrt(var)

    def best(self, among=None): return max((n for n in self.runs if n != 'stock' and (among is None or n in among)), key=lambda n: self.score(n)[0], default='stock')

    def race(self, cfgs, tokens):
        """Everyone runs half length on two prompts; the better half runs again at full length."""
        cfgs = [c for c in cfgs if self.trial(c, ('prose', 'code'), tokens // 2 if len(cfgs) > 3 else tokens)]
        if len(cfgs) > 3:
            for c in sorted(cfgs, key=lambda c: -self.score(c.name)[0])[:(len(cfgs) + 1) // 2]: self.trial(c, ('prose', 'code'), tokens)

    def final(self, tokens):
        """The two leaders and stock take turns on all prompts, in alternating order, until time is up or the answer is clear."""
        top = sorted((n for n in self.runs if n != 'stock'), key=lambda n: -self.score(n)[0])[:2]
        order = ['stock', *top]
        for n in order: self.runs.pop(n)       # fresh numbers only: the leaders were partly chosen for their lucky runs
        for turn in range(3):
            if turn and self.left() < 1.2 * self.launch_s * len(order): break
            for n in order: self.trial(self.configs[n], tuple(PROMPTS), tokens, force=True)
            order.reverse(); top = [n for n in top if n in self.runs]
            if turn and top and abs(self.score(top[0])[0] - MARGIN) > 4 * self.score(top[0])[1]: break

    def choose(self):
        """The best setting that is faster than stock beyond noise and was timed against it on every prompt; otherwise stock."""
        for n in sorted((n for n in self.runs if n != 'stock'), key=lambda n: -self.score(n)[0]):
            s, e = self.score(n)
            if len(self.runs[n]) == len(PROMPTS) and len(self.runs['stock']) == len(PROMPTS) and s - 1.64 * e > MARGIN: return self.configs[n]
        return self.configs['stock']


def tune(t, model, hw, ctx, drafts):
    """The whole search. Returns the profile as plain data."""
    whole = plan.on_gpu(model, hw, ctx); base = plan.stock(ctx)
    t.trial(base, ('prose', 'code'), 10, force=True)
    if t.launch_s * 15 > t.budget:                             # a very large model: the box grows, but not past 20 minutes
        t.stop_at += max(0, min(1200, t.launch_s * 15) - t.budget); t.budget = max(t.budget, min(1200, t.launch_s * 15))
    # about 14 loads fit in the budget; give each one's text a share of it
    tokens = max(12, min(96, int(t.budget / 14 / 3 / (t.ms('stock') / 1e3)))) // 2 * 2
    if whole: tokens = 128
    seen = {}
    look = lambda s: seen.update(ngl=s.gpu_layers, before=s.free_before, after=s.free_after)
    place = plan.placements(model, hw, ctx)
    for c in place: t.trial(c, ('prose', 'code'), tokens, look if c.name == 'fill' else None)
    if seen.get('ngl') and seen.get('after') is not None:
        fill = next(c for c in place if c.name == 'fill')
        for c in plan.climb(model, fill, seen['ngl'], seen['before'], seen['after']): t.trial(c, ('prose', 'code'), tokens)
    name = t.best(); best = t.configs[name] if name in t.configs and t.score(name)[0] > 0 else base
    t.race(plan.with_drafts(model, best, drafts, ctx, whole), tokens)
    lead = t.configs[t.best()]
    for c in (plan.add_copy(lead, whole) if lead.speculative else []) + plan.thread_options(lead, hw, whole):
        t.trial(c, ('prose', 'code'), tokens)
    t.final(tokens)
    win = t.choose()
    plain = max((n for n in t.runs if not t.configs[n].speculative), key=lambda n: t.score(n)[0])
    s, e = t.score(win.name)
    profile = dict(config=vars(win), plain=vars(t.configs[plain]), fallback=vars(place[0] if not whole else base), speedup=round(math.exp(s), 3),
                   low=round(math.exp(s - 1.64 * e), 3), noise=round(t.noise(), 3), cost=None, off_ms=None, plain_ms=round(t.ms(plain), 3),
                   same_text=sum(same(t.ids[win.name, p], t.ids['stock', p]) for p in PROMPTS if (win.name, p) in t.ids), prompts=len(PROMPTS),
                   table={n: dict(speedup=round(math.exp(t.score(n)[0]), 3), tps=round(1e3 / t.ms(n), 2)) for n in t.runs}, failed=t.failed)
    if win.draft:                                              # what the per-request controller needs to know
        profile['cost'] = control.fit_cost([(s, d, ms) for s, _, d, ms in t.rows[win.name]])
        got = []
        t.trial(win, ('prose',), 12, lambda s: got.append(s.pieces_ms(PROMPTS['prose'], min(tokens, 24))), force=True)
        profile['off_ms'] = got[0] if got else None
    return profile


def same(a, b): n = min(len(a), len(b)); return a[:n] == b[:n]


def launcher(binary, model, folder):
    @contextmanager
    def launch(cfg):
        s = Server(binary, model.path, cfg, Path(folder) / f'tune-{re.sub(r"[^A-Za-z0-9.]+", "_", cfg.name)}.log', ('--no-ui', '-lv', '4'))
        try: yield s
        finally: s.stop()
    return launch
