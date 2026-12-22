"""Tests of serve.py with a stand-in engine: no model, no GPU, no llama.cpp. About a second."""
import contextlib, json, sys, threading, unittest, urllib.error, urllib.request
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1] / 'tool'))
import compare, serve
V, END = 600, 599


def row(seq):
    """Logits that depend on the whole sequence, as a language model's do."""
    h = 7
    for t in seq: h = (h * 31 + t) % 1000003
    return np.random.default_rng(h).normal(size=V).astype(np.float32) * 3


class Engine:
    """Same contract as engine.Engine: columns see the prefix and their ancestors; commit keeps one path."""
    ctx = 400
    def __init__(self): self.seq, self.batch, self.columns, self.fail = [], None, 0, False
    def rewind(self, n): assert n <= len(self.seq); self.seq = self.seq[:n]
    def forward(self, tokens, parents=None):
        if self.fail: self.fail = False; raise RuntimeError('lost device')
        parents = list(range(-1, len(tokens) - 1)) if parents is None else parents; assert len(self.seq) + len(tokens) <= self.ctx and len(tokens) <= 16
        self.paths = []
        for t, p in zip(tokens, parents): self.paths.append((self.seq if p < 0 else self.paths[p]) + [t])
        self.columns += len(tokens); return np.stack([row(s) for s in self.paths])
    def commit(self, path): self.seq = list(self.paths[path[-1]])


class Draft:
    """Guesses the true next token most of the time, with a wrong sibling at each step."""
    step_s = 0.001
    def __init__(self, right=0.8): self.right, self.r = right, np.random.default_rng(0)
    def tree_value(self, seq, room, rate, cost):
        toks, par, cur, at = [], [], list(seq), -1
        while len(toks) + 2 <= room:
            l = row(cur); a, b = np.argsort(-l)[:2]; good = self.r.random() < self.right
            toks += [int(b if good else a) if good else 5, int(a if good else b)]; par += [at + 1 if at >= 0 else 0] * 2; at = len(toks) - 1; cur.append(toks[-1])
        return toks, par


class Cost:
    def step(self, n): return 0.001
    def add(self, n, s): pass


def plain(prompt, n, pick):
    seq, out = list(prompt), []
    while len(out) < n and (not out or out[-1] != END): out.append(pick(row(seq))); seq.append(out[-1])
    return out


class Generation(unittest.TestCase):
    def run_(self, s, prompt, n, pick): return [t for part in s.generate(prompt, n, pick) for t in part]

    def test_drafting_never_changes_the_answer(self):
        for seed in range(4):
            p = np.random.default_rng(seed).integers(0, V - 1, 40).tolist(); want = plain(p, 60, serve.picker(0))
            for d in (None, Draft(), Draft(0.0)):
                e = Engine(); s = serve.Session(e, d, Cost(), [END]); self.assertEqual(self.run_(s, p, 60, serve.picker(0)), want); self.assertEqual(s.held, e.seq)
            self.assertLess(s.passes, 60)

    def test_sampling_uses_one_draw_per_token(self):
        p = list(range(10)); want = plain(p, 40, serve.picker(seed=3))
        for d in (None, Draft()): self.assertEqual(self.run_(serve.Session(Engine(), d, Cost(), [END]), p, 40, serve.picker(seed=3)), want)

    def test_cache_reuse_limit_and_context(self):
        e = Engine(); s = serve.Session(e, Draft(), Cost(), [END]); p = list(range(50)); a = self.run_(s, p, 20, serve.picker(0)); before = e.columns
        q = p + a + [3, 4]; self.assertEqual(self.run_(s, q, 5, serve.picker(0)), plain(q, 5, serve.picker(0))); self.assertLess(e.columns - before, 40)
        for n in (1, 2, 7): self.assertEqual(self.run_(s, p, n, serve.picker(0)), plain(p, n, serve.picker(0)))
        self.assertLessEqual(len(self.run_(s, list(range(390)), 100, serve.picker(0))), 11)

    def test_error_clears_the_cache(self):
        e = Engine(); s = serve.Session(e, None, Cost(), [END]); self.run_(s, [1, 2, 3], 5, serve.picker(0)); e.fail = True
        with self.assertRaises(RuntimeError): self.run_(s, [1, 2, 3, 9], 5, serve.picker(0))
        self.assertEqual(self.run_(s, [1, 2, 3, 9], 5, serve.picker(0)), plain([1, 2, 3, 9], 5, serve.picker(0)))

    def test_picker_matches_its_distribution(self):
        l = np.log(np.array([.5, .3, .15, .04, .01])).astype(np.float32); pick = serve.picker(1.0, 0, 0.9, 0.0, 1); n = [pick(l) for _ in range(4000)]
        self.assertEqual(set(n), {0, 1, 2}); self.assertAlmostEqual(n.count(0) / 4000, .5 / .95, delta=.03)
        self.assertEqual({serve.picker(5.0, 1)(l), serve.picker(0)(l)}, {0})


class Web(unittest.TestCase):
    def setUp(self):
        chars = serve.Text('gpt2', [], []).byte; back = {b: c for c, b in chars.items()}
        words = [back[b] for b in range(256)] + [back[0xc3] + back[0xa9]] * (V - 256); types = [1] * V; types[END] = 3
        self.engine = Engine(); app = serve.App('m', 400, lambda: serve.Session(self.engine, Draft(), Cost(), [END]), serve.Text('gpt2', words, types), lambda ms: list(ms[-1]['content'].encode()))
        self.app, self.web = app, serve.listen(app, 0); threading.Thread(target=self.web.serve_forever, args=(.01,), daemon=True).start()
    def tearDown(self): self.web.shutdown(); self.web.server_close(); self.app.worker.shutdown()

    def ask(self, host=None, **b):
        r = urllib.request.Request(f'http://127.0.0.1:{self.web.server_address[1]}/v1/chat/completions', json.dumps(dict(dict(messages=[dict(role='user', content='hi there')], temperature=0, max_tokens=30), **b)).encode(), {'Host': host} if host else {})
        with urllib.request.urlopen(r, timeout=10) as f: return json.loads(f.read())

    def test_stream_equals_whole(self):
        whole = self.ask(); got = compare.ask(self.web.server_address[1], 'hi there', 30)
        want = b''.join(map(self.app.text.bytes, plain(b'hi there', 30, serve.picker(0)))).decode('utf8', 'replace')
        self.assertEqual((whole['choices'][0]['message']['content'], got['text']), (want, want)); self.assertEqual(whole['usage']['completion_tokens'], got['tokens'])

    def test_refusals(self):
        for host, code, b in ((None, 400, dict(tools=[{'x': 1}])), (None, 400, dict(stop=['a'])), (None, 400, dict(messages=[dict(role='user', content='x' * 500)])), ('evil.example', 403, {})):
            with self.assertRaises(urllib.error.HTTPError) as e: self.ask(host, **b)
            self.assertEqual(e.exception.code, code); e.exception.close()

    def test_failure_is_reported(self):
        self.engine.fail = True
        with contextlib.redirect_stderr(None), self.assertRaises(urllib.error.HTTPError) as e: self.ask()
        self.assertEqual(e.exception.code, 500); e.exception.close(); self.assertTrue(self.ask()['choices'])


if __name__ == '__main__': unittest.main()
