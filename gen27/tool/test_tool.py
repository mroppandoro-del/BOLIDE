"""Tests without any model: synthetic GGUF headers, a simulated machine for the tuner and a fake llama-server. Apache 2.0."""
import contextlib, io, json, math, random, struct, tempfile, threading, time, unittest, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import bolide, compare, control, gguf, plan, proxy, tune


def write_gguf(path, tokens, arch='llama', layers=2, ffn=4096, pad=0, first=0, **meta):
    s = lambda t: struct.pack('<Q', len(t.encode())) + t.encode()
    kv = {'general.architecture': arch, f'{arch}.block_count': layers, f'{arch}.embedding_length': 64, f'{arch}.attention.head_count': 4,
          f'{arch}.attention.head_count_kv': 2, 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.tokens': tokens, **meta}
    b = io.BytesIO(); tensors = [(f'blk.{i}.{n}.weight', size) for i in range(first, layers) for n, size in (('attn_q', 1024), ('ffn_up', ffn))]
    b.write(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv)))
    for k, v in kv.items():
        b.write(s(k))
        if isinstance(v, str): b.write(struct.pack('<I', 8) + s(v))
        elif isinstance(v, bool): b.write(struct.pack('<I?', 7, v))
        elif isinstance(v, int): b.write(struct.pack('<II', 4, v))
        else: b.write(struct.pack('<IIQ', 9, 8, len(v)) + b''.join(map(s, v)))
    at = 0
    for n, size in tensors: b.write(s(n) + struct.pack('<IQIQ', 1, size, 24, at)); at += size
    b.write(bytes(-b.tell() % 32 + at + pad)); Path(path).write_bytes(b.getvalue())
    return path


class Gguf(unittest.TestCase):
    def setUp(self): self.tmp = tempfile.TemporaryDirectory(); self.d = Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def test_header(self):
        m = gguf.Model(write_gguf(self.d / 'a.gguf', ['a', 'é', 'c']))
        self.assertEqual((m.arch, m.layers, m.bytes, m.layer_bytes[0], m.tokens[1]), ('llama', 2, 10240, (5120, 4096), 'é'.encode()))
        self.assertEqual(m.kv_bytes(100), 2 * 2 * 16 * 4 * 100); self.assertTrue(m.plain_memory)

    def test_damaged(self):
        p = write_gguf(self.d / 'a.gguf', ['a'] * 50); data = p.read_bytes()
        for bad in (b'nope' + data[4:], data[:200], data[:24] + b'\xff' * 8 + data[32:]):
            p.write_bytes(bad)
            with self.assertRaises(ValueError): gguf.Model(p)

    def test_split(self):
        write_gguf(self.d / 'm-00001-of-00002.gguf', ['a']); write_gguf(self.d / 'm-00002-of-00002.gguf', ['a'], layers=3)
        self.assertEqual(gguf.Model(self.d / 'm-00001-of-00002.gguf').bytes, 15360)
        self.assertEqual(len(plan.find_ggufs([self.d])), 0)            # below 1 MiB: not a model
        (self.d / 'm-00002-of-00002.gguf').unlink()
        with self.assertRaises(ValueError): gguf.Model(self.d / 'm-00001-of-00002.gguf')

    def test_draft_match(self):
        words = [f't{i}' for i in range(400)]; mk = lambda n, t, **k: gguf.Model(write_gguf(self.d / n, t, **k))
        target = mk('t', words, ffn=1 << 20)
        self.assertTrue(gguf.can_draft(target, mk('a', words[:300], arch='qwen2')))        # other architecture, shorter padding
        self.assertFalse(gguf.can_draft(target, mk('b', words[:200])))                     # more than 128 tokens apart
        self.assertFalse(gguf.can_draft(target, mk('c', words[:350] + ['x'] + words[351:])))
        self.assertTrue(gguf.can_draft(target, mk('d', ['q'] * 5 + words[5:])))            # llama.cpp ignores the first five
        self.assertFalse(gguf.can_draft(target, mk('e', words, **{'tokenizer.ggml.model': 'llama'})))
        files = [write_gguf(self.d / n, words, ffn=f, layers=l) for n, f, l in (('small', 200_000, 2), ('big', 300_000, 2), ('three', 200_000, 3), ('tiny', 4096, 1))]
        self.assertEqual([d.path.name for d in plan.find_drafts(target, files)], ['small', 'three'])   # same shape: the smaller file

    def test_draft_heads(self):
        words = [f't{i}' for i in range(300)]; mk = lambda n, **k: gguf.Model(write_gguf(self.d / n, words, **k))
        target = mk('t.gguf', arch='gemma4', ffn=1 << 20); dense = mk('q.gguf', arch='qwen35', layers=3)
        gemma = {'gemma4-assistant.nextn_predict_layers': 4, 'gemma4-assistant.embedding_length_out': 64}
        head = mk('h.gguf', arch='gemma4-assistant', ffn=100_000, **gemma); small = mk('s.gguf', arch='gemma4', ffn=60_000)
        mtp = mk('m.gguf', arch='qwen35', layers=4, first=3, **{'qwen35.nextn_predict_layers': 1})
        eagle = mk('e.gguf', arch='eagle3', layers=1, **{'eagle3.target_hidden_size': 64})
        self.assertEqual((head.head, mtp.head, eagle.head, target.head, small.head), (('draft-mtp', 64), ('draft-mtp', 64), ('draft-eagle3', 64), None, None))
        self.assertTrue(gguf.can_draft(target, head) and gguf.can_draft(dense, mtp) and gguf.can_draft(target, eagle))
        self.assertFalse(gguf.can_draft(dense, head) or gguf.can_draft(target, mtp) or gguf.can_draft(small, mk('w.gguf', arch='gemma4-assistant', **{**gemma, 'gemma4-assistant.embedding_length_out': 65})))
        self.assertEqual(head.kv_bytes(100), 0)
        found = plan.find_drafts(target, [small.path, head.path]); self.assertEqual([d.path.name for d in found], ['h.gguf', 's.gguf'])
        cfgs = plan.with_drafts(target, plan.stock(4096), found, 4096, False)
        for c in cfgs: self.assertEqual(c.draft.endswith('h.gguf'), 'draft-mtp' in c.args)
        self.assertIn(['--no-host', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3'], [c.args[4:9] for c in cfgs])


class Machine:
    """Simulated PC: ms per token by setting, noise on every run, slow drift of the whole machine."""
    def __init__(self, truth, noise, seed, load=8): self.truth, self.noise, self.r, self.t, self.load = truth, noise, random.Random(seed), 0.0, load
    def clock(self): return self.t

    @contextlib.contextmanager
    def launch(self, cfg):
        self.t += self.load; ms = next((v for k, v in self.truth.items() if cfg.name.startswith(k)), None)
        if ms is None: raise RuntimeError('out of memory')
        m = self
        class S:
            free_before, free_after, gpu_layers = 3900, 700, 16
            def run(self, prompt, n, timeout=0):
                v = ms * math.exp(m.r.gauss(0, m.noise)) * (1 + .1 * math.sin(m.t / 200)); m.t += (n * v + 900) / 1e3
                draft = {'draft_n': n, 'draft_n_accepted': n // 2} if cfg.draft else {}
                return dict(predicted_n=n, predicted_ms=v * (n - 1), prompt_ms=900, ids=[1] * n, **draft)
            def pieces_ms(self, prompt, n): return ms * 1.1
        yield S()


class Tuning(unittest.TestCase):
    def pick(self, truth, noise, seed, budget=300):
        with tempfile.TemporaryDirectory() as d:
            model = gguf.Model(write_gguf(Path(d) / 'm.gguf', ['a'] * 9)); draft = gguf.Model(write_gguf(Path(d) / 'd.gguf', ['a'] * 9))
        model.layer_bytes = [(142 << 20, 125 << 20)] * 28; model.layers = 28; model.bytes = 4460 << 20
        hw = dict(cores=8, gpu=dict(free=3900)); m = Machine(truth, noise, seed)
        return tune.tune(tune.Tuner(m.launch, budget, m.clock, lambda *_: None), model, hw, 4096, [draft]), m

    def test_finds_winner_in_time(self):
        truth = {'stock': 160, 'fill+ub128': 88, 'fill': 90, 'ffn': 120, 'ngl18+d': 60, 'ngl17+d': 60, 'ngl': 75}
        for seed in range(6):
            p, m = self.pick(truth, .04, seed)
            self.assertIn('+d', p['config']['name']); self.assertGreater(p['speedup'], 1.8); self.assertLess(m.t, 420)
            self.assertTrue(p['cost'] and p['off_ms']); self.assertNotIn('+d', p['plain']['name']); json.dumps(p)

    def test_never_slower_than_stock(self):
        wrong = 0
        for seed in range(40):                                  # everything is 1% to 6% slower than stock, on a noisy PC
            r = random.Random(seed); truth = {'stock': 100, **{k: 100 * r.uniform(1.01, 1.06) for k in ('fill+ub128', 'fill', 'ffn', 'ngl')}}
            wrong += self.pick(truth, .05, seed)[0]['config']['name'] != 'stock'
        self.assertLessEqual(wrong, 1)

    def test_settings_that_fail(self):
        p, _ = self.pick({'stock': 100}, .02, 1); self.assertEqual(p['config']['name'], 'stock'); self.assertIn('fill', p['failed'])
        with self.assertRaises(RuntimeError): self.pick({'fill': 50}, .02, 1)


class Control(unittest.TestCase):
    # Gen 27, 7B with a 0.5B draft of 4 tokens (results/q7_d4.log): decode steps, tokens, drafted, ms; and tokens/s of results/q7_fit128.json
    RUNS = dict(story=(64, 127, 250, 14459.4), explain=(50, 127, 197, 11224.4), code=(30, 127, 116, 7271.2), advice=(43, 127, 172, 9938.2),
                edit_code=(32, 127, 125, 7922.3), summary=(44, 127, 174, 10770.8), rewrite=(46, 127, 179, 10669.3), extract=(41, 127, 155, 9758.2))

    def test_cost_model_on_measured_runs(self):
        cost = control.fit_cost([(s, d, ms) for s, _, d, ms in self.RUNS.values()])
        for s, _, d, ms in self.RUNS.values(): self.assertLess(abs((s * cost[0] + d * cost[1]) / ms - 1), .08)
        policy = control.Policy(cost, 100, 90)                  # 100 ms per token in two-token pieces is an assumption
        self.assertEqual([k for k, (s, n, d, _) in self.RUNS.items() if policy.losing(s, n, d)], ['story'])
        self.assertIsNone(control.fit_cost([])); self.assertEqual(control.fit_cost([(10, 0, 500)]), (50, 0))

    def test_drop_draft(self):
        p = control.Policy((226, 0), 100, 90); story = dict(predicted_n=128, draft_n=250, draft_n_accepted=63)
        p.observe(story); self.assertFalse(p.should_drop_draft())
        for _ in range(6): p.observe(story)
        self.assertTrue(p.should_drop_draft())


TEXT = 'héllo wörld 🙂 ' * 15                                   # one token per byte, so many characters are split


class Fake(BaseHTTPRequestHandler):
    """llama-server in miniature. Continues TEXT from the prompt's length; accepts `rate` of its drafts."""
    disable_nagle_algorithm = True
    protocol_version, rate, template, seen = 'HTTP/1.1', .1, 'chatml', []
    def log_message(self, *a): pass
    def send(self, d, kind='application/json'):
        d = d if isinstance(d, bytes) else json.dumps(d).encode()
        self.send_response(200); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self.send({'status': 'ok', 'chat_template': self.template})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length']))); Fake.seen.append((self.path, b)); show = lambda t: bytes(t).decode('utf8', 'replace')
        if self.path == '/apply-template': return self.send({'prompt': 'P' * 10})
        if self.path == '/tokenize': return self.send({'tokens': [0] * len(b['content'])})
        if self.path == '/detokenize': return self.send({'content': show(b['tokens'])})
        if self.path == '/v1/chat/completions': return self.send({'through': True, 'timings': {'predicted_n': 128, 'draft_n': 250, 'draft_n_accepted': 63}})
        data = TEXT.encode(); at = len(b['prompt']) - 10; n = b['n_predict'] if b['n_predict'] >= 0 else 1 << 30
        got = list(data[at:at + n]); eos = len(got) < n; ids = got + [999] * eos
        steps = max(len(ids) - 1, 1) if n == 2 else math.ceil((len(ids) - 1) / (1 + 4 * self.rate)) or 1
        end = dict(content='' if b['stream'] else show(got), tokens=[] if b['stream'] else ids, stop=True, stop_type='eos' if eos else 'limit', truncated=False,
                   timings=dict(predicted_n=len(ids), draft_n=0 if n == 2 else 4 * steps, draft_n_accepted=len(ids) - 1 - steps))
        if not b['stream']: return self.send(end)
        self.send(b''.join(b'data: ' + json.dumps(e).encode() + b'\n\n' for e in (dict(content=show(got), stop=False), end)), 'text/event-stream')


class Proxy(unittest.TestCase):
    def setUp(self):
        self.up = ThreadingHTTPServer(('127.0.0.1', 0), Fake); Fake.rate, Fake.template, Fake.seen = .1, 'chatml', []
        threading.Thread(target=self.up.serve_forever, args=(.01,), daemon=True).start(); self.started = []

    def serve(self):
        server = tune.Server.__new__(tune.Server); server.port = self.up.server_address[1]; server.stop = lambda: None
        self.engine = proxy.Engine(lambda c: self.started.append(c) or server, 'draft', control.Policy((226, 0), 100, 90), 'plain', lambda *_: None)
        self.web = proxy.listen(self.engine, 0); threading.Thread(target=self.web.serve_forever, args=(.01,), daemon=True).start()

    def tearDown(self):
        for s in (self.up, getattr(self, 'web', None)):
            if s: s.shutdown(); s.server_close()

    def ask(self, host=None, **body):
        body = {'messages': [{'role': 'user', 'content': 'hi'}], **body}
        r = urllib.request.Request(f'http://127.0.0.1:{self.web.server_address[1]}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json', **({'Host': host} if host else {})})
        with urllib.request.urlopen(r, timeout=5) as f: raw = f.read()
        if not body.get('stream'): return json.loads(raw)
        ev = [json.loads(x[6:]) for x in raw.split(b'\n\n') if x.startswith(b'data: {')]
        return ''.join(c['delta'].get('content', '') for e in ev for c in e['choices']), ev[-1]

    def sizes(self): return [b['n_predict'] for p, b in Fake.seen if p == '/completion']

    def test_bad_drafts_are_switched_off(self):
        self.serve(); r = self.ask(); self.assertEqual(r['choices'][0]['message']['content'], TEXT); self.assertEqual(r['choices'][0]['finish_reason'], 'stop')
        n = self.sizes(); self.assertEqual(n[:3], [16, 2, 2]); self.assertGreater(n.count(2), 8 * n.count(16))
        self.assertEqual(r['usage']['completion_tokens'], len(TEXT.encode()) + 1)

    def test_good_drafts_run_free(self):
        self.serve(); Fake.rate = .9; text, last = self.ask(stream=True); self.assertEqual(text, TEXT); self.assertEqual(last['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(self.sizes()[-1], -1); self.assertLessEqual(len(self.sizes()), 5)

    def test_limit(self):
        self.serve()
        for limit in (1, 5, 40):
            r = self.ask(max_tokens=limit); self.assertEqual((r['usage']['completion_tokens'], r['choices'][0]['finish_reason']), (limit, 'length'))

    def test_untouched_requests(self):
        self.serve()
        for extra in (dict(tools=[]), dict(seed=1), dict(stop=['x']), dict(messages=[{'role': 'user', 'content': [{'type': 'text'}]}]), dict(n=2)):
            self.assertTrue(self.ask(**extra).get('through'), extra)
        self.assertEqual(self.sizes(), [])

    def test_thinking_models_and_fallback(self):
        Fake.template = '<think>'; self.serve()
        for _ in range(8): self.assertTrue(self.ask()['through'])
        self.assertEqual(self.started, ['draft', 'plain'])        # drafting kept losing and could not be steered

    def test_compare_through_bolide(self):
        self.serve(); Fake.rate = .9; r = compare.ask(self.web.server_address[1], 'hi', 1000)
        self.assertEqual((r['text'], r['tokens']), (TEXT, len(TEXT.encode()) + 1)); self.assertLessEqual(r['first'], r['total'])

    def test_foreign_host(self):
        self.serve()
        with self.assertRaises(urllib.error.HTTPError) as e: self.ask(host='evil.example')
        self.assertEqual(e.exception.code, 403); e.exception.close()


class Compare(unittest.TestCase):
    def race(self, stock, ours, rounds=3, drift=0.0):
        """Two sides with fixed seconds per token on a PC that gets slower with every server start."""
        starts = []
        def side(name):
            @contextlib.contextmanager
            def start(): starts.append(name); yield name
            return start
        pace = lambda port: (stock if port == 'stock' else ours) * (1 + drift * len(starts))
        fake = lambda port, prompt, n: dict(text='x' if port == 'stock' or prompt == 'a' else 'y', tokens=n, first=.1, total=n * pace(port))
        runs = compare.race(dict(stock=side('stock'), bolide=side('bolide')), dict(p='a', q='b'), rounds, 50, lambda *_: None, fake)
        return compare.summary(runs), starts

    def test_verdicts(self):
        s, order = self.race(.2, .1)
        self.assertEqual((s['speedup'], s['verdict'], order), (2.0, 'faster', ['stock', 'bolide', 'bolide', 'stock', 'stock', 'bolide']))
        self.assertEqual([v['same_text'] for v in s['prompts'].values()], [True, False])
        self.assertEqual(self.race(.1, .2)[0]['verdict'], 'slower'); self.assertEqual(self.race(.2, .1, rounds=1)[0]['verdict'], 'no clear difference')
        self.assertEqual(self.race(.1, .1, drift=.05)[0]['verdict'], 'no clear difference')     # a warming PC alone must not pick a winner

    def test_report_has_no_paths(self):
        model = type('M', (), dict(path=Path('C:/Users/someone/m.gguf'), arch='llama', bytes=5))
        r = compare.report(self.race(.2, .1)[0], model, dict(cpu='c', cores=4, ram=1, gpu=None), plan.Config('d', ['-x'], draft='C:\\Users\\someone\\d.gguf'), 'b1', 50, False)
        self.assertNotIn('someone', json.dumps(r)); self.assertEqual(r['draft'], 'd.gguf')


class Profile(unittest.TestCase):
    def test_fallbacks(self):
        c = lambda n, **k: vars(plan.Config(n, ['-c', '4096', '-np', '1', '-x'], **k))
        p = dict(config=c('a', draft='missing.gguf'), plain=c('b', needs=10 ** 9), fallback=c('f'))
        self.assertEqual([x.name for x in bolide.usable(p)], ['f', 'stock'])


if __name__ == '__main__': unittest.main()
