"""The exact engine behind an OpenAI-compatible chat endpoint, on this PC only.

    python serve.py TARGET.gguf --server llama-server.exe [--draft DRAFT.gguf] [--port 8080] [--share 0.34] [--ctx 2048]

A small llama-server on the CPU turns messages into tokens with the target's own chat template; it runs the draft file when there
is one, whose tokenizer is identical. Text is decoded here. Every token is chosen from logits that equal a one-token decode, so
drafting and cache reuse never change an answer at temperature 0, and never change the distribution above it.
"""
import argparse, codecs, json, os, sys, tempfile, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
HERE = Path(__file__).resolve().parent
KNOWN = {'messages', 'model', 'stream', 'stream_options', 'max_tokens', 'max_completion_tokens', 'temperature', 'top_k', 'top_p', 'min_p', 'seed', 'user'}


class Text:
    """Tokens to text for byte-level BPE vocabularies (Llama 3, Qwen)."""
    def __init__(self, kind, tokens, types):
        if kind != 'gpt2': raise ValueError(f'tokenizer {kind} is not supported')
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]; rest = [b for b in range(256) if b not in keep]
        self.byte = {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}
        self.tokens, self.types = tokens, types

    def bytes(self, t):
        if self.types[t] == 3: return b''                                   # control token: llama-server does not show it either
        s = self.tokens[t]; s = s if isinstance(s, str) else s.decode('utf8', 'replace')
        return s.encode() if self.types[t] == 4 else bytes(self.byte[c] for c in s)      # 4: added token, stored as plain text


def picker(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=None):
    """Token choice from one row of logits, with llama-server's defaults and order: top-k, top-p, min-p, temperature."""
    if temperature <= 0: return lambda l: int(l.argmax())
    rng = np.random.default_rng(seed)
    def pick(l):
        k = min(top_k, l.size) if top_k > 0 else l.size
        ids = np.argpartition(-l, k - 1)[:k]; ids = ids[np.argsort(-l[ids], kind='stable')]; x = l[ids].astype(np.float64); p = np.exp(x - x[0]); p /= p.sum()
        n = int(np.searchsorted(np.cumsum(p), top_p)) + 1 if top_p < 1 else k
        n = max(1, min(n, int((p >= min_p * p[0]).sum()))); q = np.exp((x[:n] - x[0]) / temperature)
        return int(ids[rng.choice(n, p=q / q.sum())])
    return pick


class Session:
    """One conversation cache over the engine. Tokens already in the cache are not computed again."""
    def __init__(self, engine, draft, cost, ends, max_nodes=15, chunk=16):
        self.e, self.draft, self.cost, self.ends, self.max_nodes, self.chunk = engine, draft, cost, set(ends), max_nodes, chunk
        self.held, self.rate, self.passes = [], 0.06, 0

    def read(self, prompt):
        n = next((i for i, (a, b) in enumerate(zip(self.held, prompt)) if a != b), min(len(self.held), len(prompt)))
        n = min(n, len(prompt) - 1); self.held = self.held[:n]; self.e.rewind(n)
        for i in range(n, len(prompt), self.chunk):
            c = prompt[i:i + self.chunk]; l = self.e.forward(c); self.e.commit(list(range(len(c)))); self.held += c
        return l[-1]

    def generate(self, prompt, limit, pick):
        """Yields lists of new tokens; the last one ends with an end token, or the limit or the context is reached."""
        try:
            nxt = pick(self.read(prompt)); seq, done = list(prompt) + [nxt], 1; yield [nxt]
            while nxt not in self.ends and done < limit and len(seq) < self.e.ctx:
                t0 = time.perf_counter(); room = min(self.max_nodes, limit - done - 1, self.e.ctx - len(seq))
                extra, parents = self.draft.tree_value(seq, room, self.rate, lambda n: self.cost.step(n) + self.draft.step_s) if self.draft and room > 0 else ([], [])
                tk, par = [nxt] + extra, [-1] + parents; t1 = time.perf_counter()
                l = self.e.forward(tk, par); self.cost.add(len(tk), time.perf_counter() - t1); path, new = [0], []
                while True:
                    nxt = pick(l[path[-1]]); new.append(nxt)
                    kid = next((i for i, p in enumerate(par) if p == path[-1] and tk[i] == nxt), None)
                    if kid is None or nxt in self.ends: break
                    path.append(kid)
                self.e.commit(path); self.held += [tk[i] for i in path]; seq += new; done += len(new); self.passes += 1
                self.rate = 0.8 * self.rate + 0.2 * (time.perf_counter() - t0) / len(new)
                yield new
        except GeneratorExit: raise
        except BaseException: self.held = []; raise                         # the cache may be half written: start over next time


class Handler(BaseHTTPRequestHandler):
    protocol_version, disable_nagle_algorithm, app = 'HTTP/1.1', True, None
    def log_message(self, *a): pass

    def reply(self, code, d):
        d = json.dumps(d).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(d)))
        self.end_headers(); self.wfile.write(d)

    def local(self):
        ok = urlsplit('//' + self.headers.get('Host', '')).hostname in ('127.0.0.1', 'localhost')
        if not ok: self.reply(403, {'error': {'message': 'local use only'}})
        return ok

    def do_GET(self):
        if not self.local(): return
        if self.path == '/health': return self.reply(200, {'status': 'ok'})
        if self.path == '/v1/models': return self.reply(200, {'object': 'list', 'data': [{'id': self.app.name, 'object': 'model'}]})
        self.reply(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if not self.local(): return
        if self.path != '/v1/chat/completions': return self.reply(404, {'error': {'message': 'only /v1/chat/completions is supported'}})
        try:
            b = json.loads(raw); unknown = {k for k, v in b.items() if v not in (None, 0, 0.0, [], {})} - KNOWN - ({'n'} if b.get('n') == 1 else set())
            if unknown: raise ValueError(f'not supported by the exact engine: {", ".join(sorted(unknown))}')      # never ignore a request silently
            if not all(isinstance(m.get('content'), str) for m in b['messages']): raise ValueError('only text messages are supported')
            ids = self.app.tokens(b['messages']); limit = b.get('max_completion_tokens') or b.get('max_tokens') or 1 << 30
            if len(ids) >= self.app.ctx: raise ValueError(f'the conversation has {len(ids)} tokens and the context holds {self.app.ctx}')
            pick = picker(**{k: b[k] for k in ('temperature', 'top_k', 'top_p', 'min_p', 'seed') if b.get(k) is not None})
        except (ValueError, KeyError, TypeError, AttributeError) as e: return self.reply(400, {'error': {'message': str(e)}})
        head = dict(id='chatcmpl-' + uuid.uuid4().hex, created=int(time.time()), model=self.app.name); live, text, n, end = bool(b.get('stream')), [], 0, 'length'
        started = False
        def event(choices, **more):
            nonlocal started
            if not started:
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Connection', 'close'); self.end_headers(); started = True
            self.wfile.write(b'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=choices, **more)).encode() + b'\n\n'); self.wfile.flush()
        delta = lambda d, f=None: [dict(index=0, delta=d, finish_reason=f)]
        try:
            for piece, count, stop in self.app.answer(ids, limit, pick):
                n += count; end = 'stop' if stop else 'length'
                if not live: text.append(piece)
                elif piece: event(delta(dict(content=piece)))
            usage = dict(prompt_tokens=len(ids), completion_tokens=n, total_tokens=len(ids) + n)
            if not live: return self.reply(200, dict(head, object='chat.completion', usage=usage, choices=[dict(index=0, finish_reason=end, message=dict(role='assistant', content=''.join(text)))]))
            event(delta({}, end))
            if (b.get('stream_options') or {}).get('include_usage'): event([], usage=usage)
            self.wfile.write(b'data: [DONE]\n\n'); self.close_connection = True
        except ConnectionError: self.close_connection = True                # the client left; the generator stops after its current pass
        except Exception as e:
            print(f'serve.py: {type(e).__name__}: {e}', file=sys.stderr); self.close_connection = True
            if not started: self.reply(500, {'error': {'message': str(e)}})


class App:
    """All engine calls run on one thread: CUDA's current context belongs to a thread."""
    def __init__(self, name, ctx, load, text, tokens):
        self.name, self.ctx, self.text, self.tokens = name, ctx, text, tokens
        self.lock, self.worker = threading.Lock(), ThreadPoolExecutor(1); self.session = self.worker.submit(load).result()

    def answer(self, ids, limit, pick):
        """(text, tokens, ended) per pass. Bytes of an unfinished character wait for the next pass."""
        dec, stop = codecs.getincrementaldecoder('utf8')('replace'), False
        with self.lock:
            g = self.session.generate(ids, limit, pick)
            try:
                while (new := self.worker.submit(next, g, None).result()) is not None:
                    stop = new[-1] in self.session.ends
                    yield dec.decode(b''.join(map(self.text.bytes, new))), len(new), stop
            finally: self.worker.submit(g.close).result()
            yield dec.decode(b'', True), 0, stop


def listen(app, port): return ThreadingHTTPServer(('127.0.0.1', port), type('Bound', (Handler,), {'app': app}))


def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('--server', required=True); a.add_argument('--draft'); a.add_argument('--port', type=int, default=8080)
    a.add_argument('--share', type=float, default=0.34); a.add_argument('--ctx', type=int, default=2048); a.add_argument('--ref', default='new'); o = a.parse_args()
    sys.path.append(str(HERE.parent / 'tool'))
    import plan, tune
    from engine import Engine
    from generate import PassCost
    from model import Model
    m = Model(o.model); f = m._vocab.fields; toks = f['tokenizer.ggml.tokens']
    text = Text(f['tokenizer.ggml.model'].contents(), [bytes(toks.parts[d]) for d in toks.data], f['tokenizer.ggml.token_type'].contents())
    with tempfile.TemporaryDirectory() as tmp:
        jinja = Path(tmp) / 'chat.jinja'; jinja.write_text(f['tokenizer.chat_template'].contents(), 'utf8')
        helper = tune.Server(o.server, o.draft or o.model, plan.Config('tokenizer', ['-c', '256', '-np', '1', '-ngl', '0', '-dev', 'none', '--no-warmup', '--jinja', '--chat-template-file', str(jinja)]),
                             Path(tmp) / 'tokenizer.log', ('--no-ui',))
        ask = threading.Lock()                                              # tune.Server.post is for one caller at a time
        def tokens(messages):
            with ask: return helper.tokenize(helper.template(dict(messages=messages)))
        def load():
            e = Engine(o.model, ref=o.ref, ctx=o.ctx); draft = None
            if o.draft:
                from gpu import Kernels
                from qdraft import QDraft
                draft = QDraft(o.draft, Kernels(e.fma), ctx=o.ctx)
            g = e.enable_gpu(share=o.share, share_out=o.share); print(g.stats, flush=True); s = Session(e, draft, PassCost(), m.eog())
            for _ in s.generate(list(range(1000, 1024)), 24, picker(0)): pass       # kernels compiled, pass costs measured
            return s
        try:
            web = listen(App(Path(o.model).stem, o.ctx, load, text, tokens), o.port)
            print(f'ready: http://127.0.0.1:{web.server_address[1]}/v1', flush=True); web.serve_forever()
        except KeyboardInterrupt: pass
        finally: helper.stop()


if __name__ == '__main__': main()
