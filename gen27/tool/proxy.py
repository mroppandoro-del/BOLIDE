"""OpenAI-compatible endpoint in front of llama-server that switches drafting off for answers it slows down. Apache 2.0."""
import json, re, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import urlsplit
from control import generate

GENERATES = ('/completion', '/completions', '/infill', '/responses', '/messages', '/chat/completions')
# Request fields that mean the same thing when an answer is produced in pieces. Anything else goes through untouched.
SAMPLING = {'temperature', 'top_p', 'top_k', 'min_p', 'typical_p', 'repeat_penalty', 'repeat_last_n', 'presence_penalty', 'frequency_penalty'}
KNOWN = SAMPLING | {'messages', 'model', 'stream', 'stream_options', 'max_tokens', 'max_completion_tokens', 'user'}


def steerable(path, body):
    """True if the answer may be produced in pieces without changing what the client sees."""
    given = {k for k, v in body.items() if v is not None}
    if path != '/v1/chat/completions' or given - KNOWN - {'seed', 'n'} or body.get('n') not in (None, 1): return False
    if 'seed' in given and body.get('temperature') != 0: return False           # a seed fixes one random stream; pieces would restart it
    return all(isinstance(m.get('content'), str) and set(m) <= {'role', 'content', 'name'} for m in body.get('messages') or [{}])


class Gone(Exception):
    """The client closed the connection."""


class Engine:
    """The running server, its policy, and the one lock that keeps requests from evicting each other's cache."""
    def __init__(self, start, config, policy=None, plain=None, say=print, can_continue=True):
        self.start, self.config, self.policy, self.plain, self.say, self.can_continue = start, config, policy, plain, say, can_continue
        self.lock, self.server = threading.Lock(), start(config)
        self.prepare()

    def prepare(self):
        """Pieces bypass llama-server's answer parser, so models that think or whose template cannot be read are left alone.
        So are sliding-window and recurrent models, whose cache may have to be rebuilt for every piece."""
        self.pieces = False
        if self.policy and self.can_continue:
            try: template = self.server.post('/props').get('chat_template') or ''
            except (OSError, ValueError): return
            self.pieces = bool(template) and not re.search(r'think|reasoning|channel', template)

    def after(self, timings):
        """Learn from an answer that could not be steered; if drafting keeps losing, load the setting without a draft."""
        if not self.policy or not timings: return
        self.policy.observe(timings)
        if self.plain and self.policy.should_drop_draft():
            self.say('Drafting is slowing these requests down; switching to the setting without it.')
            self.server.stop(); self.config, self.policy, self.pieces = self.plain, None, False
            self.server = self.start(self.config)

    def stop(self): self.server.stop()


class Handler(BaseHTTPRequestHandler):
    protocol_version, disable_nagle_algorithm = 'HTTP/1.1', True
    engine = None

    def log_message(self, *a): pass

    def do_GET(self): self.handle_any(None)

    def do_POST(self): self.handle_any(self.rfile.read(int(self.headers.get('Content-Length') or 0)))

    def handle_any(self, raw):
        e, path, self.streaming = self.engine, urlsplit(self.path).path, False
        # only this PC: a web page that points its own name at 127.0.0.1 must not reach the model
        if urlsplit('//' + self.headers.get('Host', '')).hostname not in ('127.0.0.1', 'localhost'): return self.reply(403, {'error': {'message': 'local use only'}})
        try:
            if raw is None or not path.endswith(GENERATES): return self.forward(raw)
            try: body = json.loads(raw)
            except ValueError: body = {}
            with e.lock:
                if e.pieces and isinstance(body, dict) and steerable(path, body): self.steer(body)
                else: e.after(self.forward(raw))
        except Gone: self.close_connection = True
        except (OSError, ValueError, KeyError) as err:
            if self.streaming: self.close_connection = True; return     # too late for a status; the missing last chunk tells the client
            if isinstance(err, HTTPError): self.reply(err.code, err.read())
            else: self.reply(502, {'error': {'message': f'llama-server is not answering: {err}'}})

    def reply(self, code, data, kind='application/json'):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(data)))
        self.end_headers(); self.write(data)

    def write(self, data):
        try: self.wfile.write(data); self.wfile.flush()
        except ConnectionError: raise Gone from None

    def chunk(self, data): self.write(b'%x\r\n%s\r\n' % (len(data), data))

    def start_stream(self, kind):
        self.send_response(200); self.send_header('Content-Type', kind); self.send_header('Transfer-Encoding', 'chunked')
        self.send_header('Cache-Control', 'no-cache'); self.end_headers(); self.streaming = True

    def forward(self, raw):
        """Pass a request through unchanged. Returns the timings llama-server puts in its last event, if any."""
        r = urllib.request.Request(f'http://127.0.0.1:{self.engine.server.port}{self.path}', raw, method=self.command)
        for k in ('Content-Type', 'Accept', 'Authorization'):
            if self.headers.get(k): r.add_header(k, self.headers[k])
        with urllib.request.urlopen(r, timeout=3600) as f:
            kind = f.headers.get('Content-Type', 'application/json')
            if 'event-stream' not in kind: data = f.read(); self.reply(f.status, data, kind); tail = data[-4000:]
            else:
                self.start_stream(kind); tail = b''
                while data := f.read1(65536): self.chunk(data); tail = (tail + data)[-4000:]
                self.chunk(b'')
        found = {k: float(v) for k, v in re.findall(rb'"(predicted_n|draft_n|draft_n_accepted)"\s*:\s*(\d+)', tail)}
        found = {k.decode(): v for k, v in found.items()}
        return found if 'predicted_n' in found and 'draft_n' in found else None

    def steer(self, body):
        """Answer a chat request in pieces chosen by the controller."""
        e, s = self.engine, self.engine.server
        extra = {k: v for k, v in body.items() if k in SAMPLING and v is not None}
        limit = body.get('max_completion_tokens') or body.get('max_tokens')
        prompt = s.tokenize(s.template(dict(messages=body['messages'])))
        stream, head = bool(body.get('stream')), dict(id='chatcmpl-' + uuid.uuid4().hex, created=int(time.time()), model=body.get('model') or 'bolide')
        text, used, last = [], [0], None

        def complete(tokens, n, live):
            ask = dict(extra, prompt=tokens, n_predict=n, stream=live, return_tokens=True, cache_prompt=True)
            if not live: r = s.post('/completion', ask); used[0] += r['timings']['predicted_n']; yield r; return
            with s.open('/completion', ask) as f:
                for line in f:
                    if not line.startswith(b'data: '): continue
                    r = json.loads(line[6:])
                    if 'error' in r: raise OSError(r['error'].get('message', 'error'))
                    if r.get('stop'): used[0] += r['timings']['predicted_n']
                    yield r

        def event(choices, **more):
            self.chunk(b'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=choices, **more)).encode() + b'\n\n')

        delta = lambda d, finish=None: [dict(index=0, delta=d, finish_reason=finish)]
        for piece, _, last in generate(complete, s.detokenize, e.policy, prompt, limit):
            if not stream: text.append(piece); continue
            if not self.streaming: self.start_stream('text/event-stream'); event(delta(dict(role='assistant', content='')))
            if piece: event(delta(dict(content=piece)))
        usage = dict(prompt_tokens=len(prompt), completion_tokens=used[0], total_tokens=len(prompt) + used[0])
        finish = 'length' if last == 'limit' else 'stop'
        if stream:
            event(delta({}, finish))
            if (body.get('stream_options') or {}).get('include_usage'): event([], usage=usage)
            self.chunk(b'data: [DONE]\n\n'); self.chunk(b'')
        else: self.reply(200, dict(head, object='chat.completion', usage=usage, choices=[dict(index=0, finish_reason=finish, message=dict(role='assistant', content=''.join(text)))]))


def listen(engine, port):
    """Bind 127.0.0.1 only. Returns the HTTP server; call serve_forever() on it."""
    return ThreadingHTTPServer(('127.0.0.1', port), type('Bound', (Handler,), {'engine': engine}))
