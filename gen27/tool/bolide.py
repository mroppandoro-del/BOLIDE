"""BOLIDE: put it in front of any GGUF model and it finds the fastest way to run it on this PC.

    python bolide.py MODEL.gguf                 tune once, then serve an OpenAI-compatible API on 127.0.0.1:8080
    python bolide.py run MODEL.gguf "question"  answer once
    python bolide.py chat MODEL.gguf            chat in the terminal
    python bolide.py compare MODEL.gguf         race stock llama.cpp against BOLIDE on this PC
    python bolide.py tune MODEL.gguf            measure again
    python bolide.py info MODEL.gguf            show what would be tried, without loading anything

MODEL may also be part of a file name. Needs llama-server (--server, BOLIDE_SERVER or PATH). Apache 2.0.
"""
import argparse, hashlib, json, os, shutil, sys, threading, urllib.request
from contextlib import contextmanager
from pathlib import Path
import compare, control, exact, hardware, plan, proxy, tune
from gguf import Model

COMMANDS = ('serve', 'run', 'chat', 'compare', 'tune', 'info')
HERE = Path(__file__).resolve().parent


def find_server(given):
    exe = 'llama-server.exe' if os.name == 'nt' else 'llama-server'
    local = sorted(HERE.parents[1].glob(f'.deps/llamacpp-b*/bin/{exe}'), key=lambda p: p.stat().st_mtime)
    for p in (given, os.environ.get('BOLIDE_SERVER'), *map(str, local[-1:]), shutil.which(exe)):
        if p and Path(p).is_file(): return Path(p).resolve()
    raise SystemExit('llama-server not found. Point to it with --server PATH or the BOLIDE_SERVER variable.')


def find_model(text, dirs):
    if Path(text).is_file(): return Model(Path(text).resolve())
    hits = [f for f in plan.find_ggufs(dirs) if text.lower() in f.name.lower()]
    if len(hits) == 1: return Model(hits[0])
    raise SystemExit(f'No single model matches "{text}".' + ''.join(f'\n  {h}' for h in hits[:20]))


def cache_dir():
    base = os.environ.get('BOLIDE_CACHE') or os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/.cache')
    d = Path(base) / 'bolide'; d.mkdir(parents=True, exist_ok=True)
    return d


def profile_path(model, hw, binary, ctx, drafts):
    """One profile per model + hardware + build + context size + set of available drafts."""
    build = [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in sorted(binary.parent.glob('*')) if 'llama-server' in f.name or f.name.startswith(('ggml', 'llama.', 'libllama', 'libggml'))]
    gpu = hw['gpu'] and (hw['gpu']['name'], hw['gpu']['total'])
    key = repr((2, model.digest, hw['cpu'], hw['cores'], hw['ram'], gpu, build, ctx, [d.digest for d in drafts]))
    return cache_dir() / f'{model.path.stem[:40]}-{hashlib.blake2b(key.encode(), digest_size=8).hexdigest()}.json'


def usable(profile):
    """Settings to try, best first. A fixed layer split is only safe while as much VRAM is free as when it was measured."""
    free = (hardware.gpu() or {}).get('free', 0)
    for part in ('config', 'plain', 'fallback'):
        c = plan.Config(**profile[part])
        if c.needs and free < c.needs - 100 or c.draft and not Path(c.draft).exists(): continue
        yield c
    yield plan.Config('stock', profile['fallback']['args'][:4])


def start_engine(o, model, profile):
    def start(cfg): return tune.Server(o.binary, model.path, cfg, cache_dir() / 'server.log', o.extra)
    for cfg in usable(profile):
        policy = None
        if cfg.draft and cfg.name == profile['config']['name'] and profile['cost'] and profile['off_ms']:
            policy = control.Policy(profile['cost'], profile['off_ms'], profile['plain_ms'])
        try: engine = proxy.Engine(start, cfg, policy, plan.Config(**profile['plain']) if policy else None, can_continue=model.plain_memory)
        except RuntimeError as e: print(f'{cfg.name} did not start ({e}); trying the next setting.', file=sys.stderr); continue
        return engine
    raise SystemExit('llama-server could not load this model with any setting.')


def stream_chat(port, messages):
    """Print the answer as it arrives. Returns its text."""
    body = json.dumps(dict(messages=messages, stream=True)).encode()
    text = []
    with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=3600) as f:
        for line in f:
            if not line.startswith(b'data: {'): continue
            for c in json.loads(line[6:]).get('choices') or []:
                piece = c['delta'].get('content') or c['delta'].get('reasoning_content') or ''
                if piece: text.append(piece); print(piece, end='', flush=True)
    print()
    return ''.join(text)


def get_profile(o, model, hw, drafts):
    path = profile_path(model, hw, o.binary, o.ctx, drafts)
    if path.exists() and o.command != 'tune': return json.loads(path.read_text('utf8'))
    base = plan.stock(o.ctx)
    if o.no_tune:
        fill = base if plan.on_gpu(model, hw, o.ctx) else base.plus('fill', '-fitt', '128')
        return dict(config=vars(fill), plain=vars(fill), fallback=vars(fill), cost=None, off_ms=None, plain_ms=None)
    g = hw['gpu']
    if g and (g['busy'] > 30 or g['used'] > g['total'] / 4):
        print(f'Note: other programs are using the GPU ({g["used"]} of {g["total"]} MiB, {g["busy"]}% busy). Settings found now may not be the best later.', file=sys.stderr)
    print(f'Finding the fastest settings for {model.name}. This happens once and takes about {o.budget // 60} minutes.')
    profile = tune.tune(tune.Tuner(tune.launcher(o.binary, model, cache_dir()), o.budget), model, hw, o.ctx, drafts)
    path.write_text(json.dumps(profile, indent=1), 'utf8')
    c = profile['config']
    if c['name'] == 'stock': print('Nothing beat the standard settings beyond measurement noise, so they are kept.')
    else: print(f'Chosen: {c["name"]}, {profile["speedup"]}x stock (at least {profile["low"]}x). {profile["same_text"]} of {profile["prompts"]} test answers are token-identical to stock.')
    return profile


def run_compare(o, model, hw, profile, drafts):
    """Same model, same questions, same client: stock llama-server, then whatever BOLIDE would serve."""
    if not o.exact and profile['config']['name'] == 'stock': return print('BOLIDE found nothing faster than the standard settings for this model on this PC, so there is nothing to race.')
    prompts, seen = {'yours': o.prompt} if o.prompt else compare.PROMPTS, {}

    @contextmanager
    def stock():
        s = tune.Server(o.binary, model.path, plan.stock(o.ctx), cache_dir() / 'compare-stock.log', o.extra)
        try: seen['build'] = s.post('/props').get('build_info'); yield s.port
        finally: s.stop()

    @contextmanager
    def bolide():
        if o.exact:
            s = exact.Exact(o.binary, model, drafts, o.ctx, cache_dir() / 'exact.log')
            try: seen['config'] = s.config; yield s.port
            finally: s.stop()
            return
        engine = start_engine(o, model, profile); web = proxy.listen(engine, 0)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        try: yield web.server_address[1]
        finally: seen['config'] = engine.config; web.shutdown(); web.server_close(); engine.stop()

    print(f'Racing {model.name}: {len(prompts)} question{"s" * (len(prompts) > 1)}, up to {o.tokens} tokens each, {o.rounds} rounds. Best with other programs closed.')
    s = compare.summary(compare.race(dict(stock=stock, bolide=bolide), prompts, o.rounds, o.tokens)); compare.show(s)
    if o.out:
        Path(o.out).write_text(json.dumps(compare.report(s, model, hw, seen['config'], seen['build'], o.tokens, bool(o.extra)), indent=1), 'utf8')
        print(f'Saved to {o.out}. Nothing was sent anywhere.')


def talk(o, port):
    if o.command == 'run': return stream_chat(port, [dict(role='user', content=o.prompt or sys.stdin.read())])
    messages = []
    while True:
        messages.append(dict(role='user', content=input('> ')))
        messages.append(dict(role='assistant', content=stream_chat(port, messages)))


def run_exact(o, model, drafts):
    s = exact.Exact(o.binary, model, drafts, o.ctx, cache_dir() / 'exact.log', o.port if o.command == 'serve' else 0)
    try:
        if o.command != 'serve': return talk(o, s.port)
        print(f'{model.name} ready (exact engine). OpenAI-compatible API: http://127.0.0.1:{s.port}/v1   Ctrl+C stops it.'); s.p.wait()
    except (KeyboardInterrupt, EOFError): pass
    finally: s.stop()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    if argv and argv[0] not in COMMANDS and not argv[0].startswith('-'): argv.insert(0, 'serve')
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=COMMANDS); a.add_argument('model'); a.add_argument('prompt', nargs='?')
    a.add_argument('--ctx', type=int, default=4096, help='context size in tokens (default 4096)')
    a.add_argument('--port', type=int, default=8080); a.add_argument('--server', help='path of llama-server')
    a.add_argument('--models', action='append', default=[], help='extra folder to search for draft models')
    a.add_argument('--budget', type=int, default=300, help='seconds for tuning (default 300; more for very large models)')
    a.add_argument('--exact', action='store_true', help='experimental: use the exact CPU + GPU engine (Qwen2.5 and Llama 3 models in K-quants, NVIDIA only)')
    a.add_argument('--no-tune', action='store_true', help='start at once with a safe guess')
    a.add_argument('--rounds', type=int, default=3, help='compare: rounds (default 3)'); a.add_argument('--out', help='compare: save the result as JSON')
    a.add_argument('--tokens', type=int, default=160, help='compare: longest answer in tokens (default 160)')
    o = a.parse_args(argv)
    if o.rounds < 1 or o.tokens < 1: a.error('--rounds and --tokens must be at least 1')
    o.extra = extra; o.binary = find_server(o.server)

    dirs = [*map(Path, o.models)]
    try: model = find_model(o.model, dirs + plan.PLACES)
    except ValueError as e: raise SystemExit(f'Cannot read {o.model}: {e}')
    hw = hardware.detect(); drafts = plan.find_drafts(model, plan.find_ggufs(dirs + [model.path.parent] + plan.PLACES))
    if o.command == 'info':
        whole = plan.on_gpu(model, hw, o.ctx); place = plan.placements(model, hw, o.ctx)
        print(f'{model.name}: {model.arch}, {model.layers} layers, {model.bytes >> 20} MiB, KV cache {model.kv_bytes(o.ctx) >> 20} MiB at {o.ctx} tokens\n{hw}\nserver: {o.binary}')
        print('drafts:', *(f'\n  {d.name} ({d.bytes >> 20} MiB) {d.path}' for d in drafts) or ['none'])
        for c in [plan.stock(o.ctx), *place, *plan.with_drafts(model, place[0], drafts, o.ctx, whole)]: print(f'{c.name:26}', *c.argv())
        return
    if o.exact and o.command not in ('tune', 'compare'): return run_exact(o, model, drafts)
    profile = None if o.exact and o.command == 'compare' else get_profile(o, model, hw, drafts)
    if o.command == 'tune': return print(json.dumps(profile['table'], indent=1))
    if o.command == 'compare': return run_compare(o, model, hw, profile, drafts)

    engine = start_engine(o, model, profile)
    web = proxy.listen(engine, o.port if o.command == 'serve' else 0); port = web.server_address[1]
    try:
        if o.command == 'serve':
            print(f'{model.name} ready ({engine.config.name}). OpenAI-compatible API: http://127.0.0.1:{port}/v1   Ctrl+C stops it.')
            web.serve_forever()
        threading.Thread(target=web.serve_forever, daemon=True).start()
        talk(o, port)
    except (KeyboardInterrupt, EOFError): pass
    finally: engine.stop()


if __name__ == '__main__': main()
