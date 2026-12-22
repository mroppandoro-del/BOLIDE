"""Stock llama-server against BOLIDE on this PC, through the API a chat program would use. Apache 2.0.

Both sides are timed from sending the question to the last word, on the client's clock. A rate "after the first token" would
flatter BOLIDE, whose first piece can hold 16 tokens. The two sides take turns and swap order every round, because a PC warms up.
"""
import json, math, statistics, time, urllib.request

# Not used for tuning, nor for the project's published benchmark.
PROMPTS = {
    'explain': 'Why do leaves change colour in autumn? Explain it in two short paragraphs.',
    'code': 'Write a Python function that reads a CSV file and returns the average of one numeric column. Handle empty cells.',
    'write': 'Write the opening scene of a mystery that takes place on a night train.',
    'rewrite': 'Make this message shorter and friendlier, and keep every fact:\n\nThe maintenance team informs all residents that the '
               'water supply will be interrupted on Thursday 12 June between 9 a.m. and 1 p.m. because a valve in the basement has to be '
               'replaced. Residents are requested to store enough water beforehand. Questions can be sent to the building office.',
}
SURE = 1.02     # every round must agree by at least 2% before a side is called faster


def ask(port, prompt, tokens, timeout=3600):
    """One streamed answer: text, token count, seconds to the first words and to the end."""
    body = dict(messages=[dict(role='user', content=prompt)], stream=True, stream_options=dict(include_usage=True), temperature=0, max_tokens=tokens)
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    text, first, count, t0 = [], None, 0, time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout) as f:
        for line in f:
            if not line.startswith(b'data: {'): continue
            e = json.loads(line[6:])
            if 'error' in e: raise OSError(e['error'].get('message', 'error'))
            count = (e.get('usage') or {}).get('completion_tokens', count)
            for c in e.get('choices') or []:
                piece = c['delta'].get('content') or c['delta'].get('reasoning_content')
                if piece: text.append(piece); first = first or time.perf_counter() - t0
    total = time.perf_counter() - t0
    if not count or first is None: raise OSError('the server sent no answer')
    return dict(text=''.join(text), tokens=count, first=first, total=total)


def race(sides, prompts, rounds, tokens, say=print, ask=ask):
    """sides: {'stock': start, 'bolide': start}; start() is a context manager giving a port. Returns [round][side][prompt]."""
    out = []
    for r in range(rounds):
        out.append({})
        for side in list(sides)[::1 if r % 2 == 0 else -1]:
            with sides[side]() as port:
                ask(port, 'Hi.', 8)                                  # warm up
                out[-1][side] = {k: ask(port, p, tokens) for k, p in prompts.items()}
            v = out[-1][side].values()
            say(f'  round {r + 1}  {side:7} {sum(x["tokens"] for x in v) / sum(x["total"] for x in v):7.2f} tokens/s')
    return out


def summary(runs):
    """Speedup = geometric mean over prompts of the ratio of seconds per token, medians over rounds; and each round on its own."""
    pace = lambda x: x['total'] / x['tokens']
    geo = lambda v: math.exp(statistics.fmean(map(math.log, v)))
    mid = lambda side, p, f: statistics.median(f(r[side][p]) for r in runs)
    names = list(runs[0]['stock']); rows = {}
    for p in names:
        a, b = mid('stock', p, pace), mid('bolide', p, pace)
        rows[p] = dict(stock_tps=round(1 / a, 2), bolide_tps=round(1 / b, 2), speedup=round(a / b, 3), stock_first_s=round(mid('stock', p, lambda x: x['first']), 2),
                       bolide_first_s=round(mid('bolide', p, lambda x: x['first']), 2), same_text=all(r['stock'][p]['text'] == r['bolide'][p]['text'] for r in runs))
    each = [geo([pace(r['stock'][p]) / pace(r['bolide'][p]) for p in names]) for r in runs]
    sure = len(runs) > 1 and ('faster' if min(each) > SURE else 'slower' if max(each) < 1 / SURE else None)
    return dict(speedup=round(geo([v['speedup'] for v in rows.values()]), 3), rounds=[round(x, 3) for x in each], verdict=sure or 'no clear difference', prompts=rows)


def show(s, say=print):
    say(f'\n{"":10}{"stock":>9}{"BOLIDE":>9}{"":>9}{"  same text"}')
    for p, v in s['prompts'].items(): say(f'{p:10}{v["stock_tps"]:9.2f}{v["bolide_tps"]:9.2f}{v["speedup"]:8.2f}x  {"yes" if v["same_text"] else "no"}')
    say('Tokens per second for the whole answer, including reading the question.\n')
    span = f'{min(s["rounds"]):.2f}x to {max(s["rounds"]):.2f}x over {len(s["rounds"])} round{"s" * (len(s["rounds"]) > 1)}'
    if s['verdict'] == 'no clear difference': say(f'No clear difference: {s["speedup"]:.2f}x ({span}).')
    else: say(f'BOLIDE is {s["speedup"]:.2f}x the speed of stock llama.cpp here ({span}).')


def report(s, model, hw, config, build, tokens, modified):
    """What a user may choose to publish: hardware, settings and numbers. No paths, no names, none of the answers."""
    g = hw['gpu']
    return dict(schema=1, model=dict(file=model.path.name, arch=model.arch, bytes=model.bytes), build=build,
                machine=dict(cpu=hw['cpu'], cores=hw['cores'], ram_mib=hw['ram'], gpu=g and g['name'], vram_mib=g and g['total']),
                setting=config.name, args=config.args, draft=config.draft and config.draft.replace('\\', '/').rsplit('/', 1)[-1],
                extra_options=modified, max_tokens=tokens, **s)
