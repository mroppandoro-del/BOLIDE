"""Decide while text is being generated whether the draft model is paying for itself. Apache 2.0.

llama-server b13602 ignores speculative settings in the request body (the code is disabled: server-schema.cpp, "#if 0").
One lever is left: a draft never exceeds the tokens still allowed minus one, so a request for two tokens never drafts.
A long answer can therefore be produced in pieces that continue from the server's own cache: normal pieces with drafting,
two-token pieces without. The verdict uses accepted-token counts, which do not depend on how busy the PC is, and times
one step costs as measured once during tuning.
"""
PROBE, OFF = 16, 2


def fit_cost(rows):
    """Least squares on relative error for ms = steps * a + drafted * b, both >= 0. rows: (steps, drafted, ms)."""
    rows = [(s / m, d / m) for s, d, m in rows if m > 0 and s > 0]
    if not rows: return None
    ss, sd, dd = sum(s * s for s, _ in rows), sum(s * d for s, d in rows), sum(d * d for _, d in rows)
    rs, rd = sum(s for s, _ in rows), sum(d for _, d in rows)
    det = ss * dd - sd * sd
    a, b = ((rs * dd - rd * sd) / det, (rd * ss - rs * sd) / det) if det > 1e-9 * ss * max(dd, 1e-12) else (rs / ss, 0.0)
    if b < 0: a, b = rs / ss, 0.0
    if a < 0: a, b = 0.0, rd / dd
    return a, b


def counts(timings):
    """(decode steps, tokens they produced, drafted tokens). The first token comes from the prompt pass, not from a step."""
    n, accepted = timings['predicted_n'] - 1, timings.get('draft_n_accepted', 0)
    return max(n - accepted, 0), max(n, 0), timings.get('draft_n', 0)


class Policy:
    """Learned costs of one running server. off_ms: ms per token of two-token pieces; plain_ms: of the best setting without a draft."""
    def __init__(self, cost, off_ms, plain_ms):
        self.cost, self.off_ms, self.plain_ms = cost, off_ms, plain_ms
        self.steps = self.tokens = self.drafted = 0.0       # running totals for whole requests we could not steer

    def on_ms(self, steps, tokens, drafted): return (steps * self.cost[0] + drafted * self.cost[1]) / tokens

    def losing(self, steps, tokens, drafted): return tokens > 0 and self.on_ms(steps, tokens, drafted) > 1.03 * self.off_ms

    def observe(self, timings):
        keep = 0.9
        for name, v in zip(('steps', 'tokens', 'drafted'), counts(timings)): setattr(self, name, getattr(self, name) * keep + v)

    def should_drop_draft(self):
        """Recent requests would have been over 8% faster on the setting without a draft."""
        return self.tokens > 400 and self.on_ms(self.steps, self.tokens, self.drafted) > 1.08 * self.plain_ms


def generate(complete, detokenize, policy, prompt, limit):
    """Yield (text, tokens, stop) pieces. complete(tokens, n) -> iterator of llama-server /completion events, last one has 'stop'."""
    prompt, held, left = list(prompt), [], limit if limit and limit > 0 else 1 << 30
    on, probes, off_run, wait, seen = True, 0, 0, 32, (0, 0, 0)
    while left > 0:
        if on and probes >= 2 and not held:                     # drafting has proved itself: stream the rest in one request
            for e in complete(prompt, left if left < 1 << 29 else -1, True): yield e.get('content', ''), e, stop_reason(e)
            return
        n = min(PROBE if on else OFF, left)
        end = list(complete(prompt, n, False))[-1]
        tokens = list(end['tokens']); prompt += tokens; left -= len(tokens); stop = stop_reason(end)
        if stop == 'limit' and left > 0 and not end.get('truncated') and tokens: stop = None
        shown = tokens[:-1] if stop == 'eos' else tokens         # llama-server never sends the text of the end token
        text = detokenize(held + shown) if held else end.get('content', '')
        # a character split between two pieces shows up as U+FFFD: hold it until its last token has arrived
        held = held + shown if text.endswith('\ufffd') and not stop else []
        yield '' if held else text, end, stop
        if stop: return
        if on:
            seen = tuple(x + y for x, y in zip(seen, counts(end['timings']))); probes += 1
            if policy.losing(*seen): on, off_run = False, 0
        else:
            off_run += len(tokens)
            if off_run >= wait: on, probes, seen, wait = True, 0, (0, 0, 0), wait * 4   # look again, less and less often


def stop_reason(event): return event.get('stop_type') or 'eos' if event.get('stop') else None
