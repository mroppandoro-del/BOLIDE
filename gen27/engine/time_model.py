"""Time model of the Gen 27 engine. Every output is an ESTIMATE; inputs are marked M (measured, with source) or A (assumed).

    python time_model.py
"""
import math
STOCK7 = 6.061                                  # M gen27/results/q7_stock.json
TUNED7 = 12.635                                 # M gen27/results/q7_d4.json (llama.cpp -fitt 128, 0.5B draft of 4; not lossless)
VRAM, PCIE = 75e9, 11.4e9                       # M effective VRAM bandwidth 69-80 GB/s; PCIe (gen26 README)
USABLE = 3.6e9                                  # A bytes CUDA can use; inferred from Gen 26's resident + draft + buffers
# GPU picoseconds per weight at c columns: a + b*c, never below the VRAM floor.
GPU = {'gen26 kfused':     (12.8, 0.97),        # M 0.18 ms for 8.39 M weights at 9 columns (gen26 README, 1024-row matrix); A slope of wide6S
       'as gen26 IQ2':     (5.5, 0.97),         # M wide6S: 0.88 / 1.13 / 1.30 ms for 61.9 M weights at 9 / 13 / 16 columns; A Q4_K reaches the same
       'kq.cu target':     (4.0, 0.60)}         # A 60% of the instruction count bound (470 warp instructions per 2048 weights x 9 columns)
CORES = 7.1                                     # M gen26: 9-column IQ2 rows ran at 7.2 GB/s against (25 + 4.5c) ns per block on one core
CPU = (6.0, 5.5)                                # A ns per 256-weight Q4_K block on one core: decode, per column (IQ2 measured 25 and 4.5)
DRAM = 28e9                                     # A what the CPU rows can read of 42.7 GB/s theoretical
HAND = {'events': 200e-6, 'doorbell': 60e-6}    # A per group; events from Gen 26's 0.07 s per pass outside the streams over 320 groups
# tokens per pass of a draft chain of 4 and of 8: M llama-server logs q7_d4.log, q7_d8.log (Qwen2.5 0.5B draft)
CHAIN = dict(story=(1.98, 1.97), explain=(2.54, 2.76), code=(4.34, 7.41), advice=(2.95, 3.94), edit_code=(3.97, 5.77), summary=(2.89, 3.34), rewrite=(2.80, 3.17), extract=(3.15, 4.06))


def E(p, d): return sum(p ** i for i in range(d + 1))
def fit(m): return min((i / 1000 for i in range(1, 1000)), key=lambda p: (math.log(E(p, 4) / m[0])) ** 2 + (math.log(E(p, 8) / m[1])) ** 2)
P = {k: fit(v) for k, v in CHAIN.items()}
gm = lambda x: math.exp(sum(map(math.log, x)) / len(x))


class Target:
    def __init__(s, name, layers, attn, ffn, out, bytes_all, n_mean, draft_bytes, draft_step, ctx_bytes, on_cpu=True):
        s.name, s.L, s.attn, s.ffn, s.out, s.bpw = name, layers, attn, ffn, out, bytes_all / (attn + ffn + out)
        s.n_mean, s.draft_step, s.budget, s.cpu = n_mean, draft_step, USABLE - draft_bytes - ctx_bytes - 0.12e9, on_cpu

    def tg(s, k, c): a, b = GPU[k]; return max(s.bpw / VRAM * 1e12, a + b * c)
    def tc(s, c): return max(s.bpw / DRAM * 1e12, (CPU[0] + CPU[1] * c) / 256 / CORES * 1e3)

    def glue(s, c):
        """q8_K quantization + norms: M 70 ms / 320 calls at mean n 13,312 (one block per column, so flat up to 14 columns);
        merge, attention, RoPE, adds: M 41 ms at 9 columns for 80 layers of width 8192, scaled by layers and width."""
        return (70e-3 / 320) * (s.n_mean / 13312) * 4 * s.L * max(1, c / 14) + 41e-3 * (s.L / 80) * 0.45 * (c / 9)

    def passes(s, k, c, hand='doorbell'):
        g, u = s.tg(k, c), s.tc(c); W = s.ffn + s.out
        share = g / (g + u) if s.cpu else 0.0
        need = (s.attn + W) * s.bpw - s.budget                        # bytes that VRAM cannot hold
        share = max(share, min(1.0, max(0.0, need) / (W * s.bpw)))    # keep all of it on the CPU rather than stream
        t = (s.attn * g + max(W * (1 - share) * g, W * share * u) * 1.05) * 1e-12
        return t + s.glue(c) + ((2 * s.L + 1) * HAND[hand] if share else 0), share

    def best(s, k, p, hand='doorbell', dmax=15):
        return max((E(p, d) / (s.passes(k, d + 1, hand)[0] + d * s.draft_step), d) for d in range(dmax + 1))


q7 = Target('Qwen2.5 7B Q4_K_M', 28, 0.822e9, 5.704e9, 0.545e9, 4.369e9, 7424, 0.352e9 + 0.05e9, 0.008, 0.08e9)   # weights: model.py; A draft step 8 ms (stock 0.5B: M 5.7 ms)
l3 = Target('Llama 3.2 3B Q4_K_S', 28, 0.705e9, 2.114e9, 0.394e9, 1.920e9, 4352, 0.80e9 + 0.05e9, 0.0117, 0.12e9)  # A same acceptance as above; draft 1B: M 11.7 ms

if __name__ == '__main__':
    print('fitted acceptance per draft token:', {k: round(v, 2) for k, v in P.items()})
    for t, ref in ((q7, STOCK7), (l3, 40.0)):                          # 3B: M 36.6 with one noisy prompt, about 40 on the others
        print(f'\n{t.name}: {t.bpw * 8:.2f} bits per weight, VRAM for weights {t.budget / 1e9:.2f} GB (stock {ref} t/s)')
        for k in GPU:
            row = [t.passes(k, c) for c in (1, 3, 5, 9, 13)]
            print(f'  {k:13s} pass ms at 1/3/5/9/13 columns: ' + ' '.join(f'{x[0] * 1e3:.0f}' for x in row) + '   CPU share ' + ' '.join(f'{x[1]:.2f}' for x in row))
            for hand in HAND:
                b = {n: t.best(k, p, hand) for n, p in P.items()}; g = gm([v[0] for v in b.values()])
                print(f'    {hand:8s} no draft {1 / t.passes(k, 1, hand)[0]:.1f} t/s; best depth per prompt {g:.1f} t/s = {g / ref:.2f}x stock  ' + ' '.join(f'{n}:{v[0]:.0f}@{v[1]}' for n, v in b.items()))
    k = 'as gen26 IQ2'; w = q7.passes(k, 9)
    print(f'\n7B pass at 9 columns, {k}: attention {q7.attn * q7.tg(k, 9) * 1e-9:.0f} ms, FFN + output {(q7.ffn + q7.out) * 1.05e-9 * (1 - w[1]) * q7.tg(k, 9):.0f} ms, glue {q7.glue(9) * 1e3:.0f} ms, handshakes {57 * HAND["doorbell"] * 1e3:.0f} ms')
    for x in (2.08, 3.0, 3.8): print(f'7B row at {x}x: average over six models moves by {((x / 2.08) ** (1 / 6) - 1) * 100:.1f}% against today\'s 2.08x')
