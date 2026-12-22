"""kwide.rs rows against the vec_dot of the official llama.cpp release for this platform, bit for bit.

    python exactness.py [--model FILE.gguf] [--repeats 12] [--threads N] [--rows-only]

Needs the release in .deps/llamacpp-b13602/bin (fetch.py --llama) and kwide built as .deps/g27/kwide.dll; the name is the same
on Linux because engine.kwide() loads that path. x64 only: kwide.rs is written with AVX2 intrinsics.

Gate: with the reference flag the engine uses for b13602 (1), every row equals ggml-cpu-haswell. The older flag (0) is
counted as well. It must miss some Q5_K and Q6_K rows, otherwise the test data could not tell the two apart. If the
Linux build (gcc) follows other rounding than the Windows build (clang), the table shows which flag fits.
Reported without failing the job: the variant llama.cpp itself would load on this machine (the highest score; AVX-512 on many
servers), and the engine's non-matmul operations.
"""
import argparse, ctypes as c, json, os, sys
from pathlib import Path
import numpy as np
from common import ARCH, BIN, HERE, LLAMA, host, summary, table

KINDS = ('Q4_K', 'Q5_K', 'Q6_K')
WIDTHS = (1, 2, 3, 5, 8, 9, 13, 16)
PRE, EXT = ('', '.dll') if os.name == 'nt' else ('lib', '.so')
sys.path.insert(1, str(HERE.parent / 'engine'))
import scalar


def load_variant(variant):
    if os.name == 'nt': os.add_dll_directory(str(BIN))
    base = c.CDLL(str(BIN / f'{PRE}ggml-base{EXT}'), winmode=0x1100)
    cpu = c.CDLL(str(BIN / f'{PRE}ggml-cpu-{variant}{EXT}'), winmode=0x1100)
    cpu.ggml_backend_score.restype = c.c_int
    score = cpu.ggml_backend_score()
    if score <= 0: return None                               # this CPU lacks an instruction set the variant needs
    cpu.ggml_cpu_init()
    f = cpu.ggml_get_type_traits_cpu; f.restype = c.POINTER(scalar.Traits); f.argtypes = [c.c_int]
    return base, cpu, f, score


def load(which):
    if which != 'new': raise ValueError('only the b13602 release is available here')
    got = load_variant('haswell')
    if got is None: raise SystemExit('this CPU cannot run ggml-cpu-haswell (AVX2, FMA, F16C, BMI2)')
    return got[:3]


scalar.load = load                                         # before engine and ops_check import the name
from engine import Task, act_layout, kwide


class Tally:
    def __init__(self, dots): self.dots, self.n = dots, {}

    def add(self, source, variant, kind, ok):
        t = self.n.setdefault((variant, kind, source), [0, 0, 0]); t[0] += ok[0].size
        for flag in (0, 1): t[1 + flag] += int(ok[flag].sum())


def compare(lib, tally, source, kind, w, x, threads):
    """w (rows, bytes) of one tensor, x (cols, n) activations."""
    (cols, n), rows, k = x.shape, w.shape[0], scalar.GGML_ID[kind]; w = np.ascontiguousarray(w)
    act = scalar.quant_q8k(x); raw, a = scalar.pack_q8k(*act), act_layout(*act); y = {}
    for flag in (0, 1):
        y[flag] = np.empty((cols, rows), np.float32)
        if lib.kq_rows(k, flag, n, rows, w.ctypes.data, a.ctypes.data, cols, y[flag].ctypes.data, rows): raise SystemExit(f'kq_rows refused {kind}')
    pooled = np.empty_like(y[1]); task = (Task * 1)(Task(k, n, rows, w.ctypes.data, w.shape[1], pooled.ctypes.data, rows))
    lib.kq_run(task, 1, 5, a.ctypes.data, cols, 1, threads); compare.keep = task, a      # a late worker may still read the task
    if pooled.tobytes() != y[1].tobytes(): raise SystemExit(f'STOP {source} {kind} n={n} cols={cols}: kq_run differs from kq_rows')
    s, z = c.c_float(), np.empty((cols, rows), np.float32)
    for variant, dots in tally.dots.items():
        for i in range(cols):
            for r in range(rows): dots[kind](n, c.addressof(s), 0, w[r].ctypes.data, 0, raw[i].ctypes.data, 0, 1); z[i, r] = s.value
        tally.add(source, variant, kind, [y[f].view('u4') == z.view('u4') for f in (0, 1)])


def random_rows(lib, tally, repeats, threads):
    rng = np.random.default_rng(int(os.environ.get('SEED', 27)))
    for rep in range(repeats):
        for kind in KINDS:
            n = int(rng.choice([256, 512, 1536, 2048, 4864, 8192])); cols = WIDTHS[rep % len(WIDTHS)]; rows = 11
            w = scalar.random_blocks(kind, rows * n // 256, rng); at = 209 if kind == 'Q6_K' else 1
            w[rng.random(len(w)) < 0.3, at] ^= 0x80                       # negative scales are legal
            x = rng.normal(size=(cols, n)); x[1::3] *= 1e-3; x[2::3] = rng.standard_cauchy((len(x[2::3]), n)); x[0, :256 * (rep % 2)] = 0
            compare(lib, tally, 'random', kind, w.reshape(rows, -1), x.astype(np.float32), threads)


def model_rows(lib, tally, path, threads):
    """First rows of one tensor for every (type, width) pair, as test_steps.py step 1."""
    from gguf import GGUFReader
    rng, seen = np.random.default_rng(0), set()
    for t in GGUFReader(str(path)).tensors:
        kind = t.tensor_type.name; key = kind, int(t.shape[0])
        if kind not in KINDS or len(t.shape) != 2 or key in seen: continue
        seen.add(key); w = np.array(t.data[:64])
        for cols in WIDTHS: compare(lib, tally, 'model', kind, w, rng.normal(size=(cols, key[1])).astype(np.float32), threads)
    if not seen: raise SystemExit(f'{path} has no K-quant matrices')
    return sorted(seen)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--model', type=Path); a.add_argument('--repeats', type=int, default=48)
    a.add_argument('--threads', type=int, default=os.cpu_count()); a.add_argument('--rows-only', action='store_true'); a.add_argument('--out', type=Path); o = a.parse_args()
    if ARCH != 'x64': raise SystemExit(f'not tested: kwide.rs is AVX2 only and this machine is {ARCH}')
    names = sorted(p.name[len(PRE + 'ggml-cpu-'):-len(EXT)] for p in BIN.glob(f'{PRE}ggml-cpu-*{EXT}'))
    able = {v: t for v in names if (t := load_variant(v))}
    if 'haswell' not in able: raise SystemExit('this CPU cannot run ggml-cpu-haswell (AVX2, FMA, F16C, BMI2)')
    own = max(able, key=lambda v: able[v][3]); keep = {v: able[v] for v in dict.fromkeys(('haswell', own))}
    tally = Tally({v: {k: scalar.DOT(t[2](scalar.GGML_ID[k]).contents.vec_dot) for k in KINDS} for v, t in keep.items()}); lib = kwide()
    random_rows(lib, tally, o.repeats, o.threads)
    tensors = model_rows(lib, tally, o.model, o.threads) if o.model else []

    gate, blind = [], []
    for (v, kind, source), (n, old, new) in tally.n.items():
        if v == 'haswell' and new != n: gate.append(f'{kind} {source}: {n - new} of {n} rows differ')
        if v == 'haswell' and kind != 'Q4_K' and source == 'random' and old == n: blind.append(kind)
    spec = ops_bad = None
    if not o.rows_only:
        import ops_check
        sys.argv = ['scalar.py', 'new']; spec = scalar.main(); ops_bad = ops_check.main('new')
        if spec: gate.append(f'scalar.py: {spec} checks failed')

    h = host(); lines = [f'### Exact rows: {h["platform"]}, {h["cpu"]}', '',
        table(('ggml CPU variant', 'type', 'data', 'rows', 'equal, engine flag (1)', 'equal, older flag (0)'),
              [(v, k, s, n, new, old) for (v, k, s), (n, old, new) in sorted(tally.n.items(), key=lambda t: (t[0][0] != 'haswell', t[0]))]), '',
        f'Reference: llama.cpp {LLAMA["tag"]} release for this platform. Only `haswell` decides the result. llama.cpp itself loads `{own}` on this CPU.']
    if tensors: lines.append(f'Model: {o.model.name}, ' + ', '.join(f'{k} width {n}' for k, n in tensors) + '.')
    if ops_bad is not None: lines.append(f'Other engine operations (RoPE, norms, attention products, embedding): {"all equal" if not ops_bad else f"{ops_bad} differ, see the log"}.')
    if ops_bad: print(f'::warning::ops_check.py new: {ops_bad} operations differ from this platform\'s build')
    lines.append('**Result: ' + ('FAILED. ' + '; '.join(gate) if gate else f'NOT CONCLUSIVE. The data cannot separate the two references for {", ".join(blind)}'
                                 if blind else 'every row is bit-identical') + '.**')
    summary('\n'.join(lines))
    if o.out: o.out.write_text(json.dumps(dict(host=h, reference=LLAMA['tag'], result='failed' if gate else 'inconclusive' if blind else 'exact', failures=gate, scalar_failures=spec,
        ops_failures=ops_bad, own_variant=own, usable_variants=sorted(able), rows=[dict(variant=v, type=k, data=s, rows=n, equal_flag1=new, equal_flag0=old) for (v, k, s), (n, old, new) in tally.n.items()]), indent=1), 'utf8')
    sys.exit(bool(gate or blind))


if __name__ == '__main__': main()
