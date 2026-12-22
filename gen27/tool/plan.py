"""Find draft models and list the llama-server settings worth trying for one model on one machine. Apache 2.0."""
import os, time
from dataclasses import dataclass, field, replace
from pathlib import Path
from gguf import Model, can_draft

FLOOR = 200      # MiB of VRAM (by nvidia-smi) that must stay free for the desktop and other programs
COMPUTE = 350    # MiB allowed for CUDA and compute buffers when guessing whether a model fits


@dataclass
class Config:
    name: str
    args: list = field(default_factory=list)
    draft: str = ''      # path of the draft model
    needs: int = 0       # MiB of VRAM that were free before it loaded; only for settings that do not adapt by themselves

    def argv(self): return [*self.args, *(['-md', self.draft] if self.draft else [])]

    @property
    def speculative(self): return '--spec-type' in self.args

    def plus(self, name, *args, draft=''): return replace(self, name=name if self.name == 'stock' else f'{self.name}+{name}', args=[*self.args, *args], draft=draft or self.draft)


HOME = Path.home()
PLACES = [HOME / 'Downloads', HOME / 'models', HOME / '.lmstudio/models', HOME / '.cache/lm-studio/models', HOME / '.cache/llama.cpp',
          HOME / '.cache/huggingface/hub', HOME / '.ollama/models/blobs', Path(__file__).resolve().parents[2] / '.deps']


def find_ggufs(dirs, depth=4, seconds=3.0):
    """GGUF files below the given folders. Bounded in depth and time; never walks a whole disk."""
    stop, seen = time.time() + seconds, {}
    def walk(d, left):
        try: entries = list(os.scandir(d))
        except OSError: return
        for e in entries:
            if time.time() > stop: return
            try:
                if e.is_dir():
                    if left: walk(e.path, left - 1)
                elif e.stat().st_size > 1 << 20 and (e.name.lower().endswith('.gguf') or e.name.startswith('sha256-')):
                    seen[os.path.realpath(e.path)] = Path(e.path)
            except OSError: pass
    for d in dict.fromkeys(map(str, dirs)): walk(d, depth)
    return [p for p in seen.values() if '-of-' not in p.name or '-00001-of-' in p.name]


def find_drafts(model, files, limit=2):
    """Trained draft heads for this model, then smaller models with the same tokenizer, whatever they are called. Smallest file per architecture size."""
    best = {}
    for f in files:
        try:
            size = f.stat().st_size
            if not model.bytes / 80 <= size <= model.bytes / 2: continue
            d = Model(f)
        except (OSError, ValueError): continue
        if not d.layers or d.arch in ('clip', 'mmproj') or not can_draft(model, d): continue
        shape = d.arch, d.layers, d.get('embedding_length')
        if shape not in best or d.bytes < best[shape].bytes: best[shape] = d
    return sorted(best.values(), key=lambda d: (not d.head, d.bytes))[:limit]


def stock(ctx): return Config('stock', ['-c', str(ctx), '-np', '1'])


def on_gpu(model, hw, ctx):
    """True if stock already puts the whole model in VRAM (its --fit leaves 1024 MiB free)."""
    return bool(hw['gpu']) and (model.bytes + model.kv_bytes(ctx) >> 20) + COMPUTE + 1024 < hw['gpu']['free']


def placements(model, hw, ctx):
    """Where the weights go. Stock leaves 1 GiB of VRAM unused; the weights left on the CPU set the speed."""
    base = stock(ctx)
    if on_gpu(model, hw, ctx): return [base.plus('bs', '-bs')]     # sampling on the GPU: matters only when a token takes few ms
    out = [base.plus('fill', '-fitt', '128'), base.plus('fill+ub128', '-fitt', '128', '-ub', '128')]
    out.append(base.plus('fill+nohost', '-fitt', '128', '--no-host'))      # CPU layers then use llama.cpp's faster repacked kernels
    g = hw['gpu']
    if model.moe:                                                  # what the CPU computes of the experts missing in VRAM; the default 0 sends all over PCIe
        return [*out, *(base.plus(f'moecache{s}', '-fitt', '128', '--moe-cache-fit', '--moe-cache-cpu-share', s) for s in ('0', '0.5', '0.95'))]
    if g and any(ffn for _, ffn in model.layer_bytes):
        # attention and KV of every layer on the GPU, the first N dense FFNs on the CPU
        room = (g['free'] - FLOOR - COMPUTE << 20) - model.kv_bytes(ctx) - model.bytes
        n = 0
        for _, ffn in model.layer_bytes:
            if room >= 0: break
            room += ffn; n += 1
        if room >= 0 and n: out.append(replace(base.plus(f'ffn{n}cpu', '-fit', 'off', '-ngl', 'all', '-ncffn', str(n)), needs=g['free']))
    return out


def climb(model, fill, ngl, free_before, free_after):
    """--fit trusts the free memory CUDA reports, which on Windows can be several hundred MiB below what is really unused.
    Try the layers that nvidia-smi says still fit. If Windows starts paging, the measurement shows it and the setting loses."""
    if model.moe or not ngl or ngl > model.layers: return []
    layer = max(w for w, _ in model.layer_bytes) + model.kv_bytes(int(fill.args[1])) // max(model.layers, 1) >> 20
    extra = min((free_after - FLOOR) // max(layer, 1), 6, model.layers + 1 - ngl)
    i = fill.args.index('-fitt'); keep = fill.args[:i] + fill.args[i + 2:]
    return [Config(f'ngl{ngl + k}', [*keep, '-fit', 'off', '-ngl', str(ngl + k)], needs=free_before) for k in sorted({(extra + 1) // 2, extra}) if k > 0]


def with_drafts(model, best, drafts, ctx, whole):
    """Speculation on top of the best placement. A verified token is dear on the CPU, so drafts stay short there."""
    copy = ['--spec-ngram-simple-size-n', '6', '--spec-ngram-simple-size-m', '16' if whole else '7']
    out = [best.plus('copy', '--spec-type', 'ngram-simple', *copy)]       # repeats text already in the context; no model, no VRAM
    for d in drafts:
        base = replace(best, args=[*best.args, '-fitt', '128']) if whole else best   # else --fit makes room by moving layers to the CPU
        if '-ngl' in best.args and 'all' not in best.args:                 # fixed split: make room for the draft
            layer = max(w for w, _ in model.layer_bytes) + model.kv_bytes(ctx) // model.layers
            i = best.args.index('-ngl') + 1; less = -(-(d.bytes + d.kv_bytes(ctx) + (64 << 20)) // layer)
            ngl = max(int(best.args[i]) - less, 0)
            base = replace(best, name=f'ngl{ngl}', args=[*best.args[:i], str(ngl), *best.args[i + 1:]])
        elif 'all' in best.args: continue                                  # no simple way to make room; other placements cover it
        kind = d.head[0] if d.head else 'draft-simple'
        if d.head: tries = ((1, 0), (2, 0)) if model.moe else ((2, 0), (3, 0))   # more tokens in a pass touch more experts
        else: tries = ((3, 0), (4, .5), (7, .8)) if whole else ((2, 0), (3, .4), (6, .7))
        def add(cfg, n, p):
            spec = ['--spec-draft-n-max', str(n), '--spec-draft-p-min', str(p)]
            out.append(cfg.plus(f'{"d" if kind == "draft-simple" else kind[6:]}{n}p{p:g}@{d.bytes >> 20}M', '--spec-type', kind, *spec, draft=str(d.path)))
        for n, p in tries: add(base, n, p)
        # llama.cpp's repacked CPU kernels take four columns at a time: the sampled token and exactly three drafted ones
        if d is drafts[0] and not whole and not model.moe and '--no-host' not in base.args: add(base.plus('nohost', '--no-host'), 3, 0)
    return out


def add_copy(cfg, whole):
    """Draft model plus copying: llama.cpp asks the n-gram drafter first and the model only if it finds nothing."""
    i = cfg.args.index('--spec-type') + 1
    if cfg.args[i] != 'draft-simple': return []
    args = [*cfg.args[:i], 'ngram-simple,draft-simple', *cfg.args[i + 1:],
            '--spec-ngram-simple-size-n', '6', '--spec-ngram-simple-size-m', '16' if whole else '7']
    return [replace(cfg, name=cfg.name + '+copy', args=args)]


def thread_options(best, hw, whole): return [] if whole or hw['cores'] < 4 else [best.plus(f't{hw["cores"] - 1}', '-t', str(hw['cores'] - 1))]
