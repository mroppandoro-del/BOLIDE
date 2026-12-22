"""Read what BOLIDE needs from GGUF files: metadata, tensor sizes and tokenizer. Headers only, no weights. Apache 2.0."""
import hashlib, mmap, re, struct
from functools import cached_property
from pathlib import Path

SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
SKIP = ('tokenizer.ggml.merges', 'tokenizer.ggml.scores')   # long and never needed here


class Reader:
    def __init__(self, buf): self.b, self.p = buf, 0

    def get(self, fmt):
        v = struct.unpack_from('<' + fmt, self.b, self.p); self.p += struct.calcsize('<' + fmt)
        return v[0]

    def bytes(self):
        n = self.get('Q')
        if n > len(self.b) - self.p: raise ValueError('string runs past the end of the file')
        s = self.b[self.p:self.p + n]; self.p += n
        return s

    def value(self, kind, keep=True):
        if kind == 8: return self.bytes().decode('utf8', 'replace')
        if kind != 9: return self.get(SCALARS[kind])
        kind, n = self.get('I'), self.get('Q')
        if n > len(self.b): raise ValueError('array longer than the file')
        if kind in SCALARS:
            size = struct.calcsize('<' + SCALARS[kind]) * n
            v = struct.unpack_from(f'<{n}{SCALARS[kind]}', self.b, self.p) if keep else None
            self.p += size
            return v
        v = [self.bytes() if kind == 8 else self.value(kind) for _ in range(n)]
        return v if keep else None


def parse(path):
    """(metadata, {tensor name: bytes on disk}) of one file."""
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        try:
            if buf[:4] != b'GGUF': raise ValueError('not a GGUF file')
            r = Reader(buf); r.p = 4
            if r.get('I') not in (2, 3): raise ValueError('unsupported GGUF version')
            n_tensors, n_meta = r.get('Q'), r.get('Q')
            meta = {}
            for _ in range(n_meta):
                key = r.bytes().decode('utf8', 'replace')
                meta[key] = r.value(r.get('I'), keep=key not in SKIP)
            offsets = []
            for _ in range(n_tensors):
                name = r.bytes().decode('utf8', 'replace')
                for _ in range(r.get('I')): r.get('Q')
                r.get('I'); offsets.append((r.get('Q'), name))
            align = meta.get('general.alignment', 32)
            end = len(buf) - (r.p + align - 1) // align * align
            offsets.sort()
            stops = [o for o, _ in offsets[1:]] + [end]
            return meta, {name: stop - o for (o, name), stop in zip(offsets, stops)}
        except (struct.error, KeyError) as e:
            raise ValueError(f'damaged GGUF header: {e}') from None


def shards(path):
    """All files of a split model, first shard first. A single file returns itself."""
    path = Path(path); m = re.fullmatch(r'(.*)-\d{5}-of-(\d{5})\.gguf', path.name)
    if not m: return [path]
    files = [path.with_name(f'{m[1]}-{i:05d}-of-{m[2]}.gguf') for i in range(1, int(m[2]) + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing: raise ValueError(f'missing parts of the model: {", ".join(missing)}')
    return files


class Model:
    def __init__(self, path):
        self.files = shards(path); self.path = self.files[0]
        self.meta, self.tensors = parse(self.path)
        for f in self.files[1:]: self.tensors.update(parse(f)[1])
        self.arch = self.meta.get('general.architecture', '?')
        self.name = self.meta.get('general.name') or self.path.stem
        self.bytes = sum(self.tensors.values())
        self.tokens = self.meta.get('tokenizer.ggml.tokens') or []

    def get(self, key, default=None): return self.meta.get(f'{self.arch}.{key}', default)

    @cached_property
    def layers(self): return self.get('block_count', 0)

    @cached_property
    def moe(self): return self.get('expert_count', 0) > 0

    @cached_property
    def head(self):
        """(llama.cpp's name for it, width of the model it was trained for) if this file is a trained draft head and not a model; else None."""
        if self.arch == 'eagle3': return 'draft-eagle3', self.get('target_hidden_size') or self.get('embedding_length')
        if not self.get('nextn_predict_layers'): return None
        if self.arch.endswith('-assistant'): return 'draft-mtp', self.get('embedding_length_out')
        return None if any(n.startswith('blk.0.') for n in self.tensors) else ('draft-mtp', self.get('embedding_length'))

    @cached_property
    def layer_bytes(self):
        """(whole layer, dense FFN part) for every layer."""
        whole, ffn = [0] * self.layers, [0] * self.layers
        for name, size in self.tensors.items():
            m = re.match(r'blk\.(\d+)\.(ffn_(?:up|down|gate)\.)?', name)
            if m and int(m[1]) < self.layers:
                whole[int(m[1])] += size
                if m[2]: ffn[int(m[1])] += size
        return list(zip(whole, ffn))

    def kv_bytes(self, ctx):
        """f16 KV cache of a plain transformer. Too high for sliding-window models, which is the safe side."""
        heads = self.get('attention.head_count', 0)
        heads = max(heads) if isinstance(heads, tuple) else heads
        kv = self.get('attention.head_count_kv', heads)
        own = sum(n.endswith('.attn_k.weight') for n in self.tensors)      # hybrid models and draft heads keep keys in some layers only
        kv = kv if isinstance(kv, tuple) else [kv] * (own or self.layers)
        if self.head and not own: return 0                                 # reads the target's cache
        size = self.get('attention.key_length') or self.get('embedding_length', 0) // max(heads, 1)
        return sum(kv) * size * 2 * 2 * min(ctx, self.get('context_length', ctx))

    @cached_property
    def plain_memory(self):
        """True if any suffix of the context can be dropped cheaply (no sliding window, no recurrent state)."""
        return not any(k.startswith(self.arch + '.') and ('sliding_window' in k or '.ssm.' in k or 'recurrent' in k)
                       for k in self.meta) and not self.arch.startswith('rwkv')

    @cached_property
    def digest(self):
        """Identity for the profile cache: metadata, tokenizer and tensor layout."""
        h = hashlib.blake2b(digest_size=10)
        for part in (sorted((k, v) for k, v in self.meta.items() if k != 'tokenizer.ggml.tokens'), sorted(self.tensors.items())):
            h.update(repr(part).encode())
        h.update(self.vocab_digest.encode())
        return h.hexdigest()

    @cached_property
    def vocab_digest(self): return hashlib.blake2b(b'\0'.join(self.tokens), digest_size=8).hexdigest()


def fits(target, head):
    """A draft head reads the target's hidden state, so width, family and layer numbers must match."""
    if head.head[1] != target.get('embedding_length'): return False
    if head.arch == 'eagle3': return max(head.get('target_layers') or (0,)) < target.layers
    if head.arch.endswith('-assistant'): return head.arch.removesuffix('-assistant') == target.arch
    return head.arch == target.arch and head.layers - head.get('nextn_predict_layers') == target.layers


def can_draft(target, draft):
    """The checks llama.cpp makes (common_speculative_are_compatible, b13602): kind, BOS/EOS, sizes within 128, same text from id 5."""
    a, b, key = target.meta, draft.meta, 'tokenizer.ggml.'
    if target.head or draft.head and not fits(target, draft): return False
    if not target.tokens or not draft.tokens or a.get(key + 'model') != b.get(key + 'model'): return False
    for which in ('bos', 'eos'):
        add = a.get(f'{key}add_{which}_token'), b.get(f'{key}add_{which}_token')
        if None not in add and add[0] != add[1]: return False
        if any(add) and a.get(f'{key}{which}_token_id') != b.get(f'{key}{which}_token_id'): return False
    n = min(len(target.tokens), len(draft.tokens))
    return abs(len(target.tokens) - len(draft.tokens)) <= 128 and target.tokens[5:n] == draft.tokens[5:n]
