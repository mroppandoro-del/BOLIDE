"""GGUF loading for Llama-family models: architecture-independent hyperparameters and one tensor table over all splits.

Everything Gen 26 assumed about Llama 3.3 70B is read from the file here:
  metadata prefix (llama.*, qwen2.*), split files, head size (attention.key_length), RoPE pair layout, Q/K/V biases,
  RMS eps, tied output matrix, vocabulary size, rope_freqs.
"""
import re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / '.deps') not in sys.path: sys.path.append(str(ROOT / '.deps'))
from gguf import GGUFReader

# llama.cpp llama_model_rope_type: these use pairs (i, i + hd/2); llama-arch GGUFs are permuted at conversion: (2i, 2i+1)
NEOX = {'qwen2': True, 'llama': False}
# token texts llama.cpp treats as end of generation (llama-vocab.cpp), besides the ids named in the metadata
EOG = {'<|eot_id|>', '<|im_end|>', '<|end|>', '<|return|>', '<|call|>', '<|flush|>', '<|calls|>', '<end_of_turn>', '<|endoftext|>', '</s>', '<|eom_id|>', '<EOT>', '_<EOT>',
       '[EOT]', '[EOS]', '<|end_of_text|>', '<end_of_utterance>', '<|fim_pad|>', '<fim-pad>', '<fim_pad>', '<PAD>', '[PAD]', '<|fim_repo|>', '<|repo_name|>', '<fim-repo>',
       '<REPO>', '<reponame>', '<|file_sep|>'}
SLOTS = {'q': 'attn_q', 'k': 'attn_k', 'v': 'attn_v', 'o': 'attn_output', 'gate': 'ffn_gate', 'up': 'ffn_up', 'down': 'ffn_down'}


def split_paths(path):
    p = Path(path); m = re.fullmatch(r'(.*)-(\d{5})-of-(\d{5})\.gguf', p.name)
    if not m: return [p]
    return [p.with_name(f'{m[1]}-{i:05d}-of-{m[3]}.gguf') for i in range(1, int(m[3]) + 1)]


class Model:
    def __init__(self, path):
        self.path = Path(path)
        rs = [GGUFReader(str(p)) for p in split_paths(path)]
        r = rs[0]
        def f(k, default=None):
            x = r.fields.get(k)
            if x is None:
                if default is None: raise KeyError(k)
                return default
            return x.contents()
        self.arch = f('general.architecture')
        if self.arch not in NEOX: raise ValueError(f'architecture {self.arch}: not supported yet (graph and RoPE layout unknown here)')
        self.neox = NEOX[self.arch]
        a = lambda k, d=None: f(f'{self.arch}.{k}', d)
        self.n_layer, self.n_embd, self.n_head = a('block_count'), a('embedding_length'), a('attention.head_count')
        self.n_kv = a('attention.head_count_kv', self.n_head)
        self.hd = a('attention.key_length', self.n_embd // self.n_head)
        self.n_ff, self.eps, self.base = a('feed_forward_length'), a('attention.layer_norm_rms_epsilon'), a('rope.freq_base', 10000.0)
        if f(f'{self.arch}.rope.scaling.type', 'none') not in ('none', ''): raise ValueError('RoPE scaling by metadata is not implemented')
        if self.n_head * self.hd != self.n_embd: raise ValueError('n_head * head_dim != n_embd is not implemented')
        if self.n_embd > 8192: raise ValueError('n_embd > 8192: the RMS norm stage would leave shared memory')
        self._vocab = r
        self.t = {}
        for x in rs:
            for t in x.tensors: self.t[t.name] = (t.tensor_type.name, [int(s) for s in t.shape], t.data)     # memory-mapped
        want = f('split.tensors.count', 0)
        if want and want != len(self.t): raise ValueError(f'{len(self.t)} tensors found, {want} expected: a split file is missing')
        self.tied = 'output.weight' not in self.t
        self.out_name = 'token_embd.weight' if self.tied else 'output.weight'
        self.n_vocab = self.t[self.out_name][1][1]
        self.rope_ff = np.array(self.t['rope_freqs.weight'][2], np.float32) if 'rope_freqs.weight' in self.t else None
        self.bias = 'blk.0.attn_q.bias' in self.t
        known = {f'blk.{l}.{s}.weight' for l in range(self.n_layer) for s in (*SLOTS.values(), 'attn_norm', 'ffn_norm')}
        known |= {f'blk.{l}.attn_{s}.bias' for l in range(self.n_layer) for s in 'qkv'} | {'token_embd.weight', 'output.weight', 'output_norm.weight', 'rope_freqs.weight'}
        extra = set(self.t) - known
        if extra: raise ValueError(f'tensors this graph does not use: {sorted(extra)[:4]}')     # never ignore weights silently

    def eog(self):
        """Ids at which generation ends; `ignore_eos` in llama-server bans all of them."""
        f = self._vocab.fields; toks = f['tokenizer.ggml.tokens']; ids = {i for i, d in enumerate(toks.data) if len(toks.parts[d]) < 24 and bytes(toks.parts[d]).decode('utf8', 'replace') in EOG}
        return sorted(ids | {int(f[k].contents()) for k in ('tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id', 'tokenizer.ggml.eom_token_id') if k in f})

    def name(self, layer, slot): return f'blk.{layer}.{SLOTS[slot]}.weight'
    def kind(self, name): return self.t[name][0]
    def vec(self, name): return np.array(self.t[name][2], np.float32).reshape(-1)
    def maybe(self, name): return self.vec(name) if name in self.t else None

    def order(self):
        """Quantized matmuls of one pass in execution order: (layer, slot, tensor name)."""
        return [(l, s, self.name(l, s)) for l in range(self.n_layer) for s in SLOTS] + [(self.n_layer, 'out', self.out_name)]

    def embed(self, tokens):
        """Token embeddings, as ggml_get_rows (checked per type by ops_check.py)."""
        from ops_check import dequant
        from scalar import BYTES
        k, (n, _), d = self.t['token_embd.weight']
        raw = np.asarray(d[np.asarray(tokens)])
        if k == 'F32': return raw.astype(np.float32)
        return dequant(k, raw.reshape(len(tokens), -1, BYTES[k])).astype(np.float32)


if __name__ == '__main__':          # header report; reads metadata only
    from collections import Counter
    m = Model(sys.argv[1])
    print({k: v for k, v in vars(m).items() if k not in ('t', 'rope_ff', 'path')})
    size = Counter()
    for _, s, n in m.order(): size[(s, m.kind(n))] += m.t[n][2].nbytes
    for k, v in size.items(): print(f'{k[0]:5s} {k[1]:5s} {v / 1e6:8.1f} MB')
    print(f'total per pass {sum(size.values()) / 1e6:.1f} MB,', f'{sum(m.t[n][1][0] * m.t[n][1][1] for *_, n in m.order()) / 1e9:.3f} G weights')
