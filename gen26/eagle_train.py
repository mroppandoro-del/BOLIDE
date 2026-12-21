"""Train a feature-level draft head on 70B hidden states (research pilot, CPU PyTorch).

Example t: input (h_t, x_{t+1}) -> target y_{t+1}, the 70B's greedy choice after x_{t+1}.
h_t is the 70B's normed final hidden state at t; x_{t+1} is embedded with the 1B draft's token embedding.
Head: h' = h_t + W3 silu(W2 [W1 h_t ; e(x_{t+1})]); logits = W_out[V] h' with the 70B's own output rows for a
vocabulary subset V (frequency-ranked on the training split only). Loss: cross-entropy on y_{t+1} plus a
small feature term ||h' - h_{t+1}||^2.

Evaluation on held-out documents: head top-1 accuracy on y_{t+1}, and the 1B draft's accuracy on the same
positions (1B given x_0..x_{t+1}), from results/eagle/oneb_*.npy when present.

usage: python gen26/eagle_train.py [--vocab 32768] [--epochs 4]
"""
import argparse, glob, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'gen23'), str(HERE.parent / '.deps')]
DRAFT = Path.home() / 'Downloads/draft1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf'
MODEL = HERE.parent / '.deps/70b/Llama-3.3-70B-Instruct-IQ2_XXS.gguf'


def load_shards():
    S = []
    for f in sorted(glob.glob(str(HERE / 'results/eagle/shard_*.npz'))):
        z = np.load(f); S.append((Path(f).stem, z['tokens'], z['argmax'], z['h']))
    return S


def rows(path, name, ids):
    """Dequantized rows `ids` of a GGUF tensor (f32)."""
    from gguf import GGUFReader, GGMLQuantizationType
    from gguf.quants import dequantize
    r = GGUFReader(str(path)); t = next(t for t in r.tensors if t.name == name)
    data = np.asarray(t.data)
    return dequantize(data[np.asarray(ids)], GGMLQuantizationType[t.tensor_type.name]).reshape(len(ids), -1).astype(np.float32)


class Head(torch.nn.Module):
    def __init__(self, d=8192, de=2048, dp=1024, dh=2048):
        super().__init__()
        self.p = torch.nn.Linear(d, dp, bias=False)
        self.f1 = torch.nn.Linear(dp + de, dh)
        self.f2 = torch.nn.Linear(dh, d, bias=False)
        torch.nn.init.zeros_(self.f2.weight)

    def forward(self, h, e):
        return h + self.f2(torch.nn.functional.silu(self.f1(torch.cat([self.p(h), e], -1))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vocab', type=int, default=32768)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--holdout', type=int, default=2, help='last N shards held out')
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    torch.set_num_threads(16)
    S = load_shards(); tr, te = S[:-a.holdout], S[-a.holdout:]
    print('shards', len(tr), 'train', len(te), 'held out', sum(len(s[1]) for s in tr), 'train tokens', flush=True)
    # vocabulary subset: most frequent 70B choices and text tokens in the training split, then by id
    cnt = np.bincount(np.concatenate([np.concatenate([s[1], s[2]]) for s in tr]), minlength=128256)
    order = np.lexsort((np.arange(128256), -cnt)); V = np.sort(order[:a.vocab])
    remap = np.full(128256, -1, np.int64); remap[V] = np.arange(len(V))
    t0 = time.perf_counter()
    Wv = torch.from_numpy(rows(MODEL, 'output.weight', V))                     # [V, 8192] 70B output rows
    need = np.unique(np.concatenate([s[1] for s in S]))
    E = np.zeros((128256, 2048), np.float32); E[need] = rows(DRAFT, 'token_embd.weight', need)
    E = torch.from_numpy(E)
    print('weights loaded %.0f s' % (time.perf_counter() - t0), flush=True)

    def examples(shards):
        X, H, H1, Y = [], [], [], []
        for _, tok, am, h in shards:
            n = len(tok)
            X.append(tok[1:n]); H.append(h[:n - 1]); H1.append(h[1:n]); Y.append(am[1:n])
        return (torch.from_numpy(np.concatenate(X)).long(), torch.from_numpy(np.concatenate(H).astype(np.float32)),
                torch.from_numpy(np.concatenate(H1).astype(np.float32)), torch.from_numpy(np.concatenate(Y)).long())
    Xtr, Htr, H1tr, Ytr = examples(tr); Xte, Hte, H1te, Yte = examples(te)
    head = Head(); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.0)
    Ytr_v = torch.from_numpy(remap[Ytr.numpy()]); Yte_v = torch.from_numpy(remap[Yte.numpy()])

    def evaluate():
        head.eval(); hit = 0; base = 0
        with torch.no_grad():
            for i in range(0, len(Xte), 512):
                hp = head(Hte[i:i + 512], E[Xte[i:i + 512]])
                pred = (hp @ Wv.T).argmax(-1)
                hit += (pred == Yte_v[i:i + 512]).sum().item()
                base += ((Hte[i:i + 512] @ Wv.T).argmax(-1) == Yte_v[i:i + 512]).sum().item()   # no head: reuse h_t
        head.train(); return hit / len(Xte), base / len(Xte)
    print('held-out top-1 before training %.3f (reusing h_t: %.3f); in-vocab targets %.3f' % (*evaluate(), (Yte_v >= 0).float().mean().item()), flush=True)
    B = 256
    for ep in range(a.epochs):
        perm = torch.randperm(len(Xtr)); t0 = time.perf_counter(); tot = 0.0
        for i in range(0, len(perm), B):
            idx = perm[i:i + B]; y = Ytr_v[idx]; keep = y >= 0
            hp = head(Htr[idx], E[Xtr[idx]])
            loss = torch.nn.functional.cross_entropy((hp @ Wv.T)[keep], y[keep]) + 0.1 * ((hp - H1tr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        acc, _ = evaluate()
        print(f'epoch {ep} loss {tot / (len(perm) / B):.3f} held-out top-1 {acc:.3f} ({time.perf_counter() - t0:.0f} s)', flush=True)
    oneb = [np.load(HERE / f'results/eagle/oneb_{s[0]}.npy') for s in te if (HERE / f'results/eagle/oneb_{s[0]}.npy').exists()]
    if len(oneb) == len(te):
        ob = torch.from_numpy(np.concatenate([o[1:] for o in oneb])).long()
        print('1B draft top-1 on the same positions %.3f' % (ob == Yte).float().mean().item(), flush=True)
    torch.save({'head': head.state_dict(), 'V': V}, HERE / 'results/eagle/head.pt')
