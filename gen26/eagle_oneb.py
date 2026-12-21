"""The 1B draft's greedy next-token choice at every position of the collected documents (baseline for
eagle_train.py): results/eagle/oneb_<shard>.npy, aligned with the shard's tokens."""
import glob, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'gen23'), str(HERE.parent / '.deps')]
from gpu_draft import GpuDraft
d = GpuDraft(Path.home() / 'Downloads/draft1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf')
for f in sorted(glob.glob(str(HERE / 'results/eagle/shard_*.npz'))):
    toks = [int(t) for t in np.load(f)['tokens']]
    out = np.zeros(len(toks), np.int32)
    for c0 in range(0, len(toks), 16):
        c1 = min(len(toks), c0 + 16)
        lg = d.forward_nodes(toks[c0:c1], list(range(c0, c1)), list(range(c0, c1)), [np.arange(i + 1) for i in range(c0, c1)])
        out[c0:c1] = np.argmax(lg, axis=1)
    np.save(HERE / f'results/eagle/oneb_{Path(f).stem}.npy', out)
    print(Path(f).stem, len(toks), flush=True)
