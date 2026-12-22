"""GGUF K-quant rows -> the lane-major planes of kq.cu (same information, regrouped so one thread reads its weights
with one 128-bit load). The conversion runs once at load time in NumPy."""
import numpy as np

RAW = {'Q4_K': 144, 'Q5_K': 176, 'Q6_K': 210}
PLANE = {'Q4_K': 144, 'Q5_K': 176, 'Q6_K': 212}         # bytes per 256 weights in VRAM
KT = {'Q4_K': 12, 'Q5_K': 13, 'Q6_K': 14}


def to_planes(kind, raw, out=None):
    """raw [rows, nb*RAW] u8 -> flat u8 [rows*nb*PLANE]: QP, XP, HP, DP back to back. `out` may be pinned memory."""
    x = np.asarray(raw).reshape(-1, RAW[kind]); n = x.shape[0]
    if out is None: out = np.empty(n * PLANE[kind], np.uint8)
    lanes = lambda a, words: a.reshape(n, words, 8, 4).transpose(0, 2, 1, 3)       # [blk][word][lane][4] -> [blk][lane][word][4]
    o = 0
    def put(a):
        nonlocal o
        out[o:o + a.size] = np.ascontiguousarray(a).reshape(-1); o += a.size
    if kind == 'Q4_K': put(lanes(x[:, 16:], 4)); put(x[:, :16])
    elif kind == 'Q5_K': put(lanes(x[:, 48:], 4)); put(lanes(x[:, 16:48], 1)); put(x[:, :16])
    elif kind == 'Q6_K':
        put(lanes(x[:, :128], 4)); put(lanes(x[:, 128:192], 2)); put(x[:, 192:208])
        put(np.ascontiguousarray(x[:, 208:210]).view(np.float16).astype(np.float32).view(np.uint8))
    else: raise KeyError(kind)
    assert o == n * PLANE[kind]
    return out
