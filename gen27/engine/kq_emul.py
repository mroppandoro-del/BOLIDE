"""Emulates kq.cu statement by statement in NumPy (32-bit words, dp4a, dp2a) and compares with scalar.vec_dot.
Checks the plane layout and all bit manipulation without a compiler or a GPU:  python kq_emul.py"""
import numpy as np
from planes import KT, PLANE, to_planes
from scalar import fma32, quant_q8k, random_blocks, vec_dot

M = 0xFFFFFFFF


def sb(v): return ((np.uint32(v) >> np.array([0, 8, 16, 24], np.uint32)) & 0xFF).astype(np.uint8).view(np.int8).astype(int)
def dot4(a, b): return int((sb(a) * sb(b)).sum())
def h16(v): v = int(v); return [((v & 0xFFFF) ^ 0x8000) - 0x8000, ((v >> 16) ^ 0x8000) - 0x8000]
def dot2u(a, b): h = h16(a); return h[0] * (int(b) & 255) + h[1] * ((int(b) >> 8) & 255)
def dot2s(a, b): h, s = h16(a), sb(b); return h[0] * int(s[0]) + h[1] * int(s[1])
def pack(a, b): return (int(a) & 0xFFFF) | ((int(b) & 0xFFFF) << 16)


def activations(x):
    """What q8_rows27 writes for one column: xa words, xs records, xm records."""
    d, q, bs = quant_q8k(x); nb = d.size
    words = np.ascontiguousarray(q).view(np.uint32).reshape(nb, 8, 8)               # [b][g][k]
    xa = words.transpose(0, 2, 1)                                                   # [b][k][g]
    S = bs[:, 0::2] + bs[:, 1::2]
    xs = [[(pack(bs[b, 2 * k], bs[b, 2 * k + 1]), pack(S[b, 2 * (k & 3)], S[b, 2 * (k & 3) + 1]), d[b]) for k in range(8)] for b in range(nb)]
    xm = [[pack(S[b, 2 * m], S[b, 2 * m + 1]) for m in range(4)] for b in range(nb)]
    return xa, xs, xm


def kf(kind, ref, planes, R, row, nb, act):
    xa, xs, xm = act; T = KT[kind]; nblk = R * nb; XB = {12: 0, 13: 32, 14: 64}[T]
    u = lambda lo, n: planes[lo:lo + n].copy()
    QP = u(0, nblk * 128).view(np.uint32).reshape(nblk, 8, 4); XP = u(nblk * 128, nblk * XB).view(np.uint32)
    HP = u(nblk * (128 + XB), nblk * 16).view(np.uint32).reshape(nblk, 4)
    lane, sums = [], []
    for k in range(8):
        half, acc, accm = k >> 2, np.float32(0), np.float32(0)
        for b in range(nb):
            blk = row * nb + b; qw = [int(v) for v in QP[blk, k]]; hv = [int(v) for v in HP[blk]]; q, sc = [], []
            if T == 14:
                xh = [int(v) for v in XP[(blk * 8 + k) * 2:][:2]]
                dd = u(nblk * (128 + XB + 16) + 4 * blk, 4).view(np.float32)[0]
                for g in range(8):
                    n, j = g >> 2, g & 3
                    v = ((qw[2 * n + (j & 1)] >> (4 * (j >> 1))) & 0x0F0F0F0F) | (((xh[n] >> (2 * j)) & 0x03030303) << 4)
                    if ref == 'old': v ^= 0x20202020; v = (v + (v & 0x20202020) * 6) & M
                    i = 2 * g + half; q.append(v); sc.append(int(sb(hv[i >> 2])[i & 3]))
                mp = hv[k >> 1] >> (16 * (k & 1))
            else:
                dd, dm = (np.array([hv[0]], np.uint32).view(np.float16).astype(np.float32))
                s0, s1, s2 = hv[1:]
                scw = [s0 & 0x3F3F3F3F, (s2 & 0x0F0F0F0F) | ((s0 >> 2) & 0x30303030)]
                mnw = [s1 & 0x3F3F3F3F, ((s2 >> 4) & 0x0F0F0F0F) | ((s1 >> 2) & 0x30303030)]
                for g in range(8):
                    v = (qw[g >> 1] >> (4 * (g & 1))) & 0x0F0F0F0F
                    if T == 13: v |= ((int(XP[blk * 8 + k]) >> g) & 0x01010101) << 4
                    q.append(v); sc.append((scw[g >> 2] >> (8 * (g & 3))) & 0xFF)
            A, B, yd = xs[b][k]
            s = sum(dot4(q[g], xa[b, k, g]) * sc[g] for g in range(8))
            if T == 14 and ref == 'new': s -= 32 * dot2s(A, mp & M)
            assert -2**31 <= s < 2**31
            acc = fma32(yd * dd, np.float32(s), acc)
            if T == 12 and k < 4:
                accm = fma32(-yd * dm, np.float32(dot2u(B, mnw[(k & 3) >> 1] >> (16 * (k & 1)))), accm)
            if T == 13 and k == 0:
                m = xm[b]; tot = dot2u(m[0], mnw[0]) + dot2u(m[1], mnw[0] >> 16) + dot2u(m[2], mnw[1]) + dot2u(m[3], mnw[1] >> 16)
                dn = -yd * dm
                accm = np.float32(accm + np.float32(dn * np.float32(tot))) if ref == 'old' else fma32(dn, np.float32(tot), accm)
        lane.append(np.float32(acc)); sums.append(np.float32(accm))
    for x in (4, 2, 1): lane = [np.float32(lane[k] + lane[k ^ x]) for k in range(8)]
    if T == 14: return lane[0]
    if T == 12:
        for x in (2, 1): sums = [np.float32(sums[k] + sums[k ^ x]) for k in range(8)]
    return np.float32(lane[0] + sums[0])


if __name__ == '__main__':
    rng, bad = np.random.default_rng(7), 0
    R, nb = 3, 3
    for kind in KT:
        for ref in ('old', 'new'):
            raw = random_blocks(kind, R * nb, rng); pl = to_planes(kind, raw.reshape(R, -1)); assert pl.size == R * nb * PLANE[kind]
            same = 0
            for t in range(4):
                x = (rng.normal(size=nb * 256) * 3).astype(np.float32); act = activations(x)
                for r in range(R):
                    want = np.float32(vec_dot(kind, raw.reshape(R, nb, -1)[r], quant_q8k(x), ref))
                    same += np.float32(kf(kind, ref, pl, R, r, nb, act)).tobytes() == want.tobytes()
            bad += same != 4 * R
            print(kind, ref, f'{same}/{4 * R} bit-exact', flush=True)
    raise SystemExit(bad)
