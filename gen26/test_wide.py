"""Bit-exactness of the wide kernel against the scalar IQ2 dot on real 70B rows."""
import numpy as np
from wide_tools import kernel, tensors, random_q8, Prepared, reference


def main():
    lib = kernel()
    names = ['blk.13.ffn_up.weight', 'blk.13.ffn_down.weight', 'blk.40.attn_q.weight', 'blk.40.attn_k.weight']
    mats = tensors(names)
    checked = 0
    for name in names:
        w = np.ascontiguousarray(mats[name][:203])  # odd row count exercises partial tiles
        n = w.shape[1] // 66 * 256
        for cols in (1, 2, 3, 7, 8, 13, 32, 64):
            q = random_q8(cols, n, seed=cols * 7 + n)
            ref = reference(lib, w, q)
            alt = reference(lib, w, q, mode=1)
            assert np.array_equal(ref.view('u4'), alt.view('u4')), 'scalar modes disagree'
            prep = Prepared(q)
            y = np.full((cols, w.shape[0]), np.nan, np.float32)
            prep.run(lib, w, y, 0, w.shape[0], w.shape[0])
            bad = ref.view('u4') != y.view('u4')
            if bad.any():
                raise SystemExit(f'MISMATCH {name} cols={cols}: {bad.sum()} values, '
                                 f'max diff {np.nanmax(np.abs(ref - y))}, fixups={int(prep.fixoff[-1])}')
            checked += ref.size
            print(f'{name:24s} n={n:5d} cols={cols:2d} bit-exact, -128 fixups={int(prep.fixoff[-1])}', flush=True)
    print(f'PASS {checked} outputs bit-identical to scalar dot::<14>')


if __name__ == '__main__':
    main()
