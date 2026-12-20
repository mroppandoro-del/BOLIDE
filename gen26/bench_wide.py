"""Cost of one verification pass versus width, on full real 70B projection matrices.

Compares the scalar single-column path (what each replayed token pays today),
the Gen 25 short-batch kernel (bank path, widths 2..7) and the Gen 26 wide kernel.
Every timed output is checked bit-for-bit against the scalar reference.
"""
import argparse, json, statistics, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from wide_tools import kernel, tensors, random_q8, Prepared, reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--cols', type=int, nargs='+', default=[1, 2, 4, 7, 8, 16, 32, 64])
    ap.add_argument('--layer', type=int, default=13)
    a = ap.parse_args()
    lib = kernel()
    names = [f'blk.{a.layer}.ffn_up.weight', f'blk.{a.layer}.ffn_down.weight']
    mats = {k: np.ascontiguousarray(v) for k, v in tensors(names).items()}
    pool = ThreadPoolExecutor(a.threads)

    def split(rows):
        step = -(-rows // a.threads)
        step = -(-step // 4) * 4
        return [(lo, min(rows, lo + step)) for lo in range(0, rows, step)]

    for name, w in mats.items():
        rows, n = w.shape[0], w.shape[1] // 66 * 256
        parts = split(rows)
        for cols in a.cols:
            q = random_q8(cols, n, seed=cols + 1000, extremes=False)
            ref = reference(lib, w, q)
            prep = Prepared(q)
            qcol = np.ascontiguousarray(q)                      # [col][b][292]
            y = np.empty((cols, rows), np.float32)

            def scalar():
                def job(lo, hi):
                    for col in range(cols):
                        lib.bench_rows(14, None, n, hi - lo, w.ctypes.data + lo * w.strides[0],
                                       qcol[col].ctypes.data, y[col].ctypes.data + 4 * lo)
                for f in [pool.submit(job, lo, hi) for lo, hi in parts]: f.result()

            def short():
                def job(lo, hi):
                    lib.batch_rows(0, n, hi - lo, w.ctypes.data + lo * w.strides[0], qcol.ctypes.data,
                                   y.ctypes.data + 4 * lo, rows, cols, 292, qcol.strides[0])
                for f in [pool.submit(job, lo, hi) for lo, hi in parts]: f.result()

            def wide():
                for f in [pool.submit(prep.run, lib, w, y, lo, hi, rows) for lo, hi in parts]: f.result()

            kinds = {'scalar': scalar, 'wide': wide}
            if cols < 8: kinds['gen25_short'] = short
            times = {k: [] for k in kinds}
            for i in range(a.rounds + 1):
                for k in np.random.default_rng(i).permutation(list(kinds)).tolist():
                    y.fill(np.nan)
                    t = time.perf_counter(); kinds[k](); dt = time.perf_counter() - t
                    if not np.array_equal(y.view('u4'), ref.view('u4')):
                        raise SystemExit(f'{k} not bit-exact at {name} cols={cols}')
                    if i: times[k].append(dt)
            ms = {k: round(statistics.median(v) * 1e3, 3) for k, v in times.items()}
            print(json.dumps(dict(matrix=name, rows=rows, n=n, cols=cols, threads=a.threads, pass_ms=ms,
                                  ms_per_col={k: round(v / cols, 3) for k, v in ms.items()},
                                  weight_gbps_wide=round(w.nbytes / ms['wide'] / 1e6, 2),
                                  speedup_vs_scalar=round(ms['scalar'] / ms['wide'], 2),
                                  bit_exact=True, rounds=a.rounds)), flush=True)


if __name__ == '__main__':
    main()
