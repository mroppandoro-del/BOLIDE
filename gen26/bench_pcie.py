"""PCIe host->GPU bandwidth: copy engine (chunk size, 1 vs 2 streams) and SM reads of mapped pinned memory."""
import time, ctypes as c
import numpy as np
import engine
from gpu_wide import rt, check, dmalloc, P, S
from glue import Glue
total = 1 << 30
h = P(); check(rt.cudaHostAlloc(c.byref(h), S(total), 2))
dh = P(); check(rt.cudaHostGetDevicePointer(c.byref(dh), h, 0))
d = dmalloc(total)
st = [P(), P()]
for s in st: check(rt.cudaStreamCreate(c.byref(s)))
for chunk_mb in (4, 16, 64):
    for ns in (1, 2):
        ch = chunk_mb << 20
        best = 0
        for rep in range(3):
            check(rt.cudaDeviceSynchronize()); t0 = time.perf_counter()
            for i, o in enumerate(range(0, total, ch)):
                check(rt.cudaMemcpyAsync(P(d.value + o), P(h.value + o), S(ch), 1, st[i % ns]))
            check(rt.cudaDeviceSynchronize()); best = max(best, total / (time.perf_counter() - t0) / 1e9)
        print(f'copy engine chunk {chunk_mb} MB streams {ns}: {best:.2f} GB/s', flush=True)
g = Glue()
for blocks in (64, 256, 1024):
    best = 0
    for rep in range(3):
        check(rt.cudaDeviceSynchronize()); t0 = time.perf_counter()
        g.launch('copy_bytes', blocks, 256, [d, dh, c.c_longlong(total)])
        check(rt.cudaDeviceSynchronize()); best = max(best, total / (time.perf_counter() - t0) / 1e9)
    print(f'SM zero-copy read, {blocks} CTAs: {best:.2f} GB/s', flush=True)
# both at once: copy engine on half, SMs on the other half
half = total // 2
check(rt.cudaDeviceSynchronize()); t0 = time.perf_counter()
for o in range(0, half, 16 << 20): check(rt.cudaMemcpyAsync(P(d.value + o), P(h.value + o), S(16 << 20), 1, st[0]))
g.launch('copy_bytes', 1024, 256, [P(d.value + half), P(dh.value + half), c.c_longlong(half)], st[1])
check(rt.cudaDeviceSynchronize()); print(f'copy engine + SM reads together: {total / (time.perf_counter() - t0) / 1e9:.2f} GB/s', flush=True)
