"""Third worker: the integrated Intel UHD 630 computes IQ2_XXS rows exactly through OpenCL (ctypes, no SDK).

Exactness without integer dot instructions: every partial value of the GGML lane contract is an integer below
2^24 (|w| <= 43, |a| <= 127, 4-term sums, scale <= 31, 8 groups), so f32 products and FMAs reproduce the integer
lanes exactly; the float stage then follows the same order as the CUDA kernels:
    acc_k = fma((float)lane_k, dx*dy, acc_k) per block; ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)); * 0.125.
The iGPU reads weights straight from host RAM (shared with the CPU), so it adds compute without PCIe traffic.
Measured (test_igpu.py): bit-exact, but 0.13 to 0.27 GB/s at 9 columns, and it slows the CPU share 5-10% through the
shared power budget, so the engine does not use it.
"""
import ctypes as c
import numpy as np

cl = c.CDLL('OpenCL.dll')
V = c.c_void_p
for fn, res in (('clCreateContext', V), ('clCreateCommandQueue', V), ('clCreateProgramWithSource', V), ('clCreateKernel', V),
                ('clCreateBuffer', V)):
    getattr(cl, fn).restype = res

SRC = r'''
#pragma OPENCL FP_CONTRACT OFF
// 8 work-items (lane k = bytes 4k..4k+3 of every 32-weight group) per row, one subgroup of 8 per row;
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void iq2rows(__global const uchar* w, int nb, int rows, __global const float* af, __global const float* dy,
                      __constant char* grid, __constant uchar* ksign, __global float* y, int ld) {
    const int k = get_sub_group_local_id();
    const int r = get_global_id(0) >> 3;
    const int rr = min(r, rows - 1);
    const int ix = k >> 1, hf = k & 1;
    float acc[NC];
    for (int c = 0; c < NC; c++) acc[c] = 0.f;
    for (int b = 0; b < nb; b++) {
        __global const uchar* x = w + ((size_t)rr * nb + b) * 66;
        const float dx = vload_half(0, (__global const half*)x);
        float sf[NC];
        for (int c = 0; c < NC; c++) sf[c] = 0.f;
        for (int j = 0; j < 8; j++) {
            __global const uchar* g = x + 2 + 8 * j;
            const uint aux = (uint)g[4] | ((uint)g[5] << 8) | ((uint)g[6] << 16) | ((uint)g[7] << 24);
            const float sc = (float)(2 * (aux >> 28) + 1);
            __constant char* gr = grid + 8 * g[ix] + 4 * hf;
            const uint sg = ksign[(aux >> (7 * ix)) & 127] >> (4 * hf);
            const float w0 = (float)(sg & 1 ? -gr[0] : gr[0]), w1 = (float)(sg & 2 ? -gr[1] : gr[1]);
            const float w2 = (float)(sg & 4 ? -gr[2] : gr[2]), w3 = (float)(sg & 8 ? -gr[3] : gr[3]);
            const int base = b * 256 + 32 * j + 4 * k;
            for (int c = 0; c < NC; c++) {
                const float4 a = vload4(0, af + (size_t)c * nb * 256 + base);
                float p = w0 * a.x; p = p + w1 * a.y; p = p + w2 * a.z; p = p + w3 * a.w;
                sf[c] = fma(sc, p, sf[c]);
            }
        }
        for (int c = 0; c < NC; c++) acc[c] = fma(sf[c], dx * dy[c * nb + b], acc[c]);
    }
    for (int c = 0; c < NC; c++) {
        float v = acc[c];
        v = v + intel_sub_group_shuffle_xor(v, 4);
        v = v + intel_sub_group_shuffle_xor(v, 2);
        v = v + intel_sub_group_shuffle_xor(v, 1);
        if (k == 0 && r < rows) y[r + (size_t)ld * c] = v * 0.125f;
    }
}
'''


def chk(e, what=''):
    if e != 0: raise RuntimeError(f'OpenCL error {e} {what}')


class IGpu:
    def __init__(self):
        n = c.c_uint(); chk(cl.clGetPlatformIDs(0, None, c.byref(n)))
        plats = (V * n.value)(); chk(cl.clGetPlatformIDs(n.value, plats, None))
        self.dev = None
        for p in plats:
            buf = c.create_string_buffer(256); cl.clGetPlatformInfo(V(p), 0x0902, 256, buf, None)
            if b'Intel' in buf.value:
                d = V(); chk(cl.clGetDeviceIDs(V(p), 4, 1, c.byref(d), None)); self.dev = d   # CL_DEVICE_TYPE_GPU
        if self.dev is None: raise RuntimeError('no Intel OpenCL GPU')
        err = c.c_int()
        self.ctx = V(cl.clCreateContext(None, 1, c.byref(self.dev), None, None, c.byref(err))); chk(err.value, 'context')
        self.q = V(cl.clCreateCommandQueue(self.ctx, self.dev, 0, c.byref(err))); chk(err.value, 'queue')
        self.progs, self.kern = {}, {}
        from gguf.quants import IQ2_XXS
        IQ2_XXS.init_grid()
        grid = np.ascontiguousarray(IQ2_XXS.grid.astype(np.int8).reshape(256, 8))
        ks = np.frombuffer(IQ2_XXS.ksigns, dtype=np.uint8).copy()
        self.grid = self.buffer(grid, copy=True); self.ksign = self.buffer(ks, copy=True)
        self._keep = []

    def kernel(self, nc):
        if nc not in self.kern:
            src = c.c_char_p(SRC.encode()); err = c.c_int()
            prog = V(cl.clCreateProgramWithSource(self.ctx, 1, c.byref(src), None, c.byref(err))); chk(err.value)
            opts = f'-DNC={nc} -cl-std=CL2.0'.encode()
            if cl.clBuildProgram(prog, 1, c.byref(self.dev), opts, None, None):
                sz = c.c_size_t(); cl.clGetProgramBuildInfo(prog, self.dev, 0x1183, 0, None, c.byref(sz))
                log = c.create_string_buffer(sz.value); cl.clGetProgramBuildInfo(prog, self.dev, 0x1183, sz.value, log, None)
                raise RuntimeError(log.value.decode(errors='ignore'))
            k = V(cl.clCreateKernel(prog, b'iq2rows', c.byref(err))); chk(err.value)
            self.progs[nc] = prog; self.kern[nc] = k
        return self.kern[nc]

    def buffer(self, arr=None, nbytes=None, copy=False, use_host=False):
        err = c.c_int()
        if arr is not None:
            flags = 32 if copy else (8 if use_host else 0)          # COPY_HOST_PTR / USE_HOST_PTR
            b = V(cl.clCreateBuffer(self.ctx, flags | 1, c.c_size_t(arr.nbytes), V(arr.ctypes.data), c.byref(err)))
        else:
            b = V(cl.clCreateBuffer(self.ctx, 1 | 16, c.c_size_t(nbytes), None, c.byref(err)))   # ALLOC_HOST_PTR
        chk(err.value, 'buffer'); return b

    def write(self, buf, arr, blocking=True):
        chk(cl.clEnqueueWriteBuffer(self.q, buf, int(blocking), c.c_size_t(0), c.c_size_t(arr.nbytes), V(arr.ctypes.data), 0, None, None))

    def read(self, buf, arr):
        chk(cl.clEnqueueReadBuffer(self.q, buf, 1, c.c_size_t(0), c.c_size_t(arr.nbytes), V(arr.ctypes.data), 0, None, None))

    def run(self, wbuf, nb, rows, abuf, dbuf, ybuf, ld, nc, local=64):
        k = self.kernel(nc)
        args = [(c.sizeof(V), c.byref(wbuf)), (4, c.byref(c.c_int(nb))), (4, c.byref(c.c_int(rows))), (c.sizeof(V), c.byref(abuf)),
                (c.sizeof(V), c.byref(dbuf)), (c.sizeof(V), c.byref(self.grid)), (c.sizeof(V), c.byref(self.ksign)),
                (c.sizeof(V), c.byref(ybuf)), (4, c.byref(c.c_int(ld)))]
        self._keep = args
        for i, (sz, p) in enumerate(args): chk(cl.clSetKernelArg(k, i, c.c_size_t(sz), p), f'arg {i}')
        gs = (c.c_size_t * 1)(-(-rows * 8 // local) * local); ls = (c.c_size_t * 1)(local)
        chk(cl.clEnqueueNDRangeKernel(self.q, k, 1, None, gs, ls, 0, None, None), 'ndrange')

    def finish(self):
        chk(cl.clFinish(self.q))
