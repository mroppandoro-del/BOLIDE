// BOLIDE Gen 26: wide exact IQ2_XXS x Q8_K projection on CUDA.
//
// Exactness contract (same as the CPU scalar dot::<M> and stock GGML AVX2):
//   lane k (0..7) of a 256-value block = sum over groups j of scale_j * dot4(w[j][4k..4k+3], a[j][4k..4k+3])
//   acc_k = fma(float(lane_k), dx*dy, acc_k) over blocks in order
//   result = ((acc0+acc4)+(acc2+acc6)) + ((acc1+acc5)+(acc3+acc7)), then * 0.125
// Integer stages are exact in any order. The float stages above use the same
// operations and order, with round-to-nearest intrinsics and --fmad=false.
//
// Tiling: 256 threads = 32 slots x 8 lanes. A block computes TR = 8*MR rows by
// TC = 4*MC columns. Each 256-value weight block is decoded once into shared
// memory per tile and reused across TC columns; each thread keeps an MR x MC
// micro-tile of integer and float accumulators for its lane k.
typedef unsigned char u8;
typedef unsigned short u16;

__device__ __forceinline__ int dot4(int a, int b) {
    int r;
    asm("dp4a.s32.s32 %0,%1,%2,0;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float fp16(u16 h) {
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(h));
    return v;
}
// Signed weights for bytes 4k..4k+3 of one 8-weight-pair group (k in 0..7).
__device__ __forceinline__ int decode4(const u8 *p, int k, const int *lut, unsigned s) {
    int ix = k >> 1, idx = p[ix], b = (s >> (7 * ix)) & 127;
    int m = __ldg(lut + 2 * idx + (k & 1));
    int mask = __ldg(lut + 512 + 2 * b + (k & 1));
    return __vsub4(m ^ mask, mask);
}

#define PAD 72   // ints per decoded row: rows r*8+rs map to distinct banks within a warp

template <int MR, int MC>
__device__ void wide(const u8 *__restrict__ w, const u8 *__restrict__ x, float *__restrict__ y,
                     const int *__restrict__ lut, int n, int nr, int cols) {
    constexpr int TR = 8 * MR, TC = 4 * MC;
    __shared__ int sw[TR * PAD];
    __shared__ int ssc[TR * 8];
    __shared__ float sdx[TR];
    __shared__ int sa[TC * 64];
    __shared__ float sdy[TC];
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot & 7, cs = slot >> 3;
    const int nb = n / 256;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;

    for (int b = 0; b < nb; b++) {
        // Decode TR rows of this block: TR*64 ints.
        for (int i = tid; i < TR * 64; i += 256) {
            int rl = i >> 6, rem = i & 63, j = rem >> 3, kk = rem & 7;
            int row = row0 + rl;
            int v = 0, sc = 0;
            float dx = 0.f;
            if (row < nr) {
                const u8 *blk = w + ((size_t)row * nb + b) * 66;
                const u8 *p = blk + 2 + j * 8;
                unsigned s = ((const u16 *)p)[2] | (((unsigned)((const u16 *)p)[3]) << 16);
                v = decode4(p, kk, lut, s);
                sc = 2 * (s >> 28) + 1;
                dx = fp16(*(const u16 *)blk);
            }
            sw[rl * PAD + rem] = v;
            if (kk == 0) ssc[rl * 8 + j] = sc;
            if (rem == 0) sdx[rl] = dx;
        }
        // Stage TC columns of activations for this block.
        for (int i = tid; i < TC * 64; i += 256) {
            int cl = i >> 6, rem = i & 63, col = col0 + cl;
            const u8 *q = x + ((size_t)col * nb + b) * 292;
            sa[i] = col < cols ? __ldg((const int *)(q + 4) + rem) : 0;
            if (rem == 0) sdy[cl] = col < cols ? __ldg((const float *)q) : 0.f;
        }
        __syncthreads();
        int isum[MR][MC];
#pragma unroll
        for (int r = 0; r < MR; r++)
#pragma unroll
            for (int c = 0; c < MC; c++) isum[r][c] = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int wv[MR], kv[MR], av[MC];
#pragma unroll
            for (int r = 0; r < MR; r++) {
                wv[r] = sw[(r * 8 + rs) * PAD + j * 8 + k];
                kv[r] = ssc[(r * 8 + rs) * 8 + j];
            }
#pragma unroll
            for (int c = 0; c < MC; c++) av[c] = sa[(c * 4 + cs) * 64 + j * 8 + k];
#pragma unroll
            for (int r = 0; r < MR; r++)
#pragma unroll
                for (int c = 0; c < MC; c++) isum[r][c] += dot4(wv[r], av[c]) * kv[r];
        }
#pragma unroll
        for (int r = 0; r < MR; r++) {
            float dx = sdx[r * 8 + rs];
#pragma unroll
            for (int c = 0; c < MC; c++)
                facc[r][c] = __fmaf_rn((float)isum[r][c], __fmul_rn(dx, sdy[c * 4 + cs]), facc[r][c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * 8 + rs, col = col0 + c * 4 + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)nr * col] = v * 0.125f;
        }
}

// v2: lane-major shared layout ([row][lane k][12 ints], 8 groups used) so each
// thread fetches its 8 groups with two 128-bit loads, conflict-free per quarter
// warp (stride 12 ints). QB weight blocks are staged per __syncthreads.
template <int MR, int MC, int QB>
__device__ void wide2(const u8 *__restrict__ w, const u8 *__restrict__ x, float *__restrict__ y,
                      const int *__restrict__ lut, int n, int nr, int cols) {
    constexpr int TR = 8 * MR, TC = 4 * MC, LS = 12;
    __shared__ __align__(16) int sw[QB * TR * 8 * LS];
    __shared__ __align__(16) int ssc[QB * TR * 8];
    __shared__ float sdx[QB * TR];
    __shared__ __align__(16) int sa[QB * TC * 8 * LS];
    __shared__ float sdy[QB * TC];
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot & 7, cs = slot >> 3;
    const int nb = n / 256;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;

    for (int b0 = 0; b0 < nb; b0 += QB) {
        for (int i = tid; i < QB * TR * 64; i += 256) {
            int qb = i / (TR * 64), rem2 = i - qb * TR * 64, rl = rem2 >> 6, rem = rem2 & 63, j = rem >> 3, kk = rem & 7;
            int row = row0 + rl, b = b0 + qb;
            int v = 0, sc = 0;
            float dx = 0.f;
            if (row < nr && b < nb) {
                const u8 *blk = w + ((size_t)row * nb + b) * 66;
                const u8 *p = blk + 2 + j * 8;
                unsigned s = ((const u16 *)p)[2] | (((unsigned)((const u16 *)p)[3]) << 16);
                v = decode4(p, kk, lut, s);
                sc = 2 * (s >> 28) + 1;
                dx = fp16(*(const u16 *)blk);
            }
            int base = qb * TR + rl;
            sw[(base * 8 + kk) * LS + j] = v;
            if (kk == 0) ssc[base * 8 + j] = sc;
            if (rem == 0) sdx[base] = dx;
        }
        for (int i = tid; i < QB * TC * 64; i += 256) {
            int qb = i / (TC * 64), rem2 = i - qb * TC * 64, cl = rem2 >> 6, rem = rem2 & 63, j = rem >> 3, kk = rem & 7;
            int col = col0 + cl, b = b0 + qb;
            bool ok = col < cols && b < nb;
            const u8 *q = x + ((size_t)col * nb + b) * 292;
            int base = qb * TC + cl;
            sa[(base * 8 + kk) * LS + j] = ok ? __ldg((const int *)(q + 4) + rem) : 0;
            if (rem == 0) sdy[base] = ok ? __ldg((const float *)q) : 0.f;
        }
        __syncthreads();
#pragma unroll 1
        for (int qb = 0; qb < QB; qb++) {
            int wv[MR][8], kv[MR][8];
#pragma unroll
            for (int r = 0; r < MR; r++) {
                int base = qb * TR + r * 8 + rs;
                const int4 *pw = (const int4 *)(sw + (base * 8 + k) * LS);
                const int4 *pk = (const int4 *)(ssc + base * 8);
                int4 a0 = pw[0], a1 = pw[1], s0 = pk[0], s1 = pk[1];
                wv[r][0] = a0.x; wv[r][1] = a0.y; wv[r][2] = a0.z; wv[r][3] = a0.w;
                wv[r][4] = a1.x; wv[r][5] = a1.y; wv[r][6] = a1.z; wv[r][7] = a1.w;
                kv[r][0] = s0.x; kv[r][1] = s0.y; kv[r][2] = s0.z; kv[r][3] = s0.w;
                kv[r][4] = s1.x; kv[r][5] = s1.y; kv[r][6] = s1.z; kv[r][7] = s1.w;
            }
#pragma unroll
            for (int c = 0; c < MC; c++) {
                int base = qb * TC + c * 4 + cs;
                const int4 *pa = (const int4 *)(sa + (base * 8 + k) * LS);
                int4 a0 = pa[0], a1 = pa[1];
                int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float dy = sdy[base];
#pragma unroll
                for (int r = 0; r < MR; r++) {
                    int s = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) s += dot4(wv[r][j], av[j]) * kv[r][j];
                    facc[r][c] = __fmaf_rn((float)s, __fmul_rn(sdx[qb * TR + r * 8 + rs], dy), facc[r][c]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * 8 + rs, col = col0 + c * 4 + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)nr * col] = v * 0.125f;
        }
}
#define WIDE2(MR, MC, QB) \
    extern "C" __global__ void __launch_bounds__(256) wide2_##MR##_##MC##_##QB(const u8 *w, const u8 *x, float *y, \
        const int *lut, int n, int nr, int cols) { wide2<MR, MC, QB>(w, x, y, lut, n, nr, cols); }
WIDE2(2, 8, 2)
WIDE2(2, 8, 1)
WIDE2(4, 8, 1)
WIDE2(4, 4, 2)
WIDE2(4, 16, 1)
WIDE2(8, 8, 1)
WIDE2(2, 4, 2)

#define WIDE(MR, MC) \
    extern "C" __global__ void __launch_bounds__(256) wide_##MR##_##MC(const u8 *w, const u8 *x, float *y, \
        const int *lut, int n, int nr, int cols) { wide<MR, MC>(w, x, y, lut, n, nr, cols); }
WIDE(4, 8)
WIDE(4, 4)
WIDE(2, 8)
WIDE(4, 2)
WIDE(2, 4)
WIDE(4, 16)
WIDE(8, 8)
WIDE(1, 1)

// ---------------------------------------------------------------------------
// v3: decode once per pass, then a sync-free tiled product.
//
// iq2_decode: IQ2_XXS rows -> lane-major int8 weights.
//   wq[(row*nb + b)*64 + k*8 + j]  = signed weights, bytes 4k..4k+3 of group j (int)
//   ws[(row*nb + b)*8 + j]         = group scale 2*s+1
//   wd[row*nb + b]                 = block scale dx (fp32 from fp16)
// One thread per output int: fully coalesced writes, 66-byte block reads hit L1.
extern "C" __global__ void __launch_bounds__(256) iq2_decode(const u8 *__restrict__ w, int *__restrict__ wq,
        int *__restrict__ ws, float *__restrict__ wd, const int *__restrict__ lut, int blocks) {
    int i = blockIdx.x * 256 + threadIdx.x;      // over blocks*64 ints
    if (i >= blocks * 64) return;
    int blk = i >> 6, rem = i & 63, k = rem >> 3, j = rem & 7;
    const u8 *base = w + (size_t)blk * 66;
    const u8 *p = base + 2 + j * 8;
    unsigned s = ((const u16 *)p)[2] | (((unsigned)((const u16 *)p)[3]) << 16);
    wq[i] = decode4(p, k, lut, s);
    if (k == 0) ws[blk * 8 + j] = 2 * (s >> 28) + 1;
    if (rem == 0) wd[blk] = fp16(*(const u16 *)base);
}

// Activations must be lane-major too: xa[(col*nb + b)*64 + k*8 + j] (int), xd[col*nb + b] = dy.
// Thread = (slot, lane k). Slot owns MR rows (strided by RS) x MC cols (strided by CS).
template <int MR, int MC, int RS>
__device__ void wide3(const int *__restrict__ wq, const int *__restrict__ ws, const float *__restrict__ wd,
                      const int *__restrict__ xa, const float *__restrict__ xd, float *__restrict__ y,
                      int nb, int nr, int cols, int ld) {
    constexpr int CS = 32 / RS, TR = RS * MR, TC = CS * MC;
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    int rows[MR], cl[MC];
#pragma unroll
    for (int r = 0; r < MR; r++) rows[r] = min(row0 + r * RS + rs, nr - 1);
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;
#pragma unroll 1
    for (int b = 0; b < nb; b++) {
        int wv[MR][8], kv[MR][8];
        float dx[MR];
#pragma unroll
        for (int r = 0; r < MR; r++) {
            size_t blk = (size_t)rows[r] * nb + b;
            const int4 *pw = (const int4 *)(wq + blk * 64 + k * 8);
            const int4 *pk = (const int4 *)(ws + blk * 8);
            int4 a0 = __ldg(pw), a1 = __ldg(pw + 1), s0 = __ldg(pk), s1 = __ldg(pk + 1);
            wv[r][0] = a0.x; wv[r][1] = a0.y; wv[r][2] = a0.z; wv[r][3] = a0.w;
            wv[r][4] = a1.x; wv[r][5] = a1.y; wv[r][6] = a1.z; wv[r][7] = a1.w;
            kv[r][0] = s0.x; kv[r][1] = s0.y; kv[r][2] = s0.z; kv[r][3] = s0.w;
            kv[r][4] = s1.x; kv[r][5] = s1.y; kv[r][6] = s1.z; kv[r][7] = s1.w;
            dx[r] = __ldg(wd + blk);
        }
#pragma unroll
        for (int c = 0; c < MC; c++) {
            size_t ab = (size_t)cl[c] * nb + b;
            const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
            int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
            int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float dy = __ldg(xd + ab);
#pragma unroll
            for (int r = 0; r < MR; r++) {
                int s = 0;
#pragma unroll
                for (int j = 0; j < 8; j++) s += dot4(wv[r][j], av[j]) * kv[r][j];
                facc[r][c] = __fmaf_rn((float)s, __fmul_rn(dx[r], dy), facc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = v * 0.125f;
        }
}
#define WIDE3(MR, MC, RS) \
    extern "C" __global__ void __launch_bounds__(256) wide3_##MR##_##MC##_##RS(const int *wq, const int *ws, \
        const float *wd, const int *xa, const float *xd, float *y, int nb, int nr, int cols, int ld) { \
        wide3<MR, MC, RS>(wq, ws, wd, xa, xd, y, nb, nr, cols, ld); }
WIDE3(4, 8, 8)
WIDE3(2, 8, 8)
WIDE3(4, 4, 8)
WIDE3(4, 16, 16)
WIDE3(8, 8, 16)
WIDE3(4, 8, 16)
WIDE3(2, 16, 8)
WIDE3(8, 4, 8)

// ---------------------------------------------------------------------------
// v4: fused decode + product straight from raw IQ2_XXS (no decoded int8 in VRAM).
// Same lanes, scales and float order as v3 (decode4 and the AVX2 reduction).
template <int MR, int MC, int RS>
__device__ void wide4(const u8 *__restrict__ w, const int *__restrict__ xa, const float *__restrict__ xd,
                      float *__restrict__ y, const int *__restrict__ lut, int nb, int nr, int cols, int ld) {
    constexpr int CS = 32 / RS, TR = RS * MR, TC = CS * MC;
    __shared__ int slut[768];
    for (int i = threadIdx.x; i < 768; i += 256) slut[i] = __ldg(lut + i);
    __syncthreads();
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    int rows[MR], cl[MC];
#pragma unroll
    for (int r = 0; r < MR; r++) rows[r] = min(row0 + r * RS + rs, nr - 1);
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;
    const int ix = k >> 1, half = k & 1;
#pragma unroll 1
    for (int b = 0; b < nb; b++) {
        int wv[MR][8], kv[MR][8];
        float dx[MR];
#pragma unroll
        for (int r = 0; r < MR; r++) {
            const u8 *blk = w + ((size_t)rows[r] * nb + b) * 66;
            const u16 *h = (const u16 *)blk;
            dx[r] = fp16(__ldg(h));
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const u16 *g = h + 1 + 4 * j;                       // 8 bytes: 4 grid indices, 32 bits signs+scale
                unsigned s = __ldg(g + 2) | ((unsigned)__ldg(g + 3) << 16);
                int idx = (ix < 2 ? __ldg(g) : __ldg(g + 1));
                idx = (ix & 1) ? (idx >> 8) : (idx & 255);
                int bits = (s >> (7 * ix)) & 127;
                int m = slut[2 * idx + half], mask = slut[512 + 2 * bits + half];
                wv[r][j] = __vsub4(m ^ mask, mask);
                kv[r][j] = 2 * (s >> 28) + 1;
            }
        }
#pragma unroll
        for (int c = 0; c < MC; c++) {
            size_t ab = (size_t)cl[c] * nb + b;
            const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
            int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
            int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float dy = __ldg(xd + ab);
#pragma unroll
            for (int r = 0; r < MR; r++) {
                int s = 0;
#pragma unroll
                for (int j = 0; j < 8; j++) s += dot4(wv[r][j], av[j]) * kv[r][j];
                facc[r][c] = __fmaf_rn((float)s, __fmul_rn(dx[r], dy), facc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = v * 0.125f;
        }
}
#define WIDE4(MR, MC, RS) \
    extern "C" __global__ void __launch_bounds__(256) wide4_##MR##_##MC##_##RS(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide4<MR, MC, RS>(w, xa, xd, y, lut, nb, nr, cols, ld); }
WIDE4(4, 1, 32)
WIDE4(4, 2, 16)
WIDE4(4, 4, 8)
WIDE4(2, 8, 8)
WIDE4(4, 8, 16)
WIDE4(4, 8, 8)
WIDE4(2, 4, 32)
WIDE4(2, 16, 32)
WIDE4(4, 16, 32)
WIDE4(1, 16, 32)
WIDE4(2, 8, 32)
WIDE4(4, 4, 32)

// ---------------------------------------------------------------------------
// v5: v4 with the CTA's raw IQ2 rows staged in shared memory by coalesced 32-bit loads,
// QB blocks per stage (QB*66 bytes per row stays 4-byte aligned for even QB). Decode then reads
// shared memory instead of gathering bytes from global memory. Same exact lanes and float order.
template <int MR, int MC, int RS, int QB>
__device__ void wide5(const u8 *__restrict__ w, const int *__restrict__ xa, const float *__restrict__ xd,
                      float *__restrict__ y, const int *__restrict__ lut, int nb, int nr, int cols, int ld) {
    constexpr int CS = 32 / RS, TR = RS * MR, TC = CS * MC, RW = QB * 66 / 4;   // u32 words per row per stage
    __shared__ int slut[768];
    __shared__ unsigned sraw[TR * RW];
    for (int i = threadIdx.x; i < 768; i += 256) slut[i] = __ldg(lut + i);
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    int cl[MC];
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;
    const int ix = k >> 1, half = k & 1;
    const size_t row_words = (size_t)nb * 66 / 4;
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += QB) {
        __syncthreads();
        for (int i = tid; i < TR * RW; i += 256) {
            int rl = i / RW, wd = i - rl * RW;
            int row = min(row0 + rl, nr - 1);
            sraw[i] = __ldg((const unsigned *)w + (size_t)row * row_words + (size_t)b0 * 66 / 4 + wd);
        }
        __syncthreads();
#pragma unroll 1
        for (int q = 0; q < QB && b0 + q < nb; q++) {
            int wv[MR][8], kv[MR][8];
            float dx[MR];
#pragma unroll
            for (int r = 0; r < MR; r++) {
                const unsigned short *h = (const unsigned short *)(sraw + (r * RS + rs) * RW) + q * 33;
                dx[r] = fp16(h[0]);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const unsigned short *g = h + 1 + 4 * j;
                    unsigned s = g[2] | ((unsigned)g[3] << 16);
                    int idx = (ix < 2 ? g[0] : g[1]);
                    idx = (ix & 1) ? (idx >> 8) : (idx & 255);
                    int bits = (s >> (7 * ix)) & 127;
                    int m = slut[2 * idx + half], mask = slut[512 + 2 * bits + half];
                    wv[r][j] = __vsub4(m ^ mask, mask);
                    kv[r][j] = 2 * (s >> 28) + 1;
                }
            }
            const int b = b0 + q;
#pragma unroll
            for (int c = 0; c < MC; c++) {
                size_t ab = (size_t)cl[c] * nb + b;
                const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
                int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
                int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float dy = __ldg(xd + ab);
#pragma unroll
                for (int r = 0; r < MR; r++) {
                    int s = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) s += dot4(wv[r][j], av[j]) * kv[r][j];
                    facc[r][c] = __fmaf_rn((float)s, __fmul_rn(dx[r], dy), facc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = v * 0.125f;
        }
}
template <int MR, int MC, int RS, int QB, int NOLUT>
__device__ void wide6(const u8 *__restrict__ w, const int *__restrict__ xa, const float *__restrict__ xd,
                      float *__restrict__ y, const int *__restrict__ lut, int nb, int nr, int cols, int ld) {
    constexpr int CS = 32 / RS, TR = RS * MR, TC = CS * MC, RW = QB * 66 / 4;   // u32 words per row per stage
    __shared__ int slut[768];
    __shared__ unsigned sraw[TR * RW];
    for (int i = threadIdx.x; i < 768; i += 256) slut[i] = __ldg(lut + i);
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    int cl[MC];
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float facc[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) facc[r][c] = 0.f;
    const int ix = k >> 1, half = k & 1;
    const size_t row_words = (size_t)nb * 66 / 4;
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += QB) {
        __syncthreads();
        for (int i = tid; i < TR * RW; i += 256) {
            int rl = i / RW, wd = i - rl * RW;
            int row = min(row0 + rl, nr - 1);
            sraw[i] = __ldg((const unsigned *)w + (size_t)row * row_words + (size_t)b0 * 66 / 4 + wd);
        }
        __syncthreads();
#pragma unroll 1
        for (int q = 0; q < QB && b0 + q < nb; q++) {
            int wv[MR][8], kv[MR][8];
            float dx[MR];
#pragma unroll
            for (int r = 0; r < MR; r++) {
                const unsigned short *h = (const unsigned short *)(sraw + (r * RS + rs) * RW) + q * 33;
                dx[r] = fp16(h[0]);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const unsigned short *g = h + 1 + 4 * j;
                    unsigned s = g[2] | ((unsigned)g[3] << 16);
                    int idx = (ix < 2 ? g[0] : g[1]);
                    idx = (ix & 1) ? (idx >> 8) : (idx & 255);
                    int bits = (s >> (7 * ix)) & 127;
                    int m, mask;
                    if (NOLUT == 1) { m = idx * 0x01010101; mask = bits * 0x00010101; }      // timing diagnostic only (wrong values)
                    else if (NOLUT == 2) {        // signs by ALU: ksigns[b] = b | parity(b) << 7, 4 sign bits -> byte masks
                        m = slut[2 * idx + half];
                        unsigned full = bits | ((__popc(bits) & 1) << 7), s4 = (full >> (4 * half)) & 15u;
                        mask = (int)(((s4 * 0x00204081u) & 0x01010101u) * 0xFFu);
                    } else { m = slut[2 * idx + half]; mask = slut[512 + 2 * bits + half]; }
                    wv[r][j] = __vsub4(m ^ mask, mask);
                    kv[r][j] = 2 * (s >> 28) + 1;
                }
            }
            const int b = b0 + q;
#pragma unroll
            for (int c = 0; c < MC; c++) {
                size_t ab = (size_t)cl[c] * nb + b;
                const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
                int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
                int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float dy = __ldg(xd + ab);
#pragma unroll
                for (int r = 0; r < MR; r++) {
                    int s = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) s += dot4(wv[r][j], av[j]) * kv[r][j];
                    facc[r][c] = __fmaf_rn((float)s, __fmul_rn(dx[r], dy), facc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = facc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = v * 0.125f;
        }
}
#define WIDE6N(MR, MC, RS, QB) \
    extern "C" __global__ void __launch_bounds__(256, 2) wide6N_##MR##_##MC##_##RS##_##QB(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide6<MR, MC, RS, QB, 1>(w, xa, xd, y, lut, nb, nr, cols, ld); }
WIDE6N(2, 5, 32, 4)
WIDE6N(2, 9, 32, 4)
WIDE6N(2, 16, 32, 4)
#define WIDE6S(MR, MC, RS, QB) \
    extern "C" __global__ void __launch_bounds__(256, 2) wide6S_##MR##_##MC##_##RS##_##QB(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide6<MR, MC, RS, QB, 2>(w, xa, xd, y, lut, nb, nr, cols, ld); }
// exact production tiles (signs by ALU), every tree width, both shapes chosen by gpu_exec._fused
WIDE6S(4, 4, 32, 2)
WIDE6S(2, 4, 32, 4)
WIDE6S(4, 5, 32, 2)
WIDE6S(2, 5, 32, 4)
WIDE6S(4, 6, 32, 2)
WIDE6S(2, 6, 32, 4)
WIDE6S(4, 7, 32, 2)
WIDE6S(2, 7, 32, 4)
WIDE6S(4, 8, 32, 2)
WIDE6S(2, 8, 32, 4)
WIDE6S(4, 9, 32, 2)
WIDE6S(2, 9, 32, 4)
WIDE6S(4, 10, 32, 2)
WIDE6S(2, 10, 32, 4)
WIDE6S(4, 11, 32, 2)
WIDE6S(2, 11, 32, 4)
WIDE6S(4, 12, 32, 2)
WIDE6S(2, 12, 32, 4)
WIDE6S(4, 13, 32, 2)
WIDE6S(2, 13, 32, 4)
WIDE6S(4, 14, 32, 2)
WIDE6S(2, 14, 32, 4)
WIDE6S(4, 15, 32, 2)
WIDE6S(2, 15, 32, 4)
WIDE6S(4, 16, 32, 2)
WIDE6S(2, 16, 32, 4)
#define WIDE5(MR, MC, RS, QB) \
    extern "C" __global__ void __launch_bounds__(256) wide5_##MR##_##MC##_##RS##_##QB(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide5<MR, MC, RS, QB>(w, xa, xd, y, lut, nb, nr, cols, ld); }
WIDE5(4, 16, 32, 2)
WIDE5(4, 16, 32, 4)
WIDE5(2, 16, 32, 4)
WIDE5(4, 4, 32, 4)
WIDE5(2, 16, 32, 8)
// width-matched tiles: one CTA covers exactly `cols` columns (5..16), no clamped duplicate columns
WIDE5(4, 5, 32, 2)
WIDE5(2, 5, 32, 4)
WIDE5(4, 6, 32, 2)
WIDE5(2, 6, 32, 4)
WIDE5(4, 7, 32, 2)
WIDE5(2, 7, 32, 4)
WIDE5(4, 8, 32, 2)
WIDE5(2, 8, 32, 4)
WIDE5(4, 9, 32, 2)
WIDE5(2, 9, 32, 4)
WIDE5(4, 10, 32, 2)
WIDE5(2, 10, 32, 4)
WIDE5(4, 11, 32, 2)
WIDE5(2, 11, 32, 4)
WIDE5(4, 12, 32, 2)
WIDE5(2, 12, 32, 4)
WIDE5(4, 13, 32, 2)
WIDE5(2, 13, 32, 4)
WIDE5(4, 14, 32, 2)
WIDE5(2, 14, 32, 4)
WIDE5(4, 15, 32, 2)
WIDE5(2, 15, 32, 4)
WIDE5(2, 4, 32, 4)
// occupancy variants: __launch_bounds__(256, 2) caps registers so two CTAs share an SM
#define WIDE5L(MR, MC, RS, QB) \
    extern "C" __global__ void __launch_bounds__(256, 2) wide5L_##MR##_##MC##_##RS##_##QB(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide5<MR, MC, RS, QB>(w, xa, xd, y, lut, nb, nr, cols, ld); }
WIDE5L(4, 9, 32, 2)
WIDE5L(2, 9, 32, 4)
WIDE5L(2, 9, 32, 2)
WIDE5L(4, 13, 32, 2)
WIDE5L(2, 13, 32, 4)
WIDE5(2, 9, 32, 2)
WIDE5(4, 9, 32, 4)
// occupancy-capped tiles for every tree width (bench_tiles.py)
WIDE5L(4, 5, 32, 2)
WIDE5L(2, 5, 32, 4)
WIDE5L(4, 6, 32, 2)
WIDE5L(2, 6, 32, 4)
WIDE5L(4, 7, 32, 2)
WIDE5L(2, 7, 32, 4)
WIDE5L(4, 8, 32, 2)
WIDE5L(2, 8, 32, 4)
WIDE5L(4, 10, 32, 2)
WIDE5L(2, 10, 32, 4)
WIDE5L(4, 11, 32, 2)
WIDE5L(2, 11, 32, 4)
WIDE5L(4, 12, 32, 2)
WIDE5L(2, 12, 32, 4)
WIDE5L(4, 14, 32, 2)
WIDE5L(2, 14, 32, 4)
WIDE5L(4, 15, 32, 2)
WIDE5L(2, 15, 32, 4)
WIDE5L(4, 16, 32, 2)
WIDE5L(2, 16, 32, 4)

// ---------------------------------------------------------------------------
// v7 (wide7): each thread owns two adjacent lanes (2t, 2t+1) of a row, i.e. one full 8-byte IQ2 grid entry per
// 32-weight group: one 64-bit table load and one index/sign decode feed both lanes. Signs come from ALU
// (ksigns[b] = b | parity(b) << 7). Integer lanes, per-block float FMAs and the final reduction order
// ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)) are those of wide5, so results are bit-identical.
template <int MR, int MC, int RS, int QB>
__device__ void wide7(const u8 *__restrict__ w, const int *__restrict__ xa, const float *__restrict__ xd,
                      float *__restrict__ y, const int *__restrict__ lut, int nb, int nr, int cols, int ld) {
    constexpr int CS = 64 / RS, TR = RS * MR, TC = CS * MC, RW = QB * 66 / 4;
    __shared__ uint2 sgrid[256];
    __shared__ unsigned sraw[TR * RW];
    for (int i = threadIdx.x; i < 256; i += 256) sgrid[i] = make_uint2((unsigned)__ldg(lut + 2 * i), (unsigned)__ldg(lut + 2 * i + 1));
    const int tid = threadIdx.x, t = tid & 3, slot = tid >> 2, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * TR, col0 = blockIdx.y * TC;
    int cl[MC];
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float fe[MR][MC], fo[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) { fe[r][c] = 0.f; fo[r][c] = 0.f; }
    const size_t row_words = (size_t)nb * 66 / 4;
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += QB) {
        __syncthreads();
        for (int i = tid; i < TR * RW; i += 256) {
            int rl = i / RW, wd = i - rl * RW;
            int row = min(row0 + rl, nr - 1);
            sraw[i] = __ldg((const unsigned *)w + (size_t)row * row_words + (size_t)b0 * 66 / 4 + wd);
        }
        __syncthreads();
#pragma unroll 1
        for (int q = 0; q < QB && b0 + q < nb; q++) {
            int we[MR][8], wo[MR][8], kv[MR][8];
            float dx[MR];
#pragma unroll
            for (int r = 0; r < MR; r++) {
                const unsigned short *h = (const unsigned short *)(sraw + (r * RS + rs) * RW) + q * 33;
                dx[r] = fp16(h[0]);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const unsigned short *g = h + 1 + 4 * j;
                    unsigned s = g[2] | ((unsigned)g[3] << 16);
                    int idx = (t < 2 ? g[0] : g[1]);
                    idx = (t & 1) ? (idx >> 8) : (idx & 255);
                    unsigned bits = (s >> (7 * t)) & 127u;
                    unsigned full = bits | ((__popc(bits) & 1u) << 7);
                    int me = (int)(((( full       & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu);
                    int mo = (int)((((((full >> 4)) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu);
                    uint2 m = sgrid[idx];
                    we[r][j] = __vsub4((int)m.x ^ me, me);
                    wo[r][j] = __vsub4((int)m.y ^ mo, mo);
                    kv[r][j] = 2 * (s >> 28) + 1;
                }
            }
            const int b = b0 + q;
#pragma unroll
            for (int c = 0; c < MC; c++) {
                size_t ab = (size_t)cl[c] * nb + b;
                const int4 *pa = (const int4 *)(xa + ab * 64 + (2 * t) * 8);
                int4 a0 = __ldg(pa), a1 = __ldg(pa + 1), a2 = __ldg(pa + 2), a3 = __ldg(pa + 3);
                int ae[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                int ao[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                float dy = __ldg(xd + ab);
#pragma unroll
                for (int r = 0; r < MR; r++) {
                    int se = 0, so = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) { se += dot4(we[r][j], ae[j]) * kv[r][j]; so += dot4(wo[r][j], ao[j]) * kv[r][j]; }
                    const float d = __fmul_rn(dx[r], dy);
                    fe[r][c] = __fmaf_rn((float)se, d, fe[r][c]);
                    fo[r][c] = __fmaf_rn((float)so, d, fo[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float e = fe[r][c], o = fo[r][c];
            e = __fadd_rn(e, __shfl_xor_sync(0xffffffff, e, 2));     // t0: a0+a4, t1: a2+a6
            o = __fadd_rn(o, __shfl_xor_sync(0xffffffff, o, 2));     // t0: a1+a5, t1: a3+a7
            e = __fadd_rn(e, __shfl_xor_sync(0xffffffff, e, 1));     // (a0+a4)+(a2+a6)
            o = __fadd_rn(o, __shfl_xor_sync(0xffffffff, o, 1));     // (a1+a5)+(a3+a7)
            int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
            if (t == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = __fadd_rn(e, o) * 0.125f;
        }
}
#define WIDE7L(MR, MC, RS, QB) \
    extern "C" __global__ void __launch_bounds__(256, 2) wide7L_##MR##_##MC##_##RS##_##QB(const u8 *w, const int *xa, const float *xd, \
        float *y, const int *lut, int nb, int nr, int cols, int ld) { wide7<MR, MC, RS, QB>(w, xa, xd, y, lut, nb, nr, cols, ld); }
WIDE7L(1, 5, 64, 4)
WIDE7L(1, 9, 64, 4)
WIDE7L(1, 13, 64, 4)
WIDE7L(1, 16, 64, 4)
WIDE7L(2, 5, 64, 2)
WIDE7L(2, 9, 64, 2)
WIDE7L(2, 13, 64, 2)
WIDE7L(2, 16, 64, 2)
