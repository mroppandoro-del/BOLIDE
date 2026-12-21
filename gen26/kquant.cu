// BOLIDE Gen 26: exact K-quant (Q2_K, Q4_K, Q5_K) x Q8_K wide products on CUDA.
// Reproduces ggml_vec_dot_{q2,q4,q5}_K_q8_K (AVX2, llama.cpp 49bfdde) bit-for-bit per column:
//   int lane k (0..7) of a block = sum over 32-value groups g of scale(g, k) * dot4(q[g][4k..4k+3], a[g][4k..4k+3])
//   Q2_K: acc_k = fma(dmin_eff, (float)minprod_k, acc_k); acc_k = fma(d_eff, (float)lane_k, acc_k)
//   Q4_K: acc_k = fma(d_eff, lane_k, acc_k); accm_m = fma(dmin_eff, (float)minprod_m, accm_m) for m<4
//   Q5_K: acc_k as Q4_K; summs += dmin_eff * (float)(int sum of 4 min products)  (sequential scalar)
//   result = hsum8(acc) [+ ((m0+m2)+(m1+m3)) for Q4_K] [+ summs for Q5_K]
// with d_eff = y.d * fp16(x.d) and dmin_eff = -y.d * fp16(x.dmin).
// Status: written, not yet compiled or tested.
typedef unsigned char u8;
typedef unsigned short u16;
__device__ __forceinline__ int dot4(int a, int b) { int r; asm("dp4a.s32.s32 %0,%1,%2,0;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float fp16(u16 h) { float v; asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(h)); return v; }

// Decoded layout per block b of row r (blk = r*nb + b):
//   kq[blk*64 + k*8 + g]  int: 4 unsigned quant values (bytes 4k..4k+3 of group g)
//   ks[blk*16 + g*2 + h]  int: scale for group g, half h (h = k>>2); Q4/Q5 store the same value twice
//   km[blk*16 + i]        int: mins (Q2_K: 16 per 16 values; Q4/Q5: 8 per 32 values)
//   kd[blk*2 + {0,1}]     float: fp16(x.d), fp16(x.dmin)
template <int T>   // 10 = Q2_K, 12 = Q4_K, 13 = Q5_K
__device__ void kdecode_one(const u8 *x, int k, int g, int *q4, int &sc, int *mn, float *dd, bool first) {
    if (T == 10) {                                   // block_q2_K: scales[16], qs[64], d, dmin
        const u8 *scales = x, *qs = x + 16;
        // group g = 32 values: j = g/4 selects the 32-byte qs chunk, shift = 2*(g%4)
        int j = g >> 2, shift = 2 * (g & 3);
        int v = 0;
        for (int t = 0; t < 4; t++) v |= ((qs[j * 32 + 4 * k + t] >> shift) & 3) << (8 * t);
        *q4 = v;
        // scale index for this group's half: values 0..15 -> scales[2*g], 16..31 -> scales[2*g+1]
        sc = scales[2 * g + (k >> 2)] & 0xF;
        if (first) { for (int i = 0; i < 16; i++) mn[i] = scales[i] >> 4;
                     dd[0] = fp16(*(const u16 *)(x + 80)); dd[1] = fp16(*(const u16 *)(x + 82)); }
    } else {                                         // block_q4_K / q5_K: d, dmin, scales[12], (qh[32]), qs[128]
        const u8 *s = x + 4;
        int scv[8], mnv[8];
        for (int j = 0; j < 8; j++) {
            if (j < 4) { scv[j] = s[j] & 63; mnv[j] = s[j + 4] & 63; }
            else { scv[j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mnv[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
        }
        const u8 *qs = x + (T == 12 ? 16 : 48), *qh = x + 16;
        int c = g >> 1, hi = g & 1, v = 0;
        for (int t = 0; t < 4; t++) {
            int byte = qs[c * 32 + 4 * k + t];
            int q = hi ? (byte >> 4) : (byte & 0xF);
            if (T == 13) q += ((qh[4 * k + t] >> g) & 1) << 4;
            v |= q << (8 * t);
        }
        *q4 = v; sc = scv[g];
        if (first) { for (int i = 0; i < 8; i++) mn[i] = mnv[i];
                     dd[0] = fp16(*(const u16 *)x); dd[1] = fp16(*(const u16 *)(x + 2)); }
    }
}

template <int T, int BS>
__device__ void kdecode(const u8 *__restrict__ w, int *kq, int *ks, int *km, float *kd, int blocks) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= blocks * 64) return;
    int blk = i >> 6, rem = i & 63, k = rem >> 3, g = rem & 7;
    const u8 *x = w + (size_t)blk * BS;
    int q, sc, mn[16]; float dd[2];
    kdecode_one<T>(x, k, g, &q, sc, mn, dd, rem == 0);
    kq[i] = q;
    if ((k & 3) == 0) ks[blk * 16 + g * 2 + (k >> 2)] = sc;
    if (rem == 0) { for (int t = 0; t < (T == 10 ? 16 : 8); t++) km[blk * 16 + t] = mn[t]; kd[blk * 2] = dd[0]; kd[blk * 2 + 1] = dd[1]; }
}
extern "C" __global__ void __launch_bounds__(256) kdec_q2k(const u8 *w, int *kq, int *ks, int *km, float *kd, int n) { kdecode<10, 84>(w, kq, ks, km, kd, n); }
extern "C" __global__ void __launch_bounds__(256) kdec_q4k(const u8 *w, int *kq, int *ks, int *km, float *kd, int n) { kdecode<12, 144>(w, kq, ks, km, kd, n); }
extern "C" __global__ void __launch_bounds__(256) kdec_q5k(const u8 *w, int *kq, int *ks, int *km, float *kd, int n) { kdecode<13, 176>(w, kq, ks, km, kd, n); }

// Activations: xa lane-major ints as for IQ2; xd = y.d; xb[(col*nb+b)*16 + i] = bsums (int16 widened to int).
template <int T, int MR, int MC, int RS>
__device__ void kwide(const int *__restrict__ kq, const int *__restrict__ ks, const int *__restrict__ km, const float *__restrict__ kd,
                      const int *__restrict__ xa, const float *__restrict__ xd, const int *__restrict__ xb,
                      float *__restrict__ y, int nb, int nr, int cols, int ld) {
    constexpr int CS = 32 / RS;
    const int tid = threadIdx.x, k = tid & 7, slot = tid >> 3, rs = slot % RS, cs = slot / RS;
    const int row0 = blockIdx.x * RS * MR, col0 = blockIdx.y * CS * MC;
    int rows[MR], cl[MC];
    for (int r = 0; r < MR; r++) rows[r] = min(row0 + r * RS + rs, nr - 1);
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c * CS + cs, cols - 1);
    float acc[MR][MC], accm[MR][MC];
    for (int r = 0; r < MR; r++) for (int c = 0; c < MC; c++) { acc[r][c] = 0.f; accm[r][c] = 0.f; }
#pragma unroll 1
    for (int b = 0; b < nb; b++) {
        for (int c = 0; c < MC; c++) {
            size_t ab = (size_t)cl[c] * nb + b;
            const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
            int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
            int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float yd = __ldg(xd + ab);
            const int *bs = xb + ab * 16;
            for (int r = 0; r < MR; r++) {
                size_t blk = (size_t)rows[r] * nb + b;
                const int *q = kq + blk * 64 + k * 8;
                int s = 0;
                for (int g = 0; g < 8; g++) s += dot4(__ldg(q + g), av[g]) * __ldg(ks + blk * 16 + g * 2 + (k >> 2));
                float d = __fmul_rn(yd, __ldg(kd + blk * 2)), dmin = __fmul_rn(-yd, __ldg(kd + blk * 2 + 1));
                const int *mn = km + blk * 16;
                if (T == 10) {
                    int mp = __ldg(mn + 2 * k) * __ldg(bs + 2 * k) + __ldg(mn + 2 * k + 1) * __ldg(bs + 2 * k + 1);
                    acc[r][c] = __fmaf_rn(dmin, (float)mp, acc[r][c]);
                    acc[r][c] = __fmaf_rn(d, (float)s, acc[r][c]);
                } else {
                    acc[r][c] = __fmaf_rn(d, (float)s, acc[r][c]);
                    // 32-value activation sums S[j] = bs[2j] + bs[2j+1]; min lane m = mn[2m]*S[2m] + mn[2m+1]*S[2m+1]
                    if (T == 12) {
                        if (k < 4) {
                            int S0 = __ldg(bs + 4 * k) + __ldg(bs + 4 * k + 1), S1 = __ldg(bs + 4 * k + 2) + __ldg(bs + 4 * k + 3);
                            int mp = __ldg(mn + 2 * k) * S0 + __ldg(mn + 2 * k + 1) * S1;
                            accm[r][c] = __fmaf_rn(dmin, (float)mp, accm[r][c]);
                        }
                    } else {   // Q5_K: sequential scalar summs, kept by lane 0
                        if (k == 0) {
                            int tot = 0;
                            for (int m = 0; m < 4; m++) {
                                int S0 = __ldg(bs + 4 * m) + __ldg(bs + 4 * m + 1), S1 = __ldg(bs + 4 * m + 2) + __ldg(bs + 4 * m + 3);
                                tot += __ldg(mn + 2 * m) * S0 + __ldg(mn + 2 * m + 1) * S1;
                            }
                            accm[r][c] = __fadd_rn(accm[r][c], __fmul_rn(dmin, (float)tot));
                        }
                    }
                }
            }
        }
    }
    for (int r = 0; r < MR; r++) for (int c = 0; c < MC; c++) {
        float v = acc[r][c];
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
        float m = accm[r][c];
        if (T == 12) {     // ((m0+m2)+(m1+m3)) over lanes 0..3
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffff, m, 1));
        }
        int row = row0 + r * RS + rs, col = col0 + c * CS + cs;
        if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = (T == 10) ? v : __fadd_rn(v, m);
    }
}
#define KW(T, NAME) extern "C" __global__ void __launch_bounds__(256) NAME(const int *a, const int *b, const int *cc, const float *d, \
    const int *e, const float *f, const int *g, float *y, int nb, int nr, int cols, int ld) { kwide<T, 2, 4, 8>(a, b, cc, d, e, f, g, y, nb, nr, cols, ld); }
KW(10, kwide_q2k)
KW(12, kwide_q4k)
KW(13, kwide_q5k)

// ---------------------------------------------------------------------------------------------
// Fused K-quant products: decode straight from raw Q2_K / Q4_K blocks into registers once per (row, block)
// and reuse across MC columns (MC = pass width). Same integer lanes and float order as kwide, so bit-exact.
// Thread layout: 8 threads (lane k) per row slot, 32 row slots per CTA, MR rows per slot; CTA = 32*MR rows x MC cols.
__device__ __forceinline__ unsigned ldu32(const u8 *p) { return *(const unsigned *)p; }

template <int T, int MR, int MC>
__device__ void kfused(const u8 *__restrict__ w, const int *__restrict__ xa, const float *__restrict__ xd,
                       const int *__restrict__ xb, float *__restrict__ y, int nb, int nr, int cols, int ld) {
    constexpr int BS = (T == 10) ? 84 : 144;
    const int tid = threadIdx.x, k = tid & 7, rs = tid >> 3;
    const int row0 = blockIdx.x * 32 * MR, col0 = blockIdx.y * MC;
    int cl[MC];
#pragma unroll
    for (int c = 0; c < MC; c++) cl[c] = min(col0 + c, cols - 1);
    float acc[MR][MC], accm[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) { acc[r][c] = 0.f; accm[r][c] = 0.f; }
    const size_t rb = (size_t)nb * BS;
#pragma unroll 1
    for (int b = 0; b < nb; b++) {
        int q4[MR][8], sc[MR][8], m0[MR], m1[MR];
        float dd[MR], dm[MR];
#pragma unroll
        for (int r = 0; r < MR; r++) {
            const u8 *x = w + (size_t)min(row0 + r * 32 + rs, nr - 1) * rb + (size_t)b * BS;
            if (T == 10) {           // scales[16] (lo nibble scale, hi nibble min), qs[64], d, dmin
                unsigned s4[4] = {ldu32(x), ldu32(x + 4), ldu32(x + 8), ldu32(x + 12)};
#pragma unroll
                for (int g = 0; g < 8; g++) {
                    int idx = 2 * g + (k >> 2);
                    sc[r][g] = (s4[idx >> 2] >> (8 * (idx & 3))) & 0xF;
                }
                int i0 = 2 * k, i1 = 2 * k + 1;
                m0[r] = (s4[i0 >> 2] >> (8 * (i0 & 3) + 4)) & 0xF;
                m1[r] = (s4[i1 >> 2] >> (8 * (i1 & 3) + 4)) & 0xF;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    unsigned wd = ldu32(x + 16 + j * 32 + 4 * k);
#pragma unroll
                    for (int s = 0; s < 4; s++) q4[r][4 * j + s] = (wd >> (2 * s)) & 0x03030303u;
                }
                unsigned dw = ldu32(x + 80);
                dd[r] = fp16((u16)dw); dm[r] = fp16((u16)(dw >> 16));
            } else {                 // Q4_K: d, dmin, scales[12], qs[128]
                unsigned dw = ldu32(x);
                dd[r] = fp16((u16)dw); dm[r] = fp16((u16)(dw >> 16));
                unsigned s0 = ldu32(x + 4), s1 = ldu32(x + 8), s2 = ldu32(x + 12);
                u8 s[12] = {(u8)s0, (u8)(s0 >> 8), (u8)(s0 >> 16), (u8)(s0 >> 24), (u8)s1, (u8)(s1 >> 8), (u8)(s1 >> 16), (u8)(s1 >> 24),
                            (u8)s2, (u8)(s2 >> 8), (u8)(s2 >> 16), (u8)(s2 >> 24)};
                int mnv[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (j < 4) { sc[r][j] = s[j] & 63; mnv[j] = s[j + 4] & 63; }
                    else { sc[r][j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mnv[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
                }
                // lane k < 4 owns min lane m = k: mins 2k, 2k+1 (k >= 4: unused)
                int kk = k & 3;
                m0[r] = mnv[2 * kk]; m1[r] = mnv[2 * kk + 1];
#pragma unroll
                for (int cc = 0; cc < 4; cc++) {
                    unsigned wd = ldu32(x + 16 + cc * 32 + 4 * k);
                    q4[r][2 * cc] = wd & 0x0F0F0F0Fu; q4[r][2 * cc + 1] = (wd >> 4) & 0x0F0F0F0Fu;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MC; c++) {
            const size_t ab = (size_t)cl[c] * nb + b;
            const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
            int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
            int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float yd = __ldg(xd + ab);
            const int *bs = xb + ab * 16;
            int mpa, mpb;
            if (T == 10) { mpa = __ldg(bs + 2 * k); mpb = __ldg(bs + 2 * k + 1); }
            else { int kk = k & 3; mpa = __ldg(bs + 4 * kk) + __ldg(bs + 4 * kk + 1); mpb = __ldg(bs + 4 * kk + 2) + __ldg(bs + 4 * kk + 3); }
#pragma unroll
            for (int r = 0; r < MR; r++) {
                int s = 0;
#pragma unroll
                for (int g = 0; g < 8; g++) s += dot4(q4[r][g], av[g]) * sc[r][g];
                float d = __fmul_rn(yd, dd[r]), dmin = __fmul_rn(-yd, dm[r]);
                int mp = m0[r] * mpa + m1[r] * mpb;
                if (T == 10) {
                    acc[r][c] = __fmaf_rn(dmin, (float)mp, acc[r][c]);
                    acc[r][c] = __fmaf_rn(d, (float)s, acc[r][c]);
                } else {
                    acc[r][c] = __fmaf_rn(d, (float)s, acc[r][c]);
                    if (k < 4) accm[r][c] = __fmaf_rn(dmin, (float)mp, accm[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = acc[r][c];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, 1));
            float m = accm[r][c];
            if (T == 12) {
                m = __fadd_rn(m, __shfl_xor_sync(0xffffffff, m, 2));
                m = __fadd_rn(m, __shfl_xor_sync(0xffffffff, m, 1));
            }
            int row = row0 + r * 32 + rs, col = col0 + c;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = (T == 10) ? v : __fadd_rn(v, m);
        }
}
#define KF(T, MR, MC, NAME) extern "C" __global__ void __launch_bounds__(256) NAME##_##MR##_##MC(const u8 *w, const int *xa, const float *xd, \
    const int *xb, float *y, int nb, int nr, int cols, int ld) { kfused<T, MR, MC>(w, xa, xd, xb, y, nb, nr, cols, ld); }
#define KF_ALL(MR, MC) KF(10, MR, MC, kfused_q2k) KF(12, MR, MC, kfused_q4k)
KF_ALL(2, 1) KF_ALL(2, 2) KF_ALL(2, 3) KF_ALL(2, 4) KF_ALL(2, 5) KF_ALL(2, 6) KF_ALL(2, 7) KF_ALL(2, 8)
KF_ALL(2, 9) KF_ALL(2, 10) KF_ALL(2, 11) KF_ALL(2, 12) KF_ALL(2, 13) KF_ALL(2, 14) KF_ALL(2, 15) KF_ALL(2, 16)
KF_ALL(1, 9) KF_ALL(4, 9) KF_ALL(1, 4) KF_ALL(4, 4)
