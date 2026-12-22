// BOLIDE Gen 27: exact fused K-quant products (Q4_K, Q5_K, Q6_K) x q8_K on lane-major weight planes.
// Arithmetic: scalar.py (checked against both GGML builds). Integer lane k (0..7) of a 256-value block collects
// bytes 4k..4k+3 of each 32-value group; every lane is one f32 FMA chain over the blocks of the row.
//
// One kernel per compiled module; the Python side prefixes the source with
//   #define KT 12|13|14     Q4_K | Q5_K | Q6_K
//   #define REFV 0|1        reference build: 0 = llama.cpp 49bfdde (MSVC), 1 = b13602 (clang)
//   #define MR 1|2|4        rows per 8-thread slot       #define MC 1..16   columns per block (= pass width)
//
// Weight planes for R rows of nb blocks (planes.py), blk = row*nb + b. Same bytes as the GGUF (Q6_K +2 per block):
//   QP uint4 [blk][8]   lane k: the four 4-byte words at qs[32c + 4k], c = 0..3
//   XP Q5_K  u32   [blk][8]  qh[4k..]         Q6_K uint2 [blk][8]  qh[4k..], qh[32 + 4k..]
//   HP uint4 [blk]      Q4_K/Q5_K: d|dmin (f16 pair), 12 scale bytes     Q6_K: 16 signed scales
//   DP f32   [blk]      Q6_K only: d
// A thread reads its four words with one 128-bit load, and the 8 lanes of a row cover one 128-byte line, where the raw
// block layout (gen26 kfused) needs 4 + 4 narrow loads per row and block.
//
// Activations (glue27.cu q8_rows27): xa [(col*nb+b)*64 + 8k + g] words, xs uint4 [(col*nb+b)*8 + k] =
// {bs[2k]|bs[2k+1]<<16, S[2m]|S[2m+1]<<16 (m = k&3, S[j] = bs[2j]+bs[2j+1]), bits of d, 0}, xm uint4 [col*nb+b] = the
// four S words. One extra 128-bit load per column and block replaces the five narrow ones of kfused.
//
// Checked by test_steps.py 2; the bit manipulation is also spelled out in kq_emul.py.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
#ifndef KT
#error "KT, REFV, MR, MC must be defined"
#endif
#if KT == 12
#define XB 0
#elif KT == 13
#define XB 32
#else
#define XB 64
#endif

__device__ __forceinline__ int dot4(u32 a, int b) { int r; asm("dp4a.s32.s32 %0,%1,%2,0;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// a: two signed 16-bit values, b: bytes 0 and 1 (unsigned / signed)
__device__ __forceinline__ int dot2u(u32 a, u32 b) { int r; asm("dp2a.lo.s32.u32 %0,%1,%2,0;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ int dot2s(u32 a, u32 b) { int r; asm("dp2a.lo.s32.s32 %0,%1,%2,0;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f(u32 h) { float v; u16 s = (u16)h; asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(s)); return v; }

extern "C" __global__ void __launch_bounds__(256)
kf(const u8 *__restrict__ w, int R, int r0, const int *__restrict__ xa, const uint4 *__restrict__ xs,
   const uint4 *__restrict__ xm, float *__restrict__ y, int nb, int nr, int cols, int ld) {
    const int tid = threadIdx.x, k = tid & 7, rs = tid >> 3, half = k >> 2;
    const int row0 = blockIdx.x * 32 * MR, col0 = blockIdx.y * MC;
    const size_t nblk = (size_t)R * nb;
    const uint4 *QP = (const uint4 *)w;
    const u8 *XP = w + nblk * 128;
    const uint4 *HP = (const uint4 *)(w + nblk * (128 + XB));
    const float *DP = (const float *)(w + nblk * (128 + XB + 16));
    size_t rb[MR], cb[MC];
#pragma unroll
    for (int r = 0; r < MR; r++) rb[r] = (size_t)(r0 + min(row0 + r * 32 + rs, nr - 1)) * nb;
#pragma unroll
    for (int c = 0; c < MC; c++) cb[c] = (size_t)min(col0 + c, cols - 1) * nb;
    float acc[MR][MC], accm[MR][MC];
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) { acc[r][c] = 0.f; accm[r][c] = 0.f; }
#pragma unroll 1
    for (int b = 0; b < nb; b++) {
        u32 q[MR][8], mp[MR][2]; int sc[MR][8]; float dd[MR], dm[MR];
#pragma unroll
        for (int r = 0; r < MR; r++) {
            const size_t blk = rb[r] + b;
            const uint4 qv = __ldg(QP + blk * 8 + k), hv = __ldg(HP + blk);
            const u32 qw[4] = {qv.x, qv.y, qv.z, qv.w};
#if KT == 14
            const uint2 xh = __ldg((const uint2 *)XP + blk * 8 + k);
            const u32 hw[4] = {hv.x, hv.y, hv.z, hv.w};
            dd[r] = __ldg(DP + blk);
#pragma unroll
            for (int g = 0; g < 8; g++) {                 // group g = 4n + j: chunk 2n + (j&1), nibble j>>1, qh bits 2j
                const int n = g >> 2, j = g & 3;
                u32 v = ((qw[2 * n + (j & 1)] >> (4 * (j >> 1))) & 0x0F0F0F0Fu) | ((((n ? xh.y : xh.x) >> (2 * j)) & 0x03030303u) << 4);
#if REFV == 0
                v ^= 0x20202020u;                         // signed bytes of q - 32: 001xxxxx -> 111xxxxx
                v += (v & 0x20202020u) * 6u;
#endif
                q[r][g] = v;
                const int i = 2 * g + half;
                sc[r][g] = (int)(hw[i >> 2] << (24 - 8 * (i & 3))) >> 24;
            }
            mp[r][0] = hw[k >> 1] >> (16 * (k & 1));      // scales 2k, 2k+1
#else
            dd[r] = h2f(hv.x & 0xFFFFu); dm[r] = h2f(hv.x >> 16);
            const u32 s0 = hv.y, s1 = hv.z, s2 = hv.w;
            const u32 scw[2] = {s0 & 0x3F3F3F3Fu, (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u)};
            const u32 mnw[2] = {s1 & 0x3F3F3F3Fu, ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u)};
#if KT == 13
            const u32 xh = __ldg((const u32 *)XP + blk * 8 + k);
            mp[r][0] = mnw[0]; mp[r][1] = mnw[1];
#else
            mp[r][0] = mnw[(k & 3) >> 1] >> (16 * (k & 1));   // mins 2m, 2m+1 of lane m = k & 3
#endif
#pragma unroll
            for (int g = 0; g < 8; g++) {
                u32 v = (qw[g >> 1] >> (4 * (g & 1))) & 0x0F0F0F0Fu;
#if KT == 13
                v |= ((xh >> g) & 0x01010101u) << 4;
#endif
                q[r][g] = v;
                sc[r][g] = (scw[g >> 2] >> (8 * (g & 3))) & 0xFF;
            }
#endif
        }
#pragma unroll
        for (int c = 0; c < MC; c++) {
            const size_t ab = cb[c] + b;
            const int4 *pa = (const int4 *)(xa + ab * 64 + k * 8);
            const int4 a0 = __ldg(pa), a1 = __ldg(pa + 1);
            const int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint4 s4 = __ldg(xs + ab * 8 + k);
            const float yd = __uint_as_float(s4.z);
#if KT == 13
            uint4 m4 = {0, 0, 0, 0};
            if (k == 0) m4 = __ldg(xm + ab);
#endif
#pragma unroll
            for (int r = 0; r < MR; r++) {
                int s = 0;
#pragma unroll
                for (int g = 0; g < 8; g++) s += dot4(q[r][g], av[g]) * sc[r][g];
#if KT == 14 && REFV == 1
                s -= 32 * dot2s(s4.x, mp[r][0]);
#endif
                acc[r][c] = __fmaf_rn(__fmul_rn(yd, dd[r]), (float)s, acc[r][c]);
#if KT == 12
                if (k < 4) accm[r][c] = __fmaf_rn(__fmul_rn(-yd, dm[r]), (float)dot2u(s4.y, mp[r][0]), accm[r][c]);
#elif KT == 13
                if (k == 0) {
                    const int tot = dot2u(m4.x, mp[r][0]) + dot2u(m4.y, mp[r][0] >> 16) + dot2u(m4.z, mp[r][1]) + dot2u(m4.w, mp[r][1] >> 16);
                    const float dn = __fmul_rn(-yd, dm[r]);
#if REFV == 0
                    accm[r][c] = __fadd_rn(accm[r][c], __fmul_rn(dn, (float)tot));
#else
                    accm[r][c] = __fmaf_rn(dn, (float)tot, accm[r][c]);
#endif
                }
#endif
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++)
#pragma unroll
        for (int c = 0; c < MC; c++) {
            float v = acc[r][c];                          // ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
#if KT != 14
            float m = accm[r][c];
#if KT == 12                                              // (m0+m2) + (m1+m3)
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffffu, m, 1));
#endif
            v = __fadd_rn(v, m);
#endif
            const int row = row0 + r * 32 + rs, col = col0 + c;
            if (k == 0 && row < nr && col < cols) y[row + (size_t)ld * col] = v;
        }
}
