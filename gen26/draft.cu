// BOLIDE Gen 26: GPU kernels for the draft model (Llama 3.2 3B Q4_K_S) held in VRAM.
// The draft only proposes tokens (the 70B verifies every one), so these kernels use plain f32 activations
// and dequantize-on-the-fly dot products instead of GGML's q8_K integer path.
//
// gemv_q4k / gemv_q5k / gemv_q6k: y[c][row] = sum_k W[row][k] * x[c][k] for up to 8 columns per CTA row group.
// One warp per row; each lane dequantizes 32-weight sub-blocks (layouts from ggml dequantize_row_q*_K).
typedef unsigned char u8;
typedef unsigned short u16;

__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ u16 ld16(const u8* p) { return (u16)p[0] | ((u16)p[1] << 8); }

__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// sub-block j (0..7) of one 256-value block -> 32 floats (values j*32 .. j*32+31)
template <int T> __device__ __forceinline__ void deq(const u8* b, int j, float* v);

__device__ __forceinline__ void scales12(const u8* b, int j, int& sc, int& m) {   // get_scale_min_k4 on 3 words
    const unsigned* s = (const unsigned*)(b + 4);
    const int sh = 8 * (j & 3);
    unsigned a0 = s[0] >> sh, a1 = s[1] >> sh;
    if (j < 4) { sc = a0 & 63; m = a1 & 63; }
    else { unsigned a2 = s[2] >> sh; sc = (a2 & 0xF) | (((a0 >> 6) & 3) << 4); m = ((a2 >> 4) & 0xF) | (((a1 >> 6) & 3) << 4); }
}

template <> __device__ __forceinline__ void deq<12>(const u8* b, int j, float* v) {     // Q4_K, 144 B (16-aligned)
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int sc, m; scales12(b, j, sc, m);
    float d1 = d * sc, m1 = dmin * m;
    const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1));
    uint4 a = qp[0], bb = qp[1];
    unsigned wd[8] = {a.x, a.y, a.z, a.w, bb.x, bb.y, bb.z, bb.w};
    const int sh = (j & 1) * 4;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        unsigned x = wd[w] >> sh;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[4 * w + k] = d1 * (float)((x >> (8 * k)) & 0xF) - m1;
    }
}

template <> __device__ __forceinline__ void deq<13>(const u8* b, int j, float* v) {     // Q5_K, 176 B (16-aligned)
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int sc, m; scales12(b, j, sc, m);
    float d1 = d * sc, m1 = dmin * m;
    const uint4* hp = (const uint4*)(b + 16);
    uint4 h0 = hp[0], h1 = hp[1];
    unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const uint4* qp = (const uint4*)(b + 48 + 32 * (j >> 1));
    uint4 a = qp[0], bb = qp[1];
    unsigned wd[8] = {a.x, a.y, a.z, a.w, bb.x, bb.y, bb.z, bb.w};
    const int sh = (j & 1) * 4;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        unsigned x = wd[w] >> sh, hb = hw[w] >> j;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[4 * w + k] = d1 * (float)(((x >> (8 * k)) & 0xF) | (((hb >> (8 * k)) & 1) << 4)) - m1;
    }
}

template <> __device__ __forceinline__ void deq<14>(const u8* b, int j, float* v) {     // Q6_K, 210 B
    const int n = j >> 2, k = j & 3;
    const u8* ql = b + 64 * n;
    const u8* qh = b + 128 + 32 * n;
    const signed char* sc = (const signed char*)(b + 192) + 8 * n;
    float d = h2f(ld16(b + 208));
    const int lo = (k & 1) * 32, sh = (k >> 1) * 4, hs = 2 * k;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        int q = ((ql[l + lo] >> sh) & 0xF) | (((qh[l] >> hs) & 3) << 4);
        v[l] = d * (float)sc[(l >> 4) + 2 * k] * (float)(q - 32);
    }
}

// 8 consecutive values (o .. o+7 of sub-block j) of one block; lane = 4*j + o/8. Coalesced: a warp covers a block.
template <int T> __device__ __forceinline__ void deq8(const u8* b, int lane, float* v);

template <> __device__ __forceinline__ void deq8<12>(const u8* b, int lane, float* v) {     // Q4_K
    const int j = lane >> 2, o = (lane & 3) * 8;
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int sc, m; scales12(b, j, sc, m);
    float d1 = d * sc, m1 = dmin * m;
    uint2 q = *(const uint2*)(b + 16 + 32 * (j >> 1) + o);
    const int sh = (j & 1) * 4;
    unsigned x0 = q.x >> sh, x1 = q.y >> sh;
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = d1 * (float)((x0 >> (8 * k)) & 0xF) - m1; v[4 + k] = d1 * (float)((x1 >> (8 * k)) & 0xF) - m1; }
}

template <> __device__ __forceinline__ void deq8<13>(const u8* b, int lane, float* v) {     // Q5_K
    const int j = lane >> 2, o = (lane & 3) * 8;
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int sc, m; scales12(b, j, sc, m);
    float d1 = d * sc, m1 = dmin * m;
    uint2 h = *(const uint2*)(b + 16 + o);
    uint2 q = *(const uint2*)(b + 48 + 32 * (j >> 1) + o);
    const int sh = (j & 1) * 4;
    unsigned x0 = q.x >> sh, x1 = q.y >> sh, h0 = h.x >> j, h1 = h.y >> j;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = d1 * (float)(((x0 >> (8 * k)) & 0xF) | (((h0 >> (8 * k)) & 1) << 4)) - m1;
        v[4 + k] = d1 * (float)(((x1 >> (8 * k)) & 0xF) | (((h1 >> (8 * k)) & 1) << 4)) - m1;
    }
}

template <> __device__ __forceinline__ void deq8<14>(const u8* b, int lane, float* v) {     // Q6_K (2-byte aligned)
    const int j = lane >> 2, o = (lane & 3) * 8;
    const int n = j >> 2, k = j & 3;
    const u8* ql = b + 64 * n + (k & 1) * 32 + o;
    const u8* qh = b + 128 + 32 * n + o;
    const int sh = (k >> 1) * 4, hs = 2 * k;
    float d = h2f(ld16(b + 208)) * (float)((const signed char*)(b + 192))[8 * n + (o >> 4) + 2 * k];
    const u16* ql2 = (const u16*)ql; const u16* qh2 = (const u16*)qh;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u16 a = ql2[i], hh = qh2[i];
        int q0 = ((a >> sh) & 0xF) | (((hh >> hs) & 3) << 4);
        int q1 = ((a >> (8 + sh)) & 0xF) | (((hh >> (8 + hs)) & 3) << 4);
        v[2 * i] = d * (float)(q0 - 32); v[2 * i + 1] = d * (float)(q1 - 32);
    }
}

template <int T, int BS, int R, int NC = 8>
__device__ void gemv(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int nb, int rows,
                     int cols, int ldx, int ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int c0 = blockIdx.y * NC;
    if (row0 >= rows) return;
    const int nc = min(NC, cols - c0);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    const size_t rb = (size_t)nb * BS;
    for (int b = 0; b < nb; ++b) {
        float v[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) deq8<T>(w + (size_t)min(row0 + r, rows - 1) * rb + (size_t)b * BS, lane, v[r]);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const float4* xp = (const float4*)(x + (size_t)(c0 + c) * ldx + b * 256 + lane * 8);
                float4 a = xp[0], bq = xp[1];
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][c] += v[r][0] * a.x + v[r][1] * a.y + v[r][2] * a.z + v[r][3] * a.w + v[r][4] * bq.x + v[r][5] * bq.y + v[r][6] * bq.z + v[r][7] * bq.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = acc[r][c];
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && c < nc && row0 + r < rows) y[(size_t)(c0 + c) * ldy + row0 + r] = a;
        }
}

#ifndef GR
#define GR 2
#endif

// 16 values per lane, half a warp per block: lane h (0..15) of a block reads qs bytes [8h, 8h+8): pair c = h/4,
// byte offset o = 8*(h%4); low nibbles are values 64c + o + i (group 2c), high nibbles 64c + 32 + o + i (group 2c+1).
template <int T> __device__ __forceinline__ void deq16(const u8* b, int h, float* lo, float* hi) {
    const int c = h >> 2, o = (h & 3) * 8;
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int s0, m0, s1, m1; scales12(b, 2 * c, s0, m0); scales12(b, 2 * c + 1, s1, m1);
    float d0 = d * s0, n0 = dmin * m0, d1 = d * s1, n1 = dmin * m1;
    uint2 q = *(const uint2*)(b + (T == 12 ? 16 : 48) + 32 * c + o);
    unsigned hb0 = 0, hb1 = 0;
    if (T == 13) { uint2 hh = *(const uint2*)(b + 16 + o); hb0 = hh.x; hb1 = hh.y; }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned b0 = (q.x >> (8 * k)) & 0xFF, b1 = (q.y >> (8 * k)) & 0xFF;
        unsigned h0 = (hb0 >> (8 * k)) & 0xFF, h1 = (hb1 >> (8 * k)) & 0xFF;
        int l0 = b0 & 0xF, l1 = b1 & 0xF, u0 = b0 >> 4, u1 = b1 >> 4;
        if (T == 13) { l0 |= ((h0 >> (2 * c)) & 1) << 4; l1 |= ((h1 >> (2 * c)) & 1) << 4;
                       u0 |= ((h0 >> (2 * c + 1)) & 1) << 4; u1 |= ((h1 >> (2 * c + 1)) & 1) << 4; }
        lo[k] = d0 * (float)l0 - n0; lo[4 + k] = d0 * (float)l1 - n0;
        hi[k] = d1 * (float)u0 - n1; hi[4 + k] = d1 * (float)u1 - n1;
    }
}

template <int T, int BS, int R, int NC = 8>
__device__ void gemv16(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int nb, int rows,
                       int cols, int ldx, int ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane >> 4, h = lane & 15;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int c0 = blockIdx.y * NC;
    if (row0 >= rows) return;
    const int nc = min(NC, cols - c0);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    const size_t rb = (size_t)nb * BS;
    const int cc = h >> 2, o = (h & 3) * 8;
    for (int b = half; b < nb; b += 2) {
        float vl[R][8], vh[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) deq16<T>(w + (size_t)min(row0 + r, rows - 1) * rb + (size_t)b * BS, h, vl[r], vh[r]);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const float* xb = x + (size_t)(c0 + c) * ldx + b * 256 + 64 * cc + o;
                const float4* pl = (const float4*)xb; const float4* ph = (const float4*)(xb + 32);
                float4 a0 = pl[0], a1 = pl[1], e0 = ph[0], e1 = ph[1];
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][c] += vl[r][0] * a0.x + vl[r][1] * a0.y + vl[r][2] * a0.z + vl[r][3] * a0.w + vl[r][4] * a1.x + vl[r][5] * a1.y + vl[r][6] * a1.z + vl[r][7] * a1.w
                               + vh[r][0] * e0.x + vh[r][1] * e0.y + vh[r][2] * e0.z + vh[r][3] * e0.w + vh[r][4] * e1.x + vh[r][5] * e1.y + vh[r][6] * e1.z + vh[r][7] * e1.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = acc[r][c];
            for (int sft = 16; sft; sft >>= 1) a += __shfl_xor_sync(0xffffffffu, a, sft);
            if (lane == 0 && c < nc && row0 + r < rows) y[(size_t)(c0 + c) * ldy + row0 + r] = a;
        }
}


// 32 values per lane, a quarter warp (8 lanes) per block: lane h (0..7) reads qs bytes [16h, 16h+16) with one
// 16-byte load: pair c = h/2, offset o = 16*(h%2); low nibbles -> group 2c values o..o+15, high -> group 2c+1.
template <int T> __device__ __forceinline__ void deq32(const u8* b, int h, float* lo, float* hi) {
    const int c = h >> 1, o = (h & 1) * 16;
    unsigned dd = *(const unsigned*)b;
    float d = h2f((u16)dd), dmin = h2f((u16)(dd >> 16));
    int s0, m0, s1, m1; scales12(b, 2 * c, s0, m0); scales12(b, 2 * c + 1, s1, m1);
    float d0 = d * s0, n0 = dmin * m0, d1 = d * s1, n1 = dmin * m1;
    uint4 q = *(const uint4*)(b + (T == 12 ? 16 : 48) + 32 * c + o);
    unsigned qw[4] = {q.x, q.y, q.z, q.w}, hw[4] = {0, 0, 0, 0};
    if (T == 13) { uint4 hh = *(const uint4*)(b + 16 + o); hw[0] = hh.x; hw[1] = hh.y; hw[2] = hh.z; hw[3] = hh.w; }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned bb = (qw[i] >> (8 * k)) & 0xFF, hb = (hw[i] >> (8 * k)) & 0xFF;
            int l = bb & 0xF, u = bb >> 4;
            if (T == 13) { l |= ((hb >> (2 * c)) & 1) << 4; u |= ((hb >> (2 * c + 1)) & 1) << 4; }
            lo[4 * i + k] = d0 * (float)l - n0; hi[4 * i + k] = d1 * (float)u - n1;
        }
}

template <int T, int BS, int R>
__device__ void gemv32(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int nb, int rows,
                       int cols, int ldx, int ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quarter = lane >> 3, h = lane & 7;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int c0 = blockIdx.y * 8;
    if (row0 >= rows) return;
    const int nc = min(8, cols - c0);
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;
    const size_t rb = (size_t)nb * BS;
    const int cc = h >> 1, o = (h & 1) * 16;
    for (int b = quarter; b < nb; b += 4) {
        float vl[R][16], vh[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r) deq32<T>(w + (size_t)min(row0 + r, rows - 1) * rb + (size_t)b * BS, h, vl[r], vh[r]);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < nc) {
                const float4* pl = (const float4*)(x + (size_t)(c0 + c) * ldx + b * 256 + 64 * cc + o);
                const float4* ph = pl + 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 a = pl[i], e = ph[i];
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][c] += vl[r][4 * i] * a.x + vl[r][4 * i + 1] * a.y + vl[r][4 * i + 2] * a.z + vl[r][4 * i + 3] * a.w
                                   + vh[r][4 * i] * e.x + vh[r][4 * i + 1] * e.y + vh[r][4 * i + 2] * e.z + vh[r][4 * i + 3] * e.w;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = acc[r][c];
            for (int sft = 16; sft; sft >>= 1) a += __shfl_xor_sync(0xffffffffu, a, sft);
            if (lane == 0 && c < nc && row0 + r < rows) y[(size_t)(c0 + c) * ldy + row0 + r] = a;
        }
}

extern "C" __global__ void __launch_bounds__(256) gemv_q4k(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    gemv16<12, 144, GR>(w, x, y, nb, rows, cols, ldx, ldy);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q5k(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    gemv16<13, 176, GR>(w, x, y, nb, rows, cols, ldx, ldy);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q6k(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    gemv<14, 210, GR>(w, x, y, nb, rows, cols, ldx, ldy);
}

// h = x * (1/sqrt(mean(x^2) + eps)) * w, one CTA (256 threads) per column
extern "C" __global__ void rmsnorm_f32(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ H, int n, float eps) {
    const float* x = X + (size_t)blockIdx.x * n;
    float* h = H + (size_t)blockIdx.x * n;
    __shared__ float red[8];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = 1.0f / sqrtf(t / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) h[i] = x[i] * sc * W[i];
}

// H = silu(G) * U
extern "C" __global__ void swiglu_f32(const float* __restrict__ G, const float* __restrict__ U, float* __restrict__ H, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float g = G[i]; H[i] = g / (1.0f + expf(-g)) * U[i]; }
}

// Q8_0 (34-byte blocks of 32: f16 d, 32 x int8): GR rows per warp; 4 lanes per block (8 values each, 2-byte loads),
// so a warp covers 8 consecutive blocks per step and the activation loads stay contiguous.
extern "C" __global__ void __launch_bounds__(256) gemv_q80(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, blk = lane >> 2, sub = lane & 3;
    const int row0 = (blockIdx.x * 8 + warp) * GR;
    const int c0 = blockIdx.y * 8;
    if (row0 >= rows) return;
    const int nc = min(8, cols - c0), nb32 = nb;   // nb = 32-value blocks per row
    float acc[GR][8];
#pragma unroll
    for (int r = 0; r < GR; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;
    for (int i = blk; i < nb32; i += 8) {
        float v[GR][8];
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            const u8* b = w + ((size_t)min(row0 + r, rows - 1) * nb32 + i) * 34;
            const float d = h2f(ld16(b));
            const u16* q = (const u16*)(b + 2 + 8 * sub);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                u16 qq = q[t];
                v[r][2 * t] = d * (float)(signed char)(qq & 0xFF); v[r][2 * t + 1] = d * (float)(signed char)(qq >> 8);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < nc) {
                const float4* xp = (const float4*)(x + (size_t)(c0 + c) * ldx + i * 32 + 8 * sub);
                float4 a0 = xp[0], a1 = xp[1];
#pragma unroll
                for (int r = 0; r < GR; ++r)
                    acc[r][c] += v[r][0] * a0.x + v[r][1] * a0.y + v[r][2] * a0.z + v[r][3] * a0.w + v[r][4] * a1.x + v[r][5] * a1.y + v[r][6] * a1.z + v[r][7] * a1.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < GR; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = acc[r][c];
            for (int sft = 16; sft; sft >>= 1) a += __shfl_xor_sync(0xffffffffu, a, sft);
            if (lane == 0 && c < nc && row0 + r < rows) y[(size_t)(c0 + c) * ldy + row0 + r] = a;
        }
}

// single-column (draft decode) variants: 4 rows per warp so each activation load feeds 4 weight rows
extern "C" __global__ void __launch_bounds__(256) gemv_q4k_1(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    gemv16<12, 144, 2, 1>(w, x, y, nb, rows, cols, ldx, ldy);
}
extern "C" __global__ void __launch_bounds__(256) gemv_q6k_1(const u8* w, const float* x, float* y, int nb, int rows, int cols, int ldx, int ldy) {
    gemv<14, 210, 2, 1>(w, x, y, nb, rows, cols, ldx, ldy);
}

// Draft tree candidates on the GPU: per column, log-sum-exp and the top K logits (ties -> lowest index, as
// np.argmax). One 1024-thread block per column; out[col] = {lse, v0, i0, v1, i1, ...} (indices as floats).
extern "C" __global__ void __launch_bounds__(1024) topk_lse(const float* __restrict__ X, int n, int K, float* __restrict__ out) {
    __shared__ float sv[32]; __shared__ int si[32]; __shared__ float red[32];
    __shared__ int chosen[8];
    const float* x = X + (size_t)blockIdx.x * n;
    float* o = out + (size_t)blockIdx.x * (1 + 2 * K);
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    float gmax = -__int_as_float(0x7f800000);
    for (int k = 0; k < K; ++k) {
        float bv = -__int_as_float(0x7f800000); int bi = 0x7fffffff;
        for (int i = tid; i < n; i += 1024) {
            bool skip = false;
            for (int c = 0; c < k; ++c) skip |= (chosen[c] == i);
            float v = x[i];
            if (!skip && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        for (int s = 16; s; s >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, s); int oi = __shfl_xor_sync(0xffffffffu, bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wp] = bv; si[wp] = bi; }
        __syncthreads();
        if (wp == 0) {
            bv = sv[lane]; bi = si[lane];
            for (int s = 16; s; s >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, s); int oi = __shfl_xor_sync(0xffffffffu, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { chosen[k] = bi; o[1 + 2 * k] = bv; o[2 + 2 * k] = (float)bi; }
        }
        __syncthreads();
        if (k == 0) gmax = o[1];
    }
    float s = 0.f;
    for (int i = tid; i < n; i += 1024) s += __expf(x[i] - gmax);
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0) red[wp] = s;
    __syncthreads();
    if (wp == 0) {
        s = red[lane];
        for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
        if (lane == 0) o[0] = gmax + logf(s);
    }
}
