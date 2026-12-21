// BOLIDE Gen 26: exact GPU replicas of the per-layer "glue" ops of the llama.cpp 49bfdde CPU decode graph
// (reference config: AVX2+FMA build, f16 KV cache, no flash attention). Compiled with --fmad=false, so
// every product and sum rounds exactly as written; fmaf() appears only where GGML uses an FMA.
//
//   q8_rows   : [rms_norm * w | silu(g) * u | copy] -> q8_K blocks (GGML quantize_row_q8_K_ref) plus the
//               lane-major activation layout of the IQ2/K-quant product kernels
//   rope_kv   : RoPE (NORM mode, host-computed cos/sin) on Q and K; K, V appended to the f16 cache
//   attn      : single-token decode attention for every (column, head): ggml_vec_dot_f16 order, soft_max
//               with the AVX2 ggml_v_expf polynomial and its 8-lane horizontal sums, f16 P, f16 V dot
//   add_inplace, kv_gather, kv_scatter : residual add and commit of an accepted path
// No CUDA headers are available to NVRTC here: f16 is a 16-bit integer converted with PTX cvt instructions.
typedef unsigned short __half;
__device__ __forceinline__ __half __float2half_rn(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float __half2float(__half h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
#define INFINITY __int_as_float(0x7f800000)

typedef unsigned int u32;
typedef unsigned char u8;

__device__ __forceinline__ float bf(u32 x) { return __uint_as_float(x); }
__device__ __forceinline__ u32 fb(float x) { return __float_as_uint(x); }

// ggml_v_expf (AVX2+FMA), one lane. The vector code's "any lane special" branch picks, per lane, a
// formula that equals the fast path for ordinary lanes, so the per-lane evaluation is identical.
__device__ __forceinline__ float g_expf(float x) {
    const float r = bf(0x4b400000);
    float z = fmaf(x, bf(0x3fb8aa3b), r);
    float n = z - r;
    float b = fmaf(-n, bf(0x35bfbe8e), fmaf(-n, bf(0x3f317200), x));
    u32 e = fb(z) << 23;
    float k = bf(e + fb(1.0f));
    bool cc = fabsf(n) > 126.0f;
    float u = b * b;
    float j = fmaf(fmaf(fmaf(bf(0x3c072010), b, bf(0x3d2b9f17)), u, fmaf(bf(0x3e2aaf33), b, bf(0x3efffedb))), u,
                   bf(0x3f7ffff6) * b);
    if (!cc) return fmaf(j, k, k);
    u32 g = (n <= 0.0f) ? 0x82000000u : 0u;
    float s1 = bf(g + 0x7f000000u);
    float s2 = bf(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}

// ---------------------------------------------------------------------------------------------
// q8_rows: one CTA (256 threads) per column.
// mode 0: h = x;  mode 1: h = (x * (1/sqrt(mean(x^2) + eps))) * w   (ggml rms_norm then mul)
// mode 2: h = (x / (1 + expf(0 - x))) * u   (ggml_vec_swiglu_f32: x = gate, u = up)
// Writes h (f32, scratch), q8_K blocks [col][b][292], xa [col][b][k][j] int32, xd [col][b], xb [col][b][16].
extern "C" __global__ void q8_rows(const float* __restrict__ X, const float* __restrict__ W, int mode, float eps, int n,
                                   float* __restrict__ H, u8* __restrict__ q8, int* __restrict__ xa,
                                   float* __restrict__ xd, int* __restrict__ xb, u8* __restrict__ act) {
    // act (optional, mapped host memory): the CPU kernel's layout, block-major act[b][col][320] with qs ^ 0x80 at offset 32
    const int col = blockIdx.x, tid = threadIdx.x;
    const float* x = X + (size_t)col * n;
    float* h = H + (size_t)col * n;
    __shared__ float s_scale;
    __shared__ signed char s_qs[8][256];
    if (mode == 1) {
        // the GGML sum is sequential in double, so one thread adds; the squares are staged in shared memory
        // first (computed in parallel, each an exact f32 product) so the serial loop never waits on DRAM
        __shared__ float sq[8192];
        for (int i = tid; i < n && i < 8192; i += 256) sq[i] = x[i] * x[i];
        __syncthreads();
        if (tid == 0) {
            double sum = 0.0;
            if (n <= 8192) { for (int i = 0; i < n; ++i) sum += (double)sq[i]; }
            else { for (int i = 0; i < n; ++i) sum += (double)(x[i] * x[i]); }
            float mean = (float)(sum / (double)n);
            s_scale = 1.0f / sqrtf(mean + eps);
        }
        __syncthreads();
        const float sc = s_scale;
        for (int i = tid; i < n; i += 256) h[i] = (x[i] * sc) * W[i];
    } else if (mode == 2) {
        const float* uu = W + (size_t)col * n;
        for (int i = tid; i < n; i += 256) {
            float xv = x[i];
            float e = g_expf(0.0f - xv);
            h[i] = (xv / (1.0f + e)) * uu[i];
        }
    } else {
        for (int i = tid; i < n; i += 256) h[i] = x[i];
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, nb = n / 256;
    for (int b = warp; b < nb; b += 8) {
        const float* hb = h + b * 256;
        float v[8];
        float amax = 0.0f, mx = 0.0f; int idx = 1 << 30;
        for (int t = 0; t < 8; ++t) {            // lane owns j = lane*8 + t (increasing j within the lane)
            v[t] = hb[lane * 8 + t];
            float ax = fabsf(v[t]);
            if (ax > amax) { amax = ax; mx = v[t]; idx = lane * 8 + t; }
        }
        for (int o = 16; o; o >>= 1) {           // reduce: larger |x| wins, ties go to the first index
            float a2 = __shfl_xor_sync(0xffffffffu, amax, o), m2 = __shfl_xor_sync(0xffffffffu, mx, o);
            int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (a2 > amax || (a2 == amax && i2 < idx)) { amax = a2; mx = m2; idx = i2; }
        }
        u8* qb = q8 + ((size_t)col * nb + b) * 292;
        float d;
        if (amax == 0.0f) {
            d = 0.0f;
            for (int t = 0; t < 8; ++t) s_qs[warp][lane * 8 + t] = 0;
        } else {
            const float iscale = -127.0f / mx;
            for (int t = 0; t < 8; ++t) {
                int q = __float2int_rn(iscale * v[t]);   // nearest_int(): round half to even
                s_qs[warp][lane * 8 + t] = (signed char)(q < 127 ? q : 127);
            }
            d = 1.0f / iscale;
        }
        __syncwarp();
        for (int t = 0; t < 8; ++t) qb[4 + lane * 8 + t] = (u8)s_qs[warp][lane * 8 + t];
        u8* ab = act ? act + ((size_t)b * gridDim.x + col) * 320 : (u8*)0;   // wide.rs AS = 320, QO = 32
        if (ab) for (int t = 0; t < 8; ++t) ab[32 + lane * 8 + t] = (u8)s_qs[warp][lane * 8 + t] ^ 0x80;
        if (lane < 16) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += s_qs[warp][lane * 16 + i];
            short s16 = (short)s;
            qb[260 + 2 * lane] = (u8)(s16 & 0xff); qb[261 + 2 * lane] = (u8)((s16 >> 8) & 0xff);
            if (ab) { ab[288 + 2 * lane] = (u8)(s16 & 0xff); ab[289 + 2 * lane] = (u8)((s16 >> 8) & 0xff); }
            xb[((size_t)col * nb + b) * 16 + lane] = s;
        }
        if (lane == 0) {
            u32 db = fb(d);
            qb[0] = db & 0xff; qb[1] = (db >> 8) & 0xff; qb[2] = (db >> 16) & 0xff; qb[3] = db >> 24;
            if (ab) { ab[0] = db & 0xff; ab[1] = (db >> 8) & 0xff; ab[2] = (db >> 16) & 0xff; ab[3] = db >> 24; }
            xd[(size_t)col * nb + b] = d;
        }
        // xa [col][b][k][j]: word k of group j = bytes j*32 + 4k .. +3
        for (int w = lane; w < 64; w += 32) {
            int k = w >> 3, j = w & 7;
            const signed char* p = &s_qs[warp][j * 32 + 4 * k];
            u32 word = (u32)(u8)p[0] | ((u32)(u8)p[1] << 8) | ((u32)(u8)p[2] << 16) | ((u32)(u8)p[3] << 24);
            xa[(((size_t)col * nb + b) * 8 + k) * 8 + j] = (int)word;
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------------------------
// rope_kv: grid (cols), 256 threads. Q (cols x n_head*hd) roped in place; K roped and stored f16 at cache row
// dst[col]; V stored f16 transposed. cs: (cols x hd) host-computed [cos, sin] pairs for each column's position.
extern "C" __global__ void rope_kv(float* __restrict__ Q, const float* __restrict__ Kn, const float* __restrict__ Vn,
                                   const float* __restrict__ cs, const int* __restrict__ dst, int n_head, int n_kv, int hd,
                                   __half* __restrict__ Kc, __half* __restrict__ Vc, int ctx) {
    const int col = blockIdx.x;
    const float* c = cs + (size_t)col * hd;
    float* q = Q + (size_t)col * n_head * hd;
    for (int p = threadIdx.x; p < n_head * hd / 2; p += blockDim.x) {
        int h = p / (hd / 2), i = p % (hd / 2);
        float x0 = q[h * hd + 2 * i], x1 = q[h * hd + 2 * i + 1];
        float co = c[2 * i], si = c[2 * i + 1];
        q[h * hd + 2 * i] = x0 * co - x1 * si;
        q[h * hd + 2 * i + 1] = x0 * si + x1 * co;
    }
    const int row = dst[col];
    const float* k = Kn + (size_t)col * n_kv * hd;
    const float* v = Vn + (size_t)col * n_kv * hd;
    for (int p = threadIdx.x; p < n_kv * hd / 2; p += blockDim.x) {
        int h = p / (hd / 2), i = p % (hd / 2);
        float x0 = k[h * hd + 2 * i], x1 = k[h * hd + 2 * i + 1];
        float co = c[2 * i], si = c[2 * i + 1];
        Kc[((size_t)row * n_kv + h) * hd + 2 * i] = __float2half_rn(x0 * co - x1 * si);
        Kc[((size_t)row * n_kv + h) * hd + 2 * i + 1] = __float2half_rn(x0 * si + x1 * co);
    }
    for (int p = threadIdx.x; p < n_kv * hd; p += blockDim.x)
        Vc[(size_t)p * ctx + row] = __float2half_rn(v[p]);
}

// ggml_vec_dot_f16 (AVX, F16C): STEP 32 = 4 accumulators x 8 lanes, then (s0+s2)+(s1+s3), 8->4 halves, two hadds.
__device__ __forceinline__ float reduce32(float s[4][8]) {
    float t[8];
    for (int e = 0; e < 8; ++e) t[e] = (s[0][e] + s[2][e]) + (s[1][e] + s[3][e]);
    float u0 = t[0] + t[4], u1 = t[1] + t[5], u2 = t[2] + t[6], u3 = t[3] + t[7];
    return (u0 + u1) + (u2 + u3);
}

// attn: one warp per (column, head); WPC warps per CTA. rows: each column's cache rows back to back, offs[cols+1].
// Dynamic shared per warp: hd floats (f16-rounded q) + lpmax floats (scores) + lpmax/8 floats (chunk sums).
#define WPC 4
extern "C" __global__ void attn(const float* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
                                const int* __restrict__ rows, const int* __restrict__ offs, int cols, int n_head, int n_kv,
                                int hd, int ctx, int lpmax, float scale, float* __restrict__ out) {
    extern __shared__ float sh[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int job = blockIdx.x * WPC + warp;
    if (job >= cols * n_head) return;
    const int col = job / n_head, h = job % n_head, kvh = h / (n_head / n_kv);
    float* qh = sh + warp * (hd + lpmax + lpmax / 8);
    float* kq = qh + hd;
    float* cs = kq + lpmax;
    const int o0 = offs[col], L = offs[col + 1] - o0, Lp = (L + 31) / 32 * 32;
    const int* rw = rows + o0;
    const float* qp = Q + ((size_t)col * n_head + h) * hd;
    for (int d = lane; d < hd; d += 32) qh[d] = __half2float(__float2half_rn(qp[d]));
    __syncwarp();
    for (int t = lane; t < Lp; t += 32) {
        float r = 0.0f;
        if (t < L) {
            const __half* kr = Kc + ((size_t)rw[t] * n_kv + kvh) * hd;
            float s[4][8];
            for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
            for (int i = 0; i < hd; i += 32)
                for (int j = 0; j < 4; ++j)
                    for (int e = 0; e < 8; ++e) s[j][e] = __half2float(kr[i + j * 8 + e]) * qh[i + j * 8 + e] + s[j][e];
            r = reduce32(s);
        }
        float wp = r * scale;
        wp = wp + 1.0f * (t < L ? 0.0f : -INFINITY);
        kq[t] = wp;
    }
    __syncwarp();
    float mx = -INFINITY;                                   // max is order independent (no NaN)
    for (int t = lane; t < Lp; t += 32) mx = fmaxf(mx, kq[t]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    for (int t = lane; t < Lp; t += 32) kq[t] = g_expf(kq[t] - mx);
    __syncwarp();
    for (int ch = lane; ch < Lp / 8; ch += 32) {
        const float* v = kq + ch * 8;
        cs[ch] = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    }
    __syncwarp();
    __shared__ float s_inv[WPC];
    if (lane == 0) {
        double sum = 0.0;
        for (int ch = 0; ch < Lp / 8; ++ch) sum += (double)cs[ch];
        s_inv[warp] = (float)(1.0 / sum);
    }
    __syncwarp();
    const float sinv = s_inv[warp];
    for (int t = lane; t < Lp; t += 32) kq[t] = __half2float(__float2half_rn(kq[t] * sinv));
    __syncwarp();
    for (int d = lane; d < hd; d += 32) {
        const __half* vr = Vc + ((size_t)kvh * hd + d) * ctx;
        float s[4][8];
        for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
        for (int i = 0; i < Lp; i += 32)
            for (int j = 0; j < 4; ++j)
                for (int e = 0; e < 8; ++e) {
                    int t = i + j * 8 + e;
                    float vv = t < L ? __half2float(vr[rw[t]]) : 0.0f;
                    s[j][e] = vv * kq[t] + s[j][e];
                }
        out[((size_t)col * n_head + h) * hd + d] = reduce32(s);
    }
}

// attn2: the same arithmetic as attn, reorganized for memory. One CTA per (column, KV head); warp w is query head
// kvh*G + w (G = n_head / n_kv). 32-token tiles of K rows and of transposed V are staged once in padded shared
// memory with coalesced loads and read by all G heads. Every product and every accumulation step happens in the
// same order as in attn, so outputs are bit-identical.
#define VP 34      // V tile row stride in halves (32 + 2)
extern "C" __global__ void attn2(const float* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
                                 const int* __restrict__ rows, const int* __restrict__ offs, int cols, int n_head, int n_kv,
                                 int hd, int ctx, int lpmax, float scale, float* __restrict__ out) {
    extern __shared__ float sh[];
    const int G = n_head / n_kv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nt = blockDim.x;
    const int col = blockIdx.x / n_kv, kvh = blockIdx.x % n_kv, h = kvh * G + warp;
    const int KP = hd + 2;                            // K tile row stride in halves: an odd number of words, so
    __half* sK = (__half*)sh;                         // lane t's reads fall on distinct banks; [32][KP]
    __half* sV = sK + 32 * KP;                        // [32 dims][VP]
    int* srw = (int*)(sV + 32 * VP);                  // [32] row ids of the tile
    float* qh = (float*)(srw + 32) + warp * (hd + lpmax + lpmax / 8);
    float* kq = qh + hd;
    float* cs = kq + lpmax;
    const int o0 = offs[col], L = offs[col + 1] - o0, Lp = (L + 31) / 32 * 32;
    const int* rw = rows + o0;
    const float* qp = Q + ((size_t)col * n_head + h) * hd;
    for (int d = lane; d < hd; d += 32) qh[d] = __half2float(__float2half_rn(qp[d]));
    // scores, one 32-token tile at a time
    for (int c0 = 0; c0 < Lp; c0 += 32) {
        __syncthreads();
        if (threadIdx.x < 32) srw[threadIdx.x] = (c0 + threadIdx.x < L) ? rw[c0 + threadIdx.x] : rw[0];
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * (hd / 2); i += nt) {        // 4-byte loads: row r, word q
            int r = i / (hd / 2), q = i % (hd / 2);
            *(unsigned*)(sK + r * KP + q * 2) = *(const unsigned*)(Kc + ((size_t)srw[r] * n_kv + kvh) * hd + q * 2);
        }
        __syncthreads();
        const int t = c0 + lane;
        float r = 0.0f;
        if (t < L) {
            const __half* kr = sK + lane * KP;
            float s[4][8];
            for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
            for (int i = 0; i < hd; i += 32)
                for (int j = 0; j < 4; ++j)
                    for (int e = 0; e < 8; ++e) s[j][e] = __half2float(kr[i + j * 8 + e]) * qh[i + j * 8 + e] + s[j][e];
            r = reduce32(s);
        }
        float wp = r * scale;
        wp = wp + 1.0f * (t < L ? 0.0f : -__int_as_float(0x7f800000));
        kq[t] = wp;
    }
    __syncwarp();
    float mx = -__int_as_float(0x7f800000);
    for (int t = lane; t < Lp; t += 32) mx = fmaxf(mx, kq[t]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    for (int t = lane; t < Lp; t += 32) kq[t] = g_expf(kq[t] - mx);
    __syncwarp();
    for (int ch = lane; ch < Lp / 8; ch += 32) {
        const float* v = kq + ch * 8;
        cs[ch] = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    }
    __syncwarp();
    float sinv = 0.f;
    if (lane == 0) {
        double sum = 0.0;
        for (int ch = 0; ch < Lp / 8; ++ch) sum += (double)cs[ch];
        sinv = (float)(1.0 / sum);
    }
    sinv = __shfl_sync(0xffffffffu, sinv, 0);
    for (int t = lane; t < Lp; t += 32) kq[t] = __half2float(__float2half_rn(kq[t] * sinv));
    __syncwarp();
    // values: 32 output dims at a time (lane = dim), 32-token tiles of transposed V
    for (int d0 = 0; d0 < hd; d0 += 32) {
        float s[4][8];
        for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
        for (int c0 = 0; c0 < Lp; c0 += 32) {
            __syncthreads();
            if (threadIdx.x < 32) srw[threadIdx.x] = (c0 + threadIdx.x < L) ? rw[c0 + threadIdx.x] : rw[0];
            __syncthreads();
            for (int i = threadIdx.x; i < 32 * 32; i += nt) {           // dim dd, token tt: coalesced over tokens
                int dd = i / 32, tt = i % 32;
                sV[dd * VP + tt] = Vc[((size_t)kvh * hd + d0 + dd) * ctx + srw[tt]];
            }
            __syncthreads();
            const __half* vr = sV + lane * VP;
            for (int j = 0; j < 4; ++j)
                for (int e = 0; e < 8; ++e) {
                    int t = c0 + j * 8 + e;
                    float vv = t < L ? __half2float(vr[j * 8 + e]) : 0.0f;
                    s[j][e] = vv * kq[t] + s[j][e];
                }
        }
        out[((size_t)col * n_head + h) * hd + d0 + lane] = reduce32(s);
    }
}

// X = Y + X (ggml_add(cur, inpSA): addition is commutative, so the bits match)
extern "C" __global__ void add_inplace(float* __restrict__ X, const float* __restrict__ Y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = Y[i] + X[i];
}

// Commit: move cache rows src[i] -> dst[i] for every layer, through a temp buffer (rows may overlap).
// K: [layer][ctx][kvd] f16, V: [layer][kvd][ctx] f16, tmp: [layer][n][2][kvd].
extern "C" __global__ void kv_gather(const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ src,
                                     int n, int kvd, int ctx, __half* __restrict__ tmp) {
    const int l = blockIdx.y, i = blockIdx.x;
    for (int e = threadIdx.x; e < kvd; e += blockDim.x) {
        tmp[(((size_t)l * n + i) * 2 + 0) * kvd + e] = K[((size_t)l * ctx + src[i]) * kvd + e];
        tmp[(((size_t)l * n + i) * 2 + 1) * kvd + e] = V[((size_t)l * kvd + e) * ctx + src[i]];
    }
}
extern "C" __global__ void kv_scatter(__half* __restrict__ K, __half* __restrict__ V, const int* __restrict__ dst,
                                      int n, int kvd, int ctx, const __half* __restrict__ tmp) {
    const int l = blockIdx.y, i = blockIdx.x;
    for (int e = threadIdx.x; e < kvd; e += blockDim.x) {
        K[((size_t)l * ctx + dst[i]) * kvd + e] = tmp[(((size_t)l * n + i) * 2 + 0) * kvd + e];
        V[((size_t)l * kvd + e) * ctx + dst[i]] = tmp[(((size_t)l * n + i) * 2 + 1) * kvd + e];
    }
}

// Small transfers through SM loads/stores on mapped pinned host memory: they never queue behind the bulk
// weight copies in the copy engine. n in bytes; 16-byte path when both pointers and n are aligned.
extern "C" __global__ void copy_bytes(u8* __restrict__ dst, const u8* __restrict__ src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, stride = (long long)gridDim.x * blockDim.x;
    if ((((unsigned long long)dst | (unsigned long long)src | (unsigned long long)n) & 15) == 0) {
        uint4* d = (uint4*)dst; const uint4* s = (const uint4*)src;
        for (long long k = i; k < n / 16; k += stride) d[k] = s[k];
    } else {
        for (long long k = i; k < n; k += stride) dst[k] = src[k];
    }
}

// Y[c][r] = src[c][r] for r < cr (the CPU's rows of a matmul, read from mapped host memory)
extern "C" __global__ void merge_cols(float* __restrict__ Y, int ld, const float* __restrict__ src, int cr, int cols) {
    int c = blockIdx.y;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < cr; r += gridDim.x * blockDim.x) Y[(size_t)c * ld + r] = src[(size_t)c * cr + r];
}
