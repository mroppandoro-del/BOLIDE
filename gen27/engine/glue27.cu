// BOLIDE Gen 27 glue: appended to gen26/glue.cu (which provides g_expf, bf/fb, half conversions, add_inplace,
// kv_gather, kv_scatter, copy_bytes, merge_cols). Compiled with --fmad=false. REFV as in kq.cu:
// 0 = llama.cpp 49bfdde (MSVC), 1 = b13602 (clang). New relative to Gen 26:
//   q8_rows27  packed activation records for kq.cu; one CPU layout for every kernel; no 292-byte blocks
//   rope_kv27  Q/K/V biases, NEOX pairs (Qwen2) or adjacent pairs (Llama GGUFs), REFV rounding
//   attn27     REFV arithmetic; heads of a KV group can be split over several blocks, so long contexts fit in shared memory
//   post_flag / wait_flag  "doorbells" in mapped host memory: a whole pass is enqueued once, CPU and GPU meet inside it
// Arithmetic as in ops.py (checked by ops_check.py); bits checked by test_steps.py 3 and 6.
#ifndef REFV
#error "REFV must be defined"
#endif

// One block of 256 threads per column.
// mode 0: h = x;  1: h = (x * 1/sqrt(mean(x^2)+eps)) * W;  2: h = (x / (1 + exp(-x))) * W[col] (SwiGLU)
// xa [(col*nb+b)*64 + 8k + g], xd [col*nb+b] (IQ2/Q2_K kernels), xs uint4 [(col*nb+b)*8+k], xm uint4 [col*nb+b],
// act (optional, VRAM, copied to the host afterwards) [b][col][320]: d at 0, 256 int8 at 32 (xor `bias`), bsums i16 at 288.
extern "C" __global__ void q8_rows27(const float* __restrict__ X, const float* __restrict__ W, int mode, float eps, int n,
                                     float* __restrict__ H, int* __restrict__ xa, float* __restrict__ xd,
                                     uint4* __restrict__ xs, uint4* __restrict__ xm, u8* __restrict__ act, u32 bias) {
    const int col = blockIdx.x, tid = threadIdx.x;
    const float* x = X + (size_t)col * n;
    float* h = H + (size_t)col * n;
    __shared__ float s_scale;
    __shared__ __align__(8) signed char s_qs[8][256];      // read back as 32-bit words
    __shared__ int s_bs[8][16];
    if (mode == 1) {
        __shared__ float sq[8192];
        for (int i = tid; i < n && i < 8192; i += 256) sq[i] = x[i] * x[i];
        __syncthreads();
        if (tid == 0) {                                  // sequential double sum, as ggml_compute_forward_rms_norm_f32
            double sum = 0.0;
            const int m = n < 8192 ? n : 8192;
            for (int i = 0; i < m; ++i) sum += (double)sq[i];
            for (int i = m; i < n; ++i) { float p = x[i] * x[i]; sum += (double)p; }
            const float mean = (float)(sum / (double)n);
            s_scale = 1.0f / sqrtf(mean + eps);
        }
        __syncthreads();
        const float sc = s_scale;
        for (int i = tid; i < n; i += 256) h[i] = (x[i] * sc) * W[i];
    } else if (mode == 2) {
        const float* uu = W + (size_t)col * n;
        for (int i = tid; i < n; i += 256) { const float v = x[i]; h[i] = (v / (1.0f + g_expf(0.0f - v))) * uu[i]; }
    } else {
        for (int i = tid; i < n; i += 256) h[i] = x[i];
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, nb = n / 256;
    signed char* qs = s_qs[warp];
    int* bs = s_bs[warp];
    for (int b = warp; b < nb; b += 8) {
        const float* hb = h + b * 256;
        float v[8], amax = 0.0f, mx = 0.0f; int idx = 1 << 30;
        for (int t = 0; t < 8; ++t) {
            v[t] = hb[lane * 8 + t];
            const float ax = fabsf(v[t]);
            if (ax > amax) { amax = ax; mx = v[t]; idx = lane * 8 + t; }
        }
        for (int o = 16; o; o >>= 1) {                   // larger |x| wins, ties go to the first index
            const float a2 = __shfl_xor_sync(0xffffffffu, amax, o), m2 = __shfl_xor_sync(0xffffffffu, mx, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (a2 > amax || (a2 == amax && i2 < idx)) { amax = a2; mx = m2; idx = i2; }
        }
        float d = 0.0f;
        if (amax == 0.0f) { for (int t = 0; t < 8; ++t) qs[lane * 8 + t] = 0; }
        else {
            const float iscale = -127.0f / mx;
            for (int t = 0; t < 8; ++t) { const int q = __float2int_rn(iscale * v[t]); qs[lane * 8 + t] = (signed char)(q < 127 ? q : 127); }
            d = 1.0f / iscale;
        }
        __syncwarp();
        if (lane < 16) { int s = 0; for (int i = 0; i < 16; ++i) s += qs[lane * 16 + i]; bs[lane] = s; }
        __syncwarp();
        const size_t ab = (size_t)col * nb + b;
        const u32* wq = (const u32*)qs;                  // 64 words; group j, word k = wq[8j + k]
        for (int i = lane; i < 64; i += 32) xa[ab * 64 + i] = (int)wq[(i & 7) * 8 + (i >> 3)];
#define P16(a, b) (((u32)(a) & 0xffffu) | ((u32)(b) << 16))
        if (lane < 8) {
            const int m = 4 * (lane & 3);
            uint4 r; r.x = P16(bs[2 * lane], bs[2 * lane + 1]); r.y = P16(bs[m] + bs[m + 1], bs[m + 2] + bs[m + 3]); r.z = fb(d); r.w = 0;
            xs[ab * 8 + lane] = r;
        }
        if (lane == 0) {
            xd[ab] = d;
            uint4 r; r.x = P16(bs[0] + bs[1], bs[2] + bs[3]); r.y = P16(bs[4] + bs[5], bs[6] + bs[7]);
            r.z = P16(bs[8] + bs[9], bs[10] + bs[11]); r.w = P16(bs[12] + bs[13], bs[14] + bs[15]);
            xm[ab] = r;
        }
        if (act) {
            u32* aw = (u32*)(act + ((size_t)b * gridDim.x + col) * 320);
            for (int i = lane; i < 64; i += 32) aw[8 + i] = wq[i] ^ bias;
            if (lane < 8) aw[72 + lane] = P16(bs[2 * lane], bs[2 * lane + 1]);
            if (lane == 0) aw[0] = fb(d);
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void rot(float x0, float x1, float co, float si, float& o0, float& o1) {
#if REFV == 0
    o0 = x0 * co - x1 * si; o1 = x0 * si + x1 * co;
#else
    o0 = fmaf(x0, co, -(x1 * si)); o1 = fmaf(x0, si, x1 * co);
#endif
}

// Biases (bq, bk, bv may be null), RoPE, f16 K and transposed V into the cache. pair = 1 (Llama) or hd/2 (Qwen2, NEOX).
extern "C" __global__ void rope_kv27(float* __restrict__ Q, const float* __restrict__ Kn, const float* __restrict__ Vn,
                                     const float* __restrict__ bq, const float* __restrict__ bk, const float* __restrict__ bv,
                                     const float* __restrict__ cs, const int* __restrict__ dst, int n_head, int n_kv, int hd,
                                     int neox, __half* __restrict__ Kc, __half* __restrict__ Vc, int ctx) {
    const int col = blockIdx.x, hh = hd / 2;
    const float* t = cs + (size_t)col * hd;
    float* q = Q + (size_t)col * n_head * hd;
    const float* k = Kn + (size_t)col * n_kv * hd;
    const float* v = Vn + (size_t)col * n_kv * hd;
    const int row = dst[col];
    for (int p = threadIdx.x; p < n_head * hh; p += blockDim.x) {
        const int i = p % hh, base = (p / hh) * hd, a = base + (neox ? i : 2 * i), b = neox ? a + hh : a + 1;
        float x0 = q[a], x1 = q[b], o0, o1;
        if (bq) { x0 = x0 + bq[a]; x1 = x1 + bq[b]; }
        rot(x0, x1, t[2 * i], t[2 * i + 1], o0, o1);
        q[a] = o0; q[b] = o1;
    }
    for (int p = threadIdx.x; p < n_kv * hh; p += blockDim.x) {
        const int i = p % hh, base = (p / hh) * hd, a = base + (neox ? i : 2 * i), b = neox ? a + hh : a + 1;
        float x0 = k[a], x1 = k[b], o0, o1;
        if (bk) { x0 = x0 + bk[a]; x1 = x1 + bk[b]; }
        rot(x0, x1, t[2 * i], t[2 * i + 1], o0, o1);
        __half* kr = Kc + (size_t)row * n_kv * hd;
        kr[a] = __float2half_rn(o0); kr[b] = __float2half_rn(o1);
    }
    for (int p = threadIdx.x; p < n_kv * hd; p += blockDim.x) {
        float x = v[p];
        if (bv) x = x + bv[p];
        Vc[(size_t)p * ctx + row] = __float2half_rn(x);
    }
}

__device__ __forceinline__ float reduce27(float s[4][8]) {
#if REFV == 0
    return reduce32(s);                                   // ((s0+s2)+(s1+s3)), halves, two hadds
#else
    float t[8];                                          // ggml_vec_dot_f16_f32: ((s0+s1)+(s2+s3)), halves, (r0+r2)+(r1+r3)
    for (int e = 0; e < 8; ++e) t[e] = (s[0][e] + s[1][e]) + (s[2][e] + s[3][e]);
    return ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]));
#endif
}
#if REFV == 0
#define RND(x) __half2float(__float2half_rn(x))          // query and probabilities pass through f16
#else
#define RND(x) (x)
#endif

// attn2 of Gen 26 with REFV arithmetic. Block = (column, KV head, part); part p holds query heads kvh*G + p*HP + warp.
// Dynamic shared bytes: 64*(hd+2) + 64*34 + 128 + HP*4*(hd + lpmax + lpmax/8).
extern "C" __global__ void attn27(const float* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
                                  const int* __restrict__ rows, const int* __restrict__ offs, int cols, int n_head, int n_kv,
                                  int hd, int ctx, int lpmax, int parts, float scale, float* __restrict__ out) {
    extern __shared__ float sh[];
    const int nt = blockDim.x, HP = nt >> 5, G = n_head / n_kv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int unit = blockIdx.x / parts, part = blockIdx.x % parts, col = unit / n_kv, kvh = unit % n_kv;
    const int hg = part * HP + warp, h = kvh * G + hg;
    const bool on = hg < G;                              // the last part may have idle warps; they still reach every barrier
    const int KP = hd + 2;
    __half* sK = (__half*)sh;
    __half* sV = sK + 32 * KP;
    int* srw = (int*)(sV + 32 * 34);
    float* qh = (float*)(srw + 32) + warp * (hd + lpmax + lpmax / 8);
    float* kq = qh + hd;
    float* cs = kq + lpmax;
    const int o0 = offs[col], L = offs[col + 1] - o0, Lp = (L + 31) / 32 * 32;
    const int* rw = rows + o0;
    const float* qp = Q + ((size_t)col * n_head + (on ? h : 0)) * hd;
    for (int d = lane; d < hd; d += 32) qh[d] = RND(qp[d]);
    for (int c0 = 0; c0 < Lp; c0 += 32) {
        __syncthreads();
        if (threadIdx.x < 32) srw[threadIdx.x] = (c0 + threadIdx.x < L) ? rw[c0 + threadIdx.x] : rw[0];
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * (hd / 2); i += nt) {
            const int r = i / (hd / 2), q = i % (hd / 2);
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
                for (int j = 0; j < 4; ++j)              // REFV 0: f16*f16 is exact in f32, so the FMA equals mul + add
                    for (int e = 0; e < 8; ++e) s[j][e] = fmaf(__half2float(kr[i + j * 8 + e]), qh[i + j * 8 + e], s[j][e]);
            r = reduce27(s);
        }
        float wp = r * scale;
        wp = wp + (t < L ? 0.0f : -INFINITY);
        kq[t] = wp;
    }
    __syncwarp();
    float mx = -INFINITY;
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
    for (int t = lane; t < Lp; t += 32) kq[t] = RND(kq[t] * sinv);
    __syncwarp();
    for (int d0 = 0; d0 < hd; d0 += 32) {
        float s[4][8];
        for (int j = 0; j < 4; ++j) for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
        for (int c0 = 0; c0 < Lp; c0 += 32) {
            __syncthreads();
            if (threadIdx.x < 32) srw[threadIdx.x] = (c0 + threadIdx.x < L) ? rw[c0 + threadIdx.x] : rw[0];
            __syncthreads();
            for (int i = threadIdx.x; i < 1024; i += nt) {
                const int dd = i / 32, tt = i % 32;
                sV[dd * 34 + tt] = Vc[((size_t)kvh * hd + d0 + dd) * ctx + srw[tt]];
            }
            __syncthreads();
            const __half* vr = sV + lane * 34;
            for (int j = 0; j < 4; ++j)
                for (int e = 0; e < 8; ++e) {
                    const int t = c0 + j * 8 + e;
                    s[j][e] = fmaf(t < L ? __half2float(vr[j * 8 + e]) : 0.0f, kq[t], s[j][e]);
                }
        }
        if (on) out[((size_t)col * n_head + h) * hd + d0 + lane] = reduce27(s);
    }
}

// Doorbells. Launched with one thread. `flag` and `err` live in mapped pinned host memory; values only grow.
extern "C" __global__ void post_flag(volatile int* flag, int v) {
    __threadfence_system();
    *flag = v;
    __threadfence_system();
}
// Spins until *flag >= v. Bounded in SM clock cycles (Windows resets the GPU after 2 s in one kernel). On timeout it sets
// *err, every later wait returns at once, and the Python side discards the pass and repeats it with event handshakes.
extern "C" __global__ void wait_flag(volatile int* flag, int v, volatile int* err, long long cycles) {
    const long long t0 = clock64();
    while (*flag - v < 0) {
        if (*err) return;
        if (clock64() - t0 > cycles) { *err = v; break; }
    }
    __threadfence_system();
}
