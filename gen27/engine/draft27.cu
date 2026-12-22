// BOLIDE Gen 27 draft kernels, appended to gen26/draft.cu: Q4_0 (the Qwen2.5 0.5B draft; its widths 896 and 4864 are
// multiples of 32, not of 256, which is why llama.cpp stored it as Q4_0/Q8_0). Draft only: plain f32, no exactness needed.
// Planes: QP uint4 [row][nb] (the 16 nibble bytes), DP f16 [row][nb]. One lane = one 32-weight block = one 128-bit load,
// so a warp reads 512 contiguous bytes of a row per step.
template <int R, int NC>
__device__ void gemv_q40p(const uint4* __restrict__ q, const u16* __restrict__ d, const float* __restrict__ x,
                          float* __restrict__ y, int nb, int rows, int cols, int ldx, int ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, c0 = blockIdx.y * NC, nc = min(NC, cols - c0);
    if (row0 >= rows) return;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint4 w[R]; float s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t i = (size_t)min(row0 + r, rows - 1) * nb + b;
            w[r] = __ldg(q + i); s[r] = h2f(__ldg(d + i));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) continue;
            const float4* xp = (const float4*)(x + (size_t)(c0 + c) * ldx + b * 32);
            float t[R];
#pragma unroll
            for (int r = 0; r < R; ++r) t[r] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {                 // word i: bytes 4i..4i+3 -> values 4i.. (low), 16 + 4i.. (high)
                const float4 a = xp[i], e = xp[i + 4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const unsigned v = i == 0 ? w[r].x : i == 1 ? w[r].y : i == 2 ? w[r].z : w[r].w;
#define NB(k) (float)((int)((v >> (k)) & 15u) - 8)
                    t[r] += NB(0) * a.x + NB(8) * a.y + NB(16) * a.z + NB(24) * a.w + NB(4) * e.x + NB(12) * e.y + NB(20) * e.z + NB(28) * e.w;
#undef NB
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][c] += s[r] * t[r];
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
#define Q40(NAME, R, NC) extern "C" __global__ void __launch_bounds__(256) NAME(const uint4* q, const u16* d, const float* x, float* y, \
    int nb, int rows, int cols, int ldx, int ldy) { gemv_q40p<R, NC>(q, d, x, y, nb, rows, cols, ldx, ldy); }
Q40(gemv_q40_1, 4, 1)
Q40(gemv_q40_8, 2, 8)
