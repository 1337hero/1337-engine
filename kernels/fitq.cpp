// FITQ v1 RDNA4 (gfx1201, wave32) kernels: fused sign+FWHT+int8 quant, plain8/t4/t6 IU8 WMMA,
// grouped MoE top-k expert dispatch, and wave-register H_128 output unrotation.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef int      v2i __attribute__((ext_vector_type(2)));
typedef int      v8i __attribute__((ext_vector_type(8)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float fmax_wave(float x) {
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor(x, off, 32));
    return x;
}

static __device__ __forceinline__ float fsum_wave(float x) {
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor(x, off, 32);
    return x;
}

// Sign-flip + in-LDS Fast Walsh-Hadamard (rot_in in {128, 256, 512, 1024, 2048, 4096, 8192}, or 1)
// followed by per-32-element int8 activation quantisation + per-row total sum for zero-overhead centre offset.
// Grid: (K / rot_eff, B), Block: 256. Also accumulates block sums into xtot[b] via atomicAdd.
__global__ void k_fitq_had_quant(const float * __restrict__ x, const uint32_t * __restrict__ sign_bits,
                                 int K, int rot_in, int8_t * __restrict__ xq, float * __restrict__ xd,
                                 float * __restrict__ xtot, int xs) {
    extern __shared__ float sh[];
    const int seg = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int bsize = rot_in > 1 ? rot_in : K;
    const int base = seg * bsize;
    const float * xrow = x + (int64_t) b * K + base;
    const float scale = rot_in > 1 ? rsqrtf((float) rot_in) : 1.0f;

    for (int i = t; i < bsize; i += 256) {
        float v = xrow[i] * scale;
        if (rot_in > 1 && sign_bits) {
            const int idx = base + i;
            if ((sign_bits[idx >> 5] >> (idx & 31)) & 1u) v = -v;
        }
        sh[i] = v;
    }
    __syncthreads();

    if (rot_in > 1) {
        for (int h = 1; h < bsize; h <<= 1) {
            const int pairs = bsize >> 1;
            for (int p = t; p < pairs; p += 256) {
                const int j = ((p / h) * (2 * h)) + (p % h);
                const float a = sh[j], c = sh[j + h];
                sh[j]     = a + c;
                sh[j + h] = a - c;
            }
            __syncthreads();
        }
    }

    float local_sum = 0.0f;
    for (int i = t; i < bsize; i += 256) {
        const float v = sh[i];
        float amax = fabsf(v);
        amax = fmax_wave(amax);
        const float d = amax * (1.0f / 127.0f);
        const int q = d > 0.0f ? __builtin_amdgcn_cvt_pkrtz(v / d, 0.0f)[0] : 0;
        const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
        const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        (void) q;
        const int blk = (base + i) >> 5;
        const int lane = i & 31;
        const int64_t cell = (int64_t) blk * xs + b;
        xq[cell * 32 + lane] = qs;
        const float qsum = fsum_wave((float) qs);
        if (lane == 0) {
            xd[cell] = d;
            local_sum += d * qsum;
        }
    }
    local_sum = fsum_wave(local_sum);
    __shared__ float wtot[8];
    if ((t & 31) == 0) wtot[t >> 5] = local_sum;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += wtot[w];
        if (K == bsize) {
            xtot[b] = tot;
        } else if (tot != 0.0f) {
            atomicAdd(&xtot[b], tot);
        }
    }
}

// Wave-register H_128 + out_signs on y[B, rows] (rows % 128 == 0). Grid: (rows / 128, B), Block: 32.
__global__ void k_fitq_had_out128(float * __restrict__ y, const uint32_t * __restrict__ out_signs,
                                  int rows, int y_stride) {
    const int g = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    const int r0 = g * 128;
    float * yrow = y + (int64_t) b * y_stride + r0;
    float v0 = yrow[4 * l + 0], v1 = yrow[4 * l + 1], v2 = yrow[4 * l + 2], v3 = yrow[4 * l + 3];

    // h = 1, 2 intra-lane butterflies
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }

    // h = 4, 8, 16, 32, 64 across the 32 lanes (mask = 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
        const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
        const bool upper = (l & mask) != 0;
        v0 = upper ? p0 - v0 : v0 + p0;
        v1 = upper ? p1 - v1 : v1 + p1;
        v2 = upper ? p2 - v2 : v2 + p2;
        v3 = upper ? p3 - v3 : v3 + p3;
    }

    const float sc = 0.08838834764831845f; // 1 / sqrt(128)
    float out4[4] = {v0 * sc, v1 * sc, v2 * sc, v3 * sc};
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        const int r = r0 + 4 * l + e;
        if (out_signs && ((out_signs[r >> 5] >> (r & 31)) & 1u)) out4[e] = -out4[e];
        yrow[4 * l + e] = out4[e];
    }
}

// FITQ plain8 GEMM in rotated basis: u8 weights (centre = 128 -> flip MSB to int8, zero offset term!).
// Wait: u8 - 128 is exact int8 in [-128, 127], and (q ^ 0x80808080) turns u8 in [0,255] into int8(q - 128)!
// Check: q=0 -> 0x80 = -128; q=128 -> 0x00 = 0; q=255 -> 0x7f = +127! ZERO xtot offset needed!
template <int NW>
__global__ void k_fitq_plain8(const uint8_t * __restrict__ U8, const _Float16 * __restrict__ s_row,
                              const int8_t * __restrict__ xq, const float * __restrict__ xd,
                              int xs, int b_off, float * __restrict__ y, int cols, int N, int y_stride) {
    const int64_t tile = blockIdx.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int nb = cols / 32;
    const uint8_t * wrow = U8 + (tile * 16 + lo) * cols + hi * 8;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        v2i a0, a1, b0, b1;
        memcpy(&a0, wrow + blk * 32, 8);
        memcpy(&a1, wrow + blk * 32 + 16, 8);
        a0[0] ^= (int) 0x80808080u; a0[1] ^= (int) 0x80808080u;
        a1[0] ^= (int) 0x80808080u; a1[1] ^= (int) 0x80808080u;
        const int64_t cell = (int64_t) blk * xs + b_off + lo;
        const float dx = xd[cell];
        memcpy(&b0, xq + cell * 32 + hi * 8, 8);
        memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    if (NW > 1) {
        __shared__ float sum[NW][32][8];
        for (int e = 0; e < 8; e++) sum[wid][lane][e] = acc[e];
        __syncthreads();
        if (wid > 0) return;
        for (int w = 1; w < NW; w++)
            for (int e = 0; e < 8; e++) acc[e] += sum[w][lane][e];
    }
    if (lo < N) {
        v8h sr;
        memcpy(&sr, s_row + tile * 16 + hi * 8, 16);
        for (int e = 0; e < 8; e++) {
            const int64_t m = tile * 16 + hi * 8 + e;
            y[(int64_t) lo * y_stride + m] = acc[e] * (float) sr[e];
        }
    }
}

// Per-lane branchless RDNA4 split-trellis decode of one 16x16 tile into unsigned uint8 fragment v2i {r0, r1}.
template <bool IS_T6>
static __device__ __forceinline__ v2i decode_fitq_tile_lane(const uint32_t * __restrict__ tw, int m, int hi) {
    const uint32_t w_prev = tw[(m + 15) & 15];
    const uint32_t w_curr = tw[m];
    const uint64_t comb   = ((uint64_t) w_prev << 32) | (uint64_t) w_curr;
    const uint32_t st0    = hi ? (uint32_t) (comb >> 8) : (uint32_t) (comb >> 24);
    const uint32_t st1    = hi ? w_curr                 : (uint32_t) (comb >> 16);

    uint32_t f0, f1;
    if constexpr (!IS_T6) {
        const uint32_t fw = tw[16 + m];
        f0 = (fw >> (4 * hi))     & 0x03030303u;
        f1 = (fw >> (4 * hi + 2)) & 0x03030303u;
    } else {
        const uint32_t fw = tw[16 + 2 * m + hi];
        f0 = fw        & 0x0F0F0F0Fu;
        f1 = (fw >> 4) & 0x0F0F0F0Fu;
    }

    const uint32_t k0_0 = hi ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k1_0 = hi ? 0x30541CA5u : 0xCA260199u;
    const uint32_t k0_1 = hi ? 0xED744423u : 0x56A38BFBu;
    const uint32_t k1_1 = hi ? 0x6764AA37u : 0xE0A3BAE7u;

    const uint32_t A0 = st0 * k0_0, B0 = st0 * k1_0;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
    const uint32_t A1 = st1 * k0_1, B1 = st1 * k1_1;
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);

    constexpr uint32_t SC = IS_T6 ? 4u : 1u;
    constexpr uint32_t DL = IS_T6 ? 3u : 4u;
    const uint32_t r0 = SC * c0 + DL * f0;
    const uint32_t r1 = SC * c1 + DL * f1;
    return (v2i) {(int) r0, (int) r1};
}

template <bool IS_T6, int NW>
__global__ void k_fitq_packed(const uint32_t * __restrict__ streams, const _Float16 * __restrict__ s_row,
                              float unit, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                              const float * __restrict__ xtot, int xs, int b_off,
                              float * __restrict__ y, int cols, int N, int y_stride) {
    constexpr int W = IS_T6 ? 48 : 32;
    constexpr float CENTRE = IS_T6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const int64_t tr = blockIdx.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int nb = cols / 32, ntc = cols / 16;
    const uint32_t * trow = streams + tr * (int64_t) ntc * W;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane<IS_T6>(trow + (2 * blk) * W,     lo, hi);
        const v2i a1 = decode_fitq_tile_lane<IS_T6>(trow + (2 * blk + 1) * W, lo, hi);
        const int64_t cell = (int64_t) blk * xs + b_off + lo;
        const float dx = xd[cell];
        v2i b0, b1;
        memcpy(&b0, xq + cell * 32 + hi * 8, 8);
        memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    if (NW > 1) {
        __shared__ float sum[NW][32][8];
        for (int e = 0; e < 8; e++) sum[wid][lane][e] = acc[e];
        __syncthreads();
        if (wid > 0) return;
        for (int w = 1; w < NW; w++)
            for (int e = 0; e < 8; e++) acc[e] += sum[w][lane][e];
    }
    if (lo < N) {
        const float corr = CENTRE * xtot[b_off + lo];
        v8h sr;
        memcpy(&sr, s_row + tr * 16 + hi * 8, 16);
        for (int e = 0; e < 8; e++) {
            const int64_t m = tr * 16 + hi * 8 + e;
            y[(int64_t) lo * y_stride + m] = (acc[e] - corr) * unit * (float) sr[e];
        }
    }
}

// Grouped MoE expert dispatch supporting per-expert mixed t4/t6 codes within the same layer!
template <int NW>
__global__ void k_fitq_moe_pairs(const uint32_t * __restrict__ all_streams, const int64_t * __restrict__ exp_word_off,
                                 const uint8_t * __restrict__ exp_is_t6, const _Float16 * __restrict__ all_srow,
                                 const float * __restrict__ exp_units, int rows, int cols,
                                 const int32_t * __restrict__ tok_idx, const int32_t * __restrict__ exp_ids,
                                 const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                 const float * __restrict__ xtot, int xs, float * __restrict__ y) {
    const int64_t tr = blockIdx.x;
    const int p = blockIdx.y;
    const int b = tok_idx[p];
    const int e_id = exp_ids[p];
    const bool is_t6 = exp_is_t6[e_id] != 0;
    const int w_words = is_t6 ? 48 : 32;
    const float centre = is_t6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int nb = cols / 32, ntc = cols / 16;

    const uint32_t * trow = all_streams + exp_word_off[e_id] + tr * (int64_t) ntc * w_words;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        const v2i a0 = is_t6 ? decode_fitq_tile_lane<true>(trow + (2 * blk) * 48, lo, hi)
                             : decode_fitq_tile_lane<false>(trow + (2 * blk) * 32, lo, hi);
        const v2i a1 = is_t6 ? decode_fitq_tile_lane<true>(trow + (2 * blk + 1) * 48, lo, hi)
                             : decode_fitq_tile_lane<false>(trow + (2 * blk + 1) * 32, lo, hi);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo == 0) {
            const int64_t cell = (int64_t) blk * xs + b;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        if (lo == 0) {
            for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
        }
    }
    __shared__ float sum[NW][2][8];
    if (lo == 0) {
        for (int e = 0; e < 8; e++) sum[wid][hi][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo == 0) {
        for (int w = 1; w < NW; w++)
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][e];
        const float corr = centre * xtot[b];
        const float unit = exp_units[e_id];
        v8h sr;
        memcpy(&sr, all_srow + (int64_t) e_id * rows + tr * 16 + hi * 8, 16);
        float * ydst = y + (int64_t) p * rows + tr * 16 + hi * 8;
        for (int e = 0; e < 8; e++) ydst[e] = (acc[e] - corr) * unit * (float) sr[e];
    }
}

// ============================================================================
// Qwen4-35B-A3B model kernels: embed, BF16 GEMM, HC-4, PLE, GDN, QSA, MoE
// ============================================================================

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t) bits << 16);
}

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// In-register wave32 H_128 + optional out_signs on 4 elements per lane.
static __device__ __forceinline__ void wave_had128_signs(float &v0, float &v1, float &v2, float &v3,
                                                         const uint32_t * __restrict__ out_signs, int r0, int l) {
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
        const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
        const bool upper = (l & mask) != 0;
        v0 = upper ? p0 - v0 : v0 + p0;
        v1 = upper ? p1 - v1 : v1 + p1;
        v2 = upper ? p2 - v2 : v2 + p2;
        v3 = upper ? p3 - v3 : v3 + p3;
    }
    const float sc = 0.08838834764831845f; // 1 / sqrt(128)
    v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
    if (out_signs) {
        const int base = r0 + 4 * l;
        if ((out_signs[(base + 0) >> 5] >> ((base + 0) & 31)) & 1u) v0 = -v0;
        if ((out_signs[(base + 1) >> 5] >> ((base + 1) & 31)) & 1u) v1 = -v1;
        if ((out_signs[(base + 2) >> 5] >> ((base + 2) & 31)) & 1u) v2 = -v2;
        if ((out_signs[(base + 3) >> 5] >> ((base + 3) & 31)) & 1u) v3 = -v3;
    }
}

// int8row embedding lookup + broadcast into 4 HC streams: h4[B, 4*D].
__global__ void k_fitq_embed_int8row(const uint8_t * __restrict__ u8_w, const _Float16 * __restrict__ scale,
                                     const int32_t * __restrict__ tokens, float * __restrict__ h4, int D) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    const int tok = tokens[b];
    const float sc = (float) scale[tok];
    const float v = ((float) u8_w[(int64_t) tok * D + d] - 128.0f) * sc;
    float * dst = h4 + (int64_t) b * 4 * D + d;
    dst[0 * D] = v;
    dst[1 * D] = v;
    dst[2 * D] = v;
    dst[3 * D] = v;
}

// Exact BF16 dense GEMM: y[B, y_stride] = x[B, K] @ W[M, K]^T. Grid: (M, B), Block: NT.
template <int NT>
__global__ void k_fitq_bf16_gemm(const uint16_t * __restrict__ w, const float * __restrict__ x,
                                 float * __restrict__ y, int K, int y_stride) {
    const int m = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const uint16_t * wrow = w + (int64_t) m * K;
    const float * xrow = x + (int64_t) b * K;
    float acc = 0.0f;
    for (int k = t; k < K; k += NT) acc += xrow[k] * bf16_to_f32(wrow[k]);
    acc = fsum_wave(acc);
    __shared__ float sh[NT / 32];
    if ((t & 31) == 0) sh[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < NT / 32; i++) sum += sh[i];
        y[(int64_t) b * y_stride + m] = sum;
    }
}

// Per-stream zero-centered RMSNorm on [B, 4, 2048], outputting normed and scaled (= normed * 0.25).
__global__ void k_fitq_hc_norm(const float * __restrict__ x, const uint16_t * __restrict__ w,
                               float * __restrict__ normed, float * __restrict__ scaled, float eps) {
    const int s = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int off = s * 2048;
    const float * xrow = x + (int64_t) b * 8192 + off;
    const uint16_t * wrow = w + off;
    float ss = 0.0f;
    for (int i = t; i < 2048; i += 256) {
        const float v = xrow[i];
        ss += v * v;
    }
    ss = fsum_wave(ss);
    __shared__ float sh[8];
    if ((t & 31) == 0) sh[t >> 5] = ss;
    __syncthreads();
    __shared__ float rs_sh;
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += sh[i];
        rs_sh = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rs = rs_sh;
    float * ndst = normed + (int64_t) b * 8192 + off;
    float * sdst = scaled + (int64_t) b * 8192 + off;
    for (int i = t; i < 2048; i += 256) {
        const float nv = xrow[i] * rs * (1.0f + bf16_to_f32(wrow[i]));
        ndst[i] = nv;
        sdst[i] = nv * 0.25f;
    }
}

__global__ void k_fitq_silu_inplace(float * __restrict__ x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = silu_f(x[i]);
}

__global__ void k_fitq_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_fitq_hc_mix_combine(const float * __restrict__ mix_logits, const float * __restrict__ normed,
                                      float * __restrict__ mixed) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const float * lrow = mix_logits + (int64_t) b * 8192 + d;
    const float * nrow = normed + (int64_t) b * 8192 + d;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        acc += sigmoid_f(lrow[s * 2048]) * nrow[s * 2048];
    }
    mixed[(int64_t) b * 2048 + d] = acc * 0.25f;
}

__global__ void k_fitq_hc_inject(float * __restrict__ hidden, const float * __restrict__ own,
                                 const float * __restrict__ peer, const float * __restrict__ inj_logits) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const float sub = own[(int64_t) b * 2048 + d] + (peer ? peer[(int64_t) b * 2048 + d] : 0.0f);
    float * hrow = hidden + (int64_t) b * 8192 + d;
    const float * irow = inj_logits + (int64_t) b * 4;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        hrow[s * 2048] += sub * (2.0f * sigmoid_f(irow[s]));
    }
}

// PLE packedrow t4 (d=128) GPU gather across local shards on this rank.
// Grid: (16, B), Block: 32 (1 wave decodes 128 floats = 32 steps x 4 values).
__global__ void k_fitq_ple_gather_t4(const uint32_t * const * __restrict__ shard_streams,
                                     const _Float16 * const * __restrict__ shard_scales,
                                     const int64_t * __restrict__ row_ids, float * __restrict__ out,
                                     int shard_base, int n_local_shards, int shard_rows, float unit) {
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int64_t rid = row_ids[b * 16 + h];
    const int sh = (int) (rid / shard_rows);
    const int lo = (int) (rid - (int64_t) sh * shard_rows);
    float * dst = out + (int64_t) b * 2048 + h * 128 + 4 * lane;

    if (sh < shard_base || sh >= shard_base + n_local_shards) {
        dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
        return;
    }
    const int lsh = sh - shard_base;
    const uint32_t * rw = shard_streams[lsh] + (int64_t) lo * 16;
    const float sc = (float) shard_scales[lsh][lo];

    const int m = lane >> 2;
    const int ph = lane & 3;
    const uint32_t w_prev = rw[(m + 7) & 7];
    const uint32_t w_curr = rw[m];
    const uint64_t comb = ((uint64_t) w_prev << 32) | (uint64_t) w_curr;
    const uint32_t st = (uint32_t) (comb >> (24 - 8 * ph));

    const uint32_t fw = rw[8 + m];
    const uint32_t f = (fw >> (2 * ph)) & 0x03030303u;

    static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t A = st * K0[ph];
    const uint32_t Bv = st * K1[ph];
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (Bv & 0x0F0F0F0Fu);
    const uint32_t r = c + 4u * f;

    constexpr float CENTRE = 7296.0f / 256.0f;
    const float mult = unit * sc;
    dst[0] = ((float) (r & 0xFFu) - CENTRE) * mult;
    dst[1] = ((float) ((r >> 8) & 0xFFu) - CENTRE) * mult;
    dst[2] = ((float) ((r >> 16) & 0xFFu) - CENTRE) * mult;
    dst[3] = ((float) ((r >> 24) & 0xFFu) - CENTRE) * mult;
}

// PLE per-stream norms + signed-sqrt gate + gated_value + norm_conv. Grid: (4, B), Block: 256.
__global__ void k_fitq_ple_gate(const float * __restrict__ key_raw, const float * __restrict__ val,
                                const float * __restrict__ hidden,
                                const uint16_t * __restrict__ n_key, const uint16_t * __restrict__ n_qry,
                                const uint16_t * __restrict__ n_conv,
                                float * __restrict__ gated_val, float * __restrict__ gv_norm, float eps) {
    const int s = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int off = s * 2048;
    const float * krow = key_raw + (int64_t) b * 8192 + off;
    const float * hrow = hidden + (int64_t) b * 8192 + off;
    const float * vrow = val + (int64_t) b * 2048;
    const uint16_t * nk = n_key + off;
    const uint16_t * nq = n_qry + off;
    const uint16_t * nc = n_conv + off;

    float sk = 0.0f, sq = 0.0f;
    for (int i = t; i < 2048; i += 256) {
        const float kv = krow[i], hv = hrow[i];
        sk += kv * kv;
        sq += hv * hv;
    }
    sk = fsum_wave(sk); sq = fsum_wave(sq);
    __shared__ float shk[8], shq[8], rsk_s, rsq_s;
    if ((t & 31) == 0) { shk[t >> 5] = sk; shq[t >> 5] = sq; }
    __syncthreads();
    if (t == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; i++) { tk += shk[i]; tq += shq[i]; }
        rsk_s = rsqrtf(tk * (1.0f / 2048.0f) + eps);
        rsq_s = rsqrtf(tq * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rsk = rsk_s, rsq = rsq_s;

    float dot = 0.0f;
    for (int i = t; i < 2048; i += 256) {
        const float kn = krow[i] * rsk * (1.0f + bf16_to_f32(nk[i]));
        const float qn = hrow[i] * rsq * (1.0f + bf16_to_f32(nq[i]));
        dot += kn * qn;
    }
    dot = fsum_wave(dot);
    if ((t & 31) == 0) shk[t >> 5] = dot;
    __syncthreads();
    __shared__ float sg_s;
    if (t == 0) {
        float td = 0.0f;
        for (int i = 0; i < 8; i++) td += shk[i];
        float g = td * rsqrtf(2048.0f);
        const float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        sg_s = sigmoid_f(g);
    }
    __syncthreads();
    const float sg = sg_s;

    float sc = 0.0f;
    float * gvdst = gated_val + (int64_t) b * 8192 + off;
    for (int i = t; i < 2048; i += 256) {
        const float gv = sg * vrow[i];
        gvdst[i] = gv;
        sc += gv * gv;
    }
    sc = fsum_wave(sc);
    if ((t & 31) == 0) shk[t >> 5] = sc;
    __syncthreads();
    if (t == 0) {
        float tc = 0.0f;
        for (int i = 0; i < 8; i++) tc += shk[i];
        rsk_s = rsqrtf(tc * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rsc = rsk_s;
    float * gndst = gv_norm + (int64_t) b * 8192 + off;
    for (int i = t; i < 2048; i += 256) {
        gndst[i] = gvdst[i] * rsc * (1.0f + bf16_to_f32(nc[i]));
    }
}

// PLE dilated (d=3, k=4) causal depthwise conv1d + silu + residual add into hidden[B, 8192].
// conv_state holds [9, 8192] ring buffer of past gv_norm rows. Grid: (8192 / 256), Block: 256.
__global__ void k_fitq_ple_conv_add(const float * __restrict__ gated_val, const float * __restrict__ gv_norm,
                                    const uint16_t * __restrict__ conv_w, float * __restrict__ conv_state,
                                    float * __restrict__ hidden, int B, int state_pos, int commit) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    auto read_tap = [&](int b, int shift) -> float {
        if (b >= shift) return gv_norm[(int64_t) (b - shift) * 8192 + c];
        const int gpos = state_pos + b - shift;
        if (gpos >= 0) return conv_state[(int64_t) (gpos % 9) * 8192 + c];
        return 0.0f;
    };

    for (int b = 0; b < B; b++) {
        const float acc = read_tap(b, 9) * w0 + read_tap(b, 6) * w1 + read_tap(b, 3) * w2 + read_tap(b, 0) * w3;
        hidden[(int64_t) b * 8192 + c] += gated_val[(int64_t) b * 8192 + c] + silu_f(acc);
    }
    if (commit) {
        const int b0 = B > 9 ? B - 9 : 0;
        for (int b = b0; b < B; b++) {
            conv_state[(int64_t) ((state_pos + b) % 9) * 8192 + c] = gv_norm[(int64_t) b * 8192 + c];
        }
    }
}

// GDN causal depthwise conv1d (k=4, d=1) + silu. conv_state is [3, conv_dim] ring buffer.
__global__ void k_fitq_gdn_conv(const float * __restrict__ qkv_in, const uint16_t * __restrict__ conv_w,
                                float * __restrict__ conv_state, float * __restrict__ qkv_out,
                                int conv_dim, int B, int state_pos, int commit) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;
    const float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    auto read_tap = [&](int b, int shift) -> float {
        if (b >= shift) return qkv_in[(int64_t) (b - shift) * conv_dim + c];
        const int gpos = state_pos + b - shift;
        if (gpos >= 0) return conv_state[(int64_t) (gpos % 3) * conv_dim + c];
        return 0.0f;
    };

    for (int b = 0; b < B; b++) {
        const float acc = read_tap(b, 3) * w0 + read_tap(b, 2) * w1 + read_tap(b, 1) * w2 + read_tap(b, 0) * w3;
        qkv_out[(int64_t) b * conv_dim + c] = silu_f(acc);
    }
    if (commit) {
        const int b0 = B > 3 ? B - 3 : 0;
        for (int b = b0; b < B; b++) {
            conv_state[(int64_t) ((state_pos + b) % 3) * conv_dim + c] = qkv_in[(int64_t) b * conv_dim + c];
        }
    }
}

// Qwen4 GDN delta-rule recurrence + PLAIN RMSNorm * SIGMOID(z).
// Grid: (hv), Block: 256 (j = tid & 127, half = tid >> 7, 64 state rows per thread).
__global__ void k_fitq_gdn_step(float * __restrict__ state, const float * __restrict__ qkv,
                                const float * __restrict__ z, const float * __restrict__ a_in,
                                const float * __restrict__ b_in, const uint16_t * __restrict__ a_log,
                                const uint16_t * __restrict__ dt_bias, const uint16_t * __restrict__ norm_w,
                                float * __restrict__ out, int hk, int hv, int B, float eps, int commit) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int j = tid & 127;
    const int half = tid >> 7;
    const int i0 = half * 64;
    const int kh = h / (hv / hk);
    const int conv_dim = (2 * hk + hv) * 128;

    float s_loc[64];
    float * s_head = state + (int64_t) h * 16384;
    #pragma unroll 4
    for (int r = 0; r < 64; r++) {
        s_loc[r] = s_head[(i0 + r) * 128 + j];
    }

    const float neg_exp_a = -expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);
    const float nw = bf16_to_f32(norm_w[j]);

    __shared__ float q_sh[128], k_sh[128], red_sh[2][128], wred[8];

    for (int b = 0; b < B; b++) {
        const float * qkv_b = qkv + (int64_t) b * conv_dim;
        if (half == 0) {
            q_sh[j] = qkv_b[kh * 128 + j];
            k_sh[j] = qkv_b[(hk + kh) * 128 + j];
        }
        __syncthreads();

        // L2 normalize q (scaled by 1/sqrt(128)) and k
        float qsq = 0.0f, ksq = 0.0f;
        if (half == 0) {
            qsq = fsum_wave(q_sh[j] * q_sh[j]);
            ksq = fsum_wave(k_sh[j] * k_sh[j]);
            if ((j & 31) == 0) {
                wred[j >> 5] = qsq;
                wred[4 + (j >> 5)] = ksq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float qt = wred[0] + wred[1] + wred[2] + wred[3];
            const float kt = wred[4] + wred[5] + wred[6] + wred[7];
            wred[0] = rsqrtf(qt + eps) * rsqrtf(128.0f);
            wred[1] = rsqrtf(kt + eps);
        }
        __syncthreads();
        if (half == 0) {
            q_sh[j] *= wred[0];
            k_sh[j] *= wred[1];
        }
        __syncthreads();

        const float ax = a_in[(int64_t) b * hv + h] + dtb;
        const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
        const float decay = expf(neg_exp_a * sp);
        const float beta = sigmoid_f(b_in[(int64_t) b * hv + h]);

        float kv_part = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 64; r++) {
            const float sv = s_loc[r] * decay;
            s_loc[r] = sv;
            kv_part += sv * k_sh[i0 + r];
        }
        red_sh[half][j] = kv_part;
        __syncthreads();

        const float v_j = qkv_b[(2 * hk + h) * 128 + j];
        const float delta = (v_j - (red_sh[0][j] + red_sh[1][j])) * beta;

        float o_part = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 64; r++) {
            const float sv = s_loc[r] + k_sh[i0 + r] * delta;
            s_loc[r] = sv;
            o_part += sv * q_sh[i0 + r];
        }
        red_sh[half][j] = o_part;
        __syncthreads();

        if (half == 0) {
            const float oj = red_sh[0][j] + red_sh[1][j];
            float osq = fsum_wave(oj * oj);
            if ((j & 31) == 0) wred[j >> 5] = osq;
            red_sh[0][j] = oj;
        }
        __syncthreads();
        if (tid == 0) {
            const float ot = wred[0] + wred[1] + wred[2] + wred[3];
            wred[0] = rsqrtf(ot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (half == 0) {
            const float zv = z[(int64_t) b * hv * 128 + h * 128 + j];
            out[(int64_t) b * hv * 128 + h * 128 + j] = (red_sh[0][j] * wred[0] * nw) * sigmoid_f(zv);
        }
        __syncthreads();
    }

    if (commit) {
        #pragma unroll 4
        for (int r = 0; r < 64; r++) {
            s_head[(i0 + r) * 128 + j] = s_loc[r];
        }
    }
}

// QSA prep: zero-centered q_norm/k_norm + split-half RoPE (rot=64, theta=1e7) + write KV fp16 cache.
// Grid: (hq + hkv, B), Block: 256 (1 thread per head dim d in 0..256).
__global__ void k_fitq_qsa_prep(const float * __restrict__ qg_in, const float * __restrict__ k_in,
                                const float * __restrict__ v_in,
                                const uint16_t * __restrict__ q_nw, const uint16_t * __restrict__ k_nw,
                                float * __restrict__ q_out, _Float16 * __restrict__ kc, _Float16 * __restrict__ vc,
                                int hq, int hkv, int pos0, float eps, int commit) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const bool is_q = h < hq;
    const int kh = h - hq;
    const float x = is_q ? qg_in[(int64_t) b * hq * 512 + h * 512 + d]
                         : k_in[(int64_t) b * hkv * 256 + kh * 256 + d];
    float sq = fsum_wave(x * x);
    __shared__ float sh[8], vec[64], rs_s;
    if ((d & 31) == 0) sh[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += sh[i];
        rs_s = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float w = 1.0f + bf16_to_f32((is_q ? q_nw : k_nw)[d]);
    float val = x * rs_s * w;
    if (d < 64) vec[d] = val;
    __syncthreads();
    if (d < 64) {
        const int half_i = d & 31;
        const float inv_f = powf(10000000.0f, -((float) (2 * half_i) / 64.0f));
        const float ang = (float) (pos0 + b) * inv_f;
        const float cs = cosf(ang), sn = sinf(ang);
        const float partner = d < 32 ? -vec[d + 32] : vec[d - 32];
        val = val * cs + partner * sn;
    }
    if (is_q) {
        q_out[(int64_t) b * hq * 256 + h * 256 + d] = val;
    } else if (commit) {
        const int64_t dst = (int64_t) (pos0 + b) * hkv * 256 + kh * 256 + d;
        kc[dst] = (_Float16) val;
        vc[dst] = (_Float16) v_in[(int64_t) b * hkv * 256 + kh * 256 + d];
    }
}

// QSA causal GQA attention (online softmax fp32) * sigmoid(gate) -> out[B, hq*256].
// Grid: (hq, B), Block: 256 (1 thread per head dim d in 0..256).
__global__ void k_fitq_qsa_attn(const float * __restrict__ q_in, const float * __restrict__ qg_in,
                                const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
                                float * __restrict__ out, int hq, int hkv, int pos0) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int kh = h / (hq / hkv);
    const int kv_len = pos0 + b + 1;
    const float qd = q_in[(int64_t) b * hq * 256 + h * 256 + d] * (1.0f / 16.0f); // 1 / sqrt(256)

    __shared__ float sh[8], score_s;
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int s = 0; s < kv_len; s++) {
        const int64_t kv_off = (int64_t) s * hkv * 256 + kh * 256 + d;
        const float kd = (float) kc[kv_off];
        float dot = fsum_wave(qd * kd);
        if ((d & 31) == 0) sh[d >> 5] = dot;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; i++) tot += sh[i];
            score_s = tot;
        }
        __syncthreads();
        const float sc = score_s;
        const float m_new = fmaxf(m, sc);
        const float alpha = expf(m - m_new);
        const float p = expf(sc - m_new);
        acc = acc * alpha + p * (float) vc[kv_off];
        l = l * alpha + p;
        m = m_new;
    }

    const float gate = qg_in[(int64_t) b * hq * 512 + h * 512 + 256 + d];
    out[(int64_t) b * hq * 256 + h * 256 + d] = (acc / l) * sigmoid_f(gate);
}

// MoE router: fp32 softmax over 256 experts -> top-8 -> normalize. Grid: (B), Block: 256.
__global__ void k_fitq_moe_route(const float * __restrict__ logits, int32_t * __restrict__ tok_idx,
                                 int32_t * __restrict__ exp_ids, float * __restrict__ exp_weights) {
    const int b = blockIdx.x, t = threadIdx.x;
    const float x = logits[(int64_t) b * 256 + t];

    __shared__ float sh_max[8], sh_sum[8], probs[256];
    float mx = fmax_wave(x);
    if ((t & 31) == 0) sh_max[t >> 5] = mx;
    __syncthreads();
    if (t == 0) {
        float m = sh_max[0];
        for (int i = 1; i < 8; i++) m = fmaxf(m, sh_max[i]);
        sh_max[0] = m;
    }
    __syncthreads();
    const float ex = expf(x - sh_max[0]);
    float sm = fsum_wave(ex);
    if ((t & 31) == 0) sh_sum[t >> 5] = sm;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += sh_sum[i];
        sh_sum[0] = 1.0f / tot;
    }
    __syncthreads();
    probs[t] = ex * sh_sum[0];
    __syncthreads();

    if (t == 0) {
        int best_i[8];
        float best_v[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; k++) {
            float bv = -1.0f;
            int bi = 0;
            for (int e = 0; e < 256; e++) {
                const float pv = probs[e];
                if (pv > bv) { bv = pv; bi = e; }
            }
            best_i[k] = bi;
            best_v[k] = bv;
            wsum += bv;
            probs[bi] = -1.0f;
        }
        const float inv = 1.0f / wsum;
        for (int k = 0; k < 8; k++) {
            const int p = b * 8 + k;
            tok_idx[p] = b;
            exp_ids[p] = best_i[k];
            exp_weights[p] = best_v[k] * inv;
        }
    }
}

// Fused MoE gate_up H_128 unrotation + SwiGLU + per-expert down sign_in + H_256 + int8 quant!
// gu_y: [n_pairs, 512] (256 gate + 256 up per rank at TP=2).
// gu_out_signs: [256, 16] u32 (512 bits per expert). down_in_signs: [256, 8] u32 (256 bits per expert).
// Grid: (n_pairs), Block: 128 (4 waves).
__global__ void k_fitq_moe_swiglu_had_quant(const float * __restrict__ gu_y,
                                            const uint32_t * __restrict__ gu_out_signs,
                                            const uint32_t * __restrict__ down_in_signs,
                                            const int32_t * __restrict__ exp_ids,
                                            int8_t * __restrict__ xq, float * __restrict__ xd,
                                            float * __restrict__ xtot, int xs) {
    const int p = blockIdx.x, t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int e = exp_ids[p];
    const float * yrow = gu_y + (int64_t) p * 512 + wid * 128;
    const uint32_t * gsigns = gu_out_signs + (int64_t) e * 16;

    float v0 = yrow[4 * lane + 0], v1 = yrow[4 * lane + 1], v2 = yrow[4 * lane + 2], v3 = yrow[4 * lane + 3];
    wave_had128_signs(v0, v1, v2, v3, gsigns, wid * 128, lane);

    __shared__ float sh[512];
    sh[wid * 128 + 4 * lane + 0] = v0;
    sh[wid * 128 + 4 * lane + 1] = v1;
    sh[wid * 128 + 4 * lane + 2] = v2;
    sh[wid * 128 + 4 * lane + 3] = v3;
    __syncthreads();

    // SwiGLU + down sign_in + 1/sqrt(256) into sh[0..256]
    const uint32_t * dsigns = down_in_signs + (int64_t) e * 8;
    for (int i = t; i < 256; i += 128) {
        float act = silu_f(sh[i]) * sh[256 + i] * (1.0f / 16.0f);
        if ((dsigns[i >> 5] >> (i & 31)) & 1u) act = -act;
        sh[i] = act;
    }
    __syncthreads();

    // In-LDS H_256 (8 stages, 128 pairs -> 1 pair per thread!)
    for (int h = 1; h < 256; h <<= 1) {
        const int j = ((t / h) * (2 * h)) + (t % h);
        const float a = sh[j], c = sh[j + h];
        sh[j]     = a + c;
        sh[j + h] = a - c;
        __syncthreads();
    }

    // Quantize 256 elements (8 blocks of 32)
    float local_sum = 0.0f;
    for (int i = t; i < 256; i += 128) {
        const float v = sh[i];
        const float amax = fmax_wave(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
        const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        const int blk = i >> 5;
        const int64_t cell = (int64_t) blk * xs + p;
        xq[cell * 32 + lane] = qs;
        const float qsum = fsum_wave((float) qs);
        if (lane == 0) {
            xd[cell] = d;
            local_sum += d * qsum;
        }
    }
    __shared__ float wsum[4];
    if (lane == 0) wsum[wid] = local_sum;
    __syncthreads();
    if (t == 0) xtot[p] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
}

// Fused MoE down H_128 unrotation + weighted sum across top-8 experts -> mlp_out[B, 2048].
// Grid: (16, B), Block: 32.
__global__ void k_fitq_moe_down_unrot_reduce(const float * __restrict__ down_y,
                                             const uint32_t * __restrict__ down_out_signs,
                                             const int32_t * __restrict__ exp_ids,
                                             const float * __restrict__ exp_weights,
                                             float * __restrict__ mlp_out) {
    const int g = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int r0 = g * 128;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < 8; k++) {
        const int p = b * 8 + k;
        const int e = exp_ids[p];
        const float w = exp_weights[p];
        const float * yrow = down_y + (int64_t) p * 2048 + r0;
        float v0 = yrow[4 * lane + 0], v1 = yrow[4 * lane + 1], v2 = yrow[4 * lane + 2], v3 = yrow[4 * lane + 3];
        wave_had128_signs(v0, v1, v2, v3, down_out_signs + (int64_t) e * 64, r0, lane);
        s0 += w * v0; s1 += w * v1; s2 += w * v2; s3 += w * v3;
    }
    float * dst = mlp_out + (int64_t) b * 2048 + r0 + 4 * lane;
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
}

__global__ void k_fitq_shared_swiglu(const float * __restrict__ gate, const float * __restrict__ up,
                                     float * __restrict__ act, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) act[i] = silu_f(gate[i]) * up[i];
}

__global__ void k_fitq_shared_gate_add(float * __restrict__ mlp_out, const float * __restrict__ shared_out,
                                       const float * __restrict__ gate_scalar, int D) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const float g = sigmoid_f(gate_scalar[b]);
    mlp_out[(int64_t) b * D + d] += g * shared_out[(int64_t) b * D + d];
}

extern "C" {

void fk_embed_int8row(hipStream_t s, const uint8_t * u8_w, const void * scale, const int32_t * tokens,
                      float * h4, int D, int B) {
    hipLaunchKernelGGL(k_fitq_embed_int8row, dim3((uint32_t) (D / 128), (uint32_t) B), dim3(128), 0, s,
                       u8_w, (const _Float16 *) scale, tokens, h4, D);
}

void fk_bf16_gemm(hipStream_t s, const uint16_t * w, const float * x, float * y,
                  int M, int K, int B, int y_stride) {
    if (K <= 512) {
        hipLaunchKernelGGL((k_fitq_bf16_gemm<64>), dim3((uint32_t) M, (uint32_t) B), dim3(64), 0, s,
                           w, x, y, K, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_bf16_gemm<256>), dim3((uint32_t) M, (uint32_t) B), dim3(256), 0, s,
                           w, x, y, K, y_stride);
    }
}

void fk_hc_norm(hipStream_t s, const float * x, const uint16_t * w, float * normed, float * scaled,
                int B, float eps) {
    hipLaunchKernelGGL(k_fitq_hc_norm, dim3(4, (uint32_t) B), dim3(256), 0, s, x, w, normed, scaled, eps);
}

void fk_silu_inplace(hipStream_t s, float * x, int n) {
    hipLaunchKernelGGL(k_fitq_silu_inplace, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, s, x, n);
}

void fk_add_inplace(hipStream_t s, float * dst, const float * src, int n) {
    hipLaunchKernelGGL(k_fitq_add_inplace, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, s, dst, src, n);
}

void fk_hc_mix_combine(hipStream_t s, const float * mix_logits, const float * normed, float * mixed, int B) {
    hipLaunchKernelGGL(k_fitq_hc_mix_combine, dim3(8, (uint32_t) B), dim3(256), 0, s, mix_logits, normed, mixed);
}

void fk_hc_inject(hipStream_t s, float * hidden, const float * own, const float * peer,
                  const float * inj_logits, int B) {
    hipLaunchKernelGGL(k_fitq_hc_inject, dim3(8, (uint32_t) B), dim3(256), 0, s, hidden, own, peer, inj_logits);
}

void fk_ple_gather_t4(hipStream_t s, const uint32_t * const * shard_streams, const void * const * shard_scales,
                      const int64_t * row_ids, float * out, int shard_base, int n_local_shards,
                      int shard_rows, float unit, int B) {
    hipLaunchKernelGGL(k_fitq_ple_gather_t4, dim3(16, (uint32_t) B), dim3(32), 0, s,
                       shard_streams, (const _Float16 * const *) shard_scales, row_ids, out,
                       shard_base, n_local_shards, shard_rows, unit);
}

void fk_ple_gate(hipStream_t s, const float * key_raw, const float * val, const float * hidden,
                 const uint16_t * n_key, const uint16_t * n_qry, const uint16_t * n_conv,
                 float * gated_val, float * gv_norm, int B, float eps) {
    hipLaunchKernelGGL(k_fitq_ple_gate, dim3(4, (uint32_t) B), dim3(256), 0, s,
                       key_raw, val, hidden, n_key, n_qry, n_conv, gated_val, gv_norm, eps);
}

void fk_ple_conv_add(hipStream_t s, const float * gated_val, const float * gv_norm, const uint16_t * conv_w,
                     float * conv_state, float * hidden, int B, int state_pos, int commit) {
    hipLaunchKernelGGL(k_fitq_ple_conv_add, dim3(32), dim3(256), 0, s,
                       gated_val, gv_norm, conv_w, conv_state, hidden, B, state_pos, commit);
}

void fk_gdn_conv(hipStream_t s, const float * qkv_in, const uint16_t * conv_w, float * conv_state,
                 float * qkv_out, int conv_dim, int B, int state_pos, int commit) {
    hipLaunchKernelGGL(k_fitq_gdn_conv, dim3((uint32_t) ((conv_dim + 255) / 256)), dim3(256), 0, s,
                       qkv_in, conv_w, conv_state, qkv_out, conv_dim, B, state_pos, commit);
}

void fk_gdn_step(hipStream_t s, float * state, const float * qkv, const float * z, const float * a_in,
                 const float * b_in, const uint16_t * a_log, const uint16_t * dt_bias, const uint16_t * norm_w,
                 float * out, int hk, int hv, int B, float eps, int commit) {
    hipLaunchKernelGGL(k_fitq_gdn_step, dim3((uint32_t) hv), dim3(256), 0, s,
                       state, qkv, z, a_in, b_in, a_log, dt_bias, norm_w, out, hk, hv, B, eps, commit);
}

void fk_qsa_prep(hipStream_t s, const float * qg_in, const float * k_in, const float * v_in,
                 const uint16_t * q_nw, const uint16_t * k_nw, float * q_out, void * kc, void * vc,
                 int hq, int hkv, int pos0, int B, float eps, int commit) {
    hipLaunchKernelGGL(k_fitq_qsa_prep, dim3((uint32_t) (hq + hkv), (uint32_t) B), dim3(256), 0, s,
                       qg_in, k_in, v_in, q_nw, k_nw, q_out, (_Float16 *) kc, (_Float16 *) vc,
                       hq, hkv, pos0, eps, commit);
}

void fk_qsa_attn(hipStream_t s, const float * q_in, const float * qg_in, const void * kc, const void * vc,
                 float * out, int hq, int hkv, int pos0, int B) {
    hipLaunchKernelGGL(k_fitq_qsa_attn, dim3((uint32_t) hq, (uint32_t) B), dim3(256), 0, s,
                       q_in, qg_in, (const _Float16 *) kc, (const _Float16 *) vc, out, hq, hkv, pos0);
}

void fk_moe_route(hipStream_t s, const float * logits, int32_t * tok_idx, int32_t * exp_ids,
                  float * exp_weights, int B) {
    hipLaunchKernelGGL(k_fitq_moe_route, dim3((uint32_t) B), dim3(256), 0, s,
                       logits, tok_idx, exp_ids, exp_weights);
}

void fk_moe_swiglu_had_quant(hipStream_t s, const float * gu_y, const uint32_t * gu_out_signs,
                             const uint32_t * down_in_signs, const int32_t * exp_ids,
                             int8_t * xq, float * xd, float * xtot, int xs, int n_pairs) {
    hipLaunchKernelGGL(k_fitq_moe_swiglu_had_quant, dim3((uint32_t) n_pairs), dim3(128), 0, s,
                       gu_y, gu_out_signs, down_in_signs, exp_ids, xq, xd, xtot, xs);
}

void fk_moe_down_unrot_reduce(hipStream_t s, const float * down_y, const uint32_t * down_out_signs,
                              const int32_t * exp_ids, const float * exp_weights, float * mlp_out, int B) {
    hipLaunchKernelGGL(k_fitq_moe_down_unrot_reduce, dim3(16, (uint32_t) B), dim3(32), 0, s,
                       down_y, down_out_signs, exp_ids, exp_weights, mlp_out);
}

void fk_shared_swiglu(hipStream_t s, const float * gate, const float * up, float * act, int n) {
    hipLaunchKernelGGL(k_fitq_shared_swiglu, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, s,
                       gate, up, act, n);
}

void fk_shared_gate_add(hipStream_t s, float * mlp_out, const float * shared_out,
                        const float * gate_scalar, int D, int B) {
    hipLaunchKernelGGL(k_fitq_shared_gate_add, dim3((uint32_t) (D / 256), (uint32_t) B), dim3(256), 0, s,
                       mlp_out, shared_out, gate_scalar, D);
}

void fk_had_quant(hipStream_t s, const float * x, const uint32_t * sign_bits, int K, int rot_in, int B,
                  int8_t * xq, float * xd, float * xtot, int xs) {
    const int bsize = rot_in > 1 ? rot_in : K;
    if (K != bsize) {
        hipMemsetAsync(xtot, 0, (size_t) B * sizeof(float), s);
    }
    const dim3 grid((uint32_t) (K / bsize), (uint32_t) B);
    hipLaunchKernelGGL(k_fitq_had_quant, grid, dim3(256), (size_t) bsize * sizeof(float), s,
                       x, sign_bits, K, rot_in, xq, xd, xtot, xs);
}

void fk_had_out128(hipStream_t s, float * y, const uint32_t * out_signs, int rows, int B, int y_stride) {
    hipLaunchKernelGGL(k_fitq_had_out128, dim3((uint32_t) (rows / 128), (uint32_t) B), dim3(32), 0, s,
                       y, out_signs, rows, y_stride);
}

void fk_plain8(hipStream_t s, const uint8_t * u8_w, const void * s_row, const int8_t * xq, const float * xd,
               int xs, int b_off, float * y, int64_t rows, int cols, int N, int y_stride) {
    const uint32_t ntr = (uint32_t) (rows / 16);
    if (cols >= 2048) {
        hipLaunchKernelGGL((k_fitq_plain8<8>), dim3(1, ntr), dim3(256), 0, s, u8_w, (const _Float16 *) s_row,
                           xq, xd, xs, b_off, y, cols, N, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_plain8<4>), dim3(1, ntr), dim3(128), 0, s, u8_w, (const _Float16 *) s_row,
                           xq, xd, xs, b_off, y, cols, N, y_stride);
    }
}

void fk_packed(hipStream_t s, int is_t6, const uint32_t * streams, const void * s_row, float unit,
               const int8_t * xq, const float * xd, const float * xtot, int xs, int b_off,
               float * y, int64_t rows, int cols, int N, int y_stride) {
    const uint32_t ntr = (uint32_t) (rows / 16);
    if (is_t6) {
        hipLaunchKernelGGL((k_fitq_packed<true, 8>), dim3(1, ntr), dim3(256), 0, s, streams,
                           (const _Float16 *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_packed<false, 8>), dim3(1, ntr), dim3(256), 0, s, streams,
                           (const _Float16 *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride);
    }
}

void fk_moe_pairs(hipStream_t s, const uint32_t * all_streams, const int64_t * exp_word_off,
                  const uint8_t * exp_is_t6, const void * all_srow, const float * exp_units,
                  int rows, int cols, int n_pairs, const int32_t * tok_idx, const int32_t * exp_ids,
                  const int8_t * xq, const float * xd, const float * xtot, int xs, float * y) {
    const dim3 grid((uint32_t) (rows / 16), (uint32_t) n_pairs);
    hipLaunchKernelGGL((k_fitq_moe_pairs<4>), grid, dim3(128), 0, s, all_streams, exp_word_off, exp_is_t6,
                       (const _Float16 *) all_srow, exp_units, rows, cols, tok_idx, exp_ids, xq, xd, xtot, xs, y);
}

} // extern "C"
