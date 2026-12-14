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
    if ((t & 31) == 0 && local_sum != 0.0f) atomicAdd(&xtot[b], local_sum);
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

extern "C" {

void fk_had_quant(hipStream_t s, const float * x, const uint32_t * sign_bits, int K, int rot_in, int B,
                  int8_t * xq, float * xd, float * xtot, int xs) {
    hipMemsetAsync(xtot, 0, (size_t) B * sizeof(float), s);
    const int bsize = rot_in > 1 ? rot_in : K;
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
