#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef int      v2i __attribute__((ext_vector_type(2)));
typedef int      v8i __attribute__((ext_vector_type(8)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef __bf16   v8bf16 __attribute__((ext_vector_type(8)));

// Release counters that hand work between blocks of one launch sit one per 128 B so a set of them
// never shares a cache line.
constexpr int MOE_PAIR_DONE_STRIDE = 32;

static __device__ __forceinline__ float fmax_wave(float x) {
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor(x, off, 32));
    return x;
}

static __device__ __forceinline__ float fsum_wave(float x) {
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor(x, off, 32);
    return x;
}

__global__ void k_fitq_had_quant(const float * __restrict__ x, const uint32_t * __restrict__ sign_bits,
                                 int K, int rot_in, int8_t * __restrict__ xq, float * __restrict__ xd,
                                 float * __restrict__ xtot, int xs) {
    extern __shared__ float sh[];
    const int seg = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int bsize = rot_in > 1 ? rot_in : K;
    const int base = seg * bsize;
    const float * xrow = x + (int64_t) b * K + base;

    if (bsize == 2048 && rot_in == 2048) {
        const int wid = t >> 5, lane = t & 31;
        const float sc = 0.02209708691207961f;
        for (int bi = 0; bi < 8; bi++) {
            const int blk = wid * 8 + bi;
            const int a = blk >> 5;
            const int b_i = blk & 31;
            const int lidx = blk * 32 + lane;
            const int gidx = base + lidx;
            float v = xrow[lidx] * sc;
            if (sign_bits && ((sign_bits[gidx >> 5] >> (gidx & 31)) & 1u)) v = -v;
            #pragma unroll
            for (int m = 1; m <= 16; m <<= 1) {
                const float p = __shfl_xor(v, m, 32);
                v = (lane & m) ? (p - v) : (v + p);
            }
            sh[a * 1024 + b_i * 32 + (lane ^ b_i)] = v;
        }
        __syncthreads();
        for (int pi = 0; pi < 8; pi++) {
            const int pair = wid * 8 + pi;
            const int a = pair >> 5;
            const int c = pair & 31;
            const int sidx = a * 1024 + lane * 32 + (c ^ lane);
            float v = sh[sidx];
            #pragma unroll
            for (int m = 1; m <= 16; m <<= 1) {
                const float p = __shfl_xor(v, m, 32);
                v = (lane & m) ? (p - v) : (v + p);
            }
            sh[sidx] = v;
        }
        __syncthreads();
        float local_sum = 0.0f;
        for (int bi = wid; bi < 32; bi += 8) {
            const int col = lane ^ bi;
            const float x0 = sh[0 * 1024 + bi * 32 + col];
            const float x1 = sh[1 * 1024 + bi * 32 + col];
            const float v[2] = { x0 + x1, x0 - x1 };
            #pragma unroll
            for (int a = 0; a < 2; a++) {
                const float val = v[a];
                const float amax = fmax_wave(fabsf(val));
                const float d = amax * (1.0f / 127.0f);
                const int qi = __float2int_rn(d > 0.0f ? val / d : 0.0f);
                const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
                const int blk = (base >> 5) + a * 32 + bi;
                const int64_t cell = (int64_t) blk * xs + b;
                xq[cell * 32 + lane] = qs;
                if (xtot) {
                    const float qsum = fsum_wave((float) qs);
                    if (lane == 0) {
                        xd[cell] = d;
                        local_sum += d * qsum;
                    }
                } else if (lane == 0) {
                    xd[cell] = d;
                }
            }
        }
        if (xtot) {
            local_sum = fsum_wave(local_sum);
            __shared__ float wtot[8];
            if (lane == 0) wtot[wid] = local_sum;
            __syncthreads();
            if (t == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; w++) tot += wtot[w];
                if (K == bsize) xtot[b] = tot;
                else if (tot != 0.0f) atomicAdd(&xtot[b], tot);
            }
        }
        return;
    }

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
    if (xtot) {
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
}

__global__ void k_fitq_had_quant_2048(const float * __restrict__ x, const uint32_t * __restrict__ sign_bits,
                                      int K, int8_t * __restrict__ xq, float * __restrict__ xd,
                                      float * __restrict__ xtot, int xs) {
    __shared__ float sh[2048];
    const int seg = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int base = seg * 2048;
    const float * xrow = x + (int64_t) b * K + base;
    const float sc = 0.02209708691207961f;

    #pragma unroll
    for (int bi = 0; bi < 2; bi++) {
        const int blk = wid * 2 + bi;
        const int a = blk >> 5;
        const int b_i = blk & 31;
        const int lidx = blk * 32 + lane;
        const int gidx = base + lidx;
        float v = xrow[lidx] * sc;
        if (sign_bits && ((sign_bits[gidx >> 5] >> (gidx & 31)) & 1u)) v = -v;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[a * 1024 + b_i * 32 + (lane ^ b_i)] = v;
    }
    __syncthreads();

    #pragma unroll
    for (int pi = 0; pi < 2; pi++) {
        const int pair = wid * 2 + pi;
        const int a = pair >> 5;
        const int c = pair & 31;
        const int sidx = a * 1024 + lane * 32 + (c ^ lane);
        float v = sh[sidx];
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[sidx] = v;
    }
    __syncthreads();

    float local_sum = 0.0f;
    #pragma unroll
    for (int bi = wid; bi < 32; bi += 32) {
        const int col = lane ^ bi;
        const float x0 = sh[0 * 1024 + bi * 32 + col];
        const float x1 = sh[1 * 1024 + bi * 32 + col];
        const float v[2] = { x0 + x1, x0 - x1 };
        #pragma unroll
        for (int a = 0; a < 2; a++) {
            const float val = v[a];
            const float amax = fmax_wave(fabsf(val));
            const float d = amax * (1.0f / 127.0f);
            const int qi = __float2int_rn(d > 0.0f ? val / d : 0.0f);
            const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            const int blk = (base >> 5) + a * 32 + bi;
            const int64_t cell = (int64_t) blk * xs + b;
            xq[cell * 32 + lane] = qs;
            if (xtot) {
                const float qsum = fsum_wave((float) qs);
                if (lane == 0) {
                    xd[cell] = d;
                    local_sum += d * qsum;
                }
            } else if (lane == 0) {
                xd[cell] = d;
            }
        }
    }
    if (xtot) {
        local_sum = fsum_wave(local_sum);
        __shared__ float wtot[32];
        if (lane == 0) wtot[wid] = local_sum;
        __syncthreads();
        if (t == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 32; w++) tot += wtot[w];
            if (K == 2048) xtot[b] = tot;
            else if (tot != 0.0f) atomicAdd(&xtot[b], tot);
        }
    }
}

// The 2048-point rotated quant of `k_fitq_had_quant_2048` for a 512-thread block: same
// radix-32 stages, same block/word mapping, same per-32 amax and same `wtot` sum order, so the
// bytes written match the 1024-thread kernel exactly. Used by the kernels that ride it on an
// epilogue (`k_fitq_hc_up_combine_impl`).
static __device__ __forceinline__ void had_quant_2048_body16w(
    const float * __restrict__ xrow, const uint32_t * __restrict__ sign_bits,
    int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xtot, int xs, int b,
    float * __restrict__ sh, float * __restrict__ wtot) {
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
    const float sc = 0.02209708691207961f;
    for (int blk = wid; blk < 64; blk += 16) {
        const int a = blk >> 5;
        const int b_i = blk & 31;
        const int lidx = blk * 32 + lane;
        float v = xrow[lidx] * sc;
        if (sign_bits && ((sign_bits[lidx >> 5] >> (lidx & 31)) & 1u)) v = -v;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[a * 1024 + b_i * 32 + (lane ^ b_i)] = v;
    }
    __syncthreads();
    for (int pair = wid; pair < 64; pair += 16) {
        const int a = pair >> 5;
        const int c = pair & 31;
        const int sidx = a * 1024 + lane * 32 + (c ^ lane);
        float v = sh[sidx];
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[sidx] = v;
    }
    __syncthreads();
    for (int bi = wid; bi < 32; bi += 16) {
        const int col = lane ^ bi;
        const float x0 = sh[bi * 32 + col];
        const float x1 = sh[1024 + bi * 32 + col];
        const float vs[2] = { x0 + x1, x0 - x1 };
        float local = 0.0f;
        #pragma unroll
        for (int a = 0; a < 2; a++) {
            const float val = vs[a];
            const float amax = fmax_wave(fabsf(val));
            const float d = amax * (1.0f / 127.0f);
            const int qi = __float2int_rn(d > 0.0f ? val / d : 0.0f);
            const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            const int blk = a * 32 + bi;
            const int64_t cell = (int64_t) blk * xs + b;
            xq[cell * 32 + lane] = qs;
            const float qsum = fsum_wave((float) qs);
            if (lane == 0) {
                xd[cell] = d;
                local += d * qsum;
            }
        }
        if (lane == 0) wtot[bi] = local;
    }
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 32; w++) tot += wtot[w];
        if (xtot) xtot[b] = tot;
    }
    __syncthreads();
}

// The K=2048 rotated quant of `k_fitq_had_quant_2048` for a 1024-thread block (32 warps), same
// radix-32 stages and `wtot` order, so it is bit-identical to that kernel.
static __device__ __forceinline__ void had_quant_2048_body32w(
    const float * __restrict__ xrow, const uint32_t * __restrict__ sign_bits,
    int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xtot, int xs, int b,
    float * __restrict__ sh, float * __restrict__ wtot) {
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
    const float sc = 0.02209708691207961f;
    #pragma unroll
    for (int bi = 0; bi < 2; bi++) {
        const int blk = wid * 2 + bi;
        const int a = blk >> 5;
        const int b_i = blk & 31;
        const int lidx = blk * 32 + lane;
        float v = xrow[lidx] * sc;
        if (sign_bits && ((sign_bits[lidx >> 5] >> (lidx & 31)) & 1u)) v = -v;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[a * 1024 + b_i * 32 + (lane ^ b_i)] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int pi = 0; pi < 2; pi++) {
        const int pair = wid * 2 + pi;
        const int a = pair >> 5;
        const int c = pair & 31;
        const int sidx = a * 1024 + lane * 32 + (c ^ lane);
        float v = sh[sidx];
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[sidx] = v;
    }
    __syncthreads();
    float local_sum = 0.0f;
    const int bi = wid;
    const int col = lane ^ bi;
    const float x0 = sh[bi * 32 + col];
    const float x1 = sh[1024 + bi * 32 + col];
    const float vs[2] = { x0 + x1, x0 - x1 };
    #pragma unroll
    for (int a = 0; a < 2; a++) {
        const float val = vs[a];
        const float amax = fmax_wave(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const int qi = __float2int_rn(d > 0.0f ? val / d : 0.0f);
        const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        const int blk = a * 32 + bi;
        const int64_t cell = (int64_t) blk * xs + b;
        xq[cell * 32 + lane] = qs;
        const float qsum = fsum_wave((float) qs);
        if (lane == 0) {
            xd[cell] = d;
            local_sum += d * qsum;
        }
    }
    if (lane == 0) wtot[bi] = local_sum;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 32; w++) tot += wtot[w];
        if (xtot) xtot[b] = tot;
    }
    __syncthreads();
}

static __device__ __forceinline__ float wave_quant32_store(
    float v0, float v1, float v2, float v3, int base, int b, int xs,
    int8_t * __restrict__ xq, float * __restrict__ xd, int l) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    auto qclamp = [&](float v) -> int8_t {
        const int q = __float2int_rn(v * inv_d);
        return (int8_t) (q < -127 ? -127 : (q > 127 ? 127 : q));
    };
    const int8_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    const uint32_t packed = (uint32_t) (uint8_t) q0
                          | ((uint32_t) (uint8_t) q1 << 8)
                          | ((uint32_t) (uint8_t) q2 << 16)
                          | ((uint32_t) (uint8_t) q3 << 24);
    const int blk = (base >> 5) + (l >> 3);
    const int64_t cell = (int64_t) blk * xs + b;
    *(uint32_t *) (xq + cell * 32 + ((l & 7) << 2)) = packed;
    if ((l & 7) == 0) xd[cell] = d;
    float qs = (float) ((int) q0 + (int) q1 + (int) q2 + (int) q3);
    qs += __shfl_xor(qs, 1, 32);
    qs += __shfl_xor(qs, 2, 32);
    qs += __shfl_xor(qs, 4, 32);
    float wsum = ((l & 7) == 0) ? (d * qs) : 0.0f;
    return fsum_wave(wsum);
}

static __device__ __forceinline__ float wave_had128_quant_store(
    float x0, float x1, float x2, float x3,
    const uint32_t * __restrict__ sign_bits, int base, int b, int xs,
    int8_t * __restrict__ xq, float * __restrict__ xd, int l) {
    const float sc = 0.08838834764831845f;
    float v0 = x0 * sc, v1 = x1 * sc, v2 = x2 * sc, v3 = x3 * sc;
    if (sign_bits) {
        const int word = (base >> 5) + (l >> 3);
        const int bit = (l & 7) << 2;
        const uint32_t sw = sign_bits[word] >> bit;
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;
    }
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
        const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
        const bool hi = (l & mask) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    return wave_quant32_store(v0, v1, v2, v3, base, b, xs, xq, xd, l);
}

__global__ void k_fitq_quant_128(const float * __restrict__ x, int K,
                                 int8_t * __restrict__ xq, float * __restrict__ xd,
                                 float * __restrict__ xtot, int xs) {
    const int g = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    const int base = g * 128;
    const float4 xv = *(const float4 *) (x + (int64_t) b * K + base + 4 * l);
    const float wsum = wave_quant32_store(xv.x, xv.y, xv.z, xv.w, base, b, xs, xq, xd, l);
    if (xtot && l == 0) {
        if (K == 128) xtot[b] = wsum;
        else if (wsum != 0.0f) atomicAdd(&xtot[b], wsum);
    }
}

__global__ void k_fitq_had_quant_128(const float * __restrict__ x, const uint32_t * __restrict__ sign_bits,
                                     int K, int8_t * __restrict__ xq, float * __restrict__ xd,
                                     float * __restrict__ xtot, int xs) {
    const int g = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    const int base = g * 128;
    const float4 xv = *(const float4 *) (x + (int64_t) b * K + base + 4 * l);
    const float wsum = wave_had128_quant_store(xv.x, xv.y, xv.z, xv.w, sign_bits, base, b, xs, xq, xd, l);
    if (xtot && l == 0) {
        if (K == 128) xtot[b] = wsum;
        else if (wsum != 0.0f) atomicAdd(&xtot[b], wsum);
    }
}

__global__ void k_fitq_had_out128(float * __restrict__ y, const uint32_t * __restrict__ out_signs,
                                  int rows, int y_stride) {
    const int g = blockIdx.x, b = blockIdx.y, l = threadIdx.x;
    const int r0 = g * 128;
    float * yrow = y + (int64_t) b * y_stride + r0;
    float v0 = yrow[4 * l + 0], v1 = yrow[4 * l + 1], v2 = yrow[4 * l + 2], v3 = yrow[4 * l + 3];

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

    const float sc = 0.08838834764831845f;
    float out4[4] = {v0 * sc, v1 * sc, v2 * sc, v3 * sc};
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        const int r = r0 + 4 * l + e;
        if (out_signs && ((out_signs[r >> 5] >> (r & 31)) & 1u)) out4[e] = -out4[e];
        yrow[4 * l + e] = out4[e];
    }
}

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


enum FqFamily { FQ_V16_LIN, FQ_V16_TERN, FQ_U4, FQ_Q2, FQ_Q3, FQ_Q4 };

struct FqCode {
    int v, l, ks_c, f_bits, family, w;
    uint32_t sc, delta;
    float centre;
};

__device__ __forceinline__ const FqCode & fq_code(int id) {
    static const FqCode codes[15] = {
        {16, 32, 8,  0, FQ_V16_LIN,  4, 1, 0, 1.5f},
        {16, 32, 12, 0, FQ_V16_TERN, 6, 1, 0, 1.0f},
        {8,  32, 8,  0, FQ_U4,       8, 1, 0, 7.5f},
        {8,  32, 10, 0, FQ_Q2,      10, 1, 0, 15.0f},
        {8,  32, 12, 0, FQ_Q2,      12, 1, 0, 15.0f},
        {4,  32, 7,  0, FQ_Q2,      14, 1, 0, 15.0f},
        {4,  32, 8,  0, FQ_Q3,      16, 1, 0, 22.5f},
        {4,  32, 10, 0, FQ_Q3,      20, 1, 0, 22.5f},
        {4,  32, 8,  1, FQ_Q2,      24, 1, 8, 19.0f},
        {4,  24, 6,  2, FQ_Q2,      28, 1, 4, 21.0f},
        {4,  32, 8,  2, FQ_Q3,      32, 1, 4, 28.5f},
        {4,  32, 10, 2, FQ_Q3,      36, 1, 4, 28.5f},
        {4,  32, 8,  3, FQ_Q3,      40, 4, 7, 114.5f},
        {4,  24, 6,  4, FQ_Q3,      44, 3, 4, 97.5f},
        {4,  32, 8,  4, FQ_Q4,      48, 3, 4, 120.0f},
    };
    return codes[id];
}

static __device__ __forceinline__ uint32_t extract_window_code(const uint32_t * wc, int w_c, int b_bits,
                                                               int ks_c, int l, int t) {
    const int s0 = ((t + 1) * ks_c + b_bits - l) % b_bits;
    const int j = s0 / 32, off = s0 % 32;
    const uint64_t comb = ((uint64_t) wc[j] << 32) | (uint64_t) wc[(j + 1) % w_c];
    const uint32_t mask = l == 32 ? 0xFFFFFFFFu : ((1u << l) - 1u);
    return (uint32_t) ((comb >> (64 - off - l)) & mask);
}

static __device__ __forceinline__ uint32_t extract_fine_code(const uint32_t * wf, int f_bits, int t) {
    switch (f_bits) {
        case 1: return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
        case 2: return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
        case 4: return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        default: {
            const int g = t >> 3, s = t & 7;
            switch (s) {
                case 0: return wf[3 * g] & 0x07070707u;
                case 1: return (wf[3 * g] >> 3) & 0x07070707u;
                case 2: return wf[3 * g + 1] & 0x07070707u;
                case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
                case 4: return wf[3 * g + 2] & 0x07070707u;
                case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
                case 6: return ((wf[3 * g] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
                default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
            }
        }
    }
}

static __device__ __forceinline__ uint32_t nibble_sum_code(uint32_t x) {
    return x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
}

/// Per-code tile lane decode for container v2: the 8 values at row `m`, columns
/// `hi * 8 + 0..7` of a 16x16 input-major tile. Mirrors `codec::decode_ring_into`.
static __device__ __forceinline__ v2i decode_fitq_tile_lane_code(const uint32_t * __restrict__ tw,
                                                                 int m, int hi, const FqCode & code) {
    const int ns = 256 / code.v;
    const int w_c = (ns * code.ks_c + 31) / 32;
    const int b_bits = ns * code.ks_c;
    const uint32_t * wc = tw;
    const uint32_t * wf = tw + w_c;
    uint32_t out2[2] = {0u, 0u};
    int last_t = -1, last_qi = -1;
    uint32_t last_cw = 0u, last_f = 0u;
    #pragma unroll
    for (int e = 0; e < 8; e++) {
        const int n = m * 16 + hi * 8 + e;
        const int t = n / code.v;
        const int v = n % code.v;
        const int qi = v / 4;
        if (t != last_t || qi != last_qi) {
            const uint32_t state = extract_window_code(wc, w_c, b_bits, code.ks_c, code.l, t);
            static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
            static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
            const uint32_t a = state * K0[t & 3];
            const uint32_t b = state * K1[t & 3];
            switch (code.family) {
                case FQ_V16_LIN: last_cw = (a >> (2 * qi)) & 0x03030303u; break;
                case FQ_V16_TERN: {
                    const uint32_t s = a - ((a >> 1) & 0x55555555u);
                    last_cw = (s >> (2 * qi)) & 0x03030303u;
                    break;
                }
                case FQ_U4: last_cw = qi == 0 ? (a & 0x0F0F0F0Fu) : ((a >> 4) & 0x0F0F0F0Fu); break;
                case FQ_Q2: last_cw = nibble_sum_code(qi == 0 ? a : b); break;
                case FQ_Q3: last_cw = nibble_sum_code(a) + (b & 0x0F0F0F0Fu); break;
                default: last_cw = nibble_sum_code(a) + nibble_sum_code(b); break;
            }
            last_f = code.f_bits ? extract_fine_code(wf, code.f_bits, t) : 0u;
            last_t = t;
            last_qi = qi;
        }
        const int lane = v % 4;
        const uint32_t cv = (last_cw >> (8 * lane)) & 0xFFu;
        const uint32_t q = code.f_bits
            ? code.sc * cv + code.delta * ((last_f >> (8 * lane)) & 0xFFu)
            : cv;
        if (e < 4) out2[0] |= q << (8 * e);
        else out2[1] |= q << (8 * (e - 4));
    }
    return (v2i) {(int) out2[0], (int) out2[1]};
}


__global__ void k_fitq_debug_tile(const uint32_t * __restrict__ tw, int code, uint8_t * __restrict__ out) {
    const int lo = threadIdx.x & 15, hi = threadIdx.x >> 4;
    const v2i r = decode_fitq_tile_lane_code(tw, lo, hi, fq_code(code));
    memcpy(out + lo * 16 + hi * 8, &r, 8);
}

template <int CODE, int NW>
__global__ void k_fitq_packed_code(const uint32_t * __restrict__ streams, const float * __restrict__ s_row,
                                   float unit, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                   const float * __restrict__ xtot, int xs, int b_off,
                                   float * __restrict__ y, int cols, int N, int y_stride) {
    const FqCode & code = fq_code(CODE);
    const int64_t tr = blockIdx.y;
    const int64_t ntr = gridDim.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int nb = cols / 32;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane_code(streams + ((2 * blk) * ntr + tr) * code.w, lo, hi, code);
        const v2i a1 = decode_fitq_tile_lane_code(streams + ((2 * blk + 1) * ntr + tr) * code.w, lo, hi, code);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < N) {
            const int64_t cell = (int64_t) blk * xs + b_off + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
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
        const float corr = code.centre * xtot[b_off + lo];
        float sr[8];
        memcpy(sr, s_row + tr * 16 + hi * 8, 32);
        for (int e = 0; e < 8; e++) {
            const int64_t m = tr * 16 + hi * 8 + e;
            y[(int64_t) lo * y_stride + m] = (acc[e] - corr) * unit * sr[e];
        }
    }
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
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < N) {
            const int64_t cell = (int64_t) blk * xs + b_off + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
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

template <bool IS_T6, int NW>
static __device__ __forceinline__ void moe_pairs_body(
    const uint32_t * __restrict__ trow,
    float (* __restrict__ sum)[2][8],
    const _Float16 * __restrict__ all_srow, const float * __restrict__ exp_units,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs, float * __restrict__ y,
    int rows, int cols, int e, int p, int b, int tr, int hi, int lo) {
    constexpr int W = IS_T6 ? 48 : 32;
    constexpr float CENTRE = IS_T6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const int wid = threadIdx.x >> 5;
    const int nb = cols / 32;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo == 0) {
            const int64_t cell = (int64_t) blk * xs + b;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(trow + (2 * blk) * W, lo, hi), true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(trow + (2 * blk + 1) * W, lo, hi), true, b1, c, false);
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += (float) c[k] * dx;
    }
    if (lo == 0) {
        #pragma unroll
        for (int k = 0; k < 8; k++) sum[wid][hi][k] = acc[k];
    }
    __syncthreads();
    if (wid == 0 && lo == 0) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sum[w][hi][k];
        }
        const float corr = CENTRE * xtot[b];
        const float unit = exp_units[e];
        v8h sr;
        memcpy(&sr, all_srow + (int64_t) e * rows + tr * 16 + hi * 8, 16);
        float * ydst = y + (int64_t) p * rows + tr * 16 + hi * 8;
        #pragma unroll
        for (int k = 0; k < 8; k++) ydst[k] = (acc[k] - corr) * unit * (float) sr[k];
    }
}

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
    if (e_id < 0) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int ntc = cols / 16;
    const int w_words = exp_is_t6[e_id] ? 48 : 32;
    const uint32_t * trow = all_streams + exp_word_off[e_id] + tr * (int64_t) ntc * w_words;
    __shared__ float sum[NW][2][8];
    if (exp_is_t6[e_id]) {
        moe_pairs_body<true, NW>(trow, sum, all_srow, exp_units, xq, xd, xtot, xs, y,
                                 rows, cols, e_id, p, b, tr, hi, lo);
    } else {
        moe_pairs_body<false, NW>(trow, sum, all_srow, exp_units, xq, xd, xtot, xs, y,
                                  rows, cols, e_id, p, b, tr, hi, lo);
    }
}

template <int CODE, int NW>
static __device__ __forceinline__ void moe_pairs_fq_body(
    const uint32_t * __restrict__ streams, float (* __restrict__ sum)[2][8],
    const float * __restrict__ all_srow, const float * __restrict__ exp_units,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs, float * __restrict__ y, int rows, int cols,
    int e, int p, int b, int tr, int hi, int lo) {
    const FqCode &code = fq_code(CODE);
    const int ntr = rows / 16;
    const int nb = cols / 32;
    const int wid = threadIdx.x >> 5;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < nb; blk += NW) {
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo == 0) {
            const int64_t cell = (int64_t) blk * xs + b;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        const v2i a0 = decode_fitq_tile_lane_code(
            streams + ((2 * blk) * ntr + tr) * code.w, lo, hi, code);
        const v2i a1 = decode_fitq_tile_lane_code(
            streams + ((2 * blk + 1) * ntr + tr) * code.w, lo, hi, code);
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, a1, true, b1, c, false);
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += (float) c[k] * dx;
    }
    if (lo == 0) {
        #pragma unroll
        for (int k = 0; k < 8; k++) sum[wid][hi][k] = acc[k];
    }
    __syncthreads();
    if (wid == 0 && lo == 0) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sum[w][hi][k];
        }
        const float corr = code.centre * xtot[b];
        const float unit = exp_units[e];
        float sr[8];
        memcpy(sr, all_srow + (int64_t) e * rows + tr * 16 + hi * 8, 32);
        float * ydst = y + (int64_t) p * rows + tr * 16 + hi * 8;
        #pragma unroll
        for (int k = 0; k < 8; k++) ydst[k] = (acc[k] - corr) * unit * sr[k];
    }
}

template <int NW>
__global__ void k_fitq_moe_pairs_fq(
    const uint32_t * __restrict__ all_streams, const int64_t * __restrict__ exp_word_off,
    const int32_t * __restrict__ exp_fq_id, const float * __restrict__ all_srow,
    const float * __restrict__ exp_units, int rows, int cols,
    const int32_t * __restrict__ tok_idx, const int32_t * __restrict__ exp_ids,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs, float * __restrict__ y) {
    const int64_t tr = blockIdx.x;
    const int p = blockIdx.y;
    const int b = tok_idx[p];
    const int e = exp_ids[p];
    if (e < 0) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    __shared__ float sum[NW][2][8];
    const uint32_t * streams = all_streams + exp_word_off[e];
    const float * srow = all_srow;
    const float * units = exp_units;
    switch (exp_fq_id[e]) {
        case 0: moe_pairs_fq_body<0, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 1: moe_pairs_fq_body<1, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 2: moe_pairs_fq_body<2, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 3: moe_pairs_fq_body<3, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 4: moe_pairs_fq_body<4, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 5: moe_pairs_fq_body<5, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 6: moe_pairs_fq_body<6, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 7: moe_pairs_fq_body<7, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 8: moe_pairs_fq_body<8, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 9: moe_pairs_fq_body<9, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 10: moe_pairs_fq_body<10, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 11: moe_pairs_fq_body<11, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 12: moe_pairs_fq_body<12, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 13: moe_pairs_fq_body<13, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        case 14: moe_pairs_fq_body<14, NW>(streams, sum, srow, units, xq, xd, xtot, xs, y, rows, cols, e, p, b, tr, hi, lo); break;
        default: break;
    }
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t) bits << 16);
}

static __device__ __forceinline__ uint64_t f4_to_bf16_u64(float4 v) {
    __bf16 b0 = (__bf16) v.x, b1 = (__bf16) v.y, b2 = (__bf16) v.z, b3 = (__bf16) v.w;
    uint16_t u0, u1, u2, u3;
    memcpy(&u0, &b0, 2); memcpy(&u1, &b1, 2); memcpy(&u2, &b2, 2); memcpy(&u3, &b3, 2);
    return (uint64_t) u0 | ((uint64_t) u1 << 16) | ((uint64_t) u2 << 32) | ((uint64_t) u3 << 48);
}

static __device__ __forceinline__ float4 bf16_u64_to_f4(uint64_t u) {
    return make_float4(
        bf16_to_f32((uint16_t) (u & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((u >> 16) & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((u >> 32) & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((u >> 48) & 0xFFFFu)));
}

static __device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

/// Adds the bf16 P2P contributions in rank order: slot `vN` holds rank N's value, so every
/// rank computes ((v0 + v1) + v2) and the replicated stream is bit-identical on all of them.
/// The branches only say which slot a wire value belongs to -- they must agree with the
/// peer_r0/peer_r1 mapping used for the wire addresses, and they cannot change the order
/// the slots are added in.
template <int TP>
static __device__ __forceinline__ float4 p2p_rank_ordered_sum(int my_rank, float4 own, float4 p0, float4 p1) {
    if constexpr (TP == 2) {
        return (my_rank == 0) ? f4_add(own, p0) : f4_add(p0, own);
    } else {
        float4 v0, v1, v2;
        if (my_rank == 0)      { v0 = own; v1 = p0; v2 = p1; }
        else if (my_rank == 1) { v0 = p0;  v1 = own; v2 = p1; }
        else                   { v0 = p0;  v1 = p1; v2 = own; }
        return f4_add(f4_add(v0, v1), v2);
    }
}

static constexpr uint32_t P2P_SALT = 0x9e3779b9u;
static constexpr int P2P_BF16_MAX_B = 64;

static __device__ __forceinline__ uint32_t p2p_mix(uint32_t x, uint32_t idx) {
    uint32_t h = x ^ (idx * P2P_SALT);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

static __device__ __forceinline__ uint32_t p2p_mix_u64(uint64_t pk, uint32_t d4) {
    return p2p_mix((uint32_t) pk, d4 << 1) + p2p_mix((uint32_t) (pk >> 32), (d4 << 1) + 1u);
}

static __device__ __forceinline__ uint32_t p2p_wave_sum(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

template <int TP>
static __device__ __forceinline__ void p2p_bf16_finish_block(
    uint32_t seq, int slot, int n_blocks, int B, int my_rank,
    uint32_t * __restrict__ push_seq, uint32_t * __restrict__ arrival_cnt,
    uint32_t * __restrict__ local_row_hash,
    uint64_t * __restrict__ peer0_flags, uint64_t * __restrict__ peer1_flags) {
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    __shared__ int is_last_sh;
    if (threadIdx.x == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(
            arrival_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        is_last_sh = (prev + 1u == (uint32_t) n_blocks) ? 1 : 0;
        if (is_last_sh) {
            __hip_atomic_store(arrival_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(push_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (is_last_sh) {
        for (int b = (int) threadIdx.x; b < B; b += (int) blockDim.x) {
            const uint32_t rh = __hip_atomic_exchange(
                &local_row_hash[slot * P2P_BF16_MAX_B + b], 0u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t msg = ((uint64_t) rh << 32) | (uint64_t) seq;
            const int fidx = (slot * TP + my_rank) * P2P_BF16_MAX_B + b;
            __hip_atomic_store(&peer0_flags[fidx], msg, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if constexpr (TP == 3) {
                __hip_atomic_store(&peer1_flags[fidx], msg, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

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
    const float sc = 0.08838834764831845f;
    v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
    if (out_signs) {
        const int base = r0 + 4 * l;
        if ((out_signs[(base + 0) >> 5] >> ((base + 0) & 31)) & 1u) v0 = -v0;
        if ((out_signs[(base + 1) >> 5] >> ((base + 1) & 31)) & 1u) v1 = -v1;
        if ((out_signs[(base + 2) >> 5] >> ((base + 2) & 31)) & 1u) v2 = -v2;
        if ((out_signs[(base + 3) >> 5] >> ((base + 3) & 31)) & 1u) v3 = -v3;
    }
}

__global__ void k_fitq_embed_int8row(const uint8_t * __restrict__ u8_w, const _Float16 * __restrict__ scale,
                                     const int32_t * __restrict__ tokens, float * __restrict__ out,
                                     int D, int n_streams) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    if (d >= D) return;
    const int b = blockIdx.y;
    const int tok = tokens[b];
    const float sc = (float) scale[tok];
    const float v = ((float) u8_w[(int64_t) tok * D + d] - 128.0f) * sc;
    float * dst = out + (int64_t) b * n_streams * D + d;
    for (int s = 0; s < n_streams; s++) {
        dst[(int64_t) s * D] = v;
    }
}

template <int BT>
__global__ void k_fitq_bf16_gemm_4w(const uint16_t * __restrict__ w, const float * __restrict__ x,
                                    float * __restrict__ y, int M, int K, int B, int y_stride) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + wid;
    if (m >= M) return;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;

    const uint4 * wv = (const uint4 *) (w + (int64_t) m * K);
    const int nvec = K >> 3;
    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; t++) acc[t] = 0.0f;

    if (nb == 1) {
        const float * xp = x + (int64_t) b0 * K;
        int iv = lane;
        for (; iv + 32 < nvec; iv += 64) {
            const uint4 q0 = wv[iv];
            const uint4 q1 = wv[iv + 32];
            const float w0 = __uint_as_float(q0.x << 16);
            const float w1 = __uint_as_float(q0.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(q0.y << 16);
            const float w3 = __uint_as_float(q0.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(q0.z << 16);
            const float w5 = __uint_as_float(q0.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(q0.w << 16);
            const float w7 = __uint_as_float(q0.w & 0xFFFF0000u);
            const float v0 = __uint_as_float(q1.x << 16);
            const float v1 = __uint_as_float(q1.x & 0xFFFF0000u);
            const float v2 = __uint_as_float(q1.y << 16);
            const float v3 = __uint_as_float(q1.y & 0xFFFF0000u);
            const float v4 = __uint_as_float(q1.z << 16);
            const float v5 = __uint_as_float(q1.z & 0xFFFF0000u);
            const float v6 = __uint_as_float(q1.w << 16);
            const float v7 = __uint_as_float(q1.w & 0xFFFF0000u);
            const int k0 = iv << 3;
            const int k1 = k0 + 256;
            const float4 x0 = *(const float4 *) (xp + k0);
            const float4 x1 = *(const float4 *) (xp + k0 + 4);
            const float4 x2 = *(const float4 *) (xp + k1);
            const float4 x3 = *(const float4 *) (xp + k1 + 4);
            acc[0] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                    + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
            acc[0] += x2.x * v0 + x2.y * v1 + x2.z * v2 + x2.w * v3
                    + x3.x * v4 + x3.y * v5 + x3.z * v6 + x3.w * v7;
        }
        if (iv < nvec) {
            const uint4 q = wv[iv];
            const float w0 = __uint_as_float(q.x << 16);
            const float w1 = __uint_as_float(q.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(q.y << 16);
            const float w3 = __uint_as_float(q.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(q.z << 16);
            const float w5 = __uint_as_float(q.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(q.w << 16);
            const float w7 = __uint_as_float(q.w & 0xFFFF0000u);
            const int k = iv << 3;
            const float4 x0 = *(const float4 *) (xp + k);
            const float4 x1 = *(const float4 *) (xp + k + 4);
            acc[0] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                    + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
        }
    } else {
        int iv = lane;
        for (; iv + 32 < nvec; iv += 64) {
            const uint4 q0 = wv[iv];
            const uint4 q1 = wv[iv + 32];
            const float w0 = __uint_as_float(q0.x << 16);
            const float w1 = __uint_as_float(q0.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(q0.y << 16);
            const float w3 = __uint_as_float(q0.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(q0.z << 16);
            const float w5 = __uint_as_float(q0.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(q0.w << 16);
            const float w7 = __uint_as_float(q0.w & 0xFFFF0000u);
            const float v0 = __uint_as_float(q1.x << 16);
            const float v1 = __uint_as_float(q1.x & 0xFFFF0000u);
            const float v2 = __uint_as_float(q1.y << 16);
            const float v3 = __uint_as_float(q1.y & 0xFFFF0000u);
            const float v4 = __uint_as_float(q1.z << 16);
            const float v5 = __uint_as_float(q1.z & 0xFFFF0000u);
            const float v6 = __uint_as_float(q1.w << 16);
            const float v7 = __uint_as_float(q1.w & 0xFFFF0000u);
            const int k0 = iv << 3;
            const int k1 = k0 + 256;
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    const float * xp = x + (int64_t) (b0 + t) * K;
                    const float4 x0 = *(const float4 *) (xp + k0);
                    const float4 x1 = *(const float4 *) (xp + k0 + 4);
                    const float4 x2 = *(const float4 *) (xp + k1);
                    const float4 x3 = *(const float4 *) (xp + k1 + 4);
                    acc[t] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                            + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
                    acc[t] += x2.x * v0 + x2.y * v1 + x2.z * v2 + x2.w * v3
                            + x3.x * v4 + x3.y * v5 + x3.z * v6 + x3.w * v7;
                }
            }
        }
        if (iv < nvec) {
            const uint4 q = wv[iv];
            const float w0 = __uint_as_float(q.x << 16);
            const float w1 = __uint_as_float(q.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(q.y << 16);
            const float w3 = __uint_as_float(q.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(q.z << 16);
            const float w5 = __uint_as_float(q.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(q.w << 16);
            const float w7 = __uint_as_float(q.w & 0xFFFF0000u);
            const int k = iv << 3;
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    const float * xp = x + (int64_t) (b0 + t) * K;
                    const float4 x0 = *(const float4 *) (xp + k);
                    const float4 x1 = *(const float4 *) (xp + k + 4);
                    acc[t] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                            + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < BT; t++) {
        if (t < nb) {
            const float sum = fsum_wave(acc[t]);
            if (lane == 0) y[(int64_t) (b0 + t) * y_stride + m] = sum;
        }
    }
}

template <int BT>
__global__ void k_fitq_bf16_gemm_smallm(const uint16_t * __restrict__ w, const float * __restrict__ x,
                                        float * __restrict__ y, int K, int B, int y_stride) {
    const int m = blockIdx.x;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4 * wv = (const uint4 *) (w + (int64_t) m * K);
    const int nvec = K >> 3;
    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; t++) acc[t] = 0.0f;

    for (int iv = tid; iv < nvec; iv += 256) {
        const uint4 q = wv[iv];
        const float w0 = __uint_as_float(q.x << 16);
        const float w1 = __uint_as_float(q.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(q.y << 16);
        const float w3 = __uint_as_float(q.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(q.z << 16);
        const float w5 = __uint_as_float(q.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(q.w << 16);
        const float w7 = __uint_as_float(q.w & 0xFFFF0000u);
        const int k = iv << 3;
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float4 x0 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k);
                const float4 x1 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k + 4);
                acc[t] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                        + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
            }
        }
    }
    __shared__ float sh[BT][8];
    #pragma unroll
    for (int t = 0; t < BT; t++) {
        if (t < nb) {
            const float s = fsum_wave(acc[t]);
            if (lane == 0) sh[t][wid] = s;
        }
    }
    __syncthreads();
    if (tid < nb) {
        float sum = 0.0f;
        for (int i = 0; i < 8; i++) sum += sh[tid][i];
        y[(int64_t) (b0 + tid) * y_stride + m] = sum;
    }
}

__global__ void k_fitq_hc_norm(const float * __restrict__ x, const uint16_t * __restrict__ w,
                               float * __restrict__ normed, float * __restrict__ scaled, int H, float eps) {
    const int s = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int off = s * H;
    const int hc_dim = 4 * H;
    const float * xrow = x + (int64_t) b * hc_dim + off;
    const uint16_t * wrow = w + off;
    float ss = 0.0f;
    for (int i = t; i < H; i += 256) {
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
        rs_sh = rsqrtf(tot / (float) H + eps);
    }
    __syncthreads();
    const float rs = rs_sh;
    float * ndst = normed + (int64_t) b * hc_dim + off;
    float * sdst = scaled + (int64_t) b * hc_dim + off;
    for (int i = t; i < H; i += 256) {
        const float nv = xrow[i] * rs * (1.0f + bf16_to_f32(wrow[i]));
        ndst[i] = nv;
        sdst[i] = nv * 0.25f;
    }
}

__global__ void k_fitq_rmsnorm(const float * __restrict__ x, const uint16_t * __restrict__ w,
                               float * __restrict__ out, int H, float eps, int zero_centered) {
    const int b = blockIdx.x, t = threadIdx.x;
    const float * xrow = x + (int64_t) b * H;
    float * yrow = out + (int64_t) b * H;
    const int n4 = H >> 2;
    const float4 * x4 = (const float4 *) xrow;
    float4 * y4 = (float4 *) yrow;
    const uint2 * w4 = (const uint2 *) w;
    float ss = 0.0f;
    for (int iv = t; iv < n4; iv += 512) {
        const float4 v = x4[iv];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = fsum_wave(ss);
    __shared__ float sh[16];
    if ((t & 31) == 0) sh[t >> 5] = ss;
    __syncthreads();
    __shared__ float rs_sh;
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; i++) tot += sh[i];
        rs_sh = rsqrtf(tot / (float) H + eps);
    }
    __syncthreads();
    const float rs = rs_sh;
    const float bias = zero_centered ? 1.0f : 0.0f;
    for (int iv = t; iv < n4; iv += 512) {
        const float4 v = x4[iv];
        const uint2 ww = w4[iv];
        const float w0 = bias + __uint_as_float(ww.x << 16);
        const float w1 = bias + __uint_as_float(ww.x & 0xFFFF0000u);
        const float w2 = bias + __uint_as_float(ww.y << 16);
        const float w3 = bias + __uint_as_float(ww.y & 0xFFFF0000u);
        y4[iv] = make_float4(v.x * rs * w0, v.y * rs * w1, v.z * rs * w2, v.w * rs * w3);
    }
}

__global__ void k_fitq_swiglu_split(const float * __restrict__ gu, float * __restrict__ out,
                                    int inter, int B) {
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t total = (int64_t) B * inter;
    if (idx >= total) return;
    const int b = (int) (idx / inter);
    const int i = (int) (idx - (int64_t) b * inter);
    const float * row = gu + (int64_t) b * (2 * inter);
    out[idx] = silu_f(row[i]) * row[inter + i];
}

__global__ void k_fitq_silu_inplace(float * __restrict__ x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = silu_f(x[i]);
}

__global__ void k_fitq_hc_mix_combine(const float * __restrict__ mix_logits, const float * __restrict__ normed,
                                      float * __restrict__ mixed, int H) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= H) return;
    const int b = blockIdx.y;
    const int hc_dim = 4 * H;
    const float * lrow = mix_logits + (int64_t) b * hc_dim + d;
    const float * nrow = normed + (int64_t) b * hc_dim + d;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        acc += sigmoid_f(lrow[s * H]) * nrow[s * H];
    }
    mixed[(int64_t) b * H + d] = acc * 0.25f;
}

__global__ void k_fitq_ple_gather_t4(const uint32_t * const * __restrict__ shard_streams,
                                     const _Float16 * const * __restrict__ shard_scales,
                                     const int64_t * __restrict__ row_ids, float * __restrict__ out,
                                     int shard_base, int n_local_shards, int shard_rows,
                                     int ple_heads, float unit) {
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int64_t rid = row_ids[(int64_t) b * ple_heads + h];
    const int sh = (int) (rid / shard_rows);
    const int lo = (int) (rid - (int64_t) sh * shard_rows);
    float * dst = out + (int64_t) b * (ple_heads * 128) + h * 128 + 4 * lane;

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

__global__ void k_fitq_ple_gather_int8row(const uint8_t * const * __restrict__ shard_row_data,
                                         const _Float16 * const * __restrict__ shard_scales,
                                         const int64_t * __restrict__ row_ids, float * __restrict__ out,
                                         int shard_base, int n_local_shards, int shard_rows,
                                         int ple_heads) {
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int64_t rid = row_ids[(int64_t) b * ple_heads + h];
    const int sh = (int) (rid / shard_rows);
    const int lo = (int) (rid - (int64_t) sh * shard_rows);
    float * dst = out + (int64_t) b * (ple_heads * 128) + h * 128 + 4 * lane;

    if (sh < shard_base || sh >= shard_base + n_local_shards) {
        dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
        return;
    }
    const int lsh = sh - shard_base;
    const uint8_t * row = shard_row_data[lsh] + (int64_t) lo * 128 + 4 * lane;
    const float sc = (float) shard_scales[lsh][lo];
    dst[0] = ((float) row[0] - 128.0f) * sc;
    dst[1] = ((float) row[1] - 128.0f) * sc;
    dst[2] = ((float) row[2] - 128.0f) * sc;
    dst[3] = ((float) row[3] - 128.0f) * sc;
}

__global__ void k_fitq_ple_gate(const float * __restrict__ key_raw, const float * __restrict__ val,
                                const float * __restrict__ hidden,
                                const uint16_t * __restrict__ n_key, const uint16_t * __restrict__ n_qry,
                                const uint16_t * __restrict__ n_conv,
                                float * __restrict__ gated_val, float * __restrict__ gv_norm,
                                int H, float eps) {
    const int s = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int off = s * H;
    const int hc_dim = 4 * H;
    const float * krow = key_raw + (int64_t) b * hc_dim + off;
    const float * hrow = hidden + (int64_t) b * hc_dim + off;
    const float * vrow = val + (int64_t) b * H;
    const uint16_t * nk = n_key + off;
    const uint16_t * nq = n_qry + off;
    const uint16_t * nc = n_conv + off;

    float sk = 0.0f, sq = 0.0f;
    for (int i = t; i < H; i += 256) {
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
        rsk_s = rsqrtf(tk / (float) H + eps);
        rsq_s = rsqrtf(tq / (float) H + eps);
    }
    __syncthreads();
    const float rsk = rsk_s, rsq = rsq_s;

    float dot = 0.0f;
    for (int i = t; i < H; i += 256) {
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
        float g = td * rsqrtf((float) H);
        const float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        sg_s = sigmoid_f(g);
    }
    __syncthreads();
    const float sg = sg_s;

    float sc = 0.0f;
    float * gvdst = gated_val + (int64_t) b * hc_dim + off;
    for (int i = t; i < H; i += 256) {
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
        rsk_s = rsqrtf(tc / (float) H + eps);
    }
    __syncthreads();
    const float rsc = rsk_s;
    float * gndst = gv_norm + (int64_t) b * hc_dim + off;
    for (int i = t; i < H; i += 256) {
        gndst[i] = gvdst[i] * rsc * (1.0f + bf16_to_f32(nc[i]));
    }
}

// Same row model as `k_fitq_gdn_conv`: taps chain through earlier rows of the same slot.
__global__ void k_fitq_ple_conv_add(const float * __restrict__ gated_val, const float * __restrict__ gv_norm,
                                    const uint16_t * __restrict__ conv_w, float * __restrict__ conv_state,
                                    float * __restrict__ verify_dst, float * __restrict__ hidden, int hc_dim, int B,
                                    const int32_t * __restrict__ pos_ptr,
                                    const int32_t * __restrict__ slot_ptr, int slot_stride,
                                    int commit) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= hc_dim) return;
    const float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    for (int b = 0; b < B; b++) {
        const int pos = pos_ptr[b];
        const int slot = slot_ptr[b];
        float * ring = conv_state + (int64_t) slot * slot_stride;
        auto read_tap = [&](int shift) -> float {
            if (b >= shift && slot_ptr[b - shift] == slot && pos_ptr[b - shift] == pos - shift) {
                return gv_norm[(int64_t) (b - shift) * hc_dim + c];
            }
            const int gpos = pos - shift;
            if (gpos >= 0) return ring[(int64_t) (gpos % 9) * hc_dim + c];
            return 0.0f;
        };
        const float cur = gv_norm[(int64_t) b * hc_dim + c];
        if (!commit && verify_dst) {
            verify_dst[(int64_t) b * hc_dim + c] = cur;
        }
        const float acc = read_tap(9) * w0 + read_tap(6) * w1 + read_tap(3) * w2 + cur * w3;
        hidden[(int64_t) b * hc_dim + c] += gated_val[(int64_t) b * hc_dim + c] + silu_f(acc);
        if (commit) {
            ring[(int64_t) (pos % 9) * hc_dim + c] = cur;
        }
    }
}

// Taps chain through earlier rows of the same slot (consecutive positions in this batch) and
// read the slot's ring otherwise, so one launch serves prefill, verify blocks and batched decode.
__global__ void k_fitq_gdn_conv(const float * __restrict__ qkv_in, const uint16_t * __restrict__ conv_w,
                                float * __restrict__ conv_state, float * __restrict__ verify_dst,
                                float * __restrict__ qkv_out, int conv_dim, int in_stride, int B,
                                const int32_t * __restrict__ pos_ptr,
                                const int32_t * __restrict__ slot_ptr, int slot_stride,
                                int commit) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;
    const float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    for (int b = 0; b < B; b++) {
        const int pos = pos_ptr[b];
        const int slot = slot_ptr[b];
        float * ring = conv_state + (int64_t) slot * slot_stride;
        auto read_tap = [&](int shift) -> float {
            if (b >= shift && slot_ptr[b - shift] == slot && pos_ptr[b - shift] == pos - shift) {
                return qkv_in[(int64_t) (b - shift) * in_stride + c];
            }
            const int gpos = pos - shift;
            if (gpos >= 0) return ring[(int64_t) (gpos % 3) * conv_dim + c];
            return 0.0f;
        };
        const float cur = qkv_in[(int64_t) b * in_stride + c];
        if (!commit && verify_dst) {
            verify_dst[(int64_t) b * conv_dim + c] = cur;
        }
        const float acc = read_tap(3) * w0 + read_tap(2) * w1 + read_tap(1) * w2 + cur * w3;
        qkv_out[(int64_t) b * conv_dim + c] = silu_f(acc);
        if (commit) {
            ring[(int64_t) (pos % 3) * conv_dim + c] = cur;
        }
    }
}

__global__ void k_fitq_gdn_step(_Float16 * __restrict__ state,
                                float * __restrict__ verify_k,
                                float * __restrict__ verify_v,
                                float * __restrict__ verify_db,
                                const float * __restrict__ qkv,
                                const float * __restrict__ z, const float * __restrict__ a_in,
                                const float * __restrict__ b_in, const uint16_t * __restrict__ a_log,
                                const uint16_t * __restrict__ dt_bias, const uint16_t * __restrict__ norm_w,
                                float * __restrict__ out, int hk, int hv, int z_stride, int ab_stride,
                                int B, float eps, int commit, int gate_is_silu) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int j = tid & 127;
    const int grp = tid >> 7;
    const int i0 = grp * 32;
    const int v_per_k = hv / hk;
    const int kh = h / v_per_k;
    const int conv_dim = (2 * hk + hv) * 128;

    float s_loc[32];
    _Float16 * s_head = state + (int64_t) h * 16384;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        s_loc[r] = (float) s_head[(i0 + r) * 128 + j];
    }

    const float neg_exp_a = -expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);
    const float nw = bf16_to_f32(norm_w[j]);

    __shared__ float q_sh[128], k_sh[128], red_sh[4][128], wred[8];

    for (int b = 0; b < B; b++) {
        const float * qkv_b = qkv + (int64_t) b * conv_dim;
        if (grp == 0) {
            q_sh[j] = qkv_b[kh * 128 + j];
            k_sh[j] = qkv_b[(hk + kh) * 128 + j];
        }
        __syncthreads();

        float qsq = 0.0f, ksq = 0.0f;
        if (grp == 0) {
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
        if (grp == 0) {
            q_sh[j] *= wred[0];
            const float kn = k_sh[j] * wred[1];
            k_sh[j] = kn;
            if (!commit && verify_k && h == kh * v_per_k) {
                verify_k[((int64_t) b * hk + kh) * 128 + j] = kn;
            }
        }
        __syncthreads();

        const float ax = a_in[(int64_t) b * ab_stride + h] + dtb;
        const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
        const float decay = expf(neg_exp_a * sp);
        const float beta = sigmoid_f(b_in[(int64_t) b * ab_stride + h]);
        if (!commit && verify_db && tid == 0) {
            verify_db[(int64_t) b * 2 * hv + h] = decay;
            verify_db[(int64_t) b * 2 * hv + hv + h] = beta;
        }

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            const float sv = s_loc[r] * decay;
            s_loc[r] = sv;
            kv_part += sv * k_sh[i0 + r];
        }
        red_sh[grp][j] = kv_part;
        __syncthreads();

        const float v_j = qkv_b[(2 * hk + h) * 128 + j];
        if (!commit && verify_v && grp == 0) {
            verify_v[((int64_t) b * hv + h) * 128 + j] = v_j;
        }
        const float kv_tot = (red_sh[0][j] + red_sh[1][j]) + (red_sh[2][j] + red_sh[3][j]);
        const float delta = (v_j - kv_tot) * beta;

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            const float sv = s_loc[r] + k_sh[i0 + r] * delta;
            o_part += sv * q_sh[i0 + r];
            const float svc = fminf(fmaxf(sv, -65504.0f), 65504.0f);
            s_loc[r] = (float) (_Float16) svc;
        }
        red_sh[grp][j] = o_part;
        __syncthreads();

        if (grp == 0) {
            const float oj = (red_sh[0][j] + red_sh[1][j]) + (red_sh[2][j] + red_sh[3][j]);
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
        if (grp == 0) {
            const float zv = z[(int64_t) b * z_stride + h * 128 + j];
            const float gv = gate_is_silu ? silu_f(zv) : sigmoid_f(zv);
            out[(int64_t) b * hv * 128 + h * 128 + j] = (red_sh[0][j] * wred[0] * nw) * gv;
        }
        __syncthreads();
    }

    if (commit) {
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            s_head[(i0 + r) * 128 + j] = (_Float16) s_loc[r];
        }
    }
}

__global__ void k_fitq_commit_verify(_Float16 * __restrict__ gdn_states,
                                     float * __restrict__ gdn_conv_states,
                                     const float * __restrict__ verify_gdn_conv_in,
                                     const float * __restrict__ verify_gdn_k,
                                     const float * __restrict__ verify_gdn_v,
                                     const float * __restrict__ verify_gdn_db,
                                     float * __restrict__ ple_conv_state,
                                     const float * __restrict__ verify_ple_gvn,
                                     float * __restrict__ idx_k_tail,
                                     const float * __restrict__ verify_idx_tail_steps,
                                     const int32_t * __restrict__ commit_meta,
                                     int n_gdn_layers, int hk, int hv, int conv_dim, int conv_ring,
                                     int hc_dim, int n_qsa_layers, int idx_tail_elems, int verify_max_b,
                                     int n_slots) {
    const int pos0 = commit_meta[0];
    const int n_accept = commit_meta[1];
    const int row_base = commit_meta[2];
    const int slot = commit_meta[3];
    const int tid = threadIdx.x;
    const int l = blockIdx.y;

    if (l < n_gdn_layers) {
        const int h = blockIdx.x;
        const int c_stride = (int) gridDim.x * 512;
        const int b0_conv = n_accept > conv_ring ? (n_accept - conv_ring) : 0;
        float * ring_l = gdn_conv_states + ((int64_t) l * n_slots + slot) * conv_ring * conv_dim;
        const float * conv_src_l =
            verify_gdn_conv_in + ((int64_t) l * verify_max_b + row_base) * conv_dim;
        for (int c = h * 512 + tid; c < conv_dim; c += c_stride) {
            for (int b = b0_conv; b < n_accept; b++) {
                ring_l[(int64_t) ((pos0 + b) % conv_ring) * conv_dim + c] =
                    conv_src_l[(int64_t) b * conv_dim + c];
            }
        }

        if (h >= hv) return;
        const int j = tid & 127;
        const int grp = tid >> 7;
        const int i0 = grp * 32;
        const int kh = h / (hv / hk);

        float s_loc[32];
        _Float16 * s_head = gdn_states + (((int64_t) l * n_slots + slot) * hv + h) * 16384;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            s_loc[r] = (float) s_head[(i0 + r) * 128 + j];
        }

        __shared__ float k_sh[128], red_sh[4][128];
        const float * vk_l = verify_gdn_k + ((int64_t) l * verify_max_b + row_base) * hk * 128;
        const float * vv_l = verify_gdn_v + ((int64_t) l * verify_max_b + row_base) * hv * 128;
        const float * vdb_l = verify_gdn_db + ((int64_t) l * verify_max_b + row_base) * 2 * hv;

        for (int b = 0; b < n_accept; b++) {
            if (grp == 0) {
                k_sh[j] = vk_l[((int64_t) b * hk + kh) * 128 + j];
            }
            __syncthreads();
            const float decay = vdb_l[(int64_t) b * 2 * hv + h];
            const float beta = vdb_l[(int64_t) b * 2 * hv + hv + h];

            float kv_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; r++) {
                const float sv = s_loc[r] * decay;
                s_loc[r] = sv;
                kv_part += sv * k_sh[i0 + r];
            }
            red_sh[grp][j] = kv_part;
            __syncthreads();

            const float v_j = vv_l[((int64_t) b * hv + h) * 128 + j];
            const float kv_tot = (red_sh[0][j] + red_sh[1][j]) + (red_sh[2][j] + red_sh[3][j]);
            const float delta = (v_j - kv_tot) * beta;

            #pragma unroll
            for (int r = 0; r < 32; r++) {
                const float sv = s_loc[r] + k_sh[i0 + r] * delta;
                const float svc = fminf(fmaxf(sv, -65504.0f), 65504.0f);
                s_loc[r] = (float) (_Float16) svc;
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < 32; r++) {
            s_head[(i0 + r) * 128 + j] = (_Float16) s_loc[r];
        }
        return;
    }

    const int gtid = blockIdx.x * 512 + tid;
    const int gstride = (int) gridDim.x * 512;
    if (ple_conv_state && hc_dim > 0) {
        const int b0_ple = n_accept > 9 ? (n_accept - 9) : 0;
        float * ple_slot = ple_conv_state + (int64_t) slot * 9 * hc_dim;
        for (int c = gtid; c < hc_dim; c += gstride) {
            for (int b = b0_ple; b < n_accept; b++) {
                ple_slot[(int64_t) ((pos0 + b) % 9) * hc_dim + c] =
                    verify_ple_gvn[(int64_t) (row_base + b) * hc_dim + c];
            }
        }
    }
    if (idx_k_tail && n_qsa_layers > 0 && idx_tail_elems > 0) {
        const int total_tail = n_qsa_layers * idx_tail_elems;
        const int last_row = row_base + n_accept - 1;
        for (int i = gtid; i < total_tail; i += gstride) {
            const int ql = i / idx_tail_elems;
            const int off = i - ql * idx_tail_elems;
            idx_k_tail[(int64_t) (ql * n_slots + slot) * idx_tail_elems + off] =
                verify_idx_tail_steps[((int64_t) ql * verify_max_b + last_row) * idx_tail_elems + off];
        }
    }
}

__global__ void k_fitq_gdn_wy_prep(const float * __restrict__ qkv, const float * __restrict__ a_in,
                                   const float * __restrict__ b_in, const uint16_t * __restrict__ a_log,
                                   const uint16_t * __restrict__ dt_bias,
                                   uint16_t * __restrict__ wy_w, float * __restrict__ wy_u,
                                   uint16_t * __restrict__ wy_q, uint16_t * __restrict__ wy_k,
                                   uint16_t * __restrict__ wy_qk, float * __restrict__ wy_g_end,
                                   int hk, int hv, int ab_stride, int B, float eps) {
    const int h = blockIdx.x;
    const int chunk = blockIdx.y;
    const int c0 = chunk * 64;
    const int C = (B - c0) < 64 ? (B - c0) : 64;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int kh = h / (hv / hk);
    const int conv_dim = (2 * hk + hv) * 128;
    const int n_chunks = (B + 63) >> 6;

    __shared__ uint16_t k_sh[64][128];
    __shared__ uint16_t q_sh[64][128];
    __shared__ float l_sh[64][64];
    __shared__ float row_l[64];
    __shared__ float g_sh[64];
    __shared__ float beta_sh[64];

    if (tid == 0) {
        const float neg_exp_a = -expf(bf16_to_f32(a_log[h]));
        const float dtb = bf16_to_f32(dt_bias[h]);
        float g_acc = 0.0f;
        for (int t = 0; t < C; t++) {
            const int b = c0 + t;
            const float ax = a_in[(int64_t) b * ab_stride + h] + dtb;
            const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
            g_acc += neg_exp_a * sp;
            g_sh[t] = g_acc;
            beta_sh[t] = sigmoid_f(b_in[(int64_t) b * ab_stride + h]);
        }
        for (int t = C; t < 64; t++) {
            g_sh[t] = g_acc;
            beta_sh[t] = 0.0f;
        }
        wy_g_end[(int64_t) chunk * hv + h] = g_acc;
    }
    __syncthreads();

    const float g_last = g_sh[C - 1];
    uint16_t * wy_q_base = wy_q + ((int64_t) chunk * hv + h) * (64 * 128);
    uint16_t * wy_k_base = wy_k + ((int64_t) chunk * hv + h) * (64 * 128);
    uint16_t * wy_w_base = wy_w + ((int64_t) chunk * hv + h) * (64 * 128);
    float * wy_u_base = wy_u + ((int64_t) chunk * hv + h) * (64 * 128);
    uint16_t * wy_qk_base = wy_qk + ((int64_t) chunk * hv + h) * (64 * 64);
    (void) n_chunks;

    for (int t = wid; t < 64; t += 4) {
        if (t < C) {
            const float * qkv_b = qkv + (int64_t) (c0 + t) * conv_dim;
            float qv[4], kv[4];
            float qsq = 0.0f, ksq = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int d = lane + s * 32;
                qv[s] = qkv_b[kh * 128 + d];
                kv[s] = qkv_b[(hk + kh) * 128 + d];
                qsq += qv[s] * qv[s];
                ksq += kv[s] * kv[s];
            }
            const float qinv = rsqrtf(fsum_wave(qsq) + eps) * rsqrtf(128.0f);
            const float kinv = rsqrtf(fsum_wave(ksq) + eps);
            const float eq = expf(g_sh[t]);
            const float ek = expf(g_last - g_sh[t]);
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int d = lane + s * 32;
                const float qn = qv[s] * qinv;
                const float kn = kv[s] * kinv;
                __bf16 qb = (__bf16) qn;
                __bf16 kb = (__bf16) kn;
                __bf16 qeb = (__bf16) (qn * eq);
                __bf16 keb = (__bf16) (kn * ek);
                memcpy(&q_sh[t][d], &qb, 2);
                memcpy(&k_sh[t][d], &kb, 2);
                memcpy(&wy_q_base[t * 128 + d], &qeb, 2);
                memcpy(&wy_k_base[t * 128 + d], &keb, 2);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int d = lane + s * 32;
                q_sh[t][d] = 0;
                k_sh[t][d] = 0;
                wy_q_base[t * 128 + d] = 0;
                wy_k_base[t * 128 + d] = 0;
            }
        }
    }
    __syncthreads();

    for (int tile_idx = wid; tile_idx < 16; tile_idx += 4) {
        const int tm = tile_idx >> 2;
        const int tn = tile_idx & 3;
        if (tm < tn) {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const int i = tm * 16 + hi * 8 + e;
                const int j = tn * 16 + lo;
                l_sh[i][j] = 0.0f;
                wy_qk_base[i * 64 + j] = 0;
            }
            continue;
        }
        v8f ak = {0, 0, 0, 0, 0, 0, 0, 0};
        v8f aq = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            v8bf16 vk_m, vq_m, vk_n;
            memcpy(&vk_m, &k_sh[tm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vq_m, &q_sh[tm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vk_n, &k_sh[tn * 16 + lo][ks + hi * 8], 16);
            ak = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vk_m, vk_n, ak);
            aq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vq_m, vk_n, aq);
        }
        const int j = tn * 16 + lo;
        const float gj = g_sh[j];
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int i = tm * 16 + hi * 8 + e;
            if (i < C && j < C && i >= j) {
                const float gd = expf(g_sh[i] - gj);
                l_sh[i][j] = (i > j) ? (beta_sh[i] * gd * ak[e]) : 0.0f;
                __bf16 qkb = (__bf16) (gd * aq[e]);
                memcpy(&wy_qk_base[i * 64 + j], &qkb, 2);
            } else {
                l_sh[i][j] = 0.0f;
                wy_qk_base[i * 64 + j] = 0;
            }
        }
    }
    __syncthreads();

    if (tid < 64) l_sh[tid][tid] = 1.0f;
    __syncthreads();
    for (int i = 1; i < C; i++) {
        if (tid < i) row_l[tid] = l_sh[i][tid];
        __syncthreads();
        if (tid < i) {
            float acc = -row_l[tid];
            for (int m = tid + 1; m < i; m++) acc -= row_l[m] * l_sh[m][tid];
            l_sh[i][tid] = acc;
        }
        __syncthreads();
    }

    for (int t = wid; t < 64; t += 4) {
        if (t < C) {
            const float * v_row = qkv + (int64_t) (c0 + t) * conv_dim + (2 * hk + h) * 128;
            const float b_t = beta_sh[t];
            const float bk_t = b_t * expf(g_sh[t]);
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int d = lane + s * 32;
                __bf16 ksb = (__bf16) (bf16_to_f32(k_sh[t][d]) * bk_t);
                __bf16 vsb = (__bf16) (v_row[d] * b_t);
                memcpy(&k_sh[t][d], &ksb, 2);
                memcpy(&q_sh[t][d], &vsb, 2);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int d = lane + s * 32;
                k_sh[t][d] = 0;
                q_sh[t][d] = 0;
            }
        }
    }
    __syncthreads();

    uint16_t (*t_sh)[64] = reinterpret_cast<uint16_t (*)[64]>(l_sh);
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        const int r = idx >> 6, c = idx & 63;
        __bf16 tb = (__bf16) l_sh[r][c];

        row_l[0] = 0.0f;
        (void) tb;
    }

    __bf16 t_reg[32];
    #pragma unroll
    for (int p = 0; p < 32; p++) {
        const int idx = p * 128 + tid;
        t_reg[p] = (__bf16) l_sh[idx >> 6][idx & 63];
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 32; p++) {
        const int idx = p * 128 + tid;
        memcpy(&t_sh[idx >> 6][idx & 63], &t_reg[p], 2);
    }
    __syncthreads();

    for (int tile_idx = wid; tile_idx < 32; tile_idx += 4) {
        const int tm = tile_idx >> 3;
        const int tn = tile_idx & 7;
        v8f aw = {0, 0, 0, 0, 0, 0, 0, 0};
        v8f au = {0, 0, 0, 0, 0, 0, 0, 0};
        const int d = tn * 16 + lo;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            v8bf16 vt, vk, vv;
            uint16_t tk[8], tv[8];
            memcpy(&vt, &t_sh[tm * 16 + lo][ks + hi * 8], 16);
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                tk[e] = k_sh[ks + hi * 8 + e][d];
                tv[e] = q_sh[ks + hi * 8 + e][d];
            }
            memcpy(&vk, tk, 16);
            memcpy(&vv, tv, 16);
            aw = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vt, vk, aw);
            au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vt, vv, au);
        }
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int i = tm * 16 + hi * 8 + e;
            __bf16 wb = (__bf16) aw[e];
            memcpy(&wy_w_base[i * 128 + d], &wb, 2);
            wy_u_base[i * 128 + d] = au[e];
        }
    }
}

__global__ void k_fitq_gdn_wy_scan(_Float16 * __restrict__ state, const uint16_t * __restrict__ wy_w,
                                   const float * __restrict__ wy_u, const uint16_t * __restrict__ wy_q,
                                   const uint16_t * __restrict__ wy_k, const uint16_t * __restrict__ wy_qk,
                                   const float * __restrict__ wy_g_end, float * __restrict__ out,
                                   int hv, int B) {
    const int h = blockIdx.x;
    const int col0 = blockIdx.y * 32;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int n_chunks = (B + 63) >> 6;

    __shared__ float s_sh[128][32];
    __shared__ uint16_t s_bf16[128][32];
    __shared__ uint16_t vnew_bf16[64][32];
    __shared__ uint16_t a_sh[64][128];
    __shared__ uint16_t qk_sh[64][64];

    _Float16 * s_head = state + (int64_t) h * 16384;
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        const int r = idx >> 5, d = idx & 31;
        s_sh[r][d] = (float) s_head[r * 128 + col0 + d];
    }
    __syncthreads();

    for (int chunk = 0; chunk < n_chunks; chunk++) {
        const int c0 = chunk * 64;
        const int C = (B - c0) < 64 ? (B - c0) : 64;
        const uint16_t * wy_w_base = wy_w + ((int64_t) chunk * hv + h) * (64 * 128);
        const float * wy_u_base = wy_u + ((int64_t) chunk * hv + h) * (64 * 128);
        const uint16_t * wy_q_base = wy_q + ((int64_t) chunk * hv + h) * (64 * 128);
        const uint16_t * wy_k_base = wy_k + ((int64_t) chunk * hv + h) * (64 * 128);
        const uint16_t * wy_qk_base = wy_qk + ((int64_t) chunk * hv + h) * (64 * 64);

        for (int idx = tid; idx < 128 * 32; idx += 128) {
            const int r = idx >> 5, d = idx & 31;
            __bf16 sb = (__bf16) s_sh[r][d];
            memcpy(&s_bf16[r][d], &sb, 2);
        }
        for (int idx = tid; idx < (64 * 128) / 8; idx += 128) {
            const int r = idx >> 4, c = (idx & 15) << 3;
            *(uint4 *) &a_sh[r][c] = *(const uint4 *) &wy_w_base[r * 128 + c];
        }
        for (int idx = tid; idx < (64 * 64) / 8; idx += 128) {
            const int r = idx >> 3, c = (idx & 7) << 3;
            *(uint4 *) &qk_sh[r][c] = *(const uint4 *) &wy_qk_base[r * 64 + c];
        }
        __syncthreads();

        for (int tile_idx = wid; tile_idx < 8; tile_idx += 4) {
            const int tm = tile_idx >> 1;
            const int tn = tile_idx & 1;
            const int d = tn * 16 + lo;
            v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                v8bf16 va, vb;
                uint16_t tb[8];
                memcpy(&va, &a_sh[tm * 16 + lo][ks + hi * 8], 16);
                #pragma unroll
                for (int e = 0; e < 8; e++) tb[e] = s_bf16[ks + hi * 8 + e][d];
                memcpy(&vb, tb, 16);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
            }
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const int i = tm * 16 + hi * 8 + e;
                const float vn = (i < C) ? (wy_u_base[i * 128 + col0 + d] - acc[e]) : 0.0f;
                __bf16 vnb = (__bf16) vn;
                memcpy(&vnew_bf16[i][d], &vnb, 2);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < (64 * 128) / 8; idx += 128) {
            const int r = idx >> 4, c = (idx & 15) << 3;
            *(uint4 *) &a_sh[r][c] = *(const uint4 *) &wy_q_base[r * 128 + c];
        }
        __syncthreads();

        for (int tile_idx = wid; tile_idx < 8; tile_idx += 4) {
            const int tm = tile_idx >> 1;
            const int tn = tile_idx & 1;
            const int d = tn * 16 + lo;
            v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                v8bf16 va, vb;
                uint16_t tb[8];
                memcpy(&va, &a_sh[tm * 16 + lo][ks + hi * 8], 16);
                #pragma unroll
                for (int e = 0; e < 8; e++) tb[e] = s_bf16[ks + hi * 8 + e][d];
                memcpy(&vb, tb, 16);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
            }
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                v8bf16 va, vb;
                uint16_t tb[8];
                memcpy(&va, &qk_sh[tm * 16 + lo][ks + hi * 8], 16);
                #pragma unroll
                for (int e = 0; e < 8; e++) tb[e] = vnew_bf16[ks + hi * 8 + e][d];
                memcpy(&vb, tb, 16);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
            }
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const int i = tm * 16 + hi * 8 + e;
                if (i < C) {
                    out[(int64_t) (c0 + i) * hv * 128 + h * 128 + col0 + d] = acc[e];
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < (64 * 128) / 8; idx += 128) {
            const int r = idx >> 4, c = (idx & 15) << 3;
            *(uint4 *) &a_sh[r][c] = *(const uint4 *) &wy_k_base[r * 128 + c];
        }
        __syncthreads();

        const float g_end = expf(wy_g_end[(int64_t) chunk * hv + h]);
        for (int tile_idx = wid; tile_idx < 16; tile_idx += 4) {
            const int tm = tile_idx >> 1;
            const int tn = tile_idx & 1;
            const int r_lo = tm * 16 + lo;
            const int d = tn * 16 + lo;
            v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                v8bf16 va, vb;
                uint16_t ta[8], tb[8];
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    ta[e] = a_sh[ks + hi * 8 + e][r_lo];
                    tb[e] = vnew_bf16[ks + hi * 8 + e][d];
                }
                memcpy(&va, ta, 16);
                memcpy(&vb, tb, 16);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
            }
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const int r = tm * 16 + hi * 8 + e;
                s_sh[r][d] = s_sh[r][d] * g_end + acc[e];
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 128 * 32; idx += 128) {
        const int r = idx >> 5, d = idx & 31;
        s_head[r * 128 + col0 + d] = (_Float16) fminf(fmaxf(s_sh[r][d], -65504.0f), 65504.0f);
    }
}

__global__ void k_fitq_gdn_col4(_Float16 * __restrict__ state,
                                float * __restrict__ verify_k,
                                float * __restrict__ verify_v,
                                float * __restrict__ verify_db,
                                const float * __restrict__ qkv,
                                const float * __restrict__ a_in, const float * __restrict__ b_in,
                                const uint16_t * __restrict__ a_log, const uint16_t * __restrict__ dt_bias,
                                float * __restrict__ out, int hk, int hv, int ab_stride,
                                int B, float eps, int commit,
                                const int32_t * __restrict__ slot_ptr, int64_t slot_stride) {
    const int h = blockIdx.x;
    const int col0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int d_loc = tid & 31;
    const int grp = tid >> 5;
    const int d_glob = col0 + d_loc;
    const int v_per_k = hv / hk;
    const int kh = h / v_per_k;
    const int conv_dim = (2 * hk + hv) * 128;

    float s_loc[32];
    // A committed row loads and stores its own slot's state. A verify block evolves each slot's
    // state through that slot's run of rows in registers and commits nothing.
    auto s_head_of = [&](int slot) -> _Float16 * {
        return state + (int64_t) slot * slot_stride + (int64_t) h * 16384;
    };
    auto load_state = [&](int slot) {
        _Float16 * s_head = s_head_of(slot);
        #pragma unroll
        for (int rr = 0; rr < 32; rr++) {
            s_loc[rr] = (float) s_head[(grp * 32 + rr) * 128 + d_glob];
        }
    };
    auto store_state = [&](int slot) {
        _Float16 * s_head = s_head_of(slot);
        #pragma unroll
        for (int rr = 0; rr < 32; rr++) {
            s_head[(grp * 32 + rr) * 128 + d_glob] = (_Float16) s_loc[rr];
        }
    };
    int cur_slot = -1;

    const float neg_exp_a = -expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);

    __shared__ float q_sh[128], k_sh[128], red_sh[4][33];

    for (int b = 0; b < B; b++) {
        const int slot = slot_ptr ? slot_ptr[b] : 0;
        if (commit) {
            load_state(slot);
        } else if (slot != cur_slot) {
            cur_slot = slot;
            load_state(slot);
        }
        const float * qkv_b = qkv + (int64_t) b * conv_dim;
        if (grp == 0) {
            float qv[4], kv[4];
            float qsq = 0.0f, ksq = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int idx = d_loc + s * 32;
                qv[s] = qkv_b[kh * 128 + idx];
                kv[s] = qkv_b[(hk + kh) * 128 + idx];
                qsq += qv[s] * qv[s];
                ksq += kv[s] * kv[s];
            }
            const float qinv = rsqrtf(fsum_wave(qsq) + eps) * rsqrtf(128.0f);
            const float kinv = rsqrtf(fsum_wave(ksq) + eps);
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const int idx = d_loc + s * 32;
                const float kn = kv[s] * kinv;
                q_sh[idx] = qv[s] * qinv;
                k_sh[idx] = kn;
                if (!commit && verify_k && blockIdx.y == 0 && h == kh * v_per_k) {
                    verify_k[((int64_t) b * hk + kh) * 128 + idx] = kn;
                }
            }
        }
        __syncthreads();

        const float ax = a_in[(int64_t) b * ab_stride + h] + dtb;
        const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
        const float decay = expf(neg_exp_a * sp);
        const float beta = sigmoid_f(b_in[(int64_t) b * ab_stride + h]);
        if (!commit && verify_db && blockIdx.y == 0 && tid == 0) {
            verify_db[(int64_t) b * 2 * hv + h] = decay;
            verify_db[(int64_t) b * 2 * hv + hv + h] = beta;
        }

        const float * k_grp = &k_sh[grp * 32];
        const float * q_grp = &q_sh[grp * 32];

        float kv_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 32; rr++) {
            const float sv = s_loc[rr] * decay;
            s_loc[rr] = sv;
            kv_part += sv * k_grp[rr];
        }
        red_sh[grp][d_loc] = kv_part;
        __syncthreads();

        const float kv_tot = (red_sh[0][d_loc] + red_sh[1][d_loc])
                           + (red_sh[2][d_loc] + red_sh[3][d_loc]);
        const float v_j = qkv_b[(2 * hk + h) * 128 + d_glob];
        if (!commit && verify_v && grp == 0) {
            verify_v[((int64_t) b * hv + h) * 128 + d_glob] = v_j;
        }
        const float delta = (v_j - kv_tot) * beta;

        float o_part = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 32; rr++) {
            const float sv = s_loc[rr] + k_grp[rr] * delta;
            o_part += sv * q_grp[rr];
            s_loc[rr] = (float) (_Float16) fminf(fmaxf(sv, -65504.0f), 65504.0f);
        }
        red_sh[grp][d_loc] = o_part;
        __syncthreads();

        if (grp == 0) {
            out[(int64_t) b * hv * 128 + h * 128 + d_glob] =
                (red_sh[0][d_loc] + red_sh[1][d_loc]) + (red_sh[2][d_loc] + red_sh[3][d_loc]);
        }
        if (commit) store_state(slot);
    }
}

__global__ void k_fitq_gdn_norm_gate(float * __restrict__ out, const float * __restrict__ z,
                                     const uint16_t * __restrict__ norm_w, int hv, int z_stride,
                                     float eps, int gate_is_silu) {
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    float * row = out + ((int64_t) b * hv + h) * 128;
    const float * zrow = z + (int64_t) b * z_stride + h * 128;
    float o[4];
    float osq = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const int j = lane + s * 32;
        o[s] = row[j];
        osq += o[s] * o[s];
    }
    const float inv = rsqrtf(fsum_wave(osq) * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const int j = lane + s * 32;
        const float zv = zrow[j];
        const float gv = gate_is_silu ? silu_f(zv) : sigmoid_f(zv);
        row[j] = (o[s] * inv * bf16_to_f32(norm_w[j])) * gv;
    }
}

// The same norm+gate with the out_proj's rotated quant as an epilogue: block h == 0 of each token
// waits for the row's `hv` blocks, then runs the quant for that token (1024 threads, 32 warps).
// Only the h == 0 blocks wait, and they wait on blocks that never wait, so the grid does not have
// to be resident for progress.
__global__ void k_fitq_gdn_norm_gate_quant(float * __restrict__ out, const float * __restrict__ z,
                                           const uint16_t * __restrict__ norm_w, int hv, int z_stride,
                                           float eps, int gate_is_silu, int B,
                                           const uint32_t * __restrict__ q_sign,
                                           int8_t * __restrict__ q_xq, float * __restrict__ q_xd,
                                           float * __restrict__ q_xtot, int q_xs,
                                           uint32_t * __restrict__ q_done, int spin_limit, int * err) {
    if ((int) blockIdx.y >= B) return;
    const int h = blockIdx.x, b = blockIdx.y;
    const int t = threadIdx.x;
    if (t < 32) {
        const int lane = t;
        float * row = out + ((int64_t) b * hv + h) * 128;
        const float * zrow = z + (int64_t) b * z_stride + h * 128;
        float o[4];
        float osq = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const int j = lane + s * 32;
            o[s] = row[j];
            osq += o[s] * o[s];
        }
        const float inv = rsqrtf(fsum_wave(osq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const int j = lane + s * 32;
            const float zv = zrow[j];
            const float gv = gate_is_silu ? silu_f(zv) : sigmoid_f(zv);
            row[j] = (o[s] * inv * bf16_to_f32(norm_w[j])) * gv;
        }
    }
    __syncthreads();
    if (t == 0) {
        __threadfence();
        atomicAdd(&q_done[b * MOE_PAIR_DONE_STRIDE], 1u);
    }
    if (h != 0) return;
    __shared__ float qsh[2048];
    __shared__ float qwtot[32];
    if (t == 0) {
        int spins = 0;
        for (;;) {
            const uint32_t got = __hip_atomic_load(&q_done[b * MOE_PAIR_DONE_STRIDE],
                                                   __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if ((int32_t) (got - (uint32_t) hv) >= 0) break;
            if (++spins >= spin_limit) { atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    had_quant_2048_body32w(out + (int64_t) b * 2048, q_sign, q_xq, q_xd, q_xtot, q_xs, b, qsh, qwtot);
    if (t == 0) q_done[b * MOE_PAIR_DONE_STRIDE] = 0u;
}

__global__ void k_fitq_commit_conv_ring(float * __restrict__ ring, const float * __restrict__ src,
                                        int dim, int src_stride, int ring_len, int pos0, int n_accept) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= dim) return;
    const int b0 = n_accept > ring_len ? n_accept - ring_len : 0;
    for (int b = b0; b < n_accept; b++) {
        ring[(int64_t) ((pos0 + b) % ring_len) * dim + c] = src[(int64_t) b * src_stride + c];
    }
}

// KV lives in 16-token pages: `page_table[slot * pages_per_slot + (pos >> 4)]` is the physical
// page id, so a slot's positions can live anywhere in the pool. Row `b` carries its own `pos`
// and `slot`, which is what lets one launch serve a batch of independent sequences.
__global__ void k_fitq_qsa_prep(const float * __restrict__ qg_in, const float * __restrict__ k_in,
                                const float * __restrict__ v_in,
                                const uint16_t * __restrict__ q_nw, const uint16_t * __restrict__ k_nw,
                                float * __restrict__ q_out, _Float16 * __restrict__ kc, _Float16 * __restrict__ vc,
                                int hq, int hkv, int kv_stride,
                                const int32_t * __restrict__ pos_ptr,
                                const int32_t * __restrict__ slot_ptr,
                                const int32_t * __restrict__ page_table, int pages_per_slot,
                                int rotary_dim, float rope_theta, float eps, int commit) {
    const int pos = pos_ptr[blockIdx.y];
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const bool is_q = h < hq;
    const int kh = h - hq;
    const float x = is_q ? qg_in[(int64_t) b * hq * 512 + h * 512 + d]
                         : k_in[(int64_t) b * kv_stride + kh * 256 + d];
    float sq = fsum_wave(x * x);
    __shared__ float sh[8], vec[128], rs_s;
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
    if (d < rotary_dim) vec[d] = val;
    __syncthreads();
    if (d < rotary_dim) {
        const int half_r = rotary_dim >> 1;
        const int half_i = d < half_r ? d : (d - half_r);
        const float inv_f = powf(rope_theta, -((float) (2 * half_i) / (float) rotary_dim));
        const float ang = (float) pos * inv_f;
        const float cs = cosf(ang), sn = sinf(ang);
        const float partner = d < half_r ? -vec[d + half_r] : vec[d - half_r];
        val = val * cs + partner * sn;
    }
    if (is_q) {
        q_out[(int64_t) b * hq * 256 + h * 256 + d] = val;
    } else if (commit) {
        const int slot = slot_ptr[b];
        const int pg = page_table[(int64_t) slot * pages_per_slot + (pos >> 4)];
        const int64_t dst = (int64_t) (pg * 16 + (pos & 15)) * hkv * 256 + kh * 256 + d;
        kc[dst] = (_Float16) val;
        vc[dst] = (_Float16) v_in[(int64_t) b * kv_stride + kh * 256 + d];
    }
}

__global__ void k_fitq_qsa_attn(const float * __restrict__ q_in, const float * __restrict__ qg_in,
                                const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
                                float * __restrict__ out, int hq, int hkv, int q_head_start,
                                int kv_head_start, int kv_group_size,
                                const int32_t * __restrict__ pos_ptr,
                                const int32_t * __restrict__ slot_ptr,
                                const int32_t * __restrict__ page_table, int pages_per_slot) {
    const int pos = pos_ptr[blockIdx.y];
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int kh = (q_head_start + h) / kv_group_size - kv_head_start;
    const int kv_len = pos + 1;
    const int d0 = lane * 8;
    const float4 q0 = *(const float4 *) (q_in + (int64_t) b * hq * 256 + h * 256 + d0);
    const float4 q1 = *(const float4 *) (q_in + (int64_t) b * hq * 256 + h * 256 + d0 + 4);
    const float sc = 1.0f / 16.0f;
    const float qv0 = q0.x * sc, qv1 = q0.y * sc, qv2 = q0.z * sc, qv3 = q0.w * sc;
    const float qv4 = q1.x * sc, qv5 = q1.y * sc, qv6 = q1.z * sc, qv7 = q1.w * sc;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    const int64_t kv_stride = (int64_t) hkv * 256;
    const _Float16 * kbase = kc + (int64_t) kh * 256 + d0;
    const _Float16 * vbase = vc + (int64_t) kh * 256 + d0;
    const int32_t * table = page_table + (int64_t) slot_ptr[b] * pages_per_slot;

    for (int s = 0; s < kv_len;) {
        const int pg = table[s >> 4];
        const int seg_end = kv_len < (((s >> 4) + 1) << 4) ? kv_len : (((s >> 4) + 1) << 4);
        #pragma unroll 4
        for (; s < seg_end; s++) {
            const int64_t row = (int64_t) pg * 16 + (s & 15);
            v8h kv, vv;
            memcpy(&kv, kbase + row * kv_stride, 16);
            memcpy(&vv, vbase + row * kv_stride, 16);
            float dot = qv0 * (float) kv[0] + qv1 * (float) kv[1] + qv2 * (float) kv[2] + qv3 * (float) kv[3]
                      + qv4 * (float) kv[4] + qv5 * (float) kv[5] + qv6 * (float) kv[6] + qv7 * (float) kv[7];
            const float score = fsum_wave(dot);
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p = expf(score - m_new);
            a0 = a0 * alpha + p * (float) vv[0]; a1 = a1 * alpha + p * (float) vv[1];
            a2 = a2 * alpha + p * (float) vv[2]; a3 = a3 * alpha + p * (float) vv[3];
            a4 = a4 * alpha + p * (float) vv[4]; a5 = a5 * alpha + p * (float) vv[5];
            a6 = a6 * alpha + p * (float) vv[6]; a7 = a7 * alpha + p * (float) vv[7];
            l = l * alpha + p;
            m = m_new;
        }
    }

    const float inv_l = 1.0f / l;
    const float4 g0 = *(const float4 *) (qg_in + (int64_t) b * hq * 512 + h * 512 + 256 + d0);
    const float4 g1 = *(const float4 *) (qg_in + (int64_t) b * hq * 512 + h * 512 + 256 + d0 + 4);
    float4 o0 = { a0 * inv_l * sigmoid_f(g0.x), a1 * inv_l * sigmoid_f(g0.y),
                  a2 * inv_l * sigmoid_f(g0.z), a3 * inv_l * sigmoid_f(g0.w) };
    float4 o1 = { a4 * inv_l * sigmoid_f(g1.x), a5 * inv_l * sigmoid_f(g1.y),
                  a6 * inv_l * sigmoid_f(g1.z), a7 * inv_l * sigmoid_f(g1.w) };
    *(float4 *) (out + (int64_t) b * hq * 256 + h * 256 + d0) = o0;
    *(float4 *) (out + (int64_t) b * hq * 256 + h * 256 + d0 + 4) = o1;
}

__global__ void k_fitq_qsa_attn_split4(const float * __restrict__ q_in, const float * __restrict__ qg_in,
                                       const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
                                       float * __restrict__ out, int hq, int hkv, int q_head_start,
                                       int kv_head_start, int kv_group_size,
                                       const int32_t * __restrict__ pos_ptr,
                                       const int32_t * __restrict__ slot_ptr,
                                       const int32_t * __restrict__ page_table, int pages_per_slot) {
    const int pos = pos_ptr[blockIdx.y];
    const int h = blockIdx.x, b = blockIdx.y;
    const int sp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = (q_head_start + h) / kv_group_size - kv_head_start;
    const int kv_len = pos + 1;
    const int d0 = lane * 8;
    const float4 q0 = *(const float4 *) (q_in + (int64_t) b * hq * 256 + h * 256 + d0);
    const float4 q1 = *(const float4 *) (q_in + (int64_t) b * hq * 256 + h * 256 + d0 + 4);
    const float sc = 1.0f / 16.0f;
    const float qv0 = q0.x * sc, qv1 = q0.y * sc, qv2 = q0.z * sc, qv3 = q0.w * sc;
    const float qv4 = q1.x * sc, qv5 = q1.y * sc, qv6 = q1.z * sc, qv7 = q1.w * sc;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    const int64_t kv_stride = (int64_t) hkv * 256;
    const _Float16 * kbase = kc + (int64_t) kh * 256 + d0;
    const _Float16 * vbase = vc + (int64_t) kh * 256 + d0;
    const int32_t * table = page_table + (int64_t) slot_ptr[b] * pages_per_slot;
    const int begin = (kv_len * sp) >> 2;
    const int end = (kv_len * (sp + 1)) >> 2;

    for (int s = begin; s < end;) {
        const int pg = table[s >> 4];
        const int seg_end = end < (((s >> 4) + 1) << 4) ? end : (((s >> 4) + 1) << 4);
        for (; s < seg_end; s++) {
            const int64_t row = (int64_t) pg * 16 + (s & 15);
            v8h kv, vv;
            memcpy(&kv, kbase + row * kv_stride, 16);
            memcpy(&vv, vbase + row * kv_stride, 16);
            float dot = qv0 * (float) kv[0] + qv1 * (float) kv[1] + qv2 * (float) kv[2] + qv3 * (float) kv[3]
                      + qv4 * (float) kv[4] + qv5 * (float) kv[5] + qv6 * (float) kv[6] + qv7 * (float) kv[7];
            const float score = fsum_wave(dot);
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p = expf(score - m_new);
            a0 = a0 * alpha + p * (float) vv[0]; a1 = a1 * alpha + p * (float) vv[1];
            a2 = a2 * alpha + p * (float) vv[2]; a3 = a3 * alpha + p * (float) vv[3];
            a4 = a4 * alpha + p * (float) vv[4]; a5 = a5 * alpha + p * (float) vv[5];
            a6 = a6 * alpha + p * (float) vv[6]; a7 = a7 * alpha + p * (float) vv[7];
            l = l * alpha + p;
            m = m_new;
        }
    }

    __shared__ float sm[4][32];
    __shared__ float sl[4][32];
    __shared__ float sa[4][32][8];
    sm[sp][lane] = m;
    sl[sp][lane] = l;
    sa[sp][lane][0] = a0; sa[sp][lane][1] = a1; sa[sp][lane][2] = a2; sa[sp][lane][3] = a3;
    sa[sp][lane][4] = a4; sa[sp][lane][5] = a5; sa[sp][lane][6] = a6; sa[sp][lane][7] = a7;
    __syncthreads();

    if (sp == 0) {
        float mg = sm[0][lane];
        #pragma unroll
        for (int j = 1; j < 4; j++) mg = fmaxf(mg, sm[j][lane]);
        float lg = 0.0f;
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float alpha = expf(sm[j][lane] - mg);
            lg += sl[j][lane] * alpha;
            g0 += sa[j][lane][0] * alpha; g1 += sa[j][lane][1] * alpha;
            g2 += sa[j][lane][2] * alpha; g3 += sa[j][lane][3] * alpha;
            g4 += sa[j][lane][4] * alpha; g5 += sa[j][lane][5] * alpha;
            g6 += sa[j][lane][6] * alpha; g7 += sa[j][lane][7] * alpha;
        }
        const float inv_l = 1.0f / lg;
        const float4 qg0 = *(const float4 *) (qg_in + (int64_t) b * hq * 512 + h * 512 + 256 + d0);
        const float4 qg1 = *(const float4 *) (qg_in + (int64_t) b * hq * 512 + h * 512 + 256 + d0 + 4);
        float4 o0 = { g0 * inv_l * sigmoid_f(qg0.x), g1 * inv_l * sigmoid_f(qg0.y),
                      g2 * inv_l * sigmoid_f(qg0.z), g3 * inv_l * sigmoid_f(qg0.w) };
        float4 o1 = { g4 * inv_l * sigmoid_f(qg1.x), g5 * inv_l * sigmoid_f(qg1.y),
                      g6 * inv_l * sigmoid_f(qg1.z), g7 * inv_l * sigmoid_f(qg1.w) };
        *(float4 *) (out + (int64_t) b * hq * 256 + h * 256 + d0) = o0;
        *(float4 *) (out + (int64_t) b * hq * 256 + h * 256 + d0 + 4) = o1;
    }
}

__global__ void k_fitq_qsa_attn_flash(const float * __restrict__ q_in, const float * __restrict__ qg_in,
                                      const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
                                      float * __restrict__ out, int hq, int hkv, int q_head_start,
                                      int kv_head_start, int kv_group_size,
                                      const int32_t * __restrict__ pos0_ptr,
                                      const int32_t * __restrict__ slot_ptr,
                                      const int32_t * __restrict__ page_table, int pages_per_slot, int B) {
    const int pos0 = *pos0_ptr;
    const int h = blockIdx.x;
    const int b0 = (int) blockIdx.y * 16;
    const int nb = (B - b0) < 16 ? (B - b0) : 16;
    if (nb <= 0) return;
    const int kh = (q_head_start + h) / kv_group_size - kv_head_start;
    const int32_t * table = page_table + (int64_t) slot_ptr[0] * pages_per_slot;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;

    __shared__ _Float16 q_sh[16][256];
    __shared__ _Float16 kv_sh[32][256];
    __shared__ float s_part[2][16][32];
    __shared__ _Float16 p_sh[16][32];
    __shared__ float m_sh[16], l_sh[16], alpha_sh[16];

    const float sc = 1.0f / 16.0f;
    for (int idx = tid; idx < (16 * 256) / 4; idx += 128) {
        const int r = idx >> 6;
        const int d = (idx & 63) << 2;
        if (r < nb) {
            const float4 qv = *(const float4 *) (q_in + (int64_t) (b0 + r) * hq * 256 + h * 256 + d);
            q_sh[r][d + 0] = (_Float16) (qv.x * sc);
            q_sh[r][d + 1] = (_Float16) (qv.y * sc);
            q_sh[r][d + 2] = (_Float16) (qv.z * sc);
            q_sh[r][d + 3] = (_Float16) (qv.w * sc);
        } else {
            q_sh[r][d + 0] = (_Float16) 0.0f;
            q_sh[r][d + 1] = (_Float16) 0.0f;
            q_sh[r][d + 2] = (_Float16) 0.0f;
            q_sh[r][d + 3] = (_Float16) 0.0f;
        }
    }
    if (tid < 16) {
        m_sh[tid] = -1e30f;
        l_sh[tid] = 0.0f;
        alpha_sh[tid] = 1.0f;
    }
    __syncthreads();

    v8f o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; dt++) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int kv_end = pos0 + b0 + nb;
    const int64_t kv_stride = (int64_t) hkv * 256;
    const _Float16 * k_head = kc + (int64_t) kh * 256;
    const _Float16 * v_head = vc + (int64_t) kh * 256;

    for (int kv0 = 0; kv0 < kv_end; kv0 += 32) {
        const int nk = (kv_end - kv0) < 32 ? (kv_end - kv0) : 32;

        for (int idx = tid; idx < (32 * 256) / 8; idx += 128) {
            const int r = idx >> 5;
            const int d = (idx & 31) << 3;
            if (r < nk) {
                const int s = kv0 + r;
                const int64_t row = (int64_t) table[s >> 4] * 16 + (s & 15);
                *(uint4 *) &kv_sh[r][d] = *(const uint4 *) (k_head + row * kv_stride + d);
            } else {
                *(uint4 *) &kv_sh[r][d] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int kt = wid >> 1;
        const int khalf = wid & 1;
        v8f sc_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = khalf * 128; ks < (khalf + 1) * 128; ks += 16) {
            v8h vq, vk;
            memcpy(&vq, &q_sh[lo][ks + hi * 8], 16);
            memcpy(&vk, &kv_sh[kt * 16 + lo][ks + hi * 8], 16);
            sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vq, vk, sc_acc);
        }
        const int k_col = kt * 16 + lo;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            s_part[khalf][hi * 8 + e][k_col] = sc_acc[e];
        }
        __syncthreads();

        for (int rr = 0; rr < 4; rr++) {
            const int r = wid * 4 + rr;
            if (r < nb) {
                const int kpos = kv0 + lane;
                const bool valid = kpos <= (pos0 + b0 + r);
                const float score = valid ? (s_part[0][r][lane] + s_part[1][r][lane]) : -1e30f;
                const float m_tile = fmax_wave(score);
                const float m_old = m_sh[r];
                const float m_new = fmaxf(m_old, m_tile);
                const float al = expf(m_old - m_new);
                const float pv = valid ? expf(score - m_new) : 0.0f;
                const float l_tile = fsum_wave(pv);
                p_sh[r][lane] = (_Float16) pv;
                if (lane == 0) {
                    alpha_sh[r] = al;
                    l_sh[r] = l_sh[r] * al + l_tile;
                    m_sh[r] = m_new;
                }
            } else {
                p_sh[r][lane] = (_Float16) 0.0f;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < (32 * 256) / 8; idx += 128) {
            const int r = idx >> 5;
            const int d = (idx & 31) << 3;
            if (r < nk) {
                const int s = kv0 + r;
                const int64_t row = (int64_t) table[s >> 4] * 16 + (s & 15);
                *(uint4 *) &kv_sh[r][d] = *(const uint4 *) (v_head + row * kv_stride + d);
            } else {
                *(uint4 *) &kv_sh[r][d] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const float al = alpha_sh[lo];
        #pragma unroll
        for (int dt = 0; dt < 4; dt++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) o_acc[dt][e] *= al;
            const int d_col = (wid * 4 + dt) * 16 + lo;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                v8h vv, vp;
                _Float16 tv[8];
                #pragma unroll
                for (int e = 0; e < 8; e++) tv[e] = kv_sh[ks + hi * 8 + e][d_col];
                memcpy(&vv, tv, 16);
                memcpy(&vp, &p_sh[lo][ks + hi * 8], 16);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, vp, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (lo < nb) {
        const float inv_l = 1.0f / l_sh[lo];
        const float * gbase = qg_in + (int64_t) (b0 + lo) * hq * 512 + h * 512 + 256;
        float * obase = out + (int64_t) (b0 + lo) * hq * 256 + h * 256;
        #pragma unroll
        for (int dt = 0; dt < 4; dt++) {
            const int d0 = (wid * 4 + dt) * 16 + hi * 8;
            const float4 g0 = *(const float4 *) (gbase + d0);
            const float4 g1 = *(const float4 *) (gbase + d0 + 4);
            float4 o0 = {
                o_acc[dt][0] * inv_l * sigmoid_f(g0.x), o_acc[dt][1] * inv_l * sigmoid_f(g0.y),
                o_acc[dt][2] * inv_l * sigmoid_f(g0.z), o_acc[dt][3] * inv_l * sigmoid_f(g0.w),
            };
            float4 o1 = {
                o_acc[dt][4] * inv_l * sigmoid_f(g1.x), o_acc[dt][5] * inv_l * sigmoid_f(g1.y),
                o_acc[dt][6] * inv_l * sigmoid_f(g1.z), o_acc[dt][7] * inv_l * sigmoid_f(g1.w),
            };
            *(float4 *) (obase + d0) = o0;
            *(float4 *) (obase + d0 + 4) = o1;
        }
    }
}

__global__ void k_fitq_qsa_idx_qk(const float * __restrict__ qk_in, const uint16_t * __restrict__ q_nw,
                                  float * __restrict__ q_out, float * __restrict__ k_out,
                                  const int32_t * __restrict__ pos_ptr, int B) {
    const int b = blockIdx.x, unit = blockIdx.y, lane = threadIdx.x;
    if (b >= B) return;
    const int pos = pos_ptr[b];
    const int d0 = lane * 4;
    float x[4];
    const float * src = qk_in + (int64_t) b * 640 + unit * 128 + d0;
    #pragma unroll
    for (int i = 0; i < 4; i++) x[i] = src[i];
    if (unit == 4) {
        float * dst = k_out + (int64_t) b * 128 + d0;
        #pragma unroll
        for (int i = 0; i < 4; i++) dst[i] = x[i];
        return;
    }
    float sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    sq = fsum_wave(sq);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; i++) x[i] *= inv * (1.0f + bf16_to_f32(q_nw[d0 + i]));

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = d0 + i;
        const float p = __shfl_xor(x[i], 8, 32);
        const float inv_f = powf(10000000.0f, -((float) (2 * (d & 31)) / 64.0f));
        const float ang = (float) pos * inv_f;
        const float cs = cosf(ang), sn = sinf(ang);
        const float rot = d < 32 ? x[i] * cs - p * sn : x[i] * cs + p * sn;
        x[i] = d < 64 ? rot : x[i];
    }
    float * dst = q_out + ((int64_t) b * 4 + unit) * 128 + d0;
    #pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = x[i];
}

// Each row carries its own position and slot: the 4-row partial group (`tail`) and the
// 4-token-group indexer key cache live per slot. A run of rows on one slot carries `stail`
// in shared memory and loads/stores the slot's tail only when the slot changes.
__global__ void k_fitq_qsa_idx_finalize(const float * __restrict__ k_raw, const uint16_t * __restrict__ k_nw,
                                        float * __restrict__ tail, float * __restrict__ tail_steps,
                                        _Float16 * __restrict__ kc_out, const int32_t * __restrict__ pos_ptr,
                                        const int32_t * __restrict__ slot_ptr, int groups_per_slot,
                                        int tail_stride, int B, int commit) {
    const int d = threadIdx.x;
    __shared__ float stail[4][128];
    __shared__ float mvals[128];
    __shared__ float sh[4];
    int cur_slot = -1;
    for (int i = 0; i < B; i++) {
        const int p = pos_ptr[i];
        const int slot = slot_ptr[i];
        if (slot != cur_slot) {
            if (cur_slot >= 0 && commit) {
                float * tail_c = tail + (int64_t) cur_slot * tail_stride;
                #pragma unroll
                for (int s = 0; s < 4; s++) tail_c[s * 128 + d] = stail[s][d];
            }
            cur_slot = slot;
            const float * tail_s = tail + (int64_t) slot * tail_stride;
            #pragma unroll
            for (int s = 0; s < 4; s++) stail[s][d] = tail_s[s * 128 + d];
            __syncthreads();
        }
        const int r = p & 3;
        stail[r][d] = k_raw[(int64_t) i * 128 + d];
        if (r == 3) {
            const float mean = (stail[0][d] + stail[1][d] + stail[2][d] + stail[3][d]) * 0.25f;
            float sq = mean * mean;
            sq = fsum_wave(sq);
            if ((d & 31) == 0) sh[d >> 5] = sq;
            __syncthreads();
            const float inv = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) * (1.0f / 128.0f) + 1e-6f);
            mvals[d] = mean * inv * (1.0f + bf16_to_f32(k_nw[d]));
            __syncthreads();
            float y = mvals[d];
            if (d < 64) {
                const float inv_f = powf(10000000.0f, -((float) (2 * (d & 31)) / 64.0f));
                const float ang = (float) (p & ~3) * inv_f;
                const float cs = cosf(ang), sn = sinf(ang);
                const float partner = d < 32 ? -mvals[d + 32] : mvals[d - 32];
                y = mvals[d] * cs + partner * sn;
            }
            kc_out[((int64_t) slot * groups_per_slot + (p >> 2)) * 128 + d] = (_Float16) y;
            #pragma unroll
            for (int s = 0; s < 4; s++) stail[s][d] = 0.0f;
        }
        if (tail_steps != nullptr) {
            #pragma unroll
            for (int s = 0; s < 4; s++) tail_steps[((int64_t) i * 4 + s) * 128 + d] = stail[s][d];
        }
        __syncthreads();
    }
    if (cur_slot >= 0 && commit) {
        float * tail_c = tail + (int64_t) cur_slot * tail_stride;
        #pragma unroll
        for (int s = 0; s < 4; s++) tail_c[s * 128 + d] = stail[s][d];
    }
}

__global__ void k_fitq_qsa_idx_score(const float * __restrict__ idx_q, const _Float16 * __restrict__ kc,
                                     float * __restrict__ scores, const int32_t * __restrict__ pos_ptr,
                                     const int32_t * __restrict__ slot_ptr, int groups_per_slot,
                                     int B, int stride) {
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    const int h = t & 3;
    const int ncand = (pos_ptr[b] + 1) >> 2;
    const int slot = slot_ptr[b];
    const float * qrow = idx_q + ((int64_t) b * 4 + h) * 128;
    for (int base = (int) blockIdx.x * 64; base < ncand; base += (int) gridDim.x * 64) {
        const int g = base + (t >> 2);
        const bool active = g < ncand;
        const int gg = active ? g : 0;
        const _Float16 * krow = kc + ((int64_t) slot * groups_per_slot + gg) * 128;
        float dot = 0.0f;
        for (int i = 0; i < 128; i++) dot += qrow[i] * (float) krow[i];
        dot = fmaxf(dot, 0.0f);
        dot += __shfl_xor(dot, 1, 32);
        dot += __shfl_xor(dot, 2, 32);
        if (active && (t & 3) == 0) scores[(int64_t) b * stride + g] = dot * (1.0f / sqrtf(128.0f));
    }
}

__device__ __forceinline__ bool idx_key_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__global__ void k_fitq_qsa_idx_topk(const float * __restrict__ scores, int32_t * __restrict__ sel,
                                    int32_t * __restrict__ sel_n, const int32_t * __restrict__ pos_ptr,
                                    int B, int stride) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int ncand = (pos_ptr[b] + 1) >> 2;
    const int nsel = ncand < 512 ? ncand : 512;
    if (t == 0) sel_n[b] = nsel;
    __shared__ float av[512];
    __shared__ int ai[512];
    __shared__ float tv[2048];
    __shared__ int ti[2048];
    __shared__ float mv[1024];
    __shared__ int mi[1024];
    #pragma unroll
    for (int i = t; i < 512; i += 512) { av[i] = -1e30f; ai[i] = 0x7fffffff; }
    __syncthreads();
    for (int base = 0; base < ncand; base += 2048) {
        #pragma unroll
        for (int i = t; i < 2048; i += 512) {
            const int g = base + i;
            if (g < ncand) { tv[i] = scores[(int64_t) b * stride + g]; ti[i] = g; }
            else { tv[i] = -1e30f; ti[i] = 0x7fffffff; }
        }
        __syncthreads();

        for (int k = 2; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = t; i < 2048; i += 512) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool up = (i & k) == 0;
                        const bool sw = up ? !idx_key_better(tv[i], ti[i], tv[ixj], ti[ixj])
                                           : idx_key_better(tv[i], ti[i], tv[ixj], ti[ixj]);
                        if (sw) {
                            const float v = tv[i]; tv[i] = tv[ixj]; tv[ixj] = v;
                            const int x = ti[i]; ti[i] = ti[ixj]; ti[ixj] = x;
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int i = t; i < 512; i += 512) {
            mv[i] = av[i]; mi[i] = ai[i];
            mv[512 + i] = tv[511 - i]; mi[512 + i] = ti[511 - i];
        }
        __syncthreads();
        for (int j = 512; j > 0; j >>= 1) {
            for (int i = t; i < 1024; i += 512) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool sw = !idx_key_better(mv[i], mi[i], mv[ixj], mi[ixj]);
                    if (sw) {
                        const float v = mv[i]; mv[i] = mv[ixj]; mv[ixj] = v;
                        const int x = mi[i]; mi[i] = mi[ixj]; mi[ixj] = x;
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = t; i < 512; i += 512) { av[i] = mv[i]; ai[i] = mi[i]; }
        __syncthreads();
    }
    #pragma unroll
    for (int i = t; i < 512; i += 512) sel[(int64_t) b * 512 + i] = i < nsel ? ai[i] : -1;
}

__device__ __forceinline__ void qsa_attn_step(const _Float16 * __restrict__ krow,
                                              const _Float16 * __restrict__ vrow, const float * __restrict__ qv,
                                              float &m, float &l, float * __restrict__ a) {
    v8h kv, vv;
    memcpy(&kv, krow, 16);
    memcpy(&vv, vrow, 16);
    float dot = qv[0] * (float) kv[0] + qv[1] * (float) kv[1] + qv[2] * (float) kv[2] + qv[3] * (float) kv[3] +
                qv[4] * (float) kv[4] + qv[5] * (float) kv[5] + qv[6] * (float) kv[6] + qv[7] * (float) kv[7];
    const float score = fsum_wave(dot);
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    #pragma unroll
    for (int i = 0; i < 8; i++) a[i] = a[i] * alpha + p * (float) vv[i];
    l = l * alpha + p;
    m = m_new;
}

__global__ void k_fitq_qsa_attn_sparse(const float * __restrict__ q_in, const int32_t * __restrict__ sel,
                                       const int32_t * __restrict__ sel_n, const _Float16 * __restrict__ kc,
                                       const _Float16 * __restrict__ vc, float * __restrict__ pm,
                                       float * __restrict__ pl, float * __restrict__ pacc, int hq, int hkv,
                                       int q_head_start, int kv_head_start, int kv_group_size,
                                       const int32_t * __restrict__ pos_ptr,
                                       const int32_t * __restrict__ slot_ptr,
                                       const int32_t * __restrict__ page_table, int pages_per_slot, int B) {
    const int h = blockIdx.x, s = blockIdx.y, b = blockIdx.z, lane = threadIdx.x;
    if (b >= B) return;
    const int pos = pos_ptr[b];
    const int32_t * table = page_table + (int64_t) slot_ptr[b] * pages_per_slot;
    const int kh = (q_head_start + h) / kv_group_size - kv_head_start;
    const int nsel = sel_n[b];
    const int chunk = (nsel + 7) / 8;
    const int g_lo = s * chunk;
    const int g_hi = g_lo + chunk < nsel ? g_lo + chunk : nsel;
    const int d0 = lane * 8;
    const float * qrow = q_in + (int64_t) b * hq * 256 + h * 256 + d0;
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) qv[i] = qrow[i] * (1.0f / 16.0f);
    float m = -1e30f, l = 0.0f, a[8] = {0};
    const int64_t kv_stride = (int64_t) hkv * 256;
    for (int gi = g_lo; gi < g_hi; gi++) {
        const int g = sel[(int64_t) b * 512 + gi];
        const int base_pos = g * 4;
        // A 4-token group never straddles a 16-token KV page.
        const int64_t row0 = (int64_t) table[base_pos >> 4] * 16 + (base_pos & 15);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const int64_t row = row0 + t;
            qsa_attn_step(kc + row * kv_stride + kh * 256 + d0, vc + row * kv_stride + kh * 256 + d0,
                          qv, m, l, a);
        }
    }
    if (s == 0) {
        const int cg = (pos + 1) >> 2;
        for (int j = 0; j < 3; j++) {
            const int p = cg * 4 + j;
            if (p > pos) break;
            const int64_t row = (int64_t) table[p >> 4] * 16 + (p & 15);
            qsa_attn_step(kc + row * kv_stride + kh * 256 + d0, vc + row * kv_stride + kh * 256 + d0,
                          qv, m, l, a);
        }
    }
    const int64_t sp = (int64_t) b * hq * 8 + h * 8 + s;
    pm[sp] = m;
    pl[sp] = l;
    float * pab = pacc + sp * 256 + d0;
    #pragma unroll
    for (int i = 0; i < 8; i++) pab[i] = a[i];
}

__global__ void k_fitq_qsa_attn_merge(const float * __restrict__ pm, const float * __restrict__ pl,
                                      const float * __restrict__ pacc, const float * __restrict__ qg_in,
                                      float * __restrict__ out, int hq, int B) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    if (b >= B) return;
    float M = -1e30f;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        const int64_t sp = (int64_t) b * hq * 8 + h * 8 + s;
        if (pl[sp] > 0.0f) M = fmaxf(M, pm[sp]);
    }
    float l = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        const int64_t sp = (int64_t) b * hq * 8 + h * 8 + s;
        const float ls = pl[sp];
        if (ls > 0.0f) {
            const float w = expf(pm[sp] - M);
            l += ls * w;
            acc += pacc[sp * 256 + d] * w;
        }
    }
    const float gate = qg_in[(int64_t) b * hq * 512 + h * 512 + 256 + d];
    out[(int64_t) b * hq * 256 + h * 256 + d] = (l > 0.0f ? acc / l : 0.0f) * sigmoid_f(gate);
}

__global__ void k_fitq_moe_route_256(const float * __restrict__ logits, int32_t * __restrict__ tok_idx,
                                     int32_t * __restrict__ exp_ids, float * __restrict__ exp_weights,
                                     int top_k, int expert_start, int expert_end) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const float * row = logits + (int64_t) b * 256;
    float x[8];
    float mx = -1e30f;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        x[s] = row[s * 32 + lane];
        mx = fmaxf(mx, x[s]);
    }
    mx = fmax_wave(mx);
    float p[8];
    float sm = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        p[s] = expf(x[s] - mx);
        sm += p[s];
    }
    const float inv_sm = 1.0f / fsum_wave(sm);
    #pragma unroll
    for (int s = 0; s < 8; s++) p[s] *= inv_sm;

    int sel_i[16];
    float sel_w[16];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        float lv = -1e30f;
        int li = 256;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            const int idx = s * 32 + lane;
            if (p[s] > lv || (p[s] == lv && idx < li)) {
                lv = p[s];
                li = idx;
            }
        }
        float bv = lv;
        int bi = li;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        sel_i[k] = bi;
        sel_w[k] = bv;
        wsum += bv;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            if (s * 32 + lane == bi) p[s] = -1e30f;
        }
    }
    if (lane < top_k) {
        const int global_e = sel_i[lane];
        const int out_idx = b * top_k + lane;
        tok_idx[out_idx] = b;
        exp_ids[out_idx] = (global_e >= expert_start && global_e < expert_end)
                               ? (global_e - expert_start)
                               : -1;
        exp_weights[out_idx] = sel_w[lane] / wsum;
    }
}

__global__ void k_fitq_moe_route_group_256(
    const float * __restrict__ logits, int32_t * __restrict__ tok_idx,
    int32_t * __restrict__ exp_ids, float * __restrict__ exp_weights,
    int32_t * __restrict__ n_groups, int32_t * __restrict__ grp_exp,
    int32_t * __restrict__ grp_cnt, int32_t * __restrict__ grp_pairs,
    int32_t * __restrict__ grp_toks, int32_t * __restrict__ pair_grp,
    int B, int top_k, int expert_start, int expert_end, int n_local_experts) {
    const int lane = threadIdx.x & 31;
    for (int tok = (int) (threadIdx.x >> 5); tok < B; tok += 16) {
        const float * row = logits + (int64_t) tok * 256;
        float x[8];
        float mx = -1e30f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            x[s] = row[s * 32 + lane];
            mx = fmaxf(mx, x[s]);
        }
        mx = fmax_wave(mx);
        float p[8];
        float sm = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            p[s] = expf(x[s] - mx);
            sm += p[s];
        }
        const float inv_sm = 1.0f / fsum_wave(sm);
        #pragma unroll
        for (int s = 0; s < 8; s++) p[s] *= inv_sm;

        int sel_i[16];
        float sel_w[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; k++) {
            float lv = -1e30f;
            int li = 256;
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                const int idx = s * 32 + lane;
                if (p[s] > lv || (p[s] == lv && idx < li)) {
                    lv = p[s];
                    li = idx;
                }
            }
            float bv = lv;
            int bi = li;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int oi = __shfl_xor(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            sel_i[k] = bi;
            sel_w[k] = bv;
            wsum += bv;
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                if (s * 32 + lane == bi) p[s] = -1e30f;
            }
        }
        if (lane < top_k) {
            const int global_e = sel_i[lane];
            const int out_idx = tok * top_k + lane;
            tok_idx[out_idx] = tok;
            exp_ids[out_idx] = (global_e >= expert_start && global_e < expert_end)
                                   ? (global_e - expert_start)
                                   : -1;
            exp_weights[out_idx] = sel_w[lane] / wsum;
        }
    }
    __syncthreads();

    const int t = threadIdx.x;
    const int n_pairs = B * top_k;
    __shared__ int g_counter;
    if (t == 0) g_counter = 0;

    if (n_local_experts <= 512) {
        __shared__ int cnt[512];
        __shared__ int base_grp[512];
        __shared__ int fill[512];
        for (int e = t; e < n_local_experts; e += blockDim.x) cnt[e] = 0;
        __syncthreads();

        for (int p = t; p < n_pairs; p += blockDim.x) {
            const int e = exp_ids[p];
            if (e >= 0 && e < n_local_experts) atomicAdd(&cnt[e], 1);
        }
        __syncthreads();

        for (int e = t; e < n_local_experts; e += blockDim.x) {
            const int c = cnt[e];
            fill[e] = 0;
            if (c > 0) {
                const int ng = (c + 15) >> 4;
                const int bg = atomicAdd(&g_counter, ng);
                base_grp[e] = bg;
                for (int k = 0; k < ng; k++) {
                    grp_exp[bg + k] = e;
                    grp_cnt[bg + k] = (k + 1 == ng) ? (c - (k << 4)) : 16;
                }
            }
        }
        __syncthreads();

        for (int p = t; p < n_pairs; p += blockDim.x) {
            const int e = exp_ids[p];
            if (e >= 0 && e < n_local_experts) {
                const int pos = atomicAdd(&fill[e], 1);
                const int g = base_grp[e] + (pos >> 4);
                const int slot = pos & 15;
                grp_pairs[g * 16 + slot] = p;
                grp_toks[g * 16 + slot] = tok_idx[p];
                pair_grp[p] = g;
            }
        }
        __syncthreads();
        if (t == 0) *n_groups = g_counter;
        return;
    }

    __syncthreads();
    for (int e = t; e < n_local_experts; e += blockDim.x) {
        int pairs[16], toks[16], cnt = 0;
        for (int p = 0; p < n_pairs; p++) {
            if (exp_ids[p] == e) {
                pairs[cnt] = p;
                toks[cnt] = tok_idx[p];
                cnt++;
                if (cnt == 16) {
                    const int g = atomicAdd(&g_counter, 1);
                    grp_exp[g] = e;
                    grp_cnt[g] = 16;
                    for (int j = 0; j < 16; j++) {
                        grp_pairs[g * 16 + j] = pairs[j];
                        grp_toks[g * 16 + j] = toks[j];
                        pair_grp[pairs[j]] = g;
                    }
                    cnt = 0;
                }
            }
        }
        if (cnt > 0) {
            const int g = atomicAdd(&g_counter, 1);
            grp_exp[g] = e;
            grp_cnt[g] = cnt;
            for (int j = 0; j < cnt; j++) {
                grp_pairs[g * 16 + j] = pairs[j];
                grp_toks[g * 16 + j] = toks[j];
                pair_grp[pairs[j]] = g;
            }
        }
    }
    __syncthreads();
    if (t == 0) *n_groups = g_counter;
}

__global__ void k_fitq_moe_route(const float * __restrict__ logits, int32_t * __restrict__ tok_idx,
                                 int32_t * __restrict__ exp_ids, float * __restrict__ exp_weights,
                                 int n_experts, int top_k, int expert_start, int expert_end) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int nwaves = blockDim.x >> 5;
    const float x = t < n_experts ? logits[(int64_t) b * n_experts + t] : -1e30f;

    __shared__ float sh_v[16], w_sel[16];
    __shared__ int sh_i[16], i_sel[16];
    float mx = fmax_wave(x);
    if (lane == 0) sh_v[wid] = mx;
    __syncthreads();
    if (t == 0) {
        float m = sh_v[0];
        for (int i = 1; i < nwaves; i++) m = fmaxf(m, sh_v[i]);
        sh_v[0] = m;
    }
    __syncthreads();
    const float ex = t < n_experts ? expf(x - sh_v[0]) : 0.0f;
    float sm = fsum_wave(ex);
    if (lane == 0) sh_v[wid] = sm;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwaves; i++) tot += sh_v[i];
        sh_v[0] = 1.0f / tot;
    }
    __syncthreads();
    float pval = t < n_experts ? (ex * sh_v[0]) : -1.0f;

    for (int k = 0; k < top_k; k++) {
        float v = pval;
        int idx = t;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float pv = __shfl_xor(v, off, 32);
            const int pi = __shfl_xor(idx, off, 32);
            if (pv > v || (pv == v && pi < idx)) { v = pv; idx = pi; }
        }
        if (lane == 0) { sh_v[wid] = v; sh_i[wid] = idx; }
        __syncthreads();
        if (t == 0) {
            float bv = sh_v[0];
            int bi = sh_i[0];
            for (int w = 1; w < nwaves; w++) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                    bv = sh_v[w]; bi = sh_i[w];
                }
            }
            w_sel[k] = bv;
            i_sel[k] = bi;
        }
        __syncthreads();
        if (t == i_sel[k]) pval = -1.0f;
    }

    if (t < top_k) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; k++) wsum += w_sel[k];
        const int p = b * top_k + t;
        const int gid = i_sel[t];
        const bool owned = (gid >= expert_start && gid < expert_end);
        tok_idx[p] = b;
        exp_ids[p] = owned ? (gid - expert_start) : -1;
        exp_weights[p] = owned ? (w_sel[t] / wsum) : 0.0f;
    }
}

static __device__ __forceinline__ void moe_swiglu_had_quant_body(
    const float * __restrict__ gu_y, const uint32_t * __restrict__ gu_out_signs,
    const uint32_t * __restrict__ down_in_signs, int e, int p, int8_t * __restrict__ xq,
    float * __restrict__ xd, float * __restrict__ xtot, int xs, int inter_local, int down_rot_in,
    float * __restrict__ sh, float * __restrict__ wsum, int gu_rot_out) {
    const int t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int gu_rows = 2 * inter_local;
    const uint32_t * gsigns = gu_out_signs + (int64_t) e * (gu_rows >> 5);

    const int n_groups = gu_rows >> 7;
    for (int g = wid; g < n_groups; g += 4) {
        const float * yrow = gu_y + (int64_t) p * gu_rows + g * 128;
        float v0 = yrow[4 * lane + 0], v1 = yrow[4 * lane + 1], v2 = yrow[4 * lane + 2], v3 = yrow[4 * lane + 3];
        if (gu_rot_out == 128) wave_had128_signs(v0, v1, v2, v3, gsigns, g * 128, lane);
        sh[g * 128 + 4 * lane + 0] = v0;
        sh[g * 128 + 4 * lane + 1] = v1;
        sh[g * 128 + 4 * lane + 2] = v2;
        sh[g * 128 + 4 * lane + 3] = v3;
    }
    __syncthreads();

    const uint32_t * dsigns = down_in_signs + (int64_t) e * (inter_local >> 5);
    const int bsize = down_rot_in > 1 ? down_rot_in : inter_local;
    const float inv_s = down_rot_in > 1 ? rsqrtf((float) down_rot_in) : 1.0f;
    for (int i = t; i < inter_local; i += 128) {
        float act = silu_f(sh[i]) * sh[inter_local + i] * inv_s;
        if (down_rot_in > 1 && ((dsigns[i >> 5] >> (i & 31)) & 1u)) act = -act;
        sh[i] = act;
    }
    __syncthreads();

    if (down_rot_in > 1) {
        const int n_seg = inter_local / bsize;
        const int half_b = bsize >> 1;
        for (int seg = 0; seg < n_seg; seg++) {
            float * base = sh + seg * bsize;
            for (int h = 1; h < bsize; h <<= 1) {
                for (int idx = t; idx < half_b; idx += 128) {
                    const int j = ((idx / h) * (2 * h)) + (idx % h);
                    const float a = base[j], c = base[j + h];
                    base[j]     = a + c;
                    base[j + h] = a - c;
                }
                __syncthreads();
            }
        }
    }

    float local_sum = 0.0f;
    for (int i = t; i < inter_local; i += 128) {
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
    if (lane == 0) wsum[wid] = local_sum;
    __syncthreads();
    if (t == 0) xtot[p] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    __syncthreads();
}

__global__ void k_fitq_moe_swiglu_had_quant(const float * __restrict__ gu_y,
                                            const uint32_t * __restrict__ gu_out_signs,
                                            const uint32_t * __restrict__ down_in_signs,
                                            const int32_t * __restrict__ exp_ids,
                                            int8_t * __restrict__ xq, float * __restrict__ xd,
                                            float * __restrict__ xtot, int xs,
                                            int inter_local, int down_rot_in, int gu_rot_out) {
    const int p = blockIdx.x;
    const int e = exp_ids[p];
    if (e < 0) return;
    __shared__ float sh[2048];
    __shared__ float wsum[4];
    moe_swiglu_had_quant_body(gu_y, gu_out_signs, down_in_signs, e, p, xq, xd, xtot, xs,
                              inter_local, down_rot_in, sh, wsum, gu_rot_out);
}

// One (token, 128-row block) of the top-8 unrotate, weight and sum. Four warps take two pairs
// each with the 8-warp kernel's per-pair lane mapping, and warp 0 sums the eight pair rows in pair
// order, so the result is bit-identical to the 8-warp form.
static __device__ __forceinline__ void moe_down_unrot_reduce_k8_body(
    const float * __restrict__ down_y, const uint32_t * __restrict__ down_out_signs,
    const int32_t * __restrict__ exp_ids, const float * __restrict__ exp_weights,
    float * __restrict__ mlp_out, int hidden, int b, int hb, float (* __restrict__ sh)[128],
    int down_rot_out) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = hb * 128;
    const int sign_words = hidden >> 5;
    for (int j = 0; j < 2; j++) {
        const int row = 2 * wid + j;
        const int p = b * 8 + row;
        const int e = exp_ids[p];
        if (e >= 0) {
            const float w = exp_weights[p];
            const float4 yv = *(const float4 *) (down_y + (int64_t) p * hidden + r0 + 4 * lane);
            float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
            if (down_rot_out == 128)
                wave_had128_signs(v0, v1, v2, v3, down_out_signs + (int64_t) e * sign_words, r0, lane);
            sh[row][4 * lane + 0] = w * v0;
            sh[row][4 * lane + 1] = w * v1;
            sh[row][4 * lane + 2] = w * v2;
            sh[row][4 * lane + 3] = w * v3;
        } else {
            sh[row][4 * lane + 0] = 0.0f;
            sh[row][4 * lane + 1] = 0.0f;
            sh[row][4 * lane + 2] = 0.0f;
            sh[row][4 * lane + 3] = 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            s0 += sh[k][4 * lane + 0];
            s1 += sh[k][4 * lane + 1];
            s2 += sh[k][4 * lane + 2];
            s3 += sh[k][4 * lane + 3];
        }
        *(float4 *) (mlp_out + (int64_t) b * hidden + r0 + 4 * lane) = make_float4(s0, s1, s2, s3);
    }
    __syncthreads();
}

__global__ void k_fitq_moe_down_unrot_reduce_k8(const float * __restrict__ down_y,
                                                const uint32_t * __restrict__ down_out_signs,
                                                const int32_t * __restrict__ exp_ids,
                                                const float * __restrict__ exp_weights,
                                                float * __restrict__ mlp_out,
                                                int hidden, int down_rot_out) {
    __shared__ float sh[8][128];
    moe_down_unrot_reduce_k8_body(down_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden,
                                  blockIdx.y, blockIdx.x, sh, down_rot_out);
}

__global__ void k_fitq_moe_down_unrot_reduce(const float * __restrict__ down_y,
                                             const uint32_t * __restrict__ down_out_signs,
                                             const int32_t * __restrict__ exp_ids,
                                             const float * __restrict__ exp_weights,
                                             float * __restrict__ mlp_out,
                                             int hidden, int top_k, int down_rot_out) {
    const int g = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int r0 = g * 128;
    const int sign_words = hidden >> 5;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; k++) {
        const int p = b * top_k + k;
        const int e = exp_ids[p];
        if (e < 0) continue;
        const float w = exp_weights[p];
        const float * yrow = down_y + (int64_t) p * hidden + r0;
        float v0 = yrow[4 * lane + 0], v1 = yrow[4 * lane + 1], v2 = yrow[4 * lane + 2], v3 = yrow[4 * lane + 3];
        if (down_rot_out == 128)
            wave_had128_signs(v0, v1, v2, v3, down_out_signs + (int64_t) e * sign_words, r0, lane);
        s0 += w * v0; s1 += w * v1; s2 += w * v2; s3 += w * v3;
    }
    float * dst = mlp_out + (int64_t) b * hidden + r0 + 4 * lane;
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
}

__global__ void k_fitq_shared_swiglu(const float * __restrict__ gate, const float * __restrict__ up,
                                     float * __restrict__ act, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) act[i] = silu_f(gate[i]) * up[i];
}

template <bool GATED>
__global__ void k_fitq_shared_gate_add(float * __restrict__ mlp_out, const float * __restrict__ shared_out,
                                       const float * __restrict__ gate_scalar, int D) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const int b = blockIdx.y;
    const float g = GATED ? gate_scalar[b] : sigmoid_f(gate_scalar[b]);
    mlp_out[(int64_t) b * D + d] += g * shared_out[(int64_t) b * D + d];
}

static __device__ __forceinline__ int sdot4_i8(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

// The HC residual RMS norm, the injection dot, the 8192-point Hadamard and the plain8
// quantization of one token. Shared by k_fitq_hc_norm_quant_inject_impl and the fused
// norm+quant+w_down kernel so both run bit-identical code. Must stay __forceinline__: as an
// out-of-line call `b` arrives in a VGPR instead of blockIdx's uniform register, every
// `b * 8192` address fold stops being scalar, and the body goes 72 -> 133 VGPR + a scratch
// spill, which also halves the fused kernel's blocks-per-CU and starves its spin gate.
template <int TP>
static __device__ __forceinline__ void hc_norm_quant_inject_body(float * __restrict__ x,
                                                 const uint16_t * __restrict__ hc_norm_w,
                                                 const uint16_t * __restrict__ w_inject,
                                                 const uint32_t * __restrict__ sign_in,
                                                 float * __restrict__ normed,
                                                 float * __restrict__ inj_out,
                                                 int8_t * __restrict__ xq, float * __restrict__ xd,
                                                 float * __restrict__ xtot, int xs,
                                                 const float * __restrict__ own_out,
                                                 const uint64_t * __restrict__ my_scratch,
                                                 const uint64_t * __restrict__ my_flags,
                                                 uint32_t * __restrict__ recv_seq,
                                                 int my_rank, int spin_limit, int * err, int b) {
    extern __shared__ float sh[];
    const int t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int s = wid >> 3;
    const int st = t & 255;
    const int off = s * 2048;

    __shared__ float sh_red[32];

    if constexpr (TP > 1) {
        constexpr int HVEC = 512;
        const int peer_r0 = (TP == 2) ? (1 - my_rank) : (my_rank == 0 ? 1 : 0);
        const int peer_r1 = (TP == 3) ? (my_rank == 2 ? 1 : 2) : -1;
        __shared__ uint32_t seq_sh, exp0_sh, exp1_sh, wh_sh[16];
        __shared__ int to_sh;

        if (t == 0) {
            const uint32_t seq = atomicAdd(&recv_seq[b], 1u) + 1u;
            seq_sh = seq;
            const int slot = (int) (seq & 1u);
            to_sh = 0;
            int spins = 0;
            uint64_t got0 = 0;
            const int f0 = (slot * TP + peer_r0) * P2P_BF16_MAX_B + b;
            for (;;) {
                got0 = __hip_atomic_load(&my_flags[f0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if ((uint32_t) got0 == seq) break;
                if (++spins >= spin_limit) { to_sh = 1; atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
            exp0_sh = (uint32_t) (got0 >> 32);
            if constexpr (TP == 3) {
                if (!to_sh) {
                    spins = 0;
                    uint64_t got1 = 0;
                    const int f1 = (slot * TP + peer_r1) * P2P_BF16_MAX_B + b;
                    for (;;) {
                        got1 = __hip_atomic_load(&my_flags[f1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        if ((uint32_t) got1 == seq) break;
                        if (++spins >= spin_limit) { to_sh = 1; atomicExch(err, 1); break; }
                        __builtin_amdgcn_s_sleep(1);
                    }
                    exp1_sh = (uint32_t) (got1 >> 32);
                }
            }
        }
        __syncthreads();
        if (to_sh) return;

        const int slot = (int) (seq_sh & 1u);
        const uint64_t * src0 = my_scratch + ((int64_t) (slot * TP + peer_r0) * P2P_BF16_MAX_B + b) * HVEC;
        uint64_t r0_pk = 0;
        for (int tries = 0;; ++tries) {
            uint32_t rh = 0u;
            if (t < HVEC) {
                r0_pk = __hip_atomic_load(&src0[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                rh = p2p_mix_u64(r0_pk, (uint32_t) t);
            }
            rh = p2p_wave_sum(rh);
            if (t < HVEC && lane == 0) wh_sh[wid] = rh;
            __syncthreads();
            uint32_t tot = 0u;
            #pragma unroll
            for (int w = 0; w < 16; w++) tot += wh_sh[w];
            if (tot == exp0_sh) break;
            if (tries >= spin_limit) {
                if (t == 0) atomicExch(err, 1);
                return;
            }
            __builtin_amdgcn_s_sleep(1);
        }

        uint64_t r1_pk = 0;
        if constexpr (TP == 3) {
            const uint64_t * src1 = my_scratch + ((int64_t) (slot * TP + peer_r1) * P2P_BF16_MAX_B + b) * HVEC;
            for (int tries = 0;; ++tries) {
                uint32_t rh = 0u;
                if (t < HVEC) {
                    r1_pk = __hip_atomic_load(&src1[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    rh = p2p_mix_u64(r1_pk, (uint32_t) t);
                }
                rh = p2p_wave_sum(rh);
                if (t < HVEC && lane == 0) wh_sh[wid] = rh;
                __syncthreads();
                uint32_t tot = 0u;
                #pragma unroll
                for (int w = 0; w < 16; w++) tot += wh_sh[w];
                if (tot == exp1_sh) break;
                if (tries >= spin_limit) {
                    if (t == 0) atomicExch(err, 1);
                    return;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }

        if (t < HVEC) {
            const float4 own = ((const float4 *) (own_out + (int64_t) b * 2048))[t];
            const float4 p0 = bf16_u64_to_f4(r0_pk);
            const float4 p1 = bf16_u64_to_f4(r1_pk);
            const float4 sum = p2p_rank_ordered_sum<TP>(my_rank, own, p0, p1);
            ((float4 *) sh)[t] = sum;
        }
        __syncthreads();
    }

    float4 * x4 = (float4 *) (x + (int64_t) b * 8192 + off);

    float ss = 0.0f;
    if constexpr (TP > 1) {
        const float w_inj = 2.0f * sigmoid_f(inj_out[(int64_t) b * 4 + s]);
        const float4 * sum4 = (const float4 *) sh;
        #pragma unroll
        for (int iv = st; iv < 512; iv += 256) {
            float4 v = x4[iv];
            const float4 sv = sum4[iv];
            v.x += sv.x * w_inj;
            v.y += sv.y * w_inj;
            v.z += sv.z * w_inj;
            v.w += sv.w * w_inj;
            x4[iv] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        #pragma unroll
        for (int iv = st; iv < 512; iv += 256) {
            const float4 v = x4[iv];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = fsum_wave(ss);
    if (lane == 0) sh_red[wid] = ss;
    __syncthreads();
    const float rs = rsqrtf((sh_red[s * 8] + sh_red[s * 8 + 1] + sh_red[s * 8 + 2] + sh_red[s * 8 + 3]
                             + sh_red[s * 8 + 4] + sh_red[s * 8 + 5] + sh_red[s * 8 + 6] + sh_red[s * 8 + 7])
                            * (1.0f / 2048.0f) + 1e-6f);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    const float sc_had = 0.011048543456039806f;
    float * ndst = normed + (int64_t) b * 8192 + off;

    const int blk_base = wid * 8;
    #pragma unroll 4
    for (int bi = 0; bi < 8; bi++) {
        const int blk = blk_base + bi;
        const int a_i = blk >> 5;
        const int b_i = blk & 31;
        const int gidx = blk * 32 + lane;
        const int lidx = gidx - off;
        const float nv = x[(int64_t) b * 8192 + gidx] * rs * (1.0f + bf16_to_f32(hc_norm_w[gidx]));
        ndst[lidx] = nv;
        const float sv = nv * 0.25f;
        inj0 += sv * bf16_to_f32(w_inject[0 * 8192 + gidx]);
        inj1 += sv * bf16_to_f32(w_inject[1 * 8192 + gidx]);
        inj2 += sv * bf16_to_f32(w_inject[2 * 8192 + gidx]);
        inj3 += sv * bf16_to_f32(w_inject[3 * 8192 + gidx]);
        float v = sv * sc_had;
        if (sign_in && ((sign_in[blk] >> lane) & 1u)) v = -v;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float p = __shfl_xor(v, m, 32);
            v = (lane & m) ? (p - v) : (v + p);
        }
        sh[a_i * 1024 + b_i * 32 + (lane ^ b_i)] = v;
    }
    inj0 = fsum_wave(inj0); inj1 = fsum_wave(inj1);
    inj2 = fsum_wave(inj2); inj3 = fsum_wave(inj3);
    __shared__ float inj_sh[4][32];
    if (lane == 0) {
        inj_sh[0][wid] = inj0; inj_sh[1][wid] = inj1;
        inj_sh[2][wid] = inj2; inj_sh[3][wid] = inj3;
    }
    __syncthreads();
    if (t < 4) {
        float tot = 0.0f;
        for (int w = 0; w < 32; w++) tot += inj_sh[t][w];
        inj_out[(int64_t) b * 4 + t] = tot;
    }

    {
        const int abase = (wid >> 2) * 1024;
        const int c0 = (wid & 3) * 8;
        for (int c = c0; c < c0 + 8; c++) {
            const int idx = abase + lane * 32 + (c ^ lane);
            float v = sh[idx];
            #pragma unroll
            for (int m = 1; m <= 16; m <<= 1) {
                const float p = __shfl_xor(v, m, 32);
                v = (lane & m) ? (p - v) : (v + p);
            }
            sh[idx] = v;
        }
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int bi = wid; bi < 32; bi += 32) {
        const int col = lane ^ bi;
        float v[8];
        #pragma unroll
        for (int a = 0; a < 8; a++) v[a] = sh[a * 1024 + bi * 32 + col];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float x0 = v[i], x1 = v[i+1]; v[i] = x0 + x1; v[i+1] = x0 - x1; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float x0 = v[i], x2 = v[i+2]; v[i] = x0 + x2; v[i+2] = x0 - x2;
            float x1 = v[i+1], x3 = v[i+3]; v[i+1] = x1 + x3; v[i+3] = x1 - x3;
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) { float x0 = v[i], x4 = v[i+4]; v[i] = x0 + x4; v[i+4] = x0 - x4; }

        #pragma unroll
        for (int a = 0; a < 8; a++) {
            const float val = v[a];
            const float amax = fmax_wave(fabsf(val));
            const float d = amax * (1.0f / 127.0f);
            const int qi = __float2int_rn(d > 0.0f ? val / d : 0.0f);
            const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            const int blk = a * 32 + bi;
            const int64_t cell = (int64_t) blk * xs + b;
            xq[cell * 32 + lane] = qs;
            if (xtot) {
                const float qsum = fsum_wave((float) qs);
                if (lane == 0) {
                    xd[cell] = d;
                    local_sum += d * qsum;
                }
            } else if (lane == 0) {
                xd[cell] = d;
            }
        }
    }
    if (xtot) {
        local_sum = fsum_wave(local_sum);
        if (lane == 0) sh_red[wid] = local_sum;
        __syncthreads();
        if (t == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 32; w++) tot += sh_red[w];
            xtot[b] = tot;
        }
    }
}
template <int TP>
__global__ void k_fitq_hc_norm_quant_inject_impl(float * __restrict__ x,
                                                 const uint16_t * __restrict__ hc_norm_w,
                                                 const uint16_t * __restrict__ w_inject,
                                                 const uint32_t * __restrict__ sign_in,
                                                 float * __restrict__ normed,
                                                 float * __restrict__ inj_out,
                                                 int8_t * __restrict__ xq, float * __restrict__ xd,
                                                 float * __restrict__ xtot, int xs,
                                                 const float * __restrict__ own_out,
                                                 const uint64_t * __restrict__ my_scratch,
                                                 const uint64_t * __restrict__ my_flags,
                                                 uint32_t * __restrict__ recv_seq,
                                                 int my_rank, int spin_limit, int * err) {
    hc_norm_quant_inject_body<TP>(x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xtot, xs,
                                  own_out, my_scratch, my_flags, recv_seq, my_rank, spin_limit, err,
                                  blockIdx.y);
}



template <bool F32_SROW>
static __device__ __forceinline__ void load_sr8(const void * s_row, int64_t idx, float * out) {
    if constexpr (F32_SROW) {
        memcpy(out, (const float *) s_row + idx, 32);
    } else {
        _Float16 h[8];
        memcpy(h, (const _Float16 *) s_row + idx, 16);
        #pragma unroll
        for (int e = 0; e < 8; e++) out[e] = (float) h[e];
    }
}

template <bool F32_SROW>
static __device__ __forceinline__ float sr_at(const void * s_row, int64_t idx) {
    if constexpr (F32_SROW) {
        return ((const float *) s_row)[idx];
    } else {
        return (float) ((const _Float16 *) s_row)[idx];
    }
}

template <bool F32_SROW, int BT, int KS>
__global__ void k_fitq_plain8_sdot4(const uint8_t * __restrict__ u8_w, const void * __restrict__ s_row,
                                    const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                    int xs, float * __restrict__ y, int M, int K, int B, int y_stride) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = (KS == 1) ? (blockIdx.x * 4 + wid) : (int) blockIdx.x;
    if (m >= M) return;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;

    const uint4 * wv = (const uint4 *) (u8_w + (int64_t) m * K);
    const int nvec = K >> 4;

    if (KS == 4 && BT == 1 && nvec == 512) {
        __shared__ float sh[16][32];
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const int iter = wid * 4 + p;
            const int iv = iter * 32 + lane;
            const uint4 wq = wv[iv];
            const int w0 = (int) (wq.x ^ 0x80808080u);
            const int w1 = (int) (wq.y ^ 0x80808080u);
            const int w2 = (int) (wq.z ^ 0x80808080u);
            const int w3 = (int) (wq.w ^ 0x80808080u);
            const int blk = iv >> 1;
            const int hoff = (iv & 1) << 4;
            const int64_t cell = (int64_t) blk * xs + b0;
            const uint4 x4 = *(const uint4 *) (xq + cell * 32 + hoff);
            int s = 0;
            s = sdot4_i8(w0, (int) x4.x, s);
            s = sdot4_i8(w1, (int) x4.y, s);
            s = sdot4_i8(w2, (int) x4.z, s);
            s = sdot4_i8(w3, (int) x4.w, s);
            {
                #pragma clang fp contract(off)
                sh[iter][lane] = (float) s * xd[cell];
            }
        }
        __syncthreads();
        if (wid == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 16; iter++) {
                #pragma clang fp contract(off)
                acc = acc + sh[iter][lane];
            }
            const float sum = fsum_wave(acc);
            if (lane == 0) y[(int64_t) b0 * y_stride + m] = sum * sr_at<F32_SROW>(s_row, m);
        }
        return;
    }

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; t++) acc[t] = 0.0f;

    const int iv0 = (KS == 1) ? lane : (wid * 32 + lane);
    for (int iv = iv0; iv < nvec; iv += 32 * KS) {
        const uint4 wq = wv[iv];
        const int w0 = (int) (wq.x ^ 0x80808080u);
        const int w1 = (int) (wq.y ^ 0x80808080u);
        const int w2 = (int) (wq.z ^ 0x80808080u);
        const int w3 = (int) (wq.w ^ 0x80808080u);
        const int blk = iv >> 1;
        const int hoff = (iv & 1) << 4;
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const int64_t cell = (int64_t) blk * xs + (b0 + t);
                const uint4 x4 = *(const uint4 *) (xq + cell * 32 + hoff);
                int s = 0;
                s = sdot4_i8(w0, (int) x4.x, s);
                s = sdot4_i8(w1, (int) x4.y, s);
                s = sdot4_i8(w2, (int) x4.z, s);
                s = sdot4_i8(w3, (int) x4.w, s);
                {
                    #pragma clang fp contract(off)
                    const float prod = (float) s * xd[cell];
                    acc[t] = acc[t] + prod;
                }
            }
        }
    }
    const float sr = sr_at<F32_SROW>(s_row, m);
    if (KS == 1) {
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float sum = fsum_wave(acc[t]);
                if (lane == 0) y[(int64_t) (b0 + t) * y_stride + m] = sum * sr;
            }
        }
    } else {
        __shared__ float red[KS][BT];
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float sum = fsum_wave(acc[t]);
                if (lane == 0) red[wid][t] = sum;
            }
        }
        __syncthreads();
        if (wid == 0 && lane < nb) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < KS; w++) tot += red[w][lane];
            y[(int64_t) (b0 + lane) * y_stride + m] = tot * sr;
        }
    }
}


// The w_down dot product for one (ROWS output rows, one token) warp: the same `iv` order and
// `fsum_wave` tail, callable with any (m0, b) mapping.
template <bool F32_SROW, int ROWS, int PREFETCH>
static __device__ void plain8_sdot4_rowtile_warp(const uint8_t * __restrict__ u8_w,
                                                 const void * __restrict__ s_row,
                                                 const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                 int xs, float * __restrict__ y, int K, int b, int m0,
                                                 int y_stride) {
    const int lane = threadIdx.x & 31;
    const uint4 * wv = (const uint4 *) (u8_w + (int64_t) m0 * K);
    const int nvec = K >> 4;
    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;

    for (int iv = lane; iv < nvec; iv += 32 * PREFETCH) {
        int jv[PREFETCH];
        uint4 xv[PREFETCH];
        float d[PREFETCH];
        #pragma unroll
        for (int u = 0; u < PREFETCH; u++) {
            jv[u] = iv + 32 * u;
            const int64_t cell = (int64_t) (jv[u] >> 1) * xs + b;
            xv[u] = *(const uint4 *) (xq + cell * 32 + ((jv[u] & 1) << 4));
            d[u] = xd[cell];
        }
        uint4 wq[ROWS][PREFETCH];
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            #pragma unroll
            for (int u = 0; u < PREFETCH; u++) wq[r][u] = wv[(int64_t) r * nvec + jv[u]];
        }
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            #pragma unroll
            for (int u = 0; u < PREFETCH; u++) {
                const int x0 = (int) xv[u].x, x1 = (int) xv[u].y, x2 = (int) xv[u].z, x3 = (int) xv[u].w;
                int s = 0;
                s = sdot4_i8((int) (wq[r][u].x ^ 0x80808080u), x0, s);
                s = sdot4_i8((int) (wq[r][u].y ^ 0x80808080u), x1, s);
                s = sdot4_i8((int) (wq[r][u].z ^ 0x80808080u), x2, s);
                s = sdot4_i8((int) (wq[r][u].w ^ 0x80808080u), x3, s);
                {
                    #pragma clang fp contract(off)
                    acc[r] = acc[r] + (float) s * d[u];
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float sum = fsum_wave(acc[r]);
        if (lane == 0) y[(int64_t) b * y_stride + m0 + r] = sum * sr_at<F32_SROW>(s_row, m0 + r);
    }
}
template <bool F32_SROW, int ROWS, int TOKENS, int PREFETCH>
__global__ void k_fitq_plain8_sdot4_rowtile(const uint8_t * __restrict__ u8_w,
                                            const void * __restrict__ s_row,
                                            const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                            int xs, float * __restrict__ y, int M, int K, int B, int y_stride) {
    const int b = blockIdx.y * TOKENS + (threadIdx.x >> 5);
    if (b >= B) return;
    plain8_sdot4_rowtile_warp<F32_SROW, ROWS, PREFETCH>(u8_w, s_row, xq, xd, xs, y, K, b, blockIdx.x * ROWS, y_stride);
}

// The HC up half: the lora act+quant (FUSED_LORA), the w_up GEMV over the 4 streams, the
// had128 + sigmoid * normed epilogue and the 4-stream combine into `mixed`. Shared by the
// two-launch path and the fused down+up launch, which runs GROUPS of these inside one
// 1024-thread block; `wid` and `tid_local` are the warp's and thread's index within their group,
// and the shared buffers hold `BT` token slots each.
template <bool F32_SROW, int BT, int WPS, bool FUSED_LORA>
static __device__ __forceinline__ void hc_up_combine_body(
    const uint8_t * __restrict__ u8_w, const void * __restrict__ s_row,
    const uint32_t * __restrict__ out_signs,
    const int8_t * __restrict__ xq, const float * __restrict__ xd, int xs,
    const float * __restrict__ lora_in,
    const uint32_t * __restrict__ down_out_signs,
    const uint32_t * __restrict__ up_in_signs,
    const float * __restrict__ normed, float * __restrict__ mixed,
    int H, int hc_rank, int g, int b0, int nb, int wid, int tid_local,
    int (* __restrict__ xq_sh)[128], float (* __restrict__ xd_sh)[16],
    float (* __restrict__ y_sh)[4][128]) {
    const int lane = tid_local & 31;
    const int s = wid / WPS;
    const int w_in_s = wid % WPS;
    const int d0 = g * 128;
    const int r0 = s * H + d0;
    const int hc_dim = 4 * H;
    const int n_words = hc_rank >> 2;
    const int n_blks = hc_rank >> 5;

    if constexpr (FUSED_LORA) {

        if (wid < 2 * nb) {
            const int t = wid >> 1;
            const int half = wid & 1;
            const int off = half * 128;
            const float4 lv = *(const float4 *) (lora_in + (int64_t) (b0 + t) * 256 + off + 4 * lane);
            float v0 = lv.x, v1 = lv.y, v2 = lv.z, v3 = lv.w;
            wave_had128_signs(v0, v1, v2, v3, down_out_signs, off, lane);
            constexpr float INV_256 = 0.0625f;
            v0 = silu_f(v0) * INV_256;
            v1 = silu_f(v1) * INV_256;
            v2 = silu_f(v2) * INV_256;
            v3 = silu_f(v3) * INV_256;
            if (up_in_signs) {
                const int word = (off >> 5) + (lane >> 3);
                const int bit = (lane & 7) << 2;
                const uint32_t sw = up_in_signs[word] >> bit;
                if (sw & 1u) v0 = -v0;
                if (sw & 2u) v1 = -v1;
                if (sw & 4u) v2 = -v2;
                if (sw & 8u) v3 = -v3;
            }

            { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
              v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
                const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
                const bool hi = (lane & mask) != 0;
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
                v2 = hi ? (p2 - v2) : (v2 + p2);
                v3 = hi ? (p3 - v3) : (v3 + p3);
            }
            *(float4 *) (&y_sh[t][half][4 * lane]) = make_float4(v0, v1, v2, v3);
        }
        __syncthreads();
        if (wid < 2 * nb) {
            const int t = wid >> 1;
            const int half = wid & 1;
            const float4 a = *(const float4 *) (&y_sh[t][0][4 * lane]);
            const float4 c = *(const float4 *) (&y_sh[t][1][4 * lane]);
            const float v0 = half ? (a.x - c.x) : (a.x + c.x);
            const float v1 = half ? (a.y - c.y) : (a.y + c.y);
            const float v2 = half ? (a.z - c.z) : (a.z + c.z);
            const float v3 = half ? (a.w - c.w) : (a.w + c.w);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            const float d = amax * (1.0f / 127.0f);
            auto qclamp = [&](float v) -> int8_t {
                const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
                return (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            };
            const uint32_t packed = (uint32_t) (uint8_t) qclamp(v0)
                                  | ((uint32_t) (uint8_t) qclamp(v1) << 8)
                                  | ((uint32_t) (uint8_t) qclamp(v2) << 16)
                                  | ((uint32_t) (uint8_t) qclamp(v3) << 24);
            const int blk = half * 4 + (lane >> 3);
            xq_sh[t][blk * 8 + (lane & 7)] = (int) packed;
            if ((lane & 7) == 0) xd_sh[t][blk] = d;
        }
        __syncthreads();
    } else {
        for (int t = 0; t < nb; t++) {
            if (tid_local < n_words) {
                const int blk = tid_local >> 3;
                const int word = tid_local & 7;
                const int64_t cell = (int64_t) blk * xs + (b0 + t);
                xq_sh[t][tid_local] = *(const int *) (xq + cell * 32 + word * 4);
            }
            if (tid_local < n_blks) {
                xd_sh[t][tid_local] = xd[(int64_t) tid_local * xs + (b0 + t)];
            }
        }
        __syncthreads();
    }

    const uint8_t * w_row_base = u8_w + (int64_t) r0 * hc_rank;
    const int rb = w_in_s * (128 / WPS);
    if (hc_rank == 256 && BT >= 4) {

        constexpr int TILES = (128 / WPS) / 16;
        const int lo = lane & 15, hi = lane >> 4;
        v8f acc[TILES] = {};
        for (int blk = 0; blk < 8; blk++) {
            const float dxv = (lo < nb) ? xd_sh[lo][blk] : 0.0f;
            #pragma unroll
            for (int tl = 0; tl < TILES; tl++) {
                v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    const int k = blk * 2 + kk;
                    const uint2 u = *(const uint2 *) (w_row_base + (int64_t) (rb + tl * 16 + lo) * 256 + k * 16 + hi * 8);
                    const v2i a = { (int) (u.x ^ 0x80808080u), (int) (u.y ^ 0x80808080u) };
                    const v2i b = { xq_sh[lo][k * 4 + hi * 2], xq_sh[lo][k * 4 + hi * 2 + 1] };
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
                }
                #pragma unroll
                for (int e = 0; e < 8; e++) acc[tl][e] = __builtin_fmaf((float) c[e], dxv, acc[tl][e]);
            }
        }
        if (lo < nb) {
            #pragma unroll
            for (int tl = 0; tl < TILES; tl++) {
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    const int r = rb + tl * 16 + hi * 8 + e;
                    y_sh[lo][s][r] = acc[tl][e] * sr_at<F32_SROW>(s_row, r0 + r);
                }
            }
        }
    } else if (hc_rank == 256) {
        int x0[BT], x1[BT];
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                x0[t] = xq_sh[t][2 * lane + 0];
                x1[t] = xq_sh[t][2 * lane + 1];
            }
        }
        const uint2 * wbase = (const uint2 *) w_row_base;
        #pragma unroll 4
        for (int ri = 0; ri < 128 / WPS; ri += 4) {
            const int r = rb + ri;
            const uint2 a0 = wbase[(int64_t) (r + 0) * 32 + lane];
            const uint2 a1 = wbase[(int64_t) (r + 1) * 32 + lane];
            const uint2 a2 = wbase[(int64_t) (r + 2) * 32 + lane];
            const uint2 a3 = wbase[(int64_t) (r + 3) * 32 + lane];
            const int w00 = (int) (a0.x ^ 0x80808080u), w01 = (int) (a0.y ^ 0x80808080u);
            const int w10 = (int) (a1.x ^ 0x80808080u), w11 = (int) (a1.y ^ 0x80808080u);
            const int w20 = (int) (a2.x ^ 0x80808080u), w21 = (int) (a2.y ^ 0x80808080u);
            const int w30 = (int) (a3.x ^ 0x80808080u), w31 = (int) (a3.y ^ 0x80808080u);
            const float sr_lane = (lane < 4) ? sr_at<F32_SROW>(s_row, r0 + r + lane) : 0.0f;
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    int i0 = sdot4_i8(w01, x1[t], sdot4_i8(w00, x0[t], 0));
                    int i1 = sdot4_i8(w11, x1[t], sdot4_i8(w10, x0[t], 0));
                    int i2 = sdot4_i8(w21, x1[t], sdot4_i8(w20, x0[t], 0));
                    int i3 = sdot4_i8(w31, x1[t], sdot4_i8(w30, x0[t], 0));
                    #pragma unroll
                    for (int m = 1; m <= 2; m <<= 1) {
                        i0 += __shfl_xor(i0, m, 32);
                        i1 += __shfl_xor(i1, m, 32);
                        i2 += __shfl_xor(i2, m, 32);
                        i3 += __shfl_xor(i3, m, 32);
                    }
                    const int sub = lane & 3;
                    const int c_self = (sub == 0) ? i0 : (sub == 1) ? i1 : (sub == 2) ? i2 : i3;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int blk = 0; blk < 8; blk++) {
                        const int c_blk = __shfl(c_self, blk * 4 + sub, 32);
                        acc = __builtin_fmaf((float) c_blk, xd_sh[t][blk], acc);
                    }
                    if (lane < 4) {
                        y_sh[t][s][r + lane] = acc * sr_lane;
                    }
                }
            }
        }
    } else {
        for (int ri = 0; ri < 128 / WPS; ri++) {
            const int r = rb + ri;
            const uint8_t * wr = w_row_base + (int64_t) r * hc_rank;
            const float sr = sr_at<F32_SROW>(s_row, r0 + r);
            float acc[BT] = {};
            for (int blk0 = 0; blk0 < n_blks; blk0 += 8) {
                const int blk = blk0 + (lane >> 2);
                if (blk < n_blks) {
                    const uint2 a = *(const uint2 *) (wr + (blk0 << 5) + (lane << 3));
                    const int w0 = (int) (a.x ^ 0x80808080u), w1 = (int) (a.y ^ 0x80808080u);
                    const int xi0 = (blk0 << 3) + 2 * lane;
                    #pragma unroll
                    for (int t = 0; t < BT; t++) {
                        if (t < nb) {
                            acc[t] += (float) sdot4_i8(w1, xq_sh[t][xi0 + 1],
                                                       sdot4_i8(w0, xq_sh[t][xi0], 0)) * xd_sh[t][blk];
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    const float sv = fsum_wave(acc[t]);
                    if (lane == 0) y_sh[t][s][r] = sv * sr;
                }
            }
        }
    }
    __syncthreads();

    for (int t = w_in_s; t < nb; t += WPS) {
        float v0 = y_sh[t][s][4 * lane + 0];
        float v1 = y_sh[t][s][4 * lane + 1];
        float v2 = y_sh[t][s][4 * lane + 2];
        float v3 = y_sh[t][s][4 * lane + 3];
        wave_had128_signs(v0, v1, v2, v3, out_signs, r0, lane);
        const float * nrow = normed + (int64_t) (b0 + t) * hc_dim + r0 + 4 * lane;
        y_sh[t][s][4 * lane + 0] = sigmoid_f(v0) * nrow[0];
        y_sh[t][s][4 * lane + 1] = sigmoid_f(v1) * nrow[1];
        y_sh[t][s][4 * lane + 2] = sigmoid_f(v2) * nrow[2];
        y_sh[t][s][4 * lane + 3] = sigmoid_f(v3) * nrow[3];
    }
    __syncthreads();

    for (int t = 0; t < nb; t++) {
        if (tid_local < 128) {
            mixed[(int64_t) (b0 + t) * H + d0 + tid_local] =
                0.25f * (y_sh[t][0][tid_local] + y_sh[t][1][tid_local] + y_sh[t][2][tid_local] + y_sh[t][3][tid_local]);
        }
    }
}


constexpr int SDOT4_ROWS = 2;
constexpr int SDOT4_TOKENS = 4;
constexpr int SDOT4_PREFETCH = 2;

// One launch per HC side: the norm/quant/inject producer (one 1024-thread block per token, with
// the peer residual push folded in), the w_down GEMV tiles, the lora act+quant, the w_up GEMV
// tiles and the 4-stream combine, plus the next projection's rotated quant. Saber's
// `qw4_hc_du_combine` shape: every block of the grid is resident (the caller gates on it), so the
// consumer tiles spin on the producer's release counters instead of waiting on a kernel boundary.
// Roles by blockIdx.x: [0, B) producers, [B, B + 8 * ceil(B/2)) w_down row tiles (two tokens a
// block), then HC_DU_UP_TILES w_up column tiles.
constexpr int HC_DOWN_ROWS_PER_BLOCK = 32;
constexpr int HC_DOWN_MAX_TILES = 64;
constexpr int HC_DU_DOWN_TILES = 8;
constexpr int HC_DU_UP_TILES = 16;

template <bool F32_SROW, int TP, int GROUPS, int BT, int WPS, bool FUSE_Q>
__global__ void __launch_bounds__(1024) k_fitq_hc_du_combine(
    float * __restrict__ x, const uint16_t * __restrict__ hc_norm_w,
    const uint16_t * __restrict__ w_inject, const uint32_t * __restrict__ sign_in,
    float * __restrict__ normed, float * __restrict__ inj_out,
    int8_t * __restrict__ xq, float * __restrict__ xd, int xs,
    const float * __restrict__ own_out, const uint64_t * __restrict__ my_scratch,
    const uint64_t * __restrict__ my_flags, uint32_t * __restrict__ recv_seq, int my_rank,
    int spin_limit, int * __restrict__ err,
    const uint32_t * __restrict__ push_signs, int do_had_out128, float * __restrict__ push_own,
    uint32_t * __restrict__ push_seq, uint32_t * __restrict__ arrival_cnt,
    uint32_t * __restrict__ local_row_hash, uint64_t * __restrict__ peer0_scratch,
    uint64_t * __restrict__ peer0_flags, uint64_t * __restrict__ peer1_scratch,
    uint64_t * __restrict__ peer1_flags, int do_push,
    const uint8_t * __restrict__ w_dn_u8, const void * __restrict__ w_dn_srow,
    float * __restrict__ hc_lora, int hc_rank, int K,
    uint32_t * __restrict__ ready, uint32_t * __restrict__ produced,
    uint32_t * __restrict__ consumed, uint32_t * __restrict__ lora_done,
    uint32_t * __restrict__ lora_ack,
    const uint8_t * __restrict__ w_up_u8, const void * __restrict__ w_up_srow,
    const uint32_t * __restrict__ up_sout, const uint32_t * __restrict__ down_sout,
    const uint32_t * __restrict__ up_sin, float * __restrict__ mixed, int H,
    const uint32_t * __restrict__ q_sign, int8_t * __restrict__ q_xq,
    float * __restrict__ q_xd, float * __restrict__ q_xtot, int q_xs,
    uint32_t * __restrict__ q_done, int B) {
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d_end = B + ((B + 1) >> 1) * HC_DU_DOWN_TILES;

    if ((int) blockIdx.x < B) {
        const int b = (int) blockIdx.x;
        if (do_push) {
            const uint32_t seq =
                __hip_atomic_load(push_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            const int slot = (int) (seq & 1u);
            const int hidden_vec = 2048 >> 2;
            float4 * own4 = (float4 *) (push_own + (int64_t) b * 2048);
            if (tid < hidden_vec) {
                const int l = tid & 31;
                const int g = tid >> 5;
                float4 v = own4[tid];
                if (do_had_out128) wave_had128_signs(v.x, v.y, v.z, v.w, push_signs, g * 128, l);
                const uint64_t pk = f4_to_bf16_u64(v);
                own4[tid] = bf16_u64_to_f4(pk);
                const int64_t dst_off =
                    ((int64_t) (slot * TP + my_rank) * P2P_BF16_MAX_B + b) * hidden_vec + tid;
                __hip_atomic_store(&peer0_scratch[dst_off], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if constexpr (TP == 3) {
                    __hip_atomic_store(&peer1_scratch[dst_off], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                const uint32_t rh = p2p_wave_sum(p2p_mix_u64(pk, (uint32_t) tid));
                if (l == 0) {
                    __hip_atomic_fetch_add(&local_row_hash[slot * P2P_BF16_MAX_B + b], rh,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            p2p_bf16_finish_block<TP>(seq, slot, B, B, my_rank, push_seq, arrival_cnt,
                                      local_row_hash, peer0_flags, peer1_flags);
        }
        hc_norm_quant_inject_body<TP>(x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd,
                                      nullptr, xs, own_out, my_scratch, my_flags, recv_seq, my_rank,
                                      spin_limit, err, b);
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicExch(&ready[b], atomicAdd(&produced[b], 1u) + 1u);
        }
        return;
    }

    if ((int) blockIdx.x < d_end) {
        const int dd = (int) blockIdx.x - B;
        const int pair = dd / HC_DU_DOWN_TILES;
        const int slot = dd - pair * HC_DU_DOWN_TILES;
        const int tb = wid & 1;
        const int b = pair * 2 + tb;
        const int m0 = slot * HC_DOWN_ROWS_PER_BLOCK + (wid >> 1) * SDOT4_ROWS;
        // One expectation per (token, tile) per launch, taken by one thread of the token, and one
        // polling thread per token: 1024 lanes spinning on `ready` cost more L2 atomic traffic than
        // the producer's work, which made the fused launch slower than the two it replaces.
        __shared__ uint32_t want_sh[2];
        if (wid < 2 && lane == 0) {
            const int own_b = pair * 2 + wid;
            want_sh[wid] = own_b < B ? atomicAdd(&consumed[own_b * HC_DOWN_MAX_TILES + slot], 1u) + 1u : 0u;
        }
        __syncthreads();
        if (tid < 2) {
            const int own_b = pair * 2 + tid;
            if (own_b < B) {
                const uint32_t want = want_sh[tid];
                int spins = 0;
                for (;;) {
                    const uint32_t got =
                        __hip_atomic_load(&ready[own_b], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((int32_t) (got - want) >= 0) break;
                    if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        __syncthreads();
        if (b < B && m0 < hc_rank) {
            plain8_sdot4_rowtile_warp<F32_SROW, SDOT4_ROWS, SDOT4_PREFETCH>(
                w_dn_u8, w_dn_srow, xq, xd, xs, hc_lora, K, b, m0, hc_rank);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            for (int i = 0; i < 2; i++) {
                const int bb = pair * 2 + i;
                if (bb < B) atomicAdd(&lora_done[bb], 1u);
            }
        }
        return;
    }

    {
        // w_up column tiles: wait for every w_down tile of every token, then the up half. The
        // 32 KB dynamic buffer holds the per-group quantized lora rows and the combine scratch.
        extern __shared__ float sh[];
        constexpr int WPG = 4 * WPS;
        constexpr int XQ_FLOATS = GROUPS * BT * 128;
        constexpr int XD_FLOATS = GROUPS * BT * 16;
        const int g = (int) blockIdx.x - d_end;
        const int gg = wid / WPG;
        const int wid_l = wid - gg * WPG;
        const int b0 = gg * BT;
        const int nb = (B - b0) < BT ? (B - b0) : BT;
        if (tid < B) {
            int spins = 0;
            for (;;) {
                const uint32_t got =
                    __hip_atomic_load(&lora_done[tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (got >= (uint32_t) HC_DU_DOWN_TILES) break;
                if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        int (*xq_sh)[128] = (int (*)[128]) sh;
        float (*xd_sh)[16] = (float (*)[16]) (sh + XQ_FLOATS);
        float (*y_sh)[4][128] = (float (*)[4][128]) (sh + XQ_FLOATS + XD_FLOATS);
        hc_up_combine_body<F32_SROW, BT, WPS, true>(w_up_u8, w_up_srow, up_sout, nullptr, nullptr, 0, hc_lora,
                                          down_sout, up_sin, normed, mixed, H, hc_rank, g, b0, nb,
                                          wid_l, wid_l * 32 + lane, xq_sh + gg * BT,
                                          xd_sh + gg * BT, y_sh + gg * BT);
        if (tid < B) {
            const uint32_t ack = atomicAdd(&lora_ack[tid], 1u) + 1u;
            if (ack == (uint32_t) HC_DU_UP_TILES) {
                __hip_atomic_store(&lora_ack[tid], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&lora_done[tid], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if constexpr (FUSE_Q) {
            float * qsh = sh;
            float * qwtot = sh + 2048;
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&q_done[0], 1u);
            }
            if (g < B) {
                if (tid == 0) {
                    int spins = 0;
                    for (;;) {
                        const uint32_t got =
                            __hip_atomic_load(&q_done[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                        if ((int32_t) (got - (uint32_t) HC_DU_UP_TILES) >= 0) break;
                        if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                __syncthreads();
                had_quant_2048_body32w(mixed + (int64_t) g * H, q_sign, q_xq, q_xd, q_xtot, q_xs, g,
                                       qsh, qwtot);
                if (tid == 0) {
                    const uint32_t ack = atomicAdd(&q_done[1], 1u) + 1u;
                    if (ack == (uint32_t) B) {
                        __hip_atomic_store(&q_done[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                        __hip_atomic_store(&q_done[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
    }
}


__global__ void k_fitq_hc_norm_quant_inject_gen(const float * __restrict__ x,
                                                const uint16_t * __restrict__ hc_norm_w,
                                                const uint16_t * __restrict__ w_inject,
                                                const uint32_t * __restrict__ sign_in,
                                                float * __restrict__ normed,
                                                float * __restrict__ inj_out,
                                                int8_t * __restrict__ xq, float * __restrict__ xd,
                                                float * __restrict__ xtot, int xs,
                                                int H, int rot_in, float eps) {
    extern __shared__ float sh[];
    const int b = blockIdx.y, t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int s_id = t >> 6, st = t & 63;
    const int hc_dim = 4 * H;

    const float * x_s = x + (int64_t) b * hc_dim + s_id * H;
    const uint16_t * nw_s = hc_norm_w + s_id * H;
    float * nr_s = normed + (int64_t) b * hc_dim + s_id * H;

    float ss = 0.0f;
    for (int i = st; i < H; i += 64) {
        const float v = x_s[i];
        ss += v * v;
    }
    ss = fsum_wave(ss);
    __shared__ float red[8], rs_s[4];
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (t < 4) {
        rs_s[t] = rsqrtf((red[2 * t] + red[2 * t + 1]) / (float) H + eps);
    }
    __syncthreads();

    const float rs = rs_s[s_id];
    for (int i = st; i < H; i += 64) {
        nr_s[i] = x_s[i] * rs * (1.0f + bf16_to_f32(nw_s[i]));
    }
    __syncthreads();

    const float * nr_all = normed + (int64_t) b * hc_dim;
    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    for (int g = t; g < hc_dim; g += 256) {
        const float sv = nr_all[g] * 0.25f;
        inj0 += sv * bf16_to_f32(w_inject[(int64_t) 0 * hc_dim + g]);
        inj1 += sv * bf16_to_f32(w_inject[(int64_t) 1 * hc_dim + g]);
        inj2 += sv * bf16_to_f32(w_inject[(int64_t) 2 * hc_dim + g]);
        inj3 += sv * bf16_to_f32(w_inject[(int64_t) 3 * hc_dim + g]);
    }
    inj0 = fsum_wave(inj0); inj1 = fsum_wave(inj1);
    inj2 = fsum_wave(inj2); inj3 = fsum_wave(inj3);
    __shared__ float inj_w[4][8];
    if (lane == 0) {
        inj_w[0][wid] = inj0; inj_w[1][wid] = inj1;
        inj_w[2][wid] = inj2; inj_w[3][wid] = inj3;
    }
    __syncthreads();
    if (t < 4) {
        float sum = 0.0f;
        for (int w = 0; w < 8; w++) sum += inj_w[t][w];
        inj_out[(int64_t) b * 4 + t] = sum;
    }

    const int bsize = rot_in > 1 ? rot_in : hc_dim;
    const int n_seg = hc_dim / bsize;
    const float inv_s = rot_in > 1 ? rsqrtf((float) rot_in) : 1.0f;
    float local_sum = 0.0f;

    for (int seg = 0; seg < n_seg; seg++) {
        const int base = seg * bsize;
        for (int i = t; i < bsize; i += 256) {
            const int g = base + i;
            float v = nr_all[g] * 0.25f * inv_s;
            if (sign_in && ((sign_in[g >> 5] >> (g & 31)) & 1u)) v = -v;
            sh[i] = v;
        }
        __syncthreads();

        if (rot_in > 1) {
            const int half_b = bsize >> 1;
            for (int h = 1; h < bsize; h <<= 1) {
                for (int idx = t; idx < half_b; idx += 256) {
                    const int j = ((idx / h) * (2 * h)) + (idx % h);
                    const float a = sh[j], c = sh[j + h];
                    sh[j]     = a + c;
                    sh[j + h] = a - c;
                }
                __syncthreads();
            }
        }

        for (int i = t; i < bsize; i += 256) {
            const float v = sh[i];
            const float amax = fmax_wave(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
            const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            const int blk = (base + i) >> 5;
            const int64_t cell = (int64_t) blk * xs + b;
            xq[cell * 32 + lane] = qs;
            const float qsum = fsum_wave((float) qs);
            if (lane == 0) {
                xd[cell] = d;
                local_sum += d * qsum;
            }
        }
        __syncthreads();
    }

    if (lane == 0) red[wid] = local_sum;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += red[w];
        xtot[b] = tot;
    }
}

__global__ void k_fitq_hc_lora_act_quant(const float * __restrict__ lora_in,
                                         const uint32_t * __restrict__ down_out_signs,
                                         const uint32_t * __restrict__ up_in_signs,
                                         int8_t * __restrict__ xq, float * __restrict__ xd,
                                         float * __restrict__ xtot, int xs,
                                         int hc_rank, int down_rot_out, int up_rot_in) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    __shared__ float sh[512];

    if (down_rot_out == 128 && (hc_rank & 127) == 0) {
        const int n_groups = hc_rank >> 7;
        for (int g = wid; g < n_groups; g += 4) {
            const int r0 = g * 128;
            const float * row = lora_in + (int64_t) b * hc_rank + r0;
            float v0 = row[4 * lane + 0], v1 = row[4 * lane + 1], v2 = row[4 * lane + 2], v3 = row[4 * lane + 3];
            wave_had128_signs(v0, v1, v2, v3, down_out_signs, r0, lane);
            sh[r0 + 4 * lane + 0] = v0;
            sh[r0 + 4 * lane + 1] = v1;
            sh[r0 + 4 * lane + 2] = v2;
            sh[r0 + 4 * lane + 3] = v3;
        }
        __syncthreads();
    } else {
        const float * row = lora_in + (int64_t) b * hc_rank;
        for (int i = t; i < hc_rank; i += 128) sh[i] = row[i];
        __syncthreads();
        if (down_rot_out > 1) {
            const int n_seg = hc_rank / down_rot_out;
            const int half_b = down_rot_out >> 1;
            const float inv_d = rsqrtf((float) down_rot_out);
            for (int seg = 0; seg < n_seg; seg++) {
                float * base = sh + seg * down_rot_out;
                for (int h = 1; h < down_rot_out; h <<= 1) {
                    for (int idx = t; idx < half_b; idx += 128) {
                        const int j = ((idx / h) * (2 * h)) + (idx % h);
                        const float a = base[j], c = base[j + h];
                        base[j]     = a + c;
                        base[j + h] = a - c;
                    }
                    __syncthreads();
                }
            }
            for (int i = t; i < hc_rank; i += 128) sh[i] *= inv_d;
            __syncthreads();
        }
        if (down_out_signs) {
            for (int i = t; i < hc_rank; i += 128) {
                if ((down_out_signs[i >> 5] >> (i & 31)) & 1u) sh[i] = -sh[i];
            }
            __syncthreads();
        }
    }

    const float inv_u = up_rot_in > 1 ? rsqrtf((float) up_rot_in) : 1.0f;
    for (int i = t; i < hc_rank; i += 128) {
        float v = silu_f(sh[i]) * inv_u;
        if (up_in_signs && ((up_in_signs[i >> 5] >> (i & 31)) & 1u)) v = -v;
        sh[i] = v;
    }
    __syncthreads();

    if (up_rot_in > 1) {
        const int n_seg = hc_rank / up_rot_in;
        const int half_b = up_rot_in >> 1;
        for (int seg = 0; seg < n_seg; seg++) {
            float * base = sh + seg * up_rot_in;
            for (int h = 1; h < up_rot_in; h <<= 1) {
                for (int idx = t; idx < half_b; idx += 128) {
                    const int j = ((idx / h) * (2 * h)) + (idx % h);
                    const float a = base[j], c = base[j + h];
                    base[j]     = a + c;
                    base[j + h] = a - c;
                }
                __syncthreads();
            }
        }
    }

    float local_sum = 0.0f;
    for (int i = t; i < hc_rank; i += 128) {
        const float v = sh[i];
        const float amax = fmax_wave(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
        const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        const int blk = i >> 5;
        const int64_t cell = (int64_t) blk * xs + b;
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
    if (t == 0) xtot[b] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
}

// The HC up combine as its own launch: the two-launch path's second half.
template <bool F32_SROW, int BT, int WPS, bool FUSED_LORA>
__global__ void k_fitq_hc_up_combine_impl(const uint8_t * __restrict__ u8_w, const void * __restrict__ s_row,
                                          const uint32_t * __restrict__ out_signs,
                                          const int8_t * __restrict__ xq, const float * __restrict__ xd, int xs,
                                          const float * __restrict__ lora_in,
                                          const uint32_t * __restrict__ down_out_signs,
                                          const uint32_t * __restrict__ up_in_signs,
                                          const float * __restrict__ normed, float * __restrict__ mixed,
                                          int H, int hc_rank, int B,
                                          const uint32_t * __restrict__ q_sign,
                                          int8_t * __restrict__ q_xq, float * __restrict__ q_xd,
                                          float * __restrict__ q_xtot, int q_xs,
                                          uint32_t * __restrict__ q_done, int spin_limit, int * err) {
    const int g = blockIdx.x;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;
    const int tid = threadIdx.x, wid = tid >> 5;

    __shared__ int xq_sh[BT][128];
    __shared__ float xd_sh[BT][16];
    __shared__ float y_sh[BT][4][128];

    hc_up_combine_body<F32_SROW, BT, WPS, FUSED_LORA>(u8_w, s_row, out_signs, xq, xd, xs, lora_in,
                                            down_out_signs, up_in_signs, normed, mixed, H, hc_rank,
                                            g, b0, nb, wid, tid, xq_sh, xd_sh, y_sh);
    // The next projection's rotated quant, one designated worker per token of the row: block g = t
    // waits until all `H / 128` blocks of the row have published their slice of `mixed`, then runs
    // the quant for token `b0 + t`. The launch is gated on the grid fitting resident, so the wait
    // is only on already-running peers. The last worker to finish clears both counters.
    if (q_xq && H == 2048 && BT == 4) {
        const int g = blockIdx.x;
        __shared__ float qsh[2048];
        __shared__ float qwtot[32];
        __shared__ uint32_t qpub;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&q_done[b0 * MOE_PAIR_DONE_STRIDE], 1u);
        }
        if (g < nb) {
            if (tid == 0) {
                int spins = 0;
                for (;;) {
                    qpub = __hip_atomic_load(&q_done[b0 * MOE_PAIR_DONE_STRIDE], __ATOMIC_ACQUIRE,
                                             __HIP_MEMORY_SCOPE_AGENT);
                    if ((int32_t) (qpub - (uint32_t) (H >> 7)) >= 0) break;
                    if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            had_quant_2048_body16w(mixed + (int64_t) (b0 + g) * H, q_sign, q_xq, q_xd, q_xtot,
                                   q_xs, b0 + g, qsh, qwtot);
            if (tid == 0) {
                const uint32_t ack = atomicAdd(&q_done[b0 * MOE_PAIR_DONE_STRIDE + 1], 1u) + 1u;
                if (ack == (uint32_t) nb) {
                    q_done[b0 * MOE_PAIR_DONE_STRIDE] = 0u;
                    q_done[b0 * MOE_PAIR_DONE_STRIDE + 1] = 0u;
                }
            }
        }
    }
}

template <int BT>
__global__ void k_fitq_shared_gate_up_swiglu(const uint16_t * __restrict__ w_gate,
                                             const uint16_t * __restrict__ w_up,
                                             const uint16_t * __restrict__ w_gsc,
                                             const float * __restrict__ x,
                                             float * __restrict__ act,
                                             float * __restrict__ gsc_out,
                                             int sh_local, int K, int B) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;
    const int nvec = K >> 3;

    if (blockIdx.x == (uint32_t) (sh_local >> 2)) {
        if (wid > 0) return;
        const uint4 * wv = (const uint4 *) w_gsc;
        float acc[BT];
        #pragma unroll
        for (int t = 0; t < BT; t++) acc[t] = 0.0f;
        for (int iv = lane; iv < nvec; iv += 32) {
            const uint4 q = wv[iv];
            const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(q.y << 16), w3 = __uint_as_float(q.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(q.z << 16), w5 = __uint_as_float(q.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(q.w << 16), w7 = __uint_as_float(q.w & 0xFFFF0000u);
            const int k = iv << 3;
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    const float4 x0 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k);
                    const float4 x1 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k + 4);
                    acc[t] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                            + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float sum = fsum_wave(acc[t]);
                if (lane == 0) gsc_out[b0 + t] = sigmoid_f(sum);
            }
        }
        return;
    }

    const int m = blockIdx.x * 4 + wid;
    const uint4 * wg = (const uint4 *) (w_gate + (int64_t) m * K);
    const uint4 * wu = (const uint4 *) (w_up + (int64_t) m * K);
    float ag[BT], au[BT];
    #pragma unroll
    for (int t = 0; t < BT; t++) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int iv = lane; iv < nvec; iv += 32) {
        const uint4 qg = wg[iv], qu = wu[iv];
        const float g0 = __uint_as_float(qg.x << 16), g1 = __uint_as_float(qg.x & 0xFFFF0000u);
        const float g2 = __uint_as_float(qg.y << 16), g3 = __uint_as_float(qg.y & 0xFFFF0000u);
        const float g4 = __uint_as_float(qg.z << 16), g5 = __uint_as_float(qg.z & 0xFFFF0000u);
        const float g6 = __uint_as_float(qg.w << 16), g7 = __uint_as_float(qg.w & 0xFFFF0000u);
        const float u0 = __uint_as_float(qu.x << 16), u1 = __uint_as_float(qu.x & 0xFFFF0000u);
        const float u2 = __uint_as_float(qu.y << 16), u3 = __uint_as_float(qu.y & 0xFFFF0000u);
        const float u4 = __uint_as_float(qu.z << 16), u5 = __uint_as_float(qu.z & 0xFFFF0000u);
        const float u6 = __uint_as_float(qu.w << 16), u7 = __uint_as_float(qu.w & 0xFFFF0000u);
        const int k = iv << 3;
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float4 x0 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k);
                const float4 x1 = *(const float4 *) (x + (int64_t) (b0 + t) * K + k + 4);
                ag[t] += x0.x * g0 + x0.y * g1 + x0.z * g2 + x0.w * g3
                       + x1.x * g4 + x1.y * g5 + x1.z * g6 + x1.w * g7;
                au[t] += x0.x * u0 + x0.y * u1 + x0.z * u2 + x0.w * u3
                       + x1.x * u4 + x1.y * u5 + x1.z * u6 + x1.w * u7;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < BT; t++) {
        if (t < nb) {
            const float sg = fsum_wave(ag[t]);
            const float su = fsum_wave(au[t]);
            if (lane == 0) act[(int64_t) (b0 + t) * sh_local + m] = silu_f(sg) * su;
        }
    }
}

template <int BT>
__global__ void k_fitq_shared_down_add(const uint16_t * __restrict__ w, const float * __restrict__ act,
                                       const float * __restrict__ gsc, float * __restrict__ own_out,
                                       int M, int K, int B) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b0 = blockIdx.y * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;
    const int mbase = (blockIdx.x * 4 + wid) * 4;
    if (mbase >= M) return;

    __shared__ float act_sh[BT][256];
    float acc[4][BT];
    #pragma unroll
    for (int rm = 0; rm < 4; rm++) {
        #pragma unroll
        for (int t = 0; t < BT; t++) acc[rm][t] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += 256) {
        const int chunk = (K - k0) < 256 ? (K - k0) : 256;
        const int n4 = chunk >> 2;
        for (int t = 0; t < nb; t++) {
            const float4 * asrc = (const float4 *) (act + (int64_t) (b0 + t) * K + k0);
            if (tid < n4) {
                const float4 v = asrc[tid];
                act_sh[t][tid * 4 + 0] = v.x; act_sh[t][tid * 4 + 1] = v.y;
                act_sh[t][tid * 4 + 2] = v.z; act_sh[t][tid * 4 + 3] = v.w;
            }
        }
        __syncthreads();

        const int l_off = lane * 8;
        if (l_off < chunk) {
            float4 x0[BT], x1[BT];
            #pragma unroll
            for (int t = 0; t < BT; t++) {
                if (t < nb) {
                    x0[t] = *(const float4 *) (&act_sh[t][l_off + 0]);
                    x1[t] = *(const float4 *) (&act_sh[t][l_off + 4]);
                }
            }
            #pragma unroll
            for (int rm = 0; rm < 4; rm++) {
                const int m = mbase + rm;
                const uint4 q = *(const uint4 *) (w + (int64_t) m * K + k0 + l_off);
                const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(q.y << 16), w3 = __uint_as_float(q.y & 0xFFFF0000u);
                const float w4 = __uint_as_float(q.z << 16), w5 = __uint_as_float(q.z & 0xFFFF0000u);
                const float w6 = __uint_as_float(q.w << 16), w7 = __uint_as_float(q.w & 0xFFFF0000u);
                #pragma unroll
                for (int t = 0; t < BT; t++) {
                    if (t < nb) {
                        acc[rm][t] += x0[t].x * w0 + x0[t].y * w1 + x0[t].z * w2 + x0[t].w * w3
                                    + x1[t].x * w4 + x1[t].y * w5 + x1[t].z * w6 + x1[t].w * w7;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rm = 0; rm < 4; rm++) {
        const int m = mbase + rm;
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const float sum = fsum_wave(acc[rm][t]);
                if (lane == 0) own_out[(int64_t) (b0 + t) * M + m] += gsc[b0 + t] * sum;
            }
        }
    }
}

template <int BT>
static __device__ __forceinline__ void shared_gate_up_plain8_sdot4_body(
    const uint8_t * __restrict__ gate_u8, const _Float16 * __restrict__ gate_srow,
    const uint8_t * __restrict__ up_u8, const _Float16 * __restrict__ up_srow,
    const uint16_t * __restrict__ w_gsc, const float * __restrict__ x_raw,
    const int8_t * __restrict__ xq, const float * __restrict__ xd, int xs,
    float * __restrict__ act, float * __restrict__ gsc_out,
    int sh_local, int K, int B, int bx, int by) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b0 = by * BT;
    const int nb = (B - b0) < BT ? (B - b0) : BT;
    const int row_blocks = (sh_local + 3) >> 2;

    if (bx == row_blocks) {

        for (int t = wid; t < nb; t += 4) {
            float acc = 0.0f;
            const float * xr = x_raw + (int64_t) (b0 + t) * K;
            for (int c = lane; c < K; c += 32) {
                acc += xr[c] * bf16_to_f32(w_gsc[c]);
            }
            acc = fsum_wave(acc);
            if (lane == 0) gsc_out[b0 + t] = sigmoid_f(acc);
        }
        return;
    }

    const int m = bx * 4 + wid;
    if (m >= sh_local) return;
    const uint4 * gwv = (const uint4 *) (gate_u8 + (int64_t) m * K);
    const uint4 * uwv = (const uint4 *) (up_u8 + (int64_t) m * K);
    const int nvec = K >> 4;

    float acc_g[BT], acc_u[BT];
    #pragma unroll
    for (int t = 0; t < BT; t++) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    for (int iv = lane; iv < nvec; iv += 32) {
        const uint4 gq = gwv[iv];
        const uint4 uq = uwv[iv];
        const int g0 = (int) (gq.x ^ 0x80808080u), g1 = (int) (gq.y ^ 0x80808080u);
        const int g2 = (int) (gq.z ^ 0x80808080u), g3 = (int) (gq.w ^ 0x80808080u);
        const int u0 = (int) (uq.x ^ 0x80808080u), u1 = (int) (uq.y ^ 0x80808080u);
        const int u2 = (int) (uq.z ^ 0x80808080u), u3 = (int) (uq.w ^ 0x80808080u);
        const int blk = iv >> 1;
        const int hoff = (iv & 1) << 4;
        #pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < nb) {
                const int64_t cell = (int64_t) blk * xs + (b0 + t);
                const uint4 x4 = *(const uint4 *) (xq + cell * 32 + hoff);
                const float dx = xd[cell];
                int sg = 0, su = 0;
                sg = sdot4_i8(g0, (int) x4.x, sg);
                sg = sdot4_i8(g1, (int) x4.y, sg);
                sg = sdot4_i8(g2, (int) x4.z, sg);
                sg = sdot4_i8(g3, (int) x4.w, sg);
                su = sdot4_i8(u0, (int) x4.x, su);
                su = sdot4_i8(u1, (int) x4.y, su);
                su = sdot4_i8(u2, (int) x4.z, su);
                su = sdot4_i8(u3, (int) x4.w, su);
                {
                    #pragma clang fp contract(off)
                    const float pg = (float) sg * dx;
                    const float pu = (float) su * dx;
                    acc_g[t] = acc_g[t] + pg;
                    acc_u[t] = acc_u[t] + pu;
                }
            }
        }
    }
    const float gsr = (float) gate_srow[m];
    const float usr = (float) up_srow[m];
    #pragma unroll
    for (int t = 0; t < BT; t++) {
        if (t < nb) {
            const float gv = fsum_wave(acc_g[t]) * gsr;
            const float uv = fsum_wave(acc_u[t]) * usr;
            if (lane == 0) act[(int64_t) (b0 + t) * sh_local + m] = silu_f(gv) * uv;
        }
    }
}

template <int BT>
__global__ void k_fitq_shared_gate_up_plain8_sdot4(
    const uint8_t * __restrict__ gate_u8, const _Float16 * __restrict__ gate_srow,
    const uint8_t * __restrict__ up_u8, const _Float16 * __restrict__ up_srow,
    const uint16_t * __restrict__ w_gsc, const float * __restrict__ x_raw,
    const int8_t * __restrict__ xq, const float * __restrict__ xd, int xs,
    float * __restrict__ act, float * __restrict__ gsc_out,
    int sh_local, int K, int B) {
    shared_gate_up_plain8_sdot4_body<BT>(gate_u8, gate_srow, up_u8, up_srow, w_gsc, x_raw, xq, xd,
                                        xs, act, gsc_out, sh_local, K, B, (int) blockIdx.x,
                                        (int) blockIdx.y);
}

template <int PUSH_TP>
__global__ void k_fitq_shared_down_add_plain8(
    const uint4 * __restrict__ down_u8, const _Float16 * __restrict__ down_srow,
    const float * __restrict__ act, const float * __restrict__ gsc,
    float * __restrict__ own_out, int M, int sh_local, int B, int rot_in_128,
    uint32_t * __restrict__ push_seq, uint32_t * __restrict__ arrival_cnt,
    uint32_t * __restrict__ local_row_hash,
    uint64_t * __restrict__ peer0_scratch, uint64_t * __restrict__ peer0_flags,
    uint64_t * __restrict__ peer1_scratch, uint64_t * __restrict__ peer1_flags,
    int my_rank) {
    constexpr int NW = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int64_t tile = blockIdx.x;
    const int b0 = (int) blockIdx.y * 16;
    const int nb = (B - b0) < 16 ? (B - b0) : 16;
    const int nb_k = sh_local >> 5;

    __shared__ int xq_sh[16][128];
    __shared__ float xd_sh[16][16];
    if (rot_in_128) {
        const int ng = sh_local >> 7;
        const int total_pairs = nb * ng;
        const float sc = 0.08838834764831845f;
        for (int pair = wid; pair < total_pairs; pair += NW) {
            const int t = pair / ng;
            const int g = pair - t * ng;
            const float * arow = act + (int64_t) (b0 + t) * sh_local;
            const float4 xv = *(const float4 *) (arow + g * 128 + 4 * lane);
            float v0 = xv.x * sc, v1 = xv.y * sc, v2 = xv.z * sc, v3 = xv.w * sc;
            { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
              v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
                const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
                const bool u = (lane & mask) != 0;
                v0 = u ? (p0 - v0) : (v0 + p0);
                v1 = u ? (p1 - v1) : (v1 + p1);
                v2 = u ? (p2 - v2) : (v2 + p2);
                v3 = u ? (p3 - v3) : (v3 + p3);
            }
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
            auto qclamp = [&](float v) -> int8_t {
                const int qi = __float2int_rn(v * inv_d);
                return (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            };
            const uint32_t packed = (uint32_t) (uint8_t) qclamp(v0)
                                  | ((uint32_t) (uint8_t) qclamp(v1) << 8)
                                  | ((uint32_t) (uint8_t) qclamp(v2) << 16)
                                  | ((uint32_t) (uint8_t) qclamp(v3) << 24);
            const int blk = g * 4 + (lane >> 3);
            xq_sh[t][blk * 8 + (lane & 7)] = (int) packed;
            if ((lane & 7) == 0) xd_sh[t][blk] = d;
        }
    } else {
        const int total_pairs = nb * nb_k;
        for (int pair = wid; pair < total_pairs; pair += NW) {
            const int t = pair / nb_k;
            const int blk = pair - t * nb_k;
            const float * arow = act + (int64_t) (b0 + t) * sh_local;
            const float v = arow[blk * 32 + lane];
            const float amax = fmax_wave(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const int qi = __float2int_rn(d > 0.0f ? v / d : 0.0f);
            const int8_t qs = (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            const uint32_t packed = (uint32_t) (uint8_t) qs
                | ((uint32_t) (uint8_t) __shfl(qs, (lane & ~3) + 1, 32) << 8)
                | ((uint32_t) (uint8_t) __shfl(qs, (lane & ~3) + 2, 32) << 16)
                | ((uint32_t) (uint8_t) __shfl(qs, (lane & ~3) + 3, 32) << 24);
            if ((lane & 3) == 0) xq_sh[t][blk * 8 + (lane >> 2)] = (int) packed;
            if (lane == 0) xd_sh[t][blk] = d;
        }
    }
    __syncthreads();

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 * tbase = down_u8 + (tile * nb_k) * 32;
    for (int blk = wid; blk < nb_k; blk += NW) {
        const uint4 w4 = tbase[blk * 32 + lane];
        const v2i a0 = { (int) w4.x, (int) w4.y };
        const v2i a1 = { (int) w4.z, (int) w4.w };
        v2i b0v = {0, 0}, b1v = {0, 0};
        float dx = 0.0f;
        if (lo < nb) {
            dx = xd_sh[lo][blk];
            const int wb = blk * 8 + hi * 2;
            b0v = { xq_sh[lo][wb + 0], xq_sh[lo][wb + 1] };
            b1v = { xq_sh[lo][wb + 4], xq_sh[lo][wb + 5] };
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0v, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1v, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }

    __shared__ float sum[NW][2][16][8];
    if (lo < nb) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();

    uint32_t seq = 0u;
    int slot = 0;
    if constexpr (PUSH_TP > 1) {
        seq = __hip_atomic_load(push_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        slot = (int) (seq & 1u);
    }

    if (wid == 0 && lo < nb) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        v8h sr;
        memcpy(&sr, down_srow + tile * 16 + hi * 8, 16);
        const float gs = gsc[b0 + lo];
        float * odst = own_out + (int64_t) (b0 + lo) * M + tile * 16 + hi * 8;
        if constexpr (PUSH_TP > 1) {
            const int row = b0 + lo;
            float4 v0 = *(const float4 *) (odst + 0);
            float4 v1 = *(const float4 *) (odst + 4);
            v0.x += gs * acc[0] * (float) sr[0];
            v0.y += gs * acc[1] * (float) sr[1];
            v0.z += gs * acc[2] * (float) sr[2];
            v0.w += gs * acc[3] * (float) sr[3];
            v1.x += gs * acc[4] * (float) sr[4];
            v1.y += gs * acc[5] * (float) sr[5];
            v1.z += gs * acc[6] * (float) sr[6];
            v1.w += gs * acc[7] * (float) sr[7];
            const uint64_t pk0 = f4_to_bf16_u64(v0);
            const uint64_t pk1 = f4_to_bf16_u64(v1);
            *(float4 *) (odst + 0) = bf16_u64_to_f4(pk0);
            *(float4 *) (odst + 4) = bf16_u64_to_f4(pk1);
            const int hidden_vec = M >> 2;
            const int d4_0 = (int) tile * 4 + hi * 2;
            const int d4_1 = d4_0 + 1;
            const int64_t row_base =
                ((int64_t) (slot * PUSH_TP + my_rank) * P2P_BF16_MAX_B + row) * hidden_vec;
            __hip_atomic_store(&peer0_scratch[row_base + d4_0], pk0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&peer0_scratch[row_base + d4_1], pk1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if constexpr (PUSH_TP == 3) {
                __hip_atomic_store(&peer1_scratch[row_base + d4_0], pk0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&peer1_scratch[row_base + d4_1], pk1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            const uint32_t rh = p2p_mix_u64(pk0, (uint32_t) d4_0) + p2p_mix_u64(pk1, (uint32_t) d4_1);
            const uint32_t rh_pair = rh + __shfl_xor(rh, 16, 32);
            if (hi == 0) {
                __hip_atomic_fetch_add(&local_row_hash[slot * P2P_BF16_MAX_B + row], rh_pair,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                odst[e] += gs * acc[e] * (float) sr[e];
            }
        }
    }
    if constexpr (PUSH_TP > 1) {
        p2p_bf16_finish_block<PUSH_TP>(seq, slot, (int) gridDim.x * (int) gridDim.y, B, my_rank,
                                       push_seq, arrival_cnt, local_row_hash, peer0_flags, peer1_flags);
    }
}

template <bool IS_T6>
static __device__ __forceinline__ void moe_pairs_k256_body(
    const uint32_t * __restrict__ streams,
    const _Float16 * __restrict__ all_srow, const float * __restrict__ exp_units,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs,
    float * __restrict__ y, int rows, int e, int p, int b, int tile, int hi, int lo) {
    constexpr int W = IS_T6 ? 48 : 32;
    constexpr float CENTRE = IS_T6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const uint32_t * tbase = streams + (int64_t) tile * 16 * W;
    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int blk = 0; blk < 8; blk++) {
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo == 0) {
            const int64_t cell = (int64_t) blk * xs + b;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(tbase + (2 * blk) * W, lo, hi), true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(tbase + (2 * blk + 1) * W, lo, hi), true, b1, c, false);
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += (float) c[k] * dx;
    }
    if (lo == 0) {
        const float corr = CENTRE * xtot[b];
        v8h sr;
        memcpy(&sr, all_srow + (int64_t) e * rows + tile * 16 + hi * 8, 16);
        float * ydst = y + (int64_t) p * rows + tile * 16 + hi * 8;
        const float unit = exp_units[e];
        #pragma unroll
        for (int k = 0; k < 8; k++) ydst[k] = (acc[k] - corr) * unit * (float) sr[k];
    }
}

__global__ __launch_bounds__(128, 16) void k_fitq_moe_pairs_k256(const uint32_t * __restrict__ all_streams,
                                      const int64_t * __restrict__ exp_word_off,
                                      const uint8_t * __restrict__ exp_is_t6,
                                      const _Float16 * __restrict__ all_srow,
                                      const float * __restrict__ exp_units,
                                      int rows, const int32_t * __restrict__ tok_idx,
                                      const int32_t * __restrict__ exp_ids,
                                      const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                      const float * __restrict__ xtot, int xs, float * __restrict__ y) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + wid;
    if (tile * 16 >= rows) return;
    const int p = blockIdx.y;
    const int b = tok_idx[p];
    const int e = exp_ids[p];
    if (e < 0) return;
    const uint32_t * streams = all_streams + exp_word_off[e];
    const int hi = lane >> 4, lo = lane & 15;
    if (exp_is_t6[e]) {
        moe_pairs_k256_body<true>(streams, all_srow, exp_units, xq, xd, xtot, xs, y, rows, e, p, b, tile, hi, lo);
    } else {
        moe_pairs_k256_body<false>(streams, all_srow, exp_units, xq, xd, xtot, xs, y, rows, e, p, b, tile, hi, lo);
    }
}

template <bool F32_SROW, int NW>
__global__ void k_fitq_plain8_tiled(const uint4 * __restrict__ U8_tiled, const void * __restrict__ s_row,
                                    const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                    int xs, int b_off, float * __restrict__ y,
                                    int cols, int N, int y_stride) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int64_t tile = blockIdx.y;
    const int nb = cols >> 5;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 * tbase = U8_tiled + (tile * nb) * 32;
    for (int blk = wid; blk < nb; blk += NW) {
        const uint4 w4 = tbase[blk * 32 + lane];
        const v2i a0 = { (int) w4.x, (int) w4.y };
        const v2i a1 = { (int) w4.z, (int) w4.w };
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < N) {
            const int64_t cell = (int64_t) blk * xs + b_off + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }

    __shared__ float sum[NW][2][16][8];
    if (lo < N) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < N) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        float sr[8];
        load_sr8<F32_SROW>(s_row, tile * 16 + hi * 8, sr);
        float * ydst = y + (int64_t) lo * y_stride + tile * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = acc[e] * sr[e];
    }
}

template <bool F32_SROW, int NW, int MAX_N>
__global__ void k_fitq_plain8_tiled_had128(const uint4 * __restrict__ U8_tiled, const void * __restrict__ s_row,
                                           const float * __restrict__ x, const uint32_t * __restrict__ sign_bits,
                                           float * __restrict__ y, int cols, int N, int y_stride) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int64_t tile = blockIdx.y;
    const int nb = cols >> 5;
    const int ng = cols >> 7;

    __shared__ int xq_sh[NW][MAX_N][32];
    __shared__ float xd_sh[NW][4][MAX_N];

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 * tbase = U8_tiled + (tile * nb) * 32;
    const float sc = 0.08838834764831845f;

    for (int g = wid; g < ng; g += NW) {
        const int base = g * 128;
        for (int t = 0; t < N; t++) {
            const float4 xv = *(const float4 *) (x + (int64_t) t * cols + base + 4 * lane);
            float v0 = xv.x * sc, v1 = xv.y * sc, v2 = xv.z * sc, v3 = xv.w * sc;
            if (sign_bits) {
                const int word = (base >> 5) + (lane >> 3);
                const int bit = (lane & 7) << 2;
                const uint32_t sw = sign_bits[word] >> bit;
                if (sw & 1u) v0 = -v0;
                if (sw & 2u) v1 = -v1;
                if (sw & 4u) v2 = -v2;
                if (sw & 8u) v3 = -v3;
            }
            { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
              v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const float p0 = __shfl_xor(v0, mask, 32), p1 = __shfl_xor(v1, mask, 32);
                const float p2 = __shfl_xor(v2, mask, 32), p3 = __shfl_xor(v3, mask, 32);
                const bool u = (lane & mask) != 0;
                v0 = u ? (p0 - v0) : (v0 + p0);
                v1 = u ? (p1 - v1) : (v1 + p1);
                v2 = u ? (p2 - v2) : (v2 + p2);
                v3 = u ? (p3 - v3) : (v3 + p3);
            }
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
            auto qclamp = [&](float v) -> int8_t {
                const int qi = __float2int_rn(v * inv_d);
                return (int8_t) (qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            };
            const uint32_t packed = (uint32_t) (uint8_t) qclamp(v0)
                                  | ((uint32_t) (uint8_t) qclamp(v1) << 8)
                                  | ((uint32_t) (uint8_t) qclamp(v2) << 16)
                                  | ((uint32_t) (uint8_t) qclamp(v3) << 24);
            xq_sh[wid][t][lane] = (int) packed;
            if ((lane & 7) == 0) xd_sh[wid][lane >> 3][t] = d;
        }
        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int blk = g * 4 + sub;
            const uint4 w4 = tbase[blk * 32 + lane];
            const v2i a0 = { (int) w4.x, (int) w4.y };
            const v2i a1 = { (int) w4.z, (int) w4.w };
            v2i b0 = {0, 0}, b1 = {0, 0};
            float dx = 0.0f;
            if (lo < N) {
                dx = xd_sh[wid][sub][lo];
                const int wbase = sub * 8 + hi * 2;
                b0 = { xq_sh[wid][lo][wbase + 0], xq_sh[wid][lo][wbase + 1] };
                b1 = { xq_sh[wid][lo][wbase + 4], xq_sh[wid][lo][wbase + 5] };
            }
            v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
        }
    }

    __shared__ float sum[NW][2][16][8];
    if (lo < N) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < N) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        float sr[8];
        load_sr8<F32_SROW>(s_row, tile * 16 + hi * 8, sr);
        float * ydst = y + (int64_t) lo * y_stride + tile * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = acc[e] * sr[e];
    }
}

template <bool F32_SROW>
__global__ void k_fitq_plain8_tiled_m64(const uint4 * __restrict__ U8_tiled, const void * __restrict__ s_row,
                                        const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                        int xs, int b_off, float * __restrict__ y,
                                        int cols, int N, int y_stride) {
    constexpr int NW = 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int b_chunk = (int) blockIdx.x * 64;
    const int n_local = (N - b_chunk) < 64 ? (N - b_chunk) : 64;
    if (n_local <= 0) return;
    const int64_t tile = blockIdx.y;
    const int nb = cols >> 5;

    v8f acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f acc3 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 * tbase = U8_tiled + (tile * nb) * 32;
    for (int blk = wid; blk < nb; blk += NW) {
        const uint4 w4 = tbase[blk * 32 + lane];
        const v2i a0 = { (int) w4.x, (int) w4.y };
        const v2i a1 = { (int) w4.z, (int) w4.w };
        const int64_t cell_base = (int64_t) blk * xs + (b_off + b_chunk);

        auto step_mt = [&](int mt, v8f & acc) {
            if (mt * 16 >= n_local) return;
            const int row = mt * 16 + lo;
            v2i b0 = {0, 0}, b1 = {0, 0};
            float dx = 0.0f;
            if (row < n_local) {
                const int64_t cell = cell_base + row;
                dx = xd[cell];
                memcpy(&b0, xq + cell * 32 + hi * 8, 8);
                memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
            }
            v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
        };
        step_mt(0, acc0);
        step_mt(1, acc1);
        step_mt(2, acc2);
        step_mt(3, acc3);
    }

    __shared__ float sum[NW][2][16][8];
    float sr[8];
    if (wid == 0) load_sr8<F32_SROW>(s_row, tile * 16 + hi * 8, sr);

    auto flush_mt = [&](int mt, v8f & acc) {
        if (mt * 16 >= n_local) return;
        const int row = mt * 16 + lo;
        if (row < n_local) {
            #pragma unroll
            for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
        }
        __syncthreads();
        if (wid == 0 && row < n_local) {
            for (int w = 1; w < NW; w++) {
                #pragma unroll
                for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
            }
            float * ydst = y + (int64_t) (b_chunk + row) * y_stride + tile * 16 + hi * 8;
            #pragma unroll
            for (int e = 0; e < 8; e++) ydst[e] = acc[e] * sr[e];
        }
        __syncthreads();
    };
    flush_mt(0, acc0);
    flush_mt(1, acc1);
    flush_mt(2, acc2);
    flush_mt(3, acc3);
}

__global__ void k_fitq_bf16_wmma_32x32(const uint16_t * __restrict__ w, const float * __restrict__ x,
                                       float * __restrict__ y, int K, int B, int y_stride) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int wm = wid >> 1, wn = wid & 1;
    const int b0 = (int) blockIdx.x * 32;
    const int m0 = (int) blockIdx.y * 32;

    __shared__ uint16_t w_sh[32][32];
    __shared__ uint16_t x_sh[32][32];

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int load_r = tid >> 2;
    const int load_k = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *(uint4 *) &w_sh[load_r][load_k] = *(const uint4 *) (w + (int64_t) (m0 + load_r) * K + k0 + load_k);
        if (b0 + load_r < B) {
            const float * xp = x + (int64_t) (b0 + load_r) * K + k0 + load_k;
            const float4 x0 = *(const float4 *) xp;
            const float4 x1 = *(const float4 *) (xp + 4);
            v8bf16 bx = {
                (__bf16) x0.x, (__bf16) x0.y, (__bf16) x0.z, (__bf16) x0.w,
                (__bf16) x1.x, (__bf16) x1.y, (__bf16) x1.z, (__bf16) x1.w,
            };
            memcpy(&x_sh[load_r][load_k], &bx, 16);
        } else {
            *(uint4 *) &x_sh[load_r][load_k] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            v8bf16 va, vb;
            memcpy(&va, &w_sh[wm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vb, &x_sh[wn * 16 + lo][ks + hi * 8], 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
        }
        __syncthreads();
    }

    const int b = b0 + wn * 16 + lo;
    if (b < B) {
        float * ydst = y + (int64_t) b * y_stride + m0 + wm * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = acc[e];
    }
}

__global__ void k_fitq_shared_gate_up_wmma_32x32(const uint16_t * __restrict__ w_gate,
                                                 const uint16_t * __restrict__ w_up,
                                                 const float * __restrict__ x,
                                                 float * __restrict__ act,
                                                 int sh_local, int K, int B) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int wm = wid >> 1, wn = wid & 1;
    const int b0 = (int) blockIdx.x * 32;
    const int m0 = (int) blockIdx.y * 32;

    __shared__ uint16_t wg_sh[32][32];
    __shared__ uint16_t wu_sh[32][32];
    __shared__ uint16_t x_sh[32][32];

    v8f ag = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f au = {0, 0, 0, 0, 0, 0, 0, 0};
    const int load_r = tid >> 2;
    const int load_k = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *(uint4 *) &wg_sh[load_r][load_k] = *(const uint4 *) (w_gate + (int64_t) (m0 + load_r) * K + k0 + load_k);
        *(uint4 *) &wu_sh[load_r][load_k] = *(const uint4 *) (w_up + (int64_t) (m0 + load_r) * K + k0 + load_k);
        if (b0 + load_r < B) {
            const float * xp = x + (int64_t) (b0 + load_r) * K + k0 + load_k;
            const float4 x0 = *(const float4 *) xp;
            const float4 x1 = *(const float4 *) (xp + 4);
            v8bf16 bx = {
                (__bf16) x0.x, (__bf16) x0.y, (__bf16) x0.z, (__bf16) x0.w,
                (__bf16) x1.x, (__bf16) x1.y, (__bf16) x1.z, (__bf16) x1.w,
            };
            memcpy(&x_sh[load_r][load_k], &bx, 16);
        } else {
            *(uint4 *) &x_sh[load_r][load_k] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            v8bf16 vg, vu, vb;
            memcpy(&vg, &wg_sh[wm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vu, &wu_sh[wm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vb, &x_sh[wn * 16 + lo][ks + hi * 8], 16);
            ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vg, vb, ag);
            au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vu, vb, au);
        }
        __syncthreads();
    }

    const int b = b0 + wn * 16 + lo;
    if (b < B) {
        float * adst = act + (int64_t) b * sh_local + m0 + wm * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) adst[e] = silu_f(ag[e]) * au[e];
    }
}

__global__ void k_fitq_shared_gsc_vec(const uint16_t * __restrict__ w_gsc, const float * __restrict__ x,
                                      float * __restrict__ gsc_out, int K, int B) {
    const int b = blockIdx.x, lane = threadIdx.x;
    if (b >= B) return;
    const uint4 * wv = (const uint4 *) w_gsc;
    const float * xb = x + (int64_t) b * K;
    const int nvec = K >> 3;
    float acc = 0.0f;
    for (int iv = lane; iv < nvec; iv += 32) {
        const uint4 q = wv[iv];
        const int k = iv << 3;
        const float4 x0 = *(const float4 *) (xb + k);
        const float4 x1 = *(const float4 *) (xb + k + 4);
        acc += x0.x * __uint_as_float(q.x << 16) + x0.y * __uint_as_float(q.x & 0xFFFF0000u)
             + x0.z * __uint_as_float(q.y << 16) + x0.w * __uint_as_float(q.y & 0xFFFF0000u)
             + x1.x * __uint_as_float(q.z << 16) + x1.y * __uint_as_float(q.z & 0xFFFF0000u)
             + x1.z * __uint_as_float(q.w << 16) + x1.w * __uint_as_float(q.w & 0xFFFF0000u);
    }
    acc = fsum_wave(acc);
    if (lane == 0) gsc_out[b] = sigmoid_f(acc);
}

__global__ void k_fitq_shared_down_add_wmma_32x32(const uint16_t * __restrict__ w,
                                                  const float * __restrict__ act,
                                                  const float * __restrict__ gsc,
                                                  float * __restrict__ own_out,
                                                  int M, int K, int B) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int wm = wid >> 1, wn = wid & 1;
    const int b0 = (int) blockIdx.x * 32;
    const int m0 = (int) blockIdx.y * 32;

    __shared__ uint16_t w_sh[32][32];
    __shared__ uint16_t x_sh[32][32];

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int load_r = tid >> 2;
    const int load_k = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        *(uint4 *) &w_sh[load_r][load_k] = *(const uint4 *) (w + (int64_t) (m0 + load_r) * K + k0 + load_k);
        if (b0 + load_r < B) {
            const float * xp = act + (int64_t) (b0 + load_r) * K + k0 + load_k;
            const float4 x0 = *(const float4 *) xp;
            const float4 x1 = *(const float4 *) (xp + 4);
            v8bf16 bx = {
                (__bf16) x0.x, (__bf16) x0.y, (__bf16) x0.z, (__bf16) x0.w,
                (__bf16) x1.x, (__bf16) x1.y, (__bf16) x1.z, (__bf16) x1.w,
            };
            memcpy(&x_sh[load_r][load_k], &bx, 16);
        } else {
            *(uint4 *) &x_sh[load_r][load_k] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            v8bf16 va, vb;
            memcpy(&va, &w_sh[wm * 16 + lo][ks + hi * 8], 16);
            memcpy(&vb, &x_sh[wn * 16 + lo][ks + hi * 8], 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
        }
        __syncthreads();
    }

    const int b = b0 + wn * 16 + lo;
    if (b < B) {
        const float gs = gsc[b];
        float * odst = own_out + (int64_t) b * M + m0 + wm * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) odst[e] += gs * acc[e];
    }
}

static constexpr int P2P_MAX_BLOCKS = 1024;
static constexpr int P2P_THREADS = 32;
static constexpr int P2P_CHUNK_VEC = P2P_MAX_BLOCKS * P2P_THREADS;
static constexpr int P2P_CHUNK_ELEMS = P2P_CHUNK_VEC * 4;
static constexpr int P2P_DEFAULT_SPIN = 80000000;

static __device__ __forceinline__ uint32_t p2p_mix_u4(uint4 v, uint32_t base) {
    return p2p_mix(v.x, base) + p2p_mix(v.y, base + 1u)
         + p2p_mix(v.z, base + 2u) + p2p_mix(v.w, base + 3u);
}

static __device__ __forceinline__ float4 u4_to_f4(uint4 u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

static __device__ __forceinline__ void p2p_write_hc_inject(
    float4 sum, float * __restrict__ hidden, const float * __restrict__ inj_logits,
    int vec_idx, int hidden_vec) {
    const int b = vec_idx / hidden_vec;
    const int d4 = vec_idx - b * hidden_vec;
    float4 * hrow = reinterpret_cast<float4 *>(hidden) + (int64_t) b * (4 * hidden_vec) + d4;
    const float * irow = inj_logits + (int64_t) b * 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float w = 2.0f * sigmoid_f(irow[s]);
        float4 cur = hrow[s * hidden_vec];
        cur.x += sum.x * w;
        cur.y += sum.y * w;
        cur.z += sum.z * w;
        cur.w += sum.w * w;
        hrow[s * hidden_vec] = cur;
    }
}

static __device__ __forceinline__ void p2p_store_u4_sys(uint4 * dst, uint4 v) {
    uint64_t * p = reinterpret_cast<uint64_t *>(dst);
    const uint64_t lo = (uint64_t) v.x | ((uint64_t) v.y << 32);
    const uint64_t hi = (uint64_t) v.z | ((uint64_t) v.w << 32);
    __hip_atomic_store(p, lo, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(p + 1, hi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __device__ __forceinline__ uint4 p2p_load_u4_sys(const uint4 * src) {
    const uint64_t * p = reinterpret_cast<const uint64_t *>(src);
    const uint64_t lo = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4((uint32_t) lo, (uint32_t) (lo >> 32), (uint32_t) hi, (uint32_t) (hi >> 32));
}

template <int TP, bool HC_INJECT>
__global__ __launch_bounds__(32) void k_fitq_p2p_allreduce(
    const float * __restrict__ own_in,
    const float * __restrict__ residual_in,
    float * __restrict__ out,
    const float * __restrict__ inj_logits,
    float * __restrict__ my_scratch,
    uint64_t * __restrict__ my_flags,
    uint32_t * __restrict__ seq_ctrs,
    float * __restrict__ peer0_scratch,
    uint64_t * __restrict__ peer0_flags,
    float * __restrict__ peer1_scratch,
    uint64_t * __restrict__ peer1_flags,
    int n_vec,
    int hidden_vec,
    int my_rank,
    int spin_limit,
    int * err) {
    const int lane = (int) threadIdx.x;
    const int blk = (int) blockIdx.x;
    const uint32_t seq = __shfl(lane == 0 ? (atomicAdd(&seq_ctrs[blk], 1u) + 1u) : 0u, 0, 32);
    const int slot = (int) (seq & 1u);
    const int send_off = (slot * TP + my_rank) * P2P_CHUNK_VEC;
    const int my_msg_off = (slot * TP + my_rank) * P2P_MAX_BLOCKS + blk;

    const uint4 * own_u4 = reinterpret_cast<const uint4 *>(own_in);
    uint4 * p0_dst = reinterpret_cast<uint4 *>(peer0_scratch) + send_off;
    uint4 * p1_dst = (TP == 3) ? (reinterpret_cast<uint4 *>(peer1_scratch) + send_off) : nullptr;
    const uint4 * my_scr = reinterpret_cast<const uint4 *>(my_scratch);

    const int peer_r0 = (TP == 2) ? (1 - my_rank) : (my_rank == 0 ? 1 : 0);
    const int peer_r1 = (TP == 3) ? (my_rank == 2 ? 1 : 2) : -1;

    const int idx = blk * P2P_THREADS + lane;
    const bool active = idx < n_vec;
    uint4 own_v = make_uint4(0, 0, 0, 0);
    uint32_t send_h = 0u;
    if (active) {
        own_v = own_u4[idx];
        p2p_store_u4_sys(&p0_dst[idx], own_v);
        if (TP == 3) p2p_store_u4_sys(&p1_dst[idx], own_v);
        send_h = p2p_mix_u4(own_v, (uint32_t) (idx << 2));
    }
    const uint32_t blk_send = p2p_wave_sum(send_h);
    asm volatile("s_wait_storecnt 0x0" ::: "memory");

    int timeout = 0;
    uint32_t exp0 = 0u;
    uint32_t exp1 = 0u;
    if (lane == 0) {
        const uint64_t msg = ((uint64_t) blk_send << 32) | (uint64_t) seq;
        __hip_atomic_store(&peer0_flags[my_msg_off], msg, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (TP == 3) {
            __hip_atomic_store(&peer1_flags[my_msg_off], msg, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        const int p0_fidx = (slot * TP + peer_r0) * P2P_MAX_BLOCKS + blk;
        int spins = 0;
        uint64_t got0 = 0;
        for (;;) {
            got0 = __hip_atomic_load(&my_flags[p0_fidx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((uint32_t) got0 == seq) break;
            if (++spins >= spin_limit) { timeout = 1; atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        exp0 = (uint32_t) (got0 >> 32);

        if (TP == 3 && !timeout) {
            const int p1_fidx = (slot * TP + peer_r1) * P2P_MAX_BLOCKS + blk;
            spins = 0;
            uint64_t got1 = 0;
            for (;;) {
                got1 = __hip_atomic_load(&my_flags[p1_fidx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if ((uint32_t) got1 == seq) break;
                if (++spins >= spin_limit) { timeout = 1; atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
            exp1 = (uint32_t) (got1 >> 32);
        }
    }
    if (__shfl(timeout, 0, 32)) return;
    exp0 = __shfl(exp0, 0, 32);
    if (TP == 3) exp1 = __shfl(exp1, 0, 32);

    uint4 recv0 = make_uint4(0, 0, 0, 0);
    const uint4 * src0 = my_scr + (slot * TP + peer_r0) * P2P_CHUNK_VEC;
    for (int tries = 0;; ++tries) {
        uint32_t rh = 0u;
        if (active) {
            recv0 = p2p_load_u4_sys(&src0[idx]);
            rh = p2p_mix_u4(recv0, (uint32_t) (idx << 2));
        }
        if (p2p_wave_sum(rh) == exp0) break;
        if (tries >= spin_limit) {
            if (lane == 0) atomicExch(err, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }

    uint4 recv1 = make_uint4(0, 0, 0, 0);
    if (TP == 3) {
        const uint4 * src1 = my_scr + (slot * TP + peer_r1) * P2P_CHUNK_VEC;
        for (int tries = 0;; ++tries) {
            uint32_t rh = 0u;
            if (active) {
                recv1 = p2p_load_u4_sys(&src1[idx]);
                rh = p2p_mix_u4(recv1, (uint32_t) (idx << 2));
            }
            if (p2p_wave_sum(rh) == exp1) break;
            if (tries >= spin_limit) {
                if (lane == 0) atomicExch(err, 1);
                return;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }

    if (active) {
        float4 v[3];
        v[my_rank] = u4_to_f4(own_v);
        v[peer_r0] = u4_to_f4(recv0);
        if (TP == 3) v[peer_r1] = u4_to_f4(recv1);
        float4 sum = f4_add(v[0], v[1]);
        if (TP == 3) sum = f4_add(sum, v[2]);
        if (HC_INJECT) {
            p2p_write_hc_inject(sum, out, inj_logits, idx, hidden_vec);
        } else {
            if (residual_in) {
                sum = f4_add(reinterpret_cast<const float4 *>(residual_in)[idx], sum);
            }
            reinterpret_cast<float4 *>(out)[idx] = sum;
        }
    }
}

template <int TP, bool DO_HAD_OUT128>
__global__ __launch_bounds__(32) void k_fitq_p2p_push_bf16(
    float * __restrict__ own_inout,
    const uint32_t * __restrict__ out_signs,
    uint32_t * __restrict__ push_seq,
    uint32_t * __restrict__ arrival_cnt,
    uint32_t * __restrict__ local_row_hash,
    uint64_t * __restrict__ peer0_scratch,
    uint64_t * __restrict__ peer0_flags,
    uint64_t * __restrict__ peer1_scratch,
    uint64_t * __restrict__ peer1_flags,
    int H, int B, int my_rank) {
    const int g = (int) blockIdx.x;
    const int b = (int) blockIdx.y;
    const int l = (int) threadIdx.x;
    const int hidden_vec = H >> 2;
    const int d4 = g * 32 + l;
    const uint32_t seq = __hip_atomic_load(push_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    const int slot = (int) (seq & 1u);

    float4 * own4 = (float4 *) (own_inout + (int64_t) b * H);
    float4 v = own4[d4];
    if constexpr (DO_HAD_OUT128) {
        wave_had128_signs(v.x, v.y, v.z, v.w, out_signs, g * 128, l);
    }
    const uint64_t pk = f4_to_bf16_u64(v);
    own4[d4] = bf16_u64_to_f4(pk);

    const int64_t dst_off = ((int64_t) (slot * TP + my_rank) * P2P_BF16_MAX_B + b) * hidden_vec + d4;
    __hip_atomic_store(&peer0_scratch[dst_off], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if constexpr (TP == 3) {
        __hip_atomic_store(&peer1_scratch[dst_off], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t rh = p2p_wave_sum(p2p_mix_u64(pk, (uint32_t) d4));
    if (l == 0) {
        __hip_atomic_fetch_add(&local_row_hash[slot * P2P_BF16_MAX_B + b], rh,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    p2p_bf16_finish_block<TP>(seq, slot, (int) gridDim.x * (int) gridDim.y, B, my_rank,
                              push_seq, arrival_cnt, local_row_hash, peer0_flags, peer1_flags);
}

template <int TP, bool HC_INJECT>
__global__ void k_fitq_p2p_recv_bf16(
    const float * __restrict__ own_in,
    float * __restrict__ hidden,
    const float * __restrict__ inj_logits,
    const uint64_t * __restrict__ my_scratch,
    const uint64_t * __restrict__ my_flags,
    uint32_t * __restrict__ recv_seq,
    int H, int my_rank, int spin_limit, int * err) {
    const int b = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int wid = t >> 5, lane = t & 31;
    const int hidden_vec = H >> 2;
    const int peer_r0 = (TP == 2) ? (1 - my_rank) : (my_rank == 0 ? 1 : 0);
    const int peer_r1 = (TP == 3) ? (my_rank == 2 ? 1 : 2) : -1;

    __shared__ uint32_t seq_sh, exp0_sh, exp1_sh, wh_sh[16];
    __shared__ int to_sh;
    if (t == 0) {
        const uint32_t seq = atomicAdd(&recv_seq[b], 1u) + 1u;
        seq_sh = seq;
        const int slot = (int) (seq & 1u);
        to_sh = 0;
        int spins = 0;
        uint64_t got0 = 0;
        const int f0 = (slot * TP + peer_r0) * P2P_BF16_MAX_B + b;
        for (;;) {
            got0 = __hip_atomic_load(&my_flags[f0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((uint32_t) got0 == seq) break;
            if (++spins >= spin_limit) { to_sh = 1; atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        exp0_sh = (uint32_t) (got0 >> 32);
        if constexpr (TP == 3) {
            if (!to_sh) {
                spins = 0;
                uint64_t got1 = 0;
                const int f1 = (slot * TP + peer_r1) * P2P_BF16_MAX_B + b;
                for (;;) {
                    got1 = __hip_atomic_load(&my_flags[f1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if ((uint32_t) got1 == seq) break;
                    if (++spins >= spin_limit) { to_sh = 1; atomicExch(err, 1); break; }
                    __builtin_amdgcn_s_sleep(1);
                }
                exp1_sh = (uint32_t) (got1 >> 32);
            }
        }
    }
    __syncthreads();
    if (to_sh) return;

    const int slot = (int) (seq_sh & 1u);
    const uint64_t * src0 = my_scratch + ((int64_t) (slot * TP + peer_r0) * P2P_BF16_MAX_B + b) * hidden_vec;
    for (int tries = 0;; ++tries) {
        uint32_t rh = 0u;
        for (int d4 = t; d4 < hidden_vec; d4 += 512) {
            const uint64_t pk = __hip_atomic_load(&src0[d4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            rh += p2p_mix_u64(pk, (uint32_t) d4);
        }
        rh = p2p_wave_sum(rh);
        if (lane == 0) wh_sh[wid] = rh;
        __syncthreads();
        uint32_t tot = 0u;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += wh_sh[w];
        if (tot == exp0_sh) break;
        if (tries >= spin_limit) {
            if (t == 0) atomicExch(err, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }

    const uint64_t * src1 = (TP == 3)
        ? (my_scratch + ((int64_t) (slot * TP + peer_r1) * P2P_BF16_MAX_B + b) * hidden_vec)
        : nullptr;
    if constexpr (TP == 3) {
        for (int tries = 0;; ++tries) {
            uint32_t rh = 0u;
            for (int d4 = t; d4 < hidden_vec; d4 += 512) {
                const uint64_t pk = __hip_atomic_load(&src1[d4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                rh += p2p_mix_u64(pk, (uint32_t) d4);
            }
            rh = p2p_wave_sum(rh);
            if (lane == 0) wh_sh[wid] = rh;
            __syncthreads();
            uint32_t tot = 0u;
            #pragma unroll
            for (int w = 0; w < 16; w++) tot += wh_sh[w];
            if (tot == exp1_sh) break;
            if (tries >= spin_limit) {
                if (t == 0) atomicExch(err, 1);
                return;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }

    const float4 * own4 = (const float4 *) (own_in + (int64_t) b * H);
    for (int d4 = t; d4 < hidden_vec; d4 += 512) {
        const float4 own = own4[d4];
        const float4 p0 = bf16_u64_to_f4(__hip_atomic_load(&src0[d4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
        float4 p1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (TP == 3) {
            p1 = bf16_u64_to_f4(__hip_atomic_load(&src1[d4], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
        }
        const float4 sum = p2p_rank_ordered_sum<TP>(my_rank, own, p0, p1);
        if constexpr (HC_INJECT) {
            p2p_write_hc_inject(sum, hidden, inj_logits, b * hidden_vec + d4, hidden_vec);
        } else {
            float4 * h4 = (float4 *) (hidden + (int64_t) b * H);
            h4[d4] = f4_add(h4[d4], sum);
        }
    }
}

__global__ void k_fitq_local_reduce_add(const float * __restrict__ own_in,
                                        const float * __restrict__ residual_in,
                                        float * __restrict__ out, int n_vec) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec) return;
    float4 v = reinterpret_cast<const float4 *>(own_in)[i];
    if (residual_in) v = f4_add(reinterpret_cast<const float4 *>(residual_in)[i], v);
    reinterpret_cast<float4 *>(out)[i] = v;
}

__global__ void k_fitq_local_hc_inject(const float * __restrict__ own_in,
                                       float * __restrict__ hidden,
                                       const float * __restrict__ inj_logits,
                                       int n_vec, int hidden_vec) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec) return;
    const float4 v = reinterpret_cast<const float4 *>(own_in)[i];
    p2p_write_hc_inject(v, hidden, inj_logits, i, hidden_vec);
}

__global__ void k_fitq_f32_to_f16_clamp(const float * __restrict__ src, _Float16 * __restrict__ dst,
                                        int n_vec) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    auto clamp16 = [](float x) -> _Float16 {
        return (_Float16) fminf(fmaxf(x, -65504.0f), 65504.0f);
    };
    _Float16 out4[4] = { clamp16(v.x), clamp16(v.y), clamp16(v.z), clamp16(v.w) };
    uint2 packed;
    memcpy(&packed, out4, 8);
    reinterpret_cast<uint2 *>(dst)[i] = packed;
}

static __device__ __forceinline__ float4 load_f16_4(const _Float16 * p, int i) {
    uint2 packed = reinterpret_cast<const uint2 *>(p)[i];
    _Float16 h[4];
    memcpy(h, &packed, 8);
    return make_float4((float) h[0], (float) h[1], (float) h[2], (float) h[3]);
}

__global__ void k_fitq_sdma_reduce_hc_inject_f16(const float * __restrict__ own_in,
                                                 const _Float16 * __restrict__ peer0_in,
                                                 const _Float16 * __restrict__ peer1_in,
                                                 float * __restrict__ hidden,
                                                 const float * __restrict__ inj_logits,
                                                 int n_vec, int hidden_vec, int tp) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec) return;
    float4 s = f4_add(reinterpret_cast<const float4 *>(own_in)[i], load_f16_4(peer0_in, i));
    if (tp == 3) s = f4_add(s, load_f16_4(peer1_in, i));
    p2p_write_hc_inject(s, hidden, inj_logits, i, hidden_vec);
}

__global__ void k_fitq_sdma_reduce_add_f16(const float * __restrict__ own_in,
                                           const _Float16 * __restrict__ peer0_in,
                                           const _Float16 * __restrict__ peer1_in,
                                           const float * __restrict__ residual_in,
                                           float * __restrict__ out, int n_vec, int tp) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec) return;
    float4 s = f4_add(reinterpret_cast<const float4 *>(own_in)[i], load_f16_4(peer0_in, i));
    if (tp == 3) s = f4_add(s, load_f16_4(peer1_in, i));
    if (residual_in) s = f4_add(s, reinterpret_cast<const float4 *>(residual_in)[i]);
    reinterpret_cast<float4 *>(out)[i] = s;
}

__global__ void k_fitq_moe_group(const int32_t * __restrict__ tok_idx, const int32_t * __restrict__ exp_ids,
                                 int n_pairs, int n_local_experts, int32_t * __restrict__ n_groups,
                                 int32_t * __restrict__ grp_exp, int32_t * __restrict__ grp_cnt,
                                 int32_t * __restrict__ grp_pairs, int32_t * __restrict__ grp_toks,
                                 int32_t * __restrict__ pair_grp) {
    const int t = threadIdx.x;
    __shared__ int g_counter;
    if (t == 0) g_counter = 0;

    if (n_local_experts <= 512) {
        __shared__ int cnt[512];
        __shared__ int base_grp[512];
        __shared__ int fill[512];
        for (int e = t; e < n_local_experts; e += blockDim.x) cnt[e] = 0;
        __syncthreads();

        for (int p = t; p < n_pairs; p += blockDim.x) {
            const int e = exp_ids[p];
            if (e >= 0 && e < n_local_experts) atomicAdd(&cnt[e], 1);
        }
        __syncthreads();

        for (int e = t; e < n_local_experts; e += blockDim.x) {
            const int c = cnt[e];
            fill[e] = 0;
            if (c > 0) {
                const int ng = (c + 15) >> 4;
                const int bg = atomicAdd(&g_counter, ng);
                base_grp[e] = bg;
                for (int k = 0; k < ng; k++) {
                    grp_exp[bg + k] = e;
                    grp_cnt[bg + k] = (k + 1 == ng) ? (c - (k << 4)) : 16;
                }
            }
        }
        __syncthreads();

        for (int p = t; p < n_pairs; p += blockDim.x) {
            const int e = exp_ids[p];
            if (e >= 0 && e < n_local_experts) {
                const int pos = atomicAdd(&fill[e], 1);
                const int g = base_grp[e] + (pos >> 4);
                const int slot = pos & 15;
                grp_pairs[g * 16 + slot] = p;
                grp_toks[g * 16 + slot] = tok_idx[p];
                pair_grp[p] = g;
            }
        }
        __syncthreads();
        if (t == 0) *n_groups = g_counter;
        return;
    }

    __syncthreads();
    for (int e = t; e < n_local_experts; e += blockDim.x) {
        int pairs[16], toks[16], cnt = 0;
        for (int p = 0; p < n_pairs; p++) {
            if (exp_ids[p] == e) {
                pairs[cnt] = p;
                toks[cnt] = tok_idx[p];
                cnt++;
                if (cnt == 16) {
                    const int g = atomicAdd(&g_counter, 1);
                    grp_exp[g] = e;
                    grp_cnt[g] = 16;
                    for (int j = 0; j < 16; j++) {
                        grp_pairs[g * 16 + j] = pairs[j];
                        grp_toks[g * 16 + j] = toks[j];
                        pair_grp[pairs[j]] = g;
                    }
                    cnt = 0;
                }
            }
        }
        if (cnt > 0) {
            const int g = atomicAdd(&g_counter, 1);
            grp_exp[g] = e;
            grp_cnt[g] = cnt;
            for (int j = 0; j < cnt; j++) {
                grp_pairs[g * 16 + j] = pairs[j];
                grp_toks[g * 16 + j] = toks[j];
                pair_grp[pairs[j]] = g;
            }
        }
    }
    __syncthreads();
    if (t == 0) *n_groups = g_counter;
}

template <bool IS_T6, int NW>
static __device__ __forceinline__ void moe_grouped_body(
    const uint32_t * __restrict__ trow,
    float (* __restrict__ sum)[2][16][8],
    uint32_t * __restrict__ slab_base,
    const _Float16 * __restrict__ all_srow, const float * __restrict__ exp_units,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs, float * __restrict__ y,
    int rows, int cols, int e, int tile, int hi, int lo, int b, int cnt,
    int g, const int32_t * __restrict__ grp_pairs) {
    constexpr int W = IS_T6 ? 48 : 32;
    constexpr float CENTRE = IS_T6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    uint32_t * slab = slab_base + wid * (2 * W);

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    if (wid < nb) {
        const uint32_t * src = trow + (2 * wid) * W;
        p0 = src[lane];
        p1 = src[32 + lane];
        if constexpr (IS_T6) p2 = src[64 + lane];
    }
    for (int blk = wid; blk < nb; blk += NW) {
        slab[lane] = p0;
        slab[32 + lane] = p1;
        if constexpr (IS_T6) slab[64 + lane] = p2;
        const int next_blk = blk + NW;
        if (next_blk < nb) {
            const uint32_t * nsrc = trow + (2 * next_blk) * W;
            p0 = nsrc[lane];
            p1 = nsrc[32 + lane];
            if constexpr (IS_T6) p2 = nsrc[64 + lane];
        }
        asm volatile("s_wait_dscnt 0x0" ::: "memory");

        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < cnt) {
            const int64_t cell = (int64_t) blk * xs + b;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(&slab[0], lo, hi), true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(&slab[W], lo, hi), true, b1, c, false);
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += (float) c[k] * dx;
    }
    if (lo < cnt) {
        #pragma unroll
        for (int k = 0; k < 8; k++) sum[wid][hi][lo][k] = acc[k];
    }
    __syncthreads();
    if (wid == 0 && lo < cnt) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += sum[w][hi][lo][k];
        }
        const float corr = CENTRE * xtot[b];
        v8h sr;
        memcpy(&sr, all_srow + (int64_t) e * rows + tile * 16 + hi * 8, 16);
        const int p = grp_pairs[g * 16 + lo];
        float * ydst = y + (int64_t) p * rows + tile * 16 + hi * 8;
        const float unit = exp_units[e];
        #pragma unroll
        for (int k = 0; k < 8; k++) ydst[k] = (acc[k] - corr) * unit * (float) sr[k];
    }
}

template <int NW>
__global__ void k_fitq_moe_grouped(const uint32_t * __restrict__ all_streams,
                                   const int64_t * __restrict__ exp_word_off,
                                   const uint8_t * __restrict__ exp_is_t6,
                                   const _Float16 * __restrict__ all_srow,
                                   const float * __restrict__ exp_units,
                                   int rows, int cols,
                                   const int32_t * __restrict__ n_groups,
                                   const int32_t * __restrict__ grp_exp,
                                   const int32_t * __restrict__ grp_cnt,
                                   const int32_t * __restrict__ grp_pairs,
                                   const int32_t * __restrict__ grp_toks,
                                   const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                   const float * __restrict__ xtot, int xs, float * __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int tile = blockIdx.x;
    const int e = grp_exp[g];
    const int cnt = grp_cnt[g];
    const int b = (lo < cnt) ? grp_toks[g * 16 + lo] : 0;
    const int nt_c = cols >> 4;
    const uint32_t * trow = all_streams + exp_word_off[e] + (int64_t) tile * nt_c * (exp_is_t6[e] ? 48 : 32);
    __shared__ float sum[NW][2][16][8];
    __shared__ uint32_t slab[NW * 2 * 48];
    if (exp_is_t6[e]) {
        moe_grouped_body<true, NW>(trow, sum, slab, all_srow, exp_units, xq, xd, xtot, xs, y,
                                   rows, cols, e, tile, hi, lo, b, cnt, g, grp_pairs);
    } else {
        moe_grouped_body<false, NW>(trow, sum, slab, all_srow, exp_units, xq, xd, xtot, xs, y,
                                    rows, cols, e, tile, hi, lo, b, cnt, g, grp_pairs);
    }
}

// The gate_up GEMM and the swiglu/hadamard/quant epilogue in one launch, gated on the whole grid
// fitting resident. Every tile block of a group writes its 16-row slice of `y` for each pair and
// bumps that pair's arrival counter; once a block has finished all its groups it takes one pair
// (block id = pair id), waits for the pair's counter to reach the tile count, runs the swiglu and
// clears the counter. No block waits on an undispatched peer, so the residency gate keeps the
// spin safe, and a group's pairs run in parallel rather than back to back in one block.

__global__ void k_fitq_moe_grouped_gu_swiglu(
    const uint32_t * __restrict__ all_streams,
    const int64_t * __restrict__ exp_word_off,
    const uint8_t * __restrict__ exp_is_t6,
    const _Float16 * __restrict__ all_srow,
    const float * __restrict__ exp_units,
    int rows, int cols,
    const int32_t * __restrict__ n_groups,
    const int32_t * __restrict__ grp_exp,
    const int32_t * __restrict__ grp_cnt,
    const int32_t * __restrict__ grp_pairs,
    const int32_t * __restrict__ grp_toks,
    const int8_t * __restrict__ xq_in, const float * __restrict__ xd_in,
    const float * __restrict__ xtot_in, int xs, float * __restrict__ y,
    const uint32_t * __restrict__ gu_out_signs, const uint32_t * __restrict__ down_in_signs,
    const int32_t * __restrict__ exp_ids, int n_pairs,
    int8_t * __restrict__ xq_out, float * __restrict__ xd_out, float * __restrict__ xtot_out,
    int inter_local, int down_rot_in, uint32_t * __restrict__ pair_done, int spin_limit,
    int * err, int grid_rows) {
    if ((int) blockIdx.y >= grid_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int tile = blockIdx.x;
    const int nt_c = cols >> 4;
    const int n_tiles = rows >> 4;
    const int ng = *n_groups;
    extern __shared__ float smem[];
    float (* sum)[2][16][8] = (float (*)[2][16][8]) smem;
    uint32_t * slab = (uint32_t *) (smem + 4 * 2 * 16 * 8);
    for (int g = blockIdx.y; g < ng; g += grid_rows) {
        const int e = grp_exp[g];
        const int cnt = grp_cnt[g];
        const int b = (lo < cnt) ? grp_toks[g * 16 + lo] : 0;
        const uint32_t * trow = all_streams + exp_word_off[e] + (int64_t) tile * nt_c * (exp_is_t6[e] ? 48 : 32);
        if (exp_is_t6[e]) {
            moe_grouped_body<true, 4>(trow, sum, slab, all_srow, exp_units, xq_in, xd_in, xtot_in,
                                      xs, y, rows, cols, e, tile, hi, lo, b, cnt, g, grp_pairs);
        } else {
            moe_grouped_body<false, 4>(trow, sum, slab, all_srow, exp_units, xq_in, xd_in, xtot_in,
                                       xs, y, rows, cols, e, tile, hi, lo, b, cnt, g, grp_pairs);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            for (int j = 0; j < cnt; j++) {
                const int p = grp_pairs[g * 16 + j];
                atomicAdd(&pair_done[p * MOE_PAIR_DONE_STRIDE], 1u);
            }
        }
    }
    const int total = grid_rows * n_tiles;
    for (int p = (int) blockIdx.y * n_tiles + tile; p < n_pairs; p += total) {
        const int e = exp_ids[p];
        if (e < 0) continue;
        if (tid == 0) {
            int spins = 0;
            for (;;) {
                const uint32_t got = __hip_atomic_load(&pair_done[p * MOE_PAIR_DONE_STRIDE],
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((int32_t) (got - (uint32_t) n_tiles) >= 0) break;
                if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        moe_swiglu_had_quant_body(y, gu_out_signs, down_in_signs, e, p, xq_out, xd_out, xtot_out,
                                  xs, inter_local, down_rot_in, smem, smem + 2 * inter_local, 128);
        if (tid == 0) pair_done[p * MOE_PAIR_DONE_STRIDE] = 0u;
    }
}

template <bool IS_T6>
static __device__ __forceinline__ void moe_grouped_k256_body(
    const uint32_t * __restrict__ streams, uint32_t * __restrict__ slab_base,
    const _Float16 * __restrict__ all_srow, const float * __restrict__ exp_units,
    const int8_t * __restrict__ xq, const float * __restrict__ xd,
    const float * __restrict__ xtot, int xs,
    float * __restrict__ y, int rows, int e, int tile, int hi, int lo, int p, int cnt) {
    constexpr int W = IS_T6 ? 48 : 32;
    constexpr float CENTRE = IS_T6 ? (28800.0f / 256.0f) : (7296.0f / 256.0f);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t * tbase = streams + (int64_t) tile * 16 * W;
    uint32_t * slab = slab_base + wid * (2 * W);

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t p0 = tbase[lane];
    uint32_t p1 = tbase[32 + lane];
    uint32_t p2 = IS_T6 ? tbase[64 + lane] : 0u;
    #pragma unroll 1
    for (int blk = 0; blk < 8; blk++) {
        slab[lane] = p0;
        slab[32 + lane] = p1;
        if constexpr (IS_T6) slab[64 + lane] = p2;
        if (blk + 1 < 8) {
            const uint32_t * nsrc = tbase + (2 * (blk + 1)) * W;
            p0 = nsrc[lane];
            p1 = nsrc[32 + lane];
            if constexpr (IS_T6) p2 = nsrc[64 + lane];
        }
        asm volatile("s_wait_dscnt 0x0" ::: "memory");

        const int64_t cell = (int64_t) blk * xs + p;
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < cnt) {
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(&slab[0], lo, hi), true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, decode_fitq_tile_lane<IS_T6>(&slab[W], lo, hi), true, b1, c, false);
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += (float) c[k] * dx;
    }
    if (lo < cnt) {
        const float corr = CENTRE * xtot[p];
        v8h sr;
        memcpy(&sr, all_srow + (int64_t) e * rows + tile * 16 + hi * 8, 16);
        float * ydst = y + (int64_t) p * rows + tile * 16 + hi * 8;
        const float unit = exp_units[e];
        #pragma unroll
        for (int k = 0; k < 8; k++) ydst[k] = (acc[k] - corr) * unit * (float) sr[k];
    }
}

// The routed MoE back half -- gate_up GEMM, swiglu/hadamard/quant, down GEMM and the top-8
// unrotate/weight/sum reduce -- in one launch, gated on the whole persistent grid fitting resident.
// Blocks persist over the expert groups for both grouped GEMMs, and over pairs and (token,
// 128-row block) items for the two epilogues. Every handoff is a release counter whose consumers
// are already-running blocks: gu tile -> pair, swiglu -> group, down tile -> pair, reduce -> token.
// A grid that exactly fills the machine runs ~65% slower on gfx1201, so a spare no-op row is
// always launched. Shared memory is one region carved per phase; the phases of a block never
// overlap because each one ends with a barrier.
__global__ void k_fitq_moe_back_half(
    const uint32_t * __restrict__ gu_streams,
    const int64_t * __restrict__ gu_word_off,
    const uint8_t * __restrict__ gu_is_t6,
    const _Float16 * __restrict__ gu_srow,
    const float * __restrict__ gu_units,
    int rows, int cols,
    const int32_t * __restrict__ n_groups,
    const int32_t * __restrict__ grp_exp,
    const int32_t * __restrict__ grp_cnt,
    const int32_t * __restrict__ grp_pairs,
    const int32_t * __restrict__ grp_toks,
    const int8_t * __restrict__ xq_in, const float * __restrict__ xd_in,
    const float * __restrict__ xtot_in, int xs, float * __restrict__ gu_y,
    const uint32_t * __restrict__ gu_out_signs, const uint32_t * __restrict__ down_in_signs,
    const int32_t * __restrict__ exp_ids, int n_pairs,
    int8_t * __restrict__ xq_act, float * __restrict__ xd_act, float * __restrict__ xtot_act,
    int inter_local, int down_rot_in,
    const uint32_t * __restrict__ dn_streams,
    const int64_t * __restrict__ dn_word_off,
    const uint8_t * __restrict__ dn_is_t6,
    const _Float16 * __restrict__ dn_srow,
    const float * __restrict__ dn_units, float * __restrict__ dn_y,
    const uint32_t * __restrict__ down_out_signs, const float * __restrict__ exp_weights,
    float * __restrict__ mlp_out, int hidden, int b,
    uint32_t * __restrict__ pair_gu_done, const int32_t * __restrict__ pair_grp,
    uint32_t * __restrict__ grp_sw_done, uint32_t * __restrict__ grp_sw_ack,
    uint32_t * __restrict__ pair_dn_done, uint32_t * __restrict__ tok_dn_ack,
    const uint8_t * __restrict__ sh_gate_u8, const _Float16 * __restrict__ sh_gate_srow,
    const uint8_t * __restrict__ sh_up_u8, const _Float16 * __restrict__ sh_up_srow,
    const uint16_t * __restrict__ sh_w_gsc, const float * __restrict__ x_raw,
    float * __restrict__ sh_act, float * __restrict__ sh_gsc, int sh_local,
    int spin_limit, int * err, int grid_rows) {
    if ((int) blockIdx.y >= grid_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int hi = lane >> 4, lo = lane & 15;
    const int tile = blockIdx.x;
    const int nt_c = cols >> 4;
    const int n_tiles = rows >> 4;
    const int n_dn_tiles = (hidden >> 4) >> 2;
    const int n_hb = hidden >> 7;
    const int ng = *n_groups;
    extern __shared__ float smem[];
    float (* sum)[2][16][8] = (float (*)[2][16][8]) smem;
    uint32_t * slab = (uint32_t *) (smem + 4 * 2 * 16 * 8);

    for (int g = blockIdx.y; g < ng; g += grid_rows) {
        const int e = grp_exp[g];
        const int cnt = grp_cnt[g];
        const int bt = (lo < cnt) ? grp_toks[g * 16 + lo] : 0;
        const uint32_t * trow = gu_streams + gu_word_off[e] +
                                (int64_t) tile * nt_c * (gu_is_t6[e] ? 48 : 32);
        if (gu_is_t6[e]) {
            moe_grouped_body<true, 4>(trow, sum, slab, gu_srow, gu_units, xq_in, xd_in, xtot_in,
                                      xs, gu_y, rows, cols, e, tile, hi, lo, bt, cnt, g, grp_pairs);
        } else {
            moe_grouped_body<false, 4>(trow, sum, slab, gu_srow, gu_units, xq_in, xd_in, xtot_in,
                                       xs, gu_y, rows, cols, e, tile, hi, lo, bt, cnt, g, grp_pairs);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            for (int j = 0; j < cnt; j++) {
                const int p = grp_pairs[g * 16 + j];
                atomicAdd(&pair_gu_done[p * MOE_PAIR_DONE_STRIDE], 1u);
            }
        }
    }

    const int total = grid_rows * n_tiles;
    const int bid = (int) blockIdx.y * n_tiles + tile;
    const int sh_nx = ((sh_local + 3) >> 2) + 1;
    const int sh_items = sh_local > 0 ? sh_nx * ((b + 3) >> 2) : 0;
    for (int item = bid; item < sh_items; item += total) {
        const int bx = item % sh_nx;
        const int by = item / sh_nx;
        shared_gate_up_plain8_sdot4_body<4>(sh_gate_u8, sh_gate_srow, sh_up_u8, sh_up_srow,
                                            sh_w_gsc, x_raw, xq_in, xd_in, xs, sh_act, sh_gsc,
                                            sh_local, cols, b, bx, by);
    }
    for (int p = bid; p < n_pairs; p += total) {
        const int e = exp_ids[p];
        if (e < 0) continue;
        if (tid == 0) {
            int spins = 0;
            for (;;) {
                const uint32_t got = __hip_atomic_load(&pair_gu_done[p * MOE_PAIR_DONE_STRIDE],
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((int32_t) (got - (uint32_t) n_tiles) >= 0) break;
                if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        moe_swiglu_had_quant_body(gu_y, gu_out_signs, down_in_signs, e, p, xq_act, xd_act, xtot_act,
                                  xs, inter_local, down_rot_in, smem, smem + 2 * inter_local, 128);
        if (tid == 0) {
            __threadfence();
            atomicAdd(&grp_sw_done[pair_grp[p] * MOE_PAIR_DONE_STRIDE], 1u);
            pair_gu_done[p * MOE_PAIR_DONE_STRIDE] = 0u;
        }
    }

    for (int g = blockIdx.y; g < ng; g += grid_rows) {
        const int e = grp_exp[g];
        const int cnt = grp_cnt[g];
        if (tid == 0) {
            int spins = 0;
            for (;;) {
                const uint32_t got = __hip_atomic_load(&grp_sw_done[g * MOE_PAIR_DONE_STRIDE],
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((int32_t) (got - (uint32_t) cnt) >= 0) break;
                if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        const int p = (lo < cnt) ? grp_pairs[g * 16 + lo] : 0;
        const uint32_t * drow = dn_streams + dn_word_off[e];
        const int tile_dn = tile * 4 + (tid >> 5);
        if (dn_is_t6[e]) {
            moe_grouped_k256_body<true>(drow, slab, dn_srow, dn_units, xq_act, xd_act, xtot_act, xs,
                                        dn_y, hidden, e, tile_dn, hi, lo, p, cnt);
        } else {
            moe_grouped_k256_body<false>(drow, slab, dn_srow, dn_units, xq_act, xd_act, xtot_act, xs,
                                         dn_y, hidden, e, tile_dn, hi, lo, p, cnt);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            for (int j = 0; j < cnt; j++) {
                const int pj = grp_pairs[g * 16 + j];
                atomicAdd(&pair_dn_done[pj * MOE_PAIR_DONE_STRIDE], 1u);
            }
            const uint32_t ack = atomicAdd(&grp_sw_ack[g * MOE_PAIR_DONE_STRIDE], 1u) + 1u;
            if (ack == (uint32_t) n_tiles) {
                grp_sw_ack[g * MOE_PAIR_DONE_STRIDE] = 0u;
                grp_sw_done[g * MOE_PAIR_DONE_STRIDE] = 0u;
            }
        }
    }

    float (* rsh)[128] = (float (*)[128]) smem;
    for (int item = bid; item < b * n_hb; item += total) {
        const int tok = item / n_hb;
        const int hb = item - tok * n_hb;
        if (tid == 0) {
            for (int t = 0; t < 8; t++) {
                const int p = tok * 8 + t;
                if (exp_ids[p] < 0) continue;
                int spins = 0;
                for (;;) {
                    const uint32_t got = __hip_atomic_load(&pair_dn_done[p * MOE_PAIR_DONE_STRIDE],
                                                           __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((int32_t) (got - (uint32_t) n_dn_tiles) >= 0) break;
                    if (++spins >= spin_limit) { atomicExch(err, 1); break; }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        __syncthreads();
        moe_down_unrot_reduce_k8_body(dn_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden,
                                      tok, hb, rsh, 128);
        if (tid == 0) {
            const uint32_t ack = atomicAdd(&tok_dn_ack[tok * MOE_PAIR_DONE_STRIDE], 1u) + 1u;
            if (ack == (uint32_t) n_hb) {
                tok_dn_ack[tok * MOE_PAIR_DONE_STRIDE] = 0u;
                for (int t = 0; t < 8; t++) {
                    pair_dn_done[(tok * 8 + t) * MOE_PAIR_DONE_STRIDE] = 0u;
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 16) void k_fitq_moe_grouped_k256(const uint32_t * __restrict__ all_streams,
                                        const int64_t * __restrict__ exp_word_off,
                                        const uint8_t * __restrict__ exp_is_t6,
                                        const _Float16 * __restrict__ all_srow,
                                        const float * __restrict__ exp_units,
                                        int rows,
                                        const int32_t * __restrict__ n_groups,
                                        const int32_t * __restrict__ grp_exp,
                                        const int32_t * __restrict__ grp_cnt,
                                        const int32_t * __restrict__ grp_pairs,
                                        const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                        const float * __restrict__ xtot, int xs, float * __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + wid;
    if (tile * 16 >= rows) return;
    const int hi = lane >> 4, lo = lane & 15;
    const int e = grp_exp[g];
    const int cnt = grp_cnt[g];
    const int p = (lo < cnt) ? grp_pairs[g * 16 + lo] : 0;
    const uint32_t * streams = all_streams + exp_word_off[e];
    __shared__ uint32_t slab[4 * 2 * 48];
    if (exp_is_t6[e]) {
        moe_grouped_k256_body<true>(streams, slab, all_srow, exp_units, xq, xd, xtot, xs, y, rows, e, tile, hi, lo, p, cnt);
    } else {
        moe_grouped_k256_body<false>(streams, slab, all_srow, exp_units, xq, xd, xtot, xs, y, rows, e, tile, hi, lo, p, cnt);
    }
}

__global__ void k_df2_cat5(const float * __restrict__ taps, int tap_stride_rows, float * __restrict__ out) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    const int p = c / 2048;
    const int h = c - p * 2048;
    out[(int64_t) r * 10240 + c] = taps[((int64_t) p * tap_stride_rows + r) * 2048 + h];
}

__global__ void k_df2_rms(const float * __restrict__ x, const uint16_t * __restrict__ gain,
                          float * __restrict__ out, int D, float eps) {
    const int r = blockIdx.x, t = threadIdx.x;
    const float * xr = x + (int64_t) r * D;
    float ss = 0.0f;
    for (int i = t; i < D; i += 256) ss += xr[i] * xr[i];
    ss = fsum_wave(ss);
    __shared__ float sh[8], rs_s;
    if ((t & 31) == 0) sh[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += sh[i];
        rs_s = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float rs = rs_s;
    float * od = out + (int64_t) r * D;
    for (int i = t; i < D; i += 256) od[i] = xr[i] * rs * bf16_to_f32(gain[i]);
}

static __device__ const double DF2_ROPE_INV_FREQ[64] = {
    1.0000000000000000e+00, 7.7736503023877586e-01, 6.0429639023813278e-01, 4.6975888168908781e-01,
    3.6517412725483771e-01, 2.8387359647587544e-01, 2.2067340690845898e-01, 1.7154378962655213e-01,
    1.3335214321633240e-01, 1.0366329284376979e-01, 8.0584218776148195e-02, 6.2643353665688547e-02,
    4.8696752516586307e-02, 3.7855152492587091e-02, 2.9427271762092818e-02, 2.2875731995620208e-02,
    1.7782794100389229e-02, 1.3823722273578823e-02, 1.0746078283213176e-02, 8.3536254695782545e-03,
    6.4938163157621128e-03, 5.0480657166674709e-03, 3.9241897584845362e-03, 3.0505278902670233e-03,
    2.3713737056616554e-03, 1.8434229922091939e-03, 1.4330125702369627e-03, 1.1139738599948024e-03,
    8.6596432336006535e-04, 6.7317038241449830e-04, 5.2329911468149469e-04, 4.0679443211697960e-04,
    3.1622776601683794e-04, 2.4582440689052126e-04, 1.9109529749704406e-04, 1.4855080168903862e-04,
    1.1547819846894583e-04, 8.9768713244731424e-05, 6.9783058485986642e-05, 5.4246909370113283e-05,
    4.2169650342858224e-05, 3.2781211513934586e-05, 2.5482967479793462e-05, 1.9809567785190856e-05,
    1.5399265260594921e-05, 1.1970850305152010e-05, 9.3057204092969897e-06, 7.2339416273667473e-06,
    5.6234132519034912e-06, 4.3714448131630517e-06, 3.3982083289425590e-06, 2.6416483226455264e-06,
    2.0535250264571461e-06, 1.5963385447119062e-06, 1.2409377607517195e-06, 9.6466161991119913e-07,
    7.4989420933245585e-07, 5.8294153471360737e-07, 4.5315836376008180e-07, 3.5226946514730966e-07,
    2.7384196342643612e-07, 2.1287516617963739e-07, 1.6548170999431815e-07, 1.2863969449716058e-07,
};

__global__ void k_df2_hnr(float * __restrict__ x, int ld, const uint16_t * __restrict__ gain,
                          const int32_t * __restrict__ pos0_ptr, float eps) {
    const int pos0 = *pos0_ptr;
    const int row = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
    float * p = x + (int64_t) row * ld + h * 128;
    const float v1 = p[j], v2 = p[j + 64];
    float s = fsum_wave(v1 * v1 + v2 * v2);
    __shared__ float sh[2];
    if ((j & 31) == 0) sh[j >> 5] = s;
    __syncthreads();
    const float rs = rsqrtf((sh[0] + sh[1]) * (1.0f / 128.0f) + eps);
    const float y1 = v1 * rs * bf16_to_f32(gain[j]);
    const float y2 = v2 * rs * bf16_to_f32(gain[j + 64]);
    const float ang = (float) ((double) (pos0 + row) * DF2_ROPE_INV_FREQ[j]);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p[j]      = y1 * cs - y2 * sn;
    p[j + 64] = y2 * cs + y1 * sn;
}

__global__ void k_df2_qk_hnr(float * __restrict__ q, float * __restrict__ k,
                             const uint16_t * __restrict__ q_gain, const uint16_t * __restrict__ k_gain,
                             int hq, int hkv, const int32_t * __restrict__ pos0_ptr, float eps) {
    const int pos0 = *pos0_ptr;
    const int row = blockIdx.x, hb = blockIdx.y, j = threadIdx.x;
    const bool is_q = hb < hq;
    const int h = is_q ? hb : (hb - hq);
    float * p = is_q ? (q + (int64_t) row * (hq * 128) + h * 128)
                     : (k + (int64_t) row * (hkv * 128) + h * 128);
    const uint16_t * gain = is_q ? q_gain : k_gain;
    const float v1 = p[j], v2 = p[j + 64];
    float s = fsum_wave(v1 * v1 + v2 * v2);
    __shared__ float sh[2];
    if ((j & 31) == 0) sh[j >> 5] = s;
    __syncthreads();
    const float rs = rsqrtf((sh[0] + sh[1]) * (1.0f / 128.0f) + eps);
    const float y1 = v1 * rs * bf16_to_f32(gain[j]);
    const float y2 = v2 * rs * bf16_to_f32(gain[j + 64]);
    const float ang = (float) ((double) (pos0 + row) * DF2_ROPE_INV_FREQ[j]);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p[j]      = y1 * cs - y2 * sn;
    p[j + 64] = y2 * cs + y1 * sn;
}

__global__ void k_df2_ring_write(const float * __restrict__ src, _Float16 * __restrict__ ring,
                                 int kv_dim, const int32_t * __restrict__ pos0_ptr) {
    const int pos0 = *pos0_ptr;
    const int r = blockIdx.x, c = threadIdx.x;
    if (c >= kv_dim) return;
    const int slot = (pos0 + r) & 2047;
    ring[(int64_t) slot * kv_dim + c] = (_Float16) src[(int64_t) r * kv_dim + c];
}

__global__ void k_df2_embed_block(const uint8_t * __restrict__ u8_w, const _Float16 * __restrict__ scale,
                                  const int32_t * __restrict__ anchor_id_ptr, int mask_id, float * __restrict__ out) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    const int r = blockIdx.y;
    const int tok = (r == 0) ? *anchor_id_ptr : mask_id;
    const float sc = (float) scale[tok];
    out[(int64_t) r * 2048 + d] = ((float) u8_w[(int64_t) tok * 2048 + d] - 128.0f) * sc;
}

__global__ void k_df2_conv(const float * __restrict__ x, const float * __restrict__ cf,
                           const uint16_t * __restrict__ base, int side, float * __restrict__ out, int acc) {
    const int t = blockIdx.x;
    const int h = blockIdx.y * 256 + threadIdx.x;
    const int g = h >> 4;
    const float * c = cf + (int64_t) t * 512 + side * 256;
    const float k0 = bf16_to_f32(base[(side * 2 + 0) * 2048 + h]) + c[g];
    float v = k0 * x[(int64_t) t * 2048 + h];
    if (t >= 1) {
        const float k1 = bf16_to_f32(base[(side * 2 + 1) * 2048 + h]) + c[128 + g];
        v += k1 * x[(int64_t) (t - 1) * 2048 + h];
    }
    float * o = out + (int64_t) t * 2048 + h;
    *o = acc ? (*o + v) : v;
}

template <int N_OUT>
__global__ void k_df2_conv_quant(const float * __restrict__ x, const float * __restrict__ cf,
                                 const uint16_t * __restrict__ base_w,
                                 const uint32_t * __restrict__ s0, int8_t * __restrict__ xq0,
                                 float * __restrict__ xd0, float * __restrict__ xtot0,
                                 const uint32_t * __restrict__ s1, int8_t * __restrict__ xq1,
                                 float * __restrict__ xd1, float * __restrict__ xtot1,
                                 const uint32_t * __restrict__ s2, int8_t * __restrict__ xq2,
                                 float * __restrict__ xd2, float * __restrict__ xtot2,
                                 int xs) {
    const int t = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int seg_base = wid * 128;
    const int h0 = seg_base + lane * 4;
    const int g = h0 >> 4;
    const float * c = cf + (int64_t) t * 512;
    const float c0 = c[g];
    const uint2 b0 = *(const uint2 *) (base_w + h0);
    const float4 xt = *(const float4 *) (x + (int64_t) t * 2048 + h0);
    float v0 = (bf16_to_f32((uint16_t) (b0.x & 0xFFFFu)) + c0) * xt.x;
    float v1 = (bf16_to_f32((uint16_t) (b0.x >> 16)) + c0) * xt.y;
    float v2 = (bf16_to_f32((uint16_t) (b0.y & 0xFFFFu)) + c0) * xt.z;
    float v3 = (bf16_to_f32((uint16_t) (b0.y >> 16)) + c0) * xt.w;
    if (t >= 1) {
        const float c1 = c[128 + g];
        const uint2 b1 = *(const uint2 *) (base_w + 2048 + h0);
        const float4 xp = *(const float4 *) (x + (int64_t) (t - 1) * 2048 + h0);
        v0 += (bf16_to_f32((uint16_t) (b1.x & 0xFFFFu)) + c1) * xp.x;
        v1 += (bf16_to_f32((uint16_t) (b1.x >> 16)) + c1) * xp.y;
        v2 += (bf16_to_f32((uint16_t) (b1.y & 0xFFFFu)) + c1) * xp.z;
        v3 += (bf16_to_f32((uint16_t) (b1.y >> 16)) + c1) * xp.w;
    }

    __shared__ float wtot[N_OUT][16];
    const float w0 = wave_had128_quant_store(v0, v1, v2, v3, s0, seg_base, t, xs, xq0, xd0, lane);
    const float w1 = wave_had128_quant_store(v0, v1, v2, v3, s1, seg_base, t, xs, xq1, xd1, lane);
    float w2 = 0.0f;
    if constexpr (N_OUT == 3) {
        w2 = wave_had128_quant_store(v0, v1, v2, v3, s2, seg_base, t, xs, xq2, xd2, lane);
    }
    if (lane == 0) {
        wtot[0][wid] = w0;
        wtot[1][wid] = w1;
        if constexpr (N_OUT == 3) wtot[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x < N_OUT) {
        const int s = threadIdx.x;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += wtot[s][w];
        if (s == 0) xtot0[t] = tot;
        else if (s == 1) xtot1[t] = tot;
        else if constexpr (N_OUT == 3) xtot2[t] = tot;
    }
}

__global__ void k_df2_qkv_packed(
    const uint32_t * __restrict__ q_st, const _Float16 * __restrict__ q_sr, float q_unit,
    const int8_t * __restrict__ q_xq, const float * __restrict__ q_xd, const float * __restrict__ q_xtot,
    float * __restrict__ q_out, int q_rows,
    const uint32_t * __restrict__ k_st, const _Float16 * __restrict__ k_sr, float k_unit,
    const int8_t * __restrict__ k_xq, const float * __restrict__ k_xd, const float * __restrict__ k_xtot,
    float * __restrict__ k_out, int kv_rows,
    const uint32_t * __restrict__ v_st, const _Float16 * __restrict__ v_sr, float v_unit,
    const int8_t * __restrict__ v_xq, const float * __restrict__ v_xd, const float * __restrict__ v_xtot,
    float * __restrict__ v_out, int xs, int row_base) {
    constexpr int NW = 8;
    constexpr int W = 48;
    constexpr float CENTRE = 28800.0f / 256.0f;
    const int q_tiles = q_rows >> 4;
    const int kv_tiles = kv_rows >> 4;
    const int bid = (int) blockIdx.y;

    const uint32_t * streams;
    const _Float16 * s_row;
    float unit;
    const int8_t * xq;
    const float * xd;
    const float * xtot;
    float * y;
    int y_stride;
    int64_t tr;
    int row_off = 0;
    if (bid < q_tiles) {
        streams = q_st; s_row = q_sr; unit = q_unit; xq = q_xq; xd = q_xd; xtot = q_xtot;
        y = q_out; y_stride = q_rows; tr = bid;
        row_off = row_base * q_rows;
    } else if (bid < q_tiles + kv_tiles) {
        streams = k_st; s_row = k_sr; unit = k_unit; xq = k_xq; xd = k_xd; xtot = k_xtot;
        y = k_out; y_stride = kv_rows; tr = bid - q_tiles;
        row_off = row_base * kv_rows;
    } else {
        streams = v_st; s_row = v_sr; unit = v_unit; xq = v_xq; xd = v_xd; xtot = v_xtot;
        y = v_out; y_stride = kv_rows; tr = bid - q_tiles - kv_tiles;
        row_off = row_base * kv_rows;
    }

    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const uint32_t * trow = streams + tr * (int64_t) (2048 / 16) * W;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < 64; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane<true>(trow + (2 * blk) * W, lo, hi);
        const v2i a1 = decode_fitq_tile_lane<true>(trow + (2 * blk + 1) * W, lo, hi);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < 8) {
            const int64_t cell = (int64_t) blk * xs + row_base + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    __shared__ float sum[NW][2][8][8];
    if (lo < 8) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < 8) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        const float corr = CENTRE * xtot[row_base + lo];
        v8h sr;
        memcpy(&sr, s_row + tr * 16 + hi * 8, 16);
        float * ydst = y + (int64_t) row_off + (int64_t) lo * y_stride + tr * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = (acc[e] - corr) * unit * (float) sr[e];
    }
}

__global__ void k_df2_gu_packed(
    const uint32_t * __restrict__ g_st, const _Float16 * __restrict__ g_sr, float g_unit,
    const int8_t * __restrict__ g_xq, const float * __restrict__ g_xd, const float * __restrict__ g_xtot,
    float * __restrict__ g_out,
    const uint32_t * __restrict__ u_st, const _Float16 * __restrict__ u_sr, float u_unit,
    const int8_t * __restrict__ u_xq, const float * __restrict__ u_xd, const float * __restrict__ u_xtot,
    float * __restrict__ u_out, int ff_local, int xs, int row_base) {
    constexpr int NW = 8;
    constexpr int W = 48;
    constexpr float CENTRE = 28800.0f / 256.0f;
    const int ff_tiles = ff_local >> 4;
    const int bid = (int) blockIdx.y;
    const bool is_g = bid < ff_tiles;

    const uint32_t * streams = is_g ? g_st : u_st;
    const _Float16 * s_row = is_g ? g_sr : u_sr;
    const float unit = is_g ? g_unit : u_unit;
    const int8_t * xq = is_g ? g_xq : u_xq;
    const float * xd = is_g ? g_xd : u_xd;
    const float * xtot = is_g ? g_xtot : u_xtot;
    float * y = is_g ? g_out : u_out;
    const int64_t tr = is_g ? bid : (bid - ff_tiles);
    const int64_t row_off = (int64_t) row_base * ff_local;

    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const uint32_t * trow = streams + tr * (int64_t) (2048 / 16) * W;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < 64; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane<true>(trow + (2 * blk) * W, lo, hi);
        const v2i a1 = decode_fitq_tile_lane<true>(trow + (2 * blk + 1) * W, lo, hi);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < 8) {
            const int64_t cell = (int64_t) blk * xs + row_base + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    __shared__ float sum[NW][2][8][8];
    if (lo < 8) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < 8) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        const float corr = CENTRE * xtot[row_base + lo];
        v8h sr;
        memcpy(&sr, s_row + tr * 16 + hi * 8, 16);
        float * ydst = y + row_off + (int64_t) lo * ff_local + tr * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = (acc[e] - corr) * unit * (float) sr[e];
    }
}

/// Container v2 twin of `k_df2_qkv_packed`: per-matrix fq code, FP32 row scales and the
/// input-major tile layout (`streams[(2*blk) * ntr + tr] * code.w`).
__global__ void k_df2_qkv_packed_v2(
    const uint32_t * __restrict__ q_st, const float * __restrict__ q_sr, float q_unit, int q_code,
    const int8_t * __restrict__ q_xq, const float * __restrict__ q_xd, const float * __restrict__ q_xtot,
    float * __restrict__ q_out, int q_rows,
    const uint32_t * __restrict__ k_st, const float * __restrict__ k_sr, float k_unit, int k_code,
    const int8_t * __restrict__ k_xq, const float * __restrict__ k_xd, const float * __restrict__ k_xtot,
    float * __restrict__ k_out, int kv_rows,
    const uint32_t * __restrict__ v_st, const float * __restrict__ v_sr, float v_unit, int v_code,
    const int8_t * __restrict__ v_xq, const float * __restrict__ v_xd, const float * __restrict__ v_xtot,
    float * __restrict__ v_out, int xs, int row_base) {
    constexpr int NW = 8;
    const int q_tiles = q_rows >> 4;
    const int kv_tiles = kv_rows >> 4;
    const int bid = (int) blockIdx.y;

    const uint32_t * streams;
    const float * s_row;
    float unit;
    int code_id;
    const int8_t * xq;
    const float * xd;
    const float * xtot;
    float * y;
    int y_stride;
    int rows;
    int64_t tr;
    if (bid < q_tiles) {
        streams = q_st; s_row = q_sr; unit = q_unit; code_id = q_code;
        xq = q_xq; xd = q_xd; xtot = q_xtot; y = q_out; y_stride = q_rows; rows = q_rows; tr = bid;
    } else if (bid < q_tiles + kv_tiles) {
        streams = k_st; s_row = k_sr; unit = k_unit; code_id = k_code;
        xq = k_xq; xd = k_xd; xtot = k_xtot; y = k_out; y_stride = kv_rows; rows = kv_rows;
        tr = bid - q_tiles;
    } else {
        streams = v_st; s_row = v_sr; unit = v_unit; code_id = v_code;
        xq = v_xq; xd = v_xd; xtot = v_xtot; y = v_out; y_stride = kv_rows; rows = kv_rows;
        tr = bid - q_tiles - kv_tiles;
    }
    const FqCode & code = fq_code(code_id);
    const int ntr = rows >> 4;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;
    const int64_t row_off = (int64_t) row_base * rows;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < 64; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane_code(
            streams + ((int64_t) (2 * blk) * ntr + tr) * code.w, lo, hi, code);
        const v2i a1 = decode_fitq_tile_lane_code(
            streams + ((int64_t) (2 * blk + 1) * ntr + tr) * code.w, lo, hi, code);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < 8) {
            const int64_t cell = (int64_t) blk * xs + row_base + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    __shared__ float sum[NW][2][8][8];
    if (lo < 8) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < 8) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        const float corr = code.centre * xtot[row_base + lo];
        float sr[8];
        memcpy(sr, s_row + tr * 16 + hi * 8, 32);
        float * ydst = y + row_off + (int64_t) lo * y_stride + tr * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = (acc[e] - corr) * unit * sr[e];
    }
}

/// Container v2 twin of `k_df2_gu_packed`.
__global__ void k_df2_gu_packed_v2(
    const uint32_t * __restrict__ g_st, const float * __restrict__ g_sr, float g_unit, int g_code,
    const int8_t * __restrict__ g_xq, const float * __restrict__ g_xd, const float * __restrict__ g_xtot,
    float * __restrict__ g_out,
    const uint32_t * __restrict__ u_st, const float * __restrict__ u_sr, float u_unit, int u_code,
    const int8_t * __restrict__ u_xq, const float * __restrict__ u_xd, const float * __restrict__ u_xtot,
    float * __restrict__ u_out, int ff_local, int xs, int row_base) {
    constexpr int NW = 8;
    const int ff_tiles = ff_local >> 4;
    const int bid = (int) blockIdx.y;
    const bool is_g = bid < ff_tiles;

    const uint32_t * streams = is_g ? g_st : u_st;
    const float * s_row = is_g ? g_sr : u_sr;
    const float unit = is_g ? g_unit : u_unit;
    const int code_id = is_g ? g_code : u_code;
    const int8_t * xq = is_g ? g_xq : u_xq;
    const float * xd = is_g ? g_xd : u_xd;
    const float * xtot = is_g ? g_xtot : u_xtot;
    float * y = is_g ? g_out : u_out;
    const int64_t tr = is_g ? bid : (bid - ff_tiles);
    const int64_t row_off = (int64_t) row_base * ff_local;

    const FqCode & code = fq_code(code_id);
    const int ntr = ff_tiles;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lo = lane & 15, hi = lane >> 4;

    v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = wid; blk < 64; blk += NW) {
        const v2i a0 = decode_fitq_tile_lane_code(
            streams + ((int64_t) (2 * blk) * ntr + tr) * code.w, lo, hi, code);
        const v2i a1 = decode_fitq_tile_lane_code(
            streams + ((int64_t) (2 * blk + 1) * ntr + tr) * code.w, lo, hi, code);
        v2i b0 = {0, 0}, b1 = {0, 0};
        float dx = 0.0f;
        if (lo < 8) {
            const int64_t cell = (int64_t) blk * xs + row_base + lo;
            dx = xd[cell];
            memcpy(&b0, xq + cell * 32 + hi * 8, 8);
            memcpy(&b1, xq + cell * 32 + 16 + hi * 8, 8);
        }
        v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a1, true, b1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += (float) c[e] * dx;
    }
    __shared__ float sum[NW][2][8][8];
    if (lo < 8) {
        #pragma unroll
        for (int e = 0; e < 8; e++) sum[wid][hi][lo][e] = acc[e];
    }
    __syncthreads();
    if (wid == 0 && lo < 8) {
        for (int w = 1; w < NW; w++) {
            #pragma unroll
            for (int e = 0; e < 8; e++) acc[e] += sum[w][hi][lo][e];
        }
        const float corr = code.centre * xtot[row_base + lo];
        float sr[8];
        memcpy(sr, s_row + tr * 16 + hi * 8, 32);
        float * ydst = y + row_off + (int64_t) lo * ff_local + tr * 16 + hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) ydst[e] = (acc[e] - corr) * unit * sr[e];
    }
}

__global__ void k_df2_swiglu_quant(const float * __restrict__ mg, const float * __restrict__ mu,
                                   const uint32_t * __restrict__ down_sign_in,
                                   int8_t * __restrict__ xq, float * __restrict__ xd,
                                   float * __restrict__ xtot, int ff_local, int xs) {
    const int t = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_groups = ff_local >> 7;
    const float * gr = mg + (int64_t) t * ff_local;
    const float * ur = mu + (int64_t) t * ff_local;

    float wsum = 0.0f;
    for (int g = wid; g < n_groups; g += 16) {
        const int base = g * 128;
        const float4 gv = *(const float4 *) (gr + base + lane * 4);
        const float4 uv = *(const float4 *) (ur + base + lane * 4);
        const float v0 = silu_f(gv.x) * uv.x;
        const float v1 = silu_f(gv.y) * uv.y;
        const float v2 = silu_f(gv.z) * uv.z;
        const float v3 = silu_f(gv.w) * uv.w;
        wsum += wave_had128_quant_store(v0, v1, v2, v3, down_sign_in, base, t, xs, xq, xd, lane);
    }
    __shared__ float wtot[16];
    if (lane == 0) wtot[wid] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += wtot[w];
        xtot[t] = tot;
    }
}

__global__ void k_df2_attn_quant(const float * __restrict__ q, const _Float16 * __restrict__ kr,
                                 const _Float16 * __restrict__ vr, const float * __restrict__ bk,
                                 const float * __restrict__ bv, const uint32_t * __restrict__ o_sign_in,
                                 int8_t * __restrict__ xq, float * __restrict__ xd,
                                 float * __restrict__ xtot, int hq_local, int hkv_local,
                                 int xs, const int32_t * __restrict__ pos0_ptr) {
    const int pos0 = *pos0_ptr;
    const int t = blockIdx.x;
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = h >> 3;
    const int kv_dim = hkv_local * 128;
    const int q_dim = hq_local * 128;
    const int d0 = lane * 4;
    const float4 qv = *(const float4 *) (q + (int64_t) t * q_dim + h * 128 + d0);
    const float sc = 0.08838834764831845f;
    const float q0 = qv.x * sc, q1 = qv.y * sc, q2 = qv.z * sc, q3 = qv.w * sc;

    const int i = pos0 + t;
    const int lo = i > 2047 ? (i - 2047) : 0;
    const int nctx = pos0 - lo;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int j = 0; j < nctx; j++) {
        const int slot = (lo + j) & 2047;
        const _Float16 * kp = kr + (int64_t) slot * kv_dim + kvh * 128 + d0;
        const _Float16 * vp = vr + (int64_t) slot * kv_dim + kvh * 128 + d0;
        const float dot = q0 * (float) kp[0] + q1 * (float) kp[1] + q2 * (float) kp[2] + q3 * (float) kp[3];
        const float s = fsum_wave(dot);
        const float mn = fmaxf(m, s);
        const float al = expf(m - mn), p = expf(s - mn);
        a0 = a0 * al + p * (float) vp[0]; a1 = a1 * al + p * (float) vp[1];
        a2 = a2 * al + p * (float) vp[2]; a3 = a3 * al + p * (float) vp[3];
        l = l * al + p;
        m = mn;
    }
    for (int j = 0; j < 8; j++) {
        const float4 kv = *(const float4 *) (bk + (int64_t) j * kv_dim + kvh * 128 + d0);
        const float4 vv = *(const float4 *) (bv + (int64_t) j * kv_dim + kvh * 128 + d0);
        const float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
        const float s = fsum_wave(dot);
        const float mn = fmaxf(m, s);
        const float al = expf(m - mn), p = expf(s - mn);
        a0 = a0 * al + p * vv.x; a1 = a1 * al + p * vv.y;
        a2 = a2 * al + p * vv.z; a3 = a3 * al + p * vv.w;
        l = l * al + p;
        m = mn;
    }
    const float inv = 1.0f / l;
    const float wsum = wave_had128_quant_store(
        a0 * inv, a1 * inv, a2 * inv, a3 * inv, o_sign_in, h * 128, t, xs, xq, xd, lane);
    __shared__ float wtot[16];
    if (lane == 0) wtot[h] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < hq_local; w++) tot += wtot[w];
        xtot[t] = tot;
    }
}

__global__ __launch_bounds__(32) void k_df2_p2p_allreduce_conv_add(
    const float * __restrict__ own_in,
    const float * __restrict__ cf,
    const uint16_t * __restrict__ base_w,
    float * __restrict__ h_inout,
    uint64_t * __restrict__ my_scratch,
    uint64_t * __restrict__ my_flags,
    uint32_t * __restrict__ seq_ctrs,
    uint64_t * __restrict__ peer_scratch,
    uint64_t * __restrict__ peer_flags,
    int spin_limit,
    int * err) {
    const int blk = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const uint32_t seq = __shfl(lane == 0 ? (atomicAdd(&seq_ctrs[blk], 1u) + 1u) : 0u, 0, 32);
    const int slot = (int) (seq & 1u);
    const int ch0 = blk * 128 + lane * 4;

    uint64_t * dst_blk = peer_scratch + (slot * 16 + blk) * 256;
    const uint64_t * src_blk = my_scratch + (slot * 16 + blk) * 256;

    float4 own_f4[8];
    uint32_t send_h = 0u;
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        const float4 v = *(const float4 *) (own_in + (int64_t) t * 2048 + ch0);
        const uint64_t pk = f4_to_bf16_u64(v);
        own_f4[t] = bf16_u64_to_f4(pk);
        __hip_atomic_store(&dst_blk[t * 32 + lane], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        send_h += p2p_mix((uint32_t) pk, (uint32_t) (t * 64 + lane * 2))
                + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (t * 64 + lane * 2 + 1));
    }
    const uint32_t blk_send = p2p_wave_sum(send_h);
    asm volatile("s_wait_storecnt 0x0" ::: "memory");

    int timeout = 0;
    uint32_t exp_h = 0u;
    if (lane == 0) {
        const uint64_t msg = ((uint64_t) blk_send << 32) | (uint64_t) seq;
        __hip_atomic_store(&peer_flags[slot * 16 + blk], msg, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        int spins = 0;
        uint64_t got = 0;
        for (;;) {
            got = __hip_atomic_load(&my_flags[slot * 16 + blk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((uint32_t) got == seq) break;
            if (++spins >= spin_limit) { timeout = 1; atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        exp_h = (uint32_t) (got >> 32);
    }
    if (__shfl(timeout, 0, 32)) return;
    exp_h = __shfl(exp_h, 0, 32);

    uint64_t recv_pk[8];
    for (int tries = 0;; ++tries) {
        uint32_t rh = 0u;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const uint64_t pk = __hip_atomic_load(&src_blk[t * 32 + lane], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            recv_pk[t] = pk;
            rh += p2p_mix((uint32_t) pk, (uint32_t) (t * 64 + lane * 2))
                + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (t * 64 + lane * 2 + 1));
        }
        if (p2p_wave_sum(rh) == exp_h) break;
        if (tries >= spin_limit) {
            if (lane == 0) atomicExch(err, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }

    const int g = ch0 >> 4;
    const uint2 b0 = *(const uint2 *) (base_w + 2 * 2048 + ch0);
    const uint2 b1 = *(const uint2 *) (base_w + 3 * 2048 + ch0);
    const float bk00 = bf16_to_f32((uint16_t) (b0.x & 0xFFFFu));
    const float bk01 = bf16_to_f32((uint16_t) (b0.x >> 16));
    const float bk02 = bf16_to_f32((uint16_t) (b0.y & 0xFFFFu));
    const float bk03 = bf16_to_f32((uint16_t) (b0.y >> 16));
    const float bk10 = bf16_to_f32((uint16_t) (b1.x & 0xFFFFu));
    const float bk11 = bf16_to_f32((uint16_t) (b1.x >> 16));
    const float bk12 = bf16_to_f32((uint16_t) (b1.y & 0xFFFFu));
    const float bk13 = bf16_to_f32((uint16_t) (b1.y >> 16));

    float4 prev = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        const float4 cur = f4_add(own_f4[t], bf16_u64_to_f4(recv_pk[t]));
        const float * c = cf + (int64_t) t * 512 + 256;
        const float c0 = c[g];
        float y0 = (bk00 + c0) * cur.x;
        float y1 = (bk01 + c0) * cur.y;
        float y2 = (bk02 + c0) * cur.z;
        float y3 = (bk03 + c0) * cur.w;
        if (t >= 1) {
            const float c1 = c[128 + g];
            y0 += (bk10 + c1) * prev.x;
            y1 += (bk11 + c1) * prev.y;
            y2 += (bk12 + c1) * prev.z;
            y3 += (bk13 + c1) * prev.w;
        }
        float4 * hdst = (float4 *) (h_inout + (int64_t) t * 2048 + ch0);
        float4 hv = *hdst;
        hv.x += y0; hv.y += y1; hv.z += y2; hv.w += y3;
        *hdst = hv;
        prev = cur;
    }
}

__global__ void k_df2_top16_p2p_send(const int32_t * __restrict__ cand, const float * __restrict__ unary,
                                     uint64_t * __restrict__ peer_buf, uint64_t * __restrict__ peer_flags,
                                     uint32_t * __restrict__ seq_ctr) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t seq_sh;
    if (tid == 0) seq_sh = atomicAdd(seq_ctr, 1u) + 1u;
    __syncthreads();
    const uint32_t seq = seq_sh;
    const int slot = (int) (seq & 1u);
    uint64_t * dst = peer_buf + slot * 112;

    uint32_t h = 0u;
    if (tid < 112) {
        const uint64_t pk = ((uint64_t) __float_as_uint(unary[tid]) << 32) | (uint32_t) cand[tid];
        __hip_atomic_store(&dst[tid], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        h = p2p_mix((uint32_t) pk, (uint32_t) (2 * tid))
          + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (2 * tid + 1));
    }
    h = p2p_wave_sum(h);
    __shared__ uint32_t wh[4];
    if (lane == 0) wh[wid] = h;
    __syncthreads();
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    if (tid == 0) {
        const uint32_t tot = wh[0] + wh[1] + wh[2] + wh[3];
        __hip_atomic_store(&peer_flags[slot], ((uint64_t) tot << 32) | (uint64_t) seq,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void k_df2_top16_p2p_merge(const int32_t * __restrict__ own_cand, const float * __restrict__ own_unary,
                                      const uint64_t * __restrict__ my_buf, const uint64_t * __restrict__ my_flags,
                                      uint32_t * __restrict__ seq_ctr,
                                      int32_t * __restrict__ out_cand, float * __restrict__ out_unary,
                                      int spin_limit, int * err) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t seq_sh, exp_sh;
    __shared__ int timeout_sh;
    __shared__ uint32_t wh[7];
    __shared__ uint64_t peer_sh[112];

    if (tid == 0) {
        const uint32_t seq = atomicAdd(seq_ctr, 1u) + 1u;
        seq_sh = seq;
        const int slot = (int) (seq & 1u);
        int spins = 0;
        timeout_sh = 0;
        uint64_t got = 0;
        for (;;) {
            got = __hip_atomic_load(&my_flags[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((uint32_t) got == seq) break;
            if (++spins >= spin_limit) { timeout_sh = 1; atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        exp_sh = (uint32_t) (got >> 32);
    }
    __syncthreads();
    if (timeout_sh) return;

    const int slot = (int) (seq_sh & 1u);
    const uint64_t * src = my_buf + slot * 112;
    for (int tries = 0;; ++tries) {
        uint32_t rh = 0u;
        if (tid < 112) {
            const uint64_t pk = __hip_atomic_load(&src[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            peer_sh[tid] = pk;
            rh = p2p_mix((uint32_t) pk, (uint32_t) (2 * tid))
               + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (2 * tid + 1));
        }
        rh = p2p_wave_sum(rh);
        if (lane == 0) wh[wid] = rh;
        __syncthreads();
        const uint32_t tot = wh[0] + wh[1] + wh[2] + wh[3];
        if (tot == exp_sh) break;
        if (tries >= spin_limit) {
            if (tid == 0) atomicExch(err, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }

    const int l = wid;
    float bv;
    int bi;
    if (lane < 16) {
        bv = own_unary[l * 16 + lane];
        bi = own_cand[l * 16 + lane];
    } else {
        const uint64_t pk = peer_sh[l * 16 + (lane - 16)];
        bi = (int32_t) (uint32_t) pk;
        bv = __uint_as_float((uint32_t) (pk >> 32));
    }
    for (int round = 0; round < 16; round++) {
        float cv = bv;
        int ci = bi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(cv, o, 32);
            const int oi = __shfl_xor(ci, o, 32);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (bi == ci && bv == cv) { bv = -1e30f; bi = 0x7fffffff; }
        if (lane == 0) {
            out_cand[l * 16 + round] = ci;
            out_unary[l * 16 + round] = cv;
        }
    }
}

__global__ void k_df2_top16_part(const float * __restrict__ logits, int n, int vocab0,
                                 const int32_t * __restrict__ vocab_ids,
                                 int32_t * __restrict__ part_i, float * __restrict__ part_v) {
    const int chunk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int csize = (n + 15) / 16;
    const int i0 = chunk * csize;
    const int i1 = (i0 + csize) < n ? (i0 + csize) : n;
    const float * x = logits + (int64_t) row * n;

    float b0 = -1e30f, b1 = -1e30f;
    int i_0 = 0x7fffffff, i_1 = 0x7fffffff;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = x[i];
        if (v > b0 || (v == b0 && i < i_0)) {
            b1 = b0; i_1 = i_0;
            b0 = v; i_0 = i;
        } else if (v > b1 || (v == b1 && i < i_1)) {
            b1 = v; i_1 = i;
        }
    }
    __shared__ float sv[512], rv[8];
    __shared__ int si[512], ri[8];
    sv[tid] = b0; si[tid] = i_0;
    sv[256 + tid] = b1; si[256 + tid] = i_1;
    __syncthreads();

    const int lane = tid & 31, wid = tid >> 5;
    for (int round = 0; round < 16; round++) {
        float bv = sv[tid]; int bi = si[tid], bs = tid;
        if (si[256 + tid] != 0x7fffffff && (sv[256 + tid] > bv || (sv[256 + tid] == bv && si[256 + tid] < bi))) {
            bv = sv[256 + tid]; bi = si[256 + tid]; bs = 256 + tid;
        }
        float cv = bv; int ci = bi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(cv, o, 32);
            const int oi = __shfl_xor(ci, o, 32);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (lane == 0) { rv[wid] = cv; ri[wid] = ci; }
        __syncthreads();
        float gv = rv[0]; int gi = ri[0];
        for (int k = 1; k < 8; k++) {
            if (rv[k] > gv || (rv[k] == gv && ri[k] < gi)) { gv = rv[k]; gi = ri[k]; }
        }
        if (bi == gi) { sv[bs] = -1e30f; si[bs] = 0x7fffffff; }
        if (tid == 0) {
            const int out_idx = (row * 16 + chunk) * 16 + round;
            part_i[out_idx] = (gi < n) ? (vocab_ids ? vocab_ids[gi] : (gi + vocab0)) : 0x7fffffff;
            part_v[out_idx] = gv;
        }
        __syncthreads();
    }
}

__global__ void k_df2_top16_merge(const int32_t * __restrict__ part_i, const float * __restrict__ part_v,
                                  int32_t * __restrict__ cand_out, float * __restrict__ unary_out) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    float bv = part_v[row * 256 + tid];
    int bi = part_i[row * 256 + tid];
    __shared__ float rv[8];
    __shared__ int ri[8];
    for (int round = 0; round < 16; round++) {
        float cv = bv; int ci = bi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(cv, o, 32);
            const int oi = __shfl_xor(ci, o, 32);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (lane == 0) { rv[wid] = cv; ri[wid] = ci; }
        __syncthreads();
        float gv = rv[0]; int gi = ri[0];
        for (int k = 1; k < 8; k++) {
            if (rv[k] > gv || (rv[k] == gv && ri[k] < gi)) { gv = rv[k]; gi = ri[k]; }
        }
        if (bi == gi) { bv = -1e30f; bi = 0x7fffffff; }
        if (tid == 0) {
            cand_out[row * 16 + round] = gi;
            unary_out[row * 16 + round] = gv;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void bitonic_sort_512_desc(float * tv, int32_t * ti, int t) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int pass = 0; pass < 2; pass++) {
                const int i = t + pass * 256;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    const bool sw = up ? !idx_key_better(tv[i], ti[i], tv[ixj], ti[ixj])
                                       : idx_key_better(tv[i], ti[i], tv[ixj], ti[ixj]);
                    if (sw) {
                        const float v = tv[i]; tv[i] = tv[ixj]; tv[ixj] = v;
                        const int32_t x = ti[i]; ti[i] = ti[ixj]; ti[ixj] = x;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void bitonic_merge_top256(float * av, int32_t * ai,
                                                     const float * tv, const int32_t * ti,
                                                     float * mv, int32_t * mi, int t) {
    mv[t] = av[t];
    mi[t] = ai[t];
    mv[256 + t] = tv[255 - t];
    mi[256 + t] = ti[255 - t];
    __syncthreads();
    for (int j = 256; j > 0; j >>= 1) {
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int i = t + pass * 256;
            const int ixj = i ^ j;
            if (ixj > i) {
                if (!idx_key_better(mv[i], mi[i], mv[ixj], mi[ixj])) {
                    const float v = mv[i]; mv[i] = mv[ixj]; mv[ixj] = v;
                    const int32_t x = mi[i]; mi[i] = mi[ixj]; mi[ixj] = x;
                }
            }
        }
        __syncthreads();
    }
    av[t] = mv[t];
    ai[t] = mi[t];
    __syncthreads();
}

__global__ void k_sample_topk_part(const float * __restrict__ logits, int n, int vocab0, int k_req,
                                   int32_t * __restrict__ part_i, float * __restrict__ part_v,
                                   float * __restrict__ part_stats) {
    const int chunk = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const int n_parts = gridDim.x;
    const int csize = (n + n_parts - 1) / n_parts;
    const int i0 = chunk * csize;
    const int i1 = (i0 + csize) < n ? (i0 + csize) : n;
    const float * x = logits + (int64_t) row * n;

    __shared__ float av[256], tv[512], mv[512], wm[8], wl[8];
    __shared__ int32_t ai[256], ti[512], mi[512];
    av[t] = -INFINITY;
    ai[t] = 0x7fffffff;
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;

    for (int base = i0; base < i1; base += 512) {
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int idx = t + pass * 256;
            const int pos = base + idx;
            if (pos < i1) {
                const float v = x[pos];
                tv[idx] = v;
                ti[idx] = pos + vocab0;
                if (v > -INFINITY) {
                    const float mn = fmaxf(m, v);
                    l = (m > -INFINITY ? l * expf(m - mn) : 0.0f) + expf(v - mn);
                    m = mn;
                }
            } else {
                tv[idx] = -INFINITY;
                ti[idx] = 0x7fffffff;
            }
        }
        __syncthreads();
        bitonic_sort_512_desc(tv, ti, t);
        bitonic_merge_top256(av, ai, tv, ti, mv, mi, t);
    }

    if (t < k_req) {
        part_i[(row * n_parts + chunk) * k_req + t] = ai[t];
        part_v[(row * n_parts + chunk) * k_req + t] = av[t];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor(m, off, 32);
        const float ol = __shfl_xor(l, off, 32);
        const float mn = fmaxf(m, om);
        if (mn > -INFINITY) {
            const float a = (m > -INFINITY) ? l * expf(m - mn) : 0.0f;
            const float b = (om > -INFINITY) ? ol * expf(om - mn) : 0.0f;
            l = a + b;
            m = mn;
        }
    }
    if ((t & 31) == 0) {
        wm[t >> 5] = m;
        wl[t >> 5] = l;
    }
    __syncthreads();
    if (t == 0) {
        double gm = -INFINITY;
        double gl = 0.0;
        for (int w = 0; w < 8; w++) {
            const double cm = (double) wm[w];
            const double cl = (double) wl[w];
            if (cm > -INFINITY) {
                if (gm == -INFINITY) {
                    gm = cm;
                    gl = cl;
                } else {
                    const double mn = gm > cm ? gm : cm;
                    gl = gl * exp(gm - mn) + cl * exp(cm - mn);
                    gm = mn;
                }
            }
        }
        part_stats[2 * (row * n_parts + chunk) + 0] = (float) gm;
        part_stats[2 * (row * n_parts + chunk) + 1] = (float) gl;
    }
}

__global__ void k_sample_topk_merge(const int32_t * __restrict__ part_i, const float * __restrict__ part_v,
                                    const float * __restrict__ part_stats, int n_parts, int k_req,
                                    int32_t * __restrict__ out_i, float * __restrict__ out_v,
                                    float * __restrict__ out_stats) {
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    const int total = n_parts * k_req;
    const int row_base = row * total;
    const int stats_base = row * n_parts * 2;

    __shared__ float av[256], tv[512], mv[512];
    __shared__ int32_t ai[256], ti[512], mi[512];

    if (k_req == 256 && n_parts > 0) {
        av[t] = part_v[row_base + t];
        ai[t] = part_i[row_base + t];
        __syncthreads();
        for (int c = 1; c < n_parts; c++) {
            tv[t] = part_v[row_base + c * 256 + t];
            ti[t] = part_i[row_base + c * 256 + t];
            __syncthreads();
            bitonic_merge_top256(av, ai, tv, ti, mv, mi, t);
        }
    } else {
        av[t] = -INFINITY;
        ai[t] = 0x7fffffff;
        __syncthreads();

        for (int base = 0; base < total; base += 512) {
            #pragma unroll
            for (int pass = 0; pass < 2; pass++) {
                const int idx = t + pass * 256;
                const int pos = base + idx;
                if (pos < total) {
                    tv[idx] = part_v[row_base + pos];
                    ti[idx] = part_i[row_base + pos];
                } else {
                    tv[idx] = -INFINITY;
                    ti[idx] = 0x7fffffff;
                }
            }
            __syncthreads();
            bitonic_sort_512_desc(tv, ti, t);
            bitonic_merge_top256(av, ai, tv, ti, mv, mi, t);
        }
    }

    if (t < k_req) {
        out_i[row * k_req + t] = ai[t];
        out_v[row * k_req + t] = av[t];
    }
    if (t == 0) {
        double gm = -INFINITY;
        double gl = 0.0;
        for (int c = 0; c < n_parts; c++) {
            const double cm = (double) part_stats[stats_base + 2 * c + 0];
            const double cl = (double) part_stats[stats_base + 2 * c + 1];
            if (cm > -INFINITY) {
                if (gm == -INFINITY) {
                    gm = cm;
                    gl = cl;
                } else {
                    const double mn = gm > cm ? gm : cm;
                    gl = gl * exp(gm - mn) + cl * exp(cm - mn);
                    gm = mn;
                }
            }
        }
        out_stats[2 * row + 0] = (float) gm;
        out_stats[2 * row + 1] = (float) gl;
    }
}

__global__ void k_df2_selector_score(const uint16_t * __restrict__ pred_cb,
                                     const uint16_t * __restrict__ succ_cb,
                                     const int32_t * __restrict__ cand, const float * __restrict__ unary,
                                     const float * __restrict__ hidden, const int32_t * __restrict__ anchor_id_ptr,
                                     float * __restrict__ scores) {
    const int l = blockIdx.x, p = blockIdx.y, lane = threadIdx.x;
    const int pid = (l == 0) ? *anchor_id_ptr : cand[(l - 1) * 16 + p];
    const int r0 = lane * 8;
    const uint4 pv = *(const uint4 *) (pred_cb + (int64_t) pid * 256 + r0);
    const float4 h0 = *(const float4 *) (hidden + (int64_t) l * 256 + r0);
    const float4 h1 = *(const float4 *) (hidden + (int64_t) l * 256 + r0 + 4);

    const float a0 = __uint_as_float(pv.x << 16) * h0.x;
    const float a1 = __uint_as_float(pv.x & 0xFFFF0000u) * h0.y;
    const float a2 = __uint_as_float(pv.y << 16) * h0.z;
    const float a3 = __uint_as_float(pv.y & 0xFFFF0000u) * h0.w;
    const float a4 = __uint_as_float(pv.z << 16) * h1.x;
    const float a5 = __uint_as_float(pv.z & 0xFFFF0000u) * h1.y;
    const float a6 = __uint_as_float(pv.w << 16) * h1.z;
    const float a7 = __uint_as_float(pv.w & 0xFFFF0000u) * h1.w;

    for (int c = 0; c < 16; c++) {
        const int cid = cand[l * 16 + c];
        const uint4 sv = *(const uint4 *) (succ_cb + (int64_t) cid * 256 + r0);
        const float dot = a0 * __uint_as_float(sv.x << 16)
                        + a1 * __uint_as_float(sv.x & 0xFFFF0000u)
                        + a2 * __uint_as_float(sv.y << 16)
                        + a3 * __uint_as_float(sv.y & 0xFFFF0000u)
                        + a4 * __uint_as_float(sv.z << 16)
                        + a5 * __uint_as_float(sv.z & 0xFFFF0000u)
                        + a6 * __uint_as_float(sv.w << 16)
                        + a7 * __uint_as_float(sv.w & 0xFFFF0000u);
        const float sum = fsum_wave(dot);
        if (lane == 0) {
            scores[(l * 16 + p) * 16 + c] = sum + unary[l * 16 + c];
        }
    }
}

__global__ void k_df2_walk(const float * __restrict__ scores, const int32_t * __restrict__ cand,
                           int32_t * __restrict__ draft_ids) {
    const int c = threadIdx.x;
    int prev = 0;
    for (int l = 0; l < 7; l++) {
        float bv = (c < 16) ? scores[(l * 16 + prev) * 16 + c] : -1e30f;
        int bi = (c < 16) ? c : 64;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (c == 0) draft_ids[l] = cand[l * 16 + bi];
        prev = bi;
    }
}

// Row-batched variants of the DFlash2 draft pass: every kernel takes the draft rows as
// grid.x = n_slots * 8 (embed) or n_slots * 7 (final head), with the per-row absolute position
// read from pos0_ptr[row] (embed/attention) or the per-slot anchor/meta buffer read from meta.
__global__ void k_df2_embed_block_rows(const uint8_t * __restrict__ u8_w, const _Float16 * __restrict__ scale,
                                       const int32_t * __restrict__ meta, int mask_id,
                                       float * __restrict__ out) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    const int r = blockIdx.y;
    const int tok = ((r & 7) == 0) ? meta[1 + 2 * (r >> 3)] : mask_id;
    const float sc = (float) scale[tok];
    out[(int64_t) r * 2048 + d] = ((float) u8_w[(int64_t) tok * 2048 + d] - 128.0f) * sc;
}

template <int N_OUT, bool ROT = true>
__global__ void k_df2_conv_quant_rows(const float * __restrict__ x, const float * __restrict__ cf,
                                      const uint16_t * __restrict__ base_w,
                                      const uint32_t * __restrict__ s0, int8_t * __restrict__ xq0,
                                      float * __restrict__ xd0, float * __restrict__ xtot0,
                                      const uint32_t * __restrict__ s1, int8_t * __restrict__ xq1,
                                      float * __restrict__ xd1, float * __restrict__ xtot1,
                                      const uint32_t * __restrict__ s2, int8_t * __restrict__ xq2,
                                      float * __restrict__ xd2, float * __restrict__ xtot2,
                                      int xs) {
    const int row = blockIdx.x;
    const int t = row & 7;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int seg_base = wid * 128;
    const int h0 = seg_base + lane * 4;
    const int g = h0 >> 4;
    const float * c = cf + (int64_t) row * 512;
    const float c0 = c[g];
    const uint2 b0 = *(const uint2 *) (base_w + h0);
    const float4 xt = *(const float4 *) (x + (int64_t) row * 2048 + h0);
    float v0 = (bf16_to_f32((uint16_t) (b0.x & 0xFFFFu)) + c0) * xt.x;
    float v1 = (bf16_to_f32((uint16_t) (b0.x >> 16)) + c0) * xt.y;
    float v2 = (bf16_to_f32((uint16_t) (b0.y & 0xFFFFu)) + c0) * xt.z;
    float v3 = (bf16_to_f32((uint16_t) (b0.y >> 16)) + c0) * xt.w;
    if (t >= 1) {
        const float c1 = c[128 + g];
        const uint2 b1 = *(const uint2 *) (base_w + 2048 + h0);
        const float4 xp = *(const float4 *) (x + (int64_t) (row - 1) * 2048 + h0);
        v0 += (bf16_to_f32((uint16_t) (b1.x & 0xFFFFu)) + c1) * xp.x;
        v1 += (bf16_to_f32((uint16_t) (b1.x >> 16)) + c1) * xp.y;
        v2 += (bf16_to_f32((uint16_t) (b1.y & 0xFFFFu)) + c1) * xp.z;
        v3 += (bf16_to_f32((uint16_t) (b1.y >> 16)) + c1) * xp.w;
    }

    __shared__ float wtot[N_OUT][16];
    const float w0 = ROT
        ? wave_had128_quant_store(v0, v1, v2, v3, s0, seg_base, row, xs, xq0, xd0, lane)
        : wave_quant32_store(v0, v1, v2, v3, seg_base, row, xs, xq0, xd0, lane);
    float w1 = 0.0f;
    if constexpr (N_OUT >= 2) {
        w1 = ROT
            ? wave_had128_quant_store(v0, v1, v2, v3, s1, seg_base, row, xs, xq1, xd1, lane)
            : wave_quant32_store(v0, v1, v2, v3, seg_base, row, xs, xq1, xd1, lane);
    }
    float w2 = 0.0f;
    if constexpr (N_OUT == 3) {
        w2 = ROT
            ? wave_had128_quant_store(v0, v1, v2, v3, s2, seg_base, row, xs, xq2, xd2, lane)
            : wave_quant32_store(v0, v1, v2, v3, seg_base, row, xs, xq2, xd2, lane);
    }
    if (lane == 0) {
        wtot[0][wid] = w0;
        if constexpr (N_OUT >= 2) wtot[1][wid] = w1;
        if constexpr (N_OUT == 3) wtot[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x < N_OUT) {
        const int s = threadIdx.x;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += wtot[s][w];
        if (s == 0 && xtot0) xtot0[row] = tot;
        else if constexpr (N_OUT >= 2) {
            if (s == 1 && xtot1) xtot1[row] = tot;
            else if constexpr (N_OUT == 3) {
                if (s == 2 && xtot2) xtot2[row] = tot;
            }
        }
    }
}

__global__ void k_df2_conv_rows(const float * __restrict__ x, const float * __restrict__ cf,
                                const uint16_t * __restrict__ base, int side, int rows,
                                float * __restrict__ out, int acc) {
    const int row = blockIdx.x;
    const int h = blockIdx.y * 256 + threadIdx.x;
    const int g = h >> 4;
    const int t = row & 7;
    const float * c = cf + (int64_t) row * 512 + side * 256;
    const float k0 = bf16_to_f32(base[(side * 2 + 0) * 2048 + h]) + c[g];
    float v = k0 * x[(int64_t) row * 2048 + h];
    if (t >= 1) {
        const float k1 = bf16_to_f32(base[(side * 2 + 1) * 2048 + h]) + c[128 + g];
        v += k1 * x[(int64_t) (row - 1) * 2048 + h];
    }
    float * o = out + (int64_t) row * 2048 + h;
    *o = acc ? (*o + v) : v;
}

__global__ void k_df2_qk_hnr_rows(float * __restrict__ q, float * __restrict__ k,
                                  const uint16_t * __restrict__ q_gain, const uint16_t * __restrict__ k_gain,
                                  int hq, int hkv, int rows, const int32_t * __restrict__ pos0_ptr,
                                  float eps) {
    const int row = blockIdx.x;
    const int pos0 = pos0_ptr[row];
    const int hb = blockIdx.y, j = threadIdx.x;
    const bool is_q = hb < hq;
    const int h = is_q ? hb : (hb - hq);
    float * p = is_q ? (q + (int64_t) row * (hq * 128) + h * 128)
                     : (k + (int64_t) row * (hkv * 128) + h * 128);
    const uint16_t * gain = is_q ? q_gain : k_gain;
    const float v1 = p[j], v2 = p[j + 64];
    float s = fsum_wave(v1 * v1 + v2 * v2);
    __shared__ float sh[2];
    if ((j & 31) == 0) sh[j >> 5] = s;
    __syncthreads();
    const float rs = rsqrtf((sh[0] + sh[1]) * (1.0f / 128.0f) + eps);
    const float y1 = v1 * rs * bf16_to_f32(gain[j]);
    const float y2 = v2 * rs * bf16_to_f32(gain[j + 64]);
    const float ang = (float) ((double) pos0 * DF2_ROPE_INV_FREQ[j]);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p[j]      = y1 * cs - y2 * sn;
    p[j + 64] = y2 * cs + y1 * sn;
}

template <bool ROT = true>
__global__ void k_df2_attn_quant_rows(const float * __restrict__ q, const _Float16 * __restrict__ kr,
                                      const _Float16 * __restrict__ vr, const float * __restrict__ bk,
                                      const float * __restrict__ bv, const uint32_t * __restrict__ o_sign_in,
                                      int8_t * __restrict__ xq, float * __restrict__ xd,
                                      float * __restrict__ xtot, int hq_local, int hkv_local,
                                      int xs, const int32_t * __restrict__ pos0_ptr, int slot_stride) {
    const int row = blockIdx.x;
    const int i = pos0_ptr[row];
    const int pos0 = i - (row & 7);
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = h >> 3;
    const int kv_dim = hkv_local * 128;
    const int q_dim = hq_local * 128;
    const int d0 = lane * 4;
    const float4 qv = *(const float4 *) (q + (int64_t) row * q_dim + h * 128 + d0);
    const float sc = 0.08838834764831845f;
    const float q0 = qv.x * sc, q1 = qv.y * sc, q2 = qv.z * sc, q3 = qv.w * sc;

    const int lo = i > 2047 ? (i - 2047) : 0;
    const int nctx = pos0 - lo;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const _Float16 * kr_row = kr + (int64_t) (row / 8) * slot_stride;
    const _Float16 * vr_row = vr + (int64_t) (row / 8) * slot_stride;

    for (int j = 0; j < nctx; j++) {
        const int slot = (lo + j) & 2047;
        const _Float16 * kp = kr_row + (int64_t) slot * kv_dim + kvh * 128 + d0;
        const _Float16 * vp = vr_row + (int64_t) slot * kv_dim + kvh * 128 + d0;
        const float dot = q0 * (float) kp[0] + q1 * (float) kp[1] + q2 * (float) kp[2] + q3 * (float) kp[3];
        const float s = fsum_wave(dot);
        const float mn = fmaxf(m, s);
        const float al = expf(m - mn), p = expf(s - mn);
        a0 = a0 * al + p * (float) vp[0]; a1 = a1 * al + p * (float) vp[1];
        a2 = a2 * al + p * (float) vp[2]; a3 = a3 * al + p * (float) vp[3];
        l = l * al + p;
        m = mn;
    }
    const int blk_row = row - (row & 7);
    for (int j = 0; j < 8; j++) {
        const float4 kv = *(const float4 *) (bk + (int64_t) (blk_row + j) * kv_dim + kvh * 128 + d0);
        const float4 vv = *(const float4 *) (bv + (int64_t) (blk_row + j) * kv_dim + kvh * 128 + d0);
        const float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
        const float s = fsum_wave(dot);
        const float mn = fmaxf(m, s);
        const float al = expf(m - mn), p = expf(s - mn);
        a0 = a0 * al + p * vv.x; a1 = a1 * al + p * vv.y;
        a2 = a2 * al + p * vv.z; a3 = a3 * al + p * vv.w;
        l = l * al + p;
        m = mn;
    }
    const float inv = 1.0f / l;
    const float wsum = ROT
        ? wave_had128_quant_store(a0 * inv, a1 * inv, a2 * inv, a3 * inv, o_sign_in, h * 128, row, xs, xq, xd, lane)
        : wave_quant32_store(a0 * inv, a1 * inv, a2 * inv, a3 * inv, h * 128, row, xs, xq, xd, lane);
    __shared__ float wtot[16];
    if (lane == 0) wtot[h] = wsum;
    __syncthreads();
    if (threadIdx.x == 0 && xtot) {
        float tot = 0.0f;
        for (int w = 0; w < hq_local; w++) tot += wtot[w];
        xtot[row] = tot;
    }
}

template <bool ROT = true>
__global__ void k_df2_swiglu_quant_rows(const float * __restrict__ mg, const float * __restrict__ mu,
                                        const uint32_t * __restrict__ down_sign_in,
                                        int8_t * __restrict__ xq, float * __restrict__ xd,
                                        float * __restrict__ xtot, int ff_local, int xs) {
    const int row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_groups = ff_local >> 7;
    const float * gr = mg + (int64_t) row * ff_local;
    const float * ur = mu + (int64_t) row * ff_local;

    float wsum = 0.0f;
    for (int g = wid; g < n_groups; g += 16) {
        const int base = g * 128;
        const float4 gv = *(const float4 *) (gr + base + lane * 4);
        const float4 uv = *(const float4 *) (ur + base + lane * 4);
        const float v0 = silu_f(gv.x) * uv.x;
        const float v1 = silu_f(gv.y) * uv.y;
        const float v2 = silu_f(gv.z) * uv.z;
        const float v3 = silu_f(gv.w) * uv.w;
        wsum += ROT
            ? wave_had128_quant_store(v0, v1, v2, v3, down_sign_in, base, row, xs, xq, xd, lane)
            : wave_quant32_store(v0, v1, v2, v3, base, row, xs, xq, xd, lane);
    }
    __shared__ float wtot[16];
    if (lane == 0) wtot[wid] = wsum;
    __syncthreads();
    if (threadIdx.x == 0 && xtot) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += wtot[w];
        xtot[row] = tot;
    }
}

__global__ void k_df2_rms_rows_gather(const float * __restrict__ x, const uint16_t * __restrict__ gain,
                                      float * __restrict__ out, int D, int rows, int block_rows, float eps) {
    const int r = blockIdx.x, t = threadIdx.x;
    const int s = r / 7;
    const int src = s * block_rows + 1 + (r - s * 7);
    const float * xr = x + (int64_t) src * D;
    float ss = 0.0f;
    for (int i = t; i < D; i += 256) ss += xr[i] * xr[i];
    ss = fsum_wave(ss);
    __shared__ float sh[8], rs_s;
    if ((t & 31) == 0) sh[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += sh[i];
        rs_s = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float rs = rs_s;
    float * od = out + (int64_t) r * D;
    for (int i = t; i < D; i += 256) od[i] = xr[i] * rs * bf16_to_f32(gain[i]);
}

__global__ void k_df2_selector_score_rows(const uint16_t * __restrict__ pred_cb,
                                          const uint16_t * __restrict__ succ_cb,
                                          const int32_t * __restrict__ cand, const float * __restrict__ unary,
                                          const float * __restrict__ hidden, const int32_t * __restrict__ meta,
                                          float * __restrict__ scores, int n_slots) {
    const int s = blockIdx.x / 7, l = blockIdx.x % 7, p = blockIdx.y, lane = threadIdx.x;
    const int pid = (l == 0) ? meta[1 + 2 * s] : cand[(s * 7 + l - 1) * 16 + p];
    const int r0 = lane * 8;
    const uint4 pv = *(const uint4 *) (pred_cb + (int64_t) pid * 256 + r0);
    const float4 h0 = *(const float4 *) (hidden + (int64_t) (s * 7 + l) * 256 + r0);
    const float4 h1 = *(const float4 *) (hidden + (int64_t) (s * 7 + l) * 256 + r0 + 4);

    const float a0 = __uint_as_float(pv.x << 16) * h0.x;
    const float a1 = __uint_as_float(pv.x & 0xFFFF0000u) * h0.y;
    const float a2 = __uint_as_float(pv.y << 16) * h0.z;
    const float a3 = __uint_as_float(pv.y & 0xFFFF0000u) * h0.w;
    const float a4 = __uint_as_float(pv.z << 16) * h1.x;
    const float a5 = __uint_as_float(pv.z & 0xFFFF0000u) * h1.y;
    const float a6 = __uint_as_float(pv.w << 16) * h1.z;
    const float a7 = __uint_as_float(pv.w & 0xFFFF0000u) * h1.w;

    const int64_t cbase = ((int64_t) s * 7 + l) * 16;
    for (int c = 0; c < 16; c++) {
        const int cid = cand[cbase + c];
        const uint4 sv = *(const uint4 *) (succ_cb + (int64_t) cid * 256 + r0);
        const float dot = a0 * __uint_as_float(sv.x << 16)
                        + a1 * __uint_as_float(sv.x & 0xFFFF0000u)
                        + a2 * __uint_as_float(sv.y << 16)
                        + a3 * __uint_as_float(sv.y & 0xFFFF0000u)
                        + a4 * __uint_as_float(sv.z << 16)
                        + a5 * __uint_as_float(sv.z & 0xFFFF0000u)
                        + a6 * __uint_as_float(sv.w << 16)
                        + a7 * __uint_as_float(sv.w & 0xFFFF0000u);
        const float sum = fsum_wave(dot);
        if (lane == 0) {
            scores[(int64_t) s * 7 * 16 * 16 + (l * 16 + p) * 16 + c] = sum + unary[cbase + c];
        }
    }
}

__global__ void k_df2_walk_rows(const float * __restrict__ scores, const int32_t * __restrict__ cand,
                                int32_t * __restrict__ draft_ids, int n_slots) {
    const int s = blockIdx.x;
    const int c = threadIdx.x;
    const float * sc = scores + (int64_t) s * 7 * 16 * 16;
    const int32_t * cd = cand + (int64_t) s * 7 * 16;
    int32_t * ids = draft_ids + (int64_t) s * 7;
    int prev = 0;
    for (int l = 0; l < 7; l++) {
        float bv = (c < 16) ? sc[(l * 16 + prev) * 16 + c] : -1e30f;
        int bi = (c < 16) ? c : 64;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (c == 0) ids[l] = cd[l * 16 + bi];
        prev = bi;
    }
}

__global__ void k_df2_top16_p2p_send_rows(const int32_t * __restrict__ cand, const float * __restrict__ unary,
                                          uint64_t * __restrict__ peer_buf, uint64_t * __restrict__ peer_flags,
                                          uint32_t * __restrict__ seq_ctr, int n_buf) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t seq_sh;
    if (tid == 0) seq_sh = atomicAdd(seq_ctr, 1u) + 1u;
    __syncthreads();
    const uint32_t seq = seq_sh;
    const int slot = (int) (seq % (uint32_t) n_buf);
    uint64_t * dst = peer_buf + (int64_t) slot * 112;

    uint32_t h = 0u;
    if (tid < 112) {
        const uint64_t pk = ((uint64_t) __float_as_uint(unary[tid]) << 32) | (uint32_t) cand[tid];
        __hip_atomic_store(&dst[tid], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        h = p2p_mix((uint32_t) pk, (uint32_t) (2 * tid))
          + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (2 * tid + 1));
    }
    h = p2p_wave_sum(h);
    __shared__ uint32_t wh[4];
    if (lane == 0) wh[wid] = h;
    __syncthreads();
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    if (tid == 0) {
        const uint32_t tot = wh[0] + wh[1] + wh[2] + wh[3];
        __hip_atomic_store(&peer_flags[slot], ((uint64_t) tot << 32) | (uint64_t) seq,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void k_df2_top16_p2p_merge_rows(const int32_t * __restrict__ own_cand, const float * __restrict__ own_unary,
                                           const uint64_t * __restrict__ my_buf, const uint64_t * __restrict__ my_flags,
                                           uint32_t * __restrict__ seq_ctr,
                                           int32_t * __restrict__ out_cand, float * __restrict__ out_unary,
                                           int spin_limit, int * err, int n_buf) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t seq_sh, exp_sh;
    __shared__ int timeout_sh;
    __shared__ uint32_t wh[7];
    __shared__ uint64_t peer_sh[112];

    if (tid == 0) {
        const uint32_t seq = atomicAdd(seq_ctr, 1u) + 1u;
        seq_sh = seq;
        const int slot = (int) (seq % (uint32_t) n_buf);
        int spins = 0;
        timeout_sh = 0;
        uint64_t got = 0;
        for (;;) {
            got = __hip_atomic_load(&my_flags[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((uint32_t) got == seq) break;
            if (++spins >= spin_limit) { timeout_sh = 1; atomicExch(err, 1); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        exp_sh = (uint32_t) (got >> 32);
    }
    __syncthreads();
    if (timeout_sh) return;

    const int slot = (int) (seq_sh % (uint32_t) n_buf);
    const uint64_t * src = my_buf + (int64_t) slot * 112;
    for (int tries = 0;; ++tries) {
        uint32_t rh = 0u;
        if (tid < 112) {
            const uint64_t pk = __hip_atomic_load(&src[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            peer_sh[tid] = pk;
            rh = p2p_mix((uint32_t) pk, (uint32_t) (2 * tid))
               + p2p_mix((uint32_t) (pk >> 32), (uint32_t) (2 * tid + 1));
        }
        rh = p2p_wave_sum(rh);
        if (lane == 0) wh[wid] = rh;
        __syncthreads();
        const uint32_t tot = wh[0] + wh[1] + wh[2] + wh[3];
        if (tot == exp_sh) break;
        if (tries >= spin_limit) {
            if (tid == 0) atomicExch(err, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }

    const int l = wid;
    float bv;
    int bi;
    if (lane < 16) {
        bv = own_unary[l * 16 + lane];
        bi = own_cand[l * 16 + lane];
    } else {
        const uint64_t pk = peer_sh[l * 16 + (lane - 16)];
        bi = (int32_t) (uint32_t) pk;
        bv = __uint_as_float((uint32_t) (pk >> 32));
    }
    for (int round = 0; round < 16; round++) {
        float cv = bv;
        int ci = bi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(cv, o, 32);
            const int oi = __shfl_xor(ci, o, 32);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (bi == ci && bv == cv) { bv = -1e30f; bi = 0x7fffffff; }
        if (lane == 0) {
            out_cand[l * 16 + round] = ci;
            out_unary[l * 16 + round] = cv;
        }
    }
}

__global__ void k_fitq_argmax_part(const float * __restrict__ logits, int64_t n, int64_t stride,
                                   float * __restrict__ part_v, int32_t * __restrict__ part_i) {
    const int chunk = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int64_t csize = (n + 63) / 64;
    const int64_t i0 = (int64_t) chunk * csize;
    const int64_t i1 = (i0 + csize) < n ? (i0 + csize) : n;
    const float * l = logits + (int64_t) b * stride;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int64_t j = i0 + t; j < i1; j += 256) {
        const float v = l[j];
        if (v > best) { best = v; idx = (int) j; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best, o, 32);
        const int oi = __shfl_xor(idx, o, 32);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    if ((t & 31) == 0) { wv[t >> 5] = best; wi[t >> 5] = idx; }
    __syncthreads();
    if (t == 0) {
        for (int w = 1; w < 8; w++) {
            if (wv[w] > best || (wv[w] == best && wi[w] < idx)) { best = wv[w]; idx = wi[w]; }
        }
        part_v[b * 64 + chunk] = best;
        part_i[b * 64 + chunk] = idx;
    }
}

__global__ void k_fitq_argmax_merge(const float * __restrict__ part_v, const int32_t * __restrict__ part_i,
                                    int32_t * __restrict__ out) {
    const int b = blockIdx.x, lane = threadIdx.x;
    float v0 = part_v[b * 64 + lane], v1 = part_v[b * 64 + 32 + lane];
    int i0 = part_i[b * 64 + lane], i1 = part_i[b * 64 + 32 + lane];
    float best = (v1 > v0 || (v1 == v0 && i1 < i0)) ? v1 : v0;
    int idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best, o, 32);
        const int oi = __shfl_xor(idx, o, 32);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) {
        memcpy(&out[b * 2], &best, 4);
        out[b * 2 + 1] = idx;
    }
}

__global__ void k_fitq_argmax(const float * __restrict__ logits, int64_t n, int64_t stride,
                              int32_t * __restrict__ out) {
    __shared__ float bv[256];
    __shared__ int   bi[256];
    const int b = blockIdx.x, t = threadIdx.x;
    const float * l = logits + (int64_t) b * stride;
    float best = -INFINITY;
    int   idx = 0x7fffffff;
    for (int64_t j = t; j < n; j += 256) {
        if (l[j] > best) { best = l[j]; idx = (int) j; }
    }
    bv[t] = best; bi[t] = idx;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 256; i++) {
            if (bv[i] > best || (bv[i] == best && bi[i] < idx)) { best = bv[i]; idx = bi[i]; }
        }
        memcpy(&out[b * 2], &best, 4);
        out[b * 2 + 1] = idx;
    }
}

template <bool F32_SROW>
static void fk_plain8_sdot4_t(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                              const int8_t * xq, const float * xd, int xs,
                              float * y, int M, int K, int B, int y_stride) {
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_plain8_sdot4<F32_SROW, 1, 4>), dim3((uint32_t) M, 1), dim3(128), 0, s,
                           u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
    } else if (B <= 8 && M % SDOT4_ROWS == 0 && K % (16 * 32 * SDOT4_PREFETCH) == 0) {
        hipLaunchKernelGGL((k_fitq_plain8_sdot4_rowtile<F32_SROW, SDOT4_ROWS, SDOT4_TOKENS, SDOT4_PREFETCH>),
                           dim3((uint32_t) (M / SDOT4_ROWS),
                                (uint32_t) ((B + SDOT4_TOKENS - 1) / SDOT4_TOKENS)),
                           dim3(32 * SDOT4_TOKENS), 0, s,
                           u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
    } else if (B <= 16) {
        hipLaunchKernelGGL((k_fitq_plain8_sdot4<F32_SROW, 4, 1>),
                           dim3((uint32_t) ((M + 3) / 4), (uint32_t) ((B + 3) / 4)), dim3(128), 0, s,
                           u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_plain8_sdot4<F32_SROW, 16, 1>),
                           dim3((uint32_t) ((M + 3) / 4), (uint32_t) ((B + 15) / 16)), dim3(128), 0, s,
                           u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
    }
}

template <bool F32_SROW>
static void fk_hc_up_combine_t(hipStream_t s, const uint8_t * u8_w, const void * s_row, const uint32_t * out_signs,
                      const int8_t * xq, const float * xd, int xs,
                      const float * normed, float * mixed, int H, int hc_rank, int B) {
    const uint32_t gx = (uint32_t) (H / 128);
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 1, 8, false>), dim3(gx, 1), dim3(1024), 0, s,
                           u8_w, s_row, out_signs, xq, xd, xs,
                           nullptr, nullptr, nullptr, normed, mixed, H, hc_rank, B,
                           nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr);
    } else if (B <= 16) {
        hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 4, 4, false>), dim3(gx, (uint32_t) ((B + 3) / 4)), dim3(512), 0, s,
                           u8_w, s_row, out_signs, xq, xd, xs,
                           nullptr, nullptr, nullptr, normed, mixed, H, hc_rank, B,
                           nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr);
    } else {
        hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 16, 4, false>), dim3(gx, (uint32_t) ((B + 15) / 16)), dim3(512), 0, s,
                           u8_w, s_row, out_signs, xq, xd, xs,
                           nullptr, nullptr, nullptr, normed, mixed, H, hc_rank, B,
                           nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr);
    }
}

template <bool F32_SROW>
static int fk_hc_du_combine_t(hipStream_t s, float * x, const uint16_t * hc_norm_w,
                     const uint16_t * w_inject, const uint32_t * sign_in,
                     float * normed, float * inj_out, int8_t * xq, float * xd, int xs,
                     const float * own_out, const uint64_t * my_scratch, const uint64_t * my_flags,
                     uint32_t * recv_seq, int my_rank, int tp, int B, int spin_limit, int * err,
                     const uint8_t * w_dn_u8, const void * w_dn_srow, float * hc_lora,
                     int hc_rank, int K,
                     uint32_t * ready, uint32_t * produced, uint32_t * consumed,
                     uint32_t * lora_done, uint32_t * lora_ack,
                     const uint8_t * w_up_u8, const void * w_up_srow,
                     const uint32_t * up_sout, const uint32_t * down_sout,
                     const uint32_t * up_sin,
                     const uint32_t * push_signs, int do_had_out128, float * push_own,
                     uint32_t * push_seq, uint32_t * arrival_cnt, uint32_t * local_row_hash,
                     uint64_t * peer0_scratch, uint64_t * peer0_flags,
                     uint64_t * peer1_scratch, uint64_t * peer1_flags, int do_push,
                     float * mixed, int H,
                     const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                     int q_xs, uint32_t * q_done) {
    if (tp < 2 || B < 1 || B > 8 || H != 2048 || hc_rank != 256
        || K % (16 * 32 * SDOT4_PREFETCH) != 0) {
        return -1;
    }
    const int blocks = B + ((B + 1) >> 1) * HC_DU_DOWN_TILES + HC_DU_UP_TILES;
    const bool fuse_q = q_xq != nullptr && B >= 2;
    const int key = (tp == 2 ? 0 : 3) + (B == 1 ? 0 : (fuse_q ? 1 : 2));
    constexpr size_t SMEM = 8192 * sizeof(float);
    static int capacity[6][8];
    static bool cap_known[6][8];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) dev = 0;
    if (!cap_known[key][dev]) {
        int per_sm = 0, nsm = 0;
        hipDeviceGetAttribute(&nsm, hipDeviceAttributeMultiprocessorCount, dev);
        hipError_t occ;
        switch (key) {
        case 0:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 2, 1, 1, 8, false>, 1024, SMEM);
            break;
        case 1:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 2, 2, 4, 4, true>, 1024, SMEM);
            break;
        case 2:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 2, 2, 4, 4, false>, 1024, SMEM);
            break;
        case 3:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 3, 1, 1, 8, false>, 1024, SMEM);
            break;
        case 4:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 3, 2, 4, 4, true>, 1024, SMEM);
            break;
        default:
            occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_du_combine<F32_SROW, 3, 2, 4, 4, false>, 1024, SMEM);
            break;
        }
        capacity[key][dev] = (occ == hipSuccess) ? per_sm * nsm : 0;
        cap_known[key][dev] = true;
    }
    if (blocks > capacity[key][dev]) return -1;
#define HC_DU_LAUNCH(KERNEL)                                                                              \
    hipLaunchKernelGGL((KERNEL), dim3((uint32_t) blocks), dim3(1024), SMEM, s, x, hc_norm_w, w_inject,    \
                       sign_in, normed, inj_out, xq, xd, xs, own_out, my_scratch, my_flags, recv_seq, \
                       my_rank, spin_limit, err, push_signs, do_had_out128, push_own, push_seq,       \
                       arrival_cnt, local_row_hash, peer0_scratch, peer0_flags, peer1_scratch,        \
                       peer1_flags, do_push, w_dn_u8, w_dn_srow, hc_lora,          \
                       hc_rank, K, ready, produced, consumed, lora_done, lora_ack, w_up_u8,           \
                       (const _Float16 *) w_up_srow, up_sout, down_sout, up_sin, mixed, H, q_sign,    \
                       q_xq, q_xd, q_xtot, q_xs, q_done, B)
    if (B == 1) {
        if (tp == 2) HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 2, 1, 1, 8, false>));
        else HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 3, 1, 1, 8, false>));
        return 0;
    }
    if (fuse_q) {
        if (tp == 2) HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 2, 2, 4, 4, true>));
        else HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 3, 2, 4, 4, true>));
        return 1;
    }
    if (tp == 2) HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 2, 2, 4, 4, false>));
    else HC_DU_LAUNCH((k_fitq_hc_du_combine<F32_SROW, 3, 2, 4, 4, false>));
    return 0;
#undef HC_DU_LAUNCH
}

template <bool F32_SROW>
static int fk_hc_lora_up_combine_t(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                           const uint32_t * out_signs, const float * lora_in,
                           const uint32_t * down_out_signs, const uint32_t * up_in_signs,
                           const float * normed, float * mixed, int H, int hc_rank, int B,
                           const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                           int xs, uint32_t * q_done, int spin_limit, int * err) {
    const uint32_t gx = (uint32_t) (H / 128);
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 1, 8, true>), dim3(gx, 1), dim3(1024), 0, s,
                           u8_w, s_row, out_signs, nullptr, nullptr, 0,
                           lora_in, down_out_signs, up_in_signs, normed, mixed, H, hc_rank, B,
                           nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr);
        return 0;
    }
    const dim3 grid(gx, (uint32_t) ((B + 3) / 4));
    bool fuse_q = q_xq != nullptr && H == 2048 && B >= 2 && B <= 16;
    if (fuse_q) {
        static int capacity[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) dev = 0;
        if (capacity[dev] < 0) {
            int per_sm = 0, nsm = 0;
            hipDeviceGetAttribute(&nsm, hipDeviceAttributeMultiprocessorCount, dev);
            const hipError_t occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, k_fitq_hc_up_combine_impl<F32_SROW, 4, 4, true>, 512, 0);
            capacity[dev] = (occ == hipSuccess) ? per_sm * nsm : 0;
        }
        fuse_q = (int) (grid.x * grid.y) <= capacity[dev];
    }
    if (!fuse_q) {
        hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 4, 4, true>), grid, dim3(512), 0, s,
                           u8_w, s_row, out_signs, nullptr, nullptr, 0,
                           lora_in, down_out_signs, up_in_signs, normed, mixed, H, hc_rank, B,
                           nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr);
        return 0;
    }
    hipLaunchKernelGGL((k_fitq_hc_up_combine_impl<F32_SROW, 4, 4, true>), grid, dim3(512), 0, s,
                       u8_w, s_row, out_signs, nullptr, nullptr, 0,
                       lora_in, down_out_signs, up_in_signs, normed, mixed, H, hc_rank, B,
                       q_sign, q_xq, q_xd, q_xtot, xs, q_done, spin_limit, err);
    return 1;
}

template <bool F32_SROW>
static void fk_plain8_tiled_t(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                              const int8_t * xq, const float * xd, int xs, int b_off,
                              float * y, int64_t rows, int cols, int N, int y_stride) {
    const uint32_t ntr = (uint32_t) (rows / 16);
    hipLaunchKernelGGL((k_fitq_plain8_tiled<F32_SROW, 8>), dim3(1, ntr), dim3(256), 0, s,
                       (const uint4 *) u8_tiled, s_row, xq, xd, xs, b_off, y, cols, N, y_stride);
}

template <bool F32_SROW>
static void fk_plain8_tiled_had128_t(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                                     const float * x, const uint32_t * sign_bits,
                                     float * y, int64_t rows, int cols, int N, int y_stride) {
    if (N <= 8) {
        hipLaunchKernelGGL((k_fitq_plain8_tiled_had128<F32_SROW, 8, 8>), dim3(1, (uint32_t) (rows / 16)), dim3(256), 0, s,
                           (const uint4 *) u8_tiled, s_row, x, sign_bits, y, cols, N, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_plain8_tiled_had128<F32_SROW, 8, 16>), dim3(1, (uint32_t) (rows / 16)), dim3(256), 0, s,
                           (const uint4 *) u8_tiled, s_row, x, sign_bits, y, cols, N, y_stride);
    }
}

template <bool F32_SROW>
static void fk_plain8_tiled_m64_t(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                                  const int8_t * xq, const float * xd, int xs, int b_off,
                                  float * y, int64_t rows, int cols, int N, int y_stride) {
    const uint32_t ntr = (uint32_t) (rows / 16);
    const uint32_t ntb = (uint32_t) ((N + 63) / 64);
    hipLaunchKernelGGL((k_fitq_plain8_tiled_m64<F32_SROW>), dim3(ntb, ntr), dim3(256), 0, s,
                       (const uint4 *) u8_tiled, s_row, xq, xd, xs, b_off, y, cols, N, y_stride);
}

extern "C" {

void fk_embed_int8row(hipStream_t s, const uint8_t * u8_w, const void * scale, const int32_t * tokens,
                      float * out, int D, int B, int n_streams) {
    hipLaunchKernelGGL(k_fitq_embed_int8row, dim3((uint32_t) ((D + 127) / 128), (uint32_t) B), dim3(128), 0, s,
                       u8_w, (const _Float16 *) scale, tokens, out, D, n_streams);
}

void fk_bf16_gemm(hipStream_t s, const uint16_t * w, const float * x, float * y,
                  int M, int K, int B, int y_stride) {
    if (B >= 64 && M >= 64 && (M & 31) == 0 && (K & 31) == 0) {
        hipLaunchKernelGGL(k_fitq_bf16_wmma_32x32,
                           dim3((uint32_t) ((B + 31) / 32), (uint32_t) (M / 32)), dim3(128), 0, s,
                           w, x, y, K, B, y_stride);
        return;
    }
    if (M < 64) {
        if (B == 1) {
            hipLaunchKernelGGL((k_fitq_bf16_gemm_smallm<1>), dim3((uint32_t) M, 1), dim3(256), 0, s,
                               w, x, y, K, B, y_stride);
        } else {
            hipLaunchKernelGGL((k_fitq_bf16_gemm_smallm<8>), dim3((uint32_t) M, (uint32_t) ((B + 7) / 8)), dim3(256), 0, s,
                               w, x, y, K, B, y_stride);
        }
    } else if (B == 1) {
        hipLaunchKernelGGL((k_fitq_bf16_gemm_4w<1>), dim3((uint32_t) ((M + 3) / 4), 1), dim3(128), 0, s,
                           w, x, y, M, K, B, y_stride);
    } else if (B <= 16) {
        hipLaunchKernelGGL((k_fitq_bf16_gemm_4w<4>), dim3((uint32_t) ((M + 3) / 4), (uint32_t) ((B + 3) / 4)), dim3(128), 0, s,
                           w, x, y, M, K, B, y_stride);
    } else {
        hipLaunchKernelGGL((k_fitq_bf16_gemm_4w<16>), dim3((uint32_t) ((M + 3) / 4), (uint32_t) ((B + 15) / 16)), dim3(128), 0, s,
                           w, x, y, M, K, B, y_stride);
    }
}

void fk_hc_norm(hipStream_t s, const float * x, const uint16_t * w, float * normed, float * scaled,
                int H, int B, float eps) {
    hipLaunchKernelGGL(k_fitq_hc_norm, dim3(4, (uint32_t) B), dim3(256), 0, s, x, w, normed, scaled, H, eps);
}

void fk_rmsnorm(hipStream_t s, const float * x, const uint16_t * w, float * out,
                int H, int B, float eps, int zero_centered) {
    hipLaunchKernelGGL(k_fitq_rmsnorm, dim3((uint32_t) B), dim3(512), 0, s, x, w, out, H, eps, zero_centered);
}

void fk_swiglu_split(hipStream_t s, const float * gu, float * out, int inter, int B) {
    const int64_t total = (int64_t) B * inter;
    hipLaunchKernelGGL(k_fitq_swiglu_split, dim3((uint32_t) ((total + 255) / 256)), dim3(256), 0, s,
                       gu, out, inter, B);
}

void fk_silu_inplace(hipStream_t s, float * x, int n) {
    hipLaunchKernelGGL(k_fitq_silu_inplace, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, s, x, n);
}

void fk_hc_mix_combine(hipStream_t s, const float * mix_logits, const float * normed, float * mixed, int H, int B) {
    hipLaunchKernelGGL(k_fitq_hc_mix_combine, dim3((uint32_t) ((H + 255) / 256), (uint32_t) B), dim3(256), 0, s,
                       mix_logits, normed, mixed, H);
}

void fk_ple_gather_t4(hipStream_t s, const uint32_t * const * shard_streams, const void * const * shard_scales,
                      const int64_t * row_ids, float * out, int shard_base, int n_local_shards,
                      int shard_rows, int ple_heads, float unit, int B) {
    hipLaunchKernelGGL(k_fitq_ple_gather_t4, dim3((uint32_t) ple_heads, (uint32_t) B), dim3(32), 0, s,
                       shard_streams, (const _Float16 * const *) shard_scales, row_ids, out,
                       shard_base, n_local_shards, shard_rows, ple_heads, unit);
}

void fk_ple_gather_int8row(hipStream_t s, const uint8_t * const * shard_row_data,
                           const void * const * shard_scales, const int64_t * row_ids, float * out,
                           int shard_base, int n_local_shards, int shard_rows, int ple_heads, int B) {
    hipLaunchKernelGGL(k_fitq_ple_gather_int8row, dim3((uint32_t) ple_heads, (uint32_t) B), dim3(32), 0, s,
                       shard_row_data, (const _Float16 * const *) shard_scales, row_ids, out,
                       shard_base, n_local_shards, shard_rows, ple_heads);
}

void fk_ple_gate(hipStream_t s, const float * key_raw, const float * val, const float * hidden,
                 const uint16_t * n_key, const uint16_t * n_qry, const uint16_t * n_conv,
                 float * gated_val, float * gv_norm, int H, int B, float eps) {
    hipLaunchKernelGGL(k_fitq_ple_gate, dim3(4, (uint32_t) B), dim3(256), 0, s,
                       key_raw, val, hidden, n_key, n_qry, n_conv, gated_val, gv_norm, H, eps);
}

void fk_ple_conv_add(hipStream_t s, const float * gated_val, const float * gv_norm, const uint16_t * conv_w,
                     float * conv_state, float * verify_dst, float * hidden, int hc_dim, int B,
                     const int32_t * pos_ptr, const int32_t * slot_ptr, int slot_stride, int commit) {
    hipLaunchKernelGGL(k_fitq_ple_conv_add, dim3((uint32_t) ((hc_dim + 255) / 256)), dim3(256), 0, s,
                       gated_val, gv_norm, conv_w, conv_state, verify_dst, hidden, hc_dim, B,
                       pos_ptr, slot_ptr, slot_stride, commit);
}

void fk_gdn_conv(hipStream_t s, const float * qkv_in, const uint16_t * conv_w, float * conv_state,
                 float * verify_dst, float * qkv_out, int conv_dim, int in_stride, int B,
                 const int32_t * pos_ptr, const int32_t * slot_ptr, int slot_stride, int commit) {
    hipLaunchKernelGGL(k_fitq_gdn_conv, dim3((uint32_t) ((conv_dim + 255) / 256)), dim3(256), 0, s,
                       qkv_in, conv_w, conv_state, verify_dst, qkv_out, conv_dim, in_stride, B,
                       pos_ptr, slot_ptr, slot_stride, commit);
}

void fk_gdn_wy_prefill(hipStream_t s, void * state, const float * qkv, const float * z,
                       const float * a_in, const float * b_in, const uint16_t * a_log,
                       const uint16_t * dt_bias, const uint16_t * norm_w, float * out,
                       uint16_t * wy_w, float * wy_u, uint16_t * wy_q, uint16_t * wy_k,
                       uint16_t * wy_qk, float * wy_g_end,
                       int hk, int hv, int z_stride, int ab_stride,
                       int B, float eps, int gate_is_silu) {
    const uint32_t n_chunks = (uint32_t) ((B + 63) / 64);
    hipLaunchKernelGGL(k_fitq_gdn_wy_prep, dim3((uint32_t) hv, n_chunks), dim3(128), 0, s,
                       qkv, a_in, b_in, a_log, dt_bias, wy_w, wy_u, wy_q, wy_k, wy_qk, wy_g_end,
                       hk, hv, ab_stride, B, eps);
    hipLaunchKernelGGL(k_fitq_gdn_wy_scan, dim3((uint32_t) hv, 4), dim3(128), 0, s,
                       (_Float16 *) state, wy_w, wy_u, wy_q, wy_k, wy_qk, wy_g_end, out, hv, B);
    hipLaunchKernelGGL(k_fitq_gdn_norm_gate, dim3((uint32_t) hv, (uint32_t) B), dim3(32), 0, s,
                       out, z, norm_w, hv, z_stride, eps, gate_is_silu);
}

// Returns 1 when the out_proj's rotated quant rode the norm/gate launch's epilogue, 0 otherwise.
int fk_gdn_step(hipStream_t s, void * state, float * verify_k, float * verify_v, float * verify_db,
                const float * qkv, const float * z,
                const float * a_in, const float * b_in, const uint16_t * a_log, const uint16_t * dt_bias,
                const uint16_t * norm_w, float * out, int hk, int hv, int z_stride, int ab_stride,
                int B, float eps, int commit, int gate_is_silu,
                const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot, int q_xs,
                uint32_t * q_done, int spin_limit, int * err,
                const int32_t * slot_ptr, int slot_stride) {
    hipLaunchKernelGGL(k_fitq_gdn_col4, dim3((uint32_t) hv, 4), dim3(128), 0, s,
                       (_Float16 *) state, verify_k, verify_v, verify_db, qkv, a_in, b_in,
                       a_log, dt_bias, out, hk, hv, ab_stride, B, eps, commit,
                       slot_ptr, (int64_t) slot_stride);
    const bool fuse_q = q_xq != nullptr && hv == 16 && B >= 2 && B <= 16;
    if (fuse_q) {
        // One spare row: a grid that exactly fills the machine runs ~65% slower on gfx1201.
        hipLaunchKernelGGL(k_fitq_gdn_norm_gate_quant, dim3((uint32_t) hv, (uint32_t) (B + 1)),
                           dim3(1024), 0, s, out, z, norm_w, hv, z_stride, eps, gate_is_silu, B,
                           q_sign, q_xq, q_xd, q_xtot, q_xs, q_done, spin_limit, err);
        return 1;
    }
    hipLaunchKernelGGL(k_fitq_gdn_norm_gate, dim3((uint32_t) hv, (uint32_t) B), dim3(32), 0, s,
                       out, z, norm_w, hv, z_stride, eps, gate_is_silu);
    return 0;
}

void fk_commit_verify(hipStream_t s, void * gdn_states, float * gdn_conv_states,
                      const float * verify_gdn_conv_in, const float * verify_gdn_k,
                      const float * verify_gdn_v, const float * verify_gdn_db,
                      float * ple_conv_state, const float * verify_ple_gvn,
                      float * idx_k_tail, const float * verify_idx_tail_steps,
                      const int32_t * commit_meta,
                      int n_gdn_layers, int hk, int hv, int conv_dim, int conv_ring,
                      int hc_dim, int n_qsa_layers, int idx_tail_elems, int verify_max_b,
                      int n_slots) {
    const uint32_t gx = (uint32_t) (hv > 16 ? hv : 16);
    const uint32_t gy = (uint32_t) (n_gdn_layers + 1);
    hipLaunchKernelGGL(k_fitq_commit_verify, dim3(gx, gy), dim3(512), 0, s,
                       (_Float16 *) gdn_states, gdn_conv_states, verify_gdn_conv_in,
                       verify_gdn_k, verify_gdn_v, verify_gdn_db,
                       ple_conv_state, verify_ple_gvn,
                       idx_k_tail, verify_idx_tail_steps, commit_meta,
                       n_gdn_layers, hk, hv, conv_dim, conv_ring,
                       hc_dim, n_qsa_layers, idx_tail_elems, verify_max_b, n_slots);
}

void fk_commit_conv_ring(hipStream_t s, float * ring, const float * src,
                         int dim, int src_stride, int ring_len, int pos0, int n_accept) {
    hipLaunchKernelGGL(k_fitq_commit_conv_ring, dim3((uint32_t) ((dim + 255) / 256)), dim3(256), 0, s,
                       ring, src, dim, src_stride, ring_len, pos0, n_accept);
}

void fk_df2_cat5(hipStream_t s, const float * taps, int tap_stride_rows, float * out, int m) {
    hipLaunchKernelGGL(k_df2_cat5, dim3((uint32_t) m, 40), dim3(256), 0, s, taps, tap_stride_rows, out);
}

void fk_df2_rms(hipStream_t s, const float * x, const uint16_t * gain, float * out, int D, int rows, float eps) {
    hipLaunchKernelGGL(k_df2_rms, dim3((uint32_t) rows), dim3(256), 0, s, x, gain, out, D, eps);
}

void fk_df2_hnr(hipStream_t s, float * x, int ld, const uint16_t * gain, int rows, int heads,
                const int32_t * pos0_ptr, float eps) {
    hipLaunchKernelGGL(k_df2_hnr, dim3((uint32_t) rows, (uint32_t) heads), dim3(64), 0, s,
                       x, ld, gain, pos0_ptr, eps);
}

void fk_df2_qk_hnr(hipStream_t s, float * q, float * k, const uint16_t * q_gain, const uint16_t * k_gain,
                   int rows, int hq, int hkv, const int32_t * pos0_ptr, float eps) {
    hipLaunchKernelGGL(k_df2_qk_hnr, dim3((uint32_t) rows, (uint32_t) (hq + hkv)), dim3(64), 0, s,
                       q, k, q_gain, k_gain, hq, hkv, pos0_ptr, eps);
}

void fk_df2_ring_write(hipStream_t s, const float * src, void * ring, int rows, int kv_dim,
                       const int32_t * pos0_ptr) {
    hipLaunchKernelGGL(k_df2_ring_write, dim3((uint32_t) rows), dim3((uint32_t) kv_dim), 0, s,
                       src, (_Float16 *) ring, kv_dim, pos0_ptr);
}

void fk_df2_embed_block(hipStream_t s, const uint8_t * u8_w, const void * scale,
                        const int32_t * anchor_id_ptr, int mask_id, float * out) {
    hipLaunchKernelGGL(k_df2_embed_block, dim3(16, 8), dim3(128), 0, s,
                       u8_w, (const _Float16 *) scale, anchor_id_ptr, mask_id, out);
}

void fk_df2_conv(hipStream_t s, const float * x, const float * cf, const uint16_t * base,
                 int side, float * out, int acc) {
    hipLaunchKernelGGL(k_df2_conv, dim3(8, 8), dim3(256), 0, s, x, cf, base, side, out, acc);
}

void fk_df2_conv_quant_3(hipStream_t s, const float * x, const float * cf, const uint16_t * base_w,
                         const uint32_t * s0, int8_t * xq0, float * xd0, float * xtot0,
                         const uint32_t * s1, int8_t * xq1, float * xd1, float * xtot1,
                         const uint32_t * s2, int8_t * xq2, float * xd2, float * xtot2, int xs) {
    hipLaunchKernelGGL((k_df2_conv_quant<3>), dim3(8), dim3(512), 0, s,
                       x, cf, base_w, s0, xq0, xd0, xtot0, s1, xq1, xd1, xtot1, s2, xq2, xd2, xtot2, xs);
}

void fk_df2_conv_quant_2(hipStream_t s, const float * x, const float * cf, const uint16_t * base_w,
                         const uint32_t * s0, int8_t * xq0, float * xd0, float * xtot0,
                         const uint32_t * s1, int8_t * xq1, float * xd1, float * xtot1, int xs) {
    hipLaunchKernelGGL((k_df2_conv_quant<2>), dim3(8), dim3(512), 0, s,
                       x, cf, base_w, s0, xq0, xd0, xtot0, s1, xq1, xd1, xtot1,
                       nullptr, nullptr, nullptr, nullptr, xs);
}

void fk_df2_qkv_packed(hipStream_t s,
                       const uint32_t * q_st, const void * q_sr, float q_unit,
                       const int8_t * q_xq, const float * q_xd, const float * q_xtot, float * q_out, int q_rows,
                       const uint32_t * k_st, const void * k_sr, float k_unit,
                       const int8_t * k_xq, const float * k_xd, const float * k_xtot, float * k_out, int kv_rows,
                       const uint32_t * v_st, const void * v_sr, float v_unit,
                       const int8_t * v_xq, const float * v_xd, const float * v_xtot, float * v_out, int xs,
                       int row_base) {
    const uint32_t total_tiles = (uint32_t) ((q_rows + 2 * kv_rows) / 16);
    hipLaunchKernelGGL(k_df2_qkv_packed, dim3(1, total_tiles), dim3(256), 0, s,
                       q_st, (const _Float16 *) q_sr, q_unit, q_xq, q_xd, q_xtot, q_out, q_rows,
                       k_st, (const _Float16 *) k_sr, k_unit, k_xq, k_xd, k_xtot, k_out, kv_rows,
                       v_st, (const _Float16 *) v_sr, v_unit, v_xq, v_xd, v_xtot, v_out, xs, row_base);
}

void fk_df2_gu_packed(hipStream_t s,
                      const uint32_t * g_st, const void * g_sr, float g_unit,
                      const int8_t * g_xq, const float * g_xd, const float * g_xtot, float * g_out,
                      const uint32_t * u_st, const void * u_sr, float u_unit,
                      const int8_t * u_xq, const float * u_xd, const float * u_xtot, float * u_out,
                      int ff_local, int xs, int row_base) {
    const uint32_t total_tiles = (uint32_t) ((2 * ff_local) / 16);
    hipLaunchKernelGGL(k_df2_gu_packed, dim3(1, total_tiles), dim3(256), 0, s,
                       g_st, (const _Float16 *) g_sr, g_unit, g_xq, g_xd, g_xtot, g_out,
                       u_st, (const _Float16 *) u_sr, u_unit, u_xq, u_xd, u_xtot, u_out, ff_local, xs,
                       row_base);
}

void fk_df2_qkv_packed_v2(hipStream_t s,
                          const uint32_t * q_st, const float * q_sr, float q_unit, int q_code,
                          const int8_t * q_xq, const float * q_xd, const float * q_xtot, float * q_out,
                          int q_rows,
                          const uint32_t * k_st, const float * k_sr, float k_unit, int k_code,
                          const int8_t * k_xq, const float * k_xd, const float * k_xtot, float * k_out,
                          int kv_rows,
                          const uint32_t * v_st, const float * v_sr, float v_unit, int v_code,
                          const int8_t * v_xq, const float * v_xd, const float * v_xtot, float * v_out,
                          int xs, int row_base) {
    const uint32_t total_tiles = (uint32_t) ((q_rows + 2 * kv_rows) / 16);
    hipLaunchKernelGGL(k_df2_qkv_packed_v2, dim3(1, total_tiles), dim3(256), 0, s,
                       q_st, q_sr, q_unit, q_code, q_xq, q_xd, q_xtot, q_out, q_rows,
                       k_st, k_sr, k_unit, k_code, k_xq, k_xd, k_xtot, k_out, kv_rows,
                       v_st, v_sr, v_unit, v_code, v_xq, v_xd, v_xtot, v_out, xs, row_base);
}

void fk_df2_gu_packed_v2(hipStream_t s,
                         const uint32_t * g_st, const float * g_sr, float g_unit, int g_code,
                         const int8_t * g_xq, const float * g_xd, const float * g_xtot, float * g_out,
                         const uint32_t * u_st, const float * u_sr, float u_unit, int u_code,
                         const int8_t * u_xq, const float * u_xd, const float * u_xtot, float * u_out,
                         int ff_local, int xs, int row_base) {
    const uint32_t total_tiles = (uint32_t) ((2 * ff_local) / 16);
    hipLaunchKernelGGL(k_df2_gu_packed_v2, dim3(1, total_tiles), dim3(256), 0, s,
                       g_st, g_sr, g_unit, g_code, g_xq, g_xd, g_xtot, g_out,
                       u_st, u_sr, u_unit, u_code, u_xq, u_xd, u_xtot, u_out, ff_local, xs, row_base);
}

void fk_df2_swiglu_quant(hipStream_t s, const float * mg, const float * mu, const uint32_t * down_sign_in,
                         int8_t * xq, float * xd, float * xtot, int ff_local, int xs) {
    hipLaunchKernelGGL(k_df2_swiglu_quant, dim3(8), dim3(512), 0, s,
                       mg, mu, down_sign_in, xq, xd, xtot, ff_local, xs);
}

void fk_df2_attn_quant(hipStream_t s, const float * q, const void * kr, const void * vr,
                       const float * bk, const float * bv, const uint32_t * o_sign_in,
                       int8_t * xq, float * xd, float * xtot, int hq_local, int hkv_local,
                       int xs, const int32_t * pos0_ptr) {
    hipLaunchKernelGGL(k_df2_attn_quant, dim3(8), dim3((uint32_t) (hq_local * 32)), 0, s,
                       q, (const _Float16 *) kr, (const _Float16 *) vr, bk, bv, o_sign_in,
                       xq, xd, xtot, hq_local, hkv_local, xs, pos0_ptr);
}

void fk_df2_p2p_allreduce_conv_add(hipStream_t s, const float * own_in, const float * cf, const uint16_t * base_w,
                                   float * h_inout, uint64_t * my_scratch, uint64_t * my_flags,
                                   uint32_t * seq_ctrs, uint64_t * peer_scratch, uint64_t * peer_flags,
                                   int spin_limit, int * err) {
    hipLaunchKernelGGL(k_df2_p2p_allreduce_conv_add, dim3(16), dim3(32), 0, s,
                       own_in, cf, base_w, h_inout, my_scratch, my_flags, seq_ctrs,
                       peer_scratch, peer_flags, spin_limit, err);
}

void fk_df2_top16_p2p_send(hipStream_t s, const int32_t * cand, const float * unary,
                           uint64_t * peer_buf, uint64_t * peer_flags, uint32_t * seq_ctr) {
    hipLaunchKernelGGL(k_df2_top16_p2p_send, dim3(1), dim3(128), 0, s,
                       cand, unary, peer_buf, peer_flags, seq_ctr);
}

void fk_df2_top16_p2p_merge(hipStream_t s, const int32_t * own_cand, const float * own_unary,
                            const uint64_t * my_buf, const uint64_t * my_flags, uint32_t * seq_ctr,
                            int32_t * out_cand, float * out_unary, int spin_limit, int * err) {
    hipLaunchKernelGGL(k_df2_top16_p2p_merge, dim3(1), dim3(224), 0, s,
                       own_cand, own_unary, my_buf, my_flags, seq_ctr, out_cand, out_unary, spin_limit, err);
}

void fk_moe_group(hipStream_t s, const int32_t * tok_idx, const int32_t * exp_ids,
                  int n_pairs, int n_local_experts,
                  int32_t * n_groups, int32_t * grp_exp, int32_t * grp_cnt,
                  int32_t * grp_pairs, int32_t * grp_toks, int32_t * pair_grp) {
    hipLaunchKernelGGL(k_fitq_moe_group, dim3(1), dim3(256), 0, s,
                       tok_idx, exp_ids, n_pairs, n_local_experts, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks,
                       pair_grp);
}

void fk_moe_grouped(hipStream_t s, const uint32_t * all_streams, const int64_t * exp_word_off,
                    const uint8_t * exp_is_t6, const void * all_srow, const float * exp_units,
                    int rows, int cols, int max_groups,
                    const int32_t * n_groups, const int32_t * grp_exp, const int32_t * grp_cnt,
                    const int32_t * grp_pairs, const int32_t * grp_toks,
                    const int8_t * xq, const float * xd, const float * xtot, int xs, float * y) {
    if (cols == 256) {
        const dim3 grid((uint32_t) ((rows + 63) / 64), (uint32_t) max_groups);
        hipLaunchKernelGGL(k_fitq_moe_grouped_k256, grid, dim3(128), 0, s,
                           all_streams, exp_word_off, exp_is_t6, (const _Float16 *) all_srow,
                           exp_units, rows, n_groups, grp_exp, grp_cnt, grp_pairs,
                           xq, xd, xtot, xs, y);
        return;
    }
    const dim3 grid((uint32_t) (rows / 16), (uint32_t) max_groups);
    hipLaunchKernelGGL((k_fitq_moe_grouped<4>), grid, dim3(128), 0, s,
                       all_streams, exp_word_off, exp_is_t6, (const _Float16 *) all_srow,
                       exp_units, rows, cols, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks,
                       xq, xd, xtot, xs, y);
}

void fk_df2_top16(hipStream_t s, const float * logits, int rows, int n, int vocab0,
                  int32_t * part_i, float * part_v,
                  int32_t * cand_out, float * unary_out) {
    hipLaunchKernelGGL(k_df2_top16_part, dim3(16, (uint32_t) rows), dim3(256), 0, s,
                       logits, n, vocab0, nullptr, part_i, part_v);
    hipLaunchKernelGGL(k_df2_top16_merge, dim3((uint32_t) rows), dim3(256), 0, s,
                       part_i, part_v, cand_out, unary_out);
}

void fk_df2_top16_indexed(hipStream_t s, const float * logits, int rows, int n,
                          const int32_t * vocab_ids, int32_t * part_i, float * part_v,
                          int32_t * cand_out, float * unary_out) {
    hipLaunchKernelGGL(k_df2_top16_part, dim3(16, (uint32_t) rows), dim3(256), 0, s,
                       logits, n, 0, vocab_ids, part_i, part_v);
    hipLaunchKernelGGL(k_df2_top16_merge, dim3((uint32_t) rows), dim3(256), 0, s,
                       part_i, part_v, cand_out, unary_out);
}

void fk_df2_selector_score(hipStream_t s, const uint16_t * pred_cb, const uint16_t * succ_cb,
                           const int32_t * cand, const float * unary, const float * hidden,
                           const int32_t * anchor_id_ptr, float * scores) {
    hipLaunchKernelGGL(k_df2_selector_score, dim3(7, 16), dim3(32), 0, s,
                       pred_cb, succ_cb, cand, unary, hidden, anchor_id_ptr, scores);
}

void fk_df2_walk(hipStream_t s, const float * scores, const int32_t * cand, int32_t * draft_ids) {
    hipLaunchKernelGGL(k_df2_walk, dim3(1), dim3(32), 0, s, scores, cand, draft_ids);
}

// Row-batched DFlash2 draft-pass wrappers: every kernel takes the draft rows as
// grid.x = n_slots * 8 (embed/conv heads) or n_slots * 7 (selector/final head).

void fk_df2_embed_block_rows(hipStream_t s, const uint8_t * u8_w, const void * scale,
                             const int32_t * meta, int mask_id, float * out, int rows) {
    hipLaunchKernelGGL(k_df2_embed_block_rows, dim3(16, (uint32_t) rows), dim3(128), 0, s,
                       u8_w, (const _Float16 *) scale, meta, mask_id, out);
}

void fk_df2_conv_quant_3_rows(hipStream_t s, const float * x, const float * cf, const uint16_t * base_w,
                              const uint32_t * s0, int8_t * xq0, float * xd0, float * xtot0,
                              const uint32_t * s1, int8_t * xq1, float * xd1, float * xtot1,
                              const uint32_t * s2, int8_t * xq2, float * xd2, float * xtot2,
                              int rows, int xs) {
    hipLaunchKernelGGL((k_df2_conv_quant_rows<3>), dim3((uint32_t) rows), dim3(512), 0, s,
                       x, cf, base_w, s0, xq0, xd0, xtot0, s1, xq1, xd1, xtot1, s2, xq2, xd2, xtot2, xs);
}

void fk_df2_conv_quant_2_rows(hipStream_t s, const float * x, const float * cf, const uint16_t * base_w,
                              const uint32_t * s0, int8_t * xq0, float * xd0, float * xtot0,
                              const uint32_t * s1, int8_t * xq1, float * xd1, float * xtot1,
                              const uint32_t * s2, int8_t * xq2, float * xd2, float * xtot2,
                              int rows, int xs) {
    hipLaunchKernelGGL((k_df2_conv_quant_rows<2>), dim3((uint32_t) rows), dim3(512), 0, s,
                       x, cf, base_w, s0, xq0, xd0, xtot0, s1, xq1, xd1, xtot1, s2, xq2, xd2, xtot2, xs);
}

void fk_df2_conv_quant_1_unrot_rows(hipStream_t s, const float * x, const float * cf,
                                    const uint16_t * base_w, int8_t * xq, float * xd,
                                    int rows, int xs) {
    hipLaunchKernelGGL((k_df2_conv_quant_rows<1, false>), dim3((uint32_t) rows), dim3(512), 0, s,
                       x, cf, base_w, nullptr, xq, xd, nullptr,
                       nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, nullptr, nullptr, xs);
}

void fk_df2_conv_rows(hipStream_t s, const float * x, const float * cf, const uint16_t * base,
                      int side, int rows, float * out, int acc) {
    hipLaunchKernelGGL(k_df2_conv_rows, dim3((uint32_t) rows, 8), dim3(256), 0, s,
                       x, cf, base, side, rows, out, acc);
}

void fk_df2_qk_hnr_rows(hipStream_t s, float * q, float * k, const uint16_t * q_gain, const uint16_t * k_gain,
                        int hq, int hkv, int rows, const int32_t * pos0_ptr, float eps) {
    hipLaunchKernelGGL(k_df2_qk_hnr_rows, dim3((uint32_t) rows, (uint32_t) (hq + hkv)), dim3(64), 0, s,
                       q, k, q_gain, k_gain, hq, hkv, rows, pos0_ptr, eps);
}

void fk_df2_attn_quant_rows(hipStream_t s, const float * q, const void * kr, const void * vr,
                            const float * bk, const float * bv, const uint32_t * o_sign_in,
                            int8_t * xq, float * xd, float * xtot, int hq_local, int hkv_local,
                            int rows, int xs, const int32_t * pos0_ptr, int slot_stride) {
    hipLaunchKernelGGL((k_df2_attn_quant_rows<true>), dim3((uint32_t) rows), dim3((uint32_t) (hq_local * 32)), 0, s,
                       q, (const _Float16 *) kr, (const _Float16 *) vr, bk, bv, o_sign_in, xq, xd, xtot,
                       hq_local, hkv_local, xs, pos0_ptr, slot_stride);
}

void fk_df2_attn_quant_unrot_rows(hipStream_t s, const float * q, const void * kr, const void * vr,
                                  const float * bk, const float * bv,
                                  int8_t * xq, float * xd, int hq_local, int hkv_local,
                                  int rows, int xs, const int32_t * pos0_ptr, int slot_stride) {
    hipLaunchKernelGGL((k_df2_attn_quant_rows<false>), dim3((uint32_t) rows), dim3((uint32_t) (hq_local * 32)), 0, s,
                       q, (const _Float16 *) kr, (const _Float16 *) vr, bk, bv, nullptr, xq, xd, nullptr,
                       hq_local, hkv_local, xs, pos0_ptr, slot_stride);
}

void fk_df2_swiglu_quant_rows(hipStream_t s, const float * mg, const float * mu, const uint32_t * down_sign_in,
                              int8_t * xq, float * xd, float * xtot, int ff_local, int rows, int xs) {
    hipLaunchKernelGGL((k_df2_swiglu_quant_rows<true>), dim3((uint32_t) rows), dim3(512), 0, s,
                       mg, mu, down_sign_in, xq, xd, xtot, ff_local, xs);
}

void fk_df2_swiglu_quant_unrot_rows(hipStream_t s, const float * mg, const float * mu,
                                    int8_t * xq, float * xd, int ff_local, int rows, int xs) {
    hipLaunchKernelGGL((k_df2_swiglu_quant_rows<false>), dim3((uint32_t) rows), dim3(512), 0, s,
                       mg, mu, nullptr, xq, xd, nullptr, ff_local, xs);
}

void fk_df2_rms_rows_gather(hipStream_t s, const float * x, const uint16_t * gain, float * out,
                            int D, int rows, int block_rows, float eps) {
    hipLaunchKernelGGL(k_df2_rms_rows_gather, dim3((uint32_t) rows), dim3(256), 0, s,
                       x, gain, out, D, rows, block_rows, eps);
}

void fk_df2_selector_score_rows(hipStream_t s, const uint16_t * pred_cb, const uint16_t * succ_cb,
                                const int32_t * cand, const float * unary, const float * hidden,
                                const int32_t * meta, float * scores, int n_slots) {
    hipLaunchKernelGGL(k_df2_selector_score_rows, dim3((uint32_t) (n_slots * 7), 16), dim3(32), 0, s,
                       pred_cb, succ_cb, cand, unary, hidden, meta, scores, n_slots);
}

void fk_df2_walk_rows(hipStream_t s, const float * scores, const int32_t * cand, int32_t * draft_ids,
                      int n_slots) {
    hipLaunchKernelGGL(k_df2_walk_rows, dim3((uint32_t) n_slots), dim3(32), 0, s, scores, cand, draft_ids, n_slots);
}

void fk_df2_top16_p2p_send_rows(hipStream_t s, const int32_t * cand, const float * unary,
                                uint64_t * peer_buf, uint64_t * peer_flags, uint32_t * seq_ctr, int n_buf) {
    hipLaunchKernelGGL(k_df2_top16_p2p_send_rows, dim3(1), dim3(128), 0, s,
                       cand, unary, peer_buf, peer_flags, seq_ctr, n_buf);
}

void fk_df2_top16_p2p_merge_rows(hipStream_t s, const int32_t * own_cand, const float * own_unary,
                                 const uint64_t * my_buf, const uint64_t * my_flags, uint32_t * seq_ctr,
                                 int32_t * out_cand, float * out_unary, int spin_limit, int * err, int n_buf) {
    hipLaunchKernelGGL(k_df2_top16_p2p_merge_rows, dim3(1), dim3(224), 0, s,
                       own_cand, own_unary, my_buf, my_flags, seq_ctr, out_cand, out_unary, spin_limit, err, n_buf);
}

void fk_qsa_prep(hipStream_t s, const float * qg_in, const float * k_in, const float * v_in,
                 const uint16_t * q_nw, const uint16_t * k_nw, float * q_out, void * kc, void * vc,
                 int hq, int hkv, int kv_stride, const int32_t * pos_ptr, const int32_t * slot_ptr,
                 const int32_t * page_table, int pages_per_slot, int rotary_dim, float rope_theta,
                 int B, float eps, int commit) {
    hipLaunchKernelGGL(k_fitq_qsa_prep, dim3((uint32_t) (hq + hkv), (uint32_t) B), dim3(256), 0, s,
                       qg_in, k_in, v_in, q_nw, k_nw, q_out, (_Float16 *) kc, (_Float16 *) vc,
                       hq, hkv, kv_stride, pos_ptr, slot_ptr, page_table, pages_per_slot,
                       rotary_dim, rope_theta, eps, commit);
}

void fk_qsa_attn(hipStream_t s, const float * q_in, const float * qg_in, const void * kc, const void * vc,
                 float * out, int hq, int hkv, int q_head_start, int kv_head_start, int kv_group_size,
                 const int32_t * pos_ptr, const int32_t * slot_ptr, const int32_t * page_table,
                 int pages_per_slot, int B) {
    if (B >= 64) {
        hipLaunchKernelGGL(k_fitq_qsa_attn_flash,
                           dim3((uint32_t) hq, (uint32_t) ((B + 15) / 16)), dim3(128), 0, s,
                           q_in, qg_in, (const _Float16 *) kc, (const _Float16 *) vc, out, hq, hkv,
                           q_head_start, kv_head_start, kv_group_size, pos_ptr, slot_ptr, page_table,
                           pages_per_slot, B);
        return;
    }
    hipLaunchKernelGGL(k_fitq_qsa_attn, dim3((uint32_t) hq, (uint32_t) B), dim3(32), 0, s,
                       q_in, qg_in, (const _Float16 *) kc, (const _Float16 *) vc, out, hq, hkv,
                       q_head_start, kv_head_start, kv_group_size, pos_ptr, slot_ptr, page_table,
                       pages_per_slot);
}

void fk_qsa_attn_split4(hipStream_t s, const float * q_in, const float * qg_in, const void * kc, const void * vc,
                        float * out, int hq, int hkv, int q_head_start, int kv_head_start, int kv_group_size,
                        const int32_t * pos_ptr, const int32_t * slot_ptr, const int32_t * page_table,
                        int pages_per_slot, int B) {
    hipLaunchKernelGGL(k_fitq_qsa_attn_split4, dim3((uint32_t) hq, (uint32_t) B), dim3(128), 0, s,
                       q_in, qg_in, (const _Float16 *) kc, (const _Float16 *) vc, out, hq, hkv,
                       q_head_start, kv_head_start, kv_group_size, pos_ptr, slot_ptr, page_table,
                       pages_per_slot);
}

void fk_qsa_idx_qk(hipStream_t s, const float * qk_in, const uint16_t * q_nw, float * q_out, float * k_out,
                   const int32_t * pos0_ptr, int B) {
    hipLaunchKernelGGL(k_fitq_qsa_idx_qk, dim3((uint32_t) B, 5), dim3(32), 0, s, qk_in, q_nw, q_out, k_out,
                       pos0_ptr, B);
}

void fk_qsa_idx_finalize(hipStream_t s, const float * k_raw, const uint16_t * k_nw, float * tail,
                         float * tail_steps, void * kc_out, const int32_t * pos_ptr,
                         const int32_t * slot_ptr, int groups_per_slot, int tail_stride, int B,
                         int commit) {
    hipLaunchKernelGGL(k_fitq_qsa_idx_finalize, dim3(1), dim3(128), 0, s, k_raw, k_nw, tail, tail_steps,
                       (_Float16 *) kc_out, pos_ptr, slot_ptr, groups_per_slot, tail_stride, B, commit);
}

void fk_qsa_idx_score(hipStream_t s, const float * idx_q, const void * kc, float * scores,
                      const int32_t * pos_ptr, const int32_t * slot_ptr, int groups_per_slot,
                      int B, int stride) {
    if (stride <= 0) return;
    int chunks = (stride + 63) / 64;
    if (chunks > 256) chunks = 256;
    hipLaunchKernelGGL(k_fitq_qsa_idx_score, dim3((uint32_t) chunks, (uint32_t) B), dim3(256), 0, s, idx_q,
                       (const _Float16 *) kc, scores, pos_ptr, slot_ptr, groups_per_slot, B, stride);
}

void fk_qsa_idx_topk(hipStream_t s, const float * scores, int32_t * sel, int32_t * sel_n,
                     const int32_t * pos0_ptr, int B, int stride) {
    hipLaunchKernelGGL(k_fitq_qsa_idx_topk, dim3((uint32_t) B), dim3(512), 0, s, scores, sel, sel_n,
                       pos0_ptr, B, stride);
}

void fk_qsa_attn_sparse(hipStream_t s, const float * q_in, const int32_t * sel, const int32_t * sel_n,
                        const void * kc, const void * vc, float * pm, float * pl, float * pacc, int hq,
                        int hkv, int q_head_start, int kv_head_start, int kv_group_size,
                        const int32_t * pos_ptr, const int32_t * slot_ptr,
                        const int32_t * page_table, int pages_per_slot, int B) {
    hipLaunchKernelGGL(k_fitq_qsa_attn_sparse, dim3((uint32_t) hq, 8, (uint32_t) B), dim3(32), 0, s, q_in,
                       sel, sel_n, (const _Float16 *) kc, (const _Float16 *) vc, pm, pl, pacc, hq, hkv,
                       q_head_start, kv_head_start, kv_group_size, pos_ptr, slot_ptr, page_table,
                       pages_per_slot, B);
}

void fk_qsa_attn_merge(hipStream_t s, const float * pm, const float * pl, const float * pacc,
                       const float * qg_in, float * out, int hq, int B) {
    hipLaunchKernelGGL(k_fitq_qsa_attn_merge, dim3((uint32_t) hq, (uint32_t) B), dim3(256), 0, s, pm, pl,
                       pacc, qg_in, out, hq, B);
}

void fk_moe_route(hipStream_t s, const float * logits, int32_t * tok_idx, int32_t * exp_ids,
                  float * exp_weights, int B, int n_experts, int top_k, int expert_start, int expert_end) {
    if (n_experts == 256 && top_k <= 16) {
        hipLaunchKernelGGL(k_fitq_moe_route_256, dim3((uint32_t) B), dim3(32), 0, s,
                           logits, tok_idx, exp_ids, exp_weights, top_k, expert_start, expert_end);
        return;
    }
    const int nthreads = ((n_experts + 31) / 32) * 32;
    hipLaunchKernelGGL(k_fitq_moe_route, dim3((uint32_t) B), dim3((uint32_t) nthreads), 0, s,
                       logits, tok_idx, exp_ids, exp_weights, n_experts, top_k, expert_start, expert_end);
}

void fk_moe_route_group(hipStream_t s, const float * logits, int32_t * tok_idx,
                        int32_t * exp_ids, float * exp_weights,
                        int32_t * n_groups, int32_t * grp_exp, int32_t * grp_cnt,
                        int32_t * grp_pairs, int32_t * grp_toks, int32_t * pair_grp,
                        int B, int top_k, int expert_start, int expert_end, int n_local_experts) {
    hipLaunchKernelGGL(k_fitq_moe_route_group_256, dim3(1), dim3(512), 0, s,
                       logits, tok_idx, exp_ids, exp_weights,
                       n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks, pair_grp,
                       B, top_k, expert_start, expert_end, n_local_experts);
}

void fk_moe_swiglu_had_quant(hipStream_t s, const float * gu_y, const uint32_t * gu_out_signs,
                             const uint32_t * down_in_signs, const int32_t * exp_ids,
                             int8_t * xq, float * xd, float * xtot, int xs, int n_pairs,
                             int inter_local, int down_rot_in) {
    hipLaunchKernelGGL(k_fitq_moe_swiglu_had_quant, dim3((uint32_t) n_pairs), dim3(128), 0, s,
                       gu_y, gu_out_signs, down_in_signs, exp_ids, xq, xd, xtot, xs, inter_local, down_rot_in, 128);
}

// One launch for the gate_up grouped GEMM and the swiglu epilogue when the whole persistent grid
// can be resident, otherwise the same two launches with the same output buffers.
void fk_moe_grouped_gu_swiglu(hipStream_t s, const uint32_t * all_streams, const int64_t * exp_word_off,
                              const uint8_t * exp_is_t6, const void * all_srow, const float * exp_units,
                              int rows, int cols, int max_groups,
                              const int32_t * n_groups, const int32_t * grp_exp, const int32_t * grp_cnt,
                              const int32_t * grp_pairs, const int32_t * grp_toks,
                              const int8_t * xq_in, const float * xd_in, const float * xtot_in, int xs,
                              float * y, const uint32_t * gu_out_signs, const uint32_t * down_in_signs,
                              const int32_t * exp_ids, int n_pairs,
                              int8_t * xq_out, float * xd_out, float * xtot_out, int inter_local,
                              int down_rot_in, uint32_t * pair_done, int spin_limit, int * err) {
    const size_t gemm_bytes = (4 * 2 * 16 * 8 + 4 * 2 * 48) * sizeof(float);
    const size_t swiglu_bytes = (size_t) (2 * inter_local + 4) * sizeof(float);
    const size_t smem = gemm_bytes > swiglu_bytes ? gemm_bytes : swiglu_bytes;
    const int n_tiles = rows / 16;
    static int capacity[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) dev = 0;
    if (capacity[dev] < 0) {
        int per_sm = 0, nsm = 0;
        hipDeviceGetAttribute(&nsm, hipDeviceAttributeMultiprocessorCount, dev);
        const hipError_t occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, k_fitq_moe_grouped_gu_swiglu, 128, smem);
        capacity[dev] = (occ == hipSuccess) ? per_sm * nsm : 0;
    }
    const int grid_rows = rows % 16 == 0 ? capacity[dev] / n_tiles : 0;
    if (grid_rows >= 4) {
        // A grid that exactly fills the machine runs ~65% slower than one with a spare row of
        // no-ops (measured on gfx1201 across kernels), so the extra row is always launched.
        const dim3 grid((uint32_t) n_tiles, (uint32_t) (grid_rows + 1));
        hipLaunchKernelGGL(k_fitq_moe_grouped_gu_swiglu, grid, dim3(128), smem, s,
                           all_streams, exp_word_off, exp_is_t6, (const _Float16 *) all_srow,
                           exp_units, rows, cols, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks,
                           xq_in, xd_in, xtot_in, xs, y, gu_out_signs, down_in_signs,
                           exp_ids, n_pairs, xq_out, xd_out, xtot_out, inter_local, down_rot_in,
                           pair_done, spin_limit, err, grid_rows);
        return;
    }
    fk_moe_grouped(s, all_streams, exp_word_off, exp_is_t6, all_srow, exp_units, rows, cols,
                   max_groups, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks, xq_in, xd_in,
                   xtot_in, xs, y);
    fk_moe_swiglu_had_quant(s, y, gu_out_signs, down_in_signs, exp_ids, xq_out, xd_out, xtot_out,
                            xs, n_pairs, inter_local, down_rot_in);
}

void fk_moe_swiglu_had_quant_v2(hipStream_t s, const float * gu_y, const uint32_t * gu_out_signs,
                                const uint32_t * down_in_signs, const int32_t * exp_ids,
                                int8_t * xq, float * xd, float * xtot, int xs, int n_pairs,
                                int inter_local, int down_rot_in, int gu_rot_out) {
    hipLaunchKernelGGL(k_fitq_moe_swiglu_had_quant, dim3((uint32_t) n_pairs), dim3(128), 0, s,
                       gu_y, gu_out_signs, down_in_signs, exp_ids, xq, xd, xtot, xs, inter_local,
                       down_rot_in, gu_rot_out);
}

void fk_moe_down_unrot_reduce(hipStream_t s, const float * down_y, const uint32_t * down_out_signs,
                              const int32_t * exp_ids, const float * exp_weights, float * mlp_out,
                              int hidden, int top_k, int B) {
    if (top_k == 8) {
        hipLaunchKernelGGL(k_fitq_moe_down_unrot_reduce_k8, dim3((uint32_t) (hidden / 128), (uint32_t) B),
                           dim3(128), 0, s, down_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden, 128);
        return;
    }
    hipLaunchKernelGGL(k_fitq_moe_down_unrot_reduce, dim3((uint32_t) (hidden / 128), (uint32_t) B), dim3(32), 0, s,
                       down_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden, top_k, 128);
}

void fk_moe_down_unrot_reduce_v2(hipStream_t s, const float * down_y, const uint32_t * down_out_signs,
                                 const int32_t * exp_ids, const float * exp_weights, float * mlp_out,
                                 int hidden, int top_k, int B, int down_rot_out) {
    if (top_k == 8) {
        hipLaunchKernelGGL(k_fitq_moe_down_unrot_reduce_k8, dim3((uint32_t) (hidden / 128), (uint32_t) B),
                           dim3(128), 0, s, down_y, down_out_signs, exp_ids, exp_weights, mlp_out,
                           hidden, down_rot_out);
        return;
    }
    hipLaunchKernelGGL(k_fitq_moe_down_unrot_reduce, dim3((uint32_t) (hidden / 128), (uint32_t) B), dim3(32), 0, s,
                       down_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden, top_k, down_rot_out);
}

// The routed MoE back half in one launch when the batch is in the fused window, the reduce is the
// top-8 form and the whole persistent grid fits resident; otherwise the same sequence of separate
// launches. `MOE_FUSE_MAX_BATCH` must match `engine.rs`'s choice of counter allocation, which
// sizes the per-pair release counters by this window x top_k and the per-token reduce ack by this
// window; the kernel indexes pair counters p < b*top_k and token counters tok < b, so raising
// this past the Rust constant would index them out of bounds. The CPU contract test in
// geom_tests.rs asserts the two constants agree through `fk_moe_fuse_max_batch`.
constexpr int MOE_FUSE_MAX_BATCH = 64;

int fk_moe_fuse_max_batch(void) { return MOE_FUSE_MAX_BATCH; }

int fk_hc_lora_up_combine(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                           const uint32_t * out_signs, const float * lora_in,
                           const uint32_t * down_out_signs, const uint32_t * up_in_signs,
                           const float * normed, float * mixed, int H, int hc_rank, int B,
                           const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                           int xs, uint32_t * q_done, int spin_limit, int * err) {
    return fk_hc_lora_up_combine_t<false>(s, u8_w, s_row, out_signs, lora_in, down_out_signs, up_in_signs, normed, mixed, H, hc_rank, B, q_sign, q_xq, q_xd, q_xtot, xs, q_done, spin_limit, err);
}

int fk_hc_lora_up_combine_f32(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                           const uint32_t * out_signs, const float * lora_in,
                           const uint32_t * down_out_signs, const uint32_t * up_in_signs,
                           const float * normed, float * mixed, int H, int hc_rank, int B,
                           const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                           int xs, uint32_t * q_done, int spin_limit, int * err) {
    return fk_hc_lora_up_combine_t<true>(s, u8_w, s_row, out_signs, lora_in, down_out_signs, up_in_signs, normed, mixed, H, hc_rank, B, q_sign, q_xq, q_xd, q_xtot, xs, q_done, spin_limit, err);
}

void fk_shared_gate_up_swiglu_plain8(hipStream_t s, const uint8_t * gate_u8, const void * gate_srow,
                                     const uint8_t * up_u8, const void * up_srow,
                                     const uint16_t * w_gsc, const float * x_raw,
                                     const int8_t * xq, const float * xd, int xs,
                                     float * act, float * gsc_out, int sh_local, int K, int B);

void fk_moe_back_half(hipStream_t s, const uint32_t * gu_streams, const int64_t * gu_word_off,
                      const uint8_t * gu_is_t6, const void * gu_srow, const float * gu_units,
                      int rows, int cols, int max_groups,
                      const int32_t * n_groups, const int32_t * grp_exp, const int32_t * grp_cnt,
                      const int32_t * grp_pairs, const int32_t * grp_toks,
                      const int8_t * xq_in, const float * xd_in, const float * xtot_in, int xs,
                      float * gu_y, const uint32_t * gu_out_signs, const uint32_t * down_in_signs,
                      const int32_t * exp_ids, int n_pairs, int8_t * xq_act, float * xd_act,
                      float * xtot_act, int inter_local, int down_rot_in,
                      const uint32_t * dn_streams, const int64_t * dn_word_off,
                      const uint8_t * dn_is_t6, const void * dn_srow, const float * dn_units,
                      float * dn_y, const uint32_t * down_out_signs,
                      const float * exp_weights, float * mlp_out, int hidden, int b, int top_k,
                      uint32_t * pair_gu_done, const int32_t * pair_grp, uint32_t * grp_sw_done,
                      uint32_t * grp_sw_ack, uint32_t * pair_dn_done, uint32_t * tok_dn_ack,
                      const uint8_t * sh_gate_u8, const void * sh_gate_srow,
                      const uint8_t * sh_up_u8, const void * sh_up_srow,
                      const uint16_t * sh_w_gsc, const float * x_raw, float * sh_act,
                      float * sh_gsc, int sh_local, int spin_limit, int * err) {
    const int n_tiles = rows / 16;
    const int dn_tiles = (hidden + 63) / 64;
    size_t smem = (4 * 2 * 16 * 8 + 4 * 2 * 48) * sizeof(float);
    const size_t sw_bytes = (size_t) (2 * inter_local + 4) * sizeof(float);
    const size_t rd_bytes = 8 * 128 * sizeof(float);
    if (sw_bytes > smem) smem = sw_bytes;
    if (rd_bytes > smem) smem = rd_bytes;
    static int capacity[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) dev = 0;
    if (capacity[dev] < 0) {
        int per_sm = 0, nsm = 0;
        hipDeviceGetAttribute(&nsm, hipDeviceAttributeMultiprocessorCount, dev);
        const hipError_t occ = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, k_fitq_moe_back_half, 128, smem);
        capacity[dev] = (occ == hipSuccess) ? per_sm * nsm : 0;
    }
    const int grid_rows = capacity[dev] / n_tiles;
    if (b <= MOE_FUSE_MAX_BATCH && top_k == 8 && rows % 16 == 0 && hidden % 128 == 0
        && n_tiles == dn_tiles && grid_rows >= 4) {
        const dim3 grid((uint32_t) n_tiles, (uint32_t) (grid_rows + 1));
        hipLaunchKernelGGL(k_fitq_moe_back_half, grid, dim3(128), smem, s,
                           gu_streams, gu_word_off, gu_is_t6, (const _Float16 *) gu_srow, gu_units,
                           rows, cols, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks,
                           xq_in, xd_in, xtot_in, xs, gu_y, gu_out_signs, down_in_signs,
                           exp_ids, n_pairs, xq_act, xd_act, xtot_act, inter_local, down_rot_in,
                           dn_streams, dn_word_off, dn_is_t6, (const _Float16 *) dn_srow, dn_units,
                           dn_y, down_out_signs, exp_weights, mlp_out, hidden, b,
                           pair_gu_done, pair_grp, grp_sw_done, grp_sw_ack, pair_dn_done,
                           tok_dn_ack, (const uint8_t *) sh_gate_u8,
                           (const _Float16 *) sh_gate_srow, (const uint8_t *) sh_up_u8,
                           (const _Float16 *) sh_up_srow, sh_w_gsc, x_raw, sh_act, sh_gsc,
                           sh_local, spin_limit, err, grid_rows);
        return;
    }
    if (b <= MOE_FUSE_MAX_BATCH) {
        fk_moe_grouped_gu_swiglu(s, gu_streams, gu_word_off, gu_is_t6, gu_srow, gu_units, rows, cols,
                                 max_groups, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks, xq_in,
                                 xd_in, xtot_in, xs, gu_y, gu_out_signs, down_in_signs, exp_ids,
                                 n_pairs, xq_act, xd_act, xtot_act, inter_local, down_rot_in,
                                 pair_gu_done, spin_limit, err);
    } else {
        fk_moe_grouped(s, gu_streams, gu_word_off, gu_is_t6, gu_srow, gu_units, rows, cols,
                       max_groups, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks, xq_in, xd_in,
                       xtot_in, xs, gu_y);
        fk_moe_swiglu_had_quant(s, gu_y, gu_out_signs, down_in_signs, exp_ids, xq_act, xd_act,
                                xtot_act, xs, n_pairs, inter_local, down_rot_in);
    }
    fk_moe_grouped(s, dn_streams, dn_word_off, dn_is_t6, dn_srow, dn_units, hidden, inter_local,
                   max_groups, n_groups, grp_exp, grp_cnt, grp_pairs, grp_toks, xq_act, xd_act,
                   xtot_act, xs, dn_y);
    fk_moe_down_unrot_reduce(s, dn_y, down_out_signs, exp_ids, exp_weights, mlp_out, hidden, top_k, b);
    if (sh_local > 0) {
        fk_shared_gate_up_swiglu_plain8(s, sh_gate_u8, sh_gate_srow, sh_up_u8, sh_up_srow, sh_w_gsc,
                                        x_raw, xq_in, xd_in, xs, sh_act, sh_gsc, sh_local, cols, b);
    }
}

void fk_shared_swiglu(hipStream_t s, const float * gate, const float * up, float * act, int n) {
    hipLaunchKernelGGL(k_fitq_shared_swiglu, dim3((uint32_t) ((n + 255) / 256)), dim3(256), 0, s,
                       gate, up, act, n);
}

void fk_shared_gate_add(hipStream_t s, float * mlp_out, const float * shared_out,
                        const float * gate_scalar, int D, int B) {
    hipLaunchKernelGGL((k_fitq_shared_gate_add<false>), dim3((uint32_t) ((D + 255) / 256), (uint32_t) B), dim3(256), 0, s,
                       mlp_out, shared_out, gate_scalar, D);
}

void fk_hc_norm_quant_inject(hipStream_t s, const float * x, const uint16_t * hc_norm_w,
                             const uint16_t * w_inject, const uint32_t * sign_in,
                             float * normed, float * inj_out,
                             int8_t * xq, float * xd, float * xtot, int xs,
                             int H, int rot_in, int B, float eps) {
    if (H == 2048 && rot_in == 8192) {
        hipLaunchKernelGGL((k_fitq_hc_norm_quant_inject_impl<1>), dim3(1, (uint32_t) B), dim3(1024),
                           8192 * sizeof(float), s,
                           const_cast<float *>(x), hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xtot, xs,
                           nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr);
    } else {
        const int bsize = rot_in > 1 ? rot_in : (4 * H);
        hipLaunchKernelGGL(k_fitq_hc_norm_quant_inject_gen, dim3(1, (uint32_t) B), dim3(256),
                           (size_t) bsize * sizeof(float), s,
                           x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xtot, xs,
                           H, rot_in, eps);
    }
}

void fk_hc_norm_quant_inject_p2p_bf16(hipStream_t s, float * x, const uint16_t * hc_norm_w,
                                      const uint16_t * w_inject, const uint32_t * sign_in,
                                      float * normed, float * inj_out,
                                      int8_t * xq, float * xd, float * xtot, int xs,
                                      const float * own_out,
                                      const uint64_t * my_scratch, const uint64_t * my_flags,
                                      uint32_t * recv_seq, int my_rank, int tp, int B,
                                      int spin_limit, int * err) {
    if (tp == 2) {
        hipLaunchKernelGGL((k_fitq_hc_norm_quant_inject_impl<2>), dim3(1, (uint32_t) B), dim3(1024),
                           8192 * sizeof(float), s,
                           x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xtot, xs,
                           own_out, my_scratch, my_flags, recv_seq, my_rank, spin_limit, err);
    } else {
        hipLaunchKernelGGL((k_fitq_hc_norm_quant_inject_impl<3>), dim3(1, (uint32_t) B), dim3(1024),
                           8192 * sizeof(float), s,
                           x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xtot, xs,
                           own_out, my_scratch, my_flags, recv_seq, my_rank, spin_limit, err);
    }
}

void fk_p2p_push_bf16(hipStream_t s, float * own_inout, const uint32_t * out_signs, int do_had_out128,
                      uint32_t * push_seq, uint32_t * arrival_cnt, uint32_t * local_row_hash,
                      uint64_t * peer0_scratch, uint64_t * peer0_flags,
                      uint64_t * peer1_scratch, uint64_t * peer1_flags,
                      int H, int B, int my_rank, int tp) {
    const dim3 grid((uint32_t) (H / 128), (uint32_t) B);
    if (tp == 2) {
        if (do_had_out128) {
            hipLaunchKernelGGL((k_fitq_p2p_push_bf16<2, true>), grid, dim3(32), 0, s,
                               own_inout, out_signs, push_seq, arrival_cnt, local_row_hash,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, H, B, my_rank);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_push_bf16<2, false>), grid, dim3(32), 0, s,
                               own_inout, out_signs, push_seq, arrival_cnt, local_row_hash,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, H, B, my_rank);
        }
    } else {
        if (do_had_out128) {
            hipLaunchKernelGGL((k_fitq_p2p_push_bf16<3, true>), grid, dim3(32), 0, s,
                               own_inout, out_signs, push_seq, arrival_cnt, local_row_hash,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, H, B, my_rank);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_push_bf16<3, false>), grid, dim3(32), 0, s,
                               own_inout, out_signs, push_seq, arrival_cnt, local_row_hash,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, H, B, my_rank);
        }
    }
}

void fk_p2p_recv_bf16(hipStream_t s, const float * own_in, float * hidden, const float * inj_logits,
                      const uint64_t * my_scratch, const uint64_t * my_flags, uint32_t * recv_seq,
                      int H, int B, int my_rank, int tp, int hc_inject, int spin_limit, int * err) {
    const dim3 grid(1, (uint32_t) B);
    if (tp == 2) {
        if (hc_inject) {
            hipLaunchKernelGGL((k_fitq_p2p_recv_bf16<2, true>), grid, dim3(512), 0, s,
                               own_in, hidden, inj_logits, my_scratch, my_flags, recv_seq,
                               H, my_rank, spin_limit, err);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_recv_bf16<2, false>), grid, dim3(512), 0, s,
                               own_in, hidden, inj_logits, my_scratch, my_flags, recv_seq,
                               H, my_rank, spin_limit, err);
        }
    } else {
        if (hc_inject) {
            hipLaunchKernelGGL((k_fitq_p2p_recv_bf16<3, true>), grid, dim3(512), 0, s,
                               own_in, hidden, inj_logits, my_scratch, my_flags, recv_seq,
                               H, my_rank, spin_limit, err);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_recv_bf16<3, false>), grid, dim3(512), 0, s,
                               own_in, hidden, inj_logits, my_scratch, my_flags, recv_seq,
                               H, my_rank, spin_limit, err);
        }
    }
}

// HC w_down is a weight-streaming GEMV (256 x 8192 uint8 per call): ROWS weight rows per
// warp and one token per warp keep enough waves resident to stream it, and PREFETCH weight
// vectors hide the load latency. Measured 5.6 us against 12.4 us at the B=8 verify shape;
// past 8 tokens the token-loop mapping below is faster (14.0 against 32.7 us at B=16).


void fk_plain8_sdot4(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                     const int8_t * xq, const float * xd, int xs,
                     float * y, int M, int K, int B, int y_stride) {
    fk_plain8_sdot4_t<false>(s, u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
}

void fk_plain8_sdot4_f32(hipStream_t s, const uint8_t * u8_w, const void * s_row,
                         const int8_t * xq, const float * xd, int xs,
                         float * y, int M, int K, int B, int y_stride) {
    fk_plain8_sdot4_t<true>(s, u8_w, s_row, xq, xd, xs, y, M, K, B, y_stride);
}

void fk_hc_lora_act_quant(hipStream_t s, const float * lora_in, const uint32_t * down_out_signs,
                          const uint32_t * up_in_signs, int8_t * xq, float * xd, float * xtot, int xs,
                          int hc_rank, int down_rot_out, int up_rot_in, int B) {
    hipLaunchKernelGGL(k_fitq_hc_lora_act_quant, dim3((uint32_t) B), dim3(128), 0, s,
                       lora_in, down_out_signs, up_in_signs, xq, xd, xtot, xs,
                       hc_rank, down_rot_out, up_rot_in);
}


void fk_hc_up_combine(hipStream_t s, const uint8_t * u8_w, const void * s_row, const uint32_t * out_signs,
                      const int8_t * xq, const float * xd, int xs,
                      const float * normed, float * mixed, int H, int hc_rank, int B) {
    fk_hc_up_combine_t<false>(s, u8_w, s_row, out_signs, xq, xd, xs, normed, mixed, H, hc_rank, B);
}

void fk_hc_up_combine_f32(hipStream_t s, const uint8_t * u8_w, const void * s_row, const uint32_t * out_signs,
                          const int8_t * xq, const float * xd, int xs,
                          const float * normed, float * mixed, int H, int hc_rank, int B) {
    fk_hc_up_combine_t<true>(s, u8_w, s_row, out_signs, xq, xd, xs, normed, mixed, H, hc_rank, B);
}

// The whole HC side as one launch when the grid fits resident (every consumer tile spins on a
// producer, so a partially resident grid would deadlock). Returns 1 when the next projection's
// rotated quant rode the up tiles' epilogue, 0 when it launched without one, and -1 when the
// shape or the occupancy gate says to keep the separate launches.
int fk_hc_du_combine(hipStream_t s, float * x, const uint16_t * hc_norm_w,
                     const uint16_t * w_inject, const uint32_t * sign_in,
                     float * normed, float * inj_out, int8_t * xq, float * xd, int xs,
                     const float * own_out, const uint64_t * my_scratch, const uint64_t * my_flags,
                     uint32_t * recv_seq, int my_rank, int tp, int B, int spin_limit, int * err,
                     const uint8_t * w_dn_u8, const void * w_dn_srow, float * hc_lora,
                     int hc_rank, int K,
                     uint32_t * ready, uint32_t * produced, uint32_t * consumed,
                     uint32_t * lora_done, uint32_t * lora_ack,
                     const uint8_t * w_up_u8, const void * w_up_srow,
                     const uint32_t * up_sout, const uint32_t * down_sout,
                     const uint32_t * up_sin,
                     const uint32_t * push_signs, int do_had_out128, float * push_own,
                     uint32_t * push_seq, uint32_t * arrival_cnt, uint32_t * local_row_hash,
                     uint64_t * peer0_scratch, uint64_t * peer0_flags,
                     uint64_t * peer1_scratch, uint64_t * peer1_flags, int do_push,
                     float * mixed, int H,
                     const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                     int q_xs, uint32_t * q_done) {
    return fk_hc_du_combine_t<false>(s, x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xs, own_out, my_scratch, my_flags, recv_seq, my_rank, tp, B, spin_limit, err, w_dn_u8, w_dn_srow, hc_lora, hc_rank, K, ready, produced, consumed, lora_done, lora_ack, w_up_u8, w_up_srow, up_sout, down_sout, up_sin, push_signs, do_had_out128, push_own, push_seq, arrival_cnt, local_row_hash, peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, do_push, mixed, H, q_sign, q_xq, q_xd, q_xtot, q_xs, q_done);
}

int fk_hc_du_combine_f32(hipStream_t s, float * x, const uint16_t * hc_norm_w,
                     const uint16_t * w_inject, const uint32_t * sign_in,
                     float * normed, float * inj_out, int8_t * xq, float * xd, int xs,
                     const float * own_out, const uint64_t * my_scratch, const uint64_t * my_flags,
                     uint32_t * recv_seq, int my_rank, int tp, int B, int spin_limit, int * err,
                     const uint8_t * w_dn_u8, const void * w_dn_srow, float * hc_lora,
                     int hc_rank, int K,
                     uint32_t * ready, uint32_t * produced, uint32_t * consumed,
                     uint32_t * lora_done, uint32_t * lora_ack,
                     const uint8_t * w_up_u8, const void * w_up_srow,
                     const uint32_t * up_sout, const uint32_t * down_sout,
                     const uint32_t * up_sin,
                     const uint32_t * push_signs, int do_had_out128, float * push_own,
                     uint32_t * push_seq, uint32_t * arrival_cnt, uint32_t * local_row_hash,
                     uint64_t * peer0_scratch, uint64_t * peer0_flags,
                     uint64_t * peer1_scratch, uint64_t * peer1_flags, int do_push,
                     float * mixed, int H,
                     const uint32_t * q_sign, int8_t * q_xq, float * q_xd, float * q_xtot,
                     int q_xs, uint32_t * q_done) {
    return fk_hc_du_combine_t<true>(s, x, hc_norm_w, w_inject, sign_in, normed, inj_out, xq, xd, xs, own_out, my_scratch, my_flags, recv_seq, my_rank, tp, B, spin_limit, err, w_dn_u8, w_dn_srow, hc_lora, hc_rank, K, ready, produced, consumed, lora_done, lora_ack, w_up_u8, w_up_srow, up_sout, down_sout, up_sin, push_signs, do_had_out128, push_own, push_seq, arrival_cnt, local_row_hash, peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, do_push, mixed, H, q_sign, q_xq, q_xd, q_xtot, q_xs, q_done);
}

// Returns 1 when the next projection's rotated quant rode this launch's epilogue, 0 when the
// caller still has to launch it. The epilogue's worker blocks wait on the peers of their own row,
// so it is only attached when the whole grid fits resident.

void fk_shared_gate_up_swiglu_plain8(hipStream_t s, const uint8_t * gate_u8, const void * gate_srow,
                                     const uint8_t * up_u8, const void * up_srow,
                                     const uint16_t * w_gsc, const float * x_raw,
                                     const int8_t * xq, const float * xd, int xs,
                                     float * act, float * gsc_out, int sh_local, int K, int B) {
    const uint32_t gx = (uint32_t) ((sh_local + 3) / 4 + 1);
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_plain8_sdot4<1>), dim3(gx, 1), dim3(128), 0, s,
                           gate_u8, (const _Float16 *) gate_srow, up_u8, (const _Float16 *) up_srow,
                           w_gsc, x_raw, xq, xd, xs, act, gsc_out, sh_local, K, B);
    } else if (B <= 16) {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_plain8_sdot4<4>), dim3(gx, (uint32_t) ((B + 3) / 4)), dim3(128), 0, s,
                           gate_u8, (const _Float16 *) gate_srow, up_u8, (const _Float16 *) up_srow,
                           w_gsc, x_raw, xq, xd, xs, act, gsc_out, sh_local, K, B);
    } else {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_plain8_sdot4<16>), dim3(gx, (uint32_t) ((B + 15) / 16)), dim3(128), 0, s,
                           gate_u8, (const _Float16 *) gate_srow, up_u8, (const _Float16 *) up_srow,
                           w_gsc, x_raw, xq, xd, xs, act, gsc_out, sh_local, K, B);
    }
}

void fk_shared_down_add_plain8(hipStream_t s, const uint8_t * down_u8, const void * down_srow,
                               const float * act, const float * gsc, float * own_out,
                               int M, int sh_local, int B, int rot_in_128,
                               int push_tp, int my_rank,
                               uint32_t * push_seq, uint32_t * arrival_cnt, uint32_t * local_row_hash,
                               uint64_t * peer0_scratch, uint64_t * peer0_flags,
                               uint64_t * peer1_scratch, uint64_t * peer1_flags) {
    const dim3 grid((uint32_t) (M / 16), (uint32_t) ((B + 15) / 16));
    if (push_tp == 2 && B <= P2P_BF16_MAX_B) {
        hipLaunchKernelGGL((k_fitq_shared_down_add_plain8<2>), grid, dim3(128), 0, s,
                           (const uint4 *) down_u8, (const _Float16 *) down_srow,
                           act, gsc, own_out, M, sh_local, B, rot_in_128,
                           push_seq, arrival_cnt, local_row_hash,
                           peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, my_rank);
    } else if (push_tp == 3 && B <= P2P_BF16_MAX_B) {
        hipLaunchKernelGGL((k_fitq_shared_down_add_plain8<3>), grid, dim3(128), 0, s,
                           (const uint4 *) down_u8, (const _Float16 *) down_srow,
                           act, gsc, own_out, M, sh_local, B, rot_in_128,
                           push_seq, arrival_cnt, local_row_hash,
                           peer0_scratch, peer0_flags, peer1_scratch, peer1_flags, my_rank);
    } else {
        hipLaunchKernelGGL((k_fitq_shared_down_add_plain8<1>), grid, dim3(128), 0, s,
                           (const uint4 *) down_u8, (const _Float16 *) down_srow,
                           act, gsc, own_out, M, sh_local, B, rot_in_128,
                           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }
}

void fk_shared_gsc_vec(hipStream_t s, const uint16_t * w_gsc, const float * x,
                       float * gsc_out, int K, int B) {
    hipLaunchKernelGGL(k_fitq_shared_gsc_vec, dim3((uint32_t) B), dim3(32), 0, s,
                       w_gsc, x, gsc_out, K, B);
}

void fk_shared_gate_add_gated(hipStream_t s, float * mlp_out, const float * shared_out,
                              const float * gate_scalar, int D, int B) {
    hipLaunchKernelGGL((k_fitq_shared_gate_add<true>), dim3((uint32_t) ((D + 255) / 256), (uint32_t) B), dim3(256), 0, s,
                       mlp_out, shared_out, gate_scalar, D);
}

void fk_shared_gate_up_swiglu(hipStream_t s, const uint16_t * w_gate, const uint16_t * w_up,
                              const uint16_t * w_gsc, const float * x, float * act, float * gsc_out,
                              int sh_local, int K, int B) {
    if (B >= 64 && (sh_local & 31) == 0 && (K & 31) == 0) {
        hipLaunchKernelGGL(k_fitq_shared_gate_up_wmma_32x32,
                           dim3((uint32_t) ((B + 31) / 32), (uint32_t) (sh_local / 32)), dim3(128), 0, s,
                           w_gate, w_up, x, act, sh_local, K, B);
        hipLaunchKernelGGL(k_fitq_shared_gsc_vec, dim3((uint32_t) B), dim3(32), 0, s,
                           w_gsc, x, gsc_out, K, B);
        return;
    }
    const uint32_t gx = (uint32_t) ((sh_local >> 2) + 1);
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_swiglu<1>), dim3(gx, 1), dim3(128), 0, s,
                           w_gate, w_up, w_gsc, x, act, gsc_out, sh_local, K, B);
    } else if (B <= 16) {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_swiglu<4>), dim3(gx, (uint32_t) ((B + 3) / 4)), dim3(128), 0, s,
                           w_gate, w_up, w_gsc, x, act, gsc_out, sh_local, K, B);
    } else {
        hipLaunchKernelGGL((k_fitq_shared_gate_up_swiglu<8>), dim3(gx, (uint32_t) ((B + 7) / 8)), dim3(128), 0, s,
                           w_gate, w_up, w_gsc, x, act, gsc_out, sh_local, K, B);
    }
}


void fk_plain8_tiled(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                     const int8_t * xq, const float * xd, int xs, int b_off,
                     float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_t<false>(s, u8_tiled, s_row, xq, xd, xs, b_off, y, rows, cols, N, y_stride);
}

void fk_plain8_tiled_f32(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                         const int8_t * xq, const float * xd, int xs, int b_off,
                         float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_t<true>(s, u8_tiled, s_row, xq, xd, xs, b_off, y, rows, cols, N, y_stride);
}


void fk_plain8_tiled_had128(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                            const float * x, const uint32_t * sign_bits,
                            float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_had128_t<false>(s, u8_tiled, s_row, x, sign_bits, y, rows, cols, N, y_stride);
}

void fk_plain8_tiled_had128_f32(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                                const float * x, const uint32_t * sign_bits,
                                float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_had128_t<true>(s, u8_tiled, s_row, x, sign_bits, y, rows, cols, N, y_stride);
}


void fk_plain8_tiled_m64(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                         const int8_t * xq, const float * xd, int xs, int b_off,
                         float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_m64_t<false>(s, u8_tiled, s_row, xq, xd, xs, b_off, y, rows, cols, N, y_stride);
}

void fk_plain8_tiled_m64_f32(hipStream_t s, const uint8_t * u8_tiled, const void * s_row,
                             const int8_t * xq, const float * xd, int xs, int b_off,
                             float * y, int64_t rows, int cols, int N, int y_stride) {
    fk_plain8_tiled_m64_t<true>(s, u8_tiled, s_row, xq, xd, xs, b_off, y, rows, cols, N, y_stride);
}

void fk_p2p_allreduce(hipStream_t s, const float * own_in, const float * residual_in, float * out,
                      float * my_scratch, uint64_t * my_flags, uint32_t * seq_ctrs,
                      float * peer0_scratch, uint64_t * peer0_flags,
                      float * peer1_scratch, uint64_t * peer1_flags,
                      int n_elems, int my_rank, int tp, int spin_limit, int * err) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || tp < 1 || tp > 3 || my_rank < 0 || my_rank >= tp) {
        fprintf(stderr, "fk_p2p_allreduce invalid args: n_elems=%d my_rank=%d tp=%d\n",
                n_elems, my_rank, tp);
        abort();
    }
    if (tp == 1) {
        if (residual_in == nullptr && out == own_in) return;
        const int n_vec = n_elems >> 2;
        const uint32_t blks = (uint32_t) ((n_vec + 255) / 256);
        hipLaunchKernelGGL(k_fitq_local_reduce_add, dim3(blks), dim3(256), 0, s,
                           own_in, residual_in, out, n_vec);
        return;
    }
    const int cap = spin_limit > 0 ? spin_limit : P2P_DEFAULT_SPIN;
    for (int off = 0; off < n_elems; off += P2P_CHUNK_ELEMS) {
        const int chunk = (n_elems - off) < P2P_CHUNK_ELEMS ? (n_elems - off) : P2P_CHUNK_ELEMS;
        const int n_vec = chunk >> 2;
        const uint32_t blks = (uint32_t) ((n_vec + P2P_THREADS - 1) / P2P_THREADS);
        const float * res = residual_in ? (residual_in + off) : nullptr;
        if (tp == 2) {
            hipLaunchKernelGGL((k_fitq_p2p_allreduce<2, false>), dim3(blks), dim3(P2P_THREADS), 0, s,
                               own_in + off, res, out + off, nullptr, my_scratch, my_flags, seq_ctrs,
                               peer0_scratch, peer0_flags, nullptr, nullptr,
                               n_vec, 0, my_rank, cap, err);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_allreduce<3, false>), dim3(blks), dim3(P2P_THREADS), 0, s,
                               own_in + off, res, out + off, nullptr, my_scratch, my_flags, seq_ctrs,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags,
                               n_vec, 0, my_rank, cap, err);
        }
    }
}

void fk_argmax(hipStream_t s, const float * logits, int64_t n, int64_t stride, int B, int32_t * out) {
    hipLaunchKernelGGL(k_fitq_argmax, dim3((uint32_t) B), dim3(256), 0, s, logits, n, stride, out);
}

void fk_argmax_fast(hipStream_t s, const float * logits, int64_t n, int64_t stride, int B,
                    float * part_v, int32_t * part_i, int32_t * out) {
    hipLaunchKernelGGL(k_fitq_argmax_part, dim3(64, (uint32_t) B), dim3(256), 0, s,
                       logits, n, stride, part_v, part_i);
    hipLaunchKernelGGL(k_fitq_argmax_merge, dim3((uint32_t) B), dim3(32), 0, s,
                       part_v, part_i, out);
}

void fk_p2p_allreduce_hc_inject(hipStream_t s, const float * own_in, float * hidden, const float * inj_logits,
                                float * my_scratch, uint64_t * my_flags, uint32_t * seq_ctrs,
                                float * peer0_scratch, uint64_t * peer0_flags,
                                float * peer1_scratch, uint64_t * peer1_flags,
                                int B, int hidden_dim, int my_rank, int tp, int spin_limit, int * err) {
    if (B <= 0 || hidden_dim <= 0) return;
    if ((hidden_dim & 3) != 0 || hidden_dim < 4 || hidden_dim > P2P_CHUNK_ELEMS
        || tp < 1 || tp > 3 || my_rank < 0 || my_rank >= tp) {
        fprintf(stderr, "fk_p2p_allreduce_hc_inject invalid args: B=%d hidden_dim=%d my_rank=%d tp=%d\n",
                B, hidden_dim, my_rank, tp);
        abort();
    }
    const int hidden_vec = hidden_dim >> 2;
    if (tp == 1) {
        const int n_vec = B * hidden_vec;
        const uint32_t blks = (uint32_t) ((n_vec + 255) / 256);
        hipLaunchKernelGGL(k_fitq_local_hc_inject, dim3(blks), dim3(256), 0, s,
                           own_in, hidden, inj_logits, n_vec, hidden_vec);
        return;
    }
    const int cap = spin_limit > 0 ? spin_limit : P2P_DEFAULT_SPIN;
    const int max_rows = P2P_CHUNK_VEC / hidden_vec;
    for (int row = 0; row < B; row += max_rows) {
        const int chunk_b = (B - row) < max_rows ? (B - row) : max_rows;
        const int n_vec = chunk_b * hidden_vec;
        const uint32_t blks = (uint32_t) ((n_vec + P2P_THREADS - 1) / P2P_THREADS);
        const float * own_off = own_in + (int64_t) row * hidden_dim;
        float * h4_off = hidden + (int64_t) row * (4 * hidden_dim);
        const float * inj_off = inj_logits + (int64_t) row * 4;
        if (tp == 2) {
            hipLaunchKernelGGL((k_fitq_p2p_allreduce<2, true>), dim3(blks), dim3(P2P_THREADS), 0, s,
                               own_off, nullptr, h4_off, inj_off, my_scratch, my_flags, seq_ctrs,
                               peer0_scratch, peer0_flags, nullptr, nullptr,
                               n_vec, hidden_vec, my_rank, cap, err);
        } else {
            hipLaunchKernelGGL((k_fitq_p2p_allreduce<3, true>), dim3(blks), dim3(P2P_THREADS), 0, s,
                               own_off, nullptr, h4_off, inj_off, my_scratch, my_flags, seq_ctrs,
                               peer0_scratch, peer0_flags, peer1_scratch, peer1_flags,
                               n_vec, hidden_vec, my_rank, cap, err);
        }
    }
}

void fk_shared_down_add(hipStream_t s, const uint16_t * w, const float * act, const float * gsc,
                        float * own_out, int M, int K, int B) {
    if (B >= 64 && (M & 31) == 0 && (K & 31) == 0) {
        hipLaunchKernelGGL(k_fitq_shared_down_add_wmma_32x32,
                           dim3((uint32_t) ((B + 31) / 32), (uint32_t) (M / 32)), dim3(128), 0, s,
                           w, act, gsc, own_out, M, K, B);
        return;
    }
    const uint32_t gx = (uint32_t) ((M + 15) / 16);
    if (B == 1) {
        hipLaunchKernelGGL((k_fitq_shared_down_add<1>), dim3(gx, 1), dim3(128), 0, s,
                           w, act, gsc, own_out, M, K, B);
    } else {
        hipLaunchKernelGGL((k_fitq_shared_down_add<8>), dim3(gx, (uint32_t) ((B + 7) / 8)), dim3(128), 0, s,
                           w, act, gsc, own_out, M, K, B);
    }
}

void fk_had_quant(hipStream_t s, const float * x, const uint32_t * sign_bits, int K, int rot_in, int B,
                  int8_t * xq, float * xd, float * xtot, int xs) {
    if (rot_in == 1 && (K & 127) == 0) {
        if (xtot && K > 128) {
            (void) hipMemsetAsync(xtot, 0, (size_t) B * sizeof(float), s);
        }
        hipLaunchKernelGGL(k_fitq_quant_128, dim3((uint32_t) (K / 128), (uint32_t) B), dim3(32), 0, s,
                           x, K, xq, xd, xtot, xs);
        return;
    }
    const int bsize = rot_in > 1 ? rot_in : K;
    if (xtot && K != bsize) {
        (void) hipMemsetAsync(xtot, 0, (size_t) B * sizeof(float), s);
    }
    if (rot_in == 2048 && (K & 2047) == 0) {
        hipLaunchKernelGGL(k_fitq_had_quant_2048, dim3((uint32_t) (K / 2048), (uint32_t) B), dim3(1024), 0, s,
                           x, sign_bits, K, xq, xd, xtot, xs);
        return;
    }
    if (rot_in == 128 && (K & 127) == 0) {
        hipLaunchKernelGGL(k_fitq_had_quant_128, dim3((uint32_t) (K / 128), (uint32_t) B), dim3(32), 0, s,
                           x, sign_bits, K, xq, xd, xtot, xs);
        return;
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

void fk_debug_tile(hipStream_t s, const uint32_t * tw, int code, uint8_t * out) {
    hipLaunchKernelGGL(k_fitq_debug_tile, dim3(1), dim3(32), 0, s, tw, code, out);
}

void fk_packed_code(hipStream_t s, int code, const uint32_t * streams, const void * s_row, float unit,
                    const int8_t * xq, const float * xd, const float * xtot, int xs, int b_off,
                    float * y, int64_t rows, int cols, int N, int y_stride) {
    const uint32_t ntr = (uint32_t) (rows / 16);
    switch (code) {
        case 0: hipLaunchKernelGGL((k_fitq_packed_code<0, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 1: hipLaunchKernelGGL((k_fitq_packed_code<1, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 2: hipLaunchKernelGGL((k_fitq_packed_code<2, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 3: hipLaunchKernelGGL((k_fitq_packed_code<3, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 4: hipLaunchKernelGGL((k_fitq_packed_code<4, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 5: hipLaunchKernelGGL((k_fitq_packed_code<5, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 6: hipLaunchKernelGGL((k_fitq_packed_code<6, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 7: hipLaunchKernelGGL((k_fitq_packed_code<7, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 8: hipLaunchKernelGGL((k_fitq_packed_code<8, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 9: hipLaunchKernelGGL((k_fitq_packed_code<9, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 10: hipLaunchKernelGGL((k_fitq_packed_code<10, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 11: hipLaunchKernelGGL((k_fitq_packed_code<11, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 12: hipLaunchKernelGGL((k_fitq_packed_code<12, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 13: hipLaunchKernelGGL((k_fitq_packed_code<13, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        case 14: hipLaunchKernelGGL((k_fitq_packed_code<14, 8>), dim3(1, ntr), dim3(256), 0, s, streams, (const float *) s_row, unit, xq, xd, xtot, xs, b_off, y, cols, N, y_stride); break;
        default: break;
    }
}

void fk_moe_pairs(hipStream_t s, const uint32_t * all_streams, const int64_t * exp_word_off,
                  const uint8_t * exp_is_t6, const void * all_srow, const float * exp_units,
                  int rows, int cols, int n_pairs, const int32_t * tok_idx, const int32_t * exp_ids,
                  const int8_t * xq, const float * xd, const float * xtot, int xs, float * y) {
    if (cols == 256) {
        const dim3 grid((uint32_t) ((rows + 63) / 64), (uint32_t) n_pairs);
        hipLaunchKernelGGL(k_fitq_moe_pairs_k256, grid, dim3(128), 0, s, all_streams, exp_word_off, exp_is_t6,
                           (const _Float16 *) all_srow, exp_units, rows, tok_idx, exp_ids, xq, xd, xtot, xs, y);
        return;
    }
    const dim3 grid((uint32_t) (rows / 16), (uint32_t) n_pairs);
    hipLaunchKernelGGL((k_fitq_moe_pairs<4>), grid, dim3(128), 0, s, all_streams, exp_word_off, exp_is_t6,
                       (const _Float16 *) all_srow, exp_units, rows, cols, tok_idx, exp_ids, xq, xd, xtot, xs, y);
}

void fk_moe_pairs_v2(hipStream_t s, const uint32_t * all_streams, const int64_t * exp_word_off,
                     const int32_t * exp_fq_id, const float * all_srow, const float * exp_units,
                     int rows, int cols, int n_pairs, const int32_t * tok_idx, const int32_t * exp_ids,
                     const int8_t * xq, const float * xd, const float * xtot, int xs, float * y) {
    const dim3 grid((uint32_t) (rows / 16), (uint32_t) n_pairs);
    hipLaunchKernelGGL((k_fitq_moe_pairs_fq<4>), grid, dim3(128), 0, s,
                       all_streams, exp_word_off, exp_fq_id, all_srow, exp_units,
                       rows, cols, tok_idx, exp_ids, xq, xd, xtot, xs, y);
}

void fk_f32_to_f16_clamp(hipStream_t s, const float * src, void * dst, int n_elems) {
    const int n_vec = n_elems / 4;
    if (n_vec <= 0) return;
    hipLaunchKernelGGL(k_fitq_f32_to_f16_clamp, dim3((uint32_t) ((n_vec + 255) / 256)), dim3(256), 0, s,
                       src, (_Float16 *) dst, n_vec);
}

void fk_sdma_reduce_hc_inject_f16(hipStream_t s, const float * own_in, const void * peer0_in,
                                  const void * peer1_in, float * hidden, const float * inj_logits,
                                  int B, int hidden_dim, int tp) {
    const int n_vec = (B * hidden_dim) / 4;
    if (n_vec <= 0) return;
    hipLaunchKernelGGL(k_fitq_sdma_reduce_hc_inject_f16, dim3((uint32_t) ((n_vec + 255) / 256)), dim3(256), 0, s,
                       own_in, (const _Float16 *) peer0_in, (const _Float16 *) peer1_in,
                       hidden, inj_logits, n_vec, hidden_dim / 4, tp);
}

void fk_sdma_reduce_add_f16(hipStream_t s, const float * own_in, const void * peer0_in,
                            const void * peer1_in, const float * residual_in, float * out,
                            int n_elems, int tp) {
    const int n_vec = n_elems / 4;
    if (n_vec <= 0) return;
    hipLaunchKernelGGL(k_fitq_sdma_reduce_add_f16, dim3((uint32_t) ((n_vec + 255) / 256)), dim3(256), 0, s,
                       own_in, (const _Float16 *) peer0_in, (const _Float16 *) peer1_in,
                       residual_in, out, n_vec, tp);
}

void fk_sample_topk_shard(hipStream_t s, const float * logits, int n, int vocab0, int k_req,
                          int32_t * part_i, float * part_v, float * part_stats,
                          int32_t * out_i, float * out_v, float * out_stats, int rows) {
    const int n_parts = 64;
    hipLaunchKernelGGL(k_sample_topk_part, dim3((uint32_t) n_parts, (uint32_t) rows), dim3(256), 0, s,
                       logits, n, vocab0, k_req, part_i, part_v, part_stats);
    hipLaunchKernelGGL(k_sample_topk_merge, dim3((uint32_t) rows), dim3(256), 0, s,
                       part_i, part_v, part_stats, n_parts, k_req, out_i, out_v, out_stats);
}

}
