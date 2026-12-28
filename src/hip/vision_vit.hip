#include "xcal/vision.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hip_utils.hpp"

namespace xcal::vision_hip {

namespace {

using v16s = short __attribute__((ext_vector_type(16)));
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

struct alignas(16) PairU4 {
    uint4 lo;
    uint4 hi;
};
static_assert(sizeof(PairU4) == 32);

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16U;
    return __builtin_bit_cast(float, u);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint16_t dev_f32_to_bf16_rne(float v) noexcept {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t bias = 0x00007fffU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint32_t pack_f32x2_to_bf16x2(float f0, float f1) noexcept {
    const uint32_t b0 = dev_f32_to_bf16_rne(f0);
    const uint32_t b1 = dev_f32_to_bf16_rne(f1);
    return b0 | (b1 << 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 pack_f32x8_to_bf16x8(const float4& lo,
                                                          const float4& hi) noexcept {
    return uint4{
        pack_f32x2_to_bf16x2(lo.x, lo.y),
        pack_f32x2_to_bf16x2(lo.z, lo.w),
        pack_f32x2_to_bf16x2(hi.x, hi.y),
        pack_f32x2_to_bf16x2(hi.z, hi.w),
    };
}

XCAL_DEVICE XCAL_ALWAYS_INLINE _Float16 dev_f32_to_f16_clamped(float x) noexcept {
    x = fminf(fmaxf(x, -65504.0f), 65504.0f);
    return static_cast<_Float16>(x);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_gelu_tanh_f32(float x) noexcept {
    // Matches ggml_gelu: 0.5 * x * (1 + tanh(sqrt(2/pi) * x * (1 + 0.044715 * x^2)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoefA = 0.044715f;
    const float inner = kSqrt2OverPi * x * (1.0f + kGeluCoefA * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}
#endif

// ============================================================================
// 1A. Zero-Spill XOR-Swizzled Double-Buffered Wave32 BF16 WMMA GEMM
//     Out[M, N] = X_f32[M, K] * W_bf16[N, K]^T + bias[N] (+ GELU / residual)
//     Supports any K % 8 == 0 (including Qwen4 ViT FFN_down K = 4304).
// ============================================================================

template <int BM, int BN, int Threads, int MinWgs, int EpilogueMode>
__global__ __launch_bounds__(Threads, MinWgs) void k_vision_gemm_wmma_bf16(
    const float* XCAL_RESTRICT d_x,
    const bf16_t* XCAL_RESTRICT d_w_bf16,
    const float* XCAL_RESTRICT d_bias,
    const float* XCAL_RESTRICT d_residual,
    float* XCAL_RESTRICT d_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert((BM == 128 && BN == 128 && Threads == 256) ||
                  (BM == 64 && BN == 64 && Threads == 128));
    constexpr uint32_t kBK = 32U;
    constexpr uint32_t kLoadsA = (BM * 4U) / Threads;  // 2
    constexpr uint32_t kLoadsB = (BN * 4U) / Threads;  // 2
    constexpr uint32_t kWaveCols = (BN == 128) ? 64U : 32U;
    constexpr uint32_t kNTilesPerWave = kWaveCols / 16U;  // 4 or 2

    __shared__ uint4 s_a[2][BM][4];
    __shared__ uint4 s_b[2][BN][4];

    // L2 cache-blocking 2D tile swizzle (group of 8 M-tiles)
    const uint32_t num_pid_m = (M + BM - 1U) / BM;
    const uint32_t num_pid_n = (N + BN - 1U) / BN;
    const uint32_t pid = blockIdx.x;
    const uint32_t group_span = 8U * num_pid_n;
    const uint32_t group_id = pid / group_span;
    const uint32_t first_m = group_id * 8U;
    const uint32_t group_m = min(num_pid_m - first_m, 8U);
    const uint32_t pid_m = first_m + (pid % group_m);
    const uint32_t pid_n = (pid % group_span) / group_m;

    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;
    if (bm >= M || bn >= N) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * kWaveCols;
    const bool full_tile = (bm + BM <= M) && (bn + BN <= N);

    auto load_a_u4 = [&](uint32_t r, uint32_t u4, uint32_t k0) noexcept -> uint4 {
        const uint32_t gk = k0 + u4 * 8U;
        if (gk >= K || (!full_tile && (bm + r >= M))) {
            return uint4{0U, 0U, 0U, 0U};
        }
        const float* af = d_x + static_cast<std::size_t>(bm + r) * K + gk;
        const float4 lo = *reinterpret_cast<const float4*>(af);
        const float4 hi = *reinterpret_cast<const float4*>(af + 4U);
        return pack_f32x8_to_bf16x8(lo, hi);
    };

    auto load_b_u4 = [&](uint32_t r, uint32_t u4, uint32_t k0) noexcept -> uint4 {
        const uint32_t gk = k0 + u4 * 8U;
        if (gk >= K || (!full_tile && (bn + r >= N))) {
            return uint4{0U, 0U, 0U, 0U};
        }
        const auto* bp = reinterpret_cast<const uint16_t*>(d_w_bf16) +
                         static_cast<std::size_t>(bn + r) * K + gk;
        return *reinterpret_cast<const uint4*>(bp);
    };

    v8f acc[2][kNTilesPerWave];
    #pragma unroll
    for (uint32_t m = 0; m < 2U; ++m) {
        #pragma unroll
        for (uint32_t n = 0; n < kNTilesPerWave; ++n) {
            acc[m][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Prologue: load k0 = 0 into stage 0
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t u4 = lin & 3U;
        s_a[0][r][u4 ^ ((r >> 1U) & 3U)] = load_a_u4(r, u4, 0U);
    }
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t u4 = lin & 3U;
        s_b[0][r][u4 ^ ((r >> 1U) & 3U)] = load_b_u4(r, u4, 0U);
    }
    __syncthreads();

    uint32_t stage = 0U;
    for (uint32_t k0 = 0U; k0 < K; k0 += kBK) {
        const uint32_t next_k = k0 + kBK;
        uint4 pre_a[kLoadsA];
        uint4 pre_b[kLoadsB];
        if (next_k < K) {
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                pre_a[ld] = load_a_u4(lin >> 2U, lin & 3U, next_k);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                pre_b[ld] = load_b_u4(lin >> 2U, lin & 3U, next_k);
            }
        }

        #pragma unroll
        for (uint32_t kp = 0U; kp < 2U; ++kp) {
            const uint32_t u0 = kp * 2U;
            const uint32_t u1 = u0 + 1U;

            v16s ra[2];
            #pragma unroll
            for (uint32_t m = 0U; m < 2U; ++m) {
                const uint32_t r = wm + m * 16U + idx;
                const uint32_t sw = (r >> 1U) & 3U;
                ra[m] = __builtin_bit_cast(v16s, PairU4{s_a[stage][r][u0 ^ sw], s_a[stage][r][u1 ^ sw]});
            }

            #pragma unroll
            for (uint32_t n = 0U; n < kNTilesPerWave; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                const uint32_t sw = (c >> 1U) & 3U;
                const v16s rb = __builtin_bit_cast(
                    v16s, PairU4{s_b[stage][c][u0 ^ sw], s_b[stage][c][u1 ^ sw]});
                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra[0], rb, acc[0][n]);
                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra[1], rb, acc[1][n]);
            }
        }

        if (next_k < K) {
            const uint32_t nxt = stage ^ 1U;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 2U;
                const uint32_t u4 = lin & 3U;
                s_a[nxt][r][u4 ^ ((r >> 1U) & 3U)] = pre_a[ld];
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 2U;
                const uint32_t u4 = lin & 3U;
                s_b[nxt][r][u4 ^ ((r >> 1U) & 3U)] = pre_b[ld];
            }
            stage = nxt;
            __syncthreads();
        }
    }

    // Hoist per-column bias loads into registers (only kNTilesPerWave reads per lane)
    float bias_n[kNTilesPerWave];
    #pragma unroll
    for (uint32_t n = 0U; n < kNTilesPerWave; ++n) {
        const uint32_t gn = bn + wn + n * 16U + idx;
        bias_n[n] = (d_bias != nullptr && (full_tile || gn < N)) ? d_bias[gn] : 0.0f;
    }

    #pragma unroll
    for (uint32_t m = 0U; m < 2U; ++m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t gm = bm + wm + m * 16U + static_cast<uint32_t>(i * 2) + half;
            if (full_tile || gm < M) {
                const std::size_t row_off = static_cast<std::size_t>(gm) * N;
                #pragma unroll
                for (uint32_t n = 0U; n < kNTilesPerWave; ++n) {
                    const uint32_t gn = bn + wn + n * 16U + idx;
                    if (full_tile || gn < N) {
                        const std::size_t out_idx = row_off + gn;
                        float v = acc[m][n][i] + bias_n[n];
                        if constexpr (EpilogueMode == 1) {
                            v = dev_gelu_tanh_f32(v);
                        } else if constexpr (EpilogueMode == 2) {
                            v += (d_residual != nullptr) ? d_residual[out_idx] : d_out[out_idx];
                        }
                        d_out[out_idx] = v;
                    }
                }
            }
        }
    }
#else
    (void)d_x; (void)d_w_bf16; (void)d_bias; (void)d_residual; (void)d_out;
    (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 1B. Zero-Spill 64x64x16 LDS-Tiled FP32-Accumulate GEMM (F32xF32 PatchEmbed + Fallback)
// ============================================================================

template <bool WeightIsBf16, int EpilogueMode>
__global__ __launch_bounds__(256, 2) void k_vision_gemm_tiled(
    const float* XCAL_RESTRICT d_x,
    const void* XCAL_RESTRICT d_w_raw,
    const float* XCAL_RESTRICT d_bias,
    const float* XCAL_RESTRICT d_residual,
    float* XCAL_RESTRICT d_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kBM = 64U;
    constexpr uint32_t kBN = 64U;
    constexpr uint32_t kBK = 16U;

    __shared__ float sA[kBK][kBM + 1U];
    __shared__ float sB[kBK][kBN + 1U];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16U + tx;

    const uint32_t m_base = blockIdx.y * kBM;
    const uint32_t n_base = blockIdx.x * kBN;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const auto* w_bf16 = static_cast<const bf16_t*>(d_w_raw);
    const auto* w_f32 = static_cast<const float*>(d_w_raw);

    for (uint32_t k0 = 0U; k0 < K; k0 += kBK) {
        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t idx = tid + s * 256U;
            const uint32_t r = idx >> 4U;
            const uint32_t c = idx & 15U;
            const uint32_t gm = m_base + r;
            const uint32_t gk = k0 + c;
            float xv = (gm < M && gk < K)
                           ? d_x[static_cast<std::size_t>(gm) * K + gk]
                           : 0.0f;
            if constexpr (WeightIsBf16) {
                uint32_t u = __builtin_bit_cast(uint32_t, xv);
                if ((u & 0x7fffffffU) <= 0x7f800000U) {
                    u += 0x7fffU + ((u >> 16U) & 1U);
                }
                xv = __builtin_bit_cast(float, u & 0xffff0000U);
            }
            sA[c][r] = xv;

            const uint32_t gn = n_base + r;
            float wv = 0.0f;
            if (gn < N && gk < K) {
                const std::size_t woff = static_cast<std::size_t>(gn) * K + gk;
                if constexpr (WeightIsBf16) {
                    wv = dev_bf16_bits_to_f32(w_bf16[woff].bits);
                } else {
                    wv = w_f32[woff];
                }
            }
            sB[c][r] = wv;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0U; kk < kBK; ++kk) {
            float a[4];
            float b[4];
            #pragma unroll
            for (uint32_t i = 0U; i < 4U; ++i) {
                a[i] = sA[kk][ty * 4U + i];
            }
            #pragma unroll
            for (uint32_t j = 0U; j < 4U; ++j) {
                b[j] = sB[kk][tx * 4U + j];
            }
            #pragma unroll
            for (uint32_t i = 0U; i < 4U; ++i) {
                #pragma unroll
                for (uint32_t j = 0U; j < 4U; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t gm = m_base + ty * 4U + i;
        if (gm >= M) continue;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            const uint32_t gn = n_base + tx * 4U + j;
            if (gn >= N) continue;
            float v = acc[i][j];
            if (d_bias != nullptr) v += d_bias[gn];
            if constexpr (EpilogueMode == 1) {
                v = dev_gelu_tanh_f32(v);
            } else if constexpr (EpilogueMode == 2) {
                v += (d_residual != nullptr)
                         ? d_residual[static_cast<std::size_t>(gm) * N + gn]
                         : d_out[static_cast<std::size_t>(gm) * N + gn];
            }
            d_out[static_cast<std::size_t>(gm) * N + gn] = v;
        }
    }
#else
    (void)d_x; (void)d_w_raw; (void)d_bias; (void)d_residual; (void)d_out;
    (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 2. Bilinear (align_corners=true) Learned 2D Position Embedding Addition
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_vision_add_pos_emb_bilinear(
    float* XCAL_RESTRICT d_x,
    const float* XCAL_RESTRICT d_pos_table,
    uint32_t grid_side,
    uint32_t gx,
    uint32_t gy,
    uint32_t merge_size,
    uint32_t n_embd) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tok = blockIdx.x;
    const uint32_t pw = gx / merge_size;
    const uint32_t m2 = merge_size * merge_size;
    const uint32_t blk = tok / m2;
    const uint32_t in_blk = tok - blk * m2;
    const uint32_t ty = blk / pw;
    const uint32_t tx = blk - ty * pw;
    const uint32_t dy = in_blk / merge_size;
    const uint32_t dx = in_blk - dy * merge_size;
    const uint32_t py = ty * merge_size + dy;
    const uint32_t px = tx * merge_size + dx;

    const float sf_x = (gx > 1U && grid_side > 1U)
                           ? (static_cast<float>(gx - 1U) / static_cast<float>(grid_side - 1U))
                           : (static_cast<float>(gx) / static_cast<float>(grid_side));
    const float sf_y = (gy > 1U && grid_side > 1U)
                           ? (static_cast<float>(gy - 1U) / static_cast<float>(grid_side - 1U))
                           : (static_cast<float>(gy) / static_cast<float>(grid_side));

    const float fx = static_cast<float>(px) / sf_x;
    const float fy = static_cast<float>(py) / sf_y;
    const int32_t max_i = static_cast<int32_t>(grid_side - 1U);

    int32_t x0 = static_cast<int32_t>(floorf(fx));
    int32_t x1 = x0 + 1;
    x0 = (x0 < 0) ? 0 : ((x0 > max_i) ? max_i : x0);
    x1 = (x1 < 0) ? 0 : ((x1 > max_i) ? max_i : x1);
    float wx = fx - static_cast<float>(x0);
    wx = (wx < 0.0f) ? 0.0f : ((wx > 1.0f) ? 1.0f : wx);

    int32_t y0 = static_cast<int32_t>(floorf(fy));
    int32_t y1 = y0 + 1;
    y0 = (y0 < 0) ? 0 : ((y0 > max_i) ? max_i : y0);
    y1 = (y1 < 0) ? 0 : ((y1 > max_i) ? max_i : y1);
    float wy = fy - static_cast<float>(y0);
    wy = (wy < 0.0f) ? 0.0f : ((wy > 1.0f) ? 1.0f : wy);

    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    const float* p00 = d_pos_table + static_cast<std::size_t>(y0 * static_cast<int32_t>(grid_side) + x0) * n_embd;
    const float* p10 = d_pos_table + static_cast<std::size_t>(y0 * static_cast<int32_t>(grid_side) + x1) * n_embd;
    const float* p01 = d_pos_table + static_cast<std::size_t>(y1 * static_cast<int32_t>(grid_side) + x0) * n_embd;
    const float* p11 = d_pos_table + static_cast<std::size_t>(y1 * static_cast<int32_t>(grid_side) + x1) * n_embd;

    float* dst = d_x + static_cast<std::size_t>(tok) * n_embd;
    for (uint32_t d = threadIdx.x; d < n_embd; d += blockDim.x) {
        const float pos_val = w00 * p00[d] + w10 * p10[d] + w01 * p01[d] + w11 * p11[d];
        dst[d] += pos_val;
    }
#else
    (void)d_x; (void)d_pos_table; (void)grid_side; (void)gx; (void)gy;
    (void)merge_size; (void)n_embd;
#endif
}

// ============================================================================
// 3. Standard LayerNorm FP32 (mean + variance, weight + bias, eps=1e-6)
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_vision_layernorm_f32(
    const float* XCAL_RESTRICT d_x,
    const float* XCAL_RESTRICT d_w,
    const float* XCAL_RESTRICT d_b,
    float* XCAL_RESTRICT d_out,
    uint32_t D,
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red[8];
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* src = d_x + static_cast<std::size_t>(tok) * D;
    float* dst = d_out + static_cast<std::size_t>(tok) * D;

    float sum = 0.0f;
    for (uint32_t d = tid; d < D; d += 256U) {
        sum += src[d];
    }
    sum = hip_detail::wave32_sum_f32(sum);
    if (lane == 0U) {
        s_red[wave] = sum;
    }
    __syncthreads();

    if (wave == 0U) {
        const float v = (lane < 8U) ? s_red[lane] : 0.0f;
        const float total = hip_detail::wave32_sum_f32(v);
        if (lane == 0U) {
            s_red[0] = total / static_cast<float>(D);
        }
    }
    __syncthreads();
    const float mean = s_red[0];

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < D; d += 256U) {
        const float diff = src[d] - mean;
        var_sum += diff * diff;
    }
    var_sum = hip_detail::wave32_sum_f32(var_sum);
    if (lane == 0U) {
        s_red[wave] = var_sum;
    }
    __syncthreads();

    if (wave == 0U) {
        const float v = (lane < 8U) ? s_red[lane] : 0.0f;
        const float vt = hip_detail::wave32_sum_f32(v);
        if (lane == 0U) {
            s_red[0] = rsqrtf(vt / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv_std = s_red[0];

    for (uint32_t d = tid; d < D; d += 256U) {
        dst[d] = ((src[d] - mean) * inv_std) * d_w[d] + d_b[d];
    }
#else
    (void)d_x; (void)d_w; (void)d_b; (void)d_out; (void)D; (void)eps;
#endif
}

// ============================================================================
// 4. 2D Vision M-RoPE (GGML_ROPE_TYPE_VISION, shared sincos across all heads + Q/K)
// ============================================================================

__global__ __launch_bounds__(64, 4) void k_vision_rope_2d_qkv_f32(
    float* XCAL_RESTRICT d_qkv,
    const int32_t* XCAL_RESTRICT d_pos_y,
    const int32_t* XCAL_RESTRICT d_pos_x,
    uint32_t n_heads,
    uint32_t d_head,
    float neg_two_log2_base_over_half) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tok = blockIdx.x;
    const uint32_t ic = threadIdx.x;
    const uint32_t half_d = d_head >> 1U;
    const uint32_t quarter_d = d_head >> 2U;
    if (ic >= half_d) {
        return;
    }

    const uint32_t n_embd = n_heads * d_head;
    const int32_t pos = (ic < quarter_d) ? d_pos_y[tok] : d_pos_x[tok];
    const uint32_t exp_idx = (ic < quarter_d) ? ic : (ic - quarter_d);
    const float angle = static_cast<float>(pos) *
                        exp2f(neg_two_log2_base_over_half * static_cast<float>(exp_idx));

    float s = 0.0f;
    float c = 1.0f;
    sincosf(angle, &s, &c);

    float* q_base = d_qkv + static_cast<std::size_t>(tok) * (3U * n_embd);
    float* k_base = q_base + n_embd;

    for (uint32_t head = 0U; head < n_heads; ++head) {
        const std::size_t h_off = static_cast<std::size_t>(head) * d_head;
        float* qp = q_base + h_off;
        const float q0 = qp[ic];
        const float q1 = qp[ic + half_d];
        qp[ic] = q0 * c - q1 * s;
        qp[ic + half_d] = q0 * s + q1 * c;

        float* kp = k_base + h_off;
        const float k0 = kp[ic];
        const float k1 = kp[ic + half_d];
        kp[ic] = k0 * c - k1 * s;
        kp[ic + half_d] = k0 * s + k1 * c;
    }
#else
    (void)d_qkv; (void)d_pos_y; (void)d_pos_x; (void)n_heads; (void)d_head;
    (void)neg_two_log2_base_over_half;
#endif
}

// ============================================================================
// 5. Full Bidirectional Wave32 FP16-WMMA FlashAttention-2 for ViT (d_head == 72)
//    4 Waves / Block (BM = 64 Queries, BN = 32 Keys), FP32 Online Softmax & Acc,
//    Hardware exp2f, Bank-Conflict-Free LDS (17.1 KiB), Guaranteed ScratchSize == 0!
// ============================================================================

__global__ __launch_bounds__(128, 2) void k_vision_attn_fa2_d72_wmma_f16(
    const float* XCAL_RESTRICT d_qkv,
    float* XCAL_RESTRICT d_out,
    uint32_t n_tokens,
    uint32_t n_heads) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kD = 72U;
    constexpr uint32_t kDPad = 80U;       // 5 x 16 WMMA tiles
    constexpr uint32_t kDTiles = 5U;
    constexpr uint32_t kKvTile = 32U;
    constexpr uint32_t kKStride = 88U;    // 176 B = 44 banks -> 0 bank conflicts on uint4
    constexpr uint32_t kVStride = 40U;    // 80 B  = 20 banks -> 0 bank conflicts on uint4
    constexpr uint32_t kPStride = 40U;    // 80 B  = 20 banks -> 0 bank conflicts on uint4
    // (1 / sqrt(72)) * log2(e)
    constexpr float kScaleLog2E = 0.17002323460179658f;

    __shared__ alignas(16) _Float16 sK[kKvTile][kKStride];
    __shared__ alignas(16) _Float16 sVt[kDPad][kVStride];
    __shared__ alignas(16) _Float16 sP[4][16][kPStride];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5U;   // 0..3
    const uint32_t lane = tid & 31U;   // 0..31
    const uint32_t idx = lane & 15U;   // 0..15
    const uint32_t half = lane >> 4U;  // 0..1

    const uint32_t head = blockIdx.y;
    const uint32_t q_block_base = blockIdx.x * 64U;
    const uint32_t q_wave_base = q_block_base + wave * 16U;
    const uint32_t q_load_row = q_wave_base + idx;

    const uint32_t n_embd = n_heads * kD;
    const uint32_t qkv_stride = 3U * n_embd;

    // Load Q[16, 80] once into registers (pre-scaled by kScale * log2(e), zero-padded 72..79)
    v16h q_reg[kDTiles];
    #pragma unroll
    for (uint32_t kt = 0U; kt < kDTiles; ++kt) {
        q_reg[kt] = v16h{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    if (q_load_row < n_tokens) {
        const float* q_ptr = d_qkv + static_cast<std::size_t>(q_load_row) * qkv_stride +
                             static_cast<std::size_t>(head) * kD;
        #pragma unroll
        for (uint32_t kt = 0U; kt < 4U; ++kt) {
            const float* qp = q_ptr + kt * 16U;
            #pragma unroll
            for (uint32_t c = 0U; c < 16U; c += 4U) {
                const float4 v = *reinterpret_cast<const float4*>(qp + c);
                q_reg[kt][c + 0U] = dev_f32_to_f16_clamped(v.x * kScaleLog2E);
                q_reg[kt][c + 1U] = dev_f32_to_f16_clamped(v.y * kScaleLog2E);
                q_reg[kt][c + 2U] = dev_f32_to_f16_clamped(v.z * kScaleLog2E);
                q_reg[kt][c + 3U] = dev_f32_to_f16_clamped(v.w * kScaleLog2E);
            }
        }
        // Tail 8 elements (64..71), 72..79 stay 0
        {
            const float4 v0 = *reinterpret_cast<const float4*>(q_ptr + 64U);
            const float4 v1 = *reinterpret_cast<const float4*>(q_ptr + 68U);
            q_reg[4][0] = dev_f32_to_f16_clamped(v0.x * kScaleLog2E);
            q_reg[4][1] = dev_f32_to_f16_clamped(v0.y * kScaleLog2E);
            q_reg[4][2] = dev_f32_to_f16_clamped(v0.z * kScaleLog2E);
            q_reg[4][3] = dev_f32_to_f16_clamped(v0.w * kScaleLog2E);
            q_reg[4][4] = dev_f32_to_f16_clamped(v1.x * kScaleLog2E);
            q_reg[4][5] = dev_f32_to_f16_clamped(v1.y * kScaleLog2E);
            q_reg[4][6] = dev_f32_to_f16_clamped(v1.z * kScaleLog2E);
            q_reg[4][7] = dev_f32_to_f16_clamped(v1.w * kScaleLog2E);
        }
    }

    // Zero-initialize padded tail slices of sK[:, 72..79] and sVt[72..79, :] once per block
    for (uint32_t t = tid; t < kKvTile * 8U; t += 128U) {
        const uint32_t r = t >> 3U;
        const uint32_t c = 72U + (t & 7U);
        sK[r][c] = static_cast<_Float16>(0.0f);
        sVt[c][r] = static_cast<_Float16>(0.0f);
    }

    v8f o_acc[kDTiles];
    #pragma unroll
    for (uint32_t d = 0U; d < kDTiles; ++d) {
        o_acc[d] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float m_i[8];
    float l_i[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_i[i] = -1.0e30f;
        l_i[i] = 0.0f;
    }

    for (uint32_t k_start = 0U; k_start < n_tokens; k_start += kKvTile) {
        const uint32_t tile_n = ((k_start + kKvTile) <= n_tokens) ? kKvTile : (n_tokens - k_start);

        // Cooperatively load K[32, 72] -> sK[32][72] and V[32, 72] -> sVt[72][32] using float4 (576 vecs)
        constexpr uint32_t kVecsPerRow = kD / 4U;  // 18
        constexpr uint32_t kTotalVecs = kKvTile * kVecsPerRow;  // 576
        for (uint32_t v_idx = tid; v_idx < kTotalVecs; v_idx += 128U) {
            const uint32_t r = v_idx / kVecsPerRow;
            const uint32_t c = (v_idx - r * kVecsPerRow) * 4U;
            if (r < tile_n) {
                const std::size_t base = static_cast<std::size_t>(k_start + r) * qkv_stride +
                                         static_cast<std::size_t>(head) * kD + c;
                const float4 kv = *reinterpret_cast<const float4*>(d_qkv + base + n_embd);
                sK[r][c + 0U] = dev_f32_to_f16_clamped(kv.x);
                sK[r][c + 1U] = dev_f32_to_f16_clamped(kv.y);
                sK[r][c + 2U] = dev_f32_to_f16_clamped(kv.z);
                sK[r][c + 3U] = dev_f32_to_f16_clamped(kv.w);

                const float4 vv = *reinterpret_cast<const float4*>(d_qkv + base + 2U * n_embd);
                sVt[c + 0U][r] = dev_f32_to_f16_clamped(vv.x);
                sVt[c + 1U][r] = dev_f32_to_f16_clamped(vv.y);
                sVt[c + 2U][r] = dev_f32_to_f16_clamped(vv.z);
                sVt[c + 3U][r] = dev_f32_to_f16_clamped(vv.w);
            } else {
                sK[r][c + 0U] = static_cast<_Float16>(0.0f);
                sK[r][c + 1U] = static_cast<_Float16>(0.0f);
                sK[r][c + 2U] = static_cast<_Float16>(0.0f);
                sK[r][c + 3U] = static_cast<_Float16>(0.0f);

                sVt[c + 0U][r] = static_cast<_Float16>(0.0f);
                sVt[c + 1U][r] = static_cast<_Float16>(0.0f);
                sVt[c + 2U][r] = static_cast<_Float16>(0.0f);
                sVt[c + 3U][r] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q_scaled[16, 80] @ K[32, 80]^T via 10 FP16->FP32 WMMAs
        v8f s_acc0 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f s_acc1 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (uint32_t kt = 0U; kt < kDTiles; ++kt) {
            const auto* k0_u4 = reinterpret_cast<const uint4*>(&sK[idx][kt * 16U]);
            const v16h rk0 = __builtin_bit_cast(v16h, PairU4{k0_u4[0], k0_u4[1]});
            s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[kt], rk0, s_acc0);

            const auto* k1_u4 = reinterpret_cast<const uint4*>(&sK[16U + idx][kt * 16U]);
            const v16h rk1 = __builtin_bit_cast(v16h, PairU4{k1_u4[0], k1_u4[1]});
            s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[kt], rk1, s_acc1);
        }

        // 2. Online Softmax over 32 keys (16-lane subwave reductions, 1 rescale per 32 keys)
        const bool valid0 = (idx < tile_n);
        const bool valid1 = ((16U + idx) < tile_n);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s0 = valid0 ? s_acc0[i] : -1.0e30f;
            const float s1 = valid1 ? s_acc1[i] : -1.0e30f;

            float rmax = fmaxf(s0, s1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));

            const float m_new = fmaxf(m_i[i], rmax);
            const float alpha = exp2f(m_i[i] - m_new);
            const float p0 = valid0 ? exp2f(s0 - m_new) : 0.0f;
            const float p1 = valid1 ? exp2f(s1 - m_new) : 0.0f;

            float rsum = p0 + p1;
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 1, 32);

            l_i[i] = l_i[i] * alpha + rsum;
            m_i[i] = m_new;

            #pragma unroll
            for (uint32_t d = 0U; d < kDTiles; ++d) {
                o_acc[d][i] *= alpha;
            }

            const uint32_t pm = static_cast<uint32_t>(i * 2) + half;
            sP[wave][pm][idx] = static_cast<_Float16>(p0);
            sP[wave][pm][16U + idx] = static_cast<_Float16>(p1);
        }
        __syncthreads();

        // 3. O[16, 80] += P[16, 32] @ V[32, 80] via 10 FP16->FP32 WMMAs
        const auto* p_u4 = reinterpret_cast<const uint4*>(&sP[wave][idx][0]);
        const v16h rp0 = __builtin_bit_cast(v16h, PairU4{p_u4[0], p_u4[1]});
        const v16h rp1 = __builtin_bit_cast(v16h, PairU4{p_u4[2], p_u4[3]});

        #pragma unroll
        for (uint32_t d = 0U; d < kDTiles; ++d) {
            const auto* v_u4 = reinterpret_cast<const uint4*>(&sVt[d * 16U + idx][0]);
            const v16h rv0 = __builtin_bit_cast(v16h, PairU4{v_u4[0], v_u4[1]});
            o_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rp0, rv0, o_acc[d]);
            if (tile_n > 16U) {
                const v16h rv1 = __builtin_bit_cast(v16h, PairU4{v_u4[2], v_u4[3]});
                o_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rp1, rv1, o_acc[d]);
            }
        }
        __syncthreads();
    }

    // Normalize and store O[16, 72]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q_row = q_wave_base + static_cast<uint32_t>(i * 2) + half;
        if (q_row >= n_tokens) {
            continue;
        }
        const float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
        float* o_ptr = d_out + static_cast<std::size_t>(q_row) * n_embd +
                       static_cast<std::size_t>(head) * kD;
        #pragma unroll
        for (uint32_t d = 0U; d < 4U; ++d) {
            o_ptr[d * 16U + idx] = o_acc[d][i] * inv_l;
        }
        if (idx < 8U) {
            o_ptr[64U + idx] = o_acc[4][i] * inv_l;
        }
    }
#else
    (void)d_qkv; (void)d_out; (void)n_tokens; (void)n_heads;
#endif
}

}  // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

hipError_t gemm_f32_bf16_gpu(const float* d_x,
                             const bf16_t* d_w_bf16,
                             const float* d_bias,
                             const float* d_residual,
                             float* d_out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             int epilogue_mode,
                             hipStream_t stream) noexcept {
    if (M == 0U || N == 0U || K == 0U) {
        return hipSuccess;
    }
    if (d_x == nullptr || d_w_bf16 == nullptr || d_out == nullptr) {
        return hipErrorInvalidValue;
    }

    if ((K % 8U) == 0U) {
        const uint32_t gm128 = (M + 127U) / 128U;
        const uint32_t gn128 = (N + 127U) / 128U;
        const bool use_128 = (M >= 384U && N >= 2048U && (gm128 * gn128) >= 120U);
        if (use_128) {
            const dim3 grid(gm128 * gn128);
            if (epilogue_mode == 1) {
                k_vision_gemm_wmma_bf16<128, 128, 256, 2, 1><<<grid, dim3(256), 0, stream>>>(
                    d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
            } else if (epilogue_mode == 2) {
                k_vision_gemm_wmma_bf16<128, 128, 256, 2, 2><<<grid, dim3(256), 0, stream>>>(
                    d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
            } else {
                k_vision_gemm_wmma_bf16<128, 128, 256, 2, 0><<<grid, dim3(256), 0, stream>>>(
                    d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
            }
            return hipGetLastError();
        }
        const uint32_t gm64 = (M + 63U) / 64U;
        const uint32_t gn64 = (N + 63U) / 64U;
        const dim3 grid(gm64 * gn64);
        if (epilogue_mode == 1) {
            k_vision_gemm_wmma_bf16<64, 64, 128, 4, 1><<<grid, dim3(128), 0, stream>>>(
                d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
        } else if (epilogue_mode == 2) {
            k_vision_gemm_wmma_bf16<64, 64, 128, 4, 2><<<grid, dim3(128), 0, stream>>>(
                d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
        } else {
            k_vision_gemm_wmma_bf16<64, 64, 128, 4, 0><<<grid, dim3(128), 0, stream>>>(
                d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
        }
        return hipGetLastError();
    }

    const dim3 grid((N + 63U) / 64U, (M + 63U) / 64U, 1U);
    const dim3 block(16U, 16U, 1U);
    if (epilogue_mode == 1) {
        k_vision_gemm_tiled<true, 1><<<grid, block, 0, stream>>>(
            d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
    } else if (epilogue_mode == 2) {
        k_vision_gemm_tiled<true, 2><<<grid, block, 0, stream>>>(
            d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
    } else {
        k_vision_gemm_tiled<true, 0><<<grid, block, 0, stream>>>(
            d_x, d_w_bf16, d_bias, d_residual, d_out, M, N, K);
    }
    return hipGetLastError();
}

hipError_t gemm_f32_f32_gpu(const float* d_x,
                            const float* d_w_f32,
                            const float* d_bias,
                            float* d_out,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            hipStream_t stream) noexcept {
    if (M == 0U || N == 0U || K == 0U) {
        return hipSuccess;
    }
    if (d_x == nullptr || d_w_f32 == nullptr || d_out == nullptr) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 63U) / 64U, (M + 63U) / 64U, 1U);
    const dim3 block(16U, 16U, 1U);
    k_vision_gemm_tiled<false, 0><<<grid, block, 0, stream>>>(
        d_x, d_w_f32, d_bias, nullptr, d_out, M, N, K);
    return hipGetLastError();
}

hipError_t add_pos_emb_bilinear_gpu(float* d_x,
                                    const float* d_pos_table,
                                    uint32_t grid_side,
                                    uint32_t gx,
                                    uint32_t gy,
                                    uint32_t merge_size,
                                    uint32_t n_embd,
                                    hipStream_t stream) noexcept {
    if (d_x == nullptr || d_pos_table == nullptr || grid_side == 0U ||
        gx == 0U || gy == 0U || merge_size == 0U || n_embd == 0U ||
        gx < merge_size || gy < merge_size ||
        (gx % merge_size) != 0U || (gy % merge_size) != 0U) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_tokens = gx * gy;
    k_vision_add_pos_emb_bilinear<<<dim3(n_tokens), dim3(256U), 0, stream>>>(
        d_x, d_pos_table, grid_side, gx, gy, merge_size, n_embd);
    return hipGetLastError();
}

hipError_t layernorm_f32_gpu(const float* d_x,
                             const float* d_w,
                             const float* d_b,
                             float* d_out,
                             uint32_t n_tokens,
                             uint32_t D,
                             float eps,
                             hipStream_t stream) noexcept {
    if (n_tokens == 0U || D == 0U) {
        return hipSuccess;
    }
    if (d_x == nullptr || d_w == nullptr || d_b == nullptr || d_out == nullptr) {
        return hipErrorInvalidValue;
    }
    k_vision_layernorm_f32<<<dim3(n_tokens), dim3(256U), 0, stream>>>(
        d_x, d_w, d_b, d_out, D, eps);
    return hipGetLastError();
}

hipError_t apply_vision_rope_2d_gpu(float* d_qkv,
                                    const int32_t* d_pos_y,
                                    const int32_t* d_pos_x,
                                    uint32_t n_tokens,
                                    uint32_t n_heads,
                                    uint32_t d_head,
                                    float freq_base,
                                    hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_qkv == nullptr || d_pos_y == nullptr || d_pos_x == nullptr ||
        n_heads == 0U || (d_head % 4U) != 0U || (d_head >> 1U) > 64U) {
        return hipErrorInvalidValue;
    }
    const float half_d = static_cast<float>(d_head >> 1U);
    const float neg_two_log2_base_over_half = (-2.0f * std::log2(freq_base)) / half_d;
    k_vision_rope_2d_qkv_f32<<<dim3(n_tokens), dim3(64U), 0, stream>>>(
        d_qkv, d_pos_y, d_pos_x, n_heads, d_head, neg_two_log2_base_over_half);
    return hipGetLastError();
}

hipError_t vision_attn_fa2_d72_gpu(const float* d_qkv,
                                   float* d_out,
                                   uint32_t n_tokens,
                                   uint32_t n_heads,
                                   hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_qkv == nullptr || d_out == nullptr || n_heads == 0U) {
        return hipErrorInvalidValue;
    }
    k_vision_attn_fa2_d72_wmma_f16<<<dim3((n_tokens + 63U) / 64U, n_heads, 1U), dim3(128U), 0, stream>>>(
        d_qkv, d_out, n_tokens, n_heads);
    return hipGetLastError();
}

}  // namespace xcal::vision_hip
