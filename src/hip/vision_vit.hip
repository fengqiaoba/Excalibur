#include "xcal/vision.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hip_utils.hpp"

namespace xcal::vision_hip {

namespace {

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16U;
    return __builtin_bit_cast(float, u);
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
// 1. Zero-Spill 64x64x16 LDS-Tiled FP32-Accumulate GEMM (F32 x BF16/F32 -> F32)
//    Out[M, N] = X[M, K] * W[N, K]^T + bias[N] (+ optional GELU / residual)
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

    const uint32_t tx = threadIdx.x;  // 0..15
    const uint32_t ty = threadIdx.y;  // 0..15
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
            const uint32_t r = idx >> 4U;   // 0..63
            const uint32_t c = idx & 15U;   // 0..15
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
        if (gm >= M) {
            continue;
        }
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            const uint32_t gn = n_base + tx * 4U + j;
            if (gn >= N) {
                continue;
            }
            float v = acc[i][j];
            if (d_bias != nullptr) {
                v += d_bias[gn];
            }
            if constexpr (EpilogueMode == 1) {
                v = dev_gelu_tanh_f32(v);
            } else if constexpr (EpilogueMode == 2) {
                if (d_residual != nullptr) {
                    v += d_residual[static_cast<std::size_t>(gm) * N + gn];
                } else {
                    v += d_out[static_cast<std::size_t>(gm) * N + gn];
                }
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

    float total = 0.0f;
    if (wave == 0U) {
        const float v = (lane < 8U) ? s_red[lane] : 0.0f;
        total = hip_detail::wave32_sum_f32(v);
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
// 4. 2D Vision M-RoPE (GGML_ROPE_TYPE_VISION, d_head=72, sections={18,18,18,18})
// ============================================================================

__global__ __launch_bounds__(64, 4) void k_vision_rope_2d_qkv_f32(
    float* XCAL_RESTRICT d_qkv,
    const int32_t* XCAL_RESTRICT d_pos_y,
    const int32_t* XCAL_RESTRICT d_pos_x,
    uint32_t n_heads,
    uint32_t d_head,
    float freq_base) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tok = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t qk = blockIdx.z;  // 0 = Q, 1 = K
    const uint32_t ic = threadIdx.x;
    const uint32_t half_d = d_head >> 1U;
    const uint32_t quarter_d = d_head >> 2U;
    if (ic >= half_d) {
        return;
    }

    const uint32_t n_embd = n_heads * d_head;
    const int32_t pos = (ic < quarter_d) ? d_pos_y[tok] : d_pos_x[tok];
    const uint32_t exp_idx = (ic < quarter_d) ? ic : (ic - quarter_d);
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(half_d));
    const float angle = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(exp_idx));

    float s = 0.0f;
    float c = 1.0f;
    sincosf(angle, &s, &c);

    float* ptr = d_qkv + static_cast<std::size_t>(tok) * (3U * n_embd) +
                 static_cast<std::size_t>(qk) * n_embd +
                 static_cast<std::size_t>(head) * d_head;
    const float x0 = ptr[ic];
    const float x1 = ptr[ic + half_d];
    ptr[ic] = x0 * c - x1 * s;
    ptr[ic + half_d] = x0 * s + x1 * c;
#else
    (void)d_qkv; (void)d_pos_y; (void)d_pos_x; (void)n_heads; (void)d_head; (void)freq_base;
#endif
}

// ============================================================================
// 5. Full Bidirectional Online-Softmax FlashAttention-2 for ViT (d_head == 72)
//    4 Waves / Block (1 Wave = 1 Query Token), KV Tile = 32 in LDS (18 KiB)
//    O(N) VRAM, FP32 accumulation, guaranteed ScratchSize == 0!
// ============================================================================

__global__ __launch_bounds__(128, 2) void k_vision_attn_fa2_d72_f32(
    const float* XCAL_RESTRICT d_qkv,
    float* XCAL_RESTRICT d_out,
    uint32_t n_tokens,
    uint32_t n_heads) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kD = 72U;
    constexpr uint32_t kKvTile = 32U;
    constexpr float kScale = 0.11785113019775793f;  // 1.0f / sqrtf(72.0f)

    __shared__ float sK[kKvTile][kD];
    __shared__ float sV[kKvTile][kD];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5U;   // 0..3
    const uint32_t lane = tid & 31U;   // 0..31
    const uint32_t head = blockIdx.y;
    const uint32_t q_idx = blockIdx.x * 4U + wave;

    const uint32_t n_embd = n_heads * kD;
    const uint32_t qkv_stride = 3U * n_embd;

    float q0 = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
    if (q_idx < n_tokens) {
        const float* q_ptr = d_qkv + static_cast<std::size_t>(q_idx) * qkv_stride +
                             static_cast<std::size_t>(head) * kD;
        q0 = q_ptr[lane];
        q1 = q_ptr[lane + 32U];
        if (lane < 8U) {
            q2 = q_ptr[lane + 64U];
        }
    }

    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float m_i = -1.0e30f;
    float l_i = 0.0f;

    for (uint32_t k_start = 0U; k_start < n_tokens; k_start += kKvTile) {
        const uint32_t tile_n = ((k_start + kKvTile) <= n_tokens) ? kKvTile : (n_tokens - k_start);
        const uint32_t total_load = tile_n * kD;
        for (uint32_t idx = tid; idx < total_load; idx += 128U) {
            const uint32_t r = idx / kD;
            const uint32_t c = idx - r * kD;
            const std::size_t base = static_cast<std::size_t>(k_start + r) * qkv_stride +
                                     static_cast<std::size_t>(head) * kD + c;
            sK[r][c] = d_qkv[base + n_embd];
            sV[r][c] = d_qkv[base + 2U * n_embd];
        }
        __syncthreads();

        if (q_idx < n_tokens) {
            for (uint32_t j = 0U; j < tile_n; ++j) {
                float dot = q0 * sK[j][lane] + q1 * sK[j][lane + 32U];
                if (lane < 8U) {
                    dot += q2 * sK[j][lane + 64U];
                }
                const float score = hip_detail::wave32_sum_f32(dot) * kScale;
                const float m_new = (score > m_i) ? score : m_i;
                const float alpha = expf(m_i - m_new);
                const float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * sV[j][lane];
                o1 = o1 * alpha + p * sV[j][lane + 32U];
                if (lane < 8U) {
                    o2 = o2 * alpha + p * sV[j][lane + 64U];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < n_tokens) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* o_ptr = d_out + static_cast<std::size_t>(q_idx) * n_embd +
                       static_cast<std::size_t>(head) * kD;
        o_ptr[lane] = o0 * inv_l;
        o_ptr[lane + 32U] = o1 * inv_l;
        if (lane < 8U) {
            o_ptr[lane + 64U] = o2 * inv_l;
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
        gx == 0U || gy == 0U || merge_size == 0U || n_embd == 0U) {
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
    k_vision_rope_2d_qkv_f32<<<dim3(n_tokens, n_heads, 2U), dim3(64U), 0, stream>>>(
        d_qkv, d_pos_y, d_pos_x, n_heads, d_head, freq_base);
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
    k_vision_attn_fa2_d72_f32<<<dim3((n_tokens + 3U) / 4U, n_heads, 1U), dim3(128U), 0, stream>>>(
        d_qkv, d_out, n_tokens, n_heads);
    return hipGetLastError();
}

}  // namespace xcal::vision_hip
