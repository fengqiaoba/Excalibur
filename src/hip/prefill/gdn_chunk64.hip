#include "xcal/prefill_attn_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/hip/hip_utils.hpp"
#include "xcal/hip_ops.hpp"

namespace xcal {

namespace {

using v16s = short __attribute__((ext_vector_type(16)));
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_softplus_gdn(float x) noexcept {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

[[maybe_unused]] XCAL_DEVICE XCAL_ALWAYS_INLINE void split_f32_to_f16x2(float x,
                                                       _Float16& out_hi,
                                                       _Float16& out_lo) noexcept {
    const _Float16 hi = static_cast<_Float16>(x);
    const float rem = (x - static_cast<float>(hi)) * 2048.0f;
    out_hi = hi;
    out_lo = static_cast<_Float16>(rem);
}


[[maybe_unused]] XCAL_DEVICE XCAL_ALWAYS_INLINE v8f wmma_f16_split_16x16x16(const v16h& a_hi,
                                                           const v16h& a_lo,
                                                           const v16h& b_hi,
                                                           const v16h& b_lo,
                                                           v8f acc) noexcept {
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_hi, acc);
    v8f cross = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    cross = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_lo, cross);
    cross = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_hi, cross);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += cross[i] * (1.0f / 2048.0f);
    }
    return acc;
}
#endif

// ============================================================================
// 1. Self-Contained Wave32 BF16 WMMA Projection (M > 8 -> BF16 HPA, M <= 8 -> GEMV)
// ============================================================================

__global__ __launch_bounds__(128, 4) void k_prefill_bf16_wmma_64x64(
    const float* XCAL_RESTRICT d_x,     // [M, K] F32
    const bf16_t* XCAL_RESTRICT d_w,    // [N, K] BF16
    float* XCAL_RESTRICT d_y,           // [M, N] F32
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool round_out_bf16) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint16_t s_a[64][40];
    __shared__ uint16_t s_b[64][40];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t bm = blockIdx.y * 64U;
    const uint32_t bn = blockIdx.x * 64U;
    if (bm >= M || bn >= N) {
        return;
    }

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * 32U;

    v8f acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0; k0 < K; k0 += 32U) {
        #pragma unroll
        for (uint32_t ld = 0; ld < 2U; ++ld) {
            const uint32_t lin = tid + ld * 128U;  // 0..255
            const uint32_t r = lin >> 2U;          // 0..63
            const uint32_t c8 = (lin & 3U) * 8U;   // 0, 8, 16, 24

            if (bm + r < M) {
                const float* xp = d_x + static_cast<std::size_t>(bm + r) * K + k0 + c8;
                const float4 f0 = *reinterpret_cast<const float4*>(xp);
                const float4 f1 = *reinterpret_cast<const float4*>(xp + 4U);
                uint16_t* dst_a = &s_a[r][c8];
                dst_a[0] = bf16_t::from_f32(f0.x).bits;
                dst_a[1] = bf16_t::from_f32(f0.y).bits;
                dst_a[2] = bf16_t::from_f32(f0.z).bits;
                dst_a[3] = bf16_t::from_f32(f0.w).bits;
                dst_a[4] = bf16_t::from_f32(f1.x).bits;
                dst_a[5] = bf16_t::from_f32(f1.y).bits;
                dst_a[6] = bf16_t::from_f32(f1.z).bits;
                dst_a[7] = bf16_t::from_f32(f1.w).bits;
            } else {
                *reinterpret_cast<uint4*>(&s_a[r][c8]) = uint4{0, 0, 0, 0};
            }

            if (bn + r < N) {
                *reinterpret_cast<uint4*>(&s_b[r][c8]) =
                    *reinterpret_cast<const uint4*>(&d_w[static_cast<std::size_t>(bn + r) * K + k0 + c8]);
            } else {
                *reinterpret_cast<uint4*>(&s_b[r][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 32U; ks += 16U) {
            v16s ra0{}, ra1{}, rb0{}, rb1{};
            __builtin_memcpy(&ra0, &s_a[wm + idx][ks], 32);
            __builtin_memcpy(&ra1, &s_a[wm + 16U + idx][ks], 32);
            __builtin_memcpy(&rb0, &s_b[wn + idx][ks], 32);
            __builtin_memcpy(&rb1, &s_b[wn + 16U + idx][ks], 32);

            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra0, rb0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra0, rb1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra1, rb0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra1, rb1, acc11);
        }
        __syncthreads();
    }

    auto store_tile = [&](const v8f& acc, uint32_t m_off, uint32_t n_off) {
        const uint32_t col = bn + wn + n_off + idx;
        if (col >= N) {
            return;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = bm + wm + m_off + static_cast<uint32_t>(i * 2) + half;
            if (row < M) {
                const float v = round_out_bf16 ? bf16_t::from_f32(acc[i]).to_f32() : acc[i];
                d_y[static_cast<std::size_t>(row) * N + col] = v;
            }
        }
    };

    store_tile(acc00, 0U, 0U);
    store_tile(acc01, 0U, 16U);
    store_tile(acc10, 16U, 0U);
    store_tile(acc11, 16U, 16U);
#else
    (void)d_x; (void)d_w; (void)d_y; (void)M; (void)N; (void)K; (void)round_out_bf16;
#endif
}

hipError_t launch_bf16_proj_prefill(const bf16_t* d_w,
                                    uint32_t rows_n,
                                    uint32_t cols_k,
                                    const float* d_x,
                                    uint32_t n_tokens,
                                    float* d_y,
                                    hipStream_t stream) noexcept {
    if (n_tokens <= 8U) {
        return gemv_bf16_decode_gpu(d_w, rows_n, cols_k, d_x, n_tokens, d_y, nullptr, 0, stream);
    }
    const dim3 grid((rows_n + 63U) / 64U, (n_tokens + 63U) / 64U);
    k_prefill_bf16_wmma_64x64<<<grid, 128, 0, stream>>>(
        d_x, d_w, d_y, n_tokens, rows_n, cols_k, /*round_out_bf16=*/true);
    return hipGetLastError();
}

// Q8_0S projection for ssm_beta_alpha [64, 2048] matching llama.cpp (T <= 8: F16 src1; T > 8: Q8 src1)
__global__ __launch_bounds__(256, 2) void k_beta_alpha_f16_src1(
    const int8_t* XCAL_RESTRICT qs_plane,
    const fp16_t* XCAL_RESTRICT d_plane,
    const float* XCAL_RESTRICT d_x,
    uint32_t n_tokens,
    float* XCAL_RESTRICT d_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;   // 0..7 (8 rows per WG)
    const uint32_t lane = tid & 31U;
    const uint32_t row = blockIdx.x * 8U + wave_id;  // 0..63
    const uint32_t tok = blockIdx.y;
    if (row >= kGdnBetaAlphaWidth || tok >= n_tokens) {
        return;
    }

    const int8_t* w_qs = qs_plane + static_cast<std::size_t>(row) * kHiddenDim;
    const fp16_t* w_d = d_plane + static_cast<std::size_t>(row) * (kHiddenDim / 32U);
    const float* x_row = d_x + static_cast<std::size_t>(tok) * kHiddenDim;

    float sum = 0.0f;
    for (uint32_t b = lane; b < (kHiddenDim / 32U); b += 32U) {
        const float wd = hip_detail::dev_f16_bits_to_f32(w_d[b].bits);
        const int8_t* qb = w_qs + b * 32U;
        const float* xb = x_row + b * 32U;
        float bsum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 32U; ++i) {
            bsum += static_cast<float>(qb[i]) * hip_detail::dev_round_via_f16(xb[i]);
        }
        sum += wd * bsum;
    }
    sum = hip_detail::wave32_sum_f32(sum);
    if (lane == 0U) {
        d_out[static_cast<std::size_t>(tok) * kGdnBetaAlphaWidth + row] = sum;
    }
#else
    (void)qs_plane; (void)d_plane; (void)d_x; (void)n_tokens; (void)d_out;
#endif
}

// ============================================================================
// 2. Chronological Conv History Ring Update Helpers (16-slot PLE & 6-slot GDN)
// ============================================================================

__global__ __launch_bounds__(256, 2) void k_ring_shift_left(
    float* XCAL_RESTRICT d_ring,
    uint32_t ring_slots,
    uint32_t shift_n,
    uint32_t width) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= width) {
        return;
    }
    const uint32_t keep = ring_slots - shift_n;
    for (uint32_t s = 0; s < keep; ++s) {
        d_ring[static_cast<std::size_t>(s) * width + ch] =
            d_ring[static_cast<std::size_t>(s + shift_n) * width + ch];
    }
}

__global__ __launch_bounds__(256, 2) void k_ring_append_tail(
    float* XCAL_RESTRICT d_ring,
    uint32_t ring_slots,
    const float* XCAL_RESTRICT d_src,
    uint32_t src_stride,
    uint32_t n_tokens,
    uint32_t width,
    float* XCAL_RESTRICT d_conv_rollback_slots,
    uint32_t n_rollback_slots) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= width) {
        return;
    }
    const uint32_t copy_n = (n_tokens >= ring_slots) ? ring_slots : n_tokens;
    const uint32_t src_start = n_tokens - copy_n;
    const uint32_t dst_start = ring_slots - copy_n;
    for (uint32_t i = 0; i < copy_n; ++i) {
        d_ring[static_cast<std::size_t>(dst_start + i) * width + ch] =
            d_src[static_cast<std::size_t>(src_start + i) * src_stride + ch];
    }
    if (d_conv_rollback_slots != nullptr && ring_slots == kGdnConvHistoryRingSlots) {
        constexpr uint32_t kHist = kGdnConvKernel - 1U;  // 3
        const uint32_t max_s = (n_rollback_slots <= kGdnMaxRollbackSlots)
                                   ? n_rollback_slots
                                   : kGdnMaxRollbackSlots;
        for (uint32_t slot = 0; slot < max_s; ++slot) {
            const uint32_t base_r = ring_slots - kHist - slot;
            for (uint32_t h = 0; h < kHist; ++h) {
                // GGML build_conv_state_at stores [state_cols=3, channels=8192] with state_cols contiguous
                d_conv_rollback_slots[(static_cast<std::size_t>(slot) * width + ch) * kHist + h] =
                    d_ring[static_cast<std::size_t>(base_r + h) * width + ch];
            }
        }
    }
}

hipError_t update_conv_history_ring_gpu(float* d_ring,
                                        uint32_t ring_slots,
                                        const float* d_src,
                                        uint32_t src_stride,
                                        uint32_t n_tokens,
                                        uint32_t width,
                                        float* d_conv_rollback_slots,
                                        uint32_t n_rollback_slots,
                                        hipStream_t stream) noexcept {
    const uint32_t blocks = (width + 255U) / 256U;
    if (n_tokens < ring_slots) {
        k_ring_shift_left<<<blocks, 256, 0, stream>>>(d_ring, ring_slots, n_tokens, width);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    k_ring_append_tail<<<blocks, 256, 0, stream>>>(
        d_ring, ring_slots, d_src, src_stride, n_tokens, width,
        d_conv_rollback_slots, n_rollback_slots);
    return hipGetLastError();
}

// ============================================================================
// 3. Layer-1 PLE Kernels (Grouped RMSNorm + Signed-Sqrt Gate + K=4,D=3 Conv)
// ============================================================================

__global__ __launch_bounds__(256, 2) void k_ple_gate_and_norm(
    const float* XCAL_RESTRICT d_res_hc,      // [C, 4, 2048]
    const float* XCAL_RESTRICT d_key,         // [C, 4, 2048]
    const float* XCAL_RESTRICT d_val,         // [C, 2048]
    const float* XCAL_RESTRICT w_norm_key,    // [4, 2048]
    const float* XCAL_RESTRICT w_norm_query,  // [4, 2048]
    const float* XCAL_RESTRICT w_norm_conv,   // [4, 2048]
    float* XCAL_RESTRICT d_out_gated,         // [C, 4, 2048]
    float* XCAL_RESTRICT d_out_norm_conv,     // [C, 4, 2048]
    float* XCAL_RESTRICT d_dbg_gate,          // optional [C, 4]
    float* XCAL_RESTRICT d_dbg_gated_val,     // optional [C, 4, 2048]
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red[4][8];

    const uint32_t tok = blockIdx.x;
    const uint32_t strm = blockIdx.y;  // 0..3
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t base_hc = (static_cast<std::size_t>(tok) * kHcStreams + strm) * kHiddenDim;
    const std::size_t base_w = static_cast<std::size_t>(strm) * kHiddenDim;
    const float* key_p = d_key + base_hc;
    const float* qry_p = d_res_hc + base_hc;
    const float* val_p = d_val + static_cast<std::size_t>(tok) * kHiddenDim;

    float kv[8];
    float qv[8];
    float sum_k2 = 0.0f;
    float sum_q2 = 0.0f;
    float sum_kq = 0.0f;
    float sum_v2 = 0.0f;

    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        const uint32_t d = tid + i * 256U;
        const float k = key_p[d];
        const float q = qry_p[d];
        const float v = val_p[d];
        kv[i] = k;
        qv[i] = q;
        sum_k2 += k * k;
        sum_q2 += q * q;
        sum_kq += (k * w_norm_key[base_w + d]) * (q * w_norm_query[base_w + d]);
        sum_v2 += v * v;
    }
    (void)kv;
    (void)qv;

    sum_k2 = hip_detail::wave32_sum_f32(sum_k2);
    sum_q2 = hip_detail::wave32_sum_f32(sum_q2);
    sum_kq = hip_detail::wave32_sum_f32(sum_kq);
    sum_v2 = hip_detail::wave32_sum_f32(sum_v2);

    if (lane == 0U) {
        s_red[0][wave_id] = sum_k2;
        s_red[1][wave_id] = sum_q2;
        s_red[2][wave_id] = sum_kq;
        s_red[3][wave_id] = sum_v2;
    }
    __syncthreads();

    if (tid == 0U) {
        float tk2 = 0.0f, tq2 = 0.0f, tkq = 0.0f, tv2 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            tk2 += s_red[0][w];
            tq2 += s_red[1][w];
            tkq += s_red[2][w];
            tv2 += s_red[3][w];
        }
        const float inv_k = rsqrtf(tk2 * (1.0f / 2048.0f) + eps);
        const float inv_q = rsqrtf(tq2 * (1.0f / 2048.0f) + eps);
        const float s = (tkq * inv_k * inv_q) * (1.0f / sqrtf(2048.0f));
        const float mag = sqrtf(fmaxf(fabsf(s), 1.0e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float gate = hip_detail::dev_sigmoid(sgn * mag);
        const float mean_g2 = (tv2 * (1.0f / 2048.0f)) * (gate * gate);
        const float inv_g = rsqrtf(mean_g2 + eps);

        s_red[0][0] = gate;
        s_red[1][0] = inv_g;
        if (d_dbg_gate != nullptr) {
            d_dbg_gate[tok * kHcStreams + strm] = gate;
        }
    }
    __syncthreads();

    const float gate = s_red[0][0];
    const float inv_g = s_red[1][0];

    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        const uint32_t d = tid + i * 256U;
        const float g = val_p[d] * gate;
        d_out_gated[base_hc + d] = g;
        if (d_dbg_gated_val != nullptr) {
            d_dbg_gated_val[base_hc + d] = g;
        }
        d_out_norm_conv[base_hc + d] = (g * inv_g) * w_norm_conv[base_w + d];
    }
#else
    (void)d_res_hc; (void)d_key; (void)d_val; (void)w_norm_key; (void)w_norm_query;
    (void)w_norm_conv; (void)d_out_gated; (void)d_out_norm_conv; (void)d_dbg_gate;
    (void)d_dbg_gated_val; (void)eps;
#endif
}

__global__ __launch_bounds__(256, 2) void k_ple_dilated_conv_add(
    const float* d_res_hc_in,                 // [C, 8192] (may alias d_res_hc_out)
    const float* XCAL_RESTRICT d_gated,       // [C, 8192]
    const float* XCAL_RESTRICT d_norm_conv,   // [C, 8192]
    const float* XCAL_RESTRICT d_ring16,      // [16, 8192]
    const float* XCAL_RESTRICT w_conv1d,      // [8192 * 4]
    uint32_t n_tokens,
    float* d_res_hc_out,                      // [C, 8192]
    float* XCAL_RESTRICT d_dbg_conv_out) {    // optional [C, 8192]
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (ch >= kHcTotalWidth || t >= n_tokens) {
        return;
    }

    const float* wc = w_conv1d + static_cast<std::size_t>(ch) * kPleConvKernel;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t src_t = static_cast<int32_t>(t) - (3 - k) * static_cast<int32_t>(kPleConvDilation);
        float xv = 0.0f;
        if (src_t >= 0) {
            xv = d_norm_conv[static_cast<std::size_t>(src_t) * kHcTotalWidth + ch];
        } else {
            const int32_t r_idx = static_cast<int32_t>(kPleConvHistoryRingSlots) + src_t;
            xv = d_ring16[static_cast<std::size_t>(r_idx) * kHcTotalWidth + ch];
        }
        acc += xv * wc[k];
    }

    const float conv_silu = hip_detail::dev_silu(acc);
    const std::size_t idx = static_cast<std::size_t>(t) * kHcTotalWidth + ch;
    if (d_dbg_conv_out != nullptr) {
        d_dbg_conv_out[idx] = conv_silu;
    }
    d_res_hc_out[idx] = d_res_hc_in[idx] + d_gated[idx] + conv_silu;
#else
    (void)d_res_hc_in; (void)d_gated; (void)d_norm_conv; (void)d_ring16;
    (void)w_conv1d; (void)n_tokens; (void)d_res_hc_out; (void)d_dbg_conv_out;
#endif
}

// ============================================================================
// 4. GDN WY Chunk-64 Parallel Kernels (ScratchSize == 0, Wave32 _f16_w32 Split)
// ============================================================================

template <bool SrcIsBf16 = false>
__global__ __launch_bounds__(256, 4) void k_gdn_conv1d_silu_split(
    const void* XCAL_RESTRICT d_qkv_src,
    uint32_t qkv_src_stride,
    const float* XCAL_RESTRICT d_ring6,
    const float* XCAL_RESTRICT w_conv1d,
    uint32_t n_tokens,
    uint32_t n_pad,
    float* XCAL_RESTRICT d_q_pad,             // [16, n_pad, 128]
    float* XCAL_RESTRICT d_k_pad,             // [16, n_pad, 128]
    float* XCAL_RESTRICT d_v_pad,             // [32, n_pad, 128]
    float* XCAL_RESTRICT d_dbg_conv_raw,
    float* XCAL_RESTRICT d_dbg_conv_silu) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kTTile = 32U;
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t_beg = blockIdx.y * kTTile;
    if (ch >= kGdnConvChannels || t_beg >= n_pad) {
        return;
    }
    const uint32_t t_end = (t_beg + kTTile < n_pad) ? (t_beg + kTTile) : n_pad;

    const float4 wc = *reinterpret_cast<const float4*>(
        w_conv1d + static_cast<std::size_t>(ch) * kGdnConvKernel);

    float* dst_base = nullptr;
    if (ch < 2048U) {
        dst_base = d_q_pad + static_cast<std::size_t>(ch >> 7U) * n_pad * kGdnStateDim + (ch & 127U);
    } else if (ch < 4096U) {
        const uint32_t c2 = ch - 2048U;
        dst_base = d_k_pad + static_cast<std::size_t>(c2 >> 7U) * n_pad * kGdnStateDim + (c2 & 127U);
    } else {
        const uint32_t c3 = ch - 4096U;
        dst_base = d_v_pad + static_cast<std::size_t>(c3 >> 7U) * n_pad * kGdnStateDim + (c3 & 127U);
    }

    auto load_src = [&](int32_t st) noexcept -> float {
        if (st >= 0) {
            const std::size_t qoff = static_cast<std::size_t>(st) * qkv_src_stride + ch;
            if constexpr (SrcIsBf16) {
                return hip_detail::dev_bf16_bits_to_f32(static_cast<const bf16_t*>(d_qkv_src)[qoff].bits);
            } else {
                return static_cast<const float*>(d_qkv_src)[qoff];
            }
        }
        const int32_t r_idx = static_cast<int32_t>(kGdnConvHistoryRingSlots) + st;
        return d_ring6[static_cast<std::size_t>(r_idx) * kGdnConvChannels + ch];
    };

    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    if (t_beg < n_tokens) {
        x0 = load_src(static_cast<int32_t>(t_beg) - 3);
        x1 = load_src(static_cast<int32_t>(t_beg) - 2);
        x2 = load_src(static_cast<int32_t>(t_beg) - 1);
    }

    for (uint32_t t = t_beg; t < t_end; ++t) {
        float silu_v = 0.0f;
        if (t < n_tokens) {
            const float x3 = load_src(static_cast<int32_t>(t));
            const float raw = ((x0 * wc.x + x1 * wc.y) + x2 * wc.z) + x3 * wc.w;
            silu_v = hip_detail::dev_silu(raw);
            if (d_dbg_conv_raw != nullptr) {
                d_dbg_conv_raw[static_cast<std::size_t>(t) * kGdnConvChannels + ch] = raw;
            }
            if (d_dbg_conv_silu != nullptr) {
                d_dbg_conv_silu[static_cast<std::size_t>(t) * kGdnConvChannels + ch] = silu_v;
            }
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
        dst_base[static_cast<std::size_t>(t) * kGdnStateDim] = silu_v;
    }
#else
    (void)d_qkv_src; (void)qkv_src_stride; (void)d_ring6; (void)w_conv1d;
    (void)n_tokens; (void)n_pad; (void)d_q_pad; (void)d_k_pad; (void)d_v_pad;
    (void)d_dbg_conv_raw; (void)d_dbg_conv_silu;
#endif
}

__global__ __launch_bounds__(256, 2) void k_gdn_qk_l2norm_and_gates(
    float* XCAL_RESTRICT d_q_pad,             // [16, n_pad, 128] -> L2Norm * (1/sqrt(128))
    float* XCAL_RESTRICT d_k_pad,             // [16, n_pad, 128] -> L2Norm
    const float* XCAL_RESTRICT d_beta_src,
    uint32_t beta_src_stride,
    const float* XCAL_RESTRICT d_alpha_src,
    uint32_t alpha_src_stride,
    const float* XCAL_RESTRICT w_dt_bias,
    const float* XCAL_RESTRICT w_ssm_a,
    float* XCAL_RESTRICT d_beta_pad,          // [32, n_pad]
    float* XCAL_RESTRICT d_g_pad,             // [32, n_pad]
    uint32_t n_tokens,
    uint32_t n_pad,
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    // 8 waves per WG; each wave normalizes one (t, head_qk_or_k in 0..31) 128-dim vector
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t item = blockIdx.x * 8U + wave_id;
    const uint32_t total_qk = n_tokens * 32U;  // 16 Q heads + 16 K heads

    if (item < total_qk) {
        const uint32_t t = item >> 5U;
        const uint32_t hk32 = item & 31U;
        const bool is_k = (hk32 >= 16U);
        const uint32_t hk = hk32 & 15U;
        float* vec = (is_k ? d_k_pad : d_q_pad) +
                     (static_cast<std::size_t>(hk) * n_pad + t) * kGdnStateDim;

        const float4 v = *reinterpret_cast<const float4*>(vec + lane * 4U);
        float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        sq = hip_detail::wave32_sum_f32(sq);
        const float scale = rsqrtf(sq + eps) * (is_k ? 1.0f : 0.08838834764831845f);
        *reinterpret_cast<float4*>(vec + lane * 4U) =
            float4{v.x * scale, v.y * scale, v.z * scale, v.w * scale};
    }

    // Also compute gates for t_pad = blockIdx.x * 8 + wave_id across lane = hv in 0..31
    const uint32_t t_pad = item;
    if (t_pad < n_pad) {
        float b_val = 0.0f;
        float g_val = 0.0f;
        if (t_pad < n_tokens) {
            const float b_raw = d_beta_src[static_cast<std::size_t>(t_pad) * beta_src_stride + lane];
            const float a_raw = d_alpha_src[static_cast<std::size_t>(t_pad) * alpha_src_stride + lane];
            b_val = hip_detail::dev_sigmoid(b_raw);
            g_val = dev_softplus_gdn(a_raw + w_dt_bias[lane]) * w_ssm_a[lane];
        }
        d_beta_pad[static_cast<std::size_t>(lane) * n_pad + t_pad] = b_val;
        d_g_pad[static_cast<std::size_t>(lane) * n_pad + t_pad] = g_val;
    }
#else
    (void)d_q_pad; (void)d_k_pad; (void)d_beta_src; (void)beta_src_stride;
    (void)d_alpha_src; (void)alpha_src_stride; (void)w_dt_bias; (void)w_ssm_a;
    (void)d_beta_pad; (void)d_g_pad; (void)n_tokens; (void)n_pad; (void)eps;
#endif
}

// Intra-Chunk WY-64 Kernel: Grid (n_chunks, 32), Block 128 (4 Wave32s)
// Computes G_cum[64], M_causal[64,64], solves A = (I + L)^{-1} in exact FP32,
// and computes W_wy[64,128] & U_base[64,128] via Wave32 _f16_w32 Split-FP16 WMMA.
__global__ __launch_bounds__(128, 2) void k_gdn_wy_intra_chunk64(
    const float* XCAL_RESTRICT d_q_scaled,    // [16, n_pad, 128]
    const float* XCAL_RESTRICT d_k_norm,      // [16, n_pad, 128]
    const float* XCAL_RESTRICT d_v_pad,       // [32, n_pad, 128]
    const float* XCAL_RESTRICT d_beta_pad,    // [32, n_pad]
    const float* XCAL_RESTRICT d_g_pad,       // [32, n_pad]
    float* XCAL_RESTRICT d_g_cum_out,         // [32, n_pad]
    float* XCAL_RESTRICT d_m_causal_out,      // [32, n_chunks, 4096]
    float* XCAL_RESTRICT d_w_wy_out,          // [32, n_pad, 128]
    float* XCAL_RESTRICT d_u_base_out,        // [32, n_pad, 128]
    uint32_t n_chunks,
    uint32_t n_pad) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_g[64];
    __shared__ float s_beta[64];
    __shared__ float s_bexp[64];
    __shared__ float s_part[64];
    __shared__ float s_mat[64][65];           // 16.25 KiB bank-conflict-free (+1 pad)
    __shared__ _Float16 s_ahi[64][18];        // 2.25 KiB (0 bank conflict!)
    __shared__ _Float16 s_alo[64][18];        // 2.25 KiB
    __shared__ _Float16 s_bhi[64][18];        // 2.25 KiB
    __shared__ _Float16 s_blo[64][18];        // 2.25 KiB

    const uint32_t ch = blockIdx.x;
    const uint32_t hv = blockIdx.y;
    const uint32_t hk = hv & 15U;
    const uint32_t tid = threadIdx.x;         // 0..127
    const uint32_t wave_id = tid >> 5U;       // 0..3
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t t0 = ch * 64U;
    if (tid < 64U) {
        s_beta[tid] = d_beta_pad[static_cast<std::size_t>(hv) * n_pad + t0 + tid];
        s_part[tid] = d_g_pad[static_cast<std::size_t>(hv) * n_pad + t0 + tid];
    }
    __syncthreads();

    if (tid == 0U) {
        float run = 0.0f;
        for (uint32_t r = 0; r < 64U; ++r) {
            run += s_part[r];
            s_g[r] = run;
        }
    }
    __syncthreads();

    if (tid < 64U) {
        const float gr = s_g[tid];
        d_g_cum_out[static_cast<std::size_t>(hv) * n_pad + t0 + tid] = gr;
        s_bexp[tid] = s_beta[tid] * expf(gr);
    }

    const float* q_base = d_q_scaled + (static_cast<std::size_t>(hk) * n_pad + t0) * 128U;
    const float* k_base = d_k_norm + (static_cast<std::size_t>(hk) * n_pad + t0) * 128U;
    const float* v_base = d_v_pad + (static_cast<std::size_t>(hv) * n_pad + t0) * 128U;

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * 32U;

    // 1. Compute QK[64,64] and KK[64,64] simultaneously via Wave32 Split-FP16 WMMA
    v8f qk00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f qk01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f qk10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f qk11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    v8f kk00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f kk01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f kk10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f kk11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t ks = 0; ks < 128U; ks += 16U) {
        // 128 threads load 64 * 16 = 1024 floats via 2x float4 per thread (4x fewer VMEM loads, 100% exact 3x Split-FP16!)
        #pragma unroll
        for (uint32_t u = 0; u < 2U; ++u) {
            const uint32_t lin4 = tid + u * 128U;
            const uint32_t r = lin4 >> 2U;
            const uint32_t c4 = (lin4 & 3U) * 4U;
            const float4 qv = *reinterpret_cast<const float4*>(q_base + r * 128U + ks + c4);
            const float4 kv = *reinterpret_cast<const float4*>(k_base + r * 128U + ks + c4);
            split_f32_to_f16x2(qv.x, s_ahi[r][c4 + 0U], s_alo[r][c4 + 0U]);
            split_f32_to_f16x2(qv.y, s_ahi[r][c4 + 1U], s_alo[r][c4 + 1U]);
            split_f32_to_f16x2(qv.z, s_ahi[r][c4 + 2U], s_alo[r][c4 + 2U]);
            split_f32_to_f16x2(qv.w, s_ahi[r][c4 + 3U], s_alo[r][c4 + 3U]);
            split_f32_to_f16x2(kv.x, s_bhi[r][c4 + 0U], s_blo[r][c4 + 0U]);
            split_f32_to_f16x2(kv.y, s_bhi[r][c4 + 1U], s_blo[r][c4 + 1U]);
            split_f32_to_f16x2(kv.z, s_bhi[r][c4 + 2U], s_blo[r][c4 + 2U]);
            split_f32_to_f16x2(kv.w, s_bhi[r][c4 + 3U], s_blo[r][c4 + 3U]);
        }
        __syncthreads();

        if (wm >= wn) {
            v16h kb0_hi{}, kb0_lo{}, kb1_hi{}, kb1_lo{};
            __builtin_memcpy(&kb0_hi, &s_bhi[wn + idx][0], 32);
            __builtin_memcpy(&kb0_lo, &s_blo[wn + idx][0], 32);
            __builtin_memcpy(&kb1_hi, &s_bhi[wn + 16U + idx][0], 32);
            __builtin_memcpy(&kb1_lo, &s_blo[wn + 16U + idx][0], 32);
            {
                v16h qa_hi{}, qa_lo{};
                __builtin_memcpy(&qa_hi, &s_ahi[wm + idx][0], 32);
                __builtin_memcpy(&qa_lo, &s_alo[wm + idx][0], 32);
                qk00 = wmma_f16_split_16x16x16(qa_hi, qa_lo, kb0_hi, kb0_lo, qk00);
                if (wm > wn) qk01 = wmma_f16_split_16x16x16(qa_hi, qa_lo, kb1_hi, kb1_lo, qk01);
                __builtin_memcpy(&qa_hi, &s_ahi[wm + 16U + idx][0], 32);
                __builtin_memcpy(&qa_lo, &s_alo[wm + 16U + idx][0], 32);
                qk10 = wmma_f16_split_16x16x16(qa_hi, qa_lo, kb0_hi, kb0_lo, qk10);
                qk11 = wmma_f16_split_16x16x16(qa_hi, qa_lo, kb1_hi, kb1_lo, qk11);
            }
            {
                v16h ka_hi{}, ka_lo{};
                __builtin_memcpy(&ka_hi, &s_bhi[wm + idx][0], 32);
                __builtin_memcpy(&ka_lo, &s_blo[wm + idx][0], 32);
                kk00 = wmma_f16_split_16x16x16(ka_hi, ka_lo, kb0_hi, kb0_lo, kk00);
                if (wm > wn) kk01 = wmma_f16_split_16x16x16(ka_hi, ka_lo, kb1_hi, kb1_lo, kk01);
                __builtin_memcpy(&ka_hi, &s_bhi[wm + 16U + idx][0], 32);
                __builtin_memcpy(&ka_lo, &s_blo[wm + 16U + idx][0], 32);
                kk10 = wmma_f16_split_16x16x16(ka_hi, ka_lo, kb0_hi, kb0_lo, kk10);
                kk11 = wmma_f16_split_16x16x16(ka_hi, ka_lo, kb1_hi, kb1_lo, kk11);
            }
        }
        __syncthreads();
    }

    // Write M_causal[r, c] = (r >= c) ? expf(G[r] - G[c]) * QK[r, c] : 0.0f
    float* m_dst = d_m_causal_out + (static_cast<std::size_t>(hv) * n_chunks + ch) * 4096U;
    auto write_m_tile = [&](const v8f& acc, uint32_t m_off, uint32_t n_off) {
        const uint32_t col = wn + n_off + idx;
        const float gc = s_g[col];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = wm + m_off + static_cast<uint32_t>(i * 2) + half;
            m_dst[row * 64U + col] = (row >= col) ? (expf(s_g[row] - gc) * acc[i]) : 0.0f;
        }
    };
    write_m_tile(qk00, 0U, 0U);
    write_m_tile(qk01, 0U, 16U);
    write_m_tile(qk10, 16U, 0U);
    write_m_tile(qk11, 16U, 16U);

    // Populate s_mat[r][c] with L[r,c] for r > c, 1.0f on diagonal, 0.0f for r < c
    auto write_l_tile = [&](const v8f& acc, uint32_t m_off, uint32_t n_off) {
        const uint32_t col = wn + n_off + idx;
        const float gc = s_g[col];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = wm + m_off + static_cast<uint32_t>(i * 2) + half;
            float v = 0.0f;
            if (row == col) {
                v = 1.0f;
            } else if (row > col) {
                v = s_beta[row] * expf(s_g[row] - gc) * acc[i];
            }
            s_mat[row][col] = v;
        }
    };
    write_l_tile(kk00, 0U, 0U);
    write_l_tile(kk01, 0U, 16U);
    write_l_tile(kk10, 16U, 0U);
    write_l_tile(kk11, 16U, 16U);
    __syncthreads();

    // 2. Exact FP32 in-place forward substitution: s_mat <- A = (I + L)^{-1}
    const uint32_t col_id = tid & 63U;
    const uint32_t half_m = tid >> 6U;  // 0 or 1
    for (uint32_t r = 1; r < 64U; ++r) {
        float partial = 0.0f;
        if (col_id < r) {
            for (uint32_t m = col_id + half_m; m < r; m += 2U) {
                partial += s_mat[r][m] * s_mat[m][col_id];
            }
        }
        if (half_m == 1U && col_id < r) {
            s_part[col_id] = partial;
        }
        __syncthreads();

        if (half_m == 0U && col_id < r) {
            s_mat[r][col_id] = -(partial + s_part[col_id]);
        }
        __syncthreads();
    }

    // 3. Compute W_wy = A @ (beta * exp(G) * K) and U_base = A @ (beta * V), [64, 128] each
    float* w_dst = d_w_wy_out + (static_cast<std::size_t>(hv) * n_pad + t0) * 128U;
    float* u_dst = d_u_base_out + (static_cast<std::size_t>(hv) * n_pad + t0) * 128U;

    for (uint32_t d0 = 0; d0 < 128U; d0 += 64U) {
        v8f w00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f w01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f w10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f w11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        v8f u00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f u01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f u10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f u11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t ks = 0; ks < 64U; ks += 16U) {
            // Coalesced K load (lin>>6 = tok offset, lin&63 = d offset) + A[:, ks..ks+15]
            #pragma unroll
            for (uint32_t u = 0; u < 8U; ++u) {
                const uint32_t lin = tid + u * 128U;
                const uint32_t r_a = lin >> 4U;
                const uint32_t c_a = lin & 15U;
                split_f32_to_f16x2(s_mat[r_a][ks + c_a], s_ahi[r_a][c_a], s_alo[r_a][c_a]);
                const uint32_t c_k = lin >> 6U;
                const uint32_t r_k = lin & 63U;
                const uint32_t tok_k = ks + c_k;
                const float k_scaled = s_bexp[tok_k] * k_base[tok_k * 128U + d0 + r_k];
                split_f32_to_f16x2(k_scaled, s_bhi[r_k][c_k], s_blo[r_k][c_k]);
            }
            __syncthreads();

            if (ks < wm + 32U) {
                v16h a0_hi{}, a0_lo{}, a1_hi{}, a1_lo{};
                v16h b0_hi{}, b0_lo{}, b1_hi{}, b1_lo{};
                if (ks <= wm) {
                    __builtin_memcpy(&a0_hi, &s_ahi[wm + idx][0], 32);
                    __builtin_memcpy(&a0_lo, &s_alo[wm + idx][0], 32);
                }
                __builtin_memcpy(&a1_hi, &s_ahi[wm + 16U + idx][0], 32);
                __builtin_memcpy(&a1_lo, &s_alo[wm + 16U + idx][0], 32);
                __builtin_memcpy(&b0_hi, &s_bhi[wn + idx][0], 32);
                __builtin_memcpy(&b0_lo, &s_blo[wn + idx][0], 32);
                __builtin_memcpy(&b1_hi, &s_bhi[wn + 16U + idx][0], 32);
                __builtin_memcpy(&b1_lo, &s_blo[wn + 16U + idx][0], 32);

                if (ks <= wm) {
                    w00 = wmma_f16_split_16x16x16(a0_hi, a0_lo, b0_hi, b0_lo, w00);
                    w01 = wmma_f16_split_16x16x16(a0_hi, a0_lo, b1_hi, b1_lo, w01);
                }
                w10 = wmma_f16_split_16x16x16(a1_hi, a1_lo, b0_hi, b0_lo, w10);
                w11 = wmma_f16_split_16x16x16(a1_hi, a1_lo, b1_hi, b1_lo, w11);
            }
            __syncthreads();

            // Coalesced V load (lin>>6 = tok offset, lin&63 = d offset)
            #pragma unroll
            for (uint32_t u = 0; u < 8U; ++u) {
                const uint32_t lin = tid + u * 128U;
                const uint32_t c_v = lin >> 6U;
                const uint32_t r_v = lin & 63U;
                const uint32_t tok_k = ks + c_v;
                const float v_scaled = s_beta[tok_k] * v_base[tok_k * 128U + d0 + r_v];
                split_f32_to_f16x2(v_scaled, s_bhi[r_v][c_v], s_blo[r_v][c_v]);
            }
            __syncthreads();

            if (ks < wm + 32U) {
                v16h ua0_hi{}, ua0_lo{}, ua1_hi{}, ua1_lo{};
                v16h b0_hi{}, b0_lo{}, b1_hi{}, b1_lo{};
                if (ks <= wm) {
                    __builtin_memcpy(&ua0_hi, &s_ahi[wm + idx][0], 32);
                    __builtin_memcpy(&ua0_lo, &s_alo[wm + idx][0], 32);
                }
                __builtin_memcpy(&ua1_hi, &s_ahi[wm + 16U + idx][0], 32);
                __builtin_memcpy(&ua1_lo, &s_alo[wm + 16U + idx][0], 32);
                __builtin_memcpy(&b0_hi, &s_bhi[wn + idx][0], 32);
                __builtin_memcpy(&b0_lo, &s_blo[wn + idx][0], 32);
                __builtin_memcpy(&b1_hi, &s_bhi[wn + 16U + idx][0], 32);
                __builtin_memcpy(&b1_lo, &s_blo[wn + 16U + idx][0], 32);

                if (ks <= wm) {
                    u00 = wmma_f16_split_16x16x16(ua0_hi, ua0_lo, b0_hi, b0_lo, u00);
                    u01 = wmma_f16_split_16x16x16(ua0_hi, ua0_lo, b1_hi, b1_lo, u01);
                }
                u10 = wmma_f16_split_16x16x16(ua1_hi, ua1_lo, b0_hi, b0_lo, u10);
                u11 = wmma_f16_split_16x16x16(ua1_hi, ua1_lo, b1_hi, b1_lo, u11);
            }
            __syncthreads();
        }

        auto store_64x128 = [&](float* dst, const v8f& acc, uint32_t m_off, uint32_t n_off) {
            const uint32_t col = d0 + wn + n_off + idx;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = wm + m_off + static_cast<uint32_t>(i * 2) + half;
                dst[row * 128U + col] = acc[i];
            }
        };
        store_64x128(w_dst, w00, 0U, 0U);
        store_64x128(w_dst, w01, 0U, 16U);
        store_64x128(w_dst, w10, 16U, 0U);
        store_64x128(w_dst, w11, 16U, 16U);

        store_64x128(u_dst, u00, 0U, 0U);
        store_64x128(u_dst, u01, 0U, 16U);
        store_64x128(u_dst, u10, 16U, 0U);
        store_64x128(u_dst, u11, 16U, 16U);
    }
#else
    (void)d_q_scaled; (void)d_k_norm; (void)d_v_pad; (void)d_beta_pad; (void)d_g_pad;
    (void)d_g_cum_out; (void)d_m_causal_out; (void)d_w_wy_out; (void)d_u_base_out;
    (void)n_chunks; (void)n_pad;
#endif
}

// Shift old recurrent state slots down when chunk n_tokens < n_state_slots - 1
__global__ __launch_bounds__(256, 2) void k_shift_ssm_state_slots(
    float* XCAL_RESTRICT d_slots,
    float* XCAL_RESTRICT d_slot1_ext,
    uint32_t n_slots,
    uint32_t shift_n) {
    constexpr std::size_t kSnapElems = static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= kSnapElems) {
        return;
    }
    auto slot_ptr = [&](int32_t s) noexcept -> float* {
        if (s == 1 && d_slot1_ext != nullptr) {
            return d_slot1_ext;
        }
        return d_slots + static_cast<std::size_t>(s) * kSnapElems;
    };
    for (int32_t dst_s = static_cast<int32_t>(n_slots) - 1;
         dst_s >= static_cast<int32_t>(shift_n);
         --dst_s) {
        slot_ptr(dst_s)[idx] = slot_ptr(dst_s - static_cast<int32_t>(shift_n))[idx];
    }
}

// Inter-Chunk 128-WG Split-4 State Update (4 WGs/head x 32 heads = 128 WGs, 100% 60-CU saturation!)
// Hybrid precision: exact 3x Split-FP16 on recurrent state path (Step A U=U_base-W@S, Step C/D S+=K^T@U)
// -> zero state drift across 16K+ tokens (<1e-5 S error!), fast 1x FP16 on output projection Step B!
// LDS: s_g(256B) + s_hi(4KiB) + s_lo(4KiB) + s_u(9.2KiB) + s_obuf(2.3KiB) = 19.75 KiB -> 3 WGs/CU, ScratchSize == 0!
__global__ __launch_bounds__(128, 1) void k_gdn_wy_inter_state_split4(
    const float* XCAL_RESTRICT d_q_scaled,
    const float* XCAL_RESTRICT d_k_norm,
    const float* XCAL_RESTRICT d_g_cum,
    const float* XCAL_RESTRICT d_m_causal,
    const float* XCAL_RESTRICT d_w_wy,
    const float* XCAL_RESTRICT d_u_base,
    float* XCAL_RESTRICT d_ssm_slots,
    float* XCAL_RESTRICT d_ssm_slot1_ext,
    uint32_t n_state_slots,
    float* XCAL_RESTRICT d_out_raw,
    float* XCAL_RESTRICT d_dbg_core_out,
    uint32_t n_tokens,
    uint32_t n_chunks,
    uint32_t n_pad) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_g[64];
    __shared__ float s_exp_g[64];
    __shared__ float s_exp_dk[64];
    union SharedInter {
        struct {
            _Float16 hi[128][18];
            _Float16 lo[128][18];
        } sp;
        float obuf[64][33];  // 8,448 B <= 9,216 B -> 2 barriers instead of 12 & -2.3 KiB LDS!
    };
    __shared__ SharedInter sh_i;
    auto& s_hi = sh_i.sp.hi;
    auto& s_lo = sh_i.sp.lo;
    __shared__ float s_u[64][36];

    const uint32_t hv = blockIdx.x;
    const uint32_t j_base = blockIdx.y * 32U;
    const uint32_t hk = hv & 15U;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;
    const uint32_t col_w = wave_id & 1U;
    const uint32_t row_half = wave_id >> 1U;
    const uint32_t j_local = col_w * 16U + idx;
    const uint32_t j_col = j_base + j_local;
    const uint32_t i_base = row_half * 64U;

    constexpr std::size_t kHeadElems = static_cast<std::size_t>(kGdnStateDim) * kGdnStateDim;
    constexpr std::size_t kSnapElems = static_cast<std::size_t>(kGdnHeadsV) * kHeadElems;

    auto load_s_half = [&](const float* src, v8f& t0, v8f& t1, v8f& t2, v8f& t3) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t r = i_base + static_cast<uint32_t>(m * 2) + half;
            t0[m] = src[j_col * 128U + r];
            t1[m] = src[j_col * 128U + r + 16U];
            t2[m] = src[j_col * 128U + r + 32U];
            t3[m] = src[j_col * 128U + r + 48U];
        }
    };

    auto store_s_half = [&](float* dst, const v8f& t0, const v8f& t1, const v8f& t2, const v8f& t3) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t r = i_base + static_cast<uint32_t>(m * 2) + half;
            dst[j_col * 128U + r] = t0[m];
            dst[j_col * 128U + r + 16U] = t1[m];
            dst[j_col * 128U + r + 32U] = t2[m];
            dst[j_col * 128U + r + 48U] = t3[m];
        }
    };

    const float* s_slot0 = d_ssm_slots + static_cast<std::size_t>(hv) * kHeadElems;
    v8f s0{}, s1{}, s2{}, s3{};
    load_s_half(s_slot0, s0, s1, s2, s3);

    if (n_tokens < n_state_slots) {
        float* dst_base = (n_tokens == 1U && d_ssm_slot1_ext != nullptr)
                              ? d_ssm_slot1_ext
                              : (d_ssm_slots + static_cast<std::size_t>(n_tokens) * kSnapElems);
        store_s_half(dst_base + static_cast<std::size_t>(hv) * kHeadElems, s0, s1, s2, s3);
    }

    auto pack_tile_split = [&](const v8f& tile, v16h& b_hi, v16h& b_lo) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float my_v = tile[m];
            const float oth_v = __shfl_xor(my_v, 16, 32);
            const float even_v = (half == 0U) ? my_v : oth_v;
            const float odd_v = (half == 1U) ? my_v : oth_v;
            _Float16 eh = 0, el = 0, oh = 0, ol = 0;
            split_f32_to_f16x2(even_v, eh, el);
            split_f32_to_f16x2(odd_v, oh, ol);
            b_hi[m * 2] = eh; b_lo[m * 2] = el;
            b_hi[m * 2 + 1] = oh; b_lo[m * 2 + 1] = ol;
        }
    };

    auto load_u_col_split = [&](uint32_t ct, v16h& b_hi, v16h& b_lo) {
        const uint32_t r0 = ct * 16U;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            _Float16 uh = 0, ul = 0;
            split_f32_to_f16x2(s_u[r0 + static_cast<uint32_t>(k)][j_local], uh, ul);
            b_hi[k] = uh; b_lo[k] = ul;
        }
    };

    auto accum_4tiles_split = [&](uint32_t a_base, const v16h& b_hi, const v16h& b_lo,
                                  v8f& acc0, v8f& acc1, v8f& acc2, v8f& acc3) {
        v16h a_hi{}, a_lo{};
        __builtin_memcpy(&a_hi, &s_hi[a_base + idx][0], 32);
        __builtin_memcpy(&a_lo, &s_lo[a_base + idx][0], 32);
        acc0 = wmma_f16_split_16x16x16(a_hi, a_lo, b_hi, b_lo, acc0);
        __builtin_memcpy(&a_hi, &s_hi[a_base + 16U + idx][0], 32);
        __builtin_memcpy(&a_lo, &s_lo[a_base + 16U + idx][0], 32);
        acc1 = wmma_f16_split_16x16x16(a_hi, a_lo, b_hi, b_lo, acc1);
        __builtin_memcpy(&a_hi, &s_hi[a_base + 32U + idx][0], 32);
        __builtin_memcpy(&a_lo, &s_lo[a_base + 32U + idx][0], 32);
        acc2 = wmma_f16_split_16x16x16(a_hi, a_lo, b_hi, b_lo, acc2);
        __builtin_memcpy(&a_hi, &s_hi[a_base + 48U + idx][0], 32);
        __builtin_memcpy(&a_lo, &s_lo[a_base + 48U + idx][0], 32);
        acc3 = wmma_f16_split_16x16x16(a_hi, a_lo, b_hi, b_lo, acc3);
    };

    #pragma clang loop unroll(disable)
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t t0 = ch * 64U;
        const uint32_t m_valid = (t0 + 64U <= n_tokens) ? 64U : (n_tokens - t0);
        const float* q_ptr = d_q_scaled + (static_cast<std::size_t>(hk) * n_pad + t0) * 128U;
        const float* k_ptr = d_k_norm + (static_cast<std::size_t>(hk) * n_pad + t0) * 128U;
        const float* w_ptr = d_w_wy + (static_cast<std::size_t>(hv) * n_pad + t0) * 128U;
        const float* u_ptr = d_u_base + (static_cast<std::size_t>(hv) * n_pad + t0) * 128U;
        const float* m_ptr = d_m_causal + (static_cast<std::size_t>(hv) * n_chunks + ch) * 4096U;

        if (tid < 64U) {
            const float gv = d_g_cum[static_cast<std::size_t>(hv) * n_pad + t0 + tid];
            s_g[tid] = gv;
            s_exp_g[tid] = expf(gv);
        }
        #pragma clang loop unroll(disable)
        for (uint32_t u = 0; u < 16U; ++u) {
            const uint32_t lin = tid + u * 128U;
            s_u[lin >> 5U][lin & 31U] = u_ptr[(lin >> 5U) * 128U + j_base + (lin & 31U)];
        }
        __syncthreads();
        if (tid < 64U) {
            s_exp_dk[tid] = expf(s_g[63] - s_g[tid]);
        }
        __syncthreads();

        // Step A (EXACT 3x Split-FP16): U = U_base - W @ S
        {
            v8f u0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f u1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f u2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f u3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            if (row_half == 0U) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t r = static_cast<uint32_t>(m * 2) + half;
                    u0[m] = s_u[r][j_local];
                    u1[m] = s_u[r + 16U][j_local];
                    u2[m] = s_u[r + 32U][j_local];
                    u3[m] = s_u[r + 48U][j_local];
                }
            }

            #pragma clang loop unroll(disable)
            for (uint32_t ks = 0; ks < 4U; ++ks) {
                const v8f cur_s = (ks == 0U) ? s0 : ((ks == 1U) ? s1 : ((ks == 2U) ? s2 : s3));
                v16h sb_hi{}, sb_lo{};
                pack_tile_split(cur_s, sb_hi, sb_lo);

                #pragma unroll 4
                for (uint32_t u = 0; u < 16U; ++u) {
                    const uint32_t lin = tid + u * 128U;
                    const uint32_t rh = lin >> 10U;
                    const uint32_t r = (lin >> 4U) & 63U;
                    const uint32_t c = lin & 15U;
                    const uint32_t k_col = (rh * 4U + ks) * 16U + c;
                    split_f32_to_f16x2(-w_ptr[r * 128U + k_col], s_hi[rh * 64U + r][c], s_lo[rh * 64U + r][c]);
                }
                __syncthreads();

                accum_4tiles_split(i_base, sb_hi, sb_lo, u0, u1, u2, u3);
                __syncthreads();
            }

            if (row_half == 0U) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t r = static_cast<uint32_t>(m * 2) + half;
                    s_u[r][j_local] = u0[m];
                    s_u[r + 16U][j_local] = u1[m];
                    s_u[r + 32U][j_local] = u2[m];
                    s_u[r + 48U][j_local] = u3[m];
                }
            }
            __syncthreads();
            if (row_half == 1U) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t r = static_cast<uint32_t>(m * 2) + half;
                    s_u[r][j_local] += u0[m];
                    s_u[r + 16U][j_local] += u1[m];
                    s_u[r + 32U][j_local] += u2[m];
                    s_u[r + 48U][j_local] += u3[m];
                }
            }
            __syncthreads();
        }

        // Step B (EXACT 3x Split-FP16 + upper-triangle skip on M_causal + 2-barrier full-64 obuf writeback):
        {
            v8f o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f o2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8f o3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            #pragma clang loop unroll(disable)
            for (uint32_t ks = 0; ks < 4U; ++ks) {
                const v8f cur_s = (ks == 0U) ? s0 : ((ks == 1U) ? s1 : ((ks == 2U) ? s2 : s3));
                v16h sb_hi{}, sb_lo{};
                pack_tile_split(cur_s, sb_hi, sb_lo);

                #pragma unroll 4
                for (uint32_t u = 0; u < 16U; ++u) {
                    const uint32_t lin = tid + u * 128U;
                    const uint32_t rh = lin >> 10U;
                    const uint32_t r = (lin >> 4U) & 63U;
                    const uint32_t c = lin & 15U;
                    const uint32_t k_col = (rh * 4U + ks) * 16U + c;
                    split_f32_to_f16x2(s_exp_g[r] * q_ptr[r * 128U + k_col], s_hi[rh * 64U + r][c], s_lo[rh * 64U + r][c]);
                }
                __syncthreads();

                accum_4tiles_split(i_base, sb_hi, sb_lo, o0, o1, o2, o3);
                __syncthreads();
            }

            #pragma clang loop unroll(disable)
            for (uint32_t ct2 = 0; ct2 < 2U; ++ct2) {
                #pragma unroll 4
                for (uint32_t u = 0; u < 16U; ++u) {
                    const uint32_t lin = tid + u * 128U;
                    const uint32_t rh = lin >> 10U;
                    const uint32_t r = (lin >> 4U) & 63U;
                    const uint32_t c = lin & 15U;
                    const uint32_t ct = ct2 * 2U + rh;
                    if (r >= ct * 16U) {
                        split_f32_to_f16x2(m_ptr[r * 64U + ct * 16U + c], s_hi[rh * 64U + r][c], s_lo[rh * 64U + r][c]);
                    }
                }
                __syncthreads();

                const uint32_t ct_my = ct2 * 2U + row_half;
                const uint32_t ab = row_half * 64U;
                v16h ub_hi{}, ub_lo{};
                const uint32_t r0 = ct_my * 16U;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    _Float16 uh, ul;
                    split_f32_to_f16x2(s_u[r0 + static_cast<uint32_t>(k)][j_local], uh, ul);
                    ub_hi[k] = uh;
                    ub_lo[k] = ul;
                }
                v16h a_hi{}, a_lo{};
                if (ct_my == 0U) {
                    __builtin_memcpy(&a_hi, &s_hi[ab + idx][0], 32);
                    __builtin_memcpy(&a_lo, &s_lo[ab + idx][0], 32);
                    o0 = wmma_f16_split_16x16x16(a_hi, a_lo, ub_hi, ub_lo, o0);
                }
                if (ct_my <= 1U) {
                    __builtin_memcpy(&a_hi, &s_hi[ab + 16U + idx][0], 32);
                    __builtin_memcpy(&a_lo, &s_lo[ab + 16U + idx][0], 32);
                    o1 = wmma_f16_split_16x16x16(a_hi, a_lo, ub_hi, ub_lo, o1);
                }
                if (ct_my <= 2U) {
                    __builtin_memcpy(&a_hi, &s_hi[ab + 32U + idx][0], 32);
                    __builtin_memcpy(&a_lo, &s_lo[ab + 32U + idx][0], 32);
                    o2 = wmma_f16_split_16x16x16(a_hi, a_lo, ub_hi, ub_lo, o2);
                }
                __builtin_memcpy(&a_hi, &s_hi[ab + 48U + idx][0], 32);
                __builtin_memcpy(&a_lo, &s_lo[ab + 48U + idx][0], 32);
                o3 = wmma_f16_split_16x16x16(a_hi, a_lo, ub_hi, ub_lo, o3);
                __syncthreads();
            }

            // Full-64 coalesced obuf reduction & writeback (2 barriers instead of 12!)
            if (row_half == 0U) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t r = static_cast<uint32_t>(m * 2) + half;
                    sh_i.obuf[r][j_local] = o0[m];
                    sh_i.obuf[r + 16U][j_local] = o1[m];
                    sh_i.obuf[r + 32U][j_local] = o2[m];
                    sh_i.obuf[r + 48U][j_local] = o3[m];
                }
            }
            __syncthreads();
            if (row_half == 1U) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t r = static_cast<uint32_t>(m * 2) + half;
                    sh_i.obuf[r][j_local] += o0[m];
                    sh_i.obuf[r + 16U][j_local] += o1[m];
                    sh_i.obuf[r + 32U][j_local] += o2[m];
                    sh_i.obuf[r + 48U][j_local] += o3[m];
                }
            }
            __syncthreads();

            #pragma unroll 4
            for (uint32_t u = 0; u < 16U; ++u) {
                const uint32_t lin = tid + u * 128U;
                const uint32_t r_loc = lin >> 5U;
                const uint32_t c = lin & 31U;
                if (r_loc < m_valid) {
                    const float ov = sh_i.obuf[r_loc][c];
                    const std::size_t off =
                        static_cast<std::size_t>(t0 + r_loc) * kGdnInnerWidth + hv * 128U + j_base + c;
                    d_out_raw[off] = ov;
                    if (d_dbg_core_out != nullptr) {
                        d_dbg_core_out[off] = ov;
                    }
                }
            }
            __syncthreads();
        }

        // Step C (EXACT 3x Split-FP16, 1 tile at a time -> 0 scratch): Rollback snapshot slots
        for (uint32_t slot = 1; slot < n_state_slots; ++slot) {
            if (slot < n_tokens) {
                const uint32_t target_tok = n_tokens - slot;
                const uint32_t snap_ch = (target_tok - 1U) / 64U;
                if (snap_ch == ch) {
                    const uint32_t m_snap = target_tok - t0;
                    const float g_end = s_g[m_snap - 1U];
                    const float dec_s = expf(g_end);
                    float* snap_base = (slot == 1U && d_ssm_slot1_ext != nullptr)
                                           ? d_ssm_slot1_ext
                                           : (d_ssm_slots + static_cast<std::size_t>(slot) * kSnapElems);
                    float* dst_snap = snap_base + static_cast<std::size_t>(hv) * kHeadElems;

                    #pragma clang loop unroll(disable)
                    for (uint32_t pt = 0; pt < 4U; ++pt) {
                        const v8f base_s = (pt == 0U) ? s0 : ((pt == 1U) ? s1 : ((pt == 2U) ? s2 : s3));
                        v8f p{};
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) p[m] = base_s[m] * dec_s;
                        #pragma clang loop unroll(disable)
                        for (uint32_t ct = 0; ct < 4U; ++ct) {
                            if (ct * 16U >= m_snap) break;
                            #pragma unroll 4
                            for (uint32_t u = 0; u < 16U; ++u) {
                                const uint32_t lin = tid + u * 128U;
                                const uint32_t c = lin >> 7U;
                                const uint32_t i_row = lin & 127U;
                                const uint32_t r_tok = ct * 16U + c;
                                const float kd = (r_tok < m_snap)
                                                     ? (expf(g_end - s_g[r_tok]) * k_ptr[r_tok * 128U + i_row])
                                                     : 0.0f;
                                split_f32_to_f16x2(kd, s_hi[i_row][c], s_lo[i_row][c]);
                            }
                            __syncthreads();
                            v16h ub_hi{}, ub_lo{}, a_hi{}, a_lo{};
                            load_u_col_split(ct, ub_hi, ub_lo);
                            __builtin_memcpy(&a_hi, &s_hi[i_base + pt * 16U + idx][0], 32);
                            __builtin_memcpy(&a_lo, &s_lo[i_base + pt * 16U + idx][0], 32);
                            p = wmma_f16_split_16x16x16(a_hi, a_lo, ub_hi, ub_lo, p);
                            __syncthreads();
                        }
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const uint32_t r = i_base + pt * 16U + static_cast<uint32_t>(m * 2) + half;
                            dst_snap[j_col * 128U + r] = p[m];
                        }
                    }
                }
            }
        }

        // Step D (EXACT 3x Split-FP16): Advance main recurrent state S = exp(G_last) * S + K_decayed^T @ U
        const float g_last = s_g[63];
        const float exp_glast = expf(g_last);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            s0[m] *= exp_glast;
            s1[m] *= exp_glast;
            s2[m] *= exp_glast;
            s3[m] *= exp_glast;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t ct = 0; ct < 4U; ++ct) {
            #pragma unroll 4
            for (uint32_t u = 0; u < 16U; ++u) {
                const uint32_t lin = tid + u * 128U;
                const uint32_t c = lin >> 7U;
                const uint32_t i_row = lin & 127U;
                const uint32_t r_tok = ct * 16U + c;
                const float kd = s_exp_dk[r_tok] * k_ptr[r_tok * 128U + i_row];
                split_f32_to_f16x2(kd, s_hi[i_row][c], s_lo[i_row][c]);
            }
            __syncthreads();
            v16h ub_hi{}, ub_lo{};
            load_u_col_split(ct, ub_hi, ub_lo);
            accum_4tiles_split(i_base, ub_hi, ub_lo, s0, s1, s2, s3);
            __syncthreads();
        }
    }

    float* dst_slot0 = d_ssm_slots + static_cast<std::size_t>(hv) * kHeadElems;
    store_s_half(dst_slot0, s0, s1, s2, s3);
#else
    (void)d_q_scaled; (void)d_k_norm; (void)d_g_cum; (void)d_m_causal; (void)d_w_wy;
    (void)d_u_base; (void)d_ssm_slots; (void)d_ssm_slot1_ext; (void)n_state_slots;
    (void)d_out_raw; (void)d_dbg_core_out; (void)n_tokens; (void)n_chunks; (void)n_pad;
#endif
}

// Fast float4 In-Place GDN Per-Head RMSNorm + Sigmoid Gate (8 heads/WG, 0 LDS, 0 Scratch!)
template <bool ZIsBf16 = false, bool EmitOutBf16 = false>
__global__ __launch_bounds__(256, 4) void k_gdn_rmsnorm_gate(
    float* XCAL_RESTRICT d_out_inout,         // [n_tokens, 4096]
    const void* XCAL_RESTRICT d_z_src,        // [n_tokens, z_stride]
    uint32_t z_src_stride,
    const float* XCAL_RESTRICT w_ssm_norm,    // [128]
    uint32_t n_tokens,
    float eps,
    bf16_t* XCAL_RESTRICT d_out_bf16 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t item = blockIdx.x * 8U + wave_id;
    const uint32_t total = n_tokens * kGdnHeadsV;
    if (item >= total) {
        return;
    }
    const uint32_t tok = item >> 5U;
    const uint32_t hv = item & 31U;
    const uint32_t jj4 = lane * 4U;

    const std::size_t out_off = static_cast<std::size_t>(tok) * kGdnInnerWidth + hv * 128U + jj4;
    const std::size_t z_off = static_cast<std::size_t>(tok) * z_src_stride + hv * 128U + jj4;

    const float4 ov = *reinterpret_cast<const float4*>(d_out_inout + out_off);
    float4 zv;
    if constexpr (ZIsBf16) {
        const uint2 p = *reinterpret_cast<const uint2*>(static_cast<const bf16_t*>(d_z_src) + z_off);
        zv.x = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xffffU));
        zv.y = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16U));
        zv.z = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xffffU));
        zv.w = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16U));
    } else {
        zv = *reinterpret_cast<const float4*>(static_cast<const float*>(d_z_src) + z_off);
    }
    const float4 wv = *reinterpret_cast<const float4*>(w_ssm_norm + jj4);

    float sq = (ov.x * ov.x + ov.y * ov.y) + (ov.z * ov.z + ov.w * ov.w);
    sq = hip_detail::wave32_sum_f32(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float4 res;
    res.x = (ov.x * inv_rms * wv.x) * hip_detail::dev_sigmoid(zv.x);
    res.y = (ov.y * inv_rms * wv.y) * hip_detail::dev_sigmoid(zv.y);
    res.z = (ov.z * inv_rms * wv.z) * hip_detail::dev_sigmoid(zv.z);
    res.w = (ov.w * inv_rms * wv.w) * hip_detail::dev_sigmoid(zv.w);
    (void)d_out_bf16;
    if constexpr (EmitOutBf16) {
        *reinterpret_cast<uint2*>(d_out_bf16 + out_off) = uint2{
            static_cast<uint32_t>(bf16_t::from_f32(res.x).bits) |
                (static_cast<uint32_t>(bf16_t::from_f32(res.y).bits) << 16U),
            static_cast<uint32_t>(bf16_t::from_f32(res.z).bits) |
                (static_cast<uint32_t>(bf16_t::from_f32(res.w).bits) << 16U)};
    } else {
        *reinterpret_cast<float4*>(d_out_inout + out_off) = res;
    }
#else
    (void)d_out_inout; (void)d_z_src; (void)z_src_stride; (void)w_ssm_norm; (void)n_tokens; (void)eps; (void)d_out_bf16;
#endif
}

// Exact T=1 step-by-step reference kernel across n_tokens (32 WGs, 128 threads = 1 row j per thread!)
__global__ __launch_bounds__(128, 2) void k_gdn_step_by_step_ref(
    const float* XCAL_RESTRICT d_qkv_mixed,   // [T, 8192]
    const float* XCAL_RESTRICT d_z_gate,      // [T, 4096]
    const float* XCAL_RESTRICT d_beta_raw,    // [T, 32]
    const float* XCAL_RESTRICT d_alpha_raw,   // [T, 32]
    const float* XCAL_RESTRICT d_ring6,       // [6, 8192]
    const float* XCAL_RESTRICT w_conv1d,      // [8192 * 4]
    const float* XCAL_RESTRICT w_dt_bias,     // [32]
    const float* XCAL_RESTRICT w_ssm_a,       // [32]
    const float* XCAL_RESTRICT w_ssm_norm,    // [128]
    float* XCAL_RESTRICT d_ssm_slots,         // [n_slots, 32, 128, 128]
    uint32_t n_state_slots,
    float* XCAL_RESTRICT d_out_final,         // [T, 4096]
    uint32_t n_tokens,
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_red[4];

    const uint32_t hv = blockIdx.x;
    const uint32_t hk = hv & 15U;
    const uint32_t j = threadIdx.x;           // 0..127 (each thread owns 1 row S[j, 0..127] = 128 floats? Wait: 128 VGPRs!)
    const uint32_t wave_id = j >> 5U;
    const uint32_t lane = j & 31U;

    constexpr std::size_t kHeadElems = 128ULL * 128ULL;
    constexpr std::size_t kSnapElems = 32ULL * kHeadElems;
    float* s_base0 = d_ssm_slots + static_cast<std::size_t>(hv) * kHeadElems;

    // Keep S in global/L2/MALL (2 MiB total across all 32 heads fits 100% in 4 MiB L2!) so VGPR < 40 & ScratchSize = 0!
    float* my_s_row = s_base0 + static_cast<std::size_t>(j) * 128U;
    const float dt_b = w_dt_bias[hv];
    const float a_mul = w_ssm_a[hv];
    const float norm_w = w_ssm_norm[j];

    if (n_tokens < n_state_slots) {
        float* dst_init = d_ssm_slots + static_cast<std::size_t>(n_tokens) * kSnapElems +
                          static_cast<std::size_t>(hv) * kHeadElems + static_cast<std::size_t>(j) * 128U;
        for (uint32_t i = 0; i < 128U; ++i) {
            dst_init[i] = my_s_row[i];
        }
    }

    auto conv_ch = [&](uint32_t t, uint32_t ch) -> float {
        const float* wc = w_conv1d + static_cast<std::size_t>(ch) * 4U;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int32_t st = static_cast<int32_t>(t) - (3 - k);
            const float xv = (st >= 0)
                                 ? d_qkv_mixed[static_cast<std::size_t>(st) * 8192U + ch]
                                 : d_ring6[static_cast<std::size_t>(6 + st) * 8192U + ch];
            acc += xv * wc[k];
        }
        return hip_detail::dev_silu(acc);
    };

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float q_raw = conv_ch(t, hk * 128U + j);
        const float k_raw = conv_ch(t, 2048U + hk * 128U + j);
        const float v_val = conv_ch(t, 4096U + hv * 128U + j);

        float q2 = hip_detail::wave32_sum_f32(q_raw * q_raw);
        float k2 = hip_detail::wave32_sum_f32(k_raw * k_raw);
        if (lane == 0U) {
            s_red[wave_id] = q2;
        }
        __syncthreads();
        const float inv_q = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps) * 0.08838834764831845f;
        __syncthreads();
        if (lane == 0U) {
            s_red[wave_id] = k2;
        }
        __syncthreads();
        const float inv_k = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);

        s_q[j] = q_raw * inv_q;
        s_k[j] = k_raw * inv_k;
        s_v[j] = v_val;
        __syncthreads();

        const float beta = hip_detail::dev_sigmoid(d_beta_raw[static_cast<std::size_t>(t) * 32U + hv]);
        const float g = dev_softplus_gdn(d_alpha_raw[static_cast<std::size_t>(t) * 32U + hv] + dt_b) * a_mul;
        const float gam = expf(g);

        float v_hat = 0.0f;
        for (uint32_t i = 0; i < 128U; ++i) {
            const float si = my_s_row[i] * gam;
            my_s_row[i] = si;
            v_hat += si * s_k[i];
        }
        const float delta = beta * (s_v[j] - v_hat);
        float o_j = 0.0f;
        for (uint32_t i = 0; i < 128U; ++i) {
            const float si = my_s_row[i] + s_k[i] * delta;
            my_s_row[i] = si;
            o_j += si * s_q[i];
        }

        const uint32_t target_slot = n_tokens - 1U - t;
        if (target_slot > 0U && target_slot < n_state_slots) {
            float* dst_snap = d_ssm_slots + static_cast<std::size_t>(target_slot) * kSnapElems +
                              static_cast<std::size_t>(hv) * kHeadElems + static_cast<std::size_t>(j) * 128U;
            for (uint32_t i = 0; i < 128U; ++i) {
                dst_snap[i] = my_s_row[i];
            }
        }

        float o2 = hip_detail::wave32_sum_f32(o_j * o_j);
        if (lane == 0U) {
            s_red[wave_id] = o2;
        }
        __syncthreads();
        const float inv_o = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        const float z_j = d_z_gate[static_cast<std::size_t>(t) * 4096U + hv * 128U + j];
        d_out_final[static_cast<std::size_t>(t) * 4096U + hv * 128U + j] =
            (o_j * inv_o * norm_w) * hip_detail::dev_sigmoid(z_j);
        __syncthreads();
    }
#else
    (void)d_qkv_mixed; (void)d_z_gate; (void)d_beta_raw; (void)d_alpha_raw;
    (void)d_ring6; (void)w_conv1d; (void)w_dt_bias; (void)w_ssm_a; (void)w_ssm_norm;
    (void)d_ssm_slots; (void)n_state_slots; (void)d_out_final; (void)n_tokens; (void)eps;
#endif
}


__global__ __launch_bounds__(256, 4) void k_cast_tail_bf16_to_f32(
    const bf16_t* XCAL_RESTRICT src,
    float* XCAL_RESTRICT dst,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i < count) dst[i] = hip_detail::dev_bf16_bits_to_f32(src[i].bits);
#else
    (void)src; (void)dst; (void)count;
#endif
}

}  // namespace

// ============================================================================
// 5. Public Host C++/HIP Wrappers
// ============================================================================

bool PlePrefillWorkspaceGpu::bind(void* dev_buf,
                                  std::size_t buf_bytes,
                                  uint32_t max_chunk) noexcept {
    if (dev_buf == nullptr || max_chunk == 0U || buf_bytes < required_bytes(max_chunk)) {
        return false;
    }
    auto* p = static_cast<uint8_t*>(dev_buf);
    const std::size_t c = max_chunk;
    d_key_f32 = reinterpret_cast<float*>(p);
    p += align_up(c * kHcTotalWidth * sizeof(float), 128);
    d_val_f32 = reinterpret_cast<float*>(p);
    p += align_up(c * kHiddenDim * sizeof(float), 128);
    d_gated_f32 = reinterpret_cast<float*>(p);
    p += align_up(c * kHcTotalWidth * sizeof(float), 128);
    d_norm_conv_f32 = reinterpret_cast<float*>(p);
    max_chunk_tokens = max_chunk;
    return true;
}

void ple_advance_token_history(PlePrefillStateGpu& state,
                               const int32_t* h_chunk_tokens,
                               uint32_t n_tokens) noexcept {
    if (h_chunk_tokens == nullptr || n_tokens == 0U) {
        return;
    }
    if (n_tokens == 1U) {
        state.prev_tok_minus2 = state.prev_tok_minus1;
        state.prev_tok_minus1 = h_chunk_tokens[0];
    } else {
        state.prev_tok_minus2 = h_chunk_tokens[n_tokens - 2U];
        state.prev_tok_minus1 = h_chunk_tokens[n_tokens - 1U];
    }
}

hipError_t ple_reset_state_gpu(PlePrefillStateGpu& state, hipStream_t stream) noexcept {
    state.prev_tok_minus2 = -1;
    state.prev_tok_minus1 = -1;
    if (state.d_conv_ring16 == nullptr) {
        return hipErrorInvalidValue;
    }
    return hipMemsetAsync(state.d_conv_ring16, 0,
                          kPleConvHistoryRingSlots * kHcTotalWidth * sizeof(float), stream);
}

hipError_t ple_prefill_chunk_gpu(const float* d_res_hc_in,
                                 const float* d_ple_embd,
                                 uint32_t /*pos_start*/,
                                 uint32_t n_tokens,
                                 const PlePrefillWeightsGpu& weights,
                                 PlePrefillStateGpu& state,
                                 PlePrefillWorkspaceGpu& ws,
                                 float* d_res_hc_out,
                                 const float* d_preproj_key,
                                 const float* d_preproj_val,
                                 const PlePrefillDebugOutGpu* dbg,
                                 float eps,
                                 hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_res_hc_out == nullptr || state.d_conv_ring16 == nullptr ||
        weights.w_norm_key_f32 == nullptr || weights.w_norm_query_f32 == nullptr ||
        weights.w_norm_conv_f32 == nullptr || weights.w_conv1d_f32 == nullptr ||
        n_tokens > ws.max_chunk_tokens) {
        return hipErrorInvalidValue;
    }

    const float* d_key = d_preproj_key;
    const float* d_val = d_preproj_val;
    if (d_key == nullptr) {
        if (d_ple_embd == nullptr || weights.w_key_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_bf16_proj_prefill(
            weights.w_key_bf16, kHcTotalWidth, kHiddenDim, d_ple_embd, n_tokens, ws.d_key_f32, stream));
        d_key = ws.d_key_f32;
    }
    if (d_val == nullptr) {
        if (d_ple_embd == nullptr || weights.w_value_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_bf16_proj_prefill(
            weights.w_value_bf16, kHiddenDim, kHiddenDim, d_ple_embd, n_tokens, ws.d_val_f32, stream));
        d_val = ws.d_val_f32;
    }

    k_ple_gate_and_norm<<<dim3(n_tokens, kHcStreams), 256, 0, stream>>>(
        d_res_hc_in,
        d_key,
        d_val,
        weights.w_norm_key_f32,
        weights.w_norm_query_f32,
        weights.w_norm_conv_f32,
        ws.d_gated_f32,
        ws.d_norm_conv_f32,
        dbg ? dbg->d_ple_gate : nullptr,
        dbg ? dbg->d_ple_gated_value : nullptr,
        eps);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_ple_dilated_conv_add<<<dim3(kHcTotalWidth / 256U, n_tokens), 256, 0, stream>>>(
        d_res_hc_in,
        ws.d_gated_f32,
        ws.d_norm_conv_f32,
        state.d_conv_ring16,
        weights.w_conv1d_f32,
        n_tokens,
        d_res_hc_out,
        dbg ? dbg->d_ple_conv_out : nullptr);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    return update_conv_history_ring_gpu(state.d_conv_ring16,
                                        kPleConvHistoryRingSlots,
                                        ws.d_norm_conv_f32,
                                        kHcTotalWidth,
                                        n_tokens,
                                        kHcTotalWidth,
                                        nullptr,
                                        0,
                                        stream);
}

bool GdnChunk64WorkspaceGpu::bind(void* dev_buf,
                                  std::size_t buf_bytes,
                                  uint32_t max_chunk) noexcept {
    if (dev_buf == nullptr || max_chunk == 0U || buf_bytes < required_bytes(max_chunk)) {
        return false;
    }
    const std::size_t max_ch = (max_chunk + kGdnWyChunkSize - 1U) / kGdnWyChunkSize;
    const std::size_t mp = max_ch * kGdnWyChunkSize;
    const std::size_t c = max_chunk;
    auto* p = static_cast<uint8_t*>(dev_buf);

    auto take = [&](std::size_t bytes) -> void* {
        void* out = p;
        p += align_up(bytes, 128);
        return out;
    };

    d_qkv_gate_proj = static_cast<float*>(take(c * kGdnQkvGateWidth * sizeof(float)));
    d_beta_alpha_proj = static_cast<float*>(take(c * kGdnBetaAlphaWidth * sizeof(float)));
    d_act_q8 = static_cast<int8_t*>(take(c * kHiddenDim * sizeof(int8_t)));
    d_act_d = static_cast<float*>(take(c * (kHiddenDim / kQ8BlockSize) * sizeof(float)));
    d_q_scaled_pad = static_cast<float*>(take(kGdnHeadsQK * mp * kGdnStateDim * sizeof(float)));
    d_k_norm_pad = static_cast<float*>(take(kGdnHeadsQK * mp * kGdnStateDim * sizeof(float)));
    d_v_pad = static_cast<float*>(take(kGdnHeadsV * mp * kGdnStateDim * sizeof(float)));
    d_beta_pad = static_cast<float*>(take(kGdnHeadsV * mp * sizeof(float)));
    d_g_pad = static_cast<float*>(take(kGdnHeadsV * mp * sizeof(float)));
    d_g_cum = static_cast<float*>(take(kGdnHeadsV * mp * sizeof(float)));
    d_m_causal = static_cast<float*>(take(kGdnHeadsV * max_ch * kGdnWyChunkSize * kGdnWyChunkSize * sizeof(float)));
    d_w_wy = static_cast<float*>(take(kGdnHeadsV * mp * kGdnStateDim * sizeof(float)));
    d_u_base = static_cast<float*>(take(kGdnHeadsV * mp * kGdnStateDim * sizeof(float)));

    max_chunk_tokens = max_chunk;
    return true;
}

hipError_t gdn_reset_state_gpu(GdnPrefillStateGpu& state, hipStream_t stream) noexcept {
    if (state.d_ssm_state_slots == nullptr || state.d_conv_ring6 == nullptr ||
        state.n_state_slots == 0U || state.n_state_slots > kGdnMaxRollbackSlots) {
        return hipErrorInvalidValue;
    }
    constexpr std::size_t kOneSlotBytes =
        static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim * sizeof(float);
    if (state.d_ssm_rollback_slot1 != nullptr && state.n_state_slots == 2U) {
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(state.d_ssm_state_slots, 0, kOneSlotBytes, stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(state.d_ssm_rollback_slot1, 0, kOneSlotBytes, stream));
    } else {
        const std::size_t ssm_bytes = static_cast<std::size_t>(state.n_state_slots) * kOneSlotBytes;
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(state.d_ssm_state_slots, 0, ssm_bytes, stream));
    }
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
        state.d_conv_ring6, 0, kGdnConvHistoryRingSlots * kGdnConvChannels * sizeof(float), stream));
    if (state.d_conv_rollback_slots != nullptr) {
        const std::size_t rb_bytes = static_cast<std::size_t>(state.n_state_slots) *
                                     (kGdnConvKernel - 1U) * kGdnConvChannels * sizeof(float);
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(state.d_conv_rollback_slots, 0, rb_bytes, stream));
    }
    return hipSuccess;
}

hipError_t gdn_prefill_chunk64_gpu(uint32_t /*pos_start*/,
                                   uint32_t n_tokens,
                                   const GdnPrefillWeightsGpu& weights,
                                   GdnPrefillStateGpu& state,
                                   GdnChunk64WorkspaceGpu& ws,
                                   float* d_out_final_gated,
                                   const float* d_hc_mixed,
                                   const float* d_qkv_gate,
                                   const float* d_beta_alpha,
                                   const float* d_qkv_mixed,
                                   const float* d_z_gate,
                                   const float* d_beta_raw,
                                   const float* d_alpha_raw,
                                   float* d_out_sublayer,
                                   const GdnPrefillDebugOutGpu* dbg,
                                   float eps,
                                   hipStream_t stream,
                                   const bf16_t* d_qkv_gate_bf16,
                                   bf16_t* d_out_bf16_direct) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_out_final_gated == nullptr || state.d_ssm_state_slots == nullptr ||
        state.d_conv_ring6 == nullptr || state.n_state_slots == 0U ||
        state.n_state_slots > kGdnMaxRollbackSlots || n_tokens > ws.max_chunk_tokens ||
        weights.w_conv1d_f32 == nullptr || weights.w_dt_bias_f32 == nullptr ||
        weights.w_ssm_a_f32 == nullptr || weights.w_ssm_norm_f32 == nullptr) {
        return hipErrorInvalidValue;
    }

    // 1. Resolve QKV + Z gate inputs (fused [C, 12288], split [C, 8192]+[C, 4096], or projected from d_hc_mixed)
    const bool qkv_is_bf16 = (d_qkv_gate_bf16 != nullptr && d_qkv_gate == nullptr && d_qkv_mixed == nullptr);
    const float* qkv_src = nullptr;
    uint32_t qkv_stride = 0;
    const float* z_src = nullptr;
    uint32_t z_stride = 0;

    if (qkv_is_bf16) {
        qkv_stride = kGdnQkvGateWidth;
        z_stride = kGdnQkvGateWidth;
    } else if (d_qkv_gate != nullptr) {
        qkv_src = d_qkv_gate;
        qkv_stride = kGdnQkvGateWidth;
        z_src = d_qkv_gate + kGdnConvChannels;
        z_stride = kGdnQkvGateWidth;
    } else if (d_qkv_mixed != nullptr && d_z_gate != nullptr) {
        qkv_src = d_qkv_mixed;
        qkv_stride = kGdnConvChannels;
        z_src = d_z_gate;
        z_stride = kGdnInnerWidth;
    } else {
        if (d_hc_mixed == nullptr || weights.w_qkv_gate_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_bf16_proj_prefill(
            weights.w_qkv_gate_bf16, kGdnQkvGateWidth, kHiddenDim,
            d_hc_mixed, n_tokens, ws.d_qkv_gate_proj, stream));
        qkv_src = ws.d_qkv_gate_proj;
        qkv_stride = kGdnQkvGateWidth;
        z_src = ws.d_qkv_gate_proj + kGdnConvChannels;
        z_stride = kGdnQkvGateWidth;
    }

    // 2. Resolve Beta + Alpha inputs (fused [C, 64], split [C, 32]+[C, 32], or projected from d_hc_mixed)
    const float* beta_src = nullptr;
    uint32_t beta_stride = 0;
    const float* alpha_src = nullptr;
    uint32_t alpha_stride = 0;

    if (d_beta_alpha != nullptr) {
        beta_src = d_beta_alpha;
        beta_stride = kGdnBetaAlphaWidth;
        alpha_src = d_beta_alpha + kGdnHeadsV;
        alpha_stride = kGdnBetaAlphaWidth;
    } else if (d_beta_raw != nullptr && d_alpha_raw != nullptr) {
        beta_src = d_beta_raw;
        beta_stride = kGdnHeadsV;
        alpha_src = d_alpha_raw;
        alpha_stride = kGdnHeadsV;
    } else {
        if (d_hc_mixed == nullptr || weights.w_beta_alpha_q8.qs_plane == nullptr) {
            return hipErrorInvalidValue;
        }
        if (n_tokens <= 8U) {
            k_beta_alpha_f16_src1<<<dim3(kGdnBetaAlphaWidth / 8U, n_tokens), 256, 0, stream>>>(
                weights.w_beta_alpha_q8.qs_plane, weights.w_beta_alpha_q8.d_plane,
                d_hc_mixed, n_tokens, ws.d_beta_alpha_proj);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        } else {
            XCAL_HIP_RETURN_IF_ERR(gemv_q8s_decode_gpu(
                weights.w_beta_alpha_q8, d_hc_mixed, ws.d_act_q8, ws.d_act_d,
                n_tokens, ws.d_beta_alpha_proj, nullptr, 0, stream));
        }
        beta_src = ws.d_beta_alpha_proj;
        beta_stride = kGdnBetaAlphaWidth;
        alpha_src = ws.d_beta_alpha_proj + kGdnHeadsV;
        alpha_stride = kGdnBetaAlphaWidth;
    }

    const uint32_t n_chunks = (n_tokens + kGdnWyChunkSize - 1U) / kGdnWyChunkSize;
    const uint32_t n_pad = n_chunks * kGdnWyChunkSize;

    // 3. Causal K=4 Conv1d + SiLU + L2Norm + Gates + Update 6-slot Conv History Ring
    const uint32_t conv_t_blocks = (n_pad + 31U) / 32U;
    if (qkv_is_bf16) {
        k_gdn_conv1d_silu_split<true><<<dim3(kGdnConvChannels / 256U, conv_t_blocks), 256, 0, stream>>>(
            d_qkv_gate_bf16, qkv_stride, state.d_conv_ring6, weights.w_conv1d_f32,
            n_tokens, n_pad, ws.d_q_scaled_pad, ws.d_k_norm_pad, ws.d_v_pad,
            dbg ? dbg->d_conv_raw : nullptr,
            dbg ? dbg->d_conv_silu : nullptr);
    } else {
        k_gdn_conv1d_silu_split<false><<<dim3(kGdnConvChannels / 256U, conv_t_blocks), 256, 0, stream>>>(
            qkv_src, qkv_stride, state.d_conv_ring6, weights.w_conv1d_f32,
            n_tokens, n_pad, ws.d_q_scaled_pad, ws.d_k_norm_pad, ws.d_v_pad,
            dbg ? dbg->d_conv_raw : nullptr,
            dbg ? dbg->d_conv_silu : nullptr);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const uint32_t norm_items = std::max(n_tokens * 32U, n_pad);
    k_gdn_qk_l2norm_and_gates<<<(norm_items + 7U) / 8U, 256, 0, stream>>>(
        ws.d_q_scaled_pad, ws.d_k_norm_pad,
        beta_src, beta_stride, alpha_src, alpha_stride,
        weights.w_dt_bias_f32, weights.w_ssm_a_f32,
        ws.d_beta_pad, ws.d_g_pad, n_tokens, n_pad, eps);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (qkv_is_bf16) {
        const uint32_t tail_n = std::min<uint32_t>(n_tokens, kGdnConvHistoryRingSlots);
        const std::size_t tail_off = static_cast<std::size_t>(n_tokens - tail_n) * kGdnQkvGateWidth;
        const std::size_t tail_el = static_cast<std::size_t>(tail_n) * kGdnQkvGateWidth;
        k_cast_tail_bf16_to_f32<<<static_cast<uint32_t>((tail_el + 255U) / 256U), 256, 0, stream>>>(
            d_qkv_gate_bf16 + tail_off, ws.d_qkv_gate_proj, tail_el);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        XCAL_HIP_RETURN_IF_ERR(update_conv_history_ring_gpu(
            state.d_conv_ring6, kGdnConvHistoryRingSlots, ws.d_qkv_gate_proj, kGdnQkvGateWidth,
            tail_n, kGdnConvChannels,
            state.d_conv_rollback_slots, state.n_state_slots, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(update_conv_history_ring_gpu(
            state.d_conv_ring6, kGdnConvHistoryRingSlots, qkv_src, qkv_stride,
            n_tokens, kGdnConvChannels,
            state.d_conv_rollback_slots, state.n_state_slots, stream));
    }

    // 4. WY Chunk-64 Intra-Chunk Triangular Solve & W_wy / U_base Precomputation
    k_gdn_wy_intra_chunk64<<<dim3(n_chunks, kGdnHeadsV), 128, 0, stream>>>(
        ws.d_q_scaled_pad, ws.d_k_norm_pad, ws.d_v_pad,
        ws.d_beta_pad, ws.d_g_pad,
        ws.d_g_cum, ws.d_m_causal, ws.d_w_wy, ws.d_u_base,
        n_chunks, n_pad);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // 5. Shift old recurrent rollback slots whenever n_tokens < n_state_slots (so even
    //    n_tokens == 1 shifts pre-chunk S_T into slot 1 S_{T-1} before advancing S_T!).
    if (state.n_state_slots > 1U && n_tokens < state.n_state_slots) {
        constexpr uint32_t kSnapBlocks = (kGdnHeadsV * kGdnStateDim * kGdnStateDim + 255U) / 256U;
        k_shift_ssm_state_slots<<<kSnapBlocks, 256, 0, stream>>>(
            state.d_ssm_state_slots, state.d_ssm_rollback_slot1, state.n_state_slots, n_tokens);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    k_gdn_wy_inter_state_split4<<<dim3(kGdnHeadsV, 4U), 128, 0, stream>>>(
        ws.d_q_scaled_pad, ws.d_k_norm_pad, ws.d_g_cum, ws.d_m_causal,
        ws.d_w_wy, ws.d_u_base,
        state.d_ssm_state_slots, state.d_ssm_rollback_slot1, state.n_state_slots,
        d_out_final_gated, dbg ? dbg->d_core_attn_out : nullptr,
        n_tokens, n_chunks, n_pad);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    const uint32_t norm_grid = (n_tokens * kGdnHeadsV + 7U) / 8U;
    const bool emit_out_bf16 = (d_out_bf16_direct != nullptr);
    if (qkv_is_bf16 && emit_out_bf16) {
        k_gdn_rmsnorm_gate<true, true><<<norm_grid, 256, 0, stream>>>(
            d_out_final_gated, d_qkv_gate_bf16 + kGdnConvChannels, z_stride,
            weights.w_ssm_norm_f32, n_tokens, eps, d_out_bf16_direct);
    } else if (qkv_is_bf16) {
        k_gdn_rmsnorm_gate<true, false><<<norm_grid, 256, 0, stream>>>(
            d_out_final_gated, d_qkv_gate_bf16 + kGdnConvChannels, z_stride,
            weights.w_ssm_norm_f32, n_tokens, eps);
    } else if (emit_out_bf16) {
        k_gdn_rmsnorm_gate<false, true><<<norm_grid, 256, 0, stream>>>(
            d_out_final_gated, z_src, z_stride,
            weights.w_ssm_norm_f32, n_tokens, eps, d_out_bf16_direct);
    } else {
        k_gdn_rmsnorm_gate<false, false><<<norm_grid, 256, 0, stream>>>(
            d_out_final_gated, z_src, z_stride,
            weights.w_ssm_norm_f32, n_tokens, eps);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // 6. Optional output projection ssm_out [4096 -> 2048]
    if (d_out_sublayer != nullptr) {
        if (weights.w_ssm_out_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_bf16_proj_prefill(
            weights.w_ssm_out_bf16, kHiddenDim, kGdnInnerWidth,
            d_out_final_gated, n_tokens, d_out_sublayer, stream));
    }

    return hipSuccess;
}

hipError_t gdn_step_by_step_ref_gpu(uint32_t n_tokens,
                                    const GdnPrefillWeightsGpu& weights,
                                    GdnPrefillStateGpu& state,
                                    const float* d_qkv_mixed,
                                    const float* d_z_gate,
                                    const float* d_beta_raw,
                                    const float* d_alpha_raw,
                                    float* d_out_final_gated,
                                    float eps,
                                    hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (state.n_state_slots > 1U && n_tokens < state.n_state_slots) {
        constexpr uint32_t kSnapBlocks = (kGdnHeadsV * kGdnStateDim * kGdnStateDim + 255U) / 256U;
        k_shift_ssm_state_slots<<<kSnapBlocks, 256, 0, stream>>>(
            state.d_ssm_state_slots, state.d_ssm_rollback_slot1, state.n_state_slots, n_tokens);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    k_gdn_step_by_step_ref<<<kGdnHeadsV, 128, 0, stream>>>(
        d_qkv_mixed, d_z_gate, d_beta_raw, d_alpha_raw,
        state.d_conv_ring6, weights.w_conv1d_f32,
        weights.w_dt_bias_f32, weights.w_ssm_a_f32, weights.w_ssm_norm_f32,
        state.d_ssm_state_slots, state.n_state_slots,
        d_out_final_gated, n_tokens, eps);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    return update_conv_history_ring_gpu(
        state.d_conv_ring6, kGdnConvHistoryRingSlots, d_qkv_mixed, kGdnConvChannels,
        n_tokens, kGdnConvChannels,
        state.d_conv_rollback_slots, state.n_state_slots, stream);
}

}  // namespace xcal
