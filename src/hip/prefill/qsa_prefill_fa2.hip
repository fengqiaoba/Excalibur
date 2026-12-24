#include "xcal/prefill_attn_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "src/hip/hip_utils.hpp"
#include "xcal/hip_ops.hpp"

namespace xcal {

namespace {

using v16s = short __attribute__((ext_vector_type(16)));
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__)
inline constexpr float kMainAttnScale = 0.0625f;                // 1 / sqrt(256)
inline constexpr float kIndexerScale = 0.08838834764831845f;    // 1 / sqrt(128)
inline constexpr float kLlamaCppFattnMaxOffset = 3.0f * 0.6931f;
#endif

// ============================================================================
// 1. Self-Contained Wave32 BF16 WMMA Projection (M > 8 -> BF16 HPA, M <= 8 -> GEMV)
// ============================================================================

template <bool UseDenseF16>
__global__ __launch_bounds__(128, 4) void k_qsa_proj_wmma_64x64(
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
            const uint32_t lin = tid + ld * 128U;
            const uint32_t r = lin >> 2U;
            const uint32_t c8 = (lin & 3U) * 8U;

            if (bm + r < M) {
                const float* xp = d_x + static_cast<std::size_t>(bm + r) * K + k0 + c8;
                const float4 f0 = *reinterpret_cast<const float4*>(xp);
                const float4 f1 = *reinterpret_cast<const float4*>(xp + 4U);
                uint16_t* dst_a = &s_a[r][c8];
                if constexpr (UseDenseF16) {
                    dst_a[0] = hip_detail::dev_f32_to_f16_bits(f0.x);
                    dst_a[1] = hip_detail::dev_f32_to_f16_bits(f0.y);
                    dst_a[2] = hip_detail::dev_f32_to_f16_bits(f0.z);
                    dst_a[3] = hip_detail::dev_f32_to_f16_bits(f0.w);
                    dst_a[4] = hip_detail::dev_f32_to_f16_bits(f1.x);
                    dst_a[5] = hip_detail::dev_f32_to_f16_bits(f1.y);
                    dst_a[6] = hip_detail::dev_f32_to_f16_bits(f1.z);
                    dst_a[7] = hip_detail::dev_f32_to_f16_bits(f1.w);
                } else {
                    dst_a[0] = bf16_t::from_f32(f0.x).bits;
                    dst_a[1] = bf16_t::from_f32(f0.y).bits;
                    dst_a[2] = bf16_t::from_f32(f0.z).bits;
                    dst_a[3] = bf16_t::from_f32(f0.w).bits;
                    dst_a[4] = bf16_t::from_f32(f1.x).bits;
                    dst_a[5] = bf16_t::from_f32(f1.y).bits;
                    dst_a[6] = bf16_t::from_f32(f1.z).bits;
                    dst_a[7] = bf16_t::from_f32(f1.w).bits;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_a[r][c8]) = uint4{0, 0, 0, 0};
            }

            if (bn + r < N) {
                const uint4 w4 =
                    *reinterpret_cast<const uint4*>(&d_w[static_cast<std::size_t>(bn + r) * K + k0 + c8]);
                if constexpr (UseDenseF16) {
                    uint16_t* dst_b = &s_b[r][c8];
                    dst_b[0] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.x & 0xffffU)}.to_f32());
                    dst_b[1] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.x >> 16U)}.to_f32());
                    dst_b[2] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.y & 0xffffU)}.to_f32());
                    dst_b[3] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.y >> 16U)}.to_f32());
                    dst_b[4] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.z & 0xffffU)}.to_f32());
                    dst_b[5] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.z >> 16U)}.to_f32());
                    dst_b[6] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.w & 0xffffU)}.to_f32());
                    dst_b[7] = hip_detail::dev_f32_to_f16_bits(bf16_t{static_cast<uint16_t>(w4.w >> 16U)}.to_f32());
                } else {
                    *reinterpret_cast<uint4*>(&s_b[r][c8]) = w4;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_b[r][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 32U; ks += 16U) {
            if constexpr (UseDenseF16) {
                v16h ra0{}, ra1{}, rb0{}, rb1{};
                __builtin_memcpy(&ra0, &s_a[wm + idx][ks], 32);
                __builtin_memcpy(&ra1, &s_a[wm + 16U + idx][ks], 32);
                __builtin_memcpy(&rb0, &s_b[wn + idx][ks], 32);
                __builtin_memcpy(&rb1, &s_b[wn + 16U + idx][ks], 32);

                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra0, rb0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra0, rb1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra1, rb0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra1, rb1, acc11);
            } else {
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
                const float v = (!UseDenseF16 && round_out_bf16) ? bf16_t::from_f32(acc[i]).to_f32() : acc[i];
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

hipError_t launch_qsa_bf16_proj(const bf16_t* d_w,
                                uint32_t rows_n,
                                uint32_t cols_k,
                                const float* d_x,
                                uint32_t n_tokens,
                                bool use_dense_f16,
                                float* d_y,
                                hipStream_t stream) noexcept {
    if (n_tokens <= 8U) {
        return gemv_bf16_decode_gpu(d_w, rows_n, cols_k, d_x, n_tokens, d_y, nullptr, 0, stream);
    }
    const dim3 grid((rows_n + 63U) / 64U, (n_tokens + 63U) / 64U);
    if (use_dense_f16) {
        k_qsa_proj_wmma_64x64<true><<<grid, 128, 0, stream>>>(
            d_x, d_w, d_y, n_tokens, rows_n, cols_k, /*round_out_bf16=*/false);
    } else {
        k_qsa_proj_wmma_64x64<false><<<grid, 128, 0, stream>>>(
            d_x, d_w, d_y, n_tokens, rows_n, cols_k, /*round_out_bf16=*/true);
    }
    return hipGetLastError();
}

// ============================================================================
// 2. Partial Interleaved M-RoPE (d_rot = 64, sections = [11, 11, 10, 0], base = 1e7)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE void load_tok_pos_4d(const int32_t* d_inp_pos_4d,
                                                    uint32_t pos_start,
                                                    uint32_t tok_idx,
                                                    uint32_t n_tokens,
                                                    int32_t& p_t,
                                                    int32_t& p_h,
                                                    int32_t& p_w,
                                                    int32_t& p_e) noexcept {
    if (d_inp_pos_4d != nullptr) {
        p_t = d_inp_pos_4d[tok_idx];
        p_h = d_inp_pos_4d[n_tokens + tok_idx];
        p_w = d_inp_pos_4d[2U * n_tokens + tok_idx];
        p_e = d_inp_pos_4d[3U * n_tokens + tok_idx];
    } else {
        const int32_t p = static_cast<int32_t>(pos_start + tok_idx);
        p_t = p;
        p_h = p;
        p_w = p;
        p_e = p;
    }
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void dev_imrope_pair_32(uint32_t pair_m,
                                                       int32_t p_t,
                                                       int32_t p_h,
                                                       int32_t p_w,
                                                       float& x_lo,
                                                       float& x_hi) noexcept {
    // Match llama.cpp rope.cu / rope-fused.cuh: host FP32 theta_scale = powf(1e7f, -2.0f / 64.0f)
    constexpr float kThetaScale = 0.6042963862419128418f;  // exact IEEE FP32 powf(1e7f, -1.0f/32.0f)
    const uint32_t sec = pair_m % 3U;
    const int32_t pos = (sec == 0U) ? p_t : ((sec == 1U) ? p_h : p_w);
    const float phi = static_cast<float>(pos) * powf(kThetaScale, static_cast<float>(pair_m));
    float s = 0.0f;
    float c = 1.0f;
    sincosf(phi, &s, &c);
    const float v0 = x_lo;
    const float v1 = x_hi;
    x_lo = v0 * c - v1 * s;
    x_hi = v0 * s + v1 * c;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint32_t kv_cache_slot(uint32_t abs_pos,
                                                      uint32_t ring_cap) noexcept {
    return (ring_cap > 0U) ? (abs_pos % ring_cap) : abs_pos;
}
#endif

// ============================================================================
// 3. Stage 1 & 2: Q/K Norm + IMRoPE + FP16 KV Cache + 4-Token Mean-Pool Indexer
// ============================================================================

template <bool QGateIsBf16 = false>
__global__ __launch_bounds__(256, 2) void k_qsa_qkv_norm_imrope_cache(
    const void* XCAL_RESTRICT d_q_gate_full,    // [C, 8192] F32 or BF16
    const float* XCAL_RESTRICT d_k_raw,         // [C, 512]
    const float* XCAL_RESTRICT d_v_raw,         // [C, 512]
    const float* XCAL_RESTRICT w_q_norm,        // [256]
    const float* XCAL_RESTRICT w_k_norm,        // [256]
    const int32_t* XCAL_RESTRICT d_inp_pos_4d,  // optional [4, C]
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t ring_cap,
    fp16_t* XCAL_RESTRICT d_q_scaled_f16,       // [C, 16, 256]
    float* XCAL_RESTRICT d_gate_f32,            // [C, 4096]
    fp16_t* XCAL_RESTRICT d_k_cache_f16,        // [max_ctx, 2, 256]
    fp16_t* XCAL_RESTRICT d_v_cache_f16,        // [max_ctx, 2, 256]
    float* XCAL_RESTRICT d_dbg_q_rot,           // optional [C, 16, 256]
    float* XCAL_RESTRICT d_dbg_k_rot,           // optional [C, 2, 256]
    bool llama_f16_q_round,
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;   // 0..7
    const uint32_t lane = threadIdx.x & 31U;      // 0..31 (lane holds d = lane, lane+32, ..., lane+224!)
    const uint32_t item = blockIdx.x * 8U + wave_id;
    const uint32_t total_items = n_tokens * (kAttnHeadsQ + kAttnHeadsKV);  // C * 18
    if (item >= total_items) {
        return;
    }

    const uint32_t tok = item / 18U;
    const uint32_t sub = item - tok * 18U;

    int32_t p_t = 0, p_h = 0, p_w = 0, p_e = 0;
    load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, p_t, p_h, p_w, p_e);

    if (sub < kAttnHeadsQ) {
        const uint32_t h = sub;
        const std::size_t qg_off = static_cast<std::size_t>(tok) * kAttnQGateWidth + h * 512U;
        float* gate_dst = d_gate_f32 + static_cast<std::size_t>(tok) * kAttnOutWidth + h * 256U;

        float qv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t d = lane + i * 32U;
            float x, g_val;
            if constexpr (QGateIsBf16) {
                const bf16_t* qg_b = static_cast<const bf16_t*>(d_q_gate_full) + qg_off;
                x = hip_detail::dev_bf16_bits_to_f32(qg_b[d].bits);
                g_val = hip_detail::dev_bf16_bits_to_f32(qg_b[256U + d].bits);
            } else {
                const float* qg_f = static_cast<const float*>(d_q_gate_full) + qg_off;
                x = qg_f[d];
                g_val = qg_f[256U + d];
            }
            qv[i] = x;
            sq += x * x;
            gate_dst[d] = g_val;
        }
        sq = hip_detail::wave32_sum_f32(sq);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            qv[i] = (qv[i] * inv_rms) * w_q_norm[lane + i * 32U];
        }

        // Pair (lane, lane + 32) is (qv[0], qv[1]) inside the SAME lane!
        dev_imrope_pair_32(lane, p_t, p_h, p_w, qv[0], qv[1]);

        const std::size_t out_base = (static_cast<std::size_t>(tok) * kAttnHeadsQ + h) * 256U;
        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t d = lane + i * 32U;
            if (d_dbg_q_rot != nullptr) {
                d_dbg_q_rot[out_base + d] = qv[i];
            }
            const float q_for_scale = llama_f16_q_round ? hip_detail::dev_round_via_f16(qv[i]) : qv[i];
            d_q_scaled_f16[out_base + d] = fp16_t{hip_detail::dev_f32_to_f16_bits(q_for_scale * kMainAttnScale)};
        }
    } else {
        const uint32_t hkv = sub - kAttnHeadsQ;
        const float* k_head = d_k_raw + static_cast<std::size_t>(tok) * kAttnKVWidth + hkv * 256U;
        const float* v_head = d_v_raw + static_cast<std::size_t>(tok) * kAttnKVWidth + hkv * 256U;

        float kv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t d = lane + i * 32U;
            const float x = k_head[d];
            kv[i] = x;
            sq += x * x;
        }
        sq = hip_detail::wave32_sum_f32(sq);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            kv[i] = (kv[i] * inv_rms) * w_k_norm[lane + i * 32U];
        }
        dev_imrope_pair_32(lane, p_t, p_h, p_w, kv[0], kv[1]);

        const uint32_t c_slot = kv_cache_slot(pos_start + tok, ring_cap);
        const std::size_t cache_base = (static_cast<std::size_t>(c_slot) * kAttnHeadsKV + hkv) * 256U;
        const std::size_t dbg_base = (static_cast<std::size_t>(tok) * kAttnHeadsKV + hkv) * 256U;

        #pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t d = lane + i * 32U;
            if (d_dbg_k_rot != nullptr) {
                d_dbg_k_rot[dbg_base + d] = kv[i];
            }
            d_k_cache_f16[cache_base + d] = fp16_t{hip_detail::dev_f32_to_f16_bits(kv[i])};
            d_v_cache_f16[cache_base + d] = fp16_t{hip_detail::dev_f32_to_f16_bits(v_head[d])};
        }
    }
#else
    (void)d_q_gate_full; (void)d_k_raw; (void)d_v_raw; (void)w_q_norm; (void)w_k_norm;
    (void)d_inp_pos_4d; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_dbg_q_rot; (void)d_dbg_k_rot; (void)llama_f16_q_round; (void)eps;
#endif
}

__global__ __launch_bounds__(256, 2) void k_qsa_write_idx_k_raw(
    const float* XCAL_RESTRICT d_idx_k_raw,      // [C, 128]
    const int32_t* XCAL_RESTRICT d_inp_pos_4d,   // optional [4, C]
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t idx_raw_ring_cap,                   // 0 = linear, >0 = ring wrap
    fp16_t* XCAL_RESTRICT d_idx_k_raw_f16,       // [cap, 128]
    int32_t* XCAL_RESTRICT d_cell_pos_4d) {      // optional [cap, 4]
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_tokens * kIndexerDim;
    if (idx < total) {
        const uint32_t tok = idx >> 7U;
        const uint32_t d = idx & 127U;
        const uint32_t abs_pos = pos_start + tok;
        const uint32_t slot = kv_cache_slot(abs_pos, idx_raw_ring_cap);
        d_idx_k_raw_f16[static_cast<std::size_t>(slot) * kIndexerDim + d] =
            fp16_t{hip_detail::dev_f32_to_f16_bits(d_idx_k_raw[idx])};

        if (d == 0U && d_cell_pos_4d != nullptr) {
            int32_t p_t = 0, p_h = 0, p_w = 0, p_e = 0;
            load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, p_t, p_h, p_w, p_e);
            int32_t* dst_p = d_cell_pos_4d + static_cast<std::size_t>(slot) * 4U;
            dst_p[0] = p_t;
            dst_p[1] = p_h;
            dst_p[2] = p_w;
            dst_p[3] = p_e;
        }
    }
#else
    (void)d_idx_k_raw; (void)d_inp_pos_4d; (void)pos_start; (void)n_tokens;
    (void)idx_raw_ring_cap; (void)d_idx_k_raw_f16; (void)d_cell_pos_4d;
#endif
}

__global__ __launch_bounds__(256, 2) void k_qsa_pool4_norm_imrope(
    const fp16_t* XCAL_RESTRICT d_idx_k_raw_f16,  // [cap, 128]
    const int32_t* XCAL_RESTRICT d_cell_pos_4d,   // optional [cap, 4]
    const float* XCAL_RESTRICT w_idx_k_norm,      // [128]
    uint32_t first_new_pool,
    uint32_t n_new_pools,
    uint32_t idx_raw_ring_cap,                    // 0 = linear, >0 = ring wrap
    fp16_t* XCAL_RESTRICT d_idx_k_pool_f16,       // [max_ctx / 4, 128]
    float* XCAL_RESTRICT d_dbg_pool_k_new,        // optional [n_new_pools, 128]
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;   // 0..7
    const uint32_t lane = threadIdx.x & 31U;      // 0..31 (holds d = lane, lane+32, lane+64, lane+96)
    const uint32_t p_rel = blockIdx.x * 8U + wave_id;
    if (p_rel >= n_new_pools) {
        return;
    }

    const uint32_t pool_id = first_new_pool + p_rel;
    const uint32_t first_cell = pool_id * kIndexerPoolStride;

    float mv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t r = 0; r < 4U; ++r) {
        const uint32_t r_slot = kv_cache_slot(first_cell + r, idx_raw_ring_cap);
        const fp16_t* row = d_idx_k_raw_f16 + static_cast<std::size_t>(r_slot) * kIndexerDim;
        #pragma unroll
        for (uint32_t i = 0; i < 4U; ++i) {
            mv[i] += hip_detail::dev_f16_bits_to_f32(row[lane + i * 32U].bits);
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        mv[i] *= 0.25f;
        sq += mv[i] * mv[i];
    }
    sq = hip_detail::wave32_sum_f32(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        mv[i] = (mv[i] * inv_rms) * w_idx_k_norm[lane + i * 32U];
    }

    int32_t p_t = static_cast<int32_t>(first_cell);
    int32_t p_h = p_t;
    int32_t p_w = p_t;
    if (d_cell_pos_4d != nullptr) {
        const uint32_t fc_slot = kv_cache_slot(first_cell, idx_raw_ring_cap);
        const int32_t* cp = d_cell_pos_4d + static_cast<std::size_t>(fc_slot) * 4U;
        p_t = cp[0];
        p_h = cp[1];
        p_w = cp[2];
    }
    dev_imrope_pair_32(lane, p_t, p_h, p_w, mv[0], mv[1]);

    fp16_t* dst_pool = d_idx_k_pool_f16 + static_cast<std::size_t>(pool_id) * kIndexerDim;
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        const uint32_t d = lane + i * 32U;
        if (d_dbg_pool_k_new != nullptr) {
            d_dbg_pool_k_new[static_cast<std::size_t>(p_rel) * kIndexerDim + d] = mv[i];
        }
        dst_pool[d] = fp16_t{hip_detail::dev_f32_to_f16_bits(mv[i])};
    }
#else
    (void)d_idx_k_raw_f16; (void)d_cell_pos_4d; (void)w_idx_k_norm;
    (void)first_new_pool; (void)n_new_pools; (void)idx_raw_ring_cap;
    (void)d_idx_k_pool_f16; (void)d_dbg_pool_k_new; (void)eps;
#endif
}

// ============================================================================
// 4. Stage 3: Indexer Q Norm/IMRoPE + Wave32 FP16 WMMA ReLU Scoring + Top-512
// ============================================================================

__global__ __launch_bounds__(256, 2) void k_qsa_idx_q_norm_imrope(
    const float* XCAL_RESTRICT d_idx_q_raw,      // [C, 512]
    const float* XCAL_RESTRICT w_idx_q_norm,     // [128]
    const int32_t* XCAL_RESTRICT d_inp_pos_4d,   // optional [4, C]
    uint32_t pos_start,
    uint32_t n_tokens,
    fp16_t* XCAL_RESTRICT d_idx_q_f16,           // [C, 4, 128]
    float* XCAL_RESTRICT d_dbg_idx_q,            // optional [C, 4, 128]
    float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t item = blockIdx.x * 8U + wave_id;
    const uint32_t total = n_tokens * kIndexerHeadsQ;  // C * 4
    if (item >= total) {
        return;
    }

    const uint32_t tok = item >> 2U;
    const float* src = d_idx_q_raw + static_cast<std::size_t>(item) * kIndexerDim;

    float qv[4];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        const float x = src[lane + i * 32U];
        qv[i] = x;
        sq += x * x;
    }
    sq = hip_detail::wave32_sum_f32(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        qv[i] = (qv[i] * inv_rms) * w_idx_q_norm[lane + i * 32U];
    }

    int32_t p_t = 0, p_h = 0, p_w = 0, p_e = 0;
    load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, p_t, p_h, p_w, p_e);
    dev_imrope_pair_32(lane, p_t, p_h, p_w, qv[0], qv[1]);

    const std::size_t base = static_cast<std::size_t>(item) * kIndexerDim;
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        const uint32_t d = lane + i * 32U;
        if (d_dbg_idx_q != nullptr) {
            d_dbg_idx_q[base + d] = qv[i];
        }
        d_idx_q_f16[base + d] = fp16_t{hip_detail::dev_f32_to_f16_bits(qv[i])};
    }
#else
    (void)d_idx_q_raw; (void)w_idx_q_norm; (void)d_inp_pos_4d; (void)pos_start;
    (void)n_tokens; (void)d_idx_q_f16; (void)d_dbg_idx_q; (void)eps;
#endif
}

// Grid: ((n_pools_padded + 63)/64, (n_tokens + 15)/16), Block: 128 (4 Wave32s)
// Tiles 16 queries x 4 heads = 64 rows against 64 pooled keys over D=128 via _f16_w32 WMMA!
__global__ __launch_bounds__(128, 2) void k_qsa_lightning_indexer_wmma(
    const fp16_t* XCAL_RESTRICT d_idx_q_f16,      // [C * 4, 128]
    const fp16_t* XCAL_RESTRICT d_idx_k_pool_f16, // [n_real_pools, 128]
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t n_real_pools,
    uint32_t n_pools_padded,
    float* XCAL_RESTRICT d_scores_out,            // [C, score_stride]
    uint32_t score_stride,
    float* XCAL_RESTRICT d_dbg_scores,            // optional [C, dbg_stride]
    uint32_t dbg_stride) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint16_t s_q[64][40];              // 5 KiB (64 qh rows x 32 dims + 8 pad)
    __shared__ uint16_t s_k[64][40];              // 5 KiB (64 pools x 32 dims + 8 pad)
    __shared__ float s_relu[64][65];              // 16.25 KiB (total LDS = 26.25 KiB <= 32 KiB)

    const uint32_t tid = threadIdx.x;             // 0..127
    const uint32_t wave_id = tid >> 5U;           // 0..3
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t p0 = blockIdx.x * 64U;
    const uint32_t q0 = blockIdx.y * 16U;
    const uint32_t qh0 = q0 * 4U;
    const uint32_t total_qh = n_tokens * 4U;

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * 32U;

    v8f acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0; k0 < kIndexerDim; k0 += 32U) {
        #pragma unroll
        for (uint32_t ld = 0; ld < 2U; ++ld) {
            const uint32_t lin = tid + ld * 128U;
            const uint32_t r = lin >> 2U;
            const uint32_t c8 = (lin & 3U) * 8U;

            if (qh0 + r < total_qh) {
                *reinterpret_cast<uint4*>(&s_q[r][c8]) =
                    *reinterpret_cast<const uint4*>(&d_idx_q_f16[static_cast<std::size_t>(qh0 + r) * kIndexerDim + k0 + c8]);
            } else {
                *reinterpret_cast<uint4*>(&s_q[r][c8]) = uint4{0, 0, 0, 0};
            }

            if (p0 + r < n_real_pools) {
                *reinterpret_cast<uint4*>(&s_k[r][c8]) =
                    *reinterpret_cast<const uint4*>(&d_idx_k_pool_f16[static_cast<std::size_t>(p0 + r) * kIndexerDim + k0 + c8]);
            } else {
                *reinterpret_cast<uint4*>(&s_k[r][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 32U; ks += 16U) {
            v16h ra0{}, ra1{}, rb0{}, rb1{};
            __builtin_memcpy(&ra0, &s_q[wm + idx][ks], 32);
            __builtin_memcpy(&ra1, &s_q[wm + 16U + idx][ks], 32);
            __builtin_memcpy(&rb0, &s_k[wn + idx][ks], 32);
            __builtin_memcpy(&rb1, &s_k[wn + 16U + idx][ks], 32);

            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra0, rb0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra0, rb1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra1, rb0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ra1, rb1, acc11);
        }
        __syncthreads();
    }

    auto store_relu = [&](const v8f& acc, uint32_t m_off, uint32_t n_off) {
        const uint32_t col = wn + n_off + idx;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = wm + m_off + static_cast<uint32_t>(i * 2) + half;
            s_relu[row][col] = fmaxf(0.0f, acc[i]);
        }
    };
    store_relu(acc00, 0U, 0U);
    store_relu(acc01, 0U, 16U);
    store_relu(acc10, 16U, 0U);
    store_relu(acc11, 16U, 16U);
    __syncthreads();

    // Sum the 4 rectified heads per (query, pool) and apply causal block end mask (4*p + 3 <= rank_q)
    #pragma unroll
    for (uint32_t u = 0; u < 8U; ++u) {
        const uint32_t pair_idx = tid + u * 128U;  // 0..1023 = 16 queries * 64 pools
        const uint32_t ql = pair_idx >> 6U;        // 0..15
        const uint32_t pl = pair_idx & 63U;        // 0..63
        const uint32_t qg = q0 + ql;
        const uint32_t pg = p0 + pl;
        if (qg < n_tokens) {
            const uint32_t rank_q = pos_start + qg;
            float sc = -INFINITY;
            if (pg < n_real_pools && (pg * 4U + 3U) <= rank_q) {
                const float r_sum = s_relu[ql * 4U + 0U][pl] + s_relu[ql * 4U + 1U][pl] +
                                    s_relu[ql * 4U + 2U][pl] + s_relu[ql * 4U + 3U][pl];
                sc = (r_sum * kIndexerScale) + 0.0f;  // canonicalize +0.0f for uint32 radix select
            }
            if (pg < score_stride) {
                d_scores_out[static_cast<std::size_t>(qg) * score_stride + pg] = sc;
            }
            if (d_dbg_scores != nullptr && pg < dbg_stride && pg < n_pools_padded) {
                d_dbg_scores[static_cast<std::size_t>(qg) * dbg_stride + pg] = sc;
            }
        }
    }
#else
    (void)d_idx_q_f16; (void)d_idx_k_pool_f16; (void)pos_start; (void)n_tokens;
    (void)n_real_pools; (void)n_pools_padded; (void)d_scores_out; (void)score_stride;
    (void)d_dbg_scores; (void)dbg_stride;
#endif
}

// Exact Deterministic 4-Pass 8-Bit Radix Top-512 Selector (ties -> smaller pool index p, sorted ascending output!)
__global__ __launch_bounds__(256, 2) void k_qsa_select_top512(
    const float* XCAL_RESTRICT d_scores,          // [C, score_stride]
    uint32_t score_stride,
    uint32_t pos_start,
    int32_t* XCAL_RESTRICT d_top512_out,          // [C, 512]
    int32_t* XCAL_RESTRICT d_dbg_topk) {          // optional [C, 512]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_ctrl[4];                // [0]=chosen_bin, [1]=k_rem, [2]=eq_taken, [3]=out_written
    __shared__ uint16_t s_eq_flag[256];
    __shared__ uint16_t s_take_flag[256];

    const uint32_t q = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t rank_q = pos_start + q;
    const uint32_t n_vis_pools = (rank_q + 1U) / kIndexerPoolStride;

    int32_t* dst = d_top512_out + static_cast<std::size_t>(q) * kIndexerTopKBlocks;
    int32_t* dbg = (d_dbg_topk != nullptr)
                       ? (d_dbg_topk + static_cast<std::size_t>(q) * kIndexerTopKBlocks)
                       : nullptr;

    if (n_vis_pools <= kIndexerTopKBlocks) {
        for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
            const int32_t pid = static_cast<int32_t>(i);
            dst[i] = pid;
            if (dbg != nullptr) {
                dbg[i] = pid;
            }
        }
        return;
    }

    const float* row = d_scores + static_cast<std::size_t>(q) * score_stride;
    uint32_t prefix = 0U;
    uint32_t mask = 0U;
    if (tid == 0U) {
        s_ctrl[1] = kIndexerTopKBlocks;  // k_rem = 512
    }
    __syncthreads();

    for (uint32_t pass = 0; pass < 4U; ++pass) {
        const uint32_t shift = 24U - pass * 8U;
        s_hist[tid] = 0U;
        __syncthreads();

        for (uint32_t p = tid; p < n_vis_pools; p += 256U) {
            const uint32_t u = __float_as_uint(row[p]);
            if ((u & mask) == prefix) {
                atomicAdd(&s_hist[(u >> shift) & 0xffU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0U) {
            uint32_t krem = s_ctrl[1];
            uint32_t chosen = 0U;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (cnt >= krem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                krem -= cnt;
            }
            s_ctrl[0] = chosen;
            s_ctrl[1] = krem;
        }
        __syncthreads();

        prefix |= (s_ctrl[0] << shift);
        mask |= (0xffU << shift);
    }

    const uint32_t thresh_u = prefix;
    const uint32_t need_eq = s_ctrl[1];
    if (tid == 0U) {
        s_ctrl[2] = 0U;  // eq_taken
        s_ctrl[3] = 0U;  // out_written
    }
    __syncthreads();

    // Ascending deterministic O(1) Wave32 ballot prefix-sum sweep (100% bit-exact, 20x faster!)
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;
    for (uint32_t p_base = 0; p_base < n_vis_pools; p_base += 256U) {
        const uint32_t p = p_base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (p < n_vis_pools) {
            const uint32_t u = __float_as_uint(row[p]);
            is_gt = (u > thresh_u);
            is_eq = (u == thresh_u);
        }
        const uint32_t eq_ballot = static_cast<uint32_t>(__ballot(is_eq));
        if (lane == 0U) {
            s_eq_flag[wave_id] = static_cast<uint16_t>(__popc(eq_ballot));
        }
        __syncthreads();
        uint32_t eq_wave_pref = 0U;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            if (w < wave_id) eq_wave_pref += s_eq_flag[w];
        }
        const uint32_t eq_before = eq_wave_pref + __popc(eq_ballot & lane_mask);
        const bool take = is_gt || (is_eq && (s_ctrl[2] + eq_before < need_eq));
        const uint32_t tk_ballot = static_cast<uint32_t>(__ballot(take));
        if (lane == 0U) {
            s_take_flag[wave_id] = static_cast<uint16_t>(__popc(tk_ballot));
        }
        __syncthreads();
        uint32_t tk_wave_pref = 0U;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            if (w < wave_id) tk_wave_pref += s_take_flag[w];
        }
        if (take) {
            const uint32_t out_idx = s_ctrl[3] + tk_wave_pref + __popc(tk_ballot & lane_mask);
            if (out_idx < kIndexerTopKBlocks) {
                const int32_t pid = static_cast<int32_t>(p);
                dst[out_idx] = pid;
                if (dbg != nullptr) {
                    dbg[out_idx] = pid;
                }
            }
        }
        __syncthreads();
        if (tid == 0U) {
            uint32_t blk_eq = 0U, blk_take = 0U;
            #pragma unroll
            for (uint32_t w = 0; w < 8U; ++w) {
                blk_eq += s_eq_flag[w];
                blk_take += s_take_flag[w];
            }
            s_ctrl[2] += blk_eq;
            s_ctrl[3] += blk_take;
        }
        __syncthreads();
    }
#else
    (void)d_scores; (void)score_stride; (void)pos_start; (void)d_top512_out; (void)d_dbg_topk;
#endif
}

// ============================================================================
// 5. Stage 4: Wave32 WMMA FlashAttention-2 (head_dim = 256, GQA 16:2, 2Q x 8H = 16 rows)
// ============================================================================

template <bool UseLlamaF16Vkq, bool HasColdKv = false>
__global__ __launch_bounds__(128, 2) void k_qsa_prefill_fa2_w32(
    const fp16_t* XCAL_RESTRICT d_q_scaled_f16,   // [C, 16, 256] (pre-scaled by 0.0625f)
    const float* XCAL_RESTRICT d_gate_f32,        // [C, 4096]
    const fp16_t* XCAL_RESTRICT d_k_cache_f16,    // [ring_cap, 2, 256]
    const fp16_t* XCAL_RESTRICT d_v_cache_f16,    // [ring_cap, 2, 256]
    const int32_t* XCAL_RESTRICT d_top512_pools,  // [C, 512] (sorted ascending when pos > 2050)
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t ring_cap,
    const fp16_t* XCAL_RESTRICT d_cold_k_f16,     // optional staged evicted K blocks
    const fp16_t* XCAL_RESTRICT d_cold_v_f16,     // optional staged evicted V blocks
    const int32_t* XCAL_RESTRICT d_pool_to_cold,  // optional [max_pools] -> cold block slot
    uint32_t evict_cutoff,                        // cells < evict_cutoff fetched from cold slab
    float* XCAL_RESTRICT d_out_gated,             // [C, 4096]
    float* XCAL_RESTRICT d_dbg_pregate) {         // optional [C, 4096]
#if defined(__HIP_DEVICE_COMPILE__)
    // 2 Queries x 8 GQA Heads = 16 Full WMMA Rows/WG, nbatch_fa = 32 KV rows, np = 2 warps
    __shared__ uint16_t s_Q[16][264];             // 8,448 B (rows 0..7 = q0, rows 8..15 = q1)
    __shared__ uint16_t s_P[16][40];              // 1,280 B ([qr 0..15][kv_col 0..31])
    __shared__ uint32_t s_merged[1028];           // 4,112 B (blk_id | (in_q0<<30) | (in_q1<<31))
    __shared__ uint32_t s_n_merged;               // 4 B
    __shared__ int32_t s_cells[32];               // 128 B
    __shared__ uint8_t s_vis0[32];                // 32 B
    __shared__ uint8_t s_vis1[32];                // 32 B
    __shared__ float s_m_prev[2][16];             // 128 B (independent per np=2 kv_sub!)
    __shared__ float s_l_sum[2][16];              // 128 B
    __shared__ float s_scale_prev[2][16];         // 128 B

    union SharedKv {
        struct {
            int32_t top0[516];
            int32_t top1[516];
            uint32_t new_mask[18];
            uint32_t word_pref[20];
            uint16_t lb_a[516];
        } mg;                                     // 5,304 B
        uint16_t k_full[32][264];                 // 16,896 B
        uint16_t vt_full[256][34];                // 17,408 B (17 dwords/row: gcd(17,32)=1 bank-conflict-free!)
        float kq_logits[16][36];                  // 2,304 B
        float vkq_part1[16][260];                 // 16,640 B
    };
    __shared__ SharedKv sh;                       // Total LDS = 31,828 B <= 32 KiB (2 WGs/CU!)

    const uint32_t tid = threadIdx.x;             // 0..127
    const uint32_t wave_id = tid >> 5U;           // 0..3
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t q0 = blockIdx.x * 2U;
    if (q0 >= n_tokens) {
        return;
    }
    const uint32_t q1 = q0 + 1U;
    const bool has_q1 = (q1 < n_tokens);
    const uint32_t h_kv = blockIdx.y;             // 0 or 1
    const uint32_t h_base = h_kv * kAttnGqaRatio; // 0 or 8
    const uint32_t pos0 = pos_start + q0;
    const uint32_t pos1 = has_q1 ? (pos_start + q1) : pos0;

    const uint32_t kv_sub = wave_id & 1U;             // 0 -> KV 0..15; 1 -> KV 16..31 (np = 2!)
    const uint32_t d_half = (wave_id >> 1U) * 128U;   // 0 -> D 0..127; 128 -> D 128..255

    // Load 16 Q rows (rows 0..7 = q0, rows 8..15 = q1) and initialize per-kv_sub softmax state
    #pragma unroll
    for (uint32_t ld = 0; ld < 4U; ++ld) {
        const uint32_t lin = tid + ld * 128U;     // 0..511 (16 rows * 32 uint4s)
        const uint32_t qr = lin >> 5U;            // 0..15
        const uint32_t c8 = (lin & 31U) * 8U;     // 0..248
        if (qr < 8U || has_q1) {
            const uint32_t qt = (qr < 8U) ? q0 : q1;
            const uint32_t hq = h_base + (qr & 7U);
            *reinterpret_cast<uint4*>(&s_Q[qr][c8]) =
                *reinterpret_cast<const uint4*>(
                    &d_q_scaled_f16[(static_cast<std::size_t>(qt) * kAttnHeadsQ + hq) * 256U + c8]);
        } else {
            *reinterpret_cast<uint4*>(&s_Q[qr][c8]) = uint4{0, 0, 0, 0};
        }
    }
    #pragma unroll
    for (uint32_t u = 0; u < 4U; ++u) {
        const uint32_t lin = tid + u * 128U;
        s_P[lin >> 5U][lin & 31U] = 0U;
    }
    if (tid < 32U) {
        const uint32_t ks = tid >> 4U;
        const uint32_t qr = tid & 15U;
        s_m_prev[ks][qr] = -0x1.fffffep+126f;     // -FLT_MAX / 2.0f (matches llama.cpp KQ_max init)
        s_l_sum[ks][qr] = 0.0f;
        s_scale_prev[ks][qr] = 0.0f;
    }
    __syncthreads();

    // VKQ accumulators per wave (each wave owns 128 DV dims [d_half..+127] for its kv_sub half):
    //   - UseLlamaF16Vkq: 4 x v16h (32 VGPRs) using v_wmma_f16_16x16x16_f16 opsel=0/1
    //   - !UseLlamaF16Vkq: 8 x v8f (64 VGPRs) using v_wmma_f32_16x16x16_f16
    v16h vkq_h16[4];
    v8f vkq_f32[8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            vkq_h16[g][l] = static_cast<_Float16>(0.0f);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        vkq_f32[t] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint32_t n_pools0 = (pos0 + 1U) >> 2U;
    const bool tail0 = (((pos0 + 1U) & 3U) != 0U);
    const bool sparse0 = (n_pools0 > 512U);
    const uint32_t n_pools1 = (pos1 + 1U) >> 2U;
    const bool tail1 = (((pos1 + 1U) & 3U) != 0U);
    const bool sparse1 = has_q1 && (n_pools1 > 512U);
    const bool any_sparse = sparse0 || sparse1;

    uint32_t n_merged = (pos1 >> 2U) + 1U;
    if (any_sparse) {
        const uint32_t cnt0 = sparse0 ? 512U : n_pools0;
        const uint32_t n0 = cnt0 + (tail0 ? 1U : 0U);
        const uint32_t cnt1 = has_q1 ? (sparse1 ? 512U : n_pools1) : 0U;
        const uint32_t n1 = cnt1 + ((has_q1 && tail1) ? 1U : 0U);
        const int32_t* p0 = sparse0 ? (d_top512_pools + static_cast<std::size_t>(q0) * 512U) : nullptr;
        const int32_t* p1 = sparse1 ? (d_top512_pools + static_cast<std::size_t>(q1) * 512U) : nullptr;

        for (uint32_t i = tid; i < cnt0; i += 128U) {
            sh.mg.top0[i] = sparse0 ? p0[i] : static_cast<int32_t>(i);
        }
        for (uint32_t j = tid; j < cnt1; j += 128U) {
            sh.mg.top1[j] = sparse1 ? p1[j] : static_cast<int32_t>(j);
        }
        if (tid < 18U) {
            sh.mg.new_mask[tid] = 0U;
        }
        if (tid == 0U) {
            if (tail0) sh.mg.top0[cnt0] = static_cast<int32_t>(pos0 >> 2U);
            if (has_q1 && tail1) sh.mg.top1[cnt1] = static_cast<int32_t>(pos1 >> 2U);
        }
        __syncthreads();

        for (uint32_t j = tid; j < n1; j += 128U) {
            const int32_t x = sh.mg.top1[j];
            uint32_t lo = 0U, hi = n0;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1U;
                if (sh.mg.top0[mid] < x) lo = mid + 1U;
                else hi = mid;
            }
            sh.mg.lb_a[j] = static_cast<uint16_t>(lo);
            if (!(lo < n0 && sh.mg.top0[lo] == x)) {
                atomicOr(&sh.mg.new_mask[j >> 5U], 1U << (j & 31U));
            }
        }
        __syncthreads();

        if (tid == 0U) {
            uint32_t acc = 0U;
            #pragma unroll
            for (uint32_t w = 0U; w < 18U; ++w) {
                sh.mg.word_pref[w] = acc;
                acc += static_cast<uint32_t>(__popc(sh.mg.new_mask[w]));
            }
            sh.mg.word_pref[18] = acc;
            s_n_merged = n0 + acc;
        }
        __syncthreads();

        auto pref_new_b = [&](uint32_t idx_b) -> uint32_t {
            const uint32_t w = idx_b >> 5U;
            const uint32_t b = idx_b & 31U;
            return sh.mg.word_pref[w] +
                   static_cast<uint32_t>(__popc(sh.mg.new_mask[w] & ((1U << b) - 1U)));
        };

        for (uint32_t i = tid; i < n0; i += 128U) {
            const int32_t x = sh.mg.top0[i];
            uint32_t lo = 0U, hi = n1;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1U;
                if (sh.mg.top1[mid] < x) lo = mid + 1U;
                else hi = mid;
            }
            const bool in_b = (lo < n1 && sh.mg.top1[lo] == x);
            s_merged[i + pref_new_b(lo)] =
                static_cast<uint32_t>(x) | 0x40000000U | (in_b ? 0x80000000U : 0U);
        }
        for (uint32_t j = tid; j < n1; j += 128U) {
            if (((sh.mg.new_mask[j >> 5U] >> (j & 31U)) & 1U) != 0U) {
                s_merged[static_cast<uint32_t>(sh.mg.lb_a[j]) + pref_new_b(j)] =
                    static_cast<uint32_t>(sh.mg.top1[j]) | 0x80000000U;
            }
        }
        __syncthreads();
        n_merged = s_n_merged;
    }

    const uint32_t n_steps = (n_merged + 7U) >> 3U;  // 8 four-token blocks = 32 KV rows/step

    for (uint32_t step = 0; step < n_steps; ++step) {
        if (tid < 32U) {
            const uint32_t blk_i = step * 8U + (tid >> 2U);
            const uint32_t r = tid & 3U;
            uint8_t v0 = 0U;
            uint8_t v1 = 0U;
            uint32_t cell = 0U;
            if (blk_i < n_merged) {
                if (any_sparse) {
                    const uint32_t pk = s_merged[blk_i];
                    cell = (pk & 0x3fffffffU) * 4U + r;
                    v0 = (((pk & 0x40000000U) != 0U) && (cell <= pos0)) ? 1U : 0U;
                    v1 = (((pk & 0x80000000U) != 0U) && has_q1 && (cell <= pos1)) ? 1U : 0U;
                } else {
                    cell = blk_i * 4U + r;
                    v0 = (cell <= pos0) ? 1U : 0U;
                    v1 = (has_q1 && (cell <= pos1)) ? 1U : 0U;
                }
            }
            int32_t encoded_slot = 0;
            if ((v0 | v1) != 0U) {
                if constexpr (HasColdKv) {
                    if (cell < evict_cutoff) {
                        const int32_t cb = d_pool_to_cold[cell >> 2U];
                        encoded_slot = -1 - static_cast<int32_t>((static_cast<uint32_t>(cb) << 2U) + (cell & 3U));
                    } else {
                        encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                    }
                } else {
                    encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                }
            }
            s_cells[tid] = encoded_slot;
            s_vis0[tid] = v0;
            s_vis1[tid] = v1;
        }
        __syncthreads();

        // 1. Coalesced load of full K[32, 256]
        #pragma unroll
        for (uint32_t ld = 0; ld < 8U; ++ld) {
            const uint32_t lin = tid + ld * 128U;
            const uint32_t kr = lin >> 5U;
            const uint32_t c8 = (lin & 31U) * 8U;
            if ((s_vis0[kr] | s_vis1[kr]) != 0U) {
                if constexpr (HasColdKv) {
                    const int32_t sc = s_cells[kr];
                    const fp16_t* k_base = (sc >= 0) ? d_k_cache_f16 : d_cold_k_f16;
                    const uint32_t slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                    const std::size_t k_off =
                        (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        *reinterpret_cast<const uint4*>(&k_base[k_off]);
                } else {
                    const std::size_t k_off =
                        (static_cast<std::size_t>(s_cells[kr]) * kAttnHeadsKV + h_kv) * 256U + c8;
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        *reinterpret_cast<const uint4*>(&d_k_cache_f16[k_off]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        // Split-D Q @ K^T across all 16 query rows (2Q x 8H)
        v8f kq_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t kv_w = kv_sub * 16U;
        #pragma unroll
        for (uint32_t ks = 0; ks < 128U; ks += 16U) {
            v16h qa{}, kb{};
            __builtin_memcpy(&qa, &s_Q[idx][d_half + ks], 32);
            __builtin_memcpy(&kb, &sh.k_full[kv_w + idx][d_half + ks], 32);
            kq_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, kq_acc);
        }
        __syncthreads();

        const uint32_t kv_col = kv_w + idx;
        if (d_half == 0U) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qr = static_cast<uint32_t>(i * 2) + half;
                sh.kq_logits[qr][kv_col] = kq_acc[i];
            }
        }
        __syncthreads();

        if (d_half == 128U) {
            const uint8_t v0 = s_vis0[kv_col];
            const uint8_t v1 = s_vis1[kv_col];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qr = static_cast<uint32_t>(i * 2) + half;
                const uint8_t vis = (qr < 8U) ? v0 : v1;
                sh.kq_logits[qr][kv_col] = (vis != 0U) ? (sh.kq_logits[qr][kv_col] + kq_acc[i]) : -INFINITY;
            }
        }
        __syncthreads();

        // 2. Independent np=2 Online Softmax over 16 KV cols per kv_sub (8 half-warps x 4 passes = 32 (kv_s, qr) pairs)
        const uint32_t hw_id = wave_id * 2U + half;  // 0..7
        const uint32_t kv_s = hw_id & 1U;            // 0 -> KV 0..15, 1 -> KV 16..31
        const uint32_t q_grp = hw_id >> 1U;          // 0..3
        const uint32_t kv_c = kv_s * 16U + idx;
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const uint32_t qr = q_grp + p * 4U;      // 0..15
            const float v = sh.kq_logits[qr][kv_c];
            float rmax = v;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));
            }

            const float m_old = s_m_prev[kv_s][qr];
            float m_new = m_old;
            float sc_prev = 1.0f;
            float p_sum = 0.0f;

            if (rmax > -INFINITY) {
                const float cand = UseLlamaF16Vkq ? (rmax + kLlamaCppFattnMaxOffset) : rmax;
                m_new = fmaxf(m_old, cand);
                const float md = m_old - m_new;
                sc_prev = (UseLlamaF16Vkq && md < -20.0f) ? 0.0f : expf(md);

                const float pf = (v > -INFINITY) ? expf(v - m_new) : 0.0f;
                const uint16_t ph_bits = hip_detail::dev_f32_to_f16_bits(pf);
                s_P[qr][kv_c] = ph_bits;
                p_sum = UseLlamaF16Vkq ? pf : hip_detail::dev_f16_bits_to_f32(ph_bits);
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    p_sum += __shfl_xor(p_sum, off, 32);
                }
            } else {
                s_P[qr][kv_c] = 0U;
            }

            if (idx == 0U) {
                s_m_prev[kv_s][qr] = m_new;
                s_l_sum[kv_s][qr] = sc_prev * s_l_sum[kv_s][qr] + p_sum;
                s_scale_prev[kv_s][qr] = sc_prev;
            }
        }
        __syncthreads();

        // 3. Rescale VKQ for lane's query row (idx in 0..15) & kv_sub, and accumulate V^T @ P^T
        const float my_sc = s_scale_prev[kv_sub][idx];
        if constexpr (UseLlamaF16Vkq) {
            const _Float16 sc_h = static_cast<_Float16>(my_sc);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    vkq_h16[g][l] *= sc_h;
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    vkq_f32[t][l] *= my_sc;
                }
            }
        }

        // Coalesced load of full V[32, 256] transposed into sh.vt_full[256][32]
        #pragma unroll
        for (uint32_t ld = 0; ld < 8U; ++ld) {
            const uint32_t lin = tid + ld * 128U;      // 0..1023
            const uint32_t vr = lin >> 5U;             // 0..31 (kv_col)
            const uint32_t c8 = (lin & 31U) * 8U;      // 0..248 (dv)
            uint4 pack = uint4{0, 0, 0, 0};
            if ((s_vis0[vr] | s_vis1[vr]) != 0U) {
                if constexpr (HasColdKv) {
                    const int32_t sc = s_cells[vr];
                    const fp16_t* v_base = (sc >= 0) ? d_v_cache_f16 : d_cold_v_f16;
                    const uint32_t slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                    const std::size_t v_off =
                        (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                    pack = *reinterpret_cast<const uint4*>(&v_base[v_off]);
                } else {
                    const std::size_t v_off =
                        (static_cast<std::size_t>(s_cells[vr]) * kAttnHeadsKV + h_kv) * 256U + c8;
                    pack = *reinterpret_cast<const uint4*>(&d_v_cache_f16[v_off]);
                }
            }
            sh.vt_full[c8 + 0U][vr] = static_cast<uint16_t>(pack.x & 0xffffU);
            sh.vt_full[c8 + 1U][vr] = static_cast<uint16_t>(pack.x >> 16U);
            sh.vt_full[c8 + 2U][vr] = static_cast<uint16_t>(pack.y & 0xffffU);
            sh.vt_full[c8 + 3U][vr] = static_cast<uint16_t>(pack.y >> 16U);
            sh.vt_full[c8 + 4U][vr] = static_cast<uint16_t>(pack.z & 0xffffU);
            sh.vt_full[c8 + 5U][vr] = static_cast<uint16_t>(pack.z >> 16U);
            sh.vt_full[c8 + 6U][vr] = static_cast<uint16_t>(pack.w & 0xffffU);
            sh.vt_full[c8 + 7U][vr] = static_cast<uint16_t>(pack.w >> 16U);
        }
        __syncthreads();

        v16h pb{};
        __builtin_memcpy(&pb, &s_P[idx][kv_w], 32);

        #pragma unroll
        for (uint32_t g = 0; g < 4U; ++g) {
            const uint32_t dv_off = d_half + g * 32U;
            v16h va0{}, va1{};
            __builtin_memcpy(&va0, &sh.vt_full[dv_off + idx][kv_w], 32);
            __builtin_memcpy(&va1, &sh.vt_full[dv_off + 16U + idx][kv_w], 32);

            if constexpr (UseLlamaF16Vkq) {
                vkq_h16[g] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(va0, pb, vkq_h16[g], false);
                vkq_h16[g] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(va1, pb, vkq_h16[g], true);
            } else {
                vkq_f32[g * 2U + 0U] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va0, pb, vkq_f32[g * 2U + 0U]);
                vkq_f32[g * 2U + 1U] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va1, pb, vkq_f32[g * 2U + 1U]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: Combine np = 2 warps (kv_sub 0 + kv_sub 1) in FP32 with cms0/cms1, divide by l_sum, apply sigmoid(gate)
    if (kv_sub == 1U && (idx < 8U || has_q1)) {
        #pragma unroll
        for (uint32_t g = 0; g < 4U; ++g) {
            const uint32_t dv_base = d_half + g * 32U;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t dv0 = dv_base + static_cast<uint32_t>(i * 2) + half;
                const uint32_t dv1 = dv0 + 16U;
                if constexpr (UseLlamaF16Vkq) {
                    sh.vkq_part1[idx][dv0] = static_cast<float>(vkq_h16[g][i * 2 + 0]);
                    sh.vkq_part1[idx][dv1] = static_cast<float>(vkq_h16[g][i * 2 + 1]);
                } else {
                    sh.vkq_part1[idx][dv0] = vkq_f32[g * 2U + 0U][i];
                    sh.vkq_part1[idx][dv1] = vkq_f32[g * 2U + 1U][i];
                }
            }
        }
    }
    __syncthreads();

    if (kv_sub == 0U && (idx < 8U || has_q1)) {
        const uint32_t qt = (idx < 8U) ? q0 : q1;
        const uint32_t hq = h_base + (idx & 7U);
        const float m0 = s_m_prev[0][idx];
        const float m1 = s_m_prev[1][idx];
        const float m_comb = fmaxf(m0, m1);
        const float cms0 = expf(m0 - m_comb);
        const float cms1 = expf(m1 - m_comb);
        const float lsum = cms0 * s_l_sum[0][idx] + cms1 * s_l_sum[1][idx];
        const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        const std::size_t out_base = static_cast<std::size_t>(qt) * kAttnOutWidth + hq * 256U;

        auto write_elem = [&](uint32_t dv, float part0) {
            const float raw_vkq = part0 * cms0 + sh.vkq_part1[idx][dv] * cms1;
            const float pre = raw_vkq * inv_l;
            if (d_dbg_pregate != nullptr) {
                d_dbg_pregate[out_base + dv] = pre;
            }
            const float gv = d_gate_f32[out_base + dv];
            d_out_gated[out_base + dv] = pre * hip_detail::dev_sigmoid(gv);
        };

        #pragma unroll
        for (uint32_t g = 0; g < 4U; ++g) {
            const uint32_t dv_base = d_half + g * 32U;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t dv0 = dv_base + static_cast<uint32_t>(i * 2) + half;
                const uint32_t dv1 = dv0 + 16U;
                if constexpr (UseLlamaF16Vkq) {
                    write_elem(dv0, static_cast<float>(vkq_h16[g][i * 2 + 0]));
                    write_elem(dv1, static_cast<float>(vkq_h16[g][i * 2 + 1]));
                } else {
                    write_elem(dv0, vkq_f32[g * 2U + 0U][i]);
                    write_elem(dv1, vkq_f32[g * 2U + 1U][i]);
                }
            }
        }
    }
#else
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_top512_pools; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_cold_k_f16; (void)d_cold_v_f16; (void)d_pool_to_cold; (void)evict_cutoff;
    (void)d_out_gated; (void)d_dbg_pregate;
#endif
}

// 4-Query Cooperative Wave32 WMMA FlashAttention-2 (4Q x 8H = 32 rows, Block=256 = 8 waves, 1 WG/CU = 8 waves/CU)
// Halves global K/V bandwidth and V-transpose LDS writes per query with identical CU occupancy and 0 scratch!
template <bool UseLlamaF16Vkq, bool HasColdKv = false>
__global__ __launch_bounds__(256, 1) void k_qsa_prefill_fa2_w32_q4(
    const fp16_t* XCAL_RESTRICT d_q_scaled_f16,
    const float* XCAL_RESTRICT d_gate_f32,
    const fp16_t* XCAL_RESTRICT d_k_cache_f16,
    const fp16_t* XCAL_RESTRICT d_v_cache_f16,
    const int32_t* XCAL_RESTRICT d_top512_pools,
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t ring_cap,
    const fp16_t* XCAL_RESTRICT d_cold_k_f16,
    const fp16_t* XCAL_RESTRICT d_cold_v_f16,
    const int32_t* XCAL_RESTRICT d_pool_to_cold,
    uint32_t evict_cutoff,
    float* XCAL_RESTRICT d_out_gated,
    float* XCAL_RESTRICT d_dbg_pregate,
    bf16_t* XCAL_RESTRICT d_out_bf16 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint16_t s_Q[32][264];             // 16,896 B
    __shared__ uint16_t s_P[32][40];              //  2,560 B
    __shared__ uint32_t s_merged[2052];           //  8,208 B (blk_id[27:0] | vis_mask[31:28])
    __shared__ uint32_t s_n_merged;               //      4 B
    __shared__ uint32_t s_n_pair[2];              //      8 B
    __shared__ int32_t s_cells[32];               //    128 B
    __shared__ uint8_t s_vis[32];                 //     32 B
    __shared__ float s_m_prev[2][32];             //    256 B
    __shared__ float s_l_sum[2][32];              //    256 B
    __shared__ float s_scale_prev[2][32];         //    256 B

    union SharedKvQ4 {
        struct {
            uint32_t pair0[1028];
            uint32_t pair1[1028];
            uint32_t topA[516];
            uint32_t topB[516];
            uint32_t new_mask[36];
            uint32_t word_pref[38];
            uint16_t lb_a[1028];
        } mg;                                     // 14,704 B
        uint16_t k_full[32][264];                 // 16,896 B
        uint16_t vt_full[256U * 34U + 32U * 2U];  // 17,536 B (row*34 + (row>>3)*2 + col -> gcd(137,32)=1 0-BC!)
        float kq_logits[2][32][36];               //  9,216 B (split d_half planes -> -2 barriers/step!)
        float vkq_part1[16][260];                 // 16,640 B
    };
    __shared__ SharedKvQ4 sh;                     // Total LDS = 46,140 B < 48 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t q0 = blockIdx.x * 4U;
    if (q0 >= n_tokens) return;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t h_base = h_kv * kAttnGqaRatio;

    const bool has_q1 = (q0 + 1U < n_tokens);
    const bool has_q2 = (q0 + 2U < n_tokens);
    const bool has_q3 = (q0 + 3U < n_tokens);
    const uint32_t pos0 = pos_start + q0;
    const uint32_t pos1 = has_q1 ? (pos_start + q0 + 1U) : pos0;
    const uint32_t pos2 = has_q2 ? (pos_start + q0 + 2U) : pos1;
    const uint32_t pos3 = has_q3 ? (pos_start + q0 + 3U) : pos2;

    const uint32_t q_pair = wave_id >> 2U;
    const uint32_t q_row_base = q_pair * 16U;
    const uint32_t d_half = ((wave_id >> 1U) & 1U) * 128U;
    const uint32_t kv_sub = wave_id & 1U;

    #pragma unroll
    for (uint32_t ld = 0; ld < 4U; ++ld) {
        const uint32_t lin = tid + ld * 256U;
        const uint32_t qr = lin >> 5U;
        const uint32_t c8 = (lin & 31U) * 8U;
        const uint32_t qi = qr >> 3U;
        if (q0 + qi < n_tokens) {
            const uint32_t hq = h_base + (qr & 7U);
            *reinterpret_cast<uint4*>(&s_Q[qr][c8]) =
                *reinterpret_cast<const uint4*>(
                    &d_q_scaled_f16[(static_cast<std::size_t>(q0 + qi) * kAttnHeadsQ + hq) * 256U + c8]);
        } else {
            *reinterpret_cast<uint4*>(&s_Q[qr][c8]) = uint4{0, 0, 0, 0};
        }
    }
    #pragma unroll
    for (uint32_t u = 0; u < 4U; ++u) {
        const uint32_t lin = tid + u * 256U;
        s_P[lin >> 5U][lin & 31U] = 0U;
    }
    if (tid < 64U) {
        const uint32_t ks = tid >> 5U;
        const uint32_t qr = tid & 31U;
        s_m_prev[ks][qr] = -0x1.fffffep+126f;
        s_l_sum[ks][qr] = 0.0f;
        s_scale_prev[ks][qr] = 0.0f;
    }
    __syncthreads();

    v16h vkq_h16[4];
    v8f vkq_f32[8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            vkq_h16[g][l] = static_cast<_Float16>(0.0f);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        vkq_f32[t] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint32_t np0 = (pos0 + 1U) >> 2U; const bool tl0 = (((pos0 + 1U) & 3U) != 0U); const bool sp0 = (np0 > 512U);
    const uint32_t np1 = (pos1 + 1U) >> 2U; const bool tl1 = (((pos1 + 1U) & 3U) != 0U); const bool sp1 = has_q1 && (np1 > 512U);
    const uint32_t np2 = (pos2 + 1U) >> 2U; const bool tl2 = (((pos2 + 1U) & 3U) != 0U); const bool sp2 = has_q2 && (np2 > 512U);
    const uint32_t np3 = (pos3 + 1U) >> 2U; const bool tl3 = (((pos3 + 1U) & 3U) != 0U); const bool sp3 = has_q3 && (np3 > 512U);
    const bool any_sparse = sp0 || sp1 || sp2 || sp3;

    uint32_t n_merged = (pos3 >> 2U) + 1U;
    if (any_sparse) {
        auto load_q_u32 = [&](uint32_t qi, bool has_qi, uint32_t posi, uint32_t npi, bool tli, bool spi,
                              uint32_t bit_mask, uint32_t* dst) -> uint32_t {
            if (!has_qi) return 0U;
            const uint32_t cnt = spi ? 512U : npi;
            const int32_t* p_src = spi ? (d_top512_pools + static_cast<std::size_t>(q0 + qi) * 512U) : nullptr;
            for (uint32_t i = tid; i < cnt; i += 256U) {
                const uint32_t bid = spi ? static_cast<uint32_t>(p_src[i]) : i;
                dst[i] = bid | bit_mask;
            }
            if (tid == 0U && tli) {
                dst[cnt] = (posi >> 2U) | bit_mask;
            }
            return cnt + (tli ? 1U : 0U);
        };

        auto merge_u32 = [&](const uint32_t* src_a, uint32_t na,
                             const uint32_t* src_b, uint32_t nb,
                             uint32_t* dst, uint32_t* n_out_ptr) {
            if (tid < 36U) sh.mg.new_mask[tid] = 0U;
            __syncthreads();
            for (uint32_t j = tid; j < nb; j += 256U) {
                const uint32_t key = src_b[j] & 0x0fffffffU;
                uint32_t lo = 0U, hi = na;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1U;
                    if ((src_a[mid] & 0x0fffffffU) < key) lo = mid + 1U;
                    else hi = mid;
                }
                sh.mg.lb_a[j] = static_cast<uint16_t>(lo);
                if (!(lo < na && (src_a[lo] & 0x0fffffffU) == key)) {
                    atomicOr(&sh.mg.new_mask[j >> 5U], 1U << (j & 31U));
                }
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t acc = 0U;
                #pragma unroll
                for (uint32_t w = 0U; w < 36U; ++w) {
                    sh.mg.word_pref[w] = acc;
                    acc += static_cast<uint32_t>(__popc(sh.mg.new_mask[w]));
                }
                sh.mg.word_pref[36] = acc;
                *n_out_ptr = na + acc;
            }
            __syncthreads();
            auto pref_new_b = [&](uint32_t idx_b) -> uint32_t {
                const uint32_t w = idx_b >> 5U;
                const uint32_t b = idx_b & 31U;
                return sh.mg.word_pref[w] +
                       static_cast<uint32_t>(__popc(sh.mg.new_mask[w] & ((1U << b) - 1U)));
            };
            for (uint32_t i = tid; i < na; i += 256U) {
                const uint32_t va = src_a[i];
                const uint32_t key = va & 0x0fffffffU;
                uint32_t lo = 0U, hi = nb;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1U;
                    if ((src_b[mid] & 0x0fffffffU) < key) lo = mid + 1U;
                    else hi = mid;
                }
                const uint32_t extra = (lo < nb && (src_b[lo] & 0x0fffffffU) == key) ? (src_b[lo] & 0xf0000000U) : 0U;
                dst[i + pref_new_b(lo)] = va | extra;
            }
            for (uint32_t j = tid; j < nb; j += 256U) {
                if (((sh.mg.new_mask[j >> 5U] >> (j & 31U)) & 1U) != 0U) {
                    dst[static_cast<uint32_t>(sh.mg.lb_a[j]) + pref_new_b(j)] = src_b[j];
                }
            }
            __syncthreads();
        };

        const uint32_t n0 = load_q_u32(0U, true, pos0, np0, tl0, sp0, 0x10000000U, sh.mg.topA);
        const uint32_t n1 = load_q_u32(1U, has_q1, pos1, np1, tl1, sp1, 0x20000000U, sh.mg.topB);
        merge_u32(sh.mg.topA, n0, sh.mg.topB, n1, sh.mg.pair0, &s_n_pair[0]);

        const uint32_t n2 = load_q_u32(2U, has_q2, pos2, np2, tl2, sp2, 0x40000000U, sh.mg.topA);
        const uint32_t n3 = load_q_u32(3U, has_q3, pos3, np3, tl3, sp3, 0x80000000U, sh.mg.topB);
        merge_u32(sh.mg.topA, n2, sh.mg.topB, n3, sh.mg.pair1, &s_n_pair[1]);

        merge_u32(sh.mg.pair0, s_n_pair[0], sh.mg.pair1, s_n_pair[1], s_merged, &s_n_merged);
        n_merged = s_n_merged;
    }

    const uint32_t n_steps = (n_merged + 7U) >> 3U;

    for (uint32_t step = 0; step < n_steps; ++step) {
        if (tid < 32U) {
            const uint32_t blk_i = step * 8U + (tid >> 2U);
            const uint32_t r = tid & 3U;
            uint8_t vm = 0U;
            uint32_t cell = 0U;
            if (blk_i < n_merged) {
                if (any_sparse) {
                    const uint32_t pk = s_merged[blk_i];
                    cell = (pk & 0x0fffffffU) * 4U + r;
                    if (((pk & 0x10000000U) != 0U) && (cell <= pos0)) vm |= 1U;
                    if (((pk & 0x20000000U) != 0U) && has_q1 && (cell <= pos1)) vm |= 2U;
                    if (((pk & 0x40000000U) != 0U) && has_q2 && (cell <= pos2)) vm |= 4U;
                    if (((pk & 0x80000000U) != 0U) && has_q3 && (cell <= pos3)) vm |= 8U;
                } else {
                    cell = blk_i * 4U + r;
                    if (cell <= pos0) vm |= 1U;
                    if (has_q1 && (cell <= pos1)) vm |= 2U;
                    if (has_q2 && (cell <= pos2)) vm |= 4U;
                    if (has_q3 && (cell <= pos3)) vm |= 8U;
                }
            }
            int32_t encoded_slot = 0;
            if (vm != 0U) {
                if constexpr (HasColdKv) {
                    if (cell < evict_cutoff) {
                        const int32_t cb = d_pool_to_cold[cell >> 2U];
                        encoded_slot = -1 - static_cast<int32_t>((static_cast<uint32_t>(cb) << 2U) + (cell & 3U));
                    } else {
                        encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                    }
                } else {
                    encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                }
            }
            s_cells[tid] = encoded_slot;
            s_vis[tid] = vm;
        }
        __syncthreads();

        // 1. Coalesced load of K[32, 256] (only 4 uint4 loads/thread)
        #pragma unroll
        for (uint32_t ld = 0; ld < 4U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t kr = lin >> 5U;
            const uint32_t c8 = (lin & 31U) * 8U;
            if (s_vis[kr] != 0U) {
                if constexpr (HasColdKv) {
                    const int32_t sc = s_cells[kr];
                    const fp16_t* k_base = (sc >= 0) ? d_k_cache_f16 : d_cold_k_f16;
                    const uint32_t slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                    const std::size_t k_off =
                        (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        *reinterpret_cast<const uint4*>(&k_base[k_off]);
                } else {
                    const std::size_t k_off =
                        (static_cast<std::size_t>(s_cells[kr]) * kAttnHeadsKV + h_kv) * 256U + c8;
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        *reinterpret_cast<const uint4*>(&d_k_cache_f16[k_off]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        v8f kq_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t kv_w = kv_sub * 16U;
        #pragma unroll
        for (uint32_t ks = 0; ks < 128U; ks += 16U) {
            v16h qa{}, kb{};
            __builtin_memcpy(&qa, &s_Q[q_row_base + idx][d_half + ks], 32);
            __builtin_memcpy(&kb, &sh.k_full[kv_w + idx][d_half + ks], 32);
            kq_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, kq_acc);
        }
        __syncthreads();

        // Issue V[32, 256] global loads before Softmax for F16 VKQ (0 scratch; F32 VKQ loads after to keep 0 scratch!)
        uint4 v_reg[4];
        if constexpr (UseLlamaF16Vkq) {
            #pragma unroll
            for (uint32_t ld = 0; ld < 4U; ++ld) {
                const uint32_t lin = tid + ld * 256U;
                const uint32_t vr = lin >> 5U;
                const uint32_t c8 = (lin & 31U) * 8U;
                if (s_vis[vr] != 0U) {
                    if constexpr (HasColdKv) {
                        const int32_t sc = s_cells[vr];
                        const fp16_t* v_base = (sc >= 0) ? d_v_cache_f16 : d_cold_v_f16;
                        const uint32_t slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                        const std::size_t v_off =
                            (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                        v_reg[ld] = *reinterpret_cast<const uint4*>(&v_base[v_off]);
                    } else {
                        const std::size_t v_off =
                            (static_cast<std::size_t>(s_cells[vr]) * kAttnHeadsKV + h_kv) * 256U + c8;
                        v_reg[ld] = *reinterpret_cast<const uint4*>(&d_v_cache_f16[v_off]);
                    }
                } else {
                    v_reg[ld] = uint4{0, 0, 0, 0};
                }
            }
        }

        // Write both d_half planes simultaneously -> ONLY 1 barrier instead of 3!
        const uint32_t kv_col = kv_w + idx;
        const uint32_t d_plane = d_half >> 7U;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qr = q_row_base + static_cast<uint32_t>(i * 2) + half;
            sh.kq_logits[d_plane][qr][kv_col] = kq_acc[i];
        }
        __syncthreads();

        // 2. Online Softmax (16 half-warps x 4 passes = 64 pairs, reading both d_half planes)
        const uint32_t hw_id = wave_id * 2U + half;
        const uint32_t kv_s = hw_id & 1U;
        const uint32_t q_grp = hw_id >> 1U;
        const uint32_t kv_c = kv_s * 16U + idx;
        const uint8_t vm_c = s_vis[kv_c];
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const uint32_t qr = q_grp + p * 8U;
            const uint8_t vis = (vm_c >> (qr >> 3U)) & 1U;
            const float v = (vis != 0U)
                                ? (sh.kq_logits[0][qr][kv_c] + sh.kq_logits[1][qr][kv_c])
                                : -INFINITY;
            float rmax = v;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));
            }

            const float m_old = s_m_prev[kv_s][qr];
            float m_new = m_old;
            float sc_prev = 1.0f;
            float p_sum = 0.0f;

            if (rmax > -INFINITY) {
                const float cand = UseLlamaF16Vkq ? (rmax + kLlamaCppFattnMaxOffset) : rmax;
                m_new = fmaxf(m_old, cand);
                constexpr float kLog2E = 1.4426950408889634f;
                const float md = m_old - m_new;
                sc_prev = (UseLlamaF16Vkq && md < -20.0f) ? 0.0f : exp2f(md * kLog2E);

                const float pf = (v > -INFINITY) ? exp2f((v - m_new) * kLog2E) : 0.0f;
                const uint16_t ph_bits = hip_detail::dev_f32_to_f16_bits(pf);
                s_P[qr][kv_c] = ph_bits;
                p_sum = UseLlamaF16Vkq ? pf : hip_detail::dev_f16_bits_to_f32(ph_bits);
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    p_sum += __shfl_xor(p_sum, off, 32);
                }
            } else {
                s_P[qr][kv_c] = 0U;
            }

            if (idx == 0U) {
                s_m_prev[kv_s][qr] = m_new;
                s_l_sum[kv_s][qr] = sc_prev * s_l_sum[kv_s][qr] + p_sum;
                s_scale_prev[kv_s][qr] = sc_prev;
            }
        }
        __syncthreads();

        // 3. Rescale VKQ for this lane query row and kv_sub
        const float my_sc = s_scale_prev[kv_sub][q_row_base + idx];
        if constexpr (UseLlamaF16Vkq) {
            const _Float16 sc_h = static_cast<_Float16>(my_sc);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    vkq_h16[g][l] *= sc_h;
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    vkq_f32[t][l] *= my_sc;
                }
            }
        }

        // Bank-conflict-free transpose V[32, 256] -> sh.vt_full (stride 34 + 2 every 8 rows -> gcd(137,32)=1!)
        #pragma unroll
        for (uint32_t ld = 0; ld < 4U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t vr = lin >> 5U;
            const uint32_t lane32 = lin & 31U;
            const uint32_t base_v = lane32 * (8U * 34U + 2U) + vr;
            uint4 pack = uint4{0, 0, 0, 0};
            if constexpr (UseLlamaF16Vkq) {
                pack = v_reg[ld];
            } else if (s_vis[vr] != 0U) {
                const uint32_t c8 = lane32 * 8U;
                if constexpr (HasColdKv) {
                    const int32_t sc = s_cells[vr];
                    const fp16_t* v_base = (sc >= 0) ? d_v_cache_f16 : d_cold_v_f16;
                    const uint32_t slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                    const std::size_t v_off =
                        (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                    pack = *reinterpret_cast<const uint4*>(&v_base[v_off]);
                } else {
                    const std::size_t v_off =
                        (static_cast<std::size_t>(s_cells[vr]) * kAttnHeadsKV + h_kv) * 256U + c8;
                    pack = *reinterpret_cast<const uint4*>(&d_v_cache_f16[v_off]);
                }
            }
            sh.vt_full[base_v + 0U * 34U] = static_cast<uint16_t>(pack.x & 0xffffU);
            sh.vt_full[base_v + 1U * 34U] = static_cast<uint16_t>(pack.x >> 16U);
            sh.vt_full[base_v + 2U * 34U] = static_cast<uint16_t>(pack.y & 0xffffU);
            sh.vt_full[base_v + 3U * 34U] = static_cast<uint16_t>(pack.y >> 16U);
            sh.vt_full[base_v + 4U * 34U] = static_cast<uint16_t>(pack.z & 0xffffU);
            sh.vt_full[base_v + 5U * 34U] = static_cast<uint16_t>(pack.z >> 16U);
            sh.vt_full[base_v + 6U * 34U] = static_cast<uint16_t>(pack.w & 0xffffU);
            sh.vt_full[base_v + 7U * 34U] = static_cast<uint16_t>(pack.w >> 16U);
        }
        __syncthreads();

        v16h pb{};
        __builtin_memcpy(&pb, &s_P[q_row_base + idx][kv_w], 32);

        #pragma unroll
        for (uint32_t g = 0; g < 4U; ++g) {
            const uint32_t r0 = d_half + g * 32U + idx;
            const uint32_t r1 = r0 + 16U;
            v16h va0{}, va1{};
            __builtin_memcpy(&va0, &sh.vt_full[r0 * 34U + (r0 >> 3U) * 2U + kv_w], 32);
            __builtin_memcpy(&va1, &sh.vt_full[r1 * 34U + (r1 >> 3U) * 2U + kv_w], 32);

            if constexpr (UseLlamaF16Vkq) {
                vkq_h16[g] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(va0, pb, vkq_h16[g], false);
                vkq_h16[g] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(va1, pb, vkq_h16[g], true);
            } else {
                vkq_f32[g * 2U + 0U] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va0, pb, vkq_f32[g * 2U + 0U]);
                vkq_f32[g * 2U + 1U] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va1, pb, vkq_f32[g * 2U + 1U]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: reuse sh.vkq_part1[16][260] sequentially for q_pair = 0 then q_pair = 1
    #pragma clang loop unroll(disable)
    for (uint32_t qp = 0; qp < 2U; ++qp) {
        const uint32_t qi = qp * 2U + ((idx >= 8U) ? 1U : 0U);
        const bool active_q = (q0 + qi < n_tokens);
        if (q_pair == qp && kv_sub == 1U && active_q) {
            #pragma unroll
            for (uint32_t g = 0; g < 4U; ++g) {
                const uint32_t dv_base = d_half + g * 32U;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t dv0 = dv_base + static_cast<uint32_t>(i * 2) + half;
                    const uint32_t dv1 = dv0 + 16U;
                    if constexpr (UseLlamaF16Vkq) {
                        sh.vkq_part1[idx][dv0] = static_cast<float>(vkq_h16[g][i * 2 + 0]);
                        sh.vkq_part1[idx][dv1] = static_cast<float>(vkq_h16[g][i * 2 + 1]);
                    } else {
                        sh.vkq_part1[idx][dv0] = vkq_f32[g * 2U + 0U][i];
                        sh.vkq_part1[idx][dv1] = vkq_f32[g * 2U + 1U][i];
                    }
                }
            }
        }
        __syncthreads();

        if (q_pair == qp && kv_sub == 0U && active_q) {
            const uint32_t qt = q0 + qi;
            const uint32_t hq = h_base + (idx & 7U);
            const uint32_t qr_glob = qp * 16U + idx;
            const float m0 = s_m_prev[0][qr_glob];
            const float m1 = s_m_prev[1][qr_glob];
            const float m_comb = fmaxf(m0, m1);
            const float cms0 = expf(m0 - m_comb);
            const float cms1 = expf(m1 - m_comb);
            const float lsum = cms0 * s_l_sum[0][qr_glob] + cms1 * s_l_sum[1][qr_glob];
            const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            const std::size_t out_base = static_cast<std::size_t>(qt) * kAttnOutWidth + hq * 256U;

            auto write_elem = [&](uint32_t dv, float part0) {
                const float raw_vkq = part0 * cms0 + sh.vkq_part1[idx][dv] * cms1;
                const float pre = raw_vkq * inv_l;
                if (d_dbg_pregate != nullptr) {
                    d_dbg_pregate[out_base + dv] = pre;
                }
                const float gv = d_gate_f32[out_base + dv];
                const float gated = pre * hip_detail::dev_sigmoid(gv);
                if (d_out_bf16 != nullptr) {
                    d_out_bf16[out_base + dv] = bf16_t::from_f32(gated);
                } else {
                    d_out_gated[out_base + dv] = gated;
                }
            };

            #pragma unroll
            for (uint32_t g = 0; g < 4U; ++g) {
                const uint32_t dv_base = d_half + g * 32U;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t dv0 = dv_base + static_cast<uint32_t>(i * 2) + half;
                    const uint32_t dv1 = dv0 + 16U;
                    if constexpr (UseLlamaF16Vkq) {
                        write_elem(dv0, static_cast<float>(vkq_h16[g][i * 2 + 0]));
                        write_elem(dv1, static_cast<float>(vkq_h16[g][i * 2 + 1]));
                    } else {
                        write_elem(dv0, vkq_f32[g * 2U + 0U][i]);
                        write_elem(dv1, vkq_f32[g * 2U + 1U][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_top512_pools; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_cold_k_f16; (void)d_cold_v_f16; (void)d_pool_to_cold; (void)evict_cutoff;
    (void)d_out_gated; (void)d_dbg_pregate; (void)d_out_bf16;
#endif
}

}  // namespace

// ============================================================================
// 6. Public Workspace Binder & QSA Prefill Orchestrator
// ============================================================================

bool QsaPrefillWorkspaceGpu::bind(void* dev_buf,
                                  std::size_t buf_bytes,
                                  uint32_t max_chunk,
                                  uint32_t max_ctx) noexcept {
    if (dev_buf == nullptr || max_chunk == 0U || max_ctx == 0U ||
        buf_bytes < required_bytes(max_chunk, max_ctx)) {
        return false;
    }
    const std::size_t c = max_chunk;
    const std::size_t qt = score_tile_q_for(max_chunk, max_ctx);
    const uint32_t mp = pad_pools(max_ctx);
    auto* p = static_cast<uint8_t*>(dev_buf);

    auto take = [&](std::size_t bytes) -> void* {
        void* out = p;
        p += align_up(bytes, 128);
        return out;
    };

    d_q_gate_proj = static_cast<float*>(take(c * kAttnQGateWidth * sizeof(float)));
    d_k_proj = static_cast<float*>(take(c * kAttnKVWidth * sizeof(float)));
    d_v_proj = static_cast<float*>(take(c * kAttnKVWidth * sizeof(float)));
    d_idx_q_proj = static_cast<float*>(take(c * (kIndexerHeadsQ * kIndexerDim) * sizeof(float)));
    d_idx_k_proj = static_cast<float*>(take(c * kIndexerDim * sizeof(float)));
    d_q_scaled_f16 = static_cast<fp16_t*>(take(c * kAttnOutWidth * sizeof(fp16_t)));
    d_gate_f32 = static_cast<float*>(take(c * kAttnOutWidth * sizeof(float)));
    d_idx_q_f16 = static_cast<fp16_t*>(take(c * (kIndexerHeadsQ * kIndexerDim) * sizeof(fp16_t)));
    d_idx_scores = static_cast<float*>(take(qt * static_cast<std::size_t>(mp) * sizeof(float)));
    d_top512_pools = static_cast<int32_t*>(take(c * kIndexerTopKBlocks * sizeof(int32_t)));
    d_pool_to_cold_slot = static_cast<int32_t*>(take(static_cast<std::size_t>(mp) * sizeof(int32_t)));

    max_chunk_tokens = max_chunk;
    max_pools_padded = mp;
    idx_score_tile_q = static_cast<uint32_t>(qt);
    return true;
}

hipError_t qsa_prefill_fa2_gpu(uint32_t pos_start,
                               uint32_t n_tokens,
                               const QsaPrefillWeightsGpu& weights,
                               QsaKvCacheGpu& kv_cache,
                               QsaPrefillWorkspaceGpu& ws,
                               float* d_out_attn_gated,
                               const float* d_hc_mixed,
                               const float* d_q_gate_full,
                               const float* d_k_raw,
                               const float* d_v_raw,
                               const float* d_idx_k_raw,
                               const float* d_idx_q_raw,
                               const int32_t* d_inp_pos_4d,
                               float* d_out_attn_output,
                               const QsaPrefillDebugOutGpu* dbg,
                               QsaFa2AccumMode accum_mode,
                               float eps,
                               hipStream_t stream,
                               bf16_t* d_out_bf16_direct,
                               const bf16_t* d_q_gate_bf16) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    const uint32_t pos_end = pos_start + n_tokens;
    if (d_out_attn_gated == nullptr || n_tokens > ws.max_chunk_tokens ||
        pos_end > kv_cache.max_ctx || kv_cache.d_k_f16 == nullptr ||
        kv_cache.d_v_f16 == nullptr || kv_cache.d_idx_k_raw_f16 == nullptr ||
        kv_cache.d_idx_k_pool_f16 == nullptr ||
        weights.w_q_norm_f32 == nullptr || weights.w_k_norm_f32 == nullptr ||
        weights.w_idx_k_norm_f32 == nullptr) {
        return hipErrorInvalidValue;
    }

    const bool need_sparse = (pos_end > kQsaDenseThresholdLen);
    const bool want_dbg_idx = (dbg != nullptr) &&
                              (dbg->d_indexer_q != nullptr ||
                               dbg->d_indexer_score != nullptr ||
                               dbg->d_indexer_topk != nullptr);
    const bool run_indexer_q = need_sparse || want_dbg_idx;

    // 1. Resolve projections (either pre-projected or projected from d_hc_mixed)
    const float* qg_ptr = d_q_gate_full;
    const float* k_ptr = d_k_raw;
    const float* v_ptr = d_v_raw;
    const float* idx_k_ptr = d_idx_k_raw;
    const float* idx_q_ptr = d_idx_q_raw;

    const bool use_dense_f16 = (pos_end >= 512U);

    const bool qg_is_bf16 = (d_q_gate_bf16 != nullptr && qg_ptr == nullptr);
    if (!qg_is_bf16 && qg_ptr == nullptr) {
        if (d_hc_mixed == nullptr || weights.w_q_gate_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_q_gate_bf16, kAttnQGateWidth, kHiddenDim, d_hc_mixed, n_tokens, use_dense_f16, ws.d_q_gate_proj, stream));
        qg_ptr = ws.d_q_gate_proj;
    }
    if (k_ptr == nullptr) {
        if (d_hc_mixed == nullptr || weights.w_k_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_k_bf16, kAttnKVWidth, kHiddenDim, d_hc_mixed, n_tokens, use_dense_f16, ws.d_k_proj, stream));
        k_ptr = ws.d_k_proj;
    }
    if (v_ptr == nullptr) {
        if (d_hc_mixed == nullptr || weights.w_v_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_v_bf16, kAttnKVWidth, kHiddenDim, d_hc_mixed, n_tokens, use_dense_f16, ws.d_v_proj, stream));
        v_ptr = ws.d_v_proj;
    }
    if (idx_k_ptr == nullptr) {
        if (d_hc_mixed == nullptr || weights.w_idx_k_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_idx_k_bf16, kIndexerDim, kHiddenDim, d_hc_mixed, n_tokens, use_dense_f16, ws.d_idx_k_proj, stream));
        idx_k_ptr = ws.d_idx_k_proj;
    }
    if (run_indexer_q && idx_q_ptr == nullptr) {
        if (d_hc_mixed == nullptr || weights.w_idx_q_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_idx_q_bf16, kIndexerHeadsQ * kIndexerDim, kHiddenDim,
            d_hc_mixed, n_tokens, use_dense_f16, ws.d_idx_q_proj, stream));
        idx_q_ptr = ws.d_idx_q_proj;
    }

    // 2. Q/K RMSNorm + Partial IMRoPE + Append FP16 KV Cache
    const uint32_t qkv_items = n_tokens * (kAttnHeadsQ + kAttnHeadsKV);
    const bool llama_f16_q = (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq);
    if (qg_is_bf16) {
        k_qsa_qkv_norm_imrope_cache<true><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            d_q_gate_bf16, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
            llama_f16_q, eps);
    } else {
        k_qsa_qkv_norm_imrope_cache<false><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            qg_ptr, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
            llama_f16_q, eps);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // Helper: bounce D2H/H2D through borrowed pinned buffer when available (0 B hidden ROCm GTT!)
    auto copy_d2h_bounced = [&](void* h_dst, const void* d_src, std::size_t nbytes, hipStream_t st) -> hipError_t {
        if (nbytes == 0U) return hipSuccess;
        if (kv_cache.h_spill_bounce_pinned == nullptr || kv_cache.spill_bounce_bytes == 0U) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, st));
            return hipStreamSynchronize(st);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(h_dst);
        const auto* src_b = static_cast<const uint8_t*>(d_src);
        while (off < nbytes) {
            const std::size_t step = std::min(kv_cache.spill_bounce_bytes, nbytes - off);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(kv_cache.h_spill_bounce_pinned, src_b + off,
                                                  step, hipMemcpyDeviceToHost, st));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(st));
            std::memcpy(dst_b + off, kv_cache.h_spill_bounce_pinned, step);
            off += step;
        }
        return hipSuccess;
    };
    auto copy_h2d_bounced = [&](void* d_dst, const void* h_src, std::size_t nbytes, hipStream_t st) -> hipError_t {
        if (nbytes == 0U) return hipSuccess;
        if (kv_cache.h_spill_bounce_pinned == nullptr || kv_cache.spill_bounce_bytes == 0U) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, st));
            return hipStreamSynchronize(st);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        while (off < nbytes) {
            const std::size_t step = std::min(kv_cache.spill_bounce_bytes, nbytes - off);
            std::memcpy(kv_cache.h_spill_bounce_pinned, src_b + off, step);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(dst_b + off, kv_cache.h_spill_bounce_pinned,
                                                  step, hipMemcpyHostToDevice, st));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(st));
            off += step;
        }
        return hipSuccess;
    };

    // Tier-512K non-pinned host KV mirror (handles VRAM ring wrap cleanly with 0 B extra GTT!)
    if (kv_cache.h_k_host_kv != nullptr && kv_cache.h_v_host_kv != nullptr) {
        const uint32_t ring = kv_cache.vram_ring_capacity;
        uint32_t done = 0U;
        while (done < n_tokens) {
            const uint32_t cur_pos = pos_start + done;
            const uint32_t c_slot = (ring > 0U) ? (cur_pos % ring) : cur_pos;
            const uint32_t span = (ring > 0U)
                                      ? std::min<uint32_t>(n_tokens - done, ring - c_slot)
                                      : (n_tokens - done);
            const std::size_t d_off = static_cast<std::size_t>(c_slot) * kAttnKVWidth;
            const std::size_t h_off = static_cast<std::size_t>(cur_pos) * kAttnKVWidth;
            const std::size_t bytes = static_cast<std::size_t>(span) * kAttnKVWidth * sizeof(fp16_t);
            XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced(kv_cache.h_k_host_kv + h_off,
                                                    kv_cache.d_k_f16 + d_off, bytes, stream));
            XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced(kv_cache.h_v_host_kv + h_off,
                                                    kv_cache.d_v_f16 + d_off, bytes, stream));
            done += span;
        }
    }

    // Legacy optional Tier-512K host spill hook (async D2H pinned mirror or custom M7.1 callback)
    if (kv_cache.h_k_spill_pinned != nullptr && kv_cache.h_v_spill_pinned != nullptr &&
        kv_cache.vram_ring_capacity == 0U) {
        const hipStream_t sp_stream = kv_cache.spill_stream ? kv_cache.spill_stream : stream;
        const std::size_t off_el = static_cast<std::size_t>(pos_start) * kAttnKVWidth;
        const std::size_t bytes = static_cast<std::size_t>(n_tokens) * kAttnKVWidth * sizeof(fp16_t);
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            kv_cache.h_k_spill_pinned + off_el, kv_cache.d_k_f16 + off_el,
            bytes, hipMemcpyDeviceToHost, sp_stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            kv_cache.h_v_spill_pinned + off_el, kv_cache.d_v_f16 + off_el,
            bytes, hipMemcpyDeviceToHost, sp_stream));
    }
    if (kv_cache.spill_cb != nullptr) {
        const uint32_t c_slot = (kv_cache.vram_ring_capacity > 0U)
                                    ? (pos_start % kv_cache.vram_ring_capacity)
                                    : pos_start;
        const std::size_t off_el = static_cast<std::size_t>(c_slot) * kAttnKVWidth;
        kv_cache.spill_cb(pos_start, n_tokens, kv_cache.d_k_f16 + off_el,
                          kv_cache.d_v_f16 + off_el,
                          kv_cache.spill_stream ? kv_cache.spill_stream : stream,
                          kv_cache.spill_user_ctx);
    }

    // 3. Raw Indexer Key Cache Write + 4-Token Mean-Pool + First-Token-Position IMRoPE
    const uint32_t raw_elems = n_tokens * kIndexerDim;
    k_qsa_write_idx_k_raw<<<(raw_elems + 255U) / 256U, 256, 0, stream>>>(
        idx_k_ptr, d_inp_pos_4d, pos_start, n_tokens, kv_cache.idx_raw_ring_capacity,
        kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const uint32_t first_new_pool = pos_start / kIndexerPoolStride;
    const uint32_t n_real_pools = pos_end / kIndexerPoolStride;
    const uint32_t n_new_pools = n_real_pools - first_new_pool;
    if (dbg != nullptr && dbg->h_num_new_pools != nullptr) {
        *dbg->h_num_new_pools = n_new_pools;
    }
    if (n_new_pools > 0U) {
        k_qsa_pool4_norm_imrope<<<(n_new_pools + 7U) / 8U, 256, 0, stream>>>(
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
            first_new_pool, n_new_pools, kv_cache.idx_raw_ring_capacity,
            kv_cache.d_idx_k_pool_f16, dbg ? dbg->d_pool_k_new : nullptr, eps);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    // 4. Lightning Indexer ReLU Scoring + Top-512 Selection (when pos_end > 2051 or debug requested)
    if (run_indexer_q) {
        if (weights.w_idx_q_norm_f32 == nullptr) {
            return hipErrorInvalidValue;
        }
        const uint32_t idx_q_items = n_tokens * kIndexerHeadsQ;
        k_qsa_idx_q_norm_imrope<<<(idx_q_items + 7U) / 8U, 256, 0, stream>>>(
            idx_q_ptr, weights.w_idx_q_norm_f32, d_inp_pos_4d,
            pos_start, n_tokens, ws.d_idx_q_f16,
            dbg ? dbg->d_indexer_q : nullptr, eps);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const uint32_t n_pools_pad = QsaPrefillWorkspaceGpu::pad_pools(pos_end);
        const uint32_t dbg_stride = (dbg != nullptr && dbg->score_stride > 0U)
                                        ? dbg->score_stride
                                        : n_pools_pad;
        const uint32_t max_pad = std::max(n_pools_pad, dbg_stride);
        if (n_pools_pad > ws.max_pools_padded) {
            return hipErrorInvalidValue;
        }

        const uint32_t q_tile = (ws.idx_score_tile_q > 0U)
                                    ? ws.idx_score_tile_q
                                    : QsaPrefillWorkspaceGpu::score_tile_q_for(ws.max_chunk_tokens);
        for (uint32_t q0 = 0U; q0 < n_tokens; q0 += q_tile) {
            const uint32_t tile_n = std::min<uint32_t>(q_tile, n_tokens - q0);
            const dim3 idx_grid((max_pad + 63U) / 64U, (tile_n + 15U) / 16U);
            float* dbg_sc_tile = (dbg != nullptr && dbg->d_indexer_score != nullptr)
                                     ? (dbg->d_indexer_score + static_cast<std::size_t>(q0) * dbg_stride)
                                     : nullptr;
            int32_t* dbg_tk_tile = (dbg != nullptr && dbg->d_indexer_topk != nullptr)
                                       ? (dbg->d_indexer_topk + static_cast<std::size_t>(q0) * kIndexerTopKBlocks)
                                       : nullptr;
            k_qsa_lightning_indexer_wmma<<<idx_grid, 128, 0, stream>>>(
                ws.d_idx_q_f16 + static_cast<std::size_t>(q0) * kIndexerHeadsQ * kIndexerDim,
                kv_cache.d_idx_k_pool_f16,
                pos_start + q0, tile_n, n_real_pools, max_pad,
                ws.d_idx_scores, ws.max_pools_padded,
                dbg_sc_tile, dbg_stride);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

            k_qsa_select_top512<<<tile_n, 256, 0, stream>>>(
                ws.d_idx_scores, ws.max_pools_padded, pos_start + q0,
                ws.d_top512_pools + static_cast<std::size_t>(q0) * kIndexerTopKBlocks,
                dbg_tk_tile);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    }

    // 5. Wave32 WMMA FlashAttention-2 (head_dim=256, GQA 16:2, 2Q/WG, nbatch_fa=32, np=2) + Sigmoid Gate
    const bool need_cold_host_kv =
        (kv_cache.vram_ring_capacity > 0U && pos_end > kv_cache.vram_ring_capacity);
    if (!need_cold_host_kv) {
        if (n_tokens >= 64U) {
            const dim3 fa2_grid((n_tokens + 3U) / 4U, kAttnHeadsKV);
            if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                k_qsa_prefill_fa2_w32_q4<true, false><<<fa2_grid, 256, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            } else {
                k_qsa_prefill_fa2_w32_q4<false, false><<<fa2_grid, 256, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            }
        } else {
            const dim3 fa2_grid((n_tokens + 1U) / 2U, kAttnHeadsKV);
            if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                k_qsa_prefill_fa2_w32<true, false><<<fa2_grid, 128, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr);
            } else {
                k_qsa_prefill_fa2_w32<false, false><<<fa2_grid, 128, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr);
            }
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    } else {
        // Tier-512K > 32K VRAM ring wrap: gather evicted Top-512 blocks from non-pinned host KV
        // into the dead d_idx_scores / d_q_gate_proj workspace slab (0 B extra VRAM, 0 B GTT!).
        if (kv_cache.h_k_host_kv == nullptr || kv_cache.h_v_host_kv == nullptr ||
            ws.d_pool_to_cold_slot == nullptr) {
            return hipErrorInvalidValue;
        }
        const uint32_t evict_cutoff = pos_end - kv_cache.vram_ring_capacity;
        const uint32_t evict_pool_end = (evict_cutoff + kIndexerPoolStride - 1U) / kIndexerPoolStride;

        const std::size_t qg_bytes =
            static_cast<std::size_t>(ws.max_chunk_tokens) * kAttnQGateWidth * sizeof(float);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(ws.idx_score_tile_q) * ws.max_pools_padded * sizeof(float);
        uint8_t* d_cold_slab = (sc_bytes >= qg_bytes)
                                   ? reinterpret_cast<uint8_t*>(ws.d_idx_scores)
                                   : reinterpret_cast<uint8_t*>(ws.d_q_gate_proj);
        const std::size_t cold_slab_bytes = std::max(sc_bytes, qg_bytes);
        constexpr std::size_t kBlockKvBytes =
            static_cast<std::size_t>(kIndexerPoolStride) * kAttnKVWidth * sizeof(fp16_t);  // 4096 B
        const uint32_t cold_cap_blocks =
            static_cast<uint32_t>(cold_slab_bytes / (2ULL * kBlockKvBytes));
        if (cold_cap_blocks < kIndexerTopKBlocks) {
            return hipErrorOutOfMemory;
        }
        fp16_t* d_cold_k = reinterpret_cast<fp16_t*>(d_cold_slab);
        fp16_t* d_cold_v = reinterpret_cast<fp16_t*>(
            d_cold_slab + static_cast<std::size_t>(cold_cap_blocks) * kBlockKvBytes);

        // Pull Top-512 indices to host via borrowed pinned bounce buffer
        std::vector<int32_t> h_top512(static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks);
        XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced(
            h_top512.data(), ws.d_top512_pools, h_top512.size() * sizeof(int32_t), stream));

        std::vector<int32_t> pool_to_slot(evict_pool_end, -1);
        std::vector<uint32_t> staged_pools;
        staged_pools.reserve(cold_cap_blocks);
        std::vector<fp16_t> h_stage_k;
        std::vector<fp16_t> h_stage_v;

        uint32_t q_beg = 0U;
        while (q_beg < n_tokens) {
            std::fill(pool_to_slot.begin(), pool_to_slot.end(), -1);
            staged_pools.clear();

            uint32_t q_end = q_beg;
            while (q_end < n_tokens) {
                const int32_t* row = h_top512.data() + static_cast<std::size_t>(q_end) * kIndexerTopKBlocks;
                uint32_t add_cnt = 0U;
                for (uint32_t k = 0; k < kIndexerTopKBlocks; ++k) {
                    const int32_t b = row[k];
                    if (b >= 0 && static_cast<uint32_t>(b) < evict_pool_end && pool_to_slot[b] < 0) {
                        ++add_cnt;
                    }
                }
                if (q_end > q_beg && staged_pools.size() + add_cnt > cold_cap_blocks) {
                    break;
                }
                for (uint32_t k = 0; k < kIndexerTopKBlocks; ++k) {
                    const int32_t b = row[k];
                    if (b >= 0 && static_cast<uint32_t>(b) < evict_pool_end && pool_to_slot[b] < 0) {
                        pool_to_slot[b] = static_cast<int32_t>(staged_pools.size());
                        staged_pools.push_back(static_cast<uint32_t>(b));
                    }
                }
                ++q_end;
            }

            const uint32_t n_staged = static_cast<uint32_t>(staged_pools.size());
            if (n_staged > 0U) {
                const std::size_t block_el = static_cast<std::size_t>(kIndexerPoolStride) * kAttnKVWidth;
                h_stage_k.resize(static_cast<std::size_t>(n_staged) * block_el);
                h_stage_v.resize(static_cast<std::size_t>(n_staged) * block_el);
                for (uint32_t s = 0; s < n_staged; ++s) {
                    const std::size_t src_off = static_cast<std::size_t>(staged_pools[s]) * block_el;
                    const std::size_t dst_off = static_cast<std::size_t>(s) * block_el;
                    std::memcpy(h_stage_k.data() + dst_off, kv_cache.h_k_host_kv + src_off, kBlockKvBytes);
                    std::memcpy(h_stage_v.data() + dst_off, kv_cache.h_v_host_kv + src_off, kBlockKvBytes);
                }
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                    d_cold_k, h_stage_k.data(), static_cast<std::size_t>(n_staged) * kBlockKvBytes, stream));
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                    d_cold_v, h_stage_v.data(), static_cast<std::size_t>(n_staged) * kBlockKvBytes, stream));
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                    ws.d_pool_to_cold_slot, pool_to_slot.data(),
                    static_cast<std::size_t>(evict_pool_end) * sizeof(int32_t), stream));
            }

            const uint32_t sub_n = q_end - q_beg;
            const dim3 fa2_grid((sub_n + 1U) / 2U, kAttnHeadsKV);
            const fp16_t* q_sub = ws.d_q_scaled_f16 + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            const float* g_sub = ws.d_gate_f32 + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            const int32_t* tk_sub = ws.d_top512_pools + static_cast<std::size_t>(q_beg) * kIndexerTopKBlocks;
            float* out_sub = d_out_attn_gated + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            float* dbg_sub = (dbg && dbg->d_attn_pregate)
                                 ? (dbg->d_attn_pregate + static_cast<std::size_t>(q_beg) * kAttnOutWidth)
                                 : nullptr;
            if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                k_qsa_prefill_fa2_w32<true, true><<<fa2_grid, 128, 0, stream>>>(
                    q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                    d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                    out_sub, dbg_sub);
            } else {
                k_qsa_prefill_fa2_w32<false, true><<<fa2_grid, 128, 0, stream>>>(
                    q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                    d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                    out_sub, dbg_sub);
            }
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            q_beg = q_end;
        }
    }

    // 6. Optional output projection W_o [4096 -> 2048]
    if (d_out_attn_output != nullptr) {
        if (weights.w_out_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_out_bf16, kHiddenDim, kAttnOutWidth,
            d_out_attn_gated, n_tokens, use_dense_f16, d_out_attn_output, stream));
    }

    return hipSuccess;
}

}  // namespace xcal
