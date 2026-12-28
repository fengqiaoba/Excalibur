#include "xcal/prefill_attn_ops.hpp"
#include "xcal/cpu_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>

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
                                                    int32_t rope_pos_delta,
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
        const int32_t p = static_cast<int32_t>(pos_start + tok_idx) - rope_pos_delta;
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

template <bool KvIsQ8>
XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 load_kv_f16x8_fast(
    const fp16_t* base, uint32_t slot, uint32_t h_kv, uint32_t c8) noexcept {
    if constexpr (KvIsQ8) {
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(base);
        const std::size_t head_off =
            static_cast<std::size_t>(slot) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
        const uint2 qv = *reinterpret_cast<const uint2*>(raw + head_off + c8);
        const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(raw + head_off + 256U + (c8 >> 5U) * 2U);
        return hip_detail::unpack_q8x8_to_f16x8_u4_h(qv, d_bits);
    } else {
        const std::size_t off = (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
        return *reinterpret_cast<const uint4*>(&base[off]);
    }
}

template <bool KvIsQ8>
XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 load_kv_f16x8(const fp16_t* base,
                                                   uint32_t slot,
                                                   uint32_t h_kv,
                                                   uint32_t c8) noexcept {
    if constexpr (KvIsQ8) {
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(base);
        const std::size_t head_off =
            static_cast<std::size_t>(slot) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
        const uint2 qv = *reinterpret_cast<const uint2*>(raw + head_off + c8);
        const uint16_t d_bits =
            *reinterpret_cast<const uint16_t*>(raw + head_off + 256U + (c8 >> 5U) * 2U);
        return hip_detail::unpack_q8x8_to_f16x8_u4(qv, hip_detail::dev_f16_bits_to_f32(d_bits));
    } else {
        const std::size_t off = (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
        return *reinterpret_cast<const uint4*>(&base[off]);
    }
}
#endif

// ============================================================================
// 3. Stage 1 & 2: Q/K Norm + IMRoPE + FP16 KV Cache + 4-Token Mean-Pool Indexer
// ============================================================================

template <bool QGateIsBf16 = false, bool KvIsQ8 = false>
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
    float eps,
    int32_t rope_pos_delta = 0) {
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
    load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, rope_pos_delta, p_t, p_h, p_w, p_e);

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
        const std::size_t dbg_base = (static_cast<std::size_t>(tok) * kAttnHeadsKV + hkv) * 256U;
        if constexpr (KvIsQ8) {
            float vv[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) {
                const uint32_t d = lane + i * 32U;
                vv[i] = v_head[d];
                if (d_dbg_k_rot != nullptr) {
                    d_dbg_k_rot[dbg_base + d] = kv[i];
                }
            }
            const std::size_t head_off =
                static_cast<std::size_t>(c_slot) * kKvCellBytesQ8 + hkv * kKvHeadBytesQ8;
            hip_detail::wave32_store_kv_head_q8(
                kv, reinterpret_cast<uint8_t*>(d_k_cache_f16) + head_off, lane);
            hip_detail::wave32_store_kv_head_q8(
                vv, reinterpret_cast<uint8_t*>(d_v_cache_f16) + head_off, lane);
        } else {
            const std::size_t cache_base = (static_cast<std::size_t>(c_slot) * kAttnHeadsKV + hkv) * 256U;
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
    }
#else
    (void)d_q_gate_full; (void)d_k_raw; (void)d_v_raw; (void)w_q_norm; (void)w_k_norm;
    (void)d_inp_pos_4d; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_dbg_q_rot; (void)d_dbg_k_rot; (void)llama_f16_q_round; (void)eps;
    (void)rope_pos_delta;
#endif
}

__global__ __launch_bounds__(256, 2) void k_qsa_write_idx_k_raw(
    const float* XCAL_RESTRICT d_idx_k_raw,      // [C, 128]
    const int32_t* XCAL_RESTRICT d_inp_pos_4d,   // optional [4, C]
    uint32_t pos_start,
    uint32_t n_tokens,
    uint32_t idx_raw_ring_cap,                   // 0 = linear, >0 = ring wrap
    fp16_t* XCAL_RESTRICT d_idx_k_raw_f16,       // [cap, 128]
    int32_t* XCAL_RESTRICT d_cell_pos_4d,        // optional [cap, 4]
    int32_t rope_pos_delta = 0,
    uint32_t tok_beg = 0U,
    uint32_t tok_cnt = 0U) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t eff_cnt = (tok_cnt > 0U) ? tok_cnt : n_tokens;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = eff_cnt * kIndexerDim;
    if (idx < total) {
        const uint32_t tok = tok_beg + (idx >> 7U);
        const uint32_t d = idx & 127U;
        const uint32_t abs_pos = pos_start + tok;
        const uint32_t slot = kv_cache_slot(abs_pos, idx_raw_ring_cap);
        d_idx_k_raw_f16[static_cast<std::size_t>(slot) * kIndexerDim + d] =
            fp16_t{hip_detail::dev_f32_to_f16_bits(
                d_idx_k_raw[static_cast<std::size_t>(tok) * kIndexerDim + d])};

        if (d == 0U && d_cell_pos_4d != nullptr) {
            int32_t p_t = 0, p_h = 0, p_w = 0, p_e = 0;
            load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, rope_pos_delta, p_t, p_h, p_w, p_e);
            int32_t* dst_p = d_cell_pos_4d + static_cast<std::size_t>(slot) * 4U;
            dst_p[0] = p_t;
            dst_p[1] = p_h;
            dst_p[2] = p_w;
            dst_p[3] = p_e;
        }
    }
#else
    (void)d_idx_k_raw; (void)d_inp_pos_4d; (void)pos_start; (void)n_tokens;
    (void)idx_raw_ring_cap; (void)d_idx_k_raw_f16; (void)d_cell_pos_4d; (void)rope_pos_delta;
    (void)tok_beg; (void)tok_cnt;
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
    float eps,
    int32_t rope_pos_delta = 0) {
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

    int32_t p_t = static_cast<int32_t>(first_cell) - rope_pos_delta;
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
    (void)d_idx_k_pool_f16; (void)d_dbg_pool_k_new; (void)eps; (void)rope_pos_delta;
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
    float eps,
    int32_t rope_pos_delta = 0) {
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
    load_tok_pos_4d(d_inp_pos_4d, pos_start, tok, n_tokens, rope_pos_delta, p_t, p_h, p_w, p_e);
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
    (void)n_tokens; (void)d_idx_q_f16; (void)d_dbg_idx_q; (void)eps; (void)rope_pos_delta;
#endif
}

// Grid: ((n_pools_padded + 63)/64, (n_tokens + 31)/32), Block: 256 (8 Wave32s)
// Tiles 32 queries x 4 heads = 128 rows against 64 pooled keys over D=128 via _f16_w32 WMMA!
// Halves d_idx_k_pool_f16 VRAM bandwidth vs 16Q, eliminates 16.25 KiB s_relu LDS via Wave32 shuffle (bit-exact!),
// Total LDS = 15.36 KiB, VGPR <= 96 -> 4 WGs/WGP (full occupancy!), 0 ScratchSize!
__global__ __launch_bounds__(256, 2) void k_qsa_lightning_indexer_wmma(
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
    __shared__ uint16_t s_q[128][40];             // 10.24 KiB (128 qh rows x 32 dims + 8 pad)
    __shared__ uint16_t s_k[64][40];              // 5.12 KiB  (64 pools x 32 dims + 8 pad)

    const uint32_t tid = threadIdx.x;             // 0..255
    const uint32_t wave_id = tid >> 5U;           // 0..7
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t p0 = blockIdx.x * 64U;
    const uint32_t q0 = blockIdx.y * 32U;
    const uint32_t qh0 = q0 * 4U;
    const uint32_t total_qh = n_tokens * 4U;

    const uint32_t wm = (wave_id >> 1U) * 32U;    // 0, 32, 64, 96
    const uint32_t wn = (wave_id & 1U) * 32U;     // 0, 32

    v8f acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0; k0 < kIndexerDim; k0 += 32U) {
        #pragma unroll
        for (uint32_t ld = 0; ld < 2U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t r = lin >> 2U;
            const uint32_t c8 = (lin & 3U) * 8U;
            if (qh0 + r < total_qh) {
                *reinterpret_cast<uint4*>(&s_q[r][c8]) =
                    *reinterpret_cast<const uint4*>(
                        &d_idx_q_f16[static_cast<std::size_t>(qh0 + r) * kIndexerDim + k0 + c8]);
            } else {
                *reinterpret_cast<uint4*>(&s_q[r][c8]) = uint4{0, 0, 0, 0};
            }
        }
        {
            const uint32_t r = tid >> 2U;
            const uint32_t c8 = (tid & 3U) * 8U;
            if (p0 + r < n_real_pools) {
                *reinterpret_cast<uint4*>(&s_k[r][c8]) =
                    *reinterpret_cast<const uint4*>(
                        &d_idx_k_pool_f16[static_cast<std::size_t>(p0 + r) * kIndexerDim + k0 + c8]);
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

    auto emit_tile = [&](const v8f& acc, uint32_t m_off, uint32_t n_off) {
        const uint32_t pg = p0 + wn + n_off + idx;
        const uint32_t q_base = q0 + ((wm + m_off) >> 2U);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = fmaxf(0.0f, acc[2 * k + 0]);
            const float b = fmaxf(0.0f, acc[2 * k + 1]);
            const float a_other = __shfl_xor(a, 16, 32);
            const float b_other = __shfl_xor(b, 16, 32);
            if (half == 0U) {
                const uint32_t qg = q_base + static_cast<uint32_t>(k);
                if (qg < n_tokens) {
                    const uint32_t rank_q = pos_start + qg;
                    float sc = -INFINITY;
                    if (pg < n_real_pools && (pg * 4U + 3U) <= rank_q) {
                        const float r_sum = ((a + a_other) + b) + b_other;
                        sc = (r_sum * kIndexerScale) + 0.0f;
                    }
                    if (pg < score_stride) {
                        d_scores_out[static_cast<std::size_t>(qg) * score_stride + pg] = sc;
                    }
                    if (d_dbg_scores != nullptr && pg < dbg_stride && pg < n_pools_padded) {
                        d_dbg_scores[static_cast<std::size_t>(qg) * dbg_stride + pg] = sc;
                    }
                }
            }
        }
    };
    emit_tile(acc00, 0U, 0U);
    emit_tile(acc01, 0U, 16U);
    emit_tile(acc10, 16U, 0U);
    emit_tile(acc11, 16U, 16U);
#else
    (void)d_idx_q_f16; (void)d_idx_k_pool_f16; (void)pos_start; (void)n_tokens;
    (void)n_real_pools; (void)n_pools_padded; (void)d_scores_out; (void)score_stride;
    (void)d_dbg_scores; (void)dbg_stride;
#endif
}

// Exact Deterministic 2-Pass Vectorized 11-Bit Histogram + In-LDS Radix Top-512 Selector
// 100% bit-exact (ties -> smaller pool index p, strictly ascending output), 0 ScratchSize, 26.1 KiB LDS!
__global__ __launch_bounds__(256, 2) void k_qsa_select_top512(
    const float* XCAL_RESTRICT d_scores,          // [C, score_stride] (16-byte aligned rows)
    uint32_t score_stride,
    uint32_t pos_start,
    int32_t* XCAL_RESTRICT d_top512_out,          // [C, 512]
    int32_t* XCAL_RESTRICT d_dbg_topk) {          // optional [C, 512]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_hist[2048];             // 8 KiB (11-bit pass-1 hist; 10-bit LDS radix; tie sort buf)
    __shared__ uint32_t s_cand_u[2048];           // 8 KiB (candidates in chosen 11-bit bin)
    __shared__ uint32_t s_cand_p[2048];           // 8 KiB (pool indices of candidates)
    __shared__ uint32_t s_out[512];               // 2 KiB (512 winning pool indices -> bitonic sort)
    __shared__ uint32_t s_ctrl[8];                // [0]=chosen_bin, [1]=k_rem, [2]=eq_taken, [3]=out_written, [4]=gt_cnt, [5]=cand_cnt, [6]=bin_cnt, [7]=thresh_u
    __shared__ uint16_t s_eq_flag[8];
    __shared__ uint16_t s_take_flag[8];

    const uint32_t q = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;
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

    // Pass 1: 11-bit coarse histogram on bits 30..20 (all valid scores are >= +0.0f) with uint4 loads & wave coalescing
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        s_hist[tid + i * 256U] = 0U;
    }
    __syncthreads();

    const uint32_t n_vec = n_vis_pools >> 2U;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (uint32_t v = tid; v < n_vec; v += 256U) {
        const uint4 qv = row4[v];
        const uint32_t b0 = (qv.x & 0x80000000U) ? 0U : ((qv.x >> 20U) & 0x7ffU);
        const uint32_t b1 = (qv.y & 0x80000000U) ? 0U : ((qv.y >> 20U) & 0x7ffU);
        const uint32_t b2 = (qv.z & 0x80000000U) ? 0U : ((qv.z >> 20U) & 0x7ffU);
        const uint32_t b3 = (qv.w & 0x80000000U) ? 0U : ((qv.w >> 20U) & 0x7ffU);
        const bool all4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
        const uint32_t first_b = __shfl(b0, 0, 32);
        const uint64_t uni_mask = __ballot(all4 && (b0 == first_b));
        if (static_cast<uint32_t>(uni_mask) == 0xffffffffU) {
            if (lane == 0U) {
                atomicAdd(&s_hist[first_b], 128U);
            }
        } else if (all4) {
            atomicAdd(&s_hist[b0], 4U);
        } else {
            atomicAdd(&s_hist[b0], 1U);
            atomicAdd(&s_hist[b1], 1U);
            atomicAdd(&s_hist[b2], 1U);
            atomicAdd(&s_hist[b3], 1U);
        }
    }
    for (uint32_t p = (n_vec << 2U) + tid; p < n_vis_pools; p += 256U) {
        const uint32_t u = __float_as_uint(row[p]);
        const uint32_t b = (u & 0x80000000U) ? 0U : ((u >> 20U) & 0x7ffU);
        atomicAdd(&s_hist[b], 1U);
    }
    __syncthreads();

    // Parallel 256-way block reduction of 2048 descending bins (8 bins/thread) -> O(1) scan!
    {
        uint32_t sum8 = 0U;
        const uint32_t hi_bin = 2047U - tid * 8U;
        #pragma unroll
        for (uint32_t j = 0; j < 8U; ++j) {
            sum8 += s_hist[hi_bin - j];
        }
        s_cand_u[tid] = sum8;
    }
    __syncthreads();

    if (tid == 0U) {
        uint32_t krem = kIndexerTopKBlocks;
        uint32_t chosen_bin = 0U;
        for (uint32_t blk = 0U; blk < 256U; ++blk) {
            const uint32_t s8 = s_cand_u[blk];
            if (s8 >= krem) {
                const uint32_t hi_b = 2047U - blk * 8U;
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint32_t b = hi_b - j;
                    const uint32_t c = s_hist[b];
                    if (c >= krem) {
                        chosen_bin = b;
                        break;
                    }
                    krem -= c;
                }
                break;
            }
            krem -= s8;
        }
        s_ctrl[0] = chosen_bin;
        s_ctrl[1] = krem;
        s_ctrl[4] = 0U;
        s_ctrl[5] = 0U;
        s_ctrl[6] = s_hist[chosen_bin];
    }
    __syncthreads();

    const uint32_t chosen_bin = s_ctrl[0];
    const uint32_t krem_after_p1 = s_ctrl[1];
    const uint32_t bin_cnt = s_ctrl[6];

    // Bitonic sort helper on arbitrary power-of-2 N <= 2048 in LDS (ascending uint32)
    auto bitonic_sort_asc = [&](uint32_t* arr, uint32_t pow2_n) {
        for (uint32_t k = 2U; k <= pow2_n; k <<= 1U) {
            for (uint32_t j = k >> 1U; j > 0U; j >>= 1U) {
                for (uint32_t i = tid; i < pow2_n; i += 256U) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = arr[i];
                        const uint32_t b = arr[ixj];
                        const bool asc = ((i & k) == 0U);
                        if ((asc && a > b) || (!asc && a < b)) {
                            arr[i] = b;
                            arr[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    if (bin_cnt <= 2048U) {
        // Fast 2-Pass Path (99.99% of queries): single uint4 sweep collects <=512 strict-GT + <=2048 candidates into LDS!
        for (uint32_t v = tid; v < n_vec; v += 256U) {
            const uint4 qv = row4[v];
            const uint32_t p0 = v << 2U;
            const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                const uint32_t b = (u >> 20U) & 0x7ffU;
                if (b > chosen_bin) {
                    const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                    if (idx < kIndexerTopKBlocks) {
                        s_out[idx] = p0 + k;
                    }
                } else if (b == chosen_bin) {
                    const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                    if (cidx < 2048U) {
                        s_cand_u[cidx] = u;
                        s_cand_p[cidx] = p0 + k;
                    }
                }
            }
        }
        for (uint32_t p = (n_vec << 2U) + tid; p < n_vis_pools; p += 256U) {
            const uint32_t raw_u = __float_as_uint(row[p]);
            const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
            const uint32_t b = (u >> 20U) & 0x7ffU;
            if (b > chosen_bin) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) {
                    s_out[idx] = p;
                }
            } else if (b == chosen_bin) {
                const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                if (cidx < 2048U) {
                    s_cand_u[cidx] = u;
                    s_cand_p[cidx] = p;
                }
            }
        }
        __syncthreads();

        const uint32_t n_cand = s_ctrl[5];
        // Two fast 10-bit radix passes ENTIRELY INSIDE LDS over s_cand_u[0..n_cand) (bits 19..10, then bits 9..0)
        uint32_t prefix = (chosen_bin << 20U);
        uint32_t mask = 0xfff00000U;
        if (tid == 0U) {
            s_ctrl[1] = krem_after_p1;
        }
        __syncthreads();

        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t shift = (pass == 0U) ? 10U : 0U;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) {
                s_hist[tid + i * 256U] = 0U;
            }
            __syncthreads();

            for (uint32_t i = tid; i < n_cand; i += 256U) {
                const uint32_t u = s_cand_u[i];
                if ((u & mask) == prefix) {
                    atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
                }
            }
            __syncthreads();

            // 4-bin/thread parallel reduction for 1024 bins
            {
                const uint32_t hi_b = 1023U - tid * 4U;
                const uint32_t sum4 = s_hist[hi_b] + s_hist[hi_b - 1U] +
                                      s_hist[hi_b - 2U] + s_hist[hi_b - 3U];
                s_hist[1024U + tid] = sum4;
            }
            __syncthreads();

            if (tid == 0U) {
                uint32_t krem = s_ctrl[1];
                uint32_t ch = 0U;
                for (uint32_t blk = 0U; blk < 256U; ++blk) {
                    const uint32_t s4 = s_hist[1024U + blk];
                    if (s4 >= krem) {
                        const uint32_t hi_b = 1023U - blk * 4U;
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            const uint32_t b = hi_b - j;
                            const uint32_t c = s_hist[b];
                            if (c >= krem) {
                                ch = b;
                                break;
                            }
                            krem -= c;
                        }
                        break;
                    }
                    krem -= s4;
                }
                s_ctrl[0] = ch;
                s_ctrl[1] = krem;
            }
            __syncthreads();
            prefix |= (s_ctrl[0] << shift);
            mask |= (0x3ffU << shift);
        }

        const uint32_t thresh_u = prefix;
        const uint32_t need_eq = s_ctrl[1];
        if (tid == 0U) {
            s_ctrl[2] = 0U;  // exact_eq_cnt
        }
        __syncthreads();

        // Emit strict-GT candidates into s_out[], collect exact-EQ candidates into s_hist[]
        for (uint32_t i = tid; i < n_cand; i += 256U) {
            const uint32_t u = s_cand_u[i];
            if (u > thresh_u) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) {
                    s_out[idx] = s_cand_p[i];
                }
            } else if (u == thresh_u) {
                const uint32_t eidx = atomicAdd(&s_ctrl[2], 1U);
                if (eidx < 2048U) {
                    s_hist[eidx] = s_cand_p[i];
                }
            }
        }
        __syncthreads();

        const uint32_t n_eq = s_ctrl[2];
        if (need_eq > 0U) {
            if (n_eq > need_eq) {
                // Exact tie-breaker: sort exact-EQ pool IDs ascending so smallest pool IDs win!
                uint32_t pow2_eq = 1U;
                while (pow2_eq < n_eq) pow2_eq <<= 1U;
                for (uint32_t i = n_eq + tid; i < pow2_eq; i += 256U) {
                    s_hist[i] = 0xffffffffU;
                }
                __syncthreads();
                bitonic_sort_asc(s_hist, pow2_eq);
            }
            const uint32_t base_out = s_ctrl[4];
            for (uint32_t i = tid; i < need_eq; i += 256U) {
                if (base_out + i < kIndexerTopKBlocks) {
                    s_out[base_out + i] = s_hist[i];
                }
            }
            __syncthreads();
        }

        // Bitonic sort 512 winning pool IDs strictly ascending in LDS (~0.25 us!)
        bitonic_sort_asc(s_out, 512U);

        for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
            const int32_t pid = static_cast<int32_t>(s_out[i]);
            dst[i] = pid;
            if (dbg != nullptr) {
                dbg[i] = pid;
            }
        }
        return;
    }

    // Fallback Path (bin_cnt > 2048, e.g. synthetic constant/all-zero tensor):
    // 2 remaining 10-bit radix passes + ascending Wave32 ballot sweep (100% bit-exact!)
    uint32_t prefix = (chosen_bin << 20U);
    uint32_t mask = 0xfff00000U;
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t shift = (pass == 0U) ? 10U : 0U;
        #pragma unroll
        for (uint32_t i = 0; i < 4U; ++i) {
            s_hist[tid + i * 256U] = 0U;
        }
        __syncthreads();

        for (uint32_t v = tid; v < n_vec; v += 256U) {
            const uint4 qv = row4[v];
            const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                if ((u & mask) == prefix) {
                    atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
                }
            }
        }
        for (uint32_t p = (n_vec << 2U) + tid; p < n_vis_pools; p += 256U) {
            const uint32_t raw_u = __float_as_uint(row[p]);
            const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
            if ((u & mask) == prefix) {
                atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0U) {
            uint32_t krem = s_ctrl[1];
            uint32_t ch = 0U;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (c >= krem) {
                    ch = static_cast<uint32_t>(b);
                    break;
                }
                krem -= c;
            }
            s_ctrl[0] = ch;
            s_ctrl[1] = krem;
        }
        __syncthreads();
        prefix |= (s_ctrl[0] << shift);
        mask |= (0x3ffU << shift);
    }

    const uint32_t thresh_u = prefix;
    const uint32_t need_eq = s_ctrl[1];
    if (tid == 0U) {
        s_ctrl[2] = 0U;
        s_ctrl[3] = 0U;
    }
    __syncthreads();

    for (uint32_t p_base = 0; p_base < n_vis_pools; p_base += 256U) {
        const uint32_t p = p_base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (p < n_vis_pools) {
            const uint32_t raw_u = __float_as_uint(row[p]);
            const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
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

template <bool UseLlamaF16Vkq, bool HasColdKv = false, bool KvIsQ8 = false>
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
    float* XCAL_RESTRICT d_dbg_pregate,           // optional [C, 4096]
    bf16_t* XCAL_RESTRICT d_out_bf16_direct = nullptr) {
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
        float kq_logits[2][16][36];               // 4,608 B (2 planes -> 1 barrier instead of 3!)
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
                        if (cb < 0) {
                            v0 = 0U;
                            v1 = 0U;
                            encoded_slot = 0;
                        } else {
                            encoded_slot = -1 - static_cast<int32_t>((static_cast<uint32_t>(cb) << 2U) + (cell & 3U));
                        }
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
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        load_kv_f16x8_fast<KvIsQ8>(k_base, slot, h_kv, c8);
                } else {
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        load_kv_f16x8_fast<KvIsQ8>(d_k_cache_f16, static_cast<uint32_t>(s_cells[kr]), h_kv, c8);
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
        const uint32_t d_plane = d_half >> 7U;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qr = static_cast<uint32_t>(i * 2) + half;
            sh.kq_logits[d_plane][qr][kv_col] = kq_acc[i];
        }
        __syncthreads();

        // 2. Independent np=2 Online Softmax over 16 KV cols per kv_sub (8 half-warps x 4 passes = 32 (kv_s, qr) pairs)
        const uint32_t hw_id = wave_id * 2U + half;  // 0..7
        const uint32_t kv_s = hw_id & 1U;            // 0 -> KV 0..15, 1 -> KV 16..31
        const uint32_t q_grp = hw_id >> 1U;          // 0..3
        const uint32_t kv_c = kv_s * 16U + idx;
        const uint8_t v0_c = s_vis0[kv_c];
        const uint8_t v1_c = s_vis1[kv_c];
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const uint32_t qr = q_grp + p * 4U;      // 0..15
            const uint8_t vis = (qr < 8U) ? v0_c : v1_c;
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
                    pack = load_kv_f16x8<KvIsQ8>(v_base, slot, h_kv, c8);
                } else {
                    pack = load_kv_f16x8<KvIsQ8>(d_v_cache_f16, static_cast<uint32_t>(s_cells[vr]), h_kv, c8);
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
            const float y = pre * hip_detail::dev_sigmoid(gv);
            if (d_out_bf16_direct != nullptr) {
                const uint32_t u = __float_as_uint(y);
                const uint32_t round_bias = 0x7fffU + ((u >> 16U) & 1U);
                d_out_bf16_direct[out_base + dv] = bf16_t{static_cast<uint16_t>((u + round_bias) >> 16U)};
            } else {
                d_out_gated[out_base + dv] = y;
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
#else
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_top512_pools; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_cold_k_f16; (void)d_cold_v_f16; (void)d_pool_to_cold; (void)evict_cutoff;
    (void)d_out_gated; (void)d_dbg_pregate; (void)d_out_bf16_direct;
#endif
}

// 4-Query Cooperative Wave32 WMMA FlashAttention-2 (4Q x 8H = 32 rows, Block=256 = 8 waves, 1 WG/CU = 8 waves/CU)
// Halves global K/V bandwidth and V-transpose LDS writes per query with identical CU occupancy and 0 scratch!
template <bool UseLlamaF16Vkq, bool HasColdKv = false, bool KvIsQ8 = false>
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
    __shared__ uint8_t s_pair_vis[2][2];          //      4 B ([q_pair 0..1][kv_sub 0..1] active mask)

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

    // Swizzled grid: blockIdx.x = h_kv (0..1), blockIdx.y = q_grp (both KV heads share L2/Infinity Cache!)
    const uint32_t h_kv = blockIdx.x;
    const uint32_t q0 = blockIdx.y * 4U;
    if (q0 >= n_tokens) return;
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
                        if (cb < 0) {
                            vm = 0U;
                            encoded_slot = 0;
                        } else {
                            encoded_slot = -1 - static_cast<int32_t>((static_cast<uint32_t>(cb) << 2U) + (cell & 3U));
                        }
                    } else {
                        encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                    }
                } else {
                    encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                }
            }
            s_cells[tid] = encoded_slot;
            s_vis[tid] = vm;
            const uint32_t p0_m = static_cast<uint32_t>(__ballot((vm & 0x3U) != 0U));
            const uint32_t p1_m = static_cast<uint32_t>(__ballot((vm & 0xCU) != 0U));
            if (tid == 0U) {
                s_pair_vis[0][0] = ((p0_m & 0x0000ffffU) != 0U) ? 1U : 0U;
                s_pair_vis[0][1] = ((p0_m & 0xffff0000U) != 0U) ? 1U : 0U;
                s_pair_vis[1][0] = ((p1_m & 0x0000ffffU) != 0U) ? 1U : 0U;
                s_pair_vis[1][1] = ((p1_m & 0xffff0000U) != 0U) ? 1U : 0U;
            }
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
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        load_kv_f16x8<KvIsQ8>(k_base, slot, h_kv, c8);
                } else {
                    *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                        load_kv_f16x8<KvIsQ8>(d_k_cache_f16, static_cast<uint32_t>(s_cells[kr]), h_kv, c8);
                }
            } else {
                *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        const bool my_tile_act = (s_pair_vis[q_pair][kv_sub] != 0U);
        v8f kq_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t kv_w = kv_sub * 16U;
        if (my_tile_act) {
            #pragma unroll
            for (uint32_t ks = 0; ks < 128U; ks += 16U) {
                v16h qa{}, kb{};
                __builtin_memcpy(&qa, &s_Q[q_row_base + idx][d_half + ks], 32);
                __builtin_memcpy(&kb, &sh.k_full[kv_w + idx][d_half + ks], 32);
                kq_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, kq_acc);
            }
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
                        v_reg[ld] = load_kv_f16x8<KvIsQ8>(v_base, slot, h_kv, c8);
                    } else {
                        v_reg[ld] = load_kv_f16x8<KvIsQ8>(d_v_cache_f16, static_cast<uint32_t>(s_cells[vr]), h_kv, c8);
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
            if (s_pair_vis[qr >> 4U][kv_s] == 0U) {
                s_P[qr][kv_c] = 0U;
                if (idx == 0U) s_scale_prev[kv_s][qr] = 1.0f;
                continue;
            }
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
        if (__any(my_sc != 1.0f)) {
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
                    pack = load_kv_f16x8<KvIsQ8>(v_base, slot, h_kv, c8);
                } else {
                    pack = load_kv_f16x8<KvIsQ8>(d_v_cache_f16, static_cast<uint32_t>(s_cells[vr]), h_kv, c8);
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

        if (my_tile_act) {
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

// High-Occupancy Register-Q Wave32 FP32-Accum 4Q FA-2 (4Q x 8H = 32 rows, Block=256 = 8 waves, 2 WGs/CU!)
// Eliminates s_Q[32][264] (16.9 KiB LDS) by holding Q in qa_reg[4] (32 VGPRs) across 4 D-quarters/Q-pair,
// eliminates kv_sub split & vkq_part1 epilogue merge, prefetches V during Softmax, LDS=28.6 KiB <= 32 KiB, 0 scratch!
template <bool HasColdKv = false, bool KvIsQ8 = false>
__global__ __launch_bounds__(256, 2) void k_qsa_prefill_fa2_w32_q4_regq(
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
    __shared__ uint16_t s_P[32][36];              //  2,304 B
    __shared__ uint32_t s_merged[2052];           //  8,208 B
    __shared__ uint32_t s_n_merged;               //      4 B
    __shared__ uint32_t s_n_pair[2];              //      8 B
    __shared__ int32_t s_cells[2][32];            //    256 B (ping-pong for cross-step K prefetch!)
    __shared__ uint8_t s_vis[2][32];              //     64 B
    __shared__ float s_m_prev[32];                //    128 B
    __shared__ float s_l_sum[32];                 //    128 B
    __shared__ float s_scale_prev[32];            //    128 B
    __shared__ uint8_t s_pair_vis[2][2][2];       //      8 B
    __shared__ uint8_t s_q_any_vis[2];            //      2 B (4-bit per-query step visibility mask)

    union SharedKvRegQ {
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
        float kq_part[2][4][16][33];              // 16,896 B (stride 33 -> 0 bank conflict!)
        uint16_t vt_full[256U * 34U + 32U * 2U];  // 17,536 B (0 bank conflict!)
    };
    __shared__ SharedKvRegQ sh;                   // Total LDS = 28,608 B <= 32 KiB -> 2 WGs/CU (16 waves/CU)!

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;           // 0..7
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t h_kv = blockIdx.x;
    const uint32_t q0 = blockIdx.y * 4U;
    if (q0 >= n_tokens) return;
    const uint32_t h_base = h_kv * kAttnGqaRatio;

    const bool has_q1 = (q0 + 1U < n_tokens);
    const bool has_q2 = (q0 + 2U < n_tokens);
    const bool has_q3 = (q0 + 3U < n_tokens);
    const uint32_t pos0 = pos_start + q0;
    const uint32_t pos1 = has_q1 ? (pos_start + q0 + 1U) : pos0;
    const uint32_t pos2 = has_q2 ? (pos_start + q0 + 2U) : pos1;
    const uint32_t pos3 = has_q3 ? (pos_start + q0 + 3U) : pos2;

    const uint32_t q_pair = wave_id >> 2U;        // 0 or 1
    const uint32_t d_qtr = wave_id & 3U;          // 0..3
    const uint32_t q_row_base = q_pair * 16U;
    const uint32_t d_base = d_qtr * 64U;

    // Load this wave's 16 Q rows x 64 D cols directly into qa_reg[0..3] (32 VGPRs, 0 LDS!)
    const uint32_t my_qr = q_row_base + idx;
    const uint32_t my_qi = my_qr >> 3U;
    v16h qa_reg[4];
    if (q0 + my_qi < n_tokens) {
        const uint32_t my_hq = h_base + (my_qr & 7U);
        const fp16_t* qp = d_q_scaled_f16 +
            (static_cast<std::size_t>(q0 + my_qi) * kAttnHeadsQ + my_hq) * 256U + d_base;
        #pragma unroll
        for (uint32_t k = 0; k < 4U; ++k) {
            __builtin_memcpy(&qa_reg[k], qp + k * 16U, 32);
        }
    } else {
        #pragma unroll
        for (uint32_t k = 0; k < 4U; ++k) {
            #pragma unroll
            for (int l = 0; l < 16; ++l) qa_reg[k][l] = static_cast<_Float16>(0.0f);
        }
    }

    if (tid < 32U) {
        s_m_prev[tid] = -0x1.fffffep+126f;
        s_l_sum[tid] = 0.0f;
        s_scale_prev[tid] = 1.0f;
    }

    v8f vkq_f32[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        vkq_f32[g] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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

    auto setup_step_meta = [&](uint32_t st, uint32_t buf) {
        if (tid < 32U) {
            const uint32_t blk_i = st * 8U + (tid >> 2U);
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
                        if (cb < 0) {
                            vm = 0U;
                            encoded_slot = 0;
                        } else {
                            encoded_slot = -1 - static_cast<int32_t>((static_cast<uint32_t>(cb) << 2U) + (cell & 3U));
                        }
                    } else {
                        encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                    }
                } else {
                    encoded_slot = static_cast<int32_t>(kv_cache_slot(cell, ring_cap));
                }
            }
            s_cells[buf][tid] = encoded_slot;
            s_vis[buf][tid] = vm;
            const uint32_t q0_m = static_cast<uint32_t>(__ballot((vm & 1U) != 0U));
            const uint32_t q1_m = static_cast<uint32_t>(__ballot((vm & 2U) != 0U));
            const uint32_t q2_m = static_cast<uint32_t>(__ballot((vm & 4U) != 0U));
            const uint32_t q3_m = static_cast<uint32_t>(__ballot((vm & 8U) != 0U));
            const uint32_t p0_m = q0_m | q1_m;
            const uint32_t p1_m = q2_m | q3_m;
            if (tid == 0U) {
                s_pair_vis[buf][0][0] = ((p0_m & 0x0000ffffU) != 0U) ? 1U : 0U;
                s_pair_vis[buf][0][1] = ((p0_m & 0xffff0000U) != 0U) ? 1U : 0U;
                s_pair_vis[buf][1][0] = ((p1_m & 0x0000ffffU) != 0U) ? 1U : 0U;
                s_pair_vis[buf][1][1] = ((p1_m & 0xffff0000U) != 0U) ? 1U : 0U;
                s_q_any_vis[buf] = static_cast<uint8_t>(
                    ((q0_m != 0U) ? 1U : 0U) | ((q1_m != 0U) ? 2U : 0U) |
                    ((q2_m != 0U) ? 4U : 0U) | ((q3_m != 0U) ? 8U : 0U));
            }
        }
    };

    // Reuse kv_q_pre / kv_d_pre / kv_f_pre across K-prefetch (overlapped with P@V WMMA) and V-prefetch (overlapped with Softmax)!
    uint2 kv_q_pre[4];
    uint16_t kv_d_pre[4];
    uint4 kv_f_pre[4];

    auto prefetch_kv_raw = [&](const fp16_t* d_hot_base, const fp16_t* d_cold_base, uint32_t buf) {
        #pragma unroll
        for (uint32_t ld = 0; ld < 4U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t kr = lin >> 5U;
            const uint32_t c8 = (lin & 31U) * 8U;
            if (s_vis[buf][kr] != 0U) {
                const fp16_t* base = d_hot_base;
                uint32_t slot = static_cast<uint32_t>(s_cells[buf][kr]);
                if constexpr (HasColdKv) {
                    const int32_t sc = s_cells[buf][kr];
                    base = (sc >= 0) ? d_hot_base : d_cold_base;
                    slot = (sc >= 0) ? static_cast<uint32_t>(sc) : static_cast<uint32_t>(-1 - sc);
                }
                if constexpr (KvIsQ8) {
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(base);
                    const std::size_t head_off =
                        static_cast<std::size_t>(slot) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
                    kv_q_pre[ld] = *reinterpret_cast<const uint2*>(raw + head_off + c8);
                    kv_d_pre[ld] = *reinterpret_cast<const uint16_t*>(raw + head_off + 256U + (c8 >> 5U) * 2U);
                } else {
                    const std::size_t off = (static_cast<std::size_t>(slot) * kAttnHeadsKV + h_kv) * 256U + c8;
                    kv_f_pre[ld] = *reinterpret_cast<const uint4*>(&base[off]);
                }
            } else {
                if constexpr (KvIsQ8) {
                    kv_q_pre[ld] = uint2{0, 0};
                    kv_d_pre[ld] = 0U;
                } else {
                    kv_f_pre[ld] = uint4{0, 0, 0, 0};
                }
            }
        }
    };

    if (n_steps > 0U) {
        setup_step_meta(0U, 0U);
        __syncthreads();
        prefetch_kv_raw(d_k_cache_f16, d_cold_k_f16, 0U);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t nxt = cur ^ 1U;

        // 1. Unpack prefetched K[32, 256] into sh.k_full via RDNA3 v_pk_mul_f16 (0 exposed K GDDR6 latency!)
        #pragma unroll
        for (uint32_t ld = 0; ld < 4U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t kr = lin >> 5U;
            const uint32_t c8 = (lin & 31U) * 8U;
            *reinterpret_cast<uint4*>(&sh.k_full[kr][c8]) =
                KvIsQ8 ? hip_detail::unpack_q8x8_to_f16x8_u4_h(kv_q_pre[ld], kv_d_pre[ld])
                       : kv_f_pre[ld];
        }
        __syncthreads();

        // 2. Q @ K^T using register-resident qa_reg[0..3] (ZERO s_Q LDS reads!)
        const bool act0 = (s_pair_vis[cur][q_pair][0] != 0U);
        const bool act1 = (s_pair_vis[cur][q_pair][1] != 0U);
        v8f kq0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f kq1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (act0) {
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                v16h kb{};
                __builtin_memcpy(&kb, &sh.k_full[idx][d_base + k * 16U], 32);
                kq0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa_reg[k], kb, kq0);
            }
        }
        if (act1) {
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                v16h kb{};
                __builtin_memcpy(&kb, &sh.k_full[16U + idx][d_base + k * 16U], 32);
                kq1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa_reg[k], kb, kq1);
            }
        }

        // Prefetch V global loads right now to overlap VMEM latency with kq_part write + Softmax!
        prefetch_kv_raw(d_v_cache_f16, d_cold_v_f16, cur);
        __syncthreads();

        // Store D-quarter KQ partials into bank-conflict-free sh.kq_part[q_pair][d_qtr][16][33]
        if (act0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qr_loc = static_cast<uint32_t>(i * 2) + half;
                sh.kq_part[q_pair][d_qtr][qr_loc][idx] = kq0[i];
            }
        }
        if (act1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qr_loc = static_cast<uint32_t>(i * 2) + half;
                sh.kq_part[q_pair][d_qtr][qr_loc][16U + idx] = kq1[i];
            }
        }
        __syncthreads();

        // 3. Full-32-Col Wave32 Online Softmax with per-query visibility skip!
        const uint32_t kv_c = lane;
        const uint8_t vm_c = s_vis[cur][kv_c];
        const uint8_t q_any = s_q_any_vis[cur];
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const uint32_t qr = wave_id + p * 8U;
            if (((q_any >> (qr >> 3U)) & 1U) == 0U) {
                s_P[qr][kv_c] = 0U;
                if (lane == 0U) s_scale_prev[qr] = 1.0f;
                continue;
            }
            const uint32_t qp = qr >> 4U;
            const uint8_t vis = (vm_c >> (qr >> 3U)) & 1U;
            const uint32_t qr_loc = qr & 15U;
            const float v = (vis != 0U)
                                ? ((sh.kq_part[qp][0][qr_loc][kv_c] + sh.kq_part[qp][1][qr_loc][kv_c]) +
                                   (sh.kq_part[qp][2][qr_loc][kv_c] + sh.kq_part[qp][3][qr_loc][kv_c]))
                                : -INFINITY;
            const float rmax = hip_detail::wave32_max_f32(v);
            const float m_old = s_m_prev[qr];
            float m_new = m_old;
            float sc_prev = 1.0f;
            float p_sum = 0.0f;
            if (rmax > -INFINITY) {
                m_new = fmaxf(m_old, rmax);
                constexpr float kLog2E = 1.4426950408889634f;
                sc_prev = exp2f((m_old - m_new) * kLog2E);
                const float pf = (v > -INFINITY) ? exp2f((v - m_new) * kLog2E) : 0.0f;
                const uint16_t ph_bits = hip_detail::dev_f32_to_f16_bits(pf);
                s_P[qr][kv_c] = ph_bits;
                p_sum = hip_detail::wave32_sum_f32(hip_detail::dev_f16_bits_to_f32(ph_bits));
            } else {
                s_P[qr][kv_c] = 0U;
            }
            if (lane == 0U) {
                s_m_prev[qr] = m_new;
                s_l_sum[qr] = sc_prev * s_l_sum[qr] + p_sum;
                s_scale_prev[qr] = sc_prev;
            }
        }
        __syncthreads();

        // 4. Rescale vkq_f32[0..3] + Unpack & transpose prefetched V + Prepare next step metadata!
        const float my_sc = s_scale_prev[my_qr];
        if (__any(my_sc != 1.0f)) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    vkq_f32[g][l] *= my_sc;
                }
            }
        }

        #pragma unroll
        for (uint32_t ld = 0; ld < 4U; ++ld) {
            const uint32_t lin = tid + ld * 256U;
            const uint32_t vr = lin >> 5U;
            const uint32_t lane32 = lin & 31U;
            const uint32_t base_v = lane32 * (8U * 34U + 2U) + vr;
            const uint4 pack = KvIsQ8
                                   ? hip_detail::unpack_q8x8_to_f16x8_u4_h(kv_q_pre[ld], kv_d_pre[ld])
                                   : kv_f_pre[ld];
            sh.vt_full[base_v + 0U * 34U] = static_cast<uint16_t>(pack.x & 0xffffU);
            sh.vt_full[base_v + 1U * 34U] = static_cast<uint16_t>(pack.x >> 16U);
            sh.vt_full[base_v + 2U * 34U] = static_cast<uint16_t>(pack.y & 0xffffU);
            sh.vt_full[base_v + 3U * 34U] = static_cast<uint16_t>(pack.y >> 16U);
            sh.vt_full[base_v + 4U * 34U] = static_cast<uint16_t>(pack.z & 0xffffU);
            sh.vt_full[base_v + 5U * 34U] = static_cast<uint16_t>(pack.z >> 16U);
            sh.vt_full[base_v + 6U * 34U] = static_cast<uint16_t>(pack.w & 0xffffU);
            sh.vt_full[base_v + 7U * 34U] = static_cast<uint16_t>(pack.w >> 16U);
        }
        if (step + 1U < n_steps) {
            setup_step_meta(step + 1U, nxt);
        }
        __syncthreads();

        // 5. Prefetch next step's K global loads BEFORE P @ V WMMA (hides cold GDDR6 K latency behind WMMA!)
        if (step + 1U < n_steps) {
            prefetch_kv_raw(d_k_cache_f16, d_cold_k_f16, nxt);
            __builtin_amdgcn_sched_barrier(0);
        }

        // P @ V across both KV halves (accumulated directly into vkq_f32[0..3] -> ZERO epilogue merge!)
        if (act0) {
            v16h pb0{};
            __builtin_memcpy(&pb0, &s_P[my_qr][0], 32);
            #pragma unroll
            for (uint32_t g = 0; g < 4U; ++g) {
                const uint32_t r0 = d_base + g * 16U + idx;
                v16h va{};
                __builtin_memcpy(&va, &sh.vt_full[r0 * 34U + (r0 >> 3U) * 2U + 0U], 32);
                vkq_f32[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, pb0, vkq_f32[g]);
            }
        }
        if (act1) {
            v16h pb1{};
            __builtin_memcpy(&pb1, &s_P[my_qr][16], 32);
            #pragma unroll
            for (uint32_t g = 0; g < 4U; ++g) {
                const uint32_t r0 = d_base + g * 16U + idx;
                v16h va{};
                __builtin_memcpy(&va, &sh.vt_full[r0 * 34U + (r0 >> 3U) * 2U + 16U], 32);
                vkq_f32[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, pb1, vkq_f32[g]);
            }
        }
        __syncthreads();
    }

    // 6. Direct Zero-LDS Zero-Barrier Epilogue!
    if (q0 + my_qi < n_tokens) {
        const uint32_t qt = q0 + my_qi;
        const uint32_t hq = h_base + (my_qr & 7U);
        const float lsum = s_l_sum[my_qr];
        const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        const std::size_t out_base = static_cast<std::size_t>(qt) * kAttnOutWidth + hq * 256U;
        #pragma unroll
        for (uint32_t g = 0; g < 4U; ++g) {
            const uint32_t dv_base = d_base + g * 16U;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t dv = dv_base + static_cast<uint32_t>(i * 2) + half;
                const float pre = vkq_f32[g][i] * inv_l;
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
            }
        }
    }
#else
    (void)d_q_scaled_f16; (void)d_gate_f32; (void)d_k_cache_f16; (void)d_v_cache_f16;
    (void)d_top512_pools; (void)pos_start; (void)n_tokens; (void)ring_cap;
    (void)d_cold_k_f16; (void)d_cold_v_f16; (void)d_pool_to_cold; (void)evict_cutoff;
    (void)d_out_gated; (void)d_dbg_pregate; (void)d_out_bf16;
#endif
}

// GPU-side unique cold pool compaction + direct d_pool_to_cold slot assignment (0 ScratchSize, ~15 us!)
__global__ __launch_bounds__(256, 4) void k_qsa_dedup_cold_pools(
    const int32_t* XCAL_RESTRICT d_top512,
    uint32_t total_entries,
    uint32_t evict_pool_end,
    uint32_t base_slot,
    uint32_t max_new_cap,
    int32_t* XCAL_RESTRICT d_pool_to_cold,
    uint32_t* XCAL_RESTRICT d_new_count,
    uint32_t* XCAL_RESTRICT d_new_pools) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_entries; i += stride) {
        const uint32_t b = static_cast<uint32_t>(d_top512[i]);
        if (b < evict_pool_end && d_pool_to_cold[b] == -1) {
            if (atomicCAS(&d_pool_to_cold[b], -1, -2) == -1) {
                const uint32_t idx = atomicAdd(d_new_count, 1U);
                if (idx < max_new_cap) {
                    atomicExch(&d_pool_to_cold[b], static_cast<int32_t>(base_slot + idx));
                    d_new_pools[idx] = b;
                }
            }
        }
    }
#else
    (void)d_top512; (void)total_entries; (void)evict_pool_end; (void)base_slot;
    (void)max_new_cap; (void)d_pool_to_cold; (void)d_new_count; (void)d_new_pools;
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

namespace {

struct ColdGatherCtx {
    uint8_t* dst = nullptr;
    const uint8_t* h_src = nullptr;
    const uint32_t* pools = nullptr;
    uint32_t count = 0;
    std::size_t block_bytes = 0;
};

void cold_gather_worker(uint32_t worker_idx, bool /*is_p_core*/, void* raw_ctx) {
    const auto* ctx = static_cast<const ColdGatherCtx*>(raw_ctx);
    const uint32_t nw = kNumCpuPoolWorkers;
    const uint32_t beg = (ctx->count * worker_idx) / nw;
    const uint32_t end = (ctx->count * (worker_idx + 1U)) / nw;
    uint32_t i = beg;
    while (i < end) {
        const uint32_t p0 = ctx->pools[i];
        uint32_t run = 1U;
        while (i + run < end && ctx->pools[i + run] == p0 + run) {
            ++run;
        }
        const std::size_t src_off = static_cast<std::size_t>(p0) * ctx->block_bytes;
        std::memcpy(ctx->dst + static_cast<std::size_t>(i) * ctx->block_bytes,
                    ctx->h_src + src_off,
                    static_cast<std::size_t>(run) * ctx->block_bytes);
        i += run;
    }
}

inline void fast_d2h_copy(void* dst, const void* src, std::size_t bytes, CpuThreadPool* pool) noexcept {
    if (pool == nullptr || !pool->is_running() || bytes < (1ULL << 20)) {
        std::memcpy(dst, src, bytes);
        return;
    }
    struct Job {
        uint8_t* dst;
        const uint8_t* src;
        std::size_t bytes;
    } job{static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes};
    static constexpr std::size_t kTile = 128ULL * 1024ULL;
    pool->run_tiles(
        [](uint32_t tile, uint32_t, bool, void* ctx) {
            const auto& j = *static_cast<const Job*>(ctx);
            const std::size_t off = static_cast<std::size_t>(tile) * kTile;
            std::memcpy(j.dst + off, j.src + off, std::min(kTile, j.bytes - off));
        },
        &job,
        static_cast<uint32_t>((bytes + kTile - 1ULL) / kTile));
}

hipError_t d2h_double_buffered(void* h_dst,
                               const void* d_src,
                               std::size_t nbytes,
                               void* h_bounce,
                               std::size_t bounce_bytes,
                               hipStream_t stream,
                               hipEvent_t* opt_ev2,
                               CpuThreadPool* opt_pool = nullptr) noexcept {
    if (nbytes == 0U) return hipSuccess;
    if (h_bounce == nullptr || bounce_bytes < (512ULL * 1024ULL) || opt_ev2 == nullptr ||
        opt_ev2[0] == nullptr || opt_ev2[1] == nullptr) {
        if (h_bounce == nullptr || bounce_bytes == 0U) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream));
            return hipStreamSynchronize(stream);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(h_dst);
        const auto* src_b = static_cast<const uint8_t*>(d_src);
        while (off < nbytes) {
            const std::size_t step = std::min(bounce_bytes, nbytes - off);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_bounce, src_b + off, step, hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
            fast_d2h_copy(dst_b + off, h_bounce, step, opt_pool);
            off += step;
        }
        return hipSuccess;
    }

    const std::size_t half = bounce_bytes / 2ULL;
    auto* pin0 = static_cast<uint8_t*>(h_bounce);
    uint8_t* pins[2] = {pin0, pin0 + half};
    auto* dst_b = static_cast<uint8_t*>(h_dst);
    const auto* src_b = static_cast<const uint8_t*>(d_src);

    std::size_t issued_off[2] = {0, 0};
    std::size_t issued_sz[2] = {0, 0};
    bool in_flight[2] = {false, false};
    std::size_t off = 0U;
    uint32_t idx = 0U;
    while (off < nbytes) {
        const uint32_t slot = idx & 1U;
        if (in_flight[slot]) {
            XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(opt_ev2[slot]));
            fast_d2h_copy(dst_b + issued_off[slot], pins[slot], issued_sz[slot], opt_pool);
            in_flight[slot] = false;
        }
        const std::size_t step = std::min(half, nbytes - off);
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(pins[slot], src_b + off, step, hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipEventRecord(opt_ev2[slot], stream));
        issued_off[slot] = off;
        issued_sz[slot] = step;
        in_flight[slot] = true;
        off += step;
        ++idx;
    }
    for (uint32_t s = 0; s < 2U; ++s) {
        const uint32_t slot = (idx + s) & 1U;
        if (in_flight[slot]) {
            XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(opt_ev2[slot]));
            fast_d2h_copy(dst_b + issued_off[slot], pins[slot], issued_sz[slot], opt_pool);
            in_flight[slot] = false;
        }
    }
    return hipSuccess;
}

}  // namespace

hipError_t qsa_mirror_host_kv_range_gpu(QsaKvCacheGpu& kv_cache,
                                        uint32_t pos_start,
                                        uint32_t n_tokens,
                                        hipStream_t stream,
                                        hipEvent_t* opt_ev2,
                                        CpuThreadPool* opt_pool) noexcept {
    if (n_tokens == 0U || kv_cache.h_k_host_kv == nullptr || kv_cache.h_v_host_kv == nullptr) {
        return hipSuccess;
    }
    const std::size_t cell_bytes = kv_cell_bytes(kv_cache.kv_precision);
    auto* hk_b = reinterpret_cast<uint8_t*>(kv_cache.h_k_host_kv);
    auto* hv_b = reinterpret_cast<uint8_t*>(kv_cache.h_v_host_kv);
    const auto* dk_b = reinterpret_cast<const uint8_t*>(kv_cache.d_k_f16);
    const auto* dv_b = reinterpret_cast<const uint8_t*>(kv_cache.d_v_f16);
    const uint32_t ring = kv_cache.vram_ring_capacity;
    uint32_t done = 0U;
    while (done < n_tokens) {
        const uint32_t cur_pos = pos_start + done;
        const uint32_t c_slot = (ring > 0U) ? (cur_pos % ring) : cur_pos;
        const uint32_t span = (ring > 0U)
                                  ? std::min<uint32_t>(n_tokens - done, ring - c_slot)
                                  : (n_tokens - done);
        const std::size_t d_off = static_cast<std::size_t>(c_slot) * cell_bytes;
        const std::size_t h_off = static_cast<std::size_t>(cur_pos) * cell_bytes;
        const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
        XCAL_HIP_RETURN_IF_ERR(d2h_double_buffered(
            hk_b + h_off, dk_b + d_off, bytes,
            kv_cache.h_spill_bounce_pinned, kv_cache.spill_bounce_bytes, stream, opt_ev2, opt_pool));
        XCAL_HIP_RETURN_IF_ERR(d2h_double_buffered(
            hv_b + h_off, dv_b + d_off, bytes,
            kv_cache.h_spill_bounce_pinned, kv_cache.spill_bounce_bytes, stream, opt_ev2, opt_pool));
        done += span;
    }
    return hipSuccess;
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
                               const bf16_t* d_q_gate_bf16,
                               QsaColdKvContext* cold_ctx,
                               int32_t rope_pos_delta) noexcept {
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

    // 2. Q/K RMSNorm + Partial IMRoPE + Append KV Cache (FP16 or Q8_0)
    const bool kv_is_q8 = (kv_cache.kv_precision == KvPrecision::kInt8);
    const uint32_t qkv_items = n_tokens * (kAttnHeadsQ + kAttnHeadsKV);
    const bool llama_f16_q = !kv_is_q8 && (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq);
    if (kv_is_q8) {
        if (qg_is_bf16) {
            k_qsa_qkv_norm_imrope_cache<true, true><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
                d_q_gate_bf16, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
                d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
                false, eps, rope_pos_delta);
        } else {
            k_qsa_qkv_norm_imrope_cache<false, true><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
                qg_ptr, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
                d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
                false, eps, rope_pos_delta);
        }
    } else if (qg_is_bf16) {
        k_qsa_qkv_norm_imrope_cache<true, false><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            d_q_gate_bf16, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
            llama_f16_q, eps, rope_pos_delta);
    } else {
        k_qsa_qkv_norm_imrope_cache<false, false><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            qg_ptr, k_ptr, v_ptr, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            dbg ? dbg->d_q_rot : nullptr, dbg ? dbg->d_k_rot : nullptr,
            llama_f16_q, eps, rope_pos_delta);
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

    // Tier-512K non-pinned host KV mirror (deferred to once-per-layer in macro-batch mode!)
    if ((cold_ctx == nullptr || !cold_ctx->defer_host_kv_mirror) &&
        kv_cache.h_k_host_kv != nullptr && kv_cache.h_v_host_kv != nullptr) {
        hipEvent_t* ev2 = (cold_ctx != nullptr) ? cold_ctx->dma_ev : nullptr;
        XCAL_HIP_RETURN_IF_ERR(qsa_mirror_host_kv_range_gpu(kv_cache, pos_start, n_tokens, stream, ev2));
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
    //    Guard against idx_raw ring wrap overwriting partial first-pool cells [pos_start-rem..pos_start)
    //    when pos_start % 4 != 0 and n_tokens + (pos_start % 4) > idx_raw_ring_capacity!
    const uint32_t raw_cap = kv_cache.idx_raw_ring_capacity;
    const uint32_t pos_mod = pos_start % kIndexerPoolStride;
    const uint32_t first_new_pool = pos_start / kIndexerPoolStride;
    const uint32_t n_real_pools = pos_end / kIndexerPoolStride;
    const uint32_t n_new_pools = n_real_pools - first_new_pool;
    if (dbg != nullptr && dbg->h_num_new_pools != nullptr) {
        *dbg->h_num_new_pools = n_new_pools;
    }
    const bool split_first_pool =
        (raw_cap > 0U) && (pos_mod != 0U) && (n_new_pools > 0U) &&
        ((n_tokens + pos_mod) > raw_cap);
    if (split_first_pool) {
        const uint32_t head_n = kIndexerPoolStride - pos_mod;
        const uint32_t head_elems = head_n * kIndexerDim;
        k_qsa_write_idx_k_raw<<<(head_elems + 255U) / 256U, 256, 0, stream>>>(
            idx_k_ptr, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta, 0U, head_n);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        k_qsa_pool4_norm_imrope<<<1U, 256, 0, stream>>>(
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
            first_new_pool, 1U, raw_cap,
            kv_cache.d_idx_k_pool_f16, dbg ? dbg->d_pool_k_new : nullptr, eps, rope_pos_delta);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const uint32_t rem_n = n_tokens - head_n;
        if (rem_n > 0U) {
            const uint32_t rem_elems = rem_n * kIndexerDim;
            k_qsa_write_idx_k_raw<<<(rem_elems + 255U) / 256U, 256, 0, stream>>>(
                idx_k_ptr, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta, head_n, rem_n);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
        if (n_new_pools > 1U) {
            float* dbg_rem = (dbg != nullptr && dbg->d_pool_k_new != nullptr)
                                 ? (dbg->d_pool_k_new + kIndexerDim) : nullptr;
            k_qsa_pool4_norm_imrope<<<((n_new_pools - 1U) + 7U) / 8U, 256, 0, stream>>>(
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
                first_new_pool + 1U, n_new_pools - 1U, raw_cap,
                kv_cache.d_idx_k_pool_f16, dbg_rem, eps, rope_pos_delta);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    } else {
        const uint32_t raw_elems = n_tokens * kIndexerDim;
        k_qsa_write_idx_k_raw<<<(raw_elems + 255U) / 256U, 256, 0, stream>>>(
            idx_k_ptr, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        if (n_new_pools > 0U) {
            k_qsa_pool4_norm_imrope<<<(n_new_pools + 7U) / 8U, 256, 0, stream>>>(
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
                first_new_pool, n_new_pools, raw_cap,
                kv_cache.d_idx_k_pool_f16, dbg ? dbg->d_pool_k_new : nullptr, eps, rope_pos_delta);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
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
            dbg ? dbg->d_indexer_q : nullptr, eps, rope_pos_delta);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const uint32_t n_pools_pad = QsaPrefillWorkspaceGpu::pad_pools(pos_end);
        const uint32_t dbg_stride = (dbg != nullptr && dbg->score_stride > 0U)
                                        ? dbg->score_stride
                                        : n_pools_pad;
        const uint32_t max_pad = std::max(n_pools_pad, dbg_stride);
        if (max_pad > ws.max_pools_padded ||
            (dbg != nullptr && dbg->score_stride > 0U && dbg->score_stride < n_pools_pad)) {
            return hipErrorInvalidValue;
        }

        const bool prof_det_s4 = (std::getenv("XCAL_PROF_DETAIL") != nullptr);
        double det_idx_ms = 0.0, det_top_ms = 0.0;
        const uint32_t base_q_tile = (ws.idx_score_tile_q > 0U)
                                         ? ws.idx_score_tile_q
                                         : QsaPrefillWorkspaceGpu::score_tile_q_for(ws.max_chunk_tokens);
        const std::size_t total_score_floats =
            static_cast<std::size_t>(base_q_tile) * ws.max_pools_padded;
        const uint32_t dyn_stride = max_pad;  // Always multiple of 64 (16-byte aligned for uint4!)
        uint32_t q_tile = static_cast<uint32_t>(total_score_floats / dyn_stride);
        if (q_tile >= 16U) {
            q_tile &= ~15U;
        }
        q_tile = std::max<uint32_t>(base_q_tile, std::min<uint32_t>(n_tokens, std::max<uint32_t>(16U, q_tile)));
        if (static_cast<std::size_t>(q_tile) * dyn_stride > total_score_floats) {
            q_tile = base_q_tile;
        }
        for (uint32_t q0 = 0U; q0 < n_tokens; q0 += q_tile) {
            const uint32_t tile_n = std::min<uint32_t>(q_tile, n_tokens - q0);
            const dim3 idx_grid((max_pad + 63U) / 64U, (tile_n + 31U) / 32U);
            float* dbg_sc_tile = (dbg != nullptr && dbg->d_indexer_score != nullptr)
                                     ? (dbg->d_indexer_score + static_cast<std::size_t>(q0) * dbg_stride)
                                     : nullptr;
            int32_t* dbg_tk_tile = (dbg != nullptr && dbg->d_indexer_topk != nullptr)
                                       ? (dbg->d_indexer_topk + static_cast<std::size_t>(q0) * kIndexerTopKBlocks)
                                       : nullptr;
            std::chrono::steady_clock::time_point ts0{}, ts1{}, ts2{};
            if (prof_det_s4) { (void)hipStreamSynchronize(stream); ts0 = std::chrono::steady_clock::now(); }
            k_qsa_lightning_indexer_wmma<<<idx_grid, 256, 0, stream>>>(
                ws.d_idx_q_f16 + static_cast<std::size_t>(q0) * kIndexerHeadsQ * kIndexerDim,
                kv_cache.d_idx_k_pool_f16,
                pos_start + q0, tile_n, n_real_pools, max_pad,
                ws.d_idx_scores, dyn_stride,
                dbg_sc_tile, dbg_stride);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            if (prof_det_s4) { (void)hipStreamSynchronize(stream); ts1 = std::chrono::steady_clock::now(); }

            k_qsa_select_top512<<<tile_n, 256, 0, stream>>>(
                ws.d_idx_scores, dyn_stride, pos_start + q0,
                ws.d_top512_pools + static_cast<std::size_t>(q0) * kIndexerTopKBlocks,
                dbg_tk_tile);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            if (prof_det_s4) {
                (void)hipStreamSynchronize(stream);
                ts2 = std::chrono::steady_clock::now();
                det_idx_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                det_top_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
            }
        }
        if (prof_det_s4) {
            static uint64_t s_i_calls = 0;
            static double s_i_idx = 0.0, s_i_top = 0.0;
            s_i_idx += det_idx_ms; s_i_top += det_top_ms;
            if ((++s_i_calls % 280ULL) == 0ULL) {
                std::fprintf(stderr, "[qsa-s4] calls=%llu pos=%u | last280_ms: idx_wmma=%.1f top512=%.1f\n",
                    static_cast<unsigned long long>(s_i_calls), pos_start, s_i_idx, s_i_top);
                s_i_idx = 0.0; s_i_top = 0.0;
            }
        }
    }

    // 5. Wave32 WMMA FlashAttention-2 (head_dim=256, GQA 16:2, 2Q/WG, nbatch_fa=32, np=2) + Sigmoid Gate
    const bool need_cold_host_kv =
        (kv_cache.vram_ring_capacity > 0U && pos_end > kv_cache.vram_ring_capacity);
    const bool use_fa2_2q = (std::getenv("XCAL_FA2_2Q") != nullptr);
    if (!need_cold_host_kv) {
        if (n_tokens >= 64U && !use_fa2_2q) {
            const dim3 fa2_grid(kAttnHeadsKV, (n_tokens + 3U) / 4U);
            if (kv_is_q8) {
                k_qsa_prefill_fa2_w32_q4_regq<false, true><<<fa2_grid, 256, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                k_qsa_prefill_fa2_w32_q4<true, false, false><<<fa2_grid, 256, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            } else {
                k_qsa_prefill_fa2_w32_q4<false, false, false><<<fa2_grid, 256, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            }
        } else {
            const dim3 fa2_grid((n_tokens + 1U) / 2U, kAttnHeadsKV);
            if (kv_is_q8) {
                k_qsa_prefill_fa2_w32<false, false, true><<<fa2_grid, 128, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                k_qsa_prefill_fa2_w32<true, false, false><<<fa2_grid, 128, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            } else {
                k_qsa_prefill_fa2_w32<false, false, false><<<fa2_grid, 128, 0, stream>>>(
                    ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                    ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                    nullptr, nullptr, nullptr, 0U,
                    d_out_attn_gated, dbg ? dbg->d_attn_pregate : nullptr, d_out_bf16_direct);
            }
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    } else {
        // Tier-512K > 32K VRAM ring wrap: gather evicted Top-512 blocks from non-pinned host KV
        // using large aliased cold-KV slab (536 MiB = 68,608 blocks = 307K ctx in 1 pass!),
        // layer-persistent deduplication across macro-batch micro-chunks, 13-thread parallel
        // direct-to-pinned double-buffered H2D DMA, and 4Q/WG Wave32 WMMA FA-2!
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
        std::size_t cold_slab_bytes = std::max(sc_bytes, qg_bytes);
        if (cold_ctx != nullptr && cold_ctx->d_ext_cold_slab != nullptr &&
            cold_ctx->ext_cold_slab_bytes > cold_slab_bytes) {
            d_cold_slab = static_cast<uint8_t*>(cold_ctx->d_ext_cold_slab);
            cold_slab_bytes = cold_ctx->ext_cold_slab_bytes;
        }
        const std::size_t kBlockKvBytes =
            static_cast<std::size_t>(kIndexerPoolStride) * kv_cell_bytes(kv_cache.kv_precision);
        const uint32_t cold_cap_blocks =
            static_cast<uint32_t>(cold_slab_bytes / (2ULL * kBlockKvBytes));
        if (cold_cap_blocks < kIndexerTopKBlocks) {
            return hipErrorOutOfMemory;
        }
        fp16_t* d_cold_k = reinterpret_cast<fp16_t*>(d_cold_slab);
        fp16_t* d_cold_v = reinterpret_cast<fp16_t*>(
            d_cold_slab + static_cast<std::size_t>(cold_cap_blocks) * kBlockKvBytes);

        // Pull Top-512 indices to host via borrowed pinned bounce buffer (reuse scratch to avoid 5+ GiB alloc/zero-fill!)
        std::vector<int32_t> h_top512_local;
        std::vector<int32_t>& h_top512 =
            (cold_ctx != nullptr) ? cold_ctx->h_top512_scratch : h_top512_local;
        h_top512.resize(static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks);
        const bool prof_det_s5 = (std::getenv("XCAL_PROF_DETAIL") != nullptr);
        const auto td2h0 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced(
            h_top512.data(), ws.d_top512_pools, h_top512.size() * sizeof(int32_t), stream));
        const double det_d2h_ms = prof_det_s5
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td2h0).count() : 0.0;

        // Direct-to-pinned 13-thread parallel gather + 2+2 MiB double-buffered async H2D!
        auto upload_cold_blocks_async = [&](uint32_t base_slot,
                                            const std::vector<uint32_t>& pools) -> hipError_t {
            const uint32_t n_new = static_cast<uint32_t>(pools.size());
            if (n_new == 0U) return hipSuccess;
            CpuThreadPool* pool = (cold_ctx != nullptr) ? cold_ctx->cpu_pool : nullptr;
            hipEvent_t* ev2 = (cold_ctx != nullptr) ? cold_ctx->dma_ev : nullptr;
            const bool can_db = (kv_cache.h_spill_bounce_pinned != nullptr &&
                                 kv_cache.spill_bounce_bytes >= (2ULL * kBlockKvBytes) &&
                                 ev2 != nullptr && ev2[0] != nullptr && ev2[1] != nullptr);
            const auto* hk_host_b = reinterpret_cast<const uint8_t*>(kv_cache.h_k_host_kv);
            const auto* hv_host_b = reinterpret_cast<const uint8_t*>(kv_cache.h_v_host_kv);
            auto* dk_cold_b = reinterpret_cast<uint8_t*>(d_cold_k);
            auto* dv_cold_b = reinterpret_cast<uint8_t*>(d_cold_v);
            if (!can_db) {
                std::vector<uint8_t> tmp_k(static_cast<std::size_t>(n_new) * kBlockKvBytes);
                std::vector<uint8_t> tmp_v(static_cast<std::size_t>(n_new) * kBlockKvBytes);
                for (uint32_t i = 0; i < n_new; ++i) {
                    const std::size_t so = static_cast<std::size_t>(pools[i]) * kBlockKvBytes;
                    const std::size_t doff = static_cast<std::size_t>(i) * kBlockKvBytes;
                    std::memcpy(tmp_k.data() + doff, hk_host_b + so, kBlockKvBytes);
                    std::memcpy(tmp_v.data() + doff, hv_host_b + so, kBlockKvBytes);
                }
                const std::size_t dst_b = static_cast<std::size_t>(base_slot) * kBlockKvBytes;
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                    dk_cold_b + dst_b, tmp_k.data(), static_cast<std::size_t>(n_new) * kBlockKvBytes, stream));
                return copy_h2d_bounced(
                    dv_cold_b + dst_b, tmp_v.data(), static_cast<std::size_t>(n_new) * kBlockKvBytes, stream);
            }

            const std::size_t half_bytes = kv_cache.spill_bounce_bytes / 2ULL;
            const uint32_t blk_per_slot = static_cast<uint32_t>(half_bytes / kBlockKvBytes);
            auto* pin0 = static_cast<uint8_t*>(kv_cache.h_spill_bounce_pinned);
            uint8_t* pins[2] = {pin0, pin0 + half_bytes};
            bool in_flight[2] = {false, false};
            uint32_t ping = 0U;

            auto stream_plane = [&](uint8_t* d_dst_base, const uint8_t* h_src_base) -> hipError_t {
                uint32_t off = 0U;
                while (off < n_new) {
                    const uint32_t cnt = std::min<uint32_t>(blk_per_slot, n_new - off);
                    const uint32_t slot = ping & 1U;
                    if (in_flight[slot]) {
                        XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev2[slot]));
                        in_flight[slot] = false;
                    }
                    if (pool != nullptr && pool->is_running() && cnt >= 32U) {
                        ColdGatherCtx gctx{pins[slot], h_src_base, pools.data() + off, cnt, kBlockKvBytes};
                        pool->run_custom(cold_gather_worker, &gctx);
                    } else {
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const std::size_t so = static_cast<std::size_t>(pools[off + i]) * kBlockKvBytes;
                            std::memcpy(pins[slot] + static_cast<std::size_t>(i) * kBlockKvBytes,
                                        h_src_base + so, kBlockKvBytes);
                        }
                    }
                    const std::size_t dst_b = static_cast<std::size_t>(base_slot + off) * kBlockKvBytes;
                    XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                        d_dst_base + dst_b, pins[slot],
                        static_cast<std::size_t>(cnt) * kBlockKvBytes,
                        hipMemcpyHostToDevice, stream));
                    XCAL_HIP_RETURN_IF_ERR(hipEventRecord(ev2[slot], stream));
                    in_flight[slot] = true;
                    off += cnt;
                    ++ping;
                }
                return hipSuccess;
            };

            XCAL_HIP_RETURN_IF_ERR(stream_plane(dk_cold_b, hk_host_b));
            XCAL_HIP_RETURN_IF_ERR(stream_plane(dv_cold_b, hv_host_b));
            for (uint32_t s = 0; s < 2U; ++s) {
                if (in_flight[s]) {
                    XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev2[s]));
                }
            }
            return hipSuccess;
        };

        auto launch_cold_fa2 = [&](uint32_t q_beg, uint32_t sub_n) -> hipError_t {
            const fp16_t* q_sub = ws.d_q_scaled_f16 + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            const float* g_sub = ws.d_gate_f32 + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            const int32_t* tk_sub = ws.d_top512_pools + static_cast<std::size_t>(q_beg) * kIndexerTopKBlocks;
            float* out_sub = d_out_attn_gated + static_cast<std::size_t>(q_beg) * kAttnOutWidth;
            float* dbg_sub = (dbg && dbg->d_attn_pregate)
                                 ? (dbg->d_attn_pregate + static_cast<std::size_t>(q_beg) * kAttnOutWidth)
                                 : nullptr;
            bf16_t* bf16_sub = d_out_bf16_direct
                                   ? (d_out_bf16_direct + static_cast<std::size_t>(q_beg) * kAttnOutWidth)
                                   : nullptr;
            if (sub_n >= 64U && !use_fa2_2q) {
                const dim3 fa2_grid(kAttnHeadsKV, (sub_n + 3U) / 4U);
                if (kv_is_q8) {
                    k_qsa_prefill_fa2_w32_q4_regq<true, true><<<fa2_grid, 256, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                    k_qsa_prefill_fa2_w32_q4<true, true, false><<<fa2_grid, 256, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                } else {
                    k_qsa_prefill_fa2_w32_q4<false, true, false><<<fa2_grid, 256, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                }
            } else {
                const dim3 fa2_grid((sub_n + 1U) / 2U, kAttnHeadsKV);
                if (kv_is_q8) {
                    k_qsa_prefill_fa2_w32<false, true, true><<<fa2_grid, 128, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
                    k_qsa_prefill_fa2_w32<true, true, false><<<fa2_grid, 128, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                } else {
                    k_qsa_prefill_fa2_w32<false, true, false><<<fa2_grid, 128, 0, stream>>>(
                        q_sub, g_sub, kv_cache.d_k_f16, kv_cache.d_v_f16,
                        tk_sub, pos_start + q_beg, sub_n, kv_cache.vram_ring_capacity,
                        d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                        out_sub, dbg_sub, bf16_sub);
                }
            }
            return hipGetLastError();
        };

        const bool prof_qsa = (std::getenv("XCAL_PROF_PREFILL") != nullptr);
        const auto t_cold0 = (prof_qsa || prof_det_s5) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t prof_new_uploaded = 0U;
        uint32_t prof_subbatches = 0U;

        bool did_persistent_fast = false;
        if (cold_ctx != nullptr && cold_ctx->persistent_layer_mode) {
            if (cold_ctx->pool_to_slot.size() < evict_pool_end) {
                cold_ctx->pool_to_slot.resize(evict_pool_end, -1);
            }
            int32_t* p2s = cold_ctx->pool_to_slot.data();
            auto& new_pools = cold_ctx->new_pools_scratch;
            new_pools.clear();
            const int32_t* top_ptr = h_top512.data();
            const std::size_t top_cnt = h_top512.size();
            const uint32_t ep_lim = evict_pool_end;
            for (std::size_t i = 0; i < top_cnt; ++i) {
                const uint32_t b = static_cast<uint32_t>(top_ptr[i]);
                if (b < ep_lim && p2s[b] == -1) {
                    p2s[b] = -2;
                    new_pools.push_back(b);
                }
            }
            if (new_pools.size() > 1U) {
                std::sort(new_pools.begin(), new_pools.end());
            }
            if (cold_ctx->n_staged + new_pools.size() <= cold_cap_blocks) {
                const auto td1 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t base_slot = cold_ctx->n_staged;
                for (uint32_t i = 0; i < static_cast<uint32_t>(new_pools.size()); ++i) {
                    p2s[new_pools[i]] = static_cast<int32_t>(base_slot + i);
                }
                if (!new_pools.empty()) {
                    XCAL_HIP_RETURN_IF_ERR(upload_cold_blocks_async(base_slot, new_pools));
                    cold_ctx->n_staged += static_cast<uint32_t>(new_pools.size());
                    prof_new_uploaded = static_cast<uint32_t>(new_pools.size());
                }
                const auto td2 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (cold_ctx->n_staged > 0U && cold_ctx->p2s_synced_staged != cold_ctx->n_staged) {
                    XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                        ws.d_pool_to_cold_slot, p2s,
                        static_cast<std::size_t>(evict_pool_end) * sizeof(int32_t), stream));
                    cold_ctx->p2s_synced_staged = cold_ctx->n_staged;
                }
                const auto td3 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                XCAL_HIP_RETURN_IF_ERR(launch_cold_fa2(0U, n_tokens));
                if (prof_det_s5) {
                    (void)hipStreamSynchronize(stream);
                    const auto td4 = std::chrono::steady_clock::now();
                    static uint64_t s_c = 0;
                    static double a_d2h=0, a_sc=0, a_up=0, a_p2s=0, a_fa2=0;
                    static uint64_t a_new=0;
                    a_d2h += det_d2h_ms;
                    a_sc += std::chrono::duration<double, std::milli>(td1 - t_cold0).count();
                    a_up += std::chrono::duration<double, std::milli>(td2 - td1).count();
                    a_p2s += std::chrono::duration<double, std::milli>(td3 - td2).count();
                    a_fa2 += std::chrono::duration<double, std::milli>(td4 - td3).count();
                    a_new += prof_new_uploaded;
                    if ((++s_c % 280ULL) == 0ULL) {
                        std::fprintf(stderr,
                            "[qsa-s5] calls=%llu pos=%u | last280_ms: d2h=%.1f scan=%.1f up=%.1f p2s=%.1f fa2=%.1f new_blks=%llu\n",
                            static_cast<unsigned long long>(s_c), pos_start,
                            a_d2h, a_sc, a_up, a_p2s, a_fa2, static_cast<unsigned long long>(a_new));
                        a_d2h=a_sc=a_up=a_p2s=a_fa2=0; a_new=0;
                    }
                }
                prof_subbatches = 1U;
                did_persistent_fast = true;
            } else {
                cold_ctx->reset_layer(evict_pool_end);
            }
        }

        if (!did_persistent_fast) {
            std::vector<int32_t> pool_to_slot(evict_pool_end, -1);
            std::vector<uint32_t> staged_pools;
            staged_pools.reserve(std::min<uint32_t>(cold_cap_blocks, evict_pool_end));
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

                if (!staged_pools.empty()) {
                    std::sort(staged_pools.begin(), staged_pools.end());
                    for (uint32_t i = 0; i < static_cast<uint32_t>(staged_pools.size()); ++i) {
                        pool_to_slot[staged_pools[i]] = static_cast<int32_t>(i);
                    }
                    XCAL_HIP_RETURN_IF_ERR(upload_cold_blocks_async(0U, staged_pools));
                    XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced(
                        ws.d_pool_to_cold_slot, pool_to_slot.data(),
                        static_cast<std::size_t>(evict_pool_end) * sizeof(int32_t), stream));
                    prof_new_uploaded += static_cast<uint32_t>(staged_pools.size());
                }
                XCAL_HIP_RETURN_IF_ERR(launch_cold_fa2(q_beg, q_end - q_beg));
                ++prof_subbatches;
                q_beg = q_end;
            }
            if (cold_ctx != nullptr && cold_ctx->persistent_layer_mode && prof_subbatches == 1U) {
                cold_ctx->pool_to_slot.swap(pool_to_slot);
                cold_ctx->n_staged = static_cast<uint32_t>(staged_pools.size());
            }
        }
        if (prof_qsa) {
            static uint64_t s_qsa_cold_calls = 0;
            if ((s_qsa_cold_calls++ % 10ULL) == 0ULL) {
                (void)hipStreamSynchronize(stream);
                const double dt_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_cold0).count();
                std::fprintf(stderr,
                    "[qsa-cold-v2] pos=%u n=%u evict_pools=%u cap=%u sub=%u new_up=%u total_staged=%u total=%.2fms\n",
                    pos_start, n_tokens, evict_pool_end, cold_cap_blocks, prof_subbatches,
                    prof_new_uploaded, (cold_ctx ? cold_ctx->n_staged : prof_new_uploaded), dt_ms);
            }
        }
    }

    // 6. Optional output projection W_o [4096 -> 2048]
    if (d_out_attn_output != nullptr) {
        if (weights.w_out_bf16 == nullptr || d_out_bf16_direct != nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(launch_qsa_bf16_proj(
            weights.w_out_bf16, kHiddenDim, kAttnOutWidth,
            d_out_attn_gated, n_tokens, use_dense_f16, d_out_attn_output, stream));
    }

    return hipSuccess;
}

hipError_t qsa_prefill_indexer_dedup_stage_gpu(uint32_t pos_start,
                                               uint32_t n_tokens,
                                               const QsaPrefillWeightsGpu& weights,
                                               QsaKvCacheGpu& kv_cache,
                                               QsaPrefillWorkspaceGpu& ws,
                                               const float* d_idx_k_raw,
                                               const float* d_idx_q_raw,
                                               const int32_t* d_inp_pos_4d,
                                               float eps,
                                               hipStream_t stream,
                                               QsaColdKvContext& cold_ctx,
                                               int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    const uint32_t pos_end = pos_start + n_tokens;
    if (d_idx_k_raw == nullptr || d_idx_q_raw == nullptr ||
        weights.w_idx_k_norm_f32 == nullptr || weights.w_idx_q_norm_f32 == nullptr ||
        cold_ctx.d_ext_cold_slab == nullptr || ws.d_pool_to_cold_slot == nullptr ||
        kv_cache.vram_ring_capacity == 0U || pos_end <= kv_cache.vram_ring_capacity) {
        return hipErrorInvalidValue;
    }

    const uint32_t raw_cap = kv_cache.idx_raw_ring_capacity;
    const uint32_t pos_mod = pos_start % kIndexerPoolStride;
    const uint32_t first_new_pool = pos_start / kIndexerPoolStride;
    const uint32_t n_real_pools = pos_end / kIndexerPoolStride;
    const uint32_t n_new_pools = n_real_pools - first_new_pool;
    const bool split_first_pool =
        (raw_cap > 0U) && (pos_mod != 0U) && (n_new_pools > 0U) &&
        ((n_tokens + pos_mod) > raw_cap);
    if (split_first_pool) {
        const uint32_t head_n = kIndexerPoolStride - pos_mod;
        const uint32_t head_elems = head_n * kIndexerDim;
        k_qsa_write_idx_k_raw<<<(head_elems + 255U) / 256U, 256, 0, stream>>>(
            d_idx_k_raw, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta, 0U, head_n);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        k_qsa_pool4_norm_imrope<<<1U, 256, 0, stream>>>(
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
            first_new_pool, 1U, raw_cap,
            kv_cache.d_idx_k_pool_f16, nullptr, eps, rope_pos_delta);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const uint32_t rem_n = n_tokens - head_n;
        if (rem_n > 0U) {
            const uint32_t rem_elems = rem_n * kIndexerDim;
            k_qsa_write_idx_k_raw<<<(rem_elems + 255U) / 256U, 256, 0, stream>>>(
                d_idx_k_raw, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta, head_n, rem_n);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
        if (n_new_pools > 1U) {
            k_qsa_pool4_norm_imrope<<<((n_new_pools - 1U) + 7U) / 8U, 256, 0, stream>>>(
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
                first_new_pool + 1U, n_new_pools - 1U, raw_cap,
                kv_cache.d_idx_k_pool_f16, nullptr, eps, rope_pos_delta);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    } else {
        const uint32_t raw_elems = n_tokens * kIndexerDim;
        k_qsa_write_idx_k_raw<<<(raw_elems + 255U) / 256U, 256, 0, stream>>>(
            d_idx_k_raw, d_inp_pos_4d, pos_start, n_tokens, raw_cap,
            kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, rope_pos_delta);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        if (n_new_pools > 0U) {
            k_qsa_pool4_norm_imrope<<<(n_new_pools + 7U) / 8U, 256, 0, stream>>>(
                kv_cache.d_idx_k_raw_f16, kv_cache.d_cell_pos_4d, weights.w_idx_k_norm_f32,
                first_new_pool, n_new_pools, raw_cap,
                kv_cache.d_idx_k_pool_f16, nullptr, eps, rope_pos_delta);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    }

    const uint32_t idx_q_items = n_tokens * kIndexerHeadsQ;
    k_qsa_idx_q_norm_imrope<<<(idx_q_items + 7U) / 8U, 256, 0, stream>>>(
        d_idx_q_raw, weights.w_idx_q_norm_f32, d_inp_pos_4d,
        pos_start, n_tokens, ws.d_idx_q_f16, nullptr, eps, rope_pos_delta);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const uint32_t n_pools_pad = QsaPrefillWorkspaceGpu::pad_pools(pos_end);
    if (n_pools_pad > ws.max_pools_padded) {
        return hipErrorInvalidValue;
    }

    const bool prof_det_s4 = (std::getenv("XCAL_PROF_DETAIL") != nullptr);
    double det_idx_ms = 0.0, det_top_ms = 0.0;
    const uint32_t base_q_tile = (ws.idx_score_tile_q > 0U)
                                     ? ws.idx_score_tile_q
                                     : QsaPrefillWorkspaceGpu::score_tile_q_for(ws.max_chunk_tokens);
    const std::size_t total_score_floats =
        static_cast<std::size_t>(base_q_tile) * ws.max_pools_padded;
    const uint32_t dyn_stride = n_pools_pad;
    uint32_t q_tile = static_cast<uint32_t>(total_score_floats / dyn_stride);
    if (q_tile >= 16U) {
        q_tile &= ~15U;
    }
    q_tile = std::max<uint32_t>(base_q_tile, std::min<uint32_t>(n_tokens, std::max<uint32_t>(16U, q_tile)));
    if (static_cast<std::size_t>(q_tile) * dyn_stride > total_score_floats) {
        q_tile = base_q_tile;
    }
    for (uint32_t q0 = 0U; q0 < n_tokens; q0 += q_tile) {
        const uint32_t tile_n = std::min<uint32_t>(q_tile, n_tokens - q0);
        const dim3 idx_grid((dyn_stride + 63U) / 64U, (tile_n + 31U) / 32U);
        std::chrono::steady_clock::time_point ts0{}, ts1{}, ts2{};
        if (prof_det_s4) { (void)hipStreamSynchronize(stream); ts0 = std::chrono::steady_clock::now(); }
        k_qsa_lightning_indexer_wmma<<<idx_grid, 256, 0, stream>>>(
            ws.d_idx_q_f16 + static_cast<std::size_t>(q0) * kIndexerHeadsQ * kIndexerDim,
            kv_cache.d_idx_k_pool_f16,
            pos_start + q0, tile_n, n_real_pools, dyn_stride,
            ws.d_idx_scores, dyn_stride, nullptr, dyn_stride);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        if (prof_det_s4) { (void)hipStreamSynchronize(stream); ts1 = std::chrono::steady_clock::now(); }

        k_qsa_select_top512<<<tile_n, 256, 0, stream>>>(
            ws.d_idx_scores, dyn_stride, pos_start + q0,
            ws.d_top512_pools + static_cast<std::size_t>(q0) * kIndexerTopKBlocks, nullptr);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        if (prof_det_s4) {
            (void)hipStreamSynchronize(stream);
            ts2 = std::chrono::steady_clock::now();
            det_idx_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            det_top_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        }
    }
    if (prof_det_s4) {
        static uint64_t s_i_calls = 0;
        static double s_i_idx = 0.0, s_i_top = 0.0;
        s_i_idx += det_idx_ms; s_i_top += det_top_ms;
        if ((++s_i_calls % 280ULL) == 0ULL) {
            std::fprintf(stderr, "[qsa-s4] calls=%llu pos=%u | last280_ms: idx_wmma=%.1f top512=%.1f\n",
                static_cast<unsigned long long>(s_i_calls), pos_start, s_i_idx, s_i_top);
            s_i_idx = 0.0; s_i_top = 0.0;
        }
    }

    const uint32_t evict_cutoff = pos_end - kv_cache.vram_ring_capacity;
    const uint32_t evict_pool_end = (evict_cutoff + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    const std::size_t kBlockKvBytes =
        static_cast<std::size_t>(kIndexerPoolStride) * kv_cell_bytes(kv_cache.kv_precision);
    const uint32_t cold_cap_blocks =
        static_cast<uint32_t>(cold_ctx.ext_cold_slab_bytes / (2ULL * kBlockKvBytes));
    if (cold_cap_blocks < kIndexerTopKBlocks) {
        return hipErrorOutOfMemory;
    }

    if (!cold_ctx.gpu_p2s_ready) {
        const uint32_t init_pools = std::min<uint32_t>(
            ws.max_pools_padded, std::max<uint32_t>(cold_ctx.layer_max_evict_pools, evict_pool_end));
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
            ws.d_pool_to_cold_slot, 0xff,
            static_cast<std::size_t>(init_pools) * sizeof(int32_t), stream));
        cold_ctx.gpu_p2s_ready = true;
    }

    auto* d_new_count = reinterpret_cast<uint32_t*>(ws.d_idx_scores);
    uint32_t* d_new_pools = d_new_count + 1U;
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_new_count, 0, sizeof(uint32_t), stream));
    const uint32_t total_entries = n_tokens * kIndexerTopKBlocks;
    const uint32_t max_new_cap = (cold_cap_blocks > cold_ctx.n_staged)
                                     ? (cold_cap_blocks - cold_ctx.n_staged) : 0U;
    const uint32_t dedup_grid = std::min<uint32_t>(240U, (total_entries + 255U) / 256U);
    k_qsa_dedup_cold_pools<<<dedup_grid, 256, 0, stream>>>(
        ws.d_top512_pools, total_entries, evict_pool_end,
        cold_ctx.n_staged, max_new_cap,
        ws.d_pool_to_cold_slot, d_new_count, d_new_pools);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (cold_ctx.ev_dedup_ready != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipEventRecord(cold_ctx.ev_dedup_ready, stream));
    }
    return hipSuccess;
}

hipError_t qsa_prefill_qkv_norm_stage_gpu(uint32_t pos_start,
                                          uint32_t n_tokens,
                                          const QsaPrefillWeightsGpu& weights,
                                          QsaKvCacheGpu& kv_cache,
                                          QsaPrefillWorkspaceGpu& ws,
                                          const float* d_q_gate_full,
                                          const bf16_t* d_q_gate_bf16,
                                          const float* d_k_raw,
                                          const float* d_v_raw,
                                          const int32_t* d_inp_pos_4d,
                                          QsaFa2AccumMode accum_mode,
                                          float eps,
                                          hipStream_t stream,
                                          int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    const bool kv_is_q8 = (kv_cache.kv_precision == KvPrecision::kInt8);
    const bool qg_is_bf16 = (d_q_gate_bf16 != nullptr && d_q_gate_full == nullptr);
    const uint32_t qkv_items = n_tokens * (kAttnHeadsQ + kAttnHeadsKV);
    const bool llama_f16_q = !kv_is_q8 && (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq);
    if (kv_is_q8) {
        if (qg_is_bf16) {
            k_qsa_qkv_norm_imrope_cache<true, true><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
                d_q_gate_bf16, d_k_raw, d_v_raw, weights.w_q_norm_f32, weights.w_k_norm_f32,
                d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                nullptr, nullptr, false, eps, rope_pos_delta);
        } else {
            k_qsa_qkv_norm_imrope_cache<false, true><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
                d_q_gate_full, d_k_raw, d_v_raw, weights.w_q_norm_f32, weights.w_k_norm_f32,
                d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                nullptr, nullptr, false, eps, rope_pos_delta);
        }
    } else if (qg_is_bf16) {
        k_qsa_qkv_norm_imrope_cache<true, false><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            d_q_gate_bf16, d_k_raw, d_v_raw, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            nullptr, nullptr, llama_f16_q, eps, rope_pos_delta);
    } else {
        k_qsa_qkv_norm_imrope_cache<false, false><<<(qkv_items + 7U) / 8U, 256, 0, stream>>>(
            d_q_gate_full, d_k_raw, d_v_raw, weights.w_q_norm_f32, weights.w_k_norm_f32,
            d_inp_pos_4d, pos_start, n_tokens, kv_cache.vram_ring_capacity,
            ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
            nullptr, nullptr, llama_f16_q, eps, rope_pos_delta);
    }
    return hipGetLastError();
}

hipError_t qsa_prefill_cold_stage_and_fa2_gpu(uint32_t pos_start,
                                              uint32_t n_tokens,
                                              QsaKvCacheGpu& kv_cache,
                                              QsaPrefillWorkspaceGpu& ws,
                                              float* d_out_attn_gated,
                                              bf16_t* d_out_bf16_direct,
                                              QsaFa2AccumMode accum_mode,
                                              hipStream_t stream,
                                              QsaColdKvContext& cold_ctx) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    const uint32_t pos_end = pos_start + n_tokens;
    const uint32_t evict_cutoff = pos_end - kv_cache.vram_ring_capacity;
    const std::size_t kBlockKvBytes =
        static_cast<std::size_t>(kIndexerPoolStride) * kv_cell_bytes(kv_cache.kv_precision);
    if (kv_cache.h_k_host_kv == nullptr || kv_cache.h_v_host_kv == nullptr ||
        kv_cache.h_spill_bounce_pinned == nullptr ||
        kv_cache.spill_bounce_bytes < (2ULL * kBlockKvBytes) ||
        cold_ctx.d_ext_cold_slab == nullptr ||
        cold_ctx.dma_ev[0] == nullptr || cold_ctx.dma_ev[1] == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t cold_cap_blocks =
        static_cast<uint32_t>(cold_ctx.ext_cold_slab_bytes / (2ULL * kBlockKvBytes));
    if (cold_cap_blocks == 0U) {
        return hipErrorInvalidValue;
    }
    auto* d_cold_slab = static_cast<uint8_t*>(cold_ctx.d_ext_cold_slab);
    fp16_t* d_cold_k = reinterpret_cast<fp16_t*>(d_cold_slab);
    fp16_t* d_cold_v = reinterpret_cast<fp16_t*>(
        d_cold_slab + static_cast<std::size_t>(cold_cap_blocks) * kBlockKvBytes);

    const bool kv_is_q8 = (kv_cache.kv_precision == KvPrecision::kInt8);
    const bool use_fa2_2q = (std::getenv("XCAL_FA2_2Q") != nullptr);
    const bool prof_det_s5 = (std::getenv("XCAL_PROF_DETAIL") != nullptr);
    const auto td0 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const hipStream_t dma_st = (cold_ctx.stream_cold_dma != nullptr) ? cold_ctx.stream_cold_dma : stream;
    if (dma_st != stream && cold_ctx.ev_dedup_ready != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipStreamWaitEvent(dma_st, cold_ctx.ev_dedup_ready, 0));
    }

    auto* d_new_count = reinterpret_cast<const uint32_t*>(ws.d_idx_scores);
    const uint32_t max_new_cap = (cold_cap_blocks > cold_ctx.n_staged)
                                     ? (cold_cap_blocks - cold_ctx.n_staged) : 0U;
    const uint32_t bounce_u32_cap = static_cast<uint32_t>(kv_cache.spill_bounce_bytes / sizeof(uint32_t));
    const uint32_t head_u32 = std::min<uint32_t>(8192U, std::min<uint32_t>(max_new_cap + 1U, bounce_u32_cap));
    XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
        kv_cache.h_spill_bounce_pinned, d_new_count,
        static_cast<std::size_t>(head_u32) * sizeof(uint32_t),
        hipMemcpyDeviceToHost, dma_st));
    XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(dma_st));
    const auto td1 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const auto* h_u32 = reinterpret_cast<const uint32_t*>(kv_cache.h_spill_bounce_pinned);
    const uint32_t new_cnt = h_u32[0];
    if (new_cnt > max_new_cap) {
        cold_ctx.gpu_p2s_ready = false;
        cold_ctx.n_staged = 0U;
        cold_ctx.p2s_synced_staged = 0U;
        std::fill(cold_ctx.pool_to_slot.begin(), cold_ctx.pool_to_slot.end(), -1);
        return hipErrorOutOfMemory;
    }

    const uint32_t base_slot = cold_ctx.n_staged;
    if (new_cnt > 0U) {
        auto& new_pools = cold_ctx.new_pools_scratch;
        new_pools.resize(new_cnt);
        const uint32_t inline_cnt = std::min<uint32_t>(new_cnt, head_u32 - 1U);
        if (inline_cnt > 0U) {
            std::memcpy(new_pools.data(), h_u32 + 1U, static_cast<std::size_t>(inline_cnt) * sizeof(uint32_t));
        }
        uint32_t copied = inline_cnt;
        while (copied < new_cnt) {
            const uint32_t step = std::min<uint32_t>(new_cnt - copied, bounce_u32_cap);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                kv_cache.h_spill_bounce_pinned, d_new_count + 1U + copied,
                static_cast<std::size_t>(step) * sizeof(uint32_t),
                hipMemcpyDeviceToHost, dma_st));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(dma_st));
            std::memcpy(new_pools.data() + copied, kv_cache.h_spill_bounce_pinned,
                        static_cast<std::size_t>(step) * sizeof(uint32_t));
            copied += step;
        }

        // Double-buffered 14-core direct-to-pinned gather + async H2D on dma_st (overlapped with K/V/Q_gate!)
        const std::size_t half_bytes = kv_cache.spill_bounce_bytes / 2ULL;
        const uint32_t blk_per_slot = static_cast<uint32_t>(half_bytes / kBlockKvBytes);
        auto* pin0 = static_cast<uint8_t*>(kv_cache.h_spill_bounce_pinned);
        uint8_t* pins[2] = {pin0, pin0 + half_bytes};
        bool in_flight[2] = {false, false};
        uint32_t ping = 0U;
        CpuThreadPool* pool = cold_ctx.cpu_pool;
        hipEvent_t* ev2 = cold_ctx.dma_ev;

        auto stream_plane = [&](uint8_t* d_dst_base, const uint8_t* h_src_base) -> hipError_t {
            uint32_t off = 0U;
            while (off < new_cnt) {
                const uint32_t cnt = std::min<uint32_t>(blk_per_slot, new_cnt - off);
                const uint32_t slot = ping & 1U;
                if (in_flight[slot]) {
                    XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev2[slot]));
                    in_flight[slot] = false;
                }
                if (pool != nullptr && pool->is_running() && cnt >= 32U) {
                    ColdGatherCtx gctx{pins[slot], h_src_base, new_pools.data() + off, cnt, kBlockKvBytes};
                    pool->run_custom(cold_gather_worker, &gctx);
                } else {
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const std::size_t so = static_cast<std::size_t>(new_pools[off + i]) * kBlockKvBytes;
                        std::memcpy(pins[slot] + static_cast<std::size_t>(i) * kBlockKvBytes,
                                    h_src_base + so, kBlockKvBytes);
                    }
                }
                const std::size_t dst_b = static_cast<std::size_t>(base_slot + off) * kBlockKvBytes;
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_dst_base + dst_b, pins[slot],
                    static_cast<std::size_t>(cnt) * kBlockKvBytes,
                    hipMemcpyHostToDevice, dma_st));
                XCAL_HIP_RETURN_IF_ERR(hipEventRecord(ev2[slot], dma_st));
                in_flight[slot] = true;
                off += cnt;
                ++ping;
            }
            return hipSuccess;
        };

        XCAL_HIP_RETURN_IF_ERR(stream_plane(
            reinterpret_cast<uint8_t*>(d_cold_k), reinterpret_cast<const uint8_t*>(kv_cache.h_k_host_kv)));
        XCAL_HIP_RETURN_IF_ERR(stream_plane(
            reinterpret_cast<uint8_t*>(d_cold_v), reinterpret_cast<const uint8_t*>(kv_cache.h_v_host_kv)));
        if (dma_st != stream && cold_ctx.ev_cold_ready != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipEventRecord(cold_ctx.ev_cold_ready, dma_st));
        }
        for (uint32_t s = 0; s < 2U; ++s) {
            if (in_flight[s]) {
                XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev2[s]));
            }
        }
        cold_ctx.n_staged += new_cnt;
        if (dma_st != stream && cold_ctx.ev_cold_ready != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipStreamWaitEvent(stream, cold_ctx.ev_cold_ready, 0));
        }
    }
    const auto td2 = prof_det_s5 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (n_tokens >= 64U && !use_fa2_2q) {
        const dim3 fa2_grid(kAttnHeadsKV, (n_tokens + 3U) / 4U);
        if (kv_is_q8) {
            k_qsa_prefill_fa2_w32_q4_regq<true, true><<<fa2_grid, 256, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
            k_qsa_prefill_fa2_w32_q4<true, true, false><<<fa2_grid, 256, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        } else {
            k_qsa_prefill_fa2_w32_q4<false, true, false><<<fa2_grid, 256, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        }
    } else {
        const dim3 fa2_grid((n_tokens + 1U) / 2U, kAttnHeadsKV);
        if (kv_is_q8) {
            k_qsa_prefill_fa2_w32<false, true, true><<<fa2_grid, 128, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        } else if (accum_mode == QsaFa2AccumMode::kLlamaCppF16Vkq) {
            k_qsa_prefill_fa2_w32<true, true, false><<<fa2_grid, 128, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        } else {
            k_qsa_prefill_fa2_w32<false, true, false><<<fa2_grid, 128, 0, stream>>>(
                ws.d_q_scaled_f16, ws.d_gate_f32, kv_cache.d_k_f16, kv_cache.d_v_f16,
                ws.d_top512_pools, pos_start, n_tokens, kv_cache.vram_ring_capacity,
                d_cold_k, d_cold_v, ws.d_pool_to_cold_slot, evict_cutoff,
                d_out_attn_gated, nullptr, d_out_bf16_direct);
        }
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (prof_det_s5) {
        (void)hipStreamSynchronize(stream);
        const auto td3 = std::chrono::steady_clock::now();
        static uint64_t s_c = 0;
        static double a_d2h = 0, a_up = 0, a_fa2 = 0;
        static uint64_t a_new = 0;
        a_d2h += std::chrono::duration<double, std::milli>(td1 - td0).count();
        a_up += std::chrono::duration<double, std::milli>(td2 - td1).count();
        a_fa2 += std::chrono::duration<double, std::milli>(td3 - td2).count();
        a_new += new_cnt;
        if ((++s_c % 280ULL) == 0ULL) {
            std::fprintf(stderr,
                "[qsa-s5-ovl] calls=%llu pos=%u | last280_ms: wait_d2h=%.1f up=%.1f fa2=%.1f new_blks=%llu\n",
                static_cast<unsigned long long>(s_c), pos_start,
                a_d2h, a_up, a_fa2, static_cast<unsigned long long>(a_new));
            a_d2h = a_up = a_fa2 = 0;
            a_new = 0;
        }
    }
    return hipSuccess;
}

}  // namespace xcal
