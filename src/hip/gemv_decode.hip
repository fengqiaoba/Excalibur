#include "xcal/hip_ops.hpp"
#include "src/hip/gemv_kernels.cuh"

#include <algorithm>

namespace xcal {

namespace {

using namespace hip_detail;

// ABBA-selected production Wave32 parameters (empirically locked via tools/kernel_iter.py:
// Arm 1 `w256_r1_grid` achieved cand_p90 < base_p10 robust win across Q8_0S & BF16 shapes!)
inline constexpr int kWinQ8Threads = 256;
inline constexpr int kWinQ8MinWaves = 4;
inline constexpr int kWinQ8RowsPerWave = 1;
inline constexpr bool kWinQ8ContigSlab = false;
inline constexpr uint32_t kWinQ8SlabWgs = 240U;

inline constexpr int kWinBf16Threads = 256;
inline constexpr int kWinBf16MinWaves = 4;
inline constexpr int kWinBf16RowsPerWave = 1;
inline constexpr bool kWinBf16ContigSlab = false;
inline constexpr uint32_t kWinBf16SlabWgs = 240U;

// ----------------------------------------------------------------------------
// 1. Activation Quantization Kernel (FP32 -> Q8 signed int8 + FP16-rounded scale)
//    Grid: (ceil(total_blocks / 8)), Block: 256 threads (8 Waves = 8 Q8 blocks/WG)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_quantize_act_q8(
    const float* __restrict__ x_f32,
    uint32_t total_blocks,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t blk = blockIdx.x * 8U + wave_id;
    if (blk >= total_blocks) {
        return;
    }

    const std::size_t elem_idx = static_cast<std::size_t>(blk) * 32U + lane;
    int8_t q = 0;
    float d = 0.0f;
    wave32_quantize_q8_lane(x_f32[elem_idx], q, d);
    out_qs[elem_idx] = q;
    if (lane == 0U) {
        out_d[blk] = d;
    }
#else
    (void)x_f32; (void)total_blocks; (void)out_qs; (void)out_d;
#endif
}

// ----------------------------------------------------------------------------
// 2. Fused 16-Row Tile-Interleaved SwiGLU + In-Register Q8 Quantization
//    2 consecutive 16-row Gate/Up tiles = 32 SwiGLU outputs = 1 exact Wave32 Q8 block!
// ----------------------------------------------------------------------------
template <bool EmitQ8, bool EmitF32>
__global__ __launch_bounds__(256, 4) void k_swiglu_tile16_quant_q8(
    const float* __restrict__ gate_up_f32,
    uint32_t ffn_dim,
    uint32_t blocks_per_tok,
    uint32_t total_blocks,
    int8_t* __restrict__ out_h_qs,
    float* __restrict__ out_h_d,
    float* __restrict__ out_h_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_blk = blockIdx.x * 8U + wave_id;
    if (g_blk >= total_blocks) {
        return;
    }

    const uint32_t t = g_blk / blocks_per_tok;
    const uint32_t b = g_blk % blocks_per_tok;
    const uint32_t sub_tile = lane >> 4U;   // 0 or 1
    const uint32_t lane16 = lane & 15U;     // 0..15

    // In kTile16GateUp: each 16-elem tile stores [gate(16), up(16)] = 32 floats
    const std::size_t gu_tok_base = static_cast<std::size_t>(t) * (2U * ffn_dim);
    const uint32_t tile16_idx = b * 2U + sub_tile;
    const uint32_t gate_idx = tile16_idx * 32U + lane16;
    const float g = gate_up_f32[gu_tok_base + gate_idx];
    const float u = gate_up_f32[gu_tok_base + gate_idx + 16U];
    const float h = dev_silu(g) * u;

    const std::size_t out_elem = static_cast<std::size_t>(t) * ffn_dim + b * 32U + lane;
    if constexpr (EmitF32) {
        out_h_f32[out_elem] = h;
    }
    if constexpr (EmitQ8) {
        int8_t q = 0;
        float d = 0.0f;
        wave32_quantize_q8_lane(h, q, d);
        out_h_qs[out_elem] = q;
        if (lane == 0U) {
            out_h_d[g_blk] = d;
        }
    }
#else
    (void)gate_up_f32; (void)ffn_dim; (void)blocks_per_tok; (void)total_blocks;
    (void)out_h_qs; (void)out_h_d; (void)out_h_f32;
#endif
}

// ----------------------------------------------------------------------------
// 3. Shared Expert Scalar Sigmoid Gate Kernel: out[t,:] = sigmoid(<w_gate, x[t]>) * shexp[t,:]
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_shexp_gate_scale(
    const float* __restrict__ w_gate_f32,
    const float* __restrict__ x_f32,
    const float* __restrict__ shexp_in,
    uint32_t hidden_dim,
    float* __restrict__ shexp_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_dot[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* xt = x_f32 + static_cast<std::size_t>(t) * hidden_dim;
    float dot = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += 256U) {
        dot += w_gate_f32[i] * xt[i];
    }
    dot = wave32_sum_f32(dot);
    if (lane == 0U) {
        s_wave_dot[wave_id] = dot;
    }
    __syncthreads();

    float total = (tid < 8U) ? s_wave_dot[tid] : 0.0f;
    if (wave_id == 0U) {
        total = subwave_sum_f32<8>(total);
        if (lane == 0U) {
            s_wave_dot[0] = dev_sigmoid(total);
        }
    }
    __syncthreads();
    const float g_sh = s_wave_dot[0];

    const float* src = shexp_in + static_cast<std::size_t>(t) * hidden_dim;
    float* dst = shexp_out + static_cast<std::size_t>(t) * hidden_dim;
    for (uint32_t i = tid; i < hidden_dim; i += 256U) {
        dst[i] = src[i] * g_sh;
    }
#else
    (void)w_gate_f32; (void)x_f32; (void)shexp_in; (void)hidden_dim; (void)shexp_out;
#endif
}

template <int NTok, bool HasScaleAccum>
void launch_q8s_ntok(const Q8_0SView& d_w,
                     uint32_t out_rows,
                     const int8_t* d_x_qs,
                     const float* d_x_d,
                     float* d_out_f32,
                     const uint32_t* d_row_map,
                     const float* d_token_weights,
                     bool accumulate,
                     hipStream_t stream) noexcept {
    if constexpr (!HasScaleAccum) {
        if (d_w.cols == 2048U) {
            constexpr uint32_t kRowsPerWgFast = 256U / 32U;
            const uint32_t grid_x_fast = (out_rows + kRowsPerWgFast - 1U) / kRowsPerWgFast;
            k_gemv_q8s_nol_k4_w32<256, NTok>
                <<<dim3(grid_x_fast), dim3(256), 0, stream>>>(
                    d_w.qs_plane, d_w.d_plane, out_rows,
                    d_x_qs, d_x_d, d_out_f32, d_row_map);
            return;
        }
    }
    constexpr uint32_t kRowsPerWg = (kWinQ8Threads / 32U) * kWinQ8RowsPerWave;
    const uint32_t total_tiles = (out_rows + kRowsPerWg - 1U) / kRowsPerWg;
    const uint32_t grid_x =
        kWinQ8ContigSlab ? std::min<uint32_t>(total_tiles, kWinQ8SlabWgs) : total_tiles;

    k_gemv_q8s_w32_tmpl<kWinQ8Threads,
                        kWinQ8MinWaves,
                        kWinQ8RowsPerWave,
                        NTok,
                        kWinQ8ContigSlab,
                        HasScaleAccum>
        <<<dim3(grid_x), dim3(kWinQ8Threads), 0, stream>>>(
            d_w.qs_plane, d_w.d_plane, d_w.cols, out_rows,
            d_x_qs, d_x_d, d_out_f32, d_row_map, d_token_weights, accumulate);
}

template <int NTok>
void launch_bf16_ntok(const bf16_t* d_w_bf16,
                      uint32_t cols,
                      uint32_t out_rows,
                      const float* d_x_f32,
                      float* d_out_f32,
                      const uint32_t* d_row_map,
                      hipStream_t stream) noexcept {
    if ((cols & 2047U) == 0U && cols >= 4096U) {
        k_gemv_bf16_sk_w32<8, NTok>
            <<<dim3(out_rows), dim3(256), 0, stream>>>(
                d_w_bf16, cols, out_rows, d_x_f32, d_out_f32, d_row_map);
        return;
    }
    if ((cols & 1023U) == 0U && cols >= 2048U) {
        const uint32_t grid_x = (out_rows + 1U) / 2U;
        k_gemv_bf16_sk_w32<4, NTok>
            <<<dim3(grid_x), dim3(256), 0, stream>>>(
                d_w_bf16, cols, out_rows, d_x_f32, d_out_f32, d_row_map);
        return;
    }
    if ((cols & 511U) == 0U && cols >= 512U) {
        const uint32_t grid_x = (out_rows + 3U) / 4U;
        k_gemv_bf16_sk_w32<2, NTok>
            <<<dim3(grid_x), dim3(256), 0, stream>>>(
                d_w_bf16, cols, out_rows, d_x_f32, d_out_f32, d_row_map);
        return;
    }
    constexpr uint32_t kRowsPerWg = (kWinBf16Threads / 32U) * kWinBf16RowsPerWave;
    const uint32_t total_tiles = (out_rows + kRowsPerWg - 1U) / kRowsPerWg;
    const uint32_t grid_x =
        kWinBf16ContigSlab ? std::min<uint32_t>(total_tiles, kWinBf16SlabWgs) : total_tiles;

    k_gemv_bf16_w32_tmpl<kWinBf16Threads,
                         kWinBf16MinWaves,
                         kWinBf16RowsPerWave,
                         NTok,
                         kWinBf16ContigSlab>
        <<<dim3(grid_x), dim3(kWinBf16Threads), 0, stream>>>(
            d_w_bf16, cols, out_rows, d_x_f32, d_out_f32, d_row_map);
}

}  // namespace

hipError_t quantize_act_q8_gpu(const float* d_x_f32,
                               uint32_t n_tokens,
                               uint32_t cols,
                               int8_t* d_out_qs,
                               float* d_out_d,
                               hipStream_t stream) noexcept {
    if (n_tokens == 0 || cols == 0) {
        return hipSuccess;
    }
    if (d_x_f32 == nullptr || d_out_qs == nullptr ||
        d_out_d == nullptr || (cols % kQ8BlockSize) != 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t total_blocks = n_tokens * (cols / kQ8BlockSize);
    const uint32_t grid_x = (total_blocks + 7U) / 8U;
    k_quantize_act_q8<<<dim3(grid_x), dim3(256), 0, stream>>>(
        d_x_f32, total_blocks, d_out_qs, d_out_d);
    return hipGetLastError();
}

hipError_t gemv_bf16_decode_gpu(const bf16_t* d_w_bf16,
                                uint32_t rows,
                                uint32_t cols,
                                const float* d_x_f32,
                                uint32_t n_tokens,
                                float* d_out_f32,
                                const uint32_t* d_row_map,
                                uint32_t num_mapped_rows,
                                hipStream_t stream) noexcept {
    const uint32_t out_rows = (d_row_map != nullptr) ? num_mapped_rows : rows;
    if (out_rows == 0 || n_tokens == 0) {
        return hipSuccess;
    }
    if (d_w_bf16 == nullptr || d_x_f32 == nullptr || d_out_f32 == nullptr || cols == 0) {
        return hipErrorInvalidValue;
    }

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += 5U) {
        const uint32_t kt = std::min<uint32_t>(5U, n_tokens - t0);
        const float* x_sub = d_x_f32 + static_cast<std::size_t>(t0) * cols;
        float* y_sub = d_out_f32 + static_cast<std::size_t>(t0) * out_rows;
        switch (kt) {
            case 1: launch_bf16_ntok<1>(d_w_bf16, cols, out_rows, x_sub, y_sub, d_row_map, stream); break;
            case 2: launch_bf16_ntok<2>(d_w_bf16, cols, out_rows, x_sub, y_sub, d_row_map, stream); break;
            case 3: launch_bf16_ntok<3>(d_w_bf16, cols, out_rows, x_sub, y_sub, d_row_map, stream); break;
            case 4: launch_bf16_ntok<4>(d_w_bf16, cols, out_rows, x_sub, y_sub, d_row_map, stream); break;
            default: launch_bf16_ntok<5>(d_w_bf16, cols, out_rows, x_sub, y_sub, d_row_map, stream); break;
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    return hipSuccess;
}

hipError_t gemv_q8s_prequant_decode_gpu(const Q8_0SView& d_w,
                                        const int8_t* d_x_qs,
                                        const float* d_x_d,
                                        uint32_t n_tokens,
                                        float* d_out_f32,
                                        const uint32_t* d_row_map,
                                        uint32_t num_mapped_rows,
                                        const float* d_token_weights,
                                        bool accumulate,
                                        hipStream_t stream) noexcept {
    const uint32_t out_rows = (d_row_map != nullptr) ? num_mapped_rows : d_w.rows;
    if (out_rows == 0 || n_tokens == 0) {
        return hipSuccess;
    }
    if (d_w.qs_plane == nullptr || d_w.d_plane == nullptr || d_x_qs == nullptr ||
        d_x_d == nullptr || d_out_f32 == nullptr || d_w.cols == 0 ||
        (d_w.cols % kQ8BlockSize) != 0) {
        return hipErrorInvalidValue;
    }

    const uint32_t n_blocks = d_w.blocks_per_row();
    const bool has_scale_accum = (d_token_weights != nullptr) || accumulate;

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += 5U) {
        const uint32_t kt = std::min<uint32_t>(5U, n_tokens - t0);
        const int8_t* xq_sub = d_x_qs + static_cast<std::size_t>(t0) * d_w.cols;
        const float* xd_sub = d_x_d + static_cast<std::size_t>(t0) * n_blocks;
        float* y_sub = d_out_f32 + static_cast<std::size_t>(t0) * out_rows;
        const float* tw_sub = (d_token_weights != nullptr) ? (d_token_weights + t0) : nullptr;

        if (!has_scale_accum) {
            switch (kt) {
                case 1: launch_q8s_ntok<1, false>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, nullptr, false, stream); break;
                case 2: launch_q8s_ntok<2, false>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, nullptr, false, stream); break;
                case 3: launch_q8s_ntok<3, false>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, nullptr, false, stream); break;
                case 4: launch_q8s_ntok<4, false>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, nullptr, false, stream); break;
                default: launch_q8s_ntok<5, false>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, nullptr, false, stream); break;
            }
        } else {
            switch (kt) {
                case 1: launch_q8s_ntok<1, true>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, tw_sub, accumulate, stream); break;
                case 2: launch_q8s_ntok<2, true>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, tw_sub, accumulate, stream); break;
                case 3: launch_q8s_ntok<3, true>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, tw_sub, accumulate, stream); break;
                case 4: launch_q8s_ntok<4, true>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, tw_sub, accumulate, stream); break;
                default: launch_q8s_ntok<5, true>(d_w, out_rows, xq_sub, xd_sub, y_sub, d_row_map, tw_sub, accumulate, stream); break;
            }
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    return hipSuccess;
}

hipError_t gemv_q8s_decode_gpu(const Q8_0SView& d_w,
                               const float* d_x_f32,
                               int8_t* d_tmp_x_qs,
                               float* d_tmp_x_d,
                               uint32_t n_tokens,
                               float* d_out_f32,
                               const uint32_t* d_row_map,
                               uint32_t num_mapped_rows,
                               hipStream_t stream) noexcept {
    XCAL_HIP_RETURN_IF_ERR(
        quantize_act_q8_gpu(d_x_f32, n_tokens, d_w.cols, d_tmp_x_qs, d_tmp_x_d, stream));
    return gemv_q8s_prequant_decode_gpu(
        d_w, d_tmp_x_qs, d_tmp_x_d, n_tokens, d_out_f32,
        d_row_map, num_mapped_rows, nullptr, false, stream);
}

hipError_t swiglu_tile16_quant_q8_gpu(const float* d_gate_up_f32,
                                      uint32_t n_tokens,
                                      uint32_t ffn_dim,
                                      int8_t* d_out_h_qs,
                                      float* d_out_h_d,
                                      float* d_out_h_f32,
                                      hipStream_t stream) noexcept {
    if (n_tokens == 0 || ffn_dim == 0) {
        return hipSuccess;
    }
    if (d_gate_up_f32 == nullptr || (ffn_dim % kQ8BlockSize) != 0) {
        return hipErrorInvalidValue;
    }
    const bool emit_q8 = (d_out_h_qs != nullptr && d_out_h_d != nullptr);
    const bool emit_f32 = (d_out_h_f32 != nullptr);
    if (!emit_q8 && !emit_f32) {
        return hipErrorInvalidValue;
    }

    const uint32_t blocks_per_tok = ffn_dim / kQ8BlockSize;
    const uint32_t total_blocks = n_tokens * blocks_per_tok;
    const uint32_t grid_x = (total_blocks + 7U) / 8U;

    if (emit_q8 && emit_f32) {
        k_swiglu_tile16_quant_q8<true, true><<<dim3(grid_x), dim3(256), 0, stream>>>(
            d_gate_up_f32, ffn_dim, blocks_per_tok, total_blocks,
            d_out_h_qs, d_out_h_d, d_out_h_f32);
    } else if (emit_q8) {
        k_swiglu_tile16_quant_q8<true, false><<<dim3(grid_x), dim3(256), 0, stream>>>(
            d_gate_up_f32, ffn_dim, blocks_per_tok, total_blocks,
            d_out_h_qs, d_out_h_d, nullptr);
    } else {
        k_swiglu_tile16_quant_q8<false, true><<<dim3(grid_x), dim3(256), 0, stream>>>(
            d_gate_up_f32, ffn_dim, blocks_per_tok, total_blocks,
            nullptr, nullptr, d_out_h_f32);
    }
    return hipGetLastError();
}

hipError_t swiglu_expert_q8s_gpu(const Q8_0SView& d_gate_up,
                                 const Q8_0SView& d_down,
                                 const int8_t* d_x_qs,
                                 const float* d_x_d,
                                 uint32_t n_tokens,
                                 float* d_tmp_gu_f32,
                                 int8_t* d_tmp_h_qs,
                                 float* d_tmp_h_d,
                                 float* d_out_f32,
                                 const float* d_token_weights,
                                 bool accumulate,
                                 hipStream_t stream) noexcept {
    if (d_gate_up.rows != 2U * d_down.cols) {
        return hipErrorInvalidValue;
    }
    XCAL_HIP_RETURN_IF_ERR(gemv_q8s_prequant_decode_gpu(
        d_gate_up, d_x_qs, d_x_d, n_tokens, d_tmp_gu_f32,
        nullptr, 0, nullptr, false, stream));
    XCAL_HIP_RETURN_IF_ERR(swiglu_tile16_quant_q8_gpu(
        d_tmp_gu_f32, n_tokens, d_down.cols, d_tmp_h_qs, d_tmp_h_d, nullptr, stream));
    return gemv_q8s_prequant_decode_gpu(
        d_down, d_tmp_h_qs, d_tmp_h_d, n_tokens, d_out_f32,
        nullptr, 0, d_token_weights, accumulate, stream);
}

hipError_t swiglu_shexp_bf16_gpu(const bf16_t* d_gate_up_bf16,
                                 const bf16_t* d_down_bf16,
                                 const float* d_gate_inp_shexp_f32,
                                 const float* d_x_f32,
                                 uint32_t n_tokens,
                                 uint32_t hidden_dim,
                                 uint32_t ffn_dim,
                                 float* d_tmp_gu_f32,
                                 float* d_tmp_h_f32,
                                 float* d_out_f32,
                                 float* d_out_unscaled_shexp,
                                 hipStream_t stream) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        d_gate_up_bf16, 2U * ffn_dim, hidden_dim, d_x_f32, n_tokens,
        d_tmp_gu_f32, nullptr, 0, stream));
    XCAL_HIP_RETURN_IF_ERR(swiglu_tile16_quant_q8_gpu(
        d_tmp_gu_f32, n_tokens, ffn_dim, nullptr, nullptr, d_tmp_h_f32, stream));

    float* down_dst = (d_out_unscaled_shexp != nullptr) ? d_out_unscaled_shexp : d_out_f32;
    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        d_down_bf16, hidden_dim, ffn_dim, d_tmp_h_f32, n_tokens,
        down_dst, nullptr, 0, stream));

    if (d_gate_inp_shexp_f32 != nullptr) {
        k_shexp_gate_scale<<<dim3(n_tokens), dim3(256), 0, stream>>>(
            d_gate_inp_shexp_f32, d_x_f32, down_dst, hidden_dim, d_out_f32);
        return hipGetLastError();
    }
    return hipSuccess;
}

}  // namespace xcal
