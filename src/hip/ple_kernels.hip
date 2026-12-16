#include "xcal/gdn_ple_ops.hpp"
#include "src/hip/hip_utils.hpp"

#include <algorithm>

namespace xcal {

bool PleConvStateGpu::bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_rb) noexcept {
    if (dev_buf == nullptr || buf_bytes < required_bytes(max_rb)) {
        return false;
    }
    const std::size_t bank_bytes = align_up(bank_floats(max_rb) * sizeof(float), 128);
    auto* base = static_cast<uint8_t*>(dev_buf);
    d_conv_banks[0] = reinterpret_cast<float*>(base);
    d_conv_banks[1] = reinterpret_cast<float*>(base + bank_bytes);
    max_rollback = max_rb;
    conv_bank = 0;
    conv_read_slot = 0;
    return true;
}

hipError_t PleConvStateGpu::reset(hipStream_t stream) noexcept {
    if (d_conv_banks[0] == nullptr || d_conv_banks[1] == nullptr) {
        return hipErrorInvalidValue;
    }
    const std::size_t bank_bytes = bank_floats(max_rollback) * sizeof(float);
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_conv_banks[0], 0, bank_bytes, stream));
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_conv_banks[1], 0, bank_bytes, stream));
    conv_bank = 0;
    conv_read_slot = 0;
    return hipSuccess;
}

bool PleConvStateGpu::rollback(uint32_t n_reject) noexcept {
    if (conv_read_slot + n_reject > max_rollback) {
        return false;
    }
    conv_read_slot += n_reject;
    return true;
}

hipError_t PleConvStateGpu::commit_pending(hipStream_t stream) noexcept {
    if (d_conv_banks[0] == nullptr || d_conv_banks[1] == nullptr) {
        return hipErrorInvalidValue;
    }
    if (conv_read_slot != 0U) {
        const std::size_t slot_floats = static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth;
        float* bank = d_conv_banks[conv_bank];
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            bank,
            bank + static_cast<std::size_t>(conv_read_slot) * slot_floats,
            slot_floats * sizeof(float),
            hipMemcpyDeviceToDevice,
            stream));
        conv_read_slot = 0U;
    }
    return hipSuccess;
}

bool PleWorkspaceGpu::bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept {
    if (dev_buf == nullptr || max_tok == 0U || buf_bytes < required_bytes(max_tok)) {
        return false;
    }
    auto* cur = static_cast<uint8_t*>(dev_buf);
    const std::size_t t = max_tok;
    auto carve = [&](std::size_t nbytes) noexcept -> float* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return static_cast<float*>(p);
    };
    d_vk_f32 = carve(t * (kHiddenDim + kHcTotalWidth) * sizeof(float));
    d_gated_f32 = carve(t * kHcTotalWidth * sizeof(float));
    d_u_norm_f32 = carve(t * kHcTotalWidth * sizeof(float));
    max_tokens = max_tok;
    return true;
}

namespace {

using namespace hip_detail;

// ----------------------------------------------------------------------------
// 1. Broadcast Token Embedding [n_tokens, 2048] -> 4-Stream Residual [n_tokens, 4, 2048]
//    Grid: (2 * n_tokens), Block: 256 threads (each thread copies 1 float4 -> 2048 floats/tok)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_hc_init_from_embd(
    const float* __restrict__ tok_embd,
    float* __restrict__ out_res_hc) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t t = blockIdx.x >> 1U;
    const uint32_t half_id = blockIdx.x & 1U;
    const uint32_t e0 = half_id * 1024U + threadIdx.x * 4U;

    const float4 v = *reinterpret_cast<const float4*>(
        tok_embd + static_cast<std::size_t>(t) * kHiddenDim + e0);
    float* dst_tok = out_res_hc + static_cast<std::size_t>(t) * kHcTotalWidth;
    #pragma unroll
    for (uint32_t c = 0; c < kHcStreams; ++c) {
        *reinterpret_cast<float4*>(dst_tok + c * kHiddenDim + e0) = v;
    }
#else
    (void)tok_embd; (void)out_res_hc;
#endif
}

// ----------------------------------------------------------------------------
// 2. PLE Stage 1: Grouped Key/Query RMSNorm_2048 + Signed-Sqrt Sigmoid Gate +
//    Broadcast Value Gating + Pre-Conv Grouped RMSNorm_2048
//    Grid: (kHcStreams=4, n_tokens), Block: 256 threads (8 floats / thread)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_ple_gate_preconv(
    const float* __restrict__ res_hc_in,    // [n_tokens, 4, 2048]
    const float* __restrict__ v_base,       // [n_tokens, v_stride] (first 2048 valid)
    uint32_t v_stride,
    const float* __restrict__ k_base,       // [n_tokens, k_stride] (first 8192 valid)
    uint32_t k_stride,
    const float* __restrict__ w_norm_key,   // [4, 2048]
    const float* __restrict__ w_norm_query, // [4, 2048]
    const float* __restrict__ w_norm_conv,  // [4, 2048]
    float eps,
    float* __restrict__ out_gated,          // [n_tokens, 8192]
    float* __restrict__ out_u_norm,         // [n_tokens, 8192]
    float* __restrict__ dbg_ple_gate,       // optional [n_tokens, 4]
    float* __restrict__ dbg_ple_gated) {    // optional [n_tokens, 8192]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];

    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t e0 = tid * 8U;

    const std::size_t hc_off = static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e0;
    const std::size_t k_off = static_cast<std::size_t>(t) * k_stride + c * kHiddenDim + e0;
    const std::size_t w_off = static_cast<std::size_t>(c) * kHiddenDim + e0;

    const float4 k0 = *reinterpret_cast<const float4*>(k_base + k_off);
    const float4 k1 = *reinterpret_cast<const float4*>(k_base + k_off + 4U);
    const float4 q0 = *reinterpret_cast<const float4*>(res_hc_in + hc_off);
    const float4 q1 = *reinterpret_cast<const float4*>(res_hc_in + hc_off + 4U);

    float sq_k = (k0.x * k0.x + k0.y * k0.y) + (k0.z * k0.z + k0.w * k0.w) +
                 (k1.x * k1.x + k1.y * k1.y) + (k1.z * k1.z + k1.w * k1.w);
    float sq_q = (q0.x * q0.x + q0.y * q0.y) + (q0.z * q0.z + q0.w * q0.w) +
                 (q1.x * q1.x + q1.y * q1.y) + (q1.z * q1.z + q1.w * q1.w);
    sq_k = wave32_sum_f32(sq_k);
    sq_q = wave32_sum_f32(sq_q);
    if (lane == 0U) {
        s_red0[wave_id] = sq_k;
        s_red1[wave_id] = sq_q;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float tk = (lane < 8U) ? s_red0[lane] : 0.0f;
        float tq = (lane < 8U) ? s_red1[lane] : 0.0f;
        tk = subwave_sum_f32<8>(tk);
        tq = subwave_sum_f32<8>(tq);
        if (lane == 0U) {
            s_red0[0] = rsqrtf(tk * (1.0f / static_cast<float>(kHiddenDim)) + eps);
            s_red1[0] = rsqrtf(tq * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();
    const float inv_rms_k = s_red0[0];
    const float inv_rms_q = s_red1[0];

    const float4 nk0 = *reinterpret_cast<const float4*>(w_norm_key + w_off);
    const float4 nk1 = *reinterpret_cast<const float4*>(w_norm_key + w_off + 4U);
    const float4 nq0 = *reinterpret_cast<const float4*>(w_norm_query + w_off);
    const float4 nq1 = *reinterpret_cast<const float4*>(w_norm_query + w_off + 4U);

    float dot = ((k0.x * inv_rms_k) * nk0.x) * ((q0.x * inv_rms_q) * nq0.x) +
                ((k0.y * inv_rms_k) * nk0.y) * ((q0.y * inv_rms_q) * nq0.y) +
                ((k0.z * inv_rms_k) * nk0.z) * ((q0.z * inv_rms_q) * nq0.z) +
                ((k0.w * inv_rms_k) * nk0.w) * ((q0.w * inv_rms_q) * nq0.w) +
                ((k1.x * inv_rms_k) * nk1.x) * ((q1.x * inv_rms_q) * nq1.x) +
                ((k1.y * inv_rms_k) * nk1.y) * ((q1.y * inv_rms_q) * nq1.y) +
                ((k1.z * inv_rms_k) * nk1.z) * ((q1.z * inv_rms_q) * nq1.z) +
                ((k1.w * inv_rms_k) * nk1.w) * ((q1.w * inv_rms_q) * nq1.w);
    dot = wave32_sum_f32(dot);
    if (lane == 0U) {
        s_red0[wave_id] = dot;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float s = (lane < 8U) ? s_red0[lane] : 0.0f;
        s = subwave_sum_f32<8>(s);
        if (lane == 0U) {
            constexpr float kInvSqrt2048 = 0.022097086912079608f;  // 1 / sqrt(2048)
            const float sc = s * kInvSqrt2048;
            const float mag = sqrtf(fmaxf(fabsf(sc), 1.0e-6f));
            const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            const float gate = dev_sigmoid(sgn * mag);
            s_red0[0] = gate;
            if (dbg_ple_gate != nullptr) {
                dbg_ple_gate[static_cast<std::size_t>(t) * kHcStreams + c] = gate;
            }
        }
    }
    __syncthreads();
    const float gate = s_red0[0];

    const std::size_t v_off = static_cast<std::size_t>(t) * v_stride + e0;
    const float4 v0 = *reinterpret_cast<const float4*>(v_base + v_off);
    const float4 v1 = *reinterpret_cast<const float4*>(v_base + v_off + 4U);

    const float4 gv0 = make_float4(v0.x * gate, v0.y * gate, v0.z * gate, v0.w * gate);
    const float4 gv1 = make_float4(v1.x * gate, v1.y * gate, v1.z * gate, v1.w * gate);

    *reinterpret_cast<float4*>(out_gated + hc_off) = gv0;
    *reinterpret_cast<float4*>(out_gated + hc_off + 4U) = gv1;
    if (dbg_ple_gated != nullptr) {
        *reinterpret_cast<float4*>(dbg_ple_gated + hc_off) = gv0;
        *reinterpret_cast<float4*>(dbg_ple_gated + hc_off + 4U) = gv1;
    }

    float sq_gv = (gv0.x * gv0.x + gv0.y * gv0.y) + (gv0.z * gv0.z + gv0.w * gv0.w) +
                  (gv1.x * gv1.x + gv1.y * gv1.y) + (gv1.z * gv1.z + gv1.w * gv1.w);
    sq_gv = wave32_sum_f32(sq_gv);
    if (lane == 0U) {
        s_red1[wave_id] = sq_gv;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float tg = (lane < 8U) ? s_red1[lane] : 0.0f;
        tg = subwave_sum_f32<8>(tg);
        if (lane == 0U) {
            s_red1[0] = rsqrtf(tg * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();
    const float inv_rms_gv = s_red1[0];

    const float4 nc0 = *reinterpret_cast<const float4*>(w_norm_conv + w_off);
    const float4 nc1 = *reinterpret_cast<const float4*>(w_norm_conv + w_off + 4U);
    const float4 un0 = make_float4((gv0.x * inv_rms_gv) * nc0.x,
                                   (gv0.y * inv_rms_gv) * nc0.y,
                                   (gv0.z * inv_rms_gv) * nc0.z,
                                   (gv0.w * inv_rms_gv) * nc0.w);
    const float4 un1 = make_float4((gv1.x * inv_rms_gv) * nc1.x,
                                   (gv1.y * inv_rms_gv) * nc1.y,
                                   (gv1.z * inv_rms_gv) * nc1.z,
                                   (gv1.w * inv_rms_gv) * nc1.w);
    *reinterpret_cast<float4*>(out_u_norm + hc_off) = un0;
    *reinterpret_cast<float4*>(out_u_norm + hc_off + 4U) = un1;
#else
    (void)res_hc_in; (void)v_base; (void)v_stride; (void)k_base; (void)k_stride;
    (void)w_norm_key; (void)w_norm_query; (void)w_norm_conv; (void)eps;
    (void)out_gated; (void)out_u_norm; (void)dbg_ple_gate; (void)dbg_ple_gated;
#endif
}

// ----------------------------------------------------------------------------
// 3. PLE Stage 2: Causal Dilated Depthwise Conv1d (K=4, D=3, H=9) + SiLU +
//    Two-Term Residual Add + Multi-Slot Rollback History Writeback
//    Grid: (32), Block: 256 threads (8192 threads = 1 channel m per thread)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_ple_dilated_conv_residual(
    const float* __restrict__ res_hc_in,
    const float* __restrict__ gated_in,
    const float* __restrict__ u_norm_in,
    const float* __restrict__ w_conv1d,
    float* __restrict__ conv_bank0,
    float* __restrict__ conv_bank1,
    uint32_t n_tokens,
    uint32_t n_slots,
    uint32_t host_bank_rd,
    uint32_t host_read_slot,
    uint32_t host_update_state,
    const PleConvCtlDev* __restrict__ d_ctl,
    float* __restrict__ res_hc_out,
    float* __restrict__ dbg_conv_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t m = blockIdx.x * 256U + threadIdx.x;
    if (m >= kHcTotalWidth) {
        return;
    }

    const uint32_t bank_rd = (d_ctl != nullptr) ? d_ctl->conv_bank : host_bank_rd;
    const uint32_t read_slot = (d_ctl != nullptr) ? d_ctl->conv_read_slot : host_read_slot;
    const uint32_t update_st = (d_ctl != nullptr) ? d_ctl->update_state : host_update_state;

    const float* bank_src = (bank_rd == 0U) ? conv_bank0 : conv_bank1;
    float* bank_dst = (bank_rd == 0U) ? conv_bank1 : conv_bank0;

    const float4 wc = *reinterpret_cast<const float4*>(w_conv1d + m * 4U);

    const std::size_t slot_base =
        static_cast<std::size_t>(read_slot) * kPleConvHistory * kHcTotalWidth;
    const float hi0 = bank_src[slot_base + 0ULL * kHcTotalWidth + m];
    const float hi1 = bank_src[slot_base + 1ULL * kHcTotalWidth + m];
    const float hi2 = bank_src[slot_base + 2ULL * kHcTotalWidth + m];
    const float hi3 = bank_src[slot_base + 3ULL * kHcTotalWidth + m];
    const float hi4 = bank_src[slot_base + 4ULL * kHcTotalWidth + m];
    const float hi5 = bank_src[slot_base + 5ULL * kHcTotalWidth + m];
    const float hi6 = bank_src[slot_base + 6ULL * kHcTotalWidth + m];
    const float hi7 = bank_src[slot_base + 7ULL * kHcTotalWidth + m];
    const float hi8 = bank_src[slot_base + 8ULL * kHcTotalWidth + m];

    float hc0 = hi0, hc1 = hi1, hc2 = hi2, hc3 = hi3, hc4 = hi4;
    float hc5 = hi5, hc6 = hi6, hc7 = hi7, hc8 = hi8;

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * kHcTotalWidth + m;
        const float u_cur = u_norm_in[off];

        float conv_raw = 0.0f;
        {
            // Match ops.cpp:10228 exact non-contracted FP32 tap addition order (k = 0..3)
            #pragma clang fp contract(off)
            const float p0 = hc0 * wc.x;
            const float p1 = hc3 * wc.y;
            const float p2 = hc6 * wc.z;
            const float p3 = u_cur * wc.w;
            conv_raw = ((p0 + p1) + p2) + p3;
        }
        const float conv_silu = dev_silu(conv_raw);
        if (dbg_conv_out != nullptr) {
            dbg_conv_out[off] = conv_silu;
        }

        // Exact qwen4exp.cpp:2814 parentheses: hidden + (gated + conv_out)
        const float g_val = gated_in[off];
        const float h_val = res_hc_in[off];
        res_hc_out[off] = h_val + (g_val + conv_silu);

        hc0 = hc1; hc1 = hc2; hc2 = hc3; hc3 = hc4;
        hc4 = hc5; hc5 = hc6; hc6 = hc7; hc7 = hc8;
        hc8 = u_cur;
    }

    if (update_st != 0U) {
        auto pick_hi9 = [](uint32_t idx,
                           float a0, float a1, float a2,
                           float a3, float a4, float a5,
                           float a6, float a7, float a8) noexcept -> float {
            float v = a8;
            v = (idx == 7U) ? a7 : v;
            v = (idx == 6U) ? a6 : v;
            v = (idx == 5U) ? a5 : v;
            v = (idx == 4U) ? a4 : v;
            v = (idx == 3U) ? a3 : v;
            v = (idx == 2U) ? a2 : v;
            v = (idx == 1U) ? a1 : v;
            v = (idx == 0U) ? a0 : v;
            return v;
        };
        // Build trailing 9-token window for every rollback slot r in [0..n_slots-1]
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            const uint32_t s_idx = (n_tokens > slot) ? (n_tokens - slot) : 0U;
            const std::size_t dst_slot_base =
                static_cast<std::size_t>(slot) * kPleConvHistory * kHcTotalWidth;
            #pragma unroll
            for (uint32_t s = 0; s < kPleConvHistory; ++s) {
                const uint32_t pos = s_idx + s;
                const float val =
                    (pos < kPleConvHistory)
                        ? pick_hi9(pos, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, hi8)
                        : u_norm_in[static_cast<std::size_t>(pos - kPleConvHistory) * kHcTotalWidth + m];
                bank_dst[dst_slot_base + static_cast<std::size_t>(s) * kHcTotalWidth + m] = val;
            }
        }
    }
#else
    (void)res_hc_in; (void)gated_in; (void)u_norm_in; (void)w_conv1d;
    (void)conv_bank0; (void)conv_bank1; (void)n_tokens; (void)n_slots;
    (void)host_bank_rd; (void)host_read_slot; (void)host_update_state;
    (void)d_ctl; (void)res_hc_out; (void)dbg_conv_out;
#endif
}

}  // namespace

hipError_t hc_init_from_embd_gpu(const float* d_tok_embd,
                                 uint32_t n_tokens,
                                 float* d_out_res_hc,
                                 hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_tok_embd == nullptr || d_out_res_hc == nullptr) {
        return hipErrorInvalidValue;
    }
    k_hc_init_from_embd<<<dim3(2U * n_tokens), dim3(256), 0, stream>>>(d_tok_embd, d_out_res_hc);
    return hipGetLastError();
}

hipError_t ple_inject_l1_gpu(const float* d_res_hc_in,
                             const float* d_ple_embd,
                             uint32_t n_tokens,
                             const PleLayerWeightsGpu& weights,
                             PleConvStateGpu& state,
                             PleWorkspaceGpu& ws,
                             float* d_res_hc_out,
                             float eps,
                             const PleConvCtlDev* d_ctl,
                             const PleDebugOutputsGpu* dbg,
                             hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_ple_embd == nullptr || d_res_hc_out == nullptr ||
        weights.w_norm_key_f32 == nullptr || weights.w_norm_query_f32 == nullptr ||
        weights.w_norm_conv_f32 == nullptr || weights.w_conv1d_f32 == nullptr ||
        state.d_conv_banks[0] == nullptr || state.d_conv_banks[1] == nullptr ||
        ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }

    const float* d_v_base = nullptr;
    const float* d_k_base = nullptr;
    uint32_t v_stride = 0;
    uint32_t k_stride = 0;

    if (weights.w_ple_vk_fused_bf16 != nullptr) {
        constexpr uint32_t kVkWidth = kHiddenDim + kHcTotalWidth;  // 10240
        XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
            weights.w_ple_vk_fused_bf16, kVkWidth, kHiddenDim,
            d_ple_embd, n_tokens, ws.d_vk_f32, nullptr, 0, stream));
        d_v_base = ws.d_vk_f32;
        d_k_base = ws.d_vk_f32 + kHiddenDim;
        v_stride = kVkWidth;
        k_stride = kVkWidth;
    } else {
        if (weights.w_ple_value_bf16 == nullptr || weights.w_ple_key_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        float* d_v_buf = ws.d_vk_f32;
        float* d_k_buf = ws.d_vk_f32 + static_cast<std::size_t>(n_tokens) * kHiddenDim;
        XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
            weights.w_ple_value_bf16, kHiddenDim, kHiddenDim,
            d_ple_embd, n_tokens, d_v_buf, nullptr, 0, stream));
        XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
            weights.w_ple_key_bf16, kHcTotalWidth, kHiddenDim,
            d_ple_embd, n_tokens, d_k_buf, nullptr, 0, stream));
        d_v_base = d_v_buf;
        d_k_base = d_k_buf;
        v_stride = kHiddenDim;
        k_stride = kHcTotalWidth;
    }

    k_ple_gate_preconv<<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
        d_res_hc_in, d_v_base, v_stride, d_k_base, k_stride,
        weights.w_norm_key_f32, weights.w_norm_query_f32, weights.w_norm_conv_f32,
        eps, ws.d_gated_f32, ws.d_u_norm_f32,
        (dbg != nullptr) ? dbg->d_ple_gate : nullptr,
        (dbg != nullptr) ? dbg->d_ple_gated_value : nullptr);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_ple_dilated_conv_residual<<<dim3(kHcTotalWidth / 256U), dim3(256), 0, stream>>>(
        d_res_hc_in, ws.d_gated_f32, ws.d_u_norm_f32, weights.w_conv1d_f32,
        state.d_conv_banks[0], state.d_conv_banks[1],
        n_tokens, state.num_slots(),
        state.conv_bank, state.conv_read_slot, 1U,
        d_ctl, d_res_hc_out,
        (dbg != nullptr) ? dbg->d_ple_conv_out : nullptr);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (d_ctl == nullptr) {
        state.conv_bank ^= 1U;
        state.conv_read_slot = 0U;
    }
    return hipSuccess;
}

hipError_t ple_conv_residual_from_gated_gpu(const float* d_res_hc_in,
                                            const float* d_gated_in,
                                            uint32_t n_tokens,
                                            const PleLayerWeightsGpu& weights,
                                            PleConvStateGpu& state,
                                            PleWorkspaceGpu& ws,
                                            float* d_res_hc_out,
                                            float eps,
                                            const PleConvCtlDev* d_ctl,
                                            float* d_out_ple_conv,
                                            hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_gated_in == nullptr || d_res_hc_out == nullptr ||
        weights.w_norm_conv_f32 == nullptr || weights.w_conv1d_f32 == nullptr ||
        state.d_conv_banks[0] == nullptr || state.d_conv_banks[1] == nullptr ||
        ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const std::size_t off =
                static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim;
            XCAL_HIP_RETURN_IF_ERR(rmsnorm_f32_gpu(
                d_gated_in + off, weights.w_norm_conv_f32 + c * kHiddenDim, nullptr,
                kHiddenDim, 1U, eps, ws.d_u_norm_f32 + off, stream));
        }
    }

    k_ple_dilated_conv_residual<<<dim3(kHcTotalWidth / 256U), dim3(256), 0, stream>>>(
        d_res_hc_in, d_gated_in, ws.d_u_norm_f32, weights.w_conv1d_f32,
        state.d_conv_banks[0], state.d_conv_banks[1],
        n_tokens, state.num_slots(),
        state.conv_bank, state.conv_read_slot, 1U,
        d_ctl, d_res_hc_out, d_out_ple_conv);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (d_ctl == nullptr) {
        state.conv_bank ^= 1U;
        state.conv_read_slot = 0U;
    }
    return hipSuccess;
}

}  // namespace xcal
