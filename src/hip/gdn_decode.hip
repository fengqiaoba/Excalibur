#include "xcal/gdn_ple_ops.hpp"
#include "src/hip/hip_utils.hpp"

#include <algorithm>
#include <vector>

namespace xcal {

// ============================================================================
// 1. State & Workspace Memory Binding (Zero Runtime Allocation)
// ============================================================================

bool GdnLayerStateGpu::bind(void* dev_buf,
                            std::size_t buf_bytes,
                            uint32_t max_rb,
                            bool enable_replay) noexcept {
    if (dev_buf == nullptr || buf_bytes < required_bytes(max_rb)) {
        return false;
    }
    auto* cur = static_cast<uint8_t*>(dev_buf);
    auto carve = [&](std::size_t nbytes) noexcept -> float* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return static_cast<float*>(p);
    };

    d_state_s = carve(kStateFloats * sizeof(float));
    d_stash_pingpong = carve(2ULL * stash_half_floats(max_rb) * sizeof(float));
    d_conv_banks[0] = carve(conv_bank_floats(max_rb) * sizeof(float));
    d_conv_banks[1] = carve(conv_bank_floats(max_rb) * sizeof(float));

    max_rollback = max_rb;
    replay_pending = 0;
    stash_half = 0;
    conv_bank = 0;
    conv_read_slot = 0;
    replay_enabled = enable_replay;
    return true;
}

hipError_t GdnLayerStateGpu::reset(hipStream_t stream) noexcept {
    if (d_state_s == nullptr || d_stash_pingpong == nullptr ||
        d_conv_banks[0] == nullptr || d_conv_banks[1] == nullptr) {
        return hipErrorInvalidValue;
    }
    XCAL_HIP_RETURN_IF_ERR(
        hipMemsetAsync(d_state_s, 0, kStateFloats * sizeof(float), stream));
    XCAL_HIP_RETURN_IF_ERR(
        hipMemsetAsync(d_stash_pingpong, 0,
                       2ULL * stash_half_floats(max_rollback) * sizeof(float), stream));
    const std::size_t cb_bytes = conv_bank_floats(max_rollback) * sizeof(float);
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_conv_banks[0], 0, cb_bytes, stream));
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_conv_banks[1], 0, cb_bytes, stream));

    replay_pending = 0;
    stash_half = 0;
    conv_bank = 0;
    conv_read_slot = 0;
    return hipSuccess;
}

bool GdnLayerStateGpu::rollback(uint32_t n_reject) noexcept {
    if (!replay_enabled || n_reject > replay_pending ||
        (conv_read_slot + n_reject) > max_rollback) {
        return false;
    }
    replay_pending -= n_reject;
    conv_read_slot += n_reject;
    return true;
}

std::size_t GdnDecodeWorkspaceGpu::required_bytes(uint32_t max_tok) noexcept {
    const std::size_t t = max_tok;
    std::size_t total = 0;
    total += align_up(HcMixWorkspaceGpu::required_bytes(max_tok), 128);
    total += align_up(PleWorkspaceGpu::required_bytes(max_tok), 128);
    total += align_up(t * kHcTotalWidth * sizeof(float), 128);          // d_res_tmp
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_mixed
    total += align_up(t * kHcStreams * sizeof(float), 128);             // d_inject
    total += align_up(t * kGdnQkvGateWidth * sizeof(float), 128);       // d_qkv_gate
    total += align_up(t * kGdnBetaAlphaWidth * sizeof(float), 128);     // d_ba
    total += align_up(t * kGdnInnerWidth * sizeof(float), 128);         // d_final_out
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_ssm_out
    total += align_up(t * kGdnInnerWidth * sizeof(int8_t), 128);        // d_x_qs (up to 4096)
    total += align_up(t * (kGdnInnerWidth / kQ8BlockSize) * sizeof(float), 128);  // d_x_d
    total += align_up(t * kNumExperts * sizeof(float), 128);            // d_logits
    total += align_up(t * kNumExpertsUsed * sizeof(int32_t), 128);      // d_topk_ids
    total += align_up(t * kNumExpertsUsed * sizeof(float), 128);        // d_topk_w
    total += align_up(t * (2U * kExpertFfnDim) * sizeof(float), 128);   // d_gu_tmp
    total += align_up(t * kExpertFfnDim * sizeof(float), 128);          // d_h_f32
    total += align_up(t * kExpertFfnDim * sizeof(int8_t), 128);         // d_h_qs
    total += align_up(t * (kExpertFfnDim / kQ8BlockSize) * sizeof(float), 128);  // d_h_d
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_shexp_raw
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_shexp_gated
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_gpu_moe
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_cpu_moe
    total += align_up(t * kHiddenDim * sizeof(float), 128);             // d_ffn_out
    return total;
}

bool GdnDecodeWorkspaceGpu::bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept {
    if (dev_buf == nullptr || max_tok == 0U || buf_bytes < required_bytes(max_tok)) {
        return false;
    }
    auto* cur = static_cast<uint8_t*>(dev_buf);
    const std::size_t t = max_tok;
    auto carve = [&](std::size_t nbytes) noexcept -> void* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return p;
    };

    const std::size_t hc_b = HcMixWorkspaceGpu::required_bytes(max_tok);
    if (!hc_ws.bind(carve(hc_b), hc_b, max_tok)) {
        return false;
    }
    const std::size_t ple_b = PleWorkspaceGpu::required_bytes(max_tok);
    if (!ple_ws.bind(carve(ple_b), ple_b, max_tok)) {
        return false;
    }

    d_res_tmp = static_cast<float*>(carve(t * kHcTotalWidth * sizeof(float)));
    d_mixed = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_inject = static_cast<float*>(carve(t * kHcStreams * sizeof(float)));
    d_qkv_gate = static_cast<float*>(carve(t * kGdnQkvGateWidth * sizeof(float)));
    d_ba = static_cast<float*>(carve(t * kGdnBetaAlphaWidth * sizeof(float)));
    d_final_out = static_cast<float*>(carve(t * kGdnInnerWidth * sizeof(float)));
    d_ssm_out = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_x_qs = static_cast<int8_t*>(carve(t * kGdnInnerWidth * sizeof(int8_t)));
    d_x_d = static_cast<float*>(carve(t * (kGdnInnerWidth / kQ8BlockSize) * sizeof(float)));

    d_logits = static_cast<float*>(carve(t * kNumExperts * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(carve(t * kNumExpertsUsed * sizeof(int32_t)));
    d_topk_w = static_cast<float*>(carve(t * kNumExpertsUsed * sizeof(float)));
    d_gu_tmp = static_cast<float*>(carve(t * (2U * kExpertFfnDim) * sizeof(float)));
    d_h_f32 = static_cast<float*>(carve(t * kExpertFfnDim * sizeof(float)));
    d_h_qs = static_cast<int8_t*>(carve(t * kExpertFfnDim * sizeof(int8_t)));
    d_h_d = static_cast<float*>(carve(t * (kExpertFfnDim / kQ8BlockSize) * sizeof(float)));
    d_shexp_raw = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_shexp_gated = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_gpu_moe = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_cpu_moe = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_ffn_out = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    max_tokens = max_tok;
    return true;
}

namespace {

using namespace hip_detail;

#if defined(__HIP_DEVICE_COMPILE__)
inline constexpr float kInvSqrt128 = 0.088388347648318447f;  // 1 / sqrt(128)
inline constexpr uint32_t kStashOffV = kHiddenDim;                      // 2048
inline constexpr uint32_t kStashOffG = kStashOffV + kGdnInnerWidth;     // 6144
inline constexpr uint32_t kStashOffB = kStashOffG + kGdnHeadsV;         // 6176

// Exact qwen4exp softplus (unary-ops.cpp:80-82): x > 20 ? x : log(1 + exp(x))
XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_softplus(float x) noexcept {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

// Loads 128x128 head matrix S [j=0..127, i=0..127] into 16 float4s/thread across 8 Wave32s.
XCAL_DEVICE XCAL_ALWAYS_INLINE void load_head_state_s(
    const float* __restrict__ s_head,
    uint32_t wave_id,
    uint32_t lane,
    float4 s_reg[16]) noexcept {
    const uint32_t j_base = wave_id * 16U;
    const uint32_t i0 = lane * 4U;
    #pragma unroll
    for (uint32_t r = 0; r < 16U; ++r) {
        s_reg[r] = *reinterpret_cast<const float4*>(s_head + (j_base + r) * 128U + i0);
    }
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void store_head_state_s(
    float* __restrict__ s_head,
    uint32_t wave_id,
    uint32_t lane,
    const float4 s_reg[16]) noexcept {
    const uint32_t j_base = wave_id * 16U;
    const uint32_t i0 = lane * 4U;
    #pragma unroll
    for (uint32_t r = 0; r < 16U; ++r) {
        *reinterpret_cast<float4*>(s_head + (j_base + r) * 128U + i0) = s_reg[r];
    }
}

// Pure in-register 1-step Gated DeltaNet state update (for gdn_replay prefix commit)
XCAL_DEVICE XCAL_ALWAYS_INLINE void gdn_reg_replay_step(
    float4 s_reg[16],
    const float* __restrict__ s_k,
    const float* __restrict__ s_v,
    float g_val,
    float beta_sig,
    uint32_t wave_id,
    uint32_t lane) noexcept {
    const float gamma = expf(g_val);
    const float4 kv = *reinterpret_cast<const float4*>(s_k + lane * 4U);
    const uint32_t j_base = wave_id * 16U;
    #pragma unroll
    for (uint32_t r = 0; r < 16U; ++r) {
        float4 sr = s_reg[r];
        sr.x *= gamma;
        sr.y *= gamma;
        sr.z *= gamma;
        sr.w *= gamma;
        const float dot = (sr.x * kv.x + sr.y * kv.y) + (sr.z * kv.z + sr.w * kv.w);
        const float v_hat = wave32_sum_f32(dot);
        const float delta = (s_v[j_base + r] - v_hat) * beta_sig;
        sr.x += kv.x * delta;
        sr.y += kv.y * delta;
        sr.z += kv.z * delta;
        sr.w += kv.w * delta;
        s_reg[r] = sr;
    }
}
#endif

// ----------------------------------------------------------------------------
// 2A. Explicit Replay Flush Kernel (commits pending stashed tokens onto d_state_s)
//     Grid: (32), Block: 256 threads
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_gdn_commit_replay_32h(
    float* __restrict__ state_s,
    const float* __restrict__ stash_rd,
    uint32_t n_prefix) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ XCAL_SECTOR_ALIGN float s_k[128];
    __shared__ XCAL_SECTOR_ALIGN float s_v[128];
    __shared__ float s_gb[2];

    const uint32_t h = blockIdx.x;
    const uint32_t h_k = h & 15U;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    float* s_head = state_s + static_cast<std::size_t>(h) * 16384ULL;
    float4 s_reg[16];
    load_head_state_s(s_head, wave_id, lane, s_reg);

    for (uint32_t p = 0; p < n_prefix; ++p) {
        const float* row = stash_rd + static_cast<std::size_t>(p) * kGdnStashRowFloats;
        if (tid < 128U) {
            s_k[tid] = row[h_k * 128U + tid];
        } else {
            const uint32_t vi = tid - 128U;
            s_v[vi] = row[kStashOffV + h * 128U + vi];
        }
        if (tid == 0U) {
            s_gb[0] = row[kStashOffG + h];
            s_gb[1] = row[kStashOffB + h];
        }
        __syncthreads();
        gdn_reg_replay_step(s_reg, s_k, s_v, s_gb[0], s_gb[1], wave_id, lane);
        __syncthreads();
    }

    store_head_state_s(s_head, wave_id, lane, s_reg);
#else
    (void)state_s; (void)stash_rd; (void)n_prefix;
#endif
}

struct GdnStepKernelArgs {
    const float* qkv_gate;       // [T, 12288]
    const float* ba;             // [T, 64]
    const float* w_dt_bias;      // [32]
    const float* w_ssm_a;        // [32]
    const float* w_conv1d;       // [8192, 4]
    const float* w_ssm_norm;     // [128]

    float* state_s;              // [32, 128, 128]
    float* stash_pingpong;       // [2, gdn_window, 6208]
    float* conv_bank0;           // [n_slots, 3, 8192]
    float* conv_bank1;           // [n_slots, 3, 8192]
    float* final_output;         // [T, 4096]

    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t gdn_window;
    uint32_t host_replay_n;
    uint32_t host_stash_half;
    uint32_t host_defer_commit;
    uint32_t host_conv_bank;
    uint32_t host_conv_read_slot;
    uint32_t host_update_state;
    float eps;
    const GdnReplayCtlDev* d_ctl;

    // Optional debug taps (all nullptr on fast path)
    float* dbg_qkv_mixed;
    float* dbg_z;
    float* dbg_beta_raw;
    float* dbg_alpha_raw;
    float* dbg_beta_sigmoid;
    float* dbg_a_softplus;
    float* dbg_gate;
    float* dbg_conv_raw;
    float* dbg_conv_silu;
    float* dbg_q_norm;
    float* dbg_k_norm;
    float* dbg_attn_output;
    float* dbg_final_output;
};

// ----------------------------------------------------------------------------
// 2B. Fused 8->1 Wave32 Gated DeltaNet Kernel (k_gdn_step_32h)
//     Grid: (32) [1 WG per V-head], Block: 256 threads (8 Wave32s, 64 VGPRs/thread for S)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_gdn_step_32h(GdnStepKernelArgs args) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ XCAL_SECTOR_ALIGN float s_q[128];
    __shared__ XCAL_SECTOR_ALIGN float s_k[128];
    __shared__ XCAL_SECTOR_ALIGN float s_v[128];
    __shared__ XCAL_SECTOR_ALIGN float s_o[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_gb[2];

    const uint32_t h = blockIdx.x;
    const uint32_t h_k = h & 15U;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const uint32_t replay_n =
        (args.d_ctl != nullptr) ? args.d_ctl->replay_n_prefix : args.host_replay_n;
    const uint32_t stash_half =
        (args.d_ctl != nullptr) ? args.d_ctl->stash_read_half : args.host_stash_half;
    const uint32_t defer_commit =
        (args.d_ctl != nullptr) ? args.d_ctl->defer_commit : args.host_defer_commit;
    const uint32_t conv_bank =
        (args.d_ctl != nullptr) ? args.d_ctl->conv_bank : args.host_conv_bank;
    const uint32_t conv_read_slot =
        (args.d_ctl != nullptr) ? args.d_ctl->conv_read_slot : args.host_conv_read_slot;
    const uint32_t update_st =
        (args.d_ctl != nullptr) ? args.d_ctl->update_state : args.host_update_state;

    // 1. Load committed 128x128 state matrix S for V-head h into 64 VGPRs/thread
    float* s_head = args.state_s + static_cast<std::size_t>(h) * 16384ULL;
    float4 s_reg[16];
    load_head_state_s(s_head, wave_id, lane, s_reg);

    // 2. Replay surviving accepted tokens from previous gdn_replay window & commit
    if (replay_n > 0U) {
        const float* st_rd =
            args.stash_pingpong +
            static_cast<std::size_t>(stash_half) * args.gdn_window * kGdnStashRowFloats;
        for (uint32_t p = 0; p < replay_n; ++p) {
            const float* row = st_rd + static_cast<std::size_t>(p) * kGdnStashRowFloats;
            if (tid < 128U) {
                s_k[tid] = row[h_k * 128U + tid];
            } else {
                const uint32_t vi = tid - 128U;
                s_v[vi] = row[kStashOffV + h * 128U + vi];
            }
            if (tid == 0U) {
                s_gb[0] = row[kStashOffG + h];
                s_gb[1] = row[kStashOffB + h];
            }
            __syncthreads();
            gdn_reg_replay_step(s_reg, s_k, s_v, s_gb[0], s_gb[1], wave_id, lane);
            __syncthreads();
        }
        if (defer_commit != 0U && update_st != 0U) {
            store_head_state_s(s_head, wave_id, lane, s_reg);
        }
    }

    // 3. Load initial 3-token causal conv1d history & 4-tap conv1d weights
    const float* bank_src = (conv_bank == 0U) ? args.conv_bank0 : args.conv_bank1;
    float* bank_dst = (conv_bank == 0U) ? args.conv_bank1 : args.conv_bank0;
    const std::size_t rd_slot_base =
        static_cast<std::size_t>(conv_read_slot) * kGdnConvHistory * kGdnConvChannels;

    const uint32_t c_q = h_k * 128U + (tid & 127U);
    const uint32_t c_k = kHiddenDim + c_q;
    const uint32_t c_v = 2U * kHiddenDim + h * 128U + (tid & 127U);

    float hi0_0 = 0.0f, hi0_1 = 0.0f, hi0_2 = 0.0f;
    float hi1_0 = 0.0f, hi1_1 = 0.0f, hi1_2 = 0.0f;
    float hc0_0 = 0.0f, hc0_1 = 0.0f, hc0_2 = 0.0f;
    float hc1_0 = 0.0f, hc1_1 = 0.0f, hc1_2 = 0.0f;
    float4 w_conv0{};
    float4 w_conv1{};

    if (tid < 128U) {
        w_conv0 = *reinterpret_cast<const float4*>(args.w_conv1d + c_q * 4U);
        w_conv1 = *reinterpret_cast<const float4*>(args.w_conv1d + c_k * 4U);
        hi0_0 = bank_src[rd_slot_base + 0ULL * kGdnConvChannels + c_q];
        hi0_1 = bank_src[rd_slot_base + 1ULL * kGdnConvChannels + c_q];
        hi0_2 = bank_src[rd_slot_base + 2ULL * kGdnConvChannels + c_q];
        hi1_0 = bank_src[rd_slot_base + 0ULL * kGdnConvChannels + c_k];
        hi1_1 = bank_src[rd_slot_base + 1ULL * kGdnConvChannels + c_k];
        hi1_2 = bank_src[rd_slot_base + 2ULL * kGdnConvChannels + c_k];
        hc0_0 = hi0_0; hc0_1 = hi0_1; hc0_2 = hi0_2;
        hc1_0 = hi1_0; hc1_1 = hi1_1; hc1_2 = hi1_2;
    } else {
        w_conv0 = *reinterpret_cast<const float4*>(args.w_conv1d + c_v * 4U);
        hi0_0 = bank_src[rd_slot_base + 0ULL * kGdnConvChannels + c_v];
        hi0_1 = bank_src[rd_slot_base + 1ULL * kGdnConvChannels + c_v];
        hi0_2 = bank_src[rd_slot_base + 2ULL * kGdnConvChannels + c_v];
        hc0_0 = hi0_0; hc0_1 = hi0_1; hc0_2 = hi0_2;
    }

    const float dt_bias_h = args.w_dt_bias[h];
    const float ssm_a_h = args.w_ssm_a[h];

    // 4. Token-by-token fused conv1d + SiLU + L2Norm + register DeltaNet + gated RMSNorm
    for (uint32_t t = 0; t < args.n_tokens; ++t) {
        const float* ba_t = args.ba + static_cast<std::size_t>(t) * kGdnBetaAlphaWidth;
        const float raw_beta = ba_t[h];
        const float raw_alpha = ba_t[kGdnHeadsV + h];
        const float beta_sig = dev_sigmoid(raw_beta);
        const float a_sp = dev_softplus(raw_alpha + dt_bias_h);
        const float g_val = a_sp * ssm_a_h;

        if (tid == 0U) {
            const std::size_t sh_off = static_cast<std::size_t>(t) * kGdnHeadsV + h;
            if (args.dbg_beta_raw != nullptr) args.dbg_beta_raw[sh_off] = raw_beta;
            if (args.dbg_alpha_raw != nullptr) args.dbg_alpha_raw[sh_off] = raw_alpha;
            if (args.dbg_beta_sigmoid != nullptr) args.dbg_beta_sigmoid[sh_off] = beta_sig;
            if (args.dbg_a_softplus != nullptr) args.dbg_a_softplus[sh_off] = a_sp;
            if (args.dbg_gate != nullptr) args.dbg_gate[sh_off] = g_val;
        }

        const float* qkv_t = args.qkv_gate + static_cast<std::size_t>(t) * kGdnQkvGateWidth;
        float silu_q = 0.0f;
        float silu_k = 0.0f;

        if (tid < 128U) {
            const float x_q = qkv_t[c_q];
            const float x_k = qkv_t[c_k];
            float raw_q = 0.0f;
            float raw_k = 0.0f;
            {
                #pragma clang fp contract(off)
                raw_q = (((0.0f + hc0_0 * w_conv0.x) + hc0_1 * w_conv0.y) +
                         hc0_2 * w_conv0.z) + x_q * w_conv0.w;
                raw_k = (((0.0f + hc1_0 * w_conv1.x) + hc1_1 * w_conv1.y) +
                         hc1_2 * w_conv1.z) + x_k * w_conv1.w;
            }
            hc0_0 = hc0_1; hc0_1 = hc0_2; hc0_2 = x_q;
            hc1_0 = hc1_1; hc1_1 = hc1_2; hc1_2 = x_k;

            silu_q = dev_silu(raw_q);
            silu_k = dev_silu(raw_k);

            if (h < 16U) {
                const std::size_t base8k = static_cast<std::size_t>(t) * kGdnConvChannels;
                if (args.dbg_qkv_mixed != nullptr) {
                    args.dbg_qkv_mixed[base8k + c_q] = x_q;
                    args.dbg_qkv_mixed[base8k + c_k] = x_k;
                }
                if (args.dbg_conv_raw != nullptr) {
                    args.dbg_conv_raw[base8k + c_q] = raw_q;
                    args.dbg_conv_raw[base8k + c_k] = raw_k;
                }
                if (args.dbg_conv_silu != nullptr) {
                    args.dbg_conv_silu[base8k + c_q] = silu_q;
                    args.dbg_conv_silu[base8k + c_k] = silu_k;
                }
            }

            const float sq_q = wave32_sum_f32(silu_q * silu_q);
            const float sq_k = wave32_sum_f32(silu_k * silu_k);
            if (lane == 0U) {
                s_red_q[wave_id] = sq_q;
                s_red_k[wave_id] = sq_k;
            }
        } else {
            const uint32_t vi = tid - 128U;
            const float x_v = qkv_t[c_v];
            float raw_v = 0.0f;
            {
                #pragma clang fp contract(off)
                raw_v = (((0.0f + hc0_0 * w_conv0.x) + hc0_1 * w_conv0.y) +
                         hc0_2 * w_conv0.z) + x_v * w_conv0.w;
            }
            hc0_0 = hc0_1; hc0_1 = hc0_2; hc0_2 = x_v;

            const float silu_v = dev_silu(raw_v);
            s_v[vi] = silu_v;

            const std::size_t base8k = static_cast<std::size_t>(t) * kGdnConvChannels;
            if (args.dbg_qkv_mixed != nullptr) args.dbg_qkv_mixed[base8k + c_v] = x_v;
            if (args.dbg_conv_raw != nullptr) args.dbg_conv_raw[base8k + c_v] = raw_v;
            if (args.dbg_conv_silu != nullptr) args.dbg_conv_silu[base8k + c_v] = silu_v;
        }
        __syncthreads();

        // Per-head Q/K L2Norm: ggml_scale(ggml_rms_norm(x, eps / 128), 1 / sqrt(128))
        if (tid < 128U) {
            const float sum_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            const float sum_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
            const float inv_q = rsqrtf(sum_q * (1.0f / 128.0f) + (args.eps * (1.0f / 128.0f)));
            const float inv_k = rsqrtf(sum_k * (1.0f / 128.0f) + (args.eps * (1.0f / 128.0f)));
            const float qn = (silu_q * inv_q) * kInvSqrt128;
            const float kn = (silu_k * inv_k) * kInvSqrt128;
            s_q[tid] = qn;
            s_k[tid] = kn;

            if (h < 16U) {
                const std::size_t qk_off =
                    static_cast<std::size_t>(t) * kHiddenDim + h * 128U + tid;
                if (args.dbg_q_norm != nullptr) args.dbg_q_norm[qk_off] = qn;
                if (args.dbg_k_norm != nullptr) args.dbg_k_norm[qk_off] = kn;
            }
        }

        // Stash post-L2Norm (k, v, g, beta) into opposite ping-pong half for gdn_replay
        if (defer_commit != 0U && update_st != 0U) {
            float* st_wr =
                args.stash_pingpong +
                static_cast<std::size_t>((1U - stash_half) * args.gdn_window + t) * kGdnStashRowFloats;
            if (h < 16U && tid < 128U) {
                st_wr[h * 128U + tid] = s_k[tid];
            }
            if (tid >= 128U) {
                const uint32_t vi = tid - 128U;
                st_wr[kStashOffV + h * 128U + vi] = s_v[vi];
            }
            if (tid == 0U) {
                st_wr[kStashOffG + h] = g_val;
                st_wr[kStashOffB + h] = beta_sig;
            }
        }
        __syncthreads();

        // Register-resident 128x128 DeltaNet update & scaled query readout
        const float gamma = expf(g_val);
        const float4 kv = *reinterpret_cast<const float4*>(s_k + lane * 4U);
        const float4 qv = *reinterpret_cast<const float4*>(s_q + lane * 4U);
        const uint32_t j_base = wave_id * 16U;
        #pragma unroll
        for (uint32_t r = 0; r < 16U; ++r) {
            float4 sr = s_reg[r];
            sr.x *= gamma;
            sr.y *= gamma;
            sr.z *= gamma;
            sr.w *= gamma;
            const float dot_k = (sr.x * kv.x + sr.y * kv.y) + (sr.z * kv.z + sr.w * kv.w);
            const float v_hat = wave32_sum_f32(dot_k);
            const float delta = (s_v[j_base + r] - v_hat) * beta_sig;
            sr.x += kv.x * delta;
            sr.y += kv.y * delta;
            sr.z += kv.z * delta;
            sr.w += kv.w * delta;
            s_reg[r] = sr;

            const float dot_q = (sr.x * qv.x + sr.y * qv.y) + (sr.z * qv.z + sr.w * qv.w);
            const float o_j = wave32_sum_f32(dot_q) * kInvSqrt128;
            if (lane == 0U) {
                s_o[j_base + r] = o_j;
            }
        }
        __syncthreads();

        // Wave 0 executes RMSNorm_128(o) * w_ssm_norm * sigmoid(z) -> final_output
        if (wave_id == 0U) {
            const uint32_t i0 = lane * 4U;
            const std::size_t out_off =
                static_cast<std::size_t>(t) * kGdnInnerWidth + h * 128U + i0;
            const float4 ov = *reinterpret_cast<const float4*>(s_o + i0);
            if (args.dbg_attn_output != nullptr) {
                *reinterpret_cast<float4*>(args.dbg_attn_output + out_off) = ov;
            }
            const float sq = (ov.x * ov.x + ov.y * ov.y) + (ov.z * ov.z + ov.w * ov.w);
            const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 128.0f) + args.eps);
            const float4 nw = *reinterpret_cast<const float4*>(args.w_ssm_norm + i0);
            const float4 zv = *reinterpret_cast<const float4*>(
                qkv_t + kGdnConvChannels + h * 128U + i0);
            if (args.dbg_z != nullptr) {
                *reinterpret_cast<float4*>(args.dbg_z + out_off) = zv;
            }

            float4 out4;
            out4.x = ((ov.x * inv_rms) * nw.x) * dev_sigmoid(zv.x);
            out4.y = ((ov.y * inv_rms) * nw.y) * dev_sigmoid(zv.y);
            out4.z = ((ov.z * inv_rms) * nw.z) * dev_sigmoid(zv.z);
            out4.w = ((ov.w * inv_rms) * nw.w) * dev_sigmoid(zv.w);
            *reinterpret_cast<float4*>(args.final_output + out_off) = out4;
            if (args.dbg_final_output != nullptr && args.dbg_final_output != args.final_output) {
                *reinterpret_cast<float4*>(args.dbg_final_output + out_off) = out4;
            }
        }

        if (t + 1U < args.n_tokens) {
            __syncthreads();
        }
    }

    // 5. Epilogue: immediate state commit (when !defer_commit) & multi-slot conv writeback
    if (defer_commit == 0U && update_st != 0U) {
        store_head_state_s(s_head, wave_id, lane, s_reg);
    }

    if (update_st != 0U) {
        auto pick3 = [](uint32_t idx, float a0, float a1, float a2) noexcept -> float {
            return (idx == 0U) ? a0 : ((idx == 1U) ? a1 : a2);
        };
        for (uint32_t slot = 0; slot < args.n_slots; ++slot) {
            const uint32_t s_idx = (args.n_tokens > slot) ? (args.n_tokens - slot) : 0U;
            const std::size_t dst_slot_base =
                static_cast<std::size_t>(slot) * kGdnConvHistory * kGdnConvChannels;
            if (tid < 128U) {
                if (h < 16U) {
                    #pragma unroll
                    for (uint32_t s = 0; s < kGdnConvHistory; ++s) {
                        const uint32_t pos = s_idx + s;
                        const float vq =
                            (pos < kGdnConvHistory)
                                ? pick3(pos, hi0_0, hi0_1, hi0_2)
                                : args.qkv_gate[static_cast<std::size_t>(pos - kGdnConvHistory) *
                                                    kGdnQkvGateWidth +
                                                c_q];
                        const float vk =
                            (pos < kGdnConvHistory)
                                ? pick3(pos, hi1_0, hi1_1, hi1_2)
                                : args.qkv_gate[static_cast<std::size_t>(pos - kGdnConvHistory) *
                                                    kGdnQkvGateWidth +
                                                c_k];
                        bank_dst[dst_slot_base + static_cast<std::size_t>(s) * kGdnConvChannels + c_q] = vq;
                        bank_dst[dst_slot_base + static_cast<std::size_t>(s) * kGdnConvChannels + c_k] = vk;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t s = 0; s < kGdnConvHistory; ++s) {
                    const uint32_t pos = s_idx + s;
                    const float vv =
                        (pos < kGdnConvHistory)
                            ? pick3(pos, hi0_0, hi0_1, hi0_2)
                            : args.qkv_gate[static_cast<std::size_t>(pos - kGdnConvHistory) *
                                                kGdnQkvGateWidth +
                                            c_v];
                    bank_dst[dst_slot_base + static_cast<std::size_t>(s) * kGdnConvChannels + c_v] = vv;
                }
            }
        }
    }
#else
    (void)args;
#endif
}

}  // namespace

// ============================================================================
// 3. Public Host API: commit_pending, gdn_step_32h, Sublayer & Full Layer
// ============================================================================

hipError_t GdnLayerStateGpu::commit_pending(hipStream_t stream) noexcept {
    if (d_state_s == nullptr || d_stash_pingpong == nullptr ||
        d_conv_banks[0] == nullptr || d_conv_banks[1] == nullptr) {
        return hipErrorInvalidValue;
    }
    if (replay_pending > 0U) {
        const float* st_rd =
            d_stash_pingpong +
            static_cast<std::size_t>(stash_half) * gdn_window() * kGdnStashRowFloats;
        k_gdn_commit_replay_32h<<<dim3(kGdnHeadsV), dim3(256), 0, stream>>>(
            d_state_s, st_rd, replay_pending);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        replay_pending = 0U;
    }
    if (conv_read_slot != 0U) {
        const std::size_t slot_floats = static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels;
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

hipError_t gdn_step_32h_gpu(const float* d_qkv_gate,
                            const float* d_ba,
                            uint32_t n_tokens,
                            const GdnAttnWeightsGpu& weights,
                            GdnLayerStateGpu& state,
                            float* d_final_output,
                            float eps,
                            const GdnReplayCtlDev* d_ctl,
                            const GdnDebugOutputsGpu* dbg,
                            hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_qkv_gate == nullptr || d_ba == nullptr || d_final_output == nullptr ||
        weights.w_ssm_dt_bias_f32 == nullptr || weights.w_ssm_a_f32 == nullptr ||
        weights.w_ssm_conv1d_f32 == nullptr || weights.w_ssm_norm_f32 == nullptr ||
        state.d_state_s == nullptr || state.d_stash_pingpong == nullptr ||
        state.d_conv_banks[0] == nullptr || state.d_conv_banks[1] == nullptr) {
        return hipErrorInvalidValue;
    }

    const bool use_defer = state.replay_enabled && (n_tokens <= state.gdn_window());

    GdnStepKernelArgs args{};
    args.qkv_gate = d_qkv_gate;
    args.ba = d_ba;
    args.w_dt_bias = weights.w_ssm_dt_bias_f32;
    args.w_ssm_a = weights.w_ssm_a_f32;
    args.w_conv1d = weights.w_ssm_conv1d_f32;
    args.w_ssm_norm = weights.w_ssm_norm_f32;
    args.state_s = state.d_state_s;
    args.stash_pingpong = state.d_stash_pingpong;
    args.conv_bank0 = state.d_conv_banks[0];
    args.conv_bank1 = state.d_conv_banks[1];
    args.final_output = d_final_output;
    args.n_tokens = n_tokens;
    args.n_slots = state.num_slots();
    args.gdn_window = state.gdn_window();
    args.host_replay_n = state.replay_pending;
    args.host_stash_half = state.stash_half;
    args.host_defer_commit = use_defer ? 1U : 0U;
    args.host_conv_bank = state.conv_bank;
    args.host_conv_read_slot = state.conv_read_slot;
    args.host_update_state = 1U;
    args.eps = eps;
    args.d_ctl = d_ctl;

    if (dbg != nullptr) {
        args.dbg_qkv_mixed = dbg->d_qkv_mixed;
        args.dbg_z = dbg->d_z;
        args.dbg_beta_raw = dbg->d_beta_raw;
        args.dbg_alpha_raw = dbg->d_alpha_raw;
        args.dbg_beta_sigmoid = dbg->d_beta_sigmoid;
        args.dbg_a_softplus = dbg->d_a_softplus;
        args.dbg_gate = dbg->d_gate;
        args.dbg_conv_raw = dbg->d_conv_raw;
        args.dbg_conv_silu = dbg->d_conv_silu;
        args.dbg_q_norm = dbg->d_q_norm;
        args.dbg_k_norm = dbg->d_k_norm;
        args.dbg_attn_output = dbg->d_attn_output;
        args.dbg_final_output = dbg->d_final_output;
    }

    k_gdn_step_32h<<<dim3(kGdnHeadsV), dim3(256), 0, stream>>>(args);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (d_ctl == nullptr) {
        state.conv_bank ^= 1U;
        state.conv_read_slot = 0U;
        if (use_defer) {
            state.stash_half ^= 1U;
            state.replay_pending = n_tokens;
        } else {
            state.replay_pending = 0U;
        }
    }
    return hipSuccess;
}

hipError_t gdn_attn_sublayer_decode_gpu(const float* d_res_hc_in,
                                        uint32_t n_tokens,
                                        const HcMixWeightsGpu& hc_attn,
                                        const GdnAttnWeightsGpu& gdn_weights,
                                        GdnLayerStateGpu& gdn_state,
                                        GdnDecodeWorkspaceGpu& ws,
                                        float* d_res_hc_out,
                                        float eps,
                                        HcPrecisionMode hc_prec,
                                        const GdnReplayCtlDev* d_ctl,
                                        const GdnDebugOutputsGpu* dbg,
                                        hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_res_hc_out == nullptr ||
        gdn_weights.w_qkv_gate_bf16 == nullptr || ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }

    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_res_hc_in, n_tokens, hc_attn, ws.hc_ws, ws.d_mixed, ws.d_inject, eps, hc_prec, stream));
    if (dbg != nullptr) {
        if (dbg->d_hc_attn_mixed != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_hc_attn_mixed, ws.d_mixed,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyDeviceToDevice, stream));
        }
        if (dbg->d_hc_attn_inject != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_hc_attn_inject, ws.d_inject,
                static_cast<std::size_t>(n_tokens) * kHcStreams * sizeof(float),
                hipMemcpyDeviceToDevice, stream));
        }
    }

    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        gdn_weights.w_qkv_gate_bf16, kGdnQkvGateWidth, kHiddenDim,
        ws.d_mixed, n_tokens, ws.d_qkv_gate, nullptr, 0, stream));

    XCAL_HIP_RETURN_IF_ERR(gemv_q8s_decode_gpu(
        gdn_weights.w_ssm_beta_alpha_q8, ws.d_mixed, ws.d_x_qs, ws.d_x_d,
        n_tokens, ws.d_ba, nullptr, 0, stream));

    XCAL_HIP_RETURN_IF_ERR(gdn_step_32h_gpu(
        ws.d_qkv_gate, ws.d_ba, n_tokens, gdn_weights, gdn_state,
        ws.d_final_out, eps, d_ctl, dbg, stream));

    if (gdn_weights.ssm_out_is_q8) {
        XCAL_HIP_RETURN_IF_ERR(gemv_q8s_decode_gpu(
            gdn_weights.w_ssm_out_q8, ws.d_final_out, ws.d_x_qs, ws.d_x_d,
            n_tokens, ws.d_ssm_out, nullptr, 0, stream));
    } else {
        if (gdn_weights.w_ssm_out_bf16 == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
            gdn_weights.w_ssm_out_bf16, kHiddenDim, kGdnInnerWidth,
            ws.d_final_out, n_tokens, ws.d_ssm_out, nullptr, 0, stream));
    }

    if (dbg != nullptr && dbg->d_linear_attn_out != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            dbg->d_linear_attn_out, ws.d_ssm_out,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }

    XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
        d_res_hc_in, ws.d_ssm_out, ws.d_inject, n_tokens, d_res_hc_out, stream));
    if (dbg != nullptr && dbg->d_hc_attn_combine != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            dbg->d_hc_attn_combine, d_res_hc_out,
            static_cast<std::size_t>(n_tokens) * kHcTotalWidth * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }
    return hipSuccess;
}

hipError_t gdn_layer_forward_decode(const float* d_res_hc_in,
                                    const float* d_ple_embd,
                                    uint32_t n_tokens,
                                    const GdnFullLayerWeightsGpu& layer_w,
                                    GdnLayerStateGpu& gdn_state,
                                    PleConvStateGpu* ple_state,
                                    GdnDecodeWorkspaceGpu& ws,
                                    MoeRoutePartition* h_pinned_part,
                                    MoeRoutePartition* d_pinned_part,
                                    const PackLoader* pack,
                                    const TrunkExpertArena* trunk_arena,
                                    VnniMoEWorkspace& cpu_ws,
                                    CpuThreadPool& cpu_pool,
                                    float* d_res_hc_out,
                                    float eps,
                                    HcPrecisionMode hc_prec,
                                    const GdnDebugOutputsGpu* dbg,
                                    hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_res_hc_out == nullptr ||
        h_pinned_part == nullptr || d_pinned_part == nullptr ||
        (pack == nullptr && trunk_arena == nullptr) || ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }

    const float* d_attn_in = d_res_hc_in;
    if (layer_w.has_ple) {
        if (d_ple_embd == nullptr || ple_state == nullptr) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(ple_inject_l1_gpu(
            d_res_hc_in, d_ple_embd, n_tokens, layer_w.ple, *ple_state, ws.ple_ws,
            ws.d_res_tmp, eps, nullptr, (dbg != nullptr) ? &dbg->ple : nullptr, stream));
        d_attn_in = ws.d_res_tmp;
    }

    // 1. Pre-Attn HC Mix + GDN Token Mixer + Post-Attn HC Combine -> ws.d_res_tmp
    XCAL_HIP_RETURN_IF_ERR(gdn_attn_sublayer_decode_gpu(
        d_attn_in, n_tokens, layer_w.hc_attn, layer_w.gdn, gdn_state,
        ws, ws.d_res_tmp, eps, hc_prec, nullptr, dbg, stream));

    // 2. Pre-FFN HC Mix + BF16 Router + BF16 Shared Expert
    const LayerFfnWeightsGpu& ffn = layer_w.ffn;
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        ws.d_res_tmp, n_tokens, ffn.hc_ffn, ws.hc_ws, ws.d_mixed, ws.d_inject, eps, hc_prec, stream));
    if (dbg != nullptr && dbg->d_hc_ffn_mixed != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            dbg->d_hc_ffn_mixed, ws.d_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }

    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        ffn.w_gate_inp_bf16, kNumExperts, kHiddenDim,
        ws.d_mixed, n_tokens, ws.d_logits, nullptr, 0, stream));
    if (dbg != nullptr && dbg->d_ffn_logits != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            dbg->d_ffn_logits, ws.d_logits,
            static_cast<std::size_t>(n_tokens) * kNumExperts * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }

    XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_gpu(
        ffn.w_shexp_gate_up_bf16, ffn.w_shexp_down_bf16, ffn.w_shexp_gate_inp_f32,
        ws.d_mixed, n_tokens, kHiddenDim, kSharedExpertFfnDim,
        ws.d_gu_tmp, ws.d_h_f32, ws.d_shexp_gated,
        (dbg != nullptr && dbg->d_ffn_shexp != nullptr) ? ws.d_shexp_raw : nullptr,
        stream));
    if (dbg != nullptr) {
        if (dbg->d_ffn_shexp != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_ffn_shexp, ws.d_shexp_raw,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyDeviceToDevice, stream));
        }
        if (dbg->d_ffn_shexp_gated != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_ffn_shexp_gated, ws.d_shexp_gated,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyDeviceToDevice, stream));
        }
    }

    // 3. Hybrid GPU Hot-Cache + CPU AVX-VNNI Routed MoE (supports any n_tokens via 5-tok slices)
    bool any_gpu_experts = false;
    bool any_cpu_experts = false;
    XCAL_HIP_RETURN_IF_ERR(
        hipMemsetAsync(ws.d_gpu_moe, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    XCAL_HIP_RETURN_IF_ERR(
        hipMemsetAsync(ws.d_cpu_moe, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));

    float h_x_slice[kMaxVerifyTokens * kHiddenDim]{};
    float h_cpu_out[kMaxVerifyTokens * kHiddenDim]{};
    ExpertViewPair cviews[MoeRoutePartition::kMaxUnique]{};

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += kMaxVerifyTokens) {
        const uint32_t kt = std::min<uint32_t>(kMaxVerifyTokens, n_tokens - t0);
        const float* d_x_sub = ws.d_mixed + static_cast<std::size_t>(t0) * kHiddenDim;
        const float* d_lg_sub = ws.d_logits + static_cast<std::size_t>(t0) * kNumExperts;
        int32_t* d_tk_sub = ws.d_topk_ids + static_cast<std::size_t>(t0) * kNumExpertsUsed;
        float* d_tw_sub = ws.d_topk_w + static_cast<std::size_t>(t0) * kNumExpertsUsed;

        XCAL_HIP_RETURN_IF_ERR(moe_route_part_gpu(
            d_lg_sub, kt, ffn.d_vram_slot_map, d_tk_sub, d_tw_sub,
            d_pinned_part, nullptr, 0, stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_x_slice, d_x_sub,
            static_cast<std::size_t>(kt) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));

        if (h_pinned_part->num_gpu_experts > 0U &&
            ffn.h_hot_gate_up != nullptr && ffn.h_hot_down != nullptr) {
            any_gpu_experts = true;
            XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_gpu(
                d_x_sub, kt, kHiddenDim, ws.d_x_qs, ws.d_x_d, stream));
            float* d_gmoe_sub = ws.d_gpu_moe + static_cast<std::size_t>(t0) * kHiddenDim;
            for (uint32_t m = 0; m < h_pinned_part->num_gpu_experts; ++m) {
                const int32_t slot = h_pinned_part->gpu_vram_slots[m];
                const float* d_w_m = d_pinned_part->gpu_weights + m * kt;
                XCAL_HIP_RETURN_IF_ERR(swiglu_expert_q8s_gpu(
                    ffn.h_hot_gate_up[slot], ffn.h_hot_down[slot],
                    ws.d_x_qs, ws.d_x_d, kt,
                    ws.d_gu_tmp, ws.d_h_qs, ws.d_h_d,
                    d_gmoe_sub, d_w_m, /*accumulate=*/true, stream));
            }
        }

        if (h_pinned_part->num_cpu_experts > 0U) {
            any_cpu_experts = true;
            if (trunk_arena != nullptr && trunk_arena->is_loaded()) {
                RoutedMoEBatch rbatch{};
                rbatch.n_tokens = kt;
                rbatch.num_unique_experts = h_pinned_part->num_cpu_experts;
                for (uint32_t m = 0; m < h_pinned_part->num_cpu_experts; ++m) {
                    rbatch.expert_ids[m] = h_pinned_part->cpu_expert_ids[m];
                }
                std::memcpy(rbatch.weights.data(), h_pinned_part->cpu_weights,
                            static_cast<std::size_t>(h_pinned_part->num_cpu_experts) * kt * sizeof(float));
                run_vnni_q8_moe_layer(
                    *trunk_arena, layer_w.layer_idx, rbatch, h_x_slice, h_cpu_out,
                    cpu_ws, cpu_pool, /*accumulate_into_out=*/false);
            } else {
                for (uint32_t m = 0; m < h_pinned_part->num_cpu_experts; ++m) {
                    const uint32_t eid = h_pinned_part->cpu_expert_ids[m];
                    cviews[m] = {pack->trunk_expert_gate_up(layer_w.layer_idx, eid),
                                 pack->trunk_expert_down(layer_w.layer_idx, eid)};
                }
                run_vnni_q8_moe_views(
                    cviews, h_pinned_part->cpu_weights, h_pinned_part->num_cpu_experts,
                    h_x_slice, kt, h_cpu_out, cpu_ws, cpu_pool, /*accumulate_into_out=*/false);
            }
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_cpu_moe + static_cast<std::size_t>(t0) * kHiddenDim,
                h_cpu_out,
                static_cast<std::size_t>(kt) * kHiddenDim * sizeof(float),
                hipMemcpyHostToDevice, stream));
        }
    }

    if (dbg != nullptr) {
        if (dbg->d_ffn_topk_ids != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_ffn_topk_ids, ws.d_topk_ids,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(int32_t),
                hipMemcpyDeviceToDevice, stream));
        }
        if (dbg->d_ffn_topk_weights != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                dbg->d_ffn_topk_weights, ws.d_topk_w,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(float),
                hipMemcpyDeviceToDevice, stream));
        }
    }

    // 4. Fused Routed + Shared Expert Merge & Post-FFN HC Combine -> l_last-{il}
    XCAL_HIP_RETURN_IF_ERR(moe_merge_gpu(
        any_gpu_experts ? ws.d_gpu_moe : nullptr,
        any_cpu_experts ? ws.d_cpu_moe : nullptr,
        ws.d_shexp_gated, n_tokens, kHiddenDim, ws.d_ffn_out,
        ws.d_res_tmp, ws.d_inject, d_res_hc_out, stream));

    if (dbg != nullptr && dbg->d_ffn_out != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            dbg->d_ffn_out, ws.d_ffn_out,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }
    return hipSuccess;
}

}  // namespace xcal
