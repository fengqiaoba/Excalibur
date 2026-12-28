#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. Constants for Layer-1 PLE Injection & 30-Layer Gated DeltaNet (GDN)
// ============================================================================

inline constexpr uint32_t kPleConvHistory = (kPleConvKernel - 1U) * kPleConvDilation;  // 9
inline constexpr uint32_t kGdnConvHistory = kGdnConvKernel - 1U;                       // 3
inline constexpr uint32_t kGdnStashRowFloats =
    kHiddenDim + kGdnInnerWidth + kGdnHeadsV + kGdnHeadsV;                             // 6208
inline constexpr uint32_t kDefaultMaxRollback = kMaxVerifyTokens;                      // 5

// Broadcasts token embeddings d_tok_embd [n_tokens, 2048] across 4 HC streams -> [n_tokens, 4, 2048].
hipError_t hc_init_from_embd_gpu(const float* d_tok_embd,
                                 uint32_t n_tokens,
                                 float* d_out_res_hc,
                                 hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 2. Layer-1 PLE Injection Module (blk.1, docs/03-FORWARD-PASS-MATH.md §2a.3)
// ============================================================================

struct PleLayerWeightsGpu {
    const bf16_t* w_ple_value_bf16 = nullptr;     // [2048, 2048] BF16 (ne=[2048, 2048])
    const bf16_t* w_ple_key_bf16 = nullptr;       // [8192, 2048] BF16 (ne=[2048, 8192])
    const bf16_t* w_ple_vk_fused_bf16 = nullptr;  // Optional [10240, 2048] BF16 fused [value; key]
    const float* w_norm_key_f32 = nullptr;        // [8192] = [4, 2048] F32
    const float* w_norm_query_f32 = nullptr;      // [8192] = [4, 2048] F32
    const float* w_norm_conv_f32 = nullptr;       // [8192] = [4, 2048] F32
    const float* w_conv1d_f32 = nullptr;          // [8192, 4] F32 (ne=[4, 8192])
};

// Optional device-resident control block for HIP Graph capture (M4.1/M5.1)
struct alignas(16) PleConvCtlDev {
    uint32_t conv_bank = 0;       // Active read bank (0 or 1); writes go to (1 - conv_bank)
    uint32_t conv_read_slot = 0;  // Rollback slot index in [0..max_rollback]
    uint32_t update_state = 1;    // 1: update trailing 9-token rollback slots
    uint32_t reserved0 = 0;
};

// Double-buffered multi-slot persistent conv state for blk.1 PLE dilated conv (K=4, D=3, H=9).
// Each bank stores [n_slots, 9, 8192] contiguous in channel dim for 128-bit coalesced GPU loads.
struct PleConvStateGpu {
    float* d_conv_banks[2]{nullptr, nullptr};
    uint32_t max_rollback = kDefaultMaxRollback;
    uint32_t conv_bank = 0;
    uint32_t conv_read_slot = 0;

    constexpr uint32_t num_slots() const noexcept { return 1U + max_rollback; }

    static constexpr std::size_t bank_floats(uint32_t max_rb = kDefaultMaxRollback) noexcept {
        return static_cast<std::size_t>(1U + max_rb) * kPleConvHistory * kHcTotalWidth;
    }

    static constexpr std::size_t required_bytes(uint32_t max_rb = kDefaultMaxRollback) noexcept {
        const std::size_t b = align_up(bank_floats(max_rb) * sizeof(float), 128);
        return 2ULL * b;
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_rb = kDefaultMaxRollback) noexcept;
    hipError_t reset(hipStream_t stream = nullptr) noexcept;
    bool rollback(uint32_t n_reject) noexcept;
    hipError_t commit_pending(hipStream_t stream = nullptr) noexcept;

    const float* current_slot_dev_ptr() const noexcept {
        return d_conv_banks[conv_bank] +
               static_cast<std::size_t>(conv_read_slot) * kPleConvHistory * kHcTotalWidth;
    }
};

struct PleWorkspaceGpu {
    float* d_vk_f32 = nullptr;      // [max_tokens, 10240] (v[2048] + k_raw[8192])
    float* d_gated_f32 = nullptr;   // [max_tokens, 8192]
    float* d_u_norm_f32 = nullptr;  // [max_tokens, 8192]
    uint32_t max_tokens = 0;

    static constexpr std::size_t required_bytes(uint32_t max_tok) noexcept {
        const std::size_t t = max_tok;
        return align_up(t * (kHiddenDim + kHcTotalWidth) * sizeof(float), 128) +
               align_up(t * kHcTotalWidth * sizeof(float), 128) +
               align_up(t * kHcTotalWidth * sizeof(float), 128);
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept;
};

struct PleDebugOutputsGpu {
    float* d_ple_gate = nullptr;         // [n_tokens, 4]      -> ple_gate-1
    float* d_ple_gated_value = nullptr;  // [n_tokens, 8192]   -> ple_gated_value-1
    float* d_ple_conv_out = nullptr;     // [n_tokens, 8192]   -> ple_conv_out-1
};

// Executes full blk.1 PLE injection:
//   ple_{value,key} -> grouped RMSNorm key/query dot -> signed-sqrt sigmoid gate ->
//   gated value + grouped RMSNorm -> K=4, D=3 causal dilated conv1d + SiLU -> 2-term residual add.
// Safe for in-place execution (d_res_hc_out == d_res_hc_in).
hipError_t ple_inject_l1_gpu(const float* d_res_hc_in,
                             const float* d_ple_embd,
                             uint32_t n_tokens,
                             const PleLayerWeightsGpu& weights,
                             PleConvStateGpu& state,
                             PleWorkspaceGpu& ws,
                             float* d_res_hc_out,
                             float eps = kRmsNormEps,
                             const PleConvCtlDev* d_ctl = nullptr,
                             const PleDebugOutputsGpu* dbg = nullptr,
                             hipStream_t stream = nullptr) noexcept;

// Executes Stage 2 of blk.1 PLE given pre-computed gated values [n_tokens, 4, 2048]:
//   grouped RMSNorm_2048(d_gated, w_norm_conv) -> K=4, D=3 causal dilated conv1d + SiLU ->
//   2-term residual add + multi-slot conv state update.
hipError_t ple_conv_residual_from_gated_gpu(const float* d_res_hc_in,
                                            const float* d_gated_in,
                                            uint32_t n_tokens,
                                            const PleLayerWeightsGpu& weights,
                                            PleConvStateGpu& state,
                                            PleWorkspaceGpu& ws,
                                            float* d_res_hc_out,
                                            float eps = kRmsNormEps,
                                            const PleConvCtlDev* d_ctl = nullptr,
                                            float* d_out_ple_conv = nullptr,
                                            hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 3. Gated DeltaNet (GDN) Recurrent Layer & gdn_replay (docs/03 §2c & §2h)
// ============================================================================

struct GdnAttnWeightsGpu {
    const bf16_t* w_qkv_gate_bf16 = nullptr;     // [12288, 2048] BF16 ([QKV(8192); Gate z(4096)])
    Q8_0SView w_ssm_beta_alpha_q8{};             // [64, 2048] Q8_0S ([Beta(32); Alpha(32)])
    const float* w_ssm_dt_bias_f32 = nullptr;    // [32] F32
    const float* w_ssm_a_f32 = nullptr;          // [32] F32 (-exp(A_log) < 0)
    const float* w_ssm_conv1d_f32 = nullptr;     // [8192, 4] F32 (ne=[4, 8192])
    const float* w_ssm_norm_f32 = nullptr;       // [128] F32
    bool ssm_out_is_q8 = false;                  // false: BF16 (native qwen4exp), true: Q8_0S
    const bf16_t* w_ssm_out_bf16 = nullptr;      // [2048, 4096] BF16 (ne=[4096, 2048])
    Q8_0SView w_ssm_out_q8{};                    // Optional [2048, 4096] Q8_0S
};

struct LayerFfnWeightsGpu {
    HcMixWeightsGpu hc_ffn{};
    const bf16_t* w_gate_inp_bf16 = nullptr;        // [256, 2048] BF16
    const float* w_shexp_gate_inp_f32 = nullptr;    // [2048] F32
    const bf16_t* w_shexp_gate_up_bf16 = nullptr;   // [1024, 2048] BF16 (kTile16GateUp)
    const bf16_t* w_shexp_down_bf16 = nullptr;      // [2048, 512] BF16
    const int16_t* d_vram_slot_map = nullptr;       // Optional [256] hot-expert slot map
    const Q8_0SView* h_hot_gate_up = nullptr;       // Optional host array of device Q8_0SViews
    const Q8_0SView* h_hot_down = nullptr;
};

struct GdnFullLayerWeightsGpu {
    uint32_t layer_idx = 0;
    bool has_ple = false;
    PleLayerWeightsGpu ple{};
    HcMixWeightsGpu hc_attn{};
    GdnAttnWeightsGpu gdn{};
    LayerFfnWeightsGpu ffn{};
};

// Optional device-resident control block for HIP-Graph-captured GDN step
struct alignas(16) GdnReplayCtlDev {
    uint32_t replay_n_prefix = 0;
    uint32_t stash_read_half = 0;
    uint32_t defer_commit = 1;
    uint32_t conv_bank = 0;
    uint32_t conv_read_slot = 0;
    uint32_t update_state = 1;
    uint32_t reserved[2]{0, 0};
};

// Persistent GDN layer state:
//   - d_state_s:        single 2.00 MiB committed matrix state [32, 128, 128] F32
//   - d_stash_pingpong: [2, gdn_window, 6208] F32 gdn_replay input stash (saves 300 MiB VRAM!)
//   - d_conv_banks[2]:  double-buffered [n_slots, 3, 8192] F32 trailing conv history slots
struct GdnLayerStateGpu {
    static constexpr std::size_t kStateFloats =
        static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim;  // 524,288

    float* d_state_s = nullptr;
    float* d_stash_pingpong = nullptr;
    float* d_conv_banks[2]{nullptr, nullptr};

    uint32_t max_rollback = kDefaultMaxRollback;
    uint32_t replay_pending = 0;
    uint32_t stash_half = 0;
    uint32_t conv_bank = 0;
    uint32_t conv_read_slot = 0;
    bool replay_enabled = true;

    constexpr uint32_t num_slots() const noexcept { return 1U + max_rollback; }
    constexpr uint32_t gdn_window() const noexcept { return 1U + max_rollback; }

    static constexpr std::size_t conv_bank_floats(uint32_t max_rb = kDefaultMaxRollback) noexcept {
        return static_cast<std::size_t>(1U + max_rb) * kGdnConvHistory * kGdnConvChannels;
    }

    static constexpr std::size_t stash_half_floats(uint32_t max_rb = kDefaultMaxRollback) noexcept {
        return static_cast<std::size_t>(1U + max_rb) * kGdnStashRowFloats;
    }

    static constexpr std::size_t required_bytes(uint32_t max_rb = kDefaultMaxRollback) noexcept {
        return align_up(kStateFloats * sizeof(float), 128) +
               align_up(2ULL * stash_half_floats(max_rb) * sizeof(float), 128) +
               2ULL * align_up(conv_bank_floats(max_rb) * sizeof(float), 128);
    }

    bool bind(void* dev_buf,
              std::size_t buf_bytes,
              uint32_t max_rb = kDefaultMaxRollback,
              bool enable_replay = true) noexcept;
    hipError_t reset(hipStream_t stream = nullptr) noexcept;
    bool rollback(uint32_t n_reject) noexcept;
    hipError_t commit_pending(hipStream_t stream = nullptr) noexcept;

    const float* current_conv_slot_dev_ptr() const noexcept {
        return d_conv_banks[conv_bank] +
               static_cast<std::size_t>(conv_read_slot) * kGdnConvHistory * kGdnConvChannels;
    }
};

struct GdnDebugOutputsGpu {
    PleDebugOutputsGpu ple{};
    float* d_hc_attn_mixed = nullptr;    // [T, 2048] -> hc_mixed-{il}
    float* d_hc_attn_inject = nullptr;   // [T, 4]    -> hc_inject-{il}
    float* d_qkv_mixed = nullptr;        // [T, 8192] -> linear_attn_qkv_mixed-{il}
    float* d_z = nullptr;                // [T, 4096] -> z-{il}
    float* d_beta_raw = nullptr;         // [T, 32]   -> beta-{il}
    float* d_alpha_raw = nullptr;        // [T, 32]   -> alpha-{il}
    float* d_beta_sigmoid = nullptr;     // [T, 32]   -> beta_sigmoid-{il}
    float* d_a_softplus = nullptr;       // [T, 32]   -> a_softplus-{il}
    float* d_gate = nullptr;             // [T, 32]   -> gate-{il}
    float* d_conv_raw = nullptr;         // [T, 8192] -> conv_output_raw-{il}
    float* d_conv_silu = nullptr;        // [T, 8192] -> conv_output_silu-{il}
    float* d_q_norm = nullptr;           // [T, 2048] -> q_conv_predelta-{il}
    float* d_k_norm = nullptr;           // [T, 2048] -> k_conv_predelta-{il}
    float* d_attn_output = nullptr;      // [T, 4096] -> attn_output-{il}
    float* d_final_output = nullptr;     // [T, 4096] -> final_output-{il}
    float* d_linear_attn_out = nullptr;  // [T, 2048] -> linear_attn_out-{il}
    float* d_hc_attn_combine = nullptr;  // [T, 8192] -> hc_combine-{il}
    float* d_hc_ffn_mixed = nullptr;     // [T, 2048] -> hc_mixed-{il}#1
    float* d_ffn_logits = nullptr;       // [T, 256]  -> ffn_moe_logits-{il}
    int32_t* d_ffn_topk_ids = nullptr;   // [T, 8]    -> ffn_moe_topk-{il}
    float* d_ffn_topk_weights = nullptr; // [T, 8]    -> ffn_moe_weights_norm-{il}
    float* d_ffn_shexp = nullptr;        // [T, 2048] -> ffn_shexp-{il}
    float* d_ffn_shexp_gated = nullptr;  // [T, 2048] -> ffn_shexp_gated-{il}
    float* d_ffn_out = nullptr;          // [T, 2048] -> ffn_out-{il}
};

struct GdnDecodeWorkspaceGpu {
    HcMixWorkspaceGpu hc_ws{};
    PleWorkspaceGpu ple_ws{};

    float* d_res_tmp = nullptr;      // [max_tokens, 8192]
    float* d_mixed = nullptr;        // [max_tokens, 2048]
    float* d_inject = nullptr;       // [max_tokens, 4]
    float* d_qkv_gate = nullptr;     // [max_tokens, 12288]
    float* d_ba = nullptr;           // [max_tokens, 64]
    float* d_final_out = nullptr;    // [max_tokens, 4096]
    float* d_ssm_out = nullptr;      // [max_tokens, 2048]
    int8_t* d_x_qs = nullptr;        // [max_tokens, 4096]
    float* d_x_d = nullptr;          // [max_tokens, 128]

    float* d_logits = nullptr;       // [max_tokens, 256]
    int32_t* d_topk_ids = nullptr;   // [max_tokens, 8]
    float* d_topk_w = nullptr;       // [max_tokens, 8]
    float* d_gu_tmp = nullptr;       // [max_tokens, 1024]
    float* d_h_f32 = nullptr;        // [max_tokens, 512]
    int8_t* d_h_qs = nullptr;        // [max_tokens, 512]
    float* d_h_d = nullptr;          // [max_tokens, 16]
    float* d_shexp_raw = nullptr;    // [max_tokens, 2048]
    float* d_shexp_gated = nullptr;  // [max_tokens, 2048]
    float* d_gpu_moe = nullptr;      // [max_tokens, 2048]
    float* d_cpu_moe = nullptr;      // [max_tokens, 2048]
    float* d_ffn_out = nullptr;      // [max_tokens, 2048]
    uint32_t max_tokens = 0;

    static std::size_t required_bytes(uint32_t max_tok) noexcept;
    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept;
};

// Launches the fused 8->1 32-WG Wave32 DeltaNet kernel (k_gdn_step_32h):
//   beta_sigmoid/a_softplus/gate + conv1d(K=4)+SiLU + Q/K L2Norm + gdn_replay prefix commit +
//   register-resident 128x128 S update & readout + gdn_replay stash + RMSNorm_128 * sigmoid(z).
hipError_t gdn_step_32h_gpu(const float* d_qkv_gate,
                            const float* d_ba,
                            uint32_t n_tokens,
                            const GdnAttnWeightsGpu& weights,
                            GdnLayerStateGpu& state,
                            float* d_final_output,
                            float eps = kRmsNormEps,
                            const GdnReplayCtlDev* d_ctl = nullptr,
                            const GdnDebugOutputsGpu* dbg = nullptr,
                            hipStream_t stream = nullptr) noexcept;

// Executes the complete GPU-side GDN token-mixer sublayer (hc_attn_mix -> projections ->
// k_gdn_step_32h -> ssm_out -> hc_combine). Safe for in-place d_res_hc_out == d_res_hc_in.
hipError_t gdn_attn_sublayer_decode_gpu(const float* d_res_hc_in,
                                        uint32_t n_tokens,
                                        const HcMixWeightsGpu& hc_attn,
                                        const GdnAttnWeightsGpu& gdn_weights,
                                        GdnLayerStateGpu& gdn_state,
                                        GdnDecodeWorkspaceGpu& ws,
                                        float* d_res_hc_out,
                                        float eps = kRmsNormEps,
                                        HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp,
                                        const GdnReplayCtlDev* d_ctl = nullptr,
                                        const GdnDebugOutputsGpu* dbg = nullptr,
                                        hipStream_t stream = nullptr) noexcept;

// Executes a full GDN layer (optional blk.1 PLE -> GDN sublayer -> hybrid GPU/CPU MoE + BF16
// shared expert FFN -> l_last-{il}). Supports both TrunkExpertArena and direct PackLoader views.
hipError_t gdn_layer_forward_decode(const float* d_res_hc_in,
                                    const float* d_ple_embd,
                                    uint32_t n_tokens,
                                    const GdnFullLayerWeightsGpu& layer_w,
                                    GdnLayerStateGpu& gdn_state,
                                    PleConvStateGpu* ple_state,
                                    GdnDecodeWorkspaceGpu& gpu_ws,
                                    MoeRoutePartition* h_pinned_part,
                                    MoeRoutePartition* d_pinned_part,
                                    const PackLoader* pack,
                                    const TrunkExpertArena* trunk_arena,
                                    VnniMoEWorkspace& cpu_ws,
                                    CpuThreadPool& cpu_pool,
                                    float* d_res_hc_out,
                                    float eps = kRmsNormEps,
                                    HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp,
                                    const GdnDebugOutputsGpu* dbg = nullptr,
                                    hipStream_t stream = nullptr) noexcept;

}  // namespace xcal
