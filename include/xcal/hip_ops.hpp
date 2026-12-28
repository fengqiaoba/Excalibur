#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "xcal/config.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. Activation Quantization & Reusable Fused RMSNorm
// ============================================================================

// Quantizes FP32 activations [n_tokens, cols] (cols % 32 == 0) on GPU into:
//   - d_out_qs: signed int8_t[n_tokens * cols] (RNE rounding, bit-exact with CPU)
//   - d_out_d:  FP16-rounded float[n_tokens * (cols / 32)]
hipError_t quantize_act_q8_gpu(const float* d_x_f32,
                               uint32_t n_tokens,
                               uint32_t cols,
                               int8_t* d_out_qs,
                               float* d_out_d,
                               hipStream_t stream = nullptr) noexcept;

// Grouped / per-row RMSNorm over contiguous rows of length `dim` (dim % 32 == 0).
// Multiplies by either `d_w_f32` or `d_w_bf16` (or unweighted if both are null).
hipError_t rmsnorm_f32_gpu(const float* d_x,
                           const float* d_w_f32,
                           const bf16_t* d_w_bf16,
                           uint32_t dim,
                           uint32_t n_rows,
                           float eps,
                           float* d_out,
                           hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 2. Hyper-Connections (k_hc_mix_fused & k_hc_combine, docs/03 §2b & §2f)
// ============================================================================

enum class HcPrecisionMode : uint8_t {
    kAutoLlamaCpp = 0,    // Exact qwen4exp.cpp rule: T <= 8 uses F16 src1; T > 8 uses Q8 src1
    kForceDecodeF16 = 1,  // Always use F16 src1 on w_down/w_inject and F32 src1 on w_up
    kForceBatchQ8 = 2,    // Always use Q8 src1 on Q8_0S projections (matches T > 8 slices)
};

struct HcMixWeightsGpu {
    const float* w_norm_f32 = nullptr;            // [8192] (= [4, 2048]) F32
    bool down_is_bf16 = false;                    // false: Q8_0S (trunk/head), true: BF16 (blk.40)
    Q8_0SView w_down_inject_q8{};                 // [260, 8192] or [256, 8192] when !has_inject
    const bf16_t* w_down_inject_bf16 = nullptr;   // [260, 8192] or [256, 8192] BF16
    bool up_is_q8 = false;                        // false: BF16 (layers), true: Q8_0S (output_hc_up)
    const bf16_t* w_up_bf16 = nullptr;            // [8192, 256] BF16
    Q8_0SView w_up_q8{};                          // [8192, 256] Q8_0S
    bool has_inject = true;                       // false for output_hc_* and blk.40.nextn.hc_head_*
};

// Pre-bound zero-alloc device scratch buffer for HIP-Graph-safe HC mixing
struct HcMixWorkspaceGpu {
    float* d_xn_f32 = nullptr;   // [max_tokens * 8192]
    fp16_t* d_xn_f16 = nullptr;  // [max_tokens * 8192]
    int8_t* d_xn_q8 = nullptr;   // [max_tokens * 8192]
    float* d_xn_d = nullptr;     // [max_tokens * 256]
    float* d_lo_f32 = nullptr;   // [max_tokens * 256]
    int8_t* d_lo_q8 = nullptr;   // [max_tokens * 256]
    float* d_lo_d = nullptr;     // [max_tokens * 8]
    uint32_t max_tokens = 0;

    static constexpr std::size_t required_bytes(uint32_t max_tok) noexcept {
        const std::size_t t = max_tok;
        return align_up(t * kHcTotalWidth * sizeof(float), 128) +
               align_up(t * kHcTotalWidth * sizeof(fp16_t), 128) +
               align_up(t * kHcTotalWidth * sizeof(int8_t), 128) +
               align_up(t * (kHcTotalWidth / kQ8BlockSize) * sizeof(float), 128) +
               align_up(t * kHcLowRank * sizeof(float), 128) +
               align_up(t * kHcLowRank * sizeof(int8_t), 128) +
               align_up(t * (kHcLowRank / kQ8BlockSize) * sizeof(float), 128);
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept;
};

// Executes 4-stream grouped RMSNorm -> w_down/w_inject -> SiLU(0.25*down) ->
// fused w_up + 0.25 * sum_{c=0..3} xn * sigmoid(gate_c) without materializing gate[8192].
// Input d_res_hc: [n_tokens, 4, 2048] (= [n_tokens, 8192] flat).
// Output d_out_mixed: [n_tokens, 2048], optional d_out_inject: [n_tokens, 4].
hipError_t hc_mix_fused_gpu(const float* d_res_hc,
                            uint32_t n_tokens,
                            const HcMixWeightsGpu& weights,
                            HcMixWorkspaceGpu& ws,
                            float* d_out_mixed,
                            float* d_out_inject,
                            float eps = kRmsNormEps,
                            HcPrecisionMode prec = HcPrecisionMode::kAutoLlamaCpp,
                            hipStream_t stream = nullptr) noexcept;

// Executes w_c = 2 * sigmoid(0.25 * inject_c), out_res_hc[t,c,e] = res_hc[t,c,e] + B[t,e] * w_c.
// Safe for in-place execution (d_out_res_hc == d_res_hc).
hipError_t hc_combine_gpu(const float* d_res_hc,
                          const float* d_block_out,
                          const float* d_inject,
                          uint32_t n_tokens,
                          float* d_out_res_hc,
                          hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 3. Wave32 Decode GEMV (T = 1..5+) & GPU Hot/Shared Expert SwiGLU
// ============================================================================

// Wave32 coalesced BF16 GEMV / skinny-GEMM: out[t, r] = dot(W[row_map ? row_map[r] : r, :], X[t, :])
hipError_t gemv_bf16_decode_gpu(const bf16_t* d_w_bf16,
                                uint32_t rows,
                                uint32_t cols,
                                const float* d_x_f32,
                                uint32_t n_tokens,
                                float* d_out_f32,
                                const uint32_t* d_row_map = nullptr,
                                uint32_t num_mapped_rows = 0,
                                hipStream_t stream = nullptr) noexcept;

// Wave32 sdot4 Q8_0S GEMV over pre-quantized activations (d_x_qs, d_x_d).
// Supports optional ascending row_map (e.g. draft_vocab_65k[65536] for MTP proposal head)
// and optional per-token scaling / accumulation into d_out_f32.
hipError_t gemv_q8s_prequant_decode_gpu(const Q8_0SView& d_w,
                                        const int8_t* d_x_qs,
                                        const float* d_x_d,
                                        uint32_t n_tokens,
                                        float* d_out_f32,
                                        const uint32_t* d_row_map = nullptr,
                                        uint32_t num_mapped_rows = 0,
                                        const float* d_token_weights = nullptr,
                                        bool accumulate = false,
                                        hipStream_t stream = nullptr) noexcept;

// Convenience wrapper: quantizes d_x_f32 -> (d_tmp_x_qs, d_tmp_x_d) then runs k_gemv_q8s_w32.
hipError_t gemv_q8s_decode_gpu(const Q8_0SView& d_w,
                               const float* d_x_f32,
                               int8_t* d_tmp_x_qs,
                               float* d_tmp_x_d,
                               uint32_t n_tokens,
                               float* d_out_f32,
                               const uint32_t* d_row_map = nullptr,
                               uint32_t num_mapped_rows = 0,
                               hipStream_t stream = nullptr) noexcept;

// Unfuses 16-row tile-interleaved gate+up [n_tokens, 2*ffn_dim] -> SiLU(gate)*up -> Q8 (+ optional F32).
hipError_t swiglu_tile16_quant_q8_gpu(const float* d_gate_up_f32,
                                      uint32_t n_tokens,
                                      uint32_t ffn_dim,
                                      int8_t* d_out_h_qs,
                                      float* d_out_h_d,
                                      float* d_out_h_f32 = nullptr,
                                      hipStream_t stream = nullptr) noexcept;

// Full GPU Q8_0S routed expert SwiGLU: gate_up(Q8_0S) -> SiLU(gate)*up -> Q8 -> down(Q8_0S).
hipError_t swiglu_expert_q8s_gpu(const Q8_0SView& d_gate_up,
                                 const Q8_0SView& d_down,
                                 const int8_t* d_x_qs,
                                 const float* d_x_d,
                                 uint32_t n_tokens,
                                 float* d_tmp_gu_f32,
                                 int8_t* d_tmp_h_qs,
                                 float* d_tmp_h_d,
                                 float* d_out_f32,
                                 const float* d_token_weights = nullptr,
                                 bool accumulate = false,
                                 hipStream_t stream = nullptr) noexcept;

// Full GPU BF16 shared expert SwiGLU + optional sigmoid(<w_gate_inp_shexp, x>) scalar gate.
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
                                 float* d_out_unscaled_shexp = nullptr,
                                 hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 4. MoE Router (Softmax-256 -> Top-8 -> Renorm -> GPU/CPU Split) & Merge
// ============================================================================

struct alignas(64) MoeRoutePartition {
    static constexpr uint32_t kMaxUnique = kNumExpertsUsed * kMaxVerifyTokens;  // 40

    uint32_t n_tokens = 0;
    uint32_t num_gpu_experts = 0;
    uint32_t num_cpu_experts = 0;
    uint32_t reserved0 = 0;

    int32_t topk_ids[kMaxVerifyTokens * kNumExpertsUsed]{};
    float topk_weights[kMaxVerifyTokens * kNumExpertsUsed]{};

    uint32_t gpu_expert_ids[kMaxUnique]{};
    int32_t gpu_vram_slots[kMaxUnique]{};
    float gpu_weights[kMaxUnique * kMaxVerifyTokens]{};  // [m * n_tokens + t]

    uint32_t cpu_expert_ids[kMaxUnique]{};
    float cpu_weights[kMaxUnique * kMaxVerifyTokens]{};  // [m * n_tokens + t]
    uint8_t cpu_missed_mask[kNumExperts]{};
};

// Computes 256-way Softmax -> descending Top-8 -> max(sum, 2^-14) renormalization.
// If d_out_part != nullptr (for n_tokens <= kMaxVerifyTokens), populates deduplicated
// GPU hot-cache vs CPU cold-pool partition tables using optional d_vram_slot_map[256]
// (slot >= 0 -> GPU hot slot; slot < 0 or null map -> CPU cold pool) and optionally
// performs a system-scope release store of `doorbell_value` to `d_doorbell_seq`.
hipError_t moe_route_part_gpu(const float* d_logits_f32,
                              uint32_t n_tokens,
                              const int16_t* d_vram_slot_map,
                              int32_t* d_out_topk_ids,
                              float* d_out_topk_weights,
                              MoeRoutePartition* d_out_part = nullptr,
                              uint64_t* d_doorbell_seq = nullptr,
                              uint64_t doorbell_value = 0,
                              hipStream_t stream = nullptr) noexcept;

// Merges routed expert outputs + gated shared expert output:
//   ffn_out = (d_gpu_moe_out ? d_gpu_moe_out : 0) + (d_cpu_moe_out ? d_cpu_moe_out : 0) +
//             (d_shexp_gated_out ? d_shexp_gated_out : 0).
// If d_res_hc & d_inject & d_out_res_hc are non-null, fuses post-FFN hc_combine in one pass!
hipError_t moe_merge_gpu(const float* d_gpu_moe_out,
                         const float* d_cpu_moe_out,
                         const float* d_shexp_gated_out,
                         uint32_t n_tokens,
                         uint32_t hidden_dim,
                         float* d_out_ffn,
                         const float* d_res_hc = nullptr,
                         const float* d_inject = nullptr,
                         float* d_out_res_hc = nullptr,
                         hipStream_t stream = nullptr) noexcept;

// Unconditional RDNA3 (gfx1101) system-scope GPU cache acquire barrier on `stream`
// (ScratchSize == 0, 1 thread): executes __threadfence_system() + system-scope atomic
// acquire load on `d_coherence_word` so GL1/GL0 are invalidated even when an SDMA
// event was already signaled on an idle stream.
hipError_t hip_system_acquire_fence_gpu(uint32_t* d_coherence_word,
                                        hipStream_t stream = nullptr) noexcept;

}  // namespace xcal
