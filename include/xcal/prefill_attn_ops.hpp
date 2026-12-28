#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// M6.2 Prefill Parallel Attention & Recurrent Kernels Public C++/HIP API
//   1. ple_prefill_chunk_gpu   (blk.1 multi-token PLE dilated conv + signed-sqrt gate)
//   2. gdn_prefill_chunk64_gpu (30-layer WY Chunk-64 parallel Gated DeltaNet)
//   3. qsa_prefill_fa2_gpu     (10+1-layer 4-tok pooled Top-512 + Wave32 FA-2 d=256)
// ============================================================================

inline constexpr uint32_t kGdnWyChunkSize = 64;
inline constexpr uint32_t kGdnConvHistoryRingSlots = 6;   // hist(3) + 3-step MTP rollback
inline constexpr uint32_t kPleConvHistoryRingSlots = 16;  // hist(9) + rollback power-of-2 window
inline constexpr uint32_t kGdnMaxRollbackSlots = 4;       // n_rs_seq + 1 <= 4 (S_T, S_{T-1}, ...)
inline constexpr uint32_t kQsaDenseThresholdLen = 2051;   // L <= 2051 (pos <= 2050) -> dense causal
inline constexpr uint32_t kQsaIdxScoreTileQ = 128;        // Query tile size (64 MiB inside ov_buf -> 0 extra VRAM, 2-4x fewer launches!)

// ============================================================================
// 1. Layer-1 PLE Multi-Token Chunked Prefill (docs/03 §2a.3)
// ============================================================================

struct PlePrefillWeightsGpu {
    const bf16_t* w_key_bf16 = nullptr;        // [8192, 2048] BF16 (blk.1.ple_key.weight)
    const bf16_t* w_value_bf16 = nullptr;      // [2048, 2048] BF16 (blk.1.ple_value.weight)
    const float* w_norm_key_f32 = nullptr;     // [8192] F32 (blk.1.ple_norm_key.weight)
    const float* w_norm_query_f32 = nullptr;   // [8192] F32 (blk.1.ple_norm_query.weight)
    const float* w_norm_conv_f32 = nullptr;    // [8192] F32 (blk.1.ple_norm_conv.weight)
    const float* w_conv1d_f32 = nullptr;       // [8192 * 4] F32 ([ne0=4, ne1=8192] blk.1.ple_conv1d.weight)
};

struct PlePrefillStateGpu {
    // Chronological 16-slot ring/window [16, 8192]: row 15 = T-1, ..., row 7 = T-9 (9-token dilated history),
    // rows 0..6 provide up to 7-token MTP speculative rollback history without extra copies.
    float* d_conv_ring16 = nullptr;            // [16 * 8192] F32
    int32_t prev_tok_minus2 = -1;              // Host N-gram predecessor tracking across chunks (248044 reset)
    int32_t prev_tok_minus1 = -1;
};

struct PlePrefillWorkspaceGpu {
    float* d_key_f32 = nullptr;                // [max_chunk * 8192]
    float* d_val_f32 = nullptr;                // [max_chunk * 2048]
    float* d_gated_f32 = nullptr;              // [max_chunk * 8192]
    float* d_norm_conv_f32 = nullptr;          // [max_chunk * 8192]
    uint32_t max_chunk_tokens = 0;

    static constexpr std::size_t required_bytes(uint32_t max_chunk = kPrefillChunkTokens) noexcept {
        const std::size_t c = max_chunk;
        return align_up(c * kHcTotalWidth * sizeof(float), 128) +
               align_up(c * kHiddenDim * sizeof(float), 128) +
               align_up(c * kHcTotalWidth * sizeof(float), 128) +
               align_up(c * kHcTotalWidth * sizeof(float), 128);
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_chunk = kPrefillChunkTokens) noexcept;
};

struct PlePrefillDebugOutGpu {
    float* d_ple_gate = nullptr;               // [C, 4] F32
    float* d_ple_gated_value = nullptr;        // [C, 4, 2048] F32
    float* d_ple_conv_out = nullptr;           // [C, 4, 2048] F32
};

// Updates host-side N-gram predecessor tokens (prev_tok_minus2, prev_tok_minus1) across a chunk
// [pos_start, pos_start + n_tokens), applying <|endoftext|> (248044) boundary semantics.
void ple_advance_token_history(PlePrefillStateGpu& state,
                               const int32_t* h_chunk_tokens,
                               uint32_t n_tokens) noexcept;

hipError_t ple_reset_state_gpu(PlePrefillStateGpu& state,
                               hipStream_t stream = nullptr) noexcept;

// Executes blk.1 PLE across chunk [pos_start, pos_start + n_tokens) (n_tokens in [1, max_chunk_tokens]):
//   key = W_key * ple_embd, value = W_val * ple_embd -> grouped RMSNorm dot -> signed-sqrt sigmoid gate
//   -> gated = value * gate -> grouped RMSNorm -> K=4, D=3 causal dilated conv1d + SiLU
//   -> res_hc_out = res_hc_in + gated + conv_out, updating state.d_conv_ring16.
// Safe for in-place execution (d_res_hc_out == d_res_hc_in).
hipError_t ple_prefill_chunk_gpu(const float* d_res_hc_in,
                                 const float* d_ple_embd,
                                 uint32_t pos_start,
                                 uint32_t n_tokens,
                                 const PlePrefillWeightsGpu& weights,
                                 PlePrefillStateGpu& state,
                                 PlePrefillWorkspaceGpu& ws,
                                 float* d_res_hc_out,
                                 const float* d_preproj_key = nullptr,
                                 const float* d_preproj_val = nullptr,
                                 const PlePrefillDebugOutGpu* dbg = nullptr,
                                 float eps = kRmsNormEps,
                                 hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 2. Gated DeltaNet WY Chunk-64 Parallel Prefill (docs/03 §2c.4, 05 §3.4)
// ============================================================================

struct GdnPrefillWeightsGpu {
    // Optional input/output projection weights (used when pre-projected inputs are null)
    const bf16_t* w_qkv_gate_bf16 = nullptr;   // [12288, 2048] BF16 (attn_qkv_gate.weight)
    Q8_0SView w_beta_alpha_q8{};               // [64, 2048] Q8_0S   (ssm_beta_alpha.weight)
    const bf16_t* w_ssm_out_bf16 = nullptr;    // [2048, 4096] BF16  (ssm_out.weight)

    // Core GDN recurrence & gated norm weights (required)
    const float* w_conv1d_f32 = nullptr;       // [8192 * 4] F32 ([ne0=4, ne1=8192] ssm_conv1d.weight)
    const float* w_dt_bias_f32 = nullptr;      // [32] F32 (ssm_dt.bias)
    const float* w_ssm_a_f32 = nullptr;        // [32] F32 (ssm_a = -exp(A_log))
    const float* w_ssm_norm_f32 = nullptr;     // [128] F32 (ssm_norm.weight)
};

struct GdnPrefillStateGpu {
    // Recurrent state snapshot slots [n_state_slots, 32, 128, 128] F32 (GGML layout: S[j*128 + i] = S_{i,j}):
    //   slot 0 = S_T     (after final token T-1)
    //   slot 1 = S_{T-1} (n_rs_seq+1 rollback slot for immediate M5.1 MTP speculative draft/verify!)
    //   slot s = S_{T-s} (for s < n_state_slots, n_state_slots in [1, kGdnMaxRollbackSlots])
    float* d_ssm_state_slots = nullptr;
    // Optional non-contiguous slot-1 rollback buffer [32, 128, 128] F32. When non-null and
    // n_state_slots == 2, slot 0 aliases Engine StateManager::gdn_state_s_by_slot(s) zero-copy
    // in-place while slot 1 (S_{T-1}) is written directly here.
    float* d_ssm_rollback_slot1 = nullptr;
    uint32_t n_state_slots = 2;                // Default n_rs_seq = 1 -> 2 slots (S_T & S_{T-1})

    // Chronological 6-slot conv history [6, 8192] F32 of qkv_mixed:
    //   rows [3..5] = current 3-token conv window (slot 0),
    //   rows [2..4] = 1-token rollback conv window (slot 1),
    //   rows [1..3] = 2-token rollback conv window (slot 2),
    //   rows [0..2] = 3-token rollback conv window (slot 3).
    float* d_conv_ring6 = nullptr;

    // Optional explicit [n_state_slots, 3, 8192] F32 unpacked conv rollback slots (populated if non-null)
    float* d_conv_rollback_slots = nullptr;
};

struct GdnChunk64WorkspaceGpu {
    float* d_qkv_gate_proj = nullptr;          // [max_chunk * 12288] (used when projecting from d_hc_mixed)
    float* d_beta_alpha_proj = nullptr;        // [max_chunk * 64]
    int8_t* d_act_q8 = nullptr;                // [max_chunk * 2048]
    float* d_act_d = nullptr;                  // [max_chunk * 64]

    float* d_q_scaled_pad = nullptr;           // [16, max_pad, 128]
    float* d_k_norm_pad = nullptr;             // [16, max_pad, 128]
    float* d_v_pad = nullptr;                  // [32, max_pad, 128]
    float* d_beta_pad = nullptr;               // [32, max_pad]
    float* d_g_pad = nullptr;                  // [32, max_pad]
    float* d_g_cum = nullptr;                  // [32, max_pad]
    float* d_m_causal = nullptr;               // [32, max_chunks, 64 * 64]
    float* d_w_wy = nullptr;                   // [32, max_pad, 128]
    float* d_u_base = nullptr;                 // [32, max_pad, 128]

    uint32_t max_chunk_tokens = 0;

    static constexpr std::size_t required_bytes(uint32_t max_chunk = kPrefillChunkTokens) noexcept {
        const std::size_t max_ch = (max_chunk + kGdnWyChunkSize - 1U) / kGdnWyChunkSize;
        const std::size_t mp = max_ch * kGdnWyChunkSize;
        const std::size_t c = max_chunk;
        return align_up(c * kGdnQkvGateWidth * sizeof(float), 128) +
               align_up(c * kGdnBetaAlphaWidth * sizeof(float), 128) +
               align_up(c * kHiddenDim * sizeof(int8_t), 128) +
               align_up(c * (kHiddenDim / kQ8BlockSize) * sizeof(float), 128) +
               align_up(kGdnHeadsQK * mp * kGdnStateDim * sizeof(float), 128) +
               align_up(kGdnHeadsQK * mp * kGdnStateDim * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * kGdnStateDim * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * sizeof(float), 128) +
               align_up(kGdnHeadsV * max_ch * kGdnWyChunkSize * kGdnWyChunkSize * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * kGdnStateDim * sizeof(float), 128) +
               align_up(kGdnHeadsV * mp * kGdnStateDim * sizeof(float), 128);
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_chunk = kPrefillChunkTokens) noexcept;
};

struct GdnPrefillDebugOutGpu {
    float* d_conv_raw = nullptr;               // [C, 8192] F32 (conv_output_raw)
    float* d_conv_silu = nullptr;              // [C, 8192] F32 (conv_output_silu)
    float* d_core_attn_out = nullptr;          // [C, 32, 128] F32 (attn_output before gated RMSNorm)
};

hipError_t gdn_reset_state_gpu(GdnPrefillStateGpu& state,
                               hipStream_t stream = nullptr) noexcept;

// Executes multi-token GDN across chunk [pos_start, pos_start + n_tokens) (n_tokens in [1, max_chunk_tokens]):
//   - Accepts EITHER pre-projected inputs:
//       * Fused d_qkv_gate [C, 12288] (or split d_qkv_mixed [C, 8192] + d_z_gate [C, 4096])
//       * Fused d_beta_alpha [C, 64]  (or split d_beta_raw [C, 32] + d_alpha_raw [C, 32])
//     OR projects from d_hc_mixed [C, 2048] using weights.{w_qkv_gate_bf16, w_beta_alpha_q8}.
//   - Runs causal K=4 conv1d + SiLU + 1/sqrt(sum+1e-6) L2Norm + WY Chunk-64 (B_c=64) parallel DeltaNet
//     (Wave32 _f16_w32 FP16-split WMMA + exact FP32 (I+L)^{-1} triangular solve + 32-head [128,128]
//     register-resident FP32 recurrent state update) + sigmoid(z) gated RMSNorm -> d_out_final_gated [C, 4096].
//   - If d_out_sublayer != nullptr and weights.w_ssm_out_bf16 != nullptr, projects ssm_out -> [C, 2048].
//   - Strictly preserves slot 0..n_rs_seq (including S_{T-1} rollback slot) and 6-slot conv history ring.
hipError_t gdn_prefill_chunk64_gpu(uint32_t pos_start,
                                   uint32_t n_tokens,
                                   const GdnPrefillWeightsGpu& weights,
                                   GdnPrefillStateGpu& state,
                                   GdnChunk64WorkspaceGpu& ws,
                                   float* d_out_final_gated,
                                   const float* d_hc_mixed = nullptr,
                                   const float* d_qkv_gate = nullptr,
                                   const float* d_beta_alpha = nullptr,
                                   const float* d_qkv_mixed = nullptr,
                                   const float* d_z_gate = nullptr,
                                   const float* d_beta_raw = nullptr,
                                   const float* d_alpha_raw = nullptr,
                                   float* d_out_sublayer = nullptr,
                                   const GdnPrefillDebugOutGpu* dbg = nullptr,
                                   float eps = kRmsNormEps,
                                   hipStream_t stream = nullptr,
                                   const bf16_t* d_qkv_gate_bf16 = nullptr,
                                   bf16_t* d_out_bf16_direct = nullptr) noexcept;

// Exact T=1 step-by-step reference recurrence kernel over n_tokens (for Gate 2 T=4096 equivalence verification)
hipError_t gdn_step_by_step_ref_gpu(uint32_t n_tokens,
                                    const GdnPrefillWeightsGpu& weights,
                                    GdnPrefillStateGpu& state,
                                    const float* d_qkv_mixed,
                                    const float* d_z_gate,
                                    const float* d_beta_raw,
                                    const float* d_alpha_raw,
                                    float* d_out_final_gated,
                                    float eps = kRmsNormEps,
                                    hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 3. QSA 4-Token Pooled Top-512 + Wave32 FlashAttention-2 Prefill (03 §2d, 05 §3.4)
// ============================================================================

enum class QsaFa2AccumMode : uint8_t {
    kLlamaCppF16Vkq = 0,  // RDNA3 v_wmma_f16_16x16x16_f16 VKQ + FATTN_KQ_MAX_OFFSET (bit-faithful to llama.cpp)
    kFullFp32Vkq = 1,     // RDNA3 v_wmma_f32_16x16x16_f16 pure FP32 VKQ accumulation
};

using QsaTier512kSpillFn = void (*)(uint32_t pos_start,
                                    uint32_t n_tokens,
                                    const fp16_t* d_k_chunk_f16,
                                    const fp16_t* d_v_chunk_f16,
                                    hipStream_t stream,
                                    void* user_ctx) noexcept;

struct QsaKvCacheGpu {
    fp16_t* d_k_f16 = nullptr;                 // [max_ctx, 2, 256] FP16
    fp16_t* d_v_f16 = nullptr;                 // [max_ctx, 2, 256] FP16
    fp16_t* d_idx_k_raw_f16 = nullptr;         // [max_ctx, 128] FP16 (raw un-normed, un-rotated indexer key)
    fp16_t* d_idx_k_pool_f16 = nullptr;        // [max_ctx / 4, 128] FP16 (4-tok pooled + RMSNorm + first-pos IMRoPE)
    int32_t* d_cell_pos_4d = nullptr;          // [max_ctx, 4] I32 (4D M-RoPE position per cached cell)
    uint32_t max_ctx = 0;
    KvPrecision kv_precision = KvPrecision::kFp16;  // Set from StateManager; kFp16 default for unit tests

    // Optional ring capacity for d_idx_k_raw_f16 / d_cell_pos_4d (0 = linear [0..max_ctx);
    // >0 = ring wrap `abs_pos % idx_raw_ring_capacity`, matching Engine kQsaIdxRawRingCap=2048).
    uint32_t idx_raw_ring_capacity = 0;

    // Optional Tier-512K host spill & cold-block backing (non-pinned THP/HugePage host RAM, 0 B GTT!)
    fp16_t* h_k_host_kv = nullptr;             // Non-pinned host KV mirror [max_ctx, 2, 256] FP16
    fp16_t* h_v_host_kv = nullptr;             // Non-pinned host KV mirror [max_ctx, 2, 256] FP16
    uint8_t* h_spill_bounce_pinned = nullptr;  // Borrowed shared pinned bounce buffer (0 B extra GTT)
    std::size_t spill_bounce_bytes = 0;

    // Legacy optional Tier-512K host spill hook (async D2H pinned mirror or custom M7.1 callback)
    fp16_t* h_k_spill_pinned = nullptr;        // Optional host pinned mirror [max_host_ctx, 2, 256]
    fp16_t* h_v_spill_pinned = nullptr;        // Optional host pinned mirror [max_host_ctx, 2, 256]
    uint32_t vram_ring_capacity = 0;           // 0 = linear [0..max_ctx); >0 = ring wrap + host spill
    hipStream_t spill_stream = nullptr;
    QsaTier512kSpillFn spill_cb = nullptr;
    void* spill_user_ctx = nullptr;
};

struct QsaPrefillWeightsGpu {
    // Optional dense BF16 projections (used when pre-projected inputs are null)
    const bf16_t* w_q_gate_bf16 = nullptr;     // [8192, 2048] BF16 (attn_q.weight, interleaved [Q_h(256)|Gate_h(256)])
    const bf16_t* w_k_bf16 = nullptr;          // [512, 2048] BF16  (attn_k.weight)
    const bf16_t* w_v_bf16 = nullptr;          // [512, 2048] BF16  (attn_v.weight)
    const bf16_t* w_idx_q_bf16 = nullptr;      // [512, 2048] BF16  (indexer.q_proj.weight)
    const bf16_t* w_idx_k_bf16 = nullptr;      // [128, 2048] BF16  (indexer.k_proj.weight)
    const bf16_t* w_out_bf16 = nullptr;        // [2048, 4096] BF16 (attn_output.weight)

    // Per-head RMSNorm weights (required)
    const float* w_q_norm_f32 = nullptr;       // [256] F32 (attn_q_norm.weight)
    const float* w_k_norm_f32 = nullptr;       // [256] F32 (attn_k_norm.weight)
    const float* w_idx_q_norm_f32 = nullptr;   // [128] F32 (indexer.q_norm.weight)
    const float* w_idx_k_norm_f32 = nullptr;   // [128] F32 (indexer.k_norm.weight)
};

struct QsaPrefillWorkspaceGpu {
    float* d_q_gate_proj = nullptr;            // [max_chunk * 8192]
    float* d_k_proj = nullptr;                 // [max_chunk * 512]
    float* d_v_proj = nullptr;                 // [max_chunk * 512]
    float* d_idx_q_proj = nullptr;             // [max_chunk * 512]
    float* d_idx_k_proj = nullptr;             // [max_chunk * 128]

    fp16_t* d_q_scaled_f16 = nullptr;          // [max_chunk * 16 * 256] (pre-scaled by 1/16 = 0.0625f)
    float* d_gate_f32 = nullptr;               // [max_chunk * 4096]
    fp16_t* d_idx_q_f16 = nullptr;             // [max_chunk * 4 * 128]
    float* d_idx_scores = nullptr;             // [idx_score_tile_q * max_pools_padded]
    int32_t* d_top512_pools = nullptr;         // [max_chunk * 512] (sorted ascending pool indices per query)
    int32_t* d_pool_to_cold_slot = nullptr;    // [max_pools_padded] Tier-512K >32K cold-block slot map

    uint32_t max_chunk_tokens = 0;
    uint32_t max_pools_padded = 0;
    uint32_t idx_score_tile_q = 0;

    static constexpr uint32_t pad_pools(uint32_t max_ctx) noexcept {
        const uint32_t n_pool = max_ctx / kIndexerPoolStride;
        const uint32_t p1 = n_pool + 1U;
        return (p1 < 64U) ? 64U : static_cast<uint32_t>(align_up(p1, 64U));
    }

    static constexpr uint32_t score_tile_q_for(uint32_t max_chunk,
                                               uint32_t max_ctx = 0U) noexcept {
        const uint32_t cap = (max_ctx > 0U && max_ctx <= 65536U) ? 120U : kQsaIdxScoreTileQ;
        return (max_chunk < cap) ? max_chunk : cap;
    }

    static constexpr std::size_t required_bytes(uint32_t max_chunk,
                                                uint32_t max_ctx) noexcept {
        const std::size_t c = max_chunk;
        const std::size_t qt = score_tile_q_for(max_chunk, max_ctx);
        const std::size_t mp = pad_pools(max_ctx);
        return align_up(c * kAttnQGateWidth * sizeof(float), 128) +
               align_up(c * kAttnKVWidth * sizeof(float), 128) +
               align_up(c * kAttnKVWidth * sizeof(float), 128) +
               align_up(c * (kIndexerHeadsQ * kIndexerDim) * sizeof(float), 128) +
               align_up(c * kIndexerDim * sizeof(float), 128) +
               align_up(c * kAttnOutWidth * sizeof(fp16_t), 128) +
               align_up(c * kAttnOutWidth * sizeof(float), 128) +
               align_up(c * (kIndexerHeadsQ * kIndexerDim) * sizeof(fp16_t), 128) +
               align_up(qt * mp * sizeof(float), 128) +
               align_up(c * kIndexerTopKBlocks * sizeof(int32_t), 128) +
               align_up(mp * sizeof(int32_t), 128);
    }

    bool bind(void* dev_buf,
              std::size_t buf_bytes,
              uint32_t max_chunk,
              uint32_t max_ctx) noexcept;
};

struct QsaPrefillDebugOutGpu {
    float* d_pool_k_new = nullptr;             // [n_new_pools, 128] F32 (newly completed 4-tok pools in this chunk)
    uint32_t* h_num_new_pools = nullptr;       // Optional host output of n_new_pools
    float* d_indexer_q = nullptr;              // [C, 4, 128] F32
    float* d_indexer_score = nullptr;          // [C, score_stride] F32
    uint32_t score_stride = 0;                 // Stride of d_indexer_score (e.g. 576 for L=2100 kpool_pad(525))
    int32_t* d_indexer_topk = nullptr;         // [C, 512] I32 (selected pool IDs; dense 0..511 when pos <= 2050)
    float* d_q_rot = nullptr;                  // [C, 16, 256] F32
    float* d_k_rot = nullptr;                  // [C, 2, 256] F32
    float* d_attn_pregate = nullptr;           // [C, 4096] F32
};

// Executes QSA Prefill across chunk [pos_start, pos_start + n_tokens) (n_tokens in [1, max_chunk_tokens]):
//   - Accepts EITHER pre-projected d_q_gate_full [C, 8192], d_k_raw [C, 512], d_v_raw [C, 512],
//     d_idx_k_raw [C, 128], d_idx_q_raw [C, 512], OR projects from d_hc_mixed [C, 2048].
//   - Optional d_inp_pos_4d: GGML-style [4, C] I32 ([p_t[0..C-1], p_h[..], p_w[..], p_e[..]]); if null,
//     uses text-only sequential positions pos_start + t.
//   - Updates FP16 KV cache + 4-tok pooled IMRoPE indexer cache, runs Wave32 WMMA Lightning Indexer +
//     exact Top-512 selection for queries with pos > 2050 (dense causal fast path when pos_end <= 2050
//     unless debug score/topk dumps are requested), runs Wave32 WMMA FlashAttention-2 (head_dim=256,
//     GQA 16:2) + sigmoid(gate) -> d_out_attn_gated [C, 4096] (+ optional d_out_attn_output [C, 2048]).
class CpuThreadPool;

// Optional Tier-512K >32K persistent cold-KV staging context (0 B extra VRAM/GTT):
struct QsaColdKvContext {
    void* d_ext_cold_slab = nullptr;
    std::size_t ext_cold_slab_bytes = 0;
    CpuThreadPool* cpu_pool = nullptr;
    bool defer_host_kv_mirror = false;
    bool persistent_layer_mode = false;
    bool gpu_p2s_ready = false;
    uint32_t layer_max_evict_pools = 0;
    std::vector<int32_t> pool_to_slot;
    std::vector<int32_t> h_top512_scratch;
    std::vector<uint32_t> new_pools_scratch;
    uint32_t n_staged = 0;
    uint32_t p2s_synced_staged = 0;
    hipEvent_t dma_ev[2] = {nullptr, nullptr};
    hipStream_t stream_cold_dma = nullptr;
    hipEvent_t ev_dedup_ready = nullptr;
    hipEvent_t ev_cold_ready = nullptr;
    hipEvent_t ev_qsa_kv_ready = nullptr;

    void reset_layer(uint32_t max_evict_pools) {
        pool_to_slot.assign(max_evict_pools, -1);
        layer_max_evict_pools = max_evict_pools;
        n_staged = 0;
        p2s_synced_staged = 0;
        gpu_p2s_ready = false;
    }
};

hipError_t qsa_mirror_host_kv_range_gpu(QsaKvCacheGpu& kv_cache,
                                        uint32_t pos_start,
                                        uint32_t n_tokens,
                                        hipStream_t stream,
                                        hipEvent_t* opt_ev2 = nullptr,
                                        CpuThreadPool* opt_pool = nullptr) noexcept;

// Split-stage >32K QSA prefill helpers (overlap cold-KV gather + H2D with K/V/Q_gate + QKV norm):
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
                                               int32_t rope_pos_delta = 0) noexcept;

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
                                          int32_t rope_pos_delta = 0) noexcept;

hipError_t qsa_prefill_cold_stage_and_fa2_gpu(uint32_t pos_start,
                                              uint32_t n_tokens,
                                              QsaKvCacheGpu& kv_cache,
                                              QsaPrefillWorkspaceGpu& ws,
                                              float* d_out_attn_gated,
                                              bf16_t* d_out_bf16_direct,
                                              QsaFa2AccumMode accum_mode,
                                              hipStream_t stream,
                                              QsaColdKvContext& cold_ctx) noexcept;

hipError_t qsa_prefill_fa2_gpu(uint32_t pos_start,
                               uint32_t n_tokens,
                               const QsaPrefillWeightsGpu& weights,
                               QsaKvCacheGpu& kv_cache,
                               QsaPrefillWorkspaceGpu& ws,
                               float* d_out_attn_gated,
                               const float* d_hc_mixed = nullptr,
                               const float* d_q_gate_full = nullptr,
                               const float* d_k_raw = nullptr,
                               const float* d_v_raw = nullptr,
                               const float* d_idx_k_raw = nullptr,
                               const float* d_idx_q_raw = nullptr,
                               const int32_t* d_inp_pos_4d = nullptr,
                               float* d_out_attn_output = nullptr,
                               const QsaPrefillDebugOutGpu* dbg = nullptr,
                               QsaFa2AccumMode accum_mode = QsaFa2AccumMode::kLlamaCppF16Vkq,
                               float eps = kRmsNormEps,
                               hipStream_t stream = nullptr,
                               bf16_t* d_out_bf16_direct = nullptr,
                               const bf16_t* d_q_gate_bf16 = nullptr,
                               QsaColdKvContext* cold_ctx = nullptr,
                               int32_t rope_pos_delta = 0) noexcept;

}  // namespace xcal
