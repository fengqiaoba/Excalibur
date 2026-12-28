#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. QSA (Qwen Sparse Attention) Constants & Weight Views (docs/03 §2d–2e)
//    Active on trunk layers blk.{3,7,11,15,19,23,27,31,35,39} and MTP blk.40
// ============================================================================

inline constexpr uint32_t kQsaShortDenseMaxTokens =
    kIndexerTopKTokens + (kIndexerPoolStride - 1U);            // 2048 + 3 = 2051
inline constexpr uint32_t kQsaMaxSelectedCells = kQsaShortDenseMaxTokens;  // 2051
inline constexpr uint32_t kQsaMaxFlashSplits = 32U;

struct QsaAttnWeightsGpu {
    const bf16_t* w_q_gate_bf16 = nullptr;     // [8192, 2048] BF16 ([Q_h(256) | Gate_h(256)]_{h=0..15})
    const bf16_t* w_k_bf16 = nullptr;          // [512,  2048] BF16 (2 KV heads x 256)
    const bf16_t* w_v_bf16 = nullptr;          // [512,  2048] BF16 (2 KV heads x 256)
    const bf16_t* w_out_bf16 = nullptr;        // [2048, 4096] BF16
    const float* w_q_norm_f32 = nullptr;       // [256] F32
    const float* w_k_norm_f32 = nullptr;       // [256] F32
    const bf16_t* w_idx_q_bf16 = nullptr;      // [512,  2048] BF16 (4 heads x 128)
    const bf16_t* w_idx_k_bf16 = nullptr;      // [128,  2048] BF16 (1 head  x 128)
    const float* w_idx_q_norm_f32 = nullptr;   // [128] F32
    const float* w_idx_k_norm_f32 = nullptr;   // [128] F32
};

struct QsaLayerWeightsGpu {
    uint32_t layer_idx = 3U;
    HcMixWeightsGpu hc_attn{};
    QsaAttnWeightsGpu attn{};
    HcMixWeightsGpu hc_ffn{};
    const bf16_t* w_ffn_gate_inp_bf16 = nullptr;   // [256,  2048] BF16
    const float* w_shexp_gate_inp_f32 = nullptr;   // [2048] F32
    const bf16_t* w_shexp_gate_up_bf16 = nullptr;  // [1024, 2048] BF16 (kTile16GateUp)
    const bf16_t* w_shexp_down_bf16 = nullptr;     // [2048,  512] BF16
};

// Uploads all dense GPU tensors for a QSA layer (blk.{3..39} or blk.40) from PackLoader into VramArena.
bool upload_qsa_layer_weights(VramArena& arena,
                              const PackLoader& pack,
                              uint32_t layer_idx,
                              QsaLayerWeightsGpu* out_weights) noexcept;

// ============================================================================
// 2. QSA KV Cache + 4-Token Mean-Pooled Indexer Cache View
//    - KV layout: FP16 [max_seq, n_head_kv=2, head_dim=256] (= GGML [256, 2, max_seq]),
//      so each cell's 2 KV heads are 1,024 B contiguous (512 B = 4x128 B sectors per head).
//    - Tier-512K ready: if `vram_kv_cap < max_seq` and `d_host_mapped_{k,v} != nullptr`,
//      `d_{k,v}_cache` acts as a circular GPU hot window `[pos % vram_kv_cap]` for the
//      latest `vram_kv_cap` cells while older selected cells read seamlessly from
//      device-mapped pinned host RAM `d_host_mapped_{k,v}`!
//    - Indexer pool `d_idx_k_pool`: FP16 [max_pools, 128] always 100% resident in VRAM
//      (at 512K: 131,072 * 128 * 2 B = 32 MiB/layer * 11 layers = 352 MiB total).
// ============================================================================

struct QsaKvCacheView {
    fp16_t* d_k_cache = nullptr;         // [vram_kv_cap, 2, 256] FP16 in GPU VRAM
    fp16_t* d_v_cache = nullptr;         // [vram_kv_cap, 2, 256] FP16 in GPU VRAM
    fp16_t* d_host_mapped_k = nullptr;   // Optional Tier-512K device-mapped pinned host K [max_seq, 2, 256]
    fp16_t* d_host_mapped_v = nullptr;   // Optional Tier-512K device-mapped pinned host V [max_seq, 2, 256]
    fp16_t* h_k_host_kv = nullptr;       // Optional Tier-512K pageable host K [max_seq, 2, 256] (0 B GTT)
    fp16_t* h_v_host_kv = nullptr;       // Optional Tier-512K pageable host V [max_seq, 2, 256] (0 B GTT)
    void* h_bounce_pinned = nullptr;     // Shared bounded pinned bounce buffer (0 B extra GTT)
    std::size_t bounce_bytes = 0;
    void* d_cold_kv_slab = nullptr;      // Shared dead-workspace VRAM slab for >32K cold decode blocks
    std::size_t cold_kv_slab_bytes = 0;
    CpuThreadPool* cpu_pool = nullptr;   // Optional 6P+8E thread pool for fast >32K cold KV gather

    fp16_t* d_idx_k_raw = nullptr;       // [idx_raw_cap, 128] FP16 ring of raw un-normed indexer keys
    int32_t* d_idx_pos_4d = nullptr;     // [idx_raw_cap, 4] int32 ring of 4D M-RoPE positions per cell
    fp16_t* d_idx_k_pool = nullptr;      // [max_pools, 128] FP16 pooled+normed+first-pos-IMRoPEd keys

    uint32_t max_seq = 0;
    uint32_t vram_kv_cap = 0;
    uint32_t idx_raw_cap = 0;
    uint32_t max_pools = 0;
    KvPrecision kv_precision = KvPrecision::kFp16;  // Set from StateManager; kFp16 default for standalone unit tests

    static constexpr std::size_t required_vram_bytes(uint32_t max_seq_len,
                                                     uint32_t vram_window_cap = 0,
                                                     uint32_t raw_ring_cap = 0,
                                                     KvPrecision kv_prec = KvPrecision::kFp16) noexcept {
        const std::size_t kv_cap = (vram_window_cap > 0) ? vram_window_cap : max_seq_len;
        const std::size_t raw_cap = (raw_ring_cap > 0) ? raw_ring_cap : max_seq_len;
        const std::size_t pools = (static_cast<std::size_t>(max_seq_len) + 3ULL) / 4ULL;
        return align_up(kv_cap * kv_cell_bytes(kv_prec), 128) * 2ULL +
               align_up(raw_cap * kIndexerDim * sizeof(fp16_t), 128) +
               align_up(raw_cap * 4ULL * sizeof(int32_t), 128) +
               align_up(pools * kIndexerDim * sizeof(fp16_t), 128);
    }

    bool bind_vram(void* dev_buf,
                   std::size_t buf_bytes,
                   uint32_t max_seq_len,
                   uint32_t vram_window_cap = 0,
                   uint32_t raw_ring_cap = 0,
                   KvPrecision kv_prec = KvPrecision::kFp16) noexcept;
};

// ============================================================================
// 3. Zero-Alloc Pre-Bound QSA Decode Workspace & MoE Execution Backend Hooks
// ============================================================================

struct QsaDecodeWorkspaceGpu {
    HcMixWorkspaceGpu hc_ws{};

    float* d_cur_mixed = nullptr;       // [max_tokens, 2048]
    float* d_hc_inject = nullptr;       // [max_tokens, 4]
    float* d_q_gate = nullptr;          // [max_tokens, 8192]
    float* d_k_raw = nullptr;           // [max_tokens, 512]
    float* d_v_raw = nullptr;           // [max_tokens, 512]
    float* d_idx_k_raw_f32 = nullptr;   // [max_tokens, 128]
    float* d_idx_q_raw = nullptr;       // [max_tokens, 512]
    float* d_q_rot = nullptr;           // [max_tokens, 16, 256]
    float* d_idx_q = nullptr;           // [max_tokens, 4, 128]

    float* d_idx_scores = nullptr;      // [max_tokens, max_pools_padded]
    int32_t* d_topk_pools = nullptr;    // [max_tokens, 512]
    int32_t* d_vis_cells = nullptr;     // [max_tokens, 2051] (sorted ascending for coalesced GQA)
    uint32_t* d_vis_counts = nullptr;   // [max_tokens]

    float* d_flash_part_m = nullptr;    // [max_tokens, kQsaMaxFlashSplits, 16]
    float* d_flash_part_l = nullptr;    // [max_tokens, kQsaMaxFlashSplits, 16]
    float* d_flash_part_o = nullptr;    // [max_tokens, kQsaMaxFlashSplits, 16, 256]
    float* d_attn_gated = nullptr;      // [max_tokens, 4096]
    float* d_attn_out = nullptr;        // [max_tokens, 2048]
    float* d_res_hc_mid = nullptr;      // [max_tokens, 8192]

    // FFN / MoE scratch buffers
    float* d_moe_logits = nullptr;      // [max_tokens, 256]
    int32_t* d_topk_ids = nullptr;      // [max_tokens, 8]
    float* d_topk_weights = nullptr;    // [max_tokens, 8]
    int8_t* d_x_qs = nullptr;           // [max_tokens, 2048]
    float* d_x_d = nullptr;             // [max_tokens, 64]
    float* d_gu_tmp = nullptr;          // [max_tokens, 1024]
    float* d_h_f32 = nullptr;           // [max_tokens, 512]
    int8_t* d_h_qs = nullptr;           // [max_tokens, 512]
    float* d_h_d = nullptr;             // [max_tokens, 16]
    float* d_shexp_gated = nullptr;     // [max_tokens, 2048]
    float* d_gpu_moe = nullptr;         // [max_tokens, 2048]
    float* d_cpu_moe = nullptr;         // [max_tokens, 2048]
    float* d_ffn_out = nullptr;         // [max_tokens, 2048]

    uint32_t max_tokens = 0;
    uint32_t max_pools_padded = 0;

    static std::size_t required_bytes(uint32_t max_tok, uint32_t max_pools) noexcept;
    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok, uint32_t max_pools) noexcept;
};

struct QsaMoEBackendConfig {
    // Optional GPU VRAM hot-expert slot table (slot >= 0 -> GPU, -1 -> CPU)
    const int16_t* d_vram_slot_map = nullptr;     // [256]
    const Q8_0SView* h_gpu_hot_gate_up = nullptr;
    const Q8_0SView* h_gpu_hot_down = nullptr;
    MoeRoutePartition* h_pinned_part = nullptr;
    MoeRoutePartition* d_pinned_part = nullptr;

    // CPU AVX-VNNI cold expert pool (either 2 MiB HugePage TrunkExpertArena or zero-copy PackLoader)
    const TrunkExpertArena* cpu_expert_arena = nullptr;
    const PackLoader* pack_fallback = nullptr;
    CpuThreadPool* cpu_pool = nullptr;
    VnniMoEWorkspace* cpu_moe_ws = nullptr;
};

// Optional zero-overhead debug/verification tap outputs (all null in production Decode)
struct QsaDebugOutputs {
    bool force_indexer_eval = false;     // Run indexer_q/score/top_k even when L <= 2051
    uint32_t score_stride_override = 0;  // Optional padded stride (e.g. 576 to match llama.cpp n_kv/4)

    float* d_hc_attn_mixed = nullptr;    // [T, 2048]
    float* d_hc_attn_inject = nullptr;   // [T, 4]
    float* d_qcur_full = nullptr;        // [T, 8192]
    float* d_kcur_raw = nullptr;         // [T, 512]
    float* d_vcur_raw = nullptr;         // [T, 512]
    float* d_qcur_normed = nullptr;      // [T, 16, 256]
    float* d_kcur_normed = nullptr;      // [T, 2, 256]
    float* d_qcur = nullptr;             // [T, 16, 256]
    float* d_kcur = nullptr;             // [T, 2, 256]
    float* d_vcur = nullptr;             // [T, 2, 256]

    float* d_idx_k_raw = nullptr;        // [T, 128]
    float* d_idx_pool_k_new = nullptr;   // [num_new_pools, 128]
    uint32_t* h_num_new_pools = nullptr;
    float* d_idx_q = nullptr;            // [T, 4, 128]
    float* d_idx_score = nullptr;        // [T, score_stride]
    uint32_t* h_score_stride = nullptr;
    int32_t* d_idx_topk = nullptr;       // [T, 512]

    float* d_attn_pregate = nullptr;     // [T, 4096]
    float* d_attn_gated = nullptr;       // [T, 4096]
    float* d_attn_output = nullptr;      // [T, 2048]
    float* d_hc_combine_attn = nullptr;  // [T, 8192]

    float* d_hc_ffn_mixed = nullptr;     // [T, 2048]
    float* d_hc_ffn_inject = nullptr;    // [T, 4]
    float* d_moe_logits = nullptr;       // [T, 256]
    int32_t* d_moe_topk_ids = nullptr;   // [T, 8]
    float* d_moe_topk_weights = nullptr; // [T, 8]
    float* d_shexp_raw = nullptr;        // [T, 2048]
    float* d_shexp_gated = nullptr;      // [T, 2048]
    float* d_ffn_out = nullptr;          // [T, 2048]
};

// ============================================================================
// 4. QSA Forward Pass Entry Points (Store-Only KV Populate, Attn Sublayer, Full Layer)
// ============================================================================

// Store-only KV + Indexer cache population from pre-mixed `d_cur_mixed` [n_tokens, 2048]
// across arbitrary batch sizes (chunks internally over ws.max_tokens; ideal for MTP catch-up
// and prefill reference KV hydration).
hipError_t qsa_populate_kv_from_mixed_gpu(const float* d_cur_mixed,
                                          uint32_t start_pos,
                                          uint32_t n_tokens,
                                          const QsaAttnWeightsGpu& weights,
                                          QsaKvCacheView& kv_cache,
                                          QsaDecodeWorkspaceGpu& ws,
                                          const int32_t* d_mrope_pos_4d = nullptr,
                                          float eps = kRmsNormEps,
                                          hipStream_t stream = nullptr,
                                          int32_t rope_pos_delta = 0) noexcept;

// Fast store-only KV + Indexer cache append from pre-projected [n_tokens, 512/512/128] buffers.
hipError_t mirror_qsa_kv_range_to_host(const QsaKvCacheView& kv,
                                       uint32_t start_pos,
                                       uint32_t n_tokens,
                                       hipStream_t stream) noexcept;

hipError_t qsa_append_kv_from_proj_gpu(const float* d_k_raw,
                                       const float* d_v_raw,
                                       const float* d_idx_k_raw_f32,
                                       uint32_t start_pos,
                                       uint32_t n_tokens,
                                       const QsaAttnWeightsGpu& weights,
                                       QsaKvCacheView& kv_cache,
                                       float eps = kRmsNormEps,
                                       hipStream_t stream = nullptr,
                                       bool mirror_host_kv = true,
                                       const int32_t* d_mrope_pos_4d = nullptr,
                                       int32_t rope_pos_delta = 0) noexcept;

// Rebuilds `num_pools` 4-token mean-pooled + RMSNorm + first-member IMRoPE indexer pools
// [first_pool .. first_pool + num_pools - 1] from `kv_cache.d_idx_k_raw` into `kv_cache.d_idx_k_pool`.
hipError_t qsa_rebuild_kpool_gpu(const QsaAttnWeightsGpu& weights,
                                 QsaKvCacheView& kv_cache,
                                 uint32_t first_pool,
                                 uint32_t num_pools,
                                 float* dbg_pool_k_new = nullptr,
                                 float eps = kRmsNormEps,
                                 hipStream_t stream = nullptr) noexcept;

// Executes QSA Attention sublayer from `d_cur_mixed` [n_tokens, 2048] at positions
// [start_pos .. start_pos + n_tokens - 1] -> `d_out_attn` [n_tokens, 2048].
hipError_t qsa_attention_decode_gpu(const float* d_cur_mixed,
                                    uint32_t start_pos,
                                    uint32_t n_tokens,
                                    const QsaAttnWeightsGpu& weights,
                                    QsaKvCacheView& kv_cache,
                                    QsaDecodeWorkspaceGpu& ws,
                                    float* d_out_attn,
                                    const int32_t* d_mrope_pos_4d = nullptr,
                                    float eps = kRmsNormEps,
                                    QsaDebugOutputs* dbg = nullptr,
                                    hipStream_t stream = nullptr,
                                    bool mirror_host_kv = true,
                                    int32_t rope_pos_delta = 0) noexcept;

// Executes Post-Attention FFN sublayer (pre-FFN HC -> 256-expert Top-8 MoE +
// Sigmoid-gated Shared Expert -> HC combine) from `d_res_hc_mid` [n_tokens, 4, 2048]
// producing `d_out_res_hc` [n_tokens, 4, 2048].
hipError_t qsa_ffn_decode_gpu(const float* d_res_hc_mid,
                              uint32_t n_tokens,
                              const QsaLayerWeightsGpu& weights,
                              QsaDecodeWorkspaceGpu& ws,
                              const QsaMoEBackendConfig& moe_cfg,
                              float* d_out_res_hc,
                              float eps = kRmsNormEps,
                              HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp,
                              QsaDebugOutputs* dbg = nullptr,
                              hipStream_t stream = nullptr) noexcept;

// Executes full QSA Transformer layer (pre-attn HC -> QSA GQA -> HC combine ->
// pre-FFN HC -> 256-expert Top-8 MoE + Sigmoid-gated Shared Expert -> HC combine)
// producing `d_out_res_hc` [n_tokens, 4, 2048] (`l_last-{il}`).
hipError_t qsa_layer_decode_forward(const float* d_res_hc_in,
                                    uint32_t start_pos,
                                    uint32_t n_tokens,
                                    const QsaLayerWeightsGpu& weights,
                                    QsaKvCacheView& kv_cache,
                                    QsaDecodeWorkspaceGpu& ws,
                                    const QsaMoEBackendConfig& moe_cfg,
                                    float* d_out_res_hc,
                                    const int32_t* d_mrope_pos_4d = nullptr,
                                    float eps = kRmsNormEps,
                                    HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp,
                                    QsaDebugOutputs* dbg = nullptr,
                                    hipStream_t stream = nullptr,
                                    bool mirror_host_kv = false,
                                    int32_t rope_pos_delta = 0) noexcept;

}  // namespace xcal
