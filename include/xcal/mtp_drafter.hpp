#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/gpu_sampler.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/prefill_pipeline.hpp"
#include "xcal/qsa_ops.hpp"
#include "xcal/state_manager.hpp"
#include "xcal/types.hpp"
#include "xcal/vision.hpp"

namespace xcal {

// ============================================================================
// M5.1 Native blk.40 MTP Self-Chained Speculative Drafter, 65K Proposal Head,
// Prefix Suffix-Copy Bypass & Lossless Rejection Sampler
//   - Implements exact qwen4exp blk.40 forward math (docs/03 §2g):
//       nextn.enorm + grouped 4-stream nextn.hnorm -> nextn.eh_proj ->
//       blk.40 QSA (with L > 2051 Top-512 Lightning Indexer) ->
//       early catch-up row crop -> blk.40 BF16 Top-8 MoE + Shared Expert ->
//       nextn.hc_head_{norm,down,up} -> shared trunk output.weight (65K gather).
//   - Configurable blk.40 VRAM hot-expert cache (0..256 BF16 slots) + 5P+8E
//     AVX2+FMA BF16 multi-core CpuThreadPool execution over 2 MiB THP RAM
//     (zero static MAP_HUGETLB theft when trunk occupies all 16,320 pages).
//   - Zero duplicate KV or LM Head VRAM when bound to Engine's StateManager
//     and resident output.weight / draft_vocab_65k.
// ============================================================================

struct MtpDrafterConfig {
    uint32_t max_seq_len = 32768;                // Used when ext_state_mgr == nullptr
    uint32_t vram_kv_window = 32768;             // Used when ext_state_mgr == nullptr
    KvPrecision kv_precision = KvPrecision::kInt8;  // Overridden by ext_state_mgr->kv_precision() when attached
    uint32_t max_batch_tokens = 32;              // Chunk size for prefill_kv & step-0 catch-up
    uint32_t max_draft_steps = kMaxDraftSteps;   // S in [0 .. 3]
    uint32_t num_gpu_expert_slots = 0;           // 0..256 BF16 expert slots in VRAM (6 MiB/slot)
    bool enable_online_lfu = true;               // Async online LFU for blk.40 GPU BF16 hot slots
    bool stage_cpu_experts_thp = true;           // Copy experts_mtp.xcal to 2 MiB THP anonymous RAM
    bool use_draft_vocab_65k = true;             // true: 65,536 ascending gather; false: 248,320 full
    float draft_min_p_threshold = 0.22f;         // Early-stop draft step when p_max < threshold (steps 0..2)
    float draft_ext_prev_min_p = 0.90f;          // Min prior-step confidence required to attempt step >= 3
    float draft_ext_min_p = 0.85f;               // Early-stop threshold for extended draft step >= 3
    bool enable_suffix_copy = true;              // Enable < 2 us prefix N-gram suffix copy bypass
    uint32_t suffix_min_ngram = 4;               // Minimum exact token suffix match (3..8)
    uint32_t suffix_ext_min_ngram = 6;           // Minimum match length to extend suffix copy beyond 3 drafts
    uint32_t suffix_search_window = 0;           // 0 = full prompt/history lookback (0 VRAM)
    std::size_t vram_safety_margin_bytes = kGpuVramSafetyMarginBytes;
};

struct MtpSamplingParams {
    float temperature = 0.0f;         // 0.0f = exact greedy; > 0.0f = lossless rejection sampling
    uint32_t top_k = 0;               // 0 = disabled
    float top_p = 1.0f;               // 1.0f = disabled
    float min_p = 0.0f;               // 0.0f = disabled
    float repeat_penalty = 1.0f;      // 1.0f = disabled
    float presence_penalty = 0.0f;    // 0.0f = disabled
    float frequency_penalty = 0.0f;   // 0.0f = disabled

    bool has_penalties() const noexcept {
        return (repeat_penalty != 1.0f && repeat_penalty > 0.0f) ||
               (presence_penalty != 0.0f) ||
               (frequency_penalty != 0.0f);
    }
};

struct alignas(16) DraftHeadSummary {
    int32_t token_id = 0;        // Mapped full-vocabulary token ID in [0, 248320)
    uint32_t slot_id = 0;        // Raw row index in [0, 65536) or [0, 248320)
    float max_logit = 0.0f;      // Maximum raw logit value
    float p_max = 0.0f;          // Exact softmax probability of top-1 token
};

struct MtpDraftProposal {
    uint32_t num_drafts = 0;     // S_act in [0 .. kMaxDraftSteps]
    bool used_suffix_copy = false;
    bool stopped_by_min_p = false;
    uint32_t catchup_flushed = 0;
    std::array<int32_t, kMaxDraftSteps> tokens{};
    std::array<float, kMaxDraftSteps> top1_probs{};
    std::array<float, kMaxDraftSteps> sampled_q_probs{};
};

struct MtpVerifyResult {
    uint32_t num_drafts_submitted = 0;  // S_act
    uint32_t num_drafts_accepted = 0;   // d in [0 .. S_act]
    uint32_t num_rejected = 0;          // R = S_act - d
    uint32_t num_emitted = 0;           // 1 + d in [1 .. kMaxDraftSteps + 1]
    int32_t bonus_token = 0;            // Token sampled/argmaxed at verify row d
    std::array<int32_t, kMaxDraftSteps + 1U> emitted_tokens{};
};

struct MtpDebugTaps {
    QsaDebugOutputs qsa{};
    const float* d_override_hc_ffn_mixed = nullptr;  // Optional [T_out, 2048] checkpoint input
    const float* d_override_result_norm = nullptr;   // Optional [T_out, 2048] checkpoint input
    float* d_mtp_tok_embd = nullptr;    // [B, 2048]    -> mtp_tok_embd-40
    float* d_mtp_enorm = nullptr;       // [B, 4, 2048] -> mtp_enorm-40
    float* d_mtp_hnorm = nullptr;       // [B, 4, 2048] -> mtp_hnorm-40
    float* d_mtp_eh_proj = nullptr;     // [B, 4, 2048] -> mtp_eh_proj-40
    float* d_ffn_moe_out = nullptr;     // [T_out, 2048]-> ffn_moe_out-40
    float* d_h_nextn_40 = nullptr;      // [T_out, 8192]-> h_nextn-40 / l_last-40
    float* d_result_norm = nullptr;     // [T_out, 2048]-> result_norm
    float* d_result_output = nullptr;   // [T_out, V]   -> result_output
};

struct MtpTelemetry {
    uint64_t draft_rounds = 0;
    uint64_t suffix_copy_hits = 0;
    uint64_t min_p_early_stops = 0;
    uint64_t total_drafts_proposed = 0;
    uint64_t total_drafts_accepted = 0;
    uint64_t total_tokens_emitted = 0;
    uint64_t gpu_expert_evals = 0;
    uint64_t cpu_expert_evals = 0;

    double avg_accepted_len() const noexcept {
        return (draft_rounds > 0)
                   ? (static_cast<double>(total_tokens_emitted) / static_cast<double>(draft_rounds))
                   : 0.0;
    }
};

struct MtpNextnWeightsGpu {
    const float* w_enorm_f32 = nullptr;      // [2048] F32
    const float* w_hnorm_f32 = nullptr;      // [8192] = [4, 2048] F32
    const bf16_t* w_eh_proj_bf16 = nullptr;  // [2048, 4096] BF16 (GGML ne=[4096, 2048])
    HcMixWeightsGpu hc_head{};               // blk.40.nextn.hc_head_{norm,down,up} (no inject)
};

// Pre-allocated workspace for 2-stage lock-free 5P+8E AVX2+FMA BF16 SwiGLU MoE
struct MtpBf16CpuWorkspace {
    static constexpr uint32_t kMaxUnique = kNumExpertsUsed * kMaxVerifyTokens;  // 40

    XCAL_CACHELINE_ALIGN std::array<float, kMaxVerifyTokens * kHiddenDim> x_bf16_f32{};
    XCAL_CACHELINE_ALIGN std::array<float, kMaxUnique * kMaxVerifyTokens * kExpertFfnDim> h_fp32{};
    struct XCAL_CACHELINE_ALIGN ExpertSync {
        std::atomic<uint32_t> p1_rem{0};
        std::atomic<uint32_t> h_ready{0};
    };
    std::array<ExpertSync, kMaxUnique> exp_sync{};
};

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    bool init(const PackLoader& pack,
              const HostEmbdPle& host_embd,
              CpuThreadPool* cpu_pool,
              const MtpDrafterConfig& cfg = {},
              StateManager* ext_state_mgr = nullptr,
              const Q8_0SView* ext_d_output_weight = nullptr,
              const uint32_t* ext_d_draft_vocab_65k = nullptr,
              std::string* err_out = nullptr,
              const QsaLayerWeightsGpu* ext_qsa_w = nullptr,
              const MtpNextnWeightsGpu* ext_nextn_w = nullptr,
              fp16_t* ext_d_idx_k_raw = nullptr,
              int32_t* ext_d_idx_pos_4d = nullptr,
              uint32_t ext_idx_raw_cap = 0);

    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    // Resets blk.40 KV/indexer state, catch-up queue, and suffix-copy token history.
    bool reset(hipStream_t stream = nullptr) noexcept;

    // Synchronizes host-side MTP metadata after `PrefixCache` restores `StateManager`
    // WITHOUT zeroing the restored blk.40 KV/indexer buffers in VRAM.
    bool sync_after_state_restore(const int32_t* tokens,
                                  uint32_t count,
                                  bool blk40_kv_matches_count) noexcept;

    // Configures which blk.40 BF16 routed experts reside in the GPU VRAM hot cache
    // (`count <= cfg_.num_gpu_expert_slots`; count == 0 forces 100% CPU 5P+8E AVX2 execution).
    bool set_gpu_hot_experts(const uint32_t* expert_ids,
                             uint32_t count,
                             hipStream_t stream = nullptr) noexcept;

    // Hydrates blk.40 KV + 4-token QSA indexer pools for prompt tokens [0 .. n_tokens - 1]
    // using right-shifted trunk hidden states [0, h_0^tgt, ..., h_{n_tokens - 2}^tgt]
    // while skipping 100% of blk.40 GQA readout and 256-expert MoE.
    bool prefill_kv(const int32_t* prompt_tokens,
                    const float* h_or_d_trunk_h_nextn,
                    bool h_is_on_device,
                    uint32_t n_tokens,
                    hipStream_t stream = nullptr) noexcept;

    // Streaming/continuation variant that appends `n_tokens` starting at current `mtp_true_kv_len_`.
    // When `mtp_true_kv_len_ > 0`, `opt_prev_h_nextn` must point to the 8192-float trunk h_nextn
    // of position `mtp_true_kv_len_ - 1` (host or device matching `h_is_on_device`).
    bool prefill_kv_append(const int32_t* chunk_tokens,
                           const float* h_or_d_trunk_h_nextn,
                           const float* opt_prev_h_nextn,
                           bool h_is_on_device,
                           uint32_t n_tokens,
                           hipStream_t stream = nullptr) noexcept;

    // Binds shared bounded pinned bounce + dead-workspace VRAM cold-KV slab for Tier-512K >32K.
    void bind_host_kv_staging(void* h_bounce_pinned,
                              std::size_t bounce_bytes,
                              void* d_cold_kv_slab,
                              std::size_t cold_kv_slab_bytes) noexcept;

    // Ultra-fast WMMA BF16 chunked prefill for blk.40 KV directly from device h_nextn
    // (`d_chunk_h_nextn` = [n_tokens, 8192] on GPU), zero host-RAM overhead!
    // Optional multimodal `image_spans` + token-major `h_pos_4d` ([n_tokens, 4]) hydrate
    // blk.40 with exact visual embeddings and 2D IMRoPE coordinates during image prefills.
    bool prefill_kv_fast_bf16_gpu(PrefillBf16Context& bf16_ctx,
                                  const PrefillScratchLayout& scratch,
                                  const int32_t* chunk_tokens,
                                  const float* d_chunk_h_nextn,
                                  const float* opt_h_prev_h_nextn,
                                  uint32_t n_tokens,
                                  hipStream_t stream = nullptr,
                                  const MultimodalImageSpan* image_spans = nullptr,
                                  uint32_t num_image_spans = 0U,
                                  uint32_t span_token_offset = 0U,
                                  const int32_t* h_pos_4d = nullptr) noexcept;

    // Variant taking pre-dequantized token embeddings [n_tokens, 2048] (or [n_tokens, 8192] hc_init
    // with `embd_stride = 8192`) directly, plus optional token IDs for suffix-copy history.
    bool prefill_kv_from_embd(const float* h_or_d_tok_embd,
                              uint32_t embd_stride,
                              bool embd_on_device,
                              const float* h_or_d_trunk_h_nextn,
                              bool h_on_device,
                              uint32_t n_tokens,
                              const int32_t* opt_prompt_tokens = nullptr,
                              hipStream_t stream = nullptr) noexcept;

    // Executes a single or batched blk.40 forward pass at [start_pos .. start_pos + n_batch - 1].
    // When `crop_to_last_before_ffn` is true and `n_batch > 1`, updates blk.40 KV/kpool for all
    // `n_batch` rows and crops to ONLY the final frontier row (`n_out = 1`) before blk.40 MoE!
    hipError_t forward_step(const int32_t* h_tokens,
                            const float* d_h_prev,
                            uint32_t start_pos,
                            uint32_t n_batch,
                            bool crop_to_last_before_ffn,
                            bool full_vocab_logits,
                            float* d_out_h_mtp,
                            float* d_out_result_norm,
                            float* d_out_logits,
                            DraftHeadSummary* h_out_summary = nullptr,
                            MtpDebugTaps* dbg = nullptr,
                            hipStream_t stream = nullptr,
                            bool mirror_host_kv = true) noexcept;

    // Runs post-attention blk.40 BF16 MoE + Sigmoid Shared Exp + nextn.hc_head + Proposal Head
    // (`draft_vocab_65k[65536]` gather or full `248,320` vocab) directly on `d_res_hc_mid`.
    hipError_t forward_ffn_and_head(const float* d_res_hc_mid,
                                    uint32_t n_out,
                                    bool full_vocab_logits,
                                    float* d_out_h_mtp,
                                    float* d_out_result_norm,
                                    float* d_out_logits,
                                    DraftHeadSummary* h_out_summary = nullptr,
                                    MtpDebugTaps* dbg = nullptr,
                                    hipStream_t stream = nullptr) noexcept;

    // Marks `target_kv_len` as confirmed true-h_tgt KV length (for direct `forward_step` callers).
    void mark_true_kv_len(uint32_t target_kv_len) noexcept;

    // Self-chained S <= 3 drafting with i=0 batched catch-up crop, draft_vocab_65k gather,
    // draft min-p confidence early stop, and optional < 2 us prefix N-gram suffix copy bypass.
    bool draft(int32_t anchor_token,
               uint32_t anchor_pos,
               const float* h_or_d_anchor_h_tgt,
               bool h_is_on_device,
               MtpDraftProposal* out_proposal,
               const MtpSamplingParams& sampling = {},
               uint32_t max_steps_override = 0,
               hipStream_t stream = nullptr) noexcept;

    // Lossless verification & rejection sampling over trunk full-248,320 verify logits [1 + S_act]:
    //   - Rewinds speculative blk.40 KV cells written by self-chained steps i >= 1.
    //   - Queues accepted true-h_tgt catch-up pairs for next round's i=0 batched refresh.
    //   - Updates prefix N-gram suffix-copy history with confirmed tokens.
    bool verify_and_accept(int32_t anchor_token,
                           uint32_t anchor_pos,
                           const float* h_or_d_anchor_h_tgt,
                           bool anchor_h_on_device,
                           const MtpDraftProposal& proposal,
                           const float* h_or_d_target_logits,
                           bool logits_on_device,
                           const float* h_or_d_target_h_nextn,
                           bool h_nextn_on_device,
                           const MtpSamplingParams& sampling,
                           MtpVerifyResult* out_result,
                           uint64_t* inout_rng_state = nullptr,
                           hipStream_t stream = nullptr) noexcept;

    // Explicit lossless rollback of blk.40 KV + raw indexer ring + 4-token pooled indexer cache
    // back to `target_kv_len` (zeroes all rejected VRAM cells & rewinds pending queues).
    bool rollback_kv_to(uint32_t target_kv_len, hipStream_t stream = nullptr) noexcept;

    // Captures / restores blk.40 unpooled raw indexer tail (`seq_len % 4` entries, <= 816 B)
    // so M10.4b partial LCP rollbacks preserve bit-exact 4-token pool boundaries.
    bool capture_indexer_tail(uint32_t seq_len,
                              std::vector<fp16_t>* out_k_raw,
                              std::vector<int32_t>* out_pos_4d,
                              hipStream_t stream = nullptr) const noexcept;
    bool restore_indexer_tail(uint32_t seq_len,
                              const std::vector<fp16_t>& k_raw,
                              const std::vector<int32_t>& pos_4d,
                              hipStream_t stream = nullptr) noexcept;

    // Scalar multimodal RoPE offset (`kv_cell_pos - logical_rope_pos`, 0 for pure text).
    // Applied strictly to blk.40 Q/K/indexer RoPE angles; KV slots & causal masks stay logical.
    void set_rope_pos_delta(int32_t delta) noexcept { rope_pos_delta_ = delta; }
    int32_t rope_pos_delta() const noexcept { return rope_pos_delta_; }

    // Enqueues a confirmed (token_id, pos, h_prev[8192]) entry into catchup_queue_ (used when
    // decoding the final token without draft steps so flush_catchup_kv leaves zero hole).
    bool enqueue_catchup(int32_t token_id,
                         uint32_t pos,
                         const float* h_prev_8192) noexcept;

    // Flushes all pending entries in `catchup_queue_` into blk.40 VRAM KV (plus host_kv
    // mirror & StateManager sync on Tier-512K >32K) using store-only KV populate (zero MoE/head).
    bool flush_catchup_kv(hipStream_t stream = nullptr) noexcept;

    // Initializes GPU + host token frequency table from full confirmed token history (for
    // native GPU presence_penalty / frequency_penalty / repeat_penalty during MTP decode).
    bool init_penalty_counts(const int32_t* tokens,
                             uint32_t count,
                             hipStream_t stream = nullptr) noexcept;

    // Incrementally updates GPU + host token frequency counts with 1..kMaxVerifyTokens confirmed tokens.
    bool add_penalty_tokens(const int32_t* tokens,
                            uint32_t count,
                            hipStream_t stream = nullptr) noexcept;

    //Prefix N-gram suffix copy lookup over current token history + `anchor_token` (< 2 us).
    uint32_t match_suffix_copy(int32_t anchor_token,
                               uint32_t max_drafts,
                               int32_t* out_draft_tokens) const noexcept;
    void record_accepted_tokens(const int32_t* tokens, uint32_t count) noexcept;

    // Accessors for testing, telemetry, and bitwise state verification
    uint64_t lfu_coherence_acquire_count() const noexcept { return lfu_coherence_acquire_count_; }
    bool lfu_compute_acquire_pending() const noexcept { return lfu_compute_acquire_pending_; }
    const MtpDrafterConfig& config() const noexcept { return cfg_; }
    MtpDrafterConfig& mutable_config() noexcept { return cfg_; }
    const QsaLayerWeightsGpu& qsa_weights() const noexcept { return qsa_w_; }
    const MtpNextnWeightsGpu& nextn_weights() const noexcept { return nextn_w_; }
    QsaKvCacheView& kv_cache() noexcept { return kv_cache_; }
    const QsaKvCacheView& kv_cache() const noexcept { return kv_cache_; }

    uint32_t true_kv_len() const noexcept { return mtp_true_kv_len_; }
    void reset_session_expert_counts() noexcept { session_expert_counts_.fill(0U); }
    void export_session_expert_counts(std::vector<uint32_t>* out) const {
        if (out == nullptr) return;
        out->assign(session_expert_counts_.begin(), session_expert_counts_.end());
    }
    void adapt_gpu_hot_from_counts(const uint32_t* counts_256) noexcept;
    uint32_t spec_kv_len() const noexcept { return mtp_spec_kv_len_; }
    uint32_t pending_catchup_count() const noexcept {
        return static_cast<uint32_t>(catchup_queue_.size());
    }
    uint32_t active_gpu_expert_slots() const noexcept { return active_gpu_slots_; }
    const std::vector<int32_t>& token_history() const noexcept { return token_history_; }

    const MtpTelemetry& telemetry() const noexcept { return telemetry_; }
    void reset_telemetry() noexcept { telemetry_ = MtpTelemetry{}; }

private:
    struct CatchupEntry {
        int32_t token_id = 0;
        uint32_t pos = 0;
        std::array<float, kHcTotalWidth> h_prev{};
    };

    static constexpr uint32_t kSuffixHashBuckets = 65536U;  // Power of 2 (0 VRAM, ~2.3 MiB host RAM)
    static constexpr uint32_t kSuffixBucketWays = 4U;       // 4 most recent positions per bucket

    struct SuffixHashBucket {
        uint32_t end_pos[kSuffixBucketWays]{0, 0, 0, 0};
        uint8_t count = 0;
        uint8_t next_way = 0;
    };

    const bf16_t* cpu_expert_gu_bf16(uint32_t expert_id) const noexcept;
    const bf16_t* cpu_expert_dn_bf16(uint32_t expert_id) const noexcept;

    hipError_t stage_tok_embd_h2d(const int32_t* h_tokens,
                                  uint32_t count,
                                  hipStream_t stream) noexcept;

    hipError_t run_mtp_ffn_sublayer(const float* d_res_hc_mid,
                                    uint32_t n_tokens,
                                    float* d_out_res_hc,
                                    MtpDebugTaps* dbg,
                                    hipStream_t stream) noexcept;

    bool drain_catchup_prefix(uint32_t drain_count, hipStream_t stream) noexcept;
    GpuPenaltyParams make_gpu_penalty_params(const MtpSamplingParams& sampling,
                                             const int32_t* extra_tokens,
                                             uint32_t num_extra,
                                             bool per_row_progressive) const noexcept;
    void index_history_position(uint32_t end_idx) noexcept;
    void rebuild_suffix_index() noexcept;
    void step_gpu_hot_lfu() noexcept;

    bool initialized_ = false;
    MtpDrafterConfig cfg_{};
    const PackLoader* pack_ = nullptr;
    const HostEmbdPle* host_embd_ = nullptr;
    CpuThreadPool* cpu_pool_ = nullptr;
    StateManager* ext_state_mgr_ = nullptr;

    VramArena vram_arena_;
    PinnedHostArena pinned_arena_;

    // Optional 2 MiB-aligned THP anonymous mmap for 1,536 MiB BF16 experts_mtp.xcal
    void* thp_raw_map_ = nullptr;
    std::size_t thp_raw_bytes_ = 0;
    uint8_t* thp_experts_base_ = nullptr;

    QsaLayerWeightsGpu qsa_w_{};
    MtpNextnWeightsGpu nextn_w_{};
    Q8_0SView d_output_w_{};
    const uint32_t* d_draft_vocab_65k_ = nullptr;
    const uint32_t* h_draft_vocab_65k_ = nullptr;

    // GPU BF16 hot-expert cache (`[num_gpu_expert_slots, ...]` in VRAM)
    bf16_t* d_hot_gu_bf16_ = nullptr;
    bf16_t* d_hot_dn_bf16_ = nullptr;
    int16_t* d_vram_slot_map_ = nullptr;
    uint32_t active_gpu_slots_ = 0;
    std::array<int16_t, kNumExperts> h_vram_slot_map_{};
    std::array<int16_t, kNumExperts> slot_to_expert_{};
    std::array<uint32_t, kNumExperts> lfu_freq_ema_{};
    std::array<uint32_t, kNumExperts> session_expert_counts_{};
    uint64_t lfu_step_clock_ = 0;
    hipEvent_t ev_part_ready_ = nullptr;
    hipStream_t stream_lfu_sdma_ = nullptr;
    hipEvent_t ev_lfu_sdma_ = nullptr;
    uint32_t* d_lfu_coherence_word_ = nullptr;
    uint32_t lfu_coherence_seq_ = 0;
    uint64_t lfu_coherence_acquire_count_ = 0;
    bool lfu_dma_pending_ = false;
    bool lfu_compute_acquire_pending_ = false;

    // blk.40 QSA KV + 4-token pooled indexer view & decode workspace
    QsaKvCacheView kv_cache_{};
    QsaDecodeWorkspaceGpu qsa_ws_{};

    // Device scratch buffers for MTP fusion, BF16 MoE, self-chaining, and head reduction
    float* d_tok_embd_buf_ = nullptr;       // [max_batch, 2048]
    float* d_h_prev_buf_ = nullptr;         // [max_batch, 8192]
    float* d_eh_concat_buf_ = nullptr;      // [max_batch * 4, 4096]
    float* d_res_hc_batch_ = nullptr;       // [max_batch, 8192]
    float* d_chain_h_pingpong_[2]{nullptr, nullptr};  // 2 x [8192] for self-chaining
    float* d_result_norm_buf_ = nullptr;    // [kMaxVerifyTokens, 2048]
    float* d_logits_buf_ = nullptr;         // [kMaxVerifyTokens, 248320]
    float* d_exp_h_f32_ = nullptr;          // [kMaxUnique * kMaxVerifyTokens * 512]
    float* d_part_max_ = nullptr;           // [kMaxVerifyTokens * 64]
    float* d_part_sum_ = nullptr;           // [kMaxVerifyTokens * 64]
    uint32_t* d_part_idx_ = nullptr;        // [kMaxVerifyTokens * 64]
    MoeRoutePartition* d_vram_part_ = nullptr;
    DraftHeadSummary* d_vram_summary_ = nullptr;
    GpuSamplerWorkspace gpu_sampler_ws_{};

    // Pinned host staging + lightweight non-blocking H2D completion fence
    MoeRoutePartition* h_pinned_part_ = nullptr;
    DraftHeadSummary* h_pinned_summary_ = nullptr;
    GpuSampleDraftResult* h_pinned_draft_res_ = nullptr;
    GpuVerifyRejectResult* h_pinned_verify_res_ = nullptr;
    GpuFilteredDistDesc* h_pinned_descs_ = nullptr;
    float* h_pinned_tok_embd_ = nullptr;
    float* h_pinned_cpu_x_ = nullptr;
    float* h_pinned_cpu_out_ = nullptr;
    float* h_pinned_draft_logits_ = nullptr;  // [65536 or 248320] for temp > 0
    std::size_t pinned_draft_logits_cap_ = 0;
    hipEvent_t tok_embd_h2d_event_ = nullptr;

    // CPU MoE workspaces (heap-allocated once in init() so sizeof(MtpDrafter) stays < 40 KiB!)
    std::unique_ptr<MtpBf16CpuWorkspace> cpu_bf16_ws_;
    std::unique_ptr<VnniMoEWorkspace> cpu_q8_ws_;

    // Speculative KV cursors, deferred true-h_tgt catch-up queue & stochastic q_i(x) cache
    uint32_t mtp_true_kv_len_ = 0;
    uint32_t mtp_spec_kv_len_ = 0;
    int32_t rope_pos_delta_ = 0;
    std::vector<CatchupEntry> catchup_queue_;
    bool has_unflushed_suffix_anchor_ = false;
    CatchupEntry unflushed_suffix_anchor_{};

    std::array<std::vector<float>, kMaxDraftSteps> draft_q_full_probs_{};
    std::array<bool, kMaxDraftSteps> draft_step_on_gpu_{};
    std::vector<uint16_t> h_token_counts_;
    bool penalty_counts_ready_ = false;
    uint32_t draft_vocab_len_ = kDraftVocab65KSize;
    uint64_t internal_rng_state_ = 0x5843414C4D545031ULL;

    // Prefix N-gram suffix copy history & O(1) 4-way hash index
    std::vector<int32_t> token_history_;
    std::vector<SuffixHashBucket> suffix_ht_;

    MtpTelemetry telemetry_{};
};

}  // namespace xcal
