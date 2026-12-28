#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/doorbell.hpp"
#include "xcal/expert_cache.hpp"
#include "xcal/gdn_ple_ops.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/prefill_pipeline.hpp"
#include "xcal/qsa_ops.hpp"
#include "xcal/state_manager.hpp"
#include "xcal/tokenizer.hpp"
#include "xcal/vision.hpp"

namespace xcal {

struct MtpNextnWeightsGpu;

// ============================================================================
// 1. Execution Modes & Engine Configuration (M3.1 Sync vs M4.1 Zero-Sync Graph)
// ============================================================================

enum class SchedMode : uint8_t {
    kSync = 0,               // M3.1 Synchronous baseline (static hot-expert pool, host-synced MoE)
    kZeroSyncGraph = 1,      // M4.1 Full 40-layer single hipGraphExec_t per T in {1..4} + Doorbell
    kZeroSyncSegmented = 2,  // M4.1 40 per-layer hipGraphExec_t segments + Head Graph + Doorbell
    kZeroSyncEager = 3,      // M4.1 Zero-Sync Doorbell + device-indirect hot MoE (no HIP Graph)
    kAutoFastest = 4,        // Resolves to empirically fastest M4.1 graph mode
};

const char* sched_mode_name(SchedMode mode) noexcept;

struct EngineConfig {
    std::string pack_dir = "./packs/qwen4-35b-a3b-q8";
    std::string expert_profile_path = "./packs/qwen4-35b-a3b-q8/expert-profile-40x256.bin";

    SchedMode sched_mode = SchedMode::kAutoFastest;
    ContextTier context_tier = ContextTier::kTier32K;
    KvPrecision kv_precision = KvPrecision::kInt8;  // Default Q8_0 (544 B/tok); kFp16 retains lossless 1024 B/tok
    uint32_t custom_max_seq_len = 32768;
    uint32_t custom_vram_kv_window = 32768;

    // Active VRAM hot-expert slots (0 => auto: 3,502 @ Tier-32K, 3,398 @ Tier-512K).
    // When `allocate_lfu_spare_slot` is true, +1 spare SDMA staging slot is added so all
    // 3,502 / 3,398 active slots remain 100% populated during tear-free async LFU swaps.
    uint32_t active_hot_expert_slots = 0;
    bool allocate_lfu_spare_slot = true;
    bool enable_online_lfu = true;
    uint32_t lfu_check_window_steps = 32;
    uint32_t lfu_hysteresis_delta = 512;
    uint32_t lfu_cooldown_steps = 64;
    bool preserve_layer_quotas_online = true;
    uint32_t lfu_batch_max_swaps = 0;
    uint32_t lfu_decay_num_256 = 256;

    bool load_hugepage_trunk_arena = true;  // 32.64 GiB 2MiB-Hugetlb TrunkExpertArena
    bool strict_2m_hugetlb = true;
    bool mlock_tok_embd = true;
    bool pin_master_to_cpu0 = true;
    bool pre_capture_hip_graphs = true;     // Pre-captures dense L<=2051 graphs for T in {1..4}
    bool include_mtp_kv_layer = true;       // Reserves blk.40 QSA KV slot in StateManager for M5.1

    // Free hipMemGetInfo margin required for steady-state headroom after graph capture & rocBLAS
    // (320 MiB => ~300–350 MiB physical VRAM free at steady state with all graphs captured).
    std::size_t vram_safety_margin_bytes = 320ULL * 1024 * 1024;
    // Extra VRAM headroom reserved before sizing ExpertCache (e.g. 64 MiB for lean MtpDrafter).
    std::size_t extra_vram_reserve_bytes = 0;

    // M6.2 Chunked Prefill Pipeline (chunk=1024, WY Chunk-64 GDN + Wave32 FA-2 QSA + iu8 WMMA MoE).
    // Shares Engine's single bounded pinned DMA ring (0 B extra GTT vs owned_pinned_).
    bool enable_prefill_pipeline = true;
    uint32_t prefill_chunk_tokens = kPrefillChunkTokens;
    uint32_t prefill_streamer_ring_slots = 3;  // 3 x 3.19 MiB = 9.56 MiB shared across Engine/ExpertCache/Prefill/PrefixCache
    bool prefill_enable_phase_timing = false;
    bool prefill_run_bf16_bakeoff = false;

    // M8.1-Vision: Host-resident mmproj + zero-resident transient VRAM borrow (--vision dynamic)
    std::string mmproj_path;
    VisionMode vision_mode = VisionMode::kDynamic;
};

// ============================================================================
// 2. Multi-Token Decode / Verify Outputs & Step Telemetry (M3.1 / M4.1 / M5.1)
// ============================================================================

struct DecodeOutputs {
    // Optional caller-provided host buffers (copied before return when non-null):
    float* h_logits = nullptr;          // [n_tokens, kVocabSize=248320] FP32 (`result_output`)
    float* h_nextn = nullptr;           // [n_tokens, kHcTotalWidth=8192] FP32 (pre-output-HC 4-stream `h_nextn`)
    float* h_result_norm = nullptr;     // [n_tokens, kHiddenDim=2048] FP32 (post-output-HC `result_norm`)
    int32_t* h_greedy_tokens = nullptr; // [n_tokens] exact argmax over full 248,320 vocab

    // Device pointers populated on every forward call (valid until next forward call):
    const float* d_logits = nullptr;        // [n_tokens, 248320] FP32 in VRAM
    const float* d_h_nextn = nullptr;       // [n_tokens, 8192] FP32 in VRAM (`l_last-39` / `h_nextn`)
    const float* d_result_norm = nullptr;   // [n_tokens, 2048] FP32 in VRAM (`result_norm`)
    const int32_t* d_greedy_tokens = nullptr; // [n_tokens] int32 in mapped pinned/device RAM
};

struct EngineTelemetry {
    uint64_t decode_steps = 0;
    uint64_t decode_tokens = 0;
    uint64_t fastpath_zero_miss_layers = 0;  // Layers with n_miss_unique == 0 (0 GPU wait!)
    uint64_t cold_miss_layers = 0;           // Layers with n_miss_unique > 0
    uint64_t full_graph_launches = 0;
    uint64_t segmented_graph_launches = 0;
    uint64_t eager_steps = 0;
    uint64_t graph_captures = 0;

    double total_step_ms = 0.0;
    double total_cpu_ple_ms = 0.0;
    double total_doorbell_wait_ms = 0.0;
    double total_cpu_vnni_ms = 0.0;
    double total_rebar_post_ms = 0.0;
    double last_step_ms = 0.0;

    double avg_tok_per_sec() const noexcept {
        return (total_step_ms > 0.0)
                   ? (static_cast<double>(decode_tokens) * 1000.0 / total_step_ms)
                   : 0.0;
    }
    double avg_ms_per_step() const noexcept {
        return (decode_steps > 0) ? (total_step_ms / static_cast<double>(decode_steps)) : 0.0;
    }
};

struct DoorbellHandoffBenchResult {
    double full_graph_40l_ms_per_step = 0.0;
    double segmented_40l_ms_per_step = 0.0;
    double full_graph_us_per_layer = 0.0;
    double segmented_us_per_layer = 0.0;
    bool checksum_ok = false;
};

// Lightweight host-RAM recurrent checkpoint (~63.1 MiB, 0 B VRAM, 0 B extra GTT)
// storing 30-layer GDN S + 3-tap conv + blk.1 PLE 9-tap conv + 10-layer QSA unpooled
// indexer tail (k_raw + 4D IMRoPE pos) + vision RoPE delta so live sessions can roll back
// to exact historical prompt boundaries (e.g. M10.4b multimodal partial LCP reuse).
struct EngineRecurrentCheckpoint {
    uint32_t seq_len = 0;
    int32_t rope_pos_delta = 0;
    bool has_vision = false;
    uint32_t tail_cnt = 0;  // seq_len % kIndexerPoolStride (0..3)
    std::vector<float> gdn_s;           // [30 * 32 * 128 * 128] FP32 (60 MiB)
    std::vector<float> gdn_conv;        // [30 * 3 * 8192] FP32 (2.8125 MiB)
    std::vector<float> ple_conv;        // [9 * 8192] FP32 (288 KiB)
    std::vector<fp16_t> qsa_idx_tail;   // [10 * tail_cnt * 128] FP16 (<= 7.5 KiB)
    std::vector<int32_t> qsa_idx_pos4d; // [10 * tail_cnt * 4] int32 (<= 480 B)
};

// ============================================================================
// 3. 40-Layer Qwen4-35B-A3B End-to-End Inference Engine
// ============================================================================

class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool init(const EngineConfig& cfg, std::string* err_out = nullptr);
    void release() noexcept;
    bool is_initialized() const noexcept;

    // Resets KV, Indexer, 30-layer GDN S + conv history, blk.1 PLE conv history, and doorbells.
    bool reset_session() noexcept;

    // Runtime scheduler & online LFU toggles (zero weight reload; enables clean A/B bake-offs).
    bool set_sched_mode(SchedMode mode, std::string* err_out = nullptr) noexcept;
    SchedMode active_sched_mode() const noexcept;
    void set_default_fastest_mode(SchedMode mode) noexcept;

    void set_online_lfu_enabled(bool enabled) noexcept;
    bool online_lfu_enabled() const noexcept;
    bool reload_static_expert_cache(std::string* err_out = nullptr);

    // Micro-batched prompt ingestion helper (M3.1/M4.1 pre-M6.2 hook):
    // - Automatically uses `HcPrecisionMode::kForceBatchQ8` on trunk layers when `n_tokens > 8`
    //   and `kAutoLlamaCpp` on the cropped final token (`T_out = 1`) to match `llama.cpp` ubatch!
    // - Skips the 510 MiB `[248320, 2048]` LM head on all non-final chunks for 3-4x faster prefill.
    // - Optionally writes all `[n_tokens, 8192]` pre-output-HC `h_nextn` states to `h_all_nextn_out`.
    // Optional multi-chunk prefill session bracket: evicts aliased tail slots ONCE at
    // start (including 536 MiB >32K cold-KV slab when needed), accumulates expert counts
    // across all 8K macro chunks, and refills/adapts ExpertCache ONCE at end!
    void begin_prefill_session(bool need_cold_kv = false, uint32_t span_len = 0U) noexcept;
    void end_prefill_session(bool adapt_experts = true) noexcept;

    bool prefill_tokens(const int32_t* tokens,
                        uint32_t n_tokens,
                        DecodeOutputs* last_token_out = nullptr,
                        float* h_all_nextn_out = nullptr,
                        std::string* err_out = nullptr);

    // M8.1-Vision: Zero-resident dynamic image encoding & multimodal prefill with 2D IMRoPE
    bool vision_enabled() const noexcept;
    const VisionEncoder* vision_encoder() const noexcept;
    int32_t rope_pos_delta() const noexcept;
    bool session_has_vision() const noexcept;

    bool encode_image_rgb(const VisionRgbImage& rgb,
                          VisionEncodedImage* out,
                          std::string* err_out = nullptr);
    bool encode_image_memory(const uint8_t* data,
                             std::size_t size,
                             VisionEncodedImage* out,
                             std::string* err_out = nullptr);
    bool encode_image_file(const std::string& path,
                           VisionEncodedImage* out,
                           std::string* err_out = nullptr);

    bool prefill_multimodal(const MultimodalPromptPlan& plan,
                            DecodeOutputs* last_token_out = nullptr,
                            float* h_all_nextn_out = nullptr,
                            std::string* err_out = nullptr,
                            bool allow_macro_segmentation = true);

    // Core Decode / Speculative MTP Verify step for T in {1, 2, 3, 4, 5} (zero dummy padding!):
    // - Advances sequence state by `n_tokens` and computes full-vocab `[T, 248320]` FP32 logits,
    //   `[T, 8192]` `h_nextn`, `[T, 2048]` `result_norm`, and `[T]` greedy argmax tokens.
    // - When `defer_gdn_commit` is true (or `n_tokens > 1`), keeps `gdn_replay` stash active so
    //   `rollback_to(target_pos)` rewinds rejected draft tokens in O(1) with zero dirty bits.
    bool forward_decode_tokens(const int32_t* tokens,
                               uint32_t n_tokens,
                               DecodeOutputs* out = nullptr,
                               bool defer_gdn_commit = false,
                               HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp,
                               std::string* err_out = nullptr,
                               bool allow_lfu_update = true);

    // O(1) lossless speculative rollback across 30 GDN layers, blk.1 PLE, and 10+1 QSA layers.
    bool rollback_to(uint32_t target_pos) noexcept;
    bool commit_pending_state() noexcept;

    // Exact recurrent checkpoint capture & arbitrary-distance live rollback (M10.4b):
    // Rewinds live QSA KV (including >32K Tier-512K host_kv ring restore via bounded pinned DMA)
    // and pooled indexer to `ckpt.seq_len`, restoring 30-layer GDN S/conv, blk.1 PLE conv,
    // unpooled QSA indexer tail/pos4d, `rope_pos_delta_`, and `session_has_vision_`.
    bool capture_recurrent_checkpoint(EngineRecurrentCheckpoint* out) noexcept;
    bool rollback_to_recurrent_checkpoint(const EngineRecurrentCheckpoint& ckpt) noexcept;

    // Convenience greedy (`temp = 0`) autoregressive generator:
    // Prefills `prompt_tokens[0..n_prompt-1]` (producing token 0) and decodes `max_new_tokens - 1`
    // additional tokens (`T = 1`), writing `max_new_tokens` token IDs to `out_tokens`.
    bool generate_greedy(const int32_t* prompt_tokens,
                         uint32_t n_prompt,
                         uint32_t max_new_tokens,
                         std::vector<int32_t>* out_tokens,
                         bool stop_on_eog = false,
                         std::string* err_out = nullptr);

    // Measures pure 40-layer zero-sync GPU<->CPU doorbell + 8 KiB ReBAR handoff overhead
    // comparing single 40-layer `hipGraphExec_t` vs 40 segmented `hipGraphExec_t` launches.
    bool benchmark_doorbell_handoff(uint32_t warmup_steps,
                                    uint32_t bench_steps,
                                    DoorbellHandoffBenchResult* out_res) noexcept;

    void reset_telemetry() noexcept;
    EngineTelemetry telemetry() const noexcept;

    // ------------------------------------------------------------------------
    // Component & Device Weight Accessors (Zero-Copy Hooks for M5.1 & M6.2)
    // ------------------------------------------------------------------------
    const EngineConfig& config() const noexcept;
    uint32_t seq_len() const noexcept;

    PackLoader& pack() noexcept;
    const PackLoader& pack() const noexcept;
    Tokenizer& tokenizer() noexcept;
    const Tokenizer& tokenizer() const noexcept;
    StateManager& state_manager() noexcept;
    const StateManager& state_manager() const noexcept;
    ExpertCache& expert_cache() noexcept;
    const ExpertCache& expert_cache() const noexcept;
    void export_expert_ema(std::vector<uint32_t>* out) const;
    uint32_t adapt_experts_from_counts(const uint32_t* counts_40x256,
                                       uint32_t max_swaps,
                                       uint32_t min_delta = 64U) noexcept;
    bool start_overlapped_expert_adapt(const uint32_t* counts_40x256,
                                       uint32_t max_swaps,
                                       uint32_t min_delta = 64U,
                                       bool skip_ema_blend = false) noexcept;
    bool finish_overlapped_expert_adapt() noexcept;
    TrunkExpertArena& trunk_arena() noexcept;
    const TrunkExpertArena& trunk_arena() const noexcept;
    CpuThreadPool& cpu_pool() noexcept;
    HostEmbdPle& host_embd() noexcept;
    AsymmetricDoorbellPool& doorbell_pool() noexcept;
    bool uses_rebar_doorbell() const noexcept;

    hipStream_t compute_stream() const noexcept;
    const uint8_t* device_dense_base() const noexcept;
    const void* device_dense_tensor_ptr(const PackTensorDesc& td) const noexcept;
    Q8_0SView device_dense_q8_view(const PackTensorDesc& td) const noexcept;
    const HcMixWeightsGpu& output_hc_weights() const noexcept;
    const Q8_0SView& output_lm_head_q8() const noexcept;
    const uint32_t* device_draft_vocab_65k() const noexcept;
    QsaKvCacheView& qsa_kv_view_by_slot(uint32_t qsa_slot) noexcept;
    // Zero-copy blk.40 dense weight views pointing directly into Engine's dense_gpu.xcal VRAM.
    bool mtp_blk40_dense_views(QsaLayerWeightsGpu* out_qsa,
                               MtpNextnWeightsGpu* out_nextn) const noexcept;
    // Read-only active GDN/PLE state views (for bitwise rollback zero-residue verification).
    const GdnLayerStateGpu& gdn_state_by_slot(uint32_t gdn_slot) const noexcept;
    const PleConvStateGpu& ple_state_view() const noexcept;

    // M6.2 PrefillPipeline & shared bounded DMA ring accessors (zero-copy hooks for M6.2 / M7.1).
    bool prefill_pipeline_enabled() const noexcept;
    const PrefillTimingBreakdown& last_prefill_timing() const noexcept;
    const float* prefill_gdn_rollback_slot1_by_slot(uint32_t gdn_slot) const noexcept;
    void* shared_dma_ring_host_base() noexcept;
    std::size_t shared_dma_ring_bytes() const noexcept;
    void* decode_cold_kv_slab_dev() noexcept;
    std::size_t decode_cold_kv_slab_bytes() const noexcept;
    PrefillBf16Context& prefill_bf16_ctx() noexcept;
    const PrefillScratchLayout& prefill_scratch() const noexcept;
    uint32_t prefill_max_macro_tokens() const noexcept;
    const float* last_prefill_h_nextn_dev() const noexcept;

    // Synchronizes Engine sidecar state (GDN conv bank/slot, PLE conv ring, QSA raw tail)
    // with StateManager before PrefixCache capture/persist and after restore/hydrate.
    bool sync_state_to_state_manager() noexcept;
    bool sync_state_from_state_manager() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace xcal
