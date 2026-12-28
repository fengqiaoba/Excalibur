#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/expert_cache.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/prefill_attn_ops.hpp"
#include "xcal/prefill_ops.hpp"
#include "xcal/types.hpp"
#include "xcal/vision.hpp"

namespace xcal {

// ============================================================================
// M6.2 40-Layer Chunked Prefill Orchestrator (chunk <= 1024)
//
// NOTE: Prefill GDN state uses `GdnPrefillStateGpu` (renamed from
// `GdnLayerStateGpu` to eliminate the ODR clash with `xcal/gdn_ple_ops.hpp`).
// Decoupled from `Engine::Impl` / `engine.hpp`: callers pass plain
// device/host pointers and non-owning service hooks via `PrefillEngineViews`.
// ============================================================================

struct PrefillLayerWeightsGpu {
    HcMixWeightsGpu hc_attn{};
    HcMixWeightsGpu hc_ffn{};

    // Exactly one of `gdn` (30 layers) or `qsa` (10 layers) is populated per layer.
    GdnPrefillWeightsGpu gdn{};
    QsaPrefillWeightsGpu qsa{};

    // MoE router + BF16 shared expert (all 40 trunk layers)
    const bf16_t* w_ffn_gate_inp_bf16 = nullptr;      // [256, 2048] BF16
    const float* w_shexp_gate_inp_f32 = nullptr;      // [2048] F32
    const bf16_t* w_shexp_gate_up_bf16 = nullptr;     // [1024, 2048] BF16 (kTile16GateUp)
    const bf16_t* w_shexp_down_bf16 = nullptr;        // [2048, 512] BF16

    // Optional pre-built 256-expert pointer tables for zero-overhead chunk loops.
    // When null, the pipeline populates them from `expert_cache` / `trunk_arena` / `pack`.
    const DeviceExpertPtrs* vram_hot_ptrs_256 = nullptr;
    const void* const* host_raw_slots_256 = nullptr;
};

struct PrefillEngineViews {
    // Optional dense VRAM base address used by `populate_prefill_weights_from_pack()`.
    const uint8_t* device_dense_base = nullptr;

    // Streams (stream_compute required for GPU execution; stream_sdma is informational
    // when an external PrefillMoeStreamer is not provided).
    hipStream_t stream_compute = nullptr;
    hipStream_t stream_sdma = nullptr;

    // Non-owning runtime services
    TrunkExpertArena* trunk_arena = nullptr;
    const PackLoader* pack = nullptr;
    HostEmbdPle* host_embd = nullptr;
    ExpertCache* expert_cache = nullptr;
    CpuThreadPool* cpu_pool = nullptr;

    // 40-layer dense weights + blk.1 PLE weights + final output head
    std::array<PrefillLayerWeightsGpu, kNumBackboneLayers> layers{};
    PlePrefillWeightsGpu ple_weights{};
    HcMixWeightsGpu output_hc{};
    Q8_0SView output_lm_head_q8{};

    // Mutable recurrent / conv / KV / indexer states (hand-off directly to Decode / M5.1)
    std::array<GdnPrefillStateGpu, kNumGdnLayers> gdn_states{};
    PlePrefillStateGpu ple_state{};
    std::array<QsaKvCacheGpu, kNumBackboneQsaLayers> qsa_kv{};
};

struct PrefillPipelineConfig {
    uint32_t max_chunk_tokens = kPrefillChunkTokens;  // 1024 micro-chunk for PLE/HC/GDN/QSA/BF16
    uint32_t max_macro_tokens = 8192;                 // Layer-major macro-batch for MoE (4K/12K/32K -> 1 pass/8K!)
    uint32_t max_ctx = 32768;                         // Set 524288 for Tier-512K
    uint32_t streamer_ring_slots = 4;                 // Used only when use_direct_hugetlb_dma == false
    uint32_t streamer_vram_bufs = 3;                  // 3 x 60 experts = 574 MiB VRAM ring -> 2x fewer MoE launches + 100% overlap!
    uint32_t streamer_experts_per_vbuf = 60;          // 60 x 3.19 MiB = 191.25 MiB per buffer
    bool use_direct_hugetlb_dma = true;               // Direct coalesced ROCm 10.2 Hugetlb DMA (~24-27.6 GB/s, 0 pinned ring!)
    bool defer_streamer_vram_bind = false;            // Alias PrefillMoeStreamer onto ExpertCache tail slots
    bool defer_scratch_vram_bind = false;             // Alias PrefillScratchLayout onto ExpertCache tail slots (8K macro @ 0 VRAM!)
    // Optional caller-owned bounded pinned DMA ring shared across Engine / ExpertCache /
    // PrefillMoeStreamer / PrefixCache (0 B extra GTT!). Either pass `external_streamer_pinned_arena`
    // (must have >= streamer_ring_slots * kTrunkExpertStrideBytes capacity) or raw base+bytes.
    PinnedHostArena* external_streamer_pinned_arena = nullptr;
    uint8_t* external_streamer_pinned_base = nullptr;
    std::size_t external_streamer_pinned_bytes = 0;
    // Optional dedicated race-free pinned bounce slice (e.g. 2 MiB tail of shared_dma_ring_)
    // used for IO staging & Tier-512K QSA host-KV spill while stream_sdma runs concurrently.
    uint8_t* external_io_bounce_base = nullptr;
    std::size_t external_io_bounce_bytes = 0;
    uint32_t min_gdn_rollback_slots = 2;              // Requires S_T + S_{T-1} (n_rs_seq + 1 >= 2)
    std::size_t vram_safety_margin_bytes = kGpuVramSafetyMarginBytes;

    HcPrecisionMode hc_precision = HcPrecisionMode::kAutoLlamaCpp;
    Bf16GemmBackend bf16_backend = Bf16GemmBackend::kAutoBest;
    Bf16OutRounding bf16_rounding = Bf16OutRounding::kMatchLlamaBf16Hpa;
    Q8ScaleMode q8_scale_mode = Q8ScaleMode::kRoundScaleFp16;
    QsaFa2AccumMode fa2_accum_mode = QsaFa2AccumMode::kLlamaCppF16Vkq;
    float rms_norm_eps = kRmsNormEps;

    bool use_m61_dual_track_bf16_proj = true;   // Routes dense BF16 projections via PrefillBf16Context
    bool run_bf16_bakeoff_on_init = false;      // Optional empirical bake-off on init
    bool use_q8_wmma_beta_alpha = true;         // Uses iu8 WMMA for ssm_beta_alpha when T > 32
    bool enable_phase_timing = false;           // Lightweight hipEvent phase breakdown when true
    bool require_rollback_slots = true;         // Validates n_state_slots >= min_gdn_rollback_slots
    // Default false: stage tok_embd / ple_embd / last_logits in ordinary pageable host RAM
    // (std::vector<float>) so PrefillPipeline IO staging adds 0.00 MiB GTT (vs 17.01 MiB pinned).
    bool use_pinned_io_staging = false;
};

struct PrefillTimingBreakdown {
    uint32_t total_tokens = 0;
    uint32_t num_chunks = 0;
    double total_ms = 0.0;
    double embd_ple_ms = 0.0;
    double hc_ms = 0.0;
    double gdn_ms = 0.0;
    double qsa_ms = 0.0;
    double moe_ms = 0.0;
    double sdma_wait_est_ms = 0.0;  // Estimated non-overlapped PCIe DMA wait inside MoE
    double head_ms = 0.0;

    double tokens_per_sec() const noexcept {
        return (total_ms > 0.0) ? (static_cast<double>(total_tokens) * 1000.0 / total_ms) : 0.0;
    }
};

struct PrefillRequestOptions {
    const int32_t* d_inp_pos_4d = nullptr;     // Optional device [4, n_tokens] section-major M-RoPE positions
    const int32_t* h_pos_4d = nullptr;         // Optional host [n_tokens, 4] token-major {t,h,w,e} M-RoPE positions
    int32_t rope_pos_delta = 0;                // Scalar kv_cell_pos - logical_rope_pos (0 for pure text; macro-batch safe!)
    const MultimodalImageSpan* image_spans = nullptr;  // Optional visual embedding override spans
    uint32_t num_image_spans = 0;
    uint32_t span_token_offset = 0;            // Offset of current chunk relative to span.start_index
    bool compute_last_logits = true;           // Final token only: output_hc + [1, 248320] LM head
    bool compute_last_argmax = true;           // Deterministic min-ID-tiebreak argmax over vocab
    float* h_last_logits_out = nullptr;        // Optional host [kVocabSize=248320] FP32
    float* d_last_logits_out = nullptr;        // Optional device [kVocabSize=248320] FP32
    float* h_all_nextn_out = nullptr;          // Optional host [n_tokens, 8192] FP32 for MtpDrafter
    float* d_all_nextn_out = nullptr;          // Optional device [n_tokens, 8192] FP32
    bool force_host_kv_mirror = false;         // Mirror host KV even before first 32K ring wrap (async overlapped)
};

struct PrefillResult {
    bool ok = false;
    uint32_t end_pos = 0;
    bool has_last_logits = false;
    bool has_last_argmax = false;
    int32_t last_argmax_token = -1;
    const float* d_last_logits = nullptr;      // Internal [1, 248320] FP32 device view (valid until next call)
    const float* d_last_norm = nullptr;        // Internal [1, 2048] FP32 post-output-HC device view (valid until next call)
    const float* d_last_res_hc = nullptr;      // Internal [1, 8192] FP32 pre-output-HC device view
    int32_t ple_prev_tok_minus2 = -1;          // Updated PLE N-gram predecessor (T-2) after chunk
    int32_t ple_prev_tok_minus1 = -1;          // Updated PLE N-gram predecessor (T-1) after chunk
    PrefillTimingBreakdown timings{};
    std::string error;
};

using PrefillChunkCallback = std::function<bool(uint32_t chunk_pos_start,
                                                uint32_t chunk_tokens,
                                                uint32_t total_end_pos)>;

// Helper: resolves all 40 trunk layers + blk.1 PLE + output head pointers from `pack`
// relative to `device_dense_base` into `out_views` (does not overwrite state/service pointers).
bool populate_prefill_weights_from_pack(const PackLoader& pack,
                                        const uint8_t* device_dense_base,
                                        PrefillEngineViews* out_views,
                                        std::string* err_out = nullptr);

// Helper: recommends a chunk size (1024 / 512 / 256 / 128) fitting inside `free_vram_bytes`.
uint32_t recommend_prefill_chunk_tokens(uint32_t max_ctx,
                                        std::size_t free_vram_bytes,
                                        std::size_t safety_margin_bytes = kGpuVramSafetyMarginBytes) noexcept;

// Pre-bound zero-alloc activation & sublayer scratch layout.
// `PlePrefillWorkspaceGpu`, `GdnChunk64WorkspaceGpu`, `QsaPrefillWorkspaceGpu`, and
// `PrefillMoeWorkspace` are mutually exclusive in time and share one aligned overlay slab.
struct PrefillScratchLayout {
    float* d_res_hc = nullptr;           // [max_chunk, 8192] F32
    float* d_hc_mixed = nullptr;         // [max_chunk, 2048] F32
    float* d_hc_inject = nullptr;        // [max_chunk, 4] F32
    float* d_sublayer_out = nullptr;     // [max_chunk, 2048] F32
    float* d_attn_gated = nullptr;       // [max_chunk, 4096] F32
    float* d_moe_out = nullptr;          // [max_chunk, 2048] F32
    float* d_ffn_out = nullptr;          // [max_chunk, 2048] F32
    float* d_tok_embd = nullptr;         // [max_chunk, 2048] F32 (aliased with d_ffn_out before layer 0)
    float* d_ple_embd = nullptr;         // [max_chunk, 2048] F32 (consumed at layer 1 before FFN)

    float* d_last_norm = nullptr;        // [1, 2048] F32
    float* d_last_logits = nullptr;      // [1, 248320] F32
    int8_t* d_head_q8 = nullptr;         // [1, 2048] I8
    float* d_head_d = nullptr;           // [1, 64] F32
    int32_t* d_inp_pos_4d_scratch = nullptr;  // [4, max_chunk] I32 M-RoPE scratch

    float* d_hc_gate_scratch = nullptr;  // Aliased to overlay base [max_chunk, 8192] F32 (0 B extra!)

    // Layer-major macro-batch buffers (amortizes cold-expert PCIe streaming across M <= max_macro tokens!)
    static constexpr uint32_t kMaxTotalColdBatches = kNumBackboneLayers * 9U;  // >= 256/30 per layer
    float* d_res_hc_macro = nullptr;          // [max_macro, 8192] F32
    float* d_ple_embd_macro = nullptr;        // [max_macro, 2048] F32
    float* d_hc_inject_macro = nullptr;       // [max_macro, 4] F32
    float* d_ffn_out_macro = nullptr;         // [max_macro, 2048] F32
    int8_t* d_x_qs_macro = nullptr;           // [max_macro, 2048] I8
    float* d_x_d_macro = nullptr;             // [max_macro, 64] F32
    int32_t* d_topk_ids_macro = nullptr;      // [max_macro, 8] I32
    float* d_topk_w_macro = nullptr;          // [max_macro, 8] F32
    DeviceExpertPtrs* d_hot_layer_ptrs = nullptr;   // [40 * 256] pre-uploaded VRAM hot table
    DeviceExpertPtrs* d_cold_batch_ptrs = nullptr;  // [kMaxTotalColdBatches * 256] pre-uploaded cold tables
    uint32_t* d_all_expert_counts = nullptr;        // [40 * 256] zero-sync D2D expert counts

    HcMixWorkspaceGpu hc_ws{};
    PlePrefillWorkspaceGpu ple_ws{};
    GdnChunk64WorkspaceGpu gdn_ws{};
    QsaPrefillWorkspaceGpu qsa_ws{};
    PrefillMoeWorkspace moe_ws{};
    PrefillMoeWorkspace macro_moe_ws{};  // Lightweight sort/tile workspace overlaid onto ov_buf (0 B extra!)

    uint32_t max_chunk_tokens = 0;
    uint32_t max_macro_tokens = 0;
    uint32_t max_ctx = 0;

    static constexpr std::size_t macro_moe_sort_bytes(uint32_t max_macro) noexcept {
        const std::size_t pairs = static_cast<std::size_t>(max_macro) * kNumExpertsUsed;
        const std::size_t tiles = kNumExperts + (pairs + 15U) / 16U;
        return align_up(pairs * kExpertFfnDim, 128) +
               align_up(pairs * (kExpertFfnDim / kQ8BlockSize) * sizeof(float), 128) +
               align_up(pairs * sizeof(uint32_t), 128) +
               align_up(pairs * sizeof(float), 128) +
               align_up(tiles * sizeof(MoeWorkTile), 128) +
               128U +
               3U * align_up(kNumExperts * sizeof(uint32_t), 128);
    }

    static constexpr std::size_t overlay_bytes(uint32_t max_chunk,
                                               uint32_t max_ctx,
                                               uint32_t max_macro = kPrefillChunkTokens) noexcept {
        std::size_t sz = PlePrefillWorkspaceGpu::required_bytes(max_chunk);
        const std::size_t gdn_sz = GdnChunk64WorkspaceGpu::required_bytes(max_chunk);
        const std::size_t qsa_sz = QsaPrefillWorkspaceGpu::required_bytes(max_chunk, max_ctx);
        const std::size_t moe_sz = PrefillMoeWorkspace::required_bytes(max_chunk);
        const std::size_t hc_gate_sz =
            align_up(static_cast<std::size_t>(max_chunk) * kHcTotalWidth * sizeof(float), 128);
        const std::size_t mm_sz = (max_macro > max_chunk) ? macro_moe_sort_bytes(max_macro) : 0ULL;
        if (gdn_sz > sz) sz = gdn_sz;
        if (qsa_sz > sz) sz = qsa_sz;
        if (moe_sz > sz) sz = moe_sz;
        if (hc_gate_sz > sz) sz = hc_gate_sz;
        if (mm_sz > sz) sz = mm_sz;
        return align_up(sz, 128);
    }

    static constexpr std::size_t macro_extra_vram_bytes(uint32_t max_chunk,
                                                        uint32_t max_macro) noexcept {
        if (max_macro <= max_chunk) return 0ULL;
        const std::size_t m = max_macro;
        return align_up(m * kHcTotalWidth * sizeof(float), 128) +             // d_res_hc_macro
               align_up(m * kPleTotalDim * sizeof(float), 128) +              // d_ple_embd_macro
               align_up(m * kHcStreams * sizeof(float), 128) +                // d_hc_inject_macro
               align_up(m * kHiddenDim * sizeof(float), 128) +                // d_ffn_out_macro
               align_up(m * kHiddenDim * sizeof(int8_t), 128) +               // d_x_qs_macro
               align_up(m * (kHiddenDim / kQ8BlockSize) * sizeof(float), 128) +  // d_x_d_macro
               align_up(m * kNumExpertsUsed * sizeof(int32_t), 128) +         // d_topk_ids_macro
               align_up(m * kNumExpertsUsed * sizeof(float), 128) +           // d_topk_w_macro
               align_up(static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts *
                            sizeof(DeviceExpertPtrs), 128) +                  // d_hot_layer_ptrs
               align_up(static_cast<std::size_t>(kMaxTotalColdBatches) * kNumExperts *
                            sizeof(DeviceExpertPtrs), 128) +                  // d_cold_batch_ptrs
               align_up(static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts *
                            sizeof(uint32_t), 128);                           // d_all_expert_counts
    }

    static constexpr std::size_t required_vram_bytes(uint32_t max_chunk,
                                                     uint32_t max_ctx,
                                                     uint32_t max_macro = kPrefillChunkTokens) noexcept {
        const std::size_t c = max_chunk;
        return align_up(c * kHcTotalWidth * sizeof(float), 128) +       // d_res_hc
               align_up(c * kHiddenDim * sizeof(float), 128) +          // d_hc_mixed
               align_up(c * kHcStreams * sizeof(float), 128) +          // d_hc_inject
               align_up(c * kHiddenDim * sizeof(float), 128) +          // d_sublayer_out
               align_up(c * kAttnOutWidth * sizeof(float), 128) +       // d_attn_gated
               align_up(c * kHiddenDim * sizeof(float), 128) +          // d_moe_out
               align_up(c * kHiddenDim * sizeof(float), 128) +          // d_ffn_out / d_tok_embd
               align_up(c * kPleTotalDim * sizeof(float), 128) +        // d_ple_embd
               align_up(kHiddenDim * sizeof(float), 128) +              // d_last_norm
               align_up(kVocabSize * sizeof(float), 128) +              // d_last_logits
               align_up(kHiddenDim * sizeof(int8_t), 128) +             // d_head_q8
               align_up(4U * c * sizeof(int32_t), 128) +                 // d_inp_pos_4d_scratch
               align_up((kHiddenDim / kQ8BlockSize) * sizeof(float), 128) +  // d_head_d
               align_up(HcMixWorkspaceGpu::required_bytes(max_chunk), 128) +
               overlay_bytes(max_chunk, max_ctx, max_macro) +
               macro_extra_vram_bytes(max_chunk, max_macro);
    }

    // Only required when `PrefillPipelineConfig::use_pinned_io_staging == true`.
    // Default pageable IO staging mode uses 0 B pinned host RAM (0.00 MiB GTT).
    static constexpr std::size_t required_pinned_bytes(uint32_t max_chunk) noexcept {
        const std::size_t c = max_chunk;
        return align_up(c * kHiddenDim * sizeof(float), 128) +    // h_tok_embd
               align_up(c * kPleTotalDim * sizeof(float), 128) +  // h_ple_embd
               align_up(kVocabSize * sizeof(float), 128);         // h_last_logits
    }

    bool bind_vram(void* dev_buf,
                   std::size_t buf_bytes,
                   uint32_t max_chunk,
                   uint32_t max_ctx_len,
                   uint32_t max_macro = kPrefillChunkTokens) noexcept;
};

class PrefillPipeline {
public:
    PrefillPipeline() = default;
    ~PrefillPipeline();

    PrefillPipeline(const PrefillPipeline&) = delete;
    PrefillPipeline& operator=(const PrefillPipeline&) = delete;

    // Exact total VRAM requirement including scratch + BF16 context + 2 x 96 MiB MoE ping-pong.
    static constexpr bool defers_bf16_vram(const PrefillPipelineConfig& cfg) noexcept {
        return cfg.defer_scratch_vram_bind && !cfg.run_bf16_bakeoff_on_init;
    }

    static constexpr std::size_t required_external_scratch_bytes(
        const PrefillPipelineConfig& cfg,
        uint32_t eff_chunk,
        uint32_t eff_ctx,
        uint32_t eff_macro) noexcept {
        const std::size_t sc_b =
            align_up(PrefillScratchLayout::required_vram_bytes(eff_chunk, eff_ctx, eff_macro), 256);
        const std::size_t bf16_b =
            defers_bf16_vram(cfg)
                ? align_up(PrefillBf16Context::required_vram_bytes(eff_chunk), 256)
                : 0ULL;
        return sc_b + bf16_b;
    }

    static constexpr std::size_t total_required_vram_bytes(
        const PrefillPipelineConfig& cfg) noexcept {
        const std::size_t bf16_scratch =
            defers_bf16_vram(cfg)
                ? 0ULL
                : (PrefillBf16Context::kLtWorkspaceBytes +
                   align_up(static_cast<std::size_t>(cfg.max_chunk_tokens) *
                                PrefillBf16Context::kMaxScratchK * sizeof(bf16_t),
                            128) +
                   align_up(static_cast<std::size_t>(cfg.max_chunk_tokens) *
                                PrefillBf16Context::kMaxScratchN * sizeof(bf16_t),
                            128));
        const uint32_t n_vbufs =
            (cfg.streamer_vram_bufs >= 2U && cfg.streamer_vram_bufs <= PrefillMoeStreamer::kMaxVramBufs)
                ? cfg.streamer_vram_bufs
                : 2U;
        const uint32_t exp_per_b =
            (cfg.streamer_experts_per_vbuf > 0U &&
             cfg.streamer_experts_per_vbuf <= PrefillMoeStreamer::kMaxExpertsPerVbufCap)
                ? cfg.streamer_experts_per_vbuf
                : kMaxExpertsPerPingPongBuf;
        const std::size_t moe_pingpong =
            cfg.defer_streamer_vram_bind
                ? 0ULL
                : (static_cast<std::size_t>(n_vbufs) * exp_per_b * kTrunkExpertStrideBytes);
        const uint32_t eff_macro =
            (cfg.max_macro_tokens > cfg.max_chunk_tokens) ? cfg.max_macro_tokens : cfg.max_chunk_tokens;
        const std::size_t scratch_b =
            cfg.defer_scratch_vram_bind
                ? 0ULL
                : align_up(PrefillScratchLayout::required_vram_bytes(
                               cfg.max_chunk_tokens, cfg.max_ctx, eff_macro),
                           128);
        const std::size_t sum = scratch_b + align_up(bf16_scratch, 128) + align_up(moe_pingpong, 128);
        return (sum == 0ULL) ? 0ULL : (sum + 1024ULL * 1024ULL);  // 1 MiB alignment slack
    }

    // Initializes using caller-owned VramArena & PinnedHostArena (zero hidden hipMalloc).
    // `pinned_arena` is only suballocated when `cfg.use_pinned_io_staging == true`.
    bool init_with_arenas(VramArena& vram_arena,
                          PinnedHostArena& pinned_arena,
                          const PrefillPipelineConfig& cfg = {},
                          std::string* err_out = nullptr);

    // Initializes using caller-owned VramArena + pageable host IO staging (0.00 MiB IO GTT).
    // Requires `cfg.use_pinned_io_staging == false`.
    bool init_with_vram_arena(VramArena& vram_arena,
                              const PrefillPipelineConfig& cfg = {},
                              std::string* err_out = nullptr);

    // Self-contained initialization allocating internal VramArena (and internal PinnedHostArena
    // only when `cfg.use_pinned_io_staging == true`; default allocates 0 B pinned IO staging).
    bool init(const PrefillPipelineConfig& cfg = {}, std::string* err_out = nullptr);

    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    const PrefillPipelineConfig& config() const noexcept { return cfg_; }
    const PrefillScratchLayout& scratch() const noexcept { return scratch_; }
    PrefillBf16Context& bf16_ctx() noexcept { return bf16_ctx_; }
    bool has_last_expert_counts() const noexcept { return has_last_expert_counts_; }
    const uint32_t* last_expert_counts() const noexcept { return last_expert_counts_.data(); }
    PrefillMoeStreamer& moe_streamer() noexcept { return moe_streamer_; }
    bool bind_external_streamer_vram(uint8_t* base, std::size_t bytes,
                                     uint32_t opt_experts_per_vbuf = 0U) noexcept {
        return moe_streamer_.bind_external_vram_bufs(base, bytes, opt_experts_per_vbuf);
    }
    bool bind_external_scratch_vram(void* base, std::size_t bytes,
                                    uint32_t opt_eff_macro = 0U,
                                    uint32_t opt_eff_chunk = 0U,
                                    uint32_t opt_eff_ctx = 0U) noexcept {
        const uint32_t eff_chunk = (opt_eff_chunk > 0U && opt_eff_chunk <= cfg_.max_chunk_tokens)
                                       ? opt_eff_chunk : cfg_.max_chunk_tokens;
        const uint32_t default_macro =
            (cfg_.max_macro_tokens > eff_chunk) ? cfg_.max_macro_tokens : eff_chunk;
        const uint32_t eff_macro =
            (opt_eff_macro >= eff_chunk) ? opt_eff_macro : default_macro;
        const uint32_t eff_ctx = (opt_eff_ctx > 0U && opt_eff_ctx <= cfg_.max_ctx)
                                     ? opt_eff_ctx : cfg_.max_ctx;
        auto* p = static_cast<uint8_t*>(base);
        std::size_t rem = bytes;
        if (defers_bf16_vram(cfg_)) {
            const std::size_t bf16_b = align_up(PrefillBf16Context::required_vram_bytes(eff_chunk), 256);
            if (p == nullptr || rem < bf16_b || !bf16_ctx_.bind_external_vram(p, bf16_b, eff_chunk)) {
                return false;
            }
            p += bf16_b;
            rem -= bf16_b;
        }
        return scratch_.bind_vram(p, rem, eff_chunk, eff_ctx, eff_macro);
    }
    void bind_external_cold_kv_slab(void* base, std::size_t bytes, CpuThreadPool* cpu_pool) noexcept {
        cold_kv_ctx_.d_ext_cold_slab = base;
        cold_kv_ctx_.ext_cold_slab_bytes = bytes;
        cold_kv_ctx_.cpu_pool = cpu_pool;
    }

    // Runs exactly 1 chunk [pos_start, pos_start + n_tokens) with n_tokens <= cfg.max_chunk_tokens.
    // `views` is non-const because `views.ple_state.prev_tok_minus{2,1}` is advanced in place.
    bool prefill_single_chunk(PrefillEngineViews& views,
                              const int32_t* h_chunk_tokens,
                              uint32_t pos_start,
                              uint32_t n_tokens,
                              bool is_final_chunk,
                              const PrefillRequestOptions& opts,
                              PrefillResult* out_result,
                              std::string* err_out = nullptr);

    // Loops across arbitrary prompt lengths in <= max_chunk_tokens chunks, strictly leaving
    // GDN rollback slots (S_T, S_{T-1}), conv_ring6, and ple_conv_ring16 ready for Decode/M5.1.
    bool prefill_sequence(PrefillEngineViews& views,
                          const int32_t* h_tokens,
                          uint32_t pos_start,
                          uint32_t n_tokens,
                          const PrefillRequestOptions& opts = {},
                          PrefillResult* out_result = nullptr,
                          const PrefillChunkCallback& on_chunk_done = {},
                          std::string* err_out = nullptr);

private:
    bool init_common(VramArena& vram_arena,
                     PinnedHostArena* opt_pinned_arena,
                     std::string* err_out);
    bool prefill_macro_batch(PrefillEngineViews& views,
                             const int32_t* h_macro_tokens,
                             uint32_t pos_start,
                             uint32_t n_tokens,
                             bool is_final_macro,
                             const PrefillRequestOptions& opts,
                             PrefillResult* out_result,
                             std::string* err_out);
    bool validate_views(const PrefillEngineViews& views,
                        uint32_t pos_end,
                        std::string* err_out) const;
    void refresh_expert_ptr_cache(const PrefillEngineViews& views);

    hipError_t run_phase_begin(int phase_idx, hipStream_t stream) noexcept;
    hipError_t run_phase_end(int phase_idx, hipStream_t stream, double* acc_ms) noexcept;

    void kv_mirror_worker_loop() noexcept;
    void enqueue_async_kv_mirror(const QsaKvCacheGpu& kv, uint32_t pos_start, uint32_t n_tokens) noexcept;
    bool wait_async_kv_mirror(std::string* err_out) noexcept;

    bool initialized_ = false;
    PrefillPipelineConfig cfg_{};

    VramArena owned_vram_;
    PinnedHostArena owned_pinned_;
    PrefillScratchLayout scratch_{};
    PrefillBf16Context bf16_ctx_{};
    PrefillMoeStreamer moe_streamer_{};
    QsaColdKvContext cold_kv_ctx_{};

    // Pageable host IO staging buffers (used when `cfg_.use_pinned_io_staging == false`, 0 B GTT).
    std::vector<float> h_tok_embd_buf_;
    std::vector<float> h_ple_embd_buf_;
    hipStream_t stream_ple_h2d_ = nullptr;
    hipEvent_t ev_ple_ready_ = nullptr;
    std::vector<float> h_last_logits_buf_;

    float* h_tok_embd_ = nullptr;
    float* h_ple_embd_ = nullptr;
    float* h_last_logits_ = nullptr;

    // Cached 256-expert pointer tables (used when layer view leaves pointers null)
    std::array<std::array<DeviceExpertPtrs, kNumExperts>, kNumBackboneLayers> cached_hot_ptrs_{};
    std::array<std::array<const void*, kNumExperts>, kNumBackboneLayers> cached_host_slots_{};

    // Optional timing events (created only when cfg_.enable_phase_timing == true)
    static constexpr int kNumTimingPhases = 6;  // 0:ple, 1:hc, 2:gdn, 3:qsa, 4:moe, 5:head
    std::array<hipEvent_t, kNumTimingPhases> ev_start_{};
    std::array<hipEvent_t, kNumTimingPhases> ev_stop_{};
    std::array<uint32_t, kNumBackboneLayers * kNumExperts> last_expert_counts_{};
    bool has_last_expert_counts_ = false;
    bool events_ready_ = false;

    // Persistent background worker overlapping once-per-layer D2H host KV mirror with MoE + 3 GDN layers
    std::thread kv_mirror_thread_;
    std::mutex kv_mirror_mu_;
    std::condition_variable kv_mirror_cv_;
    bool kv_mirror_stop_ = false;
    bool kv_mirror_busy_ = false;
    hipError_t kv_mirror_err_ = hipSuccess;
    QsaKvCacheGpu kv_mirror_job_kv_{};
    uint32_t kv_mirror_job_pos_ = 0;
    uint32_t kv_mirror_job_n_ = 0;
};

}  // namespace xcal
