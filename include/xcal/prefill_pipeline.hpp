#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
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

namespace xcal {

// ============================================================================
// M6.2 40-Layer Chunked Prefill Orchestrator (chunk <= 1024)
//
// NOTE: Intentionally does NOT include `xcal/gdn_ple_ops.hpp` because both
// `gdn_ple_ops.hpp` and `prefill_attn_ops.hpp` currently declare incompatible
// `struct GdnLayerStateGpu` definitions. Here `GdnLayerStateGpu` resolves to
// `xcal/prefill_attn_ops.hpp`. Wave 2 should rename the prefill variant to
// `GdnPrefillStateGpu` before including both headers in `src/runtime/engine.cpp`.
//
// Also intentionally decoupled from `Engine::Impl` / `engine.hpp`: callers pass
// plain device/host pointers and non-owning service hooks via `PrefillEngineViews`.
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
    std::array<GdnLayerStateGpu, kNumGdnLayers> gdn_states{};
    PlePrefillStateGpu ple_state{};
    std::array<QsaKvCacheGpu, kNumBackboneQsaLayers> qsa_kv{};
};

struct PrefillPipelineConfig {
    uint32_t max_chunk_tokens = kPrefillChunkTokens;  // 1024 default (512 also supported)
    uint32_t max_ctx = 32768;                         // Set 524288 for Tier-512K
    uint32_t streamer_ring_slots = 4;                 // 4 x 3.19 MiB = 12.75 MiB (GTT < 64 MiB)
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
    const int32_t* d_inp_pos_4d = nullptr;     // Optional [4, n_tokens] M-RoPE positions
    bool compute_last_logits = true;           // Final token only: output_hc + [1, 248320] LM head
    bool compute_last_argmax = true;           // Deterministic min-ID-tiebreak argmax over vocab
    float* h_last_logits_out = nullptr;        // Optional host [kVocabSize=248320] FP32
    float* d_last_logits_out = nullptr;        // Optional device [kVocabSize=248320] FP32
    float* h_all_nextn_out = nullptr;          // Optional host [n_tokens, 8192] FP32 for MtpDrafter
    float* d_all_nextn_out = nullptr;          // Optional device [n_tokens, 8192] FP32
};

struct PrefillResult {
    bool ok = false;
    uint32_t end_pos = 0;
    bool has_last_logits = false;
    bool has_last_argmax = false;
    int32_t last_argmax_token = -1;
    const float* d_last_logits = nullptr;      // Internal [1, 248320] FP32 device view (valid until next call)
    const float* d_last_res_hc = nullptr;      // Internal [1, 8192] FP32 pre-output-HC device view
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

    HcMixWorkspaceGpu hc_ws{};
    PlePrefillWorkspaceGpu ple_ws{};
    GdnChunk64WorkspaceGpu gdn_ws{};
    QsaPrefillWorkspaceGpu qsa_ws{};
    PrefillMoeWorkspace moe_ws{};

    uint32_t max_chunk_tokens = 0;
    uint32_t max_ctx = 0;

    static constexpr std::size_t overlay_bytes(uint32_t max_chunk, uint32_t max_ctx) noexcept {
        std::size_t sz = PlePrefillWorkspaceGpu::required_bytes(max_chunk);
        const std::size_t gdn_sz = GdnChunk64WorkspaceGpu::required_bytes(max_chunk);
        const std::size_t qsa_sz = QsaPrefillWorkspaceGpu::required_bytes(max_chunk, max_ctx);
        const std::size_t moe_sz = PrefillMoeWorkspace::required_bytes(max_chunk);
        if (gdn_sz > sz) sz = gdn_sz;
        if (qsa_sz > sz) sz = qsa_sz;
        if (moe_sz > sz) sz = moe_sz;
        return align_up(sz, 128);
    }

    static constexpr std::size_t required_vram_bytes(uint32_t max_chunk, uint32_t max_ctx) noexcept {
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
               align_up((kHiddenDim / kQ8BlockSize) * sizeof(float), 128) +  // d_head_d
               align_up(HcMixWorkspaceGpu::required_bytes(max_chunk), 128) +
               overlay_bytes(max_chunk, max_ctx);
    }

    static constexpr std::size_t required_pinned_bytes(uint32_t max_chunk) noexcept {
        const std::size_t c = max_chunk;
        return align_up(c * kHiddenDim * sizeof(float), 128) +    // h_tok_embd
               align_up(c * kPleTotalDim * sizeof(float), 128) +  // h_ple_embd
               align_up(kVocabSize * sizeof(float), 128);         // h_last_logits
    }

    bool bind_vram(void* dev_buf,
                   std::size_t buf_bytes,
                   uint32_t max_chunk,
                   uint32_t max_ctx_len) noexcept;
};

class PrefillPipeline {
public:
    PrefillPipeline() = default;
    ~PrefillPipeline();

    PrefillPipeline(const PrefillPipeline&) = delete;
    PrefillPipeline& operator=(const PrefillPipeline&) = delete;

    // Exact total VRAM requirement including scratch + BF16 context + 2 x 96 MiB MoE ping-pong.
    static constexpr std::size_t total_required_vram_bytes(
        const PrefillPipelineConfig& cfg) noexcept {
        const std::size_t bf16_scratch =
            PrefillBf16Context::kLtWorkspaceBytes +
            align_up(static_cast<std::size_t>(cfg.max_chunk_tokens) *
                         PrefillBf16Context::kMaxScratchK * sizeof(bf16_t),
                     128) +
            align_up(static_cast<std::size_t>(cfg.max_chunk_tokens) *
                         PrefillBf16Context::kMaxScratchN * sizeof(bf16_t),
                     128);
        const std::size_t moe_pingpong = 2ULL * kPrefillExpertPingPongBytes;
        return align_up(PrefillScratchLayout::required_vram_bytes(
                            cfg.max_chunk_tokens, cfg.max_ctx),
                        128) +
               align_up(bf16_scratch, 128) +
               align_up(moe_pingpong, 128) +
               1024ULL * 1024ULL;  // 1 MiB alignment slack
    }

    // Initializes using caller-owned VramArena & PinnedHostArena (zero hidden hipMalloc).
    bool init_with_arenas(VramArena& vram_arena,
                          PinnedHostArena& pinned_arena,
                          const PrefillPipelineConfig& cfg = {},
                          std::string* err_out = nullptr);

    // Self-contained initialization allocating internal VramArena & PinnedHostArena.
    bool init(const PrefillPipelineConfig& cfg = {}, std::string* err_out = nullptr);

    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    const PrefillPipelineConfig& config() const noexcept { return cfg_; }
    const PrefillScratchLayout& scratch() const noexcept { return scratch_; }
    PrefillBf16Context& bf16_ctx() noexcept { return bf16_ctx_; }
    PrefillMoeStreamer& moe_streamer() noexcept { return moe_streamer_; }

    // Runs exactly 1 chunk [pos_start, pos_start + n_tokens) with n_tokens <= cfg.max_chunk_tokens.
    bool prefill_single_chunk(const PrefillEngineViews& views,
                              const int32_t* h_chunk_tokens,
                              uint32_t pos_start,
                              uint32_t n_tokens,
                              bool is_final_chunk,
                              const PrefillRequestOptions& opts,
                              PrefillResult* out_result,
                              std::string* err_out = nullptr);

    // Loops across arbitrary prompt lengths in <= max_chunk_tokens chunks, strictly leaving
    // GDN rollback slots (S_T, S_{T-1}), conv_ring6, and ple_conv_ring16 ready for Decode/M5.1.
    bool prefill_sequence(const PrefillEngineViews& views,
                          const int32_t* h_tokens,
                          uint32_t pos_start,
                          uint32_t n_tokens,
                          const PrefillRequestOptions& opts = {},
                          PrefillResult* out_result = nullptr,
                          const PrefillChunkCallback& on_chunk_done = {},
                          std::string* err_out = nullptr);

private:
    bool init_common(VramArena& vram_arena,
                     PinnedHostArena& pinned_arena,
                     std::string* err_out);
    bool validate_views(const PrefillEngineViews& views,
                        uint32_t pos_end,
                        std::string* err_out) const;
    void refresh_expert_ptr_cache(const PrefillEngineViews& views);

    hipError_t run_phase_begin(int phase_idx, hipStream_t stream) noexcept;
    hipError_t run_phase_end(int phase_idx, hipStream_t stream, double* acc_ms) noexcept;

    bool initialized_ = false;
    PrefillPipelineConfig cfg_{};

    VramArena owned_vram_;
    PinnedHostArena owned_pinned_;
    PrefillScratchLayout scratch_{};
    PrefillBf16Context bf16_ctx_{};
    PrefillMoeStreamer moe_streamer_{};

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
    bool events_ready_ = false;
};

}  // namespace xcal
