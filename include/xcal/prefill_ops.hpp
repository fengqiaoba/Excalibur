#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/types.hpp"

namespace xcal {

class TrunkExpertArena;
class CpuThreadPool;

// ============================================================================
// 1. Dense BF16 Prefill GEMM: Wave32 _bf16_w32 WMMA vs ROCm 10.2 hipBLASLt HPA
//    (docs/05-KERNELS-GPU-AND-CPU.md §3.1 & docs/08-ROADMAP-AND-TASKS.md M6.1)
// ============================================================================

enum class Bf16GemmBackend : uint8_t {
    kAutoBest = 0,       // Dispatches empirically fastest path per (M, N, K) from bake-off
    kCustomWmma128 = 1,  // Hand-written 8-Wave 128x128x32 double-buffered XOR-LDS _bf16_w32
    kCustomWmma64 = 2,   // Hand-written 4-Wave 64x64x32 XOR-LDS _bf16_w32 (small-M/N fastpath)
    kHipBlasLt = 3,      // ROCm 10.2 native gfx1101 hipBLASLt BB_BB_HPA (HIP_R_16BF + FP32 HPA)
};

enum class Bf16OutRounding : uint8_t {
    kMatchLlamaBf16Hpa = 0,  // Matches llama.cpp ROCm BF16-output HPA GEMM RNE rounding
    kFullFp32 = 1,           // Preserves unrounded FP32 WMMA accumulators (custom WMMA path)
};

enum class Q8ScaleMode : uint8_t {
    kRoundScaleFp16 = 0,     // Rounds Q8 block scale d via FP16 (matches llama.cpp GPU block_q8_1)
    kFullScaleFp32 = 1,      // Preserves full FP32 Q8 block scale d = amax / 127.0f
};

const char* bf16_gemm_backend_name(Bf16GemmBackend b) noexcept;

struct Bf16BakeoffEntry {
    const char* shape_tag = "";
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    double wmma128_med_ms = 0.0;
    double wmma128_tflops = 0.0;
    double wmma64_med_ms = 0.0;
    double wmma64_tflops = 0.0;
    double lt_bf16io_med_ms = 0.0;
    double lt_bf16io_tflops = 0.0;
    double lt_f32io_med_ms = 0.0;
    double lt_f32io_tflops = 0.0;
    Bf16GemmBackend winner_bf16io = Bf16GemmBackend::kHipBlasLt;
    Bf16GemmBackend winner_f32io = Bf16GemmBackend::kHipBlasLt;
    double best_bf16io_tflops = 0.0;
    double best_f32io_tflops = 0.0;
};

class PrefillBf16Context {
public:
    static constexpr std::size_t kLtWorkspaceBytes = 32ULL * 1024 * 1024;  // 32 MiB
    static constexpr uint32_t kMaxScratchK = 8192;
    static constexpr uint32_t kMaxScratchN = 16384;

    PrefillBf16Context() noexcept = default;
    ~PrefillBf16Context();

    PrefillBf16Context(const PrefillBf16Context&) = delete;
    PrefillBf16Context& operator=(const PrefillBf16Context&) = delete;

    static constexpr std::size_t required_vram_bytes(uint32_t max_tokens) noexcept {
        return align_up(kLtWorkspaceBytes, 256) +
               align_up(static_cast<std::size_t>(max_tokens) * kMaxScratchK * sizeof(bf16_t), 256) +
               align_up(static_cast<std::size_t>(max_tokens) * kMaxScratchN * sizeof(bf16_t), 256) +
               512ULL;
    }

    // Suballocates static 32 MiB hipBLASLt workspace + BF16 cast scratch from VramArena (zero GTT).
    bool init(VramArena& arena, uint32_t max_tokens = kPrefillChunkTokens);
    // Initializes hipBLASLt handle without allocating VRAM; caller binds external tail VRAM before use.
    bool init_deferred(uint32_t max_tokens = kPrefillChunkTokens);
    bool bind_external_vram(void* base, std::size_t bytes, uint32_t eff_max_tokens) noexcept;
    void release() noexcept;
    bool is_initialized() const noexcept { return lt_handle_ != nullptr; }

    // Runs empirical bake-off across Qwen4 dense BF16 shapes at chunk = 512 & 1024,
    // caching the winning backend and TensileLite heuristic algorithm per shape.
    bool run_qwen4_bakeoff(VramArena& arena,
                           std::vector<Bf16BakeoffEntry>* out_entries = nullptr);

    void* lt_handle() const noexcept { return lt_handle_; }
    void* lt_workspace() const noexcept { return d_lt_workspace_; }
    bf16_t* tmp_x_bf16() const noexcept { return d_tmp_x_bf16_; }
    bf16_t* tmp_y_bf16() const noexcept { return d_tmp_y_bf16_; }
    uint32_t max_tokens() const noexcept { return max_tokens_; }

    struct Impl;
    Impl* impl() const noexcept { return impl_; }

private:
    void* lt_handle_ = nullptr;
    void* d_lt_workspace_ = nullptr;
    bf16_t* d_tmp_x_bf16_ = nullptr;
    bf16_t* d_tmp_y_bf16_ = nullptr;
    uint32_t max_tokens_ = 0;
    Impl* impl_ = nullptr;
};

hipError_t cast_f32_to_bf16_gpu(const float* d_src,
                                bf16_t* d_dst,
                                std::size_t count,
                                hipStream_t stream = nullptr) noexcept;

hipError_t cast_bf16_to_f32_gpu(const bf16_t* d_src,
                                float* d_dst,
                                std::size_t count,
                                hipStream_t stream = nullptr) noexcept;

// Pure BF16 input -> BF16 output (FP32 HPA compute): out[M, N] = X[M, K] * W[N, K]^T
hipError_t gemm_bf16_prefill_bf16io_gpu(PrefillBf16Context& ctx,
                                        const bf16_t* d_w_bf16,
                                        uint32_t N,
                                        uint32_t K,
                                        const bf16_t* d_x_bf16,
                                        uint32_t M,
                                        bf16_t* d_out_bf16,
                                        Bf16GemmBackend backend = Bf16GemmBackend::kAutoBest,
                                        hipStream_t stream = nullptr) noexcept;

// FP32 input -> FP32 output (supports arbitrary M in [1, max_tokens], e.g. 30, 52, 225, 512, 1024)
hipError_t gemm_bf16_prefill_gpu(PrefillBf16Context& ctx,
                                 const bf16_t* d_w_bf16,
                                 uint32_t N,
                                 uint32_t K,
                                 const float* d_x_f32,
                                 uint32_t M,
                                 float* d_out_f32,
                                 Bf16GemmBackend backend = Bf16GemmBackend::kAutoBest,
                                 Bf16OutRounding rounding = Bf16OutRounding::kMatchLlamaBf16Hpa,
                                 hipStream_t stream = nullptr) noexcept;

// Prefill BF16 Shared Expert SwiGLU (kTile16GateUp [1024, 2048] -> SiLU*up -> down [2048, 512]
// + sigmoid(<w_gate_inp_shexp, x>) scalar gate).
hipError_t swiglu_shexp_bf16_prefill_gpu(PrefillBf16Context& ctx,
                                         const bf16_t* d_gate_up_bf16,
                                         const bf16_t* d_down_bf16,
                                         const float* d_gate_inp_shexp_f32,
                                         const float* d_x_f32,
                                         uint32_t n_tokens,
                                         uint32_t hidden_dim,
                                         uint32_t ffn_dim,
                                         float* d_tmp_gu_f32,
                                         float* d_tmp_h_f32,
                                         float* d_out_gated_f32,
                                         float* d_out_unscaled_f32 = nullptr,
                                         Bf16OutRounding rounding = Bf16OutRounding::kMatchLlamaBf16Hpa,
                                         hipStream_t stream = nullptr,
                                         bool x_precast_in_ctx = false) noexcept;

// ============================================================================
// 2. Wave32 iu8 Block-Scaled Q8_0S WMMA GEMM & ABBA Multi-Tile Screening
// ============================================================================

struct Iu8TileAbbaEntry {
    int arm_id = 0;
    const char* arm_name = "";
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    double base_p10_ms = 0.0;
    double base_p50_ms = 0.0;
    double cand_p50_ms = 0.0;
    double cand_p90_ms = 0.0;
    double tops_p50 = 0.0;
    bool parity_ok = false;
    bool robust_win = false;
};

// Runs single-process ABBA interleaved screening over zero-spill Wave32 iu8 WMMA tile variants
// (64x64, 128x64, 64x128, 128x128 for dense; 16x128, 32x128, 64x64, 64x128 for grouped MoE).
bool run_iu8_wmma_abba_screen(VramArena& arena,
                              std::vector<Iu8TileAbbaEntry>* out_entries = nullptr,
                              int* out_best_dense_arm = nullptr,
                              int* out_best_moe_arm = nullptr);

hipError_t quantize_act_q8_prefill_gpu(const float* d_x_f32,
                                       uint32_t n_tokens,
                                       uint32_t cols,
                                       int8_t* d_out_qs,
                                       float* d_out_d,
                                       Q8ScaleMode scale_mode = Q8ScaleMode::kRoundScaleFp16,
                                       hipStream_t stream = nullptr) noexcept;

hipError_t gemm_q8s_wmma_prequant_prefill_gpu(const Q8_0SView& d_w,
                                              const int8_t* d_x_qs,
                                              const float* d_x_d,
                                              uint32_t n_tokens,
                                              float* d_out_f32,
                                              int arm_override = -1,
                                              hipStream_t stream = nullptr) noexcept;

hipError_t gemm_q8s_wmma_prefill_gpu(const Q8_0SView& d_w,
                                     const float* d_x_f32,
                                     int8_t* d_tmp_x_qs,
                                     float* d_tmp_x_d,
                                     uint32_t n_tokens,
                                     float* d_out_f32,
                                     int arm_override = -1,
                                     Q8ScaleMode scale_mode = Q8ScaleMode::kRoundScaleFp16,
                                     hipStream_t stream = nullptr) noexcept;

// ============================================================================
// 3. Grouped iu8 WMMA MoE & stream_sdma 2 x 96 MiB Double-Buffered Streamer
//    (docs/06-SCHEDULER-AND-RUNTIME.md §2)
// ============================================================================

inline constexpr std::size_t kPrefillExpertPingPongBytes = 96ULL * 1024 * 1024;  // 96 MiB
inline constexpr uint32_t kMaxExpertsPerPingPongBuf =
    static_cast<uint32_t>(kPrefillExpertPingPongBytes / kTrunkExpertStrideBytes);  // 30

struct alignas(32) DeviceExpertPtrs {
    const int8_t* gu_qs = nullptr;
    const fp16_t* gu_d = nullptr;
    const int8_t* dn_qs = nullptr;
    const fp16_t* dn_d = nullptr;
};

struct alignas(16) MoeWorkTile {
    uint32_t expert_id = 0;
    uint32_t sorted_offset = 0;
    uint32_t m_valid = 0;
    uint32_t reserved = 0;
};

struct PrefillMoeWorkspace {
    int8_t* d_x_qs = nullptr;              // [max_tok, 2048]
    float* d_x_d = nullptr;                // [max_tok, 64]
    float* d_logits_256 = nullptr;         // [max_tok, 256]
    int32_t* d_topk_ids = nullptr;         // [max_tok, 8]
    float* d_topk_w = nullptr;             // [max_tok, 8]
    int8_t* d_h_sorted_qs = nullptr;       // [max_tok * 8, 512]
    float* d_h_sorted_d = nullptr;         // [max_tok * 8, 16]
    uint32_t* d_sorted_tok_ids = nullptr;  // [max_tok * 8]
    float* d_sorted_weights = nullptr;     // [max_tok * 8]
    MoeWorkTile* d_work_tiles = nullptr;   // [max_work_tiles]
    uint32_t* d_num_work_tiles = nullptr;  // [1]
    uint32_t* d_expert_counts = nullptr;   // [256]
    uint32_t* d_expert_offsets = nullptr;  // [256]
    uint32_t* d_expert_cursors = nullptr;  // [256]
    DeviceExpertPtrs* d_slot_ptrs = nullptr;  // [256]
    float* d_shexp_gu = nullptr;           // [max_tok, 1024]
    float* d_shexp_h = nullptr;            // [max_tok, 512]
    float* d_shexp_out = nullptr;          // [max_tok, 2048]
    uint32_t max_tokens = 0;
    uint32_t max_work_tiles = 0;

    static constexpr std::size_t required_bytes(uint32_t max_tok = kPrefillChunkTokens) noexcept {
        const std::size_t t = max_tok;
        const std::size_t pairs = t * kNumExpertsUsed;
        const std::size_t tiles = kNumExperts + (pairs + 15U) / 16U;
        return align_up(t * kHiddenDim, 128) +
               align_up(t * (kHiddenDim / kQ8BlockSize) * sizeof(float), 128) +
               align_up(t * kNumExperts * sizeof(float), 128) +
               align_up(pairs * sizeof(int32_t), 128) +
               align_up(pairs * sizeof(float), 128) +
               align_up(pairs * kExpertFfnDim, 128) +
               align_up(pairs * (kExpertFfnDim / kQ8BlockSize) * sizeof(float), 128) +
               align_up(pairs * sizeof(uint32_t), 128) +
               align_up(pairs * sizeof(float), 128) +
               align_up(tiles * sizeof(MoeWorkTile), 128) +
               128U +
               3U * align_up(kNumExperts * sizeof(uint32_t), 128) +
               align_up(kNumExperts * sizeof(DeviceExpertPtrs), 128) +
               align_up(t * (2U * kSharedExpertFfnDim) * sizeof(float), 128) +
               align_up(t * kSharedExpertFfnDim * sizeof(float), 128) +
               align_up(t * kHiddenDim * sizeof(float), 128);
    }

    bool bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok = kPrefillChunkTokens) noexcept;
};

class PrefillMoeStreamer {
public:
    static constexpr uint32_t kMaxRingSlots = 8;
    static constexpr uint32_t kMaxVramBufs = 8;
    static constexpr uint32_t kMaxExpertsPerVbufCap = 96;

    PrefillMoeStreamer() = default;
    ~PrefillMoeStreamer();

    PrefillMoeStreamer(const PrefillMoeStreamer&) = delete;
    PrefillMoeStreamer& operator=(const PrefillMoeStreamer&) = delete;

    // Allocates `num_vram_bufs` (2..8) x 96 MiB VRAM ring buffers from `arena` (0 B GTT).
    // When `direct_hugetlb_dma == true`, issues direct coalesced hipMemcpyAsync from 2MiB-Hugetlb
    // on `stream_sdma` (~24-27.6 GB/s PCIe 4.0 x16, 0 CPU copy, 0 pinned ring!).
    bool init(VramArena& arena,
              uint32_t num_ring_slots = 4,
              uint8_t* external_pinned_base = nullptr,
              std::size_t external_pinned_bytes = 0,
              uint32_t num_vram_bufs = 2,
              bool direct_hugetlb_dma = false,
              uint32_t experts_per_vbuf = kMaxExpertsPerPingPongBuf,
              bool defer_vram_alloc = false);
    bool bind_external_vram_bufs(uint8_t* base, std::size_t bytes, uint32_t opt_experts_per_vbuf = 0U) noexcept;
    uint32_t total_vram_expert_slots() const noexcept { return num_vram_bufs_ * experts_per_vbuf_; }
    void release() noexcept;
    bool is_initialized() const noexcept { return stream_sdma_ != nullptr; }

    hipStream_t sdma_stream() const noexcept { return stream_sdma_; }
    uint32_t num_vram_bufs() const noexcept { return num_vram_bufs_; }
    uint32_t experts_per_vbuf() const noexcept { return experts_per_vbuf_; }
    uint8_t* vram_buf(uint32_t buf_idx) const noexcept {
        return (num_vram_bufs_ > 0U) ? d_ping_pong_[buf_idx % num_vram_bufs_] : nullptr;
    }
    uint32_t num_ring_slots() const noexcept { return num_ring_slots_; }
    uint8_t* ring_slot_host_ptr(uint32_t slot) const noexcept {
        return (slot < num_ring_slots_) ? h_ring_slots_[slot] : nullptr;
    }

    static DeviceExpertPtrs make_expert_ptrs(const void* dev_slot_base) noexcept;

    // Non-blocking cross-layer / next-batch prefetch: copies `num_experts` (<= 30) from
    // `host_raw_slots` (e.g. 2MiB-Hugetlb TrunkExpertArena) through pinned ring onto `stream_sdma`
    // into `d_ping_pong_[buf_idx & 1]` and populates `out_ptrs_256[expert_ids[i]]`.
    bool enqueue_prefetch_async(uint32_t buf_idx,
                                const void* const* host_raw_slots,
                                const uint32_t* expert_ids,
                                uint32_t num_experts,
                                DeviceExpertPtrs* out_ptrs_256 = nullptr) noexcept;

    // Waits on host until `stream_sdma` H2D commands + ready event for `buf_idx` have been
    // enqueued, then issues a pure GPU-side `hipStreamWaitEvent(stream_compute, ready_ev, 0)`.
    hipError_t wait_ready_on_compute(uint32_t buf_idx, hipStream_t stream_compute) noexcept;

    // Records `consumed_ev` on `stream_compute` so `stream_sdma` will not overwrite `buf_idx`
    // until all grouped WMMA kernels reading `buf_idx` finish.
    hipError_t mark_consumed_on_compute(uint32_t buf_idx, hipStream_t stream_compute) noexcept;

    // Host-side enqueue wait accumulated in `wait_ready_on_compute` (ms).
    double sdma_wait_ms() const noexcept {
        return static_cast<double>(sdma_wait_ns_.load(std::memory_order_relaxed)) * 1.0e-6;
    }
    void reset_sdma_wait_ms() noexcept {
        sdma_wait_ns_.store(0, std::memory_order_relaxed);
    }

private:
    struct PrefetchJob {
        uint64_t seq = 0;
        uint32_t buf_idx = 0;
        uint32_t count = 0;
        std::array<const void*, kMaxExpertsPerVbufCap> host_slots{};
    };

    static constexpr uint32_t kNumCopyHelpers = 4;
    void worker_loop() noexcept;
    void helper_loop(uint32_t helper_idx) noexcept;

    std::array<uint8_t*, kMaxVramBufs> d_ping_pong_{};
    PinnedHostArena pinned_ring_;
    std::array<uint8_t*, kMaxRingSlots> h_ring_slots_{};
    std::array<hipEvent_t, kMaxRingSlots> ev_ring_done_{};
    std::array<hipEvent_t, kMaxVramBufs> ev_buf_ready_{};
    std::array<hipEvent_t, kMaxVramBufs> ev_buf_consumed_{};
    hipStream_t stream_sdma_ = nullptr;
    uint32_t num_vram_bufs_ = 0;
    uint32_t experts_per_vbuf_ = kMaxExpertsPerPingPongBuf;
    uint32_t num_ring_slots_ = 0;
    uint32_t ring_cursor_ = 0;
    bool direct_hugetlb_dma_ = false;

    std::thread worker_;
    std::array<std::thread, kNumCopyHelpers> helpers_{};
    XCAL_CACHELINE_ALIGN std::atomic<bool> batch_active_{false};
    XCAL_CACHELINE_ALIGN std::atomic<uint64_t> copy_seq_{0};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> copy_done_cnt_{kNumCopyHelpers};
    const uint8_t* copy_src_ = nullptr;
    uint8_t* copy_dst_ = nullptr;

    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_enq_;
    std::condition_variable cv_hlp_;
    bool stop_worker_ = false;
    uint64_t next_job_seq_ = 0;
    std::array<uint64_t, kMaxVramBufs> buf_pending_seq_{};
    std::array<uint64_t, kMaxVramBufs> buf_enqueued_seq_{};
    std::vector<PrefetchJob> queue_;
    std::atomic<uint64_t> sdma_wait_ns_{0};
};

// Executes Softmax-256 -> descending Top-8 -> max(sum, 2^-14) renorm for arbitrary n_tokens.
hipError_t moe_route_topk_prefill_gpu(const float* d_logits_f32,
                                      uint32_t n_tokens,
                                      int32_t* d_out_topk_ids,
                                      float* d_out_topk_weights,
                                      hipStream_t stream = nullptr) noexcept;

// Zero-host-sync GPU grouped iu8 WMMA MoE over pre-bound `d_slot_ptrs_256`
// (skips experts with gu_qs == nullptr; fuses kTile16GateUp SwiGLU + Q8 quant in registers!).
hipError_t moe_grouped_iu8_on_ptrs_gpu(const int8_t* d_x_qs,
                                       const float* d_x_d,
                                       const int32_t* d_topk_ids,
                                       const float* d_topk_weights,
                                       uint32_t n_tokens,
                                       const DeviceExpertPtrs* d_slot_ptrs_256,
                                       PrefillMoeWorkspace& ws,
                                       float* d_moe_out_f32,
                                       bool zero_output_first = true,
                                       int moe_arm_override = -1,
                                       Q8ScaleMode scale_mode = Q8ScaleMode::kRoundScaleFp16,
                                       hipStream_t stream = nullptr,
                                       uint32_t max_active_experts = kNumExperts,
                                       bool accumulate_only = false) noexcept;

// Once-per-layer parallel presort of all 256 experts (32-WG hist + 1-WG prefix + 32-WG scatter)
hipError_t moe_presort_layer_gpu(const int32_t* d_topk_ids,
                                 const float* d_topk_weights,
                                 uint32_t n_tokens,
                                 PrefillMoeWorkspace& ws,
                                 hipStream_t stream = nullptr) noexcept;

// Grouped iu8 WMMA MoE reusing presorted (d_sorted_tok_ids, d_sorted_weights, d_expert_counts, d_expert_offsets)
hipError_t moe_grouped_iu8_on_presorted_gpu(const int8_t* d_x_qs,
                                            const float* d_x_d,
                                            uint32_t n_tokens,
                                            const DeviceExpertPtrs* d_slot_ptrs_256,
                                            PrefillMoeWorkspace& ws,
                                            float* d_moe_out_f32,
                                            bool zero_output_first = false,
                                            int moe_arm_override = -1,
                                            Q8ScaleMode scale_mode = Q8ScaleMode::kRoundScaleFp16,
                                            hipStream_t stream = nullptr,
                                            uint32_t max_active_experts = kNumExperts,
                                            bool accumulate_only = false) noexcept;

hipError_t moe_f32_to_i32_inplace_gpu(float* d_buf_f32,
                                      uint32_t n_tokens,
                                      hipStream_t stream = nullptr) noexcept;

hipError_t moe_i32_to_f32_inplace_gpu(float* d_buf_f32,
                                      uint32_t n_tokens,
                                      hipStream_t stream = nullptr) noexcept;

hipError_t moe_i64_finalize_gpu(const int64_t* d_acc_i64,
                                uint32_t n_tokens,
                                float* d_out_f32,
                                bool add_to_existing,
                                hipStream_t stream = nullptr) noexcept;

hipError_t moe_wmma_iu8_prefill_gpu(PrefillBf16Context* bf16_ctx,
                                    const float* d_x_f32,
                                    uint32_t n_tokens,
                                    const bf16_t* d_gate_inp_bf16,
                                    const int32_t* d_topk_ids_in,
                                    const float* d_topk_weights_in,
                                    const DeviceExpertPtrs* vram_hot_ptrs_256,
                                    const void* const* host_raw_slots_256,
                                    PrefillMoeStreamer* streamer,
                                    PrefillMoeWorkspace& ws,
                                    float* d_moe_out_f32,
                                    const bf16_t* d_shexp_gu_bf16 = nullptr,
                                    const bf16_t* d_shexp_dn_bf16 = nullptr,
                                    const float* d_shexp_gate_inp_f32 = nullptr,
                                    float* d_ffn_out_f32 = nullptr,
                                    float* d_shexp_unscaled_out_f32 = nullptr,
                                    Q8ScaleMode q8_scale_mode = Q8ScaleMode::kRoundScaleFp16,
                                    Bf16OutRounding bf16_rounding = Bf16OutRounding::kMatchLlamaBf16Hpa,
                                    hipStream_t stream_compute = nullptr,
                                    uint32_t* h_expert_counts_out_256 = nullptr,
                                    const TrunkExpertArena* cpu_trunk_arena = nullptr,
                                    uint32_t layer_idx = 0U,
                                    CpuThreadPool* cpu_pool = nullptr,
                                    uint8_t* pinned_bounce_4m = nullptr,
                                    std::size_t pinned_bounce_bytes = 0ULL) noexcept;

// Fast WMMA Prefill Hyper-Connections (M > 8 -> replaces decode GEMV hc_mix_fused_gpu for 14x speedup!).
// `d_gate_scratch` must hold at least `n_tokens * 8192` floats (32 MiB @ 1024; borrows dead overlay slab!).
// BF16 GEMM reusing pre-cast `ctx.tmp_x_bf16()` across multiple projections sharing the same input X.
hipError_t gemm_bf16_prefill_precast_x_gpu(PrefillBf16Context& ctx,
                                           const bf16_t* d_w_bf16,
                                           uint32_t N,
                                           uint32_t K,
                                           uint32_t M,
                                           float* d_out_f32,
                                           Bf16GemmBackend backend = Bf16GemmBackend::kAutoBest,
                                           Bf16OutRounding rounding = Bf16OutRounding::kMatchLlamaBf16Hpa,
                                           hipStream_t stream = nullptr) noexcept;

hipError_t hc_mix_prefill_gpu(PrefillBf16Context& bf16_ctx,
                              const float* d_res_hc,
                              uint32_t n_tokens,
                              const HcMixWeightsGpu& weights,
                              HcMixWorkspaceGpu& hc_ws,
                              float* d_gate_scratch,
                              float* d_out_mixed,
                              float* d_out_inject,
                              float eps = kRmsNormEps,
                              Bf16GemmBackend bf16_backend = Bf16GemmBackend::kAutoBest,
                              Bf16OutRounding bf16_rounding = Bf16OutRounding::kMatchLlamaBf16Hpa,
                              Q8ScaleMode q8_scale_mode = Q8ScaleMode::kRoundScaleFp16,
                              hipStream_t stream = nullptr,
                              const float* d_combine_block_out = nullptr,
                              const float* d_combine_inject = nullptr,
                              float* d_res_hc_inout = nullptr,
                              bf16_t* d_out_mixed_bf16 = nullptr) noexcept;

}  // namespace xcal
