#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. Heterogeneous Lock-Free P/E Thread Pool (5P {2,4,6,8,10} + 8E {12..19})
//    - Master controller runs on CPU 0 (sibling CPU 1 kept idle).
//    - Dynamic atomic tile stealing + optional E-core tail guard so 5.3 GHz
//      P-cores (~1.85x E-core throughput) absorb ~1.85x tiles with zero tail stall.
//    - Sub-microsecond WAITPKG (_umonitor / _umwait C0.1) wakeups during active
//      inference, automatically transitioning to condvar sleep when idle.
// ============================================================================

inline constexpr uint32_t kNumCpuPoolPWorkers = 5;
inline constexpr uint32_t kNumCpuPoolEWorkers = 8;
inline constexpr uint32_t kNumCpuPoolWorkers = kNumCpuPoolPWorkers + kNumCpuPoolEWorkers;  // 13

class CpuThreadPool {
public:
    using TileFn = void (*)(uint32_t tile_idx, uint32_t worker_idx, bool is_p_core, void* ctx);
    using CustomWorkerFn = void (*)(uint32_t worker_idx, bool is_p_core, void* ctx);

    struct Telemetry {
        uint64_t dispatches = 0;
        uint64_t p_tiles_total = 0;
        uint64_t e_tiles_total = 0;
        double pe_per_core_tile_ratio() const noexcept {
            if (e_tiles_total == 0) {
                return 0.0;
            }
            const double p_avg = static_cast<double>(p_tiles_total) / kNumCpuPoolPWorkers;
            const double e_avg = static_cast<double>(e_tiles_total) / kNumCpuPoolEWorkers;
            return p_avg / e_avg;
        }
    };

    CpuThreadPool() = default;
    ~CpuThreadPool();

    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    // Starts and pins the 13 workers to kCpuMoEWorkerCores ({2,4,6,8,10, 12..19}).
    // If pin_caller_to_cpu0 is true, pins the calling master thread to CPU 0.
    bool start(bool pin_caller_to_cpu0 = true);
    void stop() noexcept;
    bool is_running() const noexcept { return running_; }

    // Asynchronous lock-free dynamic tile dispatch (returns immediately to caller on CPU 0).
    // e_core_tail_guard: number of final tiles reserved exclusively for the 5 P-cores.
    void dispatch_tiles_async(TileFn fn,
                              void* ctx,
                              uint32_t total_tiles,
                              uint32_t e_core_tail_guard = 0) noexcept;

    // Asynchronous custom multi-stage worker dispatch (single wakeup for 2-stage MoE).
    void dispatch_custom_async(CustomWorkerFn fn, void* ctx) noexcept;

    // Waits for any in-flight async dispatch to finish using WAITPKG _umonitor/_umwait.
    void wait() noexcept;

    // Synchronous convenience wrappers
    void run_tiles(TileFn fn,
                   void* ctx,
                   uint32_t total_tiles,
                   uint32_t e_core_tail_guard = 0) noexcept {
        wait();
        dispatch_tiles_async(fn, ctx, total_tiles, e_core_tail_guard);
        wait();
    }

    void run_custom(CustomWorkerFn fn, void* ctx) noexcept {
        wait();
        dispatch_custom_async(fn, ctx);
        wait();
    }

    // Dispatches to all 13 pool workers AND immediately executes on calling P-core 0
    // (0 ns wakeup latency for the 6th 5.3 GHz P-core -> full 6P+8E = 14 physical cores).
    void run_custom_with_caller(CustomWorkerFn fn, void* ctx) noexcept {
        wait();
        dispatch_custom_async(fn, ctx);
        if (fn != nullptr) {
            fn(kNumCpuPoolWorkers, /*is_p_core=*/true, ctx);
        }
        wait();
    }

    void reset_telemetry() noexcept;
    Telemetry telemetry_snapshot() const noexcept;
    void record_worker_tiles(uint32_t worker_idx, uint64_t count) noexcept {
        if (count > 0 && worker_idx < kNumCpuPoolWorkers) {
            stats_[worker_idx].tiles.fetch_add(count, std::memory_order_relaxed);
        }
    }
    int worker_cpu_id(uint32_t worker_idx) const noexcept {
        return kCpuMoEWorkerCores[worker_idx];
    }

private:
    void worker_loop(uint32_t worker_idx, int cpu_id, bool is_p_core) noexcept;
    void wake_sleeping_workers() noexcept;

    bool running_ = false;
    bool in_flight_ = false;
    double tsc_ghz_ = 3.5;
    uint64_t active_spin_cycles_ = 35000000ULL;  // ~10 ms active C0.1 spin window

    // Dedicated cache lines to prevent false sharing and spurious _umonitor wakeups
    XCAL_CACHELINE_ALIGN std::atomic<uint64_t> job_seq_{0};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_tile_{0};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> done_workers_{kNumCpuPoolWorkers};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> sleeping_workers_{0};
    XCAL_CACHELINE_ALIGN std::atomic<bool> stop_flag_{false};

    // Job descriptor published prior to job_seq_ release store
    TileFn tile_fn_ = nullptr;
    CustomWorkerFn custom_fn_ = nullptr;
    void* job_ctx_ = nullptr;
    uint32_t total_tiles_ = 0;
    uint32_t e_tile_limit_ = 0;
    uint64_t cur_seq_ = 0;
    uint64_t dispatch_count_ = 0;

    struct XCAL_CACHELINE_ALIGN WorkerStat {
        std::atomic<uint64_t> tiles{0};
        std::atomic<bool> ready{false};
    };
    std::array<WorkerStat, kNumCpuPoolWorkers> stats_{};
    std::array<std::thread, kNumCpuPoolWorkers> threads_{};

    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
};

// ============================================================================
// 2. 2 MiB Static HugePage Trunk Expert Arena & AVX-VNNI Q8_0S / MoE Kernels
// ============================================================================

class TrunkExpertArena {
public:
    TrunkExpertArena() = default;
    ~TrunkExpertArena() = default;

    TrunkExpertArena(const TrunkExpertArena&) = delete;
    TrunkExpertArena& operator=(const TrunkExpertArena&) = delete;

    // Loads 32,640 MiB experts_trunk.xcal into 2 MiB MAP_HUGETLB pages (16,320 pages)
    // and 1,920 MiB trunk wsum.xcal into THP-backed normal RAM, dropping OS page cache.
    bool load_from_pack(const PackLoader& pack,
                        CpuThreadPool* pool = nullptr,
                        bool strict_2m_hugetlb = true,
                        std::string* err_out = nullptr);

    void release() noexcept;
    bool is_loaded() const noexcept { return loaded_; }
    HugePageTier experts_tier() const noexcept { return experts_arena_.tier(); }
    HugePageTier wsum_tier() const noexcept { return wsum_tiled_arena_.tier(); }

    Q8_0SView gate_up_view(uint32_t layer, uint32_t expert_id) const noexcept;
    Q8_0SView down_view(uint32_t layer, uint32_t expert_id) const noexcept;
    const int16_t* gate_up_tiled_wsum(uint32_t layer, uint32_t expert_id) const noexcept;
    const int16_t* down_tiled_wsum(uint32_t layer, uint32_t expert_id) const noexcept;
    const void* raw_expert_slot(uint32_t layer, uint32_t expert_id) const noexcept;

private:
    HugePageArena experts_arena_;
    HugePageArena wsum_tiled_arena_;
    const uint8_t* experts_base_ = nullptr;
    const uint8_t* wsum_tiled_base_ = nullptr;
    bool loaded_ = false;
};

// Quantize FP32 activations [cols, n_tokens] -> unsigned Q8_1-shifted bytes (q_i8 + 128)
// and FP16-rounded FP32 block scales d[blocks_per_row, n_tokens] matching llama.cpp Q8_0/Q8_1.
void quantize_act_q8_u8(const float* x_f32,
                        uint32_t n_tokens,
                        uint32_t cols,
                        uint8_t* out_u8,
                        float* out_d) noexcept;

// General AVX-VNNI Q8_0S matrix-vector / small-batch GEMM (reusable for M1.2 GPU/CPU parity):
// Computes out_f32[out_rows, n_tokens] = W[row_map ? row_map[r] : r, :] * X[:, t].
void q8_0s_gemv_vnni(const Q8_0SView& w,
                     const uint8_t* x_u8,
                     const float* x_d,
                     uint32_t n_tokens,
                     float* out_f32,
                     CpuThreadPool* pool = nullptr,
                     const uint32_t* row_map = nullptr,
                     uint32_t num_mapped_rows = 0) noexcept;

// Deduplicated routed-expert descriptor for 1 layer across T in [1..kMaxVerifyTokens] tokens
struct RoutedMoEBatch {
    uint32_t num_unique_experts = 0;
    uint32_t n_tokens = 0;
    std::array<uint32_t, kNumExpertsUsed * kMaxVerifyTokens> expert_ids{};
    // Row-major [m * n_tokens + t]: routing weight of expert_ids[m] for token t (0.0f if inactive)
    std::array<float, kNumExpertsUsed * kMaxVerifyTokens * kMaxVerifyTokens> weights{};
};

// Deduplicates top_k_ids[k_used, n_tokens] & top_k_weights[k_used, n_tokens] into unique experts.
// Optional is_missed_mask[256]: if non-null, keeps only experts missed in GPU VRAM cache.
RoutedMoEBatch build_routed_moe_batch(const int32_t* top_k_ids,
                                      const float* top_k_weights,
                                      uint32_t k_used,
                                      uint32_t n_tokens,
                                      const uint8_t* is_missed_mask = nullptr) noexcept;

// Pre-allocated zero-heap-alloc workspace for 2-stage lock-free AVX-VNNI SwiGLU MoE
class VnniMoEWorkspace {
public:
    static constexpr uint32_t kMaxUniqueExperts = kNumExpertsUsed * kMaxVerifyTokens;  // 40

    VnniMoEWorkspace();

    XCAL_CACHELINE_ALIGN std::array<uint8_t, kMaxVerifyTokens * kHiddenDim> x_u8{};
    XCAL_CACHELINE_ALIGN std::array<float, kMaxVerifyTokens * (kHiddenDim / kQ8BlockSize)> x_d{};
    XCAL_CACHELINE_ALIGN std::array<float, kMaxUniqueExperts * kMaxVerifyTokens * kExpertFfnDim> h_fp32{};
    XCAL_CACHELINE_ALIGN std::array<uint8_t, kMaxUniqueExperts * kMaxVerifyTokens * kExpertFfnDim> h_u8{};
    XCAL_CACHELINE_ALIGN std::array<float, kMaxUniqueExperts * kMaxVerifyTokens * (kExpertFfnDim / kQ8BlockSize)> h_d{};

    struct XCAL_CACHELINE_ALIGN ExpertSync {
        std::atomic<uint32_t> p1_rem{0};
        std::atomic<uint32_t> h_ready{0};
    };
    std::array<ExpertSync, kMaxUniqueExperts> exp_sync{};

    struct XCAL_CACHELINE_ALIGN WorkerAccum {
        std::array<float, kMaxVerifyTokens * kHiddenDim> buf{};
        uint32_t dirty = 0;
    };
    std::array<WorkerAccum, kNumCpuPoolWorkers> worker_accum{};
};

// Executes full SwiGLU MoE (quantize x -> Gate+Up -> SiLU*Up -> quantize h -> Down -> weighted sum)
// for a batch of M_miss experts across T in [1..5] tokens in a single zero-barrier pool dispatch.
// ExpertGetter returns (gate_up_view, down_view) for expert_id.
using ExpertViewPair = std::pair<Q8_0SView, Q8_0SView>;

void run_vnni_q8_moe_views(const ExpertViewPair* expert_views,
                           const float* routing_weights_m_by_t,
                           uint32_t num_experts,
                           const float* x_f32,
                           uint32_t n_tokens,
                           float* out_f32,
                           VnniMoEWorkspace& ws,
                           CpuThreadPool& pool,
                           bool accumulate_into_out = false) noexcept;

void run_vnni_q8_moe_layer(const TrunkExpertArena& arena,
                           uint32_t layer,
                           const RoutedMoEBatch& batch,
                           const float* x_f32,
                           float* out_f32,
                           VnniMoEWorkspace& ws,
                           CpuThreadPool& pool,
                           bool accumulate_into_out = false) noexcept;

// Small-batch Prefill (n_tokens <= 256) CPU AVX-VNNI cold-expert compute in bit-exact Q23 int32.
void run_vnni_q8_moe_prefill_cold_i32(const TrunkExpertArena& arena,
                                      uint32_t layer,
                                      const int32_t* top_k_ids,
                                      const float* top_k_weights,
                                      const uint8_t* is_cold_mask_256,
                                      const float* x_f32,
                                      uint32_t n_tokens,
                                      int32_t* out_i32_q22,
                                      CpuThreadPool& pool) noexcept;

// ============================================================================
// 3. Host Token Embedding & Async 16-Head Prime-Modulo N-Gram Hash PLE Lookup
// ============================================================================

class HostEmbdPle {
public:
    HostEmbdPle() = default;

    bool init(const PackLoader& pack, bool mlock_tok_embd = false, std::string* err_out = nullptr);
    bool is_initialized() const noexcept { return pack_ != nullptr; }

    // Dequantizes token_embd.weight[:, tokens[t]] -> FP32 [2048, n_tokens] (no scale).
    bool lookup_token_embd(const int32_t* tokens,
                           uint32_t n_tokens,
                           float* out_f32,
                           CpuThreadPool* pool = nullptr) const noexcept;

    // Exact 16-head 64-bit XOR-multiply prime-modulo N-gram hash with 248044 backward cut rule.
    // prev_minus2 / prev_minus1 are the 2 tokens preceding tokens[0] (-1 if before sequence start).
    void compute_ple_row_indices(const int32_t* tokens,
                                 uint32_t n_tokens,
                                 int32_t prev_minus2,
                                 int32_t prev_minus1,
                                 int32_t* out_indices_16xT) const noexcept;

    // Synchronous PLE gather -> FP32 [2048, n_tokens]
    bool lookup_ple_sync(const int32_t* tokens,
                         uint32_t n_tokens,
                         int32_t prev_minus2,
                         int32_t prev_minus1,
                         float* out_f32,
                         CpuThreadPool* pool = nullptr) noexcept;

    // Async PLE gather dispatched on CpuThreadPool during blk.0 GPU execution
    bool dispatch_ple_async(const int32_t* tokens,
                            uint32_t n_tokens,
                            int32_t prev_minus2,
                            int32_t prev_minus1,
                            float* out_f32,
                            CpuThreadPool& pool) noexcept;
    void wait_ple_async(CpuThreadPool& pool) noexcept { pool.wait(); }

private:
    struct AsyncPleJob {
        const HostEmbdPle* self = nullptr;
        const int32_t* row_indices = nullptr;
        const int32_t* tokens = nullptr;
        float* out_f32 = nullptr;
        uint32_t total_rows = 0;
        uint32_t n_tokens = 0;
        int32_t prev_minus2 = -1;
        int32_t prev_minus1 = -1;
        uint32_t tokens_per_tile = 4;
    };
    static void ple_tile_worker(uint32_t tile_idx, uint32_t worker_idx, bool is_p_core, void* ctx) noexcept;
    static void ple_tok_tile_worker(uint32_t tile_idx, uint32_t worker_idx, bool is_p_core, void* ctx) noexcept;

    const PackLoader* pack_ = nullptr;
    Q8_0SView tok_embd_view_{};
    PleHashMeta ple_meta_{};
    const uint8_t* ple_table_base_ = nullptr;
    std::vector<int32_t> async_indices_;
    std::vector<int32_t> async_tokens_;
    AsyncPleJob async_job_{};
};

}  // namespace xcal
