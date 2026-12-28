#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <cstdint>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// VRAM Hot-Expert Slot Cache (docs/04 §3.2 & §4, docs/06 §1)
// - 40 trunk MoE layers x 256 experts = 10,240 experts (3,264 KiB = 51 x 64 KiB each).
// - Tier-32K:  3,502 slots (11,162.625 MiB VRAM, 34.2% residency)
// - Tier-512K: 3,398 slots (10,831.125 MiB VRAM, 33.2% residency)
// - Maintains int16_t expert_to_slot[40][256] (-1 = CPU cold pool, >= 0 = VRAM slot)
//   mirrored on both host and ReBAR/device VRAM (directly compatible with M1.2
//   moe_route_part_gpu & swiglu_expert_q8s_gpu).
// - Supports static uniform/profiled non-uniform warmup (M3.1) and zero-stall
//   sliding-window LFU async replacement on dedicated `stream_sdma` using a
//   pinned 3.25 MiB DMA bounce buffer + rotating spare slot + hipEventQuery (M4.1).
// ============================================================================

inline constexpr uint32_t kTotalTrunkExperts = kNumBackboneLayers * kNumExperts;  // 10,240
inline constexpr uint32_t kExpertSlotsTier32K = 3502;
inline constexpr uint32_t kExpertSlotsTier128KQ8 = 3233;
inline constexpr uint32_t kExpertSlotsTier128KFp16 = 2819;
inline constexpr uint32_t kExpertSlotsTier256KQ8 = 2736;
inline constexpr uint32_t kExpertSlotsTier512K = 3398;

struct ExpertCacheConfig {
    uint32_t total_vram_slots = kExpertSlotsTier32K;
    // Number of slots reserved inside `total_vram_slots` as tear-free async SDMA staging slots
    // (0 for pure static M3.1 mode; >= 1 for M4.1 zero-stall online LFU replacement).
    uint32_t spare_staging_slots = 1;
    uint32_t min_quota_per_layer = 2;
    uint32_t lfu_check_window_steps = 32;    // W = 32 decode steps
    uint32_t lfu_hit_increment = 256;        // Fixed-point EMA increment per routed hit
    uint32_t lfu_hysteresis_delta = 512;     // Minimum EMA advantage over coldest resident
    uint32_t lfu_cooldown_steps = 64;        // Newly promoted slot immunity window
    bool preserve_layer_quotas_online = true; // Swap within same layer quota vs global LFU
    uint32_t lfu_batch_max_swaps = 0;        // 0 = legacy 1-slot async swap; >0 = reference-grade batch adapt
    uint32_t lfu_decay_num_256 = 256;        // Fixed-point EMA decay numerator/256 (248 ~= 0.969)
    std::size_t vram_safety_margin_bytes = kGpuVramSafetyMarginBytes;
    // Optional caller-owned pinned host staging buffer (>= kTrunkExpertStrideBytes, 64B aligned).
    // When non-null, ExpertCache shares Engine's bounded DMA ring (0 B extra GTT).
    void* external_dma_staging_host = nullptr;
};

struct ExpertCacheStats {
    uint64_t routed_queries = 0;
    uint64_t vram_hits = 0;
    uint64_t cpu_misses = 0;
    uint64_t async_swaps_enqueued = 0;
    uint64_t async_swaps_committed = 0;

    double hit_rate() const noexcept {
        return (routed_queries > 0)
                   ? (static_cast<double>(vram_hits) / static_cast<double>(routed_queries))
                   : 0.0;
    }
};

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    bool init(const ExpertCacheConfig& cfg, std::string* err_out = nullptr);
    void release() noexcept;
    bool is_initialized() const noexcept { return total_slots_ > 0 && d_slots_base_ != nullptr; }

    // Clears all slot mappings, resets LFU counters, and synchronizes any pending SDMA transfer.
    bool clear_mappings() noexcept;

    // ------------------------------------------------------------------------
    // Static Warm-Start Initializers (M3.1 & M4.1 Non-Uniform Quotas)
    // Source weights are read from `arena` if non-null & loaded, else `pack`.
    // ------------------------------------------------------------------------

    bool warmup_uniform(const PackLoader* pack,
                        const TrunkExpertArena* arena = nullptr,
                        std::string* err_out = nullptr);

    // Joint (layer, expert) marginal benefit allocation across 10,240 experts (or exact
    // per-layer quotas if `explicit_layer_quotas` [40] is provided).
    bool warmup_from_scores(const float scores[kNumBackboneLayers][kNumExperts],
                            const PackLoader* pack,
                            const TrunkExpertArena* arena = nullptr,
                            const uint16_t* explicit_layer_quotas = nullptr,
                            std::string* err_out = nullptr);

    // Supports STRP v1 (e.g. `expert-profile-40x256.bin`) and raw 40x256 binary.
    bool warmup_from_profile_file(const std::string& profile_path,
                                  const PackLoader* pack,
                                  const TrunkExpertArena* arena = nullptr,
                                  std::string* err_out = nullptr);

    // ------------------------------------------------------------------------
    // Online Windowed LFU + Non-Blocking `stream_sdma` Replacement (M4.1)
    // ------------------------------------------------------------------------

    void record_routing(uint32_t layer, const int32_t* expert_ids, uint32_t count) noexcept;

    // Non-blocking completion check via `hipEventQuery(ev_sdma_)`:
    // - If DMA is still in flight (`hipErrorNotReady`), returns false without modifying tables.
    // - Once `hipSuccess`, atomically updates host + GPU `expert_to_slot` and returns true.
    bool poll_async_replacement() noexcept;

    // Explicitly enqueues a tear-free async H2D copy of `(layer, new_expert_id)` into the
    // rotating spare VRAM slot on `stream_sdma_`, targeting `(victim_layer, victim_expert_id)`
    // (or pure insertion if `victim_expert_id < 0` and free active slots exist).
    bool enqueue_async_swap(uint32_t layer,
                            uint32_t new_expert_id,
                            int32_t victim_layer,
                            int32_t victim_expert_id,
                            const PackLoader* pack,
                            const TrunkExpertArena* arena = nullptr,
                            std::string* err_out = nullptr) noexcept;

    // Called by CPU 0 at end of each decode step: polls in-flight SDMA completion, advances
    // step clock, decays EMA every `W` steps, and schedules at most 1 non-blocking LFU swap.
    bool step_maintenance(const PackLoader* pack,
                          const TrunkExpertArena* arena = nullptr) noexcept;

    uint32_t adapt_from_counts(const uint32_t* counts_40x256,
                               const PackLoader* pack,
                               const TrunkExpertArena* arena,
                               uint32_t max_swaps,
                               uint32_t min_delta = 64U) noexcept;

    // Two-phase overlapped cache-hit adaptation:
    // Phase 1 overlaps top-K hottest experts with checkpoint restore on lfu_worker_/stream_sdma_
    // and commits before tail prefill; Phase 2 (skip_ema_blend=true) overlaps remaining experts
    // with Decode Step 1 and commits before Step 2 (full 320-expert residency, minimal TTFT).
    bool start_overlapped_adapt_from_counts(const uint32_t* counts_40x256,
                                            const PackLoader* pack,
                                            const TrunkExpertArena* arena,
                                            uint32_t max_swaps,
                                            uint32_t min_delta = 64U,
                                            bool skip_ema_blend = false) noexcept;
    bool finish_overlapped_adapt() noexcept;

    void export_freq_ema(std::vector<uint32_t>* out) const;
    void reset_session_counts() noexcept;
    void export_session_counts(std::vector<uint32_t>* out) const;

    uint32_t evict_slots_at_or_above(uint32_t start_slot) noexcept;

    uint32_t refill_evicted_tail_slots(const PackLoader* pack,
                                       const TrunkExpertArena* arena) noexcept;

    // Waits synchronously for any in-flight `stream_sdma_` swap and commits it (for tests/teardown).
    bool flush_async_replacement() noexcept;

    // Issues an acquire barrier on `compute_stream` whenever SDMA weight/map updates have been
    // published since the last compute-stream acquire (ensures RDNA3 GL2/MALL + GL1/GL0 coherence
    // even when `stream_sdma_` is already synchronized/idle).
    using GpuCoherenceFenceFn = hipError_t (*)(uint32_t*, hipStream_t) noexcept;
    void set_gpu_coherence_fence_hook(GpuCoherenceFenceFn fn) noexcept {
        gpu_fence_hook_ = fn;
    }
    hipError_t acquire_coherence_on_stream(hipStream_t compute_stream) noexcept;
    bool compute_acquire_pending() const noexcept { return compute_acquire_pending_; }
    uint64_t coherence_acquire_count() const noexcept { return coherence_acquire_count_; }

    // ------------------------------------------------------------------------
    // Zero-Copy Host & Device Views (Plug-and-Play with M1.2 hip_ops.hpp)
    // ------------------------------------------------------------------------

    uint32_t total_slots() const noexcept { return total_slots_; }
    uint32_t max_active_slots() const noexcept { return max_active_slots_; }
    uint32_t active_resident_count() const noexcept { return active_count_; }
    bool has_pending_swap() const noexcept { return pending_.active; }

    std::size_t vram_slots_bytes() const noexcept {
        return static_cast<std::size_t>(total_slots_) * kTrunkExpertStrideBytes;
    }
    std::size_t total_vram_allocated_bytes() const noexcept {
        return slots_vram_.capacity() + map_vram_.capacity();
    }
    std::size_t total_pinned_allocated_bytes() const noexcept {
        return dma_staging_.capacity();
    }

    int16_t host_slot(uint32_t layer, uint32_t expert_id) const noexcept {
        return h_expert_to_slot_[layer][expert_id];
    }
    const int16_t* host_layer_slot_map(uint32_t layer) const noexcept {
        return h_expert_to_slot_[layer].data();
    }
    const int16_t* device_layer_slot_map(uint32_t layer) const noexcept {
        return d_expert_to_slot_ + static_cast<std::size_t>(layer) * kNumExperts;
    }
    const int16_t* device_full_slot_map() const noexcept { return d_expert_to_slot_; }

    uint16_t layer_resident_count(uint32_t layer) const noexcept {
        return layer_resident_counts_[layer];
    }
    uint16_t layer_quota(uint32_t layer) const noexcept {
        return layer_quotas_[layer];
    }

    void* slot_raw_device_ptr(int32_t slot) noexcept {
        return d_slots_base_ + static_cast<std::size_t>(slot) * kTrunkExpertStrideBytes;
    }
    const void* slot_raw_device_ptr(int32_t slot) const noexcept {
        return d_slots_base_ + static_cast<std::size_t>(slot) * kTrunkExpertStrideBytes;
    }

    Q8_0SView slot_gate_up_view(int32_t slot) const noexcept;
    Q8_0SView slot_down_view(int32_t slot) const noexcept;

    Q8_0SView expert_gate_up_view(uint32_t layer, uint32_t expert_id) const noexcept {
        const int16_t s = host_slot(layer, expert_id);
        return (s >= 0) ? slot_gate_up_view(s) : Q8_0SView{};
    }
    Q8_0SView expert_down_view(uint32_t layer, uint32_t expert_id) const noexcept {
        const int16_t s = host_slot(layer, expert_id);
        return (s >= 0) ? slot_down_view(s) : Q8_0SView{};
    }

    hipStream_t sdma_stream() const noexcept { return stream_sdma_; }
    const ExpertCacheStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = ExpertCacheStats{}; }

private:
    struct SlotOwner {
        int16_t layer = -1;
        int16_t expert = -1;
        uint64_t promoted_step = 0;
        uint64_t retired_step = 0;
    };

    struct PendingSwap {
        bool active = false;
        int32_t staging_slot = -1;
        uint32_t new_layer = 0;
        uint32_t new_expert = 0;
        int32_t victim_layer = -1;
        int32_t victim_expert = -1;
        int32_t victim_slot = -1;
        uint64_t commit_step = 0;
    };

    const void* resolve_host_expert_ptr(uint32_t layer,
                                        uint32_t expert_id,
                                        const PackLoader* pack,
                                        const TrunkExpertArena* arena) const noexcept;
    void mirror_layer_map_to_gpu(uint32_t layer) noexcept;
    void mirror_all_maps_to_gpu() noexcept;
    void mark_gpu_published() noexcept;
    int32_t acquire_spare_staging_slot() noexcept;

    ExpertCacheConfig cfg_{};
    uint32_t total_slots_ = 0;
    uint32_t max_active_slots_ = 0;
    uint32_t active_count_ = 0;
    uint64_t step_clock_ = 0;

    VramArena slots_vram_;
    VramArena map_vram_;
    PinnedHostArena dma_staging_;

    uint8_t* d_slots_base_ = nullptr;
    int16_t* d_expert_to_slot_ = nullptr;
    int16_t* h_rebar_expert_to_slot_ = nullptr;  // Non-null when ReBAR direct write is active
    uint32_t* d_coherence_word_ = nullptr;       // 4 B tail in map_vram_ for non-elidable GL2/MALL barrier
    uint8_t* h_dma_staging_buf_ = nullptr;

    hipStream_t stream_sdma_ = nullptr;
    hipEvent_t ev_sdma_ = nullptr;
    hipEvent_t ev_publish_ = nullptr;
    GpuCoherenceFenceFn gpu_fence_hook_ = nullptr;
    bool compute_acquire_pending_ = false;
    std::atomic<bool> sdma_event_recorded_{false};
    uint32_t coherence_seq_ = 0;
    uint64_t coherence_acquire_count_ = 0;

    std::array<std::array<int16_t, kNumExperts>, kNumBackboneLayers> h_expert_to_slot_{};
    std::array<std::array<uint32_t, kNumExperts>, kNumBackboneLayers> freq_ema_{};
    std::array<std::array<uint32_t, kNumExperts>, kNumBackboneLayers> session_counts_{};
    uint64_t prev_step_queries_ = 0;
    uint64_t prev_step_hits_ = 0;
    uint64_t ema_recent_queries_ = 0;
    uint64_t ema_recent_hits_ = 0;
    std::array<uint16_t, kNumBackboneLayers> layer_quotas_{};
    std::array<uint16_t, kNumBackboneLayers> layer_resident_counts_{};

    std::vector<SlotOwner> slot_owners_;
    std::vector<int32_t> free_active_slots_;
    std::vector<int32_t> spare_pool_;
    std::vector<int32_t> borrowed_tail_slots_;
    std::vector<int32_t> borrowed_spare_slots_;
    std::vector<std::pair<uint16_t, uint16_t>> evicted_tail_owners_;

    struct PendingBatchOp {
        uint16_t nl = 0;
        uint16_t ne = 0;
        uint16_t vl = 0;
        uint16_t ve = 0;
        int32_t dst_slot = -1;
        int32_t vic_slot = -1;
        const void* src_host = nullptr;
    };

    void lfu_worker_loop() noexcept;
    bool enqueue_batch_from_ema_locked(const PackLoader* pack,
                                       const TrunkExpertArena* arena,
                                       uint32_t eff_cap,
                                       uint32_t eff_hyst,
                                       uint64_t commit_step) noexcept;

    PendingSwap pending_{};
    std::atomic<int> batch_state_{0};  // 0=Idle, 1=Running, 2=ReadyToCommit, 3=Failed
    bool batch_is_overlapped_adapt_ = false;
    uint64_t batch_commit_step_ = 0;   // Deterministic enqueue_step + 2 commit boundary
    std::vector<PendingBatchOp> pending_batch_ops_;
    std::thread lfu_worker_;
    std::mutex lfu_mu_;
    std::condition_variable lfu_cv_;
    std::condition_variable lfu_done_cv_;
    bool lfu_stop_ = false;
    ExpertCacheStats stats_{};
};

}  // namespace xcal
