#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/state_manager.hpp"
#include "xcal/types.hpp"

namespace xcal {

class CpuThreadPool;

// ============================================================================
// M7.1 8-Slot Host RAM Prefix Checkpoint Cache + NVMe Atomic Session Hydration
// (docs/04 §3.2, docs/06 §4, docs/07 §4, docs/08 M7.1)
//
// - Maintains up to 8 (configurable) LRU prefix checkpoints in host RAM storing
//   token history + SHA-256 fingerprint + 30-layer GDN S & conv rings + blk.1
//   PLE dilated conv ring + 11-layer QSA KV & 4-token pooled Lightning Indexer.
// - Provides crash-safe atomic NVMe Session Hydration (`XCALHYD1`: `.tmp` write
//   + per-section/per-layer CRC64-ECMA + SHA-256 header + `fsync` + `rename`)
//   and 12-thread parallel `pread64` + overlapped 8 MiB double-buffered pinned
//   SDMA upload (`GTT < 64 MiB`), restoring 135K+ Tier-512K sessions (3.77 GiB)
//   from cold NVMe in ~0.7-1.2 s (< 2.0 s gate) with 0 byte mismatches.
// - Automatically discovers persisted NVMe sessions across process restarts so
//   Turn 2 of a 130K-512K conversation hydrates transparently on RAM cache miss.
// ============================================================================

using Sha256Digest = std::array<uint8_t, 32>;

inline constexpr uint32_t kDefaultPrefixCacheSlots = 8;
inline constexpr uint32_t kHydrationFormatVersion = 1;
inline constexpr std::array<char, 8> kHydrationMagic = {'X', 'C', 'A', 'L', 'H', 'Y', 'D', '1'};

// Self-contained FIPS 180-4 SHA-256 utilities
Sha256Digest compute_sha256(const void* data, std::size_t len) noexcept;
Sha256Digest compute_tokens_sha256(std::span<const int32_t> tokens) noexcept;
std::string sha256_to_hex(const Sha256Digest& digest, std::size_t max_chars = 64);

// Computes deterministic model/pack/tier compatibility fingerprint
uint64_t compute_state_fingerprint(const StateManagerConfig& cfg,
                                   uint64_t model_salt = 0x5157454E34333542ULL) noexcept;

// Aligns sequence length down to 4-token QSA pooled indexer block boundary
constexpr uint32_t align_checkpoint_boundary(
    uint32_t seq_len, uint32_t stride = kIndexerPoolStride) noexcept {
    return (stride > 1U) ? ((seq_len / stride) * stride) : seq_len;
}

struct PrefixCacheConfig {
    uint32_t max_ram_slots = kDefaultPrefixCacheSlots;  // 8 slots locked for 96 GB DDR4 baseline (M8.1 128 GB deferred)
    std::size_t max_ram_bytes = 6ULL * 1024 * 1024 * 1024;   // 6 GiB host RAM cap on 96 GB DDR4
    bool store_host_kv_in_ram = false; // 96 GB baseline: rely on NVMe hydration for >32K host KV

    std::string nvme_hydration_dir;    // e.g. "/data/Excalibur/cache/sessions"
    bool auto_discover_nvme_on_init = true;
    bool auto_hydrate_nvme_on_miss = true;
    bool auto_persist_long_checkpoints = false;
    uint32_t auto_persist_min_tokens = 32768;
    uint32_t max_nvme_sessions = 16;
    std::size_t max_nvme_bytes = 30ULL * 1024 * 1024 * 1024;  // 30 GiB NVMe .xhyd quota (0 = unlimited)

    // Short side-request anti-eviction guard: non-prefix requests < short_side_request_max_tokens
    // never evict resident long sessions >= protected_long_session_min_tokens.
    uint32_t short_side_request_max_tokens = 512;
    uint32_t protected_long_session_min_tokens = 4096;

    uint32_t io_threads = 12;          // Parallel pread64/pwrite64 + L3 CRC64 workers
    std::size_t dma_ring_slot_bytes = 4ULL * 1024 * 1024;  // 2 x 4 MiB = 8 MiB pinned (GTT safe!)
    void* external_dma_ring_host = nullptr;   // Optional Engine::shared_dma_ring_ (0 B extra GTT!)
    std::size_t external_dma_ring_bytes = 0;
    CpuThreadPool* dma_cpu_pool = nullptr;  // Optional idle Engine pool for large bounce copies.
    uint64_t model_fingerprint = 0;    // 0 -> auto-derived from StateManagerConfig
};

struct HydrationStats {
    bool ok = false;
    bool from_nvme = false;
    uint32_t matched_tokens = 0;
    std::size_t total_bytes = 0;
    double elapsed_ms = 0.0;
    double bandwidth_gbps = 0.0;
    std::string source_path;
    std::vector<float> last_h_nextn;  // Optional [8192] h_nextn of token seq_len-1 for MTP continuation
    std::vector<uint32_t> expert_counts;      // Optional [40*256] session hot-expert counts (40 KiB RAM-only)
    std::vector<uint32_t> mtp_expert_counts;  // Optional [256] blk.40 hot-expert counts (1 KiB RAM-only)
};

struct PrefixMatchResult {
    bool hit = false;
    bool from_nvme = false;
    int32_t ram_slot_index = -1;
    uint32_t matched_tokens = 0;
    Sha256Digest prefix_sha256{};
    std::string nvme_path;
};

struct PrefixCacheStats {
    uint64_t lookups = 0;
    uint64_t ram_hits = 0;
    uint64_t nvme_hits = 0;
    uint64_t misses = 0;
    uint64_t ram_captures = 0;
    uint64_t ram_evictions = 0;
    uint64_t short_side_skips = 0;
    uint64_t nvme_persists = 0;
    uint64_t nvme_evictions = 0;
    std::size_t resident_ram_slots = 0;
    std::size_t resident_ram_bytes = 0;
    std::size_t indexed_nvme_sessions = 0;
};

// Complete host-side prefix checkpoint (extends StateSnapshot with Tier-512K host KV planes)
struct PrefixCheckpoint {
    uint64_t model_fingerprint = 0;
    uint64_t lru_tick = 0;
    uint32_t seq_len = 0;
    uint32_t mtp_kv_len = 0;
    uint32_t vram_kv_window = 0;
    uint32_t num_qsa_layers = 0;
    uint32_t gdn_conv_channels = 0;
    uint32_t ple_conv_channels = 0;
    KvPrecision kv_precision = KvPrecision::kInt8;
    bool has_host_kv = false;
    Sha256Digest prefix_sha256{};
    uint64_t payload_crc64 = 0;

    std::vector<int32_t> tokens;
    std::vector<MtpPendingRefresh> mtp_pending;
    std::vector<float> gdn_s;             // [30, 32, 128, 128]
    std::vector<float> gdn_conv_ring;     // [30, 16, gdn_conv_channels]
    std::vector<float> ple_conv_ring;     // [16, ple_conv_channels]
    std::vector<fp16_t> qsa_idx_pool;     // [num_qsa, seq_len / 4, 128]
    std::vector<fp16_t> qsa_idx_tail;     // [num_qsa, kIndexerTailSlots, 128]
    std::vector<uint8_t> qsa_vram_k;      // [num_qsa, min(seq_len, vram_kv_window), kv_cell_bytes]
    std::vector<uint8_t> qsa_vram_v;      // [num_qsa, min(seq_len, vram_kv_window), kv_cell_bytes]
    std::vector<uint8_t> host_kv_k;       // [num_qsa, seq_len, kv_cell_bytes] (optional Tier-512K)
    std::vector<uint8_t> host_kv_v;       // [num_qsa, seq_len, kv_cell_bytes] (optional Tier-512K)
    std::vector<float> last_h_nextn;      // [8192] trunk h_nextn of token (seq_len - 1) (32 KiB)
    std::vector<uint32_t> expert_counts;      // [40*256] session hot-expert counts (40 KiB RAM-only)
    std::vector<uint32_t> mtp_expert_counts;  // [256] blk.40 hot-expert counts (1 KiB RAM-only)

    std::size_t memory_bytes() const noexcept;
};

class PrefixCache {
public:
    PrefixCache() = default;
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    bool init(const PrefixCacheConfig& cfg, std::string* err_out = nullptr);
    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    const PrefixCacheConfig& config() const noexcept { return cfg_; }
    PrefixCacheStats stats() const noexcept;

    // Clears all in-RAM checkpoints (does not delete persisted NVMe files unless requested).
    void clear_ram() noexcept;

    // Re-scans `nvme_hydration_dir` for valid `*.xhyd` session files and refreshes NVMe index.
    bool discover_nvme_sessions(std::string* err_out = nullptr);

    // Captures current `StateManager` state into the 8-slot RAM LRU cache (and optionally
    // persists atomically to NVMe).
    bool capture_checkpoint(const StateManager& sm,
                            bool persist_to_nvme = false,
                            hipStream_t stream = nullptr,
                            std::string* nvme_path_out = nullptr,
                            std::string* err_out = nullptr,
                            const float* opt_last_h_nextn = nullptr,
                            const uint32_t* opt_expert_counts = nullptr,
                            bool fresh_host_kv_synced = false,
                            bool pause_bg_until_release = false);
    void release_deferred_bg_copy() noexcept;
    void flush_deferred_bg_copy() noexcept;

    void update_ram_expert_counts(std::span<const int32_t> prefix_tokens,
                                  const uint32_t* counts_40x256,
                                  const uint32_t* mtp_counts_256 = nullptr) noexcept;
    bool peek_ram_expert_counts(int32_t ram_slot_index,
                                std::vector<uint32_t>* out_counts) const;

    // Inserts an already-built `PrefixCheckpoint` (or `StateSnapshot`) into the 8-slot RAM LRU.
    bool insert_checkpoint(PrefixCheckpoint ckpt, std::string* err_out = nullptr);

    // Finds the longest valid prefix checkpoint (across RAM slots and indexed NVMe sessions)
    // matching `query_tokens` while leaving at least `min_tail_tokens_to_eval` trailing tokens.
    PrefixMatchResult match_longest_prefix(
        std::span<const int32_t> query_tokens,
        uint32_t min_tail_tokens_to_eval = 0,
        uint64_t expected_fingerprint = 0,
        std::optional<KvPrecision> expected_kv_precision = std::nullopt) const;

    // Restores the longest matching prefix directly into `sm` (from RAM or cold NVMe hydration).
    bool restore_longest_prefix(std::span<const int32_t> query_tokens,
                                StateManager* sm,
                                uint32_t min_tail_tokens_to_eval = 0,
                                hipStream_t stream = nullptr,
                                HydrationStats* stats_out = nullptr,
                                std::string* err_out = nullptr,
                                bool defer_host_kv_backfill = false);

    // Restores a specific RAM checkpoint into `sm`.
    bool restore_ram_checkpoint(std::size_t slot_idx,
                                StateManager* sm,
                                hipStream_t stream = nullptr,
                                HydrationStats* stats_out = nullptr,
                                std::string* err_out = nullptr,
                                bool defer_host_kv_backfill = false);

    // Direct streaming atomic NVMe persistence (`tmp` + parallel pwrite64/CRC64 + fsync + rename).
    // When `drop_os_page_cache` is true, calls `posix_fadvise(POSIX_FADV_DONTNEED)` after `fsync`
    // so subsequent reads benchmark true cold physical NVMe flash I/O.
    bool persist_session_to_nvme(const StateManager& sm,
                                 std::string* out_path = nullptr,
                                 bool drop_os_page_cache = false,
                                 hipStream_t stream = nullptr,
                                 HydrationStats* stats_out = nullptr,
                                 std::string* err_out = nullptr,
                                 const float* opt_last_h_nextn = nullptr);

    // Direct multi-threaded parallel `pread64` + overlapped 8 MiB double-buffered pinned SDMA
    // hydration from a specific `.xhyd` file back into `sm`.
    bool hydrate_session_from_nvme(const std::string& file_path,
                                   StateManager* sm,
                                   hipStream_t stream = nullptr,
                                   HydrationStats* stats_out = nullptr,
                                   std::string* err_out = nullptr);

    // Inspects resident RAM slot summary (thread-safe).
    std::size_t resident_ram_count() const noexcept;
    std::vector<uint32_t> resident_ram_seq_lens() const;

private:
    struct NvmeSessionEntry {
        std::string file_path;
        uint64_t model_fingerprint = 0;
        uint32_t seq_len = 0;
        KvPrecision kv_precision = KvPrecision::kInt8;
        std::size_t file_bytes = 0;
        uint64_t lru_tick = 0;
        Sha256Digest prefix_sha256{};
        std::vector<int32_t> tokens;
    };

    bool ensure_dma_ring_locked(std::string* err_out);
    bool upload_vram_via_dma_ring_locked(void* d_dst,
                                         const void* h_src,
                                         std::size_t bytes,
                                         hipStream_t stream);
    bool download_vram_via_dma_ring_locked(void* h_dst,
                                           const void* d_src,
                                           std::size_t bytes,
                                           hipStream_t stream);
    void enforce_ram_budget_locked(std::size_t incoming_bytes,
                                   const Sha256Digest* opt_protected_sha = nullptr,
                                   uint32_t opt_protected_seq_len = 0,
                                   bool protect_long_sessions = false);
    bool should_skip_short_side_locked(std::span<const int32_t> tokens,
                                       std::size_t incoming_bytes,
                                       bool* out_protect_long) const noexcept;
    bool insert_checkpoint_locked(PrefixCheckpoint ckpt,
                                  std::size_t deferred_extra_bytes,
                                  const Sha256Digest* opt_protected_sha,
                                  uint32_t opt_protected_seq_len,
                                  PrefixCheckpoint** out_slot_ptr,
                                  std::string* err_out);
    void enforce_nvme_budget_locked(const std::string& protect_path = "");
    uint64_t resolve_fingerprint_locked(const StateManagerConfig& sm_cfg) const noexcept;
    void wait_bg_kv_locked() const noexcept;
    static void flush_host_kv_barrier_cb(void* ctx) noexcept;

    mutable std::mutex mu_;
    PrefixCacheConfig cfg_{};
    bool initialized_ = false;
    mutable uint64_t tick_counter_ = 0;

    std::vector<PrefixCheckpoint> ram_slots_;
    std::size_t ram_used_bytes_ = 0;
    std::vector<NvmeSessionEntry> nvme_index_;

    // Reusable 2-slot pinned DMA bounce ring (default 2 x 4 MiB = 8 MiB -> GTT < 64 MiB!)
    PinnedHostArena dma_arena_;
    std::array<void*, 2> dma_host_slots_{nullptr, nullptr};
    std::array<hipEvent_t, 2> dma_events_{nullptr, nullptr};
    std::size_t dma_slot_bytes_ = 0;
    uint64_t dma_ring_cursor_ = 0;
    bool dma_external_ = false;
    bool dma_ready_ = false;

    mutable std::mutex bg_kv_mu_;
    mutable std::condition_variable bg_kv_cv_;
    mutable bool bg_kv_go_ = true;
    mutable std::thread bg_kv_thread_;
    mutable StateManager* bg_kv_target_sm_ = nullptr;
    mutable PrefixCacheStats stats_{};
};

}  // namespace xcal
