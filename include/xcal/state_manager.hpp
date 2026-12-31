#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// Unified VRAM + Host State Manager (docs/04 §3.1–3.2, docs/06 §3–4)
// Manages recurrent, dilated-conv, attention KV, pooled Lightning Indexer, and
// MTP speculative rollback state across 40 trunk layers + blk.40 MTP:
//   - 30 GDN layers: [32, 128, 128] FP32 S matrix (2 MiB/layer = 60 MiB) +
//     optional 60 MiB VRAM checkpoint S + gdn_replay deferred stash +
//     16-slot power-of-two causal conv history ring (zero-copy pos & 15 rewind!).
//   - blk.1 PLE: 16-slot causal dilated conv ring (K=4, D=3 -> 9-tok lookback <= 12 safe!).
//   - 11 QSA layers (10 trunk + blk.40 MTP):
//       * Tier-32K:  32,768 FP16 KV (704 MiB) + 8,192 pooled indexer blocks (22 MiB) = 726 MiB
//       * Tier-512K: 32,768 FP16 hot KV window (704 MiB) + 131,072 full-512K pooled indexer
//                    blocks in VRAM (352 MiB) = 1,056 MiB VRAM + optional host FP16 KV pool.
// ============================================================================

enum class ContextTier : uint8_t {
    kTier32K = 0,   // 32,768 max seq, all KV + Indexer in VRAM (726 MiB @ 11 QSA layers)
    kTier512K = 1,  // 524,288 max seq, 512K Indexer (352 MiB) + 32K KV window (704 MiB) in VRAM
    kCustom = 2,    // Arbitrary test/custom capacities
};

inline constexpr uint32_t kConvHistoryRingSlots = 16;  // Power of 2 (>= 9 + kMaxVerifyTokens)
inline constexpr uint32_t kConvHistoryRingMask = kConvHistoryRingSlots - 1U;
inline constexpr uint32_t kGdnReplayMaxSlots = 8;      // Double-buffered verify window (K <= 5)
inline constexpr uint32_t kIndexerTailSlots = 16;      // Unpooled tail (< 4) + speculative verify

// Per-token GDN replay tuple size: k[4096] + v[4096] + g[32] + beta[32] = 8,256 FP32
inline constexpr uint32_t kGdnReplayFloatsPerToken =
    kGdnInnerWidth + kGdnInnerWidth + kGdnHeadsV + kGdnHeadsV;  // 8,256

constexpr int32_t gdn_slot_for_layer(uint32_t layer_idx) noexcept {
    if (!is_gdn_layer(layer_idx)) {
        return -1;
    }
    return static_cast<int32_t>((layer_idx / kFullAttnInterval) * 3U +
                                (layer_idx % kFullAttnInterval));
}

constexpr int32_t qsa_slot_for_layer(uint32_t layer_idx) noexcept {
    if (layer_idx == kMtpLayerIdx) {
        return static_cast<int32_t>(kNumBackboneQsaLayers);  // 10
    }
    if (layer_idx < kNumBackboneLayers && is_qsa_layer(layer_idx)) {
        return static_cast<int32_t>(layer_idx / kFullAttnInterval);  // 0..9
    }
    return -1;
}

struct StateManagerConfig {
    ContextTier tier = ContextTier::kTier32K;
    KvPrecision kv_precision = KvPrecision::kInt8;  // Default Q8_0 (544 B/tok); kFp16 retains lossless 1024 B/tok
    uint32_t max_seq_len = 32768;       // Overridden by preset unless tier == kCustom
    uint32_t vram_kv_window = 32768;    // Resident KV token capacity in VRAM
    uint32_t gdn_conv_channels = kGdnConvChannels;  // 8,192 (or 6,144 variant)
    uint32_t ple_conv_channels = kPleTotalDim;      // 2,048 (blk.1 PLE width)
    bool include_mtp_layer = true;                  // 11 QSA layers when true, 10 when false
    bool allocate_gdn_s_checkpoint = true;          // +60 MiB VRAM S backup for O(1) rollback
    bool allocate_gdn_replay_stash = true;          // +7.56 MiB VRAM deferred replay stash
    bool allocate_host_kv_backing = false;          // Optional Tier-512K host KV backing
    bool host_kv_use_pinned = false;                // PinnedHostArena vs HugePageArena for backing
    std::size_t vram_safety_margin_bytes = kGpuVramSafetyMarginBytes;

    static StateManagerConfig preset_tier_32k(bool with_s_checkpoint = false,
                                              KvPrecision kv_prec = KvPrecision::kInt8) noexcept {
        StateManagerConfig c{};
        c.tier = ContextTier::kTier32K;
        c.kv_precision = kv_prec;
        c.max_seq_len = 32768;
        c.vram_kv_window = 32768;
        c.allocate_gdn_s_checkpoint = with_s_checkpoint;
        return c;
    }

    static StateManagerConfig preset_tier_512k(bool with_host_kv = false,
                                               bool with_s_checkpoint = false,
                                               KvPrecision kv_prec = KvPrecision::kInt8) noexcept {
        StateManagerConfig c{};
        c.tier = ContextTier::kTier512K;
        c.kv_precision = kv_prec;
        c.max_seq_len = kTargetMaxContext;  // 524,288
        c.vram_kv_window = 32768;
        c.allocate_gdn_s_checkpoint = with_s_checkpoint;
        c.allocate_host_kv_backing = with_host_kv;
        return c;
    }
};

struct StateMemoryBudget {
    std::size_t gdn_s_committed_bytes = 0;
    std::size_t gdn_s_checkpoint_bytes = 0;
    std::size_t gdn_replay_stash_bytes = 0;
    std::size_t gdn_conv_ring_bytes = 0;
    std::size_t ple_conv_ring_bytes = 0;
    std::size_t qsa_vram_k_bytes = 0;
    std::size_t qsa_vram_v_bytes = 0;
    std::size_t qsa_indexer_pool_bytes = 0;
    std::size_t qsa_indexer_tail_bytes = 0;
    std::size_t total_vram_bytes = 0;
    std::size_t host_kv_backing_bytes = 0;

    std::size_t total_gdn_vram_bytes() const noexcept {
        return gdn_s_committed_bytes + gdn_s_checkpoint_bytes + gdn_replay_stash_bytes +
               gdn_conv_ring_bytes + ple_conv_ring_bytes;
    }
    std::size_t total_qsa_vram_bytes() const noexcept {
        return qsa_vram_k_bytes + qsa_vram_v_bytes + qsa_indexer_pool_bytes +
               qsa_indexer_tail_bytes;
    }
};

// Deferred MTP blk.40 target hidden-state refresh entry (docs/06 §3.1)
struct MtpPendingRefresh {
    int32_t token_id = 0;
    uint32_t pos = 0;
    std::array<float, kHiddenDim> h_tgt{};
};

// Portable host snapshot for M7.1 in-RAM prefix checkpoints & NVMe Session Hydration
struct StateSnapshot {
    uint64_t magic = 0x5843414C53544154ULL;  // "XCALSTAT"
    uint32_t format_version = 2;
    uint32_t seq_len = 0;
    uint32_t mtp_kv_len = 0;
    uint32_t num_qsa_layers = 0;
    uint32_t gdn_conv_channels = 0;
    uint32_t ple_conv_channels = 0;
    KvPrecision kv_precision = KvPrecision::kInt8;
    uint64_t payload_crc64 = 0;

    std::vector<int32_t> token_history;
    std::vector<float> gdn_s;              // [30, 32, 128, 128]
    std::vector<float> gdn_conv_ring;      // [30, 16, gdn_conv_channels]
    std::vector<float> ple_conv_ring;      // [16, ple_conv_channels]
    std::vector<uint8_t> qsa_k_active;     // [num_qsa, active_kv_tokens, kv_cell_bytes]
    std::vector<uint8_t> qsa_v_active;     // [num_qsa, active_kv_tokens, kv_cell_bytes]
    std::vector<fp16_t> qsa_k_pool_active; // [num_qsa, seq_len / 4, 128]
    std::vector<fp16_t> qsa_k_tail_active; // [num_qsa, seq_len % 4, 128]
    std::vector<MtpPendingRefresh> mtp_pending;
};

class StateManager {
public:
    StateManager() = default;
    ~StateManager();

    StateManager(const StateManager&) = delete;
    StateManager& operator=(const StateManager&) = delete;

    // Exact deterministic budget calculator (usable before or without allocating GPU memory).
    static StateMemoryBudget compute_budget(const StateManagerConfig& cfg) noexcept;

    bool init(const StateManagerConfig& cfg, std::string* err_out = nullptr);
    void release() noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    // Zeroes all recurrent/conv/KV/indexer buffers and resets cursors to position 0.
    bool reset(hipStream_t stream = nullptr) noexcept;

    // Saves current 30-layer GDN S matrix (+ conv ring undo frame) at pre-speculative anchor
    // so `rollback_to(anchor_pos)` can restore 100% bitwise-clean state in O(1) GPU copy.
    bool capture_rollback_checkpoint(hipStream_t stream = nullptr) noexcept;

    // Advances sequence position cursor by `n_tokens` (optionally recording `token_ids` for PLE
    // N-gram tail lookup & updating `gdn_replay` pending count).
    bool advance(uint32_t n_tokens,
                 const int32_t* token_ids = nullptr,
                 uint32_t gdn_replay_added = 0) noexcept;

    // Rolls back state from `seq_len_` to `target_pos <= seq_len_`:
    // - Rewinds QSA KV cursor, 4-token pooled indexer block count & tail count, and token history.
    // - Rewinds `gdn_replay` pending counter (and restores GDN S + conv ring undo frame + zeros
    //   rejected KV/indexer tail slots when `clean_rejected_vram_tail` is true).
    bool rollback_to(uint32_t target_pos,
                     bool clean_rejected_vram_tail = true,
                     hipStream_t stream = nullptr) noexcept;

    // Tier-512K host<->VRAM KV staging hooks
    bool spill_kv_range_to_host(uint32_t qsa_slot,
                                uint32_t start_pos,
                                uint32_t n_tokens,
                                hipStream_t stream = nullptr) noexcept;
    bool stage_kv_range_to_vram(uint32_t qsa_slot,
                                uint32_t host_start_pos,
                                uint32_t vram_dst_slot,
                                uint32_t n_tokens,
                                hipStream_t stream = nullptr) noexcept;

    // Prefix cache & NVMe Session Hydration export/import hooks (M7.1)
    bool export_snapshot(StateSnapshot* out_snap, hipStream_t stream = nullptr) const;
    bool import_snapshot(const StateSnapshot& snap, hipStream_t stream = nullptr);
    static bool save_snapshot_to_file(const StateSnapshot& snap,
                                      const std::string& path,
                                      std::string* err_out = nullptr);
    static bool load_snapshot_from_file(const std::string& path,
                                        StateSnapshot* out_snap,
                                        std::string* err_out = nullptr);

    // ------------------------------------------------------------------------
    // Accessors & Typed Device Pointers
    // ------------------------------------------------------------------------

    const StateManagerConfig& config() const noexcept { return cfg_; }
    const StateMemoryBudget& budget() const noexcept { return budget_; }

    uint32_t seq_len() const noexcept { return seq_len_; }
    uint32_t max_seq_len() const noexcept { return cfg_.max_seq_len; }
    uint32_t vram_kv_window() const noexcept { return cfg_.vram_kv_window; }
    uint32_t num_qsa_layers() const noexcept { return num_qsa_layers_; }
    KvPrecision kv_precision() const noexcept { return cfg_.kv_precision; }
    std::size_t kv_cell_bytes() const noexcept { return xcal::kv_cell_bytes(cfg_.kv_precision); }

    uint32_t pooled_indexer_blocks() const noexcept { return seq_len_ / kIndexerPoolStride; }
    uint32_t tail_indexer_tokens() const noexcept { return seq_len_ % kIndexerPoolStride; }
    uint32_t conv_ring_slot_for_pos(uint32_t pos) const noexcept {
        return pos & kConvHistoryRingMask;
    }

    uint32_t gdn_replay_pending() const noexcept { return gdn_replay_pending_; }
    void clear_gdn_replay_pending() noexcept { gdn_replay_pending_ = 0; }

    int32_t prev_token_minus1() const noexcept {
        return !token_history_.empty() ? token_history_.back() : -1;
    }
    int32_t prev_token_minus2() const noexcept {
        return (token_history_.size() >= 2U) ? token_history_[token_history_.size() - 2U] : -1;
    }
    const std::vector<int32_t>& token_history() const noexcept { return token_history_; }

    // MTP blk.40 KV cursor & deferred h_tgt refresh queue
    uint32_t mtp_kv_len() const noexcept { return mtp_kv_len_; }
    void set_mtp_kv_len(uint32_t len) noexcept { mtp_kv_len_ = len; }
    void push_mtp_refresh(const MtpPendingRefresh& item) { mtp_pending_.push_back(item); }
    void clear_mtp_refresh_queue() noexcept { mtp_pending_.clear(); }
    const std::vector<MtpPendingRefresh>& mtp_refresh_queue() const noexcept {
        return mtp_pending_;
    }

    // GDN device pointers (`gdn_slot` in [0..29], or via `layer_idx` in [0..39])
    float* gdn_state_s_by_slot(uint32_t gdn_slot) noexcept;
    const float* gdn_state_s_by_slot(uint32_t gdn_slot) const noexcept;
    float* gdn_state_s(uint32_t layer_idx) noexcept;

    float* gdn_state_s_checkpoint_by_slot(uint32_t gdn_slot) noexcept;
    float* gdn_replay_stash_by_slot(uint32_t gdn_slot) noexcept;

    float* gdn_conv_ring_by_slot(uint32_t gdn_slot, uint32_t ring_slot = 0) noexcept;
    const float* gdn_conv_ring_by_slot(uint32_t gdn_slot, uint32_t ring_slot = 0) const noexcept;
    float* gdn_conv_ring(uint32_t layer_idx, uint32_t ring_slot = 0) noexcept;

    // blk.1 PLE dilated conv ring [16, ple_conv_channels] FP32
    float* ple_conv_ring(uint32_t ring_slot = 0) noexcept;
    const float* ple_conv_ring(uint32_t ring_slot = 0) const noexcept;

    // QSA device pointers (`qsa_slot` in [0..10], or via `layer_idx` in {3,7,...,39,40})
    void* qsa_vram_k_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) noexcept;
    const void* qsa_vram_k_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) const noexcept;
    void* qsa_vram_v_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) noexcept;
    const void* qsa_vram_v_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) const noexcept;
    fp16_t* qsa_vram_k_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) noexcept;
    const fp16_t* qsa_vram_k_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) const noexcept;
    fp16_t* qsa_vram_v_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) noexcept;
    const fp16_t* qsa_vram_v_by_slot(uint32_t qsa_slot, uint32_t token_slot = 0) const noexcept;

    fp16_t* qsa_vram_k(uint32_t layer_idx, uint32_t token_slot = 0) noexcept;
    fp16_t* qsa_vram_v(uint32_t layer_idx, uint32_t token_slot = 0) noexcept;

    fp16_t* qsa_indexer_pool_by_slot(uint32_t qsa_slot, uint32_t block_idx = 0) noexcept;
    const fp16_t* qsa_indexer_pool_by_slot(uint32_t qsa_slot,
                                           uint32_t block_idx = 0) const noexcept;
    fp16_t* qsa_indexer_tail_by_slot(uint32_t qsa_slot, uint32_t tail_idx = 0) noexcept;
    const fp16_t* qsa_indexer_tail_by_slot(uint32_t qsa_slot,
                                           uint32_t tail_idx = 0) const noexcept;

    fp16_t* qsa_indexer_pool(uint32_t layer_idx, uint32_t block_idx = 0) noexcept;
    fp16_t* qsa_indexer_tail(uint32_t layer_idx, uint32_t tail_idx = 0) noexcept;

    // Optional Tier-512K host backing pointers
    bool has_host_kv_backing() const noexcept { return h_kv_k_ != nullptr && h_kv_v_ != nullptr; }
    void* host_kv_k_raw_by_slot(uint32_t qsa_slot, uint32_t pos = 0) noexcept;
    void* host_kv_v_raw_by_slot(uint32_t qsa_slot, uint32_t pos = 0) noexcept;
    fp16_t* host_kv_k_by_slot(uint32_t qsa_slot, uint32_t pos = 0) noexcept;
    fp16_t* host_kv_v_by_slot(uint32_t qsa_slot, uint32_t pos = 0) noexcept;

    // Host KV ownership/sync watermark & optional deferred async backfill barrier
    using HostKvFlushFn = void (*)(void*) noexcept;
    uint32_t host_kv_synced_len() const noexcept {
        return host_kv_synced_len_.load(std::memory_order_acquire);
    }
    uint32_t host_kv_mtp_synced_len() const noexcept {
        return host_kv_mtp_synced_len_.load(std::memory_order_acquire);
    }
    void mark_backbone_host_kv_synced(uint32_t bb_len) noexcept {
        host_kv_synced_len_.store(bb_len, std::memory_order_release);
    }
    void mark_mtp_host_kv_synced(uint32_t mtp_len) noexcept {
        host_kv_mtp_synced_len_.store(mtp_len, std::memory_order_release);
    }
    // Dual-domain setter reserved for full-session resets and checkpoint restores.
    void mark_host_kv_synced(uint32_t bb_len, uint32_t mtp_len) noexcept {
        host_kv_synced_len_.store(bb_len, std::memory_order_release);
        host_kv_mtp_synced_len_.store(mtp_len, std::memory_order_release);
    }
    // Monotonic atomic completion for background host-KV backfill (never rewinds main-thread progress!)
    void complete_host_kv_backfill(uint32_t bb_len, uint32_t mtp_len) noexcept {
        uint32_t cur = host_kv_synced_len_.load(std::memory_order_acquire);
        while (cur < bb_len &&
               !host_kv_synced_len_.compare_exchange_weak(
                   cur, bb_len, std::memory_order_release, std::memory_order_acquire)) {}
        uint32_t cur_m = host_kv_mtp_synced_len_.load(std::memory_order_acquire);
        while (cur_m < mtp_len &&
               !host_kv_mtp_synced_len_.compare_exchange_weak(
                   cur_m, mtp_len, std::memory_order_release, std::memory_order_acquire)) {}
    }
    void set_host_kv_backfill_barrier(HostKvFlushFn fn, void* ctx) noexcept {
        host_kv_flush_fn_ = fn;
        host_kv_flush_ctx_ = ctx;
    }
    void clear_host_kv_backfill_barrier() noexcept {
        host_kv_flush_fn_ = nullptr;
        host_kv_flush_ctx_ = nullptr;
    }
    void flush_host_kv_backfill() const noexcept {
        HostKvFlushFn fn = host_kv_flush_fn_;
        void* ctx = host_kv_flush_ctx_;
        if (fn != nullptr) {
            fn(ctx);
        }
    }

private:
    StateManagerConfig cfg_{};
    StateMemoryBudget budget_{};
    bool initialized_ = false;
    uint32_t num_qsa_layers_ = kNumTotalQsaLayers;

    uint32_t seq_len_ = 0;
    uint32_t mtp_kv_len_ = 0;
    uint32_t gdn_replay_pending_ = 0;

    bool checkpoint_valid_ = false;
    uint32_t checkpoint_pos_ = 0;
    uint32_t checkpoint_mtp_kv_len_ = 0;
    uint32_t checkpoint_replay_pending_ = 0;

    VramArena vram_arena_;
    HugePageArena host_huge_kv_;
    PinnedHostArena host_pinned_kv_;

    float* d_gdn_s_ = nullptr;
    float* d_gdn_s_ckpt_ = nullptr;
    float* d_gdn_replay_ = nullptr;
    float* d_gdn_conv_ = nullptr;
    float* d_gdn_conv_ckpt_ = nullptr;
    float* d_ple_conv_ = nullptr;
    float* d_ple_conv_ckpt_ = nullptr;

    uint8_t* d_qsa_k_ = nullptr;
    uint8_t* d_qsa_v_ = nullptr;
    fp16_t* d_qsa_idx_pool_ = nullptr;
    fp16_t* d_qsa_idx_tail_ = nullptr;
    fp16_t* d_qsa_idx_tail_ckpt_ = nullptr;

    uint8_t* h_kv_k_ = nullptr;
    uint8_t* h_kv_v_ = nullptr;
    std::atomic<uint32_t> host_kv_synced_len_{0};
    std::atomic<uint32_t> host_kv_mtp_synced_len_{0};
    mutable HostKvFlushFn host_kv_flush_fn_ = nullptr;
    mutable void* host_kv_flush_ctx_ = nullptr;

    std::vector<int32_t> token_history_;
    std::vector<MtpPendingRefresh> mtp_pending_;
};

}  // namespace xcal
