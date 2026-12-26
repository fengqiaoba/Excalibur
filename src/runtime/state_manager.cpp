#include "xcal/state_manager.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

#include "xcal/pack_format.hpp"

namespace xcal {

namespace {

inline constexpr std::size_t kGdnMatrixElemsPerLayer =
    static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim;  // 524,288 floats = 2 MiB

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

StateManagerConfig normalize_cfg(StateManagerConfig c) noexcept {
    if (c.tier == ContextTier::kTier32K) {
        c.max_seq_len = 32768U;
        c.vram_kv_window = 32768U;
    } else if (c.tier == ContextTier::kTier512K) {
        c.max_seq_len = kTargetMaxContext;  // 524,288
        c.vram_kv_window = 32768U;
    }
    return c;
}

#if defined(__HIPCC__)
// Single-launch strided tail cleaner across all 11 QSA layers (ScratchSize == 0):
// Zeroes rejected KV slots `[kv_clear_beg, kv_clear_end)` and invalidated 4-token
// pooled Lightning Indexer blocks `[pool_clear_beg, pool_clear_end)` in parallel.
__global__ __launch_bounds__(256, 4) void k_clear_qsa_rejected_tail_u32(
    uint32_t* __restrict__ d_k_u32,
    uint32_t* __restrict__ d_v_u32,
    uint32_t kv_words_per_tok,
    uint32_t kv_window_tokens,
    uint32_t kv_clear_beg,
    uint32_t kv_clear_count,
    uint32_t* __restrict__ d_pool_u32,
    uint32_t max_pool_blocks,
    uint32_t pool_clear_beg,
    uint32_t pool_clear_count) {
#if defined(__HIP_DEVICE_COMPILE__)
    // 256 uint32_t per token (FP16) or 136 uint32_t per token (Q8_0); 64 uint32_t per pooled block
    constexpr uint32_t kPoolWordsPerBlk = (kIndexerDim * sizeof(fp16_t)) / sizeof(uint32_t); // 64

    const uint32_t qsa_slot = blockIdx.y;
    const uint32_t item = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (item < kv_clear_count && tid < kv_words_per_tok) {
        const uint32_t tok_slot = (kv_clear_beg + item) % kv_window_tokens;
        const std::size_t off =
            (static_cast<std::size_t>(qsa_slot) * kv_window_tokens + tok_slot) * kv_words_per_tok + tid;
        d_k_u32[off] = 0U;
        d_v_u32[off] = 0U;
    }
    if (item < pool_clear_count && tid < kPoolWordsPerBlk) {
        const uint32_t blk_idx = pool_clear_beg + item;
        if (blk_idx < max_pool_blocks) {
            const std::size_t off =
                (static_cast<std::size_t>(qsa_slot) * max_pool_blocks + blk_idx) * kPoolWordsPerBlk +
                tid;
            d_pool_u32[off] = 0U;
        }
    }
#else
    (void)d_k_u32;
    (void)d_v_u32;
    (void)kv_words_per_tok;
    (void)kv_window_tokens;
    (void)kv_clear_beg;
    (void)kv_clear_count;
    (void)d_pool_u32;
    (void)max_pool_blocks;
    (void)pool_clear_beg;
    (void)pool_clear_count;
#endif
}
#endif  // defined(__HIPCC__)

uint64_t compute_snapshot_crc(const StateSnapshot& s) noexcept {
    uint64_t crc = 0;
    crc = crc64_ecma(&s.seq_len, sizeof(s.seq_len), crc);
    crc = crc64_ecma(&s.mtp_kv_len, sizeof(s.mtp_kv_len), crc);
    crc = crc64_ecma(&s.num_qsa_layers, sizeof(s.num_qsa_layers), crc);
    crc = crc64_ecma(&s.gdn_conv_channels, sizeof(s.gdn_conv_channels), crc);
    crc = crc64_ecma(&s.ple_conv_channels, sizeof(s.ple_conv_channels), crc);
    const uint32_t kv_p = static_cast<uint32_t>(s.kv_precision);
    crc = crc64_ecma(&kv_p, sizeof(kv_p), crc);
    if (!s.token_history.empty()) {
        crc = crc64_ecma(s.token_history.data(), s.token_history.size() * sizeof(int32_t), crc);
    }
    if (!s.gdn_s.empty()) {
        crc = crc64_ecma(s.gdn_s.data(), s.gdn_s.size() * sizeof(float), crc);
    }
    if (!s.gdn_conv_ring.empty()) {
        crc = crc64_ecma(s.gdn_conv_ring.data(), s.gdn_conv_ring.size() * sizeof(float), crc);
    }
    if (!s.ple_conv_ring.empty()) {
        crc = crc64_ecma(s.ple_conv_ring.data(), s.ple_conv_ring.size() * sizeof(float), crc);
    }
    if (!s.qsa_k_active.empty()) {
        crc = crc64_ecma(s.qsa_k_active.data(), s.qsa_k_active.size(), crc);
    }
    if (!s.qsa_v_active.empty()) {
        crc = crc64_ecma(s.qsa_v_active.data(), s.qsa_v_active.size(), crc);
    }
    if (!s.qsa_k_pool_active.empty()) {
        crc = crc64_ecma(
            s.qsa_k_pool_active.data(), s.qsa_k_pool_active.size() * sizeof(fp16_t), crc);
    }
    if (!s.qsa_k_tail_active.empty()) {
        crc = crc64_ecma(
            s.qsa_k_tail_active.data(), s.qsa_k_tail_active.size() * sizeof(fp16_t), crc);
    }
    if (!s.mtp_pending.empty()) {
        crc = crc64_ecma(
            s.mtp_pending.data(), s.mtp_pending.size() * sizeof(MtpPendingRefresh), crc);
    }
    return crc;
}

}  // namespace

StateManager::~StateManager() {
    release();
}

StateMemoryBudget StateManager::compute_budget(const StateManagerConfig& raw_cfg) noexcept {
    const StateManagerConfig cfg = normalize_cfg(raw_cfg);
    const uint32_t num_qsa = cfg.include_mtp_layer ? kNumTotalQsaLayers : kNumBackboneQsaLayers;
    const std::size_t max_pool_blocks =
        (static_cast<std::size_t>(cfg.max_seq_len) + kIndexerPoolStride - 1U) / kIndexerPoolStride;

    StateMemoryBudget b{};
    b.gdn_s_committed_bytes =
        align_up(kNumGdnLayers * kGdnMatrixElemsPerLayer * sizeof(float), kGpuSectorAlignBytes);
    b.gdn_conv_ring_bytes = align_up(static_cast<std::size_t>(kNumGdnLayers) *
                                         kConvHistoryRingSlots * cfg.gdn_conv_channels *
                                         sizeof(float),
                                     kGpuSectorAlignBytes);
    b.ple_conv_ring_bytes = align_up(
        static_cast<std::size_t>(kConvHistoryRingSlots) * cfg.ple_conv_channels * sizeof(float),
        kGpuSectorAlignBytes);
    if (cfg.allocate_gdn_replay_stash) {
        b.gdn_replay_stash_bytes = align_up(static_cast<std::size_t>(kNumGdnLayers) *
                                                kGdnReplayMaxSlots * kGdnReplayFloatsPerToken *
                                                sizeof(float),
                                            kGpuSectorAlignBytes);
    }

    const std::size_t cell_bytes = xcal::kv_cell_bytes(cfg.kv_precision);
    b.qsa_vram_k_bytes = align_up(
        static_cast<std::size_t>(num_qsa) * cfg.vram_kv_window * cell_bytes,
        kGpuSectorAlignBytes);
    b.qsa_vram_v_bytes = b.qsa_vram_k_bytes;
    b.qsa_indexer_pool_bytes = align_up(
        static_cast<std::size_t>(num_qsa) * max_pool_blocks * kIndexerDim * sizeof(fp16_t),
        kGpuSectorAlignBytes);
    b.qsa_indexer_tail_bytes = align_up(
        static_cast<std::size_t>(num_qsa) * kIndexerTailSlots * kIndexerDim * sizeof(fp16_t),
        kGpuSectorAlignBytes);

    if (cfg.allocate_gdn_s_checkpoint) {
        b.gdn_s_checkpoint_bytes = b.gdn_s_committed_bytes + b.gdn_conv_ring_bytes +
                                   b.ple_conv_ring_bytes + b.qsa_indexer_tail_bytes;
    }

    b.total_vram_bytes = b.total_gdn_vram_bytes() + b.total_qsa_vram_bytes();
    if (cfg.allocate_host_kv_backing) {
        const std::size_t one_plane = align_up(
            static_cast<std::size_t>(num_qsa) * cfg.max_seq_len * cell_bytes,
            kGpuSectorAlignBytes);
        b.host_kv_backing_bytes = 2ULL * one_plane;
    }
    return b;
}

bool StateManager::init(const StateManagerConfig& raw_cfg, std::string* err_out) {
    release();
    cfg_ = normalize_cfg(raw_cfg);
    if (cfg_.max_seq_len == 0 || cfg_.vram_kv_window == 0 ||
        cfg_.vram_kv_window > cfg_.max_seq_len || cfg_.gdn_conv_channels == 0 ||
        cfg_.ple_conv_channels == 0) {
        return set_err(err_out, "Invalid StateManagerConfig dimensions");
    }

    num_qsa_layers_ = cfg_.include_mtp_layer ? kNumTotalQsaLayers : kNumBackboneQsaLayers;
    budget_ = compute_budget(cfg_);

    if (!vram_arena_.init(budget_.total_vram_bytes + kPageSize4KiB,
                          VramAllocMode::kDeviceFast,
                          cfg_.vram_safety_margin_bytes)) {
        return set_err(err_out, "Failed to allocate VRAM arena for StateManager");
    }

    d_gdn_s_ = static_cast<float*>(
        vram_arena_.suballoc(budget_.gdn_s_committed_bytes, kGpuSectorAlignBytes));
    d_gdn_conv_ = static_cast<float*>(
        vram_arena_.suballoc(budget_.gdn_conv_ring_bytes, kGpuSectorAlignBytes));
    d_ple_conv_ = static_cast<float*>(
        vram_arena_.suballoc(budget_.ple_conv_ring_bytes, kGpuSectorAlignBytes));
    if (cfg_.allocate_gdn_replay_stash) {
        d_gdn_replay_ = static_cast<float*>(
            vram_arena_.suballoc(budget_.gdn_replay_stash_bytes, kGpuSectorAlignBytes));
    }

    d_qsa_k_ = static_cast<uint8_t*>(
        vram_arena_.suballoc(budget_.qsa_vram_k_bytes, kGpuSectorAlignBytes));
    d_qsa_v_ = static_cast<uint8_t*>(
        vram_arena_.suballoc(budget_.qsa_vram_v_bytes, kGpuSectorAlignBytes));
    d_qsa_idx_pool_ = static_cast<fp16_t*>(
        vram_arena_.suballoc(budget_.qsa_indexer_pool_bytes, kGpuSectorAlignBytes));
    d_qsa_idx_tail_ = static_cast<fp16_t*>(
        vram_arena_.suballoc(budget_.qsa_indexer_tail_bytes, kGpuSectorAlignBytes));

    if (cfg_.allocate_gdn_s_checkpoint) {
        d_gdn_s_ckpt_ = static_cast<float*>(
            vram_arena_.suballoc(budget_.gdn_s_committed_bytes, kGpuSectorAlignBytes));
        d_gdn_conv_ckpt_ = static_cast<float*>(
            vram_arena_.suballoc(budget_.gdn_conv_ring_bytes, kGpuSectorAlignBytes));
        d_ple_conv_ckpt_ = static_cast<float*>(
            vram_arena_.suballoc(budget_.ple_conv_ring_bytes, kGpuSectorAlignBytes));
        d_qsa_idx_tail_ckpt_ = static_cast<fp16_t*>(
            vram_arena_.suballoc(budget_.qsa_indexer_tail_bytes, kGpuSectorAlignBytes));
        if (!d_gdn_s_ckpt_ || !d_gdn_conv_ckpt_ || !d_ple_conv_ckpt_ || !d_qsa_idx_tail_ckpt_) {
            release();
            return set_err(err_out, "Failed to suballoc checkpoint buffers in StateManager");
        }
    }

    if (!d_gdn_s_ || !d_gdn_conv_ || !d_ple_conv_ || !d_qsa_k_ || !d_qsa_v_ ||
        !d_qsa_idx_pool_ || !d_qsa_idx_tail_) {
        release();
        return set_err(err_out, "Failed to suballoc primary VRAM buffers in StateManager");
    }

    if (cfg_.allocate_host_kv_backing) {
        const std::size_t plane_bytes = budget_.host_kv_backing_bytes / 2ULL;
        if (cfg_.host_kv_use_pinned) {
            if (!host_pinned_kv_.init(budget_.host_kv_backing_bytes + 4096U,
                                      PinnedMode::kCachedDma)) {
                release();
                return set_err(err_out, "Failed to allocate pinned host KV backing pool");
            }
            void* hk = nullptr;
            void* hv = nullptr;
            if (!host_pinned_kv_.suballoc(plane_bytes, &hk, nullptr, kGpuSectorAlignBytes) ||
                !host_pinned_kv_.suballoc(plane_bytes, &hv, nullptr, kGpuSectorAlignBytes)) {
                release();
                return set_err(err_out, "Failed to suballoc pinned host KV planes");
            }
            h_kv_k_ = static_cast<uint8_t*>(hk);
            h_kv_v_ = static_cast<uint8_t*>(hv);
        } else {
            if (!host_huge_kv_.init(budget_.host_kv_backing_bytes + 4096U,
                                    /*strict_hugetlb=*/false,
                                    /*prefault_pages=*/false)) {
                release();
                return set_err(err_out, "Failed to allocate host hugepage/THP KV backing pool");
            }
            h_kv_k_ = static_cast<uint8_t*>(
                host_huge_kv_.suballoc(plane_bytes, kGpuSectorAlignBytes));
            h_kv_v_ = static_cast<uint8_t*>(
                host_huge_kv_.suballoc(plane_bytes, kGpuSectorAlignBytes));
            if (!h_kv_k_ || !h_kv_v_) {
                release();
                return set_err(err_out, "Failed to suballoc host hugepage KV planes");
            }
        }
    }

    token_history_.reserve(std::min<uint32_t>(cfg_.max_seq_len, 32768U));
    initialized_ = true;
    if (!reset(nullptr)) {
        release();
        return set_err(err_out, "Failed to zero-initialize StateManager VRAM buffers");
    }
    return true;
}

void StateManager::release() noexcept {
    flush_host_kv_backfill();
    clear_host_kv_backfill_barrier();
    host_pinned_kv_.release();
    host_huge_kv_.release();
    vram_arena_.release();

    initialized_ = false;
    seq_len_ = 0;
    mtp_kv_len_ = 0;
    gdn_replay_pending_ = 0;
    host_kv_synced_len_ = 0;
    host_kv_mtp_synced_len_ = 0;
    checkpoint_valid_ = false;
    checkpoint_pos_ = 0;
    checkpoint_mtp_kv_len_ = 0;
    checkpoint_replay_pending_ = 0;

    d_gdn_s_ = nullptr;
    d_gdn_s_ckpt_ = nullptr;
    d_gdn_replay_ = nullptr;
    d_gdn_conv_ = nullptr;
    d_gdn_conv_ckpt_ = nullptr;
    d_ple_conv_ = nullptr;
    d_ple_conv_ckpt_ = nullptr;
    d_qsa_k_ = nullptr;
    d_qsa_v_ = nullptr;
    d_qsa_idx_pool_ = nullptr;
    d_qsa_idx_tail_ = nullptr;
    d_qsa_idx_tail_ckpt_ = nullptr;
    h_kv_k_ = nullptr;
    h_kv_v_ = nullptr;

    token_history_.clear();
    mtp_pending_.clear();
    budget_ = StateMemoryBudget{};
}

bool StateManager::reset(hipStream_t stream) noexcept {
    if (!initialized_) {
        return false;
    }
    flush_host_kv_backfill();
    if (hipMemsetAsync(vram_arena_.device_base(), 0, vram_arena_.used(), stream) != hipSuccess) {
        return false;
    }
    if (stream == nullptr) {
        if (hipDeviceSynchronize() != hipSuccess) {
            return false;
        }
    }
    // Host KV backing (11 GiB for Tier-512K) is always written at [pos_start, pos_end) before read;
    // avoid single-thread 11 GiB memset (~1,100 ms) on every cold session reset.

    seq_len_ = 0;
    mtp_kv_len_ = 0;
    gdn_replay_pending_ = 0;
    host_kv_synced_len_ = 0;
    host_kv_mtp_synced_len_ = 0;
    checkpoint_valid_ = false;
    checkpoint_pos_ = 0;
    checkpoint_mtp_kv_len_ = 0;
    checkpoint_replay_pending_ = 0;
    token_history_.clear();
    mtp_pending_.clear();
    return true;
}

bool StateManager::capture_rollback_checkpoint(hipStream_t stream) noexcept {
    if (!initialized_ || !cfg_.allocate_gdn_s_checkpoint) {
        return false;
    }
    if (hipMemcpyAsync(d_gdn_s_ckpt_, d_gdn_s_, budget_.gdn_s_committed_bytes,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_gdn_conv_ckpt_, d_gdn_conv_, budget_.gdn_conv_ring_bytes,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_ple_conv_ckpt_, d_ple_conv_, budget_.ple_conv_ring_bytes,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_qsa_idx_tail_ckpt_, d_qsa_idx_tail_, budget_.qsa_indexer_tail_bytes,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
    }
    checkpoint_valid_ = true;
    checkpoint_pos_ = seq_len_;
    checkpoint_mtp_kv_len_ = mtp_kv_len_;
    checkpoint_replay_pending_ = gdn_replay_pending_;
    return true;
}

bool StateManager::advance(uint32_t n_tokens,
                           const int32_t* token_ids,
                           uint32_t gdn_replay_added) noexcept {
    if (!initialized_) {
        return false;
    }
    if (n_tokens == 0) {
        return true;
    }
    if (seq_len_ + n_tokens > cfg_.max_seq_len) {
        return false;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        token_history_.push_back((token_ids != nullptr) ? token_ids[i] : 0);
    }
    seq_len_ += n_tokens;
    gdn_replay_pending_ += gdn_replay_added;
    return true;
}

bool StateManager::rollback_to(uint32_t target_pos,
                               bool clean_rejected_vram_tail,
                               hipStream_t stream) noexcept {
    if (!initialized_ || target_pos > seq_len_) {
        return false;
    }
    if (target_pos == seq_len_) {
        return true;
    }

    // Unconditionally drain any deferred host KV backfill before rolling back state or touching host_kv!
    flush_host_kv_backfill();

    const uint32_t old_pos = seq_len_;
    const uint32_t rejected = old_pos - target_pos;

    // 1. Restore exact pre-speculative GDN S & conv ring checkpoint FIRST (before mutating metadata)
    const bool restored_ckpt =
        (checkpoint_valid_ && checkpoint_pos_ == target_pos && cfg_.allocate_gdn_s_checkpoint);
    if (restored_ckpt) {
        if (hipMemcpyAsync(d_gdn_s_, d_gdn_s_ckpt_, budget_.gdn_s_committed_bytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_gdn_conv_, d_gdn_conv_ckpt_, budget_.gdn_conv_ring_bytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_ple_conv_, d_ple_conv_ckpt_, budget_.ple_conv_ring_bytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_qsa_idx_tail_, d_qsa_idx_tail_ckpt_, budget_.qsa_indexer_tail_bytes,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            return false;
        }
    }

    // 3. Clean rejected QSA KV & invalidated 4-token pooled indexer blocks across all 11 layers.
    //    CRITICAL (>32K ring safety): when rolling back positions >= vram_kv_window, ring slots
    //    `(pos) % vram_kv_window` belong to live historical positions `pos - vram_kv_window`!
    //    Zeroing them would destroy live KV inside the 32K VRAM ring; restore them from host_kv instead.
    if (clean_rejected_vram_tail) {
        const uint32_t win = cfg_.vram_kv_window;
        const uint32_t kv_clear_count = std::min(rejected, win);
        const bool has_host_kv = (h_kv_k_ != nullptr && h_kv_v_ != nullptr);
        const uint32_t kv_zero_count =
            (!has_host_kv) ? kv_clear_count
                           : ((target_pos < win) ? std::min(kv_clear_count, win - target_pos) : 0U);
        const uint32_t pool_old = old_pos / kIndexerPoolStride;
        const uint32_t pool_new = target_pos / kIndexerPoolStride;
        const uint32_t pool_clear_count = (pool_old > pool_new) ? (pool_old - pool_new) : 0U;
        const uint32_t max_pool_blocks =
            (cfg_.max_seq_len + kIndexerPoolStride - 1U) / kIndexerPoolStride;

        const std::size_t cell_bytes = kv_cell_bytes();
#if defined(__HIPCC__)
        const uint32_t kv_words_per_tok = static_cast<uint32_t>(cell_bytes / sizeof(uint32_t));
        const uint32_t grid_x = std::max(kv_zero_count, pool_clear_count);
        if (grid_x > 0U) {
            k_clear_qsa_rejected_tail_u32<<<dim3(grid_x, num_qsa_layers_), dim3(256), 0, stream>>>(
                reinterpret_cast<uint32_t*>(d_qsa_k_),
                reinterpret_cast<uint32_t*>(d_qsa_v_),
                kv_words_per_tok,
                win,
                target_pos,
                kv_zero_count,
                reinterpret_cast<uint32_t*>(d_qsa_idx_pool_),
                max_pool_blocks,
                pool_new,
                pool_clear_count);
            if (hipGetLastError() != hipSuccess) {
                return false;
            }
        }
#else
        for (uint32_t q = 0; q < num_qsa_layers_; ++q) {
            for (uint32_t i = 0; i < kv_zero_count; ++i) {
                const uint32_t s = (target_pos + i) % win;
                (void)hipMemsetAsync(qsa_vram_k_raw_by_slot(q, s), 0, cell_bytes, stream);
                (void)hipMemsetAsync(qsa_vram_v_raw_by_slot(q, s), 0, cell_bytes, stream);
            }
            if (pool_clear_count > 0U) {
                (void)hipMemsetAsync(qsa_indexer_pool_by_slot(q, pool_new),
                                     0,
                                     pool_clear_count * kIndexerDim * sizeof(fp16_t),
                                     stream);
            }
        }
#endif
        if (has_host_kv && kv_clear_count > kv_zero_count) {
            flush_host_kv_backfill();
            const uint32_t restore_beg = target_pos + kv_zero_count;
            const uint32_t restore_cnt = kv_clear_count - kv_zero_count;
            for (uint32_t q = 0; q < num_qsa_layers_; ++q) {
                uint32_t done = 0U;
                while (done < restore_cnt) {
                    const uint32_t p_rej = restore_beg + done;
                    const uint32_t p_hist = p_rej - win;
                    const uint32_t slot = p_rej % win;
                    const uint32_t span = std::min<uint32_t>(restore_cnt - done, win - slot);
                    const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
                    if (hipMemcpyAsync(qsa_vram_k_by_slot(q, slot),
                                       host_kv_k_by_slot(q, p_hist),
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                        hipMemcpyAsync(qsa_vram_v_by_slot(q, slot),
                                       host_kv_v_by_slot(q, p_hist),
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return false;
                    }
                    done += span;
                }
            }
        }
    }

    // Commit host metadata only after all HIP rollback operations succeeded
    token_history_.resize(target_pos);
    if (restored_ckpt) {
        mtp_kv_len_ = checkpoint_mtp_kv_len_;
        gdn_replay_pending_ = checkpoint_replay_pending_;
    } else {
        gdn_replay_pending_ =
            (gdn_replay_pending_ >= rejected) ? (gdn_replay_pending_ - rejected) : 0U;
        if (mtp_kv_len_ > target_pos) {
            mtp_kv_len_ = target_pos;
        }
    }
    while (!mtp_pending_.empty() && mtp_pending_.back().pos >= target_pos) {
        mtp_pending_.pop_back();
    }
    if (checkpoint_valid_ && target_pos < checkpoint_pos_) {
        checkpoint_valid_ = false;
    }
    seq_len_ = target_pos;
    if (host_kv_synced_len() > target_pos || host_kv_mtp_synced_len() > mtp_kv_len_) {
        mark_host_kv_synced(std::min(host_kv_synced_len(), target_pos),
                            std::min(host_kv_mtp_synced_len(), mtp_kv_len_));
    }
    return true;
}

bool StateManager::spill_kv_range_to_host(uint32_t qsa_slot,
                                          uint32_t start_pos,
                                          uint32_t n_tokens,
                                          hipStream_t stream) noexcept {
    if (!initialized_ || h_kv_k_ == nullptr || qsa_slot >= num_qsa_layers_ ||
        start_pos + n_tokens > cfg_.max_seq_len) {
        return false;
    }
    flush_host_kv_backfill();
    const std::size_t cell_bytes = kv_cell_bytes();
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t pos = start_pos + t;
        const uint32_t vslot = pos % cfg_.vram_kv_window;
        if (hipMemcpyAsync(host_kv_k_raw_by_slot(qsa_slot, pos),
                           qsa_vram_k_raw_by_slot(qsa_slot, vslot),
                           cell_bytes,
                           hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipMemcpyAsync(host_kv_v_raw_by_slot(qsa_slot, pos),
                           qsa_vram_v_raw_by_slot(qsa_slot, vslot),
                           cell_bytes,
                           hipMemcpyDeviceToHost,
                           stream) != hipSuccess) {
            return false;
        }
    }
    return true;
}

bool StateManager::stage_kv_range_to_vram(uint32_t qsa_slot,
                                          uint32_t host_start_pos,
                                          uint32_t vram_dst_slot,
                                          uint32_t n_tokens,
                                          hipStream_t stream) noexcept {
    if (!initialized_ || h_kv_k_ == nullptr || qsa_slot >= num_qsa_layers_ ||
        host_start_pos + n_tokens > cfg_.max_seq_len ||
        vram_dst_slot + n_tokens > cfg_.vram_kv_window) {
        return false;
    }
    flush_host_kv_backfill();
    const std::size_t bytes = static_cast<std::size_t>(n_tokens) * kv_cell_bytes();
    return hipMemcpyAsync(qsa_vram_k_raw_by_slot(qsa_slot, vram_dst_slot),
                          host_kv_k_raw_by_slot(qsa_slot, host_start_pos),
                          bytes,
                          hipMemcpyHostToDevice,
                          stream) == hipSuccess &&
           hipMemcpyAsync(qsa_vram_v_raw_by_slot(qsa_slot, vram_dst_slot),
                          host_kv_v_raw_by_slot(qsa_slot, host_start_pos),
                          bytes,
                          hipMemcpyHostToDevice,
                          stream) == hipSuccess;
}

bool StateManager::export_snapshot(StateSnapshot* out_snap, hipStream_t stream) const {
    if (!initialized_ || out_snap == nullptr) {
        return false;
    }
    flush_host_kv_backfill();
    StateSnapshot s{};
    s.seq_len = seq_len_;
    s.mtp_kv_len = mtp_kv_len_;
    s.num_qsa_layers = num_qsa_layers_;
    s.gdn_conv_channels = cfg_.gdn_conv_channels;
    s.ple_conv_channels = cfg_.ple_conv_channels;
    s.kv_precision = cfg_.kv_precision;
    s.token_history = token_history_;
    s.mtp_pending = mtp_pending_;

    s.gdn_s.resize(kNumGdnLayers * kGdnMatrixElemsPerLayer);
    s.gdn_conv_ring.resize(
        static_cast<std::size_t>(kNumGdnLayers) * kConvHistoryRingSlots * cfg_.gdn_conv_channels);
    s.ple_conv_ring.resize(
        static_cast<std::size_t>(kConvHistoryRingSlots) * cfg_.ple_conv_channels);

    if (hipMemcpyAsync(s.gdn_s.data(), d_gdn_s_, s.gdn_s.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(s.gdn_conv_ring.data(), d_gdn_conv_, s.gdn_conv_ring.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(s.ple_conv_ring.data(), d_ple_conv_, s.ple_conv_ring.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
        return false;
    }

    const uint32_t active_kv = std::min(seq_len_, cfg_.vram_kv_window);
    const uint32_t active_pool = pooled_indexer_blocks();
    const uint32_t active_tail = tail_indexer_tokens();
    const std::size_t cell_bytes = kv_cell_bytes();

    s.qsa_k_active.resize(static_cast<std::size_t>(num_qsa_layers_) * active_kv * cell_bytes);
    s.qsa_v_active.resize(static_cast<std::size_t>(num_qsa_layers_) * active_kv * cell_bytes);
    s.qsa_k_pool_active.resize(
        static_cast<std::size_t>(num_qsa_layers_) * active_pool * kIndexerDim);
    s.qsa_k_tail_active.resize(
        static_cast<std::size_t>(num_qsa_layers_) * active_tail * kIndexerDim);

    for (uint32_t q = 0; q < num_qsa_layers_; ++q) {
        if (active_kv > 0U) {
            const std::size_t kv_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
            if (hipMemcpyAsync(s.qsa_k_active.data() + q * kv_bytes,
                               qsa_vram_k_raw_by_slot(q, 0),
                               kv_bytes,
                               hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipMemcpyAsync(s.qsa_v_active.data() + q * kv_bytes,
                               qsa_vram_v_raw_by_slot(q, 0),
                               kv_bytes,
                               hipMemcpyDeviceToHost,
                               stream) != hipSuccess) {
                return false;
            }
        }
        if (active_pool > 0U) {
            const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
            if (hipMemcpyAsync(s.qsa_k_pool_active.data() + q * p_elems,
                               qsa_indexer_pool_by_slot(q, 0),
                               p_elems * sizeof(fp16_t),
                               hipMemcpyDeviceToHost,
                               stream) != hipSuccess) {
                return false;
            }
        }
        if (active_tail > 0U) {
            const std::size_t t_elems = static_cast<std::size_t>(active_tail) * kIndexerDim;
            if (hipMemcpyAsync(s.qsa_k_tail_active.data() + q * t_elems,
                               qsa_indexer_tail_by_slot(q, 0),
                               t_elems * sizeof(fp16_t),
                               hipMemcpyDeviceToHost,
                               stream) != hipSuccess) {
                return false;
            }
        }
    }

    if (stream != nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
    } else {
        if (hipDeviceSynchronize() != hipSuccess) return false;
    }

    s.payload_crc64 = compute_snapshot_crc(s);
    *out_snap = std::move(s);
    return true;
}

bool StateManager::import_snapshot(const StateSnapshot& snap, hipStream_t stream) {
    if (!initialized_ || snap.magic != 0x5843414C53544154ULL || snap.format_version != 2U ||
        snap.seq_len > cfg_.max_seq_len || snap.mtp_kv_len > snap.seq_len ||
        snap.num_qsa_layers != num_qsa_layers_ ||
        snap.gdn_conv_channels != cfg_.gdn_conv_channels ||
        snap.ple_conv_channels != cfg_.ple_conv_channels ||
        snap.kv_precision != cfg_.kv_precision) {
        return false;
    }
    const uint32_t active_kv = std::min(snap.seq_len, cfg_.vram_kv_window);
    const uint32_t active_pool = snap.seq_len / kIndexerPoolStride;
    const uint32_t active_tail = snap.seq_len % kIndexerPoolStride;
    const std::size_t cell_bytes = kv_cell_bytes();
    const std::size_t exp_gdn_s = kNumGdnLayers * kGdnMatrixElemsPerLayer;
    const std::size_t exp_gdn_conv =
        static_cast<std::size_t>(kNumGdnLayers) * kConvHistoryRingSlots * cfg_.gdn_conv_channels;
    const std::size_t exp_ple_conv =
        static_cast<std::size_t>(kConvHistoryRingSlots) * cfg_.ple_conv_channels;
    const std::size_t exp_kv = static_cast<std::size_t>(num_qsa_layers_) * active_kv * cell_bytes;
    const std::size_t exp_pool =
        static_cast<std::size_t>(num_qsa_layers_) * active_pool * kIndexerDim;
    const std::size_t exp_tail =
        static_cast<std::size_t>(num_qsa_layers_) * active_tail * kIndexerDim;
    if (snap.token_history.size() != snap.seq_len ||
        snap.mtp_pending.size() > snap.seq_len ||
        snap.gdn_s.size() != exp_gdn_s ||
        snap.gdn_conv_ring.size() != exp_gdn_conv ||
        snap.ple_conv_ring.size() != exp_ple_conv ||
        snap.qsa_k_active.size() != exp_kv ||
        snap.qsa_v_active.size() != exp_kv ||
        snap.qsa_k_pool_active.size() != exp_pool ||
        snap.qsa_k_tail_active.size() != exp_tail) {
        return false;
    }
    if (compute_snapshot_crc(snap) != snap.payload_crc64) {
        return false;
    }
    if (!reset(stream)) {
        return false;
    }

    if (hipMemcpyAsync(d_gdn_s_, snap.gdn_s.data(), snap.gdn_s.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_gdn_conv_, snap.gdn_conv_ring.data(),
                       snap.gdn_conv_ring.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_ple_conv_, snap.ple_conv_ring.data(),
                       snap.ple_conv_ring.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }


    for (uint32_t q = 0; q < num_qsa_layers_; ++q) {
        if (active_kv > 0U) {
            const std::size_t kv_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
            if (hipMemcpyAsync(qsa_vram_k_raw_by_slot(q, 0),
                               snap.qsa_k_active.data() + q * kv_bytes,
                               kv_bytes,
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipMemcpyAsync(qsa_vram_v_raw_by_slot(q, 0),
                               snap.qsa_v_active.data() + q * kv_bytes,
                               kv_bytes,
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return false;
            }
        }
        if (active_pool > 0U) {
            const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
            if (hipMemcpyAsync(qsa_indexer_pool_by_slot(q, 0),
                               snap.qsa_k_pool_active.data() + q * p_elems,
                               p_elems * sizeof(fp16_t),
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return false;
            }
        }
        if (active_tail > 0U) {
            const std::size_t t_elems = static_cast<std::size_t>(active_tail) * kIndexerDim;
            if (hipMemcpyAsync(qsa_indexer_tail_by_slot(q, 0),
                               snap.qsa_k_tail_active.data() + q * t_elems,
                               t_elems * sizeof(fp16_t),
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return false;
            }
        }
    }

    if (snap.seq_len <= cfg_.vram_kv_window && active_kv > 0U &&
        h_kv_k_ != nullptr && h_kv_v_ != nullptr) {
        const std::size_t layer_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
        for (uint32_t q = 0; q < num_qsa_layers_; ++q) {
            const uint32_t valid_len =
                (q < kNumBackboneQsaLayers) ? active_kv : std::min(active_kv, snap.mtp_kv_len);
            if (valid_len > 0U) {
                const std::size_t copy_bytes = static_cast<std::size_t>(valid_len) * cell_bytes;
                std::memcpy(host_kv_k_raw_by_slot(q, 0),
                            snap.qsa_k_active.data() + q * layer_bytes,
                            copy_bytes);
                std::memcpy(host_kv_v_raw_by_slot(q, 0),
                            snap.qsa_v_active.data() + q * layer_bytes,
                            copy_bytes);
            }
            if (valid_len < active_kv) {
                const std::size_t zero_bytes =
                    static_cast<std::size_t>(active_kv - valid_len) * cell_bytes;
                std::memset(host_kv_k_raw_by_slot(q, valid_len), 0, zero_bytes);
                std::memset(host_kv_v_raw_by_slot(q, valid_len), 0, zero_bytes);
            }
        }
        mark_host_kv_synced(snap.seq_len, std::min(snap.seq_len, snap.mtp_kv_len));
    } else if (snap.seq_len > cfg_.vram_kv_window) {
        mark_host_kv_synced(0U, 0U);
    }

    if (stream != nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
    } else {
        if (hipDeviceSynchronize() != hipSuccess) return false;
    }

    seq_len_ = snap.seq_len;
    mtp_kv_len_ = snap.mtp_kv_len;
    token_history_ = snap.token_history;
    mtp_pending_ = snap.mtp_pending;
    return true;
}

bool StateManager::save_snapshot_to_file(const StateSnapshot& snap,
                                         const std::string& path,
                                         std::string* err_out) {
    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        return set_err(err_out, "Failed to open temporary snapshot path: " + tmp_path);
    }

    auto write_vec = [&](const auto& vec) {
        const uint64_t count = vec.size();
        f.write(reinterpret_cast<const char*>(&count), sizeof(count));
        if (count > 0) {
            f.write(reinterpret_cast<const char*>(vec.data()),
                    static_cast<std::streamsize>(count * sizeof(vec[0])));
        }
    };

    f.write(reinterpret_cast<const char*>(&snap.magic), sizeof(snap.magic));
    f.write(reinterpret_cast<const char*>(&snap.format_version), sizeof(snap.format_version));
    f.write(reinterpret_cast<const char*>(&snap.seq_len), sizeof(snap.seq_len));
    f.write(reinterpret_cast<const char*>(&snap.mtp_kv_len), sizeof(snap.mtp_kv_len));
    f.write(reinterpret_cast<const char*>(&snap.num_qsa_layers), sizeof(snap.num_qsa_layers));
    f.write(reinterpret_cast<const char*>(&snap.gdn_conv_channels), sizeof(snap.gdn_conv_channels));
    f.write(reinterpret_cast<const char*>(&snap.ple_conv_channels), sizeof(snap.ple_conv_channels));
    const uint32_t kv_p = static_cast<uint32_t>(snap.kv_precision);
    f.write(reinterpret_cast<const char*>(&kv_p), sizeof(kv_p));
    f.write(reinterpret_cast<const char*>(&snap.payload_crc64), sizeof(snap.payload_crc64));

    write_vec(snap.token_history);
    write_vec(snap.gdn_s);
    write_vec(snap.gdn_conv_ring);
    write_vec(snap.ple_conv_ring);
    write_vec(snap.qsa_k_active);
    write_vec(snap.qsa_v_active);
    write_vec(snap.qsa_k_pool_active);
    write_vec(snap.qsa_k_tail_active);
    write_vec(snap.mtp_pending);
    f.close();
    if (!f) {
        (void)std::remove(tmp_path.c_str());
        return set_err(err_out, "Failed writing StateSnapshot to " + tmp_path);
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        (void)std::remove(tmp_path.c_str());
        return set_err(err_out, "Atomic rename failed for StateSnapshot -> " + path);
    }
    return true;
}

bool StateManager::load_snapshot_from_file(const std::string& path,
                                           StateSnapshot* out_snap,
                                           std::string* err_out) {
    if (out_snap == nullptr) {
        return set_err(err_out, "Null out_snap");
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } guard{::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC)};
    if (guard.fd < 0) {
        return set_err(err_out, "Failed to open StateSnapshot: " + path);
    }

    struct stat st{};
    if (::fstat(guard.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return set_err(err_out, "Invalid or non-regular StateSnapshot file: " + path);
    }
    constexpr uint64_t kHeaderBytes =
        sizeof(uint64_t) * 2ULL + sizeof(uint32_t) * 7ULL;
    uint64_t remaining = static_cast<uint64_t>(st.st_size);
    if (remaining < kHeaderBytes) {
        return set_err(err_out, "Truncated StateSnapshot header: " + path);
    }

    auto read_exact = [&](void* dst, std::size_t n) -> bool {
        auto* p = static_cast<uint8_t*>(dst);
        std::size_t done = 0U;
        while (done < n) {
            const ssize_t r = ::read(guard.fd, p + done, n - done);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) {
                return false;
            }
            done += static_cast<std::size_t>(r);
        }
        return true;
    };

    StateSnapshot s{};
    uint32_t kv_p = 0;
    const bool hdr_ok =
        read_exact(&s.magic, sizeof(s.magic)) &&
        read_exact(&s.format_version, sizeof(s.format_version)) &&
        read_exact(&s.seq_len, sizeof(s.seq_len)) &&
        read_exact(&s.mtp_kv_len, sizeof(s.mtp_kv_len)) &&
        read_exact(&s.num_qsa_layers, sizeof(s.num_qsa_layers)) &&
        read_exact(&s.gdn_conv_channels, sizeof(s.gdn_conv_channels)) &&
        read_exact(&s.ple_conv_channels, sizeof(s.ple_conv_channels)) &&
        read_exact(&kv_p, sizeof(kv_p)) &&
        read_exact(&s.payload_crc64, sizeof(s.payload_crc64));
    remaining -= kHeaderBytes;

    if (!hdr_ok || s.magic != 0x5843414C53544154ULL || s.format_version != 2U || kv_p > 1U ||
        s.seq_len > kTargetMaxContext || s.mtp_kv_len > s.seq_len ||
        s.num_qsa_layers == 0U || s.num_qsa_layers > 16U ||
        s.gdn_conv_channels == 0U || s.gdn_conv_channels > kGdnConvChannels * 4U ||
        s.ple_conv_channels == 0U || s.ple_conv_channels > kHcTotalWidth * 4U) {
        return set_err(err_out, "Invalid StateSnapshot header fields: " + path);
    }
    s.kv_precision = (kv_p == 1U) ? KvPrecision::kInt8 : KvPrecision::kFp16;

    const uint64_t cell_bytes = ::xcal::kv_cell_bytes(s.kv_precision);
    const uint64_t exp_tokens = s.seq_len;
    const uint64_t exp_gdn_s = static_cast<uint64_t>(kNumGdnLayers) * kGdnMatrixElemsPerLayer;
    const uint64_t exp_gdn_conv =
        static_cast<uint64_t>(kNumGdnLayers) * kConvHistoryRingSlots * s.gdn_conv_channels;
    const uint64_t exp_ple_conv =
        static_cast<uint64_t>(kConvHistoryRingSlots) * s.ple_conv_channels;
    const uint64_t max_qsa_kv =
        static_cast<uint64_t>(s.num_qsa_layers) * s.seq_len * cell_bytes;
    const uint64_t exp_pool =
        static_cast<uint64_t>(s.num_qsa_layers) * (s.seq_len / kIndexerPoolStride) * kIndexerDim;
    const uint64_t exp_tail =
        static_cast<uint64_t>(s.num_qsa_layers) * (s.seq_len % kIndexerPoolStride) * kIndexerDim;
    const uint64_t max_mtp_pending = s.seq_len;

    auto read_vec = [&](auto& vec, uint64_t min_count, uint64_t max_count) -> bool {
        if (remaining < sizeof(uint64_t)) {
            return false;
        }
        uint64_t count = 0;
        if (!read_exact(&count, sizeof(count))) {
            return false;
        }
        remaining -= sizeof(uint64_t);
        constexpr uint64_t kElemSize = sizeof(typename std::decay_t<decltype(vec)>::value_type);
        if (count < min_count || count > max_count || count > remaining / kElemSize) {
            return false;
        }
        const uint64_t bytes = count * kElemSize;
        vec.resize(static_cast<std::size_t>(count));
        if (bytes > 0ULL && !read_exact(vec.data(), static_cast<std::size_t>(bytes))) {
            return false;
        }
        remaining -= bytes;
        return true;
    };

    if (!read_vec(s.token_history, exp_tokens, exp_tokens) ||
        !read_vec(s.gdn_s, exp_gdn_s, exp_gdn_s) ||
        !read_vec(s.gdn_conv_ring, exp_gdn_conv, exp_gdn_conv) ||
        !read_vec(s.ple_conv_ring, exp_ple_conv, exp_ple_conv) ||
        !read_vec(s.qsa_k_active, 0ULL, max_qsa_kv) ||
        !read_vec(s.qsa_v_active, 0ULL, max_qsa_kv) ||
        !read_vec(s.qsa_k_pool_active, exp_pool, exp_pool) ||
        !read_vec(s.qsa_k_tail_active, exp_tail, exp_tail) ||
        !read_vec(s.mtp_pending, 0ULL, max_mtp_pending)) {
        return set_err(err_out, "Corrupt, oversized, or truncated StateSnapshot: " + path);
    }
    uint8_t eof_byte = 0U;
    ssize_t eof_r = 0;
    do {
        eof_r = ::read(guard.fd, &eof_byte, 1U);
    } while (eof_r < 0 && errno == EINTR);
    const std::size_t kv_unit = static_cast<std::size_t>(s.num_qsa_layers) * cell_bytes;
    if (remaining != 0ULL || eof_r != 0 || s.qsa_k_active.size() != s.qsa_v_active.size() ||
        (kv_unit > 0U && (s.qsa_k_active.size() % kv_unit) != 0U)) {
        return set_err(err_out, "Malformed StateSnapshot section size or trailing bytes: " + path);
    }
    if (compute_snapshot_crc(s) != s.payload_crc64) {
        return set_err(err_out, "CRC64 mismatch in StateSnapshot: " + path);
    }
    *out_snap = std::move(s);
    return true;
}

float* StateManager::gdn_state_s_by_slot(uint32_t gdn_slot) noexcept {
    return d_gdn_s_ + static_cast<std::size_t>(gdn_slot) * kGdnMatrixElemsPerLayer;
}

const float* StateManager::gdn_state_s_by_slot(uint32_t gdn_slot) const noexcept {
    return d_gdn_s_ + static_cast<std::size_t>(gdn_slot) * kGdnMatrixElemsPerLayer;
}

float* StateManager::gdn_state_s(uint32_t layer_idx) noexcept {
    const int32_t slot = gdn_slot_for_layer(layer_idx);
    return (slot >= 0) ? gdn_state_s_by_slot(static_cast<uint32_t>(slot)) : nullptr;
}

float* StateManager::gdn_state_s_checkpoint_by_slot(uint32_t gdn_slot) noexcept {
    return d_gdn_s_ckpt_
               ? (d_gdn_s_ckpt_ + static_cast<std::size_t>(gdn_slot) * kGdnMatrixElemsPerLayer)
               : nullptr;
}

float* StateManager::gdn_replay_stash_by_slot(uint32_t gdn_slot) noexcept {
    return d_gdn_replay_
               ? (d_gdn_replay_ +
                  static_cast<std::size_t>(gdn_slot) * kGdnReplayMaxSlots * kGdnReplayFloatsPerToken)
               : nullptr;
}

float* StateManager::gdn_conv_ring_by_slot(uint32_t gdn_slot, uint32_t ring_slot) noexcept {
    return d_gdn_conv_ +
           (static_cast<std::size_t>(gdn_slot) * kConvHistoryRingSlots +
            (ring_slot & kConvHistoryRingMask)) *
               cfg_.gdn_conv_channels;
}

const float* StateManager::gdn_conv_ring_by_slot(uint32_t gdn_slot,
                                                 uint32_t ring_slot) const noexcept {
    return d_gdn_conv_ +
           (static_cast<std::size_t>(gdn_slot) * kConvHistoryRingSlots +
            (ring_slot & kConvHistoryRingMask)) *
               cfg_.gdn_conv_channels;
}

float* StateManager::gdn_conv_ring(uint32_t layer_idx, uint32_t ring_slot) noexcept {
    const int32_t slot = gdn_slot_for_layer(layer_idx);
    return (slot >= 0) ? gdn_conv_ring_by_slot(static_cast<uint32_t>(slot), ring_slot) : nullptr;
}

float* StateManager::ple_conv_ring(uint32_t ring_slot) noexcept {
    return d_ple_conv_ +
           static_cast<std::size_t>(ring_slot & kConvHistoryRingMask) * cfg_.ple_conv_channels;
}

const float* StateManager::ple_conv_ring(uint32_t ring_slot) const noexcept {
    return d_ple_conv_ +
           static_cast<std::size_t>(ring_slot & kConvHistoryRingMask) * cfg_.ple_conv_channels;
}

void* StateManager::qsa_vram_k_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot) noexcept {
    return d_qsa_k_ +
           (static_cast<std::size_t>(qsa_slot) * cfg_.vram_kv_window + token_slot) * kv_cell_bytes();
}

const void* StateManager::qsa_vram_k_raw_by_slot(uint32_t qsa_slot,
                                                 uint32_t token_slot) const noexcept {
    return d_qsa_k_ +
           (static_cast<std::size_t>(qsa_slot) * cfg_.vram_kv_window + token_slot) * kv_cell_bytes();
}

void* StateManager::qsa_vram_v_raw_by_slot(uint32_t qsa_slot, uint32_t token_slot) noexcept {
    return d_qsa_v_ +
           (static_cast<std::size_t>(qsa_slot) * cfg_.vram_kv_window + token_slot) * kv_cell_bytes();
}

const void* StateManager::qsa_vram_v_raw_by_slot(uint32_t qsa_slot,
                                                 uint32_t token_slot) const noexcept {
    return d_qsa_v_ +
           (static_cast<std::size_t>(qsa_slot) * cfg_.vram_kv_window + token_slot) * kv_cell_bytes();
}

fp16_t* StateManager::qsa_vram_k_by_slot(uint32_t qsa_slot, uint32_t token_slot) noexcept {
    return reinterpret_cast<fp16_t*>(qsa_vram_k_raw_by_slot(qsa_slot, token_slot));
}

const fp16_t* StateManager::qsa_vram_k_by_slot(uint32_t qsa_slot,
                                               uint32_t token_slot) const noexcept {
    return reinterpret_cast<const fp16_t*>(qsa_vram_k_raw_by_slot(qsa_slot, token_slot));
}

fp16_t* StateManager::qsa_vram_v_by_slot(uint32_t qsa_slot, uint32_t token_slot) noexcept {
    return reinterpret_cast<fp16_t*>(qsa_vram_v_raw_by_slot(qsa_slot, token_slot));
}

const fp16_t* StateManager::qsa_vram_v_by_slot(uint32_t qsa_slot,
                                               uint32_t token_slot) const noexcept {
    return reinterpret_cast<const fp16_t*>(qsa_vram_v_raw_by_slot(qsa_slot, token_slot));
}

fp16_t* StateManager::qsa_vram_k(uint32_t layer_idx, uint32_t token_slot) noexcept {
    const int32_t slot = qsa_slot_for_layer(layer_idx);
    return (slot >= 0 && static_cast<uint32_t>(slot) < num_qsa_layers_)
               ? qsa_vram_k_by_slot(static_cast<uint32_t>(slot), token_slot)
               : nullptr;
}

fp16_t* StateManager::qsa_vram_v(uint32_t layer_idx, uint32_t token_slot) noexcept {
    const int32_t slot = qsa_slot_for_layer(layer_idx);
    return (slot >= 0 && static_cast<uint32_t>(slot) < num_qsa_layers_)
               ? qsa_vram_v_by_slot(static_cast<uint32_t>(slot), token_slot)
               : nullptr;
}

fp16_t* StateManager::qsa_indexer_pool_by_slot(uint32_t qsa_slot, uint32_t block_idx) noexcept {
    const std::size_t max_pool =
        (static_cast<std::size_t>(cfg_.max_seq_len) + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    return d_qsa_idx_pool_ +
           (static_cast<std::size_t>(qsa_slot) * max_pool + block_idx) * kIndexerDim;
}

const fp16_t* StateManager::qsa_indexer_pool_by_slot(uint32_t qsa_slot,
                                                     uint32_t block_idx) const noexcept {
    const std::size_t max_pool =
        (static_cast<std::size_t>(cfg_.max_seq_len) + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    return d_qsa_idx_pool_ +
           (static_cast<std::size_t>(qsa_slot) * max_pool + block_idx) * kIndexerDim;
}

fp16_t* StateManager::qsa_indexer_tail_by_slot(uint32_t qsa_slot, uint32_t tail_idx) noexcept {
    return d_qsa_idx_tail_ +
           (static_cast<std::size_t>(qsa_slot) * kIndexerTailSlots + tail_idx) * kIndexerDim;
}

const fp16_t* StateManager::qsa_indexer_tail_by_slot(uint32_t qsa_slot,
                                                     uint32_t tail_idx) const noexcept {
    return d_qsa_idx_tail_ +
           (static_cast<std::size_t>(qsa_slot) * kIndexerTailSlots + tail_idx) * kIndexerDim;
}

fp16_t* StateManager::qsa_indexer_pool(uint32_t layer_idx, uint32_t block_idx) noexcept {
    const int32_t slot = qsa_slot_for_layer(layer_idx);
    return (slot >= 0 && static_cast<uint32_t>(slot) < num_qsa_layers_)
               ? qsa_indexer_pool_by_slot(static_cast<uint32_t>(slot), block_idx)
               : nullptr;
}

fp16_t* StateManager::qsa_indexer_tail(uint32_t layer_idx, uint32_t tail_idx) noexcept {
    const int32_t slot = qsa_slot_for_layer(layer_idx);
    return (slot >= 0 && static_cast<uint32_t>(slot) < num_qsa_layers_)
               ? qsa_indexer_tail_by_slot(static_cast<uint32_t>(slot), tail_idx)
               : nullptr;
}

void* StateManager::host_kv_k_raw_by_slot(uint32_t qsa_slot, uint32_t pos) noexcept {
    return h_kv_k_
               ? (h_kv_k_ +
                  (static_cast<std::size_t>(qsa_slot) * cfg_.max_seq_len + pos) * kv_cell_bytes())
               : nullptr;
}

void* StateManager::host_kv_v_raw_by_slot(uint32_t qsa_slot, uint32_t pos) noexcept {
    return h_kv_v_
               ? (h_kv_v_ +
                  (static_cast<std::size_t>(qsa_slot) * cfg_.max_seq_len + pos) * kv_cell_bytes())
               : nullptr;
}

fp16_t* StateManager::host_kv_k_by_slot(uint32_t qsa_slot, uint32_t pos) noexcept {
    return reinterpret_cast<fp16_t*>(host_kv_k_raw_by_slot(qsa_slot, pos));
}

fp16_t* StateManager::host_kv_v_by_slot(uint32_t qsa_slot, uint32_t pos) noexcept {
    return reinterpret_cast<fp16_t*>(host_kv_v_raw_by_slot(qsa_slot, pos));
}

}  // namespace xcal
