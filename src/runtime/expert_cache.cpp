#include "xcal/expert_cache.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstring>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif
#include <fstream>
#include <utility>

namespace xcal {

namespace {

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

}  // namespace

ExpertCache::~ExpertCache() {
    release();
}

bool ExpertCache::init(const ExpertCacheConfig& cfg, std::string* err_out) {
    release();
    if (cfg.total_vram_slots == 0 || cfg.total_vram_slots > kTotalTrunkExperts + 64U) {
        return set_err(err_out, "Invalid ExpertCache total_vram_slots");
    }
    if (cfg.spare_staging_slots >= cfg.total_vram_slots) {
        return set_err(err_out, "spare_staging_slots must be < total_vram_slots");
    }

    cfg_ = cfg;
    total_slots_ = cfg.total_vram_slots;
    max_active_slots_ =
        std::min<uint32_t>(kTotalTrunkExperts, cfg.total_vram_slots - cfg.spare_staging_slots);

    const std::size_t slots_bytes =
        static_cast<std::size_t>(total_slots_) * kTrunkExpertStrideBytes;
    if (!slots_vram_.init(slots_bytes,
                          VramAllocMode::kDeviceFast,
                          cfg.vram_safety_margin_bytes)) {
        return set_err(err_out, "Failed to allocate VRAM arena for ExpertCache slots");
    }
    d_slots_base_ = static_cast<uint8_t*>(
        slots_vram_.suballoc(slots_bytes, kGpuSectorAlignBytes));
    if (d_slots_base_ == nullptr) {
        release();
        return set_err(err_out, "Failed to suballoc ExpertCache slots base");
    }

    const std::size_t map_bytes = kTotalTrunkExperts * sizeof(int16_t);  // 20,480 B
    if (map_vram_.init(map_bytes + 256U, VramAllocMode::kRebarHostVisible, 0) &&
        map_vram_.is_host_accessible()) {
        void* d_ptr = map_vram_.suballoc(map_bytes, kCpuCacheLineBytes);
        const std::size_t off =
            static_cast<const uint8_t*>(d_ptr) - static_cast<const uint8_t*>(map_vram_.device_base());
        d_expert_to_slot_ = static_cast<int16_t*>(d_ptr);
        h_rebar_expert_to_slot_ =
            reinterpret_cast<int16_t*>(static_cast<uint8_t*>(map_vram_.rebar_host_base()) + off);
        d_coherence_word_ = static_cast<uint32_t*>(
            map_vram_.suballoc(sizeof(uint32_t), kCpuCacheLineBytes));
    } else {
        map_vram_.release();
        if (!map_vram_.init(map_bytes + 256U, VramAllocMode::kDeviceFast, 0)) {
            release();
            return set_err(err_out, "Failed to allocate VRAM for expert_to_slot map");
        }
        d_expert_to_slot_ =
            static_cast<int16_t*>(map_vram_.suballoc(map_bytes, kCpuCacheLineBytes));
        h_rebar_expert_to_slot_ = nullptr;
        d_coherence_word_ = static_cast<uint32_t*>(
            map_vram_.suballoc(sizeof(uint32_t), kCpuCacheLineBytes));
    }

    if (cfg.external_dma_staging_host != nullptr) {
        h_dma_staging_buf_ = static_cast<uint8_t*>(cfg.external_dma_staging_host);
    } else {
        if (!dma_staging_.init(kTrunkExpertStrideBytes + 256U, PinnedMode::kCachedDma)) {
            release();
            return set_err(err_out, "Failed to allocate 3.25 MiB pinned SDMA staging buffer");
        }
        void* h_stage = nullptr;
        if (!dma_staging_.suballoc(kTrunkExpertStrideBytes, &h_stage, nullptr, kGpuSectorAlignBytes)) {
            release();
            return set_err(err_out, "Failed to suballoc pinned SDMA staging buffer");
        }
        h_dma_staging_buf_ = static_cast<uint8_t*>(h_stage);
    }

    if (hipStreamCreateWithFlags(&stream_sdma_, hipStreamNonBlocking) != hipSuccess) {
        release();
        return set_err(err_out, "Failed to create non-blocking stream_sdma");
    }
    if (hipEventCreateWithFlags(&ev_sdma_, hipEventDisableTiming) != hipSuccess) {
        release();
        return set_err(err_out, "Failed to create ev_sdma");
    }
    if (hipEventCreateWithFlags(&ev_publish_, hipEventDisableTiming) != hipSuccess) {
        release();
        return set_err(err_out, "Failed to create ev_publish");
    }
    compute_acquire_pending_ = false;
    sdma_event_recorded_.store(false, std::memory_order_relaxed);
    coherence_seq_ = 0;
    coherence_acquire_count_ = 0;

    slot_owners_.resize(total_slots_);
    if (!clear_mappings()) {
        release();
        return set_err(err_out, "Failed to initialize empty expert_to_slot mappings");
    }
    batch_state_.store(0, std::memory_order_relaxed);
    batch_commit_step_ = 0;
    pending_batch_ops_.clear();
    lfu_stop_ = false;
    lfu_worker_ = std::thread(&ExpertCache::lfu_worker_loop, this);
    return true;
}

void ExpertCache::lfu_worker_loop() noexcept {
#if defined(__linux__)
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 1) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        const int lfu_cpu = (ncpu > kCpuPSmtSiblingCores.back()) ? kCpuPSmtSiblingCores.back() : static_cast<int>(ncpu - 1);
        CPU_SET(lfu_cpu, &cpuset);  // Pin background SDMA helper off active 6P+8E MoE worker cores
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
#endif
    while (true) {
        {
            std::unique_lock<std::mutex> lk(lfu_mu_);
            lfu_cv_.wait(lk, [&]() {
                return lfu_stop_ || batch_state_.load(std::memory_order_acquire) == 1;
            });
            if (lfu_stop_) {
                return;
            }
        }
        bool ok = true;
        bool any_enqueued = false;
        for (const auto& op : pending_batch_ops_) {
            if (op.src_host == nullptr || op.dst_slot < 0) continue;
            if (hipMemcpyAsync(slot_raw_device_ptr(op.dst_slot), op.src_host,
                               kTrunkExpertStrideBytes, hipMemcpyHostToDevice,
                               stream_sdma_) != hipSuccess) {
                ok = false;
                break;
            }
            any_enqueued = true;
        }
        if (ok) {
            if (any_enqueued && ev_publish_ != nullptr &&
                hipEventRecord(ev_publish_, stream_sdma_) == hipSuccess) {
                sdma_event_recorded_.store(true, std::memory_order_release);
            }
            if (hipStreamSynchronize(stream_sdma_) != hipSuccess) {
                ok = false;
            }
        } else if (any_enqueued) {
            // Drain already-enqueued async DMA transfers before spare slots can be recycled.
            (void)hipStreamSynchronize(stream_sdma_);
        }
        {
            std::lock_guard<std::mutex> lk(lfu_mu_);
            batch_state_.store(ok ? 2 : 3, std::memory_order_release);
        }
        lfu_done_cv_.notify_all();
    }
}

void ExpertCache::release() noexcept {
    if (lfu_worker_.joinable()) {
        (void)flush_async_replacement();
        {
            std::lock_guard<std::mutex> lk(lfu_mu_);
            lfu_stop_ = true;
        }
        lfu_cv_.notify_all();
        lfu_worker_.join();
    }
    if (stream_sdma_ != nullptr) {
        (void)hipStreamSynchronize(stream_sdma_);
    }
    if (ev_sdma_ != nullptr) {
        (void)hipEventDestroy(ev_sdma_);
        ev_sdma_ = nullptr;
    }
    if (ev_publish_ != nullptr) {
        (void)hipEventDestroy(ev_publish_);
        ev_publish_ = nullptr;
    }
    compute_acquire_pending_ = false;
    sdma_event_recorded_.store(false, std::memory_order_relaxed);
    coherence_seq_ = 0;
    coherence_acquire_count_ = 0;
    if (stream_sdma_ != nullptr) {
        (void)hipStreamDestroy(stream_sdma_);
        stream_sdma_ = nullptr;
    }
    dma_staging_.release();
    map_vram_.release();
    slots_vram_.release();

    total_slots_ = 0;
    max_active_slots_ = 0;
    active_count_ = 0;
    step_clock_ = 0;
    batch_commit_step_ = 0;
    d_slots_base_ = nullptr;
    d_expert_to_slot_ = nullptr;
    h_rebar_expert_to_slot_ = nullptr;
    d_coherence_word_ = nullptr;
    h_dma_staging_buf_ = nullptr;
    slot_owners_.clear();
    free_active_slots_.clear();
    spare_pool_.clear();
    borrowed_tail_slots_.clear();
    borrowed_spare_slots_.clear();
    evicted_tail_owners_.clear();
    pending_ = PendingSwap{};
    stats_ = ExpertCacheStats{};
}

bool ExpertCache::clear_mappings() noexcept {
    if (!is_initialized()) {
        return false;
    }
    (void)flush_async_replacement();
    if (pending_.active && stream_sdma_ != nullptr) {
        (void)hipStreamSynchronize(stream_sdma_);
        pending_ = PendingSwap{};
    }

    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        h_expert_to_slot_[l].fill(-1);
        freq_ema_[l].fill(0U);
        layer_quotas_[l] = 0U;
        layer_resident_counts_[l] = 0U;
    }
    for (auto& so : slot_owners_) {
        so = SlotOwner{};
    }

    free_active_slots_.clear();
    free_active_slots_.reserve(max_active_slots_);
    for (uint32_t s = 0; s < max_active_slots_; ++s) {
        free_active_slots_.push_back(static_cast<int32_t>(max_active_slots_ - 1U - s));
    }

    spare_pool_.clear();
    borrowed_tail_slots_.clear();
    borrowed_spare_slots_.clear();
    evicted_tail_owners_.clear();
    for (uint32_t s = max_active_slots_; s < total_slots_; ++s) {
        spare_pool_.push_back(static_cast<int32_t>(s));
    }

    active_count_ = 0;
    step_clock_ = 0;
    mirror_all_maps_to_gpu();
    return true;
}

const void* ExpertCache::resolve_host_expert_ptr(uint32_t layer,
                                                 uint32_t expert_id,
                                                 const PackLoader* pack,
                                                 const TrunkExpertArena* arena) const noexcept {
    if (layer >= kNumBackboneLayers || expert_id >= kNumExperts) {
        return nullptr;
    }
    if (arena != nullptr && arena->is_loaded()) {
        return arena->raw_expert_slot(layer, expert_id);
    }
    if (pack != nullptr && pack->is_open()) {
        return pack->trunk_expert_raw_slot(layer, expert_id);
    }
    return nullptr;
}

void ExpertCache::mirror_layer_map_to_gpu(uint32_t layer) noexcept {
    if (layer >= kNumBackboneLayers || d_expert_to_slot_ == nullptr) {
        return;
    }
    constexpr std::size_t kLayerMapBytes = kNumExperts * sizeof(int16_t);  // 512 B = 8 cachelines
    const auto* src = reinterpret_cast<const uint8_t*>(h_expert_to_slot_[layer].data());
    if (h_rebar_expert_to_slot_ != nullptr) {
        auto* dst = reinterpret_cast<uint8_t*>(h_rebar_expert_to_slot_ +
                                               static_cast<std::size_t>(layer) * kNumExperts);
#if defined(__x86_64__) || defined(_M_X64)
        for (std::size_t off = 0; off < kLayerMapBytes; off += 64) {
            _movdir64b(dst + off, src + off);
        }
        _mm_sfence();
#else
        std::memcpy(dst, src, kLayerMapBytes);
#endif
    } else {
        int16_t* d_dst = d_expert_to_slot_ + static_cast<std::size_t>(layer) * kNumExperts;
        (void)hipMemcpyAsync(d_dst, src, kLayerMapBytes, hipMemcpyHostToDevice, stream_sdma_);
        (void)hipStreamSynchronize(stream_sdma_);
    }
    mark_gpu_published();
}

void ExpertCache::mirror_all_maps_to_gpu() noexcept {
    if (!is_initialized()) {
        return;
    }
    if (h_rebar_expert_to_slot_ != nullptr) {
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            constexpr std::size_t kLayerMapBytes = kNumExperts * sizeof(int16_t);
            const auto* src = reinterpret_cast<const uint8_t*>(h_expert_to_slot_[l].data());
            auto* dst = reinterpret_cast<uint8_t*>(h_rebar_expert_to_slot_ +
                                                   static_cast<std::size_t>(l) * kNumExperts);
#if defined(__x86_64__) || defined(_M_X64)
            for (std::size_t off = 0; off < kLayerMapBytes; off += 64) {
                _movdir64b(dst + off, src + off);
            }
#else
            std::memcpy(dst, src, kLayerMapBytes);
#endif
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        mark_gpu_published();
        return;
    }
    constexpr std::size_t kAllMapsBytes =
        static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * sizeof(int16_t);
    (void)hipMemcpyAsync(d_expert_to_slot_, h_expert_to_slot_[0].data(), kAllMapsBytes,
                         hipMemcpyHostToDevice, stream_sdma_);
    (void)hipStreamSynchronize(stream_sdma_);
    mark_gpu_published();
}

void ExpertCache::mark_gpu_published() noexcept {
    // Always arm compute-stream coherence acquire, even when stream_sdma_ was already
    // synchronized/idle or the expert map was updated via CPU ReBAR _movdir64b.
    if (stream_sdma_ != nullptr && ev_publish_ != nullptr) {
        if (!sdma_event_recorded_.exchange(false, std::memory_order_acq_rel)) {
            (void)hipEventRecord(ev_publish_, stream_sdma_);
        }
    }
    compute_acquire_pending_ = true;
}

hipError_t ExpertCache::acquire_coherence_on_stream(hipStream_t compute_stream) noexcept {
    if (!compute_acquire_pending_) {
        return hipSuccess;
    }
    if (ev_publish_ != nullptr) {
        const hipError_t wait_err = hipStreamWaitEvent(compute_stream, ev_publish_, 0);
        if (wait_err != hipSuccess) {
            return wait_err;
        }
    }
    // Unconditional non-elidable GPU-side GL2/MALL + GL1/GL0 system-scope acquire:
    // On RDNA3 (gfx1101), hipStreamWaitEvent on an already-signaled event from an idle
    // stream_sdma_ can be elided on host without emitting a GPU cache-invalidate barrier
    // prior to hipGraphLaunch. Queueing a 4B memset + 1-thread system-scope acquire fence
    // on compute_stream guarantees GL2/MALL + GL1/GL0 invalidation before any expert read.
    if (d_coherence_word_ != nullptr) {
        const int seq_byte = static_cast<int>((++coherence_seq_) & 0xffU);
        const hipError_t ms_err =
            hipMemsetAsync(d_coherence_word_, seq_byte, sizeof(uint32_t), compute_stream);
        if (ms_err != hipSuccess) {
            return ms_err;
        }
    }
    if (gpu_fence_hook_ != nullptr) {
        const hipError_t fence_err = gpu_fence_hook_(d_coherence_word_, compute_stream);
        if (fence_err != hipSuccess) {
            return fence_err;
        }
    }
    compute_acquire_pending_ = false;
    ++coherence_acquire_count_;
    return hipSuccess;
}

bool ExpertCache::warmup_uniform(const PackLoader* pack,
                                 const TrunkExpertArena* arena,
                                 std::string* err_out) {
    float uniform_scores[kNumBackboneLayers][kNumExperts]{};
    uint16_t quotas[kNumBackboneLayers]{};
    const uint32_t base_q = max_active_slots_ / kNumBackboneLayers;
    const uint32_t rem_q = max_active_slots_ % kNumBackboneLayers;
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        quotas[l] = static_cast<uint16_t>(
            std::min<uint32_t>(kNumExperts, base_q + ((l < rem_q) ? 1U : 0U)));
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            uniform_scores[l][e] = static_cast<float>(kNumExperts - e);
        }
    }
    return warmup_from_scores(uniform_scores, pack, arena, quotas, err_out);
}

bool ExpertCache::warmup_from_scores(
    const float scores[kNumBackboneLayers][kNumExperts],
    const PackLoader* pack,
    const TrunkExpertArena* arena,
    const uint16_t* explicit_layer_quotas,
    std::string* err_out) {
    if (!is_initialized()) {
        return set_err(err_out, "ExpertCache not initialized");
    }
    if (resolve_host_expert_ptr(0, 0, pack, arena) == nullptr) {
        return set_err(err_out, "Neither TrunkExpertArena nor PackLoader is open");
    }
    if (!clear_mappings()) {
        return set_err(err_out, "clear_mappings failed");
    }

    struct Cand {
        float score;
        uint16_t layer;
        uint16_t expert;
    };
    std::vector<Cand> selected;
    selected.reserve(max_active_slots_);

    if (explicit_layer_quotas != nullptr) {
        uint32_t total_req = 0;
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            if (explicit_layer_quotas[l] > kNumExperts) {
                return set_err(err_out, "explicit_layer_quotas exceeds 256 experts/layer");
            }
            total_req += explicit_layer_quotas[l];
        }
        if (total_req > max_active_slots_) {
            return set_err(err_out, "explicit_layer_quotas sum exceeds max_active_slots");
        }
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            layer_quotas_[l] = explicit_layer_quotas[l];
            std::array<Cand, kNumExperts> l_cands{};
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                l_cands[e] = Cand{scores[l][e], static_cast<uint16_t>(l), static_cast<uint16_t>(e)};
            }
            std::sort(l_cands.begin(), l_cands.end(), [](const Cand& a, const Cand& b) {
                return (a.score > b.score) || (a.score == b.score && a.expert < b.expert);
            });
            for (uint32_t k = 0; k < explicit_layer_quotas[l]; ++k) {
                selected.push_back(l_cands[k]);
            }
        }
    } else {
        // Non-uniform joint (layer, expert) marginal allocation with per-layer minimum floor
        const uint32_t floor_per_layer =
            std::min<uint32_t>(cfg_.min_quota_per_layer, max_active_slots_ / kNumBackboneLayers);
        std::array<std::array<uint8_t, kNumExperts>, kNumBackboneLayers> picked{};

        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            std::array<Cand, kNumExperts> l_cands{};
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                l_cands[e] = Cand{scores[l][e], static_cast<uint16_t>(l), static_cast<uint16_t>(e)};
            }
            std::sort(l_cands.begin(), l_cands.end(), [](const Cand& a, const Cand& b) {
                return (a.score > b.score) || (a.score == b.score && a.expert < b.expert);
            });
            for (uint32_t k = 0; k < floor_per_layer; ++k) {
                picked[l][l_cands[k].expert] = 1U;
                selected.push_back(l_cands[k]);
                ++layer_quotas_[l];
            }
        }

        std::vector<Cand> global_rem;
        global_rem.reserve(kTotalTrunkExperts - selected.size());
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                if (!picked[l][e]) {
                    global_rem.push_back(
                        Cand{scores[l][e], static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
                }
            }
        }
        std::sort(global_rem.begin(), global_rem.end(), [](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });

        for (const auto& c : global_rem) {
            if (selected.size() >= max_active_slots_) {
                break;
            }
            selected.push_back(c);
            ++layer_quotas_[c.layer];
        }
    }

    // Sort selected experts by (layer, expert) for sequential file/hugepage read locality
    std::sort(selected.begin(), selected.end(), [](const Cand& a, const Cand& b) {
        return (a.layer < b.layer) || (a.layer == b.layer && a.expert < b.expert);
    });

    for (const auto& c : selected) {
        if (free_active_slots_.empty()) {
            return set_err(err_out, "Internal free_active_slots underflow during warmup");
        }
        const int32_t slot = free_active_slots_.back();
        free_active_slots_.pop_back();

        const void* src = resolve_host_expert_ptr(c.layer, c.expert, pack, arena);
        std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
        if (hipMemcpyAsync(slot_raw_device_ptr(slot),
                           h_dma_staging_buf_,
                           kTrunkExpertStrideBytes,
                           hipMemcpyHostToDevice,
                           stream_sdma_) != hipSuccess) {
            return set_err(err_out, "hipMemcpyAsync failed during ExpertCache warmup");
        }
        if (hipStreamSynchronize(stream_sdma_) != hipSuccess) {
            return set_err(err_out, "hipStreamSynchronize failed during ExpertCache warmup");
        }

        h_expert_to_slot_[c.layer][c.expert] = static_cast<int16_t>(slot);
        slot_owners_[static_cast<std::size_t>(slot)] =
            SlotOwner{static_cast<int16_t>(c.layer), static_cast<int16_t>(c.expert), 0ULL, 0ULL};
        ++layer_resident_counts_[c.layer];
        ++active_count_;

        // Seed LFU EMA gently in priority order so warmup experts do not thrash on step 1
        freq_ema_[c.layer][c.expert] = cfg_.lfu_hit_increment;
    }

    mirror_all_maps_to_gpu();
    return true;
}

bool ExpertCache::warmup_from_profile_file(const std::string& profile_path,
                                           const PackLoader* pack,
                                           const TrunkExpertArena* arena,
                                           std::string* err_out) {
    std::ifstream f(profile_path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return set_err(err_out, "Failed to open expert profile: " + profile_path);
    }
    const std::streamsize fsz = f.tellg();
    f.seekg(0, std::ios::beg);

    float scores[kNumBackboneLayers][kNumExperts]{};
    if (fsz == 81944) {
        // STRP v1 format (`expert-profile-40x256.bin`):
        //   0..23:      magic "STRP", ver=1, layers=40, experts=256, n1=10240, n2=10240
        //   24..40983:  uint32_t packed_order[10240] = (expert << 16) | layer
        //   40984..end: uint32_t global_rank[40][256] (0 = hottest .. 10239 = coldest)
        struct StrpHdr {
            char magic[4];
            uint32_t ver;
            uint32_t n_layers;
            uint32_t n_experts;
            uint32_t n1;
            uint32_t n2;
        } hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (std::memcmp(hdr.magic, "STRP", 4) != 0 || hdr.ver != 1U ||
            hdr.n_layers != kNumBackboneLayers || hdr.n_experts != kNumExperts) {
            return set_err(err_out, "Invalid STRP header in " + profile_path);
        }
        std::vector<uint32_t> order(kTotalTrunkExperts);
        std::vector<uint32_t> ranks(kTotalTrunkExperts);
        f.read(reinterpret_cast<char*>(order.data()), kTotalTrunkExperts * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(ranks.data()), kTotalTrunkExperts * sizeof(uint32_t));
        if (!f) {
            return set_err(err_out, "Short read on STRP expert profile");
        }
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                const uint32_t r = ranks[l * kNumExperts + e];
                scores[l][e] = static_cast<float>(kTotalTrunkExperts - std::min(r, kTotalTrunkExperts));
            }
        }
        return warmup_from_scores(scores, pack, arena, nullptr, err_out);
    }

    if (fsz == static_cast<std::streamsize>(kTotalTrunkExperts * sizeof(float))) {
        f.read(reinterpret_cast<char*>(scores), sizeof(scores));
        if (!f) {
            return set_err(err_out, "Short read on float[40][256] expert profile");
        }
        return warmup_from_scores(scores, pack, arena, nullptr, err_out);
    }

    return set_err(err_out, "Unsupported expert profile binary size: " + std::to_string(fsz));
}

void ExpertCache::record_routing(uint32_t layer,
                                 const int32_t* expert_ids,
                                 uint32_t count) noexcept {
    if (layer >= kNumBackboneLayers || expert_ids == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t eid = expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= kNumExperts) {
            continue;
        }
        const uint32_t e = static_cast<uint32_t>(eid);
        freq_ema_[layer][e] += cfg_.lfu_hit_increment;
        ++session_counts_[layer][e];
        ++stats_.routed_queries;
        if (h_expert_to_slot_[layer][e] >= 0) {
            ++stats_.vram_hits;
        } else {
            ++stats_.cpu_misses;
        }
    }
}

int32_t ExpertCache::acquire_spare_staging_slot() noexcept {
    if (spare_pool_.empty()) {
        return -1;
    }
    const int32_t s = spare_pool_.front();
    spare_pool_.erase(spare_pool_.begin());
    return s;
}

bool ExpertCache::enqueue_async_swap(uint32_t layer,
                                     uint32_t new_expert_id,
                                     int32_t victim_layer,
                                     int32_t victim_expert_id,
                                     const PackLoader* pack,
                                     const TrunkExpertArena* arena,
                                     std::string* err_out) noexcept {
    if (!is_initialized() || pending_.active) {
        return set_err(err_out, "ExpertCache busy or uninitialized");
    }
    if (layer >= kNumBackboneLayers || new_expert_id >= kNumExperts) {
        return set_err(err_out, "New expert out of range");
    }
    if (h_expert_to_slot_[layer][new_expert_id] >= 0) {
        return set_err(err_out, "New expert is already resident in VRAM");
    }
    const void* src = resolve_host_expert_ptr(layer, new_expert_id, pack, arena);
    if (src == nullptr) {
        return set_err(err_out, "Missing host source for async expert swap");
    }

    int32_t vic_slot = -1;
    int32_t dst_slot = -1;
    if (victim_layer >= 0 && victim_expert_id >= 0) {
        if (static_cast<uint32_t>(victim_layer) >= kNumBackboneLayers ||
            static_cast<uint32_t>(victim_expert_id) >= kNumExperts) {
            return set_err(err_out, "Victim expert out of range");
        }
        vic_slot = h_expert_to_slot_[static_cast<uint32_t>(victim_layer)]
                                    [static_cast<uint32_t>(victim_expert_id)];
        if (vic_slot < 0) {
            return set_err(err_out, "Victim expert is not resident in VRAM");
        }
        dst_slot = acquire_spare_staging_slot();
        if (dst_slot < 0) {
            return set_err(err_out, "No spare staging slot configured (spare_staging_slots == 0)");
        }
    } else {
        if (free_active_slots_.empty()) {
            return set_err(err_out, "No free active slots available without specifying a victim");
        }
        dst_slot = free_active_slots_.back();
        free_active_slots_.pop_back();
    }

    // Copy into pinned bounce buffer so ROCm SDMA engine transfers 100% asynchronously
    std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
    if (hipMemcpyAsync(slot_raw_device_ptr(dst_slot),
                       h_dma_staging_buf_,
                       kTrunkExpertStrideBytes,
                       hipMemcpyHostToDevice,
                       stream_sdma_) != hipSuccess) {
        if (vic_slot >= 0) {
            spare_pool_.push_back(dst_slot);
        } else {
            free_active_slots_.push_back(dst_slot);
        }
        return set_err(err_out, "hipMemcpyAsync failed on stream_sdma");
    }
    if (hipEventRecord(ev_sdma_, stream_sdma_) != hipSuccess) {
        (void)hipStreamSynchronize(stream_sdma_);
        if (vic_slot >= 0) {
            spare_pool_.push_back(dst_slot);
        } else {
            free_active_slots_.push_back(dst_slot);
        }
        return set_err(err_out, "hipEventRecord failed on stream_sdma");
    }

    pending_.active = true;
    pending_.staging_slot = dst_slot;
    pending_.new_layer = layer;
    pending_.new_expert = new_expert_id;
    pending_.victim_layer = victim_layer;
    pending_.victim_expert = victim_expert_id;
    pending_.victim_slot = vic_slot;
    pending_.commit_step = step_clock_ + 2ULL;
    ++stats_.async_swaps_enqueued;
    return true;
}

bool ExpertCache::poll_async_replacement() noexcept {
    if (batch_is_overlapped_adapt_) {
        return false;  // Committed deterministically via finish_overlapped_adapt() after token 0
    }
    int bst = batch_state_.load(std::memory_order_acquire);
    if (bst != 0) {
        // Deterministic enqueue_step + 2 double-buffered commit boundary:
        // Never commit early even if lfu_worker_ finished ahead of schedule, eliminating
        // any thread-timing race between lfu_worker_ (~3.8 ms) and MtpDrafter (~3.5 ms).
        if (batch_commit_step_ > 0ULL && step_clock_ < batch_commit_step_) {
            return false;
        }
        if (bst == 1) {
            std::unique_lock<std::mutex> lk(lfu_mu_);
            lfu_done_cv_.wait(lk, [&]() {
                return batch_state_.load(std::memory_order_acquire) != 1;
            });
            bst = batch_state_.load(std::memory_order_acquire);
        }
        if (bst == 3) {
            if (stream_sdma_ != nullptr) {
                (void)hipStreamSynchronize(stream_sdma_);
            }
            for (const auto& op : pending_batch_ops_) {
                if (op.dst_slot >= 0) spare_pool_.push_back(op.dst_slot);
            }
            pending_batch_ops_.clear();
            batch_commit_step_ = 0;
            batch_state_.store(0, std::memory_order_release);
            return false;
        }
        if (bst == 2) {
            for (const auto& op : pending_batch_ops_) {
                h_expert_to_slot_[op.vl][op.ve] = -1;
                if (layer_resident_counts_[op.vl] > 0U) {
                    --layer_resident_counts_[op.vl];
                }
                slot_owners_[static_cast<std::size_t>(op.vic_slot)] =
                    SlotOwner{-1, -1, 0ULL, step_clock_};
                spare_pool_.push_back(op.vic_slot);

                h_expert_to_slot_[op.nl][op.ne] = static_cast<int16_t>(op.dst_slot);
                ++layer_resident_counts_[op.nl];
                slot_owners_[static_cast<std::size_t>(op.dst_slot)] =
                    SlotOwner{static_cast<int16_t>(op.nl), static_cast<int16_t>(op.ne), step_clock_, 0ULL};
                ++stats_.async_swaps_committed;
            }
            const bool had_ops = !pending_batch_ops_.empty();
            pending_batch_ops_.clear();
            batch_commit_step_ = 0;
            batch_state_.store(0, std::memory_order_release);
            if (had_ops) {
                mirror_all_maps_to_gpu();
            }
            return had_ops;
        }
    }
    if (!pending_.active) {
        return false;
    }
    if (pending_.commit_step > 0ULL && step_clock_ < pending_.commit_step) {
        return false;
    }
    const hipError_t st = (pending_.commit_step > 0ULL)
                              ? hipEventSynchronize(ev_sdma_)
                              : hipEventQuery(ev_sdma_);
    if (st == hipErrorNotReady) {
        return false;  // Non-blocking: keep old expert_to_slot mapping untouched!
    }
    if (st != hipSuccess) {
        if (stream_sdma_ != nullptr) {
            (void)hipStreamSynchronize(stream_sdma_);
        }
        if (pending_.victim_slot >= 0) {
            spare_pool_.push_back(pending_.staging_slot);
        } else {
            free_active_slots_.push_back(pending_.staging_slot);
        }
        pending_ = PendingSwap{};
        return false;
    }

    // SDMA completed 100% cleanly: atomically flip victim -> -1 and new -> staging_slot
    if (pending_.victim_slot >= 0) {
        const auto vl = static_cast<uint32_t>(pending_.victim_layer);
        const auto ve = static_cast<uint32_t>(pending_.victim_expert);
        h_expert_to_slot_[vl][ve] = -1;
        --layer_resident_counts_[vl];
        --active_count_;
        slot_owners_[static_cast<std::size_t>(pending_.victim_slot)] =
            SlotOwner{-1, -1, 0ULL, step_clock_};
        spare_pool_.push_back(pending_.victim_slot);
        if (vl != pending_.new_layer) {
            mirror_layer_map_to_gpu(vl);
        }
    }

    const uint32_t nl = pending_.new_layer;
    const uint32_t ne = pending_.new_expert;
    h_expert_to_slot_[nl][ne] = static_cast<int16_t>(pending_.staging_slot);
    ++layer_resident_counts_[nl];
    ++active_count_;
    slot_owners_[static_cast<std::size_t>(pending_.staging_slot)] =
        SlotOwner{static_cast<int16_t>(nl), static_cast<int16_t>(ne), step_clock_, 0ULL};
    mirror_layer_map_to_gpu(nl);

    pending_ = PendingSwap{};
    ++stats_.async_swaps_committed;
    return true;
}

bool ExpertCache::flush_async_replacement() noexcept {
    if (batch_is_overlapped_adapt_) {
        (void)finish_overlapped_adapt();
    }
    batch_commit_step_ = 0;
    if (batch_state_.load(std::memory_order_acquire) == 1) {
        std::unique_lock<std::mutex> lk(lfu_mu_);
        lfu_done_cv_.wait(lk, [&]() {
            return batch_state_.load(std::memory_order_acquire) != 1;
        });
    }
    if (batch_state_.load(std::memory_order_acquire) != 0) {
        (void)poll_async_replacement();
    }
    if (!pending_.active) {
        return true;
    }
    pending_.commit_step = 0;
    if (hipEventSynchronize(ev_sdma_) != hipSuccess) {
        return false;
    }
    return poll_async_replacement();
}

bool ExpertCache::step_maintenance(const PackLoader* pack,
                                   const TrunkExpertArena* arena) noexcept {
    ++step_clock_;
    (void)poll_async_replacement();

    if (cfg_.lfu_check_window_steps == 0U ||
        (step_clock_ % cfg_.lfu_check_window_steps) != 0U) {
        return false;
    }

    if (cfg_.lfu_batch_max_swaps > 0U && active_count_ > 0U) {
        if (cfg_.lfu_decay_num_256 < 256U) {
            const uint32_t mul = cfg_.lfu_decay_num_256;
            for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
                for (uint32_t e = 0; e < kNumExperts; ++e) {
                    freq_ema_[l][e] = static_cast<uint32_t>(
                        (static_cast<uint64_t>(freq_ema_[l][e]) * mul) >> 8U);
                }
            }
        }
        if (batch_state_.load(std::memory_order_acquire) != 0 || pending_.active) {
            return false;  // Previous background SDMA batch still in flight; 0.00 ms stall!
        }
        const uint64_t dq = stats_.routed_queries - prev_step_queries_;
        const uint64_t dh = stats_.vram_hits - prev_step_hits_;
        prev_step_queries_ = stats_.routed_queries;
        prev_step_hits_ = stats_.vram_hits;
        ema_recent_queries_ = (ema_recent_queries_ * 3ULL + dq * 4ULL) >> 2U;
        ema_recent_hits_ = (ema_recent_hits_ * 3ULL + dh * 4ULL) >> 2U;
        const bool is_warm = (ema_recent_queries_ >= 2048ULL) &&
                             (ema_recent_hits_ * 100ULL >= ema_recent_queries_ * 78ULL);
        const uint32_t eff_hyst = is_warm ? 384U : cfg_.lfu_hysteresis_delta;
        const uint32_t eff_cap = is_warm ? std::min<uint32_t>(cfg_.lfu_batch_max_swaps, 8U)
                                         : cfg_.lfu_batch_max_swaps;
        return enqueue_batch_from_ema_locked(pack, arena, eff_cap, eff_hyst, step_clock_ + 2ULL);
    }

    bool swapped = false;
    if (!pending_.active && batch_state_.load(std::memory_order_acquire) == 0 &&
        !batch_is_overlapped_adapt_ && !spare_pool_.empty() && active_count_ > 0U) {
        int32_t best_new_l = -1;
        int32_t best_new_e = -1;
        int32_t best_vic_l = -1;
        int32_t best_vic_e = -1;
        uint32_t best_gain = 0;

        if (cfg_.preserve_layer_quotas_online) {
            for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
                if (layer_resident_counts_[l] == 0U || layer_resident_counts_[l] >= kNumExperts) {
                    continue;
                }
                uint32_t hot_cold_freq = 0;
                int32_t hot_cold_e = -1;
                uint32_t min_res_freq = ~0U;
                int32_t min_res_e = -1;

                for (uint32_t e = 0; e < kNumExperts; ++e) {
                    const int16_t s = h_expert_to_slot_[l][e];
                    const uint32_t f = freq_ema_[l][e];
                    if (s < 0) {
                        if (f > hot_cold_freq) {
                            hot_cold_freq = f;
                            hot_cold_e = static_cast<int32_t>(e);
                        }
                    } else {
                        const auto& ow = slot_owners_[static_cast<std::size_t>(s)];
                        if (ow.promoted_step == 0ULL ||
                            (step_clock_ - ow.promoted_step) >= cfg_.lfu_cooldown_steps) {
                            if (f < min_res_freq) {
                                min_res_freq = f;
                                min_res_e = static_cast<int32_t>(e);
                            }
                        }
                    }
                }
                if (hot_cold_e >= 0 && min_res_e >= 0 &&
                    hot_cold_freq >= min_res_freq + cfg_.lfu_hysteresis_delta) {
                    const uint32_t gain = hot_cold_freq - min_res_freq;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_new_l = static_cast<int32_t>(l);
                        best_new_e = hot_cold_e;
                        best_vic_l = static_cast<int32_t>(l);
                        best_vic_e = min_res_e;
                    }
                }
            }
        } else {
            uint32_t hot_cold_freq = 0;
            uint32_t min_res_freq = ~0U;
            for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
                for (uint32_t e = 0; e < kNumExperts; ++e) {
                    const int16_t s = h_expert_to_slot_[l][e];
                    const uint32_t f = freq_ema_[l][e];
                    if (s < 0) {
                        if (f > hot_cold_freq) {
                            hot_cold_freq = f;
                            best_new_l = static_cast<int32_t>(l);
                            best_new_e = static_cast<int32_t>(e);
                        }
                    } else if (layer_resident_counts_[l] > cfg_.min_quota_per_layer) {
                        const auto& ow = slot_owners_[static_cast<std::size_t>(s)];
                        if (ow.promoted_step == 0ULL ||
                            (step_clock_ - ow.promoted_step) >= cfg_.lfu_cooldown_steps) {
                            if (f < min_res_freq) {
                                min_res_freq = f;
                                best_vic_l = static_cast<int32_t>(l);
                                best_vic_e = static_cast<int32_t>(e);
                            }
                        }
                    }
                }
            }
            if (best_new_l >= 0 && best_vic_l >= 0 &&
                hot_cold_freq >= min_res_freq + cfg_.lfu_hysteresis_delta) {
                best_gain = hot_cold_freq - min_res_freq;
            }
        }

        if (best_gain > 0U) {
            swapped = enqueue_async_swap(static_cast<uint32_t>(best_new_l),
                                         static_cast<uint32_t>(best_new_e),
                                         best_vic_l,
                                         best_vic_e,
                                         pack,
                                         arena,
                                         nullptr);
        }
    }

    // Exponential window decay (15/16) after LFU check
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            freq_ema_[l][e] = (freq_ema_[l][e] * 15U) >> 4U;
        }
    }
    return swapped;
}

uint32_t ExpertCache::evict_slots_at_or_above(uint32_t start_slot) noexcept {
    if (!is_initialized() || start_slot >= total_slots_) {
        return 0U;
    }
    (void)flush_async_replacement();

    // Quarantine any spare_pool_ or free_active_slots_ entries >= start_slot so LFU/allocators
    // can never touch borrowed VRAM while prefill/vision owns [start_slot .. total_slots_).
    {
        std::vector<int32_t> kept_spares;
        kept_spares.reserve(spare_pool_.size());
        for (int32_t s : spare_pool_) {
            if (s >= 0 && static_cast<uint32_t>(s) >= start_slot) {
                borrowed_spare_slots_.push_back(s);
            } else {
                kept_spares.push_back(s);
            }
        }
        spare_pool_.swap(kept_spares);
    }
    {
        std::vector<int32_t> kept_free;
        kept_free.reserve(free_active_slots_.size());
        for (int32_t s : free_active_slots_) {
            if (s >= 0 && static_cast<uint32_t>(s) >= start_slot) {
                borrowed_tail_slots_.push_back(s);
            } else {
                kept_free.push_back(s);
            }
        }
        free_active_slots_.swap(kept_free);
    }

    uint32_t evicted = 0U;
    for (uint32_t s = start_slot; s < total_slots_; ++s) {
        const SlotOwner ow = slot_owners_[s];
        if (ow.layer >= 0 && ow.expert >= 0) {
            const auto l = static_cast<uint16_t>(ow.layer);
            const auto e = static_cast<uint16_t>(ow.expert);
            evicted_tail_owners_.emplace_back(l, e);
            h_expert_to_slot_[l][e] = -1;
            if (layer_resident_counts_[l] > 0U) {
                --layer_resident_counts_[l];
            }
            if (active_count_ > 0U) {
                --active_count_;
            }
            slot_owners_[s] = SlotOwner{-1, -1, 0ULL, step_clock_};
            borrowed_tail_slots_.push_back(static_cast<int32_t>(s));
            ++evicted;
        }
    }
    if (evicted > 0U) {
        mirror_all_maps_to_gpu();
    }
    return evicted;
}

uint32_t ExpertCache::refill_evicted_tail_slots(const PackLoader* pack,
                                                const TrunkExpertArena* arena) noexcept {
    if (!is_initialized()) {
        evicted_tail_owners_.clear();
        borrowed_tail_slots_.clear();
        borrowed_spare_slots_.clear();
        return 0U;
    }
    (void)flush_async_replacement();
    // Return quarantined spare slots back to spare_pool_ and borrowed tail slots to free_active_slots_
    for (int32_t s : borrowed_spare_slots_) {
        spare_pool_.push_back(s);
    }
    borrowed_spare_slots_.clear();
    for (int32_t s : borrowed_tail_slots_) {
        free_active_slots_.push_back(s);
    }
    borrowed_tail_slots_.clear();

    if (free_active_slots_.empty()) {
        evicted_tail_owners_.clear();
        return 0U;
    }
    const bool direct_htlb = (arena != nullptr && arena->is_loaded());
    uint32_t done = 0U;
    for (const auto& [l, e] : evicted_tail_owners_) {
        if (free_active_slots_.empty()) {
            break;
        }
        if (h_expert_to_slot_[l][e] >= 0) {
            continue;
        }
        const void* src = resolve_host_expert_ptr(l, e, pack, arena);
        if (src == nullptr) {
            continue;
        }
        const int32_t dst_slot = free_active_slots_.back();
        if (direct_htlb) {
            if (hipMemcpyAsync(slot_raw_device_ptr(dst_slot), src, kTrunkExpertStrideBytes,
                               hipMemcpyHostToDevice, stream_sdma_) != hipSuccess) {
                break;
            }
        } else {
            std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
            if (hipMemcpyAsync(slot_raw_device_ptr(dst_slot), h_dma_staging_buf_,
                               kTrunkExpertStrideBytes, hipMemcpyHostToDevice,
                               stream_sdma_) != hipSuccess ||
                hipStreamSynchronize(stream_sdma_) != hipSuccess) {
                break;
            }
        }
        free_active_slots_.pop_back();
        h_expert_to_slot_[l][e] = static_cast<int16_t>(dst_slot);
        ++layer_resident_counts_[l];
        ++active_count_;
        slot_owners_[static_cast<std::size_t>(dst_slot)] =
            SlotOwner{static_cast<int16_t>(l), static_cast<int16_t>(e), step_clock_, 0ULL};
        ++done;
    }
    if (direct_htlb && done > 0U) {
        if (ev_publish_ != nullptr &&
            hipEventRecord(ev_publish_, stream_sdma_) == hipSuccess) {
            sdma_event_recorded_.store(true, std::memory_order_release);
        }
        (void)hipStreamSynchronize(stream_sdma_);
    }
    evicted_tail_owners_.clear();
    if (done > 0U) {
        mirror_all_maps_to_gpu();
    }
    return done;
}

void ExpertCache::export_freq_ema(std::vector<uint32_t>* out) const {
    if (out == nullptr) return;
    out->resize(kTotalTrunkExperts);
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        std::memcpy(out->data() + static_cast<std::size_t>(l) * kNumExperts,
                    freq_ema_[l].data(),
                    kNumExperts * sizeof(uint32_t));
    }
}

void ExpertCache::reset_session_counts() noexcept {
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        session_counts_[l].fill(0U);
    }
    prev_step_queries_ = stats_.routed_queries;
    prev_step_hits_ = stats_.vram_hits;
    ema_recent_queries_ = 0ULL;
    ema_recent_hits_ = 0ULL;
}

void ExpertCache::export_session_counts(std::vector<uint32_t>* out) const {
    if (out == nullptr) return;
    out->resize(kTotalTrunkExperts);
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        std::memcpy(out->data() + static_cast<std::size_t>(l) * kNumExperts,
                    session_counts_[l].data(),
                    kNumExperts * sizeof(uint32_t));
    }
}

bool ExpertCache::start_overlapped_adapt_from_counts(const uint32_t* counts_40x256,
                                                     const PackLoader* pack,
                                                     const TrunkExpertArena* arena,
                                                     uint32_t max_swaps,
                                                     uint32_t min_delta,
                                                     bool skip_ema_blend) noexcept {
    if (!is_initialized() || (!skip_ema_blend && counts_40x256 == nullptr) ||
        max_swaps == 0U || active_count_ == 0U) {
        return false;
    }
    (void)flush_async_replacement();
    const bool direct_htlb = (arena != nullptr && arena->is_loaded());
    if (!direct_htlb || !lfu_worker_.joinable()) {
        return (!skip_ema_blend && counts_40x256 != nullptr)
                   ? (adapt_from_counts(counts_40x256, pack, arena, max_swaps, min_delta) > 0U)
                   : false;
    }

    if (!skip_ema_blend) {
        uint32_t max_c = 1U;
        for (uint32_t i = 0; i < kTotalTrunkExperts; ++i) {
            if (counts_40x256[i] > max_c) max_c = counts_40x256[i];
        }
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                const uint32_t c = counts_40x256[l * kNumExperts + e];
                const uint32_t scaled = static_cast<uint32_t>((static_cast<uint64_t>(c) * 4096ULL) / max_c);
                freq_ema_[l][e] = (freq_ema_[l][e] >> 2U) + scaled;
            }
        }
    }

    struct Cand { uint32_t freq; uint16_t l; uint16_t e; };
    std::vector<Cand> colds;
    std::vector<Cand> vics;
    colds.reserve(1024);
    vics.reserve(active_count_);
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const int16_t s = h_expert_to_slot_[l][e];
            const uint32_t f = freq_ema_[l][e];
            if (s < 0) {
                if (f > 0U) colds.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
            } else {
                vics.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
            }
        }
    }
    if (colds.empty() || vics.empty()) {
        return false;
    }
    const std::size_t k_sort = std::min<std::size_t>(max_swaps, colds.size());
    std::partial_sort(colds.begin(), colds.begin() + static_cast<std::ptrdiff_t>(k_sort),
                      colds.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.freq != b.freq) return a.freq > b.freq;
                          return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                      });
    std::sort(vics.begin(), vics.end(),
              [](const Cand& a, const Cand& b) {
                  if (a.freq != b.freq) return a.freq < b.freq;
                  return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
              });

    const std::size_t k_lim = std::min<std::size_t>(k_sort, vics.size());
    pending_batch_ops_.clear();
    pending_batch_ops_.reserve(k_lim);
    std::array<uint16_t, kNumBackboneLayers> sim_counts = layer_resident_counts_;
    std::size_t vi = 0U;
    for (std::size_t j = 0; j < k_lim && vi < vics.size(); ++j) {
        const Cand& cold = colds[j];
        while (vi < vics.size() && vics[vi].l != cold.l &&
               sim_counts[vics[vi].l] <= cfg_.min_quota_per_layer) {
            ++vi;
        }
        if (vi >= vics.size()) break;
        const Cand& vic = vics[vi];
        if (cold.freq <= vic.freq + min_delta) break;
        const int16_t slot = h_expert_to_slot_[vic.l][vic.e];
        if (slot < 0) { ++vi; continue; }
        const void* src = resolve_host_expert_ptr(cold.l, cold.e, pack, arena);
        if (src == nullptr) { ++vi; continue; }
        pending_batch_ops_.push_back(
            PendingBatchOp{cold.l, cold.e, vic.l, vic.e,
                           static_cast<int32_t>(slot), static_cast<int32_t>(slot), src});
        --sim_counts[vic.l];
        ++sim_counts[cold.l];
        ++vi;
    }
    if (pending_batch_ops_.empty()) {
        return false;
    }

    // Unmap all selected coldest victim slots BEFORE tail prefill so compute never reads them
    // while lfu_worker_ streams the replacement hot experts into those slots on stream_sdma_.
    for (const auto& op : pending_batch_ops_) {
        h_expert_to_slot_[op.vl][op.ve] = -1;
        if (layer_resident_counts_[op.vl] > 0U) --layer_resident_counts_[op.vl];
        if (active_count_ > 0U) --active_count_;
        slot_owners_[static_cast<std::size_t>(op.dst_slot)] =
            SlotOwner{-1, -1, 0ULL, step_clock_};
        ++stats_.async_swaps_enqueued;
    }
    mirror_all_maps_to_gpu();

    batch_is_overlapped_adapt_ = true;
    batch_commit_step_ = 0ULL;
    {
        std::lock_guard<std::mutex> lk(lfu_mu_);
        batch_state_.store(1, std::memory_order_release);
    }
    lfu_cv_.notify_one();
    return true;
}

bool ExpertCache::finish_overlapped_adapt() noexcept {
    if (!batch_is_overlapped_adapt_) {
        return false;
    }
    int bst = batch_state_.load(std::memory_order_acquire);
    if (bst == 1) {
        std::unique_lock<std::mutex> lk(lfu_mu_);
        lfu_done_cv_.wait(lk, [&]() {
            return batch_state_.load(std::memory_order_acquire) != 1;
        });
        bst = batch_state_.load(std::memory_order_acquire);
    }
    bool committed = false;
    if (bst == 2) {
        for (const auto& op : pending_batch_ops_) {
            h_expert_to_slot_[op.nl][op.ne] = static_cast<int16_t>(op.dst_slot);
            ++layer_resident_counts_[op.nl];
            ++active_count_;
            slot_owners_[static_cast<std::size_t>(op.dst_slot)] =
                SlotOwner{static_cast<int16_t>(op.nl), static_cast<int16_t>(op.ne), step_clock_, 0ULL};
            ++stats_.async_swaps_committed;
        }
        committed = !pending_batch_ops_.empty();
    } else if (bst == 3) {
        if (stream_sdma_ != nullptr) {
            (void)hipStreamSynchronize(stream_sdma_);
        }
        for (const auto& op : pending_batch_ops_) {
            if (op.dst_slot >= 0) {
                free_active_slots_.push_back(op.dst_slot);
            }
        }
    }
    pending_batch_ops_.clear();
    batch_is_overlapped_adapt_ = false;
    batch_commit_step_ = 0ULL;
    batch_state_.store(0, std::memory_order_release);
    if (committed) {
        mirror_all_maps_to_gpu();
    }
    return committed;
}

bool ExpertCache::enqueue_batch_from_ema_locked(const PackLoader* pack,
                                                const TrunkExpertArena* arena,
                                                uint32_t eff_cap,
                                                uint32_t eff_hyst,
                                                uint64_t commit_step) noexcept {
    const bool direct_htlb = (arena != nullptr && arena->is_loaded());
    const bool use_rotating_spares = direct_htlb && !spare_pool_.empty();
    const std::size_t max_this_batch = use_rotating_spares
        ? std::min<std::size_t>(eff_cap, spare_pool_.size())
        : static_cast<std::size_t>(eff_cap);
    if (max_this_batch == 0U || active_count_ == 0U) {
        return false;
    }

    struct Cand { uint32_t freq; uint16_t l; uint16_t e; };
    std::vector<Cand> colds;
    std::vector<Cand> vics;
    colds.reserve(512);
    vics.reserve(active_count_);
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const int16_t s = h_expert_to_slot_[l][e];
            const uint32_t f = freq_ema_[l][e];
            if (s < 0) {
                if (f > 0U) {
                    colds.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
                }
            } else {
                const auto& ow = slot_owners_[static_cast<std::size_t>(s)];
                if (ow.promoted_step == 0ULL ||
                    (step_clock_ - ow.promoted_step) >= cfg_.lfu_cooldown_steps) {
                    vics.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
                }
            }
        }
    }
    if (colds.empty() || vics.empty()) {
        return false;
    }
    const std::size_t k_lim = std::min<std::size_t>(max_this_batch, std::min(colds.size(), vics.size()));
    std::partial_sort(colds.begin(), colds.begin() + static_cast<std::ptrdiff_t>(k_lim), colds.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.freq != b.freq) return a.freq > b.freq;
                          return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                      });
    const std::size_t v_sort = cfg_.preserve_layer_quotas_online
        ? vics.size()
        : std::min<std::size_t>(k_lim + 64U, vics.size());
    std::partial_sort(vics.begin(), vics.begin() + static_cast<std::ptrdiff_t>(v_sort), vics.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.freq != b.freq) return a.freq < b.freq;
                          return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                      });

    struct SwapOp { uint16_t nl; uint16_t ne; uint16_t vl; uint16_t ve; int16_t slot; };
    std::vector<SwapOp> ops;
    ops.reserve(k_lim);
    std::array<uint16_t, kNumBackboneLayers> sim_counts = layer_resident_counts_;
    std::vector<uint8_t> vic_used(v_sort, 0U);
    for (std::size_t ci = 0; ci < k_lim; ++ci) {
        const Cand& cold = colds[ci];
        std::size_t chosen_vi = v_sort;
        for (std::size_t vi = 0; vi < v_sort; ++vi) {
            if (vic_used[vi] != 0U) continue;
            const Cand& vic = vics[vi];
            if (cold.freq < vic.freq + eff_hyst) {
                break;  // vics is sorted ascending by freq: no later victim can qualify
            }
            if (vic.l != cold.l && sim_counts[vic.l] <= cfg_.min_quota_per_layer) {
                continue;
            }
            if (cfg_.preserve_layer_quotas_online && vic.l != cold.l) {
                continue;
            }
            if (h_expert_to_slot_[vic.l][vic.e] < 0) {
                vic_used[vi] = 1U;
                continue;
            }
            chosen_vi = vi;
            break;
        }
        if (chosen_vi >= v_sort) {
            if (!cfg_.preserve_layer_quotas_online) {
                // Check if even the coldest remaining victim fails hysteresis
                bool any_hyst = false;
                for (std::size_t vi = 0; vi < v_sort; ++vi) {
                    if (vic_used[vi] == 0U) {
                        any_hyst = (cold.freq >= vics[vi].freq + eff_hyst);
                        break;
                    }
                }
                if (!any_hyst) break;
            }
            continue;
        }
        const Cand& vic = vics[chosen_vi];
        const int16_t slot = h_expert_to_slot_[vic.l][vic.e];
        vic_used[chosen_vi] = 1U;
        ops.push_back(SwapOp{cold.l, cold.e, vic.l, vic.e, slot});
        --sim_counts[vic.l];
        ++sim_counts[cold.l];
    }
    if (ops.empty()) {
        return false;
    }

    if (use_rotating_spares && lfu_worker_.joinable()) {
        pending_batch_ops_.clear();
        pending_batch_ops_.reserve(ops.size());
        for (const auto& op : ops) {
            if (spare_pool_.empty()) break;
            const void* src = resolve_host_expert_ptr(op.nl, op.ne, pack, arena);
            if (src == nullptr) continue;
            const int32_t dst_slot = spare_pool_.back();
            spare_pool_.pop_back();
            pending_batch_ops_.push_back(
                PendingBatchOp{op.nl, op.ne, op.vl, op.ve, dst_slot, static_cast<int32_t>(op.slot), src});
            ++stats_.async_swaps_enqueued;
        }
        if (pending_batch_ops_.empty()) {
            return false;
        }
        batch_commit_step_ = commit_step;
        {
            std::lock_guard<std::mutex> lk(lfu_mu_);
            batch_state_.store(1, std::memory_order_release);
        }
        lfu_cv_.notify_one();
        return true;
    }

    for (const auto& op : ops) {
        const void* src = resolve_host_expert_ptr(op.nl, op.ne, pack, arena);
        if (src == nullptr) continue;
        std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
        if (hipMemcpyAsync(slot_raw_device_ptr(op.slot), h_dma_staging_buf_, kTrunkExpertStrideBytes,
                           hipMemcpyHostToDevice, stream_sdma_) != hipSuccess ||
            hipStreamSynchronize(stream_sdma_) != hipSuccess) {
            break;
        }
        h_expert_to_slot_[op.vl][op.ve] = -1;
        --layer_resident_counts_[op.vl];
        h_expert_to_slot_[op.nl][op.ne] = op.slot;
        ++layer_resident_counts_[op.nl];
        slot_owners_[static_cast<std::size_t>(op.slot)] =
            SlotOwner{static_cast<int16_t>(op.nl), static_cast<int16_t>(op.ne), step_clock_, 0ULL};
        ++stats_.async_swaps_enqueued;
        ++stats_.async_swaps_committed;
    }
    mirror_all_maps_to_gpu();
    return true;
}

uint32_t ExpertCache::adapt_from_counts(const uint32_t* counts_40x256,
                                        const PackLoader* pack,
                                        const TrunkExpertArena* arena,
                                        uint32_t max_swaps,
                                        uint32_t min_delta) noexcept {
    if (!is_initialized() || counts_40x256 == nullptr ||
        (active_count_ == 0U && free_active_slots_.empty() && borrowed_tail_slots_.empty())) {
        return 0U;
    }
    (void)flush_async_replacement();
    for (int32_t s : borrowed_spare_slots_) {
        spare_pool_.push_back(s);
    }
    borrowed_spare_slots_.clear();
    for (int32_t s : borrowed_tail_slots_) {
        free_active_slots_.push_back(s);
    }
    borrowed_tail_slots_.clear();
    uint32_t max_c = 1U;
    for (uint32_t i = 0; i < kTotalTrunkExperts; ++i) {
        if (counts_40x256[i] > max_c) max_c = counts_40x256[i];
    }
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const uint32_t c = counts_40x256[l * kNumExperts + e];
            const uint32_t scaled = static_cast<uint32_t>((static_cast<uint64_t>(c) * 4096ULL) / max_c);
            freq_ema_[l][e] = (freq_ema_[l][e] >> 2U) + scaled;
        }
    }
    struct Cand { uint32_t freq; uint16_t l; uint16_t e; };
    std::vector<Cand> colds;
    std::vector<Cand> vics;
    colds.reserve(1024);
    vics.reserve(active_count_);
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const int16_t s = h_expert_to_slot_[l][e];
            const uint32_t f = freq_ema_[l][e];
            if (s < 0) {
                if (f > 0U) colds.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
            } else {
                vics.push_back(Cand{f, static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
            }
        }
    }
    const std::size_t need_cold = free_active_slots_.size() + max_swaps;
    const std::size_t k_sort = std::min<std::size_t>(need_cold, colds.size());
    if (k_sort > 0U) {
        std::partial_sort(colds.begin(), colds.begin() + static_cast<std::ptrdiff_t>(k_sort),
                          colds.end(),
                          [](const Cand& a, const Cand& b) {
                              if (a.freq != b.freq) return a.freq > b.freq;
                              return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                          });
    }

    const bool direct_htlb = (arena != nullptr && arena->is_loaded());
    uint32_t done = 0U;
    std::size_t ci = 0U;

    auto fill_free_slot = [&](uint16_t nl, uint16_t ne) -> bool {
        if (free_active_slots_.empty() || h_expert_to_slot_[nl][ne] >= 0) {
            return false;
        }
        const void* src = resolve_host_expert_ptr(nl, ne, pack, arena);
        if (src == nullptr) {
            return false;
        }
        const int32_t dst_slot = free_active_slots_.back();
        if (direct_htlb) {
            if (hipMemcpyAsync(slot_raw_device_ptr(dst_slot), src, kTrunkExpertStrideBytes,
                               hipMemcpyHostToDevice, stream_sdma_) != hipSuccess) {
                return false;
            }
        } else {
            std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
            if (hipMemcpyAsync(slot_raw_device_ptr(dst_slot), h_dma_staging_buf_,
                               kTrunkExpertStrideBytes, hipMemcpyHostToDevice,
                               stream_sdma_) != hipSuccess ||
                hipStreamSynchronize(stream_sdma_) != hipSuccess) {
                return false;
            }
        }
        free_active_slots_.pop_back();
        h_expert_to_slot_[nl][ne] = static_cast<int16_t>(dst_slot);
        ++layer_resident_counts_[nl];
        ++active_count_;
        slot_owners_[static_cast<std::size_t>(dst_slot)] =
            SlotOwner{static_cast<int16_t>(nl), static_cast<int16_t>(ne), step_clock_, 0ULL};
        ++stats_.async_swaps_enqueued;
        ++stats_.async_swaps_committed;
        ++done;
        return true;
    };
    while (!free_active_slots_.empty() && ci < k_sort) {
        (void)fill_free_slot(colds[ci].l, colds[ci].e);
        ++ci;
    }
    for (const auto& [el, ee] : evicted_tail_owners_) {
        if (free_active_slots_.empty()) break;
        (void)fill_free_slot(el, ee);
    }
    evicted_tail_owners_.clear();

    if (max_swaps > 0U && ci < k_sort && !vics.empty()) {
        std::sort(vics.begin(), vics.end(),
                  [](const Cand& a, const Cand& b) {
                      if (a.freq != b.freq) return a.freq < b.freq;
                      return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                  });

        struct SwapOp { uint16_t nl; uint16_t ne; uint16_t vl; uint16_t ve; int16_t slot; };
        std::vector<SwapOp> ops;
        const std::size_t rem_colds = k_sort - ci;
        const std::size_t k_lim = std::min<std::size_t>(max_swaps, std::min(rem_colds, vics.size()));
        ops.reserve(k_lim);
        std::array<uint16_t, kNumBackboneLayers> sim_counts = layer_resident_counts_;
        std::size_t vi = 0U;
        for (std::size_t j = 0; j < k_lim && vi < vics.size(); ++j) {
            const Cand& cold = colds[ci + j];
            while (vi < vics.size() && vics[vi].l != cold.l &&
                   sim_counts[vics[vi].l] <= cfg_.min_quota_per_layer) {
                ++vi;
            }
            if (vi >= vics.size()) break;
            const Cand& vic = vics[vi];
            if (cold.freq <= vic.freq + min_delta) break;
            const int16_t slot = h_expert_to_slot_[vic.l][vic.e];
            if (slot < 0) { ++vi; continue; }
            ops.push_back(SwapOp{cold.l, cold.e, vic.l, vic.e, slot});
            --sim_counts[vic.l];
            ++sim_counts[cold.l];
            ++vi;
        }
        for (const auto& op : ops) {
            const void* src = resolve_host_expert_ptr(op.nl, op.ne, pack, arena);
            if (src == nullptr) continue;
            if (direct_htlb) {
                if (hipMemcpyAsync(slot_raw_device_ptr(op.slot), src, kTrunkExpertStrideBytes,
                                   hipMemcpyHostToDevice, stream_sdma_) != hipSuccess) {
                    break;
                }
            } else {
                std::memcpy(h_dma_staging_buf_, src, kTrunkExpertStrideBytes);
                if (hipMemcpyAsync(slot_raw_device_ptr(op.slot), h_dma_staging_buf_,
                                   kTrunkExpertStrideBytes, hipMemcpyHostToDevice,
                                   stream_sdma_) != hipSuccess ||
                    hipStreamSynchronize(stream_sdma_) != hipSuccess) {
                    break;
                }
            }
            h_expert_to_slot_[op.vl][op.ve] = -1;
            --layer_resident_counts_[op.vl];
            h_expert_to_slot_[op.nl][op.ne] = op.slot;
            ++layer_resident_counts_[op.nl];
            slot_owners_[static_cast<std::size_t>(op.slot)] =
                SlotOwner{static_cast<int16_t>(op.nl), static_cast<int16_t>(op.ne), step_clock_, 0ULL};
            ++stats_.async_swaps_enqueued;
            ++stats_.async_swaps_committed;
            ++done;
        }
    }
    if (direct_htlb && done > 0U) {
        if (ev_publish_ != nullptr &&
            hipEventRecord(ev_publish_, stream_sdma_) == hipSuccess) {
            sdma_event_recorded_.store(true, std::memory_order_release);
        }
        (void)hipStreamSynchronize(stream_sdma_);
    }
    if (done > 0U) {
        mirror_all_maps_to_gpu();
    }
    return done;
}

Q8_0SView ExpertCache::slot_gate_up_view(int32_t slot) const noexcept {
    if (slot < 0 || static_cast<uint32_t>(slot) >= total_slots_ || d_slots_base_ == nullptr) {
        return {};
    }
    const uint8_t* base =
        d_slots_base_ + static_cast<std::size_t>(slot) * kTrunkExpertStrideBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(base);
    v.d_plane = reinterpret_cast<const fp16_t*>(base + kTrunkExpertGateUpQsBytes);
    v.w_sum_plane = nullptr;
    v.rows = 2U * kExpertFfnDim;  // 1024
    v.cols = kHiddenDim;          // 2048
    return v;
}

Q8_0SView ExpertCache::slot_down_view(int32_t slot) const noexcept {
    if (slot < 0 || static_cast<uint32_t>(slot) >= total_slots_ || d_slots_base_ == nullptr) {
        return {};
    }
    const uint8_t* base =
        d_slots_base_ + static_cast<std::size_t>(slot) * kTrunkExpertStrideBytes +
        kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(base);
    v.d_plane = reinterpret_cast<const fp16_t*>(base + kTrunkExpertDownQsBytes);
    v.w_sum_plane = nullptr;
    v.rows = kHiddenDim;     // 2048
    v.cols = kExpertFfnDim;  // 512
    return v;
}

}  // namespace xcal
