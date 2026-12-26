#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "xcal/server_backend.hpp"
#include "xcal/telemetry.hpp"

namespace {

volatile sig_atomic_t g_shutdown_signal = 0;

void handle_shutdown_signal(int sig) noexcept {
    g_shutdown_signal = static_cast<sig_atomic_t>(sig);
}

bool path_exists(const std::string& p) noexcept {
    struct stat st{};
    return (!p.empty() && ::stat(p.c_str(), &st) == 0);
}

void print_banner(const xcal::ServerConfig& cfg, std::size_t nvme_sessions_found) {
    const xcal::GpuSysfsSnapshot gpu = xcal::read_gpu_sysfs();
    const xcal::HostMemSnapshot host = xcal::read_host_mem();

    std::printf("================================================================\n");
    std::printf(" Excalibur Inference Server (Qwen4-35B-A3B UD-Q8_K_XL / gfx1101)\n");
    std::printf("================================================================\n");
    std::printf("  listen       : http://%s:%u\n", cfg.http.host.c_str(),
                static_cast<unsigned>(cfg.http.port));
    std::printf("  model        : %s (owned_by=%s)\n",
                cfg.http.model_id.c_str(), cfg.http.owned_by.c_str());
    std::printf("  pack_dir     : %s\n", cfg.engine.pack_dir.c_str());
    std::printf("  vision       : %s (mmproj=%s)\n",
                xcal::vision_mode_name(cfg.engine.mmproj_path.empty() ? xcal::VisionMode::kOff : cfg.engine.vision_mode),
                cfg.engine.mmproj_path.empty() ? "<disabled>" : cfg.engine.mmproj_path.c_str());
    std::printf("  tier / ctx   : %u tokens (VRAM KV window %u, kv=%s [%zu B/tok])\n",
                cfg.engine.custom_max_seq_len, cfg.engine.custom_vram_kv_window,
                xcal::kv_precision_name(cfg.engine.kv_precision),
                xcal::kv_cell_bytes(cfg.engine.kv_precision));
    std::printf("  hot_experts  : %u active slots (online_lfu=%s, sched=%s)\n",
                cfg.engine.active_hot_expert_slots,
                cfg.engine.enable_online_lfu ? "on" : "off",
                xcal::sched_mode_name(cfg.engine.sched_mode));
    std::printf("  mtp          : %s (steps=%u, min_p=%.3f, vocab65k=%s, suffix=%s, gpu_slots=%u)\n",
                cfg.enable_mtp ? "on" : "off",
                cfg.mtp.max_draft_steps,
                cfg.mtp.draft_min_p_threshold,
                cfg.mtp.use_draft_vocab_65k ? "on" : "off",
                cfg.mtp.enable_suffix_copy ? "on" : "off",
                cfg.mtp.num_gpu_expert_slots);
    std::printf("  auth         : %s\n",
                cfg.http.api_key.empty() ? "disabled (local only)" : "enabled (bearer/x-api-key)");
    std::printf("  prefix_cache : %u RAM slots (cap %.1f GiB, host_kv_ram=%s), NVMe='%s' (disk_cap %.1f GiB, %zu hydrated sessions)\n",
                cfg.prefix_cache.max_ram_slots,
                static_cast<double>(cfg.prefix_cache.max_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                cfg.prefix_cache.store_host_kv_in_ram ? "on" : "off",
                cfg.prefix_cache.nvme_hydration_dir.c_str(),
                static_cast<double>(cfg.prefix_cache.max_nvme_bytes) / (1024.0 * 1024.0 * 1024.0),
                nvme_sessions_found);
    if (gpu.valid) {
        std::printf("  hardware     : VRAM %.1f/%.1f MiB | GTT %.2f MiB | Huge2M %llu/%llu | Swap %llu KiB\n",
                    gpu.vram_used_mib(),
                    gpu.vram_total_mib(),
                    gpu.gtt_used_mib(),
                    static_cast<unsigned long long>(host.hugepages_2m_free),
                    static_cast<unsigned long long>(host.hugepages_2m_total),
                    static_cast<unsigned long long>(host.vm_swap_kib));
    }
    std::printf("================================================================\n");
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    xcal::ServerConfig cfg = xcal::ServerConfig::make_default();
    std::string err;

    if (!xcal::parse_server_cli_args(argc, argv, &cfg, &err)) {
        std::fprintf(stderr, "FATAL: %s\n\n%s", err.c_str(),
                     xcal::format_server_cli_usage(argv[0]).c_str());
        return 1;
    }
    if (cfg.show_help) {
        std::printf("%s", xcal::format_server_cli_usage(argv[0]).c_str());
        return 0;
    }

    if (cfg.dry_run_config) {
        std::printf("%s", xcal::format_server_config_summary(cfg).c_str());
        const bool pack_ok = path_exists(cfg.engine.pack_dir + "/vocab.xcal");
        std::printf("pack_vocab_exists=%s\n", pack_ok ? "true" : "false");
        return 0;
    }

    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    ::signal(SIGPIPE, SIG_IGN);

    std::printf("[xcal-server] Starting up (config='%s')...\n",
                cfg.config_file_path.empty() ? "<defaults/cli>" : cfg.config_file_path.c_str());
    if (cfg.engine.vision_mode != xcal::VisionMode::kOff) {
        if (cfg.engine.mmproj_path.empty()) {
            std::printf("[xcal-server] Vision mode degraded to 'off' (no mmproj path configured).\n");
            cfg.engine.vision_mode = xcal::VisionMode::kOff;
        } else if (!path_exists(cfg.engine.mmproj_path)) {
            std::fprintf(stderr,
                         "[xcal-server] WARN: mmproj file '%s' not found; degrading vision mode to 'off' (text-only startup unaffected).\n",
                         cfg.engine.mmproj_path.c_str());
            cfg.engine.mmproj_path.clear();
            cfg.engine.vision_mode = xcal::VisionMode::kOff;
        }
    }
    std::fflush(stdout);

    // 1. Initialize 40-layer Trunk Engine with headroom for MtpDrafter + blk.40 GPU BF16 slots
    if (cfg.enable_mtp && cfg.mtp.max_draft_steps > 0U) {
        const std::size_t mtp_reserve =
            28ULL * 1024ULL * 1024ULL +
            static_cast<std::size_t>(cfg.mtp.num_gpu_expert_slots) * xcal::kMtpExpertBf16StrideBytes;
        if (cfg.engine.extra_vram_reserve_bytes < mtp_reserve) {
            cfg.engine.extra_vram_reserve_bytes = mtp_reserve;
        }
    }
    xcal::Engine engine;
    if (!engine.init(cfg.engine, &err)) {
        std::fprintf(stderr, "FATAL: Engine::init failed: %s\n", err.c_str());
        return 1;
    }

    // 2. Optionally attach lean zero-duplicate MtpDrafter (shares blk.40 dense weights,
    //    StateManager, LM Head, 65K vocab, idx_raw ring, and Tier-512K host_kv staging!)
    xcal::MtpDrafter mtp_drafter;
    if (cfg.enable_mtp && cfg.mtp.max_draft_steps > 0U) {
        cfg.mtp.max_seq_len = engine.state_manager().max_seq_len();
        cfg.mtp.vram_kv_window = engine.state_manager().vram_kv_window();
        cfg.mtp.kv_precision = engine.state_manager().kv_precision();
        const uint32_t* ext_vocab65k =
            cfg.mtp.use_draft_vocab_65k ? engine.device_draft_vocab_65k() : nullptr;
        xcal::QsaLayerWeightsGpu ext_qsa{};
        xcal::MtpNextnWeightsGpu ext_nextn{};
        const bool have_lean_views = engine.mtp_blk40_dense_views(&ext_qsa, &ext_nextn);
        const xcal::QsaKvCacheView& kv40 = engine.qsa_kv_view_by_slot(xcal::kNumBackboneQsaLayers);
        if (!mtp_drafter.init(engine.pack(),
                              engine.host_embd(),
                              &engine.cpu_pool(),
                              cfg.mtp,
                              &engine.state_manager(),
                              &engine.output_lm_head_q8(),
                              ext_vocab65k,
                              &err,
                              have_lean_views ? &ext_qsa : nullptr,
                              have_lean_views ? &ext_nextn : nullptr,
                              kv40.d_idx_k_raw,
                              kv40.d_idx_pos_4d,
                              kv40.idx_raw_cap)) {
            std::fprintf(stderr, "FATAL: MtpDrafter::init failed: %s\n", err.c_str());
            engine.release();
            return 1;
        }
        mtp_drafter.bind_host_kv_staging(engine.shared_dma_ring_host_base(),
                                         engine.shared_dma_ring_bytes(),
                                         engine.decode_cold_kv_slab_dev(),
                                         engine.decode_cold_kv_slab_bytes());
    }

    // 3. Initialize 8-slot RAM LRU PrefixCache + optional NVMe Hydration discovery on boot
    //    (shares Engine::shared_dma_ring_ -> 0 B extra GTT!)
    xcal::PrefixCache prefix_cache;
    if (cfg.prefix_cache.model_fingerprint == 0U) {
        cfg.prefix_cache.model_fingerprint =
            xcal::compute_state_fingerprint(engine.state_manager().config());
    }
    cfg.prefix_cache.auto_discover_nvme_on_init = cfg.hydrate_on_start;
    cfg.prefix_cache.external_dma_ring_host = engine.shared_dma_ring_host_base();
    cfg.prefix_cache.external_dma_ring_bytes = engine.shared_dma_ring_bytes();
    cfg.prefix_cache.dma_cpu_pool = &engine.cpu_pool();
    if (!prefix_cache.init(cfg.prefix_cache, &err)) {
        std::fprintf(stderr, "FATAL: PrefixCache::init failed: %s\n", err.c_str());
        mtp_drafter.release();
        engine.release();
        return 1;
    }
    const xcal::PrefixCacheStats pstats = prefix_cache.stats();

    // 4. Construct ExcaliburBackend and start HTTP/1.1 + SSE server (ready flips true last)
    xcal::ExcaliburBackend::Config bcfg{};
    bcfg.enable_mtp = cfg.enable_mtp && mtp_drafter.is_initialized();
    bcfg.max_draft_steps = cfg.mtp.max_draft_steps;
    bcfg.allow_mtp_with_penalties = cfg.allow_mtp_with_penalties;
    bcfg.checkpoint_min_new_tokens = cfg.checkpoint_min_new_tokens;
    bcfg.save_checkpoint_after_prefill = cfg.save_checkpoint_after_prefill;
    bcfg.save_checkpoint_after_generation = cfg.save_checkpoint_after_generation;
    bcfg.persist_on_shutdown = cfg.persist_on_shutdown;
    bcfg.log_timings_stderr = true;

    xcal::ExcaliburBackend backend(&engine,
                                   mtp_drafter.is_initialized() ? &mtp_drafter : nullptr,
                                   &prefix_cache,
                                   bcfg);

    xcal::HttpServer server;
    if (!server.start(cfg.http, &backend, &engine.tokenizer(), /*initial_ready=*/false, &err)) {
        std::fprintf(stderr, "FATAL: HttpServer::start failed: %s\n", err.c_str());
        prefix_cache.release();
        mtp_drafter.release();
        engine.release();
        return 1;
    }

    // Flip readiness strictly after Engine + MTP + PrefixCache + bind succeed
    server.set_ready(true);
    cfg.http.port = server.bound_port();
    cfg.engine.active_hot_expert_slots = engine.expert_cache().max_active_slots();
    cfg.engine.sched_mode = engine.active_sched_mode();
    print_banner(cfg, pstats.indexed_nvme_sessions);

    // 4.5. Post-ready low-priority background sequential warmup for 20.27 GiB ple_ngram.gguf
    //      First releases dead startup Page Cache from already-copied HugeTLB/VRAM/THP pack files
    //      (~37.4 GiB) so Linux MGLRU keeps 100% of ple_ngram.gguf resident with zero eviction!
    std::atomic<bool> stop_ple_warmup{false};
    std::thread ple_warmup_thread;
    {
        const int ple_fd = engine.pack().file_fd(xcal::PackFileKind::kShard2Direct);
        const uint8_t* ple_base = engine.pack().file_base(xcal::PackFileKind::kShard2Direct);
        const std::size_t ple_size = engine.pack().file_mapped_size(xcal::PackFileKind::kShard2Direct);
        const int trunk_fd = engine.pack().file_fd(xcal::PackFileKind::kExpertsTrunk);
        const std::size_t trunk_sz = engine.pack().file_mapped_size(xcal::PackFileKind::kExpertsTrunk);
        const int dense_fd = engine.pack().file_fd(xcal::PackFileKind::kDenseGpu);
        const std::size_t dense_sz = engine.pack().file_mapped_size(xcal::PackFileKind::kDenseGpu);
        const int mtp_fd = engine.pack().file_fd(xcal::PackFileKind::kExpertsMtp);
        const std::size_t mtp_sz = engine.pack().file_mapped_size(xcal::PackFileKind::kExpertsMtp);
        const bool trunk_in_hp = engine.config().load_hugepage_trunk_arena;
        const bool mtp_in_thp = cfg.enable_mtp && cfg.mtp.stage_cpu_experts_thp;

        const xcal::HostMemSnapshot hmem = xcal::read_host_mem();
        const uint64_t avail_bytes = hmem.mem_available_kib * 1024ULL;
        constexpr uint64_t kWarmupHeadroomBytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
        if (ple_fd >= 0 && ple_base != nullptr && ple_size > 0U &&
            avail_bytes > (static_cast<uint64_t>(ple_size) + kWarmupHeadroomBytes)) {
            ple_warmup_thread = std::thread([ple_fd, ple_base, ple_size,
                                             trunk_fd, trunk_sz, trunk_in_hp,
                                             dense_fd, dense_sz,
                                             mtp_fd, mtp_sz, mtp_in_thp,
                                             &stop_ple_warmup]() noexcept {
#if defined(SYS_gettid)
                const long tid = ::syscall(SYS_gettid);
                if (tid > 0) {
                    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
                }
#endif
                const auto tw0 = std::chrono::steady_clock::now();
                // Evict dead Page Cache of files already copied into HugeTLB / VRAM / THP
                if (trunk_in_hp && trunk_fd >= 0 && trunk_sz > 0U) {
                    (void)::posix_fadvise(trunk_fd, 0, static_cast<off_t>(trunk_sz), POSIX_FADV_DONTNEED);
                }
                if (dense_fd >= 0 && dense_sz > 0U) {
                    (void)::posix_fadvise(dense_fd, 0, static_cast<off_t>(dense_sz), POSIX_FADV_DONTNEED);
                }
                if (mtp_in_thp && mtp_fd >= 0 && mtp_sz > 0U) {
                    (void)::posix_fadvise(mtp_fd, 0, static_cast<off_t>(mtp_sz), POSIX_FADV_DONTNEED);
                }

                (void)::posix_fadvise(ple_fd, 0, static_cast<off_t>(ple_size), POSIX_FADV_SEQUENTIAL);

                // 4-way low-priority parallel sequential scan (skips chunks already 100% resident!)
                constexpr uint32_t kNumWarmupThreads = 4U;
                constexpr std::size_t kReadChunk = 4ULL * 1024ULL * 1024ULL;
                constexpr std::size_t kPagesPerChunk = kReadChunk / 4096ULL;
                std::atomic<bool> aborted{false};
                std::atomic<std::size_t> total_done{0U};

                auto scan_stripe = [&](uint32_t wi) noexcept {
#if defined(SYS_gettid)
                    const long wtid = ::syscall(SYS_gettid);
                    if (wtid > 0) {
                        (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(wtid), 10);
                    }
#endif
                    const std::size_t stripe_raw = (ple_size + kNumWarmupThreads - 1U) / kNumWarmupThreads;
                    const std::size_t stripe = (stripe_raw + 4095ULL) & ~4095ULL;
                    const std::size_t beg = static_cast<std::size_t>(wi) * stripe;
                    const std::size_t end = std::min<std::size_t>(ple_size, beg + stripe);
                    if (beg >= end) return;

                    std::vector<uint8_t> buf(kReadChunk);
                    std::vector<unsigned char> mc_vec(kPagesPerChunk + 1U, 0U);
                    std::size_t off = beg;
                    while (off < end) {
                        if (stop_ple_warmup.load(std::memory_order_acquire) ||
                            aborted.load(std::memory_order_acquire) ||
                            g_shutdown_signal != 0) {
                            aborted.store(true, std::memory_order_release);
                            return;
                        }
                        const std::size_t to_read = std::min<std::size_t>(kReadChunk, end - off);
                        bool all_resident = false;
                        if (::mincore(const_cast<uint8_t*>(ple_base + off), to_read, mc_vec.data()) == 0) {
                            const std::size_t npg = (to_read + 4095ULL) / 4096ULL;
                            all_resident = true;
                            for (std::size_t pg = 0U; pg < npg; ++pg) {
                                if ((mc_vec[pg] & 1U) == 0U) {
                                    all_resident = false;
                                    break;
                                }
                            }
                        }
                        if (all_resident) {
                            total_done.fetch_add(to_read, std::memory_order_relaxed);
                            off += to_read;
                            continue;
                        }
                        if (off + to_read < end) {
                            const std::size_t next_ra = std::min<std::size_t>(kReadChunk, end - (off + to_read));
                            (void)::readahead(ple_fd, static_cast<off64_t>(off + to_read), next_ra);
                        }
                        std::size_t done = 0U;
                        while (done < to_read) {
                            const ssize_t n = ::pread(ple_fd, buf.data() + done, to_read - done,
                                                      static_cast<off_t>(off + done));
                            if (n > 0) {
                                done += static_cast<std::size_t>(n);
                            } else if (n < 0 && errno == EINTR) {
                                continue;
                            } else {
                                aborted.store(true, std::memory_order_release);
                                return;
                            }
                        }
                        total_done.fetch_add(done, std::memory_order_relaxed);
                        off += done;
                    }
                };

                std::thread workers[kNumWarmupThreads - 1U];
                for (uint32_t w = 1U; w < kNumWarmupThreads; ++w) {
                    workers[w - 1U] = std::thread(scan_stripe, w);
                }
                scan_stripe(0U);
                for (auto& t : workers) {
                    if (t.joinable()) t.join();
                }

                (void)::posix_fadvise(ple_fd, 0, static_cast<off_t>(ple_size), POSIX_FADV_RANDOM);
                (void)::madvise(const_cast<uint8_t*>(ple_base), ple_size, MADV_RANDOM);
                if (!aborted.load(std::memory_order_acquire)) {
                    const double sec = std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - tw0)
                                           .count();
                    const xcal::HostMemSnapshot h_after = xcal::read_host_mem();
                    std::printf("[ple-warmup] warmed %.2f GiB in %.2fs (MemAvail=%.2f GiB)\n",
                                static_cast<double>(total_done.load(std::memory_order_relaxed)) /
                                    (1024.0 * 1024.0 * 1024.0),
                                sec,
                                static_cast<double>(h_after.mem_available_kib) / (1024.0 * 1024.0));
                    std::fflush(stdout);
                }
            });
        }
    }

    // 5. Wait for SIGINT / SIGTERM
    while (g_shutdown_signal == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::printf("\n[xcal-server] Signal %d received, shutting down gracefully...\n",
                static_cast<int>(g_shutdown_signal));
    std::fflush(stdout);

    stop_ple_warmup.store(true, std::memory_order_release);
    if (ple_warmup_thread.joinable()) {
        ple_warmup_thread.join();
    }

    server.set_ready(false);
    server.stop();

    if (cfg.persist_on_shutdown) {
        std::string flushed_path;
        std::string flush_err;
        if (backend.persist_active_session_on_shutdown(&flushed_path, &flush_err)) {
            if (!flushed_path.empty()) {
                std::printf("[xcal-server] Persisted active session to '%s'\n",
                            flushed_path.c_str());
            }
        } else {
            std::fprintf(stderr, "[xcal-server] WARN: shutdown session persist failed: %s\n",
                         flush_err.c_str());
        }
    }

    prefix_cache.release();
    mtp_drafter.release();
    engine.release();

    std::printf("[xcal-server] Shutdown complete.\n");
    std::fflush(stdout);
    return 0;
}
