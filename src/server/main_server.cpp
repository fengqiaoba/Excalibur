#include <signal.h>
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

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
    std::printf("  tier / ctx   : %u tokens (VRAM KV window %u)\n",
                cfg.engine.custom_max_seq_len, cfg.engine.custom_vram_kv_window);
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
    std::printf("  prefix_cache : %u RAM slots (cap %.1f GiB), NVMe='%s' (%zu hydrated sessions)\n",
                cfg.prefix_cache.max_ram_slots,
                static_cast<double>(cfg.prefix_cache.max_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                cfg.prefix_cache.nvme_hydration_dir.c_str(),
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
    std::fflush(stdout);

    // 1. Initialize 40-layer Trunk Engine
    xcal::Engine engine;
    if (!engine.init(cfg.engine, &err)) {
        std::fprintf(stderr, "FATAL: Engine::init failed: %s\n", err.c_str());
        return 1;
    }

    // 2. Optionally attach zero-duplicate MtpDrafter (shares StateManager, LM Head, 65K vocab)
    xcal::MtpDrafter mtp_drafter;
    if (cfg.enable_mtp && cfg.mtp.max_draft_steps > 0U) {
        cfg.mtp.max_seq_len = engine.state_manager().max_seq_len();
        cfg.mtp.vram_kv_window = engine.state_manager().vram_kv_window();
        const uint32_t* ext_vocab65k =
            cfg.mtp.use_draft_vocab_65k ? engine.device_draft_vocab_65k() : nullptr;
        if (!mtp_drafter.init(engine.pack(),
                              engine.host_embd(),
                              &engine.cpu_pool(),
                              cfg.mtp,
                              &engine.state_manager(),
                              &engine.output_lm_head_q8(),
                              ext_vocab65k,
                              &err)) {
            std::fprintf(stderr, "FATAL: MtpDrafter::init failed: %s\n", err.c_str());
            engine.release();
            return 1;
        }
    }

    // 3. Initialize 8-slot RAM LRU PrefixCache + optional NVMe Hydration discovery on boot
    xcal::PrefixCache prefix_cache;
    if (cfg.prefix_cache.model_fingerprint == 0U) {
        cfg.prefix_cache.model_fingerprint =
            xcal::compute_state_fingerprint(engine.state_manager().config());
    }
    cfg.prefix_cache.auto_discover_nvme_on_init = cfg.hydrate_on_start;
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
    print_banner(cfg, pstats.indexed_nvme_sessions);

    // 5. Wait for SIGINT / SIGTERM
    while (g_shutdown_signal == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::printf("\n[xcal-server] Signal %d received, shutting down gracefully...\n",
                static_cast<int>(g_shutdown_signal));
    std::fflush(stdout);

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
