#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "xcal/engine.hpp"

namespace {

struct MemSnap {
    double vram_used_mib = 0.0;
    double hip_free_mib = 0.0;
    double hip_total_mib = 0.0;
    double gtt_used_mib = 0.0;
    double rss_mib = 0.0;
    uint64_t vm_swap_kb = 0;
    uint64_t hp_free = 0;
};

bool read_u64_file(const char* path, uint64_t* out) {
    std::ifstream f(path);
    if (!f) return false;
    uint64_t v = 0;
    f >> v;
    if (!f) return false;
    *out = v;
    return true;
}

MemSnap sample_mem() {
    MemSnap s{};
    uint64_t v = 0;
    if (read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used", &v)) {
        s.vram_used_mib = static_cast<double>(v) / (1024.0 * 1024.0);
    }
    if (read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used", &v)) {
        s.gtt_used_mib = static_cast<double>(v) / (1024.0 * 1024.0);
    }
    std::size_t f_b = 0, t_b = 0;
    if (hipMemGetInfo(&f_b, &t_b) == hipSuccess) {
        s.hip_free_mib = static_cast<double>(f_b) / (1024.0 * 1024.0);
        s.hip_total_mib = static_cast<double>(t_b) / (1024.0 * 1024.0);
    }
    std::ifstream st("/proc/self/status");
    std::string line;
    while (std::getline(st, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            iss >> kb;
            s.rss_mib = static_cast<double>(kb) / 1024.0;
        } else if (line.rfind("VmSwap:", 0) == 0) {
            std::istringstream iss(line.substr(7));
            iss >> s.vm_swap_kb;
        }
    }
    std::ifstream mi("/proc/meminfo");
    while (std::getline(mi, line)) {
        if (line.rfind("HugePages_Free:", 0) == 0) {
            std::istringstream iss(line.substr(15));
            iss >> s.hp_free;
            break;
        }
    }
    return s;
}

void log_mem(const char* tag, const MemSnap& s, double& peak_gtt, double& min_hip_free, uint64_t& max_swap) {
    peak_gtt = std::max(peak_gtt, s.gtt_used_mib);
    if (s.hip_free_mib > 0.0) {
        min_hip_free = std::min(min_hip_free, s.hip_free_mib);
    }
    max_swap = std::max(max_swap, s.vm_swap_kb);
    std::printf("[MEM %-20s] VRAM=%8.2f MiB  HIP_free=%7.2f/%7.2f MiB  GTT=%6.2f MiB  RSS=%8.1f MiB  VmSwap=%llu kB  HP_free=%llu\n",
                tag, s.vram_used_mib, s.hip_free_mib, s.hip_total_mib,
                s.gtt_used_mib, s.rss_mib,
                static_cast<unsigned long long>(s.vm_swap_kb),
                static_cast<unsigned long long>(s.hp_free));
    std::fflush(stdout);
}

struct LogitDiff {
    double kl_ref_cand = 0.0;
    double kl_cand_ref = 0.0;
    double rel_l2 = 0.0;
    double cosine = 0.0;
    double max_abs = 0.0;
    int32_t top1_ref = -1;
    int32_t top1_cand = -1;
    bool finite = true;
};

LogitDiff compare_logits(const float* ref, const float* cand, std::size_t n) {
    LogitDiff d{};
    double mr = -1e30, mc = -1e30;
    double diff_sq = 0.0, ref_sq = 0.0, cand_sq = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double c = static_cast<double>(cand[i]);
        if (!std::isfinite(r) || !std::isfinite(c)) {
            d.finite = false;
            return d;
        }
        if (r > mr) { mr = r; d.top1_ref = static_cast<int32_t>(i); }
        if (c > mc) { mc = c; d.top1_cand = static_cast<int32_t>(i); }
        const double e = r - c;
        diff_sq += e * e;
        ref_sq += r * r;
        cand_sq += c * c;
        dot += r * c;
        d.max_abs = std::max(d.max_abs, std::fabs(e));
    }
    d.rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-30);
    d.cosine = dot / (std::sqrt(ref_sq * cand_sq) + 1e-30);

    double sum_er = 0.0, sum_ec = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_er += std::exp(static_cast<double>(ref[i]) - mr);
        sum_ec += std::exp(static_cast<double>(cand[i]) - mc);
    }
    const double lzr = mr + std::log(sum_er);
    const double lzc = mc + std::log(sum_ec);
    double kl1 = 0.0, kl2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double lr = static_cast<double>(ref[i]) - lzr;
        const double lc = static_cast<double>(cand[i]) - lzc;
        const double pr = std::exp(lr);
        const double pc = std::exp(lc);
        if (pr > 1e-30) kl1 += pr * (lr - lc);
        if (pc > 1e-30) kl2 += pc * (lc - lr);
    }
    d.kl_ref_cand = std::max(0.0, kl1);
    d.kl_cand_ref = std::max(0.0, kl2);
    return d;
}

std::vector<int32_t> build_prompt_tokens(const xcal::Tokenizer& tok, uint32_t target_len) {
    static const char* kSnippets[] = {
        "Section %u: AMD RDNA3 gfx1101 Wave32 WMMA matrix multiplication achieves peak throughput when LDS bank conflicts are eliminated and scratch size remains strictly zero. ",
        "第%u节：在异构推理引擎 Excalibur 中，30 层 Gated DeltaNet 使用 Chunk-64 WY 并行分解，10 层 QSA 使用 4-token 池化索引器选择 Top-512 块并用 Wave32 FlashAttention-2 计算。 ",
        "```cpp\n// Block %u: sparse attention ring buffer test\nint compute_slot(int pos, int cap) { return (cap > 0) ? (pos %% cap) : pos; }\n```\n",
        "Problem %u: Given an arithmetic sequence a_n = 7n + 13, find the sum of the first 25 terms and verify modulo 97. Answer: S_25 = 25 * (20 + 188) / 2 = 2600, 2600 mod 97 = 78. ",
        "Log %u [telemetry]: GTT=54.2 MiB (<64 MiB), VmSwap=0 kB, 3120 hot MoE experts in VRAM, PCIe 4.0 x16 double-buffered SDMA streaming cold experts from 2MiB Hugetlb arena. "
    };
    std::vector<int32_t> out;
    out.reserve(target_len + 256U);
    uint32_t sec = 1U;
    char buf[512];
    while (out.size() < target_len) {
        std::snprintf(buf, sizeof(buf), kSnippets[(sec - 1U) % 5U], sec);
        std::vector<int32_t> piece = tok.encode(buf, /*add_bos=*/false);
        if (piece.empty()) {
            out.push_back(static_cast<int32_t>(100U + (sec * 31U) % 50000U));
        } else {
            out.insert(out.end(), piece.begin(), piece.end());
        }
        ++sec;
    }
    out.resize(target_len);
    return out;
}

bool run_parity_length(xcal::Engine& eng,
                       uint32_t seq_len,
                       bool verify_rollback_slot1,
                       double& peak_gtt,
                       double& min_hip_free,
                       uint64_t& max_swap) {
    const auto tokens = build_prompt_tokens(eng.tokenizer(), seq_len);
    int32_t extra_tok = tokens[seq_len - 1U];

    std::vector<float> logits_pf(xcal::kVocabSize, 0.0f);
    std::vector<float> logits_pf_rb(xcal::kVocabSize, 0.0f);
    std::vector<float> logits_pf_next(xcal::kVocabSize, 0.0f);
    std::vector<float> logits_t1(xcal::kVocabSize, 0.0f);
    std::vector<float> logits_t1_next(xcal::kVocabSize, 0.0f);
    int32_t arg_pf = -1, arg_t1 = -1;

    std::string err;
    if (!eng.reset_session()) {
        std::fprintf(stderr, "[FAIL] reset_session failed before T=%u prefill\n", seq_len);
        return false;
    }

    xcal::DecodeOutputs pf_out{};
    pf_out.h_logits = logits_pf.data();
    pf_out.h_greedy_tokens = &arg_pf;

    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.prefill_tokens(tokens.data(), seq_len, &pf_out, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] prefill_tokens(T=%u) failed: %s\n", seq_len, err.c_str());
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double pf_tps = static_cast<double>(seq_len) * 1000.0 / pf_ms;

    // Verify immediate T=1 decode step right after chunked prefill (greedy continuation token)
    extra_tok = (arg_pf >= 0) ? arg_pf : tokens[seq_len - 1U];
    {
        xcal::DecodeOutputs nxt{};
        nxt.h_logits = logits_pf_next.data();
        if (!eng.forward_decode_tokens(&extra_tok, 1U, &nxt, /*defer=*/true,
                                       xcal::HcPrecisionMode::kAutoLlamaCpp, &err,
                                       /*allow_lfu_update=*/false)) {
            std::fprintf(stderr, "[FAIL] post-prefill decode failed: %s\n", err.c_str());
            return false;
        }
        // Roll back the speculative decode token cleanly
        if (!eng.rollback_to(seq_len)) {
            std::fprintf(stderr, "[FAIL] post-prefill decode rollback_to(%u) failed\n", seq_len);
            return false;
        }
    }

    // Verify n_rs_seq+1 rollback slot invariant directly after fresh prefill
    double rb_kl = 0.0;
    double rb_rel_l2 = 0.0;
    if (verify_rollback_slot1) {
        if (!eng.reset_session() ||
            !eng.prefill_tokens(tokens.data(), seq_len, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] prefill_tokens(T=%u) for rollback test failed: %s\n",
                         seq_len, err.c_str());
            return false;
        }
        if (!eng.rollback_to(seq_len - 1U)) {
            std::fprintf(stderr, "[FAIL] immediate rollback_to(T-1=%u) after prefill failed\n",
                         seq_len - 1U);
            return false;
        }
        xcal::DecodeOutputs rb_out{};
        rb_out.h_logits = logits_pf_rb.data();
        if (!eng.forward_decode_tokens(&tokens[seq_len - 1U], 1U, &rb_out, /*defer=*/false,
                                       xcal::HcPrecisionMode::kAutoLlamaCpp, &err,
                                       /*allow_lfu_update=*/false)) {
            std::fprintf(stderr, "[FAIL] re-step token T-1 after prefill rollback failed: %s\n",
                         err.c_str());
            return false;
        }
        const auto drb = compare_logits(logits_pf.data(), logits_pf_rb.data(), xcal::kVocabSize);
        rb_kl = drb.kl_ref_cand;
        rb_rel_l2 = drb.rel_l2;
        std::printf("[ROLLBACK T=%u->T-1->T] KL=%.4e  rel_L2=%.4e  cos=%.6f  top1=%d/%d (%s)\n",
                    seq_len, drb.kl_ref_cand, drb.rel_l2, drb.cosine,
                    drb.top1_ref, drb.top1_cand,
                    (drb.finite && drb.kl_ref_cand < 1.0e-3) ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!drb.finite || drb.kl_ref_cand >= 1.0e-3) {
            return false;
        }
    }

    // Step-by-step T=1 Decode reference over exact same token sequence [0..seq_len-1]
    if (!eng.reset_session()) {
        std::fprintf(stderr, "[FAIL] reset_session failed before T=1 ref (len=%u)\n", seq_len);
        return false;
    }
    const auto r0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < seq_len; ++p) {
        const bool is_last = (p + 1U == seq_len);
        xcal::DecodeOutputs step_out{};
        if (is_last) {
            step_out.h_logits = logits_t1.data();
            step_out.h_greedy_tokens = &arg_t1;
        }
        if (!eng.forward_decode_tokens(&tokens[p], 1U, is_last ? &step_out : nullptr,
                                       /*defer=*/false,
                                       xcal::HcPrecisionMode::kAutoLlamaCpp, &err,
                                       /*allow_lfu_update=*/false)) {
            std::fprintf(stderr, "[FAIL] T=1 ref failed at pos=%u: %s\n", p, err.c_str());
            return false;
        }
        if ((p + 1U) % 2048U == 0U) {
            const auto now = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(now - r0).count();
            std::printf("  [T=1 ref progress] %u/%u tokens (%.1f s, %.1f tok/s)\n",
                        p + 1U, seq_len, sec, static_cast<double>(p + 1U) / sec);
            std::fflush(stdout);
        }
    }
    {
        xcal::DecodeOutputs nxt{};
        nxt.h_logits = logits_t1_next.data();
        if (!eng.forward_decode_tokens(&extra_tok, 1U, &nxt, /*defer=*/false,
                                       xcal::HcPrecisionMode::kAutoLlamaCpp, &err,
                                       /*allow_lfu_update=*/false)) {
            std::fprintf(stderr, "[FAIL] T=1 ref next-token failed: %s\n", err.c_str());
            return false;
        }
    }

    const auto d_last = compare_logits(logits_t1.data(), logits_pf.data(), xcal::kVocabSize);
    const auto d_next = compare_logits(logits_t1_next.data(), logits_pf_next.data(), xcal::kVocabSize);
    char mtag[32];
    std::snprintf(mtag, sizeof(mtag), "post_parity_%u", seq_len);
    log_mem(mtag, sample_mem(), peak_gtt, min_hip_free, max_swap);

    const bool pass_last = d_last.finite && (d_last.kl_ref_cand < 1.0e-3);
    const bool pass_next = d_next.finite && (d_next.kl_ref_cand < 1.0e-3);
    std::printf("[PARITY T=%-5u] prefill=%.1f ms (%.1f tok/s) | last: KL=%.4e (rev=%.4e) rel_L2=%.4e cos=%.6f top1=%d/%d | next(+1): KL=%.4e top1=%d/%d | %s\n",
                seq_len, pf_ms, pf_tps,
                d_last.kl_ref_cand, d_last.kl_cand_ref, d_last.rel_l2, d_last.cosine,
                d_last.top1_ref, d_last.top1_cand,
                d_next.kl_ref_cand, d_next.top1_ref, d_next.top1_cand,
                (pass_last && pass_next) ? "PASS" : "FAIL");
    std::fflush(stdout);
    (void)rb_kl;
    (void)rb_rel_l2;
    return pass_last && pass_next;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string tier_str = "32k";
    std::string kv_str = "fp16";
    auto env_or = [](const char* k, const std::string& fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : fb;
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string profile_path =
        env_or("XCAL_EXPERT_PROFILE", pack_dir + "/expert-profile-excalibur-40x256.bin");
    bool phase_timing = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--mode=", 0) == 0) mode = a.substr(7);
        else if (a.rfind("--tier=", 0) == 0) tier_str = a.substr(7);
        else if (a.rfind("--kv=", 0) == 0) kv_str = a.substr(5);
        else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
        else if (a.rfind("--pack=", 0) == 0) pack_dir = a.substr(7);
        else if (a.rfind("--profile=", 0) == 0) profile_path = a.substr(10);
        else if (a == "--phase-timing") phase_timing = true;
    }

    double peak_gtt = 0.0;
    double min_hip_free = 1e9;
    uint64_t max_swap = 0;

    log_mem("00_pre_init", sample_mem(), peak_gtt, min_hip_free, max_swap);

    xcal::EngineConfig cfg{};
    cfg.pack_dir = pack_dir;
    cfg.expert_profile_path = profile_path;
    cfg.context_tier = (tier_str == "512k") ? xcal::ContextTier::kTier512K
                                            : xcal::ContextTier::kTier32K;
    cfg.kv_precision = (kv_str == "int8") ? xcal::KvPrecision::kInt8
                                          : xcal::KvPrecision::kFp16;
    cfg.enable_prefill_pipeline = true;
    cfg.prefill_chunk_tokens = xcal::kPrefillChunkTokens;
    cfg.prefill_streamer_ring_slots = 3;
    cfg.prefill_enable_phase_timing = phase_timing;
    cfg.enable_online_lfu = false;  // Deterministic parity & clean cold prefill benchmark
    cfg.pre_capture_hip_graphs = (mode == "all" || mode == "parity4k" || mode == "parity16k");

    xcal::Engine eng;
    std::string err;
    if (!eng.init(cfg, &err)) {
        std::fprintf(stderr, "[FATAL] Engine::init failed: %s\n", err.c_str());
        return 1;
    }

    log_mem("01_post_engine", sample_mem(), peak_gtt, min_hip_free, max_swap);
    std::printf("[INFO] tier=%s prefill_pipeline=%s active_hot_slots=%u host_kv=%s shared_dma=%.2f MiB\n",
                tier_str.c_str(),
                eng.prefill_pipeline_enabled() ? "ON" : "OFF",
                eng.expert_cache().max_active_slots(),
                (eng.state_manager().host_kv_k_by_slot(0) != nullptr) ? "ON(non-pinned)" : "OFF",
                static_cast<double>(eng.shared_dma_ring_bytes()) / (1024.0 * 1024.0));
    std::fflush(stdout);

    bool all_ok = true;

    if (mode == "profile4k") {
        const auto p4k = build_prompt_tokens(eng.tokenizer(), 4096U);
        int32_t argm = -1;
        xcal::DecodeOutputs dout{};
        dout.h_greedy_tokens = &argm;
        (void)eng.reset_session();
        (void)eng.prefill_tokens(p4k.data(), 1024U, nullptr, nullptr, &err);
        (void)eng.reset_session();
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.prefill_tokens(p4k.data(), 4096U, &dout, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] profile4k failed: %s\n", err.c_str());
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const auto tm = eng.last_prefill_timing();
        std::printf("[PROFILE 4K] wall=%.2f ms (%.1f tok/s) | total=%.1f embd_ple=%.1f hc=%.1f gdn=%.1f qsa=%.1f moe=%.1f head=%.1f sdma_w=%.1f ms\n",
                    ms, 4096.0 * 1000.0 / ms, tm.total_ms, tm.embd_ple_ms, tm.hc_ms,
                    tm.gdn_ms, tm.qsa_ms, tm.moe_ms, tm.head_ms, tm.sdma_wait_est_ms);
        std::fflush(stdout);
    }

    if (mode == "bench" || mode == "all") {
        // Warmup 1024 tokens
        const auto warm = build_prompt_tokens(eng.tokenizer(), 1024U);
        if (!eng.reset_session() || !eng.prefill_tokens(warm.data(), 1024U, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] warmup prefill failed: %s\n", err.c_str());
            return 1;
        }
        log_mem("02_post_warmup", sample_mem(), peak_gtt, min_hip_free, max_swap);

        const uint32_t lens[3] = {4096U, 12288U, 32768U};
        const double ref_tps[3] = {2605.0, 3329.0, 3427.0};
        for (int i = 0; i < 3; ++i) {
            const uint32_t L = lens[i];
            const auto prompt = build_prompt_tokens(eng.tokenizer(), L);
            std::vector<float> h_log(xcal::kVocabSize);
            int32_t argm = -1;
            xcal::DecodeOutputs dout{};
            dout.h_logits = h_log.data();
            dout.h_greedy_tokens = &argm;

            if (!eng.reset_session()) {
                std::fprintf(stderr, "[FAIL] reset_session failed for L=%u\n", L);
                all_ok = false;
                break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!eng.prefill_tokens(prompt.data(), L, &dout, nullptr, &err)) {
                std::fprintf(stderr, "[FAIL] prefill_tokens(L=%u) failed: %s\n", L, err.c_str());
                all_ok = false;
                break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double tps = static_cast<double>(L) * 1000.0 / ms;
            const auto tm = eng.last_prefill_timing();
            std::printf("[BENCH %2uK (%5u tok)] %.2f ms  |  %.1f tok/s  (vs ref %.0f -> %.2fx)  argmax=%d",
                        L / 1024U, L, ms, tps, ref_tps[i], tps / ref_tps[i], argm);
            if (phase_timing) {
                std::printf("  | embd_ple=%.1f hc=%.1f gdn=%.1f qsa=%.1f moe=%.1f head=%.1f sdma_w=%.1f ms",
                            tm.embd_ple_ms, tm.hc_ms, tm.gdn_ms, tm.qsa_ms,
                            tm.moe_ms, tm.head_ms, tm.sdma_wait_est_ms);
            }
            std::printf("\n");
            std::fflush(stdout);
            char tag[32];
            std::snprintf(tag, sizeof(tag), "post_bench_%uk", L / 1024U);
            log_mem(tag, sample_mem(), peak_gtt, min_hip_free, max_swap);
        }

        // Multi-round VRAM / RSS leak check (5 rounds x 4K prefill + 2 decode steps + reset)
        const auto p4k = build_prompt_tokens(eng.tokenizer(), 4096U);
        const MemSnap before_leak = sample_mem();
        for (int r = 0; r < 5; ++r) {
            int32_t gtok = -1;
            xcal::DecodeOutputs dout{};
            dout.h_greedy_tokens = &gtok;
            if (!eng.reset_session() ||
                !eng.prefill_tokens(p4k.data(), 4096U, &dout, nullptr, &err) ||
                !eng.forward_decode_tokens(&gtok, 1U, &dout, false,
                                           xcal::HcPrecisionMode::kAutoLlamaCpp, &err, false)) {
                std::fprintf(stderr, "[FAIL] multi-round leak check failed at r=%d: %s\n", r, err.c_str());
                all_ok = false;
                break;
            }
        }
        const MemSnap after_leak = sample_mem();
        log_mem("post_5round_leak", after_leak, peak_gtt, min_hip_free, max_swap);
        const double vram_delta = after_leak.vram_used_mib - before_leak.vram_used_mib;
        const double rss_delta = after_leak.rss_mib - before_leak.rss_mib;
        std::printf("[LEAK CHECK 5x4K] dVRAM=%.2f MiB  dRSS=%.2f MiB\n", vram_delta, rss_delta);
        if (std::fabs(vram_delta) > 8.0) {
            std::fprintf(stderr, "[FAIL] VRAM leak detected: %.2f MiB\n", vram_delta);
            all_ok = false;
        }
    }

    if (mode == "parity4k" || mode == "all") {
        if (!run_parity_length(eng, 4096U, /*verify_rollback_slot1=*/true,
                               peak_gtt, min_hip_free, max_swap)) {
            all_ok = false;
        }
    }

    if (mode == "parity16k" || mode == "all") {
        if (!run_parity_length(eng, 16384U, /*verify_rollback_slot1=*/false,
                               peak_gtt, min_hip_free, max_swap)) {
            all_ok = false;
        }
    }

    if (mode == "tier512k") {
        if (tier_str != "512k") {
            std::fprintf(stderr, "[FAIL] --mode=tier512k requires --tier=512k\n");
            return 1;
        }
        if (eng.state_manager().host_kv_k_by_slot(0) == nullptr ||
            eng.state_manager().host_kv_v_by_slot(0) == nullptr) {
            std::fprintf(stderr, "[FAIL] Tier-512K host_kv backing is null!\n");
            return 1;
        }
        // Test crossing 32,768 VRAM ring boundary: 34,816 tokens (32K + 2K)!
        const uint32_t L = 34816U;
        const auto prompt = build_prompt_tokens(eng.tokenizer(), L);
        std::vector<float> h_log(xcal::kVocabSize, 0.0f);
        int32_t argm = -1;
        xcal::DecodeOutputs dout{};
        dout.h_logits = h_log.data();
        dout.h_greedy_tokens = &argm;

        if (!eng.reset_session()) {
            std::fprintf(stderr, "[FAIL] reset_session failed for Tier-512K\n");
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.prefill_tokens(prompt.data(), L, &dout, nullptr, &err)) {
            std::fprintf(stderr, "[FAIL] Tier-512K prefill_tokens(L=%u) failed: %s\n", L, err.c_str());
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        bool all_fin = true;
        for (float v : h_log) {
            if (!std::isfinite(v)) { all_fin = false; break; }
        }
        log_mem("post_512k_34k", sample_mem(), peak_gtt, min_hip_free, max_swap);
        std::printf("[TIER-512K >32K RING+HOSTKV L=%u] %.2f ms (%.1f tok/s) finite=%s argmax=%d\n",
                    L, ms, static_cast<double>(L) * 1000.0 / ms,
                    all_fin ? "YES" : "NO", argm);
        if (!all_fin || argm < 0) all_ok = false;
    }

    const bool mem_ok = (peak_gtt < 64.0) && (min_hip_free >= 256.0) && (max_swap == 0U);
    std::printf("[GATE MEM] %s | peak_GTT=%.2f MiB (<64) | min_HIP_free=%.2f MiB (>=256) | VmSwap=%llu kB (==0)\n",
                mem_ok ? "PASS" : "FAIL", peak_gtt, min_hip_free,
                static_cast<unsigned long long>(max_swap));

    eng.release();
    log_mem("99_post_release", sample_mem(), peak_gtt, min_hip_free, max_swap);

    return (all_ok && mem_ok) ? 0 : 1;
}
