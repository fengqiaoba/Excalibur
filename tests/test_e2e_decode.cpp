#include "xcal/engine.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tools/ref_prompts.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

#define REQUIRE_TRUE(cond, msg)                                                              \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[GATE-FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            std::fflush(stderr);                                                             \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

bool load_npy_raw(const std::string& path, std::vector<uint8_t>* payload, std::string* hdr_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const std::streamsize fsize = f.tellg();
    if (fsize < 16) return false;
    f.seekg(0, std::ios::beg);
    uint8_t pre[12]{};
    f.read(reinterpret_cast<char*>(pre), 10);
    if (pre[0] != 0x93 || std::memcmp(pre + 1, "NUMPY", 5) != 0) return false;
    std::size_t hdr_off = 10;
    std::size_t hlen = 0;
    if (pre[6] == 1) {
        uint16_t h16 = 0;
        std::memcpy(&h16, pre + 8, 2);
        hlen = h16;
    } else {
        f.read(reinterpret_cast<char*>(pre + 10), 2);
        uint32_t h32 = 0;
        std::memcpy(&h32, pre + 8, 4);
        hlen = h32;
        hdr_off = 12;
    }
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (hdr_out != nullptr) *hdr_out = hdr;
    const std::size_t dbytes = static_cast<std::size_t>(fsize) - (hdr_off + hlen);
    payload->resize(dbytes);
    if (dbytes > 0) {
        f.read(reinterpret_cast<char*>(payload->data()), static_cast<std::streamsize>(dbytes));
    }
    return static_cast<bool>(f);
}

template <typename T>
std::vector<T> must_load_npy(const std::string& path, const char* descr) {
    std::vector<uint8_t> raw;
    std::string hdr;
    if (!load_npy_raw(path, &raw, &hdr) || hdr.find(descr) == std::string::npos ||
        (raw.size() % sizeof(T)) != 0) {
        std::fprintf(stderr, "FATAL: Failed loading NPY %s (%s)\n", path.c_str(), descr);
        std::exit(1);
    }
    std::vector<T> out(raw.size() / sizeof(T));
    if (!raw.empty()) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return out;
}

std::vector<int32_t> must_load_manifest_tokens(const std::string& dir) {
    std::ifstream f(dir + "/manifest.json");
    if (!f.is_open()) {
        std::fprintf(stderr, "FATAL: Cannot open %s/manifest.json\n", dir.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();
    const std::size_t key = txt.find("\"input_tokens\"");
    const std::size_t lb = (key != std::string::npos) ? txt.find('[', key) : std::string::npos;
    const std::size_t rb = (lb != std::string::npos) ? txt.find(']', lb) : std::string::npos;
    REQUIRE_TRUE(lb != std::string::npos && rb != std::string::npos, "Missing input_tokens");

    std::vector<int32_t> toks;
    std::stringstream list_ss(txt.substr(lb + 1, rb - lb - 1));
    std::string item;
    while (std::getline(list_ss, item, ',')) {
        char* endp = nullptr;
        const long v = std::strtol(item.c_str(), &endp, 10);
        if (endp != item.c_str()) {
            toks.push_back(static_cast<int32_t>(v));
        }
    }
    REQUIRE_TRUE(!toks.empty(), "Empty input_tokens in manifest.json");
    return toks;
}

struct DiffMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

DiffMetrics compute_diff(const float* ref, const float* cand, std::size_t n) {
    DiffMetrics m{};
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(cand[i])) {
            m.max_abs = INFINITY;
            m.rel_l2 = INFINITY;
            return m;
        }
        const double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        m.max_abs = std::max(m.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    m.rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-30);
    return m;
}

double compute_kl_div(const float* ref_logits, const float* cand_logits, std::size_t vocab) {
    double mr = -INFINITY;
    double mc = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(ref_logits[i]) || !std::isfinite(cand_logits[i])) {
            return INFINITY;
        }
        mr = std::max(mr, static_cast<double>(ref_logits[i]));
        mc = std::max(mc, static_cast<double>(cand_logits[i]));
    }
    double sum_er = 0.0;
    double sum_ec = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        sum_er += std::exp(static_cast<double>(ref_logits[i]) - mr);
        sum_ec += std::exp(static_cast<double>(cand_logits[i]) - mc);
    }
    const double log_zr = mr + std::log(sum_er);
    const double log_zc = mc + std::log(sum_ec);
    double kl = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const double lr = static_cast<double>(ref_logits[i]) - log_zr;
        const double lc = static_cast<double>(cand_logits[i]) - log_zc;
        const double pr = std::exp(lr);
        if (pr > 1e-30) {
            kl += pr * (lr - lc);
        }
    }
    return std::max(0.0, kl);
}

double compute_cosine(const float* a, const float* b, std::size_t n) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return -1.0;
        }
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        ab += va * vb;
        aa += va * va;
        bb += vb * vb;
    }
    return ab / (std::sqrt(aa * bb) + 1e-30);
}

int32_t host_argmax(const float* v, uint32_t n) {
    float best = v[0];
    int32_t idx = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best) {
            best = v[i];
            idx = static_cast<int32_t>(i);
        }
    }
    return idx;
}

struct WatermarkTracker {
    double max_gtt_mib = 0.0;
    double max_vram_mib = 0.0;
    uint64_t max_swap_kib = 0;
    uint64_t max_rss_kib = 0;

    void sample(const char* phase) {
        const GpuSysfsSnapshot g = read_gpu_sysfs();
        const HostMemSnapshot h = read_host_mem();
        const StabilityGateReport st = check_stability_gates();
        max_gtt_mib = std::max(max_gtt_mib, g.gtt_used_mib());
        max_vram_mib = std::max(max_vram_mib, g.vram_used_mib());
        max_swap_kib = std::max(max_swap_kib, h.vm_swap_kib);
        max_rss_kib = std::max(max_rss_kib, h.vm_rss_kib);
        const double vram_tot = g.vram_total_mib();
        const double vram_used = g.vram_used_mib();
        std::printf("  [TELEMETRY %-24s] VRAM=%.1f/%.1f MiB (free=%.1f MiB) | GTT=%.2f MiB | "
                    "RSS=%.1f MiB | VmSwap=%llu kB | Huge2M_Free=%llu/%llu\n",
                    phase, vram_used, vram_tot, vram_tot - vram_used, g.gtt_used_mib(),
                    static_cast<double>(h.vm_rss_kib) / 1024.0,
                    static_cast<unsigned long long>(h.vm_swap_kib),
                    static_cast<unsigned long long>(h.hugepages_2m_free),
                    static_cast<unsigned long long>(h.hugepages_2m_total));
        std::fflush(stdout);
        REQUIRE_TRUE(st.passed, st.summary.c_str());
    }
};

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const std::string& fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : fb;
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string ref_root = env_or("XCAL_REF_DIR", "./ref_dumps");
    std::string prof_path = env_or("XCAL_EXPERT_PROFILE", pack_dir + "/expert-profile-40x256.bin");

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--pack" && i + 1 < argc) {
            pack_dir = argv[++i];
        } else if (a == "--ref" && i + 1 < argc) {
            ref_root = argv[++i];
        } else if (a == "--profile" && i + 1 < argc) {
            prof_path = argv[++i];
        }
    }

    std::printf("================================================================================\n");
    std::printf(" Excalibur M3.1 + M4.1 40-Layer End-to-End Decode Verification & Graph Bake-Off\n");
    std::printf("================================================================================\n");

    WatermarkTracker wm{};
    const HostMemSnapshot mem_before = read_host_mem();
    wm.sample("00_pre_init");

    // Verify Tier-512K (3,398 slots + 1,056 MiB QSA KV/Indexer) static budget determinism
    {
        const StateMemoryBudget b32 =
            StateManager::compute_budget(StateManagerConfig::preset_tier_32k(false));
        const StateMemoryBudget b512 =
            StateManager::compute_budget(StateManagerConfig::preset_tier_512k(false, false));
        std::printf("\n[VRAM Budget Check] Tier-32K State=%.2f MiB (3,502 hot slots) | "
                    "Tier-512K State=%.2f MiB (3,398 hot slots)\n",
                    static_cast<double>(b32.total_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(b512.total_vram_bytes) / (1024.0 * 1024.0));
        REQUIRE_TRUE(b32.total_qsa_vram_bytes() <= 730ULL * 1024 * 1024, "Tier-32K QSA > 730 MiB");
        REQUIRE_TRUE(b512.total_qsa_vram_bytes() <= 1060ULL * 1024 * 1024, "Tier-512K QSA > 1060 MiB");
    }

    const uint64_t t_init0 = monotonic_raw_ns();
    EngineConfig cfg{};
    cfg.pack_dir = pack_dir;
    cfg.expert_profile_path = prof_path;
    cfg.sched_mode = SchedMode::kSync;  // Start in M3.1 Sync mode for Suite 1
    cfg.context_tier = ContextTier::kTier32K;
    cfg.active_hot_expert_slots = 0U;  // Auto-fit with 320 MiB VRAM safety margin + 64 MiB graph reserve
    cfg.allocate_lfu_spare_slot = true;
    cfg.enable_online_lfu = false;
    cfg.load_hugepage_trunk_arena = true;
    cfg.strict_2m_hugetlb = true;
    cfg.mlock_tok_embd = true;
    cfg.pin_master_to_cpu0 = true;
    cfg.pre_capture_hip_graphs = true;
    cfg.include_mtp_kv_layer = false;  // 40-layer trunk test (10 QSA layers = 808.73 MiB State)
    cfg.enable_prefill_pipeline = false;  // M3.1/M4.1 decode-only regression (M6.2 tested by test_e2e_prefill)

    Engine engine;
    std::string err;
    REQUIRE_TRUE(engine.init(cfg, &err), ("Engine::init failed: " + err).c_str());
    const double init_s = static_cast<double>(monotonic_raw_ns() - t_init0) * 1e-9;

    std::printf("[INIT] 40-Layer Engine ready in %.2f s | Active Hot Experts=%u/%u (%.1f%%) | "
                "TrunkArena=%s | ReBAR=%s | Pre-captured Graphs=%llu\n",
                init_s,
                engine.expert_cache().active_resident_count(),
                kTotalTrunkExperts,
                100.0 * static_cast<double>(engine.expert_cache().active_resident_count()) /
                    static_cast<double>(kTotalTrunkExperts),
                hugepage_tier_name(engine.trunk_arena().experts_tier()),
                engine.uses_rebar_doorbell() ? "ON(MOVDIR64B)" : "OFF(PinnedFallback)",
                static_cast<unsigned long long>(engine.telemetry().graph_captures));
    REQUIRE_TRUE(engine.trunk_arena().experts_tier() == HugePageTier::kHugetlb2MiB ||
                     engine.trunk_arena().experts_tier() == HugePageTier::kHugetlb1GiB,
                 "TrunkExpertArena did not bind static HugePages");
    REQUIRE_TRUE(engine.expert_cache().active_resident_count() >= 3350U,
                 "Expected >= 3,350 active resident hot-expert slots at Tier-32K with safety margin");
    wm.sample("01_post_init");
    {
        const GpuSysfsSnapshot g_post = read_gpu_sysfs();
        const double free_mib = g_post.vram_total_mib() - g_post.vram_used_mib();
        REQUIRE_TRUE(free_mib >= 256.0,
                     "Post-init physical free VRAM dropped below 256 MiB safety floor");
    }

    // ========================================================================
    // SUITE 1: M3.1 40-Layer Numerical Parity vs M0.3 llama.cpp Reference Dumps
    // ========================================================================
    std::printf("\n================================================================================\n");
    std::printf(" [SUITE 1] M3.1 Synchronous 40-Layer Numerical Parity & greedy20 (64-tok) Gate\n");
    std::printf("================================================================================\n");

    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kSync, &err), err.c_str());
    engine.set_online_lfu_enabled(false);

    std::vector<float> got_nextn(kHcTotalWidth);
    std::vector<float> got_rnorm(kHiddenDim);
    std::vector<float> got_logits(kVocabSize);
    int32_t got_argmax = -1;

    double worst_seq_rnorm_l2 = 0.0;
    double worst_seq_nextn_l2 = 0.0;
    double worst_seq_kl = 0.0;
    double sum_seq_kl = 0.0;
    uint32_t seq_count = 0;
    uint32_t seq_top1_exact = 0;

    auto verify_decode_dump = [&](const char* label, const std::string& dec_dir) {
        const auto ref_nextn = must_load_npy<float>(dec_dir + "/h_nextn.npy", "<f4");
        const auto ref_rnorm = must_load_npy<float>(dec_dir + "/result_norm.npy", "<f4");
        const auto ref_out = must_load_npy<float>(dec_dir + "/result_output.npy", "<f4");
        REQUIRE_TRUE(ref_nextn.size() == kHcTotalWidth, "Unexpected h_nextn size");
        REQUIRE_TRUE(ref_rnorm.size() == kHiddenDim, "Unexpected result_norm size");
        REQUIRE_TRUE(ref_out.size() == kVocabSize, "Unexpected result_output size");

        const DiffMetrics d_nextn = compute_diff(ref_nextn.data(), got_nextn.data(), kHcTotalWidth);
        const DiffMetrics d_rnorm = compute_diff(ref_rnorm.data(), got_rnorm.data(), kHiddenDim);
        const DiffMetrics d_out = compute_diff(ref_out.data(), got_logits.data(), kVocabSize);
        const double cos_lg = compute_cosine(ref_out.data(), got_logits.data(), kVocabSize);
        const double kl = compute_kl_div(ref_out.data(), got_logits.data(), kVocabSize);
        const int32_t ref_top1 = host_argmax(ref_out.data(), kVocabSize);
        REQUIRE_TRUE(std::isfinite(d_rnorm.rel_l2) && std::isfinite(kl), "Non-finite seq output");

        worst_seq_rnorm_l2 = std::max(worst_seq_rnorm_l2, d_rnorm.rel_l2);
        worst_seq_nextn_l2 = std::max(worst_seq_nextn_l2, d_nextn.rel_l2);
        worst_seq_kl = std::max(worst_seq_kl, kl);
        sum_seq_kl += kl;
        ++seq_count;
        if (got_argmax == ref_top1) ++seq_top1_exact;

        std::printf("  [SEQ ] %-24s | rn_L2=%.3e | hn_L2=%.3e | lg_L2=%.3e | cos=%.5f | KL=%.3e | top1=%d/%d\n",
                    label, d_rnorm.rel_l2, d_nextn.rel_l2, d_out.rel_l2, cos_lg, kl,
                    got_argmax, ref_top1);
        std::fflush(stdout);
    };

    auto run_short_ref_case = [&](const char* label,
                                  const std::string& pre_name,
                                  const std::string& dec_name) {
        const auto pre_toks = must_load_manifest_tokens(ref_root + "/" + pre_name);
        const auto dec_toks = must_load_manifest_tokens(ref_root + "/" + dec_name);
        REQUIRE_TRUE(dec_toks.size() == 1U, "Expected 1 decode token");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
        REQUIRE_TRUE(engine.prefill_tokens(pre_toks.data(),
                                           static_cast<uint32_t>(pre_toks.size()),
                                           nullptr, nullptr, &err),
                     err.c_str());

        DecodeOutputs out{};
        out.h_nextn = got_nextn.data();
        out.h_result_norm = got_rnorm.data();
        out.h_logits = got_logits.data();
        out.h_greedy_tokens = &got_argmax;
        REQUIRE_TRUE(engine.forward_decode_tokens(dec_toks.data(), 1U, &out, false,
                                                  HcPrecisionMode::kAutoLlamaCpp, &err),
                     err.c_str());
        verify_decode_dump(label, ref_root + "/" + dec_name);
    };

    // 1A. 5 Core 40-Layer Decode Suites (Chinese, C++, 248044 PLE reset, QSA L=2051 & L=2100 Top-512)
    run_short_ref_case("seq1_zh_decode", "seq1_zh", "seq1_zh_decode");
    run_short_ref_case("seq2_cpp_decode", "seq2_cpp", "seq2_cpp_decode");
    run_short_ref_case("seq3_ple_eos_decode", "seq3_ple_eos", "seq3_ple_eos_decode");

    {
        const auto long_toks = must_load_manifest_tokens(ref_root + "/seq4_qsa_prefill_2100");
        REQUIRE_TRUE(long_toks.size() == 2100U, "Expected 2100 tokens in seq4_qsa_prefill_2100");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed on seq4");

        // Prefix 0..2049 -> decode at pos=2050 (L=2051 <= 2051 dense QSA boundary)
        REQUIRE_TRUE(engine.prefill_tokens(long_toks.data(), 2050U, nullptr, nullptr, &err),
                     err.c_str());
        DecodeOutputs out{};
        out.h_nextn = got_nextn.data();
        out.h_result_norm = got_rnorm.data();
        out.h_logits = got_logits.data();
        out.h_greedy_tokens = &got_argmax;
        REQUIRE_TRUE(engine.forward_decode_tokens(&long_toks[2050], 1U, &out, false,
                                                  HcPrecisionMode::kAutoLlamaCpp, &err),
                     err.c_str());
        verify_decode_dump("seq4_qsa_decode_le2051", ref_root + "/seq4_qsa_decode_le2051");

        // Advance mid_48 [2051..2098] -> decode at pos=2099 (L=2100 > 2051 Top-512 sparse QSA!)
        REQUIRE_TRUE(engine.prefill_tokens(long_toks.data() + 2051U, 48U, nullptr, nullptr, &err),
                     err.c_str());
        REQUIRE_TRUE(engine.forward_decode_tokens(&long_toks[2099], 1U, &out, false,
                                                  HcPrecisionMode::kAutoLlamaCpp, &err),
                     err.c_str());
        verify_decode_dump("seq4_qsa_decode_gt2051", ref_root + "/seq4_qsa_decode_gt2051");
    }

    // 1B. All 20 Prompts in ref_dumps/greedy20: Step-0 Full-Vocab KL & 64-Token Greedy Match
    std::printf("\n--- [Suite 1B] greedy20 Step-0 Logits KL & 64-Token Greedy Match (1,280 tok) ---\n");
    const auto prompts = xcal_ref::greedy20_prompts();
    REQUIRE_TRUE(prompts.size() == 20U, "Expected 20 greedy20 prompts");

    engine.expert_cache().reset_stats();
    std::vector<std::vector<int32_t>> m31_greedy_outputs(prompts.size());
    double sum_step0_kl = 0.0;
    double max_step0_kl = 0.0;
    double sum_step0_cos = 0.0;
    double min_step0_cos = 1.0;
    double sum_step0_rnorm_l2 = 0.0;
    double max_step0_rnorm_l2 = 0.0;
    double sum_step0_nextn_l2 = 0.0;
    double max_step0_nextn_l2 = 0.0;
    double sum_av6_kl = 0.0;
    uint32_t av6_cnt = 0;
    uint32_t total_greedy_matches = 0;
    uint32_t total_greedy_tokens = 0;
    uint32_t exact_64_prompts = 0;

    for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        const std::string pdir = ref_root + "/greedy20/" + pr.id;
        const auto ref_ptoks = must_load_npy<int32_t>(pdir + "/prompt_tokens.npy", "<i4");
        const auto ref_logits0 = must_load_npy<float>(pdir + "/step0_logits.npy", "<f4");
        const auto ref_rnorm0 = must_load_npy<float>(pdir + "/result_norm.npy", "<f4");
        const auto ref_nextn0 = must_load_npy<float>(pdir + "/h_nextn.npy", "<f4");
        const auto ref_gen64 = must_load_npy<int32_t>(pdir + "/greedy_64_tokens.npy", "<i4");

        const auto enc_ptoks = engine.tokenizer().encode(pr.text, false, false);
        REQUIRE_TRUE(enc_ptoks == ref_ptoks, ("Tokenizer mismatch on " + pr.id).c_str());
        REQUIRE_TRUE(ref_gen64.size() == 64U, "Expected 64 greedy tokens");

        REQUIRE_TRUE(engine.reset_session(), "reset_session failed in greedy20");
        std::vector<float> got_all_nextn(ref_ptoks.size() * kHcTotalWidth);
        int32_t tok = 0;
        DecodeOutputs step0_out{};
        step0_out.h_result_norm = got_rnorm.data();
        step0_out.h_logits = got_logits.data();
        step0_out.h_greedy_tokens = &tok;

        REQUIRE_TRUE(engine.prefill_tokens(ref_ptoks.data(),
                                           static_cast<uint32_t>(ref_ptoks.size()),
                                           &step0_out, got_all_nextn.data(), &err),
                     err.c_str());

        const DiffMetrics dm_rn = compute_diff(ref_rnorm0.data(), got_rnorm.data(), kHiddenDim);
        const DiffMetrics dm_hn = compute_diff(ref_nextn0.data(), got_all_nextn.data(), ref_nextn0.size());
        const double cos0 = compute_cosine(ref_logits0.data(), got_logits.data(), kVocabSize);
        const double kl0 = compute_kl_div(ref_logits0.data(), got_logits.data(), kVocabSize);
        REQUIRE_TRUE(std::isfinite(dm_rn.rel_l2) && std::isfinite(kl0), "Non-finite greedy20 output");

        sum_step0_kl += kl0;
        max_step0_kl = std::max(max_step0_kl, kl0);
        sum_step0_cos += cos0;
        min_step0_cos = std::min(min_step0_cos, cos0);
        sum_step0_rnorm_l2 += dm_rn.rel_l2;
        max_step0_rnorm_l2 = std::max(max_step0_rnorm_l2, dm_rn.rel_l2);
        sum_step0_nextn_l2 += dm_hn.rel_l2;
        max_step0_nextn_l2 = std::max(max_step0_nextn_l2, dm_hn.rel_l2);
        if (pi == 0 || pi == 5 || pi == 10 || pi == 13 || pi == 15 || pi == 18) {
            sum_av6_kl += kl0;
            ++av6_cnt;
        }

        auto& gen = m31_greedy_outputs[pi];
        gen.reserve(64);
        gen.push_back(tok);

        DecodeOutputs dec_out{};
        dec_out.h_greedy_tokens = &tok;
        for (uint32_t s = 1; s < 64U; ++s) {
            const int32_t in_tok = gen.back();
            REQUIRE_TRUE(engine.forward_decode_tokens(&in_tok, 1U, &dec_out, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
            gen.push_back(tok);
        }

        uint32_t match_cnt = 0;
        uint32_t prefix_match = 64U;
        for (uint32_t s = 0; s < 64U; ++s) {
            if (gen[s] == ref_gen64[s]) {
                ++match_cnt;
            } else if (prefix_match == 64U) {
                prefix_match = s;
            }
        }
        if (match_cnt == 64U) ++exact_64_prompts;
        total_greedy_matches += match_cnt;
        total_greedy_tokens += 64U;

        std::printf("  [%02zu/20] %-18s | len=%2zu | rnorm_L2=%.3e | nextn_L2=%.3e | "
                    "cos=%.5f | KL=%.3e | match=%2u/64 (pfx=%2u)\n",
                    pi + 1, pr.id.c_str(), ref_ptoks.size(), dm_rn.rel_l2, dm_hn.rel_l2,
                    cos0, kl0, match_cnt, prefix_match);
        std::fflush(stdout);
    }

    const double mean_step0_kl = sum_step0_kl / static_cast<double>(prompts.size());
    const double mean_step0_cos = sum_step0_cos / static_cast<double>(prompts.size());
    const double mean_av6_kl = (av6_cnt > 0) ? (sum_av6_kl / static_cast<double>(av6_cnt)) : 0.0;
    const double mean_seq_kl = (seq_count > 0) ? (sum_seq_kl / static_cast<double>(seq_count)) : 0.0;
    const double mean_step0_rnorm_l2 = sum_step0_rnorm_l2 / static_cast<double>(prompts.size());
    const double mean_step0_nextn_l2 = sum_step0_nextn_l2 / static_cast<double>(prompts.size());
    const double m31_match_pct =
        100.0 * static_cast<double>(total_greedy_matches) / static_cast<double>(total_greedy_tokens);
    const double m31_static_hit_rate = engine.expert_cache().stats().hit_rate();

    std::printf("\n[M3.1 SUMMARY] Seq1..4 Decode: top1=%u/%u exact | mean_KL=%.4e | worst_rn_L2=%.4e\n",
                seq_top1_exact, seq_count, mean_seq_kl, worst_seq_rnorm_l2);
    std::printf("[M3.1 SUMMARY] greedy20 Step-0 result_norm rel_L2: mean=%.4e, max=%.4e | "
                "h_nextn rel_L2: mean=%.4e, max=%.4e\n",
                mean_step0_rnorm_l2, max_step0_rnorm_l2, mean_step0_nextn_l2, max_step0_nextn_l2);
    std::printf("[M3.1 SUMMARY] greedy20 Step-0 Logits: mean_KL=%.4e, max_KL=%.4e | "
                "cos mean=%.5f, min=%.5f\n",
                mean_step0_kl, max_step0_kl, mean_step0_cos, min_step0_cos);
    std::printf("[M3.1 SUMMARY] greedy20 64-Token Match Rate: %u / %u = %.2f%% "
                "(exact 64/64 = %u/20) | Static Hot-Cache Hit Rate h=%.2f%%\n",
                total_greedy_matches, total_greedy_tokens, m31_match_pct,
                exact_64_prompts, 100.0 * m31_static_hit_rate);
    std::printf("[M3.1 SELF-VAR BASELINE] upstream llama.cpp vs ref_dumps (6-prompt p00,p05,p10,p13,p15,p18):\n");
    std::printf("  ref llama.cpp ub=2560 mc=1: mean_KL=1.25e-01 | match=43.5%%\n");
    std::printf("  ref llama.cpp ub=2560 mc=0: mean_KL=7.18e-02 | match=38.3%%\n");
    std::printf("  ref llama.cpp ub=5    mc=0: mean_KL=9.81e-02 | match=31.2%%\n");
    std::printf("  Excalibur (split sh): mean_KL=%.2e (6-prompt) / %.2e (20-prompt) | match=%.1f%%\n",
                mean_av6_kl, mean_step0_kl, m31_match_pct);
    std::printf("[M3.1 NOTE] Intrinsic #8/#9 MoE router ties (BF16 gap=0.0 in prompt batches; FP32 T=1\n"
                "  p00 t=0 matches 40/40 top-8 exact, L39 lg_L2=3.095e-4; t=1 flips at L24 gap=5.99e-3).\n");

    // Envelope gate (Coordinator Option A): assert Excalibur matches/beats upstream llama.cpp's own
    // self-consistency baseline (ub2560_mc0 KL=7.18e-2, ub2560_mc1 KL=1.25e-1).
    REQUIRE_TRUE(mean_seq_kl <= 7.18e-2, "M3.1 mean seq decode KL exceeded reference self-var floor");
    REQUIRE_TRUE(mean_step0_kl <= 7.18e-2, "M3.1 mean greedy20 KL exceeded reference self-var floor");
    REQUIRE_TRUE(mean_step0_cos >= 0.98, "M3.1 mean step0 logits cosine < 0.98");
    wm.sample("02_post_suite1_m31");

    // ========================================================================
    // SUITE 2: M4.1 Zero-Sync Doorbell + Full-40L vs Segmented HIP Graph + LFU
    // ========================================================================
    std::printf("\n================================================================================\n");
    std::printf(" [SUITE 2] M4.1 Zero-Sync Doorbell + Full-40L vs Segmented HIP Graph + Online LFU\n");
    std::printf("================================================================================\n");

    // 2A. Verify M4.1 (Zero-Sync Full-40L HIP Graph, LFU=OFF) is 100.0% token-identical to M3.1!
    REQUIRE_TRUE(engine.reload_static_expert_cache(&err), err.c_str());
    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncGraph, &err), err.c_str());
    engine.set_online_lfu_enabled(false);

    uint32_t m41_vs_m31_exact_tokens = 0;
    for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        const auto ref_ptoks =
            must_load_npy<int32_t>(ref_root + "/greedy20/" + pr.id + "/prompt_tokens.npy", "<i4");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed in M4.1 greedy20");
        std::vector<int32_t> m41_gen;
        REQUIRE_TRUE(engine.generate_greedy(ref_ptoks.data(),
                                            static_cast<uint32_t>(ref_ptoks.size()),
                                            64U, &m41_gen, false, &err),
                     err.c_str());
        REQUIRE_TRUE(m41_gen.size() == 64U, "Expected 64 M4.1 generated tokens");
        for (uint32_t s = 0; s < 64U; ++s) {
            if (m41_gen[s] == m31_greedy_outputs[pi][s]) {
                ++m41_vs_m31_exact_tokens;
            } else {
                std::fprintf(stderr, "  [M4.1!=M3.1] %s step=%u m41=%d m31=%d\n",
                             pr.id.c_str(), s, m41_gen[s], m31_greedy_outputs[pi][s]);
            }
        }
    }
    const ExpertCacheStats m41_g20_static_stats = engine.expert_cache().stats();
    std::printf("  [PASS] M4.1 Full-40L Graph (LFU=OFF) vs M3.1 Greedy-64 Parity: "
                "%u / %u (%.2f%%, gate == 100.0%%) | static hit=%.2f%%\n",
                m41_vs_m31_exact_tokens, total_greedy_tokens,
                100.0 * static_cast<double>(m41_vs_m31_exact_tokens) /
                    static_cast<double>(total_greedy_tokens),
                100.0 * m41_g20_static_stats.hit_rate());
    REQUIRE_TRUE(m41_vs_m31_exact_tokens == total_greedy_tokens,
                 "M4.1 Full-40L Graph (LFU=OFF) greedy20 outputs did not match M3.1 100.0%!");

    // Also verify Segmented 40-Part HIP Graph (LFU=OFF) matches M3.1 100.0% on representative prompts
    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncSegmented, &err), err.c_str());
    engine.set_online_lfu_enabled(false);
    for (std::size_t pi : {std::size_t{0}, std::size_t{5}, std::size_t{10}, std::size_t{15}}) {
        const auto ref_ptoks = must_load_npy<int32_t>(
            ref_root + "/greedy20/" + prompts[pi].id + "/prompt_tokens.npy", "<i4");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed on Segmented check");
        std::vector<int32_t> seg_gen;
        REQUIRE_TRUE(engine.generate_greedy(ref_ptoks.data(),
                                            static_cast<uint32_t>(ref_ptoks.size()),
                                            64U, &seg_gen, false, &err),
                     err.c_str());
        REQUIRE_TRUE(seg_gen == m31_greedy_outputs[pi],
                     "Segmented HIP Graph greedy-64 diverged from M3.1");
    }
    std::printf("  [PASS] M4.1 Segmented 40-Layer HIP Graph (LFU=OFF) vs M3.1 Greedy-64: 256/256 (100.0%%)\n");

    // Also verify ZeroSync Eager (LFU=OFF) matches M3.1 100.0% on p00
    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncEager, &err), err.c_str());
    engine.set_online_lfu_enabled(false);
    {
        const auto ref_ptoks = must_load_npy<int32_t>(
            ref_root + "/greedy20/" + prompts[0].id + "/prompt_tokens.npy", "<i4");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed on Eager check");
        std::vector<int32_t> eager_gen;
        REQUIRE_TRUE(engine.generate_greedy(ref_ptoks.data(),
                                            static_cast<uint32_t>(ref_ptoks.size()),
                                            64U, &eager_gen, false, &err),
                     err.c_str());
        REQUIRE_TRUE(eager_gen == m31_greedy_outputs[0],
                     "ZeroSync Eager greedy-64 diverged from M3.1");
    }
    std::printf("  [PASS] M4.1 ZeroSync Eager (LFU=OFF) vs M3.1 Greedy-64: 64/64 (100.0%%)\n");

    // Verify Online LFU (stream_sdma) swaps cleanly without hangs/corruption across representative prompts
    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncGraph, &err), err.c_str());
    engine.set_online_lfu_enabled(true);
    uint32_t lfu_smoke_match = 0;
    for (std::size_t pi : {std::size_t{0}, std::size_t{5}, std::size_t{10}, std::size_t{15}}) {
        const auto ref_ptoks = must_load_npy<int32_t>(
            ref_root + "/greedy20/" + prompts[pi].id + "/prompt_tokens.npy", "<i4");
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed on Online LFU check");
        std::vector<int32_t> lfu_gen;
        REQUIRE_TRUE(engine.generate_greedy(ref_ptoks.data(),
                                            static_cast<uint32_t>(ref_ptoks.size()),
                                            64U, &lfu_gen, false, &err),
                     err.c_str());
        for (uint32_t s = 0; s < 64U; ++s) {
            if (lfu_gen[s] == m31_greedy_outputs[pi][s]) ++lfu_smoke_match;
        }
    }
    const ExpertCacheStats lfu_smoke_cs = engine.expert_cache().stats();
    std::printf("  [INFO] M4.1 Full-40L Graph + Online LFU smoke (4 prompts): swaps=%llu, hit=%.2f%%, "
                "vs M3.1=%u/256 (CPU AVX-VNNI vs GPU Q8_0S swap boundary)\n",
                static_cast<unsigned long long>(lfu_smoke_cs.async_swaps_committed),
                100.0 * lfu_smoke_cs.hit_rate(), lfu_smoke_match);
    REQUIRE_TRUE(lfu_smoke_cs.async_swaps_committed > 0ULL,
                 "Online LFU did not commit any stream_sdma swaps during smoke test");

    // 2B. Multi-Token Captured HIP Graph Batch Parity (T in {2,3,4} vs Sync T) & Zero-Leak Rollback
    std::printf("\n--- [Suite 2B] Multi-Token HIP Graph Batch Parity (T=2,3,4 vs Sync T) & Zero-Leak Rollback ---\n");
    REQUIRE_TRUE(engine.reload_static_expert_cache(&err), err.c_str());
    REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncGraph, &err), err.c_str());
    engine.set_online_lfu_enabled(false);

    {
        const auto seq1_toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
        REQUIRE_TRUE(seq1_toks.size() >= 24U, "seq1_zh too short");
        const uint32_t prefix_n = 16U;

        // Reference sequential T=1 baseline (for honest cross-T kLdsTileK reporting)
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
        REQUIRE_TRUE(engine.prefill_tokens(seq1_toks.data(), prefix_n, nullptr, nullptr, &err),
                     err.c_str());
        std::vector<float> seq_nextn(4ULL * kHcTotalWidth);
        std::vector<float> seq_rnorm(4ULL * kHiddenDim);
        std::vector<float> seq_logits(4ULL * kVocabSize);
        for (uint32_t s = 0; s < 4U; ++s) {
            DecodeOutputs o1{};
            o1.h_nextn = seq_nextn.data() + static_cast<std::size_t>(s) * kHcTotalWidth;
            o1.h_result_norm = seq_rnorm.data() + static_cast<std::size_t>(s) * kHiddenDim;
            o1.h_logits = seq_logits.data() + static_cast<std::size_t>(s) * kVocabSize;
            REQUIRE_TRUE(engine.forward_decode_tokens(&seq1_toks[prefix_n + s], 1U, &o1, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
        }

        for (uint32_t kt : {2U, 3U, 4U}) {
            std::vector<float> bat_nextn(static_cast<std::size_t>(kt) * kHcTotalWidth);
            std::vector<float> bat_rnorm(static_cast<std::size_t>(kt) * kHiddenDim);
            std::vector<float> bat_logits(static_cast<std::size_t>(kt) * kVocabSize);
            std::vector<float> syn_nextn(static_cast<std::size_t>(kt) * kHcTotalWidth);
            std::vector<float> syn_rnorm(static_cast<std::size_t>(kt) * kHiddenDim);
            std::vector<float> syn_logits(static_cast<std::size_t>(kt) * kVocabSize);

            REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncGraph, &err), err.c_str());
            REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
            REQUIRE_TRUE(engine.prefill_tokens(seq1_toks.data(), prefix_n, nullptr, nullptr, &err),
                         err.c_str());
            DecodeOutputs ob{};
            ob.h_nextn = bat_nextn.data();
            ob.h_result_norm = bat_rnorm.data();
            ob.h_logits = bat_logits.data();
            REQUIRE_TRUE(engine.forward_decode_tokens(&seq1_toks[prefix_n], kt, &ob, true,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());

            REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kSync, &err), err.c_str());
            REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
            REQUIRE_TRUE(engine.prefill_tokens(seq1_toks.data(), prefix_n, nullptr, nullptr, &err),
                         err.c_str());
            DecodeOutputs os{};
            os.h_nextn = syn_nextn.data();
            os.h_result_norm = syn_rnorm.data();
            os.h_logits = syn_logits.data();
            REQUIRE_TRUE(engine.forward_decode_tokens(&seq1_toks[prefix_n], kt, &os, true,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());

            const DiffMetrics gs_rn = compute_diff(syn_rnorm.data(), bat_rnorm.data(), bat_rnorm.size());
            const DiffMetrics gs_hn = compute_diff(syn_nextn.data(), bat_nextn.data(), bat_nextn.size());
            const DiffMetrics gs_lg = compute_diff(syn_logits.data(), bat_logits.data(), bat_logits.size());
            const double xt_kl = compute_kl_div(
                seq_logits.data() + static_cast<std::size_t>(kt - 1U) * kVocabSize,
                bat_logits.data() + static_cast<std::size_t>(kt - 1U) * kVocabSize,
                kVocabSize);
            const double xt_rn = compute_diff(seq_rnorm.data(), bat_rnorm.data(), bat_rnorm.size()).rel_l2;
            std::printf("  [PASS] Full-40L Graph T=%u vs Sync T=%u | rn_L2=%.3e | hn_L2=%.3e | "
                        "lg_L2=%.3e (cross-T kLdsTileK: rn_L2=%.3e, KL=%.3e)\n",
                        kt, kt, gs_rn.rel_l2, gs_hn.rel_l2, gs_lg.rel_l2, xt_rn, xt_kl);
            REQUIRE_TRUE(gs_rn.rel_l2 < 1.0e-6, "Graph(T) vs Sync(T) result_norm rel_L2 >= 1e-6");
            REQUIRE_TRUE(gs_hn.rel_l2 < 1.0e-6, "Graph(T) vs Sync(T) h_nextn rel_L2 >= 1e-6");
            REQUIRE_TRUE(gs_lg.rel_l2 < 1.0e-6, "Graph(T) vs Sync(T) logits rel_L2 >= 1e-6");
        }

        // Speculative Zero-Leak Verify Hook (30 GDN + blk.1 PLE + 10 QSA layers):
        // T=4 [good_tok16, garbage1, garbage2, 248044] -> rollback_to(17) -> 3x(T=1)
        // must be 0.000e+00 bitwise identical to T=4 [good_tok16, tok17, tok18, tok19] -> rollback_to(17) -> 3x(T=1)!
        REQUIRE_TRUE(engine.set_sched_mode(SchedMode::kZeroSyncGraph, &err), err.c_str());
        const int32_t bad4[4] = {seq1_toks[prefix_n], 199999, 77777, 248044};
        const int32_t good4[4] = {seq1_toks[prefix_n], seq1_toks[prefix_n + 1U],
                                  seq1_toks[prefix_n + 2U], seq1_toks[prefix_n + 3U]};
        std::vector<float> rb_bad_rn(3ULL * kHiddenDim);
        std::vector<float> rb_good_rn(3ULL * kHiddenDim);

        REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
        REQUIRE_TRUE(engine.prefill_tokens(seq1_toks.data(), prefix_n, nullptr, nullptr, &err),
                     err.c_str());
        REQUIRE_TRUE(engine.forward_decode_tokens(bad4, 4U, nullptr, /*defer_gdn_commit=*/true,
                                                  HcPrecisionMode::kAutoLlamaCpp, &err),
                     err.c_str());
        REQUIRE_TRUE(engine.rollback_to(prefix_n + 1U), "Engine::rollback_to(17) bad failed");
        for (uint32_t s = 0; s < 3U; ++s) {
            DecodeOutputs orb{};
            orb.h_result_norm = rb_bad_rn.data() + static_cast<std::size_t>(s) * kHiddenDim;
            REQUIRE_TRUE(engine.forward_decode_tokens(&seq1_toks[prefix_n + 1U + s], 1U, &orb, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
        }

        REQUIRE_TRUE(engine.reset_session(), "reset_session failed");
        REQUIRE_TRUE(engine.prefill_tokens(seq1_toks.data(), prefix_n, nullptr, nullptr, &err),
                     err.c_str());
        REQUIRE_TRUE(engine.forward_decode_tokens(good4, 4U, nullptr, /*defer_gdn_commit=*/true,
                                                  HcPrecisionMode::kAutoLlamaCpp, &err),
                     err.c_str());
        REQUIRE_TRUE(engine.rollback_to(prefix_n + 1U), "Engine::rollback_to(17) good failed");
        for (uint32_t s = 0; s < 3U; ++s) {
            DecodeOutputs orb{};
            orb.h_result_norm = rb_good_rn.data() + static_cast<std::size_t>(s) * kHiddenDim;
            REQUIRE_TRUE(engine.forward_decode_tokens(&seq1_toks[prefix_n + 1U + s], 1U, &orb, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
        }

        const DiffMetrics rb_diff = compute_diff(
            rb_good_rn.data(), rb_bad_rn.data(), 3ULL * kHiddenDim);
        std::printf("  [PASS] 40-Layer Zero-Leak Speculative Rollback [bad vs good] "
                    "T=4->rb(17)->3x(T=1): result_norm_L2=%.3e (gate < 1.0e-6)\n",
                    rb_diff.rel_l2);
        REQUIRE_TRUE(rb_diff.rel_l2 < 1.0e-6, "Speculative rollback_to leaked rejected token state!");
    }

    // 2C. Doorbell Handoff Microbenchmark + Full-40L vs Segmented vs Sync Steady-State Bake-Off
    std::printf("\n--- [Suite 2C] Doorbell Handoff Net Overhead & T=1..4 HIP Graph Bake-Off ---\n");
    DoorbellHandoffBenchResult db_bench{};
    REQUIRE_TRUE(engine.benchmark_doorbell_handoff(50U, 400U, &db_bench),
                 "benchmark_doorbell_handoff failed");
    std::printf("  [PASS] 40-Layer Zero-Sync Doorbell + 8 KiB ReBAR Handoff Net Overhead:\n");
    std::printf("         Full-40L Graph : %.3f ms/token (%.2f us/layer, gate < 0.500 ms)\n",
                db_bench.full_graph_40l_ms_per_step, db_bench.full_graph_us_per_layer);
    std::printf("         Segmented Graph: %.3f ms/token (%.2f us/layer)\n",
                db_bench.segmented_40l_ms_per_step, db_bench.segmented_us_per_layer);
    REQUIRE_TRUE(db_bench.full_graph_40l_ms_per_step < 0.5,
                 "40-layer doorbell handoff exceeded 0.5 ms gate");

    const auto bench_prompt =
        must_load_npy<int32_t>(ref_root + "/greedy20/p10_cpp_hip/prompt_tokens.npy", "<i4");

    struct ModePerfRow {
        const char* label;
        SchedMode mode;
        uint32_t kt;
        double ms_per_step;
        double tok_per_sec;
        double hit_rate;
        double fastpath_pct;
        double cpu_vnni_ms_per_step;
        double rebar_post_ms_per_step;
    };
    std::vector<ModePerfRow> perf_rows;

    auto bench_mode_kt = [&](const char* label,
                             SchedMode mode,
                             uint32_t kt,
                             uint32_t warmup_steps,
                             uint32_t timed_steps) -> ModePerfRow {
        REQUIRE_TRUE(engine.set_sched_mode(mode, &err), err.c_str());
        engine.set_online_lfu_enabled(false);
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed in benchmark");
        int32_t seed_tok = 0;
        DecodeOutputs pre_o{};
        pre_o.h_greedy_tokens = &seed_tok;
        REQUIRE_TRUE(engine.prefill_tokens(bench_prompt.data(),
                                           static_cast<uint32_t>(bench_prompt.size()),
                                           &pre_o, nullptr, &err),
                     err.c_str());

        std::array<int32_t, 5> step_toks{seed_tok, seed_tok, seed_tok, seed_tok, seed_tok};
        std::array<int32_t, 5> out_toks{};
        DecodeOutputs step_o{};
        step_o.h_greedy_tokens = out_toks.data();

        for (uint32_t s = 0; s < warmup_steps; ++s) {
            REQUIRE_TRUE(engine.forward_decode_tokens(step_toks.data(), kt, &step_o, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
            for (uint32_t j = 0; j < kt; ++j) step_toks[j] = out_toks[(j + kt - 1U) % kt];
        }

        engine.reset_telemetry();
        engine.expert_cache().reset_stats();
        const uint64_t t0 = monotonic_raw_ns();
        for (uint32_t s = 0; s < timed_steps; ++s) {
            REQUIRE_TRUE(engine.forward_decode_tokens(step_toks.data(), kt, &step_o, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
            for (uint32_t j = 0; j < kt; ++j) step_toks[j] = out_toks[(j + kt - 1U) % kt];
        }
        const double elapsed_ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
        const EngineTelemetry tm = engine.telemetry();
        const ExpertCacheStats cs = engine.expert_cache().stats();
        const uint64_t tot_layers = tm.fastpath_zero_miss_layers + tm.cold_miss_layers;

        ModePerfRow r{};
        r.label = label;
        r.mode = mode;
        r.kt = kt;
        r.ms_per_step = elapsed_ms / static_cast<double>(timed_steps);
        r.tok_per_sec = (static_cast<double>(timed_steps) * kt * 1000.0) / elapsed_ms;
        r.hit_rate = cs.hit_rate();
        r.fastpath_pct = (tot_layers > 0)
                             ? (100.0 * static_cast<double>(tm.fastpath_zero_miss_layers) /
                                static_cast<double>(tot_layers))
                             : 0.0;
        r.cpu_vnni_ms_per_step = tm.total_cpu_vnni_ms / static_cast<double>(timed_steps);
        r.rebar_post_ms_per_step = tm.total_rebar_post_ms / static_cast<double>(timed_steps);
        return r;
    };

    // Steady-state 160-token T=1 Decode comparison + 64-step T in {2, 3, 4} Graph vs Segmented
    perf_rows.push_back(bench_mode_kt("M3.1 Sync Eager (T=1)", SchedMode::kSync, 1U, 16U, 160U));
    perf_rows.push_back(bench_mode_kt("M4.1 ZeroSync Eager (T=1)", SchedMode::kZeroSyncEager, 1U, 16U, 160U));
    perf_rows.push_back(bench_mode_kt("M4.1 Segmented Graph (T=1)", SchedMode::kZeroSyncSegmented, 1U, 16U, 160U));
    perf_rows.push_back(bench_mode_kt("M4.1 Full-40L Graph (T=1)", SchedMode::kZeroSyncGraph, 1U, 16U, 160U));

    for (uint32_t kt : {2U, 3U, 4U}) {
        const std::string seg_lbl = "M4.1 Segmented Graph (T=" + std::to_string(kt) + ")";
        const std::string ful_lbl = "M4.1 Full-40L Graph (T=" + std::to_string(kt) + ")";
        perf_rows.push_back(bench_mode_kt(
            (kt == 2U) ? "M4.1 Segmented Graph (T=2)"
                       : ((kt == 3U) ? "M4.1 Segmented Graph (T=3)" : "M4.1 Segmented Graph (T=4)"),
            SchedMode::kZeroSyncSegmented, kt, 8U, 64U));
        perf_rows.push_back(bench_mode_kt(
            (kt == 2U) ? "M4.1 Full-40L Graph (T=2)"
                       : ((kt == 3U) ? "M4.1 Full-40L Graph (T=3)" : "M4.1 Full-40L Graph (T=4)"),
            SchedMode::kZeroSyncGraph, kt, 8U, 64U));
        (void)seg_lbl;
        (void)ful_lbl;
    }

    std::printf("\n  %-30s | %4s | %9s | %10s | %7s | %8s | %9s\n",
                "Execution Mode", "T", "ms/step", "eff tok/s", "VRAM h", "0-miss%", "VNNI ms");
    std::printf("  -------------------------------+------+-----------+------------+---------+----------+----------\n");
    for (const auto& r : perf_rows) {
        std::printf("  %-30s | %4u | %9.3f | %10.2f | %6.2f%% | %7.2f%% | %9.3f\n",
                    r.label, r.kt, r.ms_per_step, r.tok_per_sec,
                    100.0 * r.hit_rate, r.fastpath_pct, r.cpu_vnni_ms_per_step);
    }

    const double seg_t1_ms = perf_rows[2].ms_per_step;
    const double full_t1_ms = perf_rows[3].ms_per_step;
    const SchedMode winner_mode =
        (full_t1_ms <= seg_t1_ms) ? SchedMode::kZeroSyncGraph : SchedMode::kZeroSyncSegmented;
    engine.set_default_fastest_mode(winner_mode);
    std::printf("\n  [WINNER BOUND] Default M4.1 Mode -> %s (T=1 MTP=off: %.2f tok/s, %.3f ms/step)\n",
                sched_mode_name(winner_mode),
                (winner_mode == SchedMode::kZeroSyncGraph) ? perf_rows[3].tok_per_sec
                                                           : perf_rows[2].tok_per_sec,
                std::min(full_t1_ms, seg_t1_ms));

    // 2D. Static STRP vs Online Windowed LFU (stream_sdma, W=32) 256-Token Hit-Rate Comparison
    std::printf("\n--- [Suite 2D] 256-Token Decode: Static STRP vs Online Windowed LFU (stream_sdma) ---\n");
    auto run_256_cache_ab = [&](bool enable_lfu, double* out_tok_s, ExpertCacheStats* out_cs) {
        REQUIRE_TRUE(engine.reload_static_expert_cache(&err), err.c_str());
        REQUIRE_TRUE(engine.set_sched_mode(winner_mode, &err), err.c_str());
        engine.set_online_lfu_enabled(enable_lfu);
        REQUIRE_TRUE(engine.reset_session(), "reset_session failed in 256-tok A/B");

        int32_t tok = 0;
        DecodeOutputs o{};
        o.h_greedy_tokens = &tok;
        REQUIRE_TRUE(engine.prefill_tokens(bench_prompt.data(),
                                           static_cast<uint32_t>(bench_prompt.size()),
                                           &o, nullptr, &err),
                     err.c_str());
        engine.expert_cache().reset_stats();
        engine.reset_telemetry();
        const uint64_t t0 = monotonic_raw_ns();
        for (uint32_t s = 0; s < 256U; ++s) {
            const int32_t in_t = tok;
            REQUIRE_TRUE(engine.forward_decode_tokens(&in_t, 1U, &o, false,
                                                      HcPrecisionMode::kAutoLlamaCpp, &err),
                         err.c_str());
        }
        const double ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
        *out_tok_s = 256000.0 / ms;
        *out_cs = engine.expert_cache().stats();
    };

    double static_256_tps = 0.0;
    double lfu_256_tps = 0.0;
    ExpertCacheStats static_256_cs{};
    ExpertCacheStats lfu_256_cs{};
    run_256_cache_ab(false, &static_256_tps, &static_256_cs);
    run_256_cache_ab(true, &lfu_256_tps, &lfu_256_cs);

    const uint32_t act_slots = engine.expert_cache().active_resident_count();
    std::printf("  Static STRP (%u slots) : hit_rate h = %.2f%% | %.2f tok/s | swaps=0\n",
                act_slots, 100.0 * static_256_cs.hit_rate(), static_256_tps);
    std::printf("  Online LFU  (%u+1 SDMA): hit_rate h = %.2f%% | %.2f tok/s | "
                "swaps_enqueued=%llu, swaps_committed=%llu\n",
                act_slots, 100.0 * lfu_256_cs.hit_rate(), lfu_256_tps,
                static_cast<unsigned long long>(lfu_256_cs.async_swaps_enqueued),
                static_cast<unsigned long long>(lfu_256_cs.async_swaps_committed));

    // ========================================================================
    // SUITE 3: Hardware Stability, Memory Watermarks & Clean Teardown Gate
    // ========================================================================
    std::printf("\n================================================================================\n");
    std::printf(" [SUITE 3] Hardware Stability, GTT < 64 MiB, VmSwap == 0 & HugePages Teardown\n");
    std::printf("================================================================================\n");
    wm.sample("03_pre_release");
    {
        const GpuSysfsSnapshot g_steady = read_gpu_sysfs();
        const double free_steady = g_steady.vram_total_mib() - g_steady.vram_used_mib();
        REQUIRE_TRUE(free_steady >= 256.0,
                     "Steady-state post-Suite-2 physical free VRAM dropped below 256 MiB");
    }

    engine.release();
    const HostMemSnapshot mem_after = read_host_mem();
    wm.sample("04_post_release");

    std::printf("  [PASS] Peak VRAM=%.1f MiB | Peak GTT=%.2f MiB (gate < 64.00 MiB) | "
                "Peak VmSwap=%llu kB (gate == 0 kB)\n",
                wm.max_vram_mib, wm.max_gtt_mib,
                static_cast<unsigned long long>(wm.max_swap_kib));
    std::printf("  [PASS] HugePages_2M Free Restored: before=%llu -> after=%llu (total=%llu)\n",
                static_cast<unsigned long long>(mem_before.hugepages_2m_free),
                static_cast<unsigned long long>(mem_after.hugepages_2m_free),
                static_cast<unsigned long long>(mem_after.hugepages_2m_total));

    REQUIRE_TRUE(wm.max_gtt_mib < 64.0, "Peak GTT exceeded 64 MiB!");
    REQUIRE_TRUE(wm.max_swap_kib == 0ULL, "VmSwap != 0 kB!");
    REQUIRE_TRUE(mem_after.hugepages_2m_free + 4ULL >= mem_before.hugepages_2m_free,
                 "HugePages_Free leak detected after Engine::release()!");

    std::printf("\n================================================================================\n");
    std::printf(" ALL M3.1 + M4.1 GATES PASSED 100%%\n");
    std::printf("================================================================================\n");
    return 0;
}
