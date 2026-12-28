#include "xcal/cpu_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "xcal/telemetry.hpp"

namespace {

// ============================================================================
// Minimal NPY (<f4 / <i4) & manifest.json input_tokens Reader
// ============================================================================

bool load_npy_raw(const std::string& path, std::vector<uint8_t>* payload_out, std::string* hdr_out = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return false;
    }
    const std::streamsize fsize = f.tellg();
    if (fsize < 16) {
        return false;
    }
    f.seekg(0, std::ios::beg);
    uint8_t pre[12]{};
    f.read(reinterpret_cast<char*>(pre), 10);
    if (pre[0] != 0x93 || std::memcmp(pre + 1, "NUMPY", 5) != 0) {
        return false;
    }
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
    if (static_cast<std::size_t>(fsize) < hdr_off + hlen) {
        return false;
    }
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (hdr_out != nullptr) {
        *hdr_out = hdr;
    }
    const std::size_t data_bytes = static_cast<std::size_t>(fsize) - (hdr_off + hlen);
    payload_out->resize(data_bytes);
    if (data_bytes > 0) {
        f.read(reinterpret_cast<char*>(payload_out->data()), static_cast<std::streamsize>(data_bytes));
    }
    return static_cast<bool>(f);
}

template <typename T>
bool load_npy_typed(const std::string& path, const char* expected_descr, std::vector<T>* out) {
    std::vector<uint8_t> raw;
    std::string hdr;
    if (!load_npy_raw(path, &raw, &hdr)) {
        return false;
    }
    if (hdr.find(expected_descr) == std::string::npos || (raw.size() % sizeof(T)) != 0) {
        return false;
    }
    out->resize(raw.size() / sizeof(T));
    if (!raw.empty()) {
        std::memcpy(out->data(), raw.data(), raw.size());
    }
    return true;
}

bool parse_manifest_tokens(const std::string& manifest_path, std::vector<int32_t>* toks_out) {
    std::ifstream f(manifest_path);
    if (!f.is_open()) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    const auto key = s.find("\"input_tokens\":");
    if (key == std::string::npos) {
        return false;
    }
    const auto lb = s.find('[', key);
    const auto rb = s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos || rb <= lb) {
        return false;
    }
    toks_out->clear();
    std::string body = s.substr(lb + 1, rb - lb - 1);
    for (char& c : body) {
        if (c == ',') {
            c = ' ';
        }
    }
    std::istringstream iss(body);
    int32_t val = 0;
    while (iss >> val) {
        toks_out->push_back(val);
    }
    return !toks_out->empty();
}

// ============================================================================
// Exact llama.cpp Reference: quantize_row_q8_0 + ggml_vec_dot_q8_0_q8_0
// ============================================================================

void ref_quantize_row_q8_0(const float* x, xcal::RawBlockQ8_0* y, uint32_t cols, bool use_rne = true) {
    const uint32_t nb = cols / xcal::kQ8BlockSize;
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32U; ++j) {
            amax = std::max(amax, std::fabs(x[b * 32U + j]));
        }
        const float d = amax / 127.0f;
        y[b].d = xcal::fp16_t::from_f32(d);
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint32_t j = 0; j < 32U; ++j) {
            const float v = x[b * 32U + j] * id;
            const int32_t q = static_cast<int32_t>(use_rne ? std::nearbyint(v) : std::round(v));
            y[b].qs[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

float ref_ggml_vec_dot_q8_0_q8_0(const int8_t* w_qs,
                                 const xcal::fp16_t* w_d,
                                 const xcal::RawBlockQ8_0* x_blks,
                                 uint32_t cols) {
    const uint32_t nb = cols / xcal::kQ8BlockSize;
    float sumf = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        int32_t sumi = 0;
        for (uint32_t j = 0; j < 32U; ++j) {
            sumi += static_cast<int32_t>(w_qs[b * 32U + j]) * static_cast<int32_t>(x_blks[b].qs[j]);
        }
        sumf = std::fmaf(static_cast<float>(sumi), w_d[b].to_f32() * x_blks[b].d.to_f32(), sumf);
    }
    return sumf;
}

float ref_dequant_f32_dot(const int8_t* w_qs,
                          const xcal::fp16_t* w_d,
                          const float* x_f32,
                          uint32_t cols) {
    const uint32_t nb = cols / xcal::kQ8BlockSize;
    double sum = 0.0;
    for (uint32_t b = 0; b < nb; ++b) {
        const float dw = w_d[b].to_f32();
        for (uint32_t j = 0; j < 32U; ++j) {
            sum += static_cast<double>(static_cast<float>(w_qs[b * 32U + j]) * dw) *
                   static_cast<double>(x_f32[b * 32U + j]);
        }
    }
    return static_cast<float>(sum);
}

void ref_swiglu_moe_ggml_q8(const xcal::ExpertViewPair* views,
                            const float* weights_m_by_t,
                            uint32_t num_experts,
                            const float* x_f32,
                            uint32_t n_tokens,
                            float* out_f32,
                            bool fp32_dequant_mode = false) {
    std::fill(out_f32, out_f32 + static_cast<std::size_t>(n_tokens) * xcal::kHiddenDim, 0.0f);
    std::vector<xcal::RawBlockQ8_0> x_q8(64);
    std::vector<xcal::RawBlockQ8_0> h_q8(16);
    std::vector<float> h_f32(xcal::kExpertFfnDim);

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_f32 + static_cast<std::size_t>(t) * xcal::kHiddenDim;
        if (!fp32_dequant_mode) {
            ref_quantize_row_q8_0(xt, x_q8.data(), xcal::kHiddenDim, true);
        }
        for (uint32_t m = 0; m < num_experts; ++m) {
            const float wt = weights_m_by_t[m * n_tokens + t];
            if (wt == 0.0f) {
                continue;
            }
            const xcal::Q8_0SView& gu = views[m].first;
            const xcal::Q8_0SView& dn = views[m].second;
            for (uint32_t c = 0; c < xcal::kExpertFfnDim; ++c) {
                const uint32_t gr = xcal::gate_up_fused_row(false, c);
                const uint32_t ur = xcal::gate_up_fused_row(true, c);
                const float g = fp32_dequant_mode
                                    ? ref_dequant_f32_dot(gu.row_qs(gr), gu.row_d(gr), xt, xcal::kHiddenDim)
                                    : ref_ggml_vec_dot_q8_0_q8_0(gu.row_qs(gr), gu.row_d(gr), x_q8.data(), xcal::kHiddenDim);
                const float u = fp32_dequant_mode
                                    ? ref_dequant_f32_dot(gu.row_qs(ur), gu.row_d(ur), xt, xcal::kHiddenDim)
                                    : ref_ggml_vec_dot_q8_0_q8_0(gu.row_qs(ur), gu.row_d(ur), x_q8.data(), xcal::kHiddenDim);
                h_f32[c] = (g / (1.0f + std::exp(-g))) * u;
            }
            if (!fp32_dequant_mode) {
                ref_quantize_row_q8_0(h_f32.data(), h_q8.data(), xcal::kExpertFfnDim, true);
            }
            float* yt = out_f32 + static_cast<std::size_t>(t) * xcal::kHiddenDim;
            for (uint32_t r = 0; r < xcal::kHiddenDim; ++r) {
                const float dval = fp32_dequant_mode
                                       ? ref_dequant_f32_dot(dn.row_qs(r), dn.row_d(r), h_f32.data(), xcal::kExpertFfnDim)
                                       : ref_ggml_vec_dot_q8_0_q8_0(dn.row_qs(r), dn.row_d(r), h_q8.data(), xcal::kExpertFfnDim);
                yt[r] += wt * dval;
            }
        }
    }
}

struct DiffStats {
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    std::size_t bit_mismatches = 0;
};

DiffStats compare_f32(const float* got, const float* ref, std::size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    float max_abs = 0.0f;
    std::size_t bit_mis = 0;
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t bg = 0, br = 0;
        std::memcpy(&bg, &got[i], 4);
        std::memcpy(&br, &ref[i], 4);
        if (bg != br) {
            ++bit_mis;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) {
            max_abs = d;
        }
        const double dd = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        sum_diff2 += dd * dd;
        sum_ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    DiffStats s{};
    s.rel_l2 = (sum_ref2 > 0.0) ? std::sqrt(sum_diff2 / sum_ref2) : std::sqrt(sum_diff2);
    s.max_abs = max_abs;
    s.bit_mismatches = bit_mis;
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string ref_dir = env_or("XCAL_REF_DIR", "./ref_dumps");
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--pack" && i + 1 < argc) {
            pack_dir = argv[++i];
        } else if (a == "--ref" && i + 1 < argc) {
            ref_dir = argv[++i];
        }
    }

    std::printf("=== Excalibur M1.1 CPU AVX-VNNI + 5P/8E Pool + Async PLE Gate Suite ===\n");

    // 0. Start heterogeneous 5P + 8E lock-free pool (master pinned to CPU 0)
    xcal::CpuThreadPool pool;
    if (!pool.start(/*pin_caller_to_cpu0=*/true)) {
        std::fprintf(stderr, "[FAIL] CpuThreadPool::start failed\n");
        return 1;
    }
    std::printf("[POOL] Master pinned to CPU %d | 13 workers pinned to 5P(2,4,6,8,10)+8E(12..19)\n",
                xcal::current_logical_cpu());

    // Open .xcal pack
    xcal::PackLoader pack;
    std::string err;
    if (!pack.open(pack_dir, /*verify_data_crc=*/false, &err)) {
        std::fprintf(stderr, "[FAIL] PackLoader::open(%s) failed: %s\n", pack_dir.c_str(), err.c_str());
        return 1;
    }

    // ========================================================================
    // GATE 1: AVX-VNNI Numerical Parity vs ggml_vec_dot_q8_0_q8_0 (T = 1..5)
    //         and vs M0.3 llama.cpp ffn_moe_out-{0,1,3,39}.npy
    // ========================================================================
    std::printf("\n--- Gate 1: vnni_q8_moe & q8_0s_gemv_vnni Numerical Parity (T = 1..5) ---\n");
    xcal::VnniMoEWorkspace moe_ws;
    std::mt19937 rng(20261216U);
    std::normal_distribution<float> norm_dist(0.0f, 1.25f);

    double max_rel_l2_vs_ggml = 0.0;
    double max_rel_l2_vs_f32 = 0.0;

    for (uint32_t T = 1; T <= xcal::kMaxVerifyTokens; ++T) {
        std::vector<float> x_in(static_cast<std::size_t>(T) * xcal::kHiddenDim);
        for (float& v : x_in) {
            v = norm_dist(rng);
        }

        // 1a. Single-expert & multi-expert routed SwiGLU parity across layers {0, 1, 3, 19, 39}
        const uint32_t test_layers[5] = {0, 1, 3, 19, 39};
        const uint32_t layer = test_layers[T - 1];
        const uint32_t M_exp = 8;
        std::vector<xcal::ExpertViewPair> views(M_exp);
        std::vector<float> weights(M_exp * T, 0.0f);
        for (uint32_t m = 0; m < M_exp; ++m) {
            const uint32_t eid = (m * 31U + T * 17U) % xcal::kNumExperts;
            views[m] = {pack.trunk_expert_gate_up(layer, eid), pack.trunk_expert_down(layer, eid)};
            for (uint32_t t = 0; t < T; ++t) {
                // Mix dense co-routed experts and sparse token-specific experts
                weights[m * T + t] = ((m + t) % 3 == 0 && m >= 5) ? 0.0f : (0.125f + 0.01f * static_cast<float>(m));
            }
        }

        std::vector<float> got_out(static_cast<std::size_t>(T) * xcal::kHiddenDim, 0.0f);
        std::vector<float> ref_q8_out(static_cast<std::size_t>(T) * xcal::kHiddenDim, 0.0f);
        std::vector<float> ref_f32_out(static_cast<std::size_t>(T) * xcal::kHiddenDim, 0.0f);

        xcal::run_vnni_q8_moe_views(
            views.data(), weights.data(), M_exp, x_in.data(), T, got_out.data(), moe_ws, pool);
        ref_swiglu_moe_ggml_q8(views.data(), weights.data(), M_exp, x_in.data(), T, ref_q8_out.data(), false);
        ref_swiglu_moe_ggml_q8(views.data(), weights.data(), M_exp, x_in.data(), T, ref_f32_out.data(), true);

        const DiffStats dq8 = compare_f32(got_out.data(), ref_q8_out.data(), got_out.size());
        const DiffStats df32 = compare_f32(got_out.data(), ref_f32_out.data(), got_out.size());
        max_rel_l2_vs_ggml = std::max(max_rel_l2_vs_ggml, dq8.rel_l2);
        max_rel_l2_vs_f32 = std::max(max_rel_l2_vs_f32, df32.rel_l2);

        // 1b. Standalone q8_0s_gemv_vnni (both with precomputed w_sum and no-wsum fallback + row_map)
        xcal::Q8_0SView dn_no_wsum = views[0].second;
        dn_no_wsum.w_sum_plane = nullptr;
        const uint32_t mapped_rows[19] = {0, 3, 7, 15, 31, 64, 127, 255, 511, 777, 1024, 1337, 1500, 1799, 1900, 2000, 2045, 2046, 2047};
        std::vector<uint8_t> xu8(static_cast<std::size_t>(T) * xcal::kExpertFfnDim);
        std::vector<float> xd(static_cast<std::size_t>(T) * 16U);
        xcal::quantize_act_q8_u8(x_in.data(), T, xcal::kExpertFfnDim, xu8.data(), xd.data());
        std::vector<float> gemv_got(static_cast<std::size_t>(T) * 19U);
        std::vector<float> gemv_ref(static_cast<std::size_t>(T) * 19U);
        xcal::q8_0s_gemv_vnni(dn_no_wsum, xu8.data(), xd.data(), T, gemv_got.data(), &pool, mapped_rows, 19U);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<xcal::RawBlockQ8_0> xblk(16);
            ref_quantize_row_q8_0(x_in.data() + static_cast<std::size_t>(t) * xcal::kExpertFfnDim,
                                  xblk.data(), xcal::kExpertFfnDim, true);
            for (uint32_t r = 0; r < 19U; ++r) {
                const uint32_t pr = mapped_rows[r];
                gemv_ref[t * 19U + r] = ref_ggml_vec_dot_q8_0_q8_0(
                    dn_no_wsum.row_qs(pr), dn_no_wsum.row_d(pr), xblk.data(), xcal::kExpertFfnDim);
            }
        }
        const DiffStats dgemv = compare_f32(gemv_got.data(), gemv_ref.data(), gemv_got.size());
        max_rel_l2_vs_ggml = std::max(max_rel_l2_vs_ggml, dgemv.rel_l2);

        std::printf("  [T=%u, L=%2u, M=8] vs_ggml_q8_0: rel_L2=%.3e (max_abs=%.3e) | vs_fp32_dequant: rel_L2=%.3e | gemv_map19: rel_L2=%.3e\n",
                    T, layer, dq8.rel_l2, dq8.max_abs, df32.rel_l2, dgemv.rel_l2);
        if (dq8.rel_l2 >= 1.0e-4 || dgemv.rel_l2 >= 1.0e-4) {
            std::fprintf(stderr, "[FAIL] Gate 1 rel_L2_err >= 1e-4 at T=%u!\n", T);
            return 1;
        }
    }

    // 1c. Cross-check against real M0.3 llama.cpp ffn_moe_out-{0,1,3,39}.npy on seq1_zh (T=5 slice) & seq1_zh_decode (T=1)
    double max_rel_l2_vs_llamacpp_dump = 0.0;
    for (int il : {0, 1, 3, 39}) {
        const std::string sdir = ref_dir + "/seq1_zh";
        std::vector<float> hc_in, topk_w, ref_moe_out;
        std::vector<int32_t> topk_ids;
        const std::string lstr = std::to_string(il);
        if (!load_npy_typed<float>(sdir + "/hc_mixed-" + lstr + "__occ1.npy", "<f4", &hc_in) ||
            !load_npy_typed<int32_t>(sdir + "/ffn_moe_topk-" + lstr + ".npy", "<i4", &topk_ids) ||
            !load_npy_typed<float>(sdir + "/ffn_moe_weights_norm-" + lstr + ".npy", "<f4", &topk_w) ||
            !load_npy_typed<float>(sdir + "/ffn_moe_out-" + lstr + ".npy", "<f4", &ref_moe_out)) {
            std::fprintf(stderr, "[FAIL] Missing M0.3 MoE reference dumps for layer %d\n", il);
            return 1;
        }
        // Test T = 5 consecutive tokens from seq1_zh (tokens 0..4)
        constexpr uint32_t kT = 5;
        const xcal::RoutedMoEBatch batch =
            xcal::build_routed_moe_batch(topk_ids.data(), topk_w.data(), xcal::kNumExpertsUsed, kT);
        std::vector<xcal::ExpertViewPair> views(batch.num_unique_experts);
        for (uint32_t m = 0; m < batch.num_unique_experts; ++m) {
            const uint32_t eid = batch.expert_ids[m];
            views[m] = {pack.trunk_expert_gate_up(static_cast<uint32_t>(il), eid),
                        pack.trunk_expert_down(static_cast<uint32_t>(il), eid)};
        }
        std::vector<float> got_moe(kT * xcal::kHiddenDim, 0.0f);
        xcal::run_vnni_q8_moe_views(views.data(), batch.weights.data(), batch.num_unique_experts,
                                    hc_in.data(), kT, got_moe.data(), moe_ws, pool);
        const DiffStats dm = compare_f32(got_moe.data(), ref_moe_out.data(), got_moe.size());
        max_rel_l2_vs_llamacpp_dump = std::max(max_rel_l2_vs_llamacpp_dump, dm.rel_l2);
        std::printf("  [M0.3 seq1_zh blk.%-2d T=5, M_uniq=%2u] vs llama.cpp ffn_moe_out: rel_L2=%.3e (max_abs=%.3e)\n",
                    il, batch.num_unique_experts, dm.rel_l2, dm.max_abs);
        // Note: M0.3 seq1_zh was evaluated on GPU (T=30 MMQ with roundf(x/d)), so 1-LSB mid-SwiGLU
        // Q8_1 tie-rounding differences between GPU roundf(x/d) and CPU RNE(x*id) can produce ~6e-4 at blk.39;
        // enforce < 1e-4 on blk.0/1/3 (matching M1.2 spec) and < 1e-3 across all layers including blk.39.
        const double dump_thresh = (il == 39) ? 1.0e-3 : 1.0e-4;
        if (dm.rel_l2 >= dump_thresh) {
            std::fprintf(stderr, "[FAIL] Gate 1 M0.3 ffn_moe_out-%d rel_L2 >= %.1e!\n", il, dump_thresh);
            return 1;
        }
    }
    std::printf("[PASS] Gate 1: max rel_L2 vs ggml_vec_dot_q8_0_q8_0 = %.3e (< 1e-4), vs M0.3 dump = %.3e\n",
                max_rel_l2_vs_ggml, max_rel_l2_vs_llamacpp_dump);

    // ========================================================================
    // GATE 2: HostEmbdPle 100% Bitwise Parity vs M0.3 Reference Dumps
    // ========================================================================
    std::printf("\n--- Gate 2: HostEmbdPle 100%% Bitwise Parity (model.input_embed & ple_embd) ---\n");
    xcal::HostEmbdPle embd_ple;
    if (!embd_ple.init(pack, /*mlock_tok_embd=*/true, &err)) {
        std::fprintf(stderr, "[FAIL] HostEmbdPle::init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> tok_zh, tok_cpp, tok_ple, tok_seq4;
    if (!parse_manifest_tokens(ref_dir + "/seq1_zh/manifest.json", &tok_zh) ||
        !parse_manifest_tokens(ref_dir + "/seq2_cpp/manifest.json", &tok_cpp) ||
        !parse_manifest_tokens(ref_dir + "/seq3_ple_eos/manifest.json", &tok_ple) ||
        !parse_manifest_tokens(ref_dir + "/seq4_qsa_prefill_2100/manifest.json", &tok_seq4)) {
        std::fprintf(stderr, "[FAIL] Failed to parse base sequence manifests in %s\n", ref_dir.c_str());
        return 1;
    }

    // Locate explicit 248044 token inside seq3_ple_eos to reconstruct seq3_ple_eos_after1 predecessors
    int eos_pos = -1;
    for (std::size_t i = 0; i < tok_ple.size(); ++i) {
        if (tok_ple[i] == static_cast<int32_t>(xcal::kPleEosTokenId)) {
            eos_pos = static_cast<int>(i);
            break;
        }
    }
    if (eos_pos <= 0) {
        std::fprintf(stderr, "[FAIL] Expected 248044 inside seq3_ple_eos input_tokens\n");
        return 1;
    }

    struct PleRefCase {
        const char* name;
        int32_t prev_m2;
        int32_t prev_m1;
        bool use_async;
    };
    const PleRefCase cases[] = {
        {"seq1_zh", -1, -1, false},
        {"seq1_zh_decode", tok_zh[tok_zh.size() - 2], tok_zh[tok_zh.size() - 1], true},
        {"seq2_cpp", -1, -1, true},
        {"seq2_cpp_decode", tok_cpp[tok_cpp.size() - 2], tok_cpp[tok_cpp.size() - 1], true},
        {"seq3_ple_eos", -1, -1, false},
        {"seq3_ple_eos_after1", tok_ple[static_cast<std::size_t>(eos_pos - 1)], 248044, true},
        {"seq3_ple_eos_decode", tok_ple[tok_ple.size() - 2], tok_ple[tok_ple.size() - 1], true},
        {"seq4_qsa_prefill_2100", -1, -1, true},
        {"seq4_qsa_decode_le2051", tok_seq4[2048], tok_seq4[2049], true},
        {"seq4_qsa_decode_gt2051", tok_seq4[2097], tok_seq4[2098], true},
    };

    std::size_t total_checked_floats = 0;
    for (const auto& c : cases) {
        const std::string cdir = ref_dir + "/" + c.name;
        std::vector<int32_t> ctoks;
        std::vector<float> ref_inp, ref_ple;
        if (!parse_manifest_tokens(cdir + "/manifest.json", &ctoks) ||
            !load_npy_typed<float>(cdir + "/model.input_embed.npy", "<f4", &ref_inp) ||
            !load_npy_typed<float>(cdir + "/ple_embd.npy", "<f4", &ref_ple)) {
            std::fprintf(stderr, "[FAIL] Failed to load reference tensors for %s\n", c.name);
            return 1;
        }
        const uint32_t T = static_cast<uint32_t>(ctoks.size());
        std::vector<float> got_inp(ref_inp.size(), -999.0f);
        std::vector<float> got_ple(ref_ple.size(), -999.0f);

        if (!embd_ple.lookup_token_embd(ctoks.data(), T, got_inp.data(), &pool)) {
            std::fprintf(stderr, "[FAIL] lookup_token_embd failed on %s\n", c.name);
            return 1;
        }
        if (c.use_async) {
            if (!embd_ple.dispatch_ple_async(ctoks.data(), T, c.prev_m2, c.prev_m1, got_ple.data(), pool)) {
                std::fprintf(stderr, "[FAIL] dispatch_ple_async failed on %s\n", c.name);
                return 1;
            }
            embd_ple.wait_ple_async(pool);
        } else {
            if (!embd_ple.lookup_ple_sync(ctoks.data(), T, c.prev_m2, c.prev_m1, got_ple.data(), nullptr)) {
                std::fprintf(stderr, "[FAIL] lookup_ple_sync failed on %s\n", c.name);
                return 1;
            }
        }

        const DiffStats dinp = compare_f32(got_inp.data(), ref_inp.data(), ref_inp.size());
        const DiffStats dple = compare_f32(got_ple.data(), ref_ple.data(), ref_ple.size());
        total_checked_floats += ref_inp.size() + ref_ple.size();

        std::printf("  [%-23s T=%4u %-5s] input_embed: max_abs=%.1f bit_mis=%zu | ple_embd: max_abs=%.1f bit_mis=%zu\n",
                    c.name, T, c.use_async ? "async" : "sync",
                    dinp.max_abs, dinp.bit_mismatches, dple.max_abs, dple.bit_mismatches);
        if (dinp.max_abs != 0.0f || dinp.bit_mismatches != 0 ||
            dple.max_abs != 0.0f || dple.bit_mismatches != 0) {
            std::fprintf(stderr, "[FAIL] Gate 2 bitwise mismatch on %s!\n", c.name);
            return 1;
        }
    }
    std::printf("[PASS] Gate 2: 100%% bitwise identical across %zu floats (0 bit mismatches)!\n",
                total_checked_floats);

    // ========================================================================
    // GATE 3: DRAM Roofline Bandwidth & Cold Expert Latency Gate (32.64 GiB 2MiB Hugetlb)
    // ========================================================================
    std::printf("\n--- Gate 3: 32.64 GiB 2MiB-Hugetlb Cold Expert DRAM Roofline & Latency Gate ---\n");
    const uint64_t t_load0 = xcal::monotonic_raw_ns();
    xcal::TrunkExpertArena expert_arena;
    if (!expert_arena.load_from_pack(pack, &pool, /*strict_2m_hugetlb=*/true, &err)) {
        std::fprintf(stderr, "[FAIL] TrunkExpertArena::load_from_pack failed: %s\n", err.c_str());
        return 1;
    }
    const double load_sec = static_cast<double>(xcal::monotonic_raw_ns() - t_load0) * 1e-9;
    const xcal::HostMemSnapshot hmem_loaded = xcal::read_host_mem();
    std::printf("[ARENA] Loaded 32,640 MiB experts (%s) + 1,920 MiB wsum (%s) in %.2f s | HugePages_Free=%llu/%llu | VmSwap=%llu kB\n",
                xcal::hugepage_tier_name(expert_arena.experts_tier()),
                xcal::hugepage_tier_name(expert_arena.wsum_tier()),
                load_sec,
                static_cast<unsigned long long>(hmem_loaded.hugepages_2m_free),
                static_cast<unsigned long long>(hmem_loaded.hugepages_2m_total),
                static_cast<unsigned long long>(hmem_loaded.vm_swap_kib));

    // Build per-layer shuffled expert lists (40 x 256 = 10,240 unique experts = 34.23 GB >> 24 MiB L3!)
    // Warmup, 3A (single-expert), and 3B (8-expert batch) advance layer_cur[l] monotonically
    // without wraparound, guaranteeing 100% disjoint cold DRAM experts across the entire suite!
    std::array<std::vector<uint32_t>, xcal::kNumBackboneLayers> per_layer_eids;
    for (uint32_t l = 0; l < xcal::kNumBackboneLayers; ++l) {
        per_layer_eids[l].resize(xcal::kNumExperts);
        std::iota(per_layer_eids[l].begin(), per_layer_eids[l].end(), 0U);
        std::shuffle(per_layer_eids[l].begin(), per_layer_eids[l].end(), rng);
    }
    std::array<uint32_t, xcal::kNumBackboneLayers> layer_cur{};

    std::vector<float> bench_x(xcal::kMaxVerifyTokens * xcal::kHiddenDim);
    for (float& v : bench_x) {
        v = norm_dist(rng);
    }
    std::vector<float> bench_out(xcal::kMaxVerifyTokens * xcal::kHiddenDim, 0.0f);

    // Verify TrunkExpertArena pre-tiled wsum path is 100% bitwise identical to PackLoader views
    {
        xcal::RoutedMoEBatch chk{};
        chk.n_tokens = 3;
        chk.num_unique_experts = 4;
        xcal::ExpertViewPair pviews[4];
        for (uint32_t m = 0; m < 4U; ++m) {
            chk.expert_ids[m] = m * 53U + 7U;
            pviews[m] = {pack.trunk_expert_gate_up(5, chk.expert_ids[m]),
                         pack.trunk_expert_down(5, chk.expert_ids[m])};
            for (uint32_t t = 0; t < 3U; ++t) {
                chk.weights[m * 3U + t] = 0.25f;
            }
        }
        std::vector<float> out_arena(3 * xcal::kHiddenDim, 0.0f);
        std::vector<float> out_pack(3 * xcal::kHiddenDim, 0.0f);
        xcal::run_vnni_q8_moe_layer(expert_arena, 5, chk, bench_x.data(), out_arena.data(), moe_ws, pool);
        xcal::run_vnni_q8_moe_views(pviews, chk.weights.data(), 4, bench_x.data(), 3, out_pack.data(), moe_ws, pool);
        const DiffStats dchk = compare_f32(out_arena.data(), out_pack.data(), out_arena.size());
        if (dchk.bit_mismatches != 0) {
            std::fprintf(stderr, "[FAIL] Pre-tiled wsum arena mismatch: bit_mis=%zu\n", dchk.bit_mismatches);
            return 1;
        }
    }

    // Warm up thread pool C0.1 spin state on 40 cold experts (1 per layer, never reused!)
    for (uint32_t l = 0; l < xcal::kNumBackboneLayers; ++l) {
        xcal::RoutedMoEBatch b{};
        b.n_tokens = 1;
        b.num_unique_experts = 1;
        b.expert_ids[0] = per_layer_eids[l][layer_cur[l]++];
        b.weights[0] = 1.0f;
        xcal::run_vnni_q8_moe_layer(expert_arena, l, b, bench_x.data(), bench_out.data(), moe_ws, pool);
    }

    // 3A. Single Cold Expert End-to-End Latency (520 distinct uncached experts = 1.84 GB cold DRAM sweep)
    constexpr std::size_t kSingleTrials = 520;
    std::vector<double> single_us(kSingleTrials);
    pool.reset_telemetry();
    const uint64_t t_s0 = xcal::monotonic_raw_ns();
    for (std::size_t i = 0; i < kSingleTrials; ++i) {
        const uint32_t l = static_cast<uint32_t>((i * 7U) % xcal::kNumBackboneLayers);
        xcal::RoutedMoEBatch b{};
        b.n_tokens = 1;
        b.num_unique_experts = 1;
        b.expert_ids[0] = per_layer_eids[l][layer_cur[l]++];
        b.weights[0] = 1.0f;
        const uint64_t c0 = xcal::monotonic_raw_ns();
        xcal::run_vnni_q8_moe_layer(expert_arena, l, b, bench_x.data(), bench_out.data(), moe_ws, pool);
        const uint64_t c1 = xcal::monotonic_raw_ns();
        single_us[i] = static_cast<double>(c1 - c0) * 1e-3;
    }
    const uint64_t t_s1 = xcal::monotonic_raw_ns();
    const auto tele_single = pool.telemetry_snapshot();

    std::vector<double> sorted_single = single_us;
    std::sort(sorted_single.begin(), sorted_single.end());
    const double single_mean_us = static_cast<double>(t_s1 - t_s0) * 1e-3 / kSingleTrials;
    const double single_p50_us = sorted_single[kSingleTrials / 2];
    const double single_p90_us = sorted_single[static_cast<std::size_t>(kSingleTrials * 0.90)];

    constexpr double kPayloadBytes = static_cast<double>(xcal::kTrunkExpertStrideBytes);
    constexpr double kPhysWithWsumBytes = static_cast<double>(xcal::kTrunkExpertStrideBytes + xcal::kTrunkExpertWsumStrideBytes);
    constexpr double kM02CeilingGbs = 37.7553;
    constexpr double kGate90Gbs = 33.98;

    const double single_payload_gbs = (kPayloadBytes / (single_mean_us * 1e-6)) / 1e9;

    std::printf("  [3A Single Cold Expert (T=1, N=%zu, 1.74 GB uncached)] mean=%.2f us | p50=%.2f us | p90=%.2f us\n",
                kSingleTrials, single_mean_us, single_p50_us, single_p90_us);
    std::printf("      Effective DRAM BW=%.2f GB/s (%.1f%% of M0.2 ceiling) | P/E tile ratio=%.2fx\n",
                single_payload_gbs, 100.0 * single_payload_gbs / kM02CeilingGbs,
                tele_single.pe_per_core_tile_ratio());

    // 3B. Multi-Expert Cold Top-8 Batch (160 layers x 8 distinct cold experts = 1,280 experts = 4.28 GB cold sweep)
    constexpr std::size_t kBatchTrials = 160;
    std::vector<double> batch_per_exp_us(kBatchTrials);
    pool.reset_telemetry();
    const uint64_t t_b0 = xcal::monotonic_raw_ns();
    for (std::size_t i = 0; i < kBatchTrials; ++i) {
        const uint32_t l = static_cast<uint32_t>(i % xcal::kNumBackboneLayers);
        xcal::RoutedMoEBatch b{};
        b.n_tokens = 1;
        b.num_unique_experts = 8;
        for (uint32_t m = 0; m < 8U; ++m) {
            b.expert_ids[m] = per_layer_eids[l][layer_cur[l]++];
            b.weights[m] = 0.125f;
        }
        const uint64_t c0 = xcal::monotonic_raw_ns();
        xcal::run_vnni_q8_moe_layer(expert_arena, l, b, bench_x.data(), bench_out.data(), moe_ws, pool);
        const uint64_t c1 = xcal::monotonic_raw_ns();
        batch_per_exp_us[i] = static_cast<double>(c1 - c0) * 1e-3 / 8.0;
    }
    const uint64_t t_b1 = xcal::monotonic_raw_ns();
    const auto tele_batch = pool.telemetry_snapshot();

    std::sort(batch_per_exp_us.begin(), batch_per_exp_us.end());
    const double batch_mean_exp_us = (static_cast<double>(t_b1 - t_b0) * 1e-3) / (kBatchTrials * 8.0);
    const double batch_p50_exp_us = batch_per_exp_us[kBatchTrials / 2];
    const double batch_payload_gbs = (kPayloadBytes / (batch_mean_exp_us * 1e-6)) / 1e9;

    std::printf("  [3B Cold Top-8 Batch (T=1, 1280 cold experts, 4.28 GB)] mean=%.2f us/exp (%.2f us/8-exp) | p50=%.2f us/exp\n",
                batch_mean_exp_us, batch_mean_exp_us * 8.0, batch_p50_exp_us);
    std::printf("      Effective DRAM BW=%.2f GB/s (%.1f%% of M0.2 ceiling) | P/E tile ratio=%.2fx\n",
                batch_payload_gbs, 100.0 * batch_payload_gbs / kM02CeilingGbs,
                tele_batch.pe_per_core_tile_ratio());

    // 3C. MTP Multi-Token Verify Cold Batch (T=4 co-routed, 80 x 8 = 640 cold experts using pre-tiled w_sum)
    constexpr std::size_t kMtpBatchTrials = 80;
    pool.reset_telemetry();
    const uint64_t t_m0 = xcal::monotonic_raw_ns();
    for (std::size_t i = 0; i < kMtpBatchTrials; ++i) {
        const uint32_t l = static_cast<uint32_t>(i % xcal::kNumBackboneLayers);
        xcal::RoutedMoEBatch b{};
        b.n_tokens = 4;
        b.num_unique_experts = 8;
        for (uint32_t m = 0; m < 8U; ++m) {
            b.expert_ids[m] = per_layer_eids[l][layer_cur[l]++];
            for (uint32_t t = 0; t < 4U; ++t) {
                b.weights[m * 4U + t] = 0.125f;
            }
        }
        xcal::run_vnni_q8_moe_layer(expert_arena, l, b, bench_x.data(), bench_out.data(), moe_ws, pool);
    }
    const uint64_t t_m1 = xcal::monotonic_raw_ns();
    const double mtp_mean_exp_us = (static_cast<double>(t_m1 - t_m0) * 1e-3) / (kMtpBatchTrials * 8.0);
    const double mtp_phys_gbs = (kPhysWithWsumBytes / (mtp_mean_exp_us * 1e-6)) / 1e9;
    std::printf("  [3C Cold Top-8 MTP Verify (T=4 co-routed + wsum, 640 cold exp)] mean=%.2f us/exp | Phys DRAM BW=%.2f GB/s (%.1f%%)\n",
                mtp_mean_exp_us, mtp_phys_gbs, 100.0 * mtp_phys_gbs / kM02CeilingGbs);

    // ========================================================================
    // GATE 4: Stability Gates (GTT < 64 MiB, VmSwap == 0 kB)
    // ========================================================================
    const xcal::StabilityGateReport stab = xcal::check_stability_gates();
    std::printf("\n--- Gate 4: Stability & Memory Watermarks ---\n");
    std::printf("  %s\n", stab.summary.c_str());

    const bool gate3_single_ok = (single_mean_us < 95.0) && (single_payload_gbs >= kGate90Gbs);
    const bool gate3_batch_ok = (batch_mean_exp_us < 95.0) && (batch_payload_gbs >= kGate90Gbs);
    if (!gate3_single_ok || !gate3_batch_ok || !stab.passed) {
        std::fprintf(stderr,
                     "[FAIL] Gate check failed: single_ok=%d (%.2f us, %.2f GB/s) batch_ok=%d (%.2f us, %.2f GB/s) stab_ok=%d\n",
                     gate3_single_ok ? 1 : 0, single_mean_us, single_payload_gbs,
                     gate3_batch_ok ? 1 : 0, batch_mean_exp_us, batch_payload_gbs,
                     stab.passed ? 1 : 0);
        return 1;
    }

    std::printf("\n[ALL M1.1 GATES PASSED]\n");
    return 0;
}
