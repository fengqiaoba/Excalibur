#include "xcal/hip_ops.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xcal/cpu_pool.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

#define CHECK_HIP(expr)                                                            \
    do {                                                                           \
        const hipError_t _e = (expr);                                              \
        if (_e != hipSuccess) {                                                    \
            std::fprintf(stderr, "[HIP-ERR] %s:%d: %s\n", __FILE__, __LINE__,      \
                         hipGetErrorString(_e));                                   \
            std::exit(1);                                                          \
        }                                                                          \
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
        std::fprintf(stderr, "FATAL: Failed to load NPY %s (%s)\n", path.c_str(), descr);
        std::exit(1);
    }
    std::vector<T> out(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

DiffStats compute_diff(const float* ref, const float* cand, std::size_t n) {
    DiffStats s{};
    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(cand[i])) {
            s.max_abs = INFINITY;
            s.rel_l2 = INFINITY;
            return s;
        }
        const double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return s;
}

Q8_0SView upload_q8_tensor(VramArena& arena, const Q8_0SView& h_v) {
    const std::size_t qs_b = static_cast<std::size_t>(h_v.rows) * h_v.cols;
    const std::size_t d_b = static_cast<std::size_t>(h_v.rows) * h_v.blocks_per_row() * sizeof(fp16_t);
    auto* d_qs = static_cast<int8_t*>(arena.suballoc(qs_b));
    auto* d_d = static_cast<fp16_t*>(arena.suballoc(d_b));
    CHECK_HIP(hipMemcpy(d_qs, h_v.qs_plane, qs_b, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d, h_v.d_plane, d_b, hipMemcpyHostToDevice));
    Q8_0SView dv{};
    dv.qs_plane = d_qs;
    dv.d_plane = d_d;
    dv.rows = h_v.rows;
    dv.cols = h_v.cols;
    return dv;
}

template <typename T>
T* upload_span(VramArena& arena, const T* src, std::size_t count) {
    auto* dst = static_cast<T*>(arena.suballoc(count * sizeof(T)));
    CHECK_HIP(hipMemcpy(dst, src, count * sizeof(T), hipMemcpyHostToDevice));
    return dst;
}

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string ref_root = env_or("XCAL_REF_DIR", "./ref_dumps");
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--pack" && i + 1 < argc) pack_dir = argv[++i];
        else if (std::string(argv[i]) == "--ref" && i + 1 < argc) ref_root = argv[++i];
    }

    std::printf("=== Excalibur M1.2 GPU gfx1101 Basic Ops & Wave32 Decode GEMV Parity Suite ===\n");

    PackLoader pack;
    std::string err;
    if (!pack.open(pack_dir, false, &err)) {
        std::fprintf(stderr, "FATAL: PackLoader::open failed: %s\n", err.c_str());
        return 1;
    }

    CpuThreadPool pool;
    if (!pool.start(/*pin_caller_to_cpu0=*/true)) {
        std::fprintf(stderr, "FATAL: CpuThreadPool::start failed\n");
        return 1;
    }

    VramArena arena;
    if (!arena.init(960ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: VramArena::init(960 MiB) failed\n");
        return 1;
    }

    PinnedHostArena pinned;
    if (!pinned.init(2ULL * 1024 * 1024, PinnedMode::kUncachedDoorbell)) {
        std::fprintf(stderr, "FATAL: PinnedHostArena::init failed\n");
        return 1;
    }

    auto get_td = [&](const char* name) -> const PackTensorDesc& {
        const PackTensorDesc* td = pack.find_tensor(name);
        if (td == nullptr) {
            std::fprintf(stderr, "FATAL: Tensor %s not found in pack\n", name);
            std::exit(1);
        }
        return *td;
    };

    // Upload Layer 0 HC, Router, Shared Expert, Layer 39 Router, and Output Head weights
    HcMixWeightsGpu hc_l0_attn{};
    hc_l0_attn.w_norm_f32 = upload_span(arena, pack.tensor_f32_ptr(get_td("blk.0.hc_attn_norm.weight")), kHcTotalWidth);
    hc_l0_attn.w_down_inject_q8 = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("blk.0.hc_attn_down_inject.weight")));
    hc_l0_attn.w_up_bf16 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.hc_attn_up.weight")), kHcTotalWidth * kHcLowRank);
    hc_l0_attn.has_inject = true;

    HcMixWeightsGpu hc_l0_ffn{};
    hc_l0_ffn.w_norm_f32 = upload_span(arena, pack.tensor_f32_ptr(get_td("blk.0.hc_ffn_norm.weight")), kHcTotalWidth);
    hc_l0_ffn.w_down_inject_q8 = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("blk.0.hc_ffn_down_inject.weight")));
    hc_l0_ffn.w_up_bf16 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.hc_ffn_up.weight")), kHcTotalWidth * kHcLowRank);
    hc_l0_ffn.has_inject = true;

    HcMixWeightsGpu hc_out_head{};
    hc_out_head.w_norm_f32 = upload_span(arena, pack.tensor_f32_ptr(get_td("output_hc_norm.weight")), kHcTotalWidth);
    hc_out_head.w_down_inject_q8 = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("output_hc_down.weight")));
    hc_out_head.up_is_q8 = true;
    hc_out_head.w_up_q8 = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("output_hc_up.weight")));
    hc_out_head.has_inject = false;

    const bf16_t* d_gate_inp_l0 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.ffn_gate_inp.weight")), kNumExperts * kHiddenDim);
    const bf16_t* d_gate_inp_l39 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.39.ffn_gate_inp.weight")), kNumExperts * kHiddenDim);
    const float* d_shexp_ginp_l0 = upload_span(arena, pack.tensor_f32_ptr(get_td("blk.0.ffn_gate_inp_shexp.weight")), kHiddenDim);
    const bf16_t* d_shexp_gu_l0 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.ffn_gate_up_shexp.weight")), 2U * kSharedExpertFfnDim * kHiddenDim);
    const bf16_t* d_shexp_dn_l0 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.ffn_down_shexp.weight")), kHiddenDim * kSharedExpertFfnDim);

    const Q8_0SView h_lm_head = pack.tensor_q8_view(get_td("output.weight"));
    const Q8_0SView d_lm_head = upload_q8_tensor(arena, h_lm_head);
    const uint32_t* h_draft_65k = pack.draft_vocab_65k();
    const uint32_t* d_draft_65k = upload_span(arena, h_draft_65k, kDraftVocab65KSize);

    // Scratch buffers (up to T=32 tokens)
    constexpr uint32_t kMaxTestTok = 32;
    HcMixWorkspaceGpu hc_ws{};
    void* d_hc_ws_buf = arena.suballoc(HcMixWorkspaceGpu::required_bytes(kMaxTestTok));
    if (!hc_ws.bind(d_hc_ws_buf, HcMixWorkspaceGpu::required_bytes(kMaxTestTok), kMaxTestTok)) {
        std::fprintf(stderr, "FATAL: HcMixWorkspaceGpu::bind failed\n");
        return 1;
    }

    auto* d_res_hc = static_cast<float*>(arena.suballoc(kMaxTestTok * kHcTotalWidth * sizeof(float)));
    auto* d_res_hc_out = static_cast<float*>(arena.suballoc(kMaxTestTok * kHcTotalWidth * sizeof(float)));
    auto* d_mixed = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_inject = static_cast<float*>(arena.suballoc(kMaxTestTok * kHcStreams * sizeof(float)));
    auto* d_logits_256 = static_cast<float*>(arena.suballoc(kMaxTestTok * kNumExperts * sizeof(float)));
    auto* d_topk_ids = static_cast<int32_t*>(arena.suballoc(kMaxTestTok * kNumExpertsUsed * sizeof(int32_t)));
    auto* d_topk_w = static_cast<float*>(arena.suballoc(kMaxTestTok * kNumExpertsUsed * sizeof(float)));
    auto* d_x_qs = static_cast<int8_t*>(arena.suballoc(kMaxTestTok * kHiddenDim));
    auto* d_x_d = static_cast<float*>(arena.suballoc(kMaxTestTok * 64U * sizeof(float)));
    auto* d_gu_tmp = static_cast<float*>(arena.suballoc(kMaxTestTok * 1024U * sizeof(float)));
    auto* d_h_f32 = static_cast<float*>(arena.suballoc(kMaxTestTok * 512U * sizeof(float)));
    auto* d_h_qs = static_cast<int8_t*>(arena.suballoc(kMaxTestTok * 512U));
    auto* d_h_d = static_cast<float*>(arena.suballoc(kMaxTestTok * 16U * sizeof(float)));
    auto* d_shexp_raw = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_shexp_gated = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_gpu_moe = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_cpu_moe = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_ffn_out = static_cast<float*>(arena.suballoc(kMaxTestTok * kHiddenDim * sizeof(float)));
    auto* d_lm_logits = static_cast<float*>(arena.suballoc(5ULL * kVocabSize * sizeof(float)));
    auto* d_draft_logits = static_cast<float*>(arena.suballoc(5ULL * kDraftVocab65KSize * sizeof(float)));
    auto* d_slot_map = static_cast<int16_t*>(arena.suballoc(kNumExperts * sizeof(int16_t)));

    // Pre-allocate 16 GPU hot-expert VRAM slots (~51 MiB) for mixed GPU+CPU MoE test
    constexpr uint32_t kHotSlots = 16;
    std::vector<Q8_0SView> d_hot_gu(kHotSlots), d_hot_dn(kHotSlots);
    for (uint32_t s = 0; s < kHotSlots; ++s) {
        d_hot_gu[s].qs_plane = static_cast<int8_t*>(arena.suballoc(kTrunkExpertGateUpQsBytes));
        d_hot_gu[s].d_plane = static_cast<fp16_t*>(arena.suballoc(kTrunkExpertGateUpDBytes));
        d_hot_gu[s].rows = 1024; d_hot_gu[s].cols = 2048;
        d_hot_dn[s].qs_plane = static_cast<int8_t*>(arena.suballoc(kTrunkExpertDownQsBytes));
        d_hot_dn[s].d_plane = static_cast<fp16_t*>(arena.suballoc(kTrunkExpertDownDBytes));
        d_hot_dn[s].rows = 2048; d_hot_dn[s].cols = 512;
    }

    void* h_part_raw = nullptr; void* d_part_raw = nullptr;
    void* h_db_raw = nullptr;   void* d_db_raw = nullptr;
    pinned.suballoc(sizeof(MoeRoutePartition), &h_part_raw, &d_part_raw, 64);
    pinned.suballoc(64, &h_db_raw, &d_db_raw, 64);
    auto* h_part = static_cast<MoeRoutePartition*>(h_part_raw);
    auto* d_part = static_cast<MoeRoutePartition*>(d_part_raw);
    auto* h_doorbell = static_cast<uint64_t*>(h_db_raw);
    auto* d_doorbell = static_cast<uint64_t*>(d_db_raw);
    *h_doorbell = 0;

    bool all_ok = true;
    constexpr double kCpuGpuMaxAbsGate = 1.0e-4;

    auto require_rel_l2 = [&](const char* tag, const DiffStats& st, double lim = 1.5e-4) {
        const bool ok = (st.rel_l2 < lim);
        std::printf("  [%s] %-42s rel_L2=%.3e (gate < %.2e) max_abs=%.3e\n",
                    ok ? "PASS" : "FAIL", tag, st.rel_l2, lim, st.max_abs);
        if (!ok) all_ok = false;
    };

    // ========================================================================
    // Suite A: M0.3 llama.cpp Reference Dump Parity Across Decode Suites (T=1)
    //          + Stacked Multi-Token T=4 Decode Batch + seq1_zh T=4 & T=30 Ops
    // ========================================================================
    struct SuiteCase {
        const char* subdir;
        bool has_full_l0;
    };
    const SuiteCase cases[] = {
        {"seq1_zh_decode",         true},
        {"seq2_cpp_decode",        false},
        {"seq4_qsa_decode_le2051", true},
        {"seq4_qsa_decode_gt2051", true},
    };

    VnniMoEWorkspace cpu_ws;

    for (const auto& sc : cases) {
        const std::string dir = ref_root + "/" + sc.subdir;
        const uint32_t T = 1;
        const uint32_t full_T = 1;
        std::printf("\n--- [Suite A1] %s (T=1 Decode) ---\n", sc.subdir);

        // A1. Layer 0 hc_attn (when hc_init is dumped) or output_hc -> result_norm + result_output
        if (sc.has_full_l0) {
            const auto ref_hc_mixed0 = must_load_npy<float>(dir + "/hc_mixed-0.npy", "<f4");
            const auto ref_hc_init = must_load_npy<float>(dir + "/hc_init.npy", "<f4");
            const auto ref_inj0 = must_load_npy<float>(dir + "/hc_inject-0.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_res_hc, ref_hc_init.data(),
                                static_cast<std::size_t>(T) * kHcTotalWidth * sizeof(float),
                                hipMemcpyHostToDevice));
            CHECK_HIP(hc_mix_fused_gpu(d_res_hc, T, hc_l0_attn, hc_ws, d_mixed, d_inject));
            std::vector<float> got_mixed(T * kHiddenDim), got_inj(T * kHcStreams);
            CHECK_HIP(hipMemcpy(got_mixed.data(), d_mixed, got_mixed.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_inj.data(), d_inject, got_inj.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("k_hc_mix_fused -> hc_mixed-0", compute_diff(ref_hc_mixed0.data(), got_mixed.data(), got_mixed.size()));
            require_rel_l2("k_hc_mix_fused -> hc_inject-0", compute_diff(ref_inj0.data(), got_inj.data(), got_inj.size()));

            // A2. Layer 0 hc_ffn + Router + Mixed GPU/CPU MoE + Shared Expert + hc_combine
            const auto ref_comb0 = must_load_npy<float>(dir + "/hc_combine-0.npy", "<f4");
            const auto ref_mixed0_ffn = must_load_npy<float>(dir + "/hc_mixed-0__occ1.npy", "<f4");
            const auto ref_inj0_ffn = must_load_npy<float>(dir + "/hc_inject-0__occ1.npy", "<f4");
            const auto ref_logits0 = must_load_npy<float>(dir + "/ffn_moe_logits-0.npy", "<f4");
            const auto ref_topk0 = must_load_npy<int32_t>(dir + "/ffn_moe_topk-0.npy", "<i4");
            const auto ref_wnorm0 = must_load_npy<float>(dir + "/ffn_moe_weights_norm-0.npy", "<f4");
            const auto ref_shexp0 = must_load_npy<float>(dir + "/ffn_shexp-0.npy", "<f4");
            const auto ref_shexp_g0 = must_load_npy<float>(dir + "/ffn_shexp_gated-0.npy", "<f4");
            const auto ref_ffn_out0 = must_load_npy<float>(dir + "/ffn_out-0.npy", "<f4");
            const auto ref_l_last0 = must_load_npy<float>(dir + "/l_last-0.npy", "<f4");

            CHECK_HIP(hipMemcpy(d_res_hc, ref_comb0.data(),
                                static_cast<std::size_t>(T) * kHcTotalWidth * sizeof(float),
                                hipMemcpyHostToDevice));
            CHECK_HIP(hc_mix_fused_gpu(d_res_hc, T, hc_l0_ffn, hc_ws, d_mixed, d_inject));
            CHECK_HIP(hipMemcpy(got_mixed.data(), d_mixed, got_mixed.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("k_hc_mix_fused -> hc_mixed-0#1 (FFN)",
                           compute_diff(ref_mixed0_ffn.data(), got_mixed.data(), got_mixed.size()));

            // Feed exact ref_mixed0_ffn into BF16 router GEMV + k_moe_route_part
            CHECK_HIP(hipMemcpy(d_mixed, ref_mixed0_ffn.data(),
                                static_cast<std::size_t>(T) * kHiddenDim * sizeof(float),
                                hipMemcpyHostToDevice));
            CHECK_HIP(gemv_bf16_decode_gpu(d_gate_inp_l0, kNumExperts, kHiddenDim, d_mixed, T, d_logits_256));
            std::vector<float> got_logits(T * kNumExperts);
            CHECK_HIP(hipMemcpy(got_logits.data(), d_logits_256, got_logits.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("k_gemv_bf16_w32 -> ffn_moe_logits-0",
                           compute_diff(ref_logits0.data(), got_logits.data(), got_logits.size()));

            // Map even expert IDs (up to 16) into GPU hot slots and odd expert IDs to CPU cold pool!
            std::vector<int16_t> h_smap(kNumExperts, -1);
            if (T <= kMaxVerifyTokens) {
                uint32_t next_slot = 0;
                for (uint32_t i = 0; i < T * kNumExpertsUsed && next_slot < kHotSlots; ++i) {
                    const uint32_t eid = static_cast<uint32_t>(ref_topk0[i]);
                    if ((eid & 1U) == 0U && h_smap[eid] < 0) {
                        h_smap[eid] = static_cast<int16_t>(next_slot);
                        const Q8_0SView h_gu = pack.trunk_expert_gate_up(0, eid);
                        const Q8_0SView h_dn = pack.trunk_expert_down(0, eid);
                        CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_hot_gu[next_slot].qs_plane), h_gu.qs_plane, kTrunkExpertGateUpQsBytes, hipMemcpyHostToDevice));
                        CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_hot_gu[next_slot].d_plane), h_gu.d_plane, kTrunkExpertGateUpDBytes, hipMemcpyHostToDevice));
                        CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_hot_dn[next_slot].qs_plane), h_dn.qs_plane, kTrunkExpertDownQsBytes, hipMemcpyHostToDevice));
                        CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_hot_dn[next_slot].d_plane), h_dn.d_plane, kTrunkExpertDownDBytes, hipMemcpyHostToDevice));
                        ++next_slot;
                    }
                }
                CHECK_HIP(hipMemcpy(d_slot_map, h_smap.data(), kNumExperts * sizeof(int16_t), hipMemcpyHostToDevice));
            }

            const uint64_t expected_db = *h_doorbell + 1ULL;
            CHECK_HIP(moe_route_part_gpu(
                d_logits_256, T, (T <= kMaxVerifyTokens) ? d_slot_map : nullptr,
                d_topk_ids, d_topk_w,
                (T <= kMaxVerifyTokens) ? d_part : nullptr,
                (T <= kMaxVerifyTokens) ? d_doorbell : nullptr, expected_db));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<int32_t> got_topk(T * kNumExpertsUsed);
            std::vector<float> got_wnorm(T * kNumExpertsUsed);
            CHECK_HIP(hipMemcpy(got_topk.data(), d_topk_ids, got_topk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_wnorm.data(), d_topk_w, got_wnorm.size() * sizeof(float), hipMemcpyDeviceToHost));

            uint32_t id_matches = 0;
            for (std::size_t i = 0; i < got_topk.size(); ++i) {
                if (got_topk[i] == ref_topk0[i]) ++id_matches;
            }
            const bool topk_ok = (id_matches == got_topk.size());
            std::printf("  [%s] %-42s exact_match=%u/%zu\n",
                        topk_ok ? "PASS" : "FAIL", "k_moe_route_part -> ffn_moe_topk-0",
                        id_matches, got_topk.size());
            if (!topk_ok) all_ok = false;
            require_rel_l2("k_moe_route_part -> ffn_moe_weights_norm-0",
                           compute_diff(ref_wnorm0.data(), got_wnorm.data(), got_wnorm.size()));

            if (T <= kMaxVerifyTokens) {
                const bool db_ok = (*h_doorbell == expected_db) &&
                                   (h_part->num_gpu_experts + h_part->num_cpu_experts > 0);
                std::printf("  [%s] %-42s doorbell=%llu gpu_exps=%u cpu_exps=%u\n",
                            db_ok ? "PASS" : "FAIL", "k_moe_route_part hybrid partition+doorbell",
                            static_cast<unsigned long long>(*h_doorbell),
                            h_part->num_gpu_experts, h_part->num_cpu_experts);
                if (!db_ok) all_ok = false;

                // Execute GPU hot experts + CPU cold experts + GPU BF16 shared expert + fused merge & hc_combine!
                CHECK_HIP(quantize_act_q8_gpu(d_mixed, T, kHiddenDim, d_x_qs, d_x_d));
                CHECK_HIP(hipMemset(d_gpu_moe, 0, T * kHiddenDim * sizeof(float)));
                for (uint32_t m = 0; m < h_part->num_gpu_experts; ++m) {
                    const int32_t slot = h_part->gpu_vram_slots[m];
                    const float* d_w_m = d_part->gpu_weights + m * T;
                    CHECK_HIP(swiglu_expert_q8s_gpu(
                        d_hot_gu[slot], d_hot_dn[slot], d_x_qs, d_x_d, T,
                        d_gu_tmp, d_h_qs, d_h_d, d_gpu_moe, d_w_m, /*accumulate=*/true));
                }

                std::vector<float> h_cpu_moe(T * kHiddenDim, 0.0f);
                if (h_part->num_cpu_experts > 0) {
                    std::vector<ExpertViewPair> cviews(h_part->num_cpu_experts);
                    for (uint32_t m = 0; m < h_part->num_cpu_experts; ++m) {
                        const uint32_t eid = h_part->cpu_expert_ids[m];
                        cviews[m] = {pack.trunk_expert_gate_up(0, eid), pack.trunk_expert_down(0, eid)};
                    }
                    run_vnni_q8_moe_views(cviews.data(), h_part->cpu_weights,
                                          h_part->num_cpu_experts, ref_mixed0_ffn.data(),
                                          T, h_cpu_moe.data(), cpu_ws, pool, false);
                }
                CHECK_HIP(hipMemcpy(d_cpu_moe, h_cpu_moe.data(), h_cpu_moe.size() * sizeof(float), hipMemcpyHostToDevice));

                CHECK_HIP(swiglu_shexp_bf16_gpu(
                    d_shexp_gu_l0, d_shexp_dn_l0, d_shexp_ginp_l0, d_mixed,
                    T, kHiddenDim, kSharedExpertFfnDim, d_gu_tmp, d_h_f32, d_shexp_gated, d_shexp_raw));

                std::vector<float> got_shexp(T * kHiddenDim), got_shexp_g(T * kHiddenDim);
                CHECK_HIP(hipMemcpy(got_shexp.data(), d_shexp_raw, got_shexp.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_shexp_g.data(), d_shexp_gated, got_shexp_g.size() * sizeof(float), hipMemcpyDeviceToHost));
                require_rel_l2("swiglu_shexp_bf16 -> ffn_shexp-0", compute_diff(ref_shexp0.data(), got_shexp.data(), got_shexp.size()));
                require_rel_l2("swiglu_shexp_bf16 -> ffn_shexp_gated-0", compute_diff(ref_shexp_g0.data(), got_shexp_g.data(), got_shexp_g.size()));

                CHECK_HIP(hipMemcpy(d_inject, ref_inj0_ffn.data(), T * kHcStreams * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(moe_merge_gpu(
                    (h_part->num_gpu_experts > 0) ? d_gpu_moe : nullptr,
                    (h_part->num_cpu_experts > 0) ? d_cpu_moe : nullptr,
                    d_shexp_gated, T, kHiddenDim, d_ffn_out, d_res_hc, d_inject, d_res_hc_out));

                std::vector<float> got_ffn(T * kHiddenDim), got_llast(T * kHcTotalWidth);
                CHECK_HIP(hipMemcpy(got_ffn.data(), d_ffn_out, got_ffn.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_llast.data(), d_res_hc_out, got_llast.size() * sizeof(float), hipMemcpyDeviceToHost));
                require_rel_l2("hybrid GPU+CPU MoE+merge -> ffn_out-0", compute_diff(ref_ffn_out0.data(), got_ffn.data(), got_ffn.size()));
                require_rel_l2("fused moe_merge+hc_combine -> l_last-0", compute_diff(ref_l_last0.data(), got_llast.data(), got_llast.size()));

                // Also test standalone k_hc_combine explicitly
                CHECK_HIP(hc_combine_gpu(d_res_hc, d_ffn_out, d_inject, T, d_res_hc_out));
                CHECK_HIP(hipMemcpy(got_llast.data(), d_res_hc_out, got_llast.size() * sizeof(float), hipMemcpyDeviceToHost));
                require_rel_l2("standalone k_hc_combine -> l_last-0", compute_diff(ref_l_last0.data(), got_llast.data(), got_llast.size()));
            }

            // A3. Layer 39 Router check
            const auto ref_mixed39_ffn = must_load_npy<float>(dir + "/hc_mixed-39__occ1.npy", "<f4");
            const auto ref_topk39 = must_load_npy<int32_t>(dir + "/ffn_moe_topk-39.npy", "<i4");
            const auto ref_wnorm39 = must_load_npy<float>(dir + "/ffn_moe_weights_norm-39.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_mixed, ref_mixed39_ffn.data(), T * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemv_bf16_decode_gpu(d_gate_inp_l39, kNumExperts, kHiddenDim, d_mixed, T, d_logits_256));
            CHECK_HIP(moe_route_part_gpu(d_logits_256, T, nullptr, d_topk_ids, d_topk_w));
            CHECK_HIP(hipMemcpy(got_topk.data(), d_topk_ids, got_topk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_wnorm.data(), d_topk_w, got_wnorm.size() * sizeof(float), hipMemcpyDeviceToHost));
            uint32_t m39 = 0;
            for (std::size_t i = 0; i < got_topk.size(); ++i) if (got_topk[i] == ref_topk39[i]) ++m39;
            if (m39 != got_topk.size()) all_ok = false;
            std::printf("  [%s] %-42s exact_match=%u/%zu\n",
                        (m39 == got_topk.size()) ? "PASS" : "FAIL", "k_moe_route_part -> ffn_moe_topk-39", m39, got_topk.size());
            require_rel_l2("k_moe_route_part -> ffn_moe_weights_norm-39",
                           compute_diff(ref_wnorm39.data(), got_wnorm.data(), got_wnorm.size()));
        }

        // A4. Final Head output_hc_* (no-inject mode!) -> result_norm -> output.weight + draft_vocab_65k
        {
            const auto ref_h_nextn = must_load_npy<float>(dir + "/h_nextn.npy", "<f4");
            const auto ref_res_norm = must_load_npy<float>(dir + "/result_norm.npy", "<f4");
            const auto ref_res_out = must_load_npy<float>(dir + "/result_output.npy", "<f4");

            const float* last_res_hc = ref_h_nextn.data() + (full_T - 1U) * kHcTotalWidth;
            CHECK_HIP(hipMemcpy(d_res_hc, last_res_hc, kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hc_mix_fused_gpu(d_res_hc, 1, hc_out_head, hc_ws, d_mixed, nullptr));
            std::vector<float> got_rnorm(kHiddenDim);
            CHECK_HIP(hipMemcpy(got_rnorm.data(), d_mixed, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("output_hc (no-inject) -> result_norm",
                           compute_diff(ref_res_norm.data(), got_rnorm.data(), kHiddenDim));

            CHECK_HIP(hipMemcpy(d_mixed, ref_res_norm.data(), kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemv_q8s_decode_gpu(d_lm_head, d_mixed, d_x_qs, d_x_d, 1, d_lm_logits));
            CHECK_HIP(gemv_q8s_decode_gpu(d_lm_head, d_mixed, d_x_qs, d_x_d, 1, d_draft_logits,
                                          d_draft_65k, kDraftVocab65KSize));
            std::vector<float> got_full_out(kVocabSize), got_draft_out(kDraftVocab65KSize);
            CHECK_HIP(hipMemcpy(got_full_out.data(), d_lm_logits, kVocabSize * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_draft_out.data(), d_draft_logits, kDraftVocab65KSize * sizeof(float), hipMemcpyDeviceToHost));

            require_rel_l2("k_gemv_q8s_w32 [248320,2048] -> result_output",
                           compute_diff(ref_res_out.data(), got_full_out.data(), kVocabSize));

            const auto argmax_ref = std::max_element(ref_res_out.begin(), ref_res_out.end()) - ref_res_out.begin();
            const auto argmax_got = std::max_element(got_full_out.begin(), got_full_out.end()) - got_full_out.begin();
            double draft_max_diff = 0.0;
            for (uint32_t i = 0; i < kDraftVocab65KSize; ++i) {
                draft_max_diff = std::max(draft_max_diff,
                    std::fabs(static_cast<double>(got_draft_out[i]) - static_cast<double>(got_full_out[h_draft_65k[i]])));
            }
            const bool draft_ok = (argmax_ref == argmax_got) && (draft_max_diff == 0.0);
            std::printf("  [%s] %-42s argmax=(%ld,%ld) draft65k_max_diff=%.3e\n",
                        draft_ok ? "PASS" : "FAIL", "LM head argmax & draft_vocab_65k gather",
                        static_cast<long>(argmax_ref), static_cast<long>(argmax_got), draft_max_diff);
            if (!draft_ok) all_ok = false;
        }
    }

    // ========================================================================
    // Suite A2: Multi-Token T=4 Batched Decode Parity + seq1_zh T=30 Router/MoE
    // ========================================================================
    std::printf("\n--- [Suite A2] Multi-Token T=4 Stacked Decode Batch & seq1_zh T=30 Router/MoE ---\n");
    {
        const char* head4[4] = {"seq1_zh_decode", "seq2_cpp_decode", "seq4_qsa_decode_le2051", "seq4_qsa_decode_gt2051"};
        const char* l0_4[4]  = {"seq1_zh_decode", "seq4_qsa_decode_le2051", "seq4_qsa_decode_gt2051", "seq1_zh_decode"};
        std::vector<float> st_init(4 * kHcTotalWidth), st_mixed0(4 * kHiddenDim), st_ffn_in(4 * kHiddenDim);
        std::vector<float> st_wnorm0(4 * 8), st_hnext(4 * kHcTotalWidth), st_rnorm(4 * kHiddenDim), st_rout(4ULL * kVocabSize);
        std::vector<int32_t> st_topk0(4 * 8);
        for (int t = 0; t < 4; ++t) {
            const std::string dl = ref_root + "/" + l0_4[t];
            const std::string dh = ref_root + "/" + head4[t];
            const auto v_init = must_load_npy<float>(dl + "/hc_init.npy", "<f4");
            const auto v_mix0 = must_load_npy<float>(dl + "/hc_mixed-0.npy", "<f4");
            const auto v_fin  = must_load_npy<float>(dl + "/hc_mixed-0__occ1.npy", "<f4");
            const auto v_tk0  = must_load_npy<int32_t>(dl + "/ffn_moe_topk-0.npy", "<i4");
            const auto v_wn0  = must_load_npy<float>(dl + "/ffn_moe_weights_norm-0.npy", "<f4");
            const auto v_hn   = must_load_npy<float>(dh + "/h_nextn.npy", "<f4");
            const auto v_rn   = must_load_npy<float>(dh + "/result_norm.npy", "<f4");
            const auto v_ro   = must_load_npy<float>(dh + "/result_output.npy", "<f4");
            std::copy(v_init.begin(), v_init.end(), st_init.begin() + t * kHcTotalWidth);
            std::copy(v_mix0.begin(), v_mix0.end(), st_mixed0.begin() + t * kHiddenDim);
            std::copy(v_fin.begin(), v_fin.end(), st_ffn_in.begin() + t * kHiddenDim);
            std::copy(v_tk0.begin(), v_tk0.end(), st_topk0.begin() + t * 8);
            std::copy(v_wn0.begin(), v_wn0.end(), st_wnorm0.begin() + t * 8);
            std::copy(v_hn.begin(), v_hn.end(), st_hnext.begin() + t * kHcTotalWidth);
            std::copy(v_rn.begin(), v_rn.end(), st_rnorm.begin() + t * kHiddenDim);
            std::copy(v_ro.begin(), v_ro.end(), st_rout.begin() + static_cast<std::size_t>(t) * kVocabSize);
        }

        std::vector<float> got_m4(4 * kHiddenDim), got_wn4(32), got_ro4(4ULL * kVocabSize), got_dr4(4ULL * kDraftVocab65KSize);
        std::vector<int32_t> got_tk4(32);

        CHECK_HIP(hipMemcpy(d_res_hc, st_init.data(), st_init.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_mix_fused_gpu(d_res_hc, 4, hc_l0_attn, hc_ws, d_mixed, d_inject));
        CHECK_HIP(hipMemcpy(got_m4.data(), d_mixed, got_m4.size() * sizeof(float), hipMemcpyDeviceToHost));
        require_rel_l2("T=4 batched k_hc_mix_fused -> hc_mixed-0", compute_diff(st_mixed0.data(), got_m4.data(), got_m4.size()));

        CHECK_HIP(hipMemcpy(d_mixed, st_ffn_in.data(), st_ffn_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(gemv_bf16_decode_gpu(d_gate_inp_l0, kNumExperts, kHiddenDim, d_mixed, 4, d_logits_256));
        CHECK_HIP(moe_route_part_gpu(d_logits_256, 4, nullptr, d_topk_ids, d_topk_w, d_part));
        CHECK_HIP(hipMemcpy(got_tk4.data(), d_topk_ids, 32 * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_wn4.data(), d_topk_w, 32 * sizeof(float), hipMemcpyDeviceToHost));
        const bool tk4_ok = (got_tk4 == st_topk0);
        std::printf("  [%s] %-42s exact_match=32/32\n", tk4_ok ? "PASS" : "FAIL", "T=4 batched router -> ffn_moe_topk-0");
        if (!tk4_ok) all_ok = false;
        require_rel_l2("T=4 batched router -> ffn_moe_weights_norm", compute_diff(st_wnorm0.data(), got_wn4.data(), 32));

        CHECK_HIP(hipMemcpy(d_res_hc, st_hnext.data(), st_hnext.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_mix_fused_gpu(d_res_hc, 4, hc_out_head, hc_ws, d_mixed, nullptr));
        CHECK_HIP(hipMemcpy(got_m4.data(), d_mixed, got_m4.size() * sizeof(float), hipMemcpyDeviceToHost));
        require_rel_l2("T=4 batched output_hc -> result_norm", compute_diff(st_rnorm.data(), got_m4.data(), got_m4.size()));

        CHECK_HIP(hipMemcpy(d_mixed, st_rnorm.data(), st_rnorm.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(gemv_q8s_decode_gpu(d_lm_head, d_mixed, d_x_qs, d_x_d, 4, d_lm_logits));
        CHECK_HIP(gemv_q8s_decode_gpu(d_lm_head, d_mixed, d_x_qs, d_x_d, 4, d_draft_logits, d_draft_65k, kDraftVocab65KSize));
        CHECK_HIP(hipMemcpy(got_ro4.data(), d_lm_logits, got_ro4.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_dr4.data(), d_draft_logits, got_dr4.size() * sizeof(float), hipMemcpyDeviceToHost));
        require_rel_l2("T=4 batched LM head [4x248320] -> logits", compute_diff(st_rout.data(), got_ro4.data(), got_ro4.size()));
        double dr4_diff = 0.0;
        for (uint32_t t = 0; t < 4; ++t) {
            for (uint32_t i = 0; i < kDraftVocab65KSize; ++i) {
                dr4_diff = std::max(dr4_diff, std::fabs(
                    static_cast<double>(got_dr4[t * kDraftVocab65KSize + i]) -
                    static_cast<double>(got_ro4[static_cast<std::size_t>(t) * kVocabSize + h_draft_65k[i]])));
            }
        }
        std::printf("  [%s] %-42s max_diff=%.3e\n", (dr4_diff == 0.0) ? "PASS" : "FAIL", "T=4 draft_vocab_65k gather [4x65536]", dr4_diff);
        if (dr4_diff != 0.0) all_ok = false;

        // seq1_zh full T=30 router & k_hc_combine check
        const std::string s1 = ref_root + "/seq1_zh";
        const auto s1_lg0 = must_load_npy<float>(s1 + "/ffn_moe_logits-0.npy", "<f4");
        const auto s1_tk0 = must_load_npy<int32_t>(s1 + "/ffn_moe_topk-0.npy", "<i4");
        const auto s1_wn0 = must_load_npy<float>(s1 + "/ffn_moe_weights_norm-0.npy", "<f4");
        const auto s1_c0  = must_load_npy<float>(s1 + "/hc_combine-0.npy", "<f4");
        const auto s1_fo0 = must_load_npy<float>(s1 + "/ffn_out-0.npy", "<f4");
        const auto s1_ij0 = must_load_npy<float>(s1 + "/hc_inject-0__occ1.npy", "<f4");
        const auto s1_ll0 = must_load_npy<float>(s1 + "/l_last-0.npy", "<f4");
        CHECK_HIP(hipMemcpy(d_logits_256, s1_lg0.data(), s1_lg0.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(moe_route_part_gpu(d_logits_256, 30, nullptr, d_topk_ids, d_topk_w));
        std::vector<int32_t> g_tk30(240); std::vector<float> g_wn30(240), g_ll30(s1_ll0.size());
        CHECK_HIP(hipMemcpy(g_tk30.data(), d_topk_ids, 240 * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(g_wn30.data(), d_topk_w, 240 * sizeof(float), hipMemcpyDeviceToHost));
        std::size_t tk30_exact = 0, tk30_tie_equiv = 0;
        for (uint32_t t = 0; t < 30; ++t) {
            for (uint32_t r = 0; r < 8; ++r) {
                const int32_t gid = g_tk30[t * 8 + r];
                const int32_t rid = s1_tk0[t * 8 + r];
                if (gid == rid) ++tk30_exact;
                if (s1_lg0[t * 256 + gid] == s1_lg0[t * 256 + rid]) ++tk30_tie_equiv;
            }
        }
        const bool tk30_ok = (tk30_tie_equiv == 240);
        std::printf("  [%s] %-42s tie_equiv=%zu/240 (raw_id=%zu/240)\n",
                    tk30_ok ? "PASS" : "FAIL", "seq1_zh T=30 k_moe_route_part -> topk-0",
                    tk30_tie_equiv, tk30_exact);
        if (!tk30_ok) all_ok = false;
        require_rel_l2("seq1_zh T=30 k_moe_route_part -> wnorm-0", compute_diff(s1_wn0.data(), g_wn30.data(), 240));
        CHECK_HIP(hipMemcpy(d_res_hc, s1_c0.data(), s1_c0.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ffn_out, s1_fo0.data(), s1_fo0.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_inject, s1_ij0.data(), s1_ij0.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_combine_gpu(d_res_hc, d_ffn_out, d_inject, 30, d_res_hc_out));
        CHECK_HIP(hipMemcpy(g_ll30.data(), d_res_hc_out, g_ll30.size() * sizeof(float), hipMemcpyDeviceToHost));
        require_rel_l2("seq1_zh T=30 k_hc_combine -> l_last-0", compute_diff(s1_ll0.data(), g_ll30.data(), g_ll30.size()));
    }

    // ========================================================================
    // Suite B: Direct GPU vs CPU M1.1 Parity (T = 1..5, max_abs_err < 1e-4)
    // ========================================================================
    std::printf("\n--- [Suite B] Direct GPU k_gemv_q8s_w32 / SwiGLU vs CPU M1.1 AVX-VNNI (T=1..5) ---\n");
    const auto base_acts = must_load_npy<float>(ref_root + "/seq1_zh/hc_mixed-0__occ1.npy", "<f4");

    // Upload 4 real Layer-0 experts into hot slots 0..3 for multi-token GPU vs CPU parity
    for (uint32_t e = 0; e < 4; ++e) {
        const uint32_t eid = e * 37U + 5U;
        const Q8_0SView h_gu = pack.trunk_expert_gate_up(0, eid);
        const Q8_0SView h_dn = pack.trunk_expert_down(0, eid);
        CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_hot_gu[e].qs_plane), h_gu.qs_plane, kTrunkExpertGateUpQsBytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_hot_gu[e].d_plane), h_gu.d_plane, kTrunkExpertGateUpDBytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_hot_dn[e].qs_plane), h_dn.qs_plane, kTrunkExpertDownQsBytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_hot_dn[e].d_plane), h_dn.d_plane, kTrunkExpertDownDBytes, hipMemcpyHostToDevice));
    }

    for (uint32_t T = 1; T <= 5; ++T) {
        CHECK_HIP(hipMemcpy(d_mixed, base_acts.data(), T * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(quantize_act_q8_gpu(d_mixed, T, kHiddenDim, d_x_qs, d_x_d));

        std::vector<uint8_t> cpu_u8(T * kHiddenDim);
        std::vector<float> cpu_d(T * 64U);
        quantize_act_q8_u8(base_acts.data(), T, kHiddenDim, cpu_u8.data(), cpu_d.data());

        std::vector<int8_t> gpu_qs(T * kHiddenDim);
        std::vector<float> gpu_d(T * 64U);
        CHECK_HIP(hipMemcpy(gpu_qs.data(), d_x_qs, gpu_qs.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gpu_d.data(), d_x_d, gpu_d.size() * sizeof(float), hipMemcpyDeviceToHost));

        std::size_t q_mismatches = 0;
        for (std::size_t i = 0; i < gpu_qs.size(); ++i) {
            if (static_cast<uint8_t>(gpu_qs[i]) != static_cast<uint8_t>(cpu_u8[i] ^ 0x80U)) ++q_mismatches;
        }

        // 1. Raw GEMV parity on expert 0 gate_up [1024, 2048]
        const uint32_t eid0 = 5U;
        const Q8_0SView h_gu0 = pack.trunk_expert_gate_up(0, eid0);
        std::vector<float> cpu_gemv(T * 1024U), gpu_gemv(T * 1024U);
        q8_0s_gemv_vnni(h_gu0, cpu_u8.data(), cpu_d.data(), T, cpu_gemv.data(), &pool);
        CHECK_HIP(gemv_q8s_prequant_decode_gpu(d_hot_gu[0], d_x_qs, d_x_d, T, d_gu_tmp));
        CHECK_HIP(hipMemcpy(gpu_gemv.data(), d_gu_tmp, gpu_gemv.size() * sizeof(float), hipMemcpyDeviceToHost));
        const DiffStats st_gemv = compute_diff(cpu_gemv.data(), gpu_gemv.data(), cpu_gemv.size());

        // 2. Full SwiGLU expert parity across 4 real experts
        double max_swiglu_abs = 0.0;
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t eid = e * 37U + 5U;
            ExpertViewPair ev{pack.trunk_expert_gate_up(0, eid), pack.trunk_expert_down(0, eid)};
            std::vector<float> unit_w(T, 1.0f);
            std::vector<float> cpu_swi(T * kHiddenDim), gpu_swi(T * kHiddenDim);
            run_vnni_q8_moe_views(&ev, unit_w.data(), 1, base_acts.data(), T, cpu_swi.data(), cpu_ws, pool, false);
            CHECK_HIP(swiglu_expert_q8s_gpu(d_hot_gu[e], d_hot_dn[e], d_x_qs, d_x_d, T,
                                            d_gu_tmp, d_h_qs, d_h_d, d_ffn_out));
            CHECK_HIP(hipMemcpy(gpu_swi.data(), d_ffn_out, gpu_swi.size() * sizeof(float), hipMemcpyDeviceToHost));
            max_swiglu_abs = std::max(max_swiglu_abs,
                compute_diff(cpu_swi.data(), gpu_swi.data(), cpu_swi.size()).max_abs);
        }

        const bool ok_t = (q_mismatches == 0) && (st_gemv.max_abs < kCpuGpuMaxAbsGate) &&
                          (max_swiglu_abs < kCpuGpuMaxAbsGate);
        std::printf("  [%s] T=%u quant_bit_mismatch=%zu gemv_max_abs=%.3e swiglu_4exp_max_abs=%.3e (gate < %.1e)\n",
                    ok_t ? "PASS" : "FAIL", T, q_mismatches, st_gemv.max_abs, max_swiglu_abs, kCpuGpuMaxAbsGate);
        if (!ok_t) all_ok = false;
    }

    // Reusable rmsnorm_f32_gpu sanity check against FP64 reference
    {
        const float* d_enorm = upload_span(arena, pack.tensor_f32_ptr(get_td("blk.40.nextn.enorm.weight")), kHiddenDim);
        CHECK_HIP(hipMemcpy(d_mixed, base_acts.data(), 4U * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(rmsnorm_f32_gpu(d_mixed, d_enorm, nullptr, kHiddenDim, 4U, kRmsNormEps, d_ffn_out));
        std::vector<float> got_rn(4U * kHiddenDim), ref_rn(4U * kHiddenDim);
        CHECK_HIP(hipMemcpy(got_rn.data(), d_ffn_out, got_rn.size() * sizeof(float), hipMemcpyDeviceToHost));
        const float* h_enorm = pack.tensor_f32_ptr(get_td("blk.40.nextn.enorm.weight"));
        for (uint32_t t = 0; t < 4U; ++t) {
            double sq = 0.0;
            for (uint32_t i = 0; i < kHiddenDim; ++i) {
                const double v = base_acts[t * kHiddenDim + i];
                sq += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / kHiddenDim + kRmsNormEps));
            for (uint32_t i = 0; i < kHiddenDim; ++i) {
                ref_rn[t * kHiddenDim + i] = (base_acts[t * kHiddenDim + i] * inv) * h_enorm[i];
            }
        }
        require_rel_l2("rmsnorm_f32_gpu (T=4) vs FP64 ref",
                       compute_diff(ref_rn.data(), got_rn.data(), ref_rn.size()), 1.0e-5);
    }

    // ========================================================================
    // Suite C: Hardware Stability Gates (GTT < 64 MiB, VmSwap == 0 kB)
    // ========================================================================
    const GpuSysfsSnapshot gmem = read_gpu_sysfs();
    const StabilityGateReport stab = check_stability_gates();
    std::printf("\n--- [Suite C] Memory & Stability Watermarks ---\n");
    std::printf("  [%s] VRAM=%.2f MiB | GTT=%.2f MiB (< 64.00 MiB) | VmSwap=%llu KiB (== 0)\n",
                stab.passed ? "PASS" : "FAIL", gmem.vram_used_mib(), gmem.gtt_used_mib(),
                static_cast<unsigned long long>(stab.vm_swap_kib));
    if (!stab.passed) all_ok = false;

    pool.stop();
    std::printf("\n=== M1.2 test_hip_ops Overall Result: %s ===\n", all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
