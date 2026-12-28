#include "xcal/prefill_attn_ops.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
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

std::vector<int32_t> load_manifest_input_tokens(const std::string& manifest_path) {
    std::ifstream f(manifest_path);
    if (!f.is_open()) {
        std::fprintf(stderr, "FATAL: Failed to open %s\n", manifest_path.c_str());
        std::exit(1);
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto key_pos = text.find("\"input_tokens\"");
    const auto lb = text.find('[', key_pos);
    const auto rb = text.find(']', lb);
    if (key_pos == std::string::npos || lb == std::string::npos || rb == std::string::npos) {
        std::fprintf(stderr, "FATAL: Missing input_tokens in %s\n", manifest_path.c_str());
        std::exit(1);
    }
    std::vector<int32_t> toks;
    std::size_t cur = lb + 1;
    while (cur < rb) {
        while (cur < rb && (text[cur] == ' ' || text[cur] == ',' || text[cur] == '\n')) ++cur;
        if (cur >= rb) break;
        char* endp = nullptr;
        const long v = std::strtol(text.c_str() + cur, &endp, 10);
        toks.push_back(static_cast<int32_t>(v));
        cur = static_cast<std::size_t>(endp - text.c_str());
    }
    return toks;
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    std::size_t inf_mismatch = 0;
    std::size_t nan_count = 0;
};

DiffStats compute_diff(const float* ref, const float* cand, std::size_t n, bool allow_inf = false) {
    DiffStats s{};
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float r = ref[i];
        const float c = cand[i];
        if (std::isnan(r) || std::isnan(c)) {
            ++s.nan_count;
            continue;
        }
        if (std::isinf(r) || std::isinf(c)) {
            if (!allow_inf || (std::isinf(r) != std::isinf(c)) || ((r > 0) != (c > 0))) {
                ++s.inf_mismatch;
            }
            continue;
        }
        const double d = static_cast<double>(c) - static_cast<double>(r);
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += static_cast<double>(r) * static_cast<double>(r);
    }
    if (s.nan_count > 0 || s.inf_mismatch > 0) {
        s.rel_l2 = INFINITY;
        s.max_abs = INFINITY;
        return s;
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return s;
}

double compute_topk_overlap(const int32_t* ref,
                            const int32_t* cand,
                            uint32_t t_begin,
                            uint32_t t_end,
                            uint32_t k = 512U) {
    if (t_end <= t_begin) return 1.0;
    std::size_t hits = 0;
    std::unordered_set<int32_t> ref_set;
    ref_set.reserve(k * 2U);
    for (uint32_t t = t_begin; t < t_end; ++t) {
        ref_set.clear();
        for (uint32_t i = 0; i < k; ++i) {
            ref_set.insert(ref[static_cast<std::size_t>(t) * k + i]);
        }
        for (uint32_t i = 0; i < k; ++i) {
            if (ref_set.count(cand[static_cast<std::size_t>(t) * k + i]) > 0) {
                ++hits;
            }
        }
    }
    return static_cast<double>(hits) / (static_cast<double>(t_end - t_begin) * k);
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

bool check_gate(bool& all_ok, const char* label, const DiffStats& st, double lim) {
    const bool ok = std::isfinite(st.rel_l2) && (st.rel_l2 < lim);
    std::printf("  [%s] %-40s rel_L2=%.3e (lim %.2e) max_abs=%.3e\n",
                ok ? "PASS" : "FAIL", label, st.rel_l2, lim, st.max_abs);
    all_ok = all_ok && ok;
    return ok;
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

    std::printf("=== Excalibur M6.2 Prefill Parallel Kernels (WY Chunk-64 GDN & Wave32 FA-2 QSA) ===\n");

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

    HostEmbdPle host_ple;
    if (!host_ple.init(pack, /*mlock_tok_embd=*/false, &err)) {
        std::fprintf(stderr, "FATAL: HostEmbdPle::init failed: %s\n", err.c_str());
        return 1;
    }

    // Static VRAM arena for weights/KV/workspaces + separate scratch arena for per-test buffers
    VramArena arena;
    if (!arena.init(960ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: VramArena::init(960 MiB) failed\n");
        return 1;
    }
    VramArena scratch_arena;
    if (!scratch_arena.init(512ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: scratch_arena.init(512 MiB) failed\n");
        return 1;
    }

    auto get_td = [&](const std::string& name) -> const PackTensorDesc& {
        const PackTensorDesc* td = pack.find_tensor(name);
        if (td == nullptr) {
            std::fprintf(stderr, "FATAL: Tensor %s not found in pack\n", name.c_str());
            std::exit(1);
        }
        return *td;
    };

    auto load_gdn_weights = [&](int il) -> GdnPrefillWeightsGpu {
        const std::string p = "blk." + std::to_string(il) + ".";
        GdnPrefillWeightsGpu w{};
        w.w_qkv_gate_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "attn_qkv_gate.weight")),
            static_cast<std::size_t>(kGdnQkvGateWidth) * kHiddenDim);
        w.w_beta_alpha_q8 = upload_q8_tensor(
            arena, pack.tensor_q8_view(get_td(p + "ssm_beta_alpha.weight")));
        w.w_ssm_out_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "ssm_out.weight")),
            static_cast<std::size_t>(kHiddenDim) * kGdnInnerWidth);
        w.w_conv1d_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "ssm_conv1d.weight")),
            static_cast<std::size_t>(kGdnConvChannels) * kGdnConvKernel);
        w.w_dt_bias_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "ssm_dt.bias")), kGdnHeadsV);
        w.w_ssm_a_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "ssm_a")), kGdnHeadsV);
        w.w_ssm_norm_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "ssm_norm.weight")), kGdnStateDim);
        return w;
    };

    auto load_qsa_weights = [&](int il) -> QsaPrefillWeightsGpu {
        const std::string p = "blk." + std::to_string(il) + ".";
        QsaPrefillWeightsGpu w{};
        w.w_q_gate_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "attn_q.weight")),
            static_cast<std::size_t>(kAttnQGateWidth) * kHiddenDim);
        w.w_k_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "attn_k.weight")),
            static_cast<std::size_t>(kAttnKVWidth) * kHiddenDim);
        w.w_v_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "attn_v.weight")),
            static_cast<std::size_t>(kAttnKVWidth) * kHiddenDim);
        w.w_idx_q_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "indexer.q_proj.weight")),
            static_cast<std::size_t>(kIndexerHeadsQ * kIndexerDim) * kHiddenDim);
        w.w_idx_k_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "indexer.k_proj.weight")),
            static_cast<std::size_t>(kIndexerDim) * kHiddenDim);
        w.w_out_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(p + "attn_output.weight")),
            static_cast<std::size_t>(kHiddenDim) * kAttnOutWidth);
        w.w_q_norm_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "attn_q_norm.weight")), kAttnHeadDim);
        w.w_k_norm_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "attn_k_norm.weight")), kAttnHeadDim);
        w.w_idx_q_norm_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "indexer.q_norm.weight")), kIndexerDim);
        w.w_idx_k_norm_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(p + "indexer.k_norm.weight")), kIndexerDim);
        return w;
    };

    PlePrefillWeightsGpu ple_w{};
    ple_w.w_key_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td("blk.1.ple_key.weight")),
        static_cast<std::size_t>(kHcTotalWidth) * kHiddenDim);
    ple_w.w_value_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td("blk.1.ple_value.weight")),
        static_cast<std::size_t>(kHiddenDim) * kHiddenDim);
    ple_w.w_norm_key_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td("blk.1.ple_norm_key.weight")), kHcTotalWidth);
    ple_w.w_norm_query_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td("blk.1.ple_norm_query.weight")), kHcTotalWidth);
    ple_w.w_norm_conv_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td("blk.1.ple_norm_conv.weight")), kHcTotalWidth);
    ple_w.w_conv1d_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td("blk.1.ple_conv1d.weight")),
        static_cast<std::size_t>(kHcTotalWidth) * kPleConvKernel);

    const GdnPrefillWeightsGpu gdn_w0 = load_gdn_weights(0);
    const GdnPrefillWeightsGpu gdn_w1 = load_gdn_weights(1);
    const QsaPrefillWeightsGpu qsa_w3 = load_qsa_weights(3);
    const QsaPrefillWeightsGpu qsa_w39 = load_qsa_weights(39);

    const std::size_t arena_mark_after_weights = arena.used();
    bool all_ok = true;

    // Pre-bind reusable workspaces & states
    constexpr uint32_t kMaxChunk = 1024U;
    constexpr uint32_t kMaxBenchCtx = 32768U;

    PlePrefillWorkspaceGpu ple_ws{};
    if (!ple_ws.bind(arena.suballoc(PlePrefillWorkspaceGpu::required_bytes(kMaxChunk)),
                     PlePrefillWorkspaceGpu::required_bytes(kMaxChunk), kMaxChunk)) {
        std::fprintf(stderr, "FATAL: ple_ws.bind failed\n");
        return 1;
    }
    PlePrefillStateGpu ple_st{};
    ple_st.d_conv_ring16 = static_cast<float*>(
        arena.suballoc(kPleConvHistoryRingSlots * kHcTotalWidth * sizeof(float)));

    GdnChunk64WorkspaceGpu gdn_ws{};
    if (!gdn_ws.bind(arena.suballoc(GdnChunk64WorkspaceGpu::required_bytes(kMaxChunk)),
                     GdnChunk64WorkspaceGpu::required_bytes(kMaxChunk), kMaxChunk)) {
        std::fprintf(stderr, "FATAL: gdn_ws.bind failed\n");
        return 1;
    }

    auto alloc_gdn_state = [&](uint32_t n_slots) -> GdnPrefillStateGpu {
        GdnPrefillStateGpu st{};
        st.n_state_slots = n_slots;
        st.d_ssm_state_slots = static_cast<float*>(
            arena.suballoc(static_cast<std::size_t>(n_slots) * kGdnHeadsV *
                           kGdnStateDim * kGdnStateDim * sizeof(float)));
        st.d_conv_ring6 = static_cast<float*>(
            arena.suballoc(kGdnConvHistoryRingSlots * kGdnConvChannels * sizeof(float)));
        st.d_conv_rollback_slots = static_cast<float*>(
            arena.suballoc(static_cast<std::size_t>(n_slots) * (kGdnConvKernel - 1U) *
                           kGdnConvChannels * sizeof(float)));
        return st;
    };

    GdnPrefillStateGpu gdn_st_a = alloc_gdn_state(4U);
    GdnPrefillStateGpu gdn_st_b = alloc_gdn_state(4U);

    QsaPrefillWorkspaceGpu qsa_ws{};
    const std::size_t qsa_ws_bytes = QsaPrefillWorkspaceGpu::required_bytes(kMaxChunk, kMaxBenchCtx);
    if (!qsa_ws.bind(arena.suballoc(qsa_ws_bytes), qsa_ws_bytes, kMaxChunk, kMaxBenchCtx)) {
        std::fprintf(stderr, "FATAL: qsa_ws.bind failed\n");
        return 1;
    }

    QsaKvCacheGpu qsa_kv{};
    qsa_kv.max_ctx = kMaxBenchCtx;
    qsa_kv.d_k_f16 = static_cast<fp16_t*>(
        arena.suballoc(static_cast<std::size_t>(kMaxBenchCtx) * kAttnKVWidth * sizeof(fp16_t)));
    qsa_kv.d_v_f16 = static_cast<fp16_t*>(
        arena.suballoc(static_cast<std::size_t>(kMaxBenchCtx) * kAttnKVWidth * sizeof(fp16_t)));
    qsa_kv.d_idx_k_raw_f16 = static_cast<fp16_t*>(
        arena.suballoc(static_cast<std::size_t>(kMaxBenchCtx) * kIndexerDim * sizeof(fp16_t)));
    qsa_kv.d_idx_k_pool_f16 = static_cast<fp16_t*>(
        arena.suballoc(static_cast<std::size_t>(kMaxBenchCtx / 4U) * kIndexerDim * sizeof(fp16_t)));
    qsa_kv.d_cell_pos_4d = static_cast<int32_t*>(
        arena.suballoc(static_cast<std::size_t>(kMaxBenchCtx) * 4U * sizeof(int32_t)));

    const std::size_t scratch_mark = arena.used();
    (void)scratch_mark;
    (void)arena_mark_after_weights;

    // ========================================================================
    // GATE 1A: PLE (blk.1) & GDN Chunk-64 (blk.0 & blk.1) vs M0.3 llama.cpp
    // ========================================================================
    std::printf("\n--- [Gate 1A] PLE (blk.1) & GDN WY Chunk-64 (blk.0, blk.1) vs M0.3 Reference ---\n");

    struct ShortCase {
        const char* name;
        std::vector<uint32_t> chunks;
        bool check_streamed_ple_eos;
    };
    const std::vector<ShortCase> gdn_cases = {
        {"seq1_zh", {30U}, false},
        {"seq2_cpp", {225U}, false},
        {"seq2_cpp", {100U, 90U, 35U}, false},
        {"seq3_ple_eos", {10U, 10U, 21U}, true},
    };

    for (const auto& sc : gdn_cases) {
        scratch_arena.reset_cursor();
        const std::string cdir = ref_root + "/" + sc.name;

        const auto h_res_in = must_load_npy<float>(cdir + "/l_last-0.npy", "<f4");
        const auto h_ple_emb_ref = must_load_npy<float>(cdir + "/ple_embd.npy", "<f4");
        const auto h_ple_gate_ref = must_load_npy<float>(cdir + "/ple_gate-1.npy", "<f4");
        const auto h_ple_gval_ref = must_load_npy<float>(cdir + "/ple_gated_value-1.npy", "<f4");
        const auto h_ple_conv_ref = must_load_npy<float>(cdir + "/ple_conv_out-1.npy", "<f4");

        const uint32_t T = static_cast<uint32_t>(h_ple_emb_ref.size() / kHiddenDim);
        CHECK_HIP(ple_reset_state_gpu(ple_st));

        std::vector<float> h_ple_emb_use = h_ple_emb_ref;
        if (sc.check_streamed_ple_eos) {
            const auto toks = load_manifest_input_tokens(cdir + "/manifest.json");
            h_ple_emb_use.assign(static_cast<std::size_t>(T) * kHiddenDim, 0.0f);
            uint32_t pos = 0;
            for (uint32_t c_len : sc.chunks) {
                (void)host_ple.dispatch_ple_async(toks.data() + pos, c_len,
                                                  ple_st.prev_tok_minus2, ple_st.prev_tok_minus1,
                                                  h_ple_emb_use.data() + static_cast<std::size_t>(pos) * kHiddenDim,
                                                  pool);
                host_ple.wait_ple_async(pool);
                ple_advance_token_history(ple_st, toks.data() + pos, c_len);
                pos += c_len;
            }
            check_gate(all_ok, "seq3_ple_eos streamed ple_embd (248044)",
                       compute_diff(h_ple_emb_ref.data(), h_ple_emb_use.data(), h_ple_emb_ref.size()), 1.0e-6);
        }

        float* d_res_in = upload_span(scratch_arena, h_res_in.data(), h_res_in.size());
        float* d_ple_emb = upload_span(scratch_arena, h_ple_emb_use.data(), h_ple_emb_use.size());
        auto* d_res_out = static_cast<float*>(scratch_arena.suballoc(h_res_in.size() * sizeof(float)));
        auto* d_dbg_gate = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * 4U * sizeof(float)));
        auto* d_dbg_gval = static_cast<float*>(scratch_arena.suballoc(h_ple_gval_ref.size() * sizeof(float)));
        auto* d_dbg_conv = static_cast<float*>(scratch_arena.suballoc(h_ple_conv_ref.size() * sizeof(float)));

        uint32_t pos = 0;
        for (uint32_t c_len : sc.chunks) {
            PlePrefillDebugOutGpu pdbg{};
            pdbg.d_ple_gate = d_dbg_gate + static_cast<std::size_t>(pos) * 4U;
            pdbg.d_ple_gated_value = d_dbg_gval + static_cast<std::size_t>(pos) * kHcTotalWidth;
            pdbg.d_ple_conv_out = d_dbg_conv + static_cast<std::size_t>(pos) * kHcTotalWidth;
            CHECK_HIP(ple_prefill_chunk_gpu(
                d_res_in + static_cast<std::size_t>(pos) * kHcTotalWidth,
                d_ple_emb + static_cast<std::size_t>(pos) * kHiddenDim,
                pos, c_len, ple_w, ple_st, ple_ws,
                d_res_out + static_cast<std::size_t>(pos) * kHcTotalWidth,
                nullptr, nullptr, &pdbg));
            pos += c_len;
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_gval_cand(h_ple_gval_ref.size());
        std::vector<float> h_conv_cand(h_ple_conv_ref.size());
        CHECK_HIP(hipMemcpy(h_gval_cand.data(), d_dbg_gval, h_gval_cand.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_conv_cand.data(), d_dbg_conv, h_conv_cand.size() * sizeof(float), hipMemcpyDeviceToHost));

        const std::string tag = std::string(sc.name) + (sc.chunks.size() > 1 ? "(chunked)" : "");
        check_gate(all_ok, (tag + " ple_gated_value-1").c_str(),
                   compute_diff(h_ple_gval_ref.data(), h_gval_cand.data(), h_gval_cand.size()), 3.0e-4);
        check_gate(all_ok, (tag + " ple_conv_out-1").c_str(),
                   compute_diff(h_ple_conv_ref.data(), h_conv_cand.data(), h_conv_cand.size()), 3.0e-4);
        (void)h_ple_gate_ref;

        for (int il : {0, 1}) {
            const std::string sfx = "-" + std::to_string(il);
            const auto h_qkv = must_load_npy<float>(cdir + "/linear_attn_qkv_mixed" + sfx + ".npy", "<f4");
            const auto h_z = must_load_npy<float>(cdir + "/z" + sfx + ".npy", "<f4");
            const auto h_beta = must_load_npy<float>(cdir + "/beta" + sfx + ".npy", "<f4");
            const auto h_alpha = must_load_npy<float>(cdir + "/alpha" + sfx + ".npy", "<f4");
            const auto h_csilu_ref = must_load_npy<float>(cdir + "/conv_output_silu" + sfx + ".npy", "<f4");
            const auto h_final_ref = must_load_npy<float>(cdir + "/final_output" + sfx + ".npy", "<f4");

            float* d_qkv = upload_span(scratch_arena, h_qkv.data(), h_qkv.size());
            float* d_z = upload_span(scratch_arena, h_z.data(), h_z.size());
            float* d_beta = upload_span(scratch_arena, h_beta.data(), h_beta.size());
            float* d_alpha = upload_span(scratch_arena, h_alpha.data(), h_alpha.size());
            auto* d_csilu = static_cast<float*>(scratch_arena.suballoc(h_csilu_ref.size() * sizeof(float)));
            auto* d_final = static_cast<float*>(scratch_arena.suballoc(h_final_ref.size() * sizeof(float)));

            CHECK_HIP(gdn_reset_state_gpu(gdn_st_a));
            const GdnPrefillWeightsGpu& gw = (il == 0) ? gdn_w0 : gdn_w1;

            uint32_t gpos = 0;
            for (uint32_t c_len : sc.chunks) {
                GdnPrefillDebugOutGpu gdbg{};
                gdbg.d_conv_silu = d_csilu + static_cast<std::size_t>(gpos) * kGdnConvChannels;
                CHECK_HIP(gdn_prefill_chunk64_gpu(
                    gpos, c_len, gw, gdn_st_a, gdn_ws,
                    d_final + static_cast<std::size_t>(gpos) * kGdnInnerWidth,
                    nullptr, nullptr, nullptr,
                    d_qkv + static_cast<std::size_t>(gpos) * kGdnConvChannels,
                    d_z + static_cast<std::size_t>(gpos) * kGdnInnerWidth,
                    d_beta + static_cast<std::size_t>(gpos) * kGdnHeadsV,
                    d_alpha + static_cast<std::size_t>(gpos) * kGdnHeadsV,
                    nullptr,
                    &gdbg));
                gpos += c_len;
            }
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> h_csilu_c(h_csilu_ref.size());
            std::vector<float> h_final_c(h_final_ref.size());
            CHECK_HIP(hipMemcpy(h_csilu_c.data(), d_csilu, h_csilu_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_final_c.data(), d_final, h_final_c.size() * sizeof(float), hipMemcpyDeviceToHost));

            check_gate(all_ok, (tag + " conv_output_silu" + sfx).c_str(),
                       compute_diff(h_csilu_ref.data(), h_csilu_c.data(), h_csilu_c.size()), 3.0e-4);
            check_gate(all_ok, (tag + " final_output" + sfx).c_str(),
                       compute_diff(h_final_ref.data(), h_final_c.data(), h_final_c.size()), 3.0e-4);
        }
    }

    // ========================================================================
    // GATE 1B: QSA Wave32 FA-2 + Top-512 (blk.3 & blk.39) vs M0.3 Reference
    // ========================================================================
    std::printf("\n--- [Gate 1B] QSA Wave32 FA-2 + Top-512 (blk.3, blk.39) vs M0.3 Reference ---\n");

    for (const char* cname : {"seq1_zh", "seq2_cpp", "seq3_ple_eos"}) {
        for (int il : {3, 39}) {
            scratch_arena.reset_cursor();
            const std::string cdir = ref_root + "/" + cname;
            const std::string sfx = "-" + std::to_string(il);
            const QsaPrefillWeightsGpu& qw = (il == 3) ? qsa_w3 : qsa_w39;

            const auto h_qg = must_load_npy<float>(cdir + "/Qcur_full" + sfx + ".npy", "<f4");
            const auto h_kr = must_load_npy<float>(cdir + "/Kcur" + sfx + ".npy", "<f4");
            const auto h_vr = must_load_npy<float>(cdir + "/Vcur" + sfx + ".npy", "<f4");
            const auto h_ikr = must_load_npy<float>(cdir + "/indexer_k_raw" + sfx + ".npy", "<f4");
            const auto h_pnew_ref = must_load_npy<float>(cdir + "/indexer_pool_k_new" + sfx + ".npy", "<f4");
            const auto h_pre_ref = must_load_npy<float>(cdir + "/attn_pregate" + sfx + ".npy", "<f4");
            const auto h_gat_ref = must_load_npy<float>(cdir + "/attn_gated" + sfx + ".npy", "<f4");

            const uint32_t T = static_cast<uint32_t>(h_qg.size() / kAttnQGateWidth);
            const uint32_t n_real_pools = T / kIndexerPoolStride;

            float* d_qg = upload_span(scratch_arena, h_qg.data(), h_qg.size());
            float* d_kr = upload_span(scratch_arena, h_kr.data(), h_kr.size());
            float* d_vr = upload_span(scratch_arena, h_vr.data(), h_vr.size());
            float* d_ikr = upload_span(scratch_arena, h_ikr.data(), h_ikr.size());
            auto* d_pnew = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(n_real_pools) * kIndexerDim * sizeof(float)));
            auto* d_pre = static_cast<float*>(scratch_arena.suballoc(h_pre_ref.size() * sizeof(float)));
            auto* d_gat = static_cast<float*>(scratch_arena.suballoc(h_gat_ref.size() * sizeof(float)));

            // Stream seq2_cpp as 128 + 97 to test multi-chunk QSA KV/pool continuity
            const std::vector<uint32_t> qchunks = (T == 225U)
                                                      ? std::vector<uint32_t>{128U, 97U}
                                                      : std::vector<uint32_t>{T};
            uint32_t qpos = 0;
            uint32_t pool_off = 0;
            for (uint32_t c_len : qchunks) {
                uint32_t got_pools = 0;
                QsaPrefillDebugOutGpu qdbg{};
                qdbg.d_pool_k_new = d_pnew + static_cast<std::size_t>(pool_off) * kIndexerDim;
                qdbg.h_num_new_pools = &got_pools;
                qdbg.d_attn_pregate = d_pre + static_cast<std::size_t>(qpos) * kAttnOutWidth;

                CHECK_HIP(qsa_prefill_fa2_gpu(
                    qpos, c_len, qw, qsa_kv, qsa_ws,
                    d_gat + static_cast<std::size_t>(qpos) * kAttnOutWidth,
                    nullptr,
                    d_qg + static_cast<std::size_t>(qpos) * kAttnQGateWidth,
                    d_kr + static_cast<std::size_t>(qpos) * kAttnKVWidth,
                    d_vr + static_cast<std::size_t>(qpos) * kAttnKVWidth,
                    d_ikr + static_cast<std::size_t>(qpos) * kIndexerDim,
                    nullptr, nullptr, nullptr,
                    &qdbg));
                qpos += c_len;
                pool_off += got_pools;
            }
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> h_pnew_c(static_cast<std::size_t>(n_real_pools) * kIndexerDim);
            std::vector<float> h_pre_c(h_pre_ref.size());
            std::vector<float> h_gat_c(h_gat_ref.size());
            CHECK_HIP(hipMemcpy(h_pnew_c.data(), d_pnew, h_pnew_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_pre_c.data(), d_pre, h_pre_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_gat_c.data(), d_gat, h_gat_c.size() * sizeof(float), hipMemcpyDeviceToHost));

            const std::string tag = std::string(cname) + sfx;
            check_gate(all_ok, (tag + " indexer_pool_k_new").c_str(),
                       compute_diff(h_pnew_ref.data(), h_pnew_c.data(), h_pnew_c.size()), 3.0e-4);
            check_gate(all_ok, (tag + " attn_pregate").c_str(),
                       compute_diff(h_pre_ref.data(), h_pre_c.data(), h_pre_c.size()), 3.0e-4);
            check_gate(all_ok, (tag + " attn_gated").c_str(),
                       compute_diff(h_gat_ref.data(), h_gat_c.data(), h_gat_c.size()), 3.0e-4);
        }
    }

    // Long-context seq4_qsa_prefill_2100 streamed as 1024 + 1024 + 52 (crosses L=2051 mid-chunk!)
    std::printf("\n--- [Gate 1C] seq4_qsa_prefill_2100 Streamed (1024 + 1024 + 52) Dense->Top-512 ---\n");
    for (int il : {3, 39}) {
        scratch_arena.reset_cursor();
        const std::string cdir = ref_root + "/seq4_qsa_prefill_2100";
        const std::string sfx = "-" + std::to_string(il);
        const QsaPrefillWeightsGpu& qw = (il == 3) ? qsa_w3 : qsa_w39;

        const auto h_hc = must_load_npy<float>(cdir + "/hc_mixed" + sfx + ".npy", "<f4");
        const auto h_pnew_ref = must_load_npy<float>(cdir + "/indexer_pool_k_new" + sfx + ".npy", "<f4");
        const auto h_score_ref = must_load_npy<float>(cdir + "/indexer_score" + sfx + ".npy", "<f4");
        const auto h_topk_ref = must_load_npy<int32_t>(cdir + "/indexer_top_k" + sfx + ".npy", "<i4");
        const auto h_out_ref = must_load_npy<float>(cdir + "/attn_output" + sfx + ".npy", "<f4");

        constexpr uint32_t T = 2100U;
        constexpr uint32_t kRealPools = T / kIndexerPoolStride;  // 525
        constexpr uint32_t kRefScoreStride = 576U;               // kpool_pad(525)

        float* d_hc = upload_span(scratch_arena, h_hc.data(), h_hc.size());
        auto* d_pnew = static_cast<float*>(scratch_arena.suballoc(kRealPools * kIndexerDim * sizeof(float)));
        auto* d_score = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * kRefScoreStride * sizeof(float)));
        auto* d_topk = static_cast<int32_t*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * kIndexerTopKBlocks * sizeof(int32_t)));
        auto* d_pre = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * kAttnOutWidth * sizeof(float)));
        auto* d_gat = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * kAttnOutWidth * sizeof(float)));
        auto* d_out = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(T) * kHiddenDim * sizeof(float)));

        const std::vector<uint32_t> chunks_2100 = {1024U, 1024U, 52U};
        uint32_t qpos = 0;
        uint32_t pool_off = 0;
        for (uint32_t c_len : chunks_2100) {
            uint32_t got_pools = 0;
            QsaPrefillDebugOutGpu qdbg{};
            qdbg.d_pool_k_new = d_pnew + static_cast<std::size_t>(pool_off) * kIndexerDim;
            qdbg.h_num_new_pools = &got_pools;
            qdbg.d_indexer_score = d_score + static_cast<std::size_t>(qpos) * kRefScoreStride;
            qdbg.score_stride = kRefScoreStride;
            qdbg.d_indexer_topk = d_topk + static_cast<std::size_t>(qpos) * kIndexerTopKBlocks;
            qdbg.d_attn_pregate = d_pre + static_cast<std::size_t>(qpos) * kAttnOutWidth;

            CHECK_HIP(qsa_prefill_fa2_gpu(
                qpos, c_len, qw, qsa_kv, qsa_ws,
                d_gat + static_cast<std::size_t>(qpos) * kAttnOutWidth,
                d_hc + static_cast<std::size_t>(qpos) * kHiddenDim,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_out + static_cast<std::size_t>(qpos) * kHiddenDim,
                &qdbg));
            qpos += c_len;
            pool_off += got_pools;
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_pnew_c(kRealPools * kIndexerDim);
        std::vector<float> h_score_c(static_cast<std::size_t>(T) * kRefScoreStride);
        std::vector<int32_t> h_topk_c(static_cast<std::size_t>(T) * kIndexerTopKBlocks);
        std::vector<float> h_pre_c(static_cast<std::size_t>(T) * kAttnOutWidth);
        std::vector<float> h_gat_c(static_cast<std::size_t>(T) * kAttnOutWidth);
        std::vector<float> h_out_c(static_cast<std::size_t>(T) * kHiddenDim);

        CHECK_HIP(hipMemcpy(h_pnew_c.data(), d_pnew, h_pnew_c.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_score_c.data(), d_score, h_score_c.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_topk_c.data(), d_topk, h_topk_c.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_pre_c.data(), d_pre, h_pre_c.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_gat_c.data(), d_gat, h_gat_c.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_out_c.data(), d_out, h_out_c.size() * sizeof(float), hipMemcpyDeviceToHost));

        const std::string tag = "seq4_2100(1024+1024+52)" + sfx;
        check_gate(all_ok, (tag + " indexer_pool_k_new").c_str(),
                   compute_diff(h_pnew_ref.data(), h_pnew_c.data(), h_pnew_c.size()), 3.0e-4);
        check_gate(all_ok, (tag + " indexer_score").c_str(),
                   compute_diff(h_score_ref.data(), h_score_c.data(), h_score_c.size(), /*allow_inf=*/true), 3.0e-4);

        const double ov_all = compute_topk_overlap(h_topk_ref.data(), h_topk_c.data(), 0U, T);
        const double ov_gt2051 = compute_topk_overlap(h_topk_ref.data(), h_topk_c.data(), 2051U, T);
        const bool ov_ok = (ov_all >= 0.998) && (ov_gt2051 >= 0.998);
        std::printf("  [%s] %-40s overlap_all=%.4f%% overlap_gt2051=%.4f%% (lim >= 99.8%%)\n",
                    ov_ok ? "PASS" : "FAIL", (tag + " indexer_top_k").c_str(),
                    ov_all * 100.0, ov_gt2051 * 100.0);
        all_ok = all_ok && ov_ok;

        check_gate(all_ok, (tag + " attn_output [2100,2048]").c_str(),
                   compute_diff(h_out_ref.data(), h_out_c.data(), h_out_c.size()), 3.0e-4);
    }

    // ========================================================================
    // GATE 2A: T = 4096 Multi-Chunk Streaming vs T = 1 Recurrence + Rollback
    // ========================================================================
    std::printf("\n--- [Gate 2A] T = 4096 Streaming WY Chunk-64 vs T = 1 Step-by-Step Recurrence ---\n");
    {
        scratch_arena.reset_cursor();
        constexpr uint32_t kT4K = 4096U;
        std::mt19937 rng(0xEC620040U);
        std::normal_distribution<float> dist(0.0f, 0.45f);

        std::vector<float> h_qkv(static_cast<std::size_t>(kT4K) * kGdnConvChannels);
        std::vector<float> h_z(static_cast<std::size_t>(kT4K) * kGdnInnerWidth);
        std::vector<float> h_beta(static_cast<std::size_t>(kT4K) * kGdnHeadsV);
        std::vector<float> h_alpha(static_cast<std::size_t>(kT4K) * kGdnHeadsV);

        for (auto& v : h_qkv) v = dist(rng);
        for (auto& v : h_z) v = dist(rng);
        for (auto& v : h_beta) v = dist(rng) - 1.0f;
        for (auto& v : h_alpha) v = dist(rng) * 0.5f;

        float* d_qkv = upload_span(scratch_arena, h_qkv.data(), h_qkv.size());
        float* d_z = upload_span(scratch_arena, h_z.data(), h_z.size());
        float* d_beta = upload_span(scratch_arena, h_beta.data(), h_beta.size());
        float* d_alpha = upload_span(scratch_arena, h_alpha.data(), h_alpha.size());

        auto* d_out_ref = static_cast<float*>(scratch_arena.suballoc(h_z.size() * sizeof(float)));
        auto* d_out_ch = static_cast<float*>(scratch_arena.suballoc(h_z.size() * sizeof(float)));

        // Reference: Exact T=1 step-by-step recurrence over 4096 tokens
        CHECK_HIP(gdn_reset_state_gpu(gdn_st_a));
        CHECK_HIP(gdn_step_by_step_ref_gpu(
            kT4K, gdn_w0, gdn_st_a, d_qkv, d_z, d_beta, d_alpha, d_out_ref));
        CHECK_HIP(hipDeviceSynchronize());

        constexpr std::size_t kSnapFloats = static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim;
        constexpr std::size_t kRingFloats = kGdnConvHistoryRingSlots * kGdnConvChannels;
        std::vector<float> h_out_ref(h_z.size());
        std::vector<float> h_s4096_ref(kSnapFloats);
        std::vector<float> h_s4095_ref(kSnapFloats);
        std::vector<float> h_ring_ref(kRingFloats);

        CHECK_HIP(hipMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_s4096_ref.data(), gdn_st_a.d_ssm_state_slots, kSnapFloats * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_s4095_ref.data(), gdn_st_a.d_ssm_state_slots + kSnapFloats, kSnapFloats * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_ring_ref.data(), gdn_st_a.d_conv_ring6, kRingFloats * sizeof(float), hipMemcpyDeviceToHost));

        // Test both 1024 x 4 streaming AND unaligned tail 1024+1024+1024+959+65 (cross-WY-chunk rollback!)
        const std::vector<std::pair<const char*, std::vector<uint32_t>>> schedules = {
            {"T=4096 (1024x4)", {1024U, 1024U, 1024U, 1024U}},
            {"T=4096 (unaligned+65)", {1024U, 1024U, 1024U, 959U, 65U}},
        };

        for (const auto& sched : schedules) {
            CHECK_HIP(gdn_reset_state_gpu(gdn_st_b));
            uint32_t pos = 0;
            for (uint32_t clen : sched.second) {
                CHECK_HIP(gdn_prefill_chunk64_gpu(
                    pos, clen, gdn_w0, gdn_st_b, gdn_ws,
                    d_out_ch + static_cast<std::size_t>(pos) * kGdnInnerWidth,
                    nullptr, nullptr, nullptr,
                    d_qkv + static_cast<std::size_t>(pos) * kGdnConvChannels,
                    d_z + static_cast<std::size_t>(pos) * kGdnInnerWidth,
                    d_beta + static_cast<std::size_t>(pos) * kGdnHeadsV,
                    d_alpha + static_cast<std::size_t>(pos) * kGdnHeadsV));
                pos += clen;
            }
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> h_out_c(h_z.size());
            std::vector<float> h_s4096_c(kSnapFloats);
            std::vector<float> h_s4095_c(kSnapFloats);
            std::vector<float> h_ring_c(kRingFloats);
            CHECK_HIP(hipMemcpy(h_out_c.data(), d_out_ch, h_out_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_s4096_c.data(), gdn_st_b.d_ssm_state_slots, kSnapFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_s4095_c.data(), gdn_st_b.d_ssm_state_slots + kSnapFloats, kSnapFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_ring_c.data(), gdn_st_b.d_conv_ring6, kRingFloats * sizeof(float), hipMemcpyDeviceToHost));

            const std::string pfx = sched.first;
            check_gate(all_ok, (pfx + " final_output vs T=1").c_str(),
                       compute_diff(h_out_ref.data(), h_out_c.data(), h_out_c.size()), 2.0e-4);
            check_gate(all_ok, (pfx + " S_4096 (slot 0) vs T=1").c_str(),
                       compute_diff(h_s4096_ref.data(), h_s4096_c.data(), kSnapFloats), 2.0e-4);
            check_gate(all_ok, (pfx + " S_4095 (rollback slot 1)").c_str(),
                       compute_diff(h_s4095_ref.data(), h_s4095_c.data(), kSnapFloats), 2.0e-4);
            check_gate(all_ok, (pfx + " conv_ring6 [6,8192]").c_str(),
                       compute_diff(h_ring_ref.data(), h_ring_c.data(), kRingFloats), 1.0e-7);
        }
    }

    // ========================================================================
    // GATE 2B: Single-Layer chunk = 1024 Latency Benchmark (4K & 32K Context)
    // ========================================================================
    std::printf("\n--- [Gate 2B] Single-Layer chunk = 1024 Latency & 40-Layer Throughput Estimate ---\n");
    {
        scratch_arena.reset_cursor();
        constexpr uint32_t kC = 1024U;
        auto* d_qkv_gate_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kGdnQkvGateWidth * sizeof(float)));
        auto* d_ba_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kGdnBetaAlphaWidth * sizeof(float)));
        auto* d_gdn_out_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kGdnInnerWidth * sizeof(float)));

        auto* d_qg_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kAttnQGateWidth * sizeof(float)));
        auto* d_k_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kAttnKVWidth * sizeof(float)));
        auto* d_v_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kAttnKVWidth * sizeof(float)));
        auto* d_ik_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kIndexerDim * sizeof(float)));
        auto* d_iq_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kIndexerHeadsQ * kIndexerDim * sizeof(float)));
        auto* d_qsa_out_b = static_cast<float*>(scratch_arena.suballoc(static_cast<std::size_t>(kC) * kAttnOutWidth * sizeof(float)));

        CHECK_HIP(hipMemset(d_qkv_gate_b, 0, static_cast<std::size_t>(kC) * kGdnQkvGateWidth * sizeof(float)));
        CHECK_HIP(hipMemset(d_ba_b, 0, static_cast<std::size_t>(kC) * kGdnBetaAlphaWidth * sizeof(float)));
        CHECK_HIP(hipMemset(d_qg_b, 0, static_cast<std::size_t>(kC) * kAttnQGateWidth * sizeof(float)));
        CHECK_HIP(hipMemset(d_k_b, 0, static_cast<std::size_t>(kC) * kAttnKVWidth * sizeof(float)));
        CHECK_HIP(hipMemset(d_v_b, 0, static_cast<std::size_t>(kC) * kAttnKVWidth * sizeof(float)));
        CHECK_HIP(hipMemset(d_ik_b, 0, static_cast<std::size_t>(kC) * kIndexerDim * sizeof(float)));
        CHECK_HIP(hipMemset(d_iq_b, 0, static_cast<std::size_t>(kC) * kIndexerHeadsQ * kIndexerDim * sizeof(float)));
        CHECK_HIP(hipMemset(qsa_kv.d_k_f16, 0, static_cast<std::size_t>(kMaxBenchCtx) * kAttnKVWidth * sizeof(fp16_t)));
        CHECK_HIP(hipMemset(qsa_kv.d_v_f16, 0, static_cast<std::size_t>(kMaxBenchCtx) * kAttnKVWidth * sizeof(fp16_t)));
        CHECK_HIP(hipMemset(qsa_kv.d_idx_k_raw_f16, 0, static_cast<std::size_t>(kMaxBenchCtx) * kIndexerDim * sizeof(fp16_t)));
        CHECK_HIP(hipMemset(qsa_kv.d_idx_k_pool_f16, 0, static_cast<std::size_t>(kMaxBenchCtx / 4U) * kIndexerDim * sizeof(fp16_t)));
        CHECK_HIP(hipMemset(qsa_kv.d_cell_pos_4d, 0, static_cast<std::size_t>(kMaxBenchCtx) * 4U * sizeof(int32_t)));
        CHECK_HIP(gdn_reset_state_gpu(gdn_st_a));
        CHECK_HIP(hipDeviceSynchronize());

        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_HIP(hipEventCreate(&ev0));
        CHECK_HIP(hipEventCreate(&ev1));

        auto bench_ms = [&](auto fn, int warmup = 8, int reps = 32) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<double> samples;
            samples.reserve(static_cast<std::size_t>(reps));
            for (int i = 0; i < reps; ++i) {
                CHECK_HIP(hipEventRecord(ev0));
                fn();
                CHECK_HIP(hipEventRecord(ev1));
                CHECK_HIP(hipEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
                samples.push_back(static_cast<double>(ms));
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        const double gdn_1024_ms = bench_ms([&]() {
            CHECK_HIP(gdn_prefill_chunk64_gpu(
                0U, kC, gdn_w0, gdn_st_a, gdn_ws, d_gdn_out_b,
                nullptr, d_qkv_gate_b, d_ba_b));
        });

        const double qsa_0_4k_avg_ms = bench_ms([&]() {
            for (uint32_t p0 = 0U; p0 < 4096U; p0 += kC) {
                CHECK_HIP(qsa_prefill_fa2_gpu(
                    p0, kC, qsa_w3, qsa_kv, qsa_ws, d_qsa_out_b,
                    nullptr, d_qg_b, d_k_b, d_v_b, d_ik_b, d_iq_b));
            }
        }, 4, 16) / 4.0;

        const double qsa_4k_tail_ms = bench_ms([&]() {
            CHECK_HIP(qsa_prefill_fa2_gpu(
                3072U, kC, qsa_w3, qsa_kv, qsa_ws, d_qsa_out_b,
                nullptr, d_qg_b, d_k_b, d_v_b, d_ik_b, d_iq_b));
        });

        const double qsa_32k_ms = bench_ms([&]() {
            CHECK_HIP(qsa_prefill_fa2_gpu(
                31744U, kC, qsa_w3, qsa_kv, qsa_ws, d_qsa_out_b,
                nullptr, d_qg_b, d_k_b, d_v_b, d_ik_b, d_iq_b));
        });

        CHECK_HIP(hipEventDestroy(ev0));
        CHECK_HIP(hipEventDestroy(ev1));

        const double attn_40l_0_4k_ms = 30.0 * gdn_1024_ms + 10.0 * qsa_0_4k_avg_ms;
        const double attn_40l_4k_tail_ms = 30.0 * gdn_1024_ms + 10.0 * qsa_4k_tail_ms;
        const double attn_40l_32k_ms = 30.0 * gdn_1024_ms + 10.0 * qsa_32k_ms;
        std::printf("  [BENCH] GDN WY Chunk-64 (chunk=1024):           %.3f ms / layer\n", gdn_1024_ms);
        std::printf("  [BENCH] QSA Wave32 FA-2 (pos=0..4096 avg/1K):   %.3f ms / layer\n", qsa_0_4k_avg_ms);
        std::printf("  [BENCH] QSA Wave32 FA-2 (pos=3072..4096):       %.3f ms / layer\n", qsa_4k_tail_ms);
        std::printf("  [BENCH] QSA Wave32 FA-2 (pos=31744..32768):     %.3f ms / layer\n", qsa_32k_ms);
        std::printf("  [BENCH] 40-Layer Attn+GDN Subtotal (0..4K avg): %.2f ms / 1024 tok (%.0f tok/s ceiling)\n",
                    attn_40l_0_4k_ms, 1024000.0 / attn_40l_0_4k_ms);
        std::printf("  [BENCH] 40-Layer Attn+GDN Subtotal (3K..4K):    %.2f ms / 1024 tok (%.0f tok/s ceiling)\n",
                    attn_40l_4k_tail_ms, 1024000.0 / attn_40l_4k_tail_ms);
        std::printf("  [BENCH] 40-Layer Attn+GDN Subtotal (31K..32K):  %.2f ms / 1024 tok (%.0f tok/s ceiling)\n",
                    attn_40l_32k_ms, 1024000.0 / attn_40l_32k_ms);
    }

    // ========================================================================
    // GATE 3: Hardware Stability Gates (GTT < 64 MiB & VmSwap == 0 kB)
    // ========================================================================
    const GpuSysfsSnapshot gpu_snap = read_gpu_sysfs();
    const HostMemSnapshot mem_snap = read_host_mem();
    const bool gtt_ok = gpu_snap.valid && (gpu_snap.gtt_used_bytes < kGpuGttHardGateBytes);
    const bool swap_ok = (mem_snap.mem_total_kib > 0ULL) && (mem_snap.vm_swap_kib == 0ULL);
    std::printf("\n--- [Gate 3] Memory & Hardware Stability ---\n");
    std::printf("  [%s] GTT Used = %.2f MiB (limit < 64.00 MiB) | VRAM Used = %.1f MiB\n",
                gtt_ok ? "PASS" : "FAIL", gpu_snap.gtt_used_mib(), gpu_snap.vram_used_mib());
    std::printf("  [%s] VmSwap   = %llu kB (limit == 0 kB)\n",
                swap_ok ? "PASS" : "FAIL", static_cast<unsigned long long>(mem_snap.vm_swap_kib));
    all_ok = all_ok && gtt_ok && swap_ok;

    pool.stop();
    std::printf("\n=== M6.2 Prefill Parallel Kernels Overall Verdict: %s ===\n",
                all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
