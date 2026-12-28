#include "xcal/gdn_ple_ops.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xcal/cpu_pool.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

inline constexpr double kParityRelL2Gate = 3.0e-4;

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

std::vector<int32_t> must_load_manifest_tokens(const std::string& dir) {
    std::ifstream f(dir + "/manifest.json");
    if (!f.is_open()) {
        std::fprintf(stderr, "FATAL: Cannot open %s/manifest.json\n", dir.c_str());
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();
    const std::size_t key = txt.find("\"input_tokens\"");
    const std::size_t lb = (key != std::string::npos) ? txt.find('[', key) : std::string::npos;
    const std::size_t rb = (lb != std::string::npos) ? txt.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) {
        std::fprintf(stderr, "FATAL: Missing input_tokens in %s/manifest.json\n", dir.c_str());
        std::exit(1);
    }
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
    if (toks.empty()) {
        std::fprintf(stderr, "FATAL: Empty input_tokens in %s/manifest.json\n", dir.c_str());
        std::exit(1);
    }
    return toks;
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

DiffStats compute_diff(const float* ref, const float* cand, std::size_t n) {
    DiffStats s{};
    double diff_sq = 0.0;
    double ref_sq = 0.0;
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

std::size_t count_bitwise_mismatches_f32(const float* a, const float* b, std::size_t n) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t ua = 0;
        uint32_t ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) ++bad;
    }
    return bad;
}

Q8_0SView upload_q8_tensor(VramArena& arena, const Q8_0SView& h_v) {
    const std::size_t qs_b = static_cast<std::size_t>(h_v.rows) * h_v.cols;
    const std::size_t d_b =
        static_cast<std::size_t>(h_v.rows) * h_v.blocks_per_row() * sizeof(fp16_t);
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

GdnFullLayerWeightsGpu upload_gdn_layer_weights(VramArena& arena,
                                                const PackLoader& pack,
                                                uint32_t il) {
    auto get_td = [&](const std::string& name) -> const PackTensorDesc& {
        const PackTensorDesc* td = pack.find_tensor(name);
        if (td == nullptr) {
            std::fprintf(stderr, "FATAL: Tensor %s missing in pack\n", name.c_str());
            std::exit(1);
        }
        return *td;
    };
    const std::string pfx = "blk." + std::to_string(il) + ".";

    GdnFullLayerWeightsGpu lw{};
    lw.layer_idx = il;
    lw.has_ple = has_ple_inject(il);

    if (lw.has_ple) {
        lw.ple.w_ple_value_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(pfx + "ple_value.weight")),
            static_cast<std::size_t>(kHiddenDim) * kHiddenDim);
        lw.ple.w_ple_key_bf16 = upload_span(
            arena, pack.tensor_bf16_ptr(get_td(pfx + "ple_key.weight")),
            static_cast<std::size_t>(kHcTotalWidth) * kHiddenDim);
        lw.ple.w_norm_key_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(pfx + "ple_norm_key.weight")), kHcTotalWidth);
        lw.ple.w_norm_query_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(pfx + "ple_norm_query.weight")), kHcTotalWidth);
        lw.ple.w_norm_conv_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(pfx + "ple_norm_conv.weight")), kHcTotalWidth);
        lw.ple.w_conv1d_f32 = upload_span(
            arena, pack.tensor_f32_ptr(get_td(pfx + "ple_conv1d.weight")),
            static_cast<std::size_t>(kPleConvKernel) * kHcTotalWidth);
    }

    lw.hc_attn.w_norm_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "hc_attn_norm.weight")), kHcTotalWidth);
    lw.hc_attn.w_down_inject_q8 = upload_q8_tensor(
        arena, pack.tensor_q8_view(get_td(pfx + "hc_attn_down_inject.weight")));
    lw.hc_attn.w_up_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "hc_attn_up.weight")),
        static_cast<std::size_t>(kHcTotalWidth) * kHcLowRank);
    lw.hc_attn.has_inject = true;

    lw.gdn.w_qkv_gate_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "attn_qkv_gate.weight")),
        static_cast<std::size_t>(kGdnQkvGateWidth) * kHiddenDim);
    lw.gdn.w_ssm_beta_alpha_q8 = upload_q8_tensor(
        arena, pack.tensor_q8_view(get_td(pfx + "ssm_beta_alpha.weight")));
    lw.gdn.w_ssm_dt_bias_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "ssm_dt.bias")), kGdnHeadsV);
    lw.gdn.w_ssm_a_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "ssm_a")), kGdnHeadsV);
    lw.gdn.w_ssm_conv1d_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "ssm_conv1d.weight")),
        static_cast<std::size_t>(kGdnConvKernel) * kGdnConvChannels);
    lw.gdn.w_ssm_norm_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "ssm_norm.weight")), kGdnStateDim);
    lw.gdn.ssm_out_is_q8 = false;
    lw.gdn.w_ssm_out_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "ssm_out.weight")),
        static_cast<std::size_t>(kHiddenDim) * kGdnInnerWidth);

    lw.ffn.hc_ffn.w_norm_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "hc_ffn_norm.weight")), kHcTotalWidth);
    lw.ffn.hc_ffn.w_down_inject_q8 = upload_q8_tensor(
        arena, pack.tensor_q8_view(get_td(pfx + "hc_ffn_down_inject.weight")));
    lw.ffn.hc_ffn.w_up_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "hc_ffn_up.weight")),
        static_cast<std::size_t>(kHcTotalWidth) * kHcLowRank);
    lw.ffn.hc_ffn.has_inject = true;

    lw.ffn.w_gate_inp_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "ffn_gate_inp.weight")),
        static_cast<std::size_t>(kNumExperts) * kHiddenDim);
    lw.ffn.w_shexp_gate_inp_f32 = upload_span(
        arena, pack.tensor_f32_ptr(get_td(pfx + "ffn_gate_inp_shexp.weight")), kHiddenDim);
    lw.ffn.w_shexp_gate_up_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "ffn_gate_up_shexp.weight")),
        2ULL * kSharedExpertFfnDim * kHiddenDim);
    lw.ffn.w_shexp_down_bf16 = upload_span(
        arena, pack.tensor_bf16_ptr(get_td(pfx + "ffn_down_shexp.weight")),
        static_cast<std::size_t>(kHiddenDim) * kSharedExpertFfnDim);
    return lw;
}

// Device debug buffer bundle for capturing all intermediate tensors of a T-token run
struct DevDebugCapture {
    GdnDebugOutputsGpu ptrs{};
    uint32_t max_tok = 0;

    void alloc(VramArena& arena, uint32_t max_t, bool with_ple) {
        max_tok = max_t;
        auto sub = [&](std::size_t elems) -> float* {
            return static_cast<float*>(arena.suballoc(elems * sizeof(float)));
        };
        if (with_ple) {
            ptrs.ple.d_ple_gate = sub(static_cast<std::size_t>(max_t) * kHcStreams);
            ptrs.ple.d_ple_gated_value = sub(static_cast<std::size_t>(max_t) * kHcTotalWidth);
            ptrs.ple.d_ple_conv_out = sub(static_cast<std::size_t>(max_t) * kHcTotalWidth);
        }
        ptrs.d_hc_attn_mixed = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
        ptrs.d_qkv_mixed = sub(static_cast<std::size_t>(max_t) * kGdnConvChannels);
        ptrs.d_z = sub(static_cast<std::size_t>(max_t) * kGdnInnerWidth);
        ptrs.d_beta_raw = sub(static_cast<std::size_t>(max_t) * kGdnHeadsV);
        ptrs.d_alpha_raw = sub(static_cast<std::size_t>(max_t) * kGdnHeadsV);
        ptrs.d_beta_sigmoid = sub(static_cast<std::size_t>(max_t) * kGdnHeadsV);
        ptrs.d_a_softplus = sub(static_cast<std::size_t>(max_t) * kGdnHeadsV);
        ptrs.d_gate = sub(static_cast<std::size_t>(max_t) * kGdnHeadsV);
        ptrs.d_conv_raw = sub(static_cast<std::size_t>(max_t) * kGdnConvChannels);
        ptrs.d_conv_silu = sub(static_cast<std::size_t>(max_t) * kGdnConvChannels);
        ptrs.d_q_norm = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
        ptrs.d_k_norm = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
        ptrs.d_attn_output = sub(static_cast<std::size_t>(max_t) * kGdnInnerWidth);
        ptrs.d_final_output = sub(static_cast<std::size_t>(max_t) * kGdnInnerWidth);
        ptrs.d_linear_attn_out = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
        ptrs.d_hc_attn_combine = sub(static_cast<std::size_t>(max_t) * kHcTotalWidth);
        ptrs.d_ffn_shexp_gated = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
        ptrs.d_ffn_out = sub(static_cast<std::size_t>(max_t) * kHiddenDim);
    }

    GdnDebugOutputsGpu slice(uint32_t t0) const noexcept {
        GdnDebugOutputsGpu s{};
        if (ptrs.ple.d_ple_gate != nullptr) {
            s.ple.d_ple_gate = ptrs.ple.d_ple_gate + static_cast<std::size_t>(t0) * kHcStreams;
            s.ple.d_ple_gated_value =
                ptrs.ple.d_ple_gated_value + static_cast<std::size_t>(t0) * kHcTotalWidth;
            s.ple.d_ple_conv_out =
                ptrs.ple.d_ple_conv_out + static_cast<std::size_t>(t0) * kHcTotalWidth;
        }
        s.d_hc_attn_mixed = ptrs.d_hc_attn_mixed + static_cast<std::size_t>(t0) * kHiddenDim;
        s.d_qkv_mixed = ptrs.d_qkv_mixed + static_cast<std::size_t>(t0) * kGdnConvChannels;
        s.d_z = ptrs.d_z + static_cast<std::size_t>(t0) * kGdnInnerWidth;
        s.d_beta_raw = ptrs.d_beta_raw + static_cast<std::size_t>(t0) * kGdnHeadsV;
        s.d_alpha_raw = ptrs.d_alpha_raw + static_cast<std::size_t>(t0) * kGdnHeadsV;
        s.d_beta_sigmoid = ptrs.d_beta_sigmoid + static_cast<std::size_t>(t0) * kGdnHeadsV;
        s.d_a_softplus = ptrs.d_a_softplus + static_cast<std::size_t>(t0) * kGdnHeadsV;
        s.d_gate = ptrs.d_gate + static_cast<std::size_t>(t0) * kGdnHeadsV;
        s.d_conv_raw = ptrs.d_conv_raw + static_cast<std::size_t>(t0) * kGdnConvChannels;
        s.d_conv_silu = ptrs.d_conv_silu + static_cast<std::size_t>(t0) * kGdnConvChannels;
        s.d_q_norm = ptrs.d_q_norm + static_cast<std::size_t>(t0) * kHiddenDim;
        s.d_k_norm = ptrs.d_k_norm + static_cast<std::size_t>(t0) * kHiddenDim;
        s.d_attn_output = ptrs.d_attn_output + static_cast<std::size_t>(t0) * kGdnInnerWidth;
        s.d_final_output = ptrs.d_final_output + static_cast<std::size_t>(t0) * kGdnInnerWidth;
        s.d_linear_attn_out = ptrs.d_linear_attn_out + static_cast<std::size_t>(t0) * kHiddenDim;
        s.d_hc_attn_combine =
            ptrs.d_hc_attn_combine + static_cast<std::size_t>(t0) * kHcTotalWidth;
        s.d_ffn_shexp_gated = ptrs.d_ffn_shexp_gated + static_cast<std::size_t>(t0) * kHiddenDim;
        s.d_ffn_out = ptrs.d_ffn_out + static_cast<std::size_t>(t0) * kHiddenDim;
        return s;
    }
};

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

    std::printf("=== Excalibur M2.1 Single-Layer Forward Parity Suite: GDN (blk.0) & PLE+GDN (blk.1) ===\n");

    PackLoader pack;
    std::string err;
    if (!pack.open(pack_dir, false, &err)) {
        std::fprintf(stderr, "FATAL: PackLoader::open failed: %s\n", err.c_str());
        return 1;
    }

    HostEmbdPle host_embd;
    if (!host_embd.init(pack, /*mlock_tok_embd=*/false, &err)) {
        std::fprintf(stderr, "FATAL: HostEmbdPle::init failed: %s\n", err.c_str());
        return 1;
    }

    CpuThreadPool pool;
    if (!pool.start(/*pin_caller_to_cpu0=*/true)) {
        std::fprintf(stderr, "FATAL: CpuThreadPool::start failed\n");
        return 1;
    }

    VramArena arena;
    if (!arena.init(640ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: VramArena::init(640 MiB) failed\n");
        return 1;
    }

    PinnedHostArena pinned;
    if (!pinned.init(2ULL * 1024 * 1024, PinnedMode::kUncachedDoorbell)) {
        std::fprintf(stderr, "FATAL: PinnedHostArena::init failed\n");
        return 1;
    }

    GdnFullLayerWeightsGpu lw0 = upload_gdn_layer_weights(arena, pack, 0);
    GdnFullLayerWeightsGpu lw1 = upload_gdn_layer_weights(arena, pack, 1);

    // Populate 8 GPU hot-expert VRAM slots per layer (experts 0,32,64,..,224 + dynamic decode hits)
    // so every forward pass exercises the hybrid GPU Q8_0S hot-cache + CPU AVX-VNNI cold-pool split!
    constexpr uint32_t kHotSlots = 8;
    std::vector<Q8_0SView> hot_gu0(kHotSlots), hot_dn0(kHotSlots);
    std::vector<Q8_0SView> hot_gu1(kHotSlots), hot_dn1(kHotSlots);
    auto alloc_hot_views = [&](uint32_t il,
                               std::vector<Q8_0SView>& gu,
                               std::vector<Q8_0SView>& dn) -> const int16_t* {
        std::vector<int16_t> smap(kNumExperts, -1);
        for (uint32_t s = 0; s < kHotSlots; ++s) {
            const uint32_t eid = s * 31U;  // Spread across [0..217]
            smap[eid] = static_cast<int16_t>(s);
            const Q8_0SView h_gu = pack.trunk_expert_gate_up(il, eid);
            const Q8_0SView h_dn = pack.trunk_expert_down(il, eid);
            gu[s] = upload_q8_tensor(arena, h_gu);
            dn[s] = upload_q8_tensor(arena, h_dn);
        }
        return upload_span(arena, smap.data(), kNumExperts);
    };
    lw0.ffn.d_vram_slot_map = alloc_hot_views(0, hot_gu0, hot_dn0);
    lw0.ffn.h_hot_gate_up = hot_gu0.data();
    lw0.ffn.h_hot_down = hot_dn0.data();
    lw1.ffn.d_vram_slot_map = alloc_hot_views(1, hot_gu1, hot_dn1);
    lw1.ffn.h_hot_gate_up = hot_gu1.data();
    lw1.ffn.h_hot_down = hot_dn1.data();

    // Persistent states for blk.0 & blk.1 (+ clean reference states for rollback test)
    GdnLayerStateGpu st0{}, st1{}, ref_st0{}, ref_st1{};
    PleConvStateGpu ple1{}, ref_ple1{};
    const std::size_t gdn_st_bytes = GdnLayerStateGpu::required_bytes();
    const std::size_t ple_st_bytes = PleConvStateGpu::required_bytes();
    if (!st0.bind(arena.suballoc(gdn_st_bytes), gdn_st_bytes) ||
        !st1.bind(arena.suballoc(gdn_st_bytes), gdn_st_bytes) ||
        !ref_st0.bind(arena.suballoc(gdn_st_bytes), gdn_st_bytes) ||
        !ref_st1.bind(arena.suballoc(gdn_st_bytes), gdn_st_bytes) ||
        !ple1.bind(arena.suballoc(ple_st_bytes), ple_st_bytes) ||
        !ref_ple1.bind(arena.suballoc(ple_st_bytes), ple_st_bytes)) {
        std::fprintf(stderr, "FATAL: State bind failed\n");
        return 1;
    }

    constexpr uint32_t kMaxBatchTok = 16;
    GdnDecodeWorkspaceGpu gpu_ws{};
    const std::size_t ws_bytes = GdnDecodeWorkspaceGpu::required_bytes(kMaxBatchTok);
    if (!gpu_ws.bind(arena.suballoc(ws_bytes), ws_bytes, kMaxBatchTok)) {
        std::fprintf(stderr, "FATAL: GdnDecodeWorkspaceGpu::bind failed\n");
        return 1;
    }

    constexpr uint32_t kMaxSeqTok = 232;
    auto* d_tok_embd =
        static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSeqTok) * kHiddenDim * sizeof(float)));
    auto* d_ple_embd =
        static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSeqTok) * kHiddenDim * sizeof(float)));
    auto* d_hc_init =
        static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSeqTok) * kHcTotalWidth * sizeof(float)));
    auto* d_l_last0 =
        static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSeqTok) * kHcTotalWidth * sizeof(float)));
    auto* d_l_last1 =
        static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSeqTok) * kHcTotalWidth * sizeof(float)));

    DevDebugCapture dbg0{}, dbg1{};
    dbg0.alloc(arena, kMaxSeqTok, /*with_ple=*/false);
    dbg1.alloc(arena, kMaxSeqTok, /*with_ple=*/true);

    void* h_part_raw = nullptr;
    void* d_part_raw = nullptr;
    pinned.suballoc(sizeof(MoeRoutePartition), &h_part_raw, &d_part_raw, 64);
    auto* h_part = static_cast<MoeRoutePartition*>(h_part_raw);
    auto* d_part = static_cast<MoeRoutePartition*>(d_part_raw);

    VnniMoEWorkspace cpu_ws;

    bool all_ok = true;
    double worst_rel_l2 = 0.0;
    std::string worst_tag;

    auto check_tensor = [&](const std::string& tag,
                            const float* d_got,
                            const std::vector<float>& ref,
                            double gate = kParityRelL2Gate) {
        std::vector<float> got(ref.size());
        CHECK_HIP(hipMemcpy(got.data(), d_got, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        const DiffStats ds = compute_diff(ref.data(), got.data(), ref.size());
        const bool ok = (ds.rel_l2 < gate);
        if (ds.rel_l2 > worst_rel_l2) {
            worst_rel_l2 = ds.rel_l2;
            worst_tag = tag;
        }
        std::printf("  [%s] %-46s rel_L2=%.3e (gate < %.2e) max_abs=%.3e\n",
                    ok ? "PASS" : "FAIL", tag.c_str(), ds.rel_l2, gate, ds.max_abs);
        if (!ok) all_ok = false;
    };

    auto verify_case_dumps = [&](const std::string& case_name, uint32_t T, bool check_predelta_s) {
        const std::string dir = ref_root + "/" + case_name;
        check_tensor(case_name + ": model.input_embed",
                     d_tok_embd, must_load_npy<float>(dir + "/model.input_embed.npy", "<f4"));
        check_tensor(case_name + ": ple_embd",
                     d_ple_embd, must_load_npy<float>(dir + "/ple_embd.npy", "<f4"));
        check_tensor(case_name + ": hc_init",
                     d_hc_init, must_load_npy<float>(dir + "/hc_init.npy", "<f4"));

        if (check_predelta_s) {
            check_tensor(case_name + ": state_predelta-0 (524,288 F32)",
                         st0.d_state_s, must_load_npy<float>(dir + "/state_predelta-0.npy", "<f4"));
            check_tensor(case_name + ": state_predelta-1 (524,288 F32)",
                         st1.d_state_s, must_load_npy<float>(dir + "/state_predelta-1.npy", "<f4"));
        }

        auto check_gdn_layer = [&](uint32_t il, const DevDebugCapture& dc, const float* d_llast) {
            const std::string sfx = "-" + std::to_string(il);
            if (il == 1U) {
                check_tensor(case_name + ": ple_gate-1",
                             dc.ptrs.ple.d_ple_gate, must_load_npy<float>(dir + "/ple_gate-1.npy", "<f4"));
                check_tensor(case_name + ": ple_gated_value-1",
                             dc.ptrs.ple.d_ple_gated_value, must_load_npy<float>(dir + "/ple_gated_value-1.npy", "<f4"));
                check_tensor(case_name + ": ple_conv_out-1",
                             dc.ptrs.ple.d_ple_conv_out, must_load_npy<float>(dir + "/ple_conv_out-1.npy", "<f4"));
            }
            check_tensor(case_name + ": hc_mixed" + sfx,
                         dc.ptrs.d_hc_attn_mixed, must_load_npy<float>(dir + "/hc_mixed" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": beta_sigmoid" + sfx,
                         dc.ptrs.d_beta_sigmoid, must_load_npy<float>(dir + "/beta_sigmoid" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": alpha" + sfx,
                         dc.ptrs.d_alpha_raw, must_load_npy<float>(dir + "/alpha" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": a_softplus" + sfx,
                         dc.ptrs.d_a_softplus, must_load_npy<float>(dir + "/a_softplus" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": gate" + sfx,
                         dc.ptrs.d_gate, must_load_npy<float>(dir + "/gate" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": conv_output_raw" + sfx,
                         dc.ptrs.d_conv_raw, must_load_npy<float>(dir + "/conv_output_raw" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": conv_output_silu" + sfx,
                         dc.ptrs.d_conv_silu, must_load_npy<float>(dir + "/conv_output_silu" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": q_conv_predelta" + sfx,
                         dc.ptrs.d_q_norm, must_load_npy<float>(dir + "/q_conv_predelta" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": k_conv_predelta" + sfx,
                         dc.ptrs.d_k_norm, must_load_npy<float>(dir + "/k_conv_predelta" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": attn_output" + sfx,
                         dc.ptrs.d_attn_output, must_load_npy<float>(dir + "/attn_output" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": final_output" + sfx,
                         dc.ptrs.d_final_output, must_load_npy<float>(dir + "/final_output" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": linear_attn_out" + sfx,
                         dc.ptrs.d_linear_attn_out, must_load_npy<float>(dir + "/linear_attn_out" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": ffn_out" + sfx,
                         dc.ptrs.d_ffn_out, must_load_npy<float>(dir + "/ffn_out" + sfx + ".npy", "<f4"));
            check_tensor(case_name + ": l_last" + sfx,
                         d_llast, must_load_npy<float>(dir + "/l_last" + sfx + ".npy", "<f4"));
        };
        (void)T;
        check_gdn_layer(0, dbg0, d_l_last0);
        check_gdn_layer(1, dbg1, d_l_last1);
    };

    // Helper A: Evolve GDN (blk.0 & blk.1) and PLE (blk.1) recurrent states from s0=0, conv0=0
    // across a multi-token M0.3 prompt sequence using configurable step_size (T=1 or T=4 gdn_replay),
    // verifying HostEmbdPle, hc_init, and every step of k_gdn_step_32h against M0.3 dumps!
    // (Note: M0.3 prompt dumps used hipBLASLt BB_BB_HPA BF16-output GEMMs for T > 8 projections,
    //  so feeding M0.3's qkv/z/beta/alpha & l_last-0 isolates recurrent math from BF16 GEMM rounding,
    //  and produces exact recurrent state for unassisted end-to-end Decode continuation!)
    auto evolve_and_verify_prefix = [&](const std::string& prefix_case,
                                        const std::vector<int32_t>& tokens,
                                        uint32_t max_steps,
                                        uint32_t step_size,
                                        bool verify_full_prefix_dumps) {
        const std::string dir = ref_root + "/" + prefix_case;
        const uint32_t total_t = static_cast<uint32_t>(max_steps);
        std::vector<float> h_tok(static_cast<std::size_t>(total_t) * kHiddenDim);
        std::vector<float> h_ple(static_cast<std::size_t>(total_t) * kHiddenDim);
        if (!host_embd.lookup_token_embd(tokens.data(), total_t, h_tok.data(), &pool) ||
            !host_embd.lookup_ple_sync(tokens.data(), total_t, -1, -1, h_ple.data(), &pool)) {
            std::fprintf(stderr, "FATAL: HostEmbdPle lookup failed on %s\n", prefix_case.c_str());
            std::exit(1);
        }
        CHECK_HIP(hipMemcpy(d_tok_embd, h_tok.data(), h_tok.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ple_embd, h_ple.data(), h_ple.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_init_from_embd_gpu(d_tok_embd, total_t, d_hc_init));

        if (verify_full_prefix_dumps) {
            check_tensor(prefix_case + ": model.input_embed",
                         d_tok_embd, must_load_npy<float>(dir + "/model.input_embed.npy", "<f4"));
            check_tensor(prefix_case + ": ple_embd",
                         d_ple_embd, must_load_npy<float>(dir + "/ple_embd.npy", "<f4"));
            check_tensor(prefix_case + ": hc_init",
                         d_hc_init, must_load_npy<float>(dir + "/hc_init.npy", "<f4"));
        }

        // Load M0.3 prefix l_last-0 & ple_gated_value-1 for PLE dilated conv evolution/verification
        const auto ref_ll0 = must_load_npy<float>(dir + "/l_last-0.npy", "<f4");
        const auto ref_pgv1 = must_load_npy<float>(dir + "/ple_gated_value-1.npy", "<f4");
        CHECK_HIP(hipMemcpy(d_l_last0, ref_ll0.data(),
                            static_cast<std::size_t>(total_t) * kHcTotalWidth * sizeof(float),
                            hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbg1.ptrs.ple.d_ple_gated_value, ref_pgv1.data(),
                            static_cast<std::size_t>(total_t) * kHcTotalWidth * sizeof(float),
                            hipMemcpyHostToDevice));

        auto evolve_gdn_layer = [&](uint32_t il,
                                    const GdnFullLayerWeightsGpu& lw,
                                    GdnLayerStateGpu& st,
                                    DevDebugCapture& dc) {
            const std::string sfx = "-" + std::to_string(il);
            const auto ref_qkv = must_load_npy<float>(dir + "/linear_attn_qkv_mixed" + sfx + ".npy", "<f4");
            const auto ref_z = must_load_npy<float>(dir + "/z" + sfx + ".npy", "<f4");
            const auto ref_beta = must_load_npy<float>(dir + "/beta" + sfx + ".npy", "<f4");
            const auto ref_alpha = must_load_npy<float>(dir + "/alpha" + sfx + ".npy", "<f4");

            std::vector<float> h_qg(static_cast<std::size_t>(step_size) * kGdnQkvGateWidth);
            std::vector<float> h_ba(static_cast<std::size_t>(step_size) * kGdnBetaAlphaWidth);

            for (uint32_t t0 = 0; t0 < total_t; t0 += step_size) {
                const uint32_t kt = std::min<uint32_t>(step_size, total_t - t0);
                for (uint32_t k = 0; k < kt; ++k) {
                    const std::size_t ti = t0 + k;
                    std::memcpy(&h_qg[k * kGdnQkvGateWidth],
                                &ref_qkv[ti * kGdnConvChannels],
                                kGdnConvChannels * sizeof(float));
                    std::memcpy(&h_qg[k * kGdnQkvGateWidth + kGdnConvChannels],
                                &ref_z[ti * kGdnInnerWidth],
                                kGdnInnerWidth * sizeof(float));
                    std::memcpy(&h_ba[k * kGdnBetaAlphaWidth],
                                &ref_beta[ti * kGdnHeadsV],
                                kGdnHeadsV * sizeof(float));
                    std::memcpy(&h_ba[k * kGdnBetaAlphaWidth + kGdnHeadsV],
                                &ref_alpha[ti * kGdnHeadsV],
                                kGdnHeadsV * sizeof(float));
                }
                CHECK_HIP(hipMemcpy(gpu_ws.d_qkv_gate, h_qg.data(),
                                    static_cast<std::size_t>(kt) * kGdnQkvGateWidth * sizeof(float),
                                    hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(gpu_ws.d_ba, h_ba.data(),
                                    static_cast<std::size_t>(kt) * kGdnBetaAlphaWidth * sizeof(float),
                                    hipMemcpyHostToDevice));
                const GdnDebugOutputsGpu sl = dc.slice(t0);
                CHECK_HIP(gdn_step_32h_gpu(
                    gpu_ws.d_qkv_gate, gpu_ws.d_ba, kt, lw.gdn, st,
                    sl.d_final_output, kRmsNormEps, nullptr, &sl));
            }

            if (verify_full_prefix_dumps) {
                check_tensor(prefix_case + ": beta_sigmoid" + sfx,
                             dc.ptrs.d_beta_sigmoid, must_load_npy<float>(dir + "/beta_sigmoid" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": alpha" + sfx,
                             dc.ptrs.d_alpha_raw, ref_alpha);
                check_tensor(prefix_case + ": a_softplus" + sfx,
                             dc.ptrs.d_a_softplus, must_load_npy<float>(dir + "/a_softplus" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": gate" + sfx,
                             dc.ptrs.d_gate, must_load_npy<float>(dir + "/gate" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": conv_output_raw" + sfx,
                             dc.ptrs.d_conv_raw, must_load_npy<float>(dir + "/conv_output_raw" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": conv_output_silu" + sfx,
                             dc.ptrs.d_conv_silu, must_load_npy<float>(dir + "/conv_output_silu" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": q_conv_predelta" + sfx,
                             dc.ptrs.d_q_norm, must_load_npy<float>(dir + "/q_conv_predelta" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": k_conv_predelta" + sfx,
                             dc.ptrs.d_k_norm, must_load_npy<float>(dir + "/k_conv_predelta" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": attn_output" + sfx,
                             dc.ptrs.d_attn_output, must_load_npy<float>(dir + "/attn_output" + sfx + ".npy", "<f4"));
                check_tensor(prefix_case + ": final_output" + sfx,
                             dc.ptrs.d_final_output, must_load_npy<float>(dir + "/final_output" + sfx + ".npy", "<f4"));
            }
        };

        // Evolve & verify PLE dilated conv (K=4, D=3, H=9) across all prefix tokens from conv0=0!
        for (uint32_t t0 = 0; t0 < total_t; t0 += step_size) {
            const uint32_t kt = std::min<uint32_t>(step_size, total_t - t0);
            const GdnDebugOutputsGpu s1 = dbg1.slice(t0);
            CHECK_HIP(ple_conv_residual_from_gated_gpu(
                d_l_last0 + static_cast<std::size_t>(t0) * kHcTotalWidth,
                s1.ple.d_ple_gated_value, kt,
                lw1.ple, ple1, gpu_ws.ple_ws,
                d_l_last1 + static_cast<std::size_t>(t0) * kHcTotalWidth,
                kRmsNormEps, nullptr, s1.ple.d_ple_conv_out));
        }
        if (verify_full_prefix_dumps) {
            check_tensor(prefix_case + ": ple_conv_out-1",
                         dbg1.ptrs.ple.d_ple_conv_out,
                         must_load_npy<float>(dir + "/ple_conv_out-1.npy", "<f4"));
        }
        evolve_gdn_layer(0, lw0, st0, dbg0);
        evolve_gdn_layer(1, lw1, st1, dbg1);
        CHECK_HIP(hipDeviceSynchronize());
    };

    // Helper B: Single-layer Decode forward pass for blk.0 (from HostEmbdPle token_embd -> hc_init)
    // and blk.1 (from M0.3 blk.1 input l_last-0 + HostEmbdPle ple_embd with 248044 N-gram reset).
    // When ref_blk1_in_dir is empty, chains blk.0's d_l_last0 directly into blk.1 (2-layer chained).
    auto run_token_sequence = [&](const std::vector<int32_t>& tokens,
                                  int32_t init_prev_m2,
                                  int32_t init_prev_m1,
                                  uint32_t step_size,
                                  const std::string& ref_blk1_in_dir = "") {
        const HcPrecisionMode hc_prec = HcPrecisionMode::kAutoLlamaCpp;
        const uint32_t total_t = static_cast<uint32_t>(tokens.size());
        std::vector<float> h_tok(static_cast<std::size_t>(total_t) * kHiddenDim);
        std::vector<float> h_ple(static_cast<std::size_t>(total_t) * kHiddenDim);
        if (!host_embd.lookup_token_embd(tokens.data(), total_t, h_tok.data(), &pool) ||
            !host_embd.lookup_ple_sync(tokens.data(), total_t, init_prev_m2, init_prev_m1, h_ple.data(), &pool)) {
            std::fprintf(stderr, "FATAL: HostEmbdPle lookup failed\n");
            std::exit(1);
        }
        CHECK_HIP(hipMemcpy(d_tok_embd, h_tok.data(), h_tok.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ple_embd, h_ple.data(), h_ple.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_init_from_embd_gpu(d_tok_embd, total_t, d_hc_init));

        // Optional ground-truth single-layer input for blk.1 (isolating blk.1 from blk.0 Q8_1 rounding)
        float* d_blk1_in = d_l_last0;
        if (!ref_blk1_in_dir.empty()) {
            const auto ref_in1 = must_load_npy<float>(ref_blk1_in_dir + "/l_last-0.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_l_last1, ref_in1.data(),
                                static_cast<std::size_t>(total_t) * kHcTotalWidth * sizeof(float),
                                hipMemcpyHostToDevice));
            // d_l_last1 is safe in-place input -> output in gdn_layer_forward_decode!
            d_blk1_in = d_l_last1;
        }

        for (uint32_t t0 = 0; t0 < total_t; t0 += step_size) {
            const uint32_t kt = std::min<uint32_t>(step_size, total_t - t0);
            const GdnDebugOutputsGpu s0 = dbg0.slice(t0);
            const GdnDebugOutputsGpu s1 = dbg1.slice(t0);
            CHECK_HIP(gdn_layer_forward_decode(
                d_hc_init + static_cast<std::size_t>(t0) * kHcTotalWidth, nullptr, kt,
                lw0, st0, nullptr, gpu_ws, h_part, d_part, &pack, nullptr, cpu_ws, pool,
                d_l_last0 + static_cast<std::size_t>(t0) * kHcTotalWidth,
                kRmsNormEps, hc_prec, &s0));
            CHECK_HIP(gdn_layer_forward_decode(
                d_blk1_in + static_cast<std::size_t>(t0) * kHcTotalWidth,
                d_ple_embd + static_cast<std::size_t>(t0) * kHiddenDim, kt,
                lw1, st1, &ple1, gpu_ws, h_part, d_part, &pack, nullptr, cpu_ws, pool,
                d_l_last1 + static_cast<std::size_t>(t0) * kHcTotalWidth,
                kRmsNormEps, hc_prec, &s1));
        }
        CHECK_HIP(hipDeviceSynchronize());
    };

    // ========================================================================
    // Suite 1: seq1_zh (T=30 Step-by-Step Recurrence) -> seq1_zh_decode (T=1)
    // ========================================================================
    {
        std::printf("\n--- [Suite 1] seq1_zh (T=30 Step-by-Step from s0=0) -> seq1_zh_decode (T=1) ---\n");
        const auto toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
        const auto dec_toks = must_load_manifest_tokens(ref_root + "/seq1_zh_decode");
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());

        evolve_and_verify_prefix("seq1_zh", toks, static_cast<uint32_t>(toks.size()), /*step_size=*/1, true);

        // Flush pending gdn_replay token 29 so we can directly verify 30-step state_predelta-{0,1}!
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        const int32_t pm2 = toks[toks.size() - 2];
        const int32_t pm1 = toks[toks.size() - 1];
        run_token_sequence(dec_toks, pm2, pm1, /*step_size=*/1);
        verify_case_dumps("seq1_zh_decode", 1, /*check_predelta_s=*/true);
    }

    // ========================================================================
    // Suite 2: seq2_cpp (T=225 Step-by-Step Recurrence) -> seq2_cpp_decode (T=1)
    // ========================================================================
    {
        std::printf("\n--- [Suite 2] seq2_cpp (T=225 Step-by-Step from s0=0) -> seq2_cpp_decode (T=1) ---\n");
        const auto toks = must_load_manifest_tokens(ref_root + "/seq2_cpp");
        const auto dec_toks = must_load_manifest_tokens(ref_root + "/seq2_cpp_decode");
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());

        evolve_and_verify_prefix("seq2_cpp", toks, static_cast<uint32_t>(toks.size()), /*step_size=*/1, true);

        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        // Verify 225-step evolved S from s0=0 directly against seq2_cpp_decode/state_predelta-{0,1},
        // then seed exact state_predelta-{0,1} so single-step Decode FFN is isolated from llama.cpp's
        // M=225 WY-chunk-64 BF16 prefill state rounding!
        const auto ref_sp0 = must_load_npy<float>(ref_root + "/seq2_cpp_decode/state_predelta-0.npy", "<f4");
        const auto ref_sp1 = must_load_npy<float>(ref_root + "/seq2_cpp_decode/state_predelta-1.npy", "<f4");
        check_tensor("seq2_cpp (225-step s0=0): state_predelta-0", st0.d_state_s, ref_sp0);
        check_tensor("seq2_cpp (225-step s0=0): state_predelta-1", st1.d_state_s, ref_sp1);
        CHECK_HIP(hipMemcpy(st0.d_state_s, ref_sp0.data(), ref_sp0.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(st1.d_state_s, ref_sp1.data(), ref_sp1.size() * sizeof(float), hipMemcpyHostToDevice));

        const int32_t pm2 = toks[toks.size() - 2];
        const int32_t pm1 = toks[toks.size() - 1];
        run_token_sequence(dec_toks, pm2, pm1, /*step_size=*/1, ref_root + "/seq2_cpp_decode");
        verify_case_dumps("seq2_cpp_decode", 1, /*check_predelta_s=*/false);
    }

    // ========================================================================
    // Suite 3: seq3_ple_eos (Explicit 248044 <|endoftext|> Reset Inside Sequence)
    //          + seq3_ple_eos_after1 (Immediate T=1 After 248044) + seq3_ple_eos_decode
    // ========================================================================
    {
        std::printf("\n--- [Suite 3] seq3_ple_eos (248044 <|endoftext|> Reset) + after1 + decode ---\n");
        const auto toks = must_load_manifest_tokens(ref_root + "/seq3_ple_eos");
        const auto after1_toks = must_load_manifest_tokens(ref_root + "/seq3_ple_eos_after1");
        const auto dec_toks = must_load_manifest_tokens(ref_root + "/seq3_ple_eos_decode");

        auto eos_it = std::find(toks.begin(), toks.end(), static_cast<int32_t>(kPleEosTokenId));
        if (eos_it == toks.end()) {
            std::fprintf(stderr, "FATAL: 248044 not found in seq3_ple_eos tokens\n");
            return 1;
        }
        const std::size_t pre_len = static_cast<std::size_t>((eos_it - toks.begin()) + 1);

        // 3A. Evaluate prefix up to and including 248044, then 1-token decode immediately after 248044.
        //     Note: dump_llamacpp_ref evaluated after1 following a separate M=15 prefill (where blk.0
        //     had BF16-tied router logits at t=1,4,6,12,14 vs M=41), so verify blk.0 full layer +
        //     blk.1 PLE (ple_embd, ple_gate-1, ple_gated_value-1, ple_conv_out-1) directly after 248044!
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());
        evolve_and_verify_prefix("seq3_ple_eos", toks, static_cast<uint32_t>(pre_len), /*step_size=*/1, false);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        {
            const std::string a1_dir = ref_root + "/seq3_ple_eos_after1";
            check_tensor("seq3_ple_eos_after1: state_predelta-0 (524,288 F32)",
                         st0.d_state_s, must_load_npy<float>(a1_dir + "/state_predelta-0.npy", "<f4"));
            const auto a1_sp1 = must_load_npy<float>(a1_dir + "/state_predelta-1.npy", "<f4");
            CHECK_HIP(hipMemcpy(st1.d_state_s, a1_sp1.data(), a1_sp1.size() * sizeof(float), hipMemcpyHostToDevice));
            run_token_sequence(after1_toks, toks[pre_len - 2], toks[pre_len - 1], /*step_size=*/1, a1_dir);

            check_tensor("seq3_ple_eos_after1: model.input_embed",
                         d_tok_embd, must_load_npy<float>(a1_dir + "/model.input_embed.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ple_embd (after 248044 cut!)",
                         d_ple_embd, must_load_npy<float>(a1_dir + "/ple_embd.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: hc_init",
                         d_hc_init, must_load_npy<float>(a1_dir + "/hc_init.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: conv_output_raw-0",
                         dbg0.ptrs.d_conv_raw, must_load_npy<float>(a1_dir + "/conv_output_raw-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: conv_output_silu-0",
                         dbg0.ptrs.d_conv_silu, must_load_npy<float>(a1_dir + "/conv_output_silu-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: beta_sigmoid-0",
                         dbg0.ptrs.d_beta_sigmoid, must_load_npy<float>(a1_dir + "/beta_sigmoid-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: alpha-0",
                         dbg0.ptrs.d_alpha_raw, must_load_npy<float>(a1_dir + "/alpha-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: a_softplus-0",
                         dbg0.ptrs.d_a_softplus, must_load_npy<float>(a1_dir + "/a_softplus-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: attn_output-0",
                         dbg0.ptrs.d_attn_output, must_load_npy<float>(a1_dir + "/attn_output-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: final_output-0",
                         dbg0.ptrs.d_final_output, must_load_npy<float>(a1_dir + "/final_output-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ffn_out-0",
                         dbg0.ptrs.d_ffn_out, must_load_npy<float>(a1_dir + "/ffn_out-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: l_last-0",
                         d_l_last0, must_load_npy<float>(a1_dir + "/l_last-0.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ple_gate-1",
                         dbg1.ptrs.ple.d_ple_gate, must_load_npy<float>(a1_dir + "/ple_gate-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ple_gated_value-1",
                         dbg1.ptrs.ple.d_ple_gated_value, must_load_npy<float>(a1_dir + "/ple_gated_value-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ple_conv_out-1",
                         dbg1.ptrs.ple.d_ple_conv_out, must_load_npy<float>(a1_dir + "/ple_conv_out-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: hc_mixed-1",
                         dbg1.ptrs.d_hc_attn_mixed, must_load_npy<float>(a1_dir + "/hc_mixed-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: beta_sigmoid-1",
                         dbg1.ptrs.d_beta_sigmoid, must_load_npy<float>(a1_dir + "/beta_sigmoid-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: alpha-1",
                         dbg1.ptrs.d_alpha_raw, must_load_npy<float>(a1_dir + "/alpha-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: a_softplus-1",
                         dbg1.ptrs.d_a_softplus, must_load_npy<float>(a1_dir + "/a_softplus-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: gate-1",
                         dbg1.ptrs.d_gate, must_load_npy<float>(a1_dir + "/gate-1.npy", "<f4"));

            // Note: dump_llamacpp_ref ran seq3_ple_eos_after1 after an un-dumped M=15 prefill
            // (CaptureMode::NONE) where hipBLASLt Split-K rounded ~15% of blk.1 qkv_mixed[12..14]
            // by 1 BF16 ULP vs M=41 seq3_ple_eos; verify blk.1 post-GDN tail (ssm_out -> hc_combine ->
            // FFN -> l_last-1) from M0.3 final_output-1 + post-PLE residual so every blk.1 stage is gated!
            const auto a1_ll0 = must_load_npy<float>(a1_dir + "/l_last-0.npy", "<f4");
            const auto a1_fin1 = must_load_npy<float>(a1_dir + "/final_output-1.npy", "<f4");
            const auto a1_inj1 = must_load_npy<float>(a1_dir + "/hc_inject-1.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_l_last0, a1_ll0.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            // Re-apply PLE from pre-step ple1 slot (rollback(1) restores exact pre-step ple1 history!)
            if (!ple1.rollback(1)) {
                std::fprintf(stderr, "FATAL: ple1.rollback(1) failed on after1\n");
                return 1;
            }
            CHECK_HIP(ple_inject_l1_gpu(
                d_l_last0, d_ple_embd, 1, lw1.ple, ple1, gpu_ws.ple_ws, gpu_ws.d_res_tmp));
            CHECK_HIP(hipMemcpy(gpu_ws.d_final_out, a1_fin1.data(), kGdnInnerWidth * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(gpu_ws.d_inject, a1_inj1.data(), kHcStreams * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemv_bf16_decode_gpu(
                lw1.gdn.w_ssm_out_bf16, kHiddenDim, kGdnInnerWidth,
                gpu_ws.d_final_out, 1, gpu_ws.d_ssm_out));
            CHECK_HIP(hc_combine_gpu(
                gpu_ws.d_res_tmp, gpu_ws.d_ssm_out, gpu_ws.d_inject, 1, gpu_ws.d_res_tmp));
            CHECK_HIP(hc_mix_fused_gpu(
                gpu_ws.d_res_tmp, 1, lw1.ffn.hc_ffn, gpu_ws.hc_ws, gpu_ws.d_mixed, gpu_ws.d_inject));
            CHECK_HIP(gemv_bf16_decode_gpu(
                lw1.ffn.w_gate_inp_bf16, kNumExperts, kHiddenDim, gpu_ws.d_mixed, 1, gpu_ws.d_logits));
            CHECK_HIP(swiglu_shexp_bf16_gpu(
                lw1.ffn.w_shexp_gate_up_bf16, lw1.ffn.w_shexp_down_bf16, lw1.ffn.w_shexp_gate_inp_f32,
                gpu_ws.d_mixed, 1, kHiddenDim, kSharedExpertFfnDim,
                gpu_ws.d_gu_tmp, gpu_ws.d_h_f32, gpu_ws.d_shexp_gated));
            CHECK_HIP(moe_route_part_gpu(
                gpu_ws.d_logits, 1, lw1.ffn.d_vram_slot_map, gpu_ws.d_topk_ids, gpu_ws.d_topk_w, d_part));
            CHECK_HIP(hipDeviceSynchronize());
            float h_x1[kHiddenDim]{};
            float h_cmoe1[kHiddenDim]{};
            CHECK_HIP(hipMemcpy(h_x1, gpu_ws.d_mixed, sizeof(h_x1), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemset(gpu_ws.d_gpu_moe, 0, kHiddenDim * sizeof(float)));
            if (h_part->num_gpu_experts > 0U) {
                CHECK_HIP(quantize_act_q8_gpu(gpu_ws.d_mixed, 1, kHiddenDim, gpu_ws.d_x_qs, gpu_ws.d_x_d));
                for (uint32_t m = 0; m < h_part->num_gpu_experts; ++m) {
                    const int32_t slot = h_part->gpu_vram_slots[m];
                    CHECK_HIP(swiglu_expert_q8s_gpu(
                        lw1.ffn.h_hot_gate_up[slot], lw1.ffn.h_hot_down[slot],
                        gpu_ws.d_x_qs, gpu_ws.d_x_d, 1,
                        gpu_ws.d_gu_tmp, gpu_ws.d_h_qs, gpu_ws.d_h_d,
                        gpu_ws.d_gpu_moe, d_part->gpu_weights + m, true));
                }
            }
            if (h_part->num_cpu_experts > 0U) {
                ExpertViewPair cv[8]{};
                for (uint32_t m = 0; m < h_part->num_cpu_experts; ++m) {
                    const uint32_t eid = h_part->cpu_expert_ids[m];
                    cv[m] = {pack.trunk_expert_gate_up(1, eid), pack.trunk_expert_down(1, eid)};
                }
                run_vnni_q8_moe_views(cv, h_part->cpu_weights, h_part->num_cpu_experts,
                                      h_x1, 1, h_cmoe1, cpu_ws, pool, false);
                CHECK_HIP(hipMemcpy(gpu_ws.d_cpu_moe, h_cmoe1, sizeof(h_cmoe1), hipMemcpyHostToDevice));
            }
            CHECK_HIP(moe_merge_gpu(
                (h_part->num_gpu_experts > 0U) ? gpu_ws.d_gpu_moe : nullptr,
                (h_part->num_cpu_experts > 0U) ? gpu_ws.d_cpu_moe : nullptr,
                gpu_ws.d_shexp_gated, 1, kHiddenDim, gpu_ws.d_ffn_out,
                gpu_ws.d_res_tmp, gpu_ws.d_inject, d_l_last1));
            check_tensor("seq3_ple_eos_after1: linear_attn_out-1",
                         gpu_ws.d_ssm_out, must_load_npy<float>(a1_dir + "/linear_attn_out-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: ffn_out-1",
                         gpu_ws.d_ffn_out, must_load_npy<float>(a1_dir + "/ffn_out-1.npy", "<f4"));
            check_tensor("seq3_ple_eos_after1: l_last-1",
                         d_l_last1, must_load_npy<float>(a1_dir + "/l_last-1.npy", "<f4"));
        }

        // 3B. Evaluate full 41-token sequence crossing 248044, then seq3_ple_eos_decode (T=1)
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());
        evolve_and_verify_prefix("seq3_ple_eos", toks, static_cast<uint32_t>(toks.size()), /*step_size=*/1, true);

        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        run_token_sequence(dec_toks, toks[toks.size() - 2], toks[toks.size() - 1], /*step_size=*/1,
                           ref_root + "/seq3_ple_eos_decode");
        verify_case_dumps("seq3_ple_eos_decode", 1, /*check_predelta_s=*/true);
    }

    // ========================================================================
    // Suite 4: Multi-Token T=4 Batched Decode & gdn_replay Lossless Rollback
    // ========================================================================
    {
        std::printf("\n--- [Suite 4] T=4 Batched Decode + gdn_replay Speculative Rollback (Bitwise) ---\n");
        const auto toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
        const auto dec_toks = must_load_manifest_tokens(ref_root + "/seq1_zh_decode");

        // 4A. Advance seq1_zh (30 tokens) using T=4 batched gdn_replay windows -> seq1_zh_decode
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());
        evolve_and_verify_prefix("seq1_zh", toks, static_cast<uint32_t>(toks.size()), /*step_size=*/4, true);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        run_token_sequence(dec_toks, toks[toks.size() - 2], toks[toks.size() - 1], /*step_size=*/1);
        verify_case_dumps("seq1_zh_decode", 1, /*check_predelta_s=*/true);

        // 4B. Bitwise lossless rollback verification (1,171,456 state floats across blk.0 & blk.1):
        //     Warm up 16 tokens -> speculate T=4 [good_t16, bad1, bad2, bad3] -> rollback(R=3) ->
        //     compare bitwise against clean state & continue T=4 [t17..t20]!
        const std::vector<int32_t> warm16(toks.begin(), toks.begin() + 16);
        const std::vector<int32_t> spec4_bad = {toks[16], 199999, 77777, 248044};
        const std::vector<int32_t> spec4_alt = {toks[16], 12345,  54321, 99999};
        const std::vector<int32_t> next4_good = {toks[17], toks[18], toks[19], toks[20]};
        const std::vector<int32_t> reject_all4 = {248044, 111111, 222222, 33333};

        // Run Reference Branch: warm16 -> spec4_alt -> rollback(3) (different garbage drafts!)
        // AND also verify full-reject rollback(4) against untouched warm16 state!
        CHECK_HIP(st0.reset());
        CHECK_HIP(st1.reset());
        CHECK_HIP(ple1.reset());
        run_token_sequence(warm16, -1, -1, /*step_size=*/4);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(ple1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        // Snapshot exact warm16 state before any speculation
        constexpr std::size_t kSCount = GdnLayerStateGpu::kStateFloats;
        constexpr std::size_t kGConvCount =
            static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels;
        constexpr std::size_t kPConvCount =
            static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth;

        std::vector<float> warm_s0(kSCount), warm_s1(kSCount);
        std::vector<float> warm_gc0(kGConvCount), warm_gc1(kGConvCount), warm_pc1(kPConvCount);
        CHECK_HIP(hipMemcpy(warm_s0.data(), st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(warm_s1.data(), st1.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(warm_gc0.data(), st0.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(warm_gc1.data(), st1.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(warm_pc1.data(), ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));

        // Test R2: Speculate 4 completely bad tokens (including 248044!), reject all R=4 -> rollback(4)
        run_token_sequence(reject_all4, warm16[14], warm16[15], /*step_size=*/4);
        if (!st0.rollback(4) || !st1.rollback(4) || !ple1.rollback(4)) {
            std::fprintf(stderr, "FATAL: rollback(4) returned false\n");
            return 1;
        }
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(ple1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_s0(kSCount), got_s1(kSCount);
        std::vector<float> got_gc0(kGConvCount), got_gc1(kGConvCount), got_pc1(kPConvCount);
        CHECK_HIP(hipMemcpy(got_s0.data(), st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_s1.data(), st1.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_gc0.data(), st0.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_gc1.data(), st1.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_pc1.data(), ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));

        const std::size_t r4_mismatches =
            count_bitwise_mismatches_f32(warm_s0.data(), got_s0.data(), kSCount) +
            count_bitwise_mismatches_f32(warm_s1.data(), got_s1.data(), kSCount) +
            count_bitwise_mismatches_f32(warm_gc0.data(), got_gc0.data(), kGConvCount) +
            count_bitwise_mismatches_f32(warm_gc1.data(), got_gc1.data(), kGConvCount) +
            count_bitwise_mismatches_f32(warm_pc1.data(), got_pc1.data(), kPConvCount);
        std::printf("  [%s] %-46s bitwise_mismatches=%zu / %zu\n",
                    (r4_mismatches == 0) ? "PASS" : "FAIL",
                    "T=4 full-reject rollback(4) vs pre-spec state",
                    r4_mismatches, 2 * kSCount + 2 * kGConvCount + kPConvCount);
        if (r4_mismatches != 0) all_ok = false;

        // Test R1a: Kernel-level T=4 [good_t16, bad1, bad2, bad3] + rollback(3) vs un-speculated T=1 [good_t16]
        // Feed exact same 4-token projections for token 0 to prove 0-bit difference in PLE & GDN kernels!
        CHECK_HIP(hipMemcpy(ref_st0.d_state_s, warm_s0.data(), kSCount * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ref_st0.d_conv_banks[0], warm_gc0.data(), kGConvCount * sizeof(float), hipMemcpyHostToDevice));
        ref_st0.conv_bank = 0; ref_st0.conv_read_slot = 0; ref_st0.replay_pending = 0; ref_st0.stash_half = 0;
        CHECK_HIP(hipMemcpy(ref_ple1.d_conv_banks[0], warm_pc1.data(), kPConvCount * sizeof(float), hipMemcpyHostToDevice));
        ref_ple1.conv_bank = 0; ref_ple1.conv_read_slot = 0;

        // Prepare 4-token inputs on GPU (token 0 = toks[16], tokens 1..3 = garbage)
        std::vector<float> h_tok4(4 * kHiddenDim), h_ple4(4 * kHiddenDim);
        host_embd.lookup_token_embd(spec4_bad.data(), 4, h_tok4.data(), &pool);
        host_embd.lookup_ple_sync(spec4_bad.data(), 4, warm16[14], warm16[15], h_ple4.data(), &pool);
        CHECK_HIP(hipMemcpy(d_tok_embd, h_tok4.data(), h_tok4.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ple_embd, h_ple4.data(), h_ple4.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hc_init_from_embd_gpu(d_tok_embd, 4, d_hc_init));

        // Precompute T=4 qkv_gate & ba once, then run T=1 un-speculated on ref_st0 vs T=4 + rollback(3) on st0
        CHECK_HIP(hc_mix_fused_gpu(d_hc_init, 4, lw0.hc_attn, gpu_ws.hc_ws, gpu_ws.d_mixed, gpu_ws.d_inject));
        CHECK_HIP(gemv_bf16_decode_gpu(lw0.gdn.w_qkv_gate_bf16, kGdnQkvGateWidth, kHiddenDim, gpu_ws.d_mixed, 4, gpu_ws.d_qkv_gate));
        CHECK_HIP(gemv_q8s_decode_gpu(lw0.gdn.w_ssm_beta_alpha_q8, gpu_ws.d_mixed, gpu_ws.d_x_qs, gpu_ws.d_x_d, 4, gpu_ws.d_ba));

        CHECK_HIP(gdn_step_32h_gpu(gpu_ws.d_qkv_gate, gpu_ws.d_ba, /*n_tokens=*/1, lw0.gdn, ref_st0, gpu_ws.d_final_out));
        CHECK_HIP(ref_st0.commit_pending());

        CHECK_HIP(gdn_step_32h_gpu(gpu_ws.d_qkv_gate, gpu_ws.d_ba, /*n_tokens=*/4, lw0.gdn, st0, gpu_ws.d_final_out));
        if (!st0.rollback(3)) {
            std::fprintf(stderr, "FATAL: st0.rollback(3) failed\n");
            return 1;
        }
        CHECK_HIP(st0.commit_pending());

        // Same for PLE dilated conv: T=1 un-speculated on ref_ple1 vs T=4 + rollback(3) on ple1
        // Pre-fuse [ple_value; ple_key] into a temporary [10240, 2048] BF16 weight buffer AND
        // feed pre-computed d_hc_init/d_ple_embd; wait: ple_inject_l1_gpu uses gemv_bf16_decode_gpu
        // internally, so also verify fused w_ple_vk_fused_bf16 single-launch path + rollback(3)!
        {
            const std::size_t val_elems = static_cast<std::size_t>(kHiddenDim) * kHiddenDim;
            const std::size_t key_elems = static_cast<std::size_t>(kHcTotalWidth) * kHiddenDim;
            auto* d_vk_fused = static_cast<bf16_t*>(arena.suballoc((val_elems + key_elems) * sizeof(bf16_t)));
            CHECK_HIP(hipMemcpy(d_vk_fused, lw1.ple.w_ple_value_bf16, val_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_vk_fused + val_elems, lw1.ple.w_ple_key_bf16, key_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice));
            PleLayerWeightsGpu ple_w_fused = lw1.ple;
            ple_w_fused.w_ple_vk_fused_bf16 = d_vk_fused;

            // Compare T=3 [good_t16, bad1, bad2]+rollback(2) vs T=4 [good_t16, alt1, alt2, alt3]+rollback(3) on ref_ple1 vs ple1
            // (both NTok>=3 use identical BF16 GEMV Path B -> 0-bit difference end-to-end through GEMV + dilated conv!)
            CHECK_HIP(hipMemcpy(ple1.d_conv_banks[0], warm_pc1.data(), kPConvCount * sizeof(float), hipMemcpyHostToDevice));
            ple1.conv_bank = 0; ple1.conv_read_slot = 0;
            CHECK_HIP(ple_inject_l1_gpu(d_hc_init, d_ple_embd, 3, ple_w_fused, ref_ple1, gpu_ws.ple_ws, d_l_last1));
            (void)ref_ple1.rollback(2);
            CHECK_HIP(ref_ple1.commit_pending());

            CHECK_HIP(ple_inject_l1_gpu(d_hc_init, d_ple_embd, 4, ple_w_fused, ple1, gpu_ws.ple_ws, d_l_last1));
            (void)ple1.rollback(3);
            CHECK_HIP(ple1.commit_pending());
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> ref_pc1_v(kPConvCount);
            CHECK_HIP(hipMemcpy(ref_pc1_v.data(), ref_ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_pc1.data(), ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));
            const std::size_t ple_rb_mis = count_bitwise_mismatches_f32(ref_pc1_v.data(), got_pc1.data(), kPConvCount);
            std::printf("  [%s] %-46s bitwise_mismatches=%zu / %zu\n",
                        (ple_rb_mis == 0) ? "PASS" : "FAIL",
                        "ple_inject_l1 (fused VK) T=4+rb(3) vs T=3+rb(2)",
                        ple_rb_mis, kPConvCount);
            if (ple_rb_mis != 0) all_ok = false;
        }

        CHECK_HIP(hipMemcpy(st0.d_state_s, warm_s0.data(), kSCount * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(st0.d_conv_banks[0], warm_gc0.data(), kGConvCount * sizeof(float), hipMemcpyHostToDevice));
        st0.conv_bank = 0; st0.conv_read_slot = 0; st0.replay_pending = 0; st0.stash_half = 0;
        CHECK_HIP(gdn_step_32h_gpu(gpu_ws.d_qkv_gate, gpu_ws.d_ba, /*n_tokens=*/4, lw0.gdn, st0, gpu_ws.d_final_out));
        (void)st0.rollback(3);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> ref_s0_v(kSCount), ref_gc0_v(kGConvCount);
        CHECK_HIP(hipMemcpy(ref_s0_v.data(), ref_st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ref_gc0_v.data(), ref_st0.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_s0.data(), st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_gc0.data(), st0.current_conv_slot_dev_ptr(), kGConvCount * sizeof(float), hipMemcpyDeviceToHost));

        const std::size_t r3_kern_mis =
            count_bitwise_mismatches_f32(ref_s0_v.data(), got_s0.data(), kSCount) +
            count_bitwise_mismatches_f32(ref_gc0_v.data(), got_gc0.data(), kGConvCount);
        std::printf("  [%s] %-46s bitwise_mismatches=%zu / %zu\n",
                    (r3_kern_mis == 0) ? "PASS" : "FAIL",
                    "k_gdn_step_32h T=4+rollback(3) vs T=1 state",
                    r3_kern_mis, kSCount + kGConvCount);
        if (r3_kern_mis != 0) all_ok = false;

        // Test R1b: Full 2-layer (blk.0 + blk.1 PLE) lazy zero-kernel rollback(3) + T=4 continuation:
        // Branch A speculates [toks[16], 199999, 77777, 248044] -> lazy rollback(3) -> [toks[17..20]]
        // Branch B speculates [toks[16], 12345,  54321, 99999]  -> lazy rollback(3) -> [toks[17..20]]
        // Proves the 3 rejected garbage tokens leave ZERO trace (0 bitwise mismatches) in S, conv, PLE, or l_last!
        auto restore_warm16 = [&]() {
            CHECK_HIP(hipMemcpy(st0.d_state_s, warm_s0.data(), kSCount * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(st1.d_state_s, warm_s1.data(), kSCount * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(st0.d_conv_banks[0], warm_gc0.data(), kGConvCount * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(st1.d_conv_banks[0], warm_gc1.data(), kGConvCount * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(ple1.d_conv_banks[0], warm_pc1.data(), kPConvCount * sizeof(float), hipMemcpyHostToDevice));
            st0.conv_bank = 0; st0.conv_read_slot = 0; st0.replay_pending = 0; st0.stash_half = 0;
            st1.conv_bank = 0; st1.conv_read_slot = 0; st1.replay_pending = 0; st1.stash_half = 0;
            ple1.conv_bank = 0; ple1.conv_read_slot = 0;
        };

        restore_warm16();
        run_token_sequence(spec4_bad, warm16[14], warm16[15], /*step_size=*/4);
        if (!st0.rollback(3) || !st1.rollback(3) || !ple1.rollback(3)) {
            std::fprintf(stderr, "FATAL: lazy rollback(3) failed\n");
            return 1;
        }
        // Notice: NO commit_pending() here — exercises deferred prefix replay directly in next pass!
        run_token_sequence(next4_good, warm16[15], toks[16], /*step_size=*/4);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(ple1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> brA_ll1(4 * kHcTotalWidth), brA_s0(kSCount), brA_s1(kSCount), brA_pc1(kPConvCount);
        CHECK_HIP(hipMemcpy(brA_ll1.data(), d_l_last1, brA_ll1.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brA_s0.data(), st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brA_s1.data(), st1.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brA_pc1.data(), ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));

        restore_warm16();
        run_token_sequence(spec4_alt, warm16[14], warm16[15], /*step_size=*/4);
        (void)st0.rollback(3);
        (void)st1.rollback(3);
        (void)ple1.rollback(3);
        run_token_sequence(next4_good, warm16[15], toks[16], /*step_size=*/4);
        CHECK_HIP(st0.commit_pending());
        CHECK_HIP(st1.commit_pending());
        CHECK_HIP(ple1.commit_pending());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> brB_ll1(4 * kHcTotalWidth), brB_s0(kSCount), brB_s1(kSCount), brB_pc1(kPConvCount);
        CHECK_HIP(hipMemcpy(brB_ll1.data(), d_l_last1, brB_ll1.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brB_s0.data(), st0.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brB_s1.data(), st1.d_state_s, kSCount * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(brB_pc1.data(), ple1.current_slot_dev_ptr(), kPConvCount * sizeof(float), hipMemcpyDeviceToHost));

        const std::size_t lazy_mis =
            count_bitwise_mismatches_f32(brA_ll1.data(), brB_ll1.data(), brA_ll1.size()) +
            count_bitwise_mismatches_f32(brA_s0.data(), brB_s0.data(), kSCount) +
            count_bitwise_mismatches_f32(brA_s1.data(), brB_s1.data(), kSCount) +
            count_bitwise_mismatches_f32(brA_pc1.data(), brB_pc1.data(), kPConvCount);
        std::printf("  [%s] %-46s bitwise_mismatches=%zu / %zu\n",
                    (lazy_mis == 0) ? "PASS" : "FAIL",
                    "Lazy gdn_replay+PLE rollback(3) + T=4 resume",
                    lazy_mis, brA_ll1.size() + 2 * kSCount + kPConvCount);
        if (lazy_mis != 0) all_ok = false;
    }

    // ========================================================================
    // 5. Hardware Stability Gate (GTT < 64 MiB & VmSwap == 0 kB)
    // ========================================================================
    const GpuSysfsSnapshot gpu_snap = read_gpu_sysfs();
    const StabilityGateReport stab = check_stability_gates();
    std::printf("\n--- [Stability & Telemetry] ---\n");
    std::printf("  VRAM Used: %.2f MiB | GTT Used: %.2f MiB (gate < 64.00 MiB) | VmSwap: %llu kB (gate == 0)\n",
                gpu_snap.vram_used_mib(), gpu_snap.gtt_used_mib(),
                static_cast<unsigned long long>(stab.vm_swap_kib));
    std::printf("  Worst Parity Metric Across All Suites: %-34s rel_L2=%.3e (gate < %.2e)\n",
                worst_tag.c_str(), worst_rel_l2, kParityRelL2Gate);

    if (!stab.passed) {
        std::fprintf(stderr, "FAIL: Stability gate violated: %s\n", stab.summary.c_str());
        all_ok = false;
    }

    pool.stop();
    std::printf("\n=== M2.1 VERDICT: %s ===\n", all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
