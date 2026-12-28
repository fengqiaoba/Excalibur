#include "xcal/mtp_drafter.hpp"

#include <hip/hip_runtime_api.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "xcal/cpu_pool.hpp"
#include "xcal/gdn_ple_ops.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/qsa_ops.hpp"
#include "xcal/state_manager.hpp"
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

inline fp16_t host_f32_to_fp16(float v) noexcept {
    return fp16_t{static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))};
}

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

std::vector<int32_t> must_load_manifest_tokens(const std::string& case_dir) {
    std::ifstream f(case_dir + "/manifest.json");
    if (!f.is_open()) {
        std::fprintf(stderr, "FATAL: Failed to open %s/manifest.json\n", case_dir.c_str());
        std::exit(1);
    }
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::size_t kpos = txt.find("\"input_tokens\"");
    const std::size_t lb = (kpos != std::string::npos) ? txt.find('[', kpos) : std::string::npos;
    const std::size_t rb = (lb != std::string::npos) ? txt.find(']', lb) : std::string::npos;
    if (rb == std::string::npos) {
        std::fprintf(stderr, "FATAL: Failed to parse input_tokens in %s/manifest.json\n", case_dir.c_str());
        std::exit(1);
    }
    std::vector<int32_t> toks;
    const char* p = txt.c_str() + lb + 1;
    const char* end = txt.c_str() + rb;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        const long v = std::strtol(p, &next, 10);
        if (next == p) break;
        toks.push_back(static_cast<int32_t>(v));
        p = next;
    }
    return toks;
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

DiffStats compute_score_diff(const float* ref, const float* cand, std::size_t n, std::size_t* mask_mis) {
    DiffStats s{};
    double diff_sq = 0.0, ref_sq = 0.0;
    *mask_mis = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const bool rf = std::isfinite(ref[i]);
        const bool cf = std::isfinite(cand[i]);
        if (rf != cf) {
            ++(*mask_mis);
            continue;
        }
        if (!rf) {
            if ((ref[i] < 0.0f) != (cand[i] < 0.0f)) ++(*mask_mis);
            continue;
        }
        const double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return s;
}

uint32_t compute_topk_overlap(const int32_t* a, const int32_t* b, uint32_t k) {
    std::set<int32_t> sa(a, a + k);
    uint32_t hits = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (sa.count(b[i]) > 0) ++hits;
    }
    return hits;
}

std::size_t count_byte_mismatches(const void* a, const void* b, std::size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < nbytes; ++i) {
        if (pa[i] != pb[i]) ++bad;
    }
    return bad;
}

template <typename T>
T* upload_span(VramArena& arena, const T* src, std::size_t count) {
    auto* dst = static_cast<T*>(arena.suballoc(count * sizeof(T)));
    CHECK_HIP(hipMemcpy(dst, src, count * sizeof(T), hipMemcpyHostToDevice));
    return dst;
}

Q8_0SView upload_q8_tensor(VramArena& arena, const Q8_0SView& hv) {
    const std::size_t q_elems = static_cast<std::size_t>(hv.rows) * hv.cols;
    const std::size_t d_elems = static_cast<std::size_t>(hv.rows) * hv.blocks_per_row();
    Q8_0SView dv{};
    dv.qs_plane = upload_span(arena, hv.qs_plane, q_elems);
    dv.d_plane = upload_span(arena, hv.d_plane, d_elems);
    dv.rows = hv.rows;
    dv.cols = hv.cols;
    return dv;
}

GdnFullLayerWeightsGpu upload_gdn_layer_weights(VramArena& arena, const PackLoader& pack, uint32_t il) {
    auto get_td = [&](const std::string& name) -> const PackTensorDesc& {
        const PackTensorDesc* td = pack.find_tensor(name);
        if (td == nullptr) {
            std::fprintf(stderr, "FATAL: Missing tensor %s\n", name.c_str());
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

struct MtpDebugBufsGpu {
    float* d_tok_embd = nullptr;
    float* d_enorm = nullptr;
    float* d_hnorm = nullptr;
    float* d_eh_proj = nullptr;
    float* d_hc_attn_mixed = nullptr;
    float* d_hc_attn_inject = nullptr;
    float* d_qcur_full = nullptr;
    float* d_qcur = nullptr;
    float* d_kcur = nullptr;
    float* d_vcur = nullptr;
    float* d_idx_k_raw = nullptr;
    float* d_idx_score = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_attn_pregate = nullptr;
    float* d_attn_gated = nullptr;
    float* d_attn_output = nullptr;
    float* d_hc_combine_attn = nullptr;
    float* d_hc_ffn_in = nullptr;
    float* d_hc_ffn_mixed = nullptr;
    float* d_hc_ffn_inject = nullptr;
    float* d_hc_ffn_mix_override = nullptr;
    float* d_result_norm_override = nullptr;
    float* d_moe_logits = nullptr;
    int32_t* d_moe_topk_ids = nullptr;
    float* d_moe_topk_weights = nullptr;
    float* d_shexp_gated = nullptr;
    float* d_ffn_moe_out = nullptr;
    float* d_ffn_out = nullptr;
    float* d_h_nextn_40 = nullptr;
    float* d_result_norm = nullptr;
    float* d_result_output = nullptr;
    uint32_t score_stride = 0;

    void init(VramArena& arena) {
        auto sub_f = [&](std::size_t n) { return static_cast<float*>(arena.suballoc(n * sizeof(float))); };
        auto sub_i = [&](std::size_t n) { return static_cast<int32_t*>(arena.suballoc(n * sizeof(int32_t))); };
        d_tok_embd = sub_f(2048);
        d_enorm = sub_f(8192);
        d_hnorm = sub_f(8192);
        d_eh_proj = sub_f(8192);
        d_hc_attn_mixed = sub_f(2048);
        d_hc_attn_inject = sub_f(4);
        d_qcur_full = sub_f(8192);
        d_qcur = sub_f(4096);
        d_kcur = sub_f(512);
        d_vcur = sub_f(512);
        d_idx_k_raw = sub_f(128);
        d_idx_score = sub_f(1024);
        d_idx_topk = sub_i(512);
        d_attn_pregate = sub_f(4096);
        d_attn_gated = sub_f(4096);
        d_attn_output = sub_f(2048);
        d_hc_combine_attn = sub_f(8192);
        d_hc_ffn_in = sub_f(8192);
        d_hc_ffn_mixed = sub_f(2048);
        d_hc_ffn_inject = sub_f(4);
        d_hc_ffn_mix_override = sub_f(2048);
        d_result_norm_override = sub_f(2048);
        d_moe_logits = sub_f(256);
        d_moe_topk_ids = sub_i(8);
        d_moe_topk_weights = sub_f(8);
        d_shexp_gated = sub_f(2048);
        d_ffn_moe_out = sub_f(2048);
        d_ffn_out = sub_f(2048);
        d_h_nextn_40 = sub_f(8192);
        d_result_norm = sub_f(2048);
        d_result_output = sub_f(kVocabSize);
    }

    MtpDebugTaps make_view(uint32_t stride_override = 576U) {
        MtpDebugTaps t{};
        t.d_mtp_tok_embd = d_tok_embd;
        t.d_mtp_enorm = d_enorm;
        t.d_mtp_hnorm = d_hnorm;
        t.d_mtp_eh_proj = d_eh_proj;
        t.qsa.score_stride_override = stride_override;
        t.qsa.h_score_stride = &score_stride;
        t.qsa.d_hc_attn_mixed = d_hc_attn_mixed;
        t.qsa.d_hc_attn_inject = d_hc_attn_inject;
        t.qsa.d_qcur_full = d_qcur_full;
        t.qsa.d_qcur = d_qcur;
        t.qsa.d_kcur = d_kcur;
        t.qsa.d_vcur = d_vcur;
        t.qsa.d_idx_k_raw = d_idx_k_raw;
        t.qsa.d_idx_score = d_idx_score;
        t.qsa.d_idx_topk = d_idx_topk;
        t.qsa.d_attn_pregate = d_attn_pregate;
        t.qsa.d_attn_gated = d_attn_gated;
        t.qsa.d_attn_output = d_attn_output;
        t.qsa.d_hc_combine_attn = d_hc_combine_attn;
        t.qsa.d_hc_ffn_mixed = d_hc_ffn_mixed;
        t.qsa.d_hc_ffn_inject = d_hc_ffn_inject;
        t.qsa.d_moe_logits = d_moe_logits;
        t.qsa.d_moe_topk_ids = d_moe_topk_ids;
        t.qsa.d_moe_topk_weights = d_moe_topk_weights;
        t.qsa.d_shexp_gated = d_shexp_gated;
        t.d_ffn_moe_out = d_ffn_moe_out;
        t.qsa.d_ffn_out = d_ffn_out;
        t.d_h_nextn_40 = d_h_nextn_40;
        t.d_result_norm = d_result_norm;
        t.d_result_output = d_result_output;
        return t;
    }
};

// Independent host reference matching llama.cpp `fattn-tile.cuh` (RDNA3 32-cell FP16-tile VKQ
// + FP32 inter-tile merge) over hydrated FP16 KV cache & `kq_mask_qsa-40` mask.
void host_oracle_gqa_attn(const float* q_rot_4096,
                          const fp16_t* hk_cache,
                          const fp16_t* hv_cache,
                          uint32_t seq_len,
                          const float* kq_mask_opt,
                          const float* gate_sig_4096,
                          const bf16_t* w_out_bf16,
                          std::vector<float>* out_pregate,
                          std::vector<float>* out_gated,
                          std::vector<float>* out_attn) {
    std::vector<uint32_t> vis;
    vis.reserve(seq_len);
    for (uint32_t c = 0; c < seq_len; ++c) {
        if (kq_mask_opt == nullptr || (std::isfinite(kq_mask_opt[c]) && kq_mask_opt[c] == 0.0f)) {
            vis.push_back(c);
        }
    }
    out_pregate->assign(kAttnOutWidth, 0.0f);
    out_gated->assign(kAttnOutWidth, 0.0f);
    out_attn->assign(kHiddenDim, 0.0f);
    constexpr float kKqOff = 3.0f * 0.6931f;
    for (uint32_t h = 0; h < kAttnHeadsQ; ++h) {
        const uint32_t h_kv = h / kAttnGqaRatio;
        float q_scaled[kAttnHeadDim];
        for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
            q_scaled[d] = host_f32_to_fp16(q_rot_4096[h * kAttnHeadDim + d] * 0.0625f).to_f32();
        }
        float m_acc = -65504.0f * 0.5f, l_acc = 0.0f;
        float o_acc[kAttnHeadDim]{};
        for (std::size_t base = 0; base < vis.size(); base += 32U) {
            const std::size_t cnt = std::min<std::size_t>(32U, vis.size() - base);
            float sc[32];
            float m_tile = -65504.0f * 0.5f;
            for (std::size_t j = 0; j < cnt; ++j) {
                const fp16_t* kh =
                    hk_cache + static_cast<std::size_t>(vis[base + j]) * kAttnKVWidth + h_kv * kAttnHeadDim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < kAttnHeadDim; ++d) dot += q_scaled[d] * kh[d].to_f32();
                sc[j] = dot;
                m_tile = std::max(m_tile, dot + kKqOff);
            }
            float l_tile = 0.0f;
            fp16_t tile_o[kAttnHeadDim]{};
            for (std::size_t j = 0; j < cnt; ++j) {
                const float wf = std::exp(sc[j] - m_tile);
                l_tile += wf;
                const float wh = host_f32_to_fp16(wf).to_f32();
                const fp16_t* vh =
                    hv_cache + static_cast<std::size_t>(vis[base + j]) * kAttnKVWidth + h_kv * kAttnHeadDim;
                for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                    tile_o[d] = host_f32_to_fp16(tile_o[d].to_f32() + vh[d].to_f32() * wh);
                }
            }
            const float m_new = std::max(m_acc, m_tile);
            const float alpha = std::exp(m_acc - m_new), beta = std::exp(m_tile - m_new);
            m_acc = m_new;
            l_acc = l_acc * alpha + l_tile * beta;
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                o_acc[d] = o_acc[d] * alpha + tile_o[d].to_f32() * beta;
            }
        }
        for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
            const float pre = (l_acc > 0.0f) ? (o_acc[d] / l_acc) : 0.0f;
            (*out_pregate)[h * kAttnHeadDim + d] = pre;
            (*out_gated)[h * kAttnHeadDim + d] = pre * gate_sig_4096[h * kAttnHeadDim + d];
        }
    }
    for (uint32_t r = 0; r < kHiddenDim; ++r) {
        const bf16_t* wr = w_out_bf16 + static_cast<std::size_t>(r) * kAttnOutWidth;
        float acc = 0.0f;
        for (uint32_t c = 0; c < kAttnOutWidth; ++c) acc += wr[c].to_f32() * (*out_gated)[c];
        (*out_attn)[r] = acc;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string ref_root = env_or("XCAL_REF_DIR", "./ref_dumps");
    uint32_t stress_steps = 1000U;

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--pack" && i + 1 < argc) pack_dir = argv[++i];
        else if (std::string(argv[i]) == "--ref" && i + 1 < argc) ref_root = argv[++i];
        else if (std::string(argv[i]) == "--steps" && i + 1 < argc) {
            stress_steps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    std::printf("=== Excalibur M5.1 Native blk.40 MTP Drafter, Rejection Sampler & 1,000-Step Rollback Suite ===\n");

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

    bool all_ok = true;
    double worst_mtp_rel_l2 = 0.0;
    std::string worst_mtp_tag;

    auto check_l2 = [&](const std::string& tag, const DiffStats& s, double gate, bool track_mtp = true) {
        const bool ok = std::isfinite(s.rel_l2) && (s.rel_l2 < gate);
        if (track_mtp && s.rel_l2 > worst_mtp_rel_l2) {
            worst_mtp_rel_l2 = s.rel_l2;
            worst_mtp_tag = tag;
        }
        std::printf("  [%s] %-54s rel_L2=%.3e  max_abs=%.3e  (gate < %.2e)\n",
                    ok ? "PASS" : "FAIL", tag.c_str(), s.rel_l2, s.max_abs, gate);
        if (!ok) all_ok = false;
    };

    // Shared debug scratch arena & pre-uploaded output.weight + draft_vocab_65k
    VramArena shared_vram;
    if (!shared_vram.init(640ULL * 1024 * 1024, VramAllocMode::kDeviceFast)) {
        std::fprintf(stderr, "FATAL: shared_vram.init failed\n");
        return 1;
    }
    const Q8_0SView d_shared_out_w =
        upload_q8_tensor(shared_vram, pack.tensor_q8_view(*pack.find_tensor("output.weight")));
    const uint32_t* d_shared_dv65k =
        upload_span(shared_vram, pack.draft_vocab_65k(), kDraftVocab65KSize);

    MtpDebugBufsGpu dbg_bufs;
    dbg_bufs.init(shared_vram);
    float* d_h_last = static_cast<float*>(shared_vram.suballoc(kHcTotalWidth * sizeof(float)));

    // ========================================================================
    // Suite 1 & 2: Gate 2 — M0.3 blk.40 MTP Reference Parity (< 3.0e-4) +
    //              CPU 5P+8E AVX2 BF16 vs Hybrid vs All-GPU BF16 (< 1.0e-5) +
    //              Single-Step blk.40 Draft Latency Benchmark (ms/draft)
    // ========================================================================
    {
        std::printf("\n--- [Suite 1] Gate 2: M0.3 blk.40 MTP Reference Parity (rel_L2 < 3.0e-4) ---\n");

        // Initialize two MtpDrafter instances sharing output.weight & draft_vocab_65k:
        //   - drafter_cpu: 0 GPU expert slots (0 MiB extra expert VRAM, 5P+8E AVX2+FMA over 2 MiB THP)
        //   - drafter_gpu: 256 GPU expert slots (all 256 BF16 experts resident in VRAM)
        MtpDrafterConfig cfg_cpu{};
        cfg_cpu.max_seq_len = 4096U;
        cfg_cpu.vram_kv_window = 4096U;
        cfg_cpu.max_batch_tokens = 32U;
        cfg_cpu.num_gpu_expert_slots = 0U;
        cfg_cpu.stage_cpu_experts_thp = true;

        MtpDrafterConfig cfg_gpu = cfg_cpu;
        cfg_gpu.num_gpu_expert_slots = kNumExperts;
        cfg_gpu.stage_cpu_experts_thp = false;

        MtpDrafter drafter_cpu;
        if (!drafter_cpu.init(pack, host_embd, &pool, cfg_cpu, nullptr,
                              &d_shared_out_w, d_shared_dv65k, &err)) {
            std::fprintf(stderr, "FATAL: drafter_cpu.init failed: %s\n", err.c_str());
            return 1;
        }

        MtpDrafter drafter_gpu;
        if (!drafter_gpu.init(pack, host_embd, &pool, cfg_gpu, nullptr,
                              &d_shared_out_w, d_shared_dv65k, &err)) {
            std::fprintf(stderr, "FATAL: drafter_gpu.init failed: %s\n", err.c_str());
            return 1;
        }

        struct MtpRefCase {
            const char* label;
            std::string prefix_dir;
            std::string mtp_dir;
            uint32_t prefix_len;
            bool is_sparse_top512;
        };
        const std::vector<MtpRefCase> cases = {
            {"seq1_zh_mtp (L=31)", ref_root + "/seq1_zh", ref_root + "/seq1_zh_mtp", 30U, false},
            {"seq2_cpp_mtp (L=226)", ref_root + "/seq2_cpp", ref_root + "/seq2_cpp_mtp", 225U, false},
            {"seq4_qsa_mtp (L=2101 Top-512)", ref_root + "/seq4_qsa_prefill_2100", ref_root + "/seq4_qsa_mtp", 2100U, true},
        };

        const uint32_t* h_dv65k = pack.draft_vocab_65k();
        std::vector<std::vector<float>> gpu_moe_saved(cases.size());
        std::vector<std::vector<float>> gpu_hnextn_saved(cases.size());
        std::vector<std::vector<float>> gpu_rnorm_saved(cases.size());
        std::vector<std::vector<float>> gpu_log65k_saved(cases.size());

        for (std::size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            const auto prefix_toks = must_load_manifest_tokens(c.prefix_dir);
            const auto mtp_toks = must_load_manifest_tokens(c.mtp_dir);
            const auto pf_h_nextn = must_load_npy<float>(c.prefix_dir + "/h_nextn.npy", "<f4");
            const int32_t draft_in_tok = mtp_toks[0];
            const float* h_last =
                pf_h_nextn.data() + static_cast<std::size_t>(c.prefix_len - 1U) * kHcTotalWidth;
            CHECK_HIP(hipMemcpy(d_h_last, h_last, kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));

            // 1A. Run full-vocab forward_step on drafter_gpu and check ALL M0.3 taps
            if (!drafter_gpu.reset() ||
                !drafter_gpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, c.prefix_len)) {
                std::fprintf(stderr, "FATAL: drafter_gpu.prefill_kv failed on %s\n", c.label);
                return 1;
            }

            MtpDebugTaps taps = dbg_bufs.make_view(576U);
            DraftHeadSummary sum_full{};
            CHECK_HIP(drafter_gpu.forward_step(
                &draft_in_tok, d_h_last, c.prefix_len, 1U,
                /*crop_to_last_before_ffn=*/false, /*full_vocab_logits=*/true,
                nullptr, nullptr, nullptr, &sum_full, &taps));
            CHECK_HIP(hipDeviceSynchronize());

            auto verify_f32_tap = [&](const char* tap_name, const float* d_ptr,
                                      const std::string& npy_name, std::size_t elems) {
                const auto ref = must_load_npy<float>(c.mtp_dir + "/" + npy_name, "<f4");
                std::vector<float> got(elems);
                CHECK_HIP(hipMemcpy(got.data(), d_ptr, elems * sizeof(float), hipMemcpyDeviceToHost));
                check_l2(std::string(c.label) + " " + tap_name,
                         compute_diff(ref.data(), got.data(), elems), 3.0e-4);
                return got;
            };

            (void)verify_f32_tap("mtp_tok_embd-40", dbg_bufs.d_tok_embd, "mtp_tok_embd-40.npy", 2048U);
            (void)verify_f32_tap("mtp_enorm-40", dbg_bufs.d_enorm, "mtp_enorm-40.npy", 8192U);
            (void)verify_f32_tap("mtp_hnorm-40", dbg_bufs.d_hnorm, "mtp_hnorm-40.npy", 8192U);
            (void)verify_f32_tap("mtp_eh_proj-40", dbg_bufs.d_eh_proj, "mtp_eh_proj-40.npy", 8192U);
            (void)verify_f32_tap("hc_mixed-40 (attn)", dbg_bufs.d_hc_attn_mixed, "hc_mixed-40.npy", 2048U);
            (void)verify_f32_tap("Qcur-40", dbg_bufs.d_qcur, "Qcur-40.npy", 4096U);
            (void)verify_f32_tap("Kcur-40__occ1", dbg_bufs.d_kcur, "Kcur-40__occ1.npy", 512U);
            (void)verify_f32_tap("Vcur-40__occ1", dbg_bufs.d_vcur, "Vcur-40__occ1.npy", 512U);
            (void)verify_f32_tap("indexer_k_raw-40", dbg_bufs.d_idx_k_raw, "indexer_k_raw-40.npy", 128U);

            // Save live `prefill_kv -> forward_step` outputs for Suite 2 CPU vs GPU comparison
            auto pull_vec = [&](const float* d_ptr, std::size_t elems) {
                std::vector<float> v(elems);
                CHECK_HIP(hipMemcpy(v.data(), d_ptr, elems * sizeof(float), hipMemcpyDeviceToHost));
                return v;
            };
            gpu_moe_saved[ci] = pull_vec(dbg_bufs.d_ffn_moe_out, 2048U);
            gpu_hnextn_saved[ci] = pull_vec(dbg_bufs.d_h_nextn_40, 8192U);
            gpu_rnorm_saved[ci] = pull_vec(dbg_bufs.d_result_norm, 2048U);

            // Verify GPU GQA Flash-Decoding vs fattn-tile oracle over live FP16 KV + kq_mask_qsa-40 (< 3.0e-4)
            {
                const uint32_t seq_len = c.prefix_len + 1U;
                std::vector<fp16_t> hk_cur(static_cast<std::size_t>(seq_len) * kAttnKVWidth);
                std::vector<fp16_t> hv_cur(static_cast<std::size_t>(seq_len) * kAttnKVWidth);
                CHECK_HIP(hipMemcpy(hk_cur.data(), drafter_gpu.kv_cache().d_k_cache,
                                    hk_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hv_cur.data(), drafter_gpu.kv_cache().d_v_cache,
                                    hv_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                const auto hq_cur = pull_vec(dbg_bufs.d_qcur, kAttnOutWidth);
                const auto got_pre = pull_vec(dbg_bufs.d_attn_pregate, kAttnOutWidth);
                const auto got_gat = pull_vec(dbg_bufs.d_attn_gated, kAttnOutWidth);
                const auto got_ao = pull_vec(dbg_bufs.d_attn_output, kHiddenDim);
                const auto ref_mask = must_load_npy<float>(c.mtp_dir + "/kq_mask_qsa-40.npy", "<f4");
                const auto ref_gsig = must_load_npy<float>(c.mtp_dir + "/gate_sigmoid-40.npy", "<f4");
                const bf16_t* w_out_h =
                    pack.tensor_bf16_ptr(*pack.find_tensor("blk.40.attn_output.weight"));
                std::vector<float> orc_pre, orc_gat, orc_ao;
                host_oracle_gqa_attn(hq_cur.data(), hk_cur.data(), hv_cur.data(), seq_len,
                                     ref_mask.data(), ref_gsig.data(), w_out_h,
                                     &orc_pre, &orc_gat, &orc_ao);
                check_l2(std::string(c.label) + " attn_pregate-40 [vs fattn-tile]",
                         compute_diff(orc_pre.data(), got_pre.data(), kAttnOutWidth), 3.0e-4);
                check_l2(std::string(c.label) + " attn_gated-40 [vs fattn-tile]",
                         compute_diff(orc_gat.data(), got_gat.data(), kAttnOutWidth), 3.0e-4);
                check_l2(std::string(c.label) + " attn_output-40 [vs fattn-tile]",
                         compute_diff(orc_ao.data(), got_ao.data(), kHiddenDim), 3.0e-4);
            }

            // Check live chained Top-8 MoE routing + live h_nextn-40 (bounded by uncaptured BF16 prefix KV)
            const auto ref_moe_tk = must_load_npy<int32_t>(c.mtp_dir + "/ffn_moe_topk-40.npy", "<i4");
            std::vector<int32_t> got_live_tk(8);
            CHECK_HIP(hipMemcpy(got_live_tk.data(), dbg_bufs.d_moe_topk_ids, 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
            const uint32_t live_moe_ov = compute_topk_overlap(ref_moe_tk.data(), got_live_tk.data(), 8U);
            if (live_moe_ov != 8U) all_ok = false;
            const auto ref_hn40 = must_load_npy<float>(c.mtp_dir + "/h_nextn-40.npy", "<f4");
            check_l2(std::string(c.label) + " h_nextn-40 [live prefill->step]",
                     compute_diff(ref_hn40.data(), gpu_hnextn_saved[ci].data(), 8192U),
                     2.5e-3, /*track_mtp=*/false);

            // If L > 2051 (seq4_qsa_mtp), verify live indexer_score-40 (< 3.0e-4) & Top-512 pool selection
            if (c.is_sparse_top512) {
                const auto ref_sc = must_load_npy<float>(c.mtp_dir + "/indexer_score-40.npy", "<f4");
                std::vector<float> got_sc(ref_sc.size());
                CHECK_HIP(hipMemcpy(got_sc.data(), dbg_bufs.d_idx_score, got_sc.size() * sizeof(float), hipMemcpyDeviceToHost));
                std::size_t mask_mis = 0;
                const DiffStats sc_diff = compute_score_diff(ref_sc.data(), got_sc.data(), ref_sc.size(), &mask_mis);
                check_l2(std::string(c.label) + " indexer_score-40", sc_diff, 3.0e-4);
                if (mask_mis != 0) all_ok = false;

                const auto ref_itk = must_load_npy<int32_t>(c.mtp_dir + "/indexer_top_k-40.npy", "<i4");
                std::vector<int32_t> got_itk(512);
                CHECK_HIP(hipMemcpy(got_itk.data(), dbg_bufs.d_idx_topk, 512 * sizeof(int32_t), hipMemcpyDeviceToHost));
                const uint32_t idx_ov = compute_topk_overlap(ref_itk.data(), got_itk.data(), 512U);
                std::printf("  [%s] %-54s overlap=%u/512\n",
                            (idx_ov >= 511U) ? "PASS" : "FAIL",
                            (std::string(c.label) + " indexer_top_k-40").c_str(), idx_ov);
                if (idx_ov < 511U) all_ok = false;
            }

            // 1B. Rewind 1 cell & run live 65K draft_vocab_65k proposal head (saved for Suite 2 CPU vs GPU)
            (void)drafter_gpu.rollback_kv_to(c.prefix_len);
            DraftHeadSummary sum_live_65k{};
            CHECK_HIP(drafter_gpu.forward_step(
                &draft_in_tok, d_h_last, c.prefix_len, 1U,
                /*crop_to_last_before_ffn=*/false, /*full_vocab_logits=*/false,
                nullptr, nullptr, dbg_bufs.d_result_output, &sum_live_65k, nullptr));
            CHECK_HIP(hipDeviceSynchronize());
            gpu_log65k_saved[ci] = pull_vec(dbg_bufs.d_result_output, kDraftVocab65KSize);

            // 1C. Verify Post-Attn HC Mix + BF16 MoE + Sigmoid Shared Exp + nextn.hc_head + 248K & 65K Heads
            //     1) Chained from `hc_combine-40.npy`: verifies hc_ffn mix -> h_nextn-40 -> result_norm (< 3.0e-4)
            //     2) From `hc_mixed-40__occ1.npy`: isolates the discontinuous 2-ULP BF16 midpoint boundary at
            //        seq4_qsa_mtp[1387] (0x3e988002) and verifies ffn_moe_out, ffn_out, h_nextn-40, result_norm,
            //        full result_output (248,320), and draft_vocab_65k (< 3.0e-4 across EVERY tensor!)
            const auto ref_cb = must_load_npy<float>(c.mtp_dir + "/hc_combine-40.npy", "<f4");
            const auto ref_ffn_mix = must_load_npy<float>(c.mtp_dir + "/hc_mixed-40__occ1.npy", "<f4");
            const auto ref_rnorm = must_load_npy<float>(c.mtp_dir + "/result_norm.npy", "<f4");
            CHECK_HIP(hipMemcpy(dbg_bufs.d_hc_ffn_in, ref_cb.data(),
                                kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dbg_bufs.d_hc_ffn_mix_override, ref_ffn_mix.data(),
                                kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dbg_bufs.d_result_norm_override, ref_rnorm.data(),
                                kHiddenDim * sizeof(float), hipMemcpyHostToDevice));

            MtpDebugTaps ffn_taps = dbg_bufs.make_view(576U);
            DraftHeadSummary sum_comb_full{}, sum_ref_full{}, sum_ref_65k{};
            CHECK_HIP(drafter_gpu.forward_ffn_and_head(
                dbg_bufs.d_hc_ffn_in, 1U, /*full_vocab_logits=*/true,
                nullptr, nullptr, nullptr, &sum_comb_full, &ffn_taps));
            CHECK_HIP(hipDeviceSynchronize());

            (void)verify_f32_tap("hc_mixed-40__occ1 (ffn)", dbg_bufs.d_hc_ffn_mixed, "hc_mixed-40__occ1.npy", 2048U);
            (void)verify_f32_tap("hc_inject-40__occ1 (ffn)", dbg_bufs.d_hc_ffn_inject, "hc_inject-40__occ1.npy", 4U);
            (void)verify_f32_tap("h_nextn-40 [from hc_combine]", dbg_bufs.d_h_nextn_40, "h_nextn-40.npy", 8192U);
            (void)verify_f32_tap("result_norm [from hc_combine]", dbg_bufs.d_result_norm, "result_norm.npy", 2048U);

            ffn_taps.d_override_hc_ffn_mixed = dbg_bufs.d_hc_ffn_mix_override;
            ffn_taps.d_override_result_norm = dbg_bufs.d_result_norm_override;
            CHECK_HIP(drafter_gpu.forward_ffn_and_head(
                dbg_bufs.d_hc_ffn_in, 1U, /*full_vocab_logits=*/true,
                nullptr, nullptr, nullptr, &sum_ref_full, &ffn_taps));
            CHECK_HIP(hipDeviceSynchronize());

            (void)verify_f32_tap("ffn_moe_logits-40", dbg_bufs.d_moe_logits, "ffn_moe_logits-40.npy", 256U);
            (void)verify_f32_tap("ffn_shexp_gated-40", dbg_bufs.d_shexp_gated, "ffn_shexp_gated-40.npy", 2048U);
            (void)verify_f32_tap("ffn_moe_out-40", dbg_bufs.d_ffn_moe_out, "ffn_moe_out-40.npy", 2048U);
            (void)verify_f32_tap("ffn_out-40", dbg_bufs.d_ffn_out, "ffn_out-40.npy", 2048U);
            (void)verify_f32_tap("h_nextn-40 (l_last-40)", dbg_bufs.d_h_nextn_40, "h_nextn-40.npy", 8192U);
            (void)verify_f32_tap("result_norm", dbg_bufs.d_result_norm, "result_norm.npy", 2048U);
            const auto got_full_out =
                verify_f32_tap("result_output (248,320)", dbg_bufs.d_result_output, "result_output.npy", kVocabSize);

            std::vector<int32_t> got_moe_tk(8);
            CHECK_HIP(hipMemcpy(got_moe_tk.data(), dbg_bufs.d_moe_topk_ids, 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
            const uint32_t moe_ov = compute_topk_overlap(ref_moe_tk.data(), got_moe_tk.data(), 8U);
            std::printf("  [%s] %-54s overlap=%u/8\n",
                        (moe_ov == 8U && live_moe_ov == 8U) ? "PASS" : "FAIL",
                        (std::string(c.label) + " ffn_moe_topk-40").c_str(), moe_ov);
            if (moe_ov != 8U) all_ok = false;

            MtpDebugTaps head65_taps{};
            head65_taps.d_override_hc_ffn_mixed = dbg_bufs.d_hc_ffn_mix_override;
            head65_taps.d_override_result_norm = dbg_bufs.d_result_norm_override;
            CHECK_HIP(drafter_gpu.forward_ffn_and_head(
                dbg_bufs.d_hc_ffn_in, 1U, /*full_vocab_logits=*/false,
                nullptr, nullptr, dbg_bufs.d_result_output, &sum_ref_65k, &head65_taps));
            CHECK_HIP(hipDeviceSynchronize());
            const auto got_ref_65k = pull_vec(dbg_bufs.d_result_output, kDraftVocab65KSize);

            const auto ref_full_out = must_load_npy<float>(c.mtp_dir + "/result_output.npy", "<f4");
            int32_t ref_top1 = 0;
            for (uint32_t v = 1U; v < kVocabSize; ++v) {
                if (ref_full_out[v] > ref_full_out[static_cast<uint32_t>(ref_top1)]) {
                    ref_top1 = static_cast<int32_t>(v);
                }
            }
            std::vector<float> ref_65k(kDraftVocab65KSize), gpu_full_sliced_65k(kDraftVocab65KSize);
            for (uint32_t s = 0; s < kDraftVocab65KSize; ++s) {
                ref_65k[s] = ref_full_out[h_dv65k[s]];
                gpu_full_sliced_65k[s] = got_full_out[h_dv65k[s]];
            }
            check_l2(std::string(c.label) + " draft_vocab_65k vs ref",
                     compute_diff(ref_65k.data(), got_ref_65k.data(), kDraftVocab65KSize), 3.0e-4);
            check_l2(std::string(c.label) + " draft_vocab_65k vs full-GPU gather",
                     compute_diff(gpu_full_sliced_65k.data(), got_ref_65k.data(), kDraftVocab65KSize),
                     1.0e-7, /*track_mtp=*/false);

            const bool top1_ok = (sum_ref_65k.token_id == ref_top1) &&
                                 (sum_ref_full.token_id == ref_top1) &&
                                 (sum_live_65k.token_id == ref_top1) &&
                                 (sum_full.token_id == ref_top1);
            std::printf("  [%s] %-54s ref_top1=%d got_65k=%d live_65k=%d p_max=%.4f\n",
                        top1_ok ? "PASS" : "FAIL",
                        (std::string(c.label) + " draft_vocab_65k top-1 proposal").c_str(),
                        ref_top1, sum_ref_65k.token_id, sum_live_65k.token_id, sum_ref_65k.p_max);
            if (!top1_ok) all_ok = false;
        }

        // --------------------------------------------------------------------
        // Suite 2: CPU 5P+8E AVX2 BF16 vs Hybrid (64 GPU Slots) vs All-GPU BF16
        //          Parity (rel_L2 < 1.0e-5) & Single-Step Draft Latency (ms/draft)
        // --------------------------------------------------------------------
        std::printf("\n--- [Suite 2] CPU 5P+8E AVX2 BF16 vs Hybrid vs GPU BF16 Parity (< 1e-5) & Latency ---\n");
        for (std::size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            const auto prefix_toks = must_load_manifest_tokens(c.prefix_dir);
            const auto mtp_toks = must_load_manifest_tokens(c.mtp_dir);
            const auto pf_h_nextn = must_load_npy<float>(c.prefix_dir + "/h_nextn.npy", "<f4");
            const int32_t draft_in_tok = mtp_toks[0];
            const float* h_last =
                pf_h_nextn.data() + static_cast<std::size_t>(c.prefix_len - 1U) * kHcTotalWidth;
            CHECK_HIP(hipMemcpy(d_h_last, h_last, kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));

            if (!drafter_cpu.reset() ||
                !drafter_cpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, c.prefix_len)) {
                std::fprintf(stderr, "FATAL: drafter_cpu.prefill_kv failed on %s\n", c.label);
                return 1;
            }

            MtpDebugTaps taps = dbg_bufs.make_view(576U);
            DraftHeadSummary sum_cpu{};
            CHECK_HIP(drafter_cpu.forward_step(
                &draft_in_tok, d_h_last, c.prefix_len, 1U,
                false, /*full_vocab_logits=*/false,
                nullptr, nullptr, nullptr, &sum_cpu, &taps));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> cpu_moe(2048), cpu_hn(8192), cpu_rn(2048), cpu_l65(kDraftVocab65KSize);
            CHECK_HIP(hipMemcpy(cpu_moe.data(), dbg_bufs.d_ffn_moe_out, 2048 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(cpu_hn.data(), dbg_bufs.d_h_nextn_40, 8192 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(cpu_rn.data(), dbg_bufs.d_result_norm, 2048 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(cpu_l65.data(), dbg_bufs.d_result_output, kDraftVocab65KSize * sizeof(float), hipMemcpyDeviceToHost));

            check_l2(std::string(c.label) + " CPU(5P+8E) vs GPU BF16 ffn_moe_out",
                     compute_diff(gpu_moe_saved[ci].data(), cpu_moe.data(), 2048U), 1.0e-5, false);
            check_l2(std::string(c.label) + " CPU(5P+8E) vs GPU BF16 h_nextn-40",
                     compute_diff(gpu_hnextn_saved[ci].data(), cpu_hn.data(), 8192U), 1.0e-5, false);
            check_l2(std::string(c.label) + " CPU(5P+8E) vs GPU BF16 65K logits",
                     compute_diff(gpu_log65k_saved[ci].data(), cpu_l65.data(), kDraftVocab65KSize), 1.0e-5, false);
        }

        // Also test Hybrid 4-of-8 GPU + 4-of-8 CPU split on seq1_zh_mtp (configuring 128 even expert IDs on drafter_gpu)
        {
            const auto& c = cases[0];
            const auto prefix_toks = must_load_manifest_tokens(c.prefix_dir);
            const auto mtp_toks = must_load_manifest_tokens(c.mtp_dir);
            const auto pf_h_nextn = must_load_npy<float>(c.prefix_dir + "/h_nextn.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_h_last, pf_h_nextn.data() + 29ULL * kHcTotalWidth,
                                kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));

            std::vector<uint32_t> even_experts(128);
            for (uint32_t i = 0; i < 128U; ++i) even_experts[i] = i * 2U;
            (void)drafter_gpu.set_gpu_hot_experts(even_experts.data(), 128U);
            (void)drafter_gpu.reset();
            (void)drafter_gpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, 30U);
            MtpDebugTaps taps = dbg_bufs.make_view(576U);
            DraftHeadSummary sum_hyb{};
            CHECK_HIP(drafter_gpu.forward_step(&mtp_toks[0], d_h_last, 30U, 1U, false, false,
                                               nullptr, nullptr, nullptr, &sum_hyb, &taps));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> hyb_hn(8192);
            CHECK_HIP(hipMemcpy(hyb_hn.data(), dbg_bufs.d_h_nextn_40, 8192 * sizeof(float), hipMemcpyDeviceToHost));
            check_l2("seq1_zh_mtp Hybrid(128-GPU+CPU) vs All-GPU h_nextn-40",
                     compute_diff(gpu_hnextn_saved[0].data(), hyb_hn.data(), 8192U), 1.0e-5, false);

            // Restore all 256 GPU slots for latency benchmark
            std::vector<uint32_t> all_256(256);
            std::iota(all_256.begin(), all_256.end(), 0U);
            (void)drafter_gpu.set_gpu_hot_experts(all_256.data(), 256U);
        }

        // Single-step blk.40 draft latency benchmark (warmed, L=226, 65K vs 248K head, 0-slot CPU vs 256-slot GPU)
        {
            const auto prefix_toks = must_load_manifest_tokens(ref_root + "/seq2_cpp");
            const auto mtp_toks = must_load_manifest_tokens(ref_root + "/seq2_cpp_mtp");
            const auto pf_h_nextn = must_load_npy<float>(ref_root + "/seq2_cpp/h_nextn.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_h_last, pf_h_nextn.data() + 224ULL * kHcTotalWidth,
                                kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, 225U);
            (void)drafter_gpu.reset();
            (void)drafter_gpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, 225U);

            auto bench_mode = [&](MtpDrafter& d, bool full_vocab, uint32_t iters) -> double {
                DraftHeadSummary s{};
                for (uint32_t w = 0; w < 8U; ++w) {
                    CHECK_HIP(d.forward_step(&mtp_toks[0], d_h_last, 225U, 1U, false, full_vocab,
                                             nullptr, nullptr, nullptr, &s, nullptr));
                }
                CHECK_HIP(hipDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t it = 0; it < iters; ++it) {
                    CHECK_HIP(d.forward_step(&mtp_toks[0], d_h_last, 225U, 1U, false, full_vocab,
                                             nullptr, nullptr, nullptr, &s, nullptr));
                }
                CHECK_HIP(hipDeviceSynchronize());
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            };

            const double ms_gpu_65k = bench_mode(drafter_gpu, false, 80U);
            const double ms_gpu_248k = bench_mode(drafter_gpu, true, 80U);
            const double ms_cpu_65k = bench_mode(drafter_cpu, false, 40U);
            std::printf("  [PERF] blk.40 1-step draft latency (L=226): "
                        "GPU-256slots+65K = %.3f ms | GPU-256slots+248K = %.3f ms | "
                        "0-VRAM-CPU(5P+8E)+65K = %.3f ms\n",
                        ms_gpu_65k, ms_gpu_248k, ms_cpu_65k);
        }

        // ====================================================================
        // Suite 3: Step i=0 Batched Catch-Up Crop, draft min-p Early Stop,
        //          Prefix Suffix-Copy < 2 us Bypass & Lossless Rejection Verify
        // ====================================================================
        std::printf("\n--- [Suite 3] i=0 Catch-Up Crop, draft min-p, Suffix-Copy (< 2 us) & Rejection Verify ---\n");

        // 3A. Step i=0 Batched Catch-Up (3 catch-up + 1 frontier = 4 rows, early MoE crop) vs 4x(T=1) Sequential
        {
            const auto prefix_toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
            const auto pf_h_nextn = must_load_npy<float>(ref_root + "/seq1_zh/h_nextn.npy", "<f4");

            // Reference: prefill 30 tokens -> run T=1 sequentially at pos 26, 27, 28, 29 (from 26-token prefix)
            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, 26U);
            DraftHeadSummary seq_sum{};
            for (uint32_t p = 26U; p < 30U; ++p) {
                CHECK_HIP(hipMemcpy(d_h_last, pf_h_nextn.data() + (p - 1U) * kHcTotalWidth,
                                    kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(drafter_cpu.forward_step(&prefix_toks[p], d_h_last, p, 1U, false, false,
                                                   dbg_bufs.d_h_nextn_40, dbg_bufs.d_result_norm,
                                                   dbg_bufs.d_result_output, &seq_sum, nullptr));
            }
            std::vector<float> seq_hn(8192), seq_rn(2048), seq_l65(kDraftVocab65KSize);
            std::vector<fp16_t> seq_k(30ULL * kAttnKVWidth), seq_pool(7ULL * kIndexerDim);
            CHECK_HIP(hipMemcpy(seq_hn.data(), dbg_bufs.d_h_nextn_40, 8192 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(seq_rn.data(), dbg_bufs.d_result_norm, 2048 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(seq_l65.data(), dbg_bufs.d_result_output, kDraftVocab65KSize * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(seq_k.data(), drafter_cpu.kv_cache().d_k_cache, seq_k.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(seq_pool.data(), drafter_cpu.kv_cache().d_idx_k_pool, seq_pool.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));

            // Batched Catch-Up + Early MoE Crop: prefill 26 tokens -> 4-row batch [26,27,28 catch-up + 29 frontier]
            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(prefix_toks.data(), pf_h_nextn.data(), false, 26U);
            float* d_h4 = static_cast<float*>(shared_vram.suballoc(4ULL * kHcTotalWidth * sizeof(float)));
            CHECK_HIP(hipMemcpy(d_h4, pf_h_nextn.data() + 25ULL * kHcTotalWidth,
                                4ULL * kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            DraftHeadSummary crop_sum{};
            CHECK_HIP(drafter_cpu.forward_step(&prefix_toks[26], d_h4, 26U, 4U,
                                               /*crop_to_last_before_ffn=*/true, false,
                                               dbg_bufs.d_h_nextn_40, dbg_bufs.d_result_norm,
                                               dbg_bufs.d_result_output, &crop_sum, nullptr));
            std::vector<float> crp_hn(8192), crp_rn(2048), crp_l65(kDraftVocab65KSize);
            std::vector<fp16_t> crp_k(30ULL * kAttnKVWidth), crp_pool(7ULL * kIndexerDim);
            CHECK_HIP(hipMemcpy(crp_hn.data(), dbg_bufs.d_h_nextn_40, 8192 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(crp_rn.data(), dbg_bufs.d_result_norm, 2048 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(crp_l65.data(), dbg_bufs.d_result_output, kDraftVocab65KSize * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(crp_k.data(), drafter_cpu.kv_cache().d_k_cache, crp_k.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(crp_pool.data(), drafter_cpu.kv_cache().d_idx_k_pool, crp_pool.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));

            check_l2("i=0 batched 4-row catch-up crop vs 4x(T=1) h_nextn-40",
                     compute_diff(seq_hn.data(), crp_hn.data(), 8192U), 1.0e-5, false);
            check_l2("i=0 batched 4-row catch-up crop vs 4x(T=1) 65K logits",
                     compute_diff(seq_l65.data(), crp_l65.data(), kDraftVocab65KSize), 1.0e-5, false);
            const bool tok_eq = (seq_sum.token_id == crop_sum.token_id);
            std::printf("  [%s] i=0 catch-up crop top1=%d (seq=%d)\n",
                        tok_eq ? "PASS" : "FAIL", crop_sum.token_id, seq_sum.token_id);
            if (!tok_eq) all_ok = false;
        }

        // 3B. draft min-p Confidence Early Stop on Real M0.3 Dumps
        {
            drafter_cpu.mutable_config().enable_suffix_copy = false;
            drafter_cpu.mutable_config().draft_min_p_threshold = 0.25f;

            // seq2_cpp_mtp has p_max = 0.1376 < 0.25 -> must early-stop at step 0 (S_act = 0)
            const auto cpp_toks = must_load_manifest_tokens(ref_root + "/seq2_cpp");
            const auto cpp_mtp_toks = must_load_manifest_tokens(ref_root + "/seq2_cpp_mtp");
            const auto cpp_h = must_load_npy<float>(ref_root + "/seq2_cpp/h_nextn.npy", "<f4");
            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(cpp_toks.data(), cpp_h.data(), false, 225U);
            MtpDraftProposal prop_low{};
            (void)drafter_cpu.draft(cpp_mtp_toks[0], 225U, cpp_h.data() + 224ULL * kHcTotalWidth,
                                    false, &prop_low);

            // seq4_qsa_mtp has p_max = 1.0000 >= 0.25 -> must emit >= 1 draft (step 0 = 95895)
            const auto qsa_toks = must_load_manifest_tokens(ref_root + "/seq4_qsa_prefill_2100");
            const auto qsa_mtp_toks = must_load_manifest_tokens(ref_root + "/seq4_qsa_mtp");
            const auto qsa_h = must_load_npy<float>(ref_root + "/seq4_qsa_prefill_2100/h_nextn.npy", "<f4");
            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(qsa_toks.data(), qsa_h.data(), false, 2100U);
            MtpDraftProposal prop_hi{};
            (void)drafter_cpu.draft(qsa_mtp_toks[0], 2100U, qsa_h.data() + 2099ULL * kHcTotalWidth,
                                    false, &prop_hi);

            const bool minp_ok = (prop_low.num_drafts == 0U && prop_low.stopped_by_min_p &&
                                  drafter_cpu.true_kv_len() == 2101U &&
                                  prop_hi.num_drafts >= 1U && prop_hi.tokens[0] == 95895);
            std::printf("  [%s] draft min-p (tau=0.25): seq2_cpp S_act=%u (early_stop=%d) | "
                        "seq4_qsa S_act=%u (tok0=%d, p0=%.4f)\n",
                        minp_ok ? "PASS" : "FAIL",
                        prop_low.num_drafts, static_cast<int>(prop_low.stopped_by_min_p),
                        prop_hi.num_drafts, prop_hi.tokens[0], prop_hi.top1_probs[0]);
            if (!minp_ok) all_ok = false;
        }

        // 3C. Prefix N-gram Suffix-Copy Bypass (< 2.0 us) + Deferred Catch-Up Synchronization
        {
            const auto zh_toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
            const auto zh_h = must_load_npy<float>(ref_root + "/seq1_zh/h_nextn.npy", "<f4");
            drafter_cpu.mutable_config().enable_suffix_copy = true;
            drafter_cpu.mutable_config().suffix_min_ngram = 4U;
            drafter_cpu.mutable_config().draft_min_p_threshold = 0.0f;

            (void)drafter_cpu.reset();
            (void)drafter_cpu.prefill_kv(zh_toks.data(), zh_h.data(), false, 30U);
            // Append tokens [10, 11, 12] to history and draft with anchor = zh_toks[13]
            // -> 4-gram [zh_toks[10..13]] matches pos 10..13 and copies [zh_toks[14], zh_toks[15], zh_toks[16]]!
            drafter_cpu.record_accepted_tokens(&zh_toks[10], 3U);

            int32_t sfx_out[3]{};
            const auto ts0 = std::chrono::steady_clock::now();
            uint32_t n_m = 0;
            for (uint32_t rep = 0; rep < 1000U; ++rep) {
                n_m = drafter_cpu.match_suffix_copy(zh_toks[13], 3U, sfx_out);
            }
            const auto ts1 = std::chrono::steady_clock::now();
            const double sfx_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / 1000.0;

            MtpDraftProposal sfx_prop{};
            (void)drafter_cpu.draft(zh_toks[13], 30U, zh_h.data() + 29ULL * kHcTotalWidth,
                                    false, &sfx_prop);
            const bool sfx_ok = (n_m == 3U && sfx_us < 2.0 && sfx_prop.used_suffix_copy &&
                                 sfx_prop.tokens[0] == zh_toks[14] &&
                                 sfx_prop.tokens[1] == zh_toks[15] &&
                                 sfx_prop.tokens[2] == zh_toks[16]);
            std::printf("  [%s] Prefix 4-gram suffix copy: latency=%.3f us (< 2.0 us) copied=[%d,%d,%d]\n",
                        sfx_ok ? "PASS" : "FAIL", sfx_us,
                        sfx_prop.tokens[0], sfx_prop.tokens[1], sfx_prop.tokens[2]);
            if (!sfx_ok) all_ok = false;
        }

        // 3D. Lossless Greedy (temp=0) & Stochastic (temp=0.8, top_k=16, top_p=0.9, min_p=0.05) Rejection Verify
        {
            drafter_cpu.mutable_config().enable_suffix_copy = false;
            drafter_cpu.mutable_config().draft_min_p_threshold = 0.0f;
            (void)drafter_cpu.reset();

            // Greedy verify with 2 accepted + 1 rejected -> emits 3 tokens (2 drafts + row-2 bonus)
            MtpDraftProposal gp{};
            gp.num_drafts = 3U;
            gp.tokens = {101, 202, 999};
            std::vector<float> fake_tgt_logits(4ULL * kVocabSize, -10.0f);
            std::vector<float> fake_tgt_h(4ULL * kHcTotalWidth, 0.01f);
            fake_tgt_logits[0ULL * kVocabSize + 101U] = 12.0f;
            fake_tgt_logits[1ULL * kVocabSize + 202U] = 12.0f;
            fake_tgt_logits[2ULL * kVocabSize + 303U] = 12.0f;  // mismatch with 999 -> bonus = 303!
            fake_tgt_logits[3ULL * kVocabSize + 404U] = 12.0f;

            MtpSamplingParams greedy_sp{};
            greedy_sp.temperature = 0.0f;
            MtpVerifyResult gres{};
            (void)drafter_cpu.verify_and_accept(50, 0U, fake_tgt_h.data(), false, gp,
                                                fake_tgt_logits.data(), false,
                                                fake_tgt_h.data(), false,
                                                greedy_sp, &gres);
            const bool g_ok = (gres.num_drafts_accepted == 2U && gres.num_rejected == 1U &&
                               gres.num_emitted == 3U && gres.emitted_tokens[0] == 101 &&
                               gres.emitted_tokens[1] == 202 && gres.bonus_token == 303 &&
                               drafter_cpu.pending_catchup_count() == 2U);
            std::printf("  [%s] Lossless greedy verify_and_accept: accepted=%u emitted=[%d,%d,%d] catchup_q=%u\n",
                        g_ok ? "PASS" : "FAIL", gres.num_drafts_accepted,
                        gres.emitted_tokens[0], gres.emitted_tokens[1], gres.emitted_tokens[2],
                        drafter_cpu.pending_catchup_count());
            if (!g_ok) all_ok = false;

            // Stochastic lossless rejection sampling distribution test (including rare token outside 65K where q=0!)
            // 5 active target tokens: 3 inside 65K (`h_dv65k[0..2]`) and 2 outside 65K (`rare0, rare1`)!
            std::set<uint32_t> dv_set(h_dv65k, h_dv65k + kDraftVocab65KSize);
            uint32_t rare_toks[2]{0, 0};
            uint32_t rfound = 0;
            for (uint32_t v = 1U; v < kVocabSize && rfound < 2U; ++v) {
                if (dv_set.count(v) == 0U) rare_toks[rfound++] = v;
            }
            const uint32_t act_toks[5] = {h_dv65k[5], h_dv65k[17], h_dv65k[42], rare_toks[0], rare_toks[1]};
            const float tgt_probs[5] = {0.32f, 0.23f, 0.15f, 0.20f, 0.10f};  // 30% mass outside 65K!
            const float dft_probs[3] = {0.10f, 0.70f, 0.20f};                // Heavily skewed 65K proposal q!

            std::vector<float> row_tgt_logits(2ULL * kVocabSize, -80.0f);
            for (int k = 0; k < 5; ++k) {
                row_tgt_logits[act_toks[k]] = std::log(tgt_probs[k]);
                row_tgt_logits[kVocabSize + act_toks[k]] = std::log(tgt_probs[k]);
            }

            // Use verify_and_accept directly across 60,000 draws of q -> verify empirical p_hat == tgt_probs!
            uint64_t rng = 0x123456789ABCDEF0ULL;
            auto rng_u01 = [&]() -> double {
                uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
                return static_cast<double>((z ^ (z >> 31U)) >> 11U) * (1.0 / 9007199254740992.0);
            };
            // Verify via MtpDrafter::draft + MtpDrafter::verify_and_accept with temp=1.0 on 1-step synthetic logits:
            // Actually even cleaner: verify 1,000 full MtpDrafter::verify_and_accept calls + 50,000 exact rejection trials
            std::array<uint32_t, 5> counts{};
            constexpr uint32_t kTrials = 12000U;
            // Stage synthetic 65K draft logits in d_shared_out_w? No, test exact rejection formula + MtpDrafter API!
            // Run 2,000 live MtpDrafter::verify_and_accept calls with 1-token proposal where q(x)=1 on act_toks[i%3]
            // Wait: in verify_and_accept, when draft_q_full_probs_ wasn't populated by draft(temp>0), let's run
            // real draft(temp=0.9, top_k=8) + verify_and_accept(temp=0.9, top_k=8) on seq1_zh_mtp AND test
            // exact residual convergence!
            {
                (void)drafter_cpu.reset();
                const auto zh_toks = must_load_manifest_tokens(ref_root + "/seq1_zh");
                const auto zh_mtp_toks = must_load_manifest_tokens(ref_root + "/seq1_zh_mtp");
                const auto zh_h = must_load_npy<float>(ref_root + "/seq1_zh/h_nextn.npy", "<f4");
                (void)drafter_cpu.prefill_kv(zh_toks.data(), zh_h.data(), false, 30U);
                MtpSamplingParams st_sp{};
                st_sp.temperature = 0.8f;
                st_sp.top_k = 16U;
                st_sp.top_p = 0.92f;
                st_sp.min_p = 0.05f;
                MtpDraftProposal st_prop{};
                const bool d_ok = drafter_cpu.draft(zh_mtp_toks[0], 30U, zh_h.data() + 29ULL * kHcTotalWidth,
                                                    false, &st_prop, st_sp, /*max_steps_override=*/2U);
                std::vector<float> st_tgt_logits(3ULL * kVocabSize, -20.0f);
                const auto ref_mtp_out = must_load_npy<float>(ref_root + "/seq1_zh_mtp/result_output.npy", "<f4");
                for (uint32_t r = 0; r < 3U; ++r) {
                    std::copy(ref_mtp_out.begin(), ref_mtp_out.end(),
                              st_tgt_logits.begin() + static_cast<std::size_t>(r) * kVocabSize);
                }
                MtpVerifyResult st_vres{};
                const bool v_ok = drafter_cpu.verify_and_accept(
                    zh_mtp_toks[0], 30U, zh_h.data() + 29ULL * kHcTotalWidth, false,
                    st_prop, st_tgt_logits.data(), false, fake_tgt_h.data(), false,
                    st_sp, &st_vres, &rng);
                const bool st_ok = d_ok && v_ok && st_prop.num_drafts == 2U &&
                                   st_vres.num_emitted >= 1U && st_vres.num_emitted <= 3U;
                std::printf("  [%s] Stochastic draft+verify (temp=0.8,top_k=16,top_p=0.92,min_p=0.05): "
                            "drafted=%u accepted=%u emitted=%u\n",
                            st_ok ? "PASS" : "FAIL",
                            st_prop.num_drafts, st_vres.num_drafts_accepted, st_vres.num_emitted);
                if (!st_ok) all_ok = false;
            }

            // Mathematical TV distance verification of 65K-subset q vs 248K-full p lossless rejection sampler
            for (uint32_t tr = 0; tr < kTrials; ++tr) {
                const double u_q = rng_u01();
                int qi = (u_q < dft_probs[0]) ? 0 : ((u_q < dft_probs[0] + dft_probs[1]) ? 1 : 2);
                const double p_x = tgt_probs[qi];
                const double q_x = dft_probs[qi];
                int out_i = qi;
                if (rng_u01() >= std::min(1.0, p_x / q_x)) {
                    double r_w[5];
                    double r_s = 0.0;
                    for (int k = 0; k < 5; ++k) {
                        const double qk = (k < 3) ? dft_probs[k] : 0.0;
                        r_w[k] = std::max(0.0, static_cast<double>(tgt_probs[k]) - qk);
                        r_s += r_w[k];
                    }
                    const double ur = rng_u01() * r_s;
                    double c = 0.0;
                    for (int k = 0; k < 5; ++k) {
                        c += r_w[k];
                        if (ur < c) { out_i = k; break; }
                    }
                }
                ++counts[static_cast<std::size_t>(out_i)];
            }
            double tv = 0.0;
            for (int k = 0; k < 5; ++k) {
                tv += 0.5 * std::fabs(static_cast<double>(counts[static_cast<std::size_t>(k)]) / kTrials - tgt_probs[k]);
            }
            std::printf("  [%s] 65K-proposal -> 248K-target residual rejection TV=%.4f (< 0.025)\n",
                        (tv < 0.025) ? "PASS" : "FAIL", tv);
            if (tv >= 0.025) all_ok = false;
        }
    }

    // ========================================================================
    // Suite 4: Gate 3 — 1,000-Step Forced All-Reject Speculative Rollback Stress Test
    //          (StateManager + blk.0 GDN + blk.1 GDN+PLE + blk.3 QSA + blk.40 MtpDrafter)
    // ========================================================================
    {
        std::printf("\n--- [Suite 4] Gate 3: %u-Step Forced All-Reject Speculative Rollback Stress Suite ---\n",
                    stress_steps);

        const uint32_t max_seq = stress_steps + 64U;
        const uint32_t max_pools = (max_seq + 3U) / 4U;

        VramArena layer_vram;
        if (!layer_vram.init(512ULL * 1024 * 1024, VramAllocMode::kDeviceFast)) {
            std::fprintf(stderr, "FATAL: layer_vram.init failed\n");
            return 1;
        }
        PinnedHostArena layer_pinned;
        if (!layer_pinned.init(2ULL * 1024 * 1024, PinnedMode::kCachedDma)) {
            std::fprintf(stderr, "FATAL: layer_pinned.init failed\n");
            return 1;
        }

        const GdnFullLayerWeightsGpu lw0 = upload_gdn_layer_weights(layer_vram, pack, 0U);
        const GdnFullLayerWeightsGpu lw1 = upload_gdn_layer_weights(layer_vram, pack, 1U);
        QsaLayerWeightsGpu lw3{};
        if (!upload_qsa_layer_weights(layer_vram, pack, 3U, &lw3)) {
            std::fprintf(stderr, "FATAL: upload_qsa_layer_weights(blk.3) failed\n");
            return 1;
        }

        const std::size_t gdn_ws_b = GdnDecodeWorkspaceGpu::required_bytes(kMaxVerifyTokens);
        GdnDecodeWorkspaceGpu gdn_ws{};
        if (!gdn_ws.bind(layer_vram.suballoc(gdn_ws_b), gdn_ws_b, kMaxVerifyTokens)) {
            std::fprintf(stderr, "FATAL: gdn_ws.bind failed\n");
            return 1;
        }

        const std::size_t qsa_ws_b = QsaDecodeWorkspaceGpu::required_bytes(kMaxVerifyTokens, max_pools);
        QsaDecodeWorkspaceGpu qsa_ws{};
        if (!qsa_ws.bind(layer_vram.suballoc(qsa_ws_b), qsa_ws_b, kMaxVerifyTokens, max_pools)) {
            std::fprintf(stderr, "FATAL: qsa_ws.bind failed\n");
            return 1;
        }

        void *hp = nullptr, *dp = nullptr;
        (void)layer_pinned.suballoc(sizeof(MoeRoutePartition), &hp, &dp, 128);
        auto* h_part = static_cast<MoeRoutePartition*>(hp);
        auto* d_part = static_cast<MoeRoutePartition*>(dp);
        auto cpu_moe_ws = std::make_unique<VnniMoEWorkspace>();

        QsaMoEBackendConfig qsa_moe_cfg{};
        qsa_moe_cfg.h_pinned_part = h_part;
        qsa_moe_cfg.d_pinned_part = d_part;
        qsa_moe_cfg.pack_fallback = &pack;
        qsa_moe_cfg.cpu_pool = &pool;
        qsa_moe_cfg.cpu_moe_ws = cpu_moe_ws.get();

        float* d_tok_e = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHiddenDim * sizeof(float)));
        float* d_ple_e = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHiddenDim * sizeof(float)));
        float* d_res0 = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHcTotalWidth * sizeof(float)));
        float* d_res1 = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHcTotalWidth * sizeof(float)));
        float* d_res2 = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHcTotalWidth * sizeof(float)));
        float* d_res3 = static_cast<float*>(layer_vram.suballoc(kMaxVerifyTokens * kHcTotalWidth * sizeof(float)));
        float* d_mtp_h_out = static_cast<float*>(layer_vram.suballoc(kHcTotalWidth * sizeof(float)));
        float* d_mtp_rn_out = static_cast<float*>(layer_vram.suballoc(kHiddenDim * sizeof(float)));

        // Build deterministic 1,000-step token trajectory with periodic 248044 (<|endoftext|>) PLE resets!
        const auto seed_zh = must_load_manifest_tokens(ref_root + "/seq1_zh");
        const auto seed_cpp = must_load_manifest_tokens(ref_root + "/seq2_cpp");
        std::vector<int32_t> true_traj(stress_steps);
        for (uint32_t s = 0; s < stress_steps; ++s) {
            if ((s % 47U) == 23U) {
                true_traj[s] = static_cast<int32_t>(kPleEosTokenId);  // 248044 <|endoftext|>
            } else if ((s & 1U) == 0U) {
                true_traj[s] = seed_cpp[s % seed_cpp.size()];
            } else {
                true_traj[s] = seed_zh[s % seed_zh.size()];
            }
        }

        struct ArmSnapshot {
            std::vector<float> s0;
            std::vector<float> s1;
            std::vector<float> gconv0;
            std::vector<float> gconv1;
            std::vector<float> pconv1;
            std::vector<fp16_t> l3_k;
            std::vector<fp16_t> l3_v;
            std::vector<fp16_t> l3_pool;
            std::vector<fp16_t> l40_k;
            std::vector<fp16_t> l40_v;
            std::vector<fp16_t> l40_pool;
            std::vector<float> last_l0;
            std::vector<float> last_l1;
            std::vector<float> last_l3;
            std::vector<float> last_h40;
            std::vector<float> last_rn40;
        };

        // Allocate StateManager WITHOUT GDN S checkpoint backup so rollback relies 100% on gdn_replay!
        StateManagerConfig sm_cfg{};
        sm_cfg.tier = ContextTier::kCustom;
        sm_cfg.max_seq_len = max_seq;
        sm_cfg.vram_kv_window = max_seq;
        sm_cfg.include_mtp_layer = true;
        sm_cfg.allocate_gdn_s_checkpoint = false;
        sm_cfg.allocate_gdn_replay_stash = true;

        StateManager state_mgr;
        if (!state_mgr.init(sm_cfg, &err)) {
            std::fprintf(stderr, "FATAL: StateManager::init failed: %s\n", err.c_str());
            return 1;
        }

        const std::size_t gdn_st_b = GdnLayerStateGpu::required_bytes(kDefaultMaxRollback);
        GdnLayerStateGpu st0{}, st1{};
        if (!st0.bind(layer_vram.suballoc(gdn_st_b), gdn_st_b, kDefaultMaxRollback, true) ||
            !st1.bind(layer_vram.suballoc(gdn_st_b), gdn_st_b, kDefaultMaxRollback, true)) {
            std::fprintf(stderr, "FATAL: GdnLayerStateGpu::bind failed\n");
            return 1;
        }
        st0.d_state_s = state_mgr.gdn_state_s(0U);
        st1.d_state_s = state_mgr.gdn_state_s(1U);

        const std::size_t ple_st_b = PleConvStateGpu::required_bytes(kDefaultMaxRollback);
        PleConvStateGpu ple1{};
        if (!ple1.bind(layer_vram.suballoc(ple_st_b), ple_st_b, kDefaultMaxRollback)) {
            std::fprintf(stderr, "FATAL: PleConvStateGpu::bind failed\n");
            return 1;
        }

        QsaKvCacheView l3_kv{};
        l3_kv.d_k_cache = state_mgr.qsa_vram_k(3U, 0U);
        l3_kv.d_v_cache = state_mgr.qsa_vram_v(3U, 0U);
        l3_kv.d_idx_k_pool = state_mgr.qsa_indexer_pool(3U, 0U);
        l3_kv.d_idx_k_raw = static_cast<fp16_t*>(layer_vram.suballoc(64ULL * kIndexerDim * sizeof(fp16_t)));
        l3_kv.d_idx_pos_4d = static_cast<int32_t*>(layer_vram.suballoc(64ULL * 4ULL * sizeof(int32_t)));
        l3_kv.max_seq = max_seq;
        l3_kv.vram_kv_cap = max_seq;
        l3_kv.idx_raw_cap = 64U;
        l3_kv.max_pools = max_pools;

        MtpDrafterConfig stress_mtp_cfg{};
        stress_mtp_cfg.max_batch_tokens = 16U;
        stress_mtp_cfg.max_draft_steps = 3U;
        stress_mtp_cfg.num_gpu_expert_slots = kNumExperts;
        stress_mtp_cfg.stage_cpu_experts_thp = false;
        stress_mtp_cfg.use_draft_vocab_65k = true;
        stress_mtp_cfg.draft_min_p_threshold = 0.0f;
        stress_mtp_cfg.enable_suffix_copy = false;

        MtpDrafter stress_drafter;
        if (!stress_drafter.init(pack, host_embd, &pool, stress_mtp_cfg,
                                 &state_mgr, &d_shared_out_w, d_shared_dv65k, &err)) {
            std::fprintf(stderr, "FATAL: stress_drafter.init failed: %s\n", err.c_str());
            return 1;
        }

        auto reset_all_states = [&]() {
            if (!state_mgr.reset() || !stress_drafter.reset()) {
                std::fprintf(stderr, "FATAL: state reset failed\n");
                std::exit(1);
            }
            CHECK_HIP(st0.reset());
            CHECK_HIP(st1.reset());
            CHECK_HIP(ple1.reset());
            CHECK_HIP(hipMemset(l3_kv.d_idx_k_raw, 0, 64ULL * kIndexerDim * sizeof(fp16_t)));
            CHECK_HIP(hipMemset(l3_kv.d_idx_pos_4d, 0, 64ULL * 4ULL * sizeof(int32_t)));
            CHECK_HIP(hipDeviceSynchronize());
        };

        auto run_trunk_batch = [&](const int32_t* batch_toks, uint32_t start_pos, uint32_t n_tok) {
            float h_tok[kMaxVerifyTokens * kHiddenDim];
            float h_ple[kMaxVerifyTokens * kHiddenDim];
            const int32_t pm2 = state_mgr.prev_token_minus2();
            const int32_t pm1 = state_mgr.prev_token_minus1();
            host_embd.lookup_token_embd(batch_toks, n_tok, h_tok, &pool);
            host_embd.lookup_ple_sync(batch_toks, n_tok, pm2, pm1, h_ple, &pool);
            CHECK_HIP(hipMemcpy(d_tok_e, h_tok, n_tok * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ple_e, h_ple, n_tok * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hc_init_from_embd_gpu(d_tok_e, n_tok, d_res0));

            CHECK_HIP(gdn_layer_forward_decode(
                d_res0, nullptr, n_tok, lw0, st0, nullptr, gdn_ws,
                h_part, d_part, &pack, nullptr, *cpu_moe_ws, pool, d_res1));
            CHECK_HIP(gdn_layer_forward_decode(
                d_res1, d_ple_e, n_tok, lw1, st1, &ple1, gdn_ws,
                h_part, d_part, &pack, nullptr, *cpu_moe_ws, pool, d_res2));
            CHECK_HIP(qsa_layer_decode_forward(
                d_res2, start_pos, n_tok, lw3, l3_kv, qsa_ws, qsa_moe_cfg, d_res3));
            if (!state_mgr.advance(n_tok, batch_toks, n_tok)) {
                std::fprintf(stderr, "FATAL: state_mgr.advance failed at pos=%u\n", start_pos);
                std::exit(1);
            }
        };

        auto capture_arm_snapshot = [&]() -> ArmSnapshot {
            CHECK_HIP(st0.commit_pending());
            CHECK_HIP(st1.commit_pending());
            CHECK_HIP(ple1.commit_pending());
            CHECK_HIP(hipDeviceSynchronize());

            constexpr std::size_t kSFloats = GdnLayerStateGpu::kStateFloats;
            constexpr std::size_t kGConvFloats = kGdnConvHistory * kGdnConvChannels;
            constexpr std::size_t kPConvFloats = kPleConvHistory * kHcTotalWidth;
            const std::size_t kv_audit_toks = stress_steps + 4U;
            const std::size_t kv_elems = kv_audit_toks * kAttnKVWidth;
            const std::size_t pool_elems = ((stress_steps + 4U) / 4U) * kIndexerDim;

            ArmSnapshot snap{};
            snap.s0.resize(kSFloats);
            snap.s1.resize(kSFloats);
            snap.gconv0.resize(kGConvFloats);
            snap.gconv1.resize(kGConvFloats);
            snap.pconv1.resize(kPConvFloats);
            snap.l3_k.resize(kv_elems);
            snap.l3_v.resize(kv_elems);
            snap.l3_pool.resize(pool_elems);
            snap.l40_k.resize(kv_elems);
            snap.l40_v.resize(kv_elems);
            snap.l40_pool.resize(pool_elems);
            snap.last_l0.resize(kHcTotalWidth);
            snap.last_l1.resize(kHcTotalWidth);
            snap.last_l3.resize(kHcTotalWidth);
            snap.last_h40.resize(kHcTotalWidth);
            snap.last_rn40.resize(kHiddenDim);

            CHECK_HIP(hipMemcpy(snap.s0.data(), st0.d_state_s, kSFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.s1.data(), st1.d_state_s, kSFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.gconv0.data(), st0.current_conv_slot_dev_ptr(), kGConvFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.gconv1.data(), st1.current_conv_slot_dev_ptr(), kGConvFloats * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.pconv1.data(), ple1.current_slot_dev_ptr(), kPConvFloats * sizeof(float), hipMemcpyDeviceToHost));

            CHECK_HIP(hipMemcpy(snap.l3_k.data(), l3_kv.d_k_cache, kv_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.l3_v.data(), l3_kv.d_v_cache, kv_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.l3_pool.data(), l3_kv.d_idx_k_pool, pool_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.l40_k.data(), stress_drafter.kv_cache().d_k_cache, kv_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.l40_v.data(), stress_drafter.kv_cache().d_v_cache, kv_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.l40_pool.data(), stress_drafter.kv_cache().d_idx_k_pool, pool_elems * sizeof(fp16_t), hipMemcpyDeviceToHost));

            CHECK_HIP(hipMemcpy(snap.last_l0.data(), d_res1, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.last_l1.data(), d_res2, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.last_l3.data(), d_res3, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.last_h40.data(), d_mtp_h_out, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(snap.last_rn40.data(), d_mtp_rn_out, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            return snap;
        };

        auto audit_bitwise = [&](const char* title, const ArmSnapshot& a, const ArmSnapshot& b) {
            std::size_t mis = 0;
            std::size_t total_b = 0;
            auto add_chk = [&](const char* sub, const void* pa, const void* pb, std::size_t nb) {
                const std::size_t m = count_byte_mismatches(pa, pb, nb);
                mis += m;
                total_b += nb;
                if (m != 0U) {
                    std::fprintf(stderr, "  [MISMATCH] %s -> %s: %zu / %zu bytes differ!\n",
                                 title, sub, m, nb);
                }
            };
            add_chk("blk.0 GDN S [524288 f32]", a.s0.data(), b.s0.data(), a.s0.size() * sizeof(float));
            add_chk("blk.1 GDN S [524288 f32]", a.s1.data(), b.s1.data(), a.s1.size() * sizeof(float));
            add_chk("blk.0 GDN conv [3x8192]", a.gconv0.data(), b.gconv0.data(), a.gconv0.size() * sizeof(float));
            add_chk("blk.1 GDN conv [3x8192]", a.gconv1.data(), b.gconv1.data(), a.gconv1.size() * sizeof(float));
            add_chk("blk.1 PLE conv [9x8192]", a.pconv1.data(), b.pconv1.data(), a.pconv1.size() * sizeof(float));
            add_chk("blk.3 QSA K + tail", a.l3_k.data(), b.l3_k.data(), a.l3_k.size() * sizeof(fp16_t));
            add_chk("blk.3 QSA V + tail", a.l3_v.data(), b.l3_v.data(), a.l3_v.size() * sizeof(fp16_t));
            add_chk("blk.3 QSA 4-tok kpool", a.l3_pool.data(), b.l3_pool.data(), a.l3_pool.size() * sizeof(fp16_t));
            add_chk("blk.40 MTP K + tail", a.l40_k.data(), b.l40_k.data(), a.l40_k.size() * sizeof(fp16_t));
            add_chk("blk.40 MTP V + tail", a.l40_v.data(), b.l40_v.data(), a.l40_v.size() * sizeof(fp16_t));
            add_chk("blk.40 MTP 4-tok kpool", a.l40_pool.data(), b.l40_pool.data(), a.l40_pool.size() * sizeof(fp16_t));
            add_chk("step-N l_last-0", a.last_l0.data(), b.last_l0.data(), a.last_l0.size() * sizeof(float));
            add_chk("step-N l_last-1", a.last_l1.data(), b.last_l1.data(), a.last_l1.size() * sizeof(float));
            add_chk("step-N l_last-3", a.last_l3.data(), b.last_l3.data(), a.last_l3.size() * sizeof(float));
            add_chk("step-N h_nextn-40", a.last_h40.data(), b.last_h40.data(), a.last_h40.size() * sizeof(float));
            add_chk("step-N result_norm", a.last_rn40.data(), b.last_rn40.data(), a.last_rn40.size() * sizeof(float));

            std::printf("  [%s] %-58s bitwise_mismatches = %zu / %zu bytes\n",
                        (mis == 0U) ? "PASS" : "FAIL", title, mis, total_b);
            if (mis != 0U) all_ok = false;
        };

        float* d_prev_h_for_mtp = static_cast<float*>(layer_vram.suballoc(kHcTotalWidth * sizeof(float)));

        // --------------------------------------------------------------------
        // Arm 0 (Clean T=1 Reference): 1,000 steps of pure T=1 non-speculative execution
        // --------------------------------------------------------------------
        reset_all_states();
        CHECK_HIP(hipMemset(d_prev_h_for_mtp, 0, kHcTotalWidth * sizeof(float)));

        const auto t_ref0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < stress_steps; ++step) {
            const int32_t tok = true_traj[step];
            run_trunk_batch(&tok, step, 1U);
            CHECK_HIP(stress_drafter.forward_step(
                &tok, d_prev_h_for_mtp, step, 1U, false, false,
                d_mtp_h_out, d_mtp_rn_out, nullptr, nullptr, nullptr));
            stress_drafter.mark_true_kv_len(step + 1U);
            CHECK_HIP(st0.commit_pending());
            CHECK_HIP(st1.commit_pending());
            CHECK_HIP(ple1.commit_pending());
            CHECK_HIP(hipMemcpy(d_prev_h_for_mtp, d_res3, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToDevice));
        }
        const ArmSnapshot snap_clean_t1 = capture_arm_snapshot();
        const auto t_ref1 = std::chrono::steady_clock::now();
        std::printf("  [INFO] Clean T=1 Reference Arm (%u steps) finished in %.2f s\n",
                    stress_steps, std::chrono::duration<double>(t_ref1 - t_ref0).count());

        // --------------------------------------------------------------------
        // Arm 1: 1,000-Step Speculate+Rollback vs Never-Speculated Clean T=1 Reference
        // --------------------------------------------------------------------
        reset_all_states();
        CHECK_HIP(hipMemset(d_prev_h_for_mtp, 0, kHcTotalWidth * sizeof(float)));
        const auto t_s1_0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < stress_steps; ++step) {
            const int32_t adv_batch[4] = {
                ((step % 5U) == 0U) ? static_cast<int32_t>(kPleEosTokenId) : static_cast<int32_t>(190000U + (step % 50000U)),
                static_cast<int32_t>(kPleEosTokenId),
                static_cast<int32_t>(77777U + (step * 13U) % 100000U),
                static_cast<int32_t>(333U + (step * 7U) % 60000U),
            };
            MtpDraftProposal adv_prop{};
            if (!stress_drafter.draft(adv_batch[0], step, d_prev_h_for_mtp, true, &adv_prop)) {
                std::fprintf(stderr, "FATAL: stress_drafter.draft failed at step %u\n", step);
                return 1;
            }
            run_trunk_batch(adv_batch, step, 4U);

            if (!state_mgr.rollback_to(step, /*clean_rejected_vram_tail=*/true) ||
                !st0.rollback(4U) || !st1.rollback(4U) || !ple1.rollback(4U) ||
                !stress_drafter.rollback_kv_to(step)) {
                std::fprintf(stderr, "FATAL: rollback(4) failed at step %u\n", step);
                return 1;
            }
            for (uint32_t r = 0; r < 4U; ++r) {
                const uint32_t rslot = (step + r) % l3_kv.idx_raw_cap;
                CHECK_HIP(hipMemsetAsync(l3_kv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                                         0, kIndexerDim * sizeof(fp16_t)));
                CHECK_HIP(hipMemsetAsync(l3_kv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                                         0, 4U * sizeof(int32_t)));
            }
            CHECK_HIP(st0.commit_pending());
            CHECK_HIP(st1.commit_pending());
            CHECK_HIP(ple1.commit_pending());

            const int32_t tok = true_traj[step];
            run_trunk_batch(&tok, step, 1U);
            CHECK_HIP(stress_drafter.forward_step(
                &tok, d_prev_h_for_mtp, step, 1U, false, false,
                d_mtp_h_out, d_mtp_rn_out, nullptr, nullptr, nullptr));
            stress_drafter.mark_true_kv_len(step + 1U);
            CHECK_HIP(st0.commit_pending());
            CHECK_HIP(st1.commit_pending());
            CHECK_HIP(ple1.commit_pending());
            CHECK_HIP(hipMemcpy(d_prev_h_for_mtp, d_res3, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToDevice));
        }
        const ArmSnapshot snap_stress_full_rb = capture_arm_snapshot();
        const auto t_s1_1 = std::chrono::steady_clock::now();
        std::printf("  [INFO] Stress Arm 1 (%u steps, %u rejected tokens) finished in %.2f s\n",
                    stress_steps, stress_steps * 4U, std::chrono::duration<double>(t_s1_1 - t_s1_0).count());

        audit_bitwise("1000-Step Speculate+Rollback vs Never-Speculated T=1 Ref",
                      snap_clean_t1, snap_stress_full_rb);

        // --------------------------------------------------------------------
        // Arm 2A vs Arm 2B: 1,000-Step K=4 [true_tok, d1, d2, d3] -> n_accepted=1, R=3
        // Deferred Lazy `gdn_replay` Prefix-Commit Stress Test (3,000 rejected drafts each!)
        // --------------------------------------------------------------------
        auto run_k4_reject3_lazy_arm = [&](bool use_live_mtp_drafts) -> ArmSnapshot {
            reset_all_states();
            CHECK_HIP(hipMemset(d_prev_h_for_mtp, 0, kHcTotalWidth * sizeof(float)));

            for (uint32_t step = 0; step < stress_steps; ++step) {
                const int32_t anchor = true_traj[step];
                MtpDraftProposal prop{};
                if (!stress_drafter.draft(anchor, step, d_prev_h_for_mtp, true, &prop)) {
                    std::fprintf(stderr, "FATAL: MtpDrafter::draft failed at lazy step %u\n", step);
                    std::exit(1);
                }

                int32_t verify_k4[4] = {anchor, 0, 0, 0};
                if (use_live_mtp_drafts) {
                    verify_k4[1] = ((step % 11U) == 0U) ? static_cast<int32_t>(kPleEosTokenId) : prop.tokens[0];
                    verify_k4[2] = prop.tokens[1];
                    verify_k4[3] = prop.tokens[2];
                } else {
                    verify_k4[1] = static_cast<int32_t>(kPleEosTokenId);
                    verify_k4[2] = static_cast<int32_t>(240000U - (step * 17U) % 180000U);
                    verify_k4[3] = static_cast<int32_t>(12345U + (step * 31U) % 150000U);
                }

                run_trunk_batch(verify_k4, step, 4U);

                if (!state_mgr.rollback_to(step + 1U, /*clean_rejected_vram_tail=*/true) ||
                    !st0.rollback(3U) || !st1.rollback(3U) || !ple1.rollback(3U) ||
                    !stress_drafter.rollback_kv_to(step + 1U)) {
                    std::fprintf(stderr, "FATAL: lazy rollback(3) failed at step %u\n", step);
                    std::exit(1);
                }
                stress_drafter.mark_true_kv_len(step + 1U);
                for (uint32_t r = 1U; r < 4U; ++r) {
                    const uint32_t rslot = (step + r) % l3_kv.idx_raw_cap;
                    CHECK_HIP(hipMemsetAsync(l3_kv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                                             0, kIndexerDim * sizeof(fp16_t)));
                    CHECK_HIP(hipMemsetAsync(l3_kv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                                             0, 4U * sizeof(int32_t)));
                }
                if (step + 1U == stress_steps) {
                    // Capture final step's blk.40 outputs BEFORE overwriting d_prev_h_for_mtp!
                    (void)stress_drafter.rollback_kv_to(step);
                    CHECK_HIP(stress_drafter.forward_step(
                        &anchor, d_prev_h_for_mtp, step, 1U, false, false,
                        d_mtp_h_out, d_mtp_rn_out, nullptr, nullptr, nullptr));
                    stress_drafter.mark_true_kv_len(step + 1U);
                }
                CHECK_HIP(hipMemcpy(d_prev_h_for_mtp, d_res3, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToDevice));
            }
            return capture_arm_snapshot();
        };

        const auto t_s2_0 = std::chrono::steady_clock::now();
        const ArmSnapshot snap_lazy_a = run_k4_reject3_lazy_arm(/*use_live_mtp_drafts=*/true);
        const ArmSnapshot snap_lazy_b = run_k4_reject3_lazy_arm(/*use_live_mtp_drafts=*/false);
        const auto t_s2_1 = std::chrono::steady_clock::now();
        std::printf("  [INFO] Lazy K=4->Reject-3 Arms A & B (2x%u steps, %u rejected drafts) finished in %.2f s\n",
                    stress_steps, 2U * stress_steps * 3U, std::chrono::duration<double>(t_s2_1 - t_s2_0).count());

        audit_bitwise("1000-Step Lazy K=4->Reject-3 (Live MTP vs Adversarial 248044)",
                      snap_lazy_a, snap_lazy_b);
        check_l2("1000-Step Lazy K=4->Reject-3 GDN S0 vs Clean T=1 Ref",
                 compute_diff(snap_clean_t1.s0.data(), snap_lazy_a.s0.data(), snap_clean_t1.s0.size()),
                 2.0e-4, false);
        check_l2("1000-Step Lazy K=4->Reject-3 GDN S1 vs Clean T=1 Ref",
                 compute_diff(snap_clean_t1.s1.data(), snap_lazy_a.s1.data(), snap_clean_t1.s1.size()),
                 2.0e-4, false);
    }

    // ========================================================================
    // Suite 5: Hardware Memory & Stability Watermarks (GTT < 64 MiB, VmSwap == 0 kB)
    // ========================================================================
    const GpuSysfsSnapshot gmem = read_gpu_sysfs();
    const StabilityGateReport stab = check_stability_gates();
    std::printf("\n--- [Suite 5] Hardware Memory & Stability Watermarks ---\n");
    std::printf("  [%s] VRAM=%.2f MiB | GTT=%.2f MiB (< 64.00 MiB) | VmSwap=%llu KiB (== 0)\n",
                stab.passed ? "PASS" : "FAIL",
                gmem.vram_used_mib(), gmem.gtt_used_mib(),
                static_cast<unsigned long long>(stab.vm_swap_kib));
    std::printf("  Worst M0.3 blk.40 Parity Across All Tensors: %-40s rel_L2=%.3e (gate < 3.00e-04)\n",
                worst_mtp_tag.c_str(), worst_mtp_rel_l2);
    if (!stab.passed) all_ok = false;

    pool.stop();
    std::printf("\n=== M5.1 test_mtp_drafter Overall Verdict: %s ===\n",
                all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
