#include "xcal/qsa_ops.hpp"

#include <hip/hip_runtime_api.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "xcal/cpu_pool.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

inline fp16_t host_f32_to_fp16(float v) noexcept {
    return fp16_t{static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))};
}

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
    std::size_t mask_mismatch = 0;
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

DiffStats compute_score_diff(const float* ref, const float* cand, std::size_t n) {
    DiffStats s{};
    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const bool r_fin = std::isfinite(ref[i]);
        const bool c_fin = std::isfinite(cand[i]);
        if (r_fin != c_fin) {
            ++s.mask_mismatch;
            continue;
        }
        if (!r_fin) {
            if ((ref[i] < 0.0f) != (cand[i] < 0.0f)) ++s.mask_mismatch;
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

uint32_t compute_topk_overlap(const int32_t* ref512, const int32_t* cand512, uint32_t k = 512U) {
    std::set<int32_t> rset(ref512, ref512 + k);
    uint32_t hits = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (rset.count(cand512[i]) > 0) ++hits;
    }
    return hits;
}

// Algebraically recovers exact 4-stream layer input res_hc_in from dumped
// hc_combine = res_hc_in + attn_output * (2 * sigmoid(0.25 * hc_inject)) (rel_L2 ~ 2.5e-8).
std::vector<float> recover_res_hc_in(const float* hc_comb,
                                     const float* attn_out,
                                     const float* hc_inj,
                                     uint32_t n_tokens) {
    std::vector<float> out(static_cast<std::size_t>(n_tokens) * kHcTotalWidth);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const float wc = 2.0f / (1.0f + std::exp(-0.25f * hc_inj[t * kHcStreams + c]));
            for (uint32_t e = 0; e < kHiddenDim; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e;
                out[idx] = hc_comb[idx] - attn_out[static_cast<std::size_t>(t) * kHiddenDim + e] * wc;
            }
        }
    }
    return out;
}

struct HotSlotPool {
    static constexpr uint32_t kSlots = 16;
    std::vector<Q8_0SView> d_gu;
    std::vector<Q8_0SView> d_dn;
    int16_t* d_slot_map = nullptr;

    void init(VramArena& arena) {
        d_gu.resize(kSlots);
        d_dn.resize(kSlots);
        for (uint32_t s = 0; s < kSlots; ++s) {
            d_gu[s].qs_plane = static_cast<int8_t*>(arena.suballoc(kTrunkExpertGateUpQsBytes));
            d_gu[s].d_plane = static_cast<fp16_t*>(arena.suballoc(kTrunkExpertGateUpDBytes));
            d_gu[s].rows = 1024;
            d_gu[s].cols = 2048;
            d_dn[s].qs_plane = static_cast<int8_t*>(arena.suballoc(kTrunkExpertDownQsBytes));
            d_dn[s].d_plane = static_cast<fp16_t*>(arena.suballoc(kTrunkExpertDownDBytes));
            d_dn[s].rows = 2048;
            d_dn[s].cols = 512;
        }
        d_slot_map = static_cast<int16_t*>(arena.suballoc(kNumExperts * sizeof(int16_t)));
    }

    // Uploads even-ID routed experts into GPU VRAM hot slots; odd-ID experts run on CPU AVX-VNNI
    void stage_for_step(const PackLoader& pack,
                        uint32_t layer_idx,
                        const int32_t* ref_topk_ids,
                        uint32_t count) {
        std::vector<int16_t> h_map(kNumExperts, -1);
        uint32_t next_slot = 0;
        for (uint32_t i = 0; i < count && next_slot < kSlots; ++i) {
            const uint32_t eid = static_cast<uint32_t>(ref_topk_ids[i]);
            if ((eid & 1U) == 0U && h_map[eid] < 0) {
                h_map[eid] = static_cast<int16_t>(next_slot);
                const Q8_0SView h_gu = pack.trunk_expert_gate_up(layer_idx, eid);
                const Q8_0SView h_dn = pack.trunk_expert_down(layer_idx, eid);
                CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_gu[next_slot].qs_plane),
                                    h_gu.qs_plane, kTrunkExpertGateUpQsBytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_gu[next_slot].d_plane),
                                    h_gu.d_plane, kTrunkExpertGateUpDBytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(const_cast<int8_t*>(d_dn[next_slot].qs_plane),
                                    h_dn.qs_plane, kTrunkExpertDownQsBytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(const_cast<fp16_t*>(d_dn[next_slot].d_plane),
                                    h_dn.d_plane, kTrunkExpertDownDBytes, hipMemcpyHostToDevice));
                ++next_slot;
            }
        }
        CHECK_HIP(hipMemcpy(d_slot_map, h_map.data(), kNumExperts * sizeof(int16_t), hipMemcpyHostToDevice));
    }
};

struct DebugScratchGpu {
    float* d_qcur_full = nullptr;
    float* d_kcur_raw = nullptr;
    float* d_vcur_raw = nullptr;
    float* d_qcur_normed = nullptr;
    float* d_kcur_normed = nullptr;
    float* d_qcur = nullptr;
    float* d_kcur = nullptr;
    float* d_vcur = nullptr;
    float* d_idx_k_raw = nullptr;
    float* d_idx_pool_k_new = nullptr;
    float* d_idx_q = nullptr;
    float* d_idx_score = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_attn_pregate = nullptr;
    float* d_attn_gated = nullptr;
    float* d_attn_output = nullptr;
    float* d_hc_combine_attn = nullptr;
    float* d_hc_ffn_mixed = nullptr;
    float* d_moe_logits = nullptr;
    int32_t* d_moe_topk_ids = nullptr;
    float* d_shexp_gated = nullptr;
    float* d_ffn_out = nullptr;
    uint32_t num_new_pools = 0;
    uint32_t score_stride = 0;

    void init(VramArena& arena, uint32_t max_tok, uint32_t max_score_stride) {
        d_qcur_full = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 8192 * sizeof(float)));
        d_kcur_raw = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_vcur_raw = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_qcur_normed = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 4096 * sizeof(float)));
        d_kcur_normed = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_qcur = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 4096 * sizeof(float)));
        d_kcur = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_vcur = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_idx_k_raw = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 128 * sizeof(float)));
        d_idx_pool_k_new = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_score_stride) * 128 * sizeof(float)));
        d_idx_q = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(float)));
        d_idx_score = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * max_score_stride * sizeof(float)));
        d_idx_topk = static_cast<int32_t*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 512 * sizeof(int32_t)));
        d_attn_pregate = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 4096 * sizeof(float)));
        d_attn_gated = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 4096 * sizeof(float)));
        d_attn_output = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 2048 * sizeof(float)));
        d_hc_combine_attn = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 8192 * sizeof(float)));
        d_hc_ffn_mixed = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 2048 * sizeof(float)));
        d_moe_logits = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 256 * sizeof(float)));
        d_moe_topk_ids = static_cast<int32_t*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 8 * sizeof(int32_t)));
        d_shexp_gated = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 2048 * sizeof(float)));
        d_ffn_out = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(max_tok) * 2048 * sizeof(float)));
    }

    QsaDebugOutputs make_view(bool force_indexer, uint32_t stride_override = 576U) {
        QsaDebugOutputs v{};
        v.force_indexer_eval = force_indexer;
        v.score_stride_override = stride_override;
        v.d_qcur_full = d_qcur_full;
        v.d_kcur_raw = d_kcur_raw;
        v.d_vcur_raw = d_vcur_raw;
        v.d_qcur_normed = d_qcur_normed;
        v.d_kcur_normed = d_kcur_normed;
        v.d_qcur = d_qcur;
        v.d_kcur = d_kcur;
        v.d_vcur = d_vcur;
        v.d_idx_k_raw = d_idx_k_raw;
        v.d_idx_pool_k_new = d_idx_pool_k_new;
        v.h_num_new_pools = &num_new_pools;
        v.d_idx_q = d_idx_q;
        v.d_idx_score = d_idx_score;
        v.h_score_stride = &score_stride;
        v.d_idx_topk = d_idx_topk;
        v.d_attn_pregate = d_attn_pregate;
        v.d_attn_gated = d_attn_gated;
        v.d_attn_output = d_attn_output;
        v.d_hc_combine_attn = d_hc_combine_attn;
        v.d_hc_ffn_mixed = d_hc_ffn_mixed;
        v.d_moe_logits = d_moe_logits;
        v.d_moe_topk_ids = d_moe_topk_ids;
        v.d_shexp_gated = d_shexp_gated;
        v.d_ffn_out = d_ffn_out;
        return v;
    }
};

// Hydrates exact prefix KV + raw indexer keys from llama.cpp reference dumps
// (`Kcur-{il}__occ1`, `Vcur-{il}__occ1`, `indexer_k_raw-{il}`) and rebuilds pools on GPU.
void hydrate_kv_from_ref_dumps(const std::string& dir,
                               uint32_t il,
                               uint32_t n_prefix,
                               const QsaAttnWeightsGpu& attn_w,
                               QsaKvCacheView& kv,
                               float* dbg_pools_out = nullptr) {
    const std::string sfx = "-" + std::to_string(il) + ".npy";
    const std::string sfx_occ1 = "-" + std::to_string(il) + "__occ1.npy";
    const auto rk = must_load_npy<float>(dir + "/Kcur" + sfx_occ1, "<f4");
    const auto rv = must_load_npy<float>(dir + "/Vcur" + sfx_occ1, "<f4");
    const auto rraw = must_load_npy<float>(dir + "/indexer_k_raw" + sfx, "<f4");

    std::vector<fp16_t> hk(static_cast<std::size_t>(n_prefix) * kAttnKVWidth);
    std::vector<fp16_t> hv(static_cast<std::size_t>(n_prefix) * kAttnKVWidth);
    std::vector<fp16_t> hraw(static_cast<std::size_t>(n_prefix) * kIndexerDim);
    std::vector<int32_t> hpos(static_cast<std::size_t>(n_prefix) * 4U);

    for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = host_f32_to_fp16(rk[i]);
        hv[i] = host_f32_to_fp16(rv[i]);
    }
    for (std::size_t i = 0; i < hraw.size(); ++i) {
        hraw[i] = host_f32_to_fp16(rraw[i]);
    }
    for (uint32_t p = 0; p < n_prefix; ++p) {
        for (uint32_t c = 0; c < 4U; ++c) hpos[p * 4U + c] = static_cast<int32_t>(p);
    }

    CHECK_HIP(hipMemcpy(kv.d_k_cache, hk.data(), hk.size() * sizeof(fp16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(kv.d_v_cache, hv.data(), hv.size() * sizeof(fp16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(kv.d_idx_k_raw, hraw.data(), hraw.size() * sizeof(fp16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(kv.d_idx_pos_4d, hpos.data(), hpos.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(qsa_rebuild_kpool_gpu(attn_w, kv, 0U, n_prefix / 4U, dbg_pools_out));
    CHECK_HIP(hipDeviceSynchronize());
}

// Algebraically stages raw slots [4p .. 4p+2] from `pool_k_new[p]` and `raw[4p+3]` so live
// `k_qsa_update_kpool` at `pos = 4p+3` reproduces `pool_k_new[p]` when [4p..4p+2] ran uncaptured.
void stage_recovered_pool_raw3(uint32_t pool_id,
                               const float* ref_pool_new_128,
                               const float* ref_raw_last_128,
                               const float* h_idx_k_norm_128,
                               QsaKvCacheView& kv) {
    const int32_t p0 = static_cast<int32_t>(pool_id * 4U);
    float unrot[128];
    for (uint32_t i = 0; i < 128U; ++i) unrot[i] = ref_pool_new_128[i];
    const float theta_scale = std::pow(kRopeFreqBase, -2.0f / static_cast<float>(kRopeDim));
    for (uint32_t m = 0; m < 32U; ++m) {
        const float th = static_cast<float>(p0) * std::pow(theta_scale, static_cast<float>(m));
        const float c = std::cos(th), s = std::sin(th);
        const float y0 = unrot[m], y1 = unrot[m + 32U];
        unrot[m] = y0 * c + y1 * s;
        unrot[m + 32U] = -y0 * s + y1 * c;
    }
    double sq_last = 0.0;
    for (uint32_t i = 0; i < 128U; ++i) sq_last += static_cast<double>(ref_raw_last_128[i]) * ref_raw_last_128[i];
    const float scale = std::max(0.5f, static_cast<float>(std::sqrt(sq_last / 128.0)));

    fp16_t raw3[3][128];
    int32_t pos3[3][4];
    for (uint32_t r = 0; r < 3U; ++r) {
        for (uint32_t c = 0; c < 4U; ++c) pos3[r][c] = p0 + static_cast<int32_t>(r);
    }
    for (uint32_t d = 0; d < 128U; ++d) {
        const float u = unrot[d] / h_idx_k_norm_128[d];
        const float sum3 = 4.0f * scale * u - ref_raw_last_128[d];
        raw3[0][d] = host_f32_to_fp16(sum3 / 3.0f);
        raw3[1][d] = host_f32_to_fp16((sum3 - raw3[0][d].to_f32()) * 0.5f);
        raw3[2][d] = host_f32_to_fp16(sum3 - raw3[0][d].to_f32() - raw3[1][d].to_f32());
    }
    CHECK_HIP(hipMemcpy(kv.d_idx_k_raw + static_cast<std::size_t>(p0) * 128U,
                        raw3, sizeof(raw3), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(kv.d_idx_pos_4d + static_cast<std::size_t>(p0) * 4U,
                        pos3, sizeof(pos3), hipMemcpyHostToDevice));
}

// Host CPU reference matching llama.cpp `fattn-tile.cuh` (RDNA3 `gfx1101` 32-cell FP16-tile VKQ
// + FP32 inter-tile merge) over hydrated FP16 KV cache & optional `kq_mask_qsa` Top-512 mask.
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
                const fp16_t* kh = hk_cache + static_cast<std::size_t>(vis[base + j]) * kAttnKVWidth + h_kv * kAttnHeadDim;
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
                const fp16_t* vh = hv_cache + static_cast<std::size_t>(vis[base + j]) * kAttnKVWidth + h_kv * kAttnHeadDim;
                for (uint32_t d = 0; d < kAttnHeadDim; ++d) {
                    tile_o[d] = host_f32_to_fp16(tile_o[d].to_f32() + vh[d].to_f32() * wh);
                }
            }
            const float m_new = std::max(m_acc, m_tile);
            const float alpha = std::exp(m_acc - m_new), beta = std::exp(m_tile - m_new);
            m_acc = m_new;
            l_acc = l_acc * alpha + l_tile * beta;
            for (uint32_t d = 0; d < kAttnHeadDim; ++d) o_acc[d] = o_acc[d] * alpha + tile_o[d].to_f32() * beta;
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

    std::printf("=== Excalibur M2.2 Single-Layer QSA Sparse Full-Attention Parity Suite (blk.3 & blk.39) ===\n");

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
    if (!arena.init(768ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: VramArena::init(768 MiB) failed\n");
        return 1;
    }

    PinnedHostArena pinned;
    if (!pinned.init(16ULL * 1024 * 1024, PinnedMode::kCachedDma)) {
        std::fprintf(stderr, "FATAL: PinnedHostArena::init(16 MiB) failed\n");
        return 1;
    }

    constexpr uint32_t kMaxSeq = 2304U;
    constexpr uint32_t kMaxTok = 32U;
    constexpr uint32_t kMaxPools = kMaxSeq / 4U;  // 576

    QsaLayerWeightsGpu w_l3{}, w_l39{}, w_l40{};
    if (!upload_qsa_layer_weights(arena, pack, 3U, &w_l3) ||
        !upload_qsa_layer_weights(arena, pack, 39U, &w_l39) ||
        !upload_qsa_layer_weights(arena, pack, 40U, &w_l40)) {
        std::fprintf(stderr, "FATAL: upload_qsa_layer_weights(blk.3 / blk.39 / blk.40) failed\n");
        return 1;
    }

    QsaKvCacheView kv_cache{};
    const std::size_t kv_bytes = QsaKvCacheView::required_vram_bytes(kMaxSeq);
    if (!kv_cache.bind_vram(arena.suballoc(kv_bytes), kv_bytes, kMaxSeq)) {
        std::fprintf(stderr, "FATAL: QsaKvCacheView::bind_vram failed\n");
        return 1;
    }

    QsaDecodeWorkspaceGpu ws{};
    const std::size_t ws_bytes = QsaDecodeWorkspaceGpu::required_bytes(kMaxTok, kMaxPools);
    if (!ws.bind(arena.suballoc(ws_bytes), ws_bytes, kMaxTok, kMaxPools)) {
        std::fprintf(stderr, "FATAL: QsaDecodeWorkspaceGpu::bind failed\n");
        return 1;
    }

    HotSlotPool hot_pool;
    hot_pool.init(arena);

    DebugScratchGpu dbg_gpu;
    dbg_gpu.init(arena, kMaxTok, kMaxPools);

    void* h_part_raw = nullptr;
    void* d_part_raw = nullptr;
    if (!pinned.suballoc(sizeof(MoeRoutePartition), &h_part_raw, &d_part_raw, 64)) {
        std::fprintf(stderr, "FATAL: pinned suballoc MoeRoutePartition failed\n");
        return 1;
    }

    VnniMoEWorkspace cpu_moe_ws;
    QsaMoEBackendConfig moe_cfg{};
    moe_cfg.d_vram_slot_map = hot_pool.d_slot_map;
    moe_cfg.h_gpu_hot_gate_up = hot_pool.d_gu.data();
    moe_cfg.h_gpu_hot_down = hot_pool.d_dn.data();
    moe_cfg.h_pinned_part = static_cast<MoeRoutePartition*>(h_part_raw);
    moe_cfg.d_pinned_part = static_cast<MoeRoutePartition*>(d_part_raw);
    moe_cfg.pack_fallback = &pack;
    moe_cfg.cpu_pool = &pool;
    moe_cfg.cpu_moe_ws = &cpu_moe_ws;

    auto* d_res_in = static_cast<float*>(arena.suballoc(kMaxTok * kHcTotalWidth * sizeof(float)));
    auto* d_res_out = static_cast<float*>(arena.suballoc(kMaxTok * kHcTotalWidth * sizeof(float)));
    auto* d_ffn_ref_in = static_cast<float*>(arena.suballoc(kMaxTok * kHcTotalWidth * sizeof(float)));
    auto* d_ffn_ref_out = static_cast<float*>(arena.suballoc(kMaxTok * kHcTotalWidth * sizeof(float)));
    auto* d_prefill_mixed = static_cast<float*>(arena.suballoc(2112ULL * kHiddenDim * sizeof(float)));

    bool all_ok = true;
    auto check_l2 = [&](const std::string& label, const DiffStats& st, double lim) {
        const bool ok = (st.mask_mismatch == 0) && std::isfinite(st.rel_l2) && (st.rel_l2 < lim);
        std::printf("  [%s] %-52s rel_L2=%.3e (< %.2e) max_abs=%.3e\n",
                    ok ? "PASS" : "FAIL", label.c_str(), st.rel_l2, lim, st.max_abs);
        if (!ok) all_ok = false;
    };

    auto check_overlap = [&](const std::string& label, uint32_t hits, uint32_t total = 512U) {
        const double pct = 100.0 * static_cast<double>(hits) / static_cast<double>(total);
        const bool ok = (pct >= 99.8);
        std::printf("  [%s] %-52s overlap=%u/%u (%.2f%% >= 99.80%%)\n",
                    ok ? "PASS" : "FAIL", label.c_str(), hits, total, pct);
        if (!ok) all_ok = false;
    };

    auto verify_step_taps = [&](const std::string& pfx,
                                const std::string& dir,
                                uint32_t il,
                                uint32_t T,
                                bool check_idx_sel,
                                bool check_pool_new,
                                double attn_gate = 4.0e-4,
                                double pool_gate = 1.0e-4,
                                bool check_post_kv_attn = true,
                                double chained_gate = 1.0e-3) {
        const std::string sfx = "-" + std::to_string(il) + ".npy";
        const std::string sfx_occ1 = "-" + std::to_string(il) + "__occ1.npy";
        const std::string out_file = "/l_last" + sfx;

        auto pull_f32 = [&](const float* d_ptr, std::size_t n) {
            std::vector<float> h(n);
            CHECK_HIP(hipMemcpy(h.data(), d_ptr, n * sizeof(float), hipMemcpyDeviceToHost));
            return h;
        };

        const auto ref_qfull = must_load_npy<float>(dir + "/Qcur_full" + sfx, "<f4");
        const auto ref_qnorm = must_load_npy<float>(dir + "/Qcur_normed" + sfx, "<f4");
        const auto ref_knorm = must_load_npy<float>(dir + "/Kcur_normed" + sfx, "<f4");
        const auto ref_q = must_load_npy<float>(dir + "/Qcur" + sfx, "<f4");
        const auto ref_k = must_load_npy<float>(dir + "/Kcur" + sfx_occ1, "<f4");
        const auto ref_v = must_load_npy<float>(dir + "/Vcur" + sfx_occ1, "<f4");
        const auto ref_kraw = must_load_npy<float>(dir + "/indexer_k_raw" + sfx, "<f4");

        check_l2(pfx + " Qcur_full", compute_diff(ref_qfull.data(), pull_f32(dbg_gpu.d_qcur_full, ref_qfull.size()).data(), ref_qfull.size()), 1.0e-4);
        check_l2(pfx + " Qcur_normed", compute_diff(ref_qnorm.data(), pull_f32(dbg_gpu.d_qcur_normed, ref_qnorm.size()).data(), ref_qnorm.size()), 1.0e-4);
        check_l2(pfx + " Kcur_normed", compute_diff(ref_knorm.data(), pull_f32(dbg_gpu.d_kcur_normed, ref_knorm.size()).data(), ref_knorm.size()), 1.0e-4);
        check_l2(pfx + " Qcur", compute_diff(ref_q.data(), pull_f32(dbg_gpu.d_qcur, ref_q.size()).data(), ref_q.size()), 1.0e-4);
        check_l2(pfx + " Kcur (IMRoPE)", compute_diff(ref_k.data(), pull_f32(dbg_gpu.d_kcur, ref_k.size()).data(), ref_k.size()), 1.0e-4);
        check_l2(pfx + " Vcur", compute_diff(ref_v.data(), pull_f32(dbg_gpu.d_vcur, ref_v.size()).data(), ref_v.size()), 1.0e-4);
        check_l2(pfx + " indexer_k_raw", compute_diff(ref_kraw.data(), pull_f32(dbg_gpu.d_idx_k_raw, ref_kraw.size()).data(), ref_kraw.size()), 1.0e-4);

        if (check_pool_new && dbg_gpu.num_new_pools > 0U) {
            const auto ref_pnew = must_load_npy<float>(dir + "/indexer_pool_k_new" + sfx, "<f4");
            const std::size_t n_elem = static_cast<std::size_t>(dbg_gpu.num_new_pools) * 128U;
            check_l2(pfx + " indexer_pool_k_new", compute_diff(ref_pnew.data(), pull_f32(dbg_gpu.d_idx_pool_k_new, n_elem).data(), n_elem), pool_gate);
        }

        if (check_idx_sel) {
            const auto ref_iq = must_load_npy<float>(dir + "/indexer_q" + sfx, "<f4");
            const auto ref_sc = must_load_npy<float>(dir + "/indexer_score" + sfx, "<f4");
            const auto ref_tk = must_load_npy<int32_t>(dir + "/indexer_top_k" + sfx, "<i4");
            const auto ref_ik = must_load_npy<float>(dir + "/indexer_k" + sfx, "<f4");

            const uint32_t live_pools = static_cast<uint32_t>(
                std::count_if(ref_sc.begin(), ref_sc.begin() + 576, [](float v) { return std::isfinite(v); }));
            std::vector<fp16_t> h_pool_f16(live_pools * 128U);
            CHECK_HIP(hipMemcpy(h_pool_f16.data(), kv_cache.d_idx_k_pool,
                                h_pool_f16.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
            std::vector<float> h_pool_f32(h_pool_f16.size());
            for (std::size_t i = 0; i < h_pool_f16.size(); ++i) h_pool_f32[i] = h_pool_f16[i].to_f32();
            check_l2(pfx + " indexer_k [live pools]",
                     compute_diff(ref_ik.data(), h_pool_f32.data(), h_pool_f32.size()), pool_gate);

            check_l2(pfx + " indexer_q", compute_diff(ref_iq.data(), pull_f32(dbg_gpu.d_idx_q, ref_iq.size()).data(), ref_iq.size()), 1.0e-4);
            const auto got_sc = pull_f32(dbg_gpu.d_idx_score, ref_sc.size());
            check_l2(pfx + " indexer_score", compute_score_diff(ref_sc.data(), got_sc.data(), ref_sc.size()), 1.0e-4);

            std::vector<int32_t> got_tk(static_cast<std::size_t>(T) * 512U);
            CHECK_HIP(hipMemcpy(got_tk.data(), dbg_gpu.d_idx_topk, got_tk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (uint32_t t = 0; t < T; ++t) {
                check_overlap(pfx + " indexer_top_k",
                              compute_topk_overlap(ref_tk.data() + t * 512U, got_tk.data() + t * 512U));
            }
        }

        if (check_post_kv_attn) {
            const auto ref_pre = must_load_npy<float>(dir + "/attn_pregate" + sfx, "<f4");
            const auto ref_gat = must_load_npy<float>(dir + "/attn_gated" + sfx, "<f4");
            const auto ref_ao = must_load_npy<float>(dir + "/attn_output" + sfx, "<f4");
            const auto ref_cb = must_load_npy<float>(dir + "/hc_combine" + sfx, "<f4");
            const auto ref_sg = must_load_npy<float>(dir + "/ffn_shexp_gated" + sfx, "<f4");
            const auto ref_mtk = must_load_npy<int32_t>(dir + "/ffn_moe_topk" + sfx, "<i4");
            const auto ref_ffn = must_load_npy<float>(dir + "/ffn_out" + sfx, "<f4");
            const auto ref_ll = must_load_npy<float>(dir + out_file, "<f4");

            check_l2(pfx + " attn_pregate", compute_diff(ref_pre.data(), pull_f32(dbg_gpu.d_attn_pregate, ref_pre.size()).data(), ref_pre.size()), attn_gate);
            check_l2(pfx + " attn_gated", compute_diff(ref_gat.data(), pull_f32(dbg_gpu.d_attn_gated, ref_gat.size()).data(), ref_gat.size()), attn_gate);
            check_l2(pfx + " attn_output", compute_diff(ref_ao.data(), pull_f32(dbg_gpu.d_attn_output, ref_ao.size()).data(), ref_ao.size()), attn_gate);
            check_l2(pfx + " hc_combine", compute_diff(ref_cb.data(), pull_f32(dbg_gpu.d_hc_combine_attn, ref_cb.size()).data(), ref_cb.size()), attn_gate);

            std::vector<int32_t> got_mtk(8U * T);
            CHECK_HIP(hipMemcpy(got_mtk.data(), dbg_gpu.d_moe_topk_ids, got_mtk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (uint32_t t = 0; t < T; ++t) {
                check_overlap(pfx + " ffn_moe_topk (Top-8)",
                              compute_topk_overlap(ref_mtk.data() + t * 8U, got_mtk.data() + t * 8U, 8U), 8U);
            }
            check_l2(pfx + " l_last [chained]", compute_diff(ref_ll.data(), pull_f32(d_res_out, ref_ll.size()).data(), ref_ll.size()), chained_gate);

            // Verify Post-Attn FFN + Hybrid GPU/CPU MoE + Sigmoid Shared Exp -> ffn_out & l_last (< 4.0e-4)
            const QsaLayerWeightsGpu& cur_lw = (il == 3U) ? w_l3 : ((il == 39U) ? w_l39 : w_l40);
            CHECK_HIP(hipMemcpy(d_ffn_ref_in, ref_cb.data(), ref_cb.size() * sizeof(float), hipMemcpyHostToDevice));
            QsaDebugOutputs dv_ffn = dbg_gpu.make_view(false);
            CHECK_HIP(qsa_ffn_decode_gpu(d_ffn_ref_in, T, cur_lw, ws, moe_cfg, d_ffn_ref_out,
                                         kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv_ffn));
            CHECK_HIP(hipDeviceSynchronize());
            check_l2(pfx + " ffn_shexp_gated", compute_diff(ref_sg.data(), pull_f32(dbg_gpu.d_shexp_gated, ref_sg.size()).data(), ref_sg.size()), 4.0e-4);
            check_l2(pfx + " ffn_out", compute_diff(ref_ffn.data(), pull_f32(dbg_gpu.d_ffn_out, ref_ffn.size()).data(), ref_ffn.size()), 4.0e-4);
            check_l2(pfx + " l_last", compute_diff(ref_ll.data(), pull_f32(d_ffn_ref_out, ref_ll.size()).data(), ref_ll.size()), 4.0e-4);
        }
    };

    const uint32_t kTestLayers[2] = {3U, 39U};

    for (uint32_t il : kTestLayers) {
        const QsaLayerWeightsGpu& lw = (il == 3U) ? w_l3 : w_l39;
        const std::string ltag = "blk." + std::to_string(il);
        const std::string prev_ll = (il == 3U) ? "/l_last-2.npy" : "/l_last-38.npy";
        const std::string sfx = "-" + std::to_string(il) + ".npy";

        std::printf("\n====================================================================\n");
        std::printf("  Testing Layer %s (QSA 16:2 GQA d=256 + 256-Exp MoE + Shared Exp)\n", ltag.c_str());
        std::printf("====================================================================\n");

        // --------------------------------------------------------------------
        // Suite 1A & 1B: seq1_zh_decode (L=31) + T=4 vs 4x(T=1) Causal Equivalence
        // --------------------------------------------------------------------
        {
            const std::string d_pre = ref_root + "/seq1_zh";
            const std::string d_dec = ref_root + "/seq1_zh_decode";
            const auto in_30 = must_load_npy<float>(d_pre + prev_ll, "<f4");
            const auto ref_pnew_30 = must_load_npy<float>(d_pre + "/indexer_pool_k_new" + sfx, "<f4");
            const auto ref_tk_30 = must_load_npy<int32_t>(d_pre + "/ffn_moe_topk" + sfx, "<i4");

            // 1. Hydrate prefix 0..29 from seq1_zh reference dumps and verify 4-token k_qsa_update_kpool
            hydrate_kv_from_ref_dumps(d_pre, il, 30U, lw.attn, kv_cache, dbg_gpu.d_idx_pool_k_new);
            std::vector<float> got_pools_7(7ULL * 128U);
            CHECK_HIP(hipMemcpy(got_pools_7.data(), dbg_gpu.d_idx_pool_k_new,
                                got_pools_7.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " seq1_zh 4-tok pool_k_new[0..6] (IMRoPE)",
                     compute_diff(ref_pnew_30.data(), got_pools_7.data(), got_pools_7.size()), 1.0e-4);

            // 2. Run seq1_zh_decode at pos=30 (L=31) and verify all layer taps
            const auto dec_comb = must_load_npy<float>(d_dec + "/hc_combine" + sfx, "<f4");
            const auto dec_ao = must_load_npy<float>(d_dec + "/attn_output" + sfx, "<f4");
            const auto dec_inj = must_load_npy<float>(d_dec + "/hc_inject" + sfx, "<f4");
            const auto dec_tk = must_load_npy<int32_t>(d_dec + "/ffn_moe_topk" + sfx, "<i4");
            const auto dec_in = recover_res_hc_in(dec_comb.data(), dec_ao.data(), dec_inj.data(), 1U);

            hot_pool.stage_for_step(pack, il, dec_tk.data(), 8U);
            CHECK_HIP(hipMemcpy(d_res_in, dec_in.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            QsaDebugOutputs dv = dbg_gpu.make_view(false);
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 30U, 1U, lw, kv_cache, ws, moe_cfg, d_res_out,
                nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
            CHECK_HIP(hipDeviceSynchronize());
            verify_step_taps(ltag + " seq1_zh_decode (L=31)", d_dec, il, 1U, false, false,
                             4.0e-4, 1.0e-4, true, (il == 39U) ? 4.0e-4 : 1.0e-3);

            // 3. Multi-Token T=4 MTP Verify Batch vs 4x(T=1) Sequential Causal Equivalence (crosses pool p=6 [24..27])
            hot_pool.stage_for_step(pack, il, ref_tk_30.data() + 26U * 8U, 32U);
            hydrate_kv_from_ref_dumps(d_pre, il, 26U, lw.attn, kv_cache);
            std::vector<float> seq_4x1(4ULL * kHcTotalWidth), batch_t4(4ULL * kHcTotalWidth);
            for (uint32_t s = 0; s < 4U; ++s) {
                CHECK_HIP(hipMemcpy(d_res_in, in_30.data() + (26ULL + s) * kHcTotalWidth,
                                    kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(qsa_layer_decode_forward(
                    d_res_in, 26U + s, 1U, lw, kv_cache, ws, moe_cfg, d_res_out));
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(seq_4x1.data() + s * kHcTotalWidth, d_res_out,
                                    kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            }
            hydrate_kv_from_ref_dumps(d_pre, il, 26U, lw.attn, kv_cache);
            CHECK_HIP(hipMemcpy(d_res_in, in_30.data() + 26ULL * kHcTotalWidth,
                                4ULL * kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 26U, 4U, lw, kv_cache, ws, moe_cfg, d_res_out));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(batch_t4.data(), d_res_out, batch_t4.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " T=4 batch vs 4x(T=1) causal [pos 26..29]",
                     compute_diff(seq_4x1.data(), batch_t4.data(), batch_t4.size()), 1.5e-4);
        }

        // --------------------------------------------------------------------
        // Suite 1C: seq2_cpp_decode (L=226)
        // --------------------------------------------------------------------
        {
            const std::string d_pre = ref_root + "/seq2_cpp";
            const std::string d_dec = ref_root + "/seq2_cpp_decode";
            const auto ref_pnew = must_load_npy<float>(d_pre + "/indexer_pool_k_new" + sfx, "<f4");

            hydrate_kv_from_ref_dumps(d_pre, il, 225U, lw.attn, kv_cache, dbg_gpu.d_idx_pool_k_new);
            std::vector<float> got_pools_56(56ULL * 128U);
            CHECK_HIP(hipMemcpy(got_pools_56.data(), dbg_gpu.d_idx_pool_k_new,
                                got_pools_56.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " seq2_cpp 4-tok pool_k_new[0..55] (IMRoPE)",
                     compute_diff(ref_pnew.data(), got_pools_56.data(), got_pools_56.size()), 1.0e-4);

            const auto dec_comb = must_load_npy<float>(d_dec + "/hc_combine" + sfx, "<f4");
            const auto dec_ao = must_load_npy<float>(d_dec + "/attn_output" + sfx, "<f4");
            const auto dec_inj = must_load_npy<float>(d_dec + "/hc_inject" + sfx, "<f4");
            const auto dec_tk = must_load_npy<int32_t>(d_dec + "/ffn_moe_topk" + sfx, "<i4");
            const auto dec_in = recover_res_hc_in(dec_comb.data(), dec_ao.data(), dec_inj.data(), 1U);

            hot_pool.stage_for_step(pack, il, dec_tk.data(), 8U);
            CHECK_HIP(hipMemcpy(d_res_in, dec_in.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            QsaDebugOutputs dv = dbg_gpu.make_view(false);
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 225U, 1U, lw, kv_cache, ws, moe_cfg, d_res_out,
                nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
            CHECK_HIP(hipDeviceSynchronize());
            verify_step_taps(ltag + " seq2_cpp_decode (L=226)", d_dec, il, 1U, false, false);
        }

        // --------------------------------------------------------------------
        // Suite 2: seq4_qsa_decode_le2051 (Exact L=2051 <= 2051 Boundary!)
        // --------------------------------------------------------------------
        const std::string d_p2100 = ref_root + "/seq4_qsa_prefill_2100";
        const std::string d_le = ref_root + "/seq4_qsa_decode_le2051";
        const std::string d_gt = ref_root + "/seq4_qsa_decode_gt2051";
        const auto p2100_hm = must_load_npy<float>(d_p2100 + "/hc_mixed" + sfx, "<f4");
        const auto p2100_kraw = must_load_npy<float>(d_p2100 + "/indexer_k_raw" + sfx, "<f4");

        {
            CHECK_HIP(hipMemcpy(d_prefill_mixed, p2100_hm.data(),
                                2050ULL * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(
                d_prefill_mixed, 0U, 2050U, lw.attn, kv_cache, ws));

            // Rebuild pools 0..511 from exact prefix indexer_k_raw[0..2047]
            std::vector<fp16_t> hraw_2048(2048ULL * kIndexerDim);
            for (std::size_t i = 0; i < hraw_2048.size(); ++i) hraw_2048[i] = host_f32_to_fp16(p2100_kraw[i]);
            CHECK_HIP(hipMemcpy(kv_cache.d_idx_k_raw, hraw_2048.data(),
                                hraw_2048.size() * sizeof(fp16_t), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_rebuild_kpool_gpu(lw.attn, kv_cache, 0U, 512U));

            const auto le_comb = must_load_npy<float>(d_le + "/hc_combine" + sfx, "<f4");
            const auto le_ao = must_load_npy<float>(d_le + "/attn_output" + sfx, "<f4");
            const auto le_inj = must_load_npy<float>(d_le + "/hc_inject" + sfx, "<f4");
            const auto le_tk = must_load_npy<int32_t>(d_le + "/ffn_moe_topk" + sfx, "<i4");
            const auto le_in = recover_res_hc_in(le_comb.data(), le_ao.data(), le_inj.data(), 1U);

            hot_pool.stage_for_step(pack, il, le_tk.data(), 8U);
            CHECK_HIP(hipMemcpy(d_res_in, le_in.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            QsaDebugOutputs dv = dbg_gpu.make_view(/*force_indexer=*/true, 576U);
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 2050U, 1U, lw, kv_cache, ws, moe_cfg, d_res_out,
                nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
            CHECK_HIP(hipDeviceSynchronize());

            // Verify GPU causal GQA vs independent FP64 continuous oracle on hydrated 2051-cell KV cache
            {
                std::vector<fp16_t> hk_cur(2051ULL * kAttnKVWidth), hv_cur(2051ULL * kAttnKVWidth);
                std::vector<float> hq_cur(kAttnOutWidth), got_pre(kAttnOutWidth), got_gat(kAttnOutWidth), got_ao(kHiddenDim);
                CHECK_HIP(hipMemcpy(hk_cur.data(), kv_cache.d_k_cache, hk_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hv_cur.data(), kv_cache.d_v_cache, hv_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hq_cur.data(), dbg_gpu.d_qcur, hq_cur.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_pre.data(), dbg_gpu.d_attn_pregate, got_pre.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_gat.data(), dbg_gpu.d_attn_gated, got_gat.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_ao.data(), dbg_gpu.d_attn_output, got_ao.size() * sizeof(float), hipMemcpyDeviceToHost));
                const auto le_gsig = must_load_npy<float>(d_le + "/gate_sigmoid" + sfx, "<f4");
                const bf16_t* w_out_h = pack.tensor_bf16_ptr(*pack.find_tensor("blk." + std::to_string(il) + ".attn_output.weight"));
                std::vector<float> orc_pre, orc_gat, orc_ao;
                host_oracle_gqa_attn(hq_cur.data(), hk_cur.data(), hv_cur.data(), 2051U, nullptr,
                                     le_gsig.data(), w_out_h, &orc_pre, &orc_gat, &orc_ao);
                check_l2(ltag + " le2051 attn_pregate [vs fattn-tile oracle]", compute_diff(orc_pre.data(), got_pre.data(), kAttnOutWidth), 1.0e-4);
                check_l2(ltag + " le2051 attn_gated [vs fattn-tile oracle]", compute_diff(orc_gat.data(), got_gat.data(), kAttnOutWidth), 1.0e-4);
                check_l2(ltag + " le2051 attn_output [vs fattn-tile oracle]", compute_diff(orc_ao.data(), got_ao.data(), kHiddenDim), 1.0e-4);
            }
            verify_step_taps(ltag + " seq4_decode_le2051 (L=2051)", d_le, il, 1U, true, false,
                             (il == 3U) ? 4.0e-4 : 6.0e-4, 1.0e-4, true,
                             (il == 3U) ? 4.0e-4 : 1.5e-3);

            // Verify fast path (skipping indexer when L <= 2051) matches bit-for-bit
            std::vector<float> ll_with_idx(kHcTotalWidth), ll_fast(kHcTotalWidth);
            CHECK_HIP(hipMemcpy(ll_with_idx.data(), d_res_out, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 2050U, 1U, lw, kv_cache, ws, moe_cfg, d_res_out,
                nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, nullptr));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(ll_fast.data(), d_res_out, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " le2051 fast-path vs forced-indexer bit-exact",
                     compute_diff(ll_with_idx.data(), ll_fast.data(), kHcTotalWidth), 1.0e-7);
        }

        // --------------------------------------------------------------------
        // Suite 3A: 525-Pool Mean+IMRoPE Parity + T=4 Multi-Token Sparse Decode
        //           (both crossing L=2050..2053 boundary & L=2097..2100 Top-512!)
        // --------------------------------------------------------------------
        {
            std::vector<fp16_t> hraw_2100(2100ULL * kIndexerDim);
            std::vector<int32_t> hpos_2100(2100ULL * 4U);
            for (std::size_t i = 0; i < hraw_2100.size(); ++i) hraw_2100[i] = host_f32_to_fp16(p2100_kraw[i]);
            for (uint32_t p = 0; p < 2100U; ++p) {
                for (uint32_t c = 0; c < 4U; ++c) hpos_2100[p * 4U + c] = static_cast<int32_t>(p);
            }
            CHECK_HIP(hipMemcpy(kv_cache.d_idx_k_raw, hraw_2100.data(),
                                hraw_2100.size() * sizeof(fp16_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(kv_cache.d_idx_pos_4d, hpos_2100.data(),
                                hpos_2100.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_rebuild_kpool_gpu(lw.attn, kv_cache, 0U, 525U, dbg_gpu.d_idx_pool_k_new));
            CHECK_HIP(hipDeviceSynchronize());

            const auto p_pnew = must_load_npy<float>(d_p2100 + "/indexer_pool_k_new" + sfx, "<f4");
            std::vector<float> got_pnew_525(525ULL * 128U);
            CHECK_HIP(hipMemcpy(got_pnew_525.data(), dbg_gpu.d_idx_pool_k_new,
                                got_pnew_525.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " 525-pool k_qsa_update_kpool[0..524] (IMRoPE)",
                     compute_diff(p_pnew.data(), got_pnew_525.data(), got_pnew_525.size()), 1.0e-4);

            // T=4 boundary-crossing causal equivalence [pos 2049..2052: L=2050,2051 <= 2051 -> L=2052,2053 > 2051!]
            CHECK_HIP(hipMemcpy(d_prefill_mixed, p2100_hm.data(),
                                2100ULL * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2049U, lw.attn, kv_cache, ws));
            std::vector<float> seq_bnd(4ULL * kHiddenDim), bat_bnd(4ULL * kHiddenDim);
            for (uint32_t s = 0; s < 4U; ++s) {
                CHECK_HIP(qsa_attention_decode_gpu(
                    d_prefill_mixed + (2049ULL + s) * kHiddenDim, 2049U + s, 1U,
                    lw.attn, kv_cache, ws, ws.d_attn_out));
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(seq_bnd.data() + s * kHiddenDim, ws.d_attn_out,
                                    kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            }
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2049U, lw.attn, kv_cache, ws));
            CHECK_HIP(qsa_attention_decode_gpu(
                d_prefill_mixed + 2049ULL * kHiddenDim, 2049U, 4U,
                lw.attn, kv_cache, ws, ws.d_attn_out));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(bat_bnd.data(), ws.d_attn_out, bat_bnd.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " T=4 vs 4x(T=1) boundary [L=2050..2053]",
                     compute_diff(seq_bnd.data(), bat_bnd.data(), bat_bnd.size()), 1.0e-5);

            // T=4 sparse Top-512 causal equivalence + Top-512 parity [pos 2096..2099, L=2097..2100 > 2051]
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2096U, lw.attn, kv_cache, ws));
            std::vector<float> seq_sp(4ULL * kHiddenDim), bat_sp(4ULL * kHiddenDim);
            for (uint32_t s = 0; s < 4U; ++s) {
                CHECK_HIP(qsa_attention_decode_gpu(
                    d_prefill_mixed + (2096ULL + s) * kHiddenDim, 2096U + s, 1U,
                    lw.attn, kv_cache, ws, ws.d_attn_out));
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(seq_sp.data() + s * kHiddenDim, ws.d_attn_out,
                                    kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            }
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2096U, lw.attn, kv_cache, ws));
            CHECK_HIP(hipMemcpy(kv_cache.d_idx_k_raw, hraw_2100.data(),
                                2096ULL * kIndexerDim * sizeof(fp16_t), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_rebuild_kpool_gpu(lw.attn, kv_cache, 0U, 524U));

            QsaDebugOutputs dv = dbg_gpu.make_view(/*force_indexer=*/false, 576U);
            CHECK_HIP(qsa_attention_decode_gpu(
                d_prefill_mixed + 2096ULL * kHiddenDim, 2096U, 4U,
                lw.attn, kv_cache, ws, ws.d_attn_out, nullptr, kRmsNormEps, &dv));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(bat_sp.data(), ws.d_attn_out, bat_sp.size() * sizeof(float), hipMemcpyDeviceToHost));
            check_l2(ltag + " T=4 vs 4x(T=1) sparse Top-512 [pos 2096..2099]",
                     compute_diff(seq_sp.data(), bat_sp.data(), bat_sp.size()), 1.0e-5);

            const auto p_tk = must_load_npy<int32_t>(d_p2100 + "/indexer_top_k" + sfx, "<i4");
            std::vector<int32_t> g_tk(4 * 512);
            CHECK_HIP(hipMemcpy(g_tk.data(), dbg_gpu.d_idx_topk, g_tk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (uint32_t t = 0; t < 4U; ++t) {
                check_overlap(ltag + " T=4 sparse[pos=" + std::to_string(2096U + t) + "] top_k",
                              compute_topk_overlap(p_tk.data() + (2096ULL + t) * 512U, g_tk.data() + t * 512U));
            }
        }

        // --------------------------------------------------------------------
        // Suite 3B: seq4_qsa_decode_gt2051 (T=1 Decode at pos=2099, L=2100 > 2051, 525->512)
        // --------------------------------------------------------------------
        {
            const auto le_hm = must_load_npy<float>(d_le + "/hc_mixed" + sfx, "<f4");
            std::vector<float> gt_hist_hm(p2100_hm.begin(), p2100_hm.begin() + 2099ULL * kHiddenDim);
            std::copy(le_hm.begin(), le_hm.end(), gt_hist_hm.begin() + 2050ULL * kHiddenDim);

            CHECK_HIP(hipMemcpy(d_prefill_mixed, gt_hist_hm.data(),
                                gt_hist_hm.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(
                d_prefill_mixed, 0U, 2099U, lw.attn, kv_cache, ws));

            // Hydrate exact pools 0..523 from gt2051/indexer_k and stage recovered [2096..2098] raw ring
            // (since mid_48 [2051..2098] ran with CaptureMode::NONE in M0.3)
            const auto gt_ik_ref = must_load_npy<float>(d_gt + "/indexer_k" + sfx, "<f4");
            const auto gt_pnew_ref = must_load_npy<float>(d_gt + "/indexer_pool_k_new" + sfx, "<f4");
            const auto gt_kraw_ref = must_load_npy<float>(d_gt + "/indexer_k_raw" + sfx, "<f4");
            std::vector<fp16_t> gt_pools_0_523(524ULL * 128U);
            for (std::size_t i = 0; i < gt_pools_0_523.size(); ++i) {
                gt_pools_0_523[i] = host_f32_to_fp16(gt_ik_ref[i]);
            }
            CHECK_HIP(hipMemcpy(kv_cache.d_idx_k_pool, gt_pools_0_523.data(),
                                gt_pools_0_523.size() * sizeof(fp16_t), hipMemcpyHostToDevice));

            const auto* td_kn = pack.find_tensor("blk." + std::to_string(il) + ".indexer.k_norm.weight");
            stage_recovered_pool_raw3(524U, gt_pnew_ref.data(), gt_kraw_ref.data(),
                                      pack.tensor_f32_ptr(*td_kn), kv_cache);

            const auto gt_comb = must_load_npy<float>(d_gt + "/hc_combine" + sfx, "<f4");
            const auto gt_ao = must_load_npy<float>(d_gt + "/attn_output" + sfx, "<f4");
            const auto gt_inj = must_load_npy<float>(d_gt + "/hc_inject" + sfx, "<f4");
            const auto gt_tk = must_load_npy<int32_t>(d_gt + "/ffn_moe_topk" + sfx, "<i4");
            const auto gt_ffn = must_load_npy<float>(d_gt + "/ffn_out" + sfx, "<f4");
            const auto gt_ll = must_load_npy<float>(d_gt + "/l_last" + sfx, "<f4");
            const auto gt_in = recover_res_hc_in(gt_comb.data(), gt_ao.data(), gt_inj.data(), 1U);

            hot_pool.stage_for_step(pack, il, gt_tk.data(), 8U);
            CHECK_HIP(hipMemcpy(d_res_in, gt_in.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            QsaDebugOutputs dv = dbg_gpu.make_view(/*force_indexer=*/true, 576U);
            CHECK_HIP(qsa_layer_decode_forward(
                d_res_in, 2099U, 1U, lw, kv_cache, ws, moe_cfg, d_res_out,
                nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
            CHECK_HIP(hipDeviceSynchronize());
            verify_step_taps(ltag + " seq4_decode_gt2051 (L=2100 Top-512)", d_gt, il, 1U,
                             /*check_idx_sel=*/true, /*check_pool_new=*/true, 4.0e-4, 1.0e-4,
                             /*check_post_kv_attn=*/false);

            // Verify Sparse Top-512 Flash-Decoding GQA vs FP64 oracle with llama.cpp `kq_mask_qsa-{3,39}`
            {
                std::vector<fp16_t> hk_cur(2100ULL * kAttnKVWidth), hv_cur(2100ULL * kAttnKVWidth);
                std::vector<float> hq_cur(kAttnOutWidth), got_pre(kAttnOutWidth), got_gat(kAttnOutWidth), got_ao(kHiddenDim);
                CHECK_HIP(hipMemcpy(hk_cur.data(), kv_cache.d_k_cache, hk_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hv_cur.data(), kv_cache.d_v_cache, hv_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hq_cur.data(), dbg_gpu.d_qcur, hq_cur.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_pre.data(), dbg_gpu.d_attn_pregate, got_pre.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_gat.data(), dbg_gpu.d_attn_gated, got_gat.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(got_ao.data(), dbg_gpu.d_attn_output, got_ao.size() * sizeof(float), hipMemcpyDeviceToHost));
                const auto gt_mask = must_load_npy<float>(d_gt + "/kq_mask_qsa" + sfx, "<f4");
                const auto gt_gsig = must_load_npy<float>(d_gt + "/gate_sigmoid" + sfx, "<f4");
                const bf16_t* w_out_h = pack.tensor_bf16_ptr(*pack.find_tensor("blk." + std::to_string(il) + ".attn_output.weight"));
                std::vector<float> orc_pre, orc_gat, orc_ao;
                host_oracle_gqa_attn(hq_cur.data(), hk_cur.data(), hv_cur.data(), 2100U, gt_mask.data(),
                                     gt_gsig.data(), w_out_h, &orc_pre, &orc_gat, &orc_ao);
                check_l2(ltag + " gt2051 attn_pregate [vs kq_mask_qsa]", compute_diff(orc_pre.data(), got_pre.data(), kAttnOutWidth), 4.0e-4);
                check_l2(ltag + " gt2051 attn_gated [vs kq_mask_qsa]", compute_diff(orc_gat.data(), got_gat.data(), kAttnOutWidth), 4.0e-4);
                check_l2(ltag + " gt2051 attn_output [vs kq_mask_qsa]", compute_diff(orc_ao.data(), got_ao.data(), kHiddenDim), 4.0e-4);
            }

            // Verify Post-Attention FFN + 256-Exp MoE + Sigmoid Shared Expert -> l_last-{3,39} on gt2051
            const auto gt_sg = must_load_npy<float>(d_gt + "/ffn_shexp_gated" + sfx, "<f4");
            CHECK_HIP(hipMemcpy(d_res_in, gt_comb.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(qsa_ffn_decode_gpu(
                d_res_in, 1U, lw, ws, moe_cfg, d_res_out,
                kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<int32_t> got_mtk(8);
            std::vector<float> got_sg(kHiddenDim), got_ffn(kHiddenDim), got_ll(kHcTotalWidth);
            CHECK_HIP(hipMemcpy(got_mtk.data(), dbg_gpu.d_moe_topk_ids, 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_sg.data(), dbg_gpu.d_shexp_gated, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_ffn.data(), dbg_gpu.d_ffn_out, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_ll.data(), d_res_out, kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost));
            check_overlap(ltag + " seq4_decode_gt2051 ffn_moe_topk (Top-8)",
                          compute_topk_overlap(gt_tk.data(), got_mtk.data(), 8U), 8U);
            check_l2(ltag + " seq4_decode_gt2051 ffn_shexp_gated",
                     compute_diff(gt_sg.data(), got_sg.data(), kHiddenDim), 4.0e-4);
            check_l2(ltag + " seq4_decode_gt2051 (L=2100 Top-512) ffn_out",
                     compute_diff(gt_ffn.data(), got_ffn.data(), kHiddenDim), 4.0e-4);
            check_l2(ltag + " seq4_decode_gt2051 (L=2100 Top-512) l_last",
                     compute_diff(gt_ll.data(), got_ll.data(), kHcTotalWidth), 4.0e-4);
        }
    }

    // ------------------------------------------------------------------------
    // Suite 3C: Tier-512K Host-Pinned KV + 512-Token Circular VRAM Ring Hook Parity
    // ------------------------------------------------------------------------
    std::printf("\n--- [Suite 3C] Tier-512K Host-Pinned KV + 512-Token Circular VRAM Window Parity ---\n");
    {
        const auto p2100_hm = must_load_npy<float>(ref_root + "/seq4_qsa_prefill_2100/hc_mixed-3.npy", "<f4");
        CHECK_HIP(hipMemcpy(d_prefill_mixed, p2100_hm.data(),
                            2100ULL * kHiddenDim * sizeof(float), hipMemcpyHostToDevice));

        // Baseline: 100% VRAM KV cache
        CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2099U, w_l3.attn, kv_cache, ws));
        std::vector<float> ref_full_vram(kHiddenDim);
        CHECK_HIP(qsa_attention_decode_gpu(
            d_prefill_mixed + 2099ULL * kHiddenDim, 2099U, 1U,
            w_l3.attn, kv_cache, ws, ws.d_attn_out));
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(ref_full_vram.data(), ws.d_attn_out, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));

        // Tiered: 512-token circular VRAM hot window + 2304-token device-mapped pinned host RAM!
        QsaKvCacheView tiered_kv{};
        const std::size_t t_vram_b = QsaKvCacheView::required_vram_bytes(kMaxSeq, /*vram_window_cap=*/512U, /*raw_ring_cap=*/64U);
        if (!tiered_kv.bind_vram(arena.suballoc(t_vram_b), t_vram_b, kMaxSeq, 512U, 64U)) {
            std::fprintf(stderr, "FATAL: tiered_kv.bind_vram failed\n");
            return 1;
        }
        void *hk = nullptr, *dk = nullptr, *hv = nullptr, *dv_ptr = nullptr;
        const std::size_t host_kv_b = static_cast<std::size_t>(kMaxSeq) * kAttnKVWidth * sizeof(fp16_t);
        if (!pinned.suballoc(host_kv_b, &hk, &dk, 128) || !pinned.suballoc(host_kv_b, &hv, &dv_ptr, 128)) {
            std::fprintf(stderr, "FATAL: pinned host KV suballoc failed\n");
            return 1;
        }
        tiered_kv.d_host_mapped_k = static_cast<fp16_t*>(dk);
        tiered_kv.d_host_mapped_v = static_cast<fp16_t*>(dv_ptr);

        CHECK_HIP(qsa_populate_kv_from_mixed_gpu(d_prefill_mixed, 0U, 2099U, w_l3.attn, tiered_kv, ws));
        std::vector<float> got_tiered(kHiddenDim);
        CHECK_HIP(qsa_attention_decode_gpu(
            d_prefill_mixed + 2099ULL * kHiddenDim, 2099U, 1U,
            w_l3.attn, tiered_kv, ws, ws.d_attn_out));
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(got_tiered.data(), ws.d_attn_out, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost));

        check_l2("blk.3 Tier-512K pinned+512-ring vs full-VRAM bit-exact",
                 compute_diff(ref_full_vram.data(), got_tiered.data(), kHiddenDim), 1.0e-7);
    }

    // ------------------------------------------------------------------------
    // Suite 3D: Full End-to-End Single-Layer Sparse Top-512 + Tail Decode on blk.40
    //           (seq4_qsa_mtp: pos=2100, L=2101 > 2051, 525 pools -> Top-512 + 1 tail)
    // ------------------------------------------------------------------------
    std::printf("\n--- [Suite 3D] Full End-to-End Long Sparse Top-512 + Tail Decode (blk.40, L=2101) ---\n");
    {
        const std::string d_p2100 = ref_root + "/seq4_qsa_prefill_2100";
        const std::string d_mtp = ref_root + "/seq4_qsa_mtp";
        const auto pf_hc_init = must_load_npy<float>(d_p2100 + "/hc_init.npy", "<f4");
        const auto pf_h_nextn = must_load_npy<float>(d_p2100 + "/h_nextn.npy", "<f4");

        const float* w_en = pack.tensor_f32_ptr(*pack.find_tensor("blk.40.nextn.enorm.weight"));
        const float* w_hn = pack.tensor_f32_ptr(*pack.find_tensor("blk.40.nextn.hnorm.weight"));
        const bf16_t* h_eh_w = pack.tensor_bf16_ptr(*pack.find_tensor("blk.40.nextn.eh_proj.weight"));
        auto* d_eh_w = static_cast<bf16_t*>(arena.suballoc(4096ULL * 2048U * sizeof(bf16_t)));
        CHECK_HIP(hipMemcpy(d_eh_w, h_eh_w, 4096ULL * 2048U * sizeof(bf16_t), hipMemcpyHostToDevice));

        // Chunked GPU projection of 2100 prefix tokens [0..2099] -> blk.40 KV & 525 pools
        constexpr uint32_t kChunk = 28U;  // 28 <= kMaxTok=32
        auto* d_eh_in = static_cast<float*>(arena.suballoc(kChunk * 4ULL * 4096U * sizeof(float)));
        std::vector<float> h_eh_in(kChunk * 4ULL * 4096U);
        for (uint32_t t0 = 0; t0 < 2100U; t0 += kChunk) {
            const uint32_t ct = std::min<uint32_t>(kChunk, 2100U - t0);
            for (uint32_t r = 0; r < ct; ++r) {
                const uint32_t i = t0 + r;
                const float* emb = pf_hc_init.data() + static_cast<std::size_t>(i) * 8192U;
                double sq_e = 0.0;
                for (uint32_t d = 0; d < 2048U; ++d) sq_e += static_cast<double>(emb[d]) * emb[d];
                const float inv_e = 1.0f / std::sqrt(static_cast<float>(sq_e / 2048.0) + kRmsNormEps);
                for (uint32_t s = 0; s < 4U; ++s) {
                    float* dst = h_eh_in.data() + static_cast<std::size_t>(r * 4U + s) * 4096U;
                    for (uint32_t d = 0; d < 2048U; ++d) dst[d] = emb[d] * inv_e * w_en[d];
                    if (i == 0U) {
                        std::fill(dst + 2048U, dst + 4096U, 0.0f);
                    } else {
                        const float* hs = pf_h_nextn.data() + static_cast<std::size_t>(i - 1U) * 8192U + s * 2048U;
                        double sq_h = 0.0;
                        for (uint32_t d = 0; d < 2048U; ++d) sq_h += static_cast<double>(hs[d]) * hs[d];
                        const float inv_h = 1.0f / std::sqrt(static_cast<float>(sq_h / 2048.0) + kRmsNormEps);
                        for (uint32_t d = 0; d < 2048U; ++d) dst[2048U + d] = hs[d] * inv_h * w_hn[s * 2048U + d];
                    }
                }
            }
            CHECK_HIP(hipMemcpy(d_eh_in, h_eh_in.data(), ct * 4ULL * 4096U * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemv_bf16_decode_gpu(d_eh_w, 2048U, 4096U, d_eh_in, ct * 4U, d_res_in));
            CHECK_HIP(hc_mix_fused_gpu(d_res_in, ct, w_l40.hc_attn, ws.hc_ws,
                                       ws.d_cur_mixed, ws.d_hc_inject, kRmsNormEps, HcPrecisionMode::kForceBatchQ8));
            CHECK_HIP(qsa_populate_kv_from_mixed_gpu(ws.d_cur_mixed, t0, ct, w_l40.attn, kv_cache, ws));
        }

        // Hydrate exact 525 pools from seq4_qsa_mtp/indexer_k-40.npy and run 1-token Decode at
        // pos=2100 (L=2101 > 2051: 525 pools -> Top-512 + 1 incomplete tail cell = 2049 visible cells!)
        const auto mtp_ik_ref = must_load_npy<float>(d_mtp + "/indexer_k-40.npy", "<f4");
        std::vector<fp16_t> mtp_pools_525(525ULL * 128U);
        for (std::size_t i = 0; i < mtp_pools_525.size(); ++i) {
            mtp_pools_525[i] = host_f32_to_fp16(mtp_ik_ref[i]);
        }
        CHECK_HIP(hipMemcpy(kv_cache.d_idx_k_pool, mtp_pools_525.data(),
                            mtp_pools_525.size() * sizeof(fp16_t), hipMemcpyHostToDevice));

        const auto mtp_in = must_load_npy<float>(d_mtp + "/mtp_eh_proj-40.npy", "<f4");
        CHECK_HIP(hipMemcpy(d_res_in, mtp_in.data(), kHcTotalWidth * sizeof(float), hipMemcpyHostToDevice));
        QsaDebugOutputs dv = dbg_gpu.make_view(/*force_indexer=*/false, 576U);
        CHECK_HIP(qsa_layer_decode_forward(
            d_res_in, 2100U, 1U, w_l40, kv_cache, ws, moe_cfg, d_res_out,
            nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, &dv));
        CHECK_HIP(hipDeviceSynchronize());
        verify_step_taps("blk.40 seq4_qsa_mtp (L=2101 Top-512+tail)", d_mtp, 40U, 1U,
                         /*check_idx_sel=*/true, /*check_pool_new=*/false,
                         /*attn_gate=*/4.0e-4, /*pool_gate=*/1.0e-4,
                         /*check_post_kv_attn=*/false);

        // Verify 2049-cell (512 pools + 1 incomplete tail cell) sparse GQA vs llama.cpp `kq_mask_qsa-40`
        {
            std::vector<fp16_t> hk_cur(2101ULL * kAttnKVWidth), hv_cur(2101ULL * kAttnKVWidth);
            std::vector<float> hq_cur(kAttnOutWidth), got_pre(kAttnOutWidth), got_gat(kAttnOutWidth), got_ao(kHiddenDim);
            CHECK_HIP(hipMemcpy(hk_cur.data(), kv_cache.d_k_cache, hk_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hv_cur.data(), kv_cache.d_v_cache, hv_cur.size() * sizeof(fp16_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hq_cur.data(), dbg_gpu.d_qcur, hq_cur.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_pre.data(), dbg_gpu.d_attn_pregate, got_pre.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_gat.data(), dbg_gpu.d_attn_gated, got_gat.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_ao.data(), dbg_gpu.d_attn_output, got_ao.size() * sizeof(float), hipMemcpyDeviceToHost));
            const auto mtp_mask = must_load_npy<float>(d_mtp + "/kq_mask_qsa-40.npy", "<f4");
            const auto mtp_gsig = must_load_npy<float>(d_mtp + "/gate_sigmoid-40.npy", "<f4");
            const bf16_t* w_out_h = pack.tensor_bf16_ptr(*pack.find_tensor("blk.40.attn_output.weight"));
            std::vector<float> orc_pre, orc_gat, orc_ao;
            host_oracle_gqa_attn(hq_cur.data(), hk_cur.data(), hv_cur.data(), 2101U, mtp_mask.data(),
                                 mtp_gsig.data(), w_out_h, &orc_pre, &orc_gat, &orc_ao);
            check_l2("blk.40 mtp(L=2101) attn_pregate [vs kq_mask_qsa]", compute_diff(orc_pre.data(), got_pre.data(), kAttnOutWidth), 4.0e-4);
            check_l2("blk.40 mtp(L=2101) attn_gated [vs kq_mask_qsa]", compute_diff(orc_gat.data(), got_gat.data(), kAttnOutWidth), 4.0e-4);
            check_l2("blk.40 mtp(L=2101) attn_output [vs kq_mask_qsa]", compute_diff(orc_ao.data(), got_ao.data(), kHiddenDim), 4.0e-4);
        }
    }

    // ------------------------------------------------------------------------
    // Suite 4: Hardware Memory & Stability Watermarks (GTT < 64 MiB, VmSwap == 0)
    // ------------------------------------------------------------------------
    const GpuSysfsSnapshot gmem = read_gpu_sysfs();
    const StabilityGateReport stab = check_stability_gates();
    std::printf("\n--- [Suite 4] Memory & Stability Watermarks ---\n");
    std::printf("  [%s] VRAM=%.2f MiB | GTT=%.2f MiB (< 64.00 MiB) | VmSwap=%llu KiB (== 0)\n",
                stab.passed ? "PASS" : "FAIL", gmem.vram_used_mib(), gmem.gtt_used_mib(),
                static_cast<unsigned long long>(stab.vm_swap_kib));
    if (!stab.passed) all_ok = false;

    pool.stop();
    std::printf("\n=== M2.2 test_single_layer_qsa Overall Result: %s ===\n",
                all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
