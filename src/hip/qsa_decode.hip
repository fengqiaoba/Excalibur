#include "xcal/qsa_ops.hpp"
#include "src/hip/hip_utils.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace xcal {

// ============================================================================
// 1. Arena Binding & Weight Upload Helpers
// ============================================================================

bool QsaKvCacheView::bind_vram(void* dev_buf,
                               std::size_t buf_bytes,
                               uint32_t max_seq_len,
                               uint32_t vram_window_cap,
                               uint32_t raw_ring_cap,
                               KvPrecision kv_prec) noexcept {
    if (dev_buf == nullptr || max_seq_len == 0 ||
        buf_bytes < required_vram_bytes(max_seq_len, vram_window_cap, raw_ring_cap, kv_prec)) {
        return false;
    }
    const uint32_t kv_cap = (vram_window_cap > 0) ? vram_window_cap : max_seq_len;
    const uint32_t raw_cap = (raw_ring_cap > 0) ? raw_ring_cap : max_seq_len;
    const uint32_t pools = (max_seq_len + 3U) / 4U;
    const std::size_t cell_b = kv_cell_bytes(kv_prec);

    auto* cur = static_cast<uint8_t*>(dev_buf);
    auto carve = [&](std::size_t nbytes) noexcept -> void* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return p;
    };

    d_k_cache = static_cast<fp16_t*>(carve(static_cast<std::size_t>(kv_cap) * cell_b));
    d_v_cache = static_cast<fp16_t*>(carve(static_cast<std::size_t>(kv_cap) * cell_b));
    d_idx_k_raw = static_cast<fp16_t*>(carve(static_cast<std::size_t>(raw_cap) * kIndexerDim * sizeof(fp16_t)));
    d_idx_pos_4d = static_cast<int32_t*>(carve(static_cast<std::size_t>(raw_cap) * 4ULL * sizeof(int32_t)));
    d_idx_k_pool = static_cast<fp16_t*>(carve(static_cast<std::size_t>(pools) * kIndexerDim * sizeof(fp16_t)));

    max_seq = max_seq_len;
    vram_kv_cap = kv_cap;
    idx_raw_cap = raw_cap;
    max_pools = pools;
    kv_precision = kv_prec;
    return true;
}

std::size_t QsaDecodeWorkspaceGpu::required_bytes(uint32_t max_tok, uint32_t max_pools) noexcept {
    const std::size_t t = max_tok;
    const std::size_t p_pad = align_up(std::max<std::size_t>(max_pools, 576ULL), 64ULL);
    std::size_t total = align_up(HcMixWorkspaceGpu::required_bytes(max_tok), 128);

    auto add = [&](std::size_t nbytes) noexcept { total += align_up(nbytes, 128); };

    add(t * kHiddenDim * sizeof(float));                                      // d_cur_mixed
    add(t * kHcStreams * sizeof(float));                                      // d_hc_inject
    add(t * kAttnQGateWidth * sizeof(float));                                 // d_q_gate
    add(t * kAttnKVWidth * sizeof(float));                                    // d_k_raw
    add(t * kAttnKVWidth * sizeof(float));                                    // d_v_raw
    add(t * kIndexerDim * sizeof(float));                                     // d_idx_k_raw_f32
    add(t * (kIndexerHeadsQ * kIndexerDim) * sizeof(float));                  // d_idx_q_raw
    add(t * kAttnOutWidth * sizeof(float));                                   // d_q_rot
    add(t * (kIndexerHeadsQ * kIndexerDim) * sizeof(float));                  // d_idx_q
    add(t * p_pad * sizeof(float));                                           // d_idx_scores
    add(t * kIndexerTopKBlocks * sizeof(int32_t));                            // d_topk_pools
    add(t * kQsaMaxSelectedCells * sizeof(int32_t));                          // d_vis_cells
    add(t * sizeof(uint32_t));                                                // d_vis_counts
    add(t * kQsaMaxFlashSplits * kAttnHeadsQ * sizeof(float));                // d_flash_part_m
    add(t * kQsaMaxFlashSplits * kAttnHeadsQ * sizeof(float));                // d_flash_part_l
    add(t * kQsaMaxFlashSplits * kAttnOutWidth * sizeof(float));              // d_flash_part_o
    add(t * kAttnOutWidth * sizeof(float));                                   // d_attn_gated
    add(t * kHiddenDim * sizeof(float));                                      // d_attn_out
    add(t * kHcTotalWidth * sizeof(float));                                   // d_res_hc_mid

    add(t * kNumExperts * sizeof(float));                                     // d_moe_logits
    add(t * kNumExpertsUsed * sizeof(int32_t));                               // d_topk_ids
    add(t * kNumExpertsUsed * sizeof(float));                                 // d_topk_weights
    add(t * kHiddenDim * sizeof(int8_t));                                     // d_x_qs
    add(t * (kHiddenDim / kQ8BlockSize) * sizeof(float));                     // d_x_d
    add(t * (2ULL * kExpertFfnDim) * sizeof(float));                          // d_gu_tmp
    add(t * kExpertFfnDim * sizeof(float));                                   // d_h_f32
    add(t * kExpertFfnDim * sizeof(int8_t));                                  // d_h_qs
    add(t * (kExpertFfnDim / kQ8BlockSize) * sizeof(float));                  // d_h_d
    add(t * kHiddenDim * sizeof(float));                                      // d_shexp_gated
    add(t * kHiddenDim * sizeof(float));                                      // d_gpu_moe
    add(t * kHiddenDim * sizeof(float));                                      // d_cpu_moe
    add(t * kHiddenDim * sizeof(float));                                      // d_ffn_out
    return total;
}

bool QsaDecodeWorkspaceGpu::bind(void* dev_buf,
                                 std::size_t buf_bytes,
                                 uint32_t max_tok,
                                 uint32_t max_pools) noexcept {
    if (dev_buf == nullptr || max_tok == 0 || buf_bytes < required_bytes(max_tok, max_pools)) {
        return false;
    }
    const std::size_t t = max_tok;
    const std::size_t p_pad = align_up(std::max<std::size_t>(max_pools, 576ULL), 64ULL);

    auto* cur = static_cast<uint8_t*>(dev_buf);
    auto carve = [&](std::size_t nbytes) noexcept -> void* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return p;
    };

    const std::size_t hc_bytes = HcMixWorkspaceGpu::required_bytes(max_tok);
    if (!hc_ws.bind(carve(hc_bytes), hc_bytes, max_tok)) {
        return false;
    }

    d_cur_mixed = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_hc_inject = static_cast<float*>(carve(t * kHcStreams * sizeof(float)));
    d_q_gate = static_cast<float*>(carve(t * kAttnQGateWidth * sizeof(float)));
    d_k_raw = static_cast<float*>(carve(t * kAttnKVWidth * sizeof(float)));
    d_v_raw = static_cast<float*>(carve(t * kAttnKVWidth * sizeof(float)));
    d_idx_k_raw_f32 = static_cast<float*>(carve(t * kIndexerDim * sizeof(float)));
    d_idx_q_raw = static_cast<float*>(carve(t * (kIndexerHeadsQ * kIndexerDim) * sizeof(float)));
    d_q_rot = static_cast<float*>(carve(t * kAttnOutWidth * sizeof(float)));
    d_idx_q = static_cast<float*>(carve(t * (kIndexerHeadsQ * kIndexerDim) * sizeof(float)));
    d_idx_scores = static_cast<float*>(carve(t * p_pad * sizeof(float)));
    d_topk_pools = static_cast<int32_t*>(carve(t * kIndexerTopKBlocks * sizeof(int32_t)));
    d_vis_cells = static_cast<int32_t*>(carve(t * kQsaMaxSelectedCells * sizeof(int32_t)));
    d_vis_counts = static_cast<uint32_t*>(carve(t * sizeof(uint32_t)));
    d_flash_part_m = static_cast<float*>(carve(t * kQsaMaxFlashSplits * kAttnHeadsQ * sizeof(float)));
    d_flash_part_l = static_cast<float*>(carve(t * kQsaMaxFlashSplits * kAttnHeadsQ * sizeof(float)));
    d_flash_part_o = static_cast<float*>(carve(t * kQsaMaxFlashSplits * kAttnOutWidth * sizeof(float)));
    d_attn_gated = static_cast<float*>(carve(t * kAttnOutWidth * sizeof(float)));
    d_attn_out = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_res_hc_mid = static_cast<float*>(carve(t * kHcTotalWidth * sizeof(float)));

    d_moe_logits = static_cast<float*>(carve(t * kNumExperts * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(carve(t * kNumExpertsUsed * sizeof(int32_t)));
    d_topk_weights = static_cast<float*>(carve(t * kNumExpertsUsed * sizeof(float)));
    d_x_qs = static_cast<int8_t*>(carve(t * kHiddenDim * sizeof(int8_t)));
    d_x_d = static_cast<float*>(carve(t * (kHiddenDim / kQ8BlockSize) * sizeof(float)));
    d_gu_tmp = static_cast<float*>(carve(t * (2ULL * kExpertFfnDim) * sizeof(float)));
    d_h_f32 = static_cast<float*>(carve(t * kExpertFfnDim * sizeof(float)));
    d_h_qs = static_cast<int8_t*>(carve(t * kExpertFfnDim * sizeof(int8_t)));
    d_h_d = static_cast<float*>(carve(t * (kExpertFfnDim / kQ8BlockSize) * sizeof(float)));
    d_shexp_gated = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_gpu_moe = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_cpu_moe = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    d_ffn_out = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));

    max_tokens = max_tok;
    max_pools_padded = static_cast<uint32_t>(p_pad);
    return true;
}

bool upload_qsa_layer_weights(VramArena& arena,
                              const PackLoader& pack,
                              uint32_t layer_idx,
                              QsaLayerWeightsGpu* out_w) noexcept {
    if (out_w == nullptr || !is_qsa_layer(layer_idx)) {
        return false;
    }
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    auto find_req = [&](const std::string& suffix) -> const PackTensorDesc* {
        return pack.find_tensor(pfx + suffix);
    };

    auto up_span = [&](const void* src, std::size_t nbytes) -> void* {
        if (src == nullptr) return nullptr;
        void* dst = arena.suballoc(nbytes);
        if (dst == nullptr) return nullptr;
        if (hipMemcpy(dst, src, nbytes, hipMemcpyHostToDevice) != hipSuccess) return nullptr;
        return dst;
    };

    auto up_q8 = [&](const PackTensorDesc& td, Q8_0SView* dst_v) -> bool {
        const Q8_0SView hv = pack.tensor_q8_view(td);
        const std::size_t q_b = static_cast<std::size_t>(hv.rows) * hv.cols;
        const std::size_t d_b = static_cast<std::size_t>(hv.rows) * hv.blocks_per_row() * sizeof(fp16_t);
        dst_v->qs_plane = static_cast<int8_t*>(up_span(hv.qs_plane, q_b));
        dst_v->d_plane = static_cast<fp16_t*>(up_span(hv.d_plane, d_b));
        dst_v->w_sum_plane = nullptr;
        dst_v->rows = hv.rows;
        dst_v->cols = hv.cols;
        return dst_v->qs_plane != nullptr && dst_v->d_plane != nullptr;
    };

    auto up_hc = [&](const char* kind, HcMixWeightsGpu* hc) -> bool {
        const auto* td_norm = find_req(std::string("hc_") + kind + "_norm.weight");
        const auto* td_down = find_req(std::string("hc_") + kind + "_down_inject.weight");
        const auto* td_up = find_req(std::string("hc_") + kind + "_up.weight");
        if (!td_norm || !td_down || !td_up) return false;
        hc->w_norm_f32 = static_cast<const float*>(
            up_span(pack.tensor_f32_ptr(*td_norm), kHcTotalWidth * sizeof(float)));
        hc->has_inject = true;
        if (static_cast<DType>(td_down->dtype) == DType::kBF16) {
            hc->down_is_bf16 = true;
            hc->w_down_inject_bf16 = static_cast<const bf16_t*>(
                up_span(pack.tensor_bf16_ptr(*td_down),
                        static_cast<std::size_t>(kHcDownInjectDim) * kHcTotalWidth * sizeof(bf16_t)));
            if (!hc->w_down_inject_bf16) return false;
        } else {
            hc->down_is_bf16 = false;
            if (!up_q8(*td_down, &hc->w_down_inject_q8)) return false;
        }
        hc->up_is_q8 = false;
        hc->w_up_bf16 = static_cast<const bf16_t*>(
            up_span(pack.tensor_bf16_ptr(*td_up),
                    static_cast<std::size_t>(kHcTotalWidth) * kHcLowRank * sizeof(bf16_t)));
        return hc->w_norm_f32 != nullptr && hc->w_up_bf16 != nullptr;
    };

    QsaLayerWeightsGpu w{};
    w.layer_idx = layer_idx;
    if (!up_hc("attn", &w.hc_attn) || !up_hc("ffn", &w.hc_ffn)) {
        return false;
    }

    auto up_bf16_td = [&](const char* suffix, std::size_t elems) -> const bf16_t* {
        const auto* td = find_req(suffix);
        if (!td) return nullptr;
        return static_cast<const bf16_t*>(up_span(pack.tensor_bf16_ptr(*td), elems * sizeof(bf16_t)));
    };
    auto up_f32_td = [&](const char* suffix, std::size_t elems) -> const float* {
        const auto* td = find_req(suffix);
        if (!td) return nullptr;
        return static_cast<const float*>(up_span(pack.tensor_f32_ptr(*td), elems * sizeof(float)));
    };

    w.attn.w_q_gate_bf16 = up_bf16_td("attn_q.weight", static_cast<std::size_t>(kAttnQGateWidth) * kHiddenDim);
    w.attn.w_k_bf16 = up_bf16_td("attn_k.weight", static_cast<std::size_t>(kAttnKVWidth) * kHiddenDim);
    w.attn.w_v_bf16 = up_bf16_td("attn_v.weight", static_cast<std::size_t>(kAttnKVWidth) * kHiddenDim);
    w.attn.w_out_bf16 = up_bf16_td("attn_output.weight", static_cast<std::size_t>(kHiddenDim) * kAttnOutWidth);
    w.attn.w_q_norm_f32 = up_f32_td("attn_q_norm.weight", kAttnHeadDim);
    w.attn.w_k_norm_f32 = up_f32_td("attn_k_norm.weight", kAttnHeadDim);
    w.attn.w_idx_q_bf16 = up_bf16_td("indexer.q_proj.weight",
                                     static_cast<std::size_t>(kIndexerHeadsQ * kIndexerDim) * kHiddenDim);
    w.attn.w_idx_k_bf16 = up_bf16_td("indexer.k_proj.weight",
                                     static_cast<std::size_t>(kIndexerDim) * kHiddenDim);
    w.attn.w_idx_q_norm_f32 = up_f32_td("indexer.q_norm.weight", kIndexerDim);
    w.attn.w_idx_k_norm_f32 = up_f32_td("indexer.k_norm.weight", kIndexerDim);

    w.w_ffn_gate_inp_bf16 = up_bf16_td("ffn_gate_inp.weight",
                                       static_cast<std::size_t>(kNumExperts) * kHiddenDim);
    w.w_shexp_gate_inp_f32 = up_f32_td("ffn_gate_inp_shexp.weight", kHiddenDim);
    w.w_shexp_gate_up_bf16 = up_bf16_td("ffn_gate_up_shexp.weight",
                                        2ULL * kSharedExpertFfnDim * kHiddenDim);
    w.w_shexp_down_bf16 = up_bf16_td("ffn_down_shexp.weight",
                                     static_cast<std::size_t>(kHiddenDim) * kSharedExpertFfnDim);

    if (!w.attn.w_q_gate_bf16 || !w.attn.w_k_bf16 || !w.attn.w_v_bf16 || !w.attn.w_out_bf16 ||
        !w.attn.w_q_norm_f32 || !w.attn.w_k_norm_f32 || !w.attn.w_idx_q_bf16 || !w.attn.w_idx_k_bf16 ||
        !w.attn.w_idx_q_norm_f32 || !w.attn.w_idx_k_norm_f32 || !w.w_ffn_gate_inp_bf16 ||
        !w.w_shexp_gate_inp_f32 || !w.w_shexp_gate_up_bf16 || !w.w_shexp_down_bf16) {
        return false;
    }

    *out_w = w;
    return true;
}

namespace {

using namespace hip_detail;

#if defined(__HIP_DEVICE_COMPILE__)

inline constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float kAttnKqScale = 0.0625f;              // 1 / sqrt(256) = 1 / 16 (exact 2^-4)

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t imrope_pick_pos(uint32_t pair_m,
                                                       int32_t p_t,
                                                       int32_t p_h,
                                                       int32_t p_w,
                                                       int32_t p_e) noexcept {
    // Interleaved M-RoPE sections = [11, 11, 10, 0] (3*11=33, 3*11=33, 3*10=30)
    const uint32_t rem = pair_m % 3U;
    if (rem == 1U && pair_m < 33U) return p_h;
    if (rem == 2U && pair_m < 30U) return p_w;
    if (rem == 0U && pair_m < 33U) return p_t;
    return p_e;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void apply_imrope_lane32(uint32_t lane,
                                                        int32_t p_t,
                                                        int32_t p_h,
                                                        int32_t p_w,
                                                        int32_t p_e,
                                                        float& x_lo,
                                                        float& x_hi) noexcept {
    const int32_t p_m = imrope_pick_pos(lane, p_t, p_h, p_w, p_e);
    const float theta_scale = powf(kRopeFreqBase, -2.0f / static_cast<float>(kRopeDim));
    const float theta = static_cast<float>(p_m) * powf(theta_scale, static_cast<float>(lane));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float r0 = x_lo * c - x_hi * s;
    const float r1 = x_lo * s + x_hi * c;
    x_lo = r0;
    x_hi = r1;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE bool idx_score_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    return (va > vb) || (va == vb && ia < ib);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void bitonic_sort_512(float* s_val,
                                                     int32_t* s_idx,
                                                     uint32_t offset,
                                                     bool want_desc,
                                                     uint32_t tid) noexcept {
    for (uint32_t size = 2U; size <= 512U; size <<= 1U) {
        for (uint32_t stride = size >> 1U; stride >= 1U; stride >>= 1U) {
            if (tid < 256U) {
                const uint32_t pos = 2U * tid - (tid & (stride - 1U));
                const uint32_t partner = pos + stride;
                const bool dir_desc = want_desc ^ ((pos & size) != 0U);
                const float v0 = s_val[offset + pos];
                const int32_t i0 = s_idx[offset + pos];
                const float v1 = s_val[offset + partner];
                const int32_t i1 = s_idx[offset + partner];
                const bool do_swap = dir_desc ? idx_score_better(v1, i1, v0, i0)
                                              : idx_score_better(v0, i0, v1, i1);
                if (do_swap) {
                    s_val[offset + pos] = v1;
                    s_idx[offset + pos] = i1;
                    s_val[offset + partner] = v0;
                    s_idx[offset + partner] = i0;
                }
            }
            __syncthreads();
        }
    }
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void bitonic_merge_512_desc(float* s_val,
                                                           int32_t* s_idx,
                                                           uint32_t tid) noexcept {
    for (uint32_t stride = 256U; stride >= 1U; stride >>= 1U) {
        if (tid < 256U) {
            const uint32_t pos = 2U * tid - (tid & (stride - 1U));
            const uint32_t partner = pos + stride;
            const float v0 = s_val[pos];
            const int32_t i0 = s_idx[pos];
            const float v1 = s_val[partner];
            const int32_t i1 = s_idx[partner];
            if (idx_score_better(v1, i1, v0, i0)) {
                s_val[pos] = v1;
                s_idx[pos] = i1;
                s_val[partner] = v0;
                s_idx[partner] = i0;
            }
        }
        __syncthreads();
    }
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void bitonic_sort_i32_512_asc(int32_t* s_arr, uint32_t tid) noexcept {
    for (uint32_t size = 2U; size <= 512U; size <<= 1U) {
        for (uint32_t stride = size >> 1U; stride >= 1U; stride >>= 1U) {
            if (tid < 256U) {
                const uint32_t pos = 2U * tid - (tid & (stride - 1U));
                const uint32_t partner = pos + stride;
                const bool dir_asc = ((pos & size) == 0U);
                const int32_t a = s_arr[pos];
                const int32_t b = s_arr[partner];
                if (dir_asc ? (a > b) : (a < b)) {
                    s_arr[pos] = b;
                    s_arr[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

#endif  // defined(__HIP_DEVICE_COMPILE__)

// ----------------------------------------------------------------------------
// Kernel 1: Fused Multi-Projection Wave32 BF16 GEMV (cols = 2048)
//   Projects cur[NTok, 2048] into {Q+Gate(8192), K(512), V(512), idx_k(128), [idx_q(512)]}
//   or StoreOnly {K(512), V(512), idx_k(128)} in a single launch with bit-exact FMA order!
// ----------------------------------------------------------------------------
template <int NTok, bool StoreOnly, bool NeedIdxQ>
__global__ __launch_bounds__(256, 4) void k_qsa_multi_gemv_bf16_w32(
    const bf16_t* __restrict__ w_q_gate,
    const bf16_t* __restrict__ w_k,
    const bf16_t* __restrict__ w_v,
    const bf16_t* __restrict__ w_idx_k,
    const bf16_t* __restrict__ w_idx_q,
    const float* __restrict__ x_f32,
    float* __restrict__ out_q_gate,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_idx_k,
    float* __restrict__ out_idx_q) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kCols = kHiddenDim;  // 2048
    constexpr uint32_t kTotalRows = StoreOnly
                                        ? (kAttnKVWidth * 2U + kIndexerDim)  // 1152
                                        : (kAttnQGateWidth + kAttnKVWidth * 2U + kIndexerDim +
                                           (NeedIdxQ ? (kIndexerHeadsQ * kIndexerDim) : 0U));

    __shared__ float s_part[2][4][NTok];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t row_in_wg = wave_id >> 2U;  // 0..1 (2 rows/WG)
    const uint32_t sk = wave_id & 3U;          // 0..3 (4 waves/row = 512 cols/wave)
    const uint32_t vr = blockIdx.x * 2U + row_in_wg;

    const bf16_t* wr = nullptr;
    float* dst_base = nullptr;
    uint32_t dst_stride = 0U;
    uint32_t dst_row = 0U;

    if (vr < kTotalRows) {
        if constexpr (StoreOnly) {
            if (vr < 512U) {
                dst_row = vr;
                wr = w_k + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_k;
                dst_stride = 512U;
            } else if (vr < 1024U) {
                dst_row = vr - 512U;
                wr = w_v + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_v;
                dst_stride = 512U;
            } else {
                dst_row = vr - 1024U;
                wr = w_idx_k + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_idx_k;
                dst_stride = 128U;
            }
        } else {
            if (vr < 8192U) {
                dst_row = vr;
                wr = w_q_gate + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_q_gate;
                dst_stride = 8192U;
            } else if (vr < 8704U) {
                dst_row = vr - 8192U;
                wr = w_k + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_k;
                dst_stride = 512U;
            } else if (vr < 9216U) {
                dst_row = vr - 8704U;
                wr = w_v + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_v;
                dst_stride = 512U;
            } else if (vr < 9344U) {
                dst_row = vr - 9216U;
                wr = w_idx_k + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_idx_k;
                dst_stride = 128U;
            } else if constexpr (NeedIdxQ) {
                dst_row = vr - 9344U;
                wr = w_idx_q + static_cast<std::size_t>(dst_row) * kCols;
                dst_base = out_idx_q;
                dst_stride = 512U;
            }
        }
    }

    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    auto dot8_exact = [](uint4 w, const float* xt, uint32_t c) noexcept -> float {
        const float4 x0 = *reinterpret_cast<const float4*>(xt + c);
        const float4 x1 = *reinterpret_cast<const float4*>(xt + c + 4U);
        float wf[8];
        unpack_bf16x8(w, wf);
        float p = 0.0f;
        p += wf[0] * x0.x; p += wf[1] * x0.y; p += wf[2] * x0.z; p += wf[3] * x0.w;
        p += wf[4] * x1.x; p += wf[5] * x1.y; p += wf[6] * x1.z; p += wf[7] * x1.w;
        return p;
    };

    if (wr != nullptr) {
        const uint32_t c0 = sk * 512U + lane * 8U;
        const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wr + c0 + 256U);
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float* xt = x_f32 + static_cast<std::size_t>(t) * kCols;
            acc[t] += dot8_exact(w0, xt, c0);
            acc[t] += dot8_exact(w1, xt, c0 + 256U);
        }
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float s = wave32_sum_f32(acc[t]);
        if (lane == 0U) {
            s_part[row_in_wg][sk][t] = s;
        }
    }
    __syncthreads();
    if (wr != nullptr && sk == 0U && lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            dst_base[static_cast<std::size_t>(t) * dst_stride + dst_row] =
                (s_part[row_in_wg][0][t] + s_part[row_in_wg][1][t]) +
                (s_part[row_in_wg][2][t] + s_part[row_in_wg][3][t]);
        }
    }
#else
    (void)w_q_gate; (void)w_k; (void)w_v; (void)w_idx_k; (void)w_idx_q;
    (void)x_f32; (void)out_q_gate; (void)out_k; (void)out_v; (void)out_idx_k; (void)out_idx_q;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 2: Fused Per-Head Q/K/IdxQ RMSNorm + Partial IMRoPE + FP16 KV & RawIdx Append
//   Grid: (num_roles, n_tokens), Block: 32 threads (1 Wave32, 0 B LDS, in-register IMRoPE)
// ----------------------------------------------------------------------------
template <bool StoreOnly, bool KvIsQ8 = false>
__global__ __launch_bounds__(32, 8) void k_qsa_norm_imrope_kv_append(
    const float* __restrict__ q_gate,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ idx_k_raw_f32,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ w_idx_q_norm,
    uint32_t start_pos,
    uint32_t total_batch_tokens,
    const int32_t* __restrict__ mrope_pos_4d,
    int32_t rope_pos_delta,
    float eps,
    fp16_t* __restrict__ d_k_cache,
    fp16_t* __restrict__ d_v_cache,
    fp16_t* __restrict__ d_host_mapped_k,
    fp16_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    fp16_t* __restrict__ d_idx_k_raw_ring,
    int32_t* __restrict__ d_idx_pos_ring,
    uint32_t idx_raw_cap,
    float* __restrict__ out_q_rot,
    float* __restrict__ out_idx_q,
    float* __restrict__ dbg_qcur_normed,
    float* __restrict__ dbg_kcur_normed,
    float* __restrict__ dbg_qcur,
    float* __restrict__ dbg_kcur,
    float* __restrict__ dbg_vcur,
    float* __restrict__ dbg_idx_q) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t role = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos_t = start_pos + t;

    int32_t p_t = static_cast<int32_t>(pos_t) - rope_pos_delta;
    int32_t p_h = p_t;
    int32_t p_w = p_t;
    int32_t p_e = p_t;
    if (mrope_pos_4d != nullptr) {
        p_t = mrope_pos_4d[0U * total_batch_tokens + t];
        p_h = mrope_pos_4d[1U * total_batch_tokens + t];
        p_w = mrope_pos_4d[2U * total_batch_tokens + t];
        p_e = mrope_pos_4d[3U * total_batch_tokens + t];
    }

    if constexpr (!StoreOnly) {
        if (role < kAttnHeadsQ) {
            // 16 GQA Query Heads (head_dim = 256 = 8 strided-32 elements per lane)
            const uint32_t h = role;
            const float* q_src = q_gate + static_cast<std::size_t>(t) * kAttnQGateWidth + h * 512U;
            float v[8];
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = q_src[lane + static_cast<uint32_t>(k) * 32U];
                sq += v[k] * v[k];
            }
            const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = (v[k] * inv_rms) * w_q_norm[lane + static_cast<uint32_t>(k) * 32U];
            }
            if (dbg_qcur_normed != nullptr) {
                float* dn = dbg_qcur_normed + static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dn[lane + static_cast<uint32_t>(k) * 32U] = v[k];
                }
            }
            apply_imrope_lane32(lane, p_t, p_h, p_w, p_e, v[0], v[1]);

            float* q_dst = out_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
                q_dst[d] = v[k];
                if (dbg_qcur != nullptr) {
                    dbg_qcur[static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U + d] = v[k];
                }
            }
            return;
        }
    }

    const uint32_t kv_role_base = StoreOnly ? 0U : kAttnHeadsQ;
    if (role >= kv_role_base && role < kv_role_base + kAttnHeadsKV) {
        // 2 GQA KV Heads (head_dim = 256)
        const uint32_t h_kv = role - kv_role_base;
        const float* ks = k_raw + static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U;
        const float* vs = v_raw + static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U;

        float kv[8], vv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            kv[k] = ks[d];
            vv[k] = vs[d];
            sq += kv[k] * kv[k];
        }
        const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            kv[k] = (kv[k] * inv_rms) * w_k_norm[d];
            if (!StoreOnly && dbg_kcur_normed != nullptr) {
                dbg_kcur_normed[static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U + d] = kv[k];
            }
        }
        apply_imrope_lane32(lane, p_t, p_h, p_w, p_e, kv[0], kv[1]);

        if constexpr (KvIsQ8) {
            const std::size_t vram_b =
                static_cast<std::size_t>(pos_t % vram_kv_cap) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
            const std::size_t host_b =
                static_cast<std::size_t>(pos_t) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
            wave32_store_kv_head_q8(kv, reinterpret_cast<uint8_t*>(d_k_cache) + vram_b, lane);
            wave32_store_kv_head_q8(vv, reinterpret_cast<uint8_t*>(d_v_cache) + vram_b, lane);
            if (d_host_mapped_k != nullptr) {
                wave32_store_kv_head_q8(kv, reinterpret_cast<uint8_t*>(d_host_mapped_k) + host_b, lane);
            }
            if (d_host_mapped_v != nullptr) {
                wave32_store_kv_head_q8(vv, reinterpret_cast<uint8_t*>(d_host_mapped_v) + host_b, lane);
            }
            if (!StoreOnly && (dbg_kcur != nullptr || dbg_vcur != nullptr)) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
                    if (dbg_kcur != nullptr) {
                        dbg_kcur[static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U + d] = kv[k];
                    }
                    if (dbg_vcur != nullptr) {
                        dbg_vcur[static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U + d] = vv[k];
                    }
                }
            }
        } else {
            const std::size_t vram_off =
                static_cast<std::size_t>(pos_t % vram_kv_cap) * kAttnKVWidth + h_kv * 256U;
            const std::size_t host_off =
                static_cast<std::size_t>(pos_t) * kAttnKVWidth + h_kv * 256U;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
                const fp16_t kh{dev_f32_to_f16_bits(kv[k])};
                const fp16_t vh{dev_f32_to_f16_bits(vv[k])};
                d_k_cache[vram_off + d] = kh;
                d_v_cache[vram_off + d] = vh;
                if (d_host_mapped_k != nullptr) {
                    d_host_mapped_k[host_off + d] = kh;
                }
                if (d_host_mapped_v != nullptr) {
                    d_host_mapped_v[host_off + d] = vh;
                }
                if (!StoreOnly && dbg_kcur != nullptr) {
                    dbg_kcur[static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U + d] = kv[k];
                }
                if (!StoreOnly && dbg_vcur != nullptr) {
                    dbg_vcur[static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U + d] = vv[k];
                }
            }
        }
        return;
    }

    const uint32_t idx_k_role = kv_role_base + kAttnHeadsKV;
    if (role == idx_k_role) {
        // Raw un-normed, un-rotated Indexer Key (dim = 128) -> FP16 ring + 4D pos ring
        const uint32_t slot = pos_t % idx_raw_cap;
        const float* src = idx_k_raw_f32 + static_cast<std::size_t>(t) * kIndexerDim;
        fp16_t* dst = d_idx_k_raw_ring + static_cast<std::size_t>(slot) * kIndexerDim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            dst[d] = fp16_t{dev_f32_to_f16_bits(src[d])};
        }
        if (lane < 4U) {
            const int32_t p4[4] = {p_t, p_h, p_w, p_e};
            d_idx_pos_ring[static_cast<std::size_t>(slot) * 4U + lane] = p4[lane];
        }
        return;
    }

    if constexpr (!StoreOnly) {
        // 4 Indexer Query Heads (dim = 128 each) -> RMSNorm_128 + Partial IMRoPE_64
        const uint32_t h_iq = role - (idx_k_role + 1U);
        if (h_iq < kIndexerHeadsQ) {
            const std::size_t off =
                static_cast<std::size_t>(t) * (kIndexerHeadsQ * kIndexerDim) + h_iq * kIndexerDim;
            float v[4];
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] = idx_q_raw[off + lane + static_cast<uint32_t>(k) * 32U];
                sq += v[k] * v[k];
            }
            const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] = (v[k] * inv_rms) * w_idx_q_norm[lane + static_cast<uint32_t>(k) * 32U];
            }
            apply_imrope_lane32(lane, p_t, p_h, p_w, p_e, v[0], v[1]);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
                out_idx_q[off + d] = v[k];
                if (dbg_idx_q != nullptr) {
                    dbg_idx_q[off + d] = v[k];
                }
            }
        }
    }
#else
    (void)q_gate; (void)k_raw; (void)v_raw; (void)idx_k_raw_f32; (void)idx_q_raw;
    (void)w_q_norm; (void)w_k_norm; (void)w_idx_q_norm;
    (void)start_pos; (void)total_batch_tokens; (void)mrope_pos_4d; (void)rope_pos_delta; (void)eps;
    (void)d_k_cache; (void)d_v_cache; (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)d_idx_k_raw_ring; (void)d_idx_pos_ring; (void)idx_raw_cap;
    (void)out_q_rot; (void)out_idx_q;
    (void)dbg_qcur_normed; (void)dbg_kcur_normed; (void)dbg_qcur; (void)dbg_kcur; (void)dbg_vcur; (void)dbg_idx_q;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 3: 4-Token Mean Pool + RMSNorm_128 + First-Member IMRoPE_64 -> FP16 Pool Cache
//   Grid: (num_new_pools), Block: 32 threads (1 Wave32 per newly completed 4-token block)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32, 8) void k_qsa_update_kpool(
    const fp16_t* __restrict__ d_idx_k_raw_ring,
    const int32_t* __restrict__ d_idx_pos_ring,
    uint32_t idx_raw_cap,
    const float* __restrict__ w_idx_k_norm,
    uint32_t first_pool,
    float eps,
    fp16_t* __restrict__ d_idx_k_pool,
    float* __restrict__ dbg_pool_k_new) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p_rel = blockIdx.x;
    const uint32_t p = first_pool + p_rel;
    const uint32_t lane = threadIdx.x;
    const uint32_t c0 = p * kIndexerPoolStride;

    float mean[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t r = 0; r < kIndexerPoolStride; ++r) {
        const uint32_t slot = (c0 + r) % idx_raw_cap;
        const fp16_t* row = d_idx_k_raw_ring + static_cast<std::size_t>(slot) * kIndexerDim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            mean[k] += dev_f16_bits_to_f32(row[lane + static_cast<uint32_t>(k) * 32U].bits);
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mean[k] *= 0.25f;
        sq += mean[k] * mean[k];
    }
    const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mean[k] = (mean[k] * inv_rms) * w_idx_k_norm[lane + static_cast<uint32_t>(k) * 32U];
    }

    const uint32_t first_slot = c0 % idx_raw_cap;
    const int32_t* pos4 = d_idx_pos_ring + static_cast<std::size_t>(first_slot) * 4U;
    apply_imrope_lane32(lane, pos4[0], pos4[1], pos4[2], pos4[3], mean[0], mean[1]);

    fp16_t* dst = d_idx_k_pool + static_cast<std::size_t>(p) * kIndexerDim;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
        if (dbg_pool_k_new != nullptr) {
            dbg_pool_k_new[static_cast<std::size_t>(p_rel) * kIndexerDim + d] = mean[k];
        }
        dst[d] = fp16_t{dev_f32_to_f16_bits(mean[k])};
    }
#else
    (void)d_idx_k_raw_ring; (void)d_idx_pos_ring; (void)idx_raw_cap;
    (void)w_idx_k_norm; (void)first_pool; (void)eps; (void)d_idx_k_pool; (void)dbg_pool_k_new;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 4: Lightning Indexer Multi-Head ReLU Scoring (1/sqrt(128) * sum_h max(0, <q_h, k_p>))
//   Grid: (ceil(score_stride / 8), n_tokens), Block: 256 threads (8 Waves = 8 pools/WG)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_qsa_indexer_score(
    const float* __restrict__ d_idx_q,
    const fp16_t* __restrict__ d_idx_k_pool,
    uint32_t start_pos,
    uint32_t score_stride,
    float* __restrict__ d_out_scores,
    float* __restrict__ dbg_scores) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ XCAL_SECTOR_ALIGN float s_q[kIndexerHeadsQ][kIndexerDim];

    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* qt = d_idx_q + static_cast<std::size_t>(t) * (kIndexerHeadsQ * kIndexerDim);
    for (uint32_t i = tid; i < kIndexerHeadsQ * kIndexerDim; i += 256U) {
        (&s_q[0][0])[i] = qt[i];
    }
    __syncthreads();

    const uint32_t p = blockIdx.x * 8U + wave_id;
    if (p >= score_stride) {
        return;
    }

    const uint32_t pos_t = start_pos + t;
    const uint32_t n_pool_vis = (pos_t + 1U) >> 2U;  // Complete pools with 4p + 3 <= pos_t

    float score = -INFINITY;
    if (p < n_pool_vis) {
        const uint32_t col = lane * 4U;
        const uint2 kv = *reinterpret_cast<const uint2*>(
            d_idx_k_pool + static_cast<std::size_t>(p) * kIndexerDim + col);
        float kf[4];
        unpack_f16x2(kv.x, kf[0], kf[1]);
        unpack_f16x2(kv.y, kf[2], kf[3]);

        float sum_relu = 0.0f;
        #pragma unroll
        for (uint32_t h = 0; h < kIndexerHeadsQ; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][col]);
            const float partial = qv.x * kf[0] + qv.y * kf[1] + qv.z * kf[2] + qv.w * kf[3];
            const float dot = wave32_sum_f32(partial);
            sum_relu += fmaxf(dot, 0.0f);
        }
        score = sum_relu * kInvSqrt128;
    }

    if (lane == 0U) {
        const std::size_t idx = static_cast<std::size_t>(t) * score_stride + p;
        d_out_scores[idx] = score;
        if (dbg_scores != nullptr) {
            dbg_scores[idx] = score;
        }
    }
#else
    (void)d_idx_q; (void)d_idx_k_pool; (void)start_pos;
    (void)score_stride; (void)d_out_scores; (void)dbg_scores;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 5: Exact Streaming Bitonic Top-512 Pool Selection + Ascending Visible Cell Expansion
//   Grid: (n_tokens), Block: 512 threads (8 KiB LDS, < 40 VGPRs, handles up to 512K+ tokens)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(512, 2) void k_qsa_topk_512(
    const float* __restrict__ d_scores,
    uint32_t start_pos,
    uint32_t score_stride,
    int32_t* __restrict__ d_out_topk_pools,
    int32_t* __restrict__ d_out_vis_cells,
    uint32_t* __restrict__ d_out_vis_counts,
    int32_t* __restrict__ dbg_topk_pools) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_val[1024];
    __shared__ int32_t s_idx[1024];
    __shared__ uint32_t s_any_better;

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos_t = start_pos + t;
    const uint32_t n_pool_vis = (pos_t + 1U) >> 2U;
    const uint32_t k_top = (n_pool_vis < kIndexerTopKBlocks) ? n_pool_vis : kIndexerTopKBlocks;

    const float* sc_t = d_scores + static_cast<std::size_t>(t) * score_stride;

    // 1. Seed initial 512 pools and sort descending
    s_val[tid] = (tid < n_pool_vis) ? sc_t[tid] : -INFINITY;
    s_idx[tid] = static_cast<int32_t>(tid);
    __syncthreads();
    bitonic_sort_512(s_val, s_idx, 0U, /*want_desc=*/true, tid);

    // 2. Stream remaining 512-pool chunks with 1-cycle early-out filter + Batcher Top-512 merge
    for (uint32_t p_base = 512U; p_base < n_pool_vis; p_base += 512U) {
        if (tid == 0U) {
            s_any_better = 0U;
        }
        __syncthreads();

        const uint32_t p = p_base + tid;
        const float cv = (p < n_pool_vis) ? sc_t[p] : -INFINITY;
        const int32_t ci = static_cast<int32_t>(p);
        if (idx_score_better(cv, ci, s_val[511], s_idx[511])) {
            s_any_better = 1U;
        }
        __syncthreads();
        if (s_any_better == 0U) {
            continue;
        }

        s_val[512U + tid] = cv;
        s_idx[512U + tid] = ci;
        __syncthreads();

        // Sort candidate half ascending -> [0..511] desc + [512..1023] asc forms a 1024-elem bitonic seq
        bitonic_sort_512(s_val, s_idx, 512U, /*want_desc=*/false, tid);

        const float va = s_val[tid];
        const int32_t ia = s_idx[tid];
        const float vb = s_val[512U + tid];
        const int32_t ib = s_idx[512U + tid];
        if (idx_score_better(vb, ib, va, ia)) {
            s_val[tid] = vb;
            s_idx[tid] = ib;
        }
        __syncthreads();

        bitonic_merge_512_desc(s_val, s_idx, tid);
    }

    // 3. Emit descending Top-512 pool indices (matching llama.cpp indexer_top_k)
    const int32_t sel_pool = s_idx[tid];
    d_out_topk_pools[static_cast<std::size_t>(t) * kIndexerTopKBlocks + tid] = sel_pool;
    if (dbg_topk_pools != nullptr) {
        dbg_topk_pools[static_cast<std::size_t>(t) * kIndexerTopKBlocks + tid] = sel_pool;
    }

    // 4. Sort selected live pools ascending by pool ID and expand to 4*k_top + tail visible cells
    if (tid >= k_top) {
        s_idx[tid] = 0x7fffffff;
    }
    __syncthreads();
    bitonic_sort_i32_512_asc(s_idx, tid);

    int32_t* vis_dst = d_out_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;
    if (tid < k_top) {
        const int32_t c0 = s_idx[tid] * 4;
        vis_dst[tid * 4U + 0U] = c0;
        vis_dst[tid * 4U + 1U] = c0 + 1;
        vis_dst[tid * 4U + 2U] = c0 + 2;
        vis_dst[tid * 4U + 3U] = c0 + 3;
    }
    if (tid == 0U) {
        const uint32_t tail_start = n_pool_vis * 4U;
        const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
        for (uint32_t r = 0; r < tail_cnt; ++r) {
            vis_dst[k_top * 4U + r] = static_cast<int32_t>(tail_start + r);
        }
        d_out_vis_counts[t] = k_top * 4U + tail_cnt;
    }
#else
    (void)d_scores; (void)start_pos; (void)score_stride;
    (void)d_out_topk_pools; (void)d_out_vis_cells; (void)d_out_vis_counts; (void)dbg_topk_pools;
#endif
}

// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// Kernel 5B: Fast 2-Pass 11-bit Histogram + LDS Radix Top-512 Pool Selection (0 spill!)
//   Grid: (n_tokens), Block: 256 threads (emits ascending topk_pools & vis_cells)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_qsa_topk_512_fast(
    const float* __restrict__ d_scores,
    uint32_t start_pos,
    uint32_t score_stride,
    int32_t* __restrict__ d_out_topk_pools,
    int32_t* __restrict__ d_out_vis_cells,
    uint32_t* __restrict__ d_out_vis_counts) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_u[2048];
    __shared__ uint32_t s_cand_p[2048];
    __shared__ uint32_t s_out[512];
    __shared__ uint32_t s_ctrl[8];
    __shared__ uint16_t s_eq_flag[8];
    __shared__ uint16_t s_take_flag[8];

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;

    const uint32_t pos_t = start_pos + t;
    const uint32_t n_pool_vis = (pos_t + 1U) >> 2U;
    const uint32_t k_top = (n_pool_vis < kIndexerTopKBlocks) ? n_pool_vis : kIndexerTopKBlocks;

    int32_t* top_dst = d_out_topk_pools + static_cast<std::size_t>(t) * kIndexerTopKBlocks;
    int32_t* vis_dst = d_out_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;

    if (n_pool_vis <= kIndexerTopKBlocks) {
        for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
            top_dst[i] = static_cast<int32_t>(i);
            if (i < k_top) {
                const int32_t c0 = static_cast<int32_t>(i * 4U);
                vis_dst[i * 4U + 0U] = c0;
                vis_dst[i * 4U + 1U] = c0 + 1;
                vis_dst[i * 4U + 2U] = c0 + 2;
                vis_dst[i * 4U + 3U] = c0 + 3;
            }
        }
        if (tid == 0U) {
            const uint32_t tail_start = n_pool_vis * 4U;
            const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
            for (uint32_t r = 0; r < tail_cnt; ++r) {
                vis_dst[k_top * 4U + r] = static_cast<int32_t>(tail_start + r);
            }
            d_out_vis_counts[t] = k_top * 4U + tail_cnt;
        }
        return;
    }

    const float* row = d_scores + static_cast<std::size_t>(t) * score_stride;
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        s_hist[tid + i * 256U] = 0U;
    }
    __syncthreads();

    const uint32_t n_vec = n_pool_vis >> 2U;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (uint32_t v = tid; v < n_vec; v += 256U) {
        const uint4 qv = row4[v];
        const uint32_t b0 = (qv.x & 0x80000000U) ? 0U : ((qv.x >> 20U) & 0x7ffU);
        const uint32_t b1 = (qv.y & 0x80000000U) ? 0U : ((qv.y >> 20U) & 0x7ffU);
        const uint32_t b2 = (qv.z & 0x80000000U) ? 0U : ((qv.z >> 20U) & 0x7ffU);
        const uint32_t b3 = (qv.w & 0x80000000U) ? 0U : ((qv.w >> 20U) & 0x7ffU);
        const bool all4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
        const uint32_t first_b = __shfl(b0, 0, 32);
        const uint64_t uni_mask = __ballot(all4 && (b0 == first_b));
        if (static_cast<uint32_t>(uni_mask) == 0xffffffffU) {
            if (lane == 0U) atomicAdd(&s_hist[first_b], 128U);
        } else if (all4) {
            atomicAdd(&s_hist[b0], 4U);
        } else {
            atomicAdd(&s_hist[b0], 1U);
            atomicAdd(&s_hist[b1], 1U);
            atomicAdd(&s_hist[b2], 1U);
            atomicAdd(&s_hist[b3], 1U);
        }
    }
    for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
        const uint32_t u = __float_as_uint(row[p]);
        const uint32_t b = (u & 0x80000000U) ? 0U : ((u >> 20U) & 0x7ffU);
        atomicAdd(&s_hist[b], 1U);
    }
    __syncthreads();

    {
        uint32_t sum8 = 0U;
        const uint32_t hi_bin = 2047U - tid * 8U;
        #pragma unroll
        for (uint32_t j = 0; j < 8U; ++j) sum8 += s_hist[hi_bin - j];
        s_cand_u[tid] = sum8;
    }
    __syncthreads();

    if (tid == 0U) {
        uint32_t krem = kIndexerTopKBlocks;
        uint32_t chosen_bin = 0U;
        for (uint32_t blk = 0U; blk < 256U; ++blk) {
            const uint32_t s8 = s_cand_u[blk];
            if (s8 >= krem) {
                const uint32_t hi_b = 2047U - blk * 8U;
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint32_t b = hi_b - j;
                    const uint32_t c = s_hist[b];
                    if (c >= krem) { chosen_bin = b; break; }
                    krem -= c;
                }
                break;
            }
            krem -= s8;
        }
        s_ctrl[0] = chosen_bin;
        s_ctrl[1] = krem;
        s_ctrl[4] = 0U;
        s_ctrl[5] = 0U;
        s_ctrl[6] = s_hist[chosen_bin];
    }
    __syncthreads();

    const uint32_t chosen_bin = s_ctrl[0];
    const uint32_t krem_after_p1 = s_ctrl[1];
    const uint32_t bin_cnt = s_ctrl[6];

    auto bitonic_sort_asc = [&](uint32_t* arr, uint32_t pow2_n) {
        for (uint32_t k = 2U; k <= pow2_n; k <<= 1U) {
            for (uint32_t j = k >> 1U; j > 0U; j >>= 1U) {
                for (uint32_t i = tid; i < pow2_n; i += 256U) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = arr[i];
                        const uint32_t b = arr[ixj];
                        const bool asc = ((i & k) == 0U);
                        if ((asc && a > b) || (!asc && a < b)) {
                            arr[i] = b;
                            arr[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    if (bin_cnt <= 2048U) {
        for (uint32_t v = tid; v < n_vec; v += 256U) {
            const uint4 qv = row4[v];
            const uint32_t p0 = v << 2U;
            const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                const uint32_t b = (u >> 20U) & 0x7ffU;
                if (b > chosen_bin) {
                    const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                    if (idx < kIndexerTopKBlocks) s_out[idx] = p0 + k;
                } else if (b == chosen_bin) {
                    const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                    if (cidx < 2048U) {
                        s_cand_u[cidx] = u;
                        s_cand_p[cidx] = p0 + k;
                    }
                }
            }
        }
        for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
            const uint32_t raw_u = __float_as_uint(row[p]);
            const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
            const uint32_t b = (u >> 20U) & 0x7ffU;
            if (b > chosen_bin) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) s_out[idx] = p;
            } else if (b == chosen_bin) {
                const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                if (cidx < 2048U) {
                    s_cand_u[cidx] = u;
                    s_cand_p[cidx] = p;
                }
            }
        }
        __syncthreads();

        const uint32_t n_cand = s_ctrl[5];
        uint32_t prefix = (chosen_bin << 20U);
        uint32_t mask = 0xfff00000U;
        if (tid == 0U) s_ctrl[1] = krem_after_p1;
        __syncthreads();

        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t shift = (pass == 0U) ? 10U : 0U;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) s_hist[tid + i * 256U] = 0U;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand; i += 256U) {
                const uint32_t u = s_cand_u[i];
                if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
            }
            __syncthreads();
            {
                const uint32_t hi_b = 1023U - tid * 4U;
                s_hist[1024U + tid] = s_hist[hi_b] + s_hist[hi_b - 1U] +
                                      s_hist[hi_b - 2U] + s_hist[hi_b - 3U];
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t krem = s_ctrl[1];
                uint32_t ch = 0U;
                for (uint32_t blk = 0U; blk < 256U; ++blk) {
                    const uint32_t s4 = s_hist[1024U + blk];
                    if (s4 >= krem) {
                        const uint32_t hi_b = 1023U - blk * 4U;
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            const uint32_t b = hi_b - j;
                            const uint32_t c = s_hist[b];
                            if (c >= krem) { ch = b; break; }
                            krem -= c;
                        }
                        break;
                    }
                    krem -= s4;
                }
                s_ctrl[0] = ch;
                s_ctrl[1] = krem;
            }
            __syncthreads();
            prefix |= (s_ctrl[0] << shift);
            mask |= (0x3ffU << shift);
        }

        const uint32_t thresh_u = prefix;
        const uint32_t need_eq = s_ctrl[1];
        if (tid == 0U) s_ctrl[2] = 0U;
        __syncthreads();

        for (uint32_t i = tid; i < n_cand; i += 256U) {
            const uint32_t u = s_cand_u[i];
            if (u > thresh_u) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) s_out[idx] = s_cand_p[i];
            } else if (u == thresh_u) {
                const uint32_t eidx = atomicAdd(&s_ctrl[2], 1U);
                if (eidx < 2048U) s_hist[eidx] = s_cand_p[i];
            }
        }
        __syncthreads();

        const uint32_t n_eq = s_ctrl[2];
        if (need_eq > 0U) {
            if (n_eq > need_eq) {
                uint32_t pow2_eq = 1U;
                while (pow2_eq < n_eq) pow2_eq <<= 1U;
                for (uint32_t i = n_eq + tid; i < pow2_eq; i += 256U) s_hist[i] = 0xffffffffU;
                __syncthreads();
                bitonic_sort_asc(s_hist, pow2_eq);
            }
            const uint32_t base_out = s_ctrl[4];
            for (uint32_t i = tid; i < need_eq; i += 256U) {
                if (base_out + i < kIndexerTopKBlocks) s_out[base_out + i] = s_hist[i];
            }
            __syncthreads();
        }
        bitonic_sort_asc(s_out, 512U);
    } else {
        uint32_t prefix = (chosen_bin << 20U);
        uint32_t mask = 0xfff00000U;
        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t shift = (pass == 0U) ? 10U : 0U;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) s_hist[tid + i * 256U] = 0U;
            __syncthreads();
            for (uint32_t v = tid; v < n_vec; v += 256U) {
                const uint4 qv = row4[v];
                const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (uint32_t k = 0; k < 4U; ++k) {
                    const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                    if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
                }
            }
            for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
                const uint32_t raw_u = __float_as_uint(row[p]);
                const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
                if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t krem = s_ctrl[1];
                uint32_t ch = 0U;
                for (int b = 1023; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (c >= krem) { ch = static_cast<uint32_t>(b); break; }
                    krem -= c;
                }
                s_ctrl[0] = ch;
                s_ctrl[1] = krem;
            }
            __syncthreads();
            prefix |= (s_ctrl[0] << shift);
            mask |= (0x3ffU << shift);
        }
        const uint32_t thresh_u = prefix;
        const uint32_t need_eq = s_ctrl[1];
        if (tid == 0U) { s_ctrl[2] = 0U; s_ctrl[3] = 0U; }
        __syncthreads();
        for (uint32_t p_base = 0; p_base < n_pool_vis; p_base += 256U) {
            const uint32_t p = p_base + tid;
            bool is_gt = false, is_eq = false;
            if (p < n_pool_vis) {
                const uint32_t raw_u = __float_as_uint(row[p]);
                const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
                is_gt = (u > thresh_u);
                is_eq = (u == thresh_u);
            }
            const uint32_t eq_ballot = static_cast<uint32_t>(__ballot(is_eq));
            if (lane == 0U) s_eq_flag[wave_id] = static_cast<uint16_t>(__popc(eq_ballot));
            __syncthreads();
            uint32_t eq_wave_pref = 0U;
            #pragma unroll
            for (uint32_t w = 0; w < 8U; ++w) { if (w < wave_id) eq_wave_pref += s_eq_flag[w]; }
            const uint32_t eq_before = eq_wave_pref + __popc(eq_ballot & lane_mask);
            const bool take = is_gt || (is_eq && (s_ctrl[2] + eq_before < need_eq));
            const uint32_t tk_ballot = static_cast<uint32_t>(__ballot(take));
            if (lane == 0U) s_take_flag[wave_id] = static_cast<uint16_t>(__popc(tk_ballot));
            __syncthreads();
            uint32_t tk_wave_pref = 0U;
            #pragma unroll
            for (uint32_t w = 0; w < 8U; ++w) { if (w < wave_id) tk_wave_pref += s_take_flag[w]; }
            if (take) {
                const uint32_t out_idx = s_ctrl[3] + tk_wave_pref + __popc(tk_ballot & lane_mask);
                if (out_idx < kIndexerTopKBlocks) s_out[out_idx] = p;
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t blk_eq = 0U, blk_take = 0U;
                #pragma unroll
                for (uint32_t w = 0; w < 8U; ++w) { blk_eq += s_eq_flag[w]; blk_take += s_take_flag[w]; }
                s_ctrl[2] += blk_eq;
                s_ctrl[3] += blk_take;
            }
            __syncthreads();
        }
    }

    for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
        const int32_t pid = static_cast<int32_t>(s_out[i]);
        top_dst[i] = pid;
        const int32_t c0 = pid * 4;
        vis_dst[i * 4U + 0U] = c0;
        vis_dst[i * 4U + 1U] = c0 + 1;
        vis_dst[i * 4U + 2U] = c0 + 2;
        vis_dst[i * 4U + 3U] = c0 + 3;
    }
    if (tid == 0U) {
        const uint32_t tail_start = n_pool_vis * 4U;
        const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
        for (uint32_t r = 0; r < tail_cnt; ++r) {
            vis_dst[kIndexerTopKBlocks * 4U + r] = static_cast<int32_t>(tail_start + r);
        }
        d_out_vis_counts[t] = kIndexerTopKBlocks * 4U + tail_cnt;
    }
#else
    (void)d_scores; (void)start_pos; (void)score_stride;
    (void)d_out_topk_pools; (void)d_out_vis_cells; (void)d_out_vis_counts;
#endif
}


struct QsaColdKvGather14Job {
    const uint32_t* u_beg = nullptr;
    std::size_t n_blks = 0;
    std::size_t blk_bytes = 0;
    const uint8_t* src_kv = nullptr;
    uint8_t* dst_kv = nullptr;
    uint32_t blks_per_tile = 16U;
    uint32_t total_tiles = 0;
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_tile{0};
};

void qsa_cold_kv_gather14_worker(uint32_t, bool, void* vctx) noexcept {
    auto* j = static_cast<QsaColdKvGather14Job*>(vctx);
    const std::size_t blk_bytes = j->blk_bytes;
    while (true) {
        const uint32_t tile = j->next_tile.fetch_add(1U, std::memory_order_relaxed);
        if (tile >= j->total_tiles) break;
        const std::size_t b0 = static_cast<std::size_t>(tile) * j->blks_per_tile;
        const std::size_t b1 = std::min(j->n_blks, b0 + j->blks_per_tile);
        for (std::size_t bi = b0; bi < b1; ++bi) {
            const std::size_t src_b = static_cast<std::size_t>(j->u_beg[bi]) * blk_bytes;
            std::memcpy(j->dst_kv + bi * blk_bytes, j->src_kv + src_b, blk_bytes);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: Wave32 8:1 GQA Split-K Flash-Decoding (head_dim = 256, 16:2 GQA)
//   Grid: (num_splits, kAttnHeadsKV=2, n_tokens), Block: 256 threads (8 Waves = 8 Q heads!)
//   Native RDNA3 packed FP16 (`v_dot2acc_f32_f16` + `v_pk_fma_f16` + 32-cell tile softmax)
//   with bank-conflict-free 4.125 KiB LDS broadcast across all 8 GQA query heads!
// ----------------------------------------------------------------------------
template <bool IsSparse>
__global__ __launch_bounds__(256, 4) void k_qsa_flash_decode_splitk(
    const float* __restrict__ d_q_rot,
    const fp16_t* __restrict__ d_k_cache,
    const fp16_t* __restrict__ d_v_cache,
    const fp16_t* __restrict__ d_host_mapped_k,
    const fp16_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    uint32_t window_min_pos,
    uint32_t start_pos,
    const int32_t* __restrict__ d_vis_cells,
    const uint32_t* __restrict__ d_vis_counts,
    uint32_t num_splits,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_part_o) {
#if defined(__HIP_DEVICE_COMPILE__)
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    constexpr float kKqMaxOffset = 3.0f * 0.6931f;
    constexpr float kNegHalfMax = -1.7014118e38f;  // -FLT_MAX / 2

    // +1 uint4 padding eliminates 32-bank LDS conflicts; reused for K (Phase A) & V (Phase B)
    __shared__ XCAL_SECTOR_ALIGN uint4 s_kv_tile[8][33];

    const uint32_t split_id = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t t = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;  // 0..7 -> Q head offset within GQA group
    const uint32_t lane = tid & 31U;
    const uint32_t h_q = h_kv * kAttnGqaRatio + wave_id;
    const uint32_t col8 = lane * 8U;

    const uint32_t n_vis = IsSparse ? d_vis_counts[t] : (start_pos + t + 1U);
    const uint32_t cells_per_split = ((n_vis + num_splits - 1U) / num_splits + 31U) & ~31U;
    const uint32_t idx_beg = split_id * cells_per_split;
    const uint32_t idx_end = (idx_beg < n_vis)
                                 ? ((idx_beg + cells_per_split < n_vis) ? (idx_beg + cells_per_split) : n_vis)
                                 : idx_beg;

    const float* q_ptr = d_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h_q * 256U + col8;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4U);
    const f16x2_t q_h2[4] = {
        f16x2_t{static_cast<_Float16>(q0.x * kAttnKqScale), static_cast<_Float16>(q0.y * kAttnKqScale)},
        f16x2_t{static_cast<_Float16>(q0.z * kAttnKqScale), static_cast<_Float16>(q0.w * kAttnKqScale)},
        f16x2_t{static_cast<_Float16>(q1.x * kAttnKqScale), static_cast<_Float16>(q1.y * kAttnKqScale)},
        f16x2_t{static_cast<_Float16>(q1.z * kAttnKqScale), static_cast<_Float16>(q1.w * kAttnKqScale)},
    };

    float m_i = kNegHalfMax;
    float l_i = 0.0f;
    float o_split[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t* vis_t = IsSparse ? (d_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells) : nullptr;

    for (uint32_t win_base = idx_beg; win_base < idx_end; win_base += 32U) {
        const uint32_t win_cnt = (idx_end - win_base < 32U) ? (idx_end - win_base) : 32U;
        float my_score = kNegHalfMax;

        // Phase A: 4x8 cooperative K sub-tile loads + Wave32 `v_dot2acc_f32_f16` KQ scores
        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_k == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const fp16_t* k_base = in_vram ? d_k_cache : d_host_mapped_k;
                const std::size_t off = slot * kAttnKVWidth + h_kv * 256U + col8;
                s_kv_tile[wave_id][lane] = *reinterpret_cast<const uint4*>(k_base + off);
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint4 kv = s_kv_tile[j][lane];
                float dot = 0.0f;
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.x), q_h2[0], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.y), q_h2[1], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.z), q_h2[2], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.w), q_h2[3], dot, false);
                const float score = wave32_sum_f32(dot);
                if (lane == sub + j) {
                    my_score = score;
                }
            }
            __syncthreads();
        }

        // Per-32-cell tile local softmax with RDNA3 FATTN_KQ_MAX_OFFSET = 3*ln(2)
        const bool lane_valid = (lane < win_cnt);
        const float cand_max = lane_valid ? (my_score + kKqMaxOffset) : kNegHalfMax;
        const float m_tile = wave32_max_f32(cand_max);
        const float my_val = lane_valid ? expf(my_score - m_tile) : 0.0f;
        const float l_tile = wave32_sum_f32(my_val);
        const int my_w_bits = static_cast<int>(dev_f32_to_f16_bits(my_val));

        f16x2_t tile_o_h2[4] = {
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
        };

        // Phase B: 4x8 cooperative V sub-tile loads + packed single-rounding `v_pk_fma_f16` VKQ
        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_v == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const fp16_t* v_base = in_vram ? d_v_cache : d_host_mapped_v;
                const std::size_t off = slot * kAttnKVWidth + h_kv * 256U + col8;
                s_kv_tile[wave_id][lane] = *reinterpret_cast<const uint4*>(v_base + off);
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint16_t wb = static_cast<uint16_t>(__shfl(my_w_bits, static_cast<int>(sub + j), 32));
                const _Float16 wh = __builtin_bit_cast(_Float16, wb);
                const f16x2_t wh2{wh, wh};
                const uint4 vv = s_kv_tile[j][lane];
                tile_o_h2[0] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.x), wh2, tile_o_h2[0]);
                tile_o_h2[1] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.y), wh2, tile_o_h2[1]);
                tile_o_h2[2] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.z), wh2, tile_o_h2[2]);
                tile_o_h2[3] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.w), wh2, tile_o_h2[3]);
            }
            __syncthreads();
        }

        // Merge 32-cell FP16 tile into split's FP32 accumulator (split-count invariant!)
        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = expf(m_i - m_new);
        const float beta = expf(m_tile - m_new);
        m_i = m_new;
        l_i = l_i * alpha + l_tile * beta;
        o_split[0] = o_split[0] * alpha + static_cast<float>(tile_o_h2[0][0]) * beta;
        o_split[1] = o_split[1] * alpha + static_cast<float>(tile_o_h2[0][1]) * beta;
        o_split[2] = o_split[2] * alpha + static_cast<float>(tile_o_h2[1][0]) * beta;
        o_split[3] = o_split[3] * alpha + static_cast<float>(tile_o_h2[1][1]) * beta;
        o_split[4] = o_split[4] * alpha + static_cast<float>(tile_o_h2[2][0]) * beta;
        o_split[5] = o_split[5] * alpha + static_cast<float>(tile_o_h2[2][1]) * beta;
        o_split[6] = o_split[6] * alpha + static_cast<float>(tile_o_h2[3][0]) * beta;
        o_split[7] = o_split[7] * alpha + static_cast<float>(tile_o_h2[3][1]) * beta;
    }

    const std::size_t meta_idx =
        (static_cast<std::size_t>(t) * num_splits + split_id) * kAttnHeadsQ + h_q;
    if (lane == 0U) {
        d_part_m[meta_idx] = m_i;
        d_part_l[meta_idx] = l_i;
    }
    float* o_dst = d_part_o + meta_idx * 256U + col8;
    *reinterpret_cast<float4*>(o_dst) = make_float4(o_split[0], o_split[1], o_split[2], o_split[3]);
    *reinterpret_cast<float4*>(o_dst + 4U) = make_float4(o_split[4], o_split[5], o_split[6], o_split[7]);
#else
    (void)d_q_rot; (void)d_k_cache; (void)d_v_cache;
    (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)window_min_pos; (void)start_pos; (void)d_vis_cells; (void)d_vis_counts;
    (void)num_splits; (void)d_part_m; (void)d_part_l; (void)d_part_o;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 6b: Wave32 8:1 GQA Split-K Flash-Decoding for Q8_0 KV (Pure FP32 QK/PV/Softmax, 0 spill)
// ----------------------------------------------------------------------------
template <bool IsSparse>
__global__ __launch_bounds__(256, 4) void k_qsa_flash_decode_splitk_q8(
    const float* __restrict__ d_q_rot,
    const uint8_t* __restrict__ d_k_cache,
    const uint8_t* __restrict__ d_v_cache,
    const uint8_t* __restrict__ d_host_mapped_k,
    const uint8_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    uint32_t window_min_pos,
    uint32_t start_pos,
    const int32_t* __restrict__ d_vis_cells,
    const uint32_t* __restrict__ d_vis_counts,
    uint32_t num_splits,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_part_o) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kNegHalfMax = -1.7014118e38f;
    __shared__ XCAL_SECTOR_ALIGN uint2 s_kv_q8[8][33];
    __shared__ uint16_t s_kv_d[8][10];

    const uint32_t split_id = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t t = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t h_q = h_kv * kAttnGqaRatio + wave_id;
    const uint32_t col8 = lane * 8U;
    const uint32_t g_idx = lane >> 2U;

    const uint32_t n_vis = IsSparse ? d_vis_counts[t] : (start_pos + t + 1U);
    const uint32_t cells_per_split = ((n_vis + num_splits - 1U) / num_splits + 31U) & ~31U;
    const uint32_t idx_beg = split_id * cells_per_split;
    const uint32_t idx_end = (idx_beg < n_vis)
                                 ? ((idx_beg + cells_per_split < n_vis) ? (idx_beg + cells_per_split) : n_vis)
                                 : idx_beg;

    const float* q_ptr = d_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h_q * 256U + col8;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4U);
    const float qs0x = q0.x * kAttnKqScale;
    const float qs0y = q0.y * kAttnKqScale;
    const float qs0z = q0.z * kAttnKqScale;
    const float qs0w = q0.w * kAttnKqScale;
    const float qs1x = q1.x * kAttnKqScale;
    const float qs1y = q1.y * kAttnKqScale;
    const float qs1z = q1.z * kAttnKqScale;
    const float qs1w = q1.w * kAttnKqScale;

    float m_i = kNegHalfMax;
    float l_i = 0.0f;
    float o_split[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t* vis_t = IsSparse ? (d_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells) : nullptr;

    for (uint32_t win_base = idx_beg; win_base < idx_end; win_base += 32U) {
        const uint32_t win_cnt = (idx_end - win_base < 32U) ? (idx_end - win_base) : 32U;
        float my_score = kNegHalfMax;

        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_k == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const uint8_t* k_base = in_vram ? d_k_cache : d_host_mapped_k;
                const std::size_t head_off = slot * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
                s_kv_q8[wave_id][lane] = *reinterpret_cast<const uint2*>(k_base + head_off + col8);
                if (lane < 8U) {
                    s_kv_d[wave_id][lane] = *reinterpret_cast<const uint16_t*>(k_base + head_off + 256U + lane * 2U);
                }
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint2 qv = s_kv_q8[j][lane];
                const float sc = dev_f16_bits_to_f32(s_kv_d[j][g_idx]);
                const int32_t x0 = static_cast<int32_t>(qv.x);
                const int32_t x1 = static_cast<int32_t>(qv.y);
                const float dot = (static_cast<float>(static_cast<int8_t>(x0)) * qs0x +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 8)) * qs0y +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 16)) * qs0z +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 24)) * qs0w +
                                   static_cast<float>(static_cast<int8_t>(x1)) * qs1x +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 8)) * qs1y +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 16)) * qs1z +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 24)) * qs1w) * sc;
                const float score = wave32_sum_f32(dot);
                if (lane == sub + j) {
                    my_score = score;
                }
            }
            __syncthreads();
        }

        const bool lane_valid = (lane < win_cnt);
        const float m_tile = wave32_max_f32(lane_valid ? my_score : kNegHalfMax);
        const float my_val = lane_valid ? expf(my_score - m_tile) : 0.0f;
        const float l_tile = wave32_sum_f32(my_val);

        float tile_o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_v == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const uint8_t* v_base = in_vram ? d_v_cache : d_host_mapped_v;
                const std::size_t head_off = slot * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
                s_kv_q8[wave_id][lane] = *reinterpret_cast<const uint2*>(v_base + head_off + col8);
                if (lane < 8U) {
                    s_kv_d[wave_id][lane] = *reinterpret_cast<const uint16_t*>(v_base + head_off + 256U + lane * 2U);
                }
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const float wf = __shfl(my_val, static_cast<int>(sub + j), 32);
                const float wsc = wf * dev_f16_bits_to_f32(s_kv_d[j][g_idx]);
                const uint2 vv = s_kv_q8[j][lane];
                const int32_t y0 = static_cast<int32_t>(vv.x);
                const int32_t y1 = static_cast<int32_t>(vv.y);
                tile_o[0] += static_cast<float>(static_cast<int8_t>(y0)) * wsc;
                tile_o[1] += static_cast<float>(static_cast<int8_t>(y0 >> 8)) * wsc;
                tile_o[2] += static_cast<float>(static_cast<int8_t>(y0 >> 16)) * wsc;
                tile_o[3] += static_cast<float>(static_cast<int8_t>(y0 >> 24)) * wsc;
                tile_o[4] += static_cast<float>(static_cast<int8_t>(y1)) * wsc;
                tile_o[5] += static_cast<float>(static_cast<int8_t>(y1 >> 8)) * wsc;
                tile_o[6] += static_cast<float>(static_cast<int8_t>(y1 >> 16)) * wsc;
                tile_o[7] += static_cast<float>(static_cast<int8_t>(y1 >> 24)) * wsc;
            }
            __syncthreads();
        }

        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = expf(m_i - m_new);
        const float beta = expf(m_tile - m_new);
        m_i = m_new;
        l_i = l_i * alpha + l_tile * beta;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            o_split[k] = o_split[k] * alpha + tile_o[k] * beta;
        }
    }

    const std::size_t meta_idx =
        (static_cast<std::size_t>(t) * num_splits + split_id) * kAttnHeadsQ + h_q;
    if (lane == 0U) {
        d_part_m[meta_idx] = m_i;
        d_part_l[meta_idx] = l_i;
    }
    float* o_dst = d_part_o + meta_idx * 256U + col8;
    *reinterpret_cast<float4*>(o_dst) = make_float4(o_split[0], o_split[1], o_split[2], o_split[3]);
    *reinterpret_cast<float4*>(o_dst + 4U) = make_float4(o_split[4], o_split[5], o_split[6], o_split[7]);
#else
    (void)d_q_rot; (void)d_k_cache; (void)d_v_cache;
    (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)window_min_pos; (void)start_pos; (void)d_vis_cells; (void)d_vis_counts;
    (void)num_splits; (void)d_part_m; (void)d_part_l; (void)d_part_o;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 7: Split-K Log-Sum-Exp Merge + Fused Sigmoid Output Gate (attn_pregate -> attn_gated)
//   Grid: (kAttnHeadsQ=16, n_tokens), Block: 256 threads (1 thread per head channel d=0..255)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_qsa_flash_reduce_gate(
    const float* __restrict__ d_part_m,
    const float* __restrict__ d_part_l,
    const float* __restrict__ d_part_o,
    const float* __restrict__ d_q_gate,
    uint32_t num_splits,
    float* __restrict__ d_out_attn_gated,
    float* __restrict__ dbg_attn_pregate,
    float* __restrict__ dbg_attn_gated) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;

    float m_max = -INFINITY;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const std::size_t idx = (static_cast<std::size_t>(t) * num_splits + s) * kAttnHeadsQ + h;
        if (d_part_l[idx] > 0.0f) {
            m_max = fmaxf(m_max, d_part_m[idx]);
        }
    }

    float denom = 0.0f;
    float numer = 0.0f;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const std::size_t idx = (static_cast<std::size_t>(t) * num_splits + s) * kAttnHeadsQ + h;
        const float ls = d_part_l[idx];
        if (ls <= 0.0f) {
            continue;
        }
        const float w = expf(d_part_m[idx] - m_max);
        denom += ls * w;
        numer += d_part_o[idx * 256U + d] * w;
    }

    const float pregate = (denom > 0.0f) ? (numer / denom) : 0.0f;
    const float gate_raw =
        d_q_gate[static_cast<std::size_t>(t) * kAttnQGateWidth + h * 512U + 256U + d];
    const float gated = pregate * dev_sigmoid(gate_raw);

    const std::size_t out_idx = static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U + d;
    d_out_attn_gated[out_idx] = gated;
    if (dbg_attn_pregate != nullptr) {
        dbg_attn_pregate[out_idx] = pregate;
    }
    if (dbg_attn_gated != nullptr) {
        dbg_attn_gated[out_idx] = gated;
    }
#else
    (void)d_part_m; (void)d_part_l; (void)d_part_o; (void)d_q_gate;
    (void)num_splits; (void)d_out_attn_gated; (void)dbg_attn_pregate; (void)dbg_attn_gated;
#endif
}

}  // namespace

namespace {

template <bool StoreOnly, bool NeedIdxQ>
hipError_t launch_qsa_multi_gemv(const QsaAttnWeightsGpu& w,
                                 const float* d_cur_mixed,
                                 uint32_t n_tokens,
                                 QsaDecodeWorkspaceGpu& ws,
                                 hipStream_t stream) noexcept {
    constexpr uint32_t kTotalRows = StoreOnly
                                        ? (kAttnKVWidth * 2U + kIndexerDim)
                                        : (kAttnQGateWidth + kAttnKVWidth * 2U + kIndexerDim +
                                           (NeedIdxQ ? (kIndexerHeadsQ * kIndexerDim) : 0U));
    const uint32_t grid_x = (kTotalRows + 1U) / 2U;

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += 5U) {
        const uint32_t kt = std::min<uint32_t>(5U, n_tokens - t0);
        const float* x_sub = d_cur_mixed + static_cast<std::size_t>(t0) * kHiddenDim;
        float* qg_sub = StoreOnly ? nullptr : (ws.d_q_gate + static_cast<std::size_t>(t0) * kAttnQGateWidth);
        float* k_sub = ws.d_k_raw + static_cast<std::size_t>(t0) * kAttnKVWidth;
        float* v_sub = ws.d_v_raw + static_cast<std::size_t>(t0) * kAttnKVWidth;
        float* ik_sub = ws.d_idx_k_raw_f32 + static_cast<std::size_t>(t0) * kIndexerDim;
        float* iq_sub = NeedIdxQ ? (ws.d_idx_q_raw + static_cast<std::size_t>(t0) * (kIndexerHeadsQ * kIndexerDim))
                                 : nullptr;

        switch (kt) {
            case 1:
                k_qsa_multi_gemv_bf16_w32<1, StoreOnly, NeedIdxQ><<<dim3(grid_x), dim3(256), 0, stream>>>(
                    w.w_q_gate_bf16, w.w_k_bf16, w.w_v_bf16, w.w_idx_k_bf16, w.w_idx_q_bf16,
                    x_sub, qg_sub, k_sub, v_sub, ik_sub, iq_sub);
                break;
            case 2:
                k_qsa_multi_gemv_bf16_w32<2, StoreOnly, NeedIdxQ><<<dim3(grid_x), dim3(256), 0, stream>>>(
                    w.w_q_gate_bf16, w.w_k_bf16, w.w_v_bf16, w.w_idx_k_bf16, w.w_idx_q_bf16,
                    x_sub, qg_sub, k_sub, v_sub, ik_sub, iq_sub);
                break;
            case 3:
                k_qsa_multi_gemv_bf16_w32<3, StoreOnly, NeedIdxQ><<<dim3(grid_x), dim3(256), 0, stream>>>(
                    w.w_q_gate_bf16, w.w_k_bf16, w.w_v_bf16, w.w_idx_k_bf16, w.w_idx_q_bf16,
                    x_sub, qg_sub, k_sub, v_sub, ik_sub, iq_sub);
                break;
            case 4:
                k_qsa_multi_gemv_bf16_w32<4, StoreOnly, NeedIdxQ><<<dim3(grid_x), dim3(256), 0, stream>>>(
                    w.w_q_gate_bf16, w.w_k_bf16, w.w_v_bf16, w.w_idx_k_bf16, w.w_idx_q_bf16,
                    x_sub, qg_sub, k_sub, v_sub, ik_sub, iq_sub);
                break;
            default:
                k_qsa_multi_gemv_bf16_w32<5, StoreOnly, NeedIdxQ><<<dim3(grid_x), dim3(256), 0, stream>>>(
                    w.w_q_gate_bf16, w.w_k_bf16, w.w_v_bf16, w.w_idx_k_bf16, w.w_idx_q_bf16,
                    x_sub, qg_sub, k_sub, v_sub, ik_sub, iq_sub);
                break;
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    return hipSuccess;
}

hipError_t maybe_d2d(void* dst, const void* src, std::size_t nbytes, hipStream_t stream) noexcept {
    if (dst == nullptr || src == nullptr || nbytes == 0) {
        return hipSuccess;
    }
    return hipMemcpyAsync(dst, src, nbytes, hipMemcpyDeviceToDevice, stream);
}

}  // namespace

// ============================================================================
// 2. Public QSA Store-Only KV Populate, Attention Sublayer & Full Layer API
// ============================================================================

namespace {

hipError_t copy_d2h_bounced_qsa(void* h_dst,
                                const void* d_src,
                                std::size_t nbytes,
                                void* h_bounce,
                                std::size_t bounce_bytes,
                                hipStream_t stream) noexcept {
    if (nbytes == 0U) return hipSuccess;
    if (h_bounce == nullptr || bounce_bytes == 0U) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream));
        return hipStreamSynchronize(stream);
    }
    auto* dst = static_cast<uint8_t*>(h_dst);
    const auto* src = static_cast<const uint8_t*>(d_src);
    std::size_t off = 0U;
    while (off < nbytes) {
        const std::size_t step = std::min(bounce_bytes, nbytes - off);
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_bounce, src + off, step, hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
        std::memcpy(dst + off, h_bounce, step);
        off += step;
    }
    return hipSuccess;
}

hipError_t copy_h2d_bounced_qsa(void* d_dst,
                                const void* h_src,
                                std::size_t nbytes,
                                void* h_bounce,
                                std::size_t bounce_bytes,
                                hipStream_t stream) noexcept {
    if (nbytes == 0U) return hipSuccess;
    if (h_bounce == nullptr || bounce_bytes == 0U) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream));
        return hipStreamSynchronize(stream);
    }
    auto* dst = static_cast<uint8_t*>(d_dst);
    const auto* src = static_cast<const uint8_t*>(h_src);
    std::size_t off = 0U;
    while (off < nbytes) {
        const std::size_t step = std::min(bounce_bytes, nbytes - off);
        std::memcpy(h_bounce, src + off, step);
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(dst + off, h_bounce, step, hipMemcpyHostToDevice, stream));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
        off += step;
    }
    return hipSuccess;
}

}  // namespace

hipError_t mirror_qsa_kv_range_to_host(const QsaKvCacheView& kv,
                                       uint32_t start_pos,
                                       uint32_t n_tokens,
                                       hipStream_t stream) noexcept {
    if (n_tokens == 0U || kv.h_k_host_kv == nullptr || kv.h_v_host_kv == nullptr ||
        kv.d_host_mapped_k != nullptr) {
        return hipSuccess;
    }
    const std::size_t cell_bytes = kv_cell_bytes(kv.kv_precision);
    auto* hk_b = reinterpret_cast<uint8_t*>(kv.h_k_host_kv);
    auto* hv_b = reinterpret_cast<uint8_t*>(kv.h_v_host_kv);
    const auto* dk_b = reinterpret_cast<const uint8_t*>(kv.d_k_cache);
    const auto* dv_b = reinterpret_cast<const uint8_t*>(kv.d_v_cache);
    uint32_t done = 0U;
    while (done < n_tokens) {
        const uint32_t pos = start_pos + done;
        const uint32_t slot = pos % kv.vram_kv_cap;
        const uint32_t span = std::min<uint32_t>(n_tokens - done, kv.vram_kv_cap - slot);
        const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
        const std::size_t d_off = static_cast<std::size_t>(slot) * cell_bytes;
        const std::size_t h_off = static_cast<std::size_t>(pos) * cell_bytes;
        if (kv.h_bounce_pinned != nullptr && 2ULL * bytes <= kv.bounce_bytes) {
            auto* bk = static_cast<uint8_t*>(kv.h_bounce_pinned);
            auto* bv = bk + bytes;
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(bk, dk_b + d_off, bytes, hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(bv, dv_b + d_off, bytes, hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
            std::memcpy(hk_b + h_off, bk, bytes);
            std::memcpy(hv_b + h_off, bv, bytes);
        } else {
            XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced_qsa(
                hk_b + h_off, dk_b + d_off, bytes,
                kv.h_bounce_pinned, kv.bounce_bytes, stream));
            XCAL_HIP_RETURN_IF_ERR(copy_d2h_bounced_qsa(
                hv_b + h_off, dv_b + d_off, bytes,
                kv.h_bounce_pinned, kv.bounce_bytes, stream));
        }
        done += span;
    }
    return hipSuccess;
}



hipError_t qsa_populate_kv_from_mixed_gpu(const float* d_cur_mixed,
                                          uint32_t start_pos,
                                          uint32_t n_tokens,
                                          const QsaAttnWeightsGpu& weights,
                                          QsaKvCacheView& kv_cache,
                                          QsaDecodeWorkspaceGpu& ws,
                                          const int32_t* d_mrope_pos_4d,
                                          float eps,
                                          hipStream_t stream,
                                          int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_cur_mixed == nullptr || ws.max_tokens == 0 ||
        weights.w_k_bf16 == nullptr || weights.w_v_bf16 == nullptr ||
        weights.w_idx_k_bf16 == nullptr || weights.w_k_norm_f32 == nullptr ||
        weights.w_idx_k_norm_f32 == nullptr || kv_cache.d_k_cache == nullptr ||
        kv_cache.d_v_cache == nullptr || kv_cache.d_idx_k_raw == nullptr ||
        kv_cache.d_idx_k_pool == nullptr || start_pos + n_tokens > kv_cache.max_seq) {
        return hipErrorInvalidValue;
    }

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += ws.max_tokens) {
        const uint32_t chunk_t = std::min<uint32_t>(ws.max_tokens, n_tokens - t0);
        const uint32_t sub_start = start_pos + t0;
        const float* x_sub = d_cur_mixed + static_cast<std::size_t>(t0) * kHiddenDim;
        const int32_t* pos_sub = (d_mrope_pos_4d != nullptr) ? (d_mrope_pos_4d + t0) : nullptr;

        XCAL_HIP_RETURN_IF_ERR((launch_qsa_multi_gemv<true, false>(
            weights, x_sub, chunk_t, ws, stream)));

        if (kv_cache.kv_precision == KvPrecision::kInt8) {
            k_qsa_norm_imrope_kv_append<true, true><<<dim3(3U, chunk_t), dim3(32), 0, stream>>>(
                nullptr, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr,
                nullptr, weights.w_k_norm_f32, nullptr,
                sub_start, n_tokens, pos_sub, rope_pos_delta, eps,
                kv_cache.d_k_cache, kv_cache.d_v_cache,
                kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
                kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
                nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        } else {
            k_qsa_norm_imrope_kv_append<true, false><<<dim3(3U, chunk_t), dim3(32), 0, stream>>>(
                nullptr, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr,
                nullptr, weights.w_k_norm_f32, nullptr,
                sub_start, n_tokens, pos_sub, rope_pos_delta, eps,
                kv_cache.d_k_cache, kv_cache.d_v_cache,
                kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
                kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
                nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const uint32_t first_pool = sub_start / kIndexerPoolStride;
        const uint32_t end_pool = (sub_start + chunk_t) / kIndexerPoolStride;
        if (end_pool > first_pool) {
            const uint32_t num_new_pools = end_pool - first_pool;
            k_qsa_update_kpool<<<dim3(num_new_pools), dim3(32), 0, stream>>>(
                kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
                weights.w_idx_k_norm_f32, first_pool, eps,
                kv_cache.d_idx_k_pool, nullptr);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    }
    XCAL_HIP_RETURN_IF_ERR(mirror_qsa_kv_range_to_host(kv_cache, start_pos, n_tokens, stream));
    return hipSuccess;
}

hipError_t qsa_append_kv_from_proj_gpu(const float* d_k_raw,
                                       const float* d_v_raw,
                                       const float* d_idx_k_raw_f32,
                                       uint32_t start_pos,
                                       uint32_t n_tokens,
                                       const QsaAttnWeightsGpu& weights,
                                       QsaKvCacheView& kv_cache,
                                       float eps,
                                       hipStream_t stream,
                                       bool mirror_host_kv,
                                       const int32_t* d_mrope_pos_4d,
                                       int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    if (d_k_raw == nullptr || d_v_raw == nullptr || d_idx_k_raw_f32 == nullptr ||
        weights.w_k_norm_f32 == nullptr || weights.w_idx_k_norm_f32 == nullptr ||
        kv_cache.d_k_cache == nullptr || kv_cache.d_v_cache == nullptr ||
        kv_cache.d_idx_k_raw == nullptr || kv_cache.d_idx_k_pool == nullptr ||
        start_pos + n_tokens > kv_cache.max_seq) {
        return hipErrorInvalidValue;
    }
    if (kv_cache.kv_precision == KvPrecision::kInt8) {
        k_qsa_norm_imrope_kv_append<true, true><<<dim3(3U, n_tokens), dim3(32), 0, stream>>>(
            nullptr, d_k_raw, d_v_raw, d_idx_k_raw_f32, nullptr,
            nullptr, weights.w_k_norm_f32, nullptr,
            start_pos, n_tokens, d_mrope_pos_4d, rope_pos_delta, eps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        k_qsa_norm_imrope_kv_append<true, false><<<dim3(3U, n_tokens), dim3(32), 0, stream>>>(
            nullptr, d_k_raw, d_v_raw, d_idx_k_raw_f32, nullptr,
            nullptr, weights.w_k_norm_f32, nullptr,
            start_pos, n_tokens, d_mrope_pos_4d, rope_pos_delta, eps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const uint32_t first_pool = start_pos / kIndexerPoolStride;
    const uint32_t end_pool = (start_pos + n_tokens) / kIndexerPoolStride;
    if (end_pool > first_pool) {
        const uint32_t num_new_pools = end_pool - first_pool;
        k_qsa_update_kpool<<<dim3(num_new_pools), dim3(32), 0, stream>>>(
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            weights.w_idx_k_norm_f32, first_pool, eps,
            kv_cache.d_idx_k_pool, nullptr);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    if (mirror_host_kv) {
        XCAL_HIP_RETURN_IF_ERR(mirror_qsa_kv_range_to_host(kv_cache, start_pos, n_tokens, stream));
    }
    return hipSuccess;
}

hipError_t qsa_rebuild_kpool_gpu(const QsaAttnWeightsGpu& weights,
                                 QsaKvCacheView& kv_cache,
                                 uint32_t first_pool,
                                 uint32_t num_pools,
                                 float* dbg_pool_k_new,
                                 float eps,
                                 hipStream_t stream) noexcept {
    if (num_pools == 0U) {
        return hipSuccess;
    }
    if (weights.w_idx_k_norm_f32 == nullptr || kv_cache.d_idx_k_raw == nullptr ||
        kv_cache.d_idx_pos_4d == nullptr || kv_cache.d_idx_k_pool == nullptr ||
        first_pool + num_pools > kv_cache.max_pools) {
        return hipErrorInvalidValue;
    }
    k_qsa_update_kpool<<<dim3(num_pools), dim3(32), 0, stream>>>(
        kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
        weights.w_idx_k_norm_f32, first_pool, eps,
        kv_cache.d_idx_k_pool, dbg_pool_k_new);
    return hipGetLastError();
}

hipError_t qsa_attention_decode_gpu(const float* d_cur_mixed,
                                    uint32_t start_pos,
                                    uint32_t n_tokens,
                                    const QsaAttnWeightsGpu& weights,
                                    QsaKvCacheView& kv_cache,
                                    QsaDecodeWorkspaceGpu& ws,
                                    float* d_out_attn,
                                    const int32_t* d_mrope_pos_4d,
                                    float eps,
                                    QsaDebugOutputs* dbg,
                                    hipStream_t stream,
                                    bool mirror_host_kv,
                                    int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    const uint32_t end_pos = start_pos + n_tokens;
    if (d_cur_mixed == nullptr || d_out_attn == nullptr || n_tokens > ws.max_tokens ||
        end_pos > kv_cache.max_seq || weights.w_q_gate_bf16 == nullptr ||
        weights.w_k_bf16 == nullptr || weights.w_v_bf16 == nullptr ||
        weights.w_out_bf16 == nullptr || weights.w_q_norm_f32 == nullptr ||
        weights.w_k_norm_f32 == nullptr || weights.w_idx_k_bf16 == nullptr ||
        weights.w_idx_k_norm_f32 == nullptr || kv_cache.d_k_cache == nullptr ||
        kv_cache.d_v_cache == nullptr || kv_cache.d_idx_k_raw == nullptr ||
        kv_cache.d_idx_k_pool == nullptr) {
        return hipErrorInvalidValue;
    }

    // In multi-token batches where earlier tokens have L_t <= 2051 and later tokens have L_t > 2051,
    // running the exact Top-min(512, N_pool(t)) + tail path handles BOTH L_t <= 2051 and L_t > 2051!
    const bool is_sparse = (end_pos > kQsaShortDenseMaxTokens);
    const bool force_idx = (dbg != nullptr && dbg->force_indexer_eval);
    const bool run_indexer = is_sparse || force_idx;

    if (run_indexer && (weights.w_idx_q_bf16 == nullptr || weights.w_idx_q_norm_f32 == nullptr)) {
        return hipErrorInvalidValue;
    }

    // 1. Fused Multi-Projection BF16 GEMV
    if (run_indexer) {
        XCAL_HIP_RETURN_IF_ERR((launch_qsa_multi_gemv<false, true>(
            weights, d_cur_mixed, n_tokens, ws, stream)));
    } else {
        XCAL_HIP_RETURN_IF_ERR((launch_qsa_multi_gemv<false, false>(
            weights, d_cur_mixed, n_tokens, ws, stream)));
    }

    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_qcur_full, ws.d_q_gate, static_cast<std::size_t>(n_tokens) * kAttnQGateWidth * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_kcur_raw, ws.d_k_raw, static_cast<std::size_t>(n_tokens) * kAttnKVWidth * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_vcur_raw, ws.d_v_raw, static_cast<std::size_t>(n_tokens) * kAttnKVWidth * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_idx_k_raw, ws.d_idx_k_raw_f32, static_cast<std::size_t>(n_tokens) * kIndexerDim * sizeof(float), stream));
    }

    // 2. Fused Per-Head RMSNorm + Partial IMRoPE + KV Cache & Raw Indexer Key Append
    const bool kv_is_q8 = (kv_cache.kv_precision == KvPrecision::kInt8);
    const uint32_t num_roles = run_indexer ? 23U : 19U;
    if (kv_is_q8) {
        k_qsa_norm_imrope_kv_append<false, true><<<dim3(num_roles, n_tokens), dim3(32), 0, stream>>>(
            ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw,
            weights.w_q_norm_f32, weights.w_k_norm_f32, weights.w_idx_q_norm_f32,
            start_pos, n_tokens, d_mrope_pos_4d, rope_pos_delta, eps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            ws.d_q_rot, ws.d_idx_q,
            dbg ? dbg->d_qcur_normed : nullptr,
            dbg ? dbg->d_kcur_normed : nullptr,
            dbg ? dbg->d_qcur : nullptr,
            dbg ? dbg->d_kcur : nullptr,
            dbg ? dbg->d_vcur : nullptr,
            dbg ? dbg->d_idx_q : nullptr);
    } else {
        k_qsa_norm_imrope_kv_append<false, false><<<dim3(num_roles, n_tokens), dim3(32), 0, stream>>>(
            ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw,
            weights.w_q_norm_f32, weights.w_k_norm_f32, weights.w_idx_q_norm_f32,
            start_pos, n_tokens, d_mrope_pos_4d, rope_pos_delta, eps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            ws.d_q_rot, ws.d_idx_q,
            dbg ? dbg->d_qcur_normed : nullptr,
            dbg ? dbg->d_kcur_normed : nullptr,
            dbg ? dbg->d_qcur : nullptr,
            dbg ? dbg->d_kcur : nullptr,
            dbg ? dbg->d_vcur : nullptr,
            dbg ? dbg->d_idx_q : nullptr);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // 3. 4-Token Mean Pool + RMSNorm + First-Member IMRoPE Update
    const uint32_t first_pool = start_pos / kIndexerPoolStride;
    const uint32_t end_pool = end_pos / kIndexerPoolStride;
    const uint32_t num_new_pools = (end_pool > first_pool) ? (end_pool - first_pool) : 0U;
    if (dbg != nullptr && dbg->h_num_new_pools != nullptr) {
        *dbg->h_num_new_pools = num_new_pools;
    }
    if (num_new_pools > 0U) {
        k_qsa_update_kpool<<<dim3(num_new_pools), dim3(32), 0, stream>>>(
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            weights.w_idx_k_norm_f32, first_pool, eps,
            kv_cache.d_idx_k_pool,
            dbg ? dbg->d_idx_pool_k_new : nullptr);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    // 4. Lightning Indexer ReLU Scoring + Exact Streaming Bitonic Top-512 Selection
    if (run_indexer) {
        const uint32_t max_vis_pools = end_pos / kIndexerPoolStride;
        uint32_t score_stride = static_cast<uint32_t>(
            align_up(std::max<uint32_t>(max_vis_pools, 1U), 64U));
        if (dbg != nullptr && dbg->score_stride_override > 0U) {
            score_stride = std::max<uint32_t>(dbg->score_stride_override, max_vis_pools);
        }
        if (score_stride > ws.max_pools_padded) {
            return hipErrorInvalidValue;
        }
        if (dbg != nullptr && dbg->h_score_stride != nullptr) {
            *dbg->h_score_stride = score_stride;
        }

        const uint32_t score_grid_x = (score_stride + 7U) / 8U;
        k_qsa_indexer_score<<<dim3(score_grid_x, n_tokens), dim3(256), 0, stream>>>(
            ws.d_idx_q, kv_cache.d_idx_k_pool, start_pos, score_stride,
            ws.d_idx_scores, dbg ? dbg->d_idx_score : nullptr);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        if (dbg == nullptr || dbg->d_idx_topk == nullptr) {
            k_qsa_topk_512_fast<<<dim3(n_tokens), dim3(256), 0, stream>>>(
                ws.d_idx_scores, start_pos, score_stride,
                ws.d_topk_pools, ws.d_vis_cells, ws.d_vis_counts);
        } else {
            k_qsa_topk_512<<<dim3(n_tokens), dim3(512), 0, stream>>>(
                ws.d_idx_scores, start_pos, score_stride,
                ws.d_topk_pools, ws.d_vis_cells, ws.d_vis_counts,
                dbg->d_idx_topk);
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    // 5. Wave32 8:1 GQA Split-K Flash-Decoding + Fused Sigmoid Output Gating
    const uint32_t max_vis_cells = is_sparse ? kQsaMaxSelectedCells : end_pos;
    const uint32_t max_splits_by_len =
        std::clamp<uint32_t>((max_vis_cells + 63U) / 64U, 1U, kQsaMaxFlashSplits);
    const uint32_t target_splits_60cu =
        std::clamp<uint32_t>((64U + 2U * n_tokens - 1U) / (2U * n_tokens), 1U, kQsaMaxFlashSplits);
    const uint32_t num_splits = std::min<uint32_t>(max_splits_by_len, target_splits_60cu);
    const uint32_t window_min_pos =
        (end_pos > kv_cache.vram_kv_cap) ? (end_pos - kv_cache.vram_kv_cap) : 0U;
    const fp16_t* eff_host_k = kv_cache.d_host_mapped_k;
    const fp16_t* eff_host_v = kv_cache.d_host_mapped_v;

    if (is_sparse && window_min_pos > 0U && eff_host_k == nullptr &&
        kv_cache.h_k_host_kv != nullptr && kv_cache.h_v_host_kv != nullptr &&
        kv_cache.d_cold_kv_slab != nullptr && kv_cache.cold_kv_slab_bytes >= 16384U) {
        const std::size_t topk_count = static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks;
        const std::size_t vis_count = static_cast<std::size_t>(n_tokens) * kQsaMaxSelectedCells;
        const std::size_t kCellBytes = kv_cell_bytes(kv_cache.kv_precision);
        const std::size_t kBlkBytes = kIndexerPoolStride * kCellBytes;
        const std::size_t half_slab_off = (kv_cache.cold_kv_slab_bytes / 2ULL) & ~127ULL;
        const uint32_t max_cold_blks = static_cast<uint32_t>(half_slab_off / kBlkBytes);

        // Use pinned tail of shared bounce buffer when available (0 heap alloc, fast D2H/H2D)
        auto* bounce = static_cast<uint8_t*>(kv_cache.h_bounce_pinned);
        const std::size_t tail_need =
            align_up(topk_count * sizeof(int32_t), 256U) + align_up(vis_count * sizeof(int32_t), 256U);
        const bool use_pin_meta =
            (bounce != nullptr && kv_cache.bounce_bytes >= tail_need + 2ULL * 1024ULL * 1024ULL &&
             n_tokens <= kMaxVerifyTokens);
        const std::size_t avail_bounce =
            use_pin_meta ? (kv_cache.bounce_bytes - tail_need) : kv_cache.bounce_bytes;

        std::array<int32_t, kMaxVerifyTokens * kIndexerTopKBlocks> h_topk_stack{};
        std::array<int32_t, kMaxVerifyTokens * kQsaMaxSelectedCells> h_vis_stack{};
        std::vector<int32_t> h_topk_vec, h_vis_vec;
        int32_t* h_topk = nullptr;
        int32_t* h_vis = nullptr;
        if (use_pin_meta) {
            h_topk = reinterpret_cast<int32_t*>(bounce + avail_bounce);
            h_vis = reinterpret_cast<int32_t*>(
                bounce + avail_bounce + align_up(topk_count * sizeof(int32_t), 256U));
        } else if (n_tokens <= kMaxVerifyTokens) {
            h_topk = h_topk_stack.data();
            h_vis = h_vis_stack.data();
        } else {
            h_topk_vec.resize(topk_count);
            h_vis_vec.resize(vis_count);
            h_topk = h_topk_vec.data();
            h_vis = h_vis_vec.data();
        }

        const bool use_fast_topk = (dbg == nullptr || dbg->d_idx_topk == nullptr);
        if (use_fast_topk) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                h_topk, ws.d_topk_pools, topk_count * sizeof(int32_t),
                hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));

            std::array<uint32_t, kMaxVerifyTokens * kIndexerTopKBlocks> uniq_stack{};
            std::vector<uint32_t> uniq_vec;
            uint32_t* uniq_arr = uniq_stack.data();
            if (n_tokens > kMaxVerifyTokens) {
                uniq_vec.resize(topk_count);
                uniq_arr = uniq_vec.data();
            }
            const uint32_t cold_pool_end = (window_min_pos + 3U) >> 2U;
            uint32_t uniq_n = 0U;

            if (n_tokens == 1U) {
                uint32_t i = 0U;
                for (; i < kIndexerTopKBlocks; ++i) {
                    const uint32_t p = static_cast<uint32_t>(h_topk[i]);
                    if (p >= cold_pool_end) break;
                    const uint32_t slot_blk = uniq_n;
                    uniq_arr[uniq_n++] = p;
                    const uint32_t c0 = p * 4U;
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        const uint32_t c = c0 + r;
                        h_vis[i * 4U + r] = (c < window_min_pos)
                                                ? -static_cast<int32_t>(slot_blk * 4U + r + 1U)
                                                : static_cast<int32_t>(c);
                    }
                }
                if (uniq_n > 0U) {
                    for (; i < kIndexerTopKBlocks; ++i) {
                        const int32_t c0 = h_topk[i] * 4;
                        h_vis[i * 4U + 0U] = c0;
                        h_vis[i * 4U + 1U] = c0 + 1;
                        h_vis[i * 4U + 2U] = c0 + 2;
                        h_vis[i * 4U + 3U] = c0 + 3;
                    }
                    const uint32_t pos_t = start_pos;
                    const uint32_t tail_start = ((pos_t + 1U) >> 2U) * 4U;
                    const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
                    for (uint32_t r = 0U; r < tail_cnt; ++r) {
                        h_vis[kIndexerTopKBlocks * 4U + r] = static_cast<int32_t>(tail_start + r);
                    }
                }
            } else {
                std::vector<uint32_t> ptr(n_tokens, 0U);
                while (true) {
                    uint32_t min_p = cold_pool_end;
                    for (uint32_t t = 0U; t < n_tokens; ++t) {
                        if (ptr[t] < kIndexerTopKBlocks) {
                            const uint32_t p = static_cast<uint32_t>(h_topk[t * kIndexerTopKBlocks + ptr[t]]);
                            if (p < min_p) min_p = p;
                        }
                    }
                    if (min_p >= cold_pool_end) break;
                    const uint32_t slot_blk = uniq_n;
                    uniq_arr[uniq_n++] = min_p;
                    const uint32_t c0 = min_p * 4U;
                    for (uint32_t t = 0U; t < n_tokens; ++t) {
                        if (ptr[t] < kIndexerTopKBlocks &&
                            static_cast<uint32_t>(h_topk[t * kIndexerTopKBlocks + ptr[t]]) == min_p) {
                            const uint32_t idx = ptr[t]++;
                            int32_t* dst = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells + idx * 4U;
                            for (uint32_t r = 0U; r < 4U; ++r) {
                                const uint32_t c = c0 + r;
                                dst[r] = (c < window_min_pos)
                                             ? -static_cast<int32_t>(slot_blk * 4U + r + 1U)
                                             : static_cast<int32_t>(c);
                            }
                        }
                    }
                }
                if (uniq_n > 0U) {
                    for (uint32_t t = 0U; t < n_tokens; ++t) {
                        int32_t* row = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;
                        for (uint32_t i = ptr[t]; i < kIndexerTopKBlocks; ++i) {
                            const int32_t c0 = h_topk[t * kIndexerTopKBlocks + i] * 4;
                            row[i * 4U + 0U] = c0;
                            row[i * 4U + 1U] = c0 + 1;
                            row[i * 4U + 2U] = c0 + 2;
                            row[i * 4U + 3U] = c0 + 3;
                        }
                        const uint32_t pos_t = start_pos + t;
                        const uint32_t tail_start = ((pos_t + 1U) >> 2U) * 4U;
                        const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
                        for (uint32_t r = 0U; r < tail_cnt; ++r) {
                            row[kIndexerTopKBlocks * 4U + r] = static_cast<int32_t>(tail_start + r);
                        }
                    }
                }
            }

            if (uniq_n > 0U) {
                if (uniq_n > max_cold_blks) {
                    return hipErrorOutOfMemory;
                }
                const std::size_t n_blks = uniq_n;
                const std::size_t plane_bytes = n_blks * kBlkBytes;
                const std::size_t plane_aligned = align_up(plane_bytes, 128U);
                auto* d_slab_k = static_cast<fp16_t*>(kv_cache.d_cold_kv_slab);
                auto* d_slab_v = reinterpret_cast<fp16_t*>(
                    static_cast<uint8_t*>(kv_cache.d_cold_kv_slab) + half_slab_off);
                const auto* hk_src = reinterpret_cast<const uint8_t*>(kv_cache.h_k_host_kv);
                const auto* hv_src = reinterpret_cast<const uint8_t*>(kv_cache.h_v_host_kv);

                auto gather_plane = [&](const uint8_t* src, uint8_t* dst) {
                    if (kv_cache.cpu_pool != nullptr && kv_cache.cpu_pool->is_running() && n_blks >= 32U) {
                        QsaColdKvGather14Job job{};
                        job.u_beg = uniq_arr;
                        job.n_blks = n_blks;
                        job.blk_bytes = kBlkBytes;
                        job.src_kv = src;
                        job.dst_kv = dst;
                        job.blks_per_tile = 16U;
                        job.total_tiles = static_cast<uint32_t>((n_blks + 15U) / 16U);
                        kv_cache.cpu_pool->run_custom_with_caller(&qsa_cold_kv_gather14_worker, &job);
                    } else {
                        for (std::size_t bi = 0; bi < n_blks; ++bi) {
                            const std::size_t src_b = static_cast<std::size_t>(uniq_arr[bi]) * kBlkBytes;
                            std::memcpy(dst + bi * kBlkBytes, src + src_b, kBlkBytes);
                        }
                    }
                };

                if (bounce != nullptr && avail_bounce >= 2ULL * plane_aligned) {
                    uint8_t* bk = bounce;
                    uint8_t* bv = bounce + plane_aligned;
                    gather_plane(hk_src, bk);
                    XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_slab_k, bk, plane_bytes, hipMemcpyHostToDevice, stream));
                    gather_plane(hv_src, bv);
                    XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_slab_v, bv, plane_bytes, hipMemcpyHostToDevice, stream));
                } else {
                    std::vector<uint8_t> h_stage_k(plane_bytes);
                    std::vector<uint8_t> h_stage_v(plane_bytes);
                    gather_plane(hk_src, h_stage_k.data());
                    XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced_qsa(
                        d_slab_k, h_stage_k.data(), plane_bytes,
                        kv_cache.h_bounce_pinned, avail_bounce, stream));
                    gather_plane(hv_src, h_stage_v.data());
                    XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced_qsa(
                        d_slab_v, h_stage_v.data(), plane_bytes,
                        kv_cache.h_bounce_pinned, avail_bounce, stream));
                }
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    ws.d_vis_cells, h_vis, vis_count * sizeof(int32_t),
                    hipMemcpyHostToDevice, stream));
                if (!use_pin_meta) {
                    XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
                }
                eff_host_k = d_slab_k;
                eff_host_v = d_slab_v;
            }
        } else {
            // Debug-tap path (preserves exact legacy behavior when dbg->d_idx_topk is requested)
            std::vector<uint32_t> h_cnt(n_tokens, 0U);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                h_vis, ws.d_vis_cells, vis_count * sizeof(int32_t),
                hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                h_cnt.data(), ws.d_vis_counts, n_tokens * sizeof(uint32_t),
                hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
            std::vector<uint32_t> uniq_blks;
            uniq_blks.reserve(topk_count);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const uint32_t n_vis = std::min<uint32_t>(h_cnt[t], kQsaMaxSelectedCells);
                int32_t* row = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;
                for (uint32_t i = 0; i < n_vis; ++i) {
                    const uint32_t c = static_cast<uint32_t>(row[i]);
                    if (c < window_min_pos) uniq_blks.push_back(c >> 2U);
                }
            }
            if (!uniq_blks.empty()) {
                std::sort(uniq_blks.begin(), uniq_blks.end());
                uniq_blks.erase(std::unique(uniq_blks.begin(), uniq_blks.end()), uniq_blks.end());
                if (uniq_blks.size() > max_cold_blks) return hipErrorOutOfMemory;
                const std::size_t n_blks = uniq_blks.size();
                const std::size_t plane_bytes = n_blks * kBlkBytes;
                std::vector<uint8_t> h_stage_k(plane_bytes), h_stage_v(plane_bytes);
                const auto* hk_src = reinterpret_cast<const uint8_t*>(kv_cache.h_k_host_kv);
                const auto* hv_src = reinterpret_cast<const uint8_t*>(kv_cache.h_v_host_kv);
                for (std::size_t bi = 0; bi < n_blks; ++bi) {
                    const std::size_t src_b = static_cast<std::size_t>(uniq_blks[bi]) * kBlkBytes;
                    std::memcpy(h_stage_k.data() + bi * kBlkBytes, hk_src + src_b, kBlkBytes);
                    std::memcpy(h_stage_v.data() + bi * kBlkBytes, hv_src + src_b, kBlkBytes);
                }
                auto* d_slab_k = static_cast<fp16_t*>(kv_cache.d_cold_kv_slab);
                auto* d_slab_v = reinterpret_cast<fp16_t*>(
                    static_cast<uint8_t*>(kv_cache.d_cold_kv_slab) + half_slab_off);
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced_qsa(
                    d_slab_k, h_stage_k.data(), plane_bytes,
                    kv_cache.h_bounce_pinned, avail_bounce, stream));
                XCAL_HIP_RETURN_IF_ERR(copy_h2d_bounced_qsa(
                    d_slab_v, h_stage_v.data(), plane_bytes,
                    kv_cache.h_bounce_pinned, avail_bounce, stream));
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    const uint32_t n_vis = std::min<uint32_t>(h_cnt[t], kQsaMaxSelectedCells);
                    int32_t* row = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;
                    for (uint32_t i = 0; i < n_vis; ++i) {
                        const uint32_t c = static_cast<uint32_t>(row[i]);
                        if (c < window_min_pos) {
                            const auto it = std::lower_bound(uniq_blks.begin(), uniq_blks.end(), c >> 2U);
                            const uint32_t slot = static_cast<uint32_t>(it - uniq_blks.begin()) * 4U + (c & 3U);
                            row[i] = -static_cast<int32_t>(slot + 1U);
                        }
                    }
                }
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    ws.d_vis_cells, h_vis, vis_count * sizeof(int32_t),
                    hipMemcpyHostToDevice, stream));
                if (!use_pin_meta) XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
                eff_host_k = d_slab_k;
                eff_host_v = d_slab_v;
            }
        }
    }

    const dim3 flash_grid(num_splits, kAttnHeadsKV, n_tokens);
    if (kv_is_q8) {
        if (is_sparse) {
            k_qsa_flash_decode_splitk_q8<true><<<flash_grid, dim3(256), 0, stream>>>(
                ws.d_q_rot,
                reinterpret_cast<const uint8_t*>(kv_cache.d_k_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_v_cache),
                reinterpret_cast<const uint8_t*>(eff_host_k),
                reinterpret_cast<const uint8_t*>(eff_host_v),
                kv_cache.vram_kv_cap, window_min_pos, start_pos,
                ws.d_vis_cells, ws.d_vis_counts, num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        } else {
            k_qsa_flash_decode_splitk_q8<false><<<flash_grid, dim3(256), 0, stream>>>(
                ws.d_q_rot,
                reinterpret_cast<const uint8_t*>(kv_cache.d_k_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_v_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_host_mapped_k),
                reinterpret_cast<const uint8_t*>(kv_cache.d_host_mapped_v),
                kv_cache.vram_kv_cap, window_min_pos, start_pos,
                nullptr, nullptr, num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        }
    } else if (is_sparse) {
        k_qsa_flash_decode_splitk<true><<<flash_grid, dim3(256), 0, stream>>>(
            ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
            eff_host_k, eff_host_v,
            kv_cache.vram_kv_cap, window_min_pos, start_pos,
            ws.d_vis_cells, ws.d_vis_counts, num_splits,
            ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
    } else {
        k_qsa_flash_decode_splitk<false><<<flash_grid, dim3(256), 0, stream>>>(
            ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v,
            kv_cache.vram_kv_cap, window_min_pos, start_pos,
            nullptr, nullptr, num_splits,
            ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_qsa_flash_reduce_gate<<<dim3(kAttnHeadsQ, n_tokens), dim3(256), 0, stream>>>(
        ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o,
        ws.d_q_gate, num_splits, ws.d_attn_gated,
        dbg ? dbg->d_attn_pregate : nullptr,
        dbg ? dbg->d_attn_gated : nullptr);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // 6. Attention Output Projection (4096 -> 2048 BF16 GEMV)
    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        weights.w_out_bf16, kHiddenDim, kAttnOutWidth,
        ws.d_attn_gated, n_tokens, d_out_attn, nullptr, 0, stream));

    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_attn_output, d_out_attn,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }
    if (mirror_host_kv && kv_cache.h_k_host_kv != nullptr && kv_cache.h_v_host_kv != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(mirror_qsa_kv_range_to_host(kv_cache, start_pos, n_tokens, stream));
    }
    return hipSuccess;
}

hipError_t qsa_layer_decode_forward(const float* d_res_hc_in,
                                    uint32_t start_pos,
                                    uint32_t n_tokens,
                                    const QsaLayerWeightsGpu& weights,
                                    QsaKvCacheView& kv_cache,
                                    QsaDecodeWorkspaceGpu& ws,
                                    const QsaMoEBackendConfig& moe_cfg,
                                    float* d_out_res_hc,
                                    const int32_t* d_mrope_pos_4d,
                                    float eps,
                                    HcPrecisionMode hc_prec,
                                    QsaDebugOutputs* dbg,
                                    hipStream_t stream,
                                    bool mirror_host_kv,
                                    int32_t rope_pos_delta) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_res_hc_in == nullptr || d_out_res_hc == nullptr || n_tokens > ws.max_tokens ||
        weights.w_ffn_gate_inp_bf16 == nullptr || weights.w_shexp_gate_inp_f32 == nullptr ||
        weights.w_shexp_gate_up_bf16 == nullptr || weights.w_shexp_down_bf16 == nullptr) {
        return hipErrorInvalidValue;
    }

    // 1. Pre-Attention Hyper-Connection Mixing
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_res_hc_in, n_tokens, weights.hc_attn, ws.hc_ws,
        ws.d_cur_mixed, ws.d_hc_inject, eps, hc_prec, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_hc_attn_mixed, ws.d_cur_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_hc_attn_inject, ws.d_hc_inject,
            static_cast<std::size_t>(n_tokens) * kHcStreams * sizeof(float), stream));
    }

    // 2. QSA Sparse/Dense GQA Attention Sublayer
    // Mirror host KV only when explicitly requested or crossing the VRAM ring window (avoids
    // unintended <32K unconditional D2H mirroring in standalone single-layer wrappers).
    const bool eff_mirror_host_kv =
        mirror_host_kv ||
        (kv_cache.vram_kv_cap > 0U && (start_pos + n_tokens) > kv_cache.vram_kv_cap);
    XCAL_HIP_RETURN_IF_ERR(qsa_attention_decode_gpu(
        ws.d_cur_mixed, start_pos, n_tokens, weights.attn,
        kv_cache, ws, ws.d_attn_out, d_mrope_pos_4d, eps, dbg, stream, eff_mirror_host_kv,
        rope_pos_delta));

    // 3. Post-Attention Hyper-Connection Residual Writeback
    XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
        d_res_hc_in, ws.d_attn_out, ws.d_hc_inject, n_tokens, ws.d_res_hc_mid, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_hc_combine_attn, ws.d_res_hc_mid,
            static_cast<std::size_t>(n_tokens) * kHcTotalWidth * sizeof(float), stream));
    }

    return qsa_ffn_decode_gpu(
        ws.d_res_hc_mid, n_tokens, weights, ws, moe_cfg, d_out_res_hc, eps, hc_prec, dbg, stream);
}

hipError_t qsa_ffn_decode_gpu(const float* d_res_hc_mid,
                              uint32_t n_tokens,
                              const QsaLayerWeightsGpu& weights,
                              QsaDecodeWorkspaceGpu& ws,
                              const QsaMoEBackendConfig& moe_cfg,
                              float* d_out_res_hc,
                              float eps,
                              HcPrecisionMode hc_prec,
                              QsaDebugOutputs* dbg,
                              hipStream_t stream) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_res_hc_mid == nullptr || d_out_res_hc == nullptr || n_tokens > ws.max_tokens ||
        weights.w_ffn_gate_inp_bf16 == nullptr || weights.w_shexp_gate_inp_f32 == nullptr ||
        weights.w_shexp_gate_up_bf16 == nullptr || weights.w_shexp_down_bf16 == nullptr) {
        return hipErrorInvalidValue;
    }

    // 4. Pre-FFN Hyper-Connection Mixing
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_res_hc_mid, n_tokens, weights.hc_ffn, ws.hc_ws,
        ws.d_cur_mixed, ws.d_hc_inject, eps, hc_prec, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_hc_ffn_mixed, ws.d_cur_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_hc_ffn_inject, ws.d_hc_inject,
            static_cast<std::size_t>(n_tokens) * kHcStreams * sizeof(float), stream));
    }

    // 5. MoE Router Projection + BF16 Sigmoid-Gated Shared Expert
    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        weights.w_ffn_gate_inp_bf16, kNumExperts, kHiddenDim,
        ws.d_cur_mixed, n_tokens, ws.d_moe_logits, nullptr, 0, stream));

    XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_gpu(
        weights.w_shexp_gate_up_bf16, weights.w_shexp_down_bf16,
        weights.w_shexp_gate_inp_f32, ws.d_cur_mixed,
        n_tokens, kHiddenDim, kSharedExpertFfnDim,
        ws.d_gu_tmp, ws.d_h_f32, ws.d_shexp_gated,
        dbg ? dbg->d_shexp_raw : nullptr, stream));

    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_moe_logits, ws.d_moe_logits,
            static_cast<std::size_t>(n_tokens) * kNumExperts * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_shexp_gated, ws.d_shexp_gated,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }

    // 6. 256-Expert Softmax Top-8 Routing & Hybrid GPU Hot-Slot + CPU AVX-VNNI Execution
    const bool can_use_part =
        (n_tokens <= kMaxVerifyTokens) &&
        (weights.layer_idx < kNumBackboneLayers) &&
        (moe_cfg.h_pinned_part != nullptr) &&
        (moe_cfg.d_pinned_part != nullptr);

    bool has_gpu_moe = false;
    bool has_cpu_moe = false;

    if (can_use_part) {
        XCAL_HIP_RETURN_IF_ERR(moe_route_part_gpu(
            ws.d_moe_logits, n_tokens, moe_cfg.d_vram_slot_map,
            ws.d_topk_ids, ws.d_topk_weights, moe_cfg.d_pinned_part,
            nullptr, 0, stream));
        if (dbg != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
                dbg->d_moe_topk_ids, ws.d_topk_ids,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(int32_t), stream));
            XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
                dbg->d_moe_topk_weights, ws.d_topk_weights,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(float), stream));
        }
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));

        const MoeRoutePartition& part = *moe_cfg.h_pinned_part;
        if (part.num_gpu_experts > 0U) {
            if (moe_cfg.h_gpu_hot_gate_up == nullptr || moe_cfg.h_gpu_hot_down == nullptr) {
                return hipErrorInvalidValue;
            }
            has_gpu_moe = true;
            XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_gpu(
                ws.d_cur_mixed, n_tokens, kHiddenDim, ws.d_x_qs, ws.d_x_d, stream));
            XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
                ws.d_gpu_moe, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
            for (uint32_t m = 0; m < part.num_gpu_experts; ++m) {
                const int32_t slot = part.gpu_vram_slots[m];
                const float* d_w_m = moe_cfg.d_pinned_part->gpu_weights + m * n_tokens;
                XCAL_HIP_RETURN_IF_ERR(swiglu_expert_q8s_gpu(
                    moe_cfg.h_gpu_hot_gate_up[slot], moe_cfg.h_gpu_hot_down[slot],
                    ws.d_x_qs, ws.d_x_d, n_tokens,
                    ws.d_gu_tmp, ws.d_h_qs, ws.d_h_d, ws.d_gpu_moe,
                    d_w_m, /*accumulate=*/true, stream));
            }
        }

        if (part.num_cpu_experts > 0U) {
            if (moe_cfg.cpu_pool == nullptr || moe_cfg.cpu_moe_ws == nullptr ||
                (moe_cfg.cpu_expert_arena == nullptr && moe_cfg.pack_fallback == nullptr)) {
                return hipErrorInvalidValue;
            }
            has_cpu_moe = true;
            float h_x[kMaxVerifyTokens * kHiddenDim];
            float h_cpu_out[kMaxVerifyTokens * kHiddenDim];
            XCAL_HIP_RETURN_IF_ERR(hipMemcpy(
                h_x, ws.d_cur_mixed,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyDeviceToHost));

            if (moe_cfg.cpu_expert_arena != nullptr && moe_cfg.cpu_expert_arena->is_loaded()) {
                RoutedMoEBatch batch{};
                batch.num_unique_experts = part.num_cpu_experts;
                batch.n_tokens = n_tokens;
                for (uint32_t m = 0; m < part.num_cpu_experts; ++m) {
                    batch.expert_ids[m] = part.cpu_expert_ids[m];
                    for (uint32_t t = 0; t < n_tokens; ++t) {
                        batch.weights[m * n_tokens + t] = part.cpu_weights[m * n_tokens + t];
                    }
                }
                run_vnni_q8_moe_layer(*moe_cfg.cpu_expert_arena, weights.layer_idx, batch,
                                      h_x, h_cpu_out, *moe_cfg.cpu_moe_ws, *moe_cfg.cpu_pool, false);
            } else {
                ExpertViewPair views[MoeRoutePartition::kMaxUnique];
                for (uint32_t m = 0; m < part.num_cpu_experts; ++m) {
                    const uint32_t eid = part.cpu_expert_ids[m];
                    views[m] = {moe_cfg.pack_fallback->trunk_expert_gate_up(weights.layer_idx, eid),
                                moe_cfg.pack_fallback->trunk_expert_down(weights.layer_idx, eid)};
                }
                run_vnni_q8_moe_views(views, part.cpu_weights, part.num_cpu_experts,
                                      h_x, n_tokens, h_cpu_out,
                                      *moe_cfg.cpu_moe_ws, *moe_cfg.cpu_pool, false);
            }
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_cpu_moe, h_cpu_out,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyHostToDevice, stream));
        }
    } else {
        if (moe_cfg.cpu_pool == nullptr || moe_cfg.cpu_moe_ws == nullptr ||
            (moe_cfg.cpu_expert_arena == nullptr && moe_cfg.pack_fallback == nullptr)) {
            return hipErrorInvalidValue;
        }
        XCAL_HIP_RETURN_IF_ERR(moe_route_part_gpu(
            ws.d_moe_logits, n_tokens, nullptr,
            ws.d_topk_ids, ws.d_topk_weights, nullptr, nullptr, 0, stream));
        if (dbg != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
                dbg->d_moe_topk_ids, ws.d_topk_ids,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(int32_t), stream));
            XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
                dbg->d_moe_topk_weights, ws.d_topk_weights,
                static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(float), stream));
        }

        std::vector<int32_t> h_ids(static_cast<std::size_t>(n_tokens) * kNumExpertsUsed);
        std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kNumExpertsUsed);
        std::vector<float> h_x(static_cast<std::size_t>(n_tokens) * kHiddenDim);
        std::vector<float> h_cpu_out(static_cast<std::size_t>(n_tokens) * kHiddenDim, 0.0f);

        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_ids.data(), ws.d_topk_ids, h_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_w.data(), ws.d_topk_weights, h_w.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_x.data(), ws.d_cur_mixed, h_x.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));

        for (uint32_t t0 = 0; t0 < n_tokens; t0 += kMaxVerifyTokens) {
            const uint32_t kt = std::min<uint32_t>(kMaxVerifyTokens, n_tokens - t0);
            const RoutedMoEBatch batch = build_routed_moe_batch(
                h_ids.data() + static_cast<std::size_t>(t0) * kNumExpertsUsed,
                h_w.data() + static_cast<std::size_t>(t0) * kNumExpertsUsed,
                kNumExpertsUsed, kt, nullptr);
            float* x_sub = h_x.data() + static_cast<std::size_t>(t0) * kHiddenDim;
            float* out_sub = h_cpu_out.data() + static_cast<std::size_t>(t0) * kHiddenDim;

            if (weights.layer_idx < kNumBackboneLayers &&
                moe_cfg.cpu_expert_arena != nullptr && moe_cfg.cpu_expert_arena->is_loaded()) {
                run_vnni_q8_moe_layer(*moe_cfg.cpu_expert_arena, weights.layer_idx, batch,
                                      x_sub, out_sub, *moe_cfg.cpu_moe_ws, *moe_cfg.cpu_pool, false);
            } else if (weights.layer_idx == kMtpLayerIdx &&
                       !moe_cfg.pack_fallback->mtp_experts_are_q8()) {
                std::fill(out_sub, out_sub + static_cast<std::size_t>(kt) * kHiddenDim, 0.0f);
                float h_act[kExpertFfnDim];
                for (uint32_t m = 0; m < batch.num_unique_experts; ++m) {
                    const uint32_t eid = batch.expert_ids[m];
                    const bf16_t* gu = moe_cfg.pack_fallback->mtp_expert_gate_up_bf16(eid);
                    const bf16_t* dn = moe_cfg.pack_fallback->mtp_expert_down_bf16(eid);
                    for (uint32_t t = 0; t < kt; ++t) {
                        const float wt = batch.weights[m * kt + t];
                        if (wt == 0.0f) continue;
                        const float* xt = x_sub + static_cast<std::size_t>(t) * kHiddenDim;
                        for (uint32_t j = 0; j < kExpertFfnDim; ++j) {
                            const bf16_t* gr = gu + static_cast<std::size_t>(gate_up_fused_row(false, j)) * kHiddenDim;
                            const bf16_t* ur = gu + static_cast<std::size_t>(gate_up_fused_row(true, j)) * kHiddenDim;
                            float g = 0.0f, u = 0.0f;
                            for (uint32_t c = 0; c < kHiddenDim; ++c) {
                                g += gr[c].to_f32() * xt[c];
                                u += ur[c].to_f32() * xt[c];
                            }
                            h_act[j] = (g / (1.0f + std::exp(-g))) * u;
                        }
                        float* yt = out_sub + static_cast<std::size_t>(t) * kHiddenDim;
                        for (uint32_t r = 0; r < kHiddenDim; ++r) {
                            const bf16_t* dr = dn + static_cast<std::size_t>(r) * kExpertFfnDim;
                            float s = 0.0f;
                            for (uint32_t j = 0; j < kExpertFfnDim; ++j) s += dr[j].to_f32() * h_act[j];
                            yt[r] += wt * s;
                        }
                    }
                }
            } else {
                ExpertViewPair views[MoeRoutePartition::kMaxUnique];
                for (uint32_t m = 0; m < batch.num_unique_experts; ++m) {
                    const uint32_t eid = batch.expert_ids[m];
                    views[m] = (weights.layer_idx == kMtpLayerIdx)
                                   ? ExpertViewPair{moe_cfg.pack_fallback->mtp_expert_gate_up_q8(eid),
                                                    moe_cfg.pack_fallback->mtp_expert_down_q8(eid)}
                                   : ExpertViewPair{moe_cfg.pack_fallback->trunk_expert_gate_up(weights.layer_idx, eid),
                                                    moe_cfg.pack_fallback->trunk_expert_down(weights.layer_idx, eid)};
                }
                run_vnni_q8_moe_views(views, batch.weights.data(), batch.num_unique_experts,
                                      x_sub, kt, out_sub,
                                      *moe_cfg.cpu_moe_ws, *moe_cfg.cpu_pool, false);
            }
        }
        has_cpu_moe = true;
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            ws.d_cpu_moe, h_cpu_out.data(), h_cpu_out.size() * sizeof(float),
            hipMemcpyHostToDevice, stream));
    }

    // 7. Fused MoE + Shared Expert Merge + Post-FFN Hyper-Connection Residual Writeback
    XCAL_HIP_RETURN_IF_ERR(moe_merge_gpu(
        has_gpu_moe ? ws.d_gpu_moe : nullptr,
        has_cpu_moe ? ws.d_cpu_moe : nullptr,
        ws.d_shexp_gated, n_tokens, kHiddenDim,
        ws.d_ffn_out, d_res_hc_mid, ws.d_hc_inject, d_out_res_hc, stream));

    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_ffn_out, ws.d_ffn_out,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }
    return hipSuccess;
}

}  // namespace xcal
