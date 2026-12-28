#include "xcal/gpu_sampler.hpp"
#include "src/hip/hip_utils.hpp"

#include <cmath>
#include <cstdint>

namespace xcal {

namespace {

using namespace hip_detail;

#if defined(__HIP_DEVICE_COMPILE__)
inline constexpr double kFixedScale = 4294967296.0;          // 2^32
inline constexpr double kInvFixedScale = 1.0 / 4294967296.0; // 2^-32

XCAL_DEVICE XCAL_ALWAYS_INLINE uint32_t weight_to_bin256(float w) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    if (!(w > 0.0f)) {
        return 255U;
    }
    const uint32_t u = __float_as_uint(w);
    if (u >= 0x3f800000U) {
        return 0U;
    }
    const uint32_t diff = (0x3f800000U - u) >> 21U;
    return (diff < 255U) ? diff : 255U;
#else
    (void)w;
    return 0U;
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float apply_token_penalties(float logit,
                                                           uint32_t tok,
                                                           uint32_t row_extra,
                                                           const GpuPenaltyParams& pen) noexcept {
    if (pen.d_token_counts == nullptr) {
        return logit;
    }
    uint32_t cnt = (tok < kVocabSize) ? static_cast<uint32_t>(pen.d_token_counts[tok]) : 0U;
    #pragma unroll
    for (uint32_t e = 0U; e < kMaxDraftSteps; ++e) {
        if (e < row_extra && static_cast<uint32_t>(pen.extra_tokens[e]) == tok) {
            ++cnt;
        }
    }
    if (cnt == 0U) {
        return logit;
    }
    float l = logit;
    if (pen.repeat_penalty != 1.0f && pen.repeat_penalty > 0.0f) {
        l = (l > 0.0f) ? (l / pen.repeat_penalty) : (l * pen.repeat_penalty);
    }
    l -= pen.presence_penalty;
    l -= pen.frequency_penalty * static_cast<float>(cnt);
    return l;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float eval_filtered_weight(float logit,
                                                          uint32_t tok,
                                                          const GpuFilteredDistDesc& d) noexcept {
    const float w = expf((logit - d.max_logit) * d.inv_temp);
    if (d.min_p > 0.0f && w < d.min_p) {
        return 0.0f;
    }
    if (w > d.cutoff_w || (w == d.cutoff_w && tok <= d.cutoff_tok)) {
        return w;
    }
    return 0.0f;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float eval_filtered_prob(float logit,
                                                        uint32_t tok,
                                                        const GpuFilteredDistDesc& d) noexcept {
    const float w = eval_filtered_weight(logit, tok, d);
    return (w > 0.0f && d.z_kept > 0.0f) ? (w / d.z_kept) : 0.0f;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float block256_inclusive_scan_f32(float v,
                                                                 float s_wave_totals[8]) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t wave = tid >> 5U;
    float x = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float n = __shfl_up(x, off, 32);
        if (lane >= static_cast<uint32_t>(off)) {
            x += n;
        }
    }
    if (lane == 31U) {
        s_wave_totals[wave] = x;
    }
    __syncthreads();
    if (wave == 0U) {
        float w = (lane < 8U) ? s_wave_totals[lane] : 0.0f;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const float n = __shfl_up(w, off, 32);
            if (lane >= static_cast<uint32_t>(off)) {
                w += n;
            }
        }
        if (lane < 8U) {
            s_wave_totals[lane] = w;
        }
    }
    __syncthreads();
    const float wave_prefix = (wave > 0U) ? s_wave_totals[wave - 1U] : 0.0f;
    return x + wave_prefix;
#else
    (void)s_wave_totals;
    return v;
#endif
}
#endif  // defined(__HIP_DEVICE_COMPILE__)

__global__ __launch_bounds__(32, 1) void k_token_counts_add(
    uint16_t* __restrict__ d_token_counts,
    GpuTokenUpdateBatch batch) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (threadIdx.x != 0U || blockIdx.x != 0U) {
        return;
    }
    const uint32_t n = (batch.count <= kMaxVerifyTokens) ? batch.count : kMaxVerifyTokens;
    for (uint32_t i = 0U; i < n; ++i) {
        const int32_t t = batch.tokens[i];
        if (t >= 0 && static_cast<uint32_t>(t) < kVocabSize) {
            const uint16_t cur = d_token_counts[static_cast<uint32_t>(t)];
            if (cur < 65535U) {
                d_token_counts[static_cast<uint32_t>(t)] = static_cast<uint16_t>(cur + 1U);
            }
        }
    }
#else
    (void)d_token_counts; (void)batch;
#endif
}

// ============================================================================
// 1. Pass 1: Temperature-Scaled Online-Softmax Stats + Zero Hist Buffers
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_sample_stats_part(
    const float* __restrict__ d_logits,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    float inv_t,
    GpuPenaltyParams pen,
    float* __restrict__ d_part_max,
    float* __restrict__ d_part_sum,
    uint32_t* __restrict__ d_part_idx) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ int32_t s_idx[8];

    const uint32_t part = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* logits = d_logits + static_cast<std::size_t>(row) * vocab_len;
    const uint32_t stride = kGpuSamplePartBlocks * 256U;
    const uint32_t row_extra = (pen.per_row_progressive != 0U) ? row : pen.num_extra;

    float local_max = -INFINITY;
    float local_sum = 0.0f;
    int32_t local_idx = 0x7fffffff;

    for (uint32_t i = part * 256U + tid; i < vocab_len; i += stride) {
        float v = logits[i];
        if (pen.d_token_counts != nullptr) {
            const uint32_t tok = (d_row_map != nullptr) ? d_row_map[i] : i;
            v = apply_token_penalties(v, tok, row_extra, pen);
        }
        if (v > local_max) {
            local_sum = (local_max > -INFINITY)
                            ? (local_sum * expf((local_max - v) * inv_t) + 1.0f)
                            : 1.0f;
            local_max = v;
            local_idx = static_cast<int32_t>(i);
        } else if (local_max > -INFINITY) {
            local_sum += expf((v - local_max) * inv_t);
            if (v == local_max && static_cast<int32_t>(i) < local_idx) {
                local_idx = static_cast<int32_t>(i);
            }
        }
    }

    float w_max = local_max;
    int32_t w_idx = local_idx;
    wave32_argmax_f32(w_max, w_idx);
    const float w_sum = wave32_sum_f32(
        (local_max > -INFINITY) ? (local_sum * expf((local_max - w_max) * inv_t)) : 0.0f);

    if (lane == 0U) {
        s_max[wave_id] = w_max;
        s_sum[wave_id] = w_sum;
        s_idx[wave_id] = w_idx;
    }
    __syncthreads();

    if (wave_id == 0U) {
        const float m = (lane < 8U) ? s_max[lane] : -INFINITY;
        const float s = (lane < 8U) ? s_sum[lane] : 0.0f;
        const int32_t idx = (lane < 8U) ? s_idx[lane] : 0x7fffffff;
        float bm = m;
        int32_t bidx = idx;
        wave32_argmax_f32(bm, bidx);
        const float bs = wave32_sum_f32(
            (m > -INFINITY) ? (s * expf((m - bm) * inv_t)) : 0.0f);
        if (lane == 0U) {
            const uint32_t out_off = row * kGpuSamplePartBlocks + part;
            d_part_max[out_off] = bm;
            d_part_sum[out_off] = bs;
            d_part_idx[out_off] = static_cast<uint32_t>(bidx);
        }
    }
#else
    (void)d_logits; (void)vocab_len; (void)d_row_map; (void)inv_t; (void)pen;
    (void)d_part_max; (void)d_part_sum; (void)d_part_idx;
#endif
}

__global__ __launch_bounds__(256, 4) void k_sample_stats_final(
    const float* __restrict__ d_part_max,
    const float* __restrict__ d_part_sum,
    const uint32_t* __restrict__ d_part_idx,
    const uint32_t* __restrict__ d_row_map,
    float inv_t,
    float min_p,
    bool zero_hist,
    GpuFilteredDistDesc* __restrict__ d_descs,
    uint32_t* __restrict__ d_hist_cnt,
    unsigned long long* __restrict__ d_hist_sum_u64,
    uint32_t* __restrict__ d_bin_cnt) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_max[2];
    __shared__ float s_sum[2];
    __shared__ int32_t s_idx[2];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    if (zero_hist) {
        d_hist_cnt[row * kGpuSampleHistBins + tid] = 0U;
        d_hist_sum_u64[row * kGpuSampleHistBins + tid] = 0ULL;
        if (tid == 0U) {
            d_bin_cnt[row] = 0U;
        }
    }

    if (tid < kGpuSamplePartBlocks) {
        const uint32_t in_off = row * kGpuSamplePartBlocks + tid;
        const float m = d_part_max[in_off];
        const float s = d_part_sum[in_off];
        const int32_t idx = static_cast<int32_t>(d_part_idx[in_off]);
        float wm = m;
        int32_t widx = idx;
        wave32_argmax_f32(wm, widx);
        const float ws = wave32_sum_f32(
            (m > -INFINITY) ? (s * expf((m - wm) * inv_t)) : 0.0f);
        if (lane == 0U) {
            s_max[wave_id] = wm;
            s_sum[wave_id] = ws;
            s_idx[wave_id] = widx;
        }
    }
    __syncthreads();

    if (tid == 0U) {
        const float m0 = s_max[0], m1 = s_max[1];
        const int32_t i0 = s_idx[0], i1 = s_idx[1];
        float fm = m0;
        int32_t fi = i0;
        if ((m1 > m0) || (m1 == m0 && i1 < i0)) {
            fm = m1;
            fi = i1;
        }
        const float fs =
            ((m0 > -INFINITY) ? (s_sum[0] * expf((m0 - fm) * inv_t)) : 0.0f) +
            ((m1 > -INFINITY) ? (s_sum[1] * expf((m1 - fm) * inv_t)) : 0.0f);

        GpuFilteredDistDesc desc{};
        desc.max_logit = fm;
        desc.inv_temp = inv_t;
        desc.z_raw_t = fs;
        desc.p_max_t = (fs > 0.0f && isfinite(fs)) ? (1.0f / fs) : 0.0f;
        desc.min_p = (min_p > 0.0f) ? fminf(min_p, 1.0f) : 0.0f;
        desc.cutoff_w = 0.0f;
        desc.cutoff_tok = 0xFFFFFFFFU;
        desc.z_kept = fs;
        const uint32_t slot = (fi >= 0) ? static_cast<uint32_t>(fi) : 0U;
        desc.argmax_tok = (d_row_map != nullptr) ? d_row_map[slot] : slot;
        desc.gather_bin = 256U;
        desc.k_rem = 0U;
        desc.needs_cpu_fallback = (!isfinite(fm) || !isfinite(fs) || !(fs > 0.0f)) ? 1U : 0U;
        desc.sum_before_bin = 0.0;
        desc.target_cum = 0.0;
        desc.sampled_q = 0.0f;
        desc.second_gather_bin = 256U;
        d_descs[row] = desc;
    }
#else
    (void)d_part_max; (void)d_part_sum; (void)d_part_idx; (void)d_row_map;
    (void)inv_t; (void)min_p; (void)zero_hist; (void)d_descs;
    (void)d_hist_cnt; (void)d_hist_sum_u64; (void)d_bin_cnt;
#endif
}

// ============================================================================
// 2. Fast Path for min_p Only (no top_k, no top_p)
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_sample_minp_sum_part(
    const float* __restrict__ d_logits,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_descs,
    float* __restrict__ d_part_sum) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_sum[8];
    const uint32_t part = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const GpuFilteredDistDesc desc = d_descs[row];
    if (desc.needs_cpu_fallback != 0U) {
        if (tid == 0U) {
            d_part_sum[row * kGpuSamplePartBlocks + part] = 0.0f;
        }
        return;
    }

    const float* logits = d_logits + static_cast<std::size_t>(row) * vocab_len;
    const uint32_t stride = kGpuSamplePartBlocks * 256U;
    const uint32_t row_extra = (pen.per_row_progressive != 0U) ? row : pen.num_extra;
    float acc = 0.0f;
    for (uint32_t i = part * 256U + tid; i < vocab_len; i += stride) {
        float lv = logits[i];
        if (pen.d_token_counts != nullptr) {
            const uint32_t tok = (d_row_map != nullptr) ? d_row_map[i] : i;
            lv = apply_token_penalties(lv, tok, row_extra, pen);
        }
        const float w = expf((lv - desc.max_logit) * desc.inv_temp);
        if (w >= desc.min_p) {
            acc += w;
        }
    }
    const float ws = wave32_sum_f32(acc);
    if (lane == 0U) {
        s_sum[wave_id] = ws;
    }
    __syncthreads();
    if (wave_id == 0U) {
        float bs = (lane < 8U) ? s_sum[lane] : 0.0f;
        bs = subwave_sum_f32<8>(bs);
        if (lane == 0U) {
            d_part_sum[row * kGpuSamplePartBlocks + part] = bs;
        }
    }
#else
    (void)d_logits; (void)vocab_len; (void)d_row_map; (void)pen; (void)d_descs; (void)d_part_sum;
#endif
}

__global__ __launch_bounds__(64, 4) void k_sample_minp_sum_final(
    const float* __restrict__ d_part_sum,
    GpuFilteredDistDesc* __restrict__ d_descs) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_sum[2];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float v = d_part_sum[row * kGpuSamplePartBlocks + tid];
    const float ws = wave32_sum_f32(v);
    if (lane == 0U) {
        s_sum[wave_id] = ws;
    }
    __syncthreads();
    if (tid == 0U) {
        GpuFilteredDistDesc& desc = d_descs[row];
        if (desc.needs_cpu_fallback == 0U) {
            const float tot = s_sum[0] + s_sum[1];
            if (tot > 0.0f && isfinite(tot)) {
                desc.z_kept = tot;
            } else {
                desc.cutoff_w = 1.0f;
                desc.cutoff_tok = desc.argmax_tok;
                desc.z_kept = 1.0f;
            }
        }
    }
#else
    (void)d_part_sum; (void)d_descs;
#endif
}

// ============================================================================
// 3. Exact 256-Bin IEEE-754 Log2 Histogram + Boundary-Bin LDS Bitonic Sort
//    (Exact top_k and/or top_p with zero float-atomic non-determinism!)
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_sample_hist_part(
    const float* __restrict__ d_logits,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_descs,
    uint32_t* __restrict__ d_hist_cnt,
    unsigned long long* __restrict__ d_hist_sum_u64) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_cnt[kGpuSampleHistBins];
    __shared__ unsigned long long s_sum[kGpuSampleHistBins];

    const uint32_t part = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const GpuFilteredDistDesc desc = d_descs[row];
    if (desc.needs_cpu_fallback != 0U) {
        return;
    }

    s_cnt[tid] = 0U;
    s_sum[tid] = 0ULL;
    __syncthreads();

    const float* logits = d_logits + static_cast<std::size_t>(row) * vocab_len;
    const uint32_t stride = kGpuSamplePartBlocks * 256U;
    const uint32_t row_extra = (pen.per_row_progressive != 0U) ? row : pen.num_extra;
    for (uint32_t i = part * 256U + tid; i < vocab_len; i += stride) {
        float lv = logits[i];
        if (pen.d_token_counts != nullptr) {
            const uint32_t tok = (d_row_map != nullptr) ? d_row_map[i] : i;
            lv = apply_token_penalties(lv, tok, row_extra, pen);
        }
        const float w = expf((lv - desc.max_logit) * desc.inv_temp);
        if (desc.min_p > 0.0f && w < desc.min_p) {
            continue;
        }
        const uint32_t b = weight_to_bin256(w);
        atomicAdd(&s_cnt[b], 1U);
        const unsigned long long qw =
            static_cast<unsigned long long>(static_cast<double>(w) * kFixedScale + 0.5);
        atomicAdd(&s_sum[b], qw);
    }
    __syncthreads();

    const uint32_t c = s_cnt[tid];
    if (c > 0U) {
        atomicAdd(&d_hist_cnt[row * kGpuSampleHistBins + tid], c);
        atomicAdd(&d_hist_sum_u64[row * kGpuSampleHistBins + tid], s_sum[tid]);
    }
#else
    (void)d_logits; (void)vocab_len; (void)d_row_map; (void)pen; (void)d_descs; (void)d_hist_cnt; (void)d_hist_sum_u64;
#endif
}

__global__ __launch_bounds__(256, 4) void k_sample_hist_reduce(
    const uint32_t* __restrict__ d_hist_cnt,
    const unsigned long long* __restrict__ d_hist_sum_u64,
    uint32_t top_k,
    float top_p,
    GpuFilteredDistDesc* __restrict__ d_descs) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_cnt[kGpuSampleHistBins];
    __shared__ double s_sum[kGpuSampleHistBins];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    s_cnt[tid] = d_hist_cnt[row * kGpuSampleHistBins + tid];
    s_sum[tid] = static_cast<double>(d_hist_sum_u64[row * kGpuSampleHistBins + tid]) * kInvFixedScale;
    __syncthreads();

    if (tid != 0U) {
        return;
    }

    GpuFilteredDistDesc& desc = d_descs[row];
    if (desc.needs_cpu_fallback != 0U) {
        return;
    }

    uint32_t total_cnt = 0U;
    double total_sum = 0.0;
    for (uint32_t b = 0U; b < kGpuSampleHistBins; ++b) {
        total_cnt += s_cnt[b];
        total_sum += s_sum[b];
    }
    if (total_cnt == 0U || !(total_sum > 0.0)) {
        desc.cutoff_w = 1.0f;
        desc.cutoff_tok = desc.argmax_tok;
        desc.z_kept = 1.0f;
        desc.gather_bin = 256U;
        return;
    }

    const bool use_top_k = (top_k > 0U && top_k < total_cnt);
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);

    if (!use_top_k && !use_top_p) {
        desc.cutoff_w = 0.0f;
        desc.cutoff_tok = 0xFFFFFFFFU;
        desc.z_kept = static_cast<float>(total_sum);
        desc.gather_bin = 256U;
        return;
    }

    if (use_top_k) {
        uint32_t pref_cnt = 0U;
        double pref_sum = 0.0;
        uint32_t bk = 255U;
        for (uint32_t b = 0U; b < kGpuSampleHistBins; ++b) {
            if (pref_cnt + s_cnt[b] >= top_k) {
                bk = b;
                break;
            }
            pref_cnt += s_cnt[b];
            pref_sum += s_sum[b];
        }
        if (s_cnt[bk] > kGpuSampleMaxBinCands) {
            desc.needs_cpu_fallback = 1U;
            return;
        }
        desc.gather_bin = bk;
        desc.k_rem = top_k - pref_cnt;
        desc.sum_before_bin = pref_sum;
        desc.target_cum = 0.0;
        return;
    }

    // Only top_p active
    const double target = static_cast<double>(top_p) * total_sum;
    double pref_sum = 0.0;
    uint32_t bp = 255U;
    for (uint32_t b = 0U; b < kGpuSampleHistBins; ++b) {
        if (s_cnt[b] > 0U && (pref_sum + s_sum[b] >= target)) {
            bp = b;
            break;
        }
        pref_sum += s_sum[b];
    }
    if (s_cnt[bp] == 0U) {
        // Guard against tiny FP rounding where total_sum > sum
        for (int b = static_cast<int>(kGpuSampleHistBins) - 1; b >= 0; --b) {
            if (s_cnt[b] > 0U) {
                bp = static_cast<uint32_t>(b);
                pref_sum = total_sum - s_sum[b];
                break;
            }
        }
    }
    if (s_cnt[bp] > kGpuSampleMaxBinCands) {
        desc.needs_cpu_fallback = 1U;
        return;
    }
    desc.gather_bin = bp;
    desc.k_rem = 0U;
    desc.sum_before_bin = pref_sum;
    desc.target_cum = target;
#else
    (void)d_hist_cnt; (void)d_hist_sum_u64; (void)top_k; (void)top_p; (void)d_descs;
#endif
}

__global__ __launch_bounds__(256, 4) void k_sample_gather_bin(
    const float* __restrict__ d_logits,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_descs,
    bool phase2,
    float* __restrict__ d_bin_w,
    uint32_t* __restrict__ d_bin_tok,
    uint32_t* __restrict__ d_bin_cnt) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t part = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const GpuFilteredDistDesc desc = d_descs[row];
    const uint32_t target_bin = phase2 ? desc.second_gather_bin : desc.gather_bin;
    if (desc.needs_cpu_fallback != 0U || target_bin >= kGpuSampleHistBins) {
        return;
    }

    const float* logits = d_logits + static_cast<std::size_t>(row) * vocab_len;
    float* out_w = d_bin_w + static_cast<std::size_t>(row) * kGpuSampleMaxBinCands;
    uint32_t* out_tok = d_bin_tok + static_cast<std::size_t>(row) * kGpuSampleMaxBinCands;
    const uint32_t stride = kGpuSamplePartBlocks * 256U;
    const uint32_t row_extra = (pen.per_row_progressive != 0U) ? row : pen.num_extra;

    for (uint32_t i = part * 256U + tid; i < vocab_len; i += stride) {
        float lv = logits[i];
        uint32_t tok = i;
        if (pen.d_token_counts != nullptr) {
            tok = (d_row_map != nullptr) ? d_row_map[i] : i;
            lv = apply_token_penalties(lv, tok, row_extra, pen);
        }
        const float w = expf((lv - desc.max_logit) * desc.inv_temp);
        if (desc.min_p > 0.0f && w < desc.min_p) {
            continue;
        }
        if (weight_to_bin256(w) == target_bin) {
            const uint32_t pos = atomicAdd(&d_bin_cnt[row], 1U);
            if (pos < kGpuSampleMaxBinCands) {
                out_w[pos] = w;
                out_tok[pos] = (pen.d_token_counts != nullptr)
                                   ? tok
                                   : ((d_row_map != nullptr) ? d_row_map[i] : i);
            }
        }
    }
#else
    (void)d_logits; (void)vocab_len; (void)d_row_map; (void)pen; (void)d_descs;
    (void)phase2; (void)d_bin_w; (void)d_bin_tok; (void)d_bin_cnt;
#endif
}

__global__ __launch_bounds__(256, 2) void k_sample_sort_bin_and_finalize(
    const float* __restrict__ d_bin_w,
    const uint32_t* __restrict__ d_bin_tok,
    uint32_t* __restrict__ d_bin_cnt,
    const uint32_t* __restrict__ d_hist_cnt,
    const unsigned long long* __restrict__ d_hist_sum_u64,
    float top_p,
    bool phase2,
    GpuFilteredDistDesc* __restrict__ d_descs) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_w[kGpuSampleMaxBinCands];
    __shared__ uint32_t s_tok[kGpuSampleMaxBinCands];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    const GpuFilteredDistDesc desc_in = d_descs[row];
    const uint32_t target_bin = phase2 ? desc_in.second_gather_bin : desc_in.gather_bin;
    if (desc_in.needs_cpu_fallback != 0U || target_bin >= kGpuSampleHistBins) {
        return;
    }

    const uint32_t n = d_bin_cnt[row];
    if (n == 0U || n > kGpuSampleMaxBinCands) {
        if (tid == 0U) {
            d_descs[row].needs_cpu_fallback = 1U;
        }
        return;
    }

    uint32_t n_pow2 = 1U;
    while (n_pow2 < n) {
        n_pow2 <<= 1U;
    }

    const float* in_w = d_bin_w + static_cast<std::size_t>(row) * kGpuSampleMaxBinCands;
    const uint32_t* in_tok = d_bin_tok + static_cast<std::size_t>(row) * kGpuSampleMaxBinCands;
    for (uint32_t i = tid; i < n_pow2; i += 256U) {
        if (i < n) {
            s_w[i] = in_w[i];
            s_tok[i] = in_tok[i];
        } else {
            s_w[i] = -1.0f;
            s_tok[i] = 0xFFFFFFFFU;
        }
    }
    __syncthreads();

    // Bitonic sort descending by (w desc, tok asc)
    for (uint32_t k = 2U; k <= n_pow2; k <<= 1U) {
        for (uint32_t j = k >> 1U; j > 0U; j >>= 1U) {
            for (uint32_t i = tid; i < n_pow2; i += 256U) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool want_desc = ((i & k) == 0U);
                    const float wi = s_w[i];
                    const uint32_t ti = s_tok[i];
                    const float wx = s_w[ixj];
                    const uint32_t tx = s_tok[ixj];
                    const bool i_better = (wi > wx) || (wi == wx && ti < tx);
                    const bool do_swap = want_desc ? (!i_better) : i_better;
                    if (do_swap) {
                        s_w[i] = wx;
                        s_tok[i] = tx;
                        s_w[ixj] = wi;
                        s_tok[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid != 0U) {
        return;
    }

    GpuFilteredDistDesc& desc = d_descs[row];
    if (!phase2 && desc.k_rem > 0U) {
        const uint32_t keep_k = (desc.k_rem <= n) ? desc.k_rem : n;
        double sum_k = 0.0;
        for (uint32_t i = 0U; i < keep_k; ++i) {
            sum_k += static_cast<double>(s_w[i]);
        }
        const double renorm = desc.sum_before_bin + sum_k;
        const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
        if (!use_top_p) {
            desc.cutoff_w = s_w[keep_k - 1U];
            desc.cutoff_tok = s_tok[keep_k - 1U];
            desc.z_kept = static_cast<float>(renorm);
            desc.second_gather_bin = 256U;
            return;
        }
        const double target = static_cast<double>(top_p) * renorm;
        if (target > desc.sum_before_bin) {
            double cum = desc.sum_before_bin;
            uint32_t last_i = 0U;
            for (uint32_t i = 0U; i < keep_k; ++i) {
                cum += static_cast<double>(s_w[i]);
                last_i = i;
                if (cum >= target) {
                    break;
                }
            }
            desc.cutoff_w = s_w[last_i];
            desc.cutoff_tok = s_tok[last_i];
            desc.z_kept = static_cast<float>(cum);
            desc.second_gather_bin = 256U;
            return;
        }
        // top_p cutoff falls in an earlier bin b_p < desc.gather_bin
        double pref_sum = 0.0;
        uint32_t bp = 0U;
        for (uint32_t b = 0U; b < desc.gather_bin; ++b) {
            const uint32_t bc = d_hist_cnt[row * kGpuSampleHistBins + b];
            const double bs =
                static_cast<double>(d_hist_sum_u64[row * kGpuSampleHistBins + b]) * kInvFixedScale;
            if (bc > 0U && (pref_sum + bs >= target)) {
                bp = b;
                break;
            }
            pref_sum += bs;
        }
        if (d_hist_cnt[row * kGpuSampleHistBins + bp] > kGpuSampleMaxBinCands) {
            desc.needs_cpu_fallback = 1U;
            return;
        }
        desc.second_gather_bin = bp;
        desc.sum_before_bin = pref_sum;
        desc.target_cum = target;
        desc.k_rem = 0U;
        d_bin_cnt[row] = 0U;
        return;
    }

    // Pure top_p (phase 1) or phase 2 top_p resolution
    double cum = desc.sum_before_bin;
    uint32_t last_i = 0U;
    for (uint32_t i = 0U; i < n; ++i) {
        cum += static_cast<double>(s_w[i]);
        last_i = i;
        if (cum >= desc.target_cum) {
            break;
        }
    }
    desc.cutoff_w = s_w[last_i];
    desc.cutoff_tok = s_tok[last_i];
    desc.z_kept = static_cast<float>(cum);
    desc.second_gather_bin = 256U;
#else
    (void)d_bin_w; (void)d_bin_tok; (void)d_bin_cnt;
    (void)d_hist_cnt; (void)d_hist_sum_u64; (void)top_p; (void)phase2; (void)d_descs;
#endif
}

// ============================================================================
// 4. Draft Step Contiguous-Chunk Categorical Sampling (Exact Vocab Order)
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_draft_sample_part_sums(
    const float* __restrict__ d_logits_row,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_desc,
    double* __restrict__ d_chunk_sum,
    int32_t* __restrict__ d_chunk_last) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ double s_sum[256];
    __shared__ int32_t s_last[256];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const GpuFilteredDistDesc desc = *d_desc;

    if (desc.needs_cpu_fallback != 0U) {
        if (tid == 0U) {
            d_chunk_sum[chunk] = 0.0;
            d_chunk_last[chunk] = -1;
        }
        return;
    }

    const uint32_t chunk_sz = (vocab_len + kGpuSamplePartBlocks - 1U) / kGpuSamplePartBlocks;
    const uint32_t beg = chunk * chunk_sz;
    const uint32_t end = (beg + chunk_sz < vocab_len) ? (beg + chunk_sz) : vocab_len;

    double local_sum = 0.0;
    int32_t local_last = -1;
    for (uint32_t i = beg + tid; i < end; i += 256U) {
        const uint32_t tok = (d_row_map != nullptr) ? d_row_map[i] : i;
        const float lv = apply_token_penalties(d_logits_row[i], tok, pen.num_extra, pen);
        const float w = eval_filtered_weight(lv, tok, desc);
        if (w > 0.0f) {
            local_sum += static_cast<double>(w);
            if (static_cast<int32_t>(i) > local_last) {
                local_last = static_cast<int32_t>(i);
            }
        }
    }

    s_sum[tid] = local_sum;
    s_last[tid] = local_last;
    __syncthreads();

    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            if (s_last[tid + s] > s_last[tid]) {
                s_last[tid] = s_last[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        d_chunk_sum[chunk] = s_sum[0];
        d_chunk_last[chunk] = s_last[0];
    }
#else
    (void)d_logits_row; (void)vocab_len; (void)d_row_map; (void)pen;
    (void)d_desc; (void)d_chunk_sum; (void)d_chunk_last;
#endif
}

__global__ __launch_bounds__(256, 4) void k_draft_sample_pick(
    const float* __restrict__ d_logits_row,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_desc,
    const double* __restrict__ d_chunk_sum,
    const int32_t* __restrict__ d_chunk_last,
    uint32_t step_idx,
    double u_draw,
    GpuFilteredDistDesc* __restrict__ d_draft_descs,
    GpuSampleDraftResult* __restrict__ d_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_totals[8];
    __shared__ uint32_t s_hit_chunk;
    __shared__ double s_rem;
    __shared__ uint32_t s_hit_tid;
    __shared__ uint32_t s_chosen_slot;

    const uint32_t tid = threadIdx.x;
    const GpuFilteredDistDesc desc = *d_desc;

    if (desc.needs_cpu_fallback != 0U) {
        if (tid == 0U) {
            GpuSampleDraftResult r{};
            r.p_max_t = desc.p_max_t;
            r.needs_cpu_fallback = 1U;
            *d_out = r;
            d_draft_descs[step_idx] = desc;
        }
        return;
    }

    if (tid == 0U) {
        double total = 0.0;
        int32_t last_slot = 0;
        for (uint32_t c = 0U; c < kGpuSamplePartBlocks; ++c) {
            total += d_chunk_sum[c];
            if (d_chunk_last[c] >= 0) {
                last_slot = d_chunk_last[c];
            }
        }
        const double target = u_draw * total;
        double cum = 0.0;
        uint32_t hit_c = kGpuSamplePartBlocks - 1U;
        for (uint32_t c = 0U; c < kGpuSamplePartBlocks; ++c) {
            const double cs = d_chunk_sum[c];
            if (cs > 0.0) {
                hit_c = c;
                if (cum + cs > target) {
                    break;
                }
                cum += cs;
            }
        }
        s_hit_chunk = hit_c;
        s_rem = target - cum;
        s_chosen_slot = static_cast<uint32_t>(last_slot);
    }
    __syncthreads();

    const uint32_t chunk_sz = (vocab_len + kGpuSamplePartBlocks - 1U) / kGpuSamplePartBlocks;
    const uint32_t beg = s_hit_chunk * chunk_sz;
    const uint32_t end = (beg + chunk_sz < vocab_len) ? (beg + chunk_sz) : vocab_len;

    double running_cum = 0.0;
    for (uint32_t pos = beg; pos < end; pos += 256U) {
        const uint32_t idx = pos + tid;
        float w = 0.0f;
        if (idx < end) {
            const uint32_t tok = (d_row_map != nullptr) ? d_row_map[idx] : idx;
            const float lv = apply_token_penalties(d_logits_row[idx], tok, pen.num_extra, pen);
            w = eval_filtered_weight(lv, tok, desc);
        }
        const float prefix = block256_inclusive_scan_f32(w, s_wave_totals);
        if (tid == 0U) {
            s_hit_tid = 256U;
        }
        __syncthreads();
        if (w > 0.0f && (running_cum + static_cast<double>(prefix)) > s_rem) {
            atomicMin(&s_hit_tid, tid);
        }
        __syncthreads();
        if (s_hit_tid < 256U) {
            if (tid == s_hit_tid) {
                s_chosen_slot = idx;
            }
            break;
        }
        running_cum += static_cast<double>(s_wave_totals[7]);
    }
    __syncthreads();

    if (tid == 0U) {
        const uint32_t slot = s_chosen_slot;
        const uint32_t real_tok = (d_row_map != nullptr) ? d_row_map[slot] : slot;
        const float q_lv = apply_token_penalties(d_logits_row[slot], real_tok, pen.num_extra, pen);
        const float q_prob = eval_filtered_prob(q_lv, real_tok, desc);
        GpuFilteredDistDesc saved = desc;
        saved.sampled_q = q_prob;
        d_draft_descs[step_idx] = saved;

        GpuSampleDraftResult r{};
        r.token_id = static_cast<int32_t>(real_tok);
        r.p_max_t = desc.p_max_t;
        r.sampled_q = q_prob;
        r.needs_cpu_fallback = 0U;
        *d_out = r;
    }
#else
    (void)d_logits_row; (void)vocab_len; (void)d_row_map; (void)pen; (void)d_desc;
    (void)d_chunk_sum; (void)d_chunk_last; (void)step_idx; (void)u_draw;
    (void)d_draft_descs; (void)d_out;
#endif
}

// ============================================================================
// 5. Verify Rejection Decision + Conditional Residual / Suffix-Copy Resampling
// ============================================================================

__global__ __launch_bounds__(32, 1) void k_verify_accept_decide(
    const float* __restrict__ d_target_logits,
    const GpuFilteredDistDesc* __restrict__ d_tgt_descs,
    const GpuFilteredDistDesc* __restrict__ d_draft_descs,
    GpuPenaltyParams pen,
    GpuVerifyRejectArgs args,
    GpuVerifyRejectResult* __restrict__ d_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (threadIdx.x != 0U || blockIdx.x != 0U) {
        return;
    }
    GpuVerifyRejectResult out{};
    const uint32_t s_act = args.s_act;
    const uint32_t k_verify = s_act + 1U;

    for (uint32_t r = 0U; r < k_verify; ++r) {
        if (d_tgt_descs[r].needs_cpu_fallback != 0U) {
            out.needs_cpu_fallback = 1U;
            *d_out = out;
            return;
        }
    }
    if (args.used_suffix_copy == 0U) {
        for (uint32_t i = 0U; i < s_act; ++i) {
            if (d_draft_descs[i].needs_cpu_fallback != 0U) {
                out.needs_cpu_fallback = 1U;
                *d_out = out;
                return;
            }
        }
    }

    uint32_t accepted = 0U;
    for (uint32_t i = 0U; i < s_act; ++i) {
        const uint32_t x = static_cast<uint32_t>(args.proposal_tokens[i]);
        const float* row = d_target_logits + static_cast<std::size_t>(i) * kVocabSize;
        const float lv_x = apply_token_penalties(row[x], x, i, pen);
        const double p_x = static_cast<double>(eval_filtered_prob(lv_x, x, d_tgt_descs[i]));
        if (args.used_suffix_copy != 0U) {
            // Exact lossless suffix_copy rejection: q(x)=1, q(v!=x)=0 -> accept with prob p(x)
            if ((1.0 - p_x) < 1.0e-7 || args.u_acc[i] < p_x) {
                out.emitted_tokens[accepted] = static_cast<int32_t>(x);
                ++accepted;
            } else {
                out.mode = static_cast<uint32_t>(GpuVerifySampleMode::kExcludeOne);
                out.exclude_tok = static_cast<int32_t>(x);
                break;
            }
        } else {
            const double q_x = static_cast<double>(d_draft_descs[i].sampled_q);
            const double accept_prob = (q_x > 0.0) ? fmin(1.0, p_x / q_x) : 0.0;
            if (args.u_acc[i] < accept_prob) {
                out.emitted_tokens[accepted] = static_cast<int32_t>(x);
                ++accepted;
            } else {
                out.mode = static_cast<uint32_t>(GpuVerifySampleMode::kResidualPMinusQ);
                out.exclude_tok = -1;
                break;
            }
        }
    }

    if (accepted == s_act) {
        out.mode = static_cast<uint32_t>(GpuVerifySampleMode::kPureP);
        out.exclude_tok = -1;
    }
    out.num_accepted = accepted;
    out.sample_row = accepted;
    out.u_bonus = args.u_bonus_at[accepted];
    out.needs_cpu_fallback = 0U;
    *d_out = out;
#else
    (void)d_target_logits; (void)d_tgt_descs; (void)d_draft_descs; (void)pen; (void)args; (void)d_out;
#endif
}

__global__ __launch_bounds__(256, 4) void k_zero_if_residual(
    const GpuVerifyRejectResult* __restrict__ d_verify_out,
    float* __restrict__ d_q_full_scratch) {
#if defined(__HIP_DEVICE_COMPILE__)
    const GpuVerifyRejectResult v = *d_verify_out;
    if (v.needs_cpu_fallback != 0U ||
        v.mode != static_cast<uint32_t>(GpuVerifySampleMode::kResidualPMinusQ)) {
        return;
    }
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < kVocabSize; i += stride) {
        d_q_full_scratch[i] = 0.0f;
    }
#else
    (void)d_verify_out; (void)d_q_full_scratch;
#endif
}

__global__ __launch_bounds__(256, 4) void k_scatter_q65k_if_residual(
    const GpuVerifyRejectResult* __restrict__ d_verify_out,
    const float* __restrict__ d_draft_logits,
    uint32_t draft_vocab_len,
    const uint32_t* __restrict__ d_draft_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_draft_descs,
    float* __restrict__ d_q_full_scratch) {
#if defined(__HIP_DEVICE_COMPILE__)
    const GpuVerifyRejectResult v = *d_verify_out;
    if (v.needs_cpu_fallback != 0U ||
        v.mode != static_cast<uint32_t>(GpuVerifySampleMode::kResidualPMinusQ)) {
        return;
    }
    const uint32_t j = v.sample_row;
    const GpuFilteredDistDesc qd = d_draft_descs[j];
    const float* q_row = d_draft_logits + static_cast<std::size_t>(j) * draft_vocab_len;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < draft_vocab_len; i += stride) {
        const uint32_t tok = d_draft_row_map[i];
        const float qlv = apply_token_penalties(q_row[i], tok, j, pen);
        d_q_full_scratch[tok] = eval_filtered_prob(qlv, tok, qd);
    }
#else
    (void)d_verify_out; (void)d_draft_logits; (void)draft_vocab_len;
    (void)d_draft_row_map; (void)pen; (void)d_draft_descs; (void)d_q_full_scratch;
#endif
}

__global__ __launch_bounds__(256, 4) void k_verify_sample_part_sums(
    const GpuVerifyRejectResult* __restrict__ d_verify_out,
    const float* __restrict__ d_target_logits,
    const GpuFilteredDistDesc* __restrict__ d_tgt_descs,
    const float* __restrict__ d_draft_logits,
    const GpuFilteredDistDesc* __restrict__ d_draft_descs,
    bool draft_is_mapped,
    GpuPenaltyParams pen,
    const float* __restrict__ d_q_full_scratch,
    double* __restrict__ d_chunk_sum_a,
    double* __restrict__ d_chunk_sum_b,
    int32_t* __restrict__ d_chunk_last_a,
    int32_t* __restrict__ d_chunk_last_b) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ double s_sum_a[256];
    __shared__ double s_sum_b[256];
    __shared__ int32_t s_last_a[256];
    __shared__ int32_t s_last_b[256];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const GpuVerifyRejectResult v = *d_verify_out;
    if (v.needs_cpu_fallback != 0U) {
        if (tid == 0U) {
            d_chunk_sum_a[chunk] = 0.0;
            d_chunk_sum_b[chunk] = 0.0;
            d_chunk_last_a[chunk] = -1;
            d_chunk_last_b[chunk] = -1;
        }
        return;
    }

    const uint32_t row = v.sample_row;
    const GpuFilteredDistDesc pd = d_tgt_descs[row];
    const float* p_row = d_target_logits + static_cast<std::size_t>(row) * kVocabSize;
    const bool is_resid = (v.mode == static_cast<uint32_t>(GpuVerifySampleMode::kResidualPMinusQ));
    const bool is_excl = (v.mode == static_cast<uint32_t>(GpuVerifySampleMode::kExcludeOne));
    const GpuFilteredDistDesc qd = (is_resid && !draft_is_mapped) ? d_draft_descs[row] : GpuFilteredDistDesc{};
    const float* q_row = (is_resid && !draft_is_mapped)
                             ? (d_draft_logits + static_cast<std::size_t>(row) * kVocabSize)
                             : nullptr;

    const uint32_t chunk_sz = (kVocabSize + kGpuSamplePartBlocks - 1U) / kGpuSamplePartBlocks;
    const uint32_t beg = chunk * chunk_sz;
    const uint32_t end = (beg + chunk_sz < kVocabSize) ? (beg + chunk_sz) : kVocabSize;

    double sum_a = 0.0;
    double sum_b = 0.0;
    int32_t last_a = -1;
    int32_t last_b = -1;

    for (uint32_t i = beg + tid; i < end; i += 256U) {
        const float plv = apply_token_penalties(p_row[i], i, row, pen);
        const float pv = eval_filtered_prob(plv, i, pd);
        if (pv > 0.0f) {
            sum_b += static_cast<double>(pv);
            if (static_cast<int32_t>(i) > last_b) {
                last_b = static_cast<int32_t>(i);
            }
            float rv = pv;
            if (is_excl) {
                rv = (static_cast<int32_t>(i) == v.exclude_tok) ? 0.0f : pv;
            } else if (is_resid) {
                const float qv = draft_is_mapped
                                     ? d_q_full_scratch[i]
                                     : eval_filtered_prob(apply_token_penalties(q_row[i], i, row, pen), i, qd);
                rv = fmaxf(0.0f, pv - qv);
            }
            if (rv > 0.0f) {
                sum_a += static_cast<double>(rv);
                if (static_cast<int32_t>(i) > last_a) {
                    last_a = static_cast<int32_t>(i);
                }
            }
        }
    }

    s_sum_a[tid] = sum_a;
    s_sum_b[tid] = sum_b;
    s_last_a[tid] = last_a;
    s_last_b[tid] = last_b;
    __syncthreads();

    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) {
            s_sum_a[tid] += s_sum_a[tid + s];
            s_sum_b[tid] += s_sum_b[tid + s];
            if (s_last_a[tid + s] > s_last_a[tid]) s_last_a[tid] = s_last_a[tid + s];
            if (s_last_b[tid + s] > s_last_b[tid]) s_last_b[tid] = s_last_b[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0U) {
        d_chunk_sum_a[chunk] = s_sum_a[0];
        d_chunk_sum_b[chunk] = s_sum_b[0];
        d_chunk_last_a[chunk] = s_last_a[0];
        d_chunk_last_b[chunk] = s_last_b[0];
    }
#else
    (void)d_verify_out; (void)d_target_logits; (void)d_tgt_descs;
    (void)d_draft_logits; (void)d_draft_descs; (void)draft_is_mapped; (void)pen;
    (void)d_q_full_scratch; (void)d_chunk_sum_a; (void)d_chunk_sum_b;
    (void)d_chunk_last_a; (void)d_chunk_last_b;
#endif
}

__global__ __launch_bounds__(256, 4) void k_verify_sample_pick(
    GpuVerifyRejectResult* __restrict__ d_verify_out,
    const float* __restrict__ d_target_logits,
    const GpuFilteredDistDesc* __restrict__ d_tgt_descs,
    const float* __restrict__ d_draft_logits,
    const GpuFilteredDistDesc* __restrict__ d_draft_descs,
    bool draft_is_mapped,
    GpuPenaltyParams pen,
    const float* __restrict__ d_q_full_scratch,
    const double* __restrict__ d_chunk_sum_a,
    const double* __restrict__ d_chunk_sum_b,
    const int32_t* __restrict__ d_chunk_last_a,
    const int32_t* __restrict__ d_chunk_last_b) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_totals[8];
    __shared__ uint32_t s_hit_chunk;
    __shared__ double s_rem;
    __shared__ uint32_t s_use_pure_p;
    __shared__ uint32_t s_hit_tid;
    __shared__ uint32_t s_chosen_tok;

    const uint32_t tid = threadIdx.x;
    const GpuVerifyRejectResult v = *d_verify_out;
    if (v.needs_cpu_fallback != 0U) {
        return;
    }

    if (tid == 0U) {
        double total_a = 0.0;
        double total_b = 0.0;
        int32_t last_a = 0;
        int32_t last_b = 0;
        for (uint32_t c = 0U; c < kGpuSamplePartBlocks; ++c) {
            total_a += d_chunk_sum_a[c];
            total_b += d_chunk_sum_b[c];
            if (d_chunk_last_a[c] >= 0) last_a = d_chunk_last_a[c];
            if (d_chunk_last_b[c] >= 0) last_b = d_chunk_last_b[c];
        }
        const bool use_b = !(total_a > 1.0e-12);
        const double total = use_b ? total_b : total_a;
        const double* csums = use_b ? d_chunk_sum_b : d_chunk_sum_a;
        const double target = v.u_bonus * total;
        double cum = 0.0;
        uint32_t hit_c = kGpuSamplePartBlocks - 1U;
        for (uint32_t c = 0U; c < kGpuSamplePartBlocks; ++c) {
            const double cs = csums[c];
            if (cs > 0.0) {
                hit_c = c;
                if (cum + cs > target) {
                    break;
                }
                cum += cs;
            }
        }
        s_use_pure_p = use_b ? 1U : 0U;
        s_hit_chunk = hit_c;
        s_rem = target - cum;
        s_chosen_tok = static_cast<uint32_t>(use_b ? last_b : last_a);
    }
    __syncthreads();

    const uint32_t row = v.sample_row;
    const GpuFilteredDistDesc pd = d_tgt_descs[row];
    const float* p_row = d_target_logits + static_cast<std::size_t>(row) * kVocabSize;
    const bool use_pure_p = (s_use_pure_p != 0U) ||
                            (v.mode == static_cast<uint32_t>(GpuVerifySampleMode::kPureP));
    const bool is_excl = (!use_pure_p) &&
                         (v.mode == static_cast<uint32_t>(GpuVerifySampleMode::kExcludeOne));
    const bool is_resid = (!use_pure_p) &&
                          (v.mode == static_cast<uint32_t>(GpuVerifySampleMode::kResidualPMinusQ));
    const GpuFilteredDistDesc qd = (is_resid && !draft_is_mapped) ? d_draft_descs[row] : GpuFilteredDistDesc{};
    const float* q_row = (is_resid && !draft_is_mapped)
                             ? (d_draft_logits + static_cast<std::size_t>(row) * kVocabSize)
                             : nullptr;

    const uint32_t chunk_sz = (kVocabSize + kGpuSamplePartBlocks - 1U) / kGpuSamplePartBlocks;
    const uint32_t beg = s_hit_chunk * chunk_sz;
    const uint32_t end = (beg + chunk_sz < kVocabSize) ? (beg + chunk_sz) : kVocabSize;

    double running_cum = 0.0;
    for (uint32_t pos = beg; pos < end; pos += 256U) {
        const uint32_t idx = pos + tid;
        float val = 0.0f;
        if (idx < end) {
            const float plv = apply_token_penalties(p_row[idx], idx, row, pen);
            const float pv = eval_filtered_prob(plv, idx, pd);
            if (pv > 0.0f) {
                val = pv;
                if (is_excl) {
                    val = (static_cast<int32_t>(idx) == v.exclude_tok) ? 0.0f : pv;
                } else if (is_resid) {
                    const float qv = draft_is_mapped
                                         ? d_q_full_scratch[idx]
                                         : eval_filtered_prob(apply_token_penalties(q_row[idx], idx, row, pen), idx, qd);
                    val = fmaxf(0.0f, pv - qv);
                }
            }
        }
        const float prefix = block256_inclusive_scan_f32(val, s_wave_totals);
        if (tid == 0U) {
            s_hit_tid = 256U;
        }
        __syncthreads();
        if (val > 0.0f && (running_cum + static_cast<double>(prefix)) > s_rem) {
            atomicMin(&s_hit_tid, tid);
        }
        __syncthreads();
        if (s_hit_tid < 256U) {
            if (tid == s_hit_tid) {
                s_chosen_tok = idx;
            }
            break;
        }
        running_cum += static_cast<double>(s_wave_totals[7]);
    }
    __syncthreads();

    if (tid == 0U) {
        const int32_t bonus = static_cast<int32_t>(s_chosen_tok);
        d_verify_out->bonus_token = bonus;
        d_verify_out->emitted_tokens[v.num_accepted] = bonus;
    }
#else
    (void)d_verify_out; (void)d_target_logits; (void)d_tgt_descs;
    (void)d_draft_logits; (void)d_draft_descs; (void)draft_is_mapped; (void)pen;
    (void)d_q_full_scratch; (void)d_chunk_sum_a; (void)d_chunk_sum_b;
    (void)d_chunk_last_a; (void)d_chunk_last_b;
#endif
}

// ============================================================================
// 6. Debug / Unit-Test Materialization Kernels (for < 1e-5 Gate 2 Parity)
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_materialize_filtered_probs(
    const float* __restrict__ d_logits_row,
    uint32_t vocab_len,
    const uint32_t* __restrict__ d_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_desc,
    float* __restrict__ d_out_full_probs) {
#if defined(__HIP_DEVICE_COMPILE__)
    const GpuFilteredDistDesc desc = *d_desc;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_len; i += stride) {
        const uint32_t tok = (d_row_map != nullptr) ? d_row_map[i] : i;
        const float lv = apply_token_penalties(d_logits_row[i], tok, pen.num_extra, pen);
        d_out_full_probs[tok] = eval_filtered_prob(lv, tok, desc);
    }
#else
    (void)d_logits_row; (void)vocab_len; (void)d_row_map; (void)pen; (void)d_desc; (void)d_out_full_probs;
#endif
}

__global__ __launch_bounds__(256, 4) void k_materialize_residual_raw(
    const float* __restrict__ d_target_logits_row,
    const GpuFilteredDistDesc* __restrict__ d_target_desc,
    const float* __restrict__ d_draft_logits_row,
    const GpuFilteredDistDesc* __restrict__ d_draft_desc,
    bool draft_is_mapped,
    bool used_suffix_copy,
    int32_t exclude_tok,
    GpuPenaltyParams pen,
    const float* __restrict__ d_q_full_scratch,
    float* __restrict__ d_out_resid,
    double* __restrict__ d_chunk_sum) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ double s_sum[256];
    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const GpuFilteredDistDesc pd = *d_target_desc;
    const GpuFilteredDistDesc qd = (!used_suffix_copy && !draft_is_mapped && d_draft_desc != nullptr)
                                       ? *d_draft_desc
                                       : GpuFilteredDistDesc{};

    const uint32_t chunk_sz = (kVocabSize + kGpuSamplePartBlocks - 1U) / kGpuSamplePartBlocks;
    const uint32_t beg = chunk * chunk_sz;
    const uint32_t end = (beg + chunk_sz < kVocabSize) ? (beg + chunk_sz) : kVocabSize;

    double acc = 0.0;
    for (uint32_t i = beg + tid; i < end; i += 256U) {
        const float plv = apply_token_penalties(d_target_logits_row[i], i, pen.num_extra, pen);
        const float pv = eval_filtered_prob(plv, i, pd);
        float rv = pv;
        if (used_suffix_copy) {
            rv = (static_cast<int32_t>(i) == exclude_tok) ? 0.0f : pv;
        } else {
            const float qv = draft_is_mapped
                                 ? d_q_full_scratch[i]
                                 : eval_filtered_prob(apply_token_penalties(d_draft_logits_row[i], i, pen.num_extra, pen), i, qd);
            rv = fmaxf(0.0f, pv - qv);
        }
        d_out_resid[i] = rv;
        acc += static_cast<double>(rv);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0U) {
        d_chunk_sum[chunk] = s_sum[0];
    }
#else
    (void)d_target_logits_row; (void)d_target_desc; (void)d_draft_logits_row;
    (void)d_draft_desc; (void)draft_is_mapped; (void)used_suffix_copy;
    (void)exclude_tok; (void)pen; (void)d_q_full_scratch; (void)d_out_resid; (void)d_chunk_sum;
#endif
}

__global__ __launch_bounds__(256, 4) void k_normalize_resid_debug(
    const double* __restrict__ d_chunk_sum,
    float* __restrict__ d_out_resid) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_inv;
    if (threadIdx.x == 0U) {
        double tot = 0.0;
        for (uint32_t c = 0U; c < kGpuSamplePartBlocks; ++c) tot += d_chunk_sum[c];
        s_inv = (tot > 1.0e-12) ? static_cast<float>(1.0 / tot) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < kVocabSize; i += stride) {
        d_out_resid[i] *= inv;
    }
#else
    (void)d_chunk_sum; (void)d_out_resid;
#endif
}

__global__ __launch_bounds__(256, 4) void k_scatter_q65k_direct(
    const float* __restrict__ d_draft_logits_row,
    uint32_t draft_vocab_len,
    const uint32_t* __restrict__ d_draft_row_map,
    GpuPenaltyParams pen,
    const GpuFilteredDistDesc* __restrict__ d_draft_desc,
    float* __restrict__ d_q_full_scratch) {
#if defined(__HIP_DEVICE_COMPILE__)
    const GpuFilteredDistDesc qd = *d_draft_desc;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < draft_vocab_len; i += stride) {
        const uint32_t tok = d_draft_row_map[i];
        const float qlv = apply_token_penalties(d_draft_logits_row[i], tok, pen.num_extra, pen);
        d_q_full_scratch[tok] = eval_filtered_prob(qlv, tok, qd);
    }
#else
    (void)d_draft_logits_row; (void)draft_vocab_len; (void)d_draft_row_map;
    (void)pen; (void)d_draft_desc; (void)d_q_full_scratch;
#endif
}

}  // namespace

// ============================================================================
// Host Launch APIs
// ============================================================================

static GpuPenaltyParams sanitize_pen(const GpuPenaltyParams& in) noexcept {
    if (!in.enabled()) {
        return GpuPenaltyParams{};
    }
    return in;
}

hipError_t gpu_token_counts_add(uint16_t* d_token_counts,
                                const GpuTokenUpdateBatch& batch,
                                hipStream_t stream) noexcept {
    if (d_token_counts == nullptr) {
        return hipErrorInvalidValue;
    }
    if (batch.count == 0U) {
        return hipSuccess;
    }
    k_token_counts_add<<<dim3(1), dim3(32), 0, stream>>>(d_token_counts, batch);
    return hipGetLastError();
}

hipError_t gpu_greedy_argmax_penalized(const float* d_logits,
                                       uint32_t n_rows,
                                       uint32_t vocab_len,
                                       const uint32_t* d_row_map,
                                       const GpuPenaltyParams& pen_in,
                                       GpuSamplerWorkspace& ws,
                                       hipStream_t stream) noexcept {
    if (d_logits == nullptr || n_rows == 0U || n_rows > kMaxVerifyTokens || vocab_len == 0U) {
        return hipErrorInvalidValue;
    }
    const GpuPenaltyParams pen = sanitize_pen(pen_in);
    k_sample_stats_part<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
        d_logits, vocab_len, d_row_map, 1.0f, pen, ws.d_part_max, ws.d_part_sum, ws.d_part_idx);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    k_sample_stats_final<<<dim3(n_rows), dim3(256), 0, stream>>>(
        ws.d_part_max, ws.d_part_sum, ws.d_part_idx, d_row_map,
        1.0f, 0.0f, /*zero_hist=*/false,
        ws.d_descs, ws.d_hist_cnt, ws.d_hist_sum_u64, ws.d_bin_cnt);
    return hipGetLastError();
}

hipError_t gpu_build_filtered_dist(const float* d_logits,
                                   uint32_t n_rows,
                                   uint32_t vocab_len,
                                   const uint32_t* d_row_map,
                                   const GpuSamplingConfig& cfg,
                                   GpuSamplerWorkspace& ws,
                                   hipStream_t stream) noexcept {
    if (d_logits == nullptr || n_rows == 0U || n_rows > kMaxVerifyTokens ||
        vocab_len == 0U || cfg.temperature <= 0.0f) {
        return hipErrorInvalidValue;
    }

    const float inv_t = 1.0f / cfg.temperature;
    const bool use_top_k = (cfg.top_k > 0U && cfg.top_k < vocab_len);
    const bool use_top_p = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
    const bool need_hist = use_top_k || use_top_p;
    const GpuPenaltyParams pen = sanitize_pen(cfg.penalty);

    k_sample_stats_part<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
        d_logits, vocab_len, d_row_map, inv_t, pen, ws.d_part_max, ws.d_part_sum, ws.d_part_idx);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_sample_stats_final<<<dim3(n_rows), dim3(256), 0, stream>>>(
        ws.d_part_max, ws.d_part_sum, ws.d_part_idx, d_row_map,
        inv_t, cfg.min_p, need_hist,
        ws.d_descs, ws.d_hist_cnt, ws.d_hist_sum_u64, ws.d_bin_cnt);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (!need_hist) {
        if (cfg.min_p > 0.0f) {
            k_sample_minp_sum_part<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
                d_logits, vocab_len, d_row_map, pen, ws.d_descs, ws.d_part_sum);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            k_sample_minp_sum_final<<<dim3(n_rows), dim3(64), 0, stream>>>(
                ws.d_part_sum, ws.d_descs);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
        return hipSuccess;
    }

    k_sample_hist_part<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
        d_logits, vocab_len, d_row_map, pen, ws.d_descs, ws.d_hist_cnt, ws.d_hist_sum_u64);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_sample_hist_reduce<<<dim3(n_rows), dim3(256), 0, stream>>>(
        ws.d_hist_cnt, ws.d_hist_sum_u64, cfg.top_k, cfg.top_p, ws.d_descs);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_sample_gather_bin<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
        d_logits, vocab_len, d_row_map, pen, ws.d_descs, /*phase2=*/false,
        ws.d_bin_w, ws.d_bin_tok, ws.d_bin_cnt);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_sample_sort_bin_and_finalize<<<dim3(n_rows), dim3(256), 0, stream>>>(
        ws.d_bin_w, ws.d_bin_tok, ws.d_bin_cnt,
        ws.d_hist_cnt, ws.d_hist_sum_u64, cfg.top_p, /*phase2=*/false, ws.d_descs);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (use_top_k && use_top_p) {
        k_sample_gather_bin<<<dim3(kGpuSamplePartBlocks, n_rows), dim3(256), 0, stream>>>(
            d_logits, vocab_len, d_row_map, pen, ws.d_descs, /*phase2=*/true,
            ws.d_bin_w, ws.d_bin_tok, ws.d_bin_cnt);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        k_sample_sort_bin_and_finalize<<<dim3(n_rows), dim3(256), 0, stream>>>(
            ws.d_bin_w, ws.d_bin_tok, ws.d_bin_cnt,
            ws.d_hist_cnt, ws.d_hist_sum_u64, cfg.top_p, /*phase2=*/true, ws.d_descs);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    return hipSuccess;
}

hipError_t gpu_sample_draft_step(const float* d_draft_logits_row,
                                 uint32_t vocab_len,
                                 const uint32_t* d_row_map,
                                 uint32_t step_idx,
                                 const GpuSamplingConfig& cfg,
                                 double u_draw,
                                 GpuSamplerWorkspace& ws,
                                 hipStream_t stream) noexcept {
    if (step_idx >= kMaxDraftSteps) {
        return hipErrorInvalidValue;
    }
    const GpuPenaltyParams pen = sanitize_pen(cfg.penalty);
    XCAL_HIP_RETURN_IF_ERR(gpu_build_filtered_dist(
        d_draft_logits_row, 1U, vocab_len, d_row_map, cfg, ws, stream));

    k_draft_sample_part_sums<<<dim3(kGpuSamplePartBlocks), dim3(256), 0, stream>>>(
        d_draft_logits_row, vocab_len, d_row_map, pen, ws.d_descs,
        ws.d_chunk_sum_a, ws.d_chunk_last_a);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_draft_sample_pick<<<dim3(1), dim3(256), 0, stream>>>(
        d_draft_logits_row, vocab_len, d_row_map, pen, ws.d_descs,
        ws.d_chunk_sum_a, ws.d_chunk_last_a,
        step_idx, u_draw, ws.d_draft_descs, ws.d_draft_out);
    return hipGetLastError();
}

hipError_t gpu_verify_and_accept_stochastic(const float* d_target_logits,
                                            const float* d_draft_logits,
                                            uint32_t draft_vocab_len,
                                            const uint32_t* d_draft_row_map,
                                            float* d_q_full_scratch,
                                            const GpuSamplingConfig& cfg,
                                            const GpuVerifyRejectArgs& args,
                                            GpuSamplerWorkspace& ws,
                                            hipStream_t stream) noexcept {
    if (d_target_logits == nullptr || args.s_act > kMaxDraftSteps) {
        return hipErrorInvalidValue;
    }
    const uint32_t k_verify = args.s_act + 1U;
    GpuSamplingConfig vcfg = cfg;
    if (vcfg.penalty.enabled()) {
        vcfg.penalty.per_row_progressive = 1U;
        vcfg.penalty.num_extra = args.s_act;
        for (uint32_t i = 0U; i < args.s_act; ++i) {
            vcfg.penalty.extra_tokens[i] = args.proposal_tokens[i];
        }
    }
    const GpuPenaltyParams pen = sanitize_pen(vcfg.penalty);

    XCAL_HIP_RETURN_IF_ERR(gpu_build_filtered_dist(
        d_target_logits, k_verify, kVocabSize, nullptr, vcfg, ws, stream));

    k_verify_accept_decide<<<dim3(1), dim3(32), 0, stream>>>(
        d_target_logits, ws.d_descs, ws.d_draft_descs, pen, args, ws.d_verify_out);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const bool draft_is_mapped = (d_draft_row_map != nullptr);
    if (args.used_suffix_copy == 0U && args.s_act > 0U && draft_is_mapped) {
        if (d_q_full_scratch == nullptr || d_draft_logits == nullptr) {
            return hipErrorInvalidValue;
        }
        k_zero_if_residual<<<dim3(256), dim3(256), 0, stream>>>(
            ws.d_verify_out, d_q_full_scratch);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        k_scatter_q65k_if_residual<<<dim3(256), dim3(256), 0, stream>>>(
            ws.d_verify_out, d_draft_logits, draft_vocab_len,
            d_draft_row_map, pen, ws.d_draft_descs, d_q_full_scratch);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    k_verify_sample_part_sums<<<dim3(kGpuSamplePartBlocks), dim3(256), 0, stream>>>(
        ws.d_verify_out, d_target_logits, ws.d_descs,
        d_draft_logits, ws.d_draft_descs, draft_is_mapped, pen, d_q_full_scratch,
        ws.d_chunk_sum_a, ws.d_chunk_sum_b, ws.d_chunk_last_a, ws.d_chunk_last_b);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_verify_sample_pick<<<dim3(1), dim3(256), 0, stream>>>(
        ws.d_verify_out, d_target_logits, ws.d_descs,
        d_draft_logits, ws.d_draft_descs, draft_is_mapped, pen, d_q_full_scratch,
        ws.d_chunk_sum_a, ws.d_chunk_sum_b, ws.d_chunk_last_a, ws.d_chunk_last_b);
    return hipGetLastError();
}

hipError_t gpu_materialize_filtered_probs_debug(const float* d_logits_row,
                                                uint32_t vocab_len,
                                                const uint32_t* d_row_map,
                                                const GpuFilteredDistDesc* d_desc,
                                                float* d_out_full_probs,
                                                hipStream_t stream,
                                                const GpuPenaltyParams& pen_in) noexcept {
    const GpuPenaltyParams pen = sanitize_pen(pen_in);
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
        d_out_full_probs, 0, static_cast<std::size_t>(kVocabSize) * sizeof(float), stream));
    k_materialize_filtered_probs<<<dim3(256), dim3(256), 0, stream>>>(
        d_logits_row, vocab_len, d_row_map, pen, d_desc, d_out_full_probs);
    return hipGetLastError();
}

hipError_t gpu_materialize_residual_probs_debug(const float* d_target_logits_row,
                                                const GpuFilteredDistDesc* d_target_desc,
                                                const float* d_draft_logits_row,
                                                uint32_t draft_vocab_len,
                                                const uint32_t* d_draft_row_map,
                                                const GpuFilteredDistDesc* d_draft_desc,
                                                bool used_suffix_copy,
                                                int32_t exclude_tok,
                                                float* d_q_full_scratch,
                                                GpuSamplerWorkspace& ws,
                                                float* d_out_resid,
                                                hipStream_t stream,
                                                const GpuPenaltyParams& pen_in) noexcept {
    const GpuPenaltyParams pen = sanitize_pen(pen_in);
    const bool draft_is_mapped = (!used_suffix_copy && d_draft_row_map != nullptr);
    if (draft_is_mapped) {
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
            d_q_full_scratch, 0, static_cast<std::size_t>(kVocabSize) * sizeof(float), stream));
        k_scatter_q65k_direct<<<dim3(256), dim3(256), 0, stream>>>(
            d_draft_logits_row, draft_vocab_len, d_draft_row_map, pen, d_draft_desc, d_q_full_scratch);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }
    k_materialize_residual_raw<<<dim3(kGpuSamplePartBlocks), dim3(256), 0, stream>>>(
        d_target_logits_row, d_target_desc, d_draft_logits_row, d_draft_desc,
        draft_is_mapped, used_suffix_copy, exclude_tok, pen, d_q_full_scratch, d_out_resid, ws.d_chunk_sum_a);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    k_normalize_resid_debug<<<dim3(256), dim3(256), 0, stream>>>(ws.d_chunk_sum_a, d_out_resid);
    return hipGetLastError();
}

}  // namespace xcal
