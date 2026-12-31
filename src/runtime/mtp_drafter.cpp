#include "xcal/mtp_drafter.hpp"
#include "src/hip/hip_utils.hpp"

#include <sys/mman.h>

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace xcal {

namespace {

using namespace hip_detail;

inline constexpr uint32_t kLogitsStatsPartBlocks = 64U;

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

hipError_t maybe_d2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream) noexcept {
    if (dst == nullptr || src == nullptr || bytes == 0U) {
        return hipSuccess;
    }
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
}

// ============================================================================
// 1. Wave32 HIP Kernels for blk.40 MTP (All Strictly ScratchSize == 0)
// ============================================================================

// Kernel 1: Fused nextn.enorm + 4-stream grouped nextn.hnorm + [e_norm | h_norm_c] concat
//   Grid: (kHcStreams = 4, n_batch), Block: 256 threads (8 floats / thread = 2048)
__global__ __launch_bounds__(256, 4) void k_mtp_enorm_hnorm_concat(
    const float* __restrict__ d_tok_embd,   // [n_batch, embd_stride]
    uint32_t embd_stride,
    const float* __restrict__ d_h_prev,     // [n_batch, 4, 2048] (if h_shift_right, b=0 uses zero)
    bool h_shift_right,
    const float* __restrict__ w_enorm,      // [2048]
    const float* __restrict__ w_hnorm,      // [4, 2048]
    float eps,
    float* __restrict__ d_out_eh_concat,    // [n_batch * 4, 4096]
    float* __restrict__ dbg_enorm,          // optional [n_batch * 4, 2048]
    float* __restrict__ dbg_hnorm,          // optional [n_batch * 4, 2048]
    const float* __restrict__ d_h_prev_row0 = nullptr) {  // optional [4, 2048] for h_shift_right && b==0
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_sq_e[8];
    __shared__ float s_sq_h[8];

    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t d0 = tid * 8U;

    const float* e_row = d_tok_embd + static_cast<std::size_t>(b) * embd_stride + d0;
    const float4 e0 = *reinterpret_cast<const float4*>(e_row);
    const float4 e1 = *reinterpret_cast<const float4*>(e_row + 4U);

    float4 h0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 h1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h_shift_right && b == 0U) {
        if (d_h_prev_row0 != nullptr) {
            const float* h_row = d_h_prev_row0 + c * kHiddenDim + d0;
            h0 = *reinterpret_cast<const float4*>(h_row);
            h1 = *reinterpret_cast<const float4*>(h_row + 4U);
        }
    } else {
        const uint32_t hb = h_shift_right ? (b - 1U) : b;
        const float* h_row =
            d_h_prev + static_cast<std::size_t>(hb) * kHcTotalWidth + c * kHiddenDim + d0;
        h0 = *reinterpret_cast<const float4*>(h_row);
        h1 = *reinterpret_cast<const float4*>(h_row + 4U);
    }

    float sq_e = (e0.x * e0.x + e0.y * e0.y) + (e0.z * e0.z + e0.w * e0.w) +
                 (e1.x * e1.x + e1.y * e1.y) + (e1.z * e1.z + e1.w * e1.w);
    float sq_h = (h0.x * h0.x + h0.y * h0.y) + (h0.z * h0.z + h0.w * h0.w) +
                 (h1.x * h1.x + h1.y * h1.y) + (h1.z * h1.z + h1.w * h1.w);
    sq_e = wave32_sum_f32(sq_e);
    sq_h = wave32_sum_f32(sq_h);
    if (lane == 0U) {
        s_sq_e[wave_id] = sq_e;
        s_sq_h[wave_id] = sq_h;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float se = (lane < 8U) ? s_sq_e[lane] : 0.0f;
        float sh = (lane < 8U) ? s_sq_h[lane] : 0.0f;
        se = subwave_sum_f32<8>(se);
        sh = subwave_sum_f32<8>(sh);
        if (lane == 0U) {
            s_sq_e[0] = rsqrtf(se * (1.0f / static_cast<float>(kHiddenDim)) + eps);
            s_sq_h[0] = rsqrtf(sh * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();

    const float inv_e = s_sq_e[0];
    const float inv_h = s_sq_h[0];

    const float4 we0 = *reinterpret_cast<const float4*>(w_enorm + d0);
    const float4 we1 = *reinterpret_cast<const float4*>(w_enorm + d0 + 4U);
    const float4 wh0 = *reinterpret_cast<const float4*>(w_hnorm + c * kHiddenDim + d0);
    const float4 wh1 = *reinterpret_cast<const float4*>(w_hnorm + c * kHiddenDim + d0 + 4U);

    const float4 en0 = make_float4((e0.x * inv_e) * we0.x, (e0.y * inv_e) * we0.y,
                                   (e0.z * inv_e) * we0.z, (e0.w * inv_e) * we0.w);
    const float4 en1 = make_float4((e1.x * inv_e) * we1.x, (e1.y * inv_e) * we1.y,
                                   (e1.z * inv_e) * we1.z, (e1.w * inv_e) * we1.w);
    const float4 hn0 = make_float4((h0.x * inv_h) * wh0.x, (h0.y * inv_h) * wh0.y,
                                   (h0.z * inv_h) * wh0.z, (h0.w * inv_h) * wh0.w);
    const float4 hn1 = make_float4((h1.x * inv_h) * wh1.x, (h1.y * inv_h) * wh1.y,
                                   (h1.z * inv_h) * wh1.z, (h1.w * inv_h) * wh1.w);

    auto round_bf16_f4 = [](float4 v) noexcept -> float4 {
        return make_float4(bf16_t::from_f32(v.x).to_f32(),
                           bf16_t::from_f32(v.y).to_f32(),
                           bf16_t::from_f32(v.z).to_f32(),
                           bf16_t::from_f32(v.w).to_f32());
    };

    const std::size_t row_idx = static_cast<std::size_t>(b) * kHcStreams + c;
    float* dst = d_out_eh_concat + row_idx * (2ULL * kHiddenDim);
    *reinterpret_cast<float4*>(dst + d0) = round_bf16_f4(en0);
    *reinterpret_cast<float4*>(dst + d0 + 4U) = round_bf16_f4(en1);
    *reinterpret_cast<float4*>(dst + kHiddenDim + d0) = round_bf16_f4(hn0);
    *reinterpret_cast<float4*>(dst + kHiddenDim + d0 + 4U) = round_bf16_f4(hn1);

    if (dbg_enorm != nullptr) {
        float* de = dbg_enorm + row_idx * kHiddenDim + d0;
        *reinterpret_cast<float4*>(de) = en0;
        *reinterpret_cast<float4*>(de + 4U) = en1;
    }
    if (dbg_hnorm != nullptr) {
        float* dh = dbg_hnorm + row_idx * kHiddenDim + d0;
        *reinterpret_cast<float4*>(dh) = hn0;
        *reinterpret_cast<float4*>(dh + 4U) = hn1;
    }
#else
    (void)d_tok_embd; (void)embd_stride; (void)d_h_prev; (void)h_shift_right;
    (void)w_enorm; (void)w_hnorm; (void)eps; (void)d_out_eh_concat;
    (void)dbg_enorm; (void)dbg_hnorm; (void)d_h_prev_row0;
#endif
}

// Kernel 2: Multi-Expert Fused BF16 Gate+Up (kTile16GateUp) + SwiGLU for GPU Hot Slots
//   Grid: (kExpertFfnDim / 8 = 64, max_gpu_experts), Block: 256 threads (8 Wave32s)
__global__ __launch_bounds__(256, 4) void k_mtp_bf16_experts_swiglu_gu(
    const bf16_t* __restrict__ d_hot_gu_base,  // [num_slots, 1024, 2048]
    const float* __restrict__ d_x_f32,         // [n_tokens, 2048]
    const MoeRoutePartition* __restrict__ d_part,
    uint32_t n_tokens,
    float* __restrict__ d_out_exp_h) {         // [kMaxUnique * n_tokens, 512]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ XCAL_SECTOR_ALIGN float s_x[kHiddenDim];

    const uint32_t m = blockIdx.y;
    if (m >= d_part->num_gpu_experts) {
        return;
    }

    const int32_t slot = d_part->gpu_vram_slots[m];
    if (slot < 0) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t j = blockIdx.x * 8U + wave_id;  // 0..511

    const uint32_t tile16 = j >> 4U;
    const uint32_t lane16 = j & 15U;
    const uint32_t gate_r = tile16 * 32U + lane16;
    const uint32_t up_r = gate_r + 16U;

    const std::size_t exp_gu_elems = 2ULL * kExpertFfnDim * kHiddenDim;
    const bf16_t* gu_exp = d_hot_gu_base + static_cast<std::size_t>(slot) * exp_gu_elems;
    const bf16_t* gr = gu_exp + static_cast<std::size_t>(gate_r) * kHiddenDim;
    const bf16_t* ur = gu_exp + static_cast<std::size_t>(up_r) * kHiddenDim;

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float wt = d_part->gpu_weights[m * n_tokens + t];
        if (wt == 0.0f) {
            continue;
        }
        const auto* src_v4 =
            reinterpret_cast<const float4*>(d_x_f32 + static_cast<std::size_t>(t) * kHiddenDim);
        auto* dst_v4 = reinterpret_cast<float4*>(s_x);
        auto round_bf16_v4 = [](float4 v) noexcept -> float4 {
            return make_float4(bf16_t::from_f32(v.x).to_f32(),
                               bf16_t::from_f32(v.y).to_f32(),
                               bf16_t::from_f32(v.z).to_f32(),
                               bf16_t::from_f32(v.w).to_f32());
        };
        dst_v4[tid] = round_bf16_v4(src_v4[tid]);
        dst_v4[tid + 256U] = round_bf16_v4(src_v4[tid + 256U]);
        __syncthreads();

        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint32_t k0 = 0; k0 < kHiddenDim; k0 += 256U) {
            const uint32_t col = k0 + lane * 8U;
            const float4 x0 = *reinterpret_cast<const float4*>(s_x + col);
            const float4 x1 = *reinterpret_cast<const float4*>(s_x + col + 4U);
            const uint4 gv = *reinterpret_cast<const uint4*>(gr + col);
            const uint4 uv = *reinterpret_cast<const uint4*>(ur + col);
            float gf[8], uf[8];
            unpack_bf16x8(gv, gf);
            unpack_bf16x8(uv, uf);

            g_acc += (gf[0] * x0.x + gf[1] * x0.y + gf[2] * x0.z + gf[3] * x0.w) +
                     (gf[4] * x1.x + gf[5] * x1.y + gf[6] * x1.z + gf[7] * x1.w);
            u_acc += (uf[0] * x0.x + uf[1] * x0.y + uf[2] * x0.z + uf[3] * x0.w) +
                     (uf[4] * x1.x + uf[5] * x1.y + uf[6] * x1.z + uf[7] * x1.w);
        }

        const float g_sum = wave32_sum_f32(g_acc);
        const float u_sum = wave32_sum_f32(u_acc);
        if (lane == 0U) {
            d_out_exp_h[(static_cast<std::size_t>(m) * n_tokens + t) * kExpertFfnDim + j] =
                bf16_t::from_f32(dev_silu(g_sum) * u_sum).to_f32();
        }
        __syncthreads();
    }
#else
    (void)d_hot_gu_base; (void)d_x_f32; (void)d_part; (void)n_tokens; (void)d_out_exp_h;
#endif
}

// Kernel 3: Multi-Expert Fused BF16 Down [2048, 512] + Weighted Accumulation
//   Grid: (kHiddenDim / 8 = 256, n_tokens), Block: 256 threads (8 Wave32s = 8 rows/WG)
__global__ __launch_bounds__(256, 4) void k_mtp_bf16_experts_down_accum(
    const bf16_t* __restrict__ d_hot_dn_base,  // [num_slots, 2048, 512]
    const float* __restrict__ d_exp_h,         // [kMaxUnique * n_tokens, 512]
    const MoeRoutePartition* __restrict__ d_part,
    uint32_t n_tokens,
    float* __restrict__ d_out_gpu_moe) {       // [n_tokens, 2048]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ XCAL_SECTOR_ALIGN float s_h[kExpertFfnDim];

    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t r = blockIdx.x * 8U + wave_id;

    const uint32_t num_gpu = d_part->num_gpu_experts;
    const std::size_t exp_dn_elems = static_cast<std::size_t>(kHiddenDim) * kExpertFfnDim;

    float total = 0.0f;
    for (uint32_t m = 0; m < num_gpu; ++m) {
        const float wt = d_part->gpu_weights[m * n_tokens + t];
        const int32_t slot = d_part->gpu_vram_slots[m];
        if (wt == 0.0f || slot < 0) {
            continue;
        }

        const float* h_src = d_exp_h + (static_cast<std::size_t>(m) * n_tokens + t) * kExpertFfnDim;
        s_h[tid] = h_src[tid];
        s_h[tid + 256U] = h_src[tid + 256U];
        __syncthreads();

        const bf16_t* dr = d_hot_dn_base + static_cast<std::size_t>(slot) * exp_dn_elems +
                           static_cast<std::size_t>(r) * kExpertFfnDim;
        const uint32_t c0 = lane * 8U;
        const uint32_t c1 = 256U + lane * 8U;

        const uint4 wv0 = *reinterpret_cast<const uint4*>(dr + c0);
        const uint4 wv1 = *reinterpret_cast<const uint4*>(dr + c1);
        float wf0[8], wf1[8];
        unpack_bf16x8(wv0, wf0);
        unpack_bf16x8(wv1, wf1);

        const float4 h00 = *reinterpret_cast<const float4*>(s_h + c0);
        const float4 h01 = *reinterpret_cast<const float4*>(s_h + c0 + 4U);
        const float4 h10 = *reinterpret_cast<const float4*>(s_h + c1);
        const float4 h11 = *reinterpret_cast<const float4*>(s_h + c1 + 4U);

        float dot = (wf0[0] * h00.x + wf0[1] * h00.y + wf0[2] * h00.z + wf0[3] * h00.w) +
                    (wf0[4] * h01.x + wf0[5] * h01.y + wf0[6] * h01.z + wf0[7] * h01.w) +
                    (wf1[0] * h10.x + wf1[1] * h10.y + wf1[2] * h10.z + wf1[3] * h10.w) +
                    (wf1[4] * h11.x + wf1[5] * h11.y + wf1[6] * h11.z + wf1[7] * h11.w);
        dot = wave32_sum_f32(dot);
        if (lane == 0U) {
            total += wt * dot;
        }
        __syncthreads();
    }

    if (lane == 0U) {
        d_out_gpu_moe[static_cast<std::size_t>(t) * kHiddenDim + r] = total;
    }
#else
    (void)d_hot_dn_base; (void)d_exp_h; (void)d_part; (void)n_tokens; (void)d_out_gpu_moe;
#endif
}

// Kernel 4A: Stage-1 Online-Softmax + Deterministic Argmax over 65K or 248K Logits
//   Grid: (kLogitsStatsPartBlocks = 64, n_rows), Block: 256 threads
__global__ __launch_bounds__(256, 4) void k_mtp_logits_stats_part(
    const float* __restrict__ d_logits,
    uint32_t vocab_len,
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
    const uint32_t stride = kLogitsStatsPartBlocks * 256U;

    float local_max = -INFINITY;
    float local_sum = 0.0f;
    int32_t local_idx = 0x7fffffff;

    for (uint32_t i = part * 256U + tid; i < vocab_len; i += stride) {
        const float v = logits[i];
        if (v > local_max) {
            local_sum = local_sum * expf(local_max - v) + 1.0f;
            local_max = v;
            local_idx = static_cast<int32_t>(i);
        } else {
            local_sum += expf(v - local_max);
            if (v == local_max && static_cast<int32_t>(i) < local_idx) {
                local_idx = static_cast<int32_t>(i);
            }
        }
    }

    float w_max = local_max;
    int32_t w_idx = local_idx;
    wave32_argmax_f32(w_max, w_idx);
    const float w_sum =
        wave32_sum_f32((local_max > -INFINITY) ? (local_sum * expf(local_max - w_max)) : 0.0f);

    if (lane == 0U) {
        s_max[wave_id] = w_max;
        s_sum[wave_id] = w_sum;
        s_idx[wave_id] = w_idx;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float m = (lane < 8U) ? s_max[lane] : -INFINITY;
        float s = (lane < 8U) ? s_sum[lane] : 0.0f;
        int32_t idx = (lane < 8U) ? s_idx[lane] : 0x7fffffff;
        float bm = m;
        int32_t bidx = idx;
        wave32_argmax_f32(bm, bidx);
        const float bs = wave32_sum_f32((m > -INFINITY) ? (s * expf(m - bm)) : 0.0f);
        if (lane == 0U) {
            const uint32_t out_off = row * kLogitsStatsPartBlocks + part;
            d_part_max[out_off] = bm;
            d_part_sum[out_off] = bs;
            d_part_idx[out_off] = static_cast<uint32_t>(bidx);
        }
    }
#else
    (void)d_logits; (void)vocab_len; (void)d_part_max; (void)d_part_sum; (void)d_part_idx;
#endif
}

// Kernel 4B: Final Reduction -> DraftHeadSummary (token_id, slot_id, max_logit, p_max)
//   Grid: (n_rows), Block: 64 threads (2 Wave32s)
__global__ __launch_bounds__(64, 4) void k_mtp_logits_stats_final(
    const float* __restrict__ d_part_max,
    const float* __restrict__ d_part_sum,
    const uint32_t* __restrict__ d_part_idx,
    const uint32_t* __restrict__ d_row_map,
    DraftHeadSummary* __restrict__ d_out_summary) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_max[2];
    __shared__ float s_sum[2];
    __shared__ int32_t s_idx[2];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const uint32_t in_off = row * kLogitsStatsPartBlocks + tid;
    const float m = d_part_max[in_off];
    const float s = d_part_sum[in_off];
    const int32_t idx = static_cast<int32_t>(d_part_idx[in_off]);

    float wm = m;
    int32_t widx = idx;
    wave32_argmax_f32(wm, widx);
    const float ws = wave32_sum_f32((m > -INFINITY) ? (s * expf(m - wm)) : 0.0f);

    if (lane == 0U) {
        s_max[wave_id] = wm;
        s_sum[wave_id] = ws;
        s_idx[wave_id] = widx;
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
        const float fs = s_sum[0] * expf(m0 - fm) + s_sum[1] * expf(m1 - fm);
        const uint32_t slot = static_cast<uint32_t>(fi);
        const uint32_t real_tok = (d_row_map != nullptr) ? d_row_map[slot] : slot;

        DraftHeadSummary res{};
        res.token_id = static_cast<int32_t>(real_tok);
        res.slot_id = slot;
        res.max_logit = fm;
        res.p_max = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
        d_out_summary[row] = res;
    }
#else
    (void)d_part_max; (void)d_part_sum; (void)d_part_idx; (void)d_row_map; (void)d_out_summary;
#endif
}

// Kernel 5: Bit-Clean Speculative KV + Raw Indexer Ring + 4D Pos + 4-Token Pool Cleaner
//   Grid: (max(kv_clear_count, pool_clear_count)), Block: 256 threads
__global__ __launch_bounds__(256, 4) void k_mtp_clear_kv_tail(
    uint32_t* __restrict__ d_k_u32,
    uint32_t* __restrict__ d_v_u32,
    uint32_t kv_words_per_tok,
    uint32_t vram_kv_cap,
    uint32_t* __restrict__ d_idx_raw_u32,
    int32_t* __restrict__ d_idx_pos_4d,
    uint32_t idx_raw_cap,
    uint32_t kv_clear_beg,
    uint32_t kv_clear_count,
    uint32_t* __restrict__ d_idx_pool_u32,
    uint32_t max_pools,
    uint32_t pool_clear_beg,
    uint32_t pool_clear_count,
    uint32_t kv_zero_limit) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kIdxWords = (kIndexerDim * sizeof(fp16_t)) / sizeof(uint32_t);    // 64

    const uint32_t item = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (item < kv_clear_count) {
        const uint32_t pos = kv_clear_beg + item;
        if (pos < kv_zero_limit && tid < kv_words_per_tok) {
            const uint32_t kv_slot = pos % vram_kv_cap;
            const std::size_t kv_off = static_cast<std::size_t>(kv_slot) * kv_words_per_tok + tid;
            d_k_u32[kv_off] = 0U;
            d_v_u32[kv_off] = 0U;
        }

        const uint32_t raw_slot = pos % idx_raw_cap;
        if (tid < kIdxWords) {
            d_idx_raw_u32[static_cast<std::size_t>(raw_slot) * kIdxWords + tid] = 0U;
        }
        if (tid < 4U && d_idx_pos_4d != nullptr) {
            d_idx_pos_4d[static_cast<std::size_t>(raw_slot) * 4U + tid] = 0;
        }
    }

    if (item < pool_clear_count && tid < kIdxWords) {
        const uint32_t p = pool_clear_beg + item;
        if (p < max_pools) {
            d_idx_pool_u32[static_cast<std::size_t>(p) * kIdxWords + tid] = 0U;
        }
    }
#else
    (void)d_k_u32; (void)d_v_u32; (void)kv_words_per_tok; (void)vram_kv_cap;
    (void)d_idx_raw_u32; (void)d_idx_pos_4d; (void)idx_raw_cap;
    (void)kv_clear_beg; (void)kv_clear_count;
    (void)d_idx_pool_u32; (void)max_pools; (void)pool_clear_beg; (void)pool_clear_count; (void)kv_zero_limit;
#endif
}

// ============================================================================
// 2. Host 5P+8E 2-Stage Lock-Free AVX2+FMA BF16 Routed MoE Engine
// ============================================================================

struct Bf16ExpertPtrPair {
    const bf16_t* gate_up = nullptr;  // [1024, 2048] BF16 (kTile16GateUp)
    const bf16_t* down = nullptr;     // [2048, 512] BF16
};

struct Bf16CpuMoEJob {
    const Bf16ExpertPtrPair* experts = nullptr;
    const float* weights = nullptr;   // [num_experts * n_tokens]
    const float* x_f32 = nullptr;     // [n_tokens, 2048]
    float* out_f32 = nullptr;         // [n_tokens, 2048]
    MtpBf16CpuWorkspace* ws = nullptr;
    CpuThreadPool* pool = nullptr;

    uint32_t num_experts = 0;
    uint32_t n_tokens = 0;
    uint32_t p1_pairs_per_tile = 32;  // 32 gate+up pairs = 64 rows = 256 KiB/tile
    uint32_t p1_tiles_per_exp = 16;   // 512 / 32 = 16
    uint32_t total_p1_tiles = 0;
    uint32_t e_lim_p1 = 0;
    uint32_t total_p2_tiles = 128;    // 2048 / 16 = 128 row blocks
    uint32_t e_lim_p2 = 120;

    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_p1{0};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_p2{0};
};

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))

XCAL_ALWAYS_INLINE __m256 load_bf16x8_f32(const bf16_t* p) noexcept {
    const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
}

XCAL_ALWAYS_INLINE __m128 hsum4_ps_avx2(__m256 a0, __m256 a1, __m256 a2, __m256 a3) noexcept {
    const __m256 t0 = _mm256_hadd_ps(a0, a1);
    const __m256 t1 = _mm256_hadd_ps(a2, a3);
    const __m256 t2 = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

void bf16_gu_tile_compute(const bf16_t* gu,
                          const float* x_f32,
                          const float* exp_weights,
                          uint32_t n_tokens,
                          uint32_t c_start,
                          uint32_t c_end,
                          float* h_exp_base) noexcept {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        if (exp_weights[t] == 0.0f) {
            continue;
        }
        const float* xt = x_f32 + static_cast<std::size_t>(t) * kHiddenDim;
        float* ht = h_exp_base + static_cast<std::size_t>(t) * kExpertFfnDim;

        for (uint32_t c0 = c_start; c0 < c_end; c0 += 4U) {
            const uint32_t tile16 = c0 / kGateUpTileRows;
            const uint32_t lane16 = c0 % kGateUpTileRows;
            const uint32_t gr0_idx = tile16 * (2U * kGateUpTileRows) + lane16;
            const uint32_t ur0_idx = gr0_idx + kGateUpTileRows;

            const bf16_t* gr0 = gu + static_cast<std::size_t>(gr0_idx + 0U) * kHiddenDim;
            const bf16_t* gr1 = gu + static_cast<std::size_t>(gr0_idx + 1U) * kHiddenDim;
            const bf16_t* gr2 = gu + static_cast<std::size_t>(gr0_idx + 2U) * kHiddenDim;
            const bf16_t* gr3 = gu + static_cast<std::size_t>(gr0_idx + 3U) * kHiddenDim;
            const bf16_t* ur0 = gu + static_cast<std::size_t>(ur0_idx + 0U) * kHiddenDim;
            const bf16_t* ur1 = gu + static_cast<std::size_t>(ur0_idx + 1U) * kHiddenDim;
            const bf16_t* ur2 = gu + static_cast<std::size_t>(ur0_idx + 2U) * kHiddenDim;
            const bf16_t* ur3 = gu + static_cast<std::size_t>(ur0_idx + 3U) * kHiddenDim;

            __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
            __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
            __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
            __m256 u2 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();

            for (uint32_t col = 0; col < kHiddenDim; col += 8U) {
                const __m256 xv = _mm256_loadu_ps(xt + col);
                g0 = _mm256_fmadd_ps(load_bf16x8_f32(gr0 + col), xv, g0);
                g1 = _mm256_fmadd_ps(load_bf16x8_f32(gr1 + col), xv, g1);
                g2 = _mm256_fmadd_ps(load_bf16x8_f32(gr2 + col), xv, g2);
                g3 = _mm256_fmadd_ps(load_bf16x8_f32(gr3 + col), xv, g3);
                u0 = _mm256_fmadd_ps(load_bf16x8_f32(ur0 + col), xv, u0);
                u1 = _mm256_fmadd_ps(load_bf16x8_f32(ur1 + col), xv, u1);
                u2 = _mm256_fmadd_ps(load_bf16x8_f32(ur2 + col), xv, u2);
                u3 = _mm256_fmadd_ps(load_bf16x8_f32(ur3 + col), xv, u3);
            }

            alignas(16) float gv[4], uv[4];
            _mm_store_ps(gv, hsum4_ps_avx2(g0, g1, g2, g3));
            _mm_store_ps(uv, hsum4_ps_avx2(u0, u1, u2, u3));
            for (uint32_t j = 0; j < 4U; ++j) {
                const float g = gv[j];
                ht[c0 + j] = bf16_t::from_f32((g / (1.0f + std::exp(-g))) * uv[j]).to_f32();
            }
        }
    }
}

void bf16_dn_rowblock_compute(const Bf16CpuMoEJob& job, uint32_t rb, bool spin_wait) noexcept {
    const uint32_t r_start = rb * 16U;
    __m256 out_acc0[kMaxVerifyTokens];
    __m256 out_acc1[kMaxVerifyTokens];
    for (uint32_t t = 0; t < job.n_tokens; ++t) {
        out_acc0[t] = _mm256_setzero_ps();
        out_acc1[t] = _mm256_setzero_ps();
    }

    for (uint32_t m = 0; m < job.num_experts; ++m) {
        if (spin_wait) {
            while (job.ws->exp_sync[m].h_ready.load(std::memory_order_acquire) == 0U) {
                _mm_pause();
            }
        }
        const bf16_t* dn = job.experts[m].down;
        const float* h_exp_base =
            job.ws->h_fp32.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;

        for (uint32_t t = 0; t < job.n_tokens; ++t) {
            const float wt = job.weights[m * job.n_tokens + t];
            if (wt == 0.0f) {
                continue;
            }
            const float* ht = h_exp_base + static_cast<std::size_t>(t) * kExpertFfnDim;
            alignas(32) float row_dots[16];

            for (uint32_t q = 0; q < 16U; q += 4U) {
                const uint32_t r0 = r_start + q;
                const bf16_t* dr0 = dn + static_cast<std::size_t>(r0 + 0U) * kExpertFfnDim;
                const bf16_t* dr1 = dn + static_cast<std::size_t>(r0 + 1U) * kExpertFfnDim;
                const bf16_t* dr2 = dn + static_cast<std::size_t>(r0 + 2U) * kExpertFfnDim;
                const bf16_t* dr3 = dn + static_cast<std::size_t>(r0 + 3U) * kExpertFfnDim;

                __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
                __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
                for (uint32_t col = 0; col < kExpertFfnDim; col += 8U) {
                    const __m256 hv = _mm256_loadu_ps(ht + col);
                    d0 = _mm256_fmadd_ps(load_bf16x8_f32(dr0 + col), hv, d0);
                    d1 = _mm256_fmadd_ps(load_bf16x8_f32(dr1 + col), hv, d1);
                    d2 = _mm256_fmadd_ps(load_bf16x8_f32(dr2 + col), hv, d2);
                    d3 = _mm256_fmadd_ps(load_bf16x8_f32(dr3 + col), hv, d3);
                }
                _mm_store_ps(row_dots + q, hsum4_ps_avx2(d0, d1, d2, d3));
            }

            const __m256 wv = _mm256_set1_ps(wt);
            out_acc0[t] = _mm256_fmadd_ps(_mm256_load_ps(row_dots), wv, out_acc0[t]);
            out_acc1[t] = _mm256_fmadd_ps(_mm256_load_ps(row_dots + 8U), wv, out_acc1[t]);
        }
    }

    for (uint32_t t = 0; t < job.n_tokens; ++t) {
        float* dst = job.out_f32 + static_cast<std::size_t>(t) * kHiddenDim + r_start;
        _mm256_storeu_ps(dst, out_acc0[t]);
        _mm256_storeu_ps(dst + 8U, out_acc1[t]);
    }
}

void bf16_moe_two_stage_worker(uint32_t worker_idx, bool is_p_core, void* raw_ctx) noexcept {
    auto& job = *static_cast<Bf16CpuMoEJob*>(raw_ctx);
    uint64_t tiles_done = 0;

    while (true) {
        if (!is_p_core && job.next_p1.load(std::memory_order_relaxed) >= job.e_lim_p1) {
            break;
        }
        const uint32_t tile = job.next_p1.fetch_add(1, std::memory_order_relaxed);
        if (tile >= job.total_p1_tiles) {
            break;
        }
        ++tiles_done;

        const uint32_t m = tile / job.p1_tiles_per_exp;
        const uint32_t sub = tile % job.p1_tiles_per_exp;
        const uint32_t c_start = sub * job.p1_pairs_per_tile;
        const uint32_t c_end = c_start + job.p1_pairs_per_tile;
        float* h_exp_base =
            job.ws->h_fp32.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;

        bf16_gu_tile_compute(job.experts[m].gate_up, job.x_f32,
                             job.weights + m * job.n_tokens,
                             job.n_tokens, c_start, c_end, h_exp_base);

        if (job.ws->exp_sync[m].p1_rem.fetch_sub(1, std::memory_order_acq_rel) == 1U) {
            job.ws->exp_sync[m].h_ready.store(1U, std::memory_order_release);
        }
    }

    while (true) {
        if (!is_p_core && job.next_p2.load(std::memory_order_relaxed) >= job.e_lim_p2) {
            break;
        }
        const uint32_t rb = job.next_p2.fetch_add(1, std::memory_order_relaxed);
        if (rb >= job.total_p2_tiles) {
            break;
        }
        ++tiles_done;
        bf16_dn_rowblock_compute(job, rb, /*spin_wait=*/true);
    }

    if (job.pool != nullptr) {
        job.pool->record_worker_tiles(worker_idx, tiles_done);
    }
}

#endif  // x86_64 host

void run_cpu_bf16_moe_pool(const Bf16ExpertPtrPair* experts,
                           const float* weights,
                           uint32_t num_experts,
                           const float* x_f32,
                           uint32_t n_tokens,
                           float* out_f32,
                           MtpBf16CpuWorkspace& ws,
                           CpuThreadPool* pool) noexcept {
    if (n_tokens == 0U || num_experts == 0U) {
        if (n_tokens > 0U) {
            std::memset(out_f32, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float));
        }
        return;
    }

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
    const std::size_t x_elems = static_cast<std::size_t>(n_tokens) * kHiddenDim;
    for (std::size_t i = 0; i < x_elems; ++i) {
        ws.x_bf16_f32[i] = bf16_t::from_f32(x_f32[i]).to_f32();
    }

    Bf16CpuMoEJob job{};
    job.experts = experts;
    job.weights = weights;
    job.x_f32 = ws.x_bf16_f32.data();
    job.out_f32 = out_f32;
    job.ws = &ws;
    job.pool = pool;
    job.num_experts = num_experts;
    job.n_tokens = n_tokens;
    job.p1_pairs_per_tile = (num_experts <= 4U) ? 16U : 32U;
    job.p1_tiles_per_exp = kExpertFfnDim / job.p1_pairs_per_tile;
    job.total_p1_tiles = num_experts * job.p1_tiles_per_exp;
    job.e_lim_p1 = (job.total_p1_tiles > 20U) ? (job.total_p1_tiles - 12U) : job.total_p1_tiles;
    job.total_p2_tiles = kHiddenDim / 16U;
    job.e_lim_p2 = 116U;

    for (uint32_t m = 0; m < num_experts; ++m) {
        ws.exp_sync[m].p1_rem.store(job.p1_tiles_per_exp, std::memory_order_relaxed);
        ws.exp_sync[m].h_ready.store(0U, std::memory_order_relaxed);
    }

    if (pool != nullptr && pool->is_running()) {
        pool->run_custom_with_caller(&bf16_moe_two_stage_worker, &job);
    } else {
        for (uint32_t m = 0; m < num_experts; ++m) {
            float* h_exp = ws.h_fp32.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;
            bf16_gu_tile_compute(experts[m].gate_up, job.x_f32, weights + m * n_tokens,
                                 n_tokens, 0U, kExpertFfnDim, h_exp);
        }
        for (uint32_t rb = 0; rb < job.total_p2_tiles; ++rb) {
            bf16_dn_rowblock_compute(job, rb, /*spin_wait=*/false);
        }
    }
#else
    (void)experts; (void)weights; (void)x_f32; (void)out_f32; (void)ws; (void)pool;
#endif
}

// ============================================================================
// 3. Deterministic SplitMix64 RNG & Filtered Target/Proposal Distributions
// ============================================================================

double next_uniform01(uint64_t* state) noexcept {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31U);
    // 53-bit IEEE double mantissa in [0, 1)
    return static_cast<double>(z >> 11U) * (1.0 / 9007199254740992.0);
}

// Builds normalized probability distribution over `full_probs[0..kVocabSize-1]` from either
// dense `[kVocabSize]` logits or mapped `65K` `[n_logits]` logits (`row_map[0..n_logits-1]`).
float apply_host_penalties(float logit,
                           uint32_t tok,
                           const MtpSamplingParams& params,
                           const uint16_t* h_counts,
                           const int32_t* extra_toks,
                           uint32_t n_extra) noexcept {
    if (h_counts == nullptr || !params.has_penalties()) {
        return logit;
    }
    uint32_t cnt = (tok < kVocabSize) ? static_cast<uint32_t>(h_counts[tok]) : 0U;
    for (uint32_t e = 0U; e < n_extra; ++e) {
        if (static_cast<uint32_t>(extra_toks[e]) == tok) {
            ++cnt;
        }
    }
    if (cnt == 0U) {
        return logit;
    }
    float l = logit;
    if (params.repeat_penalty != 1.0f && params.repeat_penalty > 0.0f) {
        l = (l > 0.0f) ? (l / params.repeat_penalty) : (l * params.repeat_penalty);
    }
    l -= params.presence_penalty;
    l -= params.frequency_penalty * static_cast<float>(cnt);
    return l;
}

void build_filtered_distribution(const float* logits,
                                 uint32_t n_logits,
                                 const uint32_t* row_map,
                                 const MtpSamplingParams& params,
                                 std::vector<float>* out_full_probs,
                                 float* out_p_max_raw = nullptr,
                                 float* out_p_max_temp = nullptr,
                                 const uint16_t* h_counts = nullptr,
                                 const int32_t* extra_toks = nullptr,
                                 uint32_t n_extra = 0U) {
    out_full_probs->assign(kVocabSize, 0.0f);
    if (n_logits == 0U) {
        return;
    }

    const bool use_pen = (h_counts != nullptr && params.has_penalties());
    auto logit_at = [&](uint32_t i) noexcept -> float {
        const float raw = logits[i];
        if (!use_pen) return raw;
        const uint32_t tok = (row_map != nullptr) ? row_map[i] : i;
        return apply_host_penalties(raw, tok, params, h_counts, extra_toks, n_extra);
    };

    float max_l = -std::numeric_limits<float>::infinity();
    uint32_t best_i = 0U;
    for (uint32_t i = 0; i < n_logits; ++i) {
        const float lv = logit_at(i);
        if (lv > max_l) {
            max_l = lv;
            best_i = i;
        }
    }

    if (out_p_max_raw != nullptr) {
        double raw_sum = 0.0;
        for (uint32_t i = 0; i < n_logits; ++i) {
            raw_sum += std::exp(static_cast<double>(logit_at(i) - max_l));
        }
        *out_p_max_raw = (raw_sum > 0.0) ? static_cast<float>(1.0 / raw_sum) : 0.0f;
    }

    if (params.temperature <= 0.0f) {
        const uint32_t tok = (row_map != nullptr) ? row_map[best_i] : best_i;
        (*out_full_probs)[tok] = 1.0f;
        return;
    }

    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    const bool need_sort = (params.top_k > 0U && params.top_k < n_logits) ||
                           (params.top_p > 0.0f && params.top_p < 1.0f);

    if (!need_sort && params.min_p <= 0.0f) {
        double sum = 0.0;
        for (uint32_t i = 0; i < n_logits; ++i) {
            const double w = std::exp(static_cast<double>(logit_at(i) - max_l) * inv_t);
            const uint32_t tok = (row_map != nullptr) ? row_map[i] : i;
            (*out_full_probs)[tok] = static_cast<float>(w);
            sum += w;
        }
        const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        if (out_p_max_temp != nullptr) {
            *out_p_max_temp = inv_s;
        }
        for (uint32_t i = 0; i < n_logits; ++i) {
            const uint32_t tok = (row_map != nullptr) ? row_map[i] : i;
            (*out_full_probs)[tok] *= inv_s;
        }
        return;
    }

    struct Cand {
        uint32_t tok;
        float prob;
    };
    std::vector<Cand> cands(n_logits);
    double sum = 0.0;
    for (uint32_t i = 0; i < n_logits; ++i) {
        const double w = std::exp(static_cast<double>(logit_at(i) - max_l) * inv_t);
        cands[i] = Cand{(row_map != nullptr) ? row_map[i] : i, static_cast<float>(w)};
        sum += w;
    }
    const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    if (out_p_max_temp != nullptr) {
        *out_p_max_temp = inv_s;
    }
    float p_top1 = 0.0f;
    for (auto& c : cands) {
        c.prob *= inv_s;
        p_top1 = std::max(p_top1, c.prob);
    }

    if (params.min_p > 0.0f) {
        const float floor_p = params.min_p * p_top1;
        cands.erase(std::remove_if(cands.begin(), cands.end(),
                                   [floor_p](const Cand& c) { return c.prob < floor_p; }),
                    cands.end());
    }

    if (need_sort && cands.size() > 1U) {
        const uint32_t k_lim = (params.top_k > 0U && params.top_k < cands.size())
                                   ? params.top_k
                                   : static_cast<uint32_t>(cands.size());
        auto cmp = [](const Cand& a, const Cand& b) {
            return (a.prob > b.prob) || (a.prob == b.prob && a.tok < b.tok);
        };
        if (k_lim < cands.size()) {
            std::partial_sort(cands.begin(), cands.begin() + k_lim, cands.end(), cmp);
            cands.resize(k_lim);
        } else {
            std::sort(cands.begin(), cands.end(), cmp);
        }

        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            double renorm = 0.0;
            for (const auto& c : cands) renorm += c.prob;
            const double target_cum = static_cast<double>(params.top_p) * renorm;
            double cum = 0.0;
            std::size_t keep = 0;
            for (; keep < cands.size(); ++keep) {
                cum += cands[keep].prob;
                if (cum >= target_cum) {
                    ++keep;
                    break;
                }
            }
            cands.resize(std::max<std::size_t>(1U, keep));
        }
    }

    double kept_sum = 0.0;
    for (const auto& c : cands) kept_sum += c.prob;
    const float inv_kept = (kept_sum > 0.0) ? static_cast<float>(1.0 / kept_sum) : 0.0f;
    for (const auto& c : cands) {
        (*out_full_probs)[c.tok] = c.prob * inv_kept;
    }
}

int32_t sample_categorical_u(const float* probs, uint32_t n, double u) noexcept {
    double cum = 0.0;
    int32_t last_nonzero = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float p = probs[i];
        if (p > 0.0f) {
            last_nonzero = static_cast<int32_t>(i);
            cum += static_cast<double>(p);
            if (u < cum) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_nonzero;
}

int32_t sample_categorical(const float* probs, uint32_t n, uint64_t* rng) noexcept {
    return sample_categorical_u(probs, n, next_uniform01(rng));
}

uint64_t hash_4gram(int32_t t0, int32_t t1, int32_t t2, int32_t t3) noexcept {
    uint64_t h = static_cast<uint32_t>(t0) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint32_t>(t1) * 0xBF58476D1CE4E5B9ULL;
    h = (h << 13U) | (h >> 51U);
    h ^= static_cast<uint32_t>(t2) * 0x94D049BB133111EBULL;
    h = (h << 17U) | (h >> 47U);
    h ^= static_cast<uint32_t>(t3) * 0xD6E8FEB86659FD93ULL;
    return h ^ (h >> 32U);
}

}  // namespace

// ============================================================================
// 4. MtpDrafter Lifecycle, THP Staging, Weight Upload & KV Rollback
// ============================================================================

MtpDrafter::~MtpDrafter() {
    release();
}

const bf16_t* MtpDrafter::cpu_expert_gu_bf16(uint32_t expert_id) const noexcept {
    if (thp_experts_base_ != nullptr) {
        return reinterpret_cast<const bf16_t*>(
            thp_experts_base_ + static_cast<std::size_t>(expert_id) * kMtpExpertBf16StrideBytes);
    }
    return pack_->mtp_expert_gate_up_bf16(expert_id);
}

const bf16_t* MtpDrafter::cpu_expert_dn_bf16(uint32_t expert_id) const noexcept {
    if (thp_experts_base_ != nullptr) {
        return reinterpret_cast<const bf16_t*>(
            thp_experts_base_ + static_cast<std::size_t>(expert_id) * kMtpExpertBf16StrideBytes +
            kMtpExpertBf16GateUpBytes);
    }
    return pack_->mtp_expert_down_bf16(expert_id);
}

void MtpDrafter::release() noexcept {
    if (lfu_dma_pending_ && ev_lfu_sdma_ != nullptr) {
        (void)hipEventSynchronize(ev_lfu_sdma_);
        lfu_dma_pending_ = false;
        lfu_compute_acquire_pending_ = true;
    }
    if (ev_lfu_sdma_ != nullptr) {
        (void)hipEventDestroy(ev_lfu_sdma_);
        ev_lfu_sdma_ = nullptr;
    }
    if (stream_lfu_sdma_ != nullptr) {
        (void)hipStreamDestroy(stream_lfu_sdma_);
        stream_lfu_sdma_ = nullptr;
    }
    if (ev_part_ready_ != nullptr) {
        (void)hipEventDestroy(ev_part_ready_);
        ev_part_ready_ = nullptr;
    }
    if (tok_embd_h2d_event_ != nullptr) {
        (void)hipEventDestroy(tok_embd_h2d_event_);
        tok_embd_h2d_event_ = nullptr;
    }
    if (thp_raw_map_ != nullptr && thp_raw_map_ != MAP_FAILED && thp_raw_bytes_ > 0U) {
        (void)::munmap(thp_raw_map_, thp_raw_bytes_);
    }
    thp_raw_map_ = nullptr;
    thp_raw_bytes_ = 0;
    thp_experts_base_ = nullptr;

    pinned_arena_.release();
    vram_arena_.release();

    initialized_ = false;
    pack_ = nullptr;
    host_embd_ = nullptr;
    cpu_pool_ = nullptr;
    ext_state_mgr_ = nullptr;

    qsa_w_ = QsaLayerWeightsGpu{};
    nextn_w_ = MtpNextnWeightsGpu{};
    d_output_w_ = Q8_0SView{};
    d_draft_vocab_65k_ = nullptr;
    h_draft_vocab_65k_ = nullptr;

    d_hot_gu_bf16_ = nullptr;
    d_hot_dn_bf16_ = nullptr;
    d_vram_slot_map_ = nullptr;
    active_gpu_slots_ = 0;
    h_vram_slot_map_.fill(-1);
    slot_to_expert_.fill(-1);
    lfu_freq_ema_.fill(0U);
    lfu_step_clock_ = 0;
    d_lfu_coherence_word_ = nullptr;
    lfu_coherence_seq_ = 0;
    lfu_coherence_acquire_count_ = 0;
    lfu_dma_pending_ = false;
    lfu_compute_acquire_pending_ = false;

    kv_cache_ = QsaKvCacheView{};
    qsa_ws_ = QsaDecodeWorkspaceGpu{};

    d_tok_embd_buf_ = nullptr;
    d_h_prev_buf_ = nullptr;
    d_eh_concat_buf_ = nullptr;
    d_res_hc_batch_ = nullptr;
    d_chain_h_pingpong_[0] = nullptr;
    d_chain_h_pingpong_[1] = nullptr;
    d_result_norm_buf_ = nullptr;
    d_logits_buf_ = nullptr;
    d_exp_h_f32_ = nullptr;
    d_part_max_ = nullptr;
    d_part_sum_ = nullptr;
    d_part_idx_ = nullptr;
    d_vram_part_ = nullptr;
    d_vram_summary_ = nullptr;
    gpu_sampler_ws_ = GpuSamplerWorkspace{};

    h_pinned_part_ = nullptr;
    h_pinned_summary_ = nullptr;
    h_pinned_draft_res_ = nullptr;
    h_pinned_verify_res_ = nullptr;
    h_pinned_descs_ = nullptr;
    draft_step_on_gpu_.fill(false);
    h_token_counts_.clear();
    penalty_counts_ready_ = false;
    h_pinned_tok_embd_ = nullptr;
    h_pinned_cpu_x_ = nullptr;
    h_pinned_cpu_out_ = nullptr;
    h_pinned_draft_logits_ = nullptr;
    pinned_draft_logits_cap_ = 0;

    cpu_bf16_ws_.reset();
    cpu_q8_ws_.reset();

    mtp_true_kv_len_ = 0;
    mtp_spec_kv_len_ = 0;
    rope_pos_delta_ = 0;
    catchup_queue_.clear();
    has_unflushed_suffix_anchor_ = false;
    token_history_.clear();
    suffix_ht_.clear();
    telemetry_ = MtpTelemetry{};
}

bool MtpDrafter::init(const PackLoader& pack,
                      const HostEmbdPle& host_embd,
                      CpuThreadPool* cpu_pool,
                      const MtpDrafterConfig& cfg,
                      StateManager* ext_state_mgr,
                      const Q8_0SView* ext_d_output_weight,
                      const uint32_t* ext_d_draft_vocab_65k,
                      std::string* err_out,
                      const QsaLayerWeightsGpu* ext_qsa_w,
                      const MtpNextnWeightsGpu* ext_nextn_w,
                      fp16_t* ext_d_idx_k_raw,
                      int32_t* ext_d_idx_pos_4d,
                      uint32_t ext_idx_raw_cap) {
    release();
    if (!pack.is_open() || !host_embd.is_initialized()) {
        return set_err(err_out, "MtpDrafter::init requires open PackLoader and HostEmbdPle");
    }
    if (cfg.num_gpu_expert_slots > kNumExperts || cfg.max_draft_steps > kMaxDraftSteps) {
        return set_err(err_out, "Invalid MtpDrafterConfig slot or draft step bounds");
    }
    if (ext_state_mgr != nullptr &&
        (!ext_state_mgr->is_initialized() || !ext_state_mgr->config().include_mtp_layer)) {
        return set_err(err_out, "External StateManager must be initialized with include_mtp_layer");
    }

    cfg_ = cfg;
    cfg_.max_batch_tokens = std::clamp<uint32_t>(cfg_.max_batch_tokens, kMaxVerifyTokens + 4U, 64U);
    if (ext_state_mgr != nullptr) {
        cfg_.max_seq_len = ext_state_mgr->max_seq_len();
        cfg_.vram_kv_window = ext_state_mgr->vram_kv_window();
    }
    if (cfg_.max_seq_len == 0U || cfg_.vram_kv_window == 0U) {
        return set_err(err_out, "Invalid max_seq_len / vram_kv_window in MtpDrafter::init");
    }

    pack_ = &pack;
    host_embd_ = &host_embd;
    cpu_pool_ = cpu_pool;
    ext_state_mgr_ = ext_state_mgr;
    h_draft_vocab_65k_ = pack.draft_vocab_65k();
    if (h_draft_vocab_65k_ == nullptr) {
        return set_err(err_out, "PackLoader missing draft_vocab_65k table");
    }

    // 1. Optional 2 MiB-aligned THP anonymous staging for 1,536 MiB BF16 experts_mtp.xcal
    //    Explicitly uses MAP_PRIVATE|MAP_ANONYMOUS + MADV_HUGEPAGE so static 2 MiB MAP_HUGETLB
    //    pages (16,320/16,500 used by TrunkExpertArena) are NEVER touched!
    if (cfg_.stage_cpu_experts_thp && !pack.mtp_experts_are_q8() &&
        cfg_.num_gpu_expert_slots < kNumExperts) {
        const std::size_t mtp_bytes = static_cast<std::size_t>(kNumExperts) * kMtpExpertBf16StrideBytes;
        const std::size_t over_bytes = align_up(mtp_bytes, kHugePage2MiB) + kHugePage2MiB;
        void* raw = ::mmap(nullptr, over_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            return set_err(err_out, "Failed to mmap THP buffer for experts_mtp.xcal");
        }
        thp_raw_map_ = raw;
        thp_raw_bytes_ = over_bytes;
        const std::uintptr_t aligned_addr =
            (reinterpret_cast<std::uintptr_t>(raw) + kHugePage2MiB - 1ULL) & ~(kHugePage2MiB - 1ULL);
        thp_experts_base_ = reinterpret_cast<uint8_t*>(aligned_addr);
        (void)::madvise(thp_experts_base_, mtp_bytes, MADV_HUGEPAGE);

        const uint8_t* src_base = pack.file_base(PackFileKind::kExpertsMtp);
        if (src_base == nullptr) {
            release();
            return set_err(err_out, "PackLoader missing experts_mtp.xcal base");
        }

        struct CopyCtx {
            uint8_t* dst;
            const uint8_t* src;
            std::size_t total;
        } cctx{thp_experts_base_, src_base, mtp_bytes};
        static constexpr std::size_t kCopyChunk = 32ULL * 1024 * 1024;
        const uint32_t n_chunks = static_cast<uint32_t>((mtp_bytes + kCopyChunk - 1ULL) / kCopyChunk);

        if (cpu_pool_ != nullptr && cpu_pool_->is_running()) {
            cpu_pool_->run_tiles(
                [](uint32_t idx, uint32_t, bool, void* p) noexcept {
                    auto* c = static_cast<CopyCtx*>(p);
                    const std::size_t off = static_cast<std::size_t>(idx) * kCopyChunk;
                    if (off >= c->total) return;
                    const std::size_t len = std::min(kCopyChunk, c->total - off);
                    std::memcpy(c->dst + off, c->src + off, len);
                    (void)::madvise(const_cast<uint8_t*>(c->src + off), len, MADV_DONTNEED);
                },
                &cctx, n_chunks);
        } else {
            std::memcpy(thp_experts_base_, src_base, mtp_bytes);
            (void)::madvise(const_cast<uint8_t*>(src_base), mtp_bytes, MADV_DONTNEED);
        }
    }

    // 2. Compute deterministic VRAM arena budget
    const uint32_t max_b = cfg_.max_batch_tokens;
    const uint32_t max_pools = (cfg_.max_seq_len + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    const uint32_t ext_raw_ring_cap = std::max<uint32_t>(64U, 2U * max_b);
    const bool use_ext_dense = (ext_qsa_w != nullptr && ext_nextn_w != nullptr);
    const bool use_ext_idx_raw =
        (ext_state_mgr_ != nullptr && ext_d_idx_k_raw != nullptr &&
         ext_d_idx_pos_4d != nullptr && ext_idx_raw_cap >= ext_raw_ring_cap);

    std::size_t vram_bytes = use_ext_dense ? 0ULL : (128ULL * 1024 * 1024);  // Zero-dup when reusing Engine dense_gpu!
    if (ext_d_output_weight == nullptr) {
        vram_bytes += 520ULL * 1024 * 1024;         // Self-uploaded output.weight (515.3 MiB)
    }
    if (ext_d_draft_vocab_65k == nullptr) {
        vram_bytes += align_up(kDraftVocab65KSize * sizeof(uint32_t), 256);
    }
    if (ext_state_mgr_ == nullptr) {
        vram_bytes += QsaKvCacheView::required_vram_bytes(cfg_.max_seq_len, cfg_.vram_kv_window, 0U, cfg_.kv_precision);
    } else if (!use_ext_idx_raw) {
        vram_bytes += align_up(static_cast<std::size_t>(ext_raw_ring_cap) * kIndexerDim * sizeof(fp16_t), 256) +
                      align_up(static_cast<std::size_t>(ext_raw_ring_cap) * 4ULL * sizeof(int32_t), 256);
    }
    if (cfg_.num_gpu_expert_slots > 0U) {
        vram_bytes += static_cast<std::size_t>(cfg_.num_gpu_expert_slots) * kMtpExpertBf16StrideBytes + 4096U;
    }
    vram_bytes += align_up(kNumExperts * sizeof(int16_t), 256);
    vram_bytes += QsaDecodeWorkspaceGpu::required_bytes(max_b, max_pools);
    vram_bytes += align_up(static_cast<std::size_t>(max_b) * kHiddenDim * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(max_b) * kHcTotalWidth * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(max_b) * kHcStreams * (2ULL * kHiddenDim) * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(max_b) * kHcTotalWidth * sizeof(float), 256) +
                  2ULL * align_up(kHcTotalWidth * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kHiddenDim * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kVocabSize * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(MoeRoutePartition::kMaxUnique) * kMaxVerifyTokens * kExpertFfnDim * sizeof(float), 256) +
                  align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kLogitsStatsPartBlocks * (2ULL * sizeof(float) + sizeof(uint32_t)), 256) +
                  (2ULL * 1024 * 1024);

    if (!vram_arena_.init(vram_bytes, VramAllocMode::kDeviceFast, cfg_.vram_safety_margin_bytes)) {
        release();
        return set_err(err_out, "Failed to allocate VRAM arena for MtpDrafter");
    }

    auto up_span = [&](const void* src, std::size_t nbytes) -> void* {
        if (src == nullptr) return nullptr;
        void* dst = vram_arena_.suballoc(nbytes);
        if (dst == nullptr || hipMemcpy(dst, src, nbytes, hipMemcpyHostToDevice) != hipSuccess) {
            return nullptr;
        }
        return dst;
    };

    // 3. Bind external zero-copy blk.40 dense weights (128 MiB saved!) or upload standalone
    if (use_ext_dense) {
        qsa_w_ = *ext_qsa_w;
        nextn_w_ = *ext_nextn_w;
        if (!qsa_w_.attn.w_q_gate_bf16 || !qsa_w_.attn.w_k_bf16 || !qsa_w_.attn.w_v_bf16 ||
            !qsa_w_.attn.w_out_bf16 || !qsa_w_.w_ffn_gate_inp_bf16 ||
            !nextn_w_.w_enorm_f32 || !nextn_w_.w_hnorm_f32 || !nextn_w_.w_eh_proj_bf16 ||
            !nextn_w_.hc_head.w_norm_f32) {
            release();
            return set_err(err_out, "External blk.40 dense weight view contains null pointers");
        }
    } else {
        if (!upload_qsa_layer_weights(vram_arena_, pack, kMtpLayerIdx, &qsa_w_)) {
            release();
            return set_err(err_out, "upload_qsa_layer_weights(blk.40) failed");
        }

        const auto* td_en = pack.find_tensor("blk.40.nextn.enorm.weight");
        const auto* td_hn = pack.find_tensor("blk.40.nextn.hnorm.weight");
        const auto* td_eh = pack.find_tensor("blk.40.nextn.eh_proj.weight");
        const auto* td_hcn = pack.find_tensor("blk.40.nextn.hc_head_norm.weight");
        const auto* td_hcd = pack.find_tensor("blk.40.nextn.hc_head_down.weight");
        const auto* td_hcu = pack.find_tensor("blk.40.nextn.hc_head_up.weight");
        if (!td_en || !td_hn || !td_eh || !td_hcn || !td_hcd || !td_hcu) {
            release();
            return set_err(err_out, "Missing blk.40.nextn.* tensor(s) in pack");
        }

        nextn_w_.w_enorm_f32 = static_cast<const float*>(
            up_span(pack.tensor_f32_ptr(*td_en), kHiddenDim * sizeof(float)));
        nextn_w_.w_hnorm_f32 = static_cast<const float*>(
            up_span(pack.tensor_f32_ptr(*td_hn), kHcTotalWidth * sizeof(float)));
        nextn_w_.w_eh_proj_bf16 = static_cast<const bf16_t*>(
            up_span(pack.tensor_bf16_ptr(*td_eh), 2ULL * kHiddenDim * kHiddenDim * sizeof(bf16_t)));

        nextn_w_.hc_head.w_norm_f32 = static_cast<const float*>(
            up_span(pack.tensor_f32_ptr(*td_hcn), kHcTotalWidth * sizeof(float)));
        nextn_w_.hc_head.down_is_bf16 = true;
        nextn_w_.hc_head.w_down_inject_bf16 = static_cast<const bf16_t*>(
            up_span(pack.tensor_bf16_ptr(*td_hcd),
                    static_cast<std::size_t>(kHcLowRank) * kHcTotalWidth * sizeof(bf16_t)));
        nextn_w_.hc_head.up_is_q8 = false;
        nextn_w_.hc_head.w_up_bf16 = static_cast<const bf16_t*>(
            up_span(pack.tensor_bf16_ptr(*td_hcu),
                    static_cast<std::size_t>(kHcTotalWidth) * kHcLowRank * sizeof(bf16_t)));
        nextn_w_.hc_head.has_inject = false;

        if (!nextn_w_.w_enorm_f32 || !nextn_w_.w_hnorm_f32 || !nextn_w_.w_eh_proj_bf16 ||
            !nextn_w_.hc_head.w_norm_f32 || !nextn_w_.hc_head.w_down_inject_bf16 ||
            !nextn_w_.hc_head.w_up_bf16) {
            release();
            return set_err(err_out, "Failed to upload blk.40.nextn.* weights to VRAM");
        }
    }

    // 4. Bind or upload shared output.weight & draft_vocab_65k[65536]
    if (ext_d_output_weight != nullptr) {
        d_output_w_ = *ext_d_output_weight;
    } else {
        const auto* td_out = pack.find_tensor("output.weight");
        if (!td_out) {
            release();
            return set_err(err_out, "Missing output.weight in pack");
        }
        const Q8_0SView hv = pack.tensor_q8_view(*td_out);
        d_output_w_.qs_plane = static_cast<const int8_t*>(
            up_span(hv.qs_plane, static_cast<std::size_t>(hv.rows) * hv.cols));
        d_output_w_.d_plane = static_cast<const fp16_t*>(
            up_span(hv.d_plane, static_cast<std::size_t>(hv.rows) * hv.blocks_per_row() * sizeof(fp16_t)));
        d_output_w_.rows = hv.rows;
        d_output_w_.cols = hv.cols;
        if (!d_output_w_.qs_plane || !d_output_w_.d_plane) {
            release();
            return set_err(err_out, "Failed to upload output.weight to VRAM");
        }
    }

    if (ext_d_draft_vocab_65k != nullptr) {
        d_draft_vocab_65k_ = ext_d_draft_vocab_65k;
    } else {
        d_draft_vocab_65k_ = static_cast<const uint32_t*>(
            up_span(h_draft_vocab_65k_, kDraftVocab65KSize * sizeof(uint32_t)));
        if (!d_draft_vocab_65k_) {
            release();
            return set_err(err_out, "Failed to upload draft_vocab_65k to VRAM");
        }
    }

    // 5. Bind blk.40 QSA KV + 4-token pooled indexer cache & workspace
    if (ext_state_mgr_ != nullptr) {
        kv_cache_.d_k_cache = ext_state_mgr_->qsa_vram_k(kMtpLayerIdx, 0);
        kv_cache_.d_v_cache = ext_state_mgr_->qsa_vram_v(kMtpLayerIdx, 0);
        kv_cache_.d_idx_k_pool = ext_state_mgr_->qsa_indexer_pool(kMtpLayerIdx, 0);
        if (use_ext_idx_raw) {
            kv_cache_.d_idx_k_raw = ext_d_idx_k_raw;
            kv_cache_.d_idx_pos_4d = ext_d_idx_pos_4d;
            kv_cache_.idx_raw_cap = ext_idx_raw_cap;
        } else {
            kv_cache_.d_idx_k_raw = static_cast<fp16_t*>(
                vram_arena_.suballoc(static_cast<std::size_t>(ext_raw_ring_cap) * kIndexerDim * sizeof(fp16_t)));
            kv_cache_.d_idx_pos_4d = static_cast<int32_t*>(
                vram_arena_.suballoc(static_cast<std::size_t>(ext_raw_ring_cap) * 4ULL * sizeof(int32_t)));
            kv_cache_.idx_raw_cap = ext_raw_ring_cap;
        }
        kv_cache_.max_seq = cfg_.max_seq_len;
        kv_cache_.vram_kv_cap = cfg_.vram_kv_window;
        kv_cache_.max_pools = max_pools;
        kv_cache_.kv_precision = ext_state_mgr_->kv_precision();
        kv_cache_.h_k_host_kv = ext_state_mgr_->host_kv_k_by_slot(kNumBackboneQsaLayers, 0);
        kv_cache_.h_v_host_kv = ext_state_mgr_->host_kv_v_by_slot(kNumBackboneQsaLayers, 0);
        kv_cache_.cpu_pool = cpu_pool_;
        if (!kv_cache_.d_k_cache || !kv_cache_.d_v_cache || !kv_cache_.d_idx_k_pool ||
            !kv_cache_.d_idx_k_raw || !kv_cache_.d_idx_pos_4d) {
            release();
            return set_err(err_out, "Failed to bind StateManager blk.40 KV cache");
        }
    } else {
        const std::size_t kv_b =
            QsaKvCacheView::required_vram_bytes(cfg_.max_seq_len, cfg_.vram_kv_window, 0U, cfg_.kv_precision);
        if (!kv_cache_.bind_vram(vram_arena_.suballoc(kv_b), kv_b,
                                 cfg_.max_seq_len, cfg_.vram_kv_window, 0U, cfg_.kv_precision)) {
            release();
            return set_err(err_out, "Failed to allocate standalone blk.40 QsaKvCacheView");
        }
    }

    const std::size_t qws_b = QsaDecodeWorkspaceGpu::required_bytes(max_b, max_pools);
    if (!qsa_ws_.bind(vram_arena_.suballoc(qws_b), qws_b, max_b, max_pools)) {
        release();
        return set_err(err_out, "Failed to bind QsaDecodeWorkspaceGpu for blk.40");
    }

    // 6. Suballocate GPU BF16 hot-expert cache & scratch buffers
    d_vram_slot_map_ = static_cast<int16_t*>(vram_arena_.suballoc(kNumExperts * sizeof(int16_t)));
    if (cfg_.num_gpu_expert_slots > 0U && !pack.mtp_experts_are_q8()) {
        d_hot_gu_bf16_ = static_cast<bf16_t*>(vram_arena_.suballoc(
            static_cast<std::size_t>(cfg_.num_gpu_expert_slots) * kMtpExpertBf16GateUpBytes));
        d_hot_dn_bf16_ = static_cast<bf16_t*>(vram_arena_.suballoc(
            static_cast<std::size_t>(cfg_.num_gpu_expert_slots) * kMtpExpertBf16DownBytes));
        if (!d_hot_gu_bf16_ || !d_hot_dn_bf16_) {
            release();
            return set_err(err_out, "Failed to allocate GPU BF16 hot-expert cache for blk.40");
        }
    }

    d_tok_embd_buf_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(max_b) * kHiddenDim * sizeof(float)));
    d_h_prev_buf_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(max_b) * kHcTotalWidth * sizeof(float)));
    d_eh_concat_buf_ = static_cast<float*>(vram_arena_.suballoc(
        static_cast<std::size_t>(max_b) * kHcStreams * (2ULL * kHiddenDim) * sizeof(float)));
    d_res_hc_batch_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(max_b) * kHcTotalWidth * sizeof(float)));
    d_chain_h_pingpong_[0] = static_cast<float*>(vram_arena_.suballoc(kHcTotalWidth * sizeof(float)));
    d_chain_h_pingpong_[1] = static_cast<float*>(vram_arena_.suballoc(kHcTotalWidth * sizeof(float)));
    d_result_norm_buf_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kHiddenDim * sizeof(float)));
    d_logits_buf_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kVocabSize * sizeof(float)));
    d_exp_h_f32_ = static_cast<float*>(vram_arena_.suballoc(
        static_cast<std::size_t>(MoeRoutePartition::kMaxUnique) * kMaxVerifyTokens * kExpertFfnDim * sizeof(float)));
    d_part_max_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kLogitsStatsPartBlocks * sizeof(float)));
    d_part_sum_ = static_cast<float*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kLogitsStatsPartBlocks * sizeof(float)));
    d_part_idx_ = static_cast<uint32_t*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kLogitsStatsPartBlocks * sizeof(uint32_t)));
    d_vram_part_ = static_cast<MoeRoutePartition*>(vram_arena_.suballoc(sizeof(MoeRoutePartition)));
    d_vram_summary_ = static_cast<DraftHeadSummary*>(
        vram_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * sizeof(DraftHeadSummary)));
    d_lfu_coherence_word_ = static_cast<uint32_t*>(
        vram_arena_.suballoc(sizeof(uint32_t), 64U));
    lfu_coherence_seq_ = 0;
    lfu_coherence_acquire_count_ = 0;
    lfu_compute_acquire_pending_ = false;
    const std::size_t gpu_sampler_bytes = GpuSamplerWorkspace::required_vram_bytes();
    void* d_gpu_sampler_base = vram_arena_.suballoc(gpu_sampler_bytes, 256U);
    const bool gpu_sampler_ok = gpu_sampler_ws_.bind_vram(d_gpu_sampler_base, gpu_sampler_bytes);

    if (!d_vram_slot_map_ || !d_tok_embd_buf_ || !d_h_prev_buf_ || !d_eh_concat_buf_ ||
        !d_res_hc_batch_ || !d_chain_h_pingpong_[0] || !d_chain_h_pingpong_[1] ||
        !d_result_norm_buf_ || !d_logits_buf_ || !d_exp_h_f32_ ||
        !d_part_max_ || !d_part_sum_ || !d_part_idx_ || !d_vram_part_ || !d_vram_summary_ ||
        !d_lfu_coherence_word_ || !gpu_sampler_ok) {
        release();
        return set_err(err_out, "Failed to suballocate MTP scratch buffers in VRAM");
    }

    // 7. Pinned host staging (saves 0.697 MiB GTT when use_draft_vocab_65k == true!)
    const std::size_t draft_logits_cap =
        cfg_.use_draft_vocab_65k ? static_cast<std::size_t>(kDraftVocab65KSize)
                                 : static_cast<std::size_t>(kVocabSize);
    const std::size_t pinned_bytes =
        align_up(sizeof(MoeRoutePartition), 128) +
        align_up(kMaxVerifyTokens * sizeof(DraftHeadSummary), 128) +
        align_up(sizeof(GpuSampleDraftResult), 128) +
        align_up(sizeof(GpuVerifyRejectResult), 128) +
        align_up(kMaxVerifyTokens * sizeof(GpuFilteredDistDesc), 128) +
        align_up(static_cast<std::size_t>(max_b) * kHiddenDim * sizeof(float), 128) +
        2ULL * align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kHiddenDim * sizeof(float), 128) +
        align_up(draft_logits_cap * sizeof(float), 128) + 4096U;

    if (!pinned_arena_.init(pinned_bytes, PinnedMode::kCachedDma)) {
        release();
        return set_err(err_out, "Failed to allocate PinnedHostArena for MtpDrafter");
    }
    void* h_only = nullptr;
    if (!pinned_arena_.suballoc(sizeof(MoeRoutePartition), &h_only, nullptr, 128)) {
        release();
        return set_err(err_out, "Failed to suballoc pinned MoeRoutePartition");
    }
    h_pinned_part_ = static_cast<MoeRoutePartition*>(h_only);

    if (!pinned_arena_.suballoc(kMaxVerifyTokens * sizeof(DraftHeadSummary), &h_only, nullptr, 128)) {
        release();
        return set_err(err_out, "Failed to suballoc pinned DraftHeadSummary");
    }
    h_pinned_summary_ = static_cast<DraftHeadSummary*>(h_only);

    if (!pinned_arena_.suballoc(sizeof(GpuSampleDraftResult), &h_only, nullptr, 128)) {
        release();
        return set_err(err_out, "Failed to suballoc pinned GpuSampleDraftResult");
    }
    h_pinned_draft_res_ = static_cast<GpuSampleDraftResult*>(h_only);

    if (!pinned_arena_.suballoc(sizeof(GpuVerifyRejectResult), &h_only, nullptr, 128)) {
        release();
        return set_err(err_out, "Failed to suballoc pinned GpuVerifyRejectResult");
    }
    h_pinned_verify_res_ = static_cast<GpuVerifyRejectResult*>(h_only);

    if (!pinned_arena_.suballoc(kMaxVerifyTokens * sizeof(GpuFilteredDistDesc), &h_only, nullptr, 128)) {
        release();
        return set_err(err_out, "Failed to suballoc pinned GpuFilteredDistDesc");
    }
    h_pinned_descs_ = static_cast<GpuFilteredDistDesc*>(h_only);

    (void)pinned_arena_.suballoc(static_cast<std::size_t>(max_b) * kHiddenDim * sizeof(float), &h_only, nullptr, 128);
    h_pinned_tok_embd_ = static_cast<float*>(h_only);
    (void)pinned_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kHiddenDim * sizeof(float), &h_only, nullptr, 128);
    h_pinned_cpu_x_ = static_cast<float*>(h_only);
    (void)pinned_arena_.suballoc(static_cast<std::size_t>(kMaxVerifyTokens) * kHiddenDim * sizeof(float), &h_only, nullptr, 128);
    h_pinned_cpu_out_ = static_cast<float*>(h_only);
    (void)pinned_arena_.suballoc(draft_logits_cap * sizeof(float), &h_only, nullptr, 128);
    h_pinned_draft_logits_ = static_cast<float*>(h_only);
    pinned_draft_logits_cap_ = draft_logits_cap;

    if (hipEventCreateWithFlags(&tok_embd_h2d_event_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_part_ready_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_lfu_sdma_, hipEventDisableTiming) != hipSuccess ||
        hipStreamCreateWithFlags(&stream_lfu_sdma_, hipStreamNonBlocking) != hipSuccess) {
        release();
        return set_err(err_out, "Failed to create MtpDrafter sync events/stream");
    }

    cpu_bf16_ws_ = std::make_unique<MtpBf16CpuWorkspace>();
    if (pack.mtp_experts_are_q8()) {
        cpu_q8_ws_ = std::make_unique<VnniMoEWorkspace>();
    }
    suffix_ht_.assign(kSuffixHashBuckets, SuffixHashBucket{});
    token_history_.reserve(std::min<uint32_t>(cfg_.max_seq_len, 32768U));
    h_token_counts_.assign(kVocabSize, 0U);
    penalty_counts_ready_ = false;
    initialized_ = true;

    // Populate default [0 .. num_gpu_expert_slots - 1] hot experts if configured
    if (cfg_.num_gpu_expert_slots > 0U && !pack.mtp_experts_are_q8()) {
        std::vector<uint32_t> default_ids(cfg_.num_gpu_expert_slots);
        std::iota(default_ids.begin(), default_ids.end(), 0U);
        if (!set_gpu_hot_experts(default_ids.data(), cfg_.num_gpu_expert_slots, nullptr)) {
            release();
            return set_err(err_out, "Failed to upload initial GPU BF16 hot experts");
        }
    } else {
        if (!set_gpu_hot_experts(nullptr, 0U, nullptr)) {
            release();
            return set_err(err_out, "Failed to initialize empty GPU slot map");
        }
    }

    return reset(nullptr);
}

bool MtpDrafter::set_gpu_hot_experts(const uint32_t* expert_ids,
                                     uint32_t count,
                                     hipStream_t stream) noexcept {
    if (!initialized_ || count > cfg_.num_gpu_expert_slots) {
        return false;
    }
    if (lfu_dma_pending_ && ev_lfu_sdma_ != nullptr) {
        (void)hipEventSynchronize(ev_lfu_sdma_);
        lfu_dma_pending_ = false;
        lfu_compute_acquire_pending_ = true;
    }
    h_vram_slot_map_.fill(-1);
    slot_to_expert_.fill(-1);
    uint32_t slot = 0U;
    if (count > 0U && expert_ids != nullptr && d_hot_gu_bf16_ != nullptr && d_hot_dn_bf16_ != nullptr) {
        const std::size_t gu_elems = 2ULL * kExpertFfnDim * kHiddenDim;
        const std::size_t dn_elems = static_cast<std::size_t>(kHiddenDim) * kExpertFfnDim;
        for (uint32_t i = 0; i < count && slot < cfg_.num_gpu_expert_slots; ++i) {
            const uint32_t eid = expert_ids[i];
            if (eid >= kNumExperts || h_vram_slot_map_[eid] >= 0) {
                continue;
            }
            if (hipMemcpyAsync(d_hot_gu_bf16_ + static_cast<std::size_t>(slot) * gu_elems,
                               cpu_expert_gu_bf16(eid),
                               kMtpExpertBf16GateUpBytes,
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipMemcpyAsync(d_hot_dn_bf16_ + static_cast<std::size_t>(slot) * dn_elems,
                               cpu_expert_dn_bf16(eid),
                               kMtpExpertBf16DownBytes,
                               hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return false;
            }
            h_vram_slot_map_[eid] = static_cast<int16_t>(slot);
            slot_to_expert_[slot] = static_cast<int16_t>(eid);
            ++slot;
        }
    }
    active_gpu_slots_ = slot;
    if (hipMemcpyAsync(d_vram_slot_map_, h_vram_slot_map_.data(),
                       kNumExperts * sizeof(int16_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }
    return (stream != nullptr) ? true : (hipDeviceSynchronize() == hipSuccess);
}

bool MtpDrafter::reset(hipStream_t stream) noexcept {
    if (!initialized_) {
        return false;
    }
    const std::size_t kv_cell_b = kv_cell_bytes(kv_cache_.kv_precision);
    if (hipMemsetAsync(kv_cache_.d_k_cache, 0,
                       static_cast<std::size_t>(kv_cache_.vram_kv_cap) * kv_cell_b,
                       stream) != hipSuccess ||
        hipMemsetAsync(kv_cache_.d_v_cache, 0,
                       static_cast<std::size_t>(kv_cache_.vram_kv_cap) * kv_cell_b,
                       stream) != hipSuccess ||
        hipMemsetAsync(kv_cache_.d_idx_k_raw, 0,
                       static_cast<std::size_t>(kv_cache_.idx_raw_cap) * kIndexerDim * sizeof(fp16_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(kv_cache_.d_idx_pos_4d, 0,
                       static_cast<std::size_t>(kv_cache_.idx_raw_cap) * 4ULL * sizeof(int32_t),
                       stream) != hipSuccess ||
        hipMemsetAsync(kv_cache_.d_idx_k_pool, 0,
                       static_cast<std::size_t>(kv_cache_.max_pools) * kIndexerDim * sizeof(fp16_t),
                       stream) != hipSuccess) {
        return false;
    }
    if (stream == nullptr && hipDeviceSynchronize() != hipSuccess) {
        return false;
    }

    mtp_true_kv_len_ = 0;
    mtp_spec_kv_len_ = 0;
    rope_pos_delta_ = 0;
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(0U);
        ext_state_mgr_->mark_mtp_host_kv_synced(0U);
    }
    catchup_queue_.clear();
    has_unflushed_suffix_anchor_ = false;
    penalty_counts_ready_ = false;
    token_history_.clear();
    std::fill(suffix_ht_.begin(), suffix_ht_.end(), SuffixHashBucket{});
    return true;
}

bool MtpDrafter::sync_after_state_restore(const int32_t* tokens,
                                          uint32_t count,
                                          bool blk40_kv_matches_count) noexcept {
    if (!initialized_) {
        return false;
    }
    if (count > 0U && tokens == nullptr) {
        return false;
    }
    catchup_queue_.clear();
    has_unflushed_suffix_anchor_ = false;
    penalty_counts_ready_ = false;
    for (auto& q : draft_q_full_probs_) {
        q.clear();
    }
    if (count > 0U) {
        token_history_.assign(tokens, tokens + count);
    } else {
        token_history_.clear();
    }
    rebuild_suffix_index();

    const uint32_t synced_len = blk40_kv_matches_count ? count : 0U;
    mtp_true_kv_len_ = synced_len;
    mtp_spec_kv_len_ = synced_len;
    rope_pos_delta_ = 0;
    if (ext_state_mgr_ != nullptr && blk40_kv_matches_count) {
        ext_state_mgr_->set_mtp_kv_len(synced_len);
    }
    return true;
}

bool MtpDrafter::rollback_kv_to(uint32_t target_kv_len, hipStream_t stream) noexcept {
    if (!initialized_) {
        return false;
    }
    const uint32_t old_len = std::max(mtp_spec_kv_len_, mtp_true_kv_len_);
    if (target_kv_len > old_len) {
        return false;
    }

    if (target_kv_len < old_len) {
        const uint32_t rejected = old_len - target_kv_len;
        const uint32_t kv_clear = std::min(rejected, kv_cache_.vram_kv_cap);
        const uint32_t pool_old = old_len / kIndexerPoolStride;
        const uint32_t pool_new = target_kv_len / kIndexerPoolStride;
        const uint32_t pool_clear = (pool_old > pool_new) ? (pool_old - pool_new) : 0U;
        const uint32_t grid_x = std::max(kv_clear, pool_clear);

        const bool has_host_kv =
            (kv_cache_.h_k_host_kv != nullptr && kv_cache_.h_v_host_kv != nullptr);
        const uint32_t kv_zero_limit = has_host_kv ? kv_cache_.vram_kv_cap : 0xffffffffU;
        const std::size_t cell_bytes = kv_cell_bytes(kv_cache_.kv_precision);
        const uint32_t kv_words = static_cast<uint32_t>(cell_bytes / sizeof(uint32_t));
        if (grid_x > 0U) {
            k_mtp_clear_kv_tail<<<dim3(grid_x), dim3(256), 0, stream>>>(
                reinterpret_cast<uint32_t*>(kv_cache_.d_k_cache),
                reinterpret_cast<uint32_t*>(kv_cache_.d_v_cache),
                kv_words,
                kv_cache_.vram_kv_cap,
                reinterpret_cast<uint32_t*>(kv_cache_.d_idx_k_raw),
                kv_cache_.d_idx_pos_4d,
                kv_cache_.idx_raw_cap,
                target_kv_len,
                kv_clear,
                reinterpret_cast<uint32_t*>(kv_cache_.d_idx_k_pool),
                kv_cache_.max_pools,
                pool_new,
                pool_clear,
                kv_zero_limit);
            if (hipGetLastError() != hipSuccess) {
                return false;
            }
        }
        if (has_host_kv && target_kv_len + kv_clear > kv_cache_.vram_kv_cap) {
            if (ext_state_mgr_ != nullptr) {
                ext_state_mgr_->flush_host_kv_backfill();
            }
            const uint32_t win = kv_cache_.vram_kv_cap;
            const uint32_t restore_beg = std::max(target_kv_len, win);
            const uint32_t restore_cnt = (target_kv_len + kv_clear) - restore_beg;
            const uint32_t max_hist_end = (restore_beg + restore_cnt) - win;
            if (ext_state_mgr_ != nullptr &&
                ext_state_mgr_->host_kv_mtp_synced_len() < max_hist_end) {
                return false;
            }
            auto* dk_b = reinterpret_cast<uint8_t*>(kv_cache_.d_k_cache);
            auto* dv_b = reinterpret_cast<uint8_t*>(kv_cache_.d_v_cache);
            const auto* hk_b = reinterpret_cast<const uint8_t*>(kv_cache_.h_k_host_kv);
            const auto* hv_b = reinterpret_cast<const uint8_t*>(kv_cache_.h_v_host_kv);
            const bool use_bounce =
                (kv_cache_.h_bounce_pinned != nullptr && kv_cache_.bounce_bytes >= cell_bytes);
            const uint32_t bounce_max_toks =
                use_bounce ? static_cast<uint32_t>(kv_cache_.bounce_bytes / cell_bytes) : 0U;
            uint32_t done = 0U;
            while (done < restore_cnt) {
                const uint32_t p_rej = restore_beg + done;
                const uint32_t p_hist = p_rej - win;
                const uint32_t slot = p_rej % win;
                uint32_t span = std::min<uint32_t>(restore_cnt - done, win - slot);
                if (use_bounce) {
                    span = std::min<uint32_t>(span, bounce_max_toks);
                }
                const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
                const std::size_t d_off = static_cast<std::size_t>(slot) * cell_bytes;
                const std::size_t h_off = static_cast<std::size_t>(p_hist) * cell_bytes;
                if (use_bounce) {
                    std::memcpy(kv_cache_.h_bounce_pinned, hk_b + h_off, bytes);
                    if (hipMemcpyAsync(dk_b + d_off, kv_cache_.h_bounce_pinned,
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return false;
                    }
                    std::memcpy(kv_cache_.h_bounce_pinned, hv_b + h_off, bytes);
                    if (hipMemcpyAsync(dv_b + d_off, kv_cache_.h_bounce_pinned,
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return false;
                    }
                } else {
                    if (hipMemcpyAsync(dk_b + d_off, hk_b + h_off,
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                        hipMemcpyAsync(dv_b + d_off, hv_b + h_off,
                                       bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return false;
                    }
                }
                done += span;
            }
        }
    }

    mtp_spec_kv_len_ = target_kv_len;
    if (mtp_true_kv_len_ > target_kv_len) {
        mtp_true_kv_len_ = target_kv_len;
    }
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (ext_state_mgr_->host_kv_mtp_synced_len() > mtp_true_kv_len_) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
    while (!catchup_queue_.empty() && catchup_queue_.back().pos >= target_kv_len) {
        catchup_queue_.pop_back();
    }
    if (has_unflushed_suffix_anchor_ && unflushed_suffix_anchor_.pos >= target_kv_len) {
        has_unflushed_suffix_anchor_ = false;
    }
    if (token_history_.size() > target_kv_len) {
        token_history_.resize(target_kv_len);
        rebuild_suffix_index();
    }
    return true;
}

bool MtpDrafter::capture_indexer_tail(uint32_t seq_len,
                                      std::vector<fp16_t>* out_k_raw,
                                      std::vector<int32_t>* out_pos_4d,
                                      hipStream_t stream) const noexcept {
    if (!initialized_ || out_k_raw == nullptr || out_pos_4d == nullptr ||
        kv_cache_.d_idx_k_raw == nullptr || kv_cache_.d_idx_pos_4d == nullptr ||
        kv_cache_.idx_raw_cap == 0U) {
        return false;
    }
    const uint32_t tail_cnt = seq_len % kIndexerPoolStride;
    if (tail_cnt == 0U) {
        out_k_raw->clear();
        out_pos_4d->clear();
        return true;
    }
    try {
        out_k_raw->resize(static_cast<std::size_t>(tail_cnt) * kIndexerDim);
        out_pos_4d->resize(static_cast<std::size_t>(tail_cnt) * 4U);
    } catch (...) {
        return false;
    }
    const uint32_t tail_base = seq_len - tail_cnt;
    for (uint32_t r = 0U; r < tail_cnt; ++r) {
        const uint32_t rslot = (tail_base + r) % kv_cache_.idx_raw_cap;
        if (hipMemcpyAsync(out_k_raw->data() + static_cast<std::size_t>(r) * kIndexerDim,
                           kv_cache_.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                           kIndexerDim * sizeof(fp16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(out_pos_4d->data() + static_cast<std::size_t>(r) * 4U,
                           kv_cache_.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                           4U * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            return false;
        }
    }
    return hipStreamSynchronize(stream) == hipSuccess;
}

bool MtpDrafter::restore_indexer_tail(uint32_t seq_len,
                                      const std::vector<fp16_t>& k_raw,
                                      const std::vector<int32_t>& pos_4d,
                                      hipStream_t stream) noexcept {
    if (!initialized_ || kv_cache_.d_idx_k_raw == nullptr ||
        kv_cache_.d_idx_pos_4d == nullptr || kv_cache_.idx_raw_cap == 0U) {
        return false;
    }
    const uint32_t tail_cnt = seq_len % kIndexerPoolStride;
    if (k_raw.size() != static_cast<std::size_t>(tail_cnt) * kIndexerDim ||
        pos_4d.size() != static_cast<std::size_t>(tail_cnt) * 4U) {
        return false;
    }
    if (tail_cnt == 0U) {
        return true;
    }
    const uint32_t tail_base = seq_len - tail_cnt;
    for (uint32_t r = 0U; r < tail_cnt; ++r) {
        const uint32_t rslot = (tail_base + r) % kv_cache_.idx_raw_cap;
        if (hipMemcpyAsync(kv_cache_.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                           k_raw.data() + static_cast<std::size_t>(r) * kIndexerDim,
                           kIndexerDim * sizeof(fp16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(kv_cache_.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                           pos_4d.data() + static_cast<std::size_t>(r) * 4U,
                           4U * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return false;
        }
    }
    return hipStreamSynchronize(stream) == hipSuccess;
}

bool MtpDrafter::enqueue_catchup(int32_t token_id,
                                 uint32_t pos,
                                 const float* h_prev_8192) noexcept {
    if (!initialized_ || h_prev_8192 == nullptr || pos >= kv_cache_.max_seq) {
        return false;
    }
    CatchupEntry ce{};
    ce.token_id = token_id;
    ce.pos = pos;
    std::memcpy(ce.h_prev.data(), h_prev_8192, kHcTotalWidth * sizeof(float));
    catchup_queue_.push_back(ce);
    return true;
}

bool MtpDrafter::drain_catchup_prefix(uint32_t drain_count, hipStream_t stream) noexcept {
    if (!initialized_ || drain_count == 0U || drain_count > catchup_queue_.size() ||
        drain_count > cfg_.max_batch_tokens || drain_count > 64U) {
        return false;
    }
    const uint32_t start_pos = catchup_queue_[0].pos;
    if (start_pos + drain_count > kv_cache_.max_seq) {
        return false;
    }
    for (uint32_t r = 1U; r < drain_count; ++r) {
        if (catchup_queue_[r].pos != start_pos + r) {
            return false;
        }
    }

    const bool has_host_kv =
        (kv_cache_.h_k_host_kv != nullptr && kv_cache_.h_v_host_kv != nullptr);
    const bool crosses_wrap =
        (has_host_kv && kv_cache_.vram_kv_cap > 0U &&
         (start_pos + drain_count) > kv_cache_.vram_kv_cap);
    if (crosses_wrap) {
        if (ext_state_mgr_ != nullptr) {
            ext_state_mgr_->flush_host_kv_backfill();
        }
        const uint32_t synced_mtp =
            (ext_state_mgr_ != nullptr) ? ext_state_mgr_->host_kv_mtp_synced_len() : 0U;
        if (start_pos > synced_mtp) {
            const uint32_t win = kv_cache_.vram_kv_cap;
            const uint32_t min_live = (start_pos > win) ? (start_pos - win) : 0U;
            const uint32_t m_from = std::max(synced_mtp, min_live);
            if (m_from < start_pos) {
                if (mirror_qsa_kv_range_to_host(kv_cache_, m_from, start_pos - m_from, stream) != hipSuccess) {
                    return false;
                }
            }
            if (ext_state_mgr_ != nullptr) {
                ext_state_mgr_->mark_mtp_host_kv_synced(start_pos);
            }
        }
    }

    int32_t d_toks[64]{};
    for (uint32_t r = 0U; r < drain_count; ++r) {
        d_toks[r] = catchup_queue_[r].token_id;
        if (hipMemcpyAsync(d_h_prev_buf_ + static_cast<std::size_t>(r) * kHcTotalWidth,
                           catchup_queue_[r].h_prev.data(),
                           kHcTotalWidth * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return false;
        }
    }
    if (stage_tok_embd_h2d(d_toks, drain_count, stream) != hipSuccess) {
        return false;
    }
    k_mtp_enorm_hnorm_concat<<<dim3(kHcStreams, drain_count), dim3(256), 0, stream>>>(
        d_tok_embd_buf_, kHiddenDim, d_h_prev_buf_, false,
        nextn_w_.w_enorm_f32, nextn_w_.w_hnorm_f32, kRmsNormEps,
        d_eh_concat_buf_, nullptr, nullptr);
    if (hipGetLastError() != hipSuccess ||
        gemv_bf16_decode_gpu(nextn_w_.w_eh_proj_bf16, kHiddenDim, 2U * kHiddenDim,
                             d_eh_concat_buf_, drain_count * kHcStreams, d_res_hc_batch_,
                             nullptr, 0, stream) != hipSuccess ||
        hc_mix_fused_gpu(d_res_hc_batch_, drain_count, qsa_w_.hc_attn, qsa_ws_.hc_ws,
                         qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject,
                         kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, stream) != hipSuccess ||
        qsa_populate_kv_from_mixed_gpu(qsa_ws_.d_cur_mixed, start_pos, drain_count,
                                       qsa_w_.attn, kv_cache_, qsa_ws_,
                                       nullptr, kRmsNormEps, stream, rope_pos_delta_) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }

    mtp_true_kv_len_ = start_pos + drain_count;
    mtp_spec_kv_len_ = mtp_true_kv_len_;
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (has_host_kv &&
            (crosses_wrap || ext_state_mgr_->host_kv_mtp_synced_len() == start_pos)) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
    catchup_queue_.erase(catchup_queue_.begin(), catchup_queue_.begin() + drain_count);
    return true;
}

bool MtpDrafter::flush_catchup_kv(hipStream_t stream) noexcept {
    if (!initialized_) {
        return false;
    }
    if (mtp_spec_kv_len_ > mtp_true_kv_len_) {
        if (!rollback_kv_to(mtp_true_kv_len_, stream)) {
            return false;
        }
    }
    while (!catchup_queue_.empty()) {
        const uint32_t start_pos = catchup_queue_[0].pos;
        if (start_pos != mtp_true_kv_len_) {
            return false;
        }
        uint32_t drain = 1U;
        const uint32_t cap = std::min<uint32_t>(
            std::min<uint32_t>(cfg_.max_batch_tokens, 64U),
            static_cast<uint32_t>(catchup_queue_.size()));
        while (drain < cap && catchup_queue_[drain].pos == start_pos + drain) {
            ++drain;
        }
        if (!drain_catchup_prefix(drain, stream)) {
            return false;
        }
    }
    has_unflushed_suffix_anchor_ = false;
    return true;
}

bool MtpDrafter::init_penalty_counts(const int32_t* tokens,
                                     uint32_t count,
                                     hipStream_t stream) noexcept {
    if (!initialized_ || gpu_sampler_ws_.d_token_counts == nullptr) {
        return false;
    }
    if (h_token_counts_.size() != kVocabSize) {
        h_token_counts_.assign(kVocabSize, 0U);
    } else {
        std::memset(h_token_counts_.data(), 0, kVocabSize * sizeof(uint16_t));
    }
    if (tokens != nullptr) {
        for (uint32_t i = 0U; i < count; ++i) {
            const int32_t t = tokens[i];
            if (t >= 0 && static_cast<uint32_t>(t) < kVocabSize) {
                uint16_t& c = h_token_counts_[static_cast<uint32_t>(t)];
                if (c < 65535U) {
                    ++c;
                }
            }
        }
    }
    if (hipMemcpyAsync(gpu_sampler_ws_.d_token_counts,
                       h_token_counts_.data(),
                       kVocabSize * sizeof(uint16_t),
                       hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }
    penalty_counts_ready_ = true;
    return true;
}

bool MtpDrafter::add_penalty_tokens(const int32_t* tokens,
                                    uint32_t count,
                                    hipStream_t stream) noexcept {
    if (!initialized_ || gpu_sampler_ws_.d_token_counts == nullptr) {
        return false;
    }
    if (!penalty_counts_ready_ || tokens == nullptr || count == 0U) {
        return true;
    }
    uint32_t off = 0U;
    while (off < count) {
        GpuTokenUpdateBatch batch{};
        const uint32_t chunk = std::min<uint32_t>(kMaxVerifyTokens, count - off);
        batch.count = chunk;
        for (uint32_t i = 0U; i < chunk; ++i) {
            const int32_t t = tokens[off + i];
            batch.tokens[i] = t;
            if (t >= 0 && static_cast<uint32_t>(t) < kVocabSize) {
                uint16_t& c = h_token_counts_[static_cast<uint32_t>(t)];
                if (c < 65535U) {
                    ++c;
                }
            }
        }
        if (gpu_token_counts_add(gpu_sampler_ws_.d_token_counts, batch, stream) != hipSuccess) {
            return false;
        }
        off += chunk;
    }
    return true;
}

GpuPenaltyParams MtpDrafter::make_gpu_penalty_params(const MtpSamplingParams& sampling,
                                                     const int32_t* extra_tokens,
                                                     uint32_t num_extra,
                                                     bool per_row_progressive) const noexcept {
    GpuPenaltyParams pen{};
    if (!penalty_counts_ready_ || !sampling.has_penalties() ||
        gpu_sampler_ws_.d_token_counts == nullptr) {
        return pen;
    }
    pen.d_token_counts = gpu_sampler_ws_.d_token_counts;
    pen.repeat_penalty = sampling.repeat_penalty;
    pen.presence_penalty = sampling.presence_penalty;
    pen.frequency_penalty = sampling.frequency_penalty;
    pen.per_row_progressive = per_row_progressive ? 1U : 0U;
    const uint32_t n = std::min<uint32_t>(num_extra, kMaxDraftSteps);
    pen.num_extra = n;
    for (uint32_t i = 0U; i < n; ++i) {
        pen.extra_tokens[i] = (extra_tokens != nullptr) ? extra_tokens[i] : -1;
    }
    return pen;
}

hipError_t MtpDrafter::stage_tok_embd_h2d(const int32_t* h_tokens,
                                          uint32_t count,
                                          hipStream_t stream) noexcept {
    if (tok_embd_h2d_event_ != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(tok_embd_h2d_event_));
    }
    if (!host_embd_->lookup_token_embd(h_tokens, count, h_pinned_tok_embd_, cpu_pool_)) {
        return hipErrorInvalidValue;
    }
    XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
        d_tok_embd_buf_, h_pinned_tok_embd_,
        static_cast<std::size_t>(count) * kHiddenDim * sizeof(float),
        hipMemcpyHostToDevice, stream));
    if (tok_embd_h2d_event_ != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipEventRecord(tok_embd_h2d_event_, stream));
    }
    return hipSuccess;
}

void MtpDrafter::bind_host_kv_staging(void* h_bounce_pinned,
                                      std::size_t bounce_bytes,
                                      void* d_cold_kv_slab,
                                      std::size_t cold_kv_slab_bytes) noexcept {
    kv_cache_.h_bounce_pinned = h_bounce_pinned;
    kv_cache_.bounce_bytes = bounce_bytes;
    kv_cache_.d_cold_kv_slab = d_cold_kv_slab;
    kv_cache_.cold_kv_slab_bytes = cold_kv_slab_bytes;
}

bool MtpDrafter::prefill_kv(const int32_t* prompt_tokens,
                            const float* h_or_d_trunk_h_nextn,
                            bool h_is_on_device,
                            uint32_t n_tokens,
                            hipStream_t stream) noexcept {
    if (n_tokens > 0U && mtp_true_kv_len_ != 0U) {
        return false;
    }
    return prefill_kv_append(prompt_tokens, h_or_d_trunk_h_nextn, nullptr,
                             h_is_on_device, n_tokens, stream);
}

bool MtpDrafter::prefill_kv_append(const int32_t* chunk_tokens,
                                   const float* h_or_d_trunk_h_nextn,
                                   const float* opt_prev_h_nextn,
                                   bool h_is_on_device,
                                   uint32_t n_tokens,
                                   hipStream_t stream) noexcept {
    if (!initialized_ || (n_tokens > 0U && (chunk_tokens == nullptr || h_or_d_trunk_h_nextn == nullptr))) {
        return false;
    }
    if (n_tokens == 0U) {
        return true;
    }
    const uint32_t base_pos = mtp_true_kv_len_;
    if (base_pos + n_tokens > kv_cache_.max_seq) {
        return false;
    }
    const bool has_host_kv =
        (kv_cache_.h_k_host_kv != nullptr && kv_cache_.h_v_host_kv != nullptr);
    const bool pka_crosses_wrap =
        (has_host_kv && kv_cache_.vram_kv_cap > 0U &&
         (base_pos + n_tokens) > kv_cache_.vram_kv_cap);
    if (pka_crosses_wrap) {
        if (ext_state_mgr_ != nullptr) {
            ext_state_mgr_->flush_host_kv_backfill();
        }
        const uint32_t synced_mtp =
            (ext_state_mgr_ != nullptr) ? ext_state_mgr_->host_kv_mtp_synced_len() : 0U;
        if (base_pos > synced_mtp) {
            const uint32_t win = kv_cache_.vram_kv_cap;
            const uint32_t min_live = (base_pos > win) ? (base_pos - win) : 0U;
            const uint32_t m_from = std::max(synced_mtp, min_live);
            if (m_from < base_pos) {
                if (mirror_qsa_kv_range_to_host(kv_cache_, m_from, base_pos - m_from, stream) != hipSuccess) {
                    return false;
                }
            }
            if (ext_state_mgr_ != nullptr) {
                ext_state_mgr_->mark_mtp_host_kv_synced(base_pos);
            }
        }
    }
    if (base_pos > 0U && opt_prev_h_nextn == nullptr) {
        return false;
    }

    const HcPrecisionMode hc_prec =
        (n_tokens > 8U) ? HcPrecisionMode::kForceBatchQ8 : HcPrecisionMode::kAutoLlamaCpp;

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += cfg_.max_batch_tokens) {
        const uint32_t ct = std::min<uint32_t>(cfg_.max_batch_tokens, n_tokens - t0);
        if (stage_tok_embd_h2d(chunk_tokens + t0, ct, stream) != hipSuccess) {
            return false;
        }

        const bool first_chunk_at_zero = (base_pos == 0U && t0 == 0U);
        const float* d_h_src = nullptr;
        if (first_chunk_at_zero) {
            if (ct > 1U) {
                if (h_is_on_device) {
                    d_h_src = h_or_d_trunk_h_nextn;
                } else {
                    if (hipMemcpyAsync(d_h_prev_buf_, h_or_d_trunk_h_nextn,
                                       static_cast<std::size_t>(ct - 1U) * kHcTotalWidth * sizeof(float),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return false;
                    }
                    d_h_src = d_h_prev_buf_;
                }
            } else {
                d_h_src = d_h_prev_buf_;
            }
        } else if (t0 == 0U) {
            // base_pos > 0: row 0 uses opt_prev_h_nextn, rows 1..ct-1 use h_or_d_trunk_h_nextn[0..ct-2]
            const hipMemcpyKind kind = h_is_on_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice;
            if (hipMemcpyAsync(d_h_prev_buf_, opt_prev_h_nextn,
                               static_cast<std::size_t>(kHcTotalWidth) * sizeof(float),
                               kind, stream) != hipSuccess) {
                return false;
            }
            if (ct > 1U) {
                if (hipMemcpyAsync(d_h_prev_buf_ + kHcTotalWidth, h_or_d_trunk_h_nextn,
                                   static_cast<std::size_t>(ct - 1U) * kHcTotalWidth * sizeof(float),
                                   kind, stream) != hipSuccess) {
                    return false;
                }
            }
            d_h_src = d_h_prev_buf_;
        } else {
            const std::size_t off = static_cast<std::size_t>(t0 - 1U) * kHcTotalWidth;
            if (h_is_on_device) {
                d_h_src = h_or_d_trunk_h_nextn + off;
            } else {
                if (hipMemcpyAsync(d_h_prev_buf_, h_or_d_trunk_h_nextn + off,
                                   static_cast<std::size_t>(ct) * kHcTotalWidth * sizeof(float),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
                d_h_src = d_h_prev_buf_;
            }
        }

        k_mtp_enorm_hnorm_concat<<<dim3(kHcStreams, ct), dim3(256), 0, stream>>>(
            d_tok_embd_buf_, kHiddenDim, d_h_src, first_chunk_at_zero,
            nextn_w_.w_enorm_f32, nextn_w_.w_hnorm_f32, kRmsNormEps,
            d_eh_concat_buf_, nullptr, nullptr);
        if (hipGetLastError() != hipSuccess) {
            return false;
        }

        if (gemv_bf16_decode_gpu(nextn_w_.w_eh_proj_bf16, kHiddenDim, 2U * kHiddenDim,
                                 d_eh_concat_buf_, ct * kHcStreams, d_res_hc_batch_,
                                 nullptr, 0, stream) != hipSuccess ||
            hc_mix_fused_gpu(d_res_hc_batch_, ct, qsa_w_.hc_attn, qsa_ws_.hc_ws,
                             qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject,
                             kRmsNormEps, hc_prec, stream) != hipSuccess ||
            qsa_populate_kv_from_mixed_gpu(qsa_ws_.d_cur_mixed, base_pos + t0, ct,
                                           qsa_w_.attn, kv_cache_, qsa_ws_,
                                           nullptr, kRmsNormEps, stream, rope_pos_delta_) != hipSuccess) {
            return false;
        }
        if (!h_is_on_device && hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    }

    mtp_true_kv_len_ = base_pos + n_tokens;
    mtp_spec_kv_len_ = mtp_true_kv_len_;
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (has_host_kv &&
            (pka_crosses_wrap || ext_state_mgr_->host_kv_mtp_synced_len() == base_pos)) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
    record_accepted_tokens(chunk_tokens, n_tokens);
    return true;
}

bool MtpDrafter::prefill_kv_fast_bf16_gpu(PrefillBf16Context& bf16_ctx,
                                          const PrefillScratchLayout& scratch,
                                          const int32_t* chunk_tokens,
                                          const float* d_chunk_h_nextn,
                                          const float* opt_h_prev_h_nextn,
                                          uint32_t n_tokens,
                                          hipStream_t stream,
                                          const MultimodalImageSpan* image_spans,
                                          uint32_t num_image_spans,
                                          uint32_t span_token_offset,
                                          const int32_t* h_pos_4d) noexcept {
    if (!initialized_ || !bf16_ctx.is_initialized() || chunk_tokens == nullptr ||
        d_chunk_h_nextn == nullptr || n_tokens == 0U) {
        return false;
    }
    const uint32_t base_pos = mtp_true_kv_len_;
    if (base_pos + n_tokens > kv_cache_.max_seq) {
        return false;
    }
    if (base_pos > 0U && opt_h_prev_h_nextn == nullptr) {
        return false;
    }
    const bool has_host_kv =
        (kv_cache_.h_k_host_kv != nullptr && kv_cache_.h_v_host_kv != nullptr);
    const bool mtp_crosses_wrap =
        (has_host_kv &&
         (kv_cache_.vram_kv_cap == 0U || (base_pos + n_tokens) > kv_cache_.vram_kv_cap));
    if (mtp_crosses_wrap) {
        if (ext_state_mgr_ != nullptr) {
            ext_state_mgr_->flush_host_kv_backfill();
        }
        if (kv_cache_.vram_kv_cap > 0U && base_pos > 0U) {
            const uint32_t synced_mtp =
                (ext_state_mgr_ != nullptr) ? ext_state_mgr_->host_kv_mtp_synced_len() : 0U;
            const uint32_t win = kv_cache_.vram_kv_cap;
            const uint32_t min_live = (base_pos > win) ? (base_pos - win) : 0U;
            const uint32_t m_from = std::max(synced_mtp, min_live);
            if (m_from < base_pos) {
                if (mirror_qsa_kv_range_to_host(kv_cache_, m_from, base_pos - m_from, stream) != hipSuccess) {
                    return false;
                }
            }
            if (ext_state_mgr_ != nullptr && synced_mtp < base_pos) {
                ext_state_mgr_->mark_mtp_host_kv_synced(base_pos);
            }
        }
    }
    // Use up to 1024-token sub-chunks when max_chunk >= 2048 ([sub_cap*4, 4096] fits in d_q_gate_proj!)
    const uint32_t sub_cap = std::max<uint32_t>(1U, std::min<uint32_t>(1024U, scratch.max_chunk_tokens / 2U));
    float* d_eh_buf = scratch.qsa_ws.d_q_gate_proj;  // [max_chunk, 8192] -> fits [sub_cap*4, 4096]
    // Pick non-aliasing output buffer for [sub_n, 8192] d_res_out; if macro aliases d_res_hc,
    // handle in-place safely by preserving 1 boundary row in d_chain_h_pingpong_[0] (0 B extra VRAM!).
    float* d_res_out = (d_chunk_h_nextn == scratch.d_res_hc) ? scratch.d_res_hc_macro : scratch.d_res_hc;
    const bool in_place = (d_res_out == d_chunk_h_nextn);
    std::vector<float> h_embd_tmp(static_cast<std::size_t>(sub_cap) * kHiddenDim);
    std::vector<int32_t> h_pos_sec;
    if (h_pos_4d != nullptr) {
        h_pos_sec.resize(static_cast<std::size_t>(sub_cap) * 4U);
    }
    HcMixWorkspaceGpu hc_ws = scratch.hc_ws;

    auto bounced_h2d_fast = [&](void* d_dst, const void* h_src, std::size_t nbytes) -> bool {
        if (nbytes == 0U) return true;
        if (kv_cache_.h_bounce_pinned != nullptr && kv_cache_.bounce_bytes >= 8192U) {
            const std::size_t half_b = (kv_cache_.bounce_bytes / 2ULL) & ~4095ULL;
            auto* pin0 = static_cast<uint8_t*>(kv_cache_.h_bounce_pinned);
            uint8_t* pins[2] = {pin0, pin0 + half_b};
            hipEvent_t evs[2] = {nullptr, nullptr};
            (void)hipEventCreateWithFlags(&evs[0], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&evs[1], hipEventDisableTiming);
            bool in_flight[2] = {false, false};
            uint32_t ping = 0U;
            std::size_t off = 0U;
            bool ok_h2d = true;
            while (off < nbytes) {
                const uint32_t sl = ping & 1U;
                if (in_flight[sl]) {
                    if (hipEventSynchronize(evs[sl]) != hipSuccess) { ok_h2d = false; break; }
                    in_flight[sl] = false;
                }
                const std::size_t step = std::min(half_b, nbytes - off);
                std::memcpy(pins[sl], reinterpret_cast<const uint8_t*>(h_src) + off, step);
                if (hipMemcpyAsync(reinterpret_cast<uint8_t*>(d_dst) + off,
                                   pins[sl], step, hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipEventRecord(evs[sl], stream) != hipSuccess) {
                    ok_h2d = false;
                    break;
                }
                in_flight[sl] = true;
                off += step;
                ++ping;
            }
            for (int i = 0; i < 2; ++i) {
                if (in_flight[i]) (void)hipEventSynchronize(evs[i]);
                if (evs[i] != nullptr) (void)hipEventDestroy(evs[i]);
            }
            return ok_h2d;
        }
        return hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream) == hipSuccess;
    };

    for (uint32_t t0 = 0U; t0 < n_tokens; t0 += sub_cap) {
        const uint32_t ct = std::min<uint32_t>(sub_cap, n_tokens - t0);
        if (!host_embd_->lookup_token_embd(chunk_tokens + t0, ct, h_embd_tmp.data(), cpu_pool_)) {
            return false;
        }
        if (image_spans != nullptr && num_image_spans > 0U) {
            const uint32_t c0 = span_token_offset + t0;
            const uint32_t c1 = c0 + ct;
            for (uint32_t si = 0U; si < num_image_spans; ++si) {
                const auto& sp = image_spans[si];
                if (sp.embeddings == nullptr || sp.n_tokens == 0U) continue;
                const uint32_t s0 = sp.start_index;
                const uint32_t s1 = s0 + sp.n_tokens;
                const uint32_t ov0 = std::max(c0, s0);
                const uint32_t ov1 = std::min(c1, s1);
                if (ov0 < ov1) {
                    const uint32_t cnt = ov1 - ov0;
                    std::memcpy(
                        h_embd_tmp.data() + static_cast<std::size_t>(ov0 - c0) * kHiddenDim,
                        sp.embeddings + static_cast<std::size_t>(ov0 - s0) * kHiddenDim,
                        static_cast<std::size_t>(cnt) * kHiddenDim * sizeof(float));
                }
            }
        }
        const std::size_t emb_b = static_cast<std::size_t>(ct) * kHiddenDim * sizeof(float);
        if (!bounced_h2d_fast(scratch.d_tok_embd, h_embd_tmp.data(), emb_b)) {
            return false;
        }

        const int32_t* d_sub_pos_4d = nullptr;
        if (h_pos_4d != nullptr) {
            if (scratch.d_inp_pos_4d_scratch == nullptr) {
                return false;
            }
            const int32_t* src_p = h_pos_4d + static_cast<std::size_t>(t0) * 4U;
            for (uint32_t i = 0U; i < ct; ++i) {
                h_pos_sec[0U * ct + i] = src_p[static_cast<std::size_t>(i) * 4U + 0U];
                h_pos_sec[1U * ct + i] = src_p[static_cast<std::size_t>(i) * 4U + 1U];
                h_pos_sec[2U * ct + i] = src_p[static_cast<std::size_t>(i) * 4U + 2U];
                h_pos_sec[3U * ct + i] = src_p[static_cast<std::size_t>(i) * 4U + 3U];
            }
            if (!bounced_h2d_fast(scratch.d_inp_pos_4d_scratch, h_pos_sec.data(),
                                  static_cast<std::size_t>(ct) * 4U * sizeof(int32_t))) {
                return false;
            }
            d_sub_pos_4d = scratch.d_inp_pos_4d_scratch;
        }

        bool shift_right = false;
        const float* d_h_src = nullptr;
        const float* d_h_row0 = nullptr;
        if (t0 == 0U) {
            shift_right = true;
            d_h_src = d_chunk_h_nextn;
            if (base_pos > 0U) {
                if (hipMemcpyAsync(d_chain_h_pingpong_[0], opt_h_prev_h_nextn,
                                   static_cast<std::size_t>(kHcTotalWidth) * sizeof(float),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
                d_h_row0 = d_chain_h_pingpong_[0];
            }
        } else if (in_place) {
            shift_right = true;
            d_h_src = d_chunk_h_nextn + static_cast<std::size_t>(t0) * kHcTotalWidth;
            d_h_row0 = d_chain_h_pingpong_[0];
        } else {
            shift_right = false;
            d_h_src = d_chunk_h_nextn + static_cast<std::size_t>(t0 - 1U) * kHcTotalWidth;
        }

        k_mtp_enorm_hnorm_concat<<<dim3(kHcStreams, ct), dim3(256), 0, stream>>>(
            scratch.d_tok_embd, kHiddenDim, d_h_src, shift_right,
            nextn_w_.w_enorm_f32, nextn_w_.w_hnorm_f32, kRmsNormEps,
            d_eh_buf, nullptr, nullptr, d_h_row0);
        if (hipGetLastError() != hipSuccess) {
            return false;
        }

        if (in_place && (t0 + ct < n_tokens)) {
            if (hipMemcpyAsync(d_chain_h_pingpong_[0],
                               d_chunk_h_nextn + static_cast<std::size_t>(t0 + ct - 1U) * kHcTotalWidth,
                               static_cast<std::size_t>(kHcTotalWidth) * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return false;
            }
        }

        if (gemm_bf16_prefill_gpu(bf16_ctx, nextn_w_.w_eh_proj_bf16,
                                  kHiddenDim, 2U * kHiddenDim,
                                  d_eh_buf, ct * kHcStreams, d_res_out,
                                  Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa,
                                  stream) != hipSuccess ||
            hc_mix_prefill_gpu(bf16_ctx, d_res_out, ct, qsa_w_.hc_attn, hc_ws,
                               scratch.d_hc_gate_scratch, scratch.d_hc_mixed, scratch.d_hc_inject,
                               kRmsNormEps, Bf16GemmBackend::kAutoBest,
                               Bf16OutRounding::kMatchLlamaBf16Hpa, Q8ScaleMode::kRoundScaleFp16, stream) != hipSuccess ||
            cast_f32_to_bf16_gpu(scratch.d_hc_mixed, bf16_ctx.tmp_x_bf16(),
                                 static_cast<std::size_t>(ct) * kHiddenDim, stream) != hipSuccess ||
            gemm_bf16_prefill_precast_x_gpu(bf16_ctx, qsa_w_.attn.w_k_bf16,
                                            kAttnKVWidth, kHiddenDim, ct, scratch.qsa_ws.d_k_proj,
                                            Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa,
                                            stream) != hipSuccess ||
            gemm_bf16_prefill_precast_x_gpu(bf16_ctx, qsa_w_.attn.w_v_bf16,
                                            kAttnKVWidth, kHiddenDim, ct, scratch.qsa_ws.d_v_proj,
                                            Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa,
                                            stream) != hipSuccess ||
            gemm_bf16_prefill_precast_x_gpu(bf16_ctx, qsa_w_.attn.w_idx_k_bf16,
                                            kIndexerDim, kHiddenDim, ct, scratch.qsa_ws.d_idx_k_proj,
                                            Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa,
                                            stream) != hipSuccess ||
            qsa_append_kv_from_proj_gpu(scratch.qsa_ws.d_k_proj,
                                        scratch.qsa_ws.d_v_proj,
                                        scratch.qsa_ws.d_idx_k_proj,
                                        base_pos + t0, ct, qsa_w_.attn, kv_cache_,
                                        kRmsNormEps, stream, /*mirror_host_kv=*/mtp_crosses_wrap,
                                        d_sub_pos_4d, rope_pos_delta_) != hipSuccess) {
            return false;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    mtp_true_kv_len_ = base_pos + n_tokens;
    mtp_spec_kv_len_ = mtp_true_kv_len_;
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (mtp_crosses_wrap) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
    record_accepted_tokens(chunk_tokens, n_tokens);
    return true;
}

bool MtpDrafter::prefill_kv_from_embd(const float* h_or_d_tok_embd,
                                      uint32_t embd_stride,
                                      bool embd_on_device,
                                      const float* h_or_d_trunk_h_nextn,
                                      bool h_on_device,
                                      uint32_t n_tokens,
                                      const int32_t* opt_prompt_tokens,
                                      hipStream_t stream) noexcept {
    if (!initialized_ || embd_stride < kHiddenDim ||
        (n_tokens > 0U && (h_or_d_tok_embd == nullptr || h_or_d_trunk_h_nextn == nullptr))) {
        return false;
    }
    if (n_tokens == 0U) {
        return true;
    }
    if (mtp_true_kv_len_ != 0U || n_tokens > kv_cache_.max_seq) {
        return false;
    }

    const HcPrecisionMode hc_prec =
        (n_tokens > 8U) ? HcPrecisionMode::kForceBatchQ8 : HcPrecisionMode::kAutoLlamaCpp;
    const uint32_t base_pos = mtp_true_kv_len_;

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += cfg_.max_batch_tokens) {
        const uint32_t ct = std::min<uint32_t>(cfg_.max_batch_tokens, n_tokens - t0);
        const float* d_e_src = nullptr;
        uint32_t d_e_stride = kHiddenDim;

        if (embd_on_device) {
            d_e_src = h_or_d_tok_embd + static_cast<std::size_t>(t0) * embd_stride;
            d_e_stride = embd_stride;
        } else {
            if (tok_embd_h2d_event_ != nullptr &&
                hipEventSynchronize(tok_embd_h2d_event_) != hipSuccess) {
                return false;
            }
            for (uint32_t r = 0; r < ct; ++r) {
                std::memcpy(h_pinned_tok_embd_ + static_cast<std::size_t>(r) * kHiddenDim,
                            h_or_d_tok_embd + static_cast<std::size_t>(t0 + r) * embd_stride,
                            kHiddenDim * sizeof(float));
            }
            if (hipMemcpyAsync(d_tok_embd_buf_, h_pinned_tok_embd_,
                               static_cast<std::size_t>(ct) * kHiddenDim * sizeof(float),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (tok_embd_h2d_event_ != nullptr &&
                hipEventRecord(tok_embd_h2d_event_, stream) != hipSuccess) {
                return false;
            }
            d_e_src = d_tok_embd_buf_;
        }

        const bool first_chunk_at_zero = (base_pos == 0U && t0 == 0U);
        const float* d_h_src = d_h_prev_buf_;
        if (first_chunk_at_zero) {
            if (ct > 1U) {
                if (h_on_device) {
                    d_h_src = h_or_d_trunk_h_nextn;
                } else if (hipMemcpyAsync(d_h_prev_buf_, h_or_d_trunk_h_nextn,
                                          static_cast<std::size_t>(ct - 1U) * kHcTotalWidth * sizeof(float),
                                          hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
            }
        } else {
            const std::size_t off = static_cast<std::size_t>(t0 - 1U) * kHcTotalWidth;
            if (h_on_device) {
                d_h_src = h_or_d_trunk_h_nextn + off;
            } else if (hipMemcpyAsync(d_h_prev_buf_, h_or_d_trunk_h_nextn + off,
                                      static_cast<std::size_t>(ct) * kHcTotalWidth * sizeof(float),
                                      hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
        }

        k_mtp_enorm_hnorm_concat<<<dim3(kHcStreams, ct), dim3(256), 0, stream>>>(
            d_e_src, d_e_stride, d_h_src, first_chunk_at_zero,
            nextn_w_.w_enorm_f32, nextn_w_.w_hnorm_f32, kRmsNormEps,
            d_eh_concat_buf_, nullptr, nullptr);
        if (hipGetLastError() != hipSuccess ||
            gemv_bf16_decode_gpu(nextn_w_.w_eh_proj_bf16, kHiddenDim, 2U * kHiddenDim,
                                 d_eh_concat_buf_, ct * kHcStreams, d_res_hc_batch_,
                                 nullptr, 0, stream) != hipSuccess ||
            hc_mix_fused_gpu(d_res_hc_batch_, ct, qsa_w_.hc_attn, qsa_ws_.hc_ws,
                             qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject,
                             kRmsNormEps, hc_prec, stream) != hipSuccess ||
            qsa_populate_kv_from_mixed_gpu(qsa_ws_.d_cur_mixed, base_pos + t0, ct,
                                           qsa_w_.attn, kv_cache_, qsa_ws_,
                                           nullptr, kRmsNormEps, stream, rope_pos_delta_) != hipSuccess) {
            return false;
        }
        if ((!embd_on_device || !h_on_device) && hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    }

    mtp_true_kv_len_ = base_pos + n_tokens;
    mtp_spec_kv_len_ = mtp_true_kv_len_;
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (ext_state_mgr_->host_kv_mtp_synced_len() > mtp_true_kv_len_) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
    if (opt_prompt_tokens != nullptr) {
        record_accepted_tokens(opt_prompt_tokens, n_tokens);
    }
    return true;
}

// ============================================================================
// 5. blk.40 FFN (Hybrid GPU BF16 Hot Slots + 5P+8E AVX2 BF16) & Forward Step
// ============================================================================

hipError_t MtpDrafter::run_mtp_ffn_sublayer(const float* d_res_hc_mid,
                                            uint32_t n_tokens,
                                            float* d_out_res_hc,
                                            MtpDebugTaps* dbg,
                                            hipStream_t stream) noexcept {
    if (n_tokens == 0U) {
        return hipSuccess;
    }
    if (n_tokens > kMaxVerifyTokens) {
        return hipErrorInvalidValue;
    }

    QsaDebugOutputs* qdbg = (dbg != nullptr) ? &dbg->qsa : nullptr;

    // 1. Pre-FFN Hyper-Connection Mix
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_res_hc_mid, n_tokens, qsa_w_.hc_ffn, qsa_ws_.hc_ws,
        qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject,
        kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, stream));
    if (qdbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_hc_ffn_mixed, qsa_ws_.d_cur_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_hc_ffn_inject, qsa_ws_.d_hc_inject,
            static_cast<std::size_t>(n_tokens) * kHcStreams * sizeof(float), stream));
    }
    if (dbg != nullptr && dbg->d_override_hc_ffn_mixed != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            qsa_ws_.d_cur_mixed, dbg->d_override_hc_ffn_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }

    // 2. Router Logits + Softmax Top-8 Partition FIRST so CPU cold BF16 MoE wakes up BEFORE shared expert!
    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        qsa_w_.w_ffn_gate_inp_bf16, kNumExperts, kHiddenDim,
        qsa_ws_.d_cur_mixed, n_tokens, qsa_ws_.d_moe_logits, nullptr, 0, stream));

    if (lfu_dma_pending_ && ev_lfu_sdma_ != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipStreamWaitEvent(stream, ev_lfu_sdma_, 0));
        XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev_lfu_sdma_));
        lfu_dma_pending_ = false;
        lfu_compute_acquire_pending_ = true;
    }
    if (lfu_compute_acquire_pending_) {
        // Unconditional non-elidable GPU-side GL2/MALL + GL1/GL0 system-scope acquire:
        // prevents RDNA3 (gfx1101) from reading stale cached BF16 expert weights when
        // ev_lfu_sdma_ was already signaled on an idle stream_lfu_sdma_.
        if (d_lfu_coherence_word_ != nullptr) {
            const int seq_byte = static_cast<int>((++lfu_coherence_seq_) & 0xffU);
            XCAL_HIP_RETURN_IF_ERR(
                hipMemsetAsync(d_lfu_coherence_word_, seq_byte, sizeof(uint32_t), stream));
        }
        XCAL_HIP_RETURN_IF_ERR(hip_system_acquire_fence_gpu(d_lfu_coherence_word_, stream));
        lfu_compute_acquire_pending_ = false;
        ++lfu_coherence_acquire_count_;
    }
    const bool can_gpu_bf16 = (active_gpu_slots_ > 0U) && !pack_->mtp_experts_are_q8();
    XCAL_HIP_RETURN_IF_ERR(moe_route_part_gpu(
        qsa_ws_.d_moe_logits, n_tokens,
        can_gpu_bf16 ? d_vram_slot_map_ : nullptr,
        qsa_ws_.d_topk_ids, qsa_ws_.d_topk_weights,
        d_vram_part_, nullptr, 0, stream));

    // 3. Issue tiny partition + activation D2H + event BEFORE GPU shared expert & hot BF16 MoE!
    const uint32_t max_unique = std::min<uint32_t>(kNumExpertsUsed * n_tokens, active_gpu_slots_);
    bool has_gpu_moe = false;
    bool has_cpu_moe = false;

    const bool need_cpu_split = (active_gpu_slots_ < kNumExperts || pack_->mtp_experts_are_q8());
    if (need_cpu_split) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_pinned_part_, d_vram_part_, sizeof(MoeRoutePartition),
            hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_pinned_cpu_x_, qsa_ws_.d_cur_mixed,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipEventRecord(ev_part_ready_, stream));
    }

    // Concurrent GPU work: BF16 Sigmoid-Gated Shared Expert + Hot BF16 MoE (overlapped with CPU!)
    XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_gpu(
        qsa_w_.w_shexp_gate_up_bf16, qsa_w_.w_shexp_down_bf16,
        qsa_w_.w_shexp_gate_inp_f32, qsa_ws_.d_cur_mixed,
        n_tokens, kHiddenDim, kSharedExpertFfnDim,
        qsa_ws_.d_gu_tmp, qsa_ws_.d_h_f32, qsa_ws_.d_shexp_gated,
        qdbg ? qdbg->d_shexp_raw : nullptr, stream));

    if (qdbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_moe_logits, qsa_ws_.d_moe_logits,
            static_cast<std::size_t>(n_tokens) * kNumExperts * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_shexp_gated, qsa_ws_.d_shexp_gated,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_moe_topk_ids, qsa_ws_.d_topk_ids,
            static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(int32_t), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_moe_topk_weights, qsa_ws_.d_topk_weights,
            static_cast<std::size_t>(n_tokens) * kNumExpertsUsed * sizeof(float), stream));
    }

    if (can_gpu_bf16) {
        has_gpu_moe = true;
        k_mtp_bf16_experts_swiglu_gu<<<dim3(kExpertFfnDim / 8U, max_unique), dim3(256), 0, stream>>>(
            d_hot_gu_bf16_, qsa_ws_.d_cur_mixed, d_vram_part_, n_tokens, d_exp_h_f32_);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        k_mtp_bf16_experts_down_accum<<<dim3(kHiddenDim / 8U, n_tokens), dim3(256), 0, stream>>>(
            d_hot_dn_bf16_, d_exp_h_f32_, d_vram_part_, n_tokens, qsa_ws_.d_gpu_moe);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    if (need_cpu_split) {
        XCAL_HIP_RETURN_IF_ERR(hipEventSynchronize(ev_part_ready_));

        const MoeRoutePartition& part = *h_pinned_part_;
        telemetry_.gpu_expert_evals += part.num_gpu_experts;
        telemetry_.cpu_expert_evals += part.num_cpu_experts;
        if (cfg_.enable_online_lfu && can_gpu_bf16) {
            for (uint32_t m = 0; m < part.num_gpu_experts; ++m) {
                const uint32_t eid = part.gpu_expert_ids[m];
                if (eid < kNumExperts) {
                    lfu_freq_ema_[eid] += 4U;
                    ++session_expert_counts_[eid];
                }
            }
            for (uint32_t m = 0; m < part.num_cpu_experts; ++m) {
                const uint32_t eid = part.cpu_expert_ids[m];
                if (eid < kNumExperts) {
                    lfu_freq_ema_[eid] += 4U;
                    ++session_expert_counts_[eid];
                }
            }
        }

        if (part.num_cpu_experts > 0U) {
            has_cpu_moe = true;
            if (!pack_->mtp_experts_are_q8()) {
                Bf16ExpertPtrPair ptrs[MoeRoutePartition::kMaxUnique];
                for (uint32_t m = 0; m < part.num_cpu_experts; ++m) {
                    const uint32_t eid = part.cpu_expert_ids[m];
                    ptrs[m] = Bf16ExpertPtrPair{cpu_expert_gu_bf16(eid), cpu_expert_dn_bf16(eid)};
                }
                run_cpu_bf16_moe_pool(ptrs, part.cpu_weights, part.num_cpu_experts,
                                      h_pinned_cpu_x_, n_tokens, h_pinned_cpu_out_,
                                      *cpu_bf16_ws_, cpu_pool_);
            } else {
                if (cpu_pool_ == nullptr || !cpu_q8_ws_) {
                    return hipErrorInvalidValue;
                }
                ExpertViewPair views[MoeRoutePartition::kMaxUnique];
                for (uint32_t m = 0; m < part.num_cpu_experts; ++m) {
                    const uint32_t eid = part.cpu_expert_ids[m];
                    views[m] = {pack_->mtp_expert_gate_up_q8(eid), pack_->mtp_expert_down_q8(eid)};
                }
                run_vnni_q8_moe_views(views, part.cpu_weights, part.num_cpu_experts,
                                      h_pinned_cpu_x_, n_tokens, h_pinned_cpu_out_,
                                      *cpu_q8_ws_, *cpu_pool_, false);
            }
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                qsa_ws_.d_cpu_moe, h_pinned_cpu_out_,
                static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                hipMemcpyHostToDevice, stream));
        }
    } else {
        telemetry_.gpu_expert_evals += kNumExpertsUsed * n_tokens;
    }

    if (dbg != nullptr && dbg->d_ffn_moe_out != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(moe_merge_gpu(
            has_gpu_moe ? qsa_ws_.d_gpu_moe : nullptr,
            has_cpu_moe ? qsa_ws_.d_cpu_moe : nullptr,
            nullptr, n_tokens, kHiddenDim, dbg->d_ffn_moe_out,
            nullptr, nullptr, nullptr, stream));
    }

    XCAL_HIP_RETURN_IF_ERR(moe_merge_gpu(
        has_gpu_moe ? qsa_ws_.d_gpu_moe : nullptr,
        has_cpu_moe ? qsa_ws_.d_cpu_moe : nullptr,
        qsa_ws_.d_shexp_gated, n_tokens, kHiddenDim,
        qsa_ws_.d_ffn_out, d_res_hc_mid, qsa_ws_.d_hc_inject, d_out_res_hc, stream));

    if (qdbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_ffn_out, qsa_ws_.d_ffn_out,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }
    return hipSuccess;
}

hipError_t MtpDrafter::forward_step(const int32_t* h_tokens,
                                    const float* d_h_prev,
                                    uint32_t start_pos,
                                    uint32_t n_batch,
                                    bool crop_to_last_before_ffn,
                                    bool full_vocab_logits,
                                    float* d_out_h_mtp,
                                    float* d_out_result_norm,
                                    float* d_out_logits,
                                    DraftHeadSummary* h_out_summary,
                                    MtpDebugTaps* dbg,
                                    hipStream_t stream,
                                    bool mirror_host_kv) noexcept {
    if (!initialized_ || n_batch == 0U || n_batch > cfg_.max_batch_tokens ||
        h_tokens == nullptr || d_h_prev == nullptr ||
        start_pos + n_batch > kv_cache_.max_seq) {
        return hipErrorInvalidValue;
    }

    const uint32_t n_out = (crop_to_last_before_ffn && n_batch > 1U) ? 1U : n_batch;
    if (n_out > kMaxVerifyTokens) {
        return hipErrorInvalidValue;
    }

    // 1. Host Q8_0S Token Embedding Dequantization + Fenced Async H2D
    XCAL_HIP_RETURN_IF_ERR(stage_tok_embd_h2d(h_tokens, n_batch, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_mtp_tok_embd, d_tok_embd_buf_,
            static_cast<std::size_t>(n_batch) * kHiddenDim * sizeof(float), stream));
    }

    // 2. Fused nextn.enorm + 4-stream nextn.hnorm + Concat -> nextn.eh_proj [2048, 4096]
    k_mtp_enorm_hnorm_concat<<<dim3(kHcStreams, n_batch), dim3(256), 0, stream>>>(
        d_tok_embd_buf_, kHiddenDim, d_h_prev, /*h_shift_right=*/false,
        nextn_w_.w_enorm_f32, nextn_w_.w_hnorm_f32, kRmsNormEps,
        d_eh_concat_buf_,
        dbg ? dbg->d_mtp_enorm : nullptr,
        dbg ? dbg->d_mtp_hnorm : nullptr);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    XCAL_HIP_RETURN_IF_ERR(gemv_bf16_decode_gpu(
        nextn_w_.w_eh_proj_bf16, kHiddenDim, 2U * kHiddenDim,
        d_eh_concat_buf_, n_batch * kHcStreams, d_res_hc_batch_, nullptr, 0, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_mtp_eh_proj, d_res_hc_batch_,
            static_cast<std::size_t>(n_batch) * kHcTotalWidth * sizeof(float), stream));
    }

    // 3. Pre-Attention HC Mix across all `n_batch` rows
    const HcPrecisionMode hc_prec =
        (n_batch > 8U) ? HcPrecisionMode::kForceBatchQ8 : HcPrecisionMode::kAutoLlamaCpp;
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_res_hc_batch_, n_batch, qsa_w_.hc_attn, qsa_ws_.hc_ws,
        qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject, kRmsNormEps, hc_prec, stream));

    QsaDebugOutputs* qdbg = (dbg != nullptr) ? &dbg->qsa : nullptr;
    if (qdbg != nullptr && n_out == n_batch) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_hc_attn_mixed, qsa_ws_.d_cur_mixed,
            static_cast<std::size_t>(n_batch) * kHiddenDim * sizeof(float), stream));
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_hc_attn_inject, qsa_ws_.d_hc_inject,
            static_cast<std::size_t>(n_batch) * kHcStreams * sizeof(float), stream));
    }

    // 4. Batched Catch-Up KV/kpool Append + Early Crop to Frontier Row Before MoE!
    if (crop_to_last_before_ffn && n_batch > 1U) {
        const uint32_t n_catchup = n_batch - 1U;
        XCAL_HIP_RETURN_IF_ERR(qsa_populate_kv_from_mixed_gpu(
            qsa_ws_.d_cur_mixed, start_pos, n_catchup,
            qsa_w_.attn, kv_cache_, qsa_ws_, nullptr, kRmsNormEps, stream, rope_pos_delta_));

        const float* d_frontier_mixed =
            qsa_ws_.d_cur_mixed + static_cast<std::size_t>(n_catchup) * kHiddenDim;
        const float* d_frontier_res =
            d_res_hc_batch_ + static_cast<std::size_t>(n_catchup) * kHcTotalWidth;
        const float* d_frontier_inj =
            qsa_ws_.d_hc_inject + static_cast<std::size_t>(n_catchup) * kHcStreams;

        XCAL_HIP_RETURN_IF_ERR(qsa_attention_decode_gpu(
            d_frontier_mixed, start_pos + n_catchup, 1U,
            qsa_w_.attn, kv_cache_, qsa_ws_, qsa_ws_.d_attn_out,
            nullptr, kRmsNormEps, qdbg, stream, mirror_host_kv, rope_pos_delta_));
        XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
            d_frontier_res, qsa_ws_.d_attn_out, d_frontier_inj,
            1U, qsa_ws_.d_res_hc_mid, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(qsa_attention_decode_gpu(
            qsa_ws_.d_cur_mixed, start_pos, n_batch,
            qsa_w_.attn, kv_cache_, qsa_ws_, qsa_ws_.d_attn_out,
            nullptr, kRmsNormEps, qdbg, stream, mirror_host_kv, rope_pos_delta_));
        XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
            d_res_hc_batch_, qsa_ws_.d_attn_out, qsa_ws_.d_hc_inject,
            n_batch, qsa_ws_.d_res_hc_mid, stream));
    }

    if (qdbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            qdbg->d_hc_combine_attn, qsa_ws_.d_res_hc_mid,
            static_cast<std::size_t>(n_out) * kHcTotalWidth * sizeof(float), stream));
    }

    XCAL_HIP_RETURN_IF_ERR(forward_ffn_and_head(
        qsa_ws_.d_res_hc_mid, n_out, full_vocab_logits,
        d_out_h_mtp, d_out_result_norm, d_out_logits, h_out_summary, dbg, stream));

    mtp_spec_kv_len_ = std::max(mtp_spec_kv_len_, start_pos + n_batch);
    return hipSuccess;
}

hipError_t MtpDrafter::forward_ffn_and_head(const float* d_res_hc_mid,
                                            uint32_t n_out,
                                            bool full_vocab_logits,
                                            float* d_out_h_mtp,
                                            float* d_out_result_norm,
                                            float* d_out_logits,
                                            DraftHeadSummary* h_out_summary,
                                            MtpDebugTaps* dbg,
                                            hipStream_t stream) noexcept {
    if (!initialized_ || d_res_hc_mid == nullptr || n_out == 0U || n_out > kMaxVerifyTokens) {
        return hipErrorInvalidValue;
    }

    // 5. blk.40 BF16 MoE + Shared Expert FFN on Cropped Output Rows (`n_out`, normally 1!)
    float* d_h_mtp_dst = (d_out_h_mtp != nullptr) ? d_out_h_mtp : d_chain_h_pingpong_[0];
    XCAL_HIP_RETURN_IF_ERR(run_mtp_ffn_sublayer(
        d_res_hc_mid, n_out, d_h_mtp_dst, dbg, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_h_nextn_40, d_h_mtp_dst,
            static_cast<std::size_t>(n_out) * kHcTotalWidth * sizeof(float), stream));
    }

    // 6. MTP Final Head Mixer (`blk.40.nextn.hc_head_{norm,down,up}`)
    float* d_rnorm_dst = (d_out_result_norm != nullptr) ? d_out_result_norm : d_result_norm_buf_;
    XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
        d_h_mtp_dst, n_out, nextn_w_.hc_head, qsa_ws_.hc_ws,
        d_rnorm_dst, nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_result_norm, d_rnorm_dst,
            static_cast<std::size_t>(n_out) * kHiddenDim * sizeof(float), stream));
    }

    // 7. Shared LM Head (`draft_vocab_65k[65536]` Ascending Gather or Full `248,320` Vocab)
    const uint32_t* d_rmap = full_vocab_logits ? nullptr : d_draft_vocab_65k_;
    const uint32_t n_mapped = full_vocab_logits ? 0U : kDraftVocab65KSize;
    const uint32_t vocab_len = full_vocab_logits ? kVocabSize : kDraftVocab65KSize;
    float* d_log_dst = (d_out_logits != nullptr) ? d_out_logits : d_logits_buf_;
    const float* d_lm_in =
        (dbg != nullptr && dbg->d_override_result_norm != nullptr) ? dbg->d_override_result_norm : d_rnorm_dst;

    XCAL_HIP_RETURN_IF_ERR(gemv_q8s_decode_gpu(
        d_output_w_, d_lm_in, qsa_ws_.d_x_qs, qsa_ws_.d_x_d,
        n_out, d_log_dst, d_rmap, n_mapped, stream));
    if (dbg != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(maybe_d2d(
            dbg->d_result_output, d_log_dst,
            static_cast<std::size_t>(n_out) * vocab_len * sizeof(float), stream));
    }

    // 8. Fused GPU Argmax + Exact Online-Softmax `p_max` Summary -> 16-Byte Pinned Struct
    if (h_out_summary != nullptr) {
        k_mtp_logits_stats_part<<<dim3(kLogitsStatsPartBlocks, n_out), dim3(256), 0, stream>>>(
            d_log_dst, vocab_len, d_part_max_, d_part_sum_, d_part_idx_);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        k_mtp_logits_stats_final<<<dim3(n_out), dim3(64), 0, stream>>>(
            d_part_max_, d_part_sum_, d_part_idx_, d_rmap, d_vram_summary_);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_pinned_summary_, d_vram_summary_,
            static_cast<std::size_t>(n_out) * sizeof(DraftHeadSummary),
            hipMemcpyDeviceToHost, stream));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
        for (uint32_t i = 0; i < n_out; ++i) {
            h_out_summary[i] = h_pinned_summary_[i];
        }
    }
    return hipSuccess;
}

void MtpDrafter::mark_true_kv_len(uint32_t target_kv_len) noexcept {
    mtp_true_kv_len_ = target_kv_len;
    if (mtp_spec_kv_len_ < target_kv_len) {
        mtp_spec_kv_len_ = target_kv_len;
    }
    if (ext_state_mgr_ != nullptr) {
        ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
        if (ext_state_mgr_->host_kv_mtp_synced_len() > mtp_true_kv_len_) {
            ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
        }
    }
}

// ============================================================================
// 6. Self-Chained S <= 3 Drafting, Suffix-Copy Bypass & Lossless Rejection Verify
// ============================================================================

void MtpDrafter::index_history_position(uint32_t end_idx) noexcept {
    if (end_idx < 2U || suffix_ht_.empty()) {
        return;
    }
    const uint64_t h = hash_4gram(0x53465833,
                                  token_history_[end_idx - 2U],
                                  token_history_[end_idx - 1U],
                                  token_history_[end_idx]);
    SuffixHashBucket& b = suffix_ht_[h & (kSuffixHashBuckets - 1U)];
    b.end_pos[b.next_way] = end_idx;
    b.next_way = static_cast<uint8_t>((b.next_way + 1U) & (kSuffixBucketWays - 1U));
    if (b.count < kSuffixBucketWays) {
        ++b.count;
    }
}

void MtpDrafter::rebuild_suffix_index() noexcept {
    std::fill(suffix_ht_.begin(), suffix_ht_.end(), SuffixHashBucket{});
    for (uint32_t i = 2U; i < static_cast<uint32_t>(token_history_.size()); ++i) {
        index_history_position(i);
    }
}

void MtpDrafter::record_accepted_tokens(const int32_t* tokens, uint32_t count) noexcept {
    if (tokens == nullptr || count == 0U) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        token_history_.push_back(tokens[i]);
        index_history_position(static_cast<uint32_t>(token_history_.size() - 1U));
    }
}

uint32_t MtpDrafter::match_suffix_copy(int32_t anchor_token,
                                       uint32_t max_drafts,
                                       int32_t* out_draft_tokens) const noexcept {
    const uint32_t min_n = std::clamp<uint32_t>(cfg_.suffix_min_ngram, 3U, 8U);
    const uint32_t hist_len = static_cast<uint32_t>(token_history_.size());
    if (max_drafts == 0U || out_draft_tokens == nullptr || suffix_ht_.empty() ||
        hist_len + 1U <= min_n) {
        return 0U;
    }

    const uint64_t h = hash_4gram(0x53465833,
                                  token_history_[hist_len - 2U],
                                  token_history_[hist_len - 1U],
                                  anchor_token);
    const SuffixHashBucket& b = suffix_ht_[h & (kSuffixHashBuckets - 1U)];
    if (b.count == 0U) {
        return 0U;
    }

    const uint32_t min_pos =
        (cfg_.suffix_search_window > 0U && hist_len > cfg_.suffix_search_window)
            ? (hist_len - cfg_.suffix_search_window)
            : 0U;

    uint32_t best_match_len = 0U;
    uint32_t best_end_pos = 0U;

    for (uint32_t w = 0; w < b.count; ++w) {
        const uint32_t p = b.end_pos[w];
        if (p < min_pos || p + 1U >= hist_len || p + 1U < min_n) {
            continue;
        }
        if (token_history_[p] != anchor_token) {
            continue;
        }
        const uint32_t max_back = std::min<uint32_t>({16U, p + 1U, hist_len + 1U});
        uint32_t mlen = 1U;
        while (mlen < max_back && token_history_[p - mlen] == token_history_[hist_len - mlen]) {
            ++mlen;
        }
        const uint32_t dist = hist_len - p;
        const uint32_t req_n = (dist > 8192U) ? std::max<uint32_t>(min_n, 7U) : min_n;
        if (mlen >= req_n &&
            (mlen > best_match_len || (mlen == best_match_len && p > best_end_pos))) {
            best_match_len = mlen;
            best_end_pos = p;
        }
    }

    if (best_match_len < min_n) {
        return 0U;
    }

    const uint32_t avail = hist_len - (best_end_pos + 1U);
    const uint32_t cap_by_mlen =
        (best_match_len >= cfg_.suffix_ext_min_ngram) ? max_drafts : std::min<uint32_t>(max_drafts, 3U);
    const uint32_t n_copy = std::min<uint32_t>(cap_by_mlen, avail);
    uint32_t emitted = 0U;
    for (uint32_t i = 0; i < n_copy; ++i) {
        const int32_t tok = token_history_[best_end_pos + 1U + i];
        out_draft_tokens[emitted++] = tok;
        if (tok == static_cast<int32_t>(kEosTokenId) ||
            tok == static_cast<int32_t>(kPleEosTokenId)) {
            break;
        }
    }
    return emitted;
}

bool MtpDrafter::draft(int32_t anchor_token,
                       uint32_t anchor_pos,
                       const float* h_or_d_anchor_h_tgt,
                       bool h_is_on_device,
                       MtpDraftProposal* out_proposal,
                       const MtpSamplingParams& sampling,
                       uint32_t max_steps_override,
                       hipStream_t stream) noexcept {
    if (!initialized_ || out_proposal == nullptr || h_or_d_anchor_h_tgt == nullptr) {
        return false;
    }
    *out_proposal = MtpDraftProposal{};
    if (anchor_pos >= kv_cache_.max_seq) {
        return true;
    }
    const uint32_t rem_seq = kv_cache_.max_seq - anchor_pos;
    const uint32_t s_max = std::min<uint32_t>(
        std::min<uint32_t>((max_steps_override > 0U) ? max_steps_override : cfg_.max_draft_steps,
                           kMaxDraftSteps),
        rem_seq);
    ++telemetry_.draft_rounds;

    if (s_max == 0U) {
        return true;
    }

    // 0. Ensure no leftover speculative cells above mtp_true_kv_len_ remain
    if (mtp_spec_kv_len_ > mtp_true_kv_len_) {
        if (!rollback_kv_to(mtp_true_kv_len_, stream)) {
            return false;
        }
    }

    // 1. Optional < 2 us Prefix N-gram Suffix Copy Bypass (greedy & lossless temp > 0 rejection!)
    draft_step_on_gpu_.fill(false);
    if (cfg_.enable_suffix_copy) {
        int32_t copied[kMaxDraftSteps]{};
        const uint32_t n_copied = match_suffix_copy(anchor_token, s_max, copied);
        if (n_copied > 0U) {
            out_proposal->num_drafts = n_copied;
            out_proposal->used_suffix_copy = true;
            for (uint32_t i = 0; i < n_copied; ++i) {
                out_proposal->tokens[i] = copied[i];
                out_proposal->top1_probs[i] = 1.0f;
                out_proposal->sampled_q_probs[i] = 1.0f;
            }
            unflushed_suffix_anchor_.token_id = anchor_token;
            unflushed_suffix_anchor_.pos = anchor_pos;
            if (h_is_on_device) {
                if (hipMemcpyAsync(unflushed_suffix_anchor_.h_prev.data(), h_or_d_anchor_h_tgt,
                                   kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
            } else {
                std::memcpy(unflushed_suffix_anchor_.h_prev.data(),
                            h_or_d_anchor_h_tgt, kHcTotalWidth * sizeof(float));
            }
            has_unflushed_suffix_anchor_ = true;
            ++telemetry_.suffix_copy_hits;
            telemetry_.total_drafts_proposed += n_copied;
            return true;
        }
    }

    // 2. Step i = 0: Batched Deferred True-h_tgt Catch-Up + Early MoE Crop to Frontier Row!
    //    If catchup_queue_ exceeds max_batch_tokens - 1 (e.g. after consecutive suffix-copy hits),
    //    drain leading chunks via store-only KV populate first.
    while (catchup_queue_.size() + 1U > cfg_.max_batch_tokens) {
        const uint32_t drain = std::min<uint32_t>(
            cfg_.max_batch_tokens, static_cast<uint32_t>(catchup_queue_.size()) - 1U);
        if (!drain_catchup_prefix(drain, stream)) {
            return false;
        }
        out_proposal->catchup_flushed += drain;
    }

    const uint32_t n_catchup = static_cast<uint32_t>(catchup_queue_.size());
    const uint32_t b0_count = n_catchup + 1U;
    if (b0_count > 64U || b0_count > cfg_.max_batch_tokens) {
        return false;
    }
    const uint32_t b0_start_pos = (n_catchup > 0U) ? catchup_queue_[0].pos : anchor_pos;

    int32_t b0_tokens[64]{};
    for (uint32_t r = 0; r < n_catchup; ++r) {
        b0_tokens[r] = catchup_queue_[r].token_id;
        if (hipMemcpyAsync(d_h_prev_buf_ + static_cast<std::size_t>(r) * kHcTotalWidth,
                           catchup_queue_[r].h_prev.data(),
                           kHcTotalWidth * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return false;
        }
    }
    b0_tokens[n_catchup] = anchor_token;
    if (hipMemcpyAsync(d_h_prev_buf_ + static_cast<std::size_t>(n_catchup) * kHcTotalWidth,
                       h_or_d_anchor_h_tgt,
                       kHcTotalWidth * sizeof(float),
                       h_is_on_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }

    const bool full_vocab = !cfg_.use_draft_vocab_65k;
    const uint32_t vocab_len = full_vocab ? kVocabSize : kDraftVocab65KSize;
    const uint32_t* h_rmap = full_vocab ? nullptr : h_draft_vocab_65k_;

    // D3-P1-1 (A): If speculative steps will cross vram_kv_cap and wrap onto VRAM slots 0..k,
    // ensure historical blk.40 KV is mirrored to host_kv once BEFORE overwriting VRAM slots!
    const bool draft_crosses_wrap =
        (kv_cache_.h_k_host_kv != nullptr && kv_cache_.h_v_host_kv != nullptr &&
         kv_cache_.vram_kv_cap > 0U && (anchor_pos + s_max) > kv_cache_.vram_kv_cap);
    if (draft_crosses_wrap) {
        if (ext_state_mgr_ != nullptr) {
            ext_state_mgr_->flush_host_kv_backfill();
        }
        const uint32_t synced_mtp =
            (ext_state_mgr_ != nullptr) ? ext_state_mgr_->host_kv_mtp_synced_len() : 0U;
        if (b0_start_pos > synced_mtp) {
            const uint32_t win = kv_cache_.vram_kv_cap;
            const uint32_t min_live = (b0_start_pos > win) ? (b0_start_pos - win) : 0U;
            const uint32_t m_from = std::max(synced_mtp, min_live);
            if (m_from < b0_start_pos) {
                if (mirror_qsa_kv_range_to_host(kv_cache_, m_from, b0_start_pos - m_from, stream) != hipSuccess) {
                    return false;
                }
            }
            if (ext_state_mgr_ != nullptr) {
                ext_state_mgr_->mark_mtp_host_kv_synced(b0_start_pos);
            }
        }
    }

    // Maps a T=1.0 confidence threshold `th` into exact temperature-scaled `p_max(T)` space
    // under a K=4 tail competition model: th(T) = 1 / (1 + K * ((1-th)/(K*th))^(1/T)).
    // Identity at T=1.0 (0.55->0.55); at T=0.3 maps 0.55->0.980 matching greedy draft length!
    auto scale_min_p_for_temp = [](float th, float temp) noexcept -> float {
        if (th <= 0.0f || th >= 1.0f || temp <= 0.0f) {
            return th;
        }
        constexpr double kTailCompetitors = 4.0;
        const double ratio = (1.0 - static_cast<double>(th)) /
                             (kTailCompetitors * static_cast<double>(th));
        const double scaled = kTailCompetitors * std::pow(ratio, 1.0 / static_cast<double>(temp));
        return static_cast<float>(1.0 / (1.0 + scaled));
    };

    // 3. Self-Chained Loop i = 0 .. s_max - 1 (with step >= 3 high-confidence adaptive gate)
    draft_vocab_len_ = vocab_len;
    const bool is_stochastic = (sampling.temperature > 0.0f);
    const bool use_penalties = (penalty_counts_ready_ && sampling.has_penalties());
    const float eff_ext_prev_min_p = is_stochastic
                                         ? scale_min_p_for_temp(cfg_.draft_ext_prev_min_p, sampling.temperature)
                                         : cfg_.draft_ext_prev_min_p;
    const float eff_base_min_p = is_stochastic
                                     ? scale_min_p_for_temp(cfg_.draft_min_p_threshold, sampling.temperature)
                                     : cfg_.draft_min_p_threshold;
    const float eff_ext_min_p = is_stochastic
                                    ? scale_min_p_for_temp(cfg_.draft_ext_min_p, sampling.temperature)
                                    : cfg_.draft_ext_min_p;
    const uint32_t* d_rmap = full_vocab ? nullptr : d_draft_vocab_65k_;
    float min_prior_p = 1.0f;
    for (uint32_t step = 0; step < s_max; ++step) {
        if (step >= 3U && eff_ext_prev_min_p > 0.0f &&
            min_prior_p < eff_ext_prev_min_p) {
            out_proposal->stopped_by_min_p = true;
            ++telemetry_.min_p_early_stops;
            break;
        }
        DraftHeadSummary sum{};
        float* d_h_out = d_chain_h_pingpong_[step & 1U];
        float* d_step_logits = is_stochastic
                                   ? (d_logits_buf_ + static_cast<std::size_t>(step) * vocab_len)
                                   : d_logits_buf_;
        DraftHeadSummary* opt_sum_ptr = (is_stochastic || use_penalties) ? nullptr : &sum;

        if (step == 0U) {
            const bool mirror_b0 = draft_crosses_wrap;
            if (forward_step(b0_tokens, d_h_prev_buf_, b0_start_pos, b0_count,
                             /*crop_to_last_before_ffn=*/(b0_count > 1U),
                             full_vocab, d_h_out, d_result_norm_buf_, d_step_logits,
                             opt_sum_ptr, nullptr, stream, mirror_b0) != hipSuccess) {
                return false;
            }
            if (mirror_b0 && b0_count > 1U) {
                if (mirror_qsa_kv_range_to_host(kv_cache_, b0_start_pos, b0_count - 1U, stream) != hipSuccess) {
                    return false;
                }
            }
            catchup_queue_.clear();
            has_unflushed_suffix_anchor_ = false;
            out_proposal->catchup_flushed += n_catchup;
            // All b0_count rows (including anchor_pos) used 100% true h_tgt!
            mtp_true_kv_len_ = anchor_pos + 1U;
            if (ext_state_mgr_ != nullptr) {
                ext_state_mgr_->set_mtp_kv_len(mtp_true_kv_len_);
                if (mirror_b0) {
                    ext_state_mgr_->mark_mtp_host_kv_synced(mtp_true_kv_len_);
                }
            }
        } else {
            const int32_t prev_draft = out_proposal->tokens[step - 1U];
            const float* d_prev_h_mtp = d_chain_h_pingpong_[(step - 1U) & 1U];
            if (forward_step(&prev_draft, d_prev_h_mtp, anchor_pos + step, 1U,
                             /*crop_to_last_before_ffn=*/false,
                             full_vocab, d_h_out, d_result_norm_buf_, d_step_logits,
                             opt_sum_ptr, nullptr, stream, /*mirror_host_kv=*/false) != hipSuccess) {
                return false;
            }
        }

        int32_t chosen_tok = sum.token_id;
        float chosen_q = 1.0f;
        float step_p_max = sum.p_max;

        if (!is_stochastic && use_penalties) {
            const GpuPenaltyParams pen = make_gpu_penalty_params(
                sampling, out_proposal->tokens.data(), step, /*per_row_progressive=*/false);
            if (gpu_greedy_argmax_penalized(d_step_logits, 1U, vocab_len, d_rmap, pen,
                                            gpu_sampler_ws_, stream) != hipSuccess ||
                hipMemcpyAsync(h_pinned_descs_, gpu_sampler_ws_.d_descs,
                               sizeof(GpuFilteredDistDesc), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            chosen_tok = static_cast<int32_t>(h_pinned_descs_[0].argmax_tok);
            step_p_max = h_pinned_descs_[0].p_max_t;
        } else if (is_stochastic) {
            const double u_draw = next_uniform01(&internal_rng_state_);
            GpuSamplingConfig gcfg{};
            gcfg.temperature = sampling.temperature;
            gcfg.top_k = sampling.top_k;
            gcfg.top_p = sampling.top_p;
            gcfg.min_p = sampling.min_p;
            gcfg.penalty = make_gpu_penalty_params(
                sampling, out_proposal->tokens.data(), step, /*per_row_progressive=*/false);

            if (gpu_sample_draft_step(d_step_logits, vocab_len, d_rmap, step, gcfg, u_draw,
                                      gpu_sampler_ws_, stream) != hipSuccess ||
                hipMemcpyAsync(h_pinned_draft_res_, gpu_sampler_ws_.d_draft_out,
                               sizeof(GpuSampleDraftResult), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }

            if (h_pinned_draft_res_->needs_cpu_fallback == 0U) {
                chosen_tok = h_pinned_draft_res_->token_id;
                chosen_q = h_pinned_draft_res_->sampled_q;
                step_p_max = h_pinned_draft_res_->p_max_t;
                draft_step_on_gpu_[step] = true;
            } else {
                // Rare pathological bin fallback (>2048 items in 1 bin) -> exact CPU path
                if (static_cast<std::size_t>(vocab_len) > pinned_draft_logits_cap_) {
                    return false;
                }
                if (hipMemcpyAsync(h_pinned_draft_logits_, d_step_logits,
                                   static_cast<std::size_t>(vocab_len) * sizeof(float),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
                float cpu_p_max_t = 0.0f;
                const uint16_t* h_cnts = use_penalties ? h_token_counts_.data() : nullptr;
                build_filtered_distribution(h_pinned_draft_logits_, vocab_len, h_rmap,
                                            sampling, &draft_q_full_probs_[step],
                                            nullptr, &cpu_p_max_t,
                                            h_cnts, out_proposal->tokens.data(), step);
                chosen_tok = sample_categorical_u(draft_q_full_probs_[step].data(), kVocabSize, u_draw);
                chosen_q = draft_q_full_probs_[step][static_cast<uint32_t>(chosen_tok)];
                step_p_max = cpu_p_max_t;
                draft_step_on_gpu_[step] = false;
            }
        }

        // Draft min-p confidence early stop (temperature-calibrated p_max(T) for T > 0!)
        const float step_min_p =
            (step >= 3U) ? std::max(eff_base_min_p, eff_ext_min_p) : eff_base_min_p;
        if (step_min_p > 0.0f && step_p_max < step_min_p) {
            out_proposal->stopped_by_min_p = true;
            ++telemetry_.min_p_early_stops;
            if (mtp_spec_kv_len_ > mtp_true_kv_len_) {
                (void)rollback_kv_to(mtp_true_kv_len_, stream);
            }
            break;
        }

        if (step_p_max < min_prior_p) {
            min_prior_p = step_p_max;
        }
        out_proposal->tokens[step] = chosen_tok;
        out_proposal->top1_probs[step] = step_p_max;
        out_proposal->sampled_q_probs[step] = chosen_q;
        out_proposal->num_drafts = step + 1U;
        ++telemetry_.total_drafts_proposed;

        // Do not self-chain past EOS / EOT control tokens, or off a low-prob stochastic draw
        // (keeping `chosen_tok` itself preserves 100% lossless target distribution!).
        if (chosen_tok == static_cast<int32_t>(kEosTokenId) ||
            chosen_tok == static_cast<int32_t>(kPleEosTokenId) ||
            (is_stochastic && step_min_p > 0.0f && chosen_q < 0.5f * step_min_p)) {
            break;
        }
    }

    step_gpu_hot_lfu();
    return true;
}

void MtpDrafter::adapt_gpu_hot_from_counts(const uint32_t* counts_256) noexcept {
    if (counts_256 == nullptr || active_gpu_slots_ == 0U ||
        active_gpu_slots_ >= kNumExperts || pack_ == nullptr ||
        pack_->mtp_experts_are_q8() || d_hot_gu_bf16_ == nullptr ||
        d_hot_dn_bf16_ == nullptr || stream_lfu_sdma_ == nullptr) {
        return;
    }
    if (lfu_dma_pending_ && ev_lfu_sdma_ != nullptr) {
        (void)hipEventSynchronize(ev_lfu_sdma_);
        lfu_dma_pending_ = false;
        lfu_compute_acquire_pending_ = true;
    }
    uint32_t max_c = 1U;
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        if (counts_256[e] > max_c) max_c = counts_256[e];
    }
    if (max_c == 0U) return;
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        lfu_freq_ema_[e] = (counts_256[e] * 64U) / max_c;
    }
    std::array<uint32_t, kNumExperts> order{};
    for (uint32_t e = 0; e < kNumExperts; ++e) order[e] = e;
    std::partial_sort(order.begin(), order.begin() + active_gpu_slots_, order.end(),
                      [&](uint32_t a, uint32_t b) { return (counts_256[a] != counts_256[b]) ? (counts_256[a] > counts_256[b]) : (a < b); });
    std::array<bool, kNumExperts> want{};
    for (uint32_t i = 0; i < active_gpu_slots_; ++i) {
        if (counts_256[order[i]] > 0U) want[order[i]] = true;
    }
    std::vector<uint32_t> to_load;
    for (uint32_t i = 0; i < active_gpu_slots_; ++i) {
        const uint32_t e = order[i];
        if (want[e] && h_vram_slot_map_[e] < 0) to_load.push_back(e);
    }
    if (to_load.empty()) return;
    std::vector<uint32_t> vic_slots;
    for (uint32_t s = 0; s < active_gpu_slots_; ++s) {
        const int16_t ve = slot_to_expert_[s];
        if (ve < 0 || !want[static_cast<uint32_t>(ve)]) vic_slots.push_back(s);
    }
    const std::size_t n_sw = std::min(to_load.size(), vic_slots.size());
    constexpr std::size_t gu_elems = 2ULL * kExpertFfnDim * kHiddenDim;
    constexpr std::size_t dn_elems = static_cast<std::size_t>(kHiddenDim) * kExpertFfnDim;
    for (std::size_t i = 0; i < n_sw; ++i) {
        const uint32_t ne = to_load[i];
        const uint32_t slot = vic_slots[i];
        const int16_t ve = slot_to_expert_[slot];
        if (hipMemcpyAsync(d_hot_gu_bf16_ + static_cast<std::size_t>(slot) * gu_elems,
                           cpu_expert_gu_bf16(ne), kMtpExpertBf16GateUpBytes,
                           hipMemcpyHostToDevice, stream_lfu_sdma_) != hipSuccess ||
            hipMemcpyAsync(d_hot_dn_bf16_ + static_cast<std::size_t>(slot) * dn_elems,
                           cpu_expert_dn_bf16(ne), kMtpExpertBf16DownBytes,
                           hipMemcpyHostToDevice, stream_lfu_sdma_) != hipSuccess) {
            break;
        }
        if (ve >= 0 && ve < static_cast<int16_t>(kNumExperts)) {
            h_vram_slot_map_[static_cast<uint32_t>(ve)] = -1;
        }
        h_vram_slot_map_[ne] = static_cast<int16_t>(slot);
        slot_to_expert_[slot] = static_cast<int16_t>(ne);
    }
    if (hipMemcpyAsync(d_vram_slot_map_, h_vram_slot_map_.data(),
                       kNumExperts * sizeof(int16_t),
                       hipMemcpyHostToDevice, stream_lfu_sdma_) == hipSuccess &&
        ev_lfu_sdma_ != nullptr &&
        hipEventRecord(ev_lfu_sdma_, stream_lfu_sdma_) == hipSuccess) {
        lfu_dma_pending_ = true;
        lfu_compute_acquire_pending_ = true;
    }
    lfu_step_clock_ = 16U;
}

void MtpDrafter::step_gpu_hot_lfu() noexcept {
    if (!cfg_.enable_online_lfu || active_gpu_slots_ == 0U ||
        active_gpu_slots_ >= kNumExperts || pack_ == nullptr ||
        pack_->mtp_experts_are_q8() || d_hot_gu_bf16_ == nullptr ||
        d_hot_dn_bf16_ == nullptr || stream_lfu_sdma_ == nullptr ||
        lfu_dma_pending_) {
        return;
    }
    ++lfu_step_clock_;
    const uint32_t kMaxSwapsPerStep = (lfu_step_clock_ <= 16U) ? 2U : 1U;
    constexpr std::size_t gu_elems = 2ULL * kExpertFfnDim * kHiddenDim;
    constexpr std::size_t dn_elems = static_cast<std::size_t>(kHiddenDim) * kExpertFfnDim;
    uint32_t swapped = 0U;
    for (uint32_t sw = 0; sw < kMaxSwapsPerStep; ++sw) {
        int32_t best_cold = -1;
        uint32_t best_cold_f = 0U;
        int32_t best_vic_slot = -1;
        uint32_t best_vic_f = UINT32_MAX;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            if (h_vram_slot_map_[e] < 0) {
                if (lfu_freq_ema_[e] > best_cold_f) {
                    best_cold_f = lfu_freq_ema_[e];
                    best_cold = static_cast<int32_t>(e);
                }
            }
        }
        for (uint32_t s = 0; s < active_gpu_slots_; ++s) {
            const int16_t ve = slot_to_expert_[s];
            const uint32_t vf = (ve >= 0 && ve < static_cast<int16_t>(kNumExperts))
                                    ? lfu_freq_ema_[static_cast<uint32_t>(ve)]
                                    : 0U;
            if (vf < best_vic_f) {
                best_vic_f = vf;
                best_vic_slot = static_cast<int32_t>(s);
            }
        }
        if (best_cold < 0 || best_vic_slot < 0 || best_cold_f < 6U ||
            best_cold_f < best_vic_f + 4U) {
            break;
        }
        const uint32_t ne = static_cast<uint32_t>(best_cold);
        const uint32_t slot = static_cast<uint32_t>(best_vic_slot);
        const int16_t ve = slot_to_expert_[slot];
        if (hipMemcpyAsync(d_hot_gu_bf16_ + static_cast<std::size_t>(slot) * gu_elems,
                           cpu_expert_gu_bf16(ne),
                           kMtpExpertBf16GateUpBytes,
                           hipMemcpyHostToDevice,
                           stream_lfu_sdma_) != hipSuccess ||
            hipMemcpyAsync(d_hot_dn_bf16_ + static_cast<std::size_t>(slot) * dn_elems,
                           cpu_expert_dn_bf16(ne),
                           kMtpExpertBf16DownBytes,
                           hipMemcpyHostToDevice,
                           stream_lfu_sdma_) != hipSuccess) {
            break;
        }
        if (ve >= 0 && ve < static_cast<int16_t>(kNumExperts)) {
            h_vram_slot_map_[static_cast<uint32_t>(ve)] = -1;
        }
        h_vram_slot_map_[ne] = static_cast<int16_t>(slot);
        slot_to_expert_[slot] = static_cast<int16_t>(ne);
        ++swapped;
    }
    if (swapped > 0U) {
        if (hipMemcpyAsync(d_vram_slot_map_, h_vram_slot_map_.data(),
                           kNumExperts * sizeof(int16_t),
                           hipMemcpyHostToDevice, stream_lfu_sdma_) == hipSuccess &&
            hipEventRecord(ev_lfu_sdma_, stream_lfu_sdma_) == hipSuccess) {
            lfu_dma_pending_ = true;
            lfu_compute_acquire_pending_ = true;
        }
    }
    if ((lfu_step_clock_ & 15ULL) == 0ULL) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            lfu_freq_ema_[e] = (lfu_freq_ema_[e] * 15U) >> 4U;
        }
    }
}

bool MtpDrafter::verify_and_accept(int32_t anchor_token,
                                   uint32_t anchor_pos,
                                   const float* h_or_d_anchor_h_tgt,
                                   bool anchor_h_on_device,
                                   const MtpDraftProposal& proposal,
                                   const float* h_or_d_target_logits,
                                   bool logits_on_device,
                                   const float* h_or_d_target_h_nextn,
                                   bool h_nextn_on_device,
                                   const MtpSamplingParams& sampling,
                                   MtpVerifyResult* out_result,
                                   uint64_t* inout_rng_state,
                                   hipStream_t stream) noexcept {
    const uint32_t s_act = proposal.num_drafts;
    if (!initialized_ || out_result == nullptr || s_act > kMaxDraftSteps ||
        h_or_d_target_logits == nullptr || h_or_d_target_h_nextn == nullptr) {
        return false;
    }

    *out_result = MtpVerifyResult{};
    out_result->num_drafts_submitted = s_act;
    const uint32_t k_verify = 1U + s_act;
    uint64_t* rng = (inout_rng_state != nullptr) ? inout_rng_state : &internal_rng_state_;

    // 1. Rewind any speculative blk.40 KV cells written by self-chained steps i >= 1
    if (mtp_spec_kv_len_ > mtp_true_kv_len_) {
        if (!rollback_kv_to(mtp_true_kv_len_, stream)) {
            return false;
        }
    }

    // 2. Lossless Greedy or Stochastic Rejection Sampling over Full 248,320-Vocab Target Logits
    uint32_t accepted = 0U;
    int32_t bonus_tok = 0;

    const bool use_penalties = (penalty_counts_ready_ && sampling.has_penalties());

    if (sampling.temperature <= 0.0f) {
        int32_t target_top1[kMaxVerifyTokens]{};
        if (logits_on_device) {
            if (use_penalties) {
                const GpuPenaltyParams pen = make_gpu_penalty_params(
                    sampling, proposal.tokens.data(), s_act, /*per_row_progressive=*/true);
                if (gpu_greedy_argmax_penalized(h_or_d_target_logits, k_verify, kVocabSize,
                                                nullptr, pen, gpu_sampler_ws_, stream) != hipSuccess ||
                    hipMemcpyAsync(h_pinned_descs_, gpu_sampler_ws_.d_descs,
                                   static_cast<std::size_t>(k_verify) * sizeof(GpuFilteredDistDesc),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
                for (uint32_t k = 0U; k < k_verify; ++k) {
                    target_top1[k] = static_cast<int32_t>(h_pinned_descs_[k].argmax_tok);
                }
            } else {
                k_mtp_logits_stats_part<<<dim3(kLogitsStatsPartBlocks, k_verify), dim3(256), 0, stream>>>(
                    h_or_d_target_logits, kVocabSize, d_part_max_, d_part_sum_, d_part_idx_);
                if (hipGetLastError() != hipSuccess) return false;
                k_mtp_logits_stats_final<<<dim3(k_verify), dim3(64), 0, stream>>>(
                    d_part_max_, d_part_sum_, d_part_idx_, nullptr, d_vram_summary_);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_pinned_summary_, d_vram_summary_,
                                   static_cast<std::size_t>(k_verify) * sizeof(DraftHeadSummary),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
                for (uint32_t k = 0; k < k_verify; ++k) {
                    target_top1[k] = h_pinned_summary_[k].token_id;
                }
            }
        } else {
            const uint16_t* h_cnts = use_penalties ? h_token_counts_.data() : nullptr;
            for (uint32_t k = 0; k < k_verify; ++k) {
                const float* row = h_or_d_target_logits + static_cast<std::size_t>(k) * kVocabSize;
                float best_v = apply_host_penalties(row[0], 0U, sampling, h_cnts, proposal.tokens.data(), k);
                int32_t best_i = 0;
                for (uint32_t v = 1U; v < kVocabSize; ++v) {
                    const float lv = apply_host_penalties(row[v], v, sampling, h_cnts, proposal.tokens.data(), k);
                    if (lv > best_v) {
                        best_v = lv;
                        best_i = static_cast<int32_t>(v);
                    }
                }
                target_top1[k] = best_i;
            }
        }

        for (uint32_t i = 0; i < s_act; ++i) {
            if (proposal.tokens[i] == target_top1[i]) {
                out_result->emitted_tokens[accepted] = proposal.tokens[i];
                ++accepted;
            } else {
                bonus_tok = target_top1[i];
                break;
            }
        }
        if (accepted == s_act) {
            bonus_tok = target_top1[s_act];
        }
    } else {
        bool gpu_verify_done = false;
        bool can_gpu_verify = logits_on_device;
        if (can_gpu_verify && !proposal.used_suffix_copy) {
            for (uint32_t i = 0U; i < s_act; ++i) {
                if (!draft_step_on_gpu_[i]) {
                    can_gpu_verify = false;
                    break;
                }
            }
        }

        if (can_gpu_verify) {
            GpuSamplingConfig gcfg{};
            gcfg.temperature = sampling.temperature;
            gcfg.top_k = sampling.top_k;
            gcfg.top_p = sampling.top_p;
            gcfg.min_p = sampling.min_p;
            gcfg.penalty = make_gpu_penalty_params(
                sampling, proposal.tokens.data(), s_act, /*per_row_progressive=*/true);

            GpuVerifyRejectArgs vargs{};
            vargs.s_act = s_act;
            vargs.used_suffix_copy = proposal.used_suffix_copy ? 1U : 0U;
            uint64_t tmp_rng = *rng;
            for (uint32_t i = 0U; i < s_act; ++i) {
                vargs.proposal_tokens[i] = proposal.tokens[i];
                vargs.u_acc[i] = next_uniform01(&tmp_rng);
                uint64_t tmp_b = tmp_rng;
                vargs.u_bonus_at[i] = next_uniform01(&tmp_b);
            }
            vargs.u_bonus_at[s_act] = next_uniform01(&tmp_rng);

            const uint32_t* d_draft_rmap =
                (draft_vocab_len_ == kDraftVocab65KSize) ? d_draft_vocab_65k_ : nullptr;
            float* d_q_full_scratch =
                d_logits_buf_ + static_cast<std::size_t>(kMaxDraftSteps) * kVocabSize;

            if (gpu_verify_and_accept_stochastic(h_or_d_target_logits,
                                                 d_logits_buf_,
                                                 draft_vocab_len_,
                                                 d_draft_rmap,
                                                 d_q_full_scratch,
                                                 gcfg,
                                                 vargs,
                                                 gpu_sampler_ws_,
                                                 stream) != hipSuccess ||
                hipMemcpyAsync(h_pinned_verify_res_, gpu_sampler_ws_.d_verify_out,
                               sizeof(GpuVerifyRejectResult), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }

            if (h_pinned_verify_res_->needs_cpu_fallback == 0U) {
                accepted = h_pinned_verify_res_->num_accepted;
                bonus_tok = h_pinned_verify_res_->bonus_token;
                for (uint32_t i = 0U; i < accepted; ++i) {
                    out_result->emitted_tokens[i] = h_pinned_verify_res_->emitted_tokens[i];
                }
                const uint32_t rng_draws = (accepted < s_act) ? (accepted + 2U) : (s_act + 1U);
                for (uint32_t d = 0U; d < rng_draws; ++d) {
                    (void)next_uniform01(rng);
                }
                gpu_verify_done = true;
            }
        }

        if (!gpu_verify_done) {
            // Host-side logits or rare pathological bin fallback -> exact CPU path
            if (!proposal.used_suffix_copy) {
                const uint32_t* h_rmap =
                    (draft_vocab_len_ == kDraftVocab65KSize) ? h_draft_vocab_65k_ : nullptr;
                for (uint32_t i = 0U; i < s_act; ++i) {
                    if (draft_step_on_gpu_[i]) {
                        if (static_cast<std::size_t>(draft_vocab_len_) > pinned_draft_logits_cap_) {
                            return false;
                        }
                        if (hipMemcpyAsync(h_pinned_draft_logits_,
                                           d_logits_buf_ + static_cast<std::size_t>(i) * draft_vocab_len_,
                                           static_cast<std::size_t>(draft_vocab_len_) * sizeof(float),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return false;
                        }
                        const uint16_t* h_cnts = use_penalties ? h_token_counts_.data() : nullptr;
                        build_filtered_distribution(h_pinned_draft_logits_, draft_vocab_len_, h_rmap,
                                                    sampling, &draft_q_full_probs_[i],
                                                    nullptr, nullptr, h_cnts, proposal.tokens.data(), i);
                    }
                }
            }

            std::vector<float> host_tgt_logits;
            const float* tgt_logits_ptr = h_or_d_target_logits;
            if (logits_on_device) {
                host_tgt_logits.resize(static_cast<std::size_t>(k_verify) * kVocabSize);
                if (hipMemcpyAsync(host_tgt_logits.data(), h_or_d_target_logits,
                                   host_tgt_logits.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
                tgt_logits_ptr = host_tgt_logits.data();
            }

            std::vector<float> p_dist(kVocabSize);
            std::vector<float> resid_dist(kVocabSize);

            const uint16_t* h_cnts = use_penalties ? h_token_counts_.data() : nullptr;
            for (uint32_t i = 0; i < s_act; ++i) {
                build_filtered_distribution(tgt_logits_ptr + static_cast<std::size_t>(i) * kVocabSize,
                                            kVocabSize, nullptr, sampling, &p_dist,
                                            nullptr, nullptr, h_cnts, proposal.tokens.data(), i);
                const uint32_t x = static_cast<uint32_t>(proposal.tokens[i]);
                const double p_x = static_cast<double>(p_dist[x]);

                if (proposal.used_suffix_copy) {
                    const double u_i = next_uniform01(rng);
                    if ((1.0 - p_x) < 1.0e-7 || u_i < p_x) {
                        out_result->emitted_tokens[accepted] = static_cast<int32_t>(x);
                        ++accepted;
                    } else {
                        double r_sum = 0.0;
                        for (uint32_t v = 0; v < kVocabSize; ++v) {
                            const float rv = (v == x) ? 0.0f : p_dist[v];
                            resid_dist[v] = rv;
                            r_sum += static_cast<double>(rv);
                        }
                        if (r_sum > 1.0e-12) {
                            const float inv_r = static_cast<float>(1.0 / r_sum);
                            for (uint32_t v = 0; v < kVocabSize; ++v) resid_dist[v] *= inv_r;
                            bonus_tok = sample_categorical(resid_dist.data(), kVocabSize, rng);
                        } else {
                            bonus_tok = sample_categorical(p_dist.data(), kVocabSize, rng);
                        }
                        break;
                    }
                } else {
                    const auto& q_dist = draft_q_full_probs_[i];
                    const double q_x = (q_dist.size() == kVocabSize)
                                           ? static_cast<double>(q_dist[x])
                                           : static_cast<double>(proposal.sampled_q_probs[i]);
                    const double accept_prob = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : 0.0;

                    if (next_uniform01(rng) < accept_prob) {
                        out_result->emitted_tokens[accepted] = static_cast<int32_t>(x);
                        ++accepted;
                    } else {
                        // Exact residual distribution r(v) = normalize(max(0, p(v) - q(v)))
                        double r_sum = 0.0;
                        for (uint32_t v = 0; v < kVocabSize; ++v) {
                            const float q_v = (q_dist.size() == kVocabSize) ? q_dist[v] : 0.0f;
                            const float diff = std::max(0.0f, p_dist[v] - q_v);
                            resid_dist[v] = diff;
                            r_sum += static_cast<double>(diff);
                        }
                        if (r_sum > 1.0e-12) {
                            const float inv_r = static_cast<float>(1.0 / r_sum);
                            for (uint32_t v = 0; v < kVocabSize; ++v) resid_dist[v] *= inv_r;
                            bonus_tok = sample_categorical(resid_dist.data(), kVocabSize, rng);
                        } else {
                            bonus_tok = sample_categorical(p_dist.data(), kVocabSize, rng);
                        }
                        break;
                    }
                }
            }

            if (accepted == s_act) {
                build_filtered_distribution(
                    tgt_logits_ptr + static_cast<std::size_t>(s_act) * kVocabSize,
                    kVocabSize, nullptr, sampling, &p_dist,
                    nullptr, nullptr, h_cnts, proposal.tokens.data(), s_act);
                bonus_tok = sample_categorical(p_dist.data(), kVocabSize, rng);
            }
        }
    }

    out_result->num_drafts_accepted = accepted;
    out_result->num_rejected = s_act - accepted;
    out_result->bonus_token = bonus_tok;
    out_result->emitted_tokens[accepted] = bonus_tok;
    out_result->num_emitted = accepted + 1U;

    telemetry_.total_drafts_accepted += accepted;
    telemetry_.total_tokens_emitted += out_result->num_emitted;

    // 3. Record confirmed tokens into suffix-copy history & queue true-h_tgt catch-up pairs
    record_accepted_tokens(&anchor_token, 1U);
    if (accepted > 0U) {
        record_accepted_tokens(proposal.tokens.data(), accepted);
    }

    if (proposal.used_suffix_copy) {
        if (has_unflushed_suffix_anchor_) {
            catchup_queue_.push_back(unflushed_suffix_anchor_);
            has_unflushed_suffix_anchor_ = false;
        } else if (h_or_d_anchor_h_tgt != nullptr) {
            CatchupEntry ce{};
            ce.token_id = anchor_token;
            ce.pos = anchor_pos;
            if (anchor_h_on_device) {
                if (hipMemcpyAsync(ce.h_prev.data(), h_or_d_anchor_h_tgt,
                                   kHcTotalWidth * sizeof(float),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
            } else {
                std::memcpy(ce.h_prev.data(), h_or_d_anchor_h_tgt, kHcTotalWidth * sizeof(float));
            }
            catchup_queue_.push_back(ce);
        }
    }

    if (accepted > 0U) {
        for (uint32_t j = 0; j < accepted; ++j) {
            CatchupEntry ce{};
            ce.token_id = proposal.tokens[j];
            ce.pos = anchor_pos + 1U + j;
            const float* src_h =
                h_or_d_target_h_nextn + static_cast<std::size_t>(j) * kHcTotalWidth;
            if (h_nextn_on_device) {
                if (hipMemcpyAsync(ce.h_prev.data(), src_h, kHcTotalWidth * sizeof(float),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return false;
                }
            } else {
                std::memcpy(ce.h_prev.data(), src_h, kHcTotalWidth * sizeof(float));
            }
            catchup_queue_.push_back(ce);
        }
        if (h_nextn_on_device && hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    }

    return true;
}

}  // namespace xcal
