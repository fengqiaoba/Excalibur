#include "xcal/hip_ops.hpp"
#include "src/hip/hip_utils.hpp"

namespace xcal {

namespace {

using namespace hip_detail;

#if defined(__HIP_DEVICE_COMPILE__)
inline constexpr float kFp16MinNormal = 6.103515625e-5f;  // 2^-14 (exact llama.cpp clamp)

// Helper: computes 256-way Softmax + Top-8 descending + renorm for 1 token inside a 256-thread WG
XCAL_DEVICE XCAL_ALWAYS_INLINE void route_one_token_256(
    const float* __restrict__ tok_logits,
    uint32_t tid,
    uint32_t wave_id,
    uint32_t lane,
    float s_red[8],
    int32_t s_id_red[8],
    int32_t out_ids_8[8],
    float out_wnorm_8[8]) noexcept {
    const float logit = tok_logits[tid];

    // 1. Block-wide max(logit)
    float wmax = wave32_max_f32(logit);
    if (lane == 0U) {
        s_red[wave_id] = wmax;
    }
    __syncthreads();
    if (wave_id == 0U) {
        float bmax = (lane < 8U) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
        }
        if (lane == 0U) {
            s_red[0] = bmax;
        }
    }
    __syncthreads();
    const float max_logit = s_red[0];

    // 2. Block-wide sum(exp(logit - max_logit)) -> exact 256-way Softmax probability
    const float ex = expf(logit - max_logit);
    float wsum = wave32_sum_f32(ex);
    if (lane == 0U) {
        s_red[wave_id] = wsum;
    }
    __syncthreads();
    if (wave_id == 0U) {
        float bsum = (lane < 8U) ? s_red[lane] : 0.0f;
        bsum = subwave_sum_f32<8>(bsum);
        if (lane == 0U) {
            s_red[0] = bsum;
        }
    }
    __syncthreads();
    const float prob = ex / s_red[0];

    // 3. Iterative 8-round deterministic argmax over 256 threads (strictly descending, min-ID tiebreak)
    float cand_prob = prob;
    #pragma unroll
    for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
        float v = cand_prob;
        int32_t idx = static_cast<int32_t>(tid);
        wave32_argmax_f32(v, idx);
        if (lane == 0U) {
            s_red[wave_id] = v;
            s_id_red[wave_id] = idx;
        }
        __syncthreads();

        if (wave_id == 0U) {
            float bv = (lane < 8U) ? s_red[lane] : -1.0f;
            int32_t bi = (lane < 8U) ? s_id_red[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0U) {
                s_red[0] = bv;
                s_id_red[0] = bi;
            }
        }
        __syncthreads();

        const int32_t win_id = s_id_red[0];
        out_ids_8[r] = win_id;
        out_wnorm_8[r] = s_red[0];
        if (static_cast<int32_t>(tid) == win_id) {
            cand_prob = -1.0f;
        }
        __syncthreads();
    }

    // 4. Renormalize top-8 probabilities with FP16_MIN_NORMAL (2^-14) clamp
    float top_sum = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
        top_sum += out_wnorm_8[r];
    }
    const float inv_denom = 1.0f / fmaxf(top_sum, kFp16MinNormal);
    #pragma unroll
    for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
        out_wnorm_8[r] *= inv_denom;
    }
}
#endif

// ----------------------------------------------------------------------------
// 1A. Parallel Multi-Token Router Kernel (when partition table is not requested)
//     Grid: (n_tokens), Block: 256 threads
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_moe_route_topk_only(
    const float* __restrict__ logits_f32,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red[8];
    __shared__ int32_t s_id_red[8];

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    int32_t ids[kNumExpertsUsed];
    float wnorm[kNumExpertsUsed];
    route_one_token_256(logits_f32 + static_cast<std::size_t>(t) * kNumExperts,
                        tid, wave_id, lane, s_red, s_id_red, ids, wnorm);

    if (tid < kNumExpertsUsed) {
        out_topk_ids[t * kNumExpertsUsed + tid] = ids[tid];
        out_topk_weights[t * kNumExpertsUsed + tid] = wnorm[tid];
    }
#else
    (void)logits_f32; (void)out_topk_ids; (void)out_topk_weights;
#endif
}

// ----------------------------------------------------------------------------
// 1B. Fused Single-WG Router + GPU/CPU Partition + System-Scope Doorbell Kernel
//     Grid: (1), Block: 256 threads (n_tokens in [1..kMaxVerifyTokens])
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_moe_route_part(
    const float* __restrict__ logits_f32,
    uint32_t n_tokens,
    const int16_t* __restrict__ vram_slot_map,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    MoeRoutePartition* __restrict__ out_part,
    uint64_t* __restrict__ doorbell_seq,
    uint64_t doorbell_value) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kMaxU = MoeRoutePartition::kMaxUnique;  // 40
    __shared__ int32_t s_topk_ids[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ float s_topk_w[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ uint16_t s_gpu_wave_cnt[8];
    __shared__ uint16_t s_cpu_wave_cnt[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;

    // 1. All n_tokens (<= 5) compute exact 256-way Softmax + Top-8 IN PARALLEL (1 Wave32/token, 0 barriers!)
    if (wave_id < n_tokens) {
        const float* tok_logits = logits_f32 + static_cast<std::size_t>(wave_id) * kNumExperts;
        float vals[8];
        float vmax = -INFINITY;
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const float lv = tok_logits[k * 32U + lane];
            vals[k] = lv;
            vmax = fmaxf(vmax, lv);
        }
        const float max_logit = wave32_max_f32(vmax);

        float ex_sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const float ex = expf(vals[k] - max_logit);
            vals[k] = ex;
            ex_sum += ex;
        }
        const float inv_sum = 1.0f / wave32_sum_f32(ex_sum);
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            vals[k] *= inv_sum;
        }

        int32_t top_ids[kNumExpertsUsed];
        float top_w[kNumExpertsUsed];
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            float bv = -1.0f;
            int32_t bi = 0x7fffffff;
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                const float v = vals[k];
                const int32_t eid = static_cast<int32_t>(k * 32U + lane);
                if (v > bv || (v == bv && eid < bi)) {
                    bv = v;
                    bi = eid;
                }
            }
            wave32_argmax_f32(bv, bi);
            if (bi < 0) {
                bi = static_cast<int32_t>(r);
                bv = 0.0f;
            }
            top_ids[r] = bi;
            top_w[r] = bv;
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                if (static_cast<int32_t>(k * 32U + lane) == bi) {
                    vals[k] = -1.0f;
                }
            }
        }

        float top_sum = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            top_sum += top_w[r];
        }
        const float inv_denom = 1.0f / fmaxf(top_sum, kFp16MinNormal);
        if (lane < kNumExpertsUsed) {
            const int32_t eid = top_ids[lane];
            const float wn = top_w[lane] * inv_denom;
            s_topk_ids[wave_id][lane] = eid;
            s_topk_w[wave_id][lane] = wn;
            if (out_topk_ids != nullptr) {
                out_topk_ids[wave_id * kNumExpertsUsed + lane] = eid;
            }
            if (out_topk_weights != nullptr) {
                out_topk_weights[wave_id * kNumExpertsUsed + lane] = wn;
            }
        }
    }
    __syncthreads();

    // 2. 256-thread parallel expert partition (thread tid owns expert e = tid in ascending order!)
    float my_w[kMaxVerifyTokens];
    #pragma unroll
    for (uint32_t t = 0; t < kMaxVerifyTokens; ++t) {
        my_w[t] = 0.0f;
    }
    bool active = false;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            if (s_topk_ids[t][r] == static_cast<int32_t>(tid)) {
                my_w[t] += s_topk_w[t][r];
                active = true;
            }
        }
    }
    const int16_t slot = (vram_slot_map != nullptr) ? vram_slot_map[tid] : int16_t{-1};
    const bool is_gpu = active && (slot >= 0);
    const bool is_cpu = active && (slot < 0);

    const uint32_t gpu_ballot = static_cast<uint32_t>(__ballot(is_gpu));
    const uint32_t cpu_ballot = static_cast<uint32_t>(__ballot(is_cpu));
    if (lane == 0U) {
        s_gpu_wave_cnt[wave_id] = static_cast<uint16_t>(__popc(gpu_ballot));
        s_cpu_wave_cnt[wave_id] = static_cast<uint16_t>(__popc(cpu_ballot));
    }
    __syncthreads();

    uint32_t gpu_pref = 0U, cpu_pref = 0U;
    #pragma unroll
    for (uint32_t w = 0; w < 8U; ++w) {
        if (w < wave_id) {
            gpu_pref += s_gpu_wave_cnt[w];
            cpu_pref += s_cpu_wave_cnt[w];
        }
    }
    if (tid == 0U) {
        uint32_t tg = 0U, tc = 0U;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            tg += s_gpu_wave_cnt[w];
            tc += s_cpu_wave_cnt[w];
        }
        out_part->n_tokens = n_tokens;
        out_part->num_gpu_experts = tg;
        out_part->num_cpu_experts = tc;
        out_part->reserved0 = 0U;
    }

    if (is_gpu) {
        const uint32_t m = gpu_pref + __popc(gpu_ballot & lane_mask);
        if (m < kMaxU) {
            out_part->gpu_expert_ids[m] = tid;
            out_part->gpu_vram_slots[m] = static_cast<int32_t>(slot);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                out_part->gpu_weights[m * n_tokens + t] = my_w[t];
            }
        }
    }
    if (is_cpu) {
        const uint32_t m = cpu_pref + __popc(cpu_ballot & lane_mask);
        if (m < kMaxU) {
            out_part->cpu_expert_ids[m] = tid;
            for (uint32_t t = 0; t < n_tokens; ++t) {
                out_part->cpu_weights[m * n_tokens + t] = my_w[t];
            }
        }
    }
    out_part->cpu_missed_mask[tid] = is_cpu ? 1U : 0U;
    if (tid < n_tokens * kNumExpertsUsed) {
        const uint32_t t = tid / kNumExpertsUsed;
        const uint32_t r = tid % kNumExpertsUsed;
        out_part->topk_ids[tid] = s_topk_ids[t][r];
        out_part->topk_weights[tid] = s_topk_w[t][r];
    }
    if (doorbell_seq != nullptr) {
        __syncthreads();
        __threadfence_system();
        if (tid == 0U) {
            hip::atomic_ref<uint64_t, hip::thread_scope_system> db(*doorbell_seq);
            db.store(doorbell_value, hip::memory_order_release);
        }
    }
#else
    (void)logits_f32; (void)n_tokens; (void)vram_slot_map;
    (void)out_topk_ids; (void)out_topk_weights; (void)out_part;
    (void)doorbell_seq; (void)doorbell_value;
#endif
}

// ----------------------------------------------------------------------------
// 2. MoE + Shared Expert Merge (+ Optional Fused Post-FFN k_hc_combine)
// ----------------------------------------------------------------------------
template <bool FuseHcCombine>
__global__ __launch_bounds__(256, 4) void k_moe_merge(
    const float* __restrict__ gpu_moe_out,
    const float* __restrict__ cpu_moe_out,
    const float* __restrict__ shexp_gated_out,
    uint32_t hidden_dim,
    float* __restrict__ out_ffn,
    const float* __restrict__ res_hc,
    const float* __restrict__ inject,
    float* __restrict__ out_res_hc) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_w[kHcStreams];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t e = blockIdx.x * 256U + tid;
    if (e >= hidden_dim) {
        return;
    }

    if constexpr (FuseHcCombine) {
        if (tid < kHcStreams) {
            s_w[tid] = 2.0f * dev_sigmoid(0.25f * inject[t * kHcStreams + tid]);
        }
        __syncthreads();
    }

    const std::size_t idx = static_cast<std::size_t>(t) * hidden_dim + e;
    float sum = 0.0f;
    if (gpu_moe_out != nullptr) {
        sum += gpu_moe_out[idx];
    }
    if (cpu_moe_out != nullptr) {
        sum += cpu_moe_out[idx];
    }
    if (shexp_gated_out != nullptr) {
        sum += shexp_gated_out[idx];
    }
    if (out_ffn != nullptr) {
        out_ffn[idx] = sum;
    }

    if constexpr (FuseHcCombine) {
        const std::size_t base = static_cast<std::size_t>(t) * (kHcStreams * hidden_dim) + e;
        const float r0 = res_hc[base + 0U * hidden_dim];
        const float r1 = res_hc[base + 1U * hidden_dim];
        const float r2 = res_hc[base + 2U * hidden_dim];
        const float r3 = res_hc[base + 3U * hidden_dim];

        out_res_hc[base + 0U * hidden_dim] = r0 + sum * s_w[0];
        out_res_hc[base + 1U * hidden_dim] = r1 + sum * s_w[1];
        out_res_hc[base + 2U * hidden_dim] = r2 + sum * s_w[2];
        out_res_hc[base + 3U * hidden_dim] = r3 + sum * s_w[3];
    }
#else
    (void)gpu_moe_out; (void)cpu_moe_out; (void)shexp_gated_out;
    (void)hidden_dim; (void)out_ffn; (void)res_hc; (void)inject; (void)out_res_hc;
#endif
}

}  // namespace

hipError_t moe_route_part_gpu(const float* d_logits_f32,
                              uint32_t n_tokens,
                              const int16_t* d_vram_slot_map,
                              int32_t* d_out_topk_ids,
                              float* d_out_topk_weights,
                              MoeRoutePartition* d_out_part,
                              uint64_t* d_doorbell_seq,
                              uint64_t doorbell_value,
                              hipStream_t stream) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_logits_f32 == nullptr) {
        return hipErrorInvalidValue;
    }
    if (d_out_part != nullptr) {
        if (n_tokens > kMaxVerifyTokens) {
            return hipErrorInvalidValue;
        }
        k_moe_route_part<<<dim3(1), dim3(256), 0, stream>>>(
            d_logits_f32, n_tokens, d_vram_slot_map,
            d_out_topk_ids, d_out_topk_weights,
            d_out_part, d_doorbell_seq, doorbell_value);
        return hipGetLastError();
    }

    if (d_out_topk_ids == nullptr || d_out_topk_weights == nullptr) {
        return hipErrorInvalidValue;
    }
    k_moe_route_topk_only<<<dim3(n_tokens), dim3(256), 0, stream>>>(
        d_logits_f32, d_out_topk_ids, d_out_topk_weights);
    return hipGetLastError();
}

hipError_t moe_merge_gpu(const float* d_gpu_moe_out,
                         const float* d_cpu_moe_out,
                         const float* d_shexp_gated_out,
                         uint32_t n_tokens,
                         uint32_t hidden_dim,
                         float* d_out_ffn,
                         const float* d_res_hc,
                         const float* d_inject,
                         float* d_out_res_hc,
                         hipStream_t stream) noexcept {
    if (n_tokens == 0 || hidden_dim == 0) {
        return hipSuccess;
    }
    const bool fuse_hc =
        (d_res_hc != nullptr && d_inject != nullptr && d_out_res_hc != nullptr);
    if (!fuse_hc && d_out_ffn == nullptr) {
        return hipErrorInvalidValue;
    }

    const uint32_t blocks_x = (hidden_dim + 255U) / 256U;
    const dim3 grid(blocks_x, n_tokens);
    if (fuse_hc) {
        k_moe_merge<true><<<grid, dim3(256), 0, stream>>>(
            d_gpu_moe_out, d_cpu_moe_out, d_shexp_gated_out,
            hidden_dim, d_out_ffn, d_res_hc, d_inject, d_out_res_hc);
    } else {
        k_moe_merge<false><<<grid, dim3(256), 0, stream>>>(
            d_gpu_moe_out, d_cpu_moe_out, d_shexp_gated_out,
            hidden_dim, d_out_ffn, nullptr, nullptr, nullptr);
    }
    return hipGetLastError();
}

__global__ __launch_bounds__(32, 1) void k_gfx11_system_acquire_fence(
    uint32_t* __restrict__ d_coherence_word) {
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
    if (threadIdx.x == 0U && d_coherence_word != nullptr) {
        (void)__hip_atomic_load(d_coherence_word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
#else
    (void)d_coherence_word;
#endif
}

hipError_t hip_system_acquire_fence_gpu(uint32_t* d_coherence_word,
                                        hipStream_t stream) noexcept {
    k_gfx11_system_acquire_fence<<<dim3(1U), dim3(1U), 0, stream>>>(d_coherence_word);
    return hipGetLastError();
}

}  // namespace xcal
