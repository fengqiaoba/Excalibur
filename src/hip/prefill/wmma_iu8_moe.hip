#include "xcal/prefill_ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

#include "src/hip/hip_utils.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/telemetry.hpp"

namespace xcal {

namespace {

using namespace hip_detail;

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));
using v8f = float __attribute__((ext_vector_type(8)));

// Global ABBA-selected default arms (updated dynamically if run_iu8_wmma_abba_screen runs)
std::atomic<int> g_best_iu8_dense_arm{4};  // Default: 64x128x128 8-Wave VGPR-pipelined XOR-LDS (49.07 TOPS)
std::atomic<int> g_best_iu8_moe_arm{1};    // Default: 32x128x64 4-Wave double-buffered XOR-LDS

#if defined(__HIP_DEVICE_COMPILE__)
inline constexpr float kFp16MinNormal = 6.103515625e-5f;  // 2^-14 (llama.cpp router clamp)

// Bank-conflict-free 16-byte chunk XOR swizzle for 128 B (8 x uint4), 64 B (4 x uint4), 32 B (2 x uint4)
template <uint32_t U4PerRow>
XCAL_DEVICE XCAL_ALWAYS_INLINE constexpr uint32_t xor_swizzle_u4(uint32_t r, uint32_t u4) noexcept {
    if constexpr (U4PerRow == 8U) {
        return u4 ^ (r & 7U);
    } else if constexpr (U4PerRow == 4U) {
        return u4 ^ ((r >> 1U) & 3U);
    } else {
        return u4 ^ ((r >> 2U) & 1U);
    }
}
#endif

// ----------------------------------------------------------------------------
// 1. Prefill Q8 Activation Quantization & Softmax-256 Top-8 Router Kernels
// ----------------------------------------------------------------------------
template <bool RoundScaleFp16>
__global__ __launch_bounds__(256, 4) void k_prefill_quant_q8(
    const float* __restrict__ x_f32,
    uint32_t total_blocks,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t blk = blockIdx.x * 8U + wave_id;
    if (blk >= total_blocks) {
        return;
    }
    const std::size_t elem_idx = static_cast<std::size_t>(blk) * 32U + lane;
    const float val = x_f32[elem_idx];
    const float amax = wave32_max_f32(fabsf(val));
    const float d = amax / 127.0f;
    const float d_out = RoundScaleFp16 ? dev_f16_bits_to_f32(dev_f32_to_f16_bits(d)) : d;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = static_cast<int32_t>(roundf(val * id));
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    out_qs[elem_idx] = static_cast<int8_t>(qi);
    if (lane == 0U) {
        out_d[blk] = d_out;
    }
#else
    (void)x_f32; (void)total_blocks; (void)out_qs; (void)out_d;
#endif
}

__global__ __launch_bounds__(256, 4) void k_prefill_moe_route_topk(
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

    const float logit = logits_f32[static_cast<std::size_t>(t) * kNumExperts + tid];
    float wmax = wave32_max_f32(logit);
    if (lane == 0U) s_red[wave_id] = wmax;
    __syncthreads();
    if (wave_id == 0U) {
        float bmax = (lane < 8U) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
        }
        if (lane == 0U) s_red[0] = bmax;
    }
    __syncthreads();

    const float ex = expf(logit - s_red[0]);
    float wsum = wave32_sum_f32(ex);
    if (lane == 0U) s_red[wave_id] = wsum;
    __syncthreads();
    if (wave_id == 0U) {
        float bsum = (lane < 8U) ? s_red[lane] : 0.0f;
        bsum = subwave_sum_f32<8>(bsum);
        if (lane == 0U) s_red[0] = bsum;
    }
    __syncthreads();
    float cand_prob = ex / s_red[0];

    int32_t ids[kNumExpertsUsed];
    float wnorm[kNumExpertsUsed];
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
        ids[r] = win_id;
        wnorm[r] = s_red[0];
        if (static_cast<int32_t>(tid) == win_id) {
            cand_prob = -1.0f;
        }
        __syncthreads();
    }

    float top_sum = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < kNumExpertsUsed; ++r) top_sum += wnorm[r];
    const float inv_denom = 1.0f / fmaxf(top_sum, kFp16MinNormal);
    if (tid < kNumExpertsUsed) {
        out_topk_ids[t * kNumExpertsUsed + tid] = ids[tid];
        out_topk_weights[t * kNumExpertsUsed + tid] = wnorm[tid] * inv_denom;
    }
#else
    (void)logits_f32; (void)out_topk_ids; (void)out_topk_weights;
#endif
}

// ----------------------------------------------------------------------------
// 2. Dense Block-Scaled Q8_0S x Q8_0 Wave32 iu8 WMMA GEMM Kernel Template
//    Accumulates 2 x (K=16) iu8 WMMAs in int32 per QK8_0=32 block, then scales
//    by (d_x * d_w) into FP32 accumulators (zero w_sum needed for signed iu8!).
// ----------------------------------------------------------------------------
template <int BM, int BN, int BK, int Threads, int MinWgs, bool DoubleBuf, bool VgprPipe = false, bool SplitK = false>
__global__ __launch_bounds__(Threads, MinWgs) void k_wmma_iu8_dense_xor(
    const int8_t* __restrict__ x_qs,   // [M, K]
    const float* __restrict__ x_d,     // [M, K / 32]
    const int8_t* __restrict__ w_qs,   // [N, K]
    const fp16_t* __restrict__ w_d,    // [N, K / 32]
    float* __restrict__ out_f32,       // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(BK == 32 || BK == 64 || BK == 128);
    static_assert(!(DoubleBuf && VgprPipe));
    constexpr uint32_t kStages = DoubleBuf ? 2U : 1U;
    constexpr uint32_t kU4PerRow = BK / 16U;        // 2 or 4
    constexpr uint32_t kBlksPerStep = BK / 32U;     // 1 or 2
    constexpr uint32_t kWaves = Threads / 32U;      // 4 or 8
    constexpr uint32_t kWaveGridN = 2U;
    constexpr uint32_t kWaveGridM = kWaves / kWaveGridN;  // 2 or 4
    constexpr uint32_t kWM = BM / kWaveGridM;             // 32 (2 x 16)
    constexpr uint32_t kWN = BN / kWaveGridN;             // 32 or 64 (2 or 4 x 16)
    constexpr uint32_t kMTiles = kWM / 16U;               // 2
    constexpr uint32_t kNTiles = kWN / 16U;               // 2 or 4
    constexpr uint32_t kTotalU4A = BM * kU4PerRow;
    constexpr uint32_t kTotalU4B = BN * kU4PerRow;
    static_assert((kTotalU4A % Threads) == 0U && (kTotalU4B % Threads) == 0U);
    constexpr uint32_t kLoadsA = kTotalU4A / Threads;
    constexpr uint32_t kLoadsB = kTotalU4B / Threads;
    constexpr uint32_t kScaleElemsA = BM * kBlksPerStep;
    constexpr uint32_t kScaleElemsB = BN * kBlksPerStep;
    constexpr uint32_t kScaleLoadsA = (kScaleElemsA + Threads - 1U) / Threads;
    constexpr uint32_t kScaleLoadsB = (kScaleElemsB + Threads - 1U) / Threads;

    constexpr uint32_t kDaStride = (BM / 2U) + 8U;
    constexpr uint32_t kDbStride = BN + (32U / kBlksPerStep);
    __shared__ uint4 s_a[kStages][BM][kU4PerRow];
    __shared__ uint4 s_b[kStages][BN][kU4PerRow];
    __shared__ alignas(16) float s_da[kStages][kBlksPerStep][2][kDaStride];
    __shared__ float s_db[kStages][kBlksPerStep][kDbStride];

    constexpr uint32_t kGroupM = 16U;
    const uint32_t num_pid_m = (M + BM - 1U) / BM;
    const uint32_t num_pid_n = (N + BN - 1U) / BN;
    const uint32_t pid = blockIdx.x;
    const uint32_t group_span = kGroupM * num_pid_n;
    const uint32_t group_id = pid / group_span;
    const uint32_t first_m = group_id * kGroupM;
    const uint32_t group_m = min(num_pid_m - first_m, kGroupM);
    const uint32_t pid_m = first_m + (pid % group_m);
    const uint32_t pid_n = (pid % group_span) / group_m;

    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;
    if (M == 0U || N == 0U || bm >= M || bn >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave_id);
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;
    const uint32_t wm = (wave_id / kWaveGridN) * kWM;
    const uint32_t wn = (wave_id % kWaveGridN) * kWN;
    const uint32_t n_blocks_k = K >> 5U;
    const bool full_tile = (bm + BM <= M) && (bn + BN <= N);
    constexpr uint32_t kScaleWavesA = (BM * kBlksPerStep) / 32U;
    constexpr uint32_t kScaleWavesB = (BN * kBlksPerStep) / 32U;

    // 100% branchless clamped VMEM loads (zero EXEC divergence -> zero early s_waitcnt vmcnt(0)!)
    auto fetch_a_u4 = [&](uint32_t lin, uint32_t k_clamped) noexcept -> uint4 {
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        const uint32_t gm_ld = min(bm + r, M - 1U);
        return *reinterpret_cast<const uint4*>(
            x_qs + static_cast<std::size_t>(gm_ld) * K + k_clamped + u4 * 16U);
    };

    auto fetch_b_u4 = [&](uint32_t lin, uint32_t k_clamped) noexcept -> uint4 {
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        const uint32_t gn_ld = min(bn + r, N - 1U);
        return *reinterpret_cast<const uint4*>(
            w_qs + static_cast<std::size_t>(gn_ld) * K + k_clamped + u4 * 16U);
    };

    auto fetch_da_slot = [&](uint32_t sl, uint32_t blk_clamped) noexcept -> float {
        const uint32_t lin = tid + sl * Threads;
        if constexpr ((kScaleElemsA % Threads) != 0U) {
            if ((lin >> 5U) >= kScaleWavesA) return 0.0f;
        }
        const uint32_t r = lin / kBlksPerStep;
        const uint32_t sb = lin % kBlksPerStep;
        const uint32_t gm_ld = min(bm + r, M - 1U);
        return x_d[static_cast<std::size_t>(gm_ld) * n_blocks_k + blk_clamped + sb];
    };

    auto fetch_db_slot = [&](uint32_t sl, uint32_t blk_clamped) noexcept -> float {
        const uint32_t lin = tid + sl * Threads;
        if constexpr ((kScaleElemsB % Threads) != 0U) {
            if ((lin >> 5U) >= kScaleWavesB) return 0.0f;
        }
        const uint32_t r = lin / kBlksPerStep;
        const uint32_t sb = lin % kBlksPerStep;
        const uint32_t gn_ld = min(bn + r, N - 1U);
        return dev_f16_bits_to_f32(
            w_d[static_cast<std::size_t>(gn_ld) * n_blocks_k + blk_clamped + sb].bits);
    };

    auto commit_scales_arr = [&](uint32_t stg,
                                 const float (&da_v)[kScaleLoadsA],
                                 const float (&db_v)[kScaleLoadsB]) noexcept {
        #pragma unroll
        for (uint32_t sl = 0; sl < kScaleLoadsA; ++sl) {
            const uint32_t lin = tid + sl * Threads;
            if ((kScaleElemsA % Threads) == 0U || (wave_u + sl * kWaves) < kScaleWavesA) {
                const uint32_t r = lin / kBlksPerStep;
                const uint32_t sb = lin % kBlksPerStep;
                s_da[stg][sb][r & 1U][r >> 1U] = da_v[sl];
            }
        }
        #pragma unroll
        for (uint32_t sl = 0; sl < kScaleLoadsB; ++sl) {
            const uint32_t lin = tid + sl * Threads;
            if ((kScaleElemsB % Threads) == 0U || (wave_u + sl * kWaves) < kScaleWavesB) {
                s_db[stg][lin % kBlksPerStep][lin / kBlksPerStep] = db_v[sl];
            }
        }
    };

    v8f acc[kMTiles][kNTiles];
    #pragma unroll
    for (uint32_t m = 0; m < kMTiles; ++m) {
        #pragma unroll
        for (uint32_t n = 0; n < kNTiles; ++n) {
            acc[m][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    uint32_t k_beg = 0U;
    uint32_t k_end = K;
    if constexpr (SplitK) {
        const uint32_t k_per = ((K / gridDim.y + static_cast<uint32_t>(BK) - 1U) / static_cast<uint32_t>(BK)) *
                               static_cast<uint32_t>(BK);
        k_beg = blockIdx.y * k_per;
        k_end = min(K, k_beg + k_per);
        if (k_beg >= k_end) return;
    }

    if constexpr (DoubleBuf || VgprPipe) {
        #pragma unroll
        for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
            const uint32_t lin = tid + ld * Threads;
            const uint32_t r = lin / kU4PerRow;
            const uint32_t u4 = lin % kU4PerRow;
            s_a[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_a_u4(lin, k_beg);
        }
        #pragma unroll
        for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
            const uint32_t lin = tid + ld * Threads;
            const uint32_t r = lin / kU4PerRow;
            const uint32_t u4 = lin % kU4PerRow;
            s_b[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b_u4(lin, k_beg);
        }
        float init_da[kScaleLoadsA];
        float init_db[kScaleLoadsB];
        #pragma unroll
        for (uint32_t sl = 0; sl < kScaleLoadsA; ++sl) init_da[sl] = fetch_da_slot(sl, k_beg >> 5U);
        #pragma unroll
        for (uint32_t sl = 0; sl < kScaleLoadsB; ++sl) init_db[sl] = fetch_db_slot(sl, k_beg >> 5U);
        commit_scales_arr(0U, init_da, init_db);
        __syncthreads();
    }

    uint32_t stage = 0U;
    for (uint32_t k0 = k_beg; k0 < k_end; k0 += BK) {
        if constexpr (!DoubleBuf && !VgprPipe) {
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin / kU4PerRow;
                const uint32_t u4 = lin % kU4PerRow;
                s_a[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_a_u4(lin, k0);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin / kU4PerRow;
                const uint32_t u4 = lin % kU4PerRow;
                s_b[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b_u4(lin, k0);
            }
            float cur_da[kScaleLoadsA];
            float cur_db[kScaleLoadsB];
            #pragma unroll
            for (uint32_t sl = 0; sl < kScaleLoadsA; ++sl) cur_da[sl] = fetch_da_slot(sl, k0 >> 5U);
            #pragma unroll
            for (uint32_t sl = 0; sl < kScaleLoadsB; ++sl) cur_db[sl] = fetch_db_slot(sl, k0 >> 5U);
            commit_scales_arr(0U, cur_da, cur_db);
            __syncthreads();
        }

        const uint32_t next_k = k0 + BK;
        uint4 pre_a[kLoadsA];
        uint4 pre_b[kLoadsB];
        float pre_da[kScaleLoadsA];
        float pre_db[kScaleLoadsB];
        if constexpr (DoubleBuf || VgprPipe) {
            // Unconditional clamped next-tile prefetch: zero branch around VMEM loads!
            const uint32_t k_ld = min(next_k, k_end - static_cast<uint32_t>(BK));
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                pre_a[ld] = fetch_a_u4(tid + ld * Threads, k_ld);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                pre_b[ld] = fetch_b_u4(tid + ld * Threads, k_ld);
            }
            #pragma unroll
            for (uint32_t sl = 0; sl < kScaleLoadsA; ++sl) pre_da[sl] = fetch_da_slot(sl, k_ld >> 5U);
            #pragma unroll
            for (uint32_t sl = 0; sl < kScaleLoadsB; ++sl) pre_db[sl] = fetch_db_slot(sl, k_ld >> 5U);
        }

        #pragma unroll
        for (uint32_t sb = 0; sb < kBlksPerStep; ++sb) {
            const uint32_t u0 = sb * 2U;
            const uint32_t u1 = u0 + 1U;

            v4i ra0[kMTiles];
            v4i ra1[kMTiles];
            float da_reg[kMTiles][8];
            #pragma unroll
            for (uint32_t m = 0; m < kMTiles; ++m) {
                const uint32_t r = wm + m * 16U + idx;
                ra0[m] = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u0)]);
                ra1[m] = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u1)]);
                const float* da_base = &s_da[stage][sb][half][(wm >> 1U) + m * 8U];
                const float4 d_lo = *reinterpret_cast<const float4*>(da_base);
                const float4 d_hi = *reinterpret_cast<const float4*>(da_base + 4U);
                da_reg[m][0] = d_lo.x; da_reg[m][1] = d_lo.y;
                da_reg[m][2] = d_lo.z; da_reg[m][3] = d_lo.w;
                da_reg[m][4] = d_hi.x; da_reg[m][5] = d_hi.y;
                da_reg[m][6] = d_hi.z; da_reg[m][7] = d_hi.w;
            }

            if constexpr (kMTiles == 1U) {
                v4i rb0[kNTiles];
                v4i rb1[kNTiles];
                float db[kNTiles];
                v8i ci[kNTiles];
                #pragma unroll
                for (uint32_t n = 0; n < kNTiles; ++n) {
                    const uint32_t c = wn + n * 16U + idx;
                    rb0[n] = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u0)]);
                    ci[n] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
                }
                #pragma unroll
                for (uint32_t n = 0; n < kNTiles; ++n) {
                    const uint32_t c = wn + n * 16U + idx;
                    rb1[n] = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u1)]);
                    db[n] = s_db[stage][sb][c];
                    ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0[0], true, rb0[n], ci[n], false);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t n = 0; n < kNTiles; ++n) {
                    ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1[0], true, rb1[n], ci[n], false);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t np = 0; np < kNTiles; np += 2U) {
                    const float db0 = db[np];
                    const float db1 = db[np + 1U];
                    #pragma unroll
                    for (int p = 0; p < 8; p += 2) {
                        const float s00 = da_reg[0][p]     * db0;
                        const float s11 = da_reg[0][p + 1] * db1;
                        const float s01 = da_reg[0][p + 1] * db0;
                        const float s10 = da_reg[0][p]     * db1;
                        acc[0][np][p]             += static_cast<float>(ci[np][p])         * s00;
                        acc[0][np + 1][p + 1]     += static_cast<float>(ci[np + 1][p + 1]) * s11;
                        acc[0][np][p + 1]         += static_cast<float>(ci[np][p + 1])     * s01;
                        acc[0][np + 1][p]         += static_cast<float>(ci[np + 1][p])     * s10;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t np = 0; np < kNTiles; np += 2U) {
                    const uint32_t c0 = wn + np * 16U + idx;
                    const uint32_t c1 = c0 + 16U;
                    const v4i rb0_0 = __builtin_bit_cast(v4i, s_b[stage][c0][xor_swizzle_u4<kU4PerRow>(c0, u0)]);
                    const v4i rb1_0 = __builtin_bit_cast(v4i, s_b[stage][c1][xor_swizzle_u4<kU4PerRow>(c1, u0)]);
                    v8i ci0[kMTiles];
                    v8i ci1[kMTiles];
                    #pragma unroll
                    for (uint32_t m = 0; m < kMTiles; ++m) {
                        ci0[m] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
                        ci1[m] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
                        ci0[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0[m], true, rb0_0, ci0[m], false);
                        ci1[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0[m], true, rb1_0, ci1[m], false);
                    }
                    const v4i rb0_1 = __builtin_bit_cast(v4i, s_b[stage][c0][xor_swizzle_u4<kU4PerRow>(c0, u1)]);
                    const v4i rb1_1 = __builtin_bit_cast(v4i, s_b[stage][c1][xor_swizzle_u4<kU4PerRow>(c1, u1)]);
                    const float db0 = s_db[stage][sb][c0];
                    const float db1 = s_db[stage][sb][c1];
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t m = 0; m < kMTiles; ++m) {
                        ci0[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1[m], true, rb0_1, ci0[m], false);
                        ci1[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1[m], true, rb1_1, ci1[m], false);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t m = 0; m < kMTiles; ++m) {
                        #pragma unroll
                        for (int p = 0; p < 8; p += 2) {
                            const float s00 = da_reg[m][p]     * db0;
                            const float s11 = da_reg[m][p + 1] * db1;
                            const float s01 = da_reg[m][p + 1] * db0;
                            const float s10 = da_reg[m][p]     * db1;
                            acc[m][np][p]         += static_cast<float>(ci0[m][p])     * s00;
                            acc[m][np + 1][p + 1] += static_cast<float>(ci1[m][p + 1]) * s11;
                            acc[m][np][p + 1]     += static_cast<float>(ci0[m][p + 1]) * s01;
                            acc[m][np + 1][p]     += static_cast<float>(ci1[m][p])     * s10;
                        }
                    }
                }
            }
            if constexpr (kBlksPerStep > 1U) {
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if constexpr (DoubleBuf) {
            if (next_k < k_end) {
                const uint32_t nxt = stage ^ 1U;
                #pragma unroll
                for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                    const uint32_t lin = tid + ld * Threads;
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_a[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_a[ld];
                }
                #pragma unroll
                for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                    const uint32_t lin = tid + ld * Threads;
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_b[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
                }
                commit_scales_arr(nxt, pre_da, pre_db);
                stage = nxt;
                __syncthreads();
            }
        } else if constexpr (VgprPipe) {
            if (next_k < k_end) {
                __syncthreads();
                #pragma unroll
                for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                    const uint32_t lin = tid + ld * Threads;
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_a[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_a[ld];
                }
                #pragma unroll
                for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                    const uint32_t lin = tid + ld * Threads;
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_b[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
                }
                commit_scales_arr(0U, pre_da, pre_db);
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }

    float* dst_plane = SplitK
                           ? (out_f32 + static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(M) * N)
                           : out_f32;
    if (__builtin_amdgcn_readfirstlane(full_tile ? 1U : 0U) != 0U) {
        #pragma unroll
        for (uint32_t m = 0; m < kMTiles; ++m) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t gm = bm + wm + m * 16U + static_cast<uint32_t>(i * 2) + half;
                float* row_dst = dst_plane + static_cast<std::size_t>(gm) * N + bn + wn + idx;
                #pragma unroll
                for (uint32_t n = 0; n < kNTiles; ++n) {
                    row_dst[n * 16U] = acc[m][n][i];
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t m = 0; m < kMTiles; ++m) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t gm = bm + wm + m * 16U + static_cast<uint32_t>(i * 2) + half;
                if (gm < M) {
                    #pragma unroll
                    for (uint32_t n = 0; n < kNTiles; ++n) {
                        const uint32_t gn = bn + wn + n * 16U + idx;
                        if (gn < N) {
                            dst_plane[static_cast<std::size_t>(gm) * N + gn] = acc[m][n][i];
                        }
                    }
                }
            }
        }
    }
#else
    (void)x_qs; (void)x_d; (void)w_qs; (void)w_d; (void)out_f32; (void)M; (void)N; (void)K;
#endif
}

// ----------------------------------------------------------------------------
// 3. Grouped MoE Worklist Builder + Fused iu8 WMMA Gate+Up+SwiGLU+Q8 & Down
// ----------------------------------------------------------------------------

// Parallel 32-WG Histogram for Once-Per-Layer MoE Presort (~3 us vs 134 us 1-WG!)
__global__ __launch_bounds__(256, 4) void k_moe_presort_hist(
    const int32_t* __restrict__ topk_ids,
    uint32_t total_pairs,
    uint32_t* __restrict__ d_counts) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_cnt[kNumExperts];
    const uint32_t tid = threadIdx.x;
    s_cnt[tid] = 0U;
    __syncthreads();
    const uint32_t gtid = blockIdx.x * 256U + tid;
    const uint32_t stride = gridDim.x * 256U;
    for (uint32_t i = gtid; i < total_pairs; i += stride) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[i]);
        if (e < kNumExperts) atomicAdd(&s_cnt[e], 1U);
    }
    __syncthreads();
    const uint32_t c = s_cnt[tid];
    if (c != 0U) atomicAdd(&d_counts[tid], c);
#else
    (void)topk_ids; (void)total_pairs; (void)d_counts;
#endif
}

__global__ __launch_bounds__(256, 1) void k_moe_presort_prefix(
    const uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_cursors) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_c[kNumExperts];
    const uint32_t tid = threadIdx.x;
    s_c[tid] = d_counts[tid];
    __syncthreads();
    if (tid == 0U) {
        uint32_t run = 0U;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const uint32_t v = s_c[e];
            d_offsets[e] = run;
            d_cursors[e] = run;
            run += v;
        }
    }
#else
    (void)d_counts; (void)d_offsets; (void)d_cursors;
#endif
}

__global__ __launch_bounds__(256, 4) void k_moe_presort_scatter(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t total_pairs,
    uint32_t* __restrict__ d_cursors,
    uint32_t* __restrict__ out_sorted_tok_ids,
    float* __restrict__ out_sorted_weights) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t gtid = blockIdx.x * 256U + threadIdx.x;
    const uint32_t stride = gridDim.x * 256U;
    for (uint32_t i = gtid; i < total_pairs; i += stride) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[i]);
        if (e < kNumExperts) {
            const uint32_t pos = atomicAdd(&d_cursors[e], 1U);
            out_sorted_tok_ids[pos] = i / kNumExpertsUsed;
            out_sorted_weights[pos] = topk_weights[i];
        }
    }
#else
    (void)topk_ids; (void)topk_weights; (void)total_pairs; (void)d_cursors;
    (void)out_sorted_tok_ids; (void)out_sorted_weights;
#endif
}

template <int BM>
__global__ __launch_bounds__(256, 1) void k_moe_emit_tiles_from_presort(
    const DeviceExpertPtrs* __restrict__ slot_ptrs,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    MoeWorkTile* __restrict__ out_work_tiles,
    uint32_t* __restrict__ out_num_work_tiles) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_cnt[kNumExperts];
    __shared__ uint32_t s_off[kNumExperts];
    __shared__ uint32_t s_tcnt[kNumExperts];
    __shared__ uint32_t s_toff[kNumExperts + 1U];
    const uint32_t tid = threadIdx.x;
    const bool ready = (slot_ptrs[tid].gu_qs != nullptr);
    const uint32_t c_e = ready ? d_counts[tid] : 0U;
    s_cnt[tid] = c_e;
    s_off[tid] = d_offsets[tid];
    s_tcnt[tid] = (c_e + BM - 1U) / BM;
    __syncthreads();
    if (tid == 0U) {
        uint32_t run_t = 0U;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            s_toff[e] = run_t;
            run_t += s_tcnt[e];
        }
        s_toff[kNumExperts] = run_t;
        *out_num_work_tiles = run_t;
    }
    __syncthreads();
    const uint32_t t0 = s_toff[tid];
    const uint32_t nt = s_tcnt[tid];
    const uint32_t p0 = s_off[tid];
    for (uint32_t k = 0; k < nt; ++k) {
        const uint32_t start = k * BM;
        const uint32_t valid = (start + BM <= c_e) ? BM : (c_e - start);
        out_work_tiles[t0 + k] = MoeWorkTile{tid, p0 + start, valid};
    }
#else
    (void)slot_ptrs; (void)d_counts; (void)d_offsets; (void)out_work_tiles; (void)out_num_work_tiles;
#endif
}

template <int BM>
__global__ __launch_bounds__(256, 4) void k_moe_build_worklist(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t n_tokens,
    const DeviceExpertPtrs* __restrict__ slot_ptrs,
    uint32_t* __restrict__ out_sorted_tok_ids,
    float* __restrict__ out_sorted_weights,
    MoeWorkTile* __restrict__ out_work_tiles,
    uint32_t* __restrict__ out_num_work_tiles) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_cnt[kNumExperts];
    __shared__ uint32_t s_off[kNumExperts];
    __shared__ uint32_t s_cur[kNumExperts];
    __shared__ uint32_t s_tcnt[kNumExperts];
    __shared__ uint32_t s_toff[kNumExperts + 1U];
    __shared__ uint8_t s_ready[kNumExperts];

    const uint32_t tid = threadIdx.x;
    const bool slot_ready = (slot_ptrs[tid].gu_qs != nullptr);
    s_ready[tid] = slot_ready ? 1U : 0U;
    s_cnt[tid] = 0U;
    __syncthreads();

    const uint32_t total_pairs = n_tokens * kNumExpertsUsed;
    for (uint32_t i = tid; i < total_pairs; i += 256U) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[i]);
        if (e < kNumExperts && s_ready[e] != 0U) {
            atomicAdd(&s_cnt[e], 1U);
        }
    }
    __syncthreads();

    const uint32_t c_e = slot_ready ? s_cnt[tid] : 0U;
    s_tcnt[tid] = (c_e + BM - 1U) / BM;
    __syncthreads();

    // Exclusive prefix sum over 256 experts (thread 0 sequential scan takes <1 us in LDS)
    if (tid == 0U) {
        uint32_t run_p = 0U;
        uint32_t run_t = 0U;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            s_off[e] = run_p;
            s_cur[e] = run_p;
            s_toff[e] = run_t;
            run_p += s_cnt[e];
            run_t += s_tcnt[e];
        }
        s_toff[kNumExperts] = run_t;
        *out_num_work_tiles = run_t;
    }
    __syncthreads();

    // Deterministic order-preserving scatter by scanning 8 waves sequentially or parallel atomic
    for (uint32_t i = tid; i < total_pairs; i += 256U) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[i]);
        if (e < kNumExperts && s_ready[e] != 0U) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1U);
            out_sorted_tok_ids[pos] = i / kNumExpertsUsed;
            out_sorted_weights[pos] = topk_weights[i];
        }
    }

    const uint32_t t_beg = s_toff[tid];
    const uint32_t n_t = s_tcnt[tid];
    for (uint32_t ti = 0; ti < n_t; ++ti) {
        const uint32_t rem = c_e - ti * BM;
        out_work_tiles[t_beg + ti] = MoeWorkTile{
            tid,
            s_off[tid] + ti * BM,
            (rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM),
            0U,
        };
    }
#else
    (void)topk_ids; (void)topk_weights; (void)n_tokens; (void)slot_ptrs;
    (void)out_sorted_tok_ids; (void)out_sorted_weights; (void)out_work_tiles; (void)out_num_work_tiles;
#endif
}

// Grouped Stage 1: Gathers X_q8 -> iu8 WMMA [M_tile, 2048] x [1024, 2048]^T ->
// Zero-LDS in-register kTile16GateUp SwiGLU + 32-elem Q8_0 quantization -> H_sorted_q8!
// Every wave computes WM = 16 tokens x WN = 64 cols ([gate0(16), up0(16), gate1(16), up1(16)]).
template <int BM, int BN, int BK, int Threads, int MinWgs, bool RoundScaleFp16 = true>
__global__ __launch_bounds__(Threads, MinWgs) void k_wmma_iu8_grouped_gate_up_swiglu(
    const int8_t* __restrict__ x_qs,             // [n_tokens, 2048]
    const float* __restrict__ x_d,               // [n_tokens, 64]
    const DeviceExpertPtrs* __restrict__ ptrs,   // [256]
    const uint32_t* __restrict__ sorted_tok_ids,
    const MoeWorkTile* __restrict__ work_tiles,
    const uint32_t* __restrict__ num_work_tiles,
    int8_t* __restrict__ out_h_qs,               // [total_pairs, 512]
    float* __restrict__ out_h_d) {               // [total_pairs, 16]
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(BN == 128 && (BK == 32 || BK == 64));
    static_assert(Threads == (BM / 16) * 2 * 32);
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_work_tiles) {
        return;
    }

    constexpr uint32_t kK = kHiddenDim;              // 2048
    constexpr uint32_t kN = 2U * kExpertFfnDim;      // 1024
    constexpr uint32_t kBlocksK = kK / kQ8BlockSize; // 64
    constexpr uint32_t kU4PerRow = BK / 16U;
    constexpr uint32_t kBlksPerStep = BK / 32U;
    constexpr uint32_t kTotalU4A = BM * kU4PerRow;
    constexpr uint32_t kTotalU4B = BN * kU4PerRow;
    constexpr uint32_t kLoadsA = (kTotalU4A + Threads - 1U) / Threads;
    constexpr uint32_t kLoadsB = (kTotalU4B + Threads - 1U) / Threads;

    __shared__ uint4 s_a[2][BM][kU4PerRow];
    __shared__ uint4 s_b[2][BN][kU4PerRow];
    __shared__ float s_da[2][BM][kBlksPerStep];
    __shared__ float s_db[2][BN][kBlksPerStep];
    __shared__ uint32_t s_tok[BM];

    const MoeWorkTile wt = work_tiles[tile_idx];
    const DeviceExpertPtrs ep = ptrs[wt.expert_id];
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 16U;
    const uint32_t wn = (wave_id & 1U) * 64U;

    for (uint32_t r = tid; r < BM; r += Threads) {
        s_tok[r] = (r < wt.m_valid) ? sorted_tok_ids[wt.sorted_offset + r] : 0U;
    }
    __syncthreads();

    auto fetch_a_u4 = [&](uint32_t lin, uint32_t k0) noexcept -> uint4 {
        if (lin >= kTotalU4A) return uint4{0U, 0U, 0U, 0U};
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        if (r >= wt.m_valid) return uint4{0U, 0U, 0U, 0U};
        return *reinterpret_cast<const uint4*>(
            x_qs + static_cast<std::size_t>(s_tok[r]) * kK + k0 + u4 * 16U);
    };

    auto fetch_b_u4 = [&](uint32_t lin, uint32_t k0) noexcept -> uint4 {
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        return *reinterpret_cast<const uint4*>(
            ep.gu_qs + static_cast<std::size_t>(bn + r) * kK + k0 + u4 * 16U);
    };

    auto store_scales = [&](uint32_t stg, uint32_t blk0) noexcept {
        for (uint32_t i = tid; i < BM * kBlksPerStep; i += Threads) {
            const uint32_t r = i / kBlksPerStep;
            const uint32_t sb = i % kBlksPerStep;
            s_da[stg][r][sb] = (r < wt.m_valid)
                                   ? x_d[static_cast<std::size_t>(s_tok[r]) * kBlocksK + blk0 + sb]
                                   : 0.0f;
        }
        for (uint32_t i = tid; i < BN * kBlksPerStep; i += Threads) {
            const uint32_t r = i / kBlksPerStep;
            const uint32_t sb = i % kBlksPerStep;
            s_db[stg][r][sb] = dev_f16_bits_to_f32(
                ep.gu_d[static_cast<std::size_t>(bn + r) * kBlocksK + blk0 + sb].bits);
        }
    };

    v8f acc0[4];
    v8f acc1[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc0[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        if (lin < kTotalU4A) {
            const uint32_t r = lin / kU4PerRow;
            const uint32_t u4 = lin % kU4PerRow;
            s_a[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_a_u4(lin, 0U);
        }
    }
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        s_b[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b_u4(lin, 0U);
    }
    store_scales(0U, 0U);
    __syncthreads();

    uint32_t stage = 0U;
    for (uint32_t k0 = 0; k0 < kK; k0 += BK) {
        const uint32_t next_k = k0 + BK;
        uint4 pre_a[kLoadsA];
        uint4 pre_b[kLoadsB];
        if (next_k < kK) {
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                pre_a[ld] = fetch_a_u4(tid + ld * Threads, next_k);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                pre_b[ld] = fetch_b_u4(tid + ld * Threads, next_k);
            }
        }

        v8f step_sum[4];
        #pragma unroll
        for (uint32_t n = 0; n < 4U; ++n) {
            step_sum[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        #pragma unroll
        for (uint32_t sb = 0; sb < kBlksPerStep; ++sb) {
            const uint32_t u0 = sb * 2U;
            const uint32_t u1 = u0 + 1U;
            const uint32_t r = wm + idx;
            const v4i ra0 = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u0)]);
            const v4i ra1 = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u1)]);

            float da_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da_reg[i] = s_da[stage][wm + static_cast<uint32_t>(i * 2) + half][sb];
            }

            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                const v4i rb0 = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u0)]);
                const v4i rb1 = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u1)]);
                const float db_val = s_db[stage][c][sb];

                v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0, true, rb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1, true, rb1, ci, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    step_sum[n][i] += static_cast<float>(ci[i]) * (da_reg[i] * db_val);
                }
            }
        }
        if (((k0 / BK) & 1U) == 0U) {
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) acc0[n] += step_sum[n];
        } else {
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) acc1[n] += step_sum[n];
        }

        if (next_k < kK) {
            const uint32_t nxt = stage ^ 1U;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                if (lin < kTotalU4A) {
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_a[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_a[ld];
                }
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin / kU4PerRow;
                const uint32_t u4 = lin % kU4PerRow;
                s_b[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
            }
            store_scales(nxt, next_k >> 5U);
            stage = nxt;
            __syncthreads();
        }
    }

    // In-register fused kTile16GateUp SwiGLU + 32-element Q8_0 quantization:
    // acc[0]=gate(0..15), acc[1]=up(0..15), acc[2]=gate(16..31), acc[3]=up(16..31).
    // Half 0 (lanes 0..15) holds all 32 j-elements of row 2*i; Half 1 holds row 2*i+1!
    v8f acc[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc[n] = acc0[n] + acc1[n];
    }

    const uint32_t h_blk = (bn + wn) >> 6U;  // 64 gate_up cols -> 1 Q8_0 block of 32 SwiGLU outputs!
    (void)kN;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float h_lo = dev_silu(acc[0][i]) * acc[1][i];
        const float h_hi = dev_silu(acc[2][i]) * acc[3][i];
        float amax = fmaxf(fabsf(h_lo), fabsf(h_hi));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float d = amax / 127.0f;
        const float d_out = RoundScaleFp16 ? dev_f16_bits_to_f32(dev_f32_to_f16_bits(d)) : d;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q_lo = static_cast<int32_t>(roundf(h_lo * id));
        int32_t q_hi = static_cast<int32_t>(roundf(h_hi * id));
        q_lo = (q_lo < -127) ? -127 : ((q_lo > 127) ? 127 : q_lo);
        q_hi = (q_hi < -127) ? -127 : ((q_hi > 127) ? 127 : q_hi);

        const uint32_t local_m = wm + static_cast<uint32_t>(i * 2) + half;
        if (local_m < wt.m_valid) {
            const std::size_t s_row = wt.sorted_offset + local_m;
            int8_t* dst_qs = out_h_qs + s_row * kExpertFfnDim + h_blk * 32U;
            dst_qs[idx] = static_cast<int8_t>(q_lo);
            dst_qs[16U + idx] = static_cast<int8_t>(q_hi);
            if (idx == 0U) {
                out_h_d[s_row * (kExpertFfnDim / kQ8BlockSize) + h_blk] = d_out;
            }
        }
    }
#else
    (void)x_qs; (void)x_d; (void)ptrs; (void)sorted_tok_ids;
    (void)work_tiles; (void)num_work_tiles; (void)out_h_qs; (void)out_h_d;
#endif
}

// Grouped Stage 1 (v4): VGPR-pipelined single-buffer BK=128 (BM=64, BN=128, 256 threads)
// 100% branchless VMEM loads inside hot K-loop + transposed float4 s_da + single acc[4] (Zero Scratch!)
template <bool RoundScaleFp16 = true>
__global__ __launch_bounds__(256, 2) void k_wmma_iu8_grouped_gate_up_swiglu_v4(
    const int8_t* __restrict__ x_qs,             // [n_tokens, 2048]
    const float* __restrict__ x_d,               // [n_tokens, 64]
    const DeviceExpertPtrs* __restrict__ ptrs,   // [256]
    const uint32_t* __restrict__ sorted_tok_ids,
    const MoeWorkTile* __restrict__ work_tiles,
    const uint32_t* __restrict__ num_work_tiles,
    int8_t* __restrict__ out_h_qs,               // [total_pairs, 512]
    float* __restrict__ out_h_d) {               // [total_pairs, 16]
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_work_tiles) {
        return;
    }

    constexpr uint32_t BM = 64U;
    constexpr uint32_t BN = 128U;
    constexpr uint32_t BK = 128U;
    constexpr uint32_t Threads = 256U;
    constexpr uint32_t kK = kHiddenDim;              // 2048
    constexpr uint32_t kBlocksK = kK / kQ8BlockSize; // 64
    constexpr uint32_t kU4PerRow = BK / 16U;         // 8
    constexpr uint32_t kBlksPerStep = BK / 32U;      // 4
    constexpr uint32_t kLoadsB = (BN * kU4PerRow) / Threads;  // 4
    constexpr uint32_t kDaStride = (BM / 2U) + 8U;   // 40
    constexpr uint32_t kDbStride = BN + 8U;          // 136

    __shared__ uint4 s_a[BM][kU4PerRow];                       // 8 KiB
    __shared__ uint4 s_b[BN][kU4PerRow];                       // 16 KiB
    __shared__ alignas(16) float s_da[kBlksPerStep][2][kDaStride]; // 1.25 KiB
    __shared__ float s_db[kBlksPerStep][kDbStride];            // 2.125 KiB
    __shared__ uint32_t s_tok[BM];                             // 256 B (total ~27.6 KiB <= 32 KiB)

    const MoeWorkTile wt = work_tiles[tile_idx];
    const DeviceExpertPtrs ep = ptrs[wt.expert_id];
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;   // 0..7
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 16U;  // 0, 16, 32, 48
    const uint32_t wn = (wave_id & 1U) * 64U;   // 0, 64

    if (tid < BM) {
        s_tok[tid] = (tid < wt.m_valid) ? sorted_tok_ids[wt.sorted_offset + tid] : 0U;
    }
    __syncthreads();

    // Precompute branchless row/col indices for VMEM loads
    const uint32_t a_r0 = tid >> 3U;
    const uint32_t a_u0 = tid & 7U;
    const uint32_t a_r1 = (tid + Threads) >> 3U;
    const uint32_t a_u1 = (tid + Threads) & 7U;
    const uint32_t tok_a0 = s_tok[a_r0];
    const uint32_t tok_a1 = s_tok[a_r1];
    const uint32_t da_r = tid >> 2U;
    const uint32_t da_sb = tid & 3U;
    const uint32_t tok_da = s_tok[da_r];

    auto fetch_a0 = [&](uint32_t k_clamped) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(
            x_qs + static_cast<std::size_t>(tok_a0) * kK + k_clamped + a_u0 * 16U);
    };
    auto fetch_a1 = [&](uint32_t k_clamped) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(
            x_qs + static_cast<std::size_t>(tok_a1) * kK + k_clamped + a_u1 * 16U);
    };
    auto fetch_b = [&](uint32_t ld, uint32_t k_clamped) noexcept -> uint4 {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 3U;
        const uint32_t u4 = lin & 7U;
        return *reinterpret_cast<const uint4*>(
            ep.gu_qs + static_cast<std::size_t>(bn + r) * kK + k_clamped + u4 * 16U);
    };
    auto fetch_da = [&](uint32_t blk_clamped) noexcept -> float {
        return x_d[static_cast<std::size_t>(tok_da) * kBlocksK + blk_clamped + da_sb];
    };
    auto fetch_db = [&](uint32_t sl, uint32_t blk_clamped) noexcept -> float {
        const uint32_t lin = tid + sl * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t sb = lin & 3U;
        return dev_f16_bits_to_f32(
            ep.gu_d[static_cast<std::size_t>(bn + r) * kBlocksK + blk_clamped + sb].bits);
    };

    // Initial k0 = 0 load into LDS
    s_a[a_r0][xor_swizzle_u4<kU4PerRow>(a_r0, a_u0)] = fetch_a0(0U);
    s_a[a_r1][xor_swizzle_u4<kU4PerRow>(a_r1, a_u1)] = fetch_a1(0U);
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 3U;
        const uint32_t u4 = lin & 7U;
        s_b[r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b(ld, 0U);
    }
    s_da[da_sb][da_r & 1U][da_r >> 1U] = fetch_da(0U);
    #pragma unroll
    for (uint32_t sl = 0; sl < 2U; ++sl) {
        const uint32_t lin = tid + sl * Threads;
        s_db[lin & 3U][lin >> 2U] = fetch_db(sl, 0U);
    }
    __syncthreads();

    v8f acc[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (uint32_t k0 = 0; k0 < kK; k0 += BK) {
        const uint32_t next_k = k0 + BK;
        const uint32_t k_ld = (next_k < kK) ? next_k : (kK - BK);
        const uint32_t blk_ld = k_ld >> 5U;

        const uint4 pre_a0 = fetch_a0(k_ld);
        const uint4 pre_a1 = fetch_a1(k_ld);
        uint4 pre_b[kLoadsB];
        #pragma unroll
        for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
            pre_b[ld] = fetch_b(ld, k_ld);
        }
        const float pre_da = fetch_da(blk_ld);
        const float pre_db0 = fetch_db(0U, blk_ld);
        const float pre_db1 = fetch_db(1U, blk_ld);

        #pragma unroll
        for (uint32_t sb = 0; sb < kBlksPerStep; ++sb) {
            const uint32_t u0 = sb * 2U;
            const uint32_t u1 = u0 + 1U;
            const uint32_t r = wm + idx;
            const v4i ra0 = __builtin_bit_cast(v4i, s_a[r][xor_swizzle_u4<kU4PerRow>(r, u0)]);
            const v4i ra1 = __builtin_bit_cast(v4i, s_a[r][xor_swizzle_u4<kU4PerRow>(r, u1)]);

            const float* da_base = &s_da[sb][half][wm >> 1U];
            const float4 d_lo = *reinterpret_cast<const float4*>(da_base);
            const float4 d_hi = *reinterpret_cast<const float4*>(da_base + 4U);
            float da_reg[8];
            da_reg[0] = d_lo.x; da_reg[1] = d_lo.y; da_reg[2] = d_lo.z; da_reg[3] = d_lo.w;
            da_reg[4] = d_hi.x; da_reg[5] = d_hi.y; da_reg[6] = d_hi.z; da_reg[7] = d_hi.w;

            v4i rb0[4];
            v4i rb1[4];
            float db[4];
            v8i ci[4];
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                rb0[n] = __builtin_bit_cast(v4i, s_b[c][xor_swizzle_u4<kU4PerRow>(c, u0)]);
                ci[n] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
            }
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                rb1[n] = __builtin_bit_cast(v4i, s_b[c][xor_swizzle_u4<kU4PerRow>(c, u1)]);
                db[n] = s_db[sb][c];
                ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0, true, rb0[n], ci[n], false);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1, true, rb1[n], ci[n], false);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (uint32_t np = 0; np < 4U; np += 2U) {
                const float db0 = db[np];
                const float db1 = db[np + 1U];
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float s00 = da_reg[i]     * db0;
                    const float s11 = da_reg[i + 1] * db1;
                    const float s01 = da_reg[i + 1] * db0;
                    const float s10 = da_reg[i]     * db1;
                    acc[np][i]         += static_cast<float>(ci[np][i])         * s00;
                    acc[np + 1][i + 1] += static_cast<float>(ci[np + 1][i + 1]) * s11;
                    acc[np][i + 1]     += static_cast<float>(ci[np][i + 1])     * s01;
                    acc[np + 1][i]     += static_cast<float>(ci[np + 1][i])     * s10;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (next_k < kK) {
            __syncthreads();
            s_a[a_r0][xor_swizzle_u4<kU4PerRow>(a_r0, a_u0)] = pre_a0;
            s_a[a_r1][xor_swizzle_u4<kU4PerRow>(a_r1, a_u1)] = pre_a1;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 3U;
                const uint32_t u4 = lin & 7U;
                s_b[r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
            }
            s_da[da_sb][da_r & 1U][da_r >> 1U] = pre_da;
            s_db[tid & 3U][tid >> 2U] = pre_db0;
            s_db[(tid + Threads) & 3U][(tid + Threads) >> 2U] = pre_db1;
            __syncthreads();
        }
    }

    const uint32_t h_blk = (bn + wn) >> 6U;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float h_lo = dev_silu(acc[0][i]) * acc[1][i];
        const float h_hi = dev_silu(acc[2][i]) * acc[3][i];
        float amax = fmaxf(fabsf(h_lo), fabsf(h_hi));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float d = amax / 127.0f;
        const float d_out = RoundScaleFp16 ? dev_f16_bits_to_f32(dev_f32_to_f16_bits(d)) : d;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q_lo = static_cast<int32_t>(roundf(h_lo * id));
        int32_t q_hi = static_cast<int32_t>(roundf(h_hi * id));
        q_lo = (q_lo < -127) ? -127 : ((q_lo > 127) ? 127 : q_lo);
        q_hi = (q_hi < -127) ? -127 : ((q_hi > 127) ? 127 : q_hi);

        const uint32_t local_m = wm + static_cast<uint32_t>(i * 2) + half;
        if (local_m < wt.m_valid) {
            const std::size_t s_row = wt.sorted_offset + local_m;
            int8_t* dst_qs = out_h_qs + s_row * kExpertFfnDim + h_blk * 32U;
            dst_qs[idx] = static_cast<int8_t>(q_lo);
            dst_qs[16U + idx] = static_cast<int8_t>(q_hi);
            if (idx == 0U) {
                out_h_d[s_row * (kExpertFfnDim / kQ8BlockSize) + h_blk] = d_out;
            }
        }
    }
#else
    (void)x_qs; (void)x_d; (void)ptrs; (void)sorted_tok_ids;
    (void)work_tiles; (void)num_work_tiles; (void)out_h_qs; (void)out_h_d;
#endif
}

// Grouped Stage 2 (v4): VGPR-pipelined single-buffer BK=128 (BM=64, BN=128, 256 threads)
// 4x2 wave grid (matching gate_up_swiglu_v4: ~140 VGPRs, ScratchSize == 0!)
__global__ __launch_bounds__(256, 2) void k_wmma_iu8_grouped_down_scatter_v4(
    const int8_t* __restrict__ h_qs,             // [total_pairs, 512]
    const float* __restrict__ h_d,               // [total_pairs, 16]
    const DeviceExpertPtrs* __restrict__ ptrs,   // [256]
    const uint32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const MoeWorkTile* __restrict__ work_tiles,
    const uint32_t* __restrict__ num_work_tiles,
    float* __restrict__ out_moe_f32) {           // [n_tokens, 2048]
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_work_tiles) {
        return;
    }

    constexpr uint32_t BM = 64U;
    constexpr uint32_t BN = 128U;
    constexpr uint32_t BK = 128U;
    constexpr uint32_t Threads = 256U;
    constexpr uint32_t kK = kExpertFfnDim;           // 512 (4 K-steps!)
    constexpr uint32_t kBlocksK = kK / kQ8BlockSize; // 16
    constexpr uint32_t kU4PerRow = BK / 16U;         // 8
    constexpr uint32_t kBlksPerStep = BK / 32U;      // 4
    constexpr uint32_t kLoadsB = (BN * kU4PerRow) / Threads;  // 4
    constexpr uint32_t kDaStride = (BM / 2U) + 8U;   // 40
    constexpr uint32_t kDbStride = BN + 8U;          // 136

    __shared__ uint4 s_a[BM][kU4PerRow];                       // 8 KiB
    __shared__ uint4 s_b[BN][kU4PerRow];                       // 16 KiB
    __shared__ alignas(16) float s_da[kBlksPerStep][2][kDaStride]; // 1.25 KiB
    __shared__ float s_db[kBlksPerStep][kDbStride];            // 2.125 KiB
    __shared__ uint32_t s_tok[BM];                             // 256 B
    __shared__ float s_w[BM];                                  // 256 B

    const MoeWorkTile wt = work_tiles[tile_idx];
    const DeviceExpertPtrs ep = ptrs[wt.expert_id];
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;   // 0..7
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 16U;  // 0, 16, 32, 48
    const uint32_t wn = (wave_id & 1U) * 64U;   // 0, 64

    if (tid < BM) {
        if (tid < wt.m_valid) {
            s_tok[tid] = sorted_tok_ids[wt.sorted_offset + tid];
            s_w[tid] = sorted_weights[wt.sorted_offset + tid];
        } else {
            s_tok[tid] = 0U;
            s_w[tid] = 0.0f;
        }
    }

    const uint32_t m_last = (wt.m_valid > 0U) ? (wt.m_valid - 1U) : 0U;
    const uint32_t a_r0 = tid >> 3U;
    const uint32_t a_u0 = tid & 7U;
    const uint32_t a_r1 = (tid + Threads) >> 3U;
    const uint32_t a_u1 = (tid + Threads) & 7U;
    const std::size_t row_a0 = wt.sorted_offset + min(a_r0, m_last);
    const std::size_t row_a1 = wt.sorted_offset + min(a_r1, m_last);
    const uint32_t da_r = tid >> 2U;
    const uint32_t da_sb = tid & 3U;
    const std::size_t row_da = wt.sorted_offset + min(da_r, m_last);

    auto fetch_a0 = [&](uint32_t k_clamped) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(h_qs + row_a0 * kK + k_clamped + a_u0 * 16U);
    };
    auto fetch_a1 = [&](uint32_t k_clamped) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(h_qs + row_a1 * kK + k_clamped + a_u1 * 16U);
    };
    auto fetch_b = [&](uint32_t ld, uint32_t k_clamped) noexcept -> uint4 {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 3U;
        const uint32_t u4 = lin & 7U;
        return *reinterpret_cast<const uint4*>(
            ep.dn_qs + static_cast<std::size_t>(bn + r) * kK + k_clamped + u4 * 16U);
    };
    auto fetch_da = [&](uint32_t blk_clamped) noexcept -> float {
        return h_d[row_da * kBlocksK + blk_clamped + da_sb];
    };
    auto fetch_db = [&](uint32_t sl, uint32_t blk_clamped) noexcept -> float {
        const uint32_t lin = tid + sl * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t sb = lin & 3U;
        return dev_f16_bits_to_f32(
            ep.dn_d[static_cast<std::size_t>(bn + r) * kBlocksK + blk_clamped + sb].bits);
    };

    s_a[a_r0][xor_swizzle_u4<kU4PerRow>(a_r0, a_u0)] = fetch_a0(0U);
    s_a[a_r1][xor_swizzle_u4<kU4PerRow>(a_r1, a_u1)] = fetch_a1(0U);
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 3U;
        const uint32_t u4 = lin & 7U;
        s_b[r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b(ld, 0U);
    }
    s_da[da_sb][da_r & 1U][da_r >> 1U] = fetch_da(0U);
    #pragma unroll
    for (uint32_t sl = 0; sl < 2U; ++sl) {
        const uint32_t lin = tid + sl * Threads;
        s_db[lin & 3U][lin >> 2U] = fetch_db(sl, 0U);
    }
    __syncthreads();

    v8f acc[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (uint32_t k0 = 0; k0 < kK; k0 += BK) {
        const uint32_t next_k = k0 + BK;
        const uint32_t k_ld = (next_k < kK) ? next_k : (kK - BK);
        const uint32_t blk_ld = k_ld >> 5U;

        const uint4 pre_a0 = fetch_a0(k_ld);
        const uint4 pre_a1 = fetch_a1(k_ld);
        uint4 pre_b[kLoadsB];
        #pragma unroll
        for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
            pre_b[ld] = fetch_b(ld, k_ld);
        }
        const float pre_da = fetch_da(blk_ld);
        const float pre_db0 = fetch_db(0U, blk_ld);
        const float pre_db1 = fetch_db(1U, blk_ld);

        #pragma unroll
        for (uint32_t sb = 0; sb < kBlksPerStep; ++sb) {
            const uint32_t u0 = sb * 2U;
            const uint32_t u1 = u0 + 1U;
            const uint32_t r = wm + idx;
            const v4i ra0 = __builtin_bit_cast(v4i, s_a[r][xor_swizzle_u4<kU4PerRow>(r, u0)]);
            const v4i ra1 = __builtin_bit_cast(v4i, s_a[r][xor_swizzle_u4<kU4PerRow>(r, u1)]);

            const float* da_base = &s_da[sb][half][wm >> 1U];
            const float4 d_lo = *reinterpret_cast<const float4*>(da_base);
            const float4 d_hi = *reinterpret_cast<const float4*>(da_base + 4U);
            float da_reg[8];
            da_reg[0] = d_lo.x; da_reg[1] = d_lo.y; da_reg[2] = d_lo.z; da_reg[3] = d_lo.w;
            da_reg[4] = d_hi.x; da_reg[5] = d_hi.y; da_reg[6] = d_hi.z; da_reg[7] = d_hi.w;

            v4i rb0[4];
            v4i rb1[4];
            float db[4];
            v8i ci[4];
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                rb0[n] = __builtin_bit_cast(v4i, s_b[c][xor_swizzle_u4<kU4PerRow>(c, u0)]);
                ci[n] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
            }
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                rb1[n] = __builtin_bit_cast(v4i, s_b[c][xor_swizzle_u4<kU4PerRow>(c, u1)]);
                db[n] = s_db[sb][c];
                ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0, true, rb0[n], ci[n], false);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                ci[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1, true, rb1[n], ci[n], false);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (uint32_t np = 0; np < 4U; np += 2U) {
                const float db0 = db[np];
                const float db1 = db[np + 1U];
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float s00 = da_reg[i]     * db0;
                    const float s11 = da_reg[i + 1] * db1;
                    const float s01 = da_reg[i + 1] * db0;
                    const float s10 = da_reg[i]     * db1;
                    acc[np][i]         += static_cast<float>(ci[np][i])         * s00;
                    acc[np + 1][i + 1] += static_cast<float>(ci[np + 1][i + 1]) * s11;
                    acc[np][i + 1]     += static_cast<float>(ci[np][i + 1])     * s01;
                    acc[np + 1][i]     += static_cast<float>(ci[np + 1][i])     * s10;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (next_k < kK) {
            __syncthreads();
            s_a[a_r0][xor_swizzle_u4<kU4PerRow>(a_r0, a_u0)] = pre_a0;
            s_a[a_r1][xor_swizzle_u4<kU4PerRow>(a_r1, a_u1)] = pre_a1;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 3U;
                const uint32_t u4 = lin & 7U;
                s_b[r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
            }
            s_da[da_sb][da_r & 1U][da_r >> 1U] = pre_da;
            s_db[tid & 3U][tid >> 2U] = pre_db0;
            s_db[(tid + Threads) & 3U][(tid + Threads) >> 2U] = pre_db1;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t local_m = wm + static_cast<uint32_t>(i * 2) + half;
        if (local_m < wt.m_valid) {
            const std::size_t tok_base = static_cast<std::size_t>(s_tok[local_m]) * kHiddenDim;
            const float w_scale = s_w[local_m];
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t gn = bn + wn + n * 16U + idx;
                const float val = acc[n][i] * w_scale;
                const float clamped = fminf(fmaxf(val, -56.0f), 56.0f);
                const uint32_t q = static_cast<uint32_t>(__float2int_rn(clamped * 4194304.0f));
                atomicAdd(reinterpret_cast<uint32_t*>(&out_moe_f32[tok_base + gn]), q);
            }
        }
    }
#else
    (void)h_qs; (void)h_d; (void)ptrs; (void)sorted_tok_ids; (void)sorted_weights;
    (void)work_tiles; (void)num_work_tiles; (void)out_moe_f32;
#endif
}

// Grouped Stage 2: H_sorted_q8 [M_tile, 512] x W_down [2048, 512]^T -> weighted scatter-add!
template <int BM, int BN, int BK, int Threads, int MinWgs>
__global__ __launch_bounds__(Threads, MinWgs) void k_wmma_iu8_grouped_down_scatter(
    const int8_t* __restrict__ h_qs,             // [total_pairs, 512]
    const float* __restrict__ h_d,               // [total_pairs, 16]
    const DeviceExpertPtrs* __restrict__ ptrs,   // [256]
    const uint32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const MoeWorkTile* __restrict__ work_tiles,
    const uint32_t* __restrict__ num_work_tiles,
    float* __restrict__ out_moe_f32) {           // [n_tokens, 2048]
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(BN == 128 && (BK == 32 || BK == 64));
    static_assert(Threads == (BM / 16) * 2 * 32);
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_work_tiles) {
        return;
    }

    constexpr uint32_t kK = kExpertFfnDim;           // 512
    constexpr uint32_t kBlocksK = kK / kQ8BlockSize; // 16
    constexpr uint32_t kU4PerRow = BK / 16U;
    constexpr uint32_t kBlksPerStep = BK / 32U;
    constexpr uint32_t kTotalU4A = BM * kU4PerRow;
    constexpr uint32_t kTotalU4B = BN * kU4PerRow;
    constexpr uint32_t kLoadsA = (kTotalU4A + Threads - 1U) / Threads;
    constexpr uint32_t kLoadsB = (kTotalU4B + Threads - 1U) / Threads;

    __shared__ uint4 s_a[2][BM][kU4PerRow];
    __shared__ uint4 s_b[2][BN][kU4PerRow];
    __shared__ float s_da[2][BM][kBlksPerStep];
    __shared__ float s_db[2][BN][kBlksPerStep];
    __shared__ uint32_t s_tok[BM];
    __shared__ float s_w[BM];

    const MoeWorkTile wt = work_tiles[tile_idx];
    const DeviceExpertPtrs ep = ptrs[wt.expert_id];
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;
    const uint32_t wm = (wave_id >> 1U) * 16U;
    const uint32_t wn = (wave_id & 1U) * 64U;

    for (uint32_t r = tid; r < BM; r += Threads) {
        if (r < wt.m_valid) {
            s_tok[r] = sorted_tok_ids[wt.sorted_offset + r];
            s_w[r] = sorted_weights[wt.sorted_offset + r];
        } else {
            s_tok[r] = 0U;
            s_w[r] = 0.0f;
        }
    }

    auto fetch_a_u4 = [&](uint32_t lin, uint32_t k0) noexcept -> uint4 {
        if (lin >= kTotalU4A) return uint4{0U, 0U, 0U, 0U};
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        if (r >= wt.m_valid) return uint4{0U, 0U, 0U, 0U};
        return *reinterpret_cast<const uint4*>(
            h_qs + static_cast<std::size_t>(wt.sorted_offset + r) * kK + k0 + u4 * 16U);
    };

    auto fetch_b_u4 = [&](uint32_t lin, uint32_t k0) noexcept -> uint4 {
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        return *reinterpret_cast<const uint4*>(
            ep.dn_qs + static_cast<std::size_t>(bn + r) * kK + k0 + u4 * 16U);
    };

    auto store_scales = [&](uint32_t stg, uint32_t blk0) noexcept {
        for (uint32_t i = tid; i < BM * kBlksPerStep; i += Threads) {
            const uint32_t r = i / kBlksPerStep;
            const uint32_t sb = i % kBlksPerStep;
            s_da[stg][r][sb] =
                (r < wt.m_valid)
                    ? h_d[static_cast<std::size_t>(wt.sorted_offset + r) * kBlocksK + blk0 + sb]
                    : 0.0f;
        }
        for (uint32_t i = tid; i < BN * kBlksPerStep; i += Threads) {
            const uint32_t r = i / kBlksPerStep;
            const uint32_t sb = i % kBlksPerStep;
            s_db[stg][r][sb] = dev_f16_bits_to_f32(
                ep.dn_d[static_cast<std::size_t>(bn + r) * kBlocksK + blk0 + sb].bits);
        }
    };

    v8f acc0[4];
    v8f acc1[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc0[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        if (lin < kTotalU4A) {
            const uint32_t r = lin / kU4PerRow;
            const uint32_t u4 = lin % kU4PerRow;
            s_a[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_a_u4(lin, 0U);
        }
    }
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin / kU4PerRow;
        const uint32_t u4 = lin % kU4PerRow;
        s_b[0][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = fetch_b_u4(lin, 0U);
    }
    store_scales(0U, 0U);
    __syncthreads();

    uint32_t stage = 0U;
    for (uint32_t k0 = 0; k0 < kK; k0 += BK) {
        const uint32_t next_k = k0 + BK;
        uint4 pre_a[kLoadsA];
        uint4 pre_b[kLoadsB];
        if (next_k < kK) {
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                pre_a[ld] = fetch_a_u4(tid + ld * Threads, next_k);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                pre_b[ld] = fetch_b_u4(tid + ld * Threads, next_k);
            }
        }

        v8f step_sum[4];
        #pragma unroll
        for (uint32_t n = 0; n < 4U; ++n) {
            step_sum[n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        #pragma unroll
        for (uint32_t sb = 0; sb < kBlksPerStep; ++sb) {
            const uint32_t u0 = sb * 2U;
            const uint32_t u1 = u0 + 1U;
            const uint32_t r = wm + idx;
            const v4i ra0 = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u0)]);
            const v4i ra1 = __builtin_bit_cast(v4i, s_a[stage][r][xor_swizzle_u4<kU4PerRow>(r, u1)]);

            float da_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da_reg[i] = s_da[stage][wm + static_cast<uint32_t>(i * 2) + half][sb];
            }

            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                const v4i rb0 = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u0)]);
                const v4i rb1 = __builtin_bit_cast(v4i, s_b[stage][c][xor_swizzle_u4<kU4PerRow>(c, u1)]);
                const float db_val = s_db[stage][c][sb];

                v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra0, true, rb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ra1, true, rb1, ci, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    step_sum[n][i] += static_cast<float>(ci[i]) * (da_reg[i] * db_val);
                }
            }
        }
        if (((k0 / BK) & 1U) == 0U) {
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) acc0[n] += step_sum[n];
        } else {
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) acc1[n] += step_sum[n];
        }

        if (next_k < kK) {
            const uint32_t nxt = stage ^ 1U;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                if (lin < kTotalU4A) {
                    const uint32_t r = lin / kU4PerRow;
                    const uint32_t u4 = lin % kU4PerRow;
                    s_a[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_a[ld];
                }
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin / kU4PerRow;
                const uint32_t u4 = lin % kU4PerRow;
                s_b[nxt][r][xor_swizzle_u4<kU4PerRow>(r, u4)] = pre_b[ld];
            }
            store_scales(nxt, next_k >> 5U);
            stage = nxt;
            __syncthreads();
        }
    }

    v8f acc[4];
    #pragma unroll
    for (uint32_t n = 0; n < 4U; ++n) {
        acc[n] = acc0[n] + acc1[n];
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t local_m = wm + static_cast<uint32_t>(i * 2) + half;
        if (local_m < wt.m_valid) {
            const std::size_t tok_base = static_cast<std::size_t>(s_tok[local_m]) * kHiddenDim;
            const float w_scale = s_w[local_m];
            #pragma unroll
            for (uint32_t n = 0; n < 4U; ++n) {
                const uint32_t gn = bn + wn + n * 16U + idx;
                const float val = acc[n][i] * w_scale;
                const float clamped = fminf(fmaxf(val, -56.0f), 56.0f);
                const uint32_t q = static_cast<uint32_t>(__float2int_rn(clamped * 4194304.0f));
                atomicAdd(reinterpret_cast<uint32_t*>(&out_moe_f32[tok_base + gn]), q);
            }
        }
    }
#else
    (void)h_qs; (void)h_d; (void)ptrs; (void)sorted_tok_ids; (void)sorted_weights;
    (void)work_tiles; (void)num_work_tiles; (void)out_moe_f32;
#endif
}


__global__ __launch_bounds__(256, 4) void k_add_tensors_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    std::size_t count,
    float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    for (std::size_t i = tid; i < count; i += stride) {
        out[i] = a[i] + b[i];
    }
#else
    (void)a; (void)b; (void)count; (void)out;
#endif
}


__global__ __launch_bounds__(256, 4) void k_moe_f32_to_i32_q22_inplace(
    float* __restrict__ buf,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t vec_cnt = count >> 2U;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    auto* f4 = reinterpret_cast<float4*>(buf);
    auto* i4 = reinterpret_cast<int4*>(buf);
    for (std::size_t i = tid; i < vec_cnt; i += stride) {
        const float4 v = f4[i];
        i4[i] = make_int4(
            __float2int_rn(fminf(fmaxf(v.x, -56.0f), 56.0f) * 4194304.0f),
            __float2int_rn(fminf(fmaxf(v.y, -56.0f), 56.0f) * 4194304.0f),
            __float2int_rn(fminf(fmaxf(v.z, -56.0f), 56.0f) * 4194304.0f),
            __float2int_rn(fminf(fmaxf(v.w, -56.0f), 56.0f) * 4194304.0f));
    }
    const std::size_t tail = vec_cnt << 2U;
    auto* ibuf = reinterpret_cast<int32_t*>(buf);
    for (std::size_t i = tail + tid; i < count; i += stride) {
        ibuf[i] = __float2int_rn(fminf(fmaxf(buf[i], -56.0f), 56.0f) * 4194304.0f);
    }
#else
    (void)buf; (void)count;
#endif
}

__global__ __launch_bounds__(256, 4) void k_moe_merge_i32_q22_cpu_shexp(
    float* __restrict__ moe_out_io,
    const int32_t* cpu_i32,
    const float* __restrict__ shexp_f32,
    float* ffn_out,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kInvQ22 = 1.0f / 4194304.0f;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    const auto* gpu_i32 = reinterpret_cast<const int32_t*>(moe_out_io);
    for (std::size_t i = tid; i < count; i += stride) {
        const int32_t sum_q = gpu_i32[i] + cpu_i32[i];
        const float moe_v = static_cast<float>(sum_q) * kInvQ22;
        const float sh_v = (shexp_f32 != nullptr) ? shexp_f32[i] : 0.0f;
        moe_out_io[i] = moe_v;
        if (ffn_out != nullptr) {
            ffn_out[i] = moe_v + sh_v;
        }
    }
#else
    (void)moe_out_io; (void)cpu_i32; (void)shexp_f32; (void)ffn_out; (void)count;
#endif
}

__global__ __launch_bounds__(256, 4) void k_moe_i32_q22_to_f32_inplace(
    float* __restrict__ buf,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kInvQ22 = 1.0f / 4194304.0f;
    const std::size_t vec_cnt = count >> 2U;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    const auto* i4 = reinterpret_cast<const int4*>(buf);
    auto* f4 = reinterpret_cast<float4*>(buf);
    for (std::size_t i = tid; i < vec_cnt; i += stride) {
        const int4 q = i4[i];
        f4[i] = make_float4(static_cast<float>(q.x) * kInvQ22,
                            static_cast<float>(q.y) * kInvQ22,
                            static_cast<float>(q.z) * kInvQ22,
                            static_cast<float>(q.w) * kInvQ22);
    }
    const std::size_t tail = vec_cnt << 2U;
    const auto* ibuf = reinterpret_cast<const int32_t*>(buf);
    for (std::size_t i = tail + tid; i < count; i += stride) {
        buf[i] = static_cast<float>(ibuf[i]) * kInvQ22;
    }
#else
    (void)buf; (void)count;
#endif
}

template <bool AddToExisting>
__global__ __launch_bounds__(256, 4) void k_moe_i64_to_f32_finalize(
    const int64_t* __restrict__ acc_i64,
    std::size_t count,
    float* __restrict__ out_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kInvScale = 1.0f / 16777216.0f;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    for (std::size_t i = tid; i < count; i += stride) {
        const float v = static_cast<float>(acc_i64[i]) * kInvScale;
        if constexpr (AddToExisting) {
            out_f32[i] += v;
        } else {
            out_f32[i] = v;
        }
    }
#else
    (void)acc_i64; (void)count; (void)out_f32;
#endif
}

void launch_iu8_dense_arm(int arm,
                          const int8_t* d_x_qs,
                          const float* d_x_d,
                          const Q8_0SView& d_w,
                          uint32_t M,
                          float* d_out,
                          hipStream_t stream) noexcept {
    const uint32_t N = d_w.rows;
    const uint32_t K = d_w.cols;
    const int eff_arm =
        (arm == 104) ? (((K % 512U) == 0U) ? 104 : (((K % 128U) == 0U) ? 4 : (((K % 64U) == 0U) ? 5 : 0))) :
        (((K % 128U) != 0U && arm == 4) ? 5 : (((K % 64U) != 0U && arm >= 1) ? 0 : arm));
    auto grid2d = [&](uint32_t bm, uint32_t bn) -> uint32_t {
        return ((M + bm - 1U) / bm) * ((N + bn - 1U) / bn);
    };
    switch (eff_arm) {
        case 0:
            k_wmma_iu8_dense_xor<64, 64, 32, 128, 4, false, false>
                <<<dim3(grid2d(64, 64)), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        case 1:
            k_wmma_iu8_dense_xor<64, 64, 64, 128, 4, true, false>
                <<<dim3(grid2d(64, 64)), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        case 2:
            k_wmma_iu8_dense_xor<128, 64, 64, 256, 4, true, false>
                <<<dim3(grid2d(128, 64)), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        case 3:
            k_wmma_iu8_dense_xor<64, 128, 64, 256, 4, true, false>
                <<<dim3(grid2d(64, 128)), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        case 104: {
            const uint32_t g2d = grid2d(64, 128);
            k_wmma_iu8_dense_xor<64, 128, 128, 256, 4, false, true, true>
                <<<dim3(g2d, 4U), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        }
        case 4: {
            const uint32_t g2d = grid2d(64, 128);
            k_wmma_iu8_dense_xor<64, 128, 128, 256, 4, false, true, false>
                <<<dim3(g2d), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
        }
        case 5:
        default:
            k_wmma_iu8_dense_xor<64, 128, 64, 256, 4, false, true>
                <<<dim3(grid2d(64, 128)), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_w.qs_plane, d_w.d_plane, d_out, M, N, K);
            break;
    }
}

template <bool RoundScaleFp16 = true>
void launch_iu8_moe_arm(int arm,
                        const int8_t* d_x_qs,
                        const float* d_x_d,
                        const int32_t* d_topk_ids,
                        const float* d_topk_weights,
                        uint32_t n_tokens,
                        const DeviceExpertPtrs* d_slot_ptrs,
                        PrefillMoeWorkspace& ws,
                        float* d_moe_out_f32,
                        hipStream_t stream,
                        uint32_t max_active_experts = kNumExperts) noexcept {
    const uint32_t pairs = n_tokens * kNumExpertsUsed;
    const uint32_t e_cap = std::min<uint32_t>(max_active_experts, kNumExperts);
    auto max_tiles_for = [&](uint32_t bm) -> uint32_t {
        return std::min<uint32_t>(pairs, e_cap + (pairs + bm - 1U) / bm);
    };
    switch (arm) {
        case 0: {
            const uint32_t mt = max_tiles_for(16U);
            k_moe_build_worklist<16><<<dim3(1), dim3(256), 0, stream>>>(
                d_topk_ids, d_topk_weights, n_tokens, d_slot_ptrs,
                ws.d_sorted_tok_ids, ws.d_sorted_weights, ws.d_work_tiles, ws.d_num_work_tiles);
            k_wmma_iu8_grouped_gate_up_swiglu<16, 128, 32, 64, 4, RoundScaleFp16>
                <<<dim3(1024U / 128U, mt), dim3(64), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
            k_wmma_iu8_grouped_down_scatter<16, 128, 32, 64, 4>
                <<<dim3(2048U / 128U, mt), dim3(64), 0, stream>>>(
                    ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs,
                    ws.d_sorted_tok_ids, ws.d_sorted_weights,
                    ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
            break;
        }
        case 2: {
            const uint32_t mt = max_tiles_for(64U);
            k_moe_build_worklist<64><<<dim3(1), dim3(256), 0, stream>>>(
                d_topk_ids, d_topk_weights, n_tokens, d_slot_ptrs,
                ws.d_sorted_tok_ids, ws.d_sorted_weights, ws.d_work_tiles, ws.d_num_work_tiles);
            k_wmma_iu8_grouped_gate_up_swiglu<64, 128, 64, 256, 4, RoundScaleFp16>
                <<<dim3(1024U / 128U, mt), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
            k_wmma_iu8_grouped_down_scatter<64, 128, 64, 256, 4>
                <<<dim3(2048U / 128U, mt), dim3(256), 0, stream>>>(
                    ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs,
                    ws.d_sorted_tok_ids, ws.d_sorted_weights,
                    ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
            break;
        }
        case 4: {
            const uint32_t mt = max_tiles_for(64U);
            k_moe_build_worklist<64><<<dim3(1), dim3(256), 0, stream>>>(
                d_topk_ids, d_topk_weights, n_tokens, d_slot_ptrs,
                ws.d_sorted_tok_ids, ws.d_sorted_weights, ws.d_work_tiles, ws.d_num_work_tiles);
            k_wmma_iu8_grouped_gate_up_swiglu_v4<RoundScaleFp16>
                <<<dim3(1024U / 128U, mt), dim3(256), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
            k_wmma_iu8_grouped_down_scatter_v4
                <<<dim3(2048U / 128U, mt), dim3(256), 0, stream>>>(
                    ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs,
                    ws.d_sorted_tok_ids, ws.d_sorted_weights,
                    ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
            break;
        }
        case 3: {
            const uint32_t mt = max_tiles_for(32U);
            k_moe_build_worklist<32><<<dim3(1), dim3(256), 0, stream>>>(
                d_topk_ids, d_topk_weights, n_tokens, d_slot_ptrs,
                ws.d_sorted_tok_ids, ws.d_sorted_weights, ws.d_work_tiles, ws.d_num_work_tiles);
            k_wmma_iu8_grouped_gate_up_swiglu<32, 128, 32, 128, 4, RoundScaleFp16>
                <<<dim3(1024U / 128U, mt), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
            k_wmma_iu8_grouped_down_scatter<32, 128, 32, 128, 4>
                <<<dim3(2048U / 128U, mt), dim3(128), 0, stream>>>(
                    ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs,
                    ws.d_sorted_tok_ids, ws.d_sorted_weights,
                    ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
            break;
        }
        case 1:
        default: {
            const uint32_t mt = max_tiles_for(32U);
            k_moe_build_worklist<32><<<dim3(1), dim3(256), 0, stream>>>(
                d_topk_ids, d_topk_weights, n_tokens, d_slot_ptrs,
                ws.d_sorted_tok_ids, ws.d_sorted_weights, ws.d_work_tiles, ws.d_num_work_tiles);
            k_wmma_iu8_grouped_gate_up_swiglu<32, 128, 64, 128, 3, RoundScaleFp16>
                <<<dim3(1024U / 128U, mt), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
            k_wmma_iu8_grouped_down_scatter<32, 128, 64, 128, 3>
                <<<dim3(2048U / 128U, mt), dim3(128), 0, stream>>>(
                    ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs,
                    ws.d_sorted_tok_ids, ws.d_sorted_weights,
                    ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
            break;
        }
    }
}

double vec_percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = static_cast<double>(v.size() - 1U) * q;
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

}  // namespace

// ============================================================================
// 4. Public Q8 Quantization, Router, Dense iu8 WMMA & ABBA Multi-Tile Screen
// ============================================================================

hipError_t quantize_act_q8_prefill_gpu(const float* d_x_f32,
                                       uint32_t n_tokens,
                                       uint32_t cols,
                                       int8_t* d_out_qs,
                                       float* d_out_d,
                                       Q8ScaleMode scale_mode,
                                       hipStream_t stream) noexcept {
    if (n_tokens == 0 || cols == 0) return hipSuccess;
    if (!d_x_f32 || !d_out_qs || !d_out_d || (cols % kQ8BlockSize) != 0U) {
        return hipErrorInvalidValue;
    }
    const uint32_t total_blocks = n_tokens * (cols / kQ8BlockSize);
    if (scale_mode == Q8ScaleMode::kFullScaleFp32) {
        k_prefill_quant_q8<false><<<dim3((total_blocks + 7U) / 8U), dim3(256), 0, stream>>>(
            d_x_f32, total_blocks, d_out_qs, d_out_d);
    } else {
        k_prefill_quant_q8<true><<<dim3((total_blocks + 7U) / 8U), dim3(256), 0, stream>>>(
            d_x_f32, total_blocks, d_out_qs, d_out_d);
    }
    return hipGetLastError();
}

hipError_t moe_route_topk_prefill_gpu(const float* d_logits_f32,
                                      uint32_t n_tokens,
                                      int32_t* d_out_topk_ids,
                                      float* d_out_topk_weights,
                                      hipStream_t stream) noexcept {
    if (n_tokens == 0) return hipSuccess;
    if (!d_logits_f32 || !d_out_topk_ids || !d_out_topk_weights) return hipErrorInvalidValue;
    k_prefill_moe_route_topk<<<dim3(n_tokens), dim3(256), 0, stream>>>(
        d_logits_f32, d_out_topk_ids, d_out_topk_weights);
    return hipGetLastError();
}

hipError_t gemm_q8s_wmma_prequant_prefill_gpu(const Q8_0SView& d_w,
                                              const int8_t* d_x_qs,
                                              const float* d_x_d,
                                              uint32_t n_tokens,
                                              float* d_out_f32,
                                              int arm_override,
                                              hipStream_t stream) noexcept {
    if (n_tokens == 0 || d_w.rows == 0) return hipSuccess;
    if (!d_w.qs_plane || !d_w.d_plane || !d_x_qs || !d_x_d || !d_out_f32 ||
        (d_w.cols % kQ8BlockSize) != 0U) {
        return hipErrorInvalidValue;
    }
    int arm = (arm_override >= 0)
                  ? arm_override
                  : g_best_iu8_dense_arm.load(std::memory_order_relaxed);
    if (arm_override < 0 && (d_w.rows <= 128U || (d_w.rows <= 256U && n_tokens <= 1024U))) {
        arm = 1;  // 64x64x64: doubles active CUs on narrow N=96 (beta_alpha) / N=256 (hc_down)!
    }
    launch_iu8_dense_arm(arm, d_x_qs, d_x_d, d_w, n_tokens, d_out_f32, stream);
    return hipGetLastError();
}

hipError_t gemm_q8s_wmma_prefill_gpu(const Q8_0SView& d_w,
                                     const float* d_x_f32,
                                     int8_t* d_tmp_x_qs,
                                     float* d_tmp_x_d,
                                     uint32_t n_tokens,
                                     float* d_out_f32,
                                     int arm_override,
                                     Q8ScaleMode scale_mode,
                                     hipStream_t stream) noexcept {
    if (n_tokens == 0 || d_w.rows == 0) return hipSuccess;
    XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_prefill_gpu(
        d_x_f32, n_tokens, d_w.cols, d_tmp_x_qs, d_tmp_x_d, scale_mode, stream));
    return gemm_q8s_wmma_prequant_prefill_gpu(
        d_w, d_tmp_x_qs, d_tmp_x_d, n_tokens, d_out_f32, arm_override, stream);
}

bool PrefillMoeWorkspace::bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept {
    if (dev_buf == nullptr || max_tok == 0 || buf_bytes < required_bytes(max_tok)) {
        return false;
    }
    auto* cur = static_cast<uint8_t*>(dev_buf);
    auto carve = [&](std::size_t nb) noexcept -> void* {
        void* p = cur;
        cur += align_up(nb, 128);
        return p;
    };

    const std::size_t t = max_tok;
    const std::size_t pairs = t * kNumExpertsUsed;
    const std::size_t tiles = kNumExperts + (pairs + 15U) / 16U;

    d_x_qs = static_cast<int8_t*>(carve(t * kHiddenDim));
    d_x_d = static_cast<float*>(carve(t * (kHiddenDim / kQ8BlockSize) * sizeof(float)));
    d_logits_256 = static_cast<float*>(carve(t * kNumExperts * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(carve(pairs * sizeof(int32_t)));
    d_topk_w = static_cast<float*>(carve(pairs * sizeof(float)));
    d_h_sorted_qs = static_cast<int8_t*>(carve(pairs * kExpertFfnDim));
    d_h_sorted_d = static_cast<float*>(carve(pairs * (kExpertFfnDim / kQ8BlockSize) * sizeof(float)));
    d_sorted_tok_ids = static_cast<uint32_t*>(carve(pairs * sizeof(uint32_t)));
    d_sorted_weights = static_cast<float*>(carve(pairs * sizeof(float)));
    d_work_tiles = static_cast<MoeWorkTile*>(carve(tiles * sizeof(MoeWorkTile)));
    d_num_work_tiles = static_cast<uint32_t*>(carve(128U));
    d_expert_counts = static_cast<uint32_t*>(carve(kNumExperts * sizeof(uint32_t)));
    d_expert_offsets = static_cast<uint32_t*>(carve(kNumExperts * sizeof(uint32_t)));
    d_expert_cursors = static_cast<uint32_t*>(carve(kNumExperts * sizeof(uint32_t)));
    d_slot_ptrs = static_cast<DeviceExpertPtrs*>(carve(kNumExperts * sizeof(DeviceExpertPtrs)));
    d_shexp_gu = static_cast<float*>(carve(t * (2U * kSharedExpertFfnDim) * sizeof(float)));
    d_shexp_h = static_cast<float*>(carve(t * kSharedExpertFfnDim * sizeof(float)));
    d_shexp_out = static_cast<float*>(carve(t * kHiddenDim * sizeof(float)));
    max_tokens = max_tok;
    max_work_tiles = static_cast<uint32_t>(tiles);
    return true;
}

bool run_iu8_wmma_abba_screen(VramArena& arena,
                              std::vector<Iu8TileAbbaEntry>* out_entries,
                              int* out_best_dense_arm,
                              int* out_best_moe_arm) {
    static constexpr const char* kDenseNames[6] = {
        "iu8_64x64x32_w4_sb_base",
        "iu8_64x64x64_w4_db",
        "iu8_128x64x64_w8_db",
        "iu8_64x128x64_w8_db",
        "iu8_64x128x128_w8_vpipe",
        "iu8_64x128x64_w8_vpipe",
    };
    static constexpr const char* kMoeNames[5] = {
        "moe_16x128x32_w2_db",
        "moe_32x128x64_w4_db",
        "moe_64x128x64_w8_db",
        "moe_32x128x32_w4_db",
    };

    constexpr uint32_t M = 1024;
    constexpr uint32_t N = 12288;
    constexpr uint32_t K = 2048;

    auto* d_x_qs = static_cast<int8_t*>(arena.suballoc(static_cast<std::size_t>(M) * K, 256));
    auto* d_x_d = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(M) * (K / 32U) * sizeof(float), 256));
    auto* d_w_qs = static_cast<int8_t*>(arena.suballoc(static_cast<std::size_t>(N) * K, 256));
    auto* d_w_d = static_cast<fp16_t*>(arena.suballoc(static_cast<std::size_t>(N) * (K / 32U) * sizeof(fp16_t), 256));
    auto* d_ref = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(M) * N * sizeof(float), 256));
    auto* d_cand = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(M) * N * sizeof(float), 256));
    if (!d_x_qs || !d_x_d || !d_w_qs || !d_w_d || !d_ref || !d_cand) {
        return false;
    }

    // Deterministic non-trivial int8 + scale fill
    std::vector<float> h_xd(M * (K / 32U), 0.015625f);
    std::vector<fp16_t> h_wd(N * (K / 32U), fp16_t::from_f32(0.015625f));
    (void)hipMemset(d_x_qs, 0x03, static_cast<std::size_t>(M) * K);
    (void)hipMemset(d_w_qs, 0x05, static_cast<std::size_t>(N) * K);
    (void)hipMemcpy(d_x_d, h_xd.data(), h_xd.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w_d, h_wd.data(), h_wd.size() * sizeof(fp16_t), hipMemcpyHostToDevice);

    Q8_0SView wv{};
    wv.qs_plane = d_w_qs;
    wv.d_plane = d_w_d;
    wv.rows = N;
    wv.cols = K;

    // Reference output from Arm 0 baseline
    (void)hipMemset(d_ref, 0xFF, static_cast<std::size_t>(M) * N * sizeof(float));
    launch_iu8_dense_arm(0, d_x_qs, d_x_d, wv, M, d_ref, nullptr);
    (void)hipDeviceSynchronize();
    std::vector<float> h_ref(4096), h_cand(4096);
    (void)hipMemcpy(h_ref.data(), d_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost);

    ScopedHipEvent ev0, ev1;
    if (ev0.init() != hipSuccess || ev1.init() != hipSuccess) return false;

    auto time_once = [&](auto&& fn) -> double {
        (void)hipEventRecord(ev0.get(), nullptr);
        fn();
        (void)hipEventRecord(ev1.get(), nullptr);
        (void)hipEventSynchronize(ev1.get());
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, ev0.get(), ev1.get());
        return static_cast<double>(ms);
    };

    if (out_entries != nullptr) out_entries->clear();
    int best_dense = 0;
    double best_dense_ms = 1e9;
    const double dense_ops = 2.0 * static_cast<double>(M) * N * K;

    for (int arm = 0; arm < 6; ++arm) {
        (void)hipMemset(d_cand, 0xFF, static_cast<std::size_t>(M) * N * sizeof(float));
        launch_iu8_dense_arm(arm, d_x_qs, d_x_d, wv, M, d_cand, nullptr);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(h_cand.data(), d_cand, 4096 * sizeof(float), hipMemcpyDeviceToHost);
        bool ok = true;
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            if (!std::isfinite(h_cand[i]) || std::fabs(h_cand[i] - h_ref[i]) > 1e-3f) {
                ok = false;
                break;
            }
        }

        // Warmup + 7 ABBA interleaved rounds (base1 -> cand -> cand -> base2)
        launch_iu8_dense_arm(0, d_x_qs, d_x_d, wv, M, d_ref, nullptr);
        launch_iu8_dense_arm(arm, d_x_qs, d_x_d, wv, M, d_cand, nullptr);
        (void)hipDeviceSynchronize();

        std::vector<double> base_ms, cand_ms;
        for (int r = 0; r < 7; ++r) {
            base_ms.push_back(time_once([&]() { launch_iu8_dense_arm(0, d_x_qs, d_x_d, wv, M, d_ref, nullptr); }));
            cand_ms.push_back(time_once([&]() { launch_iu8_dense_arm(arm, d_x_qs, d_x_d, wv, M, d_cand, nullptr); }));
            cand_ms.push_back(time_once([&]() { launch_iu8_dense_arm(arm, d_x_qs, d_x_d, wv, M, d_cand, nullptr); }));
            base_ms.push_back(time_once([&]() { launch_iu8_dense_arm(0, d_x_qs, d_x_d, wv, M, d_ref, nullptr); }));
        }

        Iu8TileAbbaEntry ent{};
        ent.arm_id = arm;
        ent.arm_name = kDenseNames[arm];
        ent.M = M; ent.N = N; ent.K = K;
        ent.base_p10_ms = vec_percentile(base_ms, 0.10);
        ent.base_p50_ms = vec_percentile(base_ms, 0.50);
        ent.cand_p50_ms = vec_percentile(cand_ms, 0.50);
        ent.cand_p90_ms = vec_percentile(cand_ms, 0.90);
        ent.tops_p50 = dense_ops / (ent.cand_p50_ms * 1e-3) / 1e12;
        ent.parity_ok = ok;
        ent.robust_win = ok && (arm == 0 || ent.cand_p90_ms < ent.base_p10_ms);
        if (ok && ent.cand_p50_ms < best_dense_ms) {
            best_dense_ms = ent.cand_p50_ms;
            best_dense = arm;
        }
        if (out_entries != nullptr) out_entries->push_back(ent);
    }

    // Screen Grouped MoE 4 tile arms at chunk = 1024 (realistic skewed 256-expert Zipf routing,
    // mapping 32 distinct physical expert slots inside a 108 MiB slice)
    PrefillMoeWorkspace mws{};
    void* d_mws_buf = arena.suballoc(PrefillMoeWorkspace::required_bytes(M), 256);
    uint8_t* d_exp32 = static_cast<uint8_t*>(arena.suballoc(32ULL * kTrunkExpertStrideBytes, 256));
    if (!d_mws_buf || !d_exp32 || !mws.bind(d_mws_buf, PrefillMoeWorkspace::required_bytes(M), M)) {
        return false;
    }
    (void)hipMemset(d_exp32, 0x02, 32ULL * kTrunkExpertStrideBytes);

    std::vector<DeviceExpertPtrs> h_ptrs(kNumExperts);
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        h_ptrs[e] = PrefillMoeStreamer::make_expert_ptrs(
            d_exp32 + static_cast<std::size_t>(e & 31U) * kTrunkExpertStrideBytes);
    }
    (void)hipMemcpy(mws.d_slot_ptrs, h_ptrs.data(), kNumExperts * sizeof(DeviceExpertPtrs), hipMemcpyHostToDevice);

    std::vector<int32_t> h_topk(M * kNumExpertsUsed);
    std::vector<float> h_topw(M * kNumExpertsUsed, 0.125f);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            // Skewed hot+tail expert distribution matching real Qwen4 seq4 routing
            const uint32_t e = (r < 5U) ? ((t * 7U + r * 13U) % 64U)
                                        : (64U + ((t * 19U + r * 37U) % 192U));
            h_topk[t * kNumExpertsUsed + r] = static_cast<int32_t>(e);
        }
    }
    (void)hipMemcpy(mws.d_topk_ids, h_topk.data(), h_topk.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(mws.d_topk_w, h_topw.data(), h_topw.size() * sizeof(float), hipMemcpyHostToDevice);

    (void)hipMemset(d_ref, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
    (void)hipMemset(d_ref, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
    launch_iu8_moe_arm(0, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_ref, nullptr);
    (void)moe_i32_to_f32_inplace_gpu(d_ref, M, nullptr);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(h_ref.data(), d_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost);

    int best_moe = 1;
    double best_moe_ms = 1e9;
    const double moe_ops = 2.0 * static_cast<double>(M * kNumExpertsUsed) *
                           (2048.0 * 1024.0 + 512.0 * 2048.0);

    for (int arm = 0; arm < 4; ++arm) {
        (void)hipMemset(d_cand, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
        (void)hipMemset(d_cand, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
        launch_iu8_moe_arm(arm, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_cand, nullptr);
        (void)moe_i32_to_f32_inplace_gpu(d_cand, M, nullptr);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(h_cand.data(), d_cand, 4096 * sizeof(float), hipMemcpyDeviceToHost);
        bool ok = true;
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            if (!std::isfinite(h_cand[i]) || std::fabs(h_cand[i] - h_ref[i]) > 1e-2f) {
                ok = false;
                break;
            }
        }

        std::vector<double> base_ms, cand_ms;
        for (int r = 0; r < 6; ++r) {
            base_ms.push_back(time_once([&]() {
                (void)hipMemsetAsync(d_ref, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
                launch_iu8_moe_arm(0, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_cand, nullptr);
            }));
            cand_ms.push_back(time_once([&]() {
                (void)hipMemsetAsync(d_cand, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
                launch_iu8_moe_arm(arm, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_cand, nullptr);
            }));
            cand_ms.push_back(time_once([&]() {
                (void)hipMemsetAsync(d_cand, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
                launch_iu8_moe_arm(arm, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_cand, nullptr);
            }));
            base_ms.push_back(time_once([&]() {
                (void)hipMemsetAsync(d_ref, 0, static_cast<std::size_t>(M) * kHiddenDim * sizeof(float));
                launch_iu8_moe_arm(0, d_x_qs, d_x_d, mws.d_topk_ids, mws.d_topk_w, M, mws.d_slot_ptrs, mws, d_cand, nullptr);
            }));
        }

        Iu8TileAbbaEntry ent{};
        ent.arm_id = 100 + arm;
        ent.arm_name = kMoeNames[arm];
        ent.M = M; ent.N = 1024; ent.K = 2048;
        ent.base_p10_ms = vec_percentile(base_ms, 0.10);
        ent.base_p50_ms = vec_percentile(base_ms, 0.50);
        ent.cand_p50_ms = vec_percentile(cand_ms, 0.50);
        ent.cand_p90_ms = vec_percentile(cand_ms, 0.90);
        ent.tops_p50 = moe_ops / (ent.cand_p50_ms * 1e-3) / 1e12;
        ent.parity_ok = ok;
        ent.robust_win = ok && (ent.cand_p90_ms < ent.base_p10_ms);
        if (ok && ent.cand_p50_ms < best_moe_ms) {
            best_moe_ms = ent.cand_p50_ms;
            best_moe = arm;
        }
        if (out_entries != nullptr) out_entries->push_back(ent);
    }

    g_best_iu8_dense_arm.store(best_dense, std::memory_order_relaxed);
    g_best_iu8_moe_arm.store(best_moe, std::memory_order_relaxed);
    if (out_best_dense_arm != nullptr) *out_best_dense_arm = best_dense;
    if (out_best_moe_arm != nullptr) *out_best_moe_arm = best_moe;
    return true;
}

// ============================================================================
// 5. PrefillMoeStreamer (2 x 96 MiB VRAM Ping-Pong + 12.75 MiB Pinned Ring)
// ============================================================================

PrefillMoeStreamer::~PrefillMoeStreamer() {
    release();
}

DeviceExpertPtrs PrefillMoeStreamer::make_expert_ptrs(const void* dev_slot_base) noexcept {
    DeviceExpertPtrs p{};
    if (dev_slot_base == nullptr) return p;
    const auto* b = static_cast<const uint8_t*>(dev_slot_base);
    p.gu_qs = reinterpret_cast<const int8_t*>(b);
    p.gu_d = reinterpret_cast<const fp16_t*>(b + kTrunkExpertGateUpQsBytes);
    p.dn_qs = reinterpret_cast<const int8_t*>(
        b + kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes);
    p.dn_d = reinterpret_cast<const fp16_t*>(
        b + kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes + kTrunkExpertDownQsBytes);
    return p;
}

bool PrefillMoeStreamer::init(VramArena& arena,
                              uint32_t num_ring_slots,
                              uint8_t* external_pinned_base,
                              std::size_t external_pinned_bytes,
                              uint32_t num_vram_bufs,
                              bool direct_hugetlb_dma,
                              uint32_t experts_per_vbuf,
                              bool defer_vram_alloc) {
    release();
    if (num_vram_bufs < 2U || num_vram_bufs > kMaxVramBufs ||
        experts_per_vbuf == 0U || experts_per_vbuf > kMaxExpertsPerVbufCap) {
        return false;
    }
    if (!direct_hugetlb_dma && (num_ring_slots < 2U || num_ring_slots > kMaxRingSlots)) {
        return false;
    }

    num_vram_bufs_ = num_vram_bufs;
    experts_per_vbuf_ = experts_per_vbuf;
    direct_hugetlb_dma_ = direct_hugetlb_dma;
    const std::size_t vbuf_bytes =
        static_cast<std::size_t>(experts_per_vbuf_) * kTrunkExpertStrideBytes;
    if (defer_vram_alloc) {
        for (uint32_t i = 0; i < num_vram_bufs_; ++i) {
            d_ping_pong_[i] = nullptr;
        }
    } else {
        for (uint32_t i = 0; i < num_vram_bufs_; ++i) {
            d_ping_pong_[i] = static_cast<uint8_t*>(arena.suballoc(vbuf_bytes, 256));
            if (!d_ping_pong_[i]) {
                release();
                return false;
            }
        }
    }

    if (hipStreamCreateWithFlags(&stream_sdma_, hipStreamNonBlocking) != hipSuccess) {
        release();
        return false;
    }

    for (uint32_t i = 0; i < num_vram_bufs_; ++i) {
        if (hipEventCreateWithFlags(&ev_buf_ready_[i], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_buf_consumed_[i], hipEventDisableTiming) != hipSuccess) {
            release();
            return false;
        }
        (void)hipEventRecord(ev_buf_ready_[i], stream_sdma_);
        (void)hipEventRecord(ev_buf_consumed_[i], stream_sdma_);
    }

    if (!direct_hugetlb_dma_) {
        const std::size_t need_bytes = static_cast<std::size_t>(num_ring_slots) * kTrunkExpertStrideBytes;
        const bool use_external = (external_pinned_base != nullptr);
        if (use_external) {
            if (external_pinned_bytes < need_bytes) {
                release();
                return false;
            }
        } else {
            if (!pinned_ring_.init(need_bytes + 4096U, PinnedMode::kCachedDma)) {
                release();
                return false;
            }
        }
        num_ring_slots_ = num_ring_slots;
        for (uint32_t s = 0; s < num_ring_slots_; ++s) {
            void* h_ptr = nullptr;
            if (use_external) {
                h_ptr = external_pinned_base + static_cast<std::size_t>(s) * kTrunkExpertStrideBytes;
            } else {
                if (!pinned_ring_.suballoc(kTrunkExpertStrideBytes, &h_ptr, nullptr, 256)) {
                    release();
                    return false;
                }
            }
            if (hipEventCreateWithFlags(&ev_ring_done_[s], hipEventDisableTiming) != hipSuccess) {
                release();
                return false;
            }
            h_ring_slots_[s] = static_cast<uint8_t*>(h_ptr);
            (void)hipEventRecord(ev_ring_done_[s], stream_sdma_);
        }
    } else {
        num_ring_slots_ = 0U;
    }
    (void)hipStreamSynchronize(stream_sdma_);

    stop_worker_ = false;
    batch_active_.store(false, std::memory_order_relaxed);
    copy_seq_.store(0, std::memory_order_relaxed);
    copy_done_cnt_.store(kNumCopyHelpers, std::memory_order_relaxed);
    next_job_seq_ = 0;
    buf_pending_seq_.fill(0);
    buf_enqueued_seq_.fill(0);
    ring_cursor_ = 0;
    queue_.clear();
    if (!direct_hugetlb_dma_) {
        for (uint32_t h = 0; h < kNumCopyHelpers; ++h) {
            helpers_[h] = std::thread(&PrefillMoeStreamer::helper_loop, this, h);
        }
    }
    worker_ = std::thread(&PrefillMoeStreamer::worker_loop, this);
    return true;
}

bool PrefillMoeStreamer::bind_external_vram_bufs(uint8_t* base, std::size_t bytes,
                                                 uint32_t opt_experts_per_vbuf) noexcept {
    const uint32_t epv = (opt_experts_per_vbuf > 0U && opt_experts_per_vbuf <= kMaxExpertsPerVbufCap)
                             ? opt_experts_per_vbuf
                             : experts_per_vbuf_;
    if (base == nullptr || num_vram_bufs_ == 0U || epv == 0U) {
        return false;
    }
    const std::size_t vbuf_bytes =
        static_cast<std::size_t>(epv) * kTrunkExpertStrideBytes;
    if (bytes < static_cast<std::size_t>(num_vram_bufs_) * vbuf_bytes) {
        return false;
    }
    experts_per_vbuf_ = epv;
    for (uint32_t i = 0; i < num_vram_bufs_; ++i) {
        d_ping_pong_[i] = base + static_cast<std::size_t>(i) * vbuf_bytes;
    }
    return true;
}

void PrefillMoeStreamer::release() noexcept {
    if (worker_.joinable() || helpers_[0].joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_worker_ = true;
            batch_active_.store(false, std::memory_order_release);
        }
        cv_req_.notify_all();
        cv_hlp_.notify_all();
        if (worker_.joinable()) worker_.join();
        for (auto& h : helpers_) {
            if (h.joinable()) h.join();
        }
    }
    for (uint32_t s = 0; s < num_ring_slots_; ++s) {
        if (ev_ring_done_[s]) {
            (void)hipEventDestroy(ev_ring_done_[s]);
            ev_ring_done_[s] = nullptr;
        }
        h_ring_slots_[s] = nullptr;
    }
    num_ring_slots_ = 0;
    for (uint32_t i = 0; i < kMaxVramBufs; ++i) {
        if (ev_buf_ready_[i]) {
            (void)hipEventDestroy(ev_buf_ready_[i]);
            ev_buf_ready_[i] = nullptr;
        }
        if (ev_buf_consumed_[i]) {
            (void)hipEventDestroy(ev_buf_consumed_[i]);
            ev_buf_consumed_[i] = nullptr;
        }
        d_ping_pong_[i] = nullptr;
    }
    num_vram_bufs_ = 0U;
    direct_hugetlb_dma_ = false;
    if (stream_sdma_ != nullptr) {
        (void)hipStreamDestroy(stream_sdma_);
        stream_sdma_ = nullptr;
    }
    pinned_ring_.release();
}

// L3-resident DMA bounce copy: NTA-prefetches cold Hugetlb source while keeping the 9.56 MiB
// pinned bounce ring hot in the i5-14600KF 24 MiB L3 cache for zero-DRAM-write PCIe 4.0 snoop!
inline void copy_hugetlb_to_pinned_nt(uint8_t* __restrict__ dst,
                                      const uint8_t* __restrict__ src,
                                      std::size_t nbytes) noexcept {
#if defined(__AVX2__) && !defined(__HIP_DEVICE_COMPILE__)
    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 31ULL) == 0ULL;
    if (aligned32 && (nbytes & 127ULL) == 0ULL) {
        for (std::size_t off = 0; off < nbytes; off += 128ULL) {
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 512ULL), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + off + 576ULL), _MM_HINT_NTA);
            const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 32ULL));
            const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 64ULL));
            const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 96ULL));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 32ULL), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 64ULL), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 96ULL), v3);
        }
        return;
    }
#endif
    std::memcpy(dst, src, nbytes);
}

inline void streamer_slice_range(uint32_t part, uint32_t total_parts,
                                 std::size_t* out_off, std::size_t* out_len) noexcept {
    const std::size_t b0 = ((static_cast<std::size_t>(part) * kTrunkExpertStrideBytes) / total_parts) & ~127ULL;
    const std::size_t b1 = (part + 1U == total_parts)
                               ? kTrunkExpertStrideBytes
                               : (((static_cast<std::size_t>(part + 1U) * kTrunkExpertStrideBytes) / total_parts) & ~127ULL);
    *out_off = b0;
    *out_len = b1 - b0;
}

void PrefillMoeStreamer::helper_loop(uint32_t helper_idx) noexcept {
    // Pin the 4 parallel DRAM->pinned staging helpers to physical P-cores {4, 6, 8, 10} (5 P-cores total = 36 GB/s!)
    (void)pin_current_thread(kCpuPWorkerCores[helper_idx + 1U]);
    std::size_t slice_off = 0, slice_len = 0;
    streamer_slice_range(helper_idx + 1U, kNumCopyHelpers + 1U, &slice_off, &slice_len);
    uint64_t seen_seq = copy_seq_.load(std::memory_order_acquire);

    while (true) {
        while (batch_active_.load(std::memory_order_acquire)) {
            const uint64_t cur = copy_seq_.load(std::memory_order_acquire);
            if (cur != seen_seq) {
                seen_seq = cur;
                copy_hugetlb_to_pinned_nt(copy_dst_ + slice_off, copy_src_ + slice_off, slice_len);
                copy_done_cnt_.fetch_add(1U, std::memory_order_release);
            } else {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_hlp_.wait(lk, [&]() { return stop_worker_ || batch_active_.load(std::memory_order_relaxed); });
        if (stop_worker_ && !batch_active_.load(std::memory_order_relaxed)) {
            return;
        }
    }
}

void PrefillMoeStreamer::worker_loop() noexcept {
    // Pin lead DMA feeder to physical P-core 2 ({2, 4, 6, 8, 10} 5-P-core parallel DRAM->L3 staging!)
    (void)pin_current_thread(kCpuPWorkerCores[0]);
    std::size_t lead_off = 0, lead_len = 0;
    streamer_slice_range(0U, kNumCopyHelpers + 1U, &lead_off, &lead_len);

    while (true) {
        PrefetchJob job{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&]() { return stop_worker_ || !queue_.empty(); });
            if (stop_worker_ && queue_.empty()) {
                return;
            }
            job = queue_.front();
            queue_.erase(queue_.begin());
            if (job.count > 0 && !direct_hugetlb_dma_) {
                batch_active_.store(true, std::memory_order_release);
            }
        }
        if (job.count > 0 && !direct_hugetlb_dma_) {
            cv_hlp_.notify_all();
        }

        const uint32_t b = job.buf_idx % num_vram_bufs_;
        if (direct_hugetlb_dma_) {
            (void)hipEventSynchronize(ev_buf_consumed_[b]);
        } else {
            (void)hipStreamWaitEvent(stream_sdma_, ev_buf_consumed_[b], 0);
        }

        if (direct_hugetlb_dma_) {
            // Direct zero-copy ROCm 10.2 Hugetlb DMA with contiguous-run coalescing (~24-27.6 GB/s!)
            uint32_t i = 0U;
            while (i < job.count) {
                const auto* base_src = static_cast<const uint8_t*>(job.host_slots[i]);
                uint32_t run = 1U;
                while (i + run < job.count) {
                    const auto* nxt = static_cast<const uint8_t*>(job.host_slots[i + run]);
                    if (nxt != base_src + static_cast<std::size_t>(run) * kTrunkExpertStrideBytes) {
                        break;
                    }
                    ++run;
                }
                uint8_t* dst_vram =
                    d_ping_pong_[b] + static_cast<std::size_t>(i) * kTrunkExpertStrideBytes;
                (void)hipMemcpyAsync(dst_vram, base_src,
                                     static_cast<std::size_t>(run) * kTrunkExpertStrideBytes,
                                     hipMemcpyHostToDevice, stream_sdma_);
                i += run;
            }
        } else {
            for (uint32_t i = 0; i < job.count; ++i) {
                const uint32_t rs = ring_cursor_ % num_ring_slots_;
                ++ring_cursor_;
                while (hipEventQuery(ev_ring_done_[rs]) == hipErrorNotReady) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }

                copy_src_ = static_cast<const uint8_t*>(job.host_slots[i]);
                copy_dst_ = h_ring_slots_[rs];
                copy_done_cnt_.store(0U, std::memory_order_relaxed);
                copy_seq_.fetch_add(1ULL, std::memory_order_release);

                copy_hugetlb_to_pinned_nt(copy_dst_ + lead_off, copy_src_ + lead_off, lead_len);
                while (copy_done_cnt_.load(std::memory_order_acquire) < kNumCopyHelpers) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }

                uint8_t* dst_vram = d_ping_pong_[b] + static_cast<std::size_t>(i) * kTrunkExpertStrideBytes;
                (void)hipMemcpyAsync(dst_vram, h_ring_slots_[rs], kTrunkExpertStrideBytes,
                                     hipMemcpyHostToDevice, stream_sdma_);
                (void)hipEventRecord(ev_ring_done_[rs], stream_sdma_);
            }
            batch_active_.store(false, std::memory_order_release);
        }
        (void)hipEventRecord(ev_buf_ready_[b], stream_sdma_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            buf_enqueued_seq_[b] = job.seq;
        }
        cv_enq_.notify_all();
    }
}

bool PrefillMoeStreamer::enqueue_prefetch_async(uint32_t buf_idx,
                                                const void* const* host_raw_slots,
                                                const uint32_t* expert_ids,
                                                uint32_t num_experts,
                                                DeviceExpertPtrs* out_ptrs_256) noexcept {
    if (!is_initialized() || num_experts > experts_per_vbuf_) {
        return false;
    }
    const uint32_t b = buf_idx % num_vram_bufs_;
    if (out_ptrs_256 != nullptr) {
        for (uint32_t i = 0; i < num_experts; ++i) {
            const uint32_t eid = expert_ids[i];
            out_ptrs_256[eid] = make_expert_ptrs(
                d_ping_pong_[b] + static_cast<std::size_t>(i) * kTrunkExpertStrideBytes);
        }
    }

    PrefetchJob job{};
    job.buf_idx = b;
    job.count = num_experts;
    for (uint32_t i = 0; i < num_experts; ++i) {
        job.host_slots[i] = host_raw_slots[i];
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        job.seq = ++next_job_seq_;
        buf_pending_seq_[b] = job.seq;
        queue_.push_back(job);
    }
    cv_req_.notify_one();
    return true;
}

hipError_t PrefillMoeStreamer::wait_ready_on_compute(uint32_t buf_idx,
                                                     hipStream_t stream_compute) noexcept {
    const uint32_t b = buf_idx % num_vram_bufs_;
    const uint64_t wait_t0 = monotonic_raw_ns();
    {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t target = buf_pending_seq_[b];
        cv_enq_.wait(lk, [&]() { return buf_enqueued_seq_[b] >= target; });
    }
    const uint64_t wait_t1 = monotonic_raw_ns();
    if (wait_t1 > wait_t0) {
        sdma_wait_ns_.fetch_add(wait_t1 - wait_t0, std::memory_order_relaxed);
    }
    return hipStreamWaitEvent(stream_compute, ev_buf_ready_[b], 0);
}

hipError_t PrefillMoeStreamer::mark_consumed_on_compute(uint32_t buf_idx,
                                                        hipStream_t stream_compute) noexcept {
    return hipEventRecord(ev_buf_consumed_[buf_idx % num_vram_bufs_], stream_compute);
}

// ============================================================================
// 6. Grouped MoE Execution (VRAM Hot Cache + stream_sdma 2x96 MiB Streaming)
// ============================================================================

hipError_t moe_f32_to_i32_inplace_gpu(float* d_buf_f32,
                                      uint32_t n_tokens,
                                      hipStream_t stream) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    if (!d_buf_f32) return hipErrorInvalidValue;
    const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
    const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>(((cnt >> 2U) + 255U) / 256U, 1920U));
    k_moe_f32_to_i32_q22_inplace<<<dim3(grid), dim3(256), 0, stream>>>(d_buf_f32, cnt);
    return hipGetLastError();
}

hipError_t moe_i32_to_f32_inplace_gpu(float* d_buf_f32,
                                      uint32_t n_tokens,
                                      hipStream_t stream) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    if (!d_buf_f32) return hipErrorInvalidValue;
    const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
    const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>(((cnt >> 2U) + 255U) / 256U, 1920U));
    k_moe_i32_q22_to_f32_inplace<<<dim3(grid), dim3(256), 0, stream>>>(d_buf_f32, cnt);
    return hipGetLastError();
}

hipError_t moe_i64_finalize_gpu(const int64_t* d_acc_i64,
                                uint32_t n_tokens,
                                float* d_out_f32,
                                bool add_to_existing,
                                hipStream_t stream) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    if (!d_acc_i64 || !d_out_f32) return hipErrorInvalidValue;
    const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
    const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>((cnt + 255U) / 256U, 960U));
    if (add_to_existing) {
        k_moe_i64_to_f32_finalize<true><<<dim3(grid), dim3(256), 0, stream>>>(d_acc_i64, cnt, d_out_f32);
    } else {
        k_moe_i64_to_f32_finalize<false><<<dim3(grid), dim3(256), 0, stream>>>(d_acc_i64, cnt, d_out_f32);
    }
    return hipGetLastError();
}

hipError_t moe_grouped_iu8_on_ptrs_gpu(const int8_t* d_x_qs,
                                       const float* d_x_d,
                                       const int32_t* d_topk_ids,
                                       const float* d_topk_weights,
                                       uint32_t n_tokens,
                                       const DeviceExpertPtrs* d_slot_ptrs_256,
                                       PrefillMoeWorkspace& ws,
                                       float* d_moe_out_f32,
                                       bool zero_output_first,
                                       int moe_arm_override,
                                       Q8ScaleMode scale_mode,
                                       hipStream_t stream,
                                       uint32_t max_active_experts,
                                       bool accumulate_only) noexcept {
    if (n_tokens == 0) return hipSuccess;
    (void)accumulate_only;
    if (!d_x_qs || !d_x_d || !d_topk_ids || !d_topk_weights || !d_slot_ptrs_256 ||
        !d_moe_out_f32 || n_tokens > ws.max_tokens) {
        return hipErrorInvalidValue;
    }
    if (zero_output_first) {
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
            d_moe_out_f32, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }
    int arm = (moe_arm_override >= 0) ? moe_arm_override : g_best_iu8_moe_arm.load(std::memory_order_relaxed);
    if (moe_arm_override < 0 && arm == 4 && n_tokens < 128U) arm = 1;
    if (scale_mode == Q8ScaleMode::kFullScaleFp32) {
        launch_iu8_moe_arm<false>(arm, d_x_qs, d_x_d, d_topk_ids, d_topk_weights, n_tokens,
                                  d_slot_ptrs_256, ws, d_moe_out_f32, stream, max_active_experts);
    } else {
        launch_iu8_moe_arm<true>(arm, d_x_qs, d_x_d, d_topk_ids, d_topk_weights, n_tokens,
                                 d_slot_ptrs_256, ws, d_moe_out_f32, stream, max_active_experts);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    if (!accumulate_only) {
        return moe_i32_to_f32_inplace_gpu(d_moe_out_f32, n_tokens, stream);
    }
    return hipSuccess;
}


hipError_t moe_presort_layer_gpu(const int32_t* d_topk_ids,
                                 const float* d_topk_weights,
                                 uint32_t n_tokens,
                                 PrefillMoeWorkspace& ws,
                                 hipStream_t stream) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    if (!d_topk_ids || !d_topk_weights || !ws.d_expert_counts || !ws.d_expert_offsets ||
        !ws.d_expert_cursors || !ws.d_sorted_tok_ids || !ws.d_sorted_weights ||
        n_tokens > ws.max_tokens) {
        return hipErrorInvalidValue;
    }
    const uint32_t total_pairs = n_tokens * kNumExpertsUsed;
    XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
        ws.d_expert_counts, 0, kNumExperts * sizeof(uint32_t), stream));
    const uint32_t hist_grid = std::min<uint32_t>(60U, std::max<uint32_t>(1U, (total_pairs + 1023U) / 1024U));
    k_moe_presort_hist<<<dim3(hist_grid), dim3(256), 0, stream>>>(
        d_topk_ids, total_pairs, ws.d_expert_counts);
    k_moe_presort_prefix<<<dim3(1), dim3(256), 0, stream>>>(
        ws.d_expert_counts, ws.d_expert_offsets, ws.d_expert_cursors);
    k_moe_presort_scatter<<<dim3(hist_grid), dim3(256), 0, stream>>>(
        d_topk_ids, d_topk_weights, total_pairs, ws.d_expert_cursors,
        ws.d_sorted_tok_ids, ws.d_sorted_weights);
    return hipGetLastError();
}

hipError_t moe_grouped_iu8_on_presorted_gpu(const int8_t* d_x_qs,
                                            const float* d_x_d,
                                            uint32_t n_tokens,
                                            const DeviceExpertPtrs* d_slot_ptrs_256,
                                            PrefillMoeWorkspace& ws,
                                            float* d_moe_out_f32,
                                            bool zero_output_first,
                                            int moe_arm_override,
                                            Q8ScaleMode scale_mode,
                                            hipStream_t stream,
                                            uint32_t max_active_experts,
                                            bool accumulate_only) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    (void)accumulate_only;
    if (!d_x_qs || !d_x_d || !d_slot_ptrs_256 || !d_moe_out_f32 ||
        !ws.d_expert_counts || !ws.d_expert_offsets || n_tokens > ws.max_tokens) {
        return hipErrorInvalidValue;
    }
    if (zero_output_first) {
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
            d_moe_out_f32, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float), stream));
    }
    int arm = (moe_arm_override >= 0) ? moe_arm_override : g_best_iu8_moe_arm.load(std::memory_order_relaxed);
    if (moe_arm_override < 0 && arm == 4 && n_tokens < 128U) arm = 1;
    const uint32_t pairs = n_tokens * kNumExpertsUsed;
    const uint32_t e_cap = std::min<uint32_t>(max_active_experts, kNumExperts);
    auto max_tiles_for = [&](uint32_t bm) -> uint32_t {
        return std::min<uint32_t>(pairs, e_cap + (pairs + bm - 1U) / bm);
    };
    const bool round_fp16 = (scale_mode != Q8ScaleMode::kFullScaleFp32);
    if (arm == 4) {
        const uint32_t mt = max_tiles_for(64U);
        k_moe_emit_tiles_from_presort<64><<<dim3(1), dim3(256), 0, stream>>>(
            d_slot_ptrs_256, ws.d_expert_counts, ws.d_expert_offsets, ws.d_work_tiles, ws.d_num_work_tiles);
        if (round_fp16) {
            k_wmma_iu8_grouped_gate_up_swiglu_v4<true><<<dim3(1024U / 128U, mt), dim3(256), 0, stream>>>(
                d_x_qs, d_x_d, d_slot_ptrs_256, ws.d_sorted_tok_ids,
                ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
        } else {
            k_wmma_iu8_grouped_gate_up_swiglu_v4<false><<<dim3(1024U / 128U, mt), dim3(256), 0, stream>>>(
                d_x_qs, d_x_d, d_slot_ptrs_256, ws.d_sorted_tok_ids,
                ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
        }
        k_wmma_iu8_grouped_down_scatter_v4<<<dim3(2048U / 128U, mt), dim3(256), 0, stream>>>(
            ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs_256,
            ws.d_sorted_tok_ids, ws.d_sorted_weights,
            ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
    } else {
        const uint32_t mt = max_tiles_for(32U);
        k_moe_emit_tiles_from_presort<32><<<dim3(1), dim3(256), 0, stream>>>(
            d_slot_ptrs_256, ws.d_expert_counts, ws.d_expert_offsets, ws.d_work_tiles, ws.d_num_work_tiles);
        if (round_fp16) {
            k_wmma_iu8_grouped_gate_up_swiglu<32, 128, 64, 128, 3, true>
                <<<dim3(1024U / 128U, mt), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs_256, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
        } else {
            k_wmma_iu8_grouped_gate_up_swiglu<32, 128, 64, 128, 3, false>
                <<<dim3(1024U / 128U, mt), dim3(128), 0, stream>>>(
                    d_x_qs, d_x_d, d_slot_ptrs_256, ws.d_sorted_tok_ids,
                    ws.d_work_tiles, ws.d_num_work_tiles, ws.d_h_sorted_qs, ws.d_h_sorted_d);
        }
        k_wmma_iu8_grouped_down_scatter<32, 128, 64, 128, 3>
            <<<dim3(2048U / 128U, mt), dim3(128), 0, stream>>>(
                ws.d_h_sorted_qs, ws.d_h_sorted_d, d_slot_ptrs_256,
                ws.d_sorted_tok_ids, ws.d_sorted_weights,
                ws.d_work_tiles, ws.d_num_work_tiles, d_moe_out_f32);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    if (!accumulate_only) {
        return moe_i32_to_f32_inplace_gpu(d_moe_out_f32, n_tokens, stream);
    }
    return hipSuccess;
}

hipError_t moe_wmma_iu8_prefill_gpu(PrefillBf16Context* bf16_ctx,
                                    const float* d_x_f32,
                                    uint32_t n_tokens,
                                    const bf16_t* d_gate_inp_bf16,
                                    const int32_t* d_topk_ids_in,
                                    const float* d_topk_weights_in,
                                    const DeviceExpertPtrs* vram_hot_ptrs_256,
                                    const void* const* host_raw_slots_256,
                                    PrefillMoeStreamer* streamer,
                                    PrefillMoeWorkspace& ws,
                                    float* d_moe_out_f32,
                                    const bf16_t* d_shexp_gu_bf16,
                                    const bf16_t* d_shexp_dn_bf16,
                                    const float* d_shexp_gate_inp_f32,
                                    float* d_ffn_out_f32,
                                    float* d_shexp_unscaled_out_f32,
                                    Q8ScaleMode q8_scale_mode,
                                    Bf16OutRounding bf16_rounding,
                                    hipStream_t stream_compute,
                                    uint32_t* h_expert_counts_out_256,
                                    const TrunkExpertArena* cpu_trunk_arena,
                                    uint32_t layer_idx,
                                    CpuThreadPool* cpu_pool,
                                    uint8_t* pinned_bounce_4m,
                                    std::size_t pinned_bounce_bytes) noexcept {
    if (n_tokens == 0) return hipSuccess;
    if (!d_x_f32 || !d_moe_out_f32) return hipErrorInvalidValue;

    // Auto-chunk if caller passes T > ws.max_tokens (e.g. T = 2100 -> 1024 + 1024 + 52)
    if (n_tokens > ws.max_tokens) {
        if (ws.max_tokens == 0) return hipErrorInvalidValue;
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += ws.max_tokens) {
            const uint32_t ct = std::min(ws.max_tokens, n_tokens - t0);
            XCAL_HIP_RETURN_IF_ERR(moe_wmma_iu8_prefill_gpu(
                bf16_ctx,
                d_x_f32 + static_cast<std::size_t>(t0) * kHiddenDim,
                ct,
                d_gate_inp_bf16,
                d_topk_ids_in ? (d_topk_ids_in + static_cast<std::size_t>(t0) * kNumExpertsUsed) : nullptr,
                d_topk_weights_in ? (d_topk_weights_in + static_cast<std::size_t>(t0) * kNumExpertsUsed) : nullptr,
                vram_hot_ptrs_256,
                host_raw_slots_256,
                streamer,
                ws,
                d_moe_out_f32 + static_cast<std::size_t>(t0) * kHiddenDim,
                d_shexp_gu_bf16,
                d_shexp_dn_bf16,
                d_shexp_gate_inp_f32,
                d_ffn_out_f32 ? (d_ffn_out_f32 + static_cast<std::size_t>(t0) * kHiddenDim) : nullptr,
                d_shexp_unscaled_out_f32 ? (d_shexp_unscaled_out_f32 + static_cast<std::size_t>(t0) * kHiddenDim) : nullptr,
                q8_scale_mode,
                bf16_rounding,
                stream_compute,
                h_expert_counts_out_256,
                cpu_trunk_arena,
                layer_idx,
                cpu_pool,
                pinned_bounce_4m,
                pinned_bounce_bytes));
        }
        return hipSuccess;
    }

    // 1. Quantize input activations X [n_tokens, 2048] -> Q8
    XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_prefill_gpu(
        d_x_f32, n_tokens, kHiddenDim, ws.d_x_qs, ws.d_x_d, q8_scale_mode, stream_compute));

    // 2. Route (if precomputed topk_ids not supplied)
    const int32_t* d_ids = d_topk_ids_in;
    const float* d_w = d_topk_weights_in;
    if (d_ids == nullptr || d_w == nullptr) {
        if (bf16_ctx == nullptr || d_gate_inp_bf16 == nullptr) return hipErrorInvalidValue;
        XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_gpu(
            *bf16_ctx, d_gate_inp_bf16, kNumExperts, kHiddenDim, d_x_f32, n_tokens,
            ws.d_logits_256, Bf16GemmBackend::kAutoBest,
            bf16_rounding, stream_compute));
        XCAL_HIP_RETURN_IF_ERR(moe_route_topk_prefill_gpu(
            ws.d_logits_256, n_tokens, ws.d_topk_ids, ws.d_topk_w, stream_compute));
        d_ids = ws.d_topk_ids;
        d_w = ws.d_topk_w;
    }

    // Check whether all experts are already resident in `vram_hot_ptrs_256`
    bool any_missing_in_vram = (vram_hot_ptrs_256 == nullptr);
    bool any_present_in_vram = false;
    if (vram_hot_ptrs_256 != nullptr) {
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            if (vram_hot_ptrs_256[e].gu_qs != nullptr) {
                any_present_in_vram = true;
            } else {
                any_missing_in_vram = true;
            }
        }
    }

    bool zeroed = false;
    if (any_present_in_vram && !any_missing_in_vram) {
        // Fast all-VRAM path: zero host sync!
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            ws.d_slot_ptrs, vram_hot_ptrs_256, kNumExperts * sizeof(DeviceExpertPtrs),
            hipMemcpyHostToDevice, stream_compute));
        XCAL_HIP_RETURN_IF_ERR(moe_grouped_iu8_on_ptrs_gpu(
            ws.d_x_qs, ws.d_x_d, d_ids, d_w, n_tokens, ws.d_slot_ptrs, ws,
            d_moe_out_f32, /*zero_output_first=*/true, -1, q8_scale_mode, stream_compute));
        zeroed = true;
    } else if (n_tokens <= 256U &&
               cpu_trunk_arena != nullptr && cpu_trunk_arena->is_loaded() &&
               cpu_pool != nullptr && cpu_pool->is_running() &&
               d_ffn_out_f32 != nullptr && d_ffn_out_f32 != d_moe_out_f32) {
        // Fast Small-Batch Prefill (n_tokens <= 256) Hybrid GPU-Hot + CPU AVX-VNNI Cold Path:
        // Streams cold experts directly from 2 MiB HugeTLB DRAM at ~37.5 GB/s concurrently with
        // GPU VRAM hot experts + BF16 shared expert, zero PCIe expert DMA, 100% bit-exact Q23!
        const std::size_t x_bytes = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
        const std::size_t ids_count = static_cast<std::size_t>(n_tokens) * kNumExpertsUsed;
        const std::size_t ids_bytes = ids_count * sizeof(int32_t);
        const std::size_t w_bytes = ids_count * sizeof(float);
        const std::size_t need_pin = align_up(x_bytes, 256) + align_up(ids_bytes, 256) + align_up(w_bytes, 256);
        const bool use_pin = (pinned_bounce_4m != nullptr && pinned_bounce_bytes >= need_pin);

        std::vector<float> h_x_fb;
        std::vector<int32_t> h_ids_fb;
        std::vector<float> h_w_fb;
        float* h_x_ptr = nullptr;
        int32_t* h_ids_ptr = nullptr;
        float* h_w_ptr = nullptr;
        if (use_pin) {
            h_x_ptr = reinterpret_cast<float*>(pinned_bounce_4m);
            h_ids_ptr = reinterpret_cast<int32_t*>(pinned_bounce_4m + align_up(x_bytes, 256));
            h_w_ptr = reinterpret_cast<float*>(pinned_bounce_4m + align_up(x_bytes, 256) + align_up(ids_bytes, 256));
        } else {
            h_x_fb.resize(static_cast<std::size_t>(n_tokens) * kHiddenDim);
            h_ids_fb.resize(ids_count);
            h_w_fb.resize(ids_count);
            h_x_ptr = h_x_fb.data();
            h_ids_ptr = h_ids_fb.data();
            h_w_ptr = h_w_fb.data();
        }

        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_x_ptr, d_x_f32, x_bytes, hipMemcpyDeviceToHost, stream_compute));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_ids_ptr, d_ids, ids_bytes, hipMemcpyDeviceToHost, stream_compute));
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(h_w_ptr, d_w, w_bytes, hipMemcpyDeviceToHost, stream_compute));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream_compute));

        uint8_t is_cold_mask[kNumExperts]{};
        bool any_active_cold = false;
        for (std::size_t i = 0; i < ids_count; ++i) {
            const uint32_t e = static_cast<uint32_t>(h_ids_ptr[i]);
            if (e < kNumExperts) {
                if (h_expert_counts_out_256 != nullptr) {
                    ++h_expert_counts_out_256[e];
                }
                const bool in_vram = (vram_hot_ptrs_256 != nullptr && vram_hot_ptrs_256[e].gu_qs != nullptr);
                if (!in_vram) {
                    is_cold_mask[e] = 1U;
                    any_active_cold = true;
                }
            }
        }

        // Launch GPU VRAM Hot Experts + BF16 Shared Expert FIRST so they overlap 100% with CPU AVX-VNNI!
        if (any_present_in_vram) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_slot_ptrs, vram_hot_ptrs_256, kNumExperts * sizeof(DeviceExpertPtrs),
                hipMemcpyHostToDevice, stream_compute));
            XCAL_HIP_RETURN_IF_ERR(moe_grouped_iu8_on_ptrs_gpu(
                ws.d_x_qs, ws.d_x_d, d_ids, d_w, n_tokens, ws.d_slot_ptrs, ws,
                d_moe_out_f32, /*zero_output_first=*/true, -1, q8_scale_mode, stream_compute,
                kNumExperts, /*accumulate_only=*/true));
        } else {
            XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
                d_moe_out_f32, 0, x_bytes, stream_compute));
        }

        bool shexp_done = false;
        if (d_shexp_gu_bf16 != nullptr && d_shexp_dn_bf16 != nullptr && bf16_ctx != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_prefill_gpu(
                *bf16_ctx, d_shexp_gu_bf16, d_shexp_dn_bf16, d_shexp_gate_inp_f32,
                d_x_f32, n_tokens, kHiddenDim, kSharedExpertFfnDim,
                ws.d_shexp_gu, ws.d_shexp_h, ws.d_shexp_out,
                d_shexp_unscaled_out_f32, bf16_rounding, stream_compute));
            shexp_done = true;
        }

        const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
        const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>(((cnt >> 2U) + 255U) / 256U, 1920U));
        if (any_active_cold) {
            std::vector<int32_t> h_cpu_fb;
            int32_t* h_cpu_i32 = nullptr;
            if (use_pin) {
                // Safe: run_vnni_q8_moe_prefill_cold_i32 finishes reading h_x_ptr during Step 2
                // quantization into its internal x_u8 buffer before writing out_i32_q22 in Step 4!
                h_cpu_i32 = reinterpret_cast<int32_t*>(pinned_bounce_4m);
            } else {
                h_cpu_fb.resize(cnt);
                h_cpu_i32 = h_cpu_fb.data();
            }
            run_vnni_q8_moe_prefill_cold_i32(
                *cpu_trunk_arena, layer_idx, h_ids_ptr, h_w_ptr, is_cold_mask,
                h_x_ptr, n_tokens, h_cpu_i32, *cpu_pool);
            // Upload CPU Q23 i32 into d_ffn_out_f32 (unused until merge!) and fuse merge + shexp!
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                d_ffn_out_f32, h_cpu_i32, x_bytes, hipMemcpyHostToDevice, stream_compute));
            k_moe_merge_i32_q22_cpu_shexp<<<dim3(grid), dim3(256), 0, stream_compute>>>(
                d_moe_out_f32,
                reinterpret_cast<const int32_t*>(d_ffn_out_f32),
                shexp_done ? ws.d_shexp_out : nullptr,
                d_ffn_out_f32,
                cnt);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            if (!use_pin) {
                XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream_compute));
            }
        } else {
            XCAL_HIP_RETURN_IF_ERR(moe_i32_to_f32_inplace_gpu(d_moe_out_f32, n_tokens, stream_compute));
            if (shexp_done) {
                k_add_tensors_f32<<<dim3(grid), dim3(256), 0, stream_compute>>>(
                    d_moe_out_f32, ws.d_shexp_out, cnt, d_ffn_out_f32);
                XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            } else {
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_ffn_out_f32, d_moe_out_f32, x_bytes, hipMemcpyDeviceToDevice, stream_compute));
            }
        }
        return hipSuccess;
    } else {
        if (host_raw_slots_256 == nullptr || streamer == nullptr || !streamer->is_initialized()) {
            return hipErrorInvalidValue;
        }

        // Copy tiny topk_ids (<= 32 KiB) to host to identify active cold experts
        std::vector<int32_t> h_ids(static_cast<std::size_t>(n_tokens) * kNumExpertsUsed);
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t),
            hipMemcpyDeviceToHost, stream_compute));

        // Resolve routes before launching hot experts so cold DMA can start
        // concurrently with hot-expert compute on the independent SDMA stream.
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream_compute));

        uint8_t seen_cold[kNumExperts]{};
        std::vector<uint32_t> cold_eids;
        cold_eids.reserve(kNumExperts);
        for (int32_t raw_id : h_ids) {
            const uint32_t e = static_cast<uint32_t>(raw_id);
            if (e < kNumExperts) {
                if (h_expert_counts_out_256 != nullptr) {
                    ++h_expert_counts_out_256[e];
                }
                if (!seen_cold[e]) {
                    const bool in_vram = (vram_hot_ptrs_256 != nullptr &&
                                          vram_hot_ptrs_256[e].gu_qs != nullptr);
                    if (!in_vram && host_raw_slots_256[e] != nullptr) {
                        seen_cold[e] = 1U;
                        cold_eids.push_back(e);
                    }
                }
            }
        }

        const uint32_t n_cold = static_cast<uint32_t>(cold_eids.size());
        const uint32_t batch_cap = std::min<uint32_t>(
            PrefillMoeStreamer::kMaxExpertsPerVbufCap,
            std::max<uint32_t>(1U, streamer->experts_per_vbuf()));
        const uint32_t n_batches = (n_cold + batch_cap - 1U) / batch_cap;
        std::vector<std::array<DeviceExpertPtrs, kNumExperts>> stage_ptrs(n_batches);

        auto enqueue_batch = [&](uint32_t b_idx) -> bool {
            const uint32_t beg = b_idx * batch_cap;
            const uint32_t cnt = std::min<uint32_t>(batch_cap, n_cold - beg);
            const uint32_t n_vbufs = std::max<uint32_t>(2U, streamer->num_vram_bufs());
            const uint32_t slot = b_idx % n_vbufs;
            stage_ptrs[b_idx].fill(DeviceExpertPtrs{});
            const void* h_slots[PrefillMoeStreamer::kMaxExpertsPerVbufCap]{};
            for (uint32_t i = 0; i < cnt; ++i) {
                h_slots[i] = host_raw_slots_256[cold_eids[beg + i]];
            }
            return streamer->enqueue_prefetch_async(
                slot, h_slots, cold_eids.data() + beg, cnt, stage_ptrs[b_idx].data());
        };

        if (n_batches > 0 && !enqueue_batch(0U)) {
            return hipErrorRuntimeMemory;
        }

        if (any_present_in_vram) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_slot_ptrs, vram_hot_ptrs_256, kNumExperts * sizeof(DeviceExpertPtrs),
                hipMemcpyHostToDevice, stream_compute));
            XCAL_HIP_RETURN_IF_ERR(moe_grouped_iu8_on_ptrs_gpu(
                ws.d_x_qs, ws.d_x_d, d_ids, d_w, n_tokens, ws.d_slot_ptrs, ws,
                d_moe_out_f32, /*zero_output_first=*/true, -1, q8_scale_mode, stream_compute,
                kNumExperts, /*accumulate_only=*/true));
            zeroed = true;
        }

        // Overlap BF16 Shared Expert on stream_compute with Batch 0 PCIe SDMA H2D transfer!
        bool shexp_done = false;
        if (d_shexp_gu_bf16 != nullptr && d_shexp_dn_bf16 != nullptr && bf16_ctx != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_prefill_gpu(
                *bf16_ctx, d_shexp_gu_bf16, d_shexp_dn_bf16, d_shexp_gate_inp_f32,
                d_x_f32, n_tokens, kHiddenDim, kSharedExpertFfnDim,
                ws.d_shexp_gu, ws.d_shexp_h, ws.d_shexp_out,
                d_shexp_unscaled_out_f32, bf16_rounding, stream_compute));
            shexp_done = true;
        }

        const uint32_t n_vbufs_c = std::max<uint32_t>(2U, streamer->num_vram_bufs());
        for (uint32_t pb = 1U; pb < std::min<uint32_t>(n_batches, n_vbufs_c); ++pb) {
            if (!enqueue_batch(pb)) {
                return hipErrorRuntimeMemory;
            }
        }
        for (uint32_t b = 0; b < n_batches; ++b) {
            const uint32_t slot = b % n_vbufs_c;
            XCAL_HIP_RETURN_IF_ERR(streamer->wait_ready_on_compute(slot, stream_compute));
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_slot_ptrs, stage_ptrs[b].data(), kNumExperts * sizeof(DeviceExpertPtrs),
                hipMemcpyHostToDevice, stream_compute));
            XCAL_HIP_RETURN_IF_ERR(moe_grouped_iu8_on_ptrs_gpu(
                ws.d_x_qs, ws.d_x_d, d_ids, d_w, n_tokens, ws.d_slot_ptrs, ws,
                d_moe_out_f32, /*zero_output_first=*/(!zeroed), -1, q8_scale_mode, stream_compute,
                std::min<uint32_t>(batch_cap, n_cold - b * batch_cap), /*accumulate_only=*/true));
            XCAL_HIP_RETURN_IF_ERR(streamer->mark_consumed_on_compute(slot, stream_compute));
            if (b + n_vbufs_c < n_batches && !enqueue_batch(b + n_vbufs_c)) {
                return hipErrorRuntimeMemory;
            }
            zeroed = true;
        }

        if (!zeroed) {
            XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(
                d_moe_out_f32, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                stream_compute));
        } else {
            XCAL_HIP_RETURN_IF_ERR(moe_i32_to_f32_inplace_gpu(d_moe_out_f32, n_tokens, stream_compute));
        }
        if (n_batches > 0U) {
            // Ensure hipMemcpyAsync from stack-local stage_ptrs completed before returning
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream_compute));
        }

        if (d_ffn_out_f32 != nullptr) {
            if (shexp_done) {
                const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
                const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>(((cnt >> 2U) + 255U) / 256U, 1920U));
                k_add_tensors_f32<<<dim3(grid), dim3(256), 0, stream_compute>>>(
                    d_moe_out_f32, ws.d_shexp_out, cnt, d_ffn_out_f32);
                XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            } else if (d_ffn_out_f32 != d_moe_out_f32) {
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_ffn_out_f32, d_moe_out_f32,
                    static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
                    hipMemcpyDeviceToDevice, stream_compute));
            }
        }
        return hipSuccess;
    }

    // Shared Expert for all-VRAM path
    if (d_shexp_gu_bf16 != nullptr && d_shexp_dn_bf16 != nullptr && bf16_ctx != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(swiglu_shexp_bf16_prefill_gpu(
            *bf16_ctx, d_shexp_gu_bf16, d_shexp_dn_bf16, d_shexp_gate_inp_f32,
            d_x_f32, n_tokens, kHiddenDim, kSharedExpertFfnDim,
            ws.d_shexp_gu, ws.d_shexp_h, ws.d_shexp_out,
            d_shexp_unscaled_out_f32, bf16_rounding, stream_compute));
        if (d_ffn_out_f32 != nullptr) {
            const std::size_t cnt = static_cast<std::size_t>(n_tokens) * kHiddenDim;
            const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>(((cnt >> 2U) + 255U) / 256U, 1920U));
            k_add_tensors_f32<<<dim3(grid), dim3(256), 0, stream_compute>>>(
                d_moe_out_f32, ws.d_shexp_out, cnt, d_ffn_out_f32);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        }
    } else if (d_ffn_out_f32 != nullptr && d_ffn_out_f32 != d_moe_out_f32) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            d_ffn_out_f32, d_moe_out_f32,
            static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float),
            hipMemcpyDeviceToDevice, stream_compute));
    }
    return hipSuccess;
}

}  // namespace xcal
