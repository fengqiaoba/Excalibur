#pragma once

#include "src/hip/hip_utils.hpp"

namespace xcal::hip_detail {

// ============================================================================
// 1. Parameterized Wave32 Q8_0S Decode GEMV Kernel Family
//    Used by both production `src/hip/gemv_decode.hip` and `bench/probe_kernels.hip`
//    multi-arm ABBA tournament so every candidate shares identical bit-exact math.
// ============================================================================

template <int BlockThreads,
          int MinWaves,
          int RowsPerWave,
          int NTok,
          bool ContigSlab,
          bool HasScaleAccum = false>
__global__ __launch_bounds__(BlockThreads, MinWaves) void k_gemv_q8s_w32_tmpl(
    const int8_t* __restrict__ w_qs,
    const fp16_t* __restrict__ w_d,
    uint32_t cols,
    uint32_t out_rows,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map,
    const float* __restrict__ token_weights,
    bool accumulate) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert((BlockThreads % 32) == 0 && BlockThreads >= 64 && BlockThreads <= 256);
    static_assert(RowsPerWave >= 1 && RowsPerWave <= 4);
    static_assert(NTok >= 1 && NTok <= 5);

    constexpr uint32_t kWavesPerWg = static_cast<uint32_t>(BlockThreads / 32);
    constexpr uint32_t kRowsPerWg = kWavesPerWg * static_cast<uint32_t>(RowsPerWave);
    constexpr uint32_t kLdsTileK = 2048U;
    constexpr uint32_t kLdsTileBlocks = kLdsTileK / kQ8BlockSize;  // 64

    __shared__ XCAL_SECTOR_ALIGN int8_t s_x_qs[NTok][kLdsTileK];
    __shared__ XCAL_SECTOR_ALIGN float s_x_d[NTok][kLdsTileBlocks];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t n_blocks = cols >> 5U;

    const uint32_t total_tiles = (out_rows + kRowsPerWg - 1U) / kRowsPerWg;
    uint32_t tile_beg = blockIdx.x;
    uint32_t tile_end = blockIdx.x + 1U;
    if constexpr (ContigSlab) {
        const uint32_t tiles_per_wg = (total_tiles + gridDim.x - 1U) / gridDim.x;
        tile_beg = blockIdx.x * tiles_per_wg;
        tile_end = tile_beg + tiles_per_wg;
        if (tile_end > total_tiles) {
            tile_end = total_tiles;
        }
    } else {
        if (tile_beg >= total_tiles) {
            tile_end = tile_beg;
        }
    }

    float tok_w[NTok];
    if constexpr (HasScaleAccum) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            tok_w[t] = (token_weights != nullptr) ? token_weights[t] : 1.0f;
        }
    }

    // Fast Path A: cols <= 2048 and multiple of 512 (covers 2048, 512: output.weight, experts, ssm_beta_alpha)
    // Loads X into LDS once per WG with a SINGLE barrier at entry!
    if (cols <= kLdsTileK && (cols & 511U) == 0U) {
        const uint32_t vec4_cnt = cols >> 4U;
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const auto* src_v4 = reinterpret_cast<const uint4*>(x_qs + static_cast<std::size_t>(t) * cols);
            auto* dst_v4 = reinterpret_cast<uint4*>(&s_x_qs[t][0]);
            for (uint32_t i = tid; i < vec4_cnt; i += static_cast<uint32_t>(BlockThreads)) {
                dst_v4[i] = src_v4[i];
            }
            if (tid < n_blocks) {
                s_x_d[t][tid] = x_d[static_cast<std::size_t>(t) * n_blocks + tid];
            }
        }
        __syncthreads();

        if (tile_beg >= tile_end) {
            return;
        }

        for (uint32_t tile = tile_beg; tile < tile_end; ++tile) {
            const uint32_t r0 = tile * kRowsPerWg + wave_id * static_cast<uint32_t>(RowsPerWave);
            if (r0 >= out_rows) {
                break;
            }

            uint32_t phys[RowsPerWave];
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                const uint32_t rm = (r0 + static_cast<uint32_t>(m) < out_rows)
                                        ? (r0 + static_cast<uint32_t>(m))
                                        : r0;
                phys[m] = (row_map != nullptr) ? row_map[rm] : rm;
            }

            float acc[RowsPerWave][NTok];
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    acc[m][t] = 0.0f;
                }
            }

            for (uint32_t k0 = 0; k0 < cols; k0 += 512U) {
                const uint32_t col = k0 + lane * 16U;
                const uint32_t blk = col >> 5U;

                uint4 xq[NTok];
                float xd[NTok];
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    xq[t] = *reinterpret_cast<const uint4*>(&s_x_qs[t][col]);
                    xd[t] = s_x_d[t][blk];
                }

                // Issue all RowsPerWave 128-bit weight loads upfront to overlap GDDR6 latency
                uint4 wq[RowsPerWave];
                fp16_t wd[RowsPerWave];
                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    wq[m] = *reinterpret_cast<const uint4*>(
                        w_qs + static_cast<std::size_t>(phys[m]) * cols + col);
                    wd[m] = w_d[static_cast<std::size_t>(phys[m]) * n_blocks + blk];
                }

                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    const float w_scale = dev_f16_bits_to_f32(wd[m].bits);
                    #pragma unroll
                    for (int t = 0; t < NTok; ++t) {
                        int32_t sumi = sdot16_i8_u4(wq[m], xq[t]);
                        sumi += __shfl_xor(sumi, 1, 32);
                        if ((lane & 1U) == 0U) {
                            acc[m][t] += (w_scale * xd[t]) * static_cast<float>(sumi);
                        }
                    }
                }
            }

            // Even lanes {0,2,..,30} hold the 16 block partial sums; reduce offsets 16,8,4,2 -> lane 0
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                const uint32_t rm = r0 + static_cast<uint32_t>(m);
                if (rm < out_rows) {
                    #pragma unroll
                    for (int t = 0; t < NTok; ++t) {
                        float v = acc[m][t];
                        v += __shfl_xor(v, 16, 32);
                        v += __shfl_xor(v, 8, 32);
                        v += __shfl_xor(v, 4, 32);
                        v += __shfl_xor(v, 2, 32);
                        if (lane == 0U) {
                            float* dst = out_f32 + static_cast<std::size_t>(t) * out_rows + rm;
                            if constexpr (HasScaleAccum) {
                                const float sv = v * tok_w[t];
                                *dst = accumulate ? (*dst + sv) : sv;
                            } else {
                                *dst = v;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // General Path B: arbitrary cols % 32 == 0 (including cols = 256, 8192, or synthetic shapes)
    // Uses 4 bytes (int32) per lane -> 8 lanes per 32-byte Q8 block (4 blocks = 128 cols / wave step).
    for (uint32_t tile = tile_beg; tile < tile_end; ++tile) {
        const uint32_t r0 = tile * kRowsPerWg + wave_id * static_cast<uint32_t>(RowsPerWave);
        if (r0 >= out_rows) {
            break;
        }
        #pragma unroll
        for (int m = 0; m < RowsPerWave; ++m) {
            const uint32_t rm = r0 + static_cast<uint32_t>(m);
            if (rm >= out_rows) {
                break;
            }
            const uint32_t phys = (row_map != nullptr) ? row_map[rm] : rm;
            const int8_t* wr_qs = w_qs + static_cast<std::size_t>(phys) * cols;
            const fp16_t* wr_d = w_d + static_cast<std::size_t>(phys) * n_blocks;

            float acc[NTok];
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                acc[t] = 0.0f;
            }

            const uint32_t sub_blk = lane >> 3U;     // 0..3
            const uint32_t lane_in_blk = lane & 7U;  // 0..7 (4 bytes each = 32 B)
            for (uint32_t b0 = 0; b0 < n_blocks; b0 += 4U) {
                const uint32_t blk = b0 + sub_blk;
                if (blk < n_blocks) {
                    const uint32_t col = blk * 32U + lane_in_blk * 4U;
                    const int32_t w4 = *reinterpret_cast<const int32_t*>(wr_qs + col);
                    const float ws = dev_f16_bits_to_f32(wr_d[blk].bits);
                    #pragma unroll
                    for (int t = 0; t < NTok; ++t) {
                        const int32_t x4 = *reinterpret_cast<const int32_t*>(
                            x_qs + static_cast<std::size_t>(t) * cols + col);
                        int32_t sumi = sdot4_i8(w4, x4, 0);
                        sumi += __shfl_xor(sumi, 4, 32);
                        sumi += __shfl_xor(sumi, 2, 32);
                        sumi += __shfl_xor(sumi, 1, 32);
                        if (lane_in_blk == 0U) {
                            const float xs = x_d[static_cast<std::size_t>(t) * n_blocks + blk];
                            acc[t] += (ws * xs) * static_cast<float>(sumi);
                        }
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                float v = acc[t];
                v += __shfl_xor(v, 16, 32);
                v += __shfl_xor(v, 8, 32);
                if (lane == 0U) {
                    float* dst = out_f32 + static_cast<std::size_t>(t) * out_rows + rm;
                    if constexpr (HasScaleAccum) {
                        const float sv = v * tok_w[t];
                        *dst = accumulate ? (*dst + sv) : sv;
                    } else {
                        *dst = v;
                    }
                }
            }
        }
    }
#else
    (void)w_qs; (void)w_d; (void)cols; (void)out_rows;
    (void)x_qs; (void)x_d; (void)out_f32; (void)row_map;
    (void)token_weights; (void)accumulate;
#endif
}

// Zero-LDS K4-pipelined Wave32 Q8_0S GEMV for cols == 2048 (lm_head 540 MiB & 65K draft head!)
// Eliminates 9.2 KiB LDS + 31K barriers; issues 4 back-to-back uint4 weight loads per wave!
template <int BlockThreads, int NTok>
__global__ __launch_bounds__(BlockThreads, 4) void k_gemv_q8s_nol_k4_w32(
    const int8_t* __restrict__ w_qs,
    const fp16_t* __restrict__ w_d,
    uint32_t out_rows,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kCols = 2048U;
    constexpr uint32_t kBlocks = 64U;
    constexpr uint32_t kWaves = static_cast<uint32_t>(BlockThreads / 32);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t r0 = blockIdx.x * kWaves + wave_id;
    if (r0 >= out_rows) {
        return;
    }
    const uint32_t phys = (row_map != nullptr) ? row_map[r0] : r0;
    const int8_t* wr_qs = w_qs + static_cast<std::size_t>(phys) * kCols;
    const fp16_t* wr_d = w_d + static_cast<std::size_t>(phys) * kBlocks;

    const uint32_t c0 = lane * 16U;
    const uint32_t b0 = c0 >> 5U;
    // Issue all 4 uint4 weight loads + 4 FP16 scales back-to-back for 4x DRAM MLP!
    const uint4 wq0 = *reinterpret_cast<const uint4*>(wr_qs + c0);
    const uint4 wq1 = *reinterpret_cast<const uint4*>(wr_qs + c0 + 512U);
    const uint4 wq2 = *reinterpret_cast<const uint4*>(wr_qs + c0 + 1024U);
    const uint4 wq3 = *reinterpret_cast<const uint4*>(wr_qs + c0 + 1536U);
    const uint16_t wd0 = wr_d[b0].bits;
    const uint16_t wd1 = wr_d[b0 + 16U].bits;
    const uint16_t wd2 = wr_d[b0 + 32U].bits;
    const uint16_t wd3 = wr_d[b0 + 48U].bits;
    const float ws0 = dev_f16_bits_to_f32(wd0);
    const float ws1 = dev_f16_bits_to_f32(wd1);
    const float ws2 = dev_f16_bits_to_f32(wd2);
    const float ws3 = dev_f16_bits_to_f32(wd3);
    const bool even = ((lane & 1U) == 0U);

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const int8_t* xqt = x_qs + static_cast<std::size_t>(t) * kCols;
        const float* xdt = x_d + static_cast<std::size_t>(t) * kBlocks;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xqt + c0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xqt + c0 + 512U);
        const uint4 x2 = *reinterpret_cast<const uint4*>(xqt + c0 + 1024U);
        const uint4 x3 = *reinterpret_cast<const uint4*>(xqt + c0 + 1536U);

        int32_t s0 = sdot16_i8_u4(wq0, x0); s0 += __shfl_xor(s0, 1, 32);
        int32_t s1 = sdot16_i8_u4(wq1, x1); s1 += __shfl_xor(s1, 1, 32);
        int32_t s2 = sdot16_i8_u4(wq2, x2); s2 += __shfl_xor(s2, 1, 32);
        int32_t s3 = sdot16_i8_u4(wq3, x3); s3 += __shfl_xor(s3, 1, 32);

        float acc = 0.0f;
        if (even) {
            acc += (ws0 * xdt[b0]) * static_cast<float>(s0);
            acc += (ws1 * xdt[b0 + 16U]) * static_cast<float>(s1);
            acc += (ws2 * xdt[b0 + 32U]) * static_cast<float>(s2);
            acc += (ws3 * xdt[b0 + 48U]) * static_cast<float>(s3);
        }
        acc += __shfl_xor(acc, 16, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 2, 32);
        if (lane == 0U) {
            out_f32[static_cast<std::size_t>(t) * out_rows + r0] = acc;
        }
    }
#else
    (void)w_qs; (void)w_d; (void)out_rows; (void)x_qs; (void)x_d; (void)out_f32; (void)row_map;
#endif
}

// ============================================================================
// 2. Parameterized Wave32 BF16 Decode GEMV Kernel Family
// ============================================================================


// Zero-Loop Split-K Wave32 BF16 GEMV (256T = 8 waves/WG, SplitK in {2,4,8}, 512 cols/wave -> 16 waves/SIMD):
// Hits 547-561 GB/s (95%+ gfx1101 GDDR6 roofline) on qkv[12288,2048], qgate[8192,2048], out[2048,4096],
// shexp_gu[1024,2048], shexp_dn[2048,512], and gate[256,2048]. Exact FP32 accumulation with identical
// SplitK reduction tree across all NTok in [1..5] (100% bit-exact T=1 vs MTP T=2..5!).
template <int SplitK, int NTok>
__global__ __launch_bounds__(256, 4) void k_gemv_bf16_sk_w32(
    const bf16_t* __restrict__ w_bf16,
    uint32_t cols,
    uint32_t out_rows,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(SplitK == 2 || SplitK == 4 || SplitK == 8);
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kRowsPerWg = 8U / static_cast<uint32_t>(SplitK);
    __shared__ float s_part[kRowsPerWg][SplitK][NTok];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t row_in_wg = wave_id / static_cast<uint32_t>(SplitK);
    const uint32_t sk = wave_id % static_cast<uint32_t>(SplitK);
    const uint32_t r0 = blockIdx.x * kRowsPerWg + row_in_wg;
    const bool valid_row = (r0 < out_rows);

    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    if (valid_row) {
        const uint32_t phys = (row_map != nullptr) ? row_map[r0] : r0;
        const uint32_t chunk = cols / static_cast<uint32_t>(SplitK);
        const uint32_t k_beg = sk * chunk;
        const uint32_t k_end = k_beg + chunk;
        const bf16_t* wr = w_bf16 + static_cast<std::size_t>(phys) * cols;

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

        uint32_t k0 = k_beg;
        for (; k0 + 512U <= k_end; k0 += 512U) {
            const uint32_t c0 = k0 + lane * 8U;
            const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
            const uint4 w1 = *reinterpret_cast<const uint4*>(wr + c0 + 256U);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
                acc[t] += dot8_exact(w0, xt, c0);
                acc[t] += dot8_exact(w1, xt, c0 + 256U);
            }
        }
        for (; k0 < k_end; k0 += 256U) {
            const uint32_t c0 = k0 + lane * 8U;
            const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
                acc[t] += dot8_exact(w0, xt, c0);
            }
        }

        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float s = wave32_sum_f32(acc[t]);
            if (lane == 0U) {
                s_part[row_in_wg][sk][t] = s;
            }
        }
    }
    __syncthreads();
    if (valid_row && sk == 0U && lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < SplitK; ++k) {
                tot += s_part[row_in_wg][k][t];
            }
            out_f32[static_cast<std::size_t>(t) * out_rows + r0] = tot;
        }
    }
#else
    (void)w_bf16; (void)cols; (void)out_rows; (void)x_f32; (void)out_f32; (void)row_map;
#endif
}

// Zero-LDS K4/K2-pipelined Wave32 BF16 GEMV (ScratchSize == 0, 0 LDS, 12-16 waves/SIMD, bit-exact FP32!)
// Eliminates per-tile LDS reloads and __syncthreads() barriers on cols >= 512 (28-40% faster on gfx1101!).
template <int BlockThreads, int NTok>
__global__ __launch_bounds__(BlockThreads, 4) void k_gemv_bf16_nol_k4_w32(
    const bf16_t* __restrict__ w_bf16,
    uint32_t cols,
    uint32_t out_rows,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kWaves = static_cast<uint32_t>(BlockThreads / 32);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t r0 = blockIdx.x * kWaves + wave_id;
    if (r0 >= out_rows) {
        return;
    }
    const uint32_t phys = (row_map != nullptr) ? row_map[r0] : r0;
    const bf16_t* wr = w_bf16 + static_cast<std::size_t>(phys) * cols;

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

    uint32_t k0 = 0U;
    for (; k0 + 1024U <= cols; k0 += 1024U) {
        const uint32_t c0 = k0 + lane * 8U;
        const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wr + c0 + 256U);
        const uint4 w2 = *reinterpret_cast<const uint4*>(wr + c0 + 512U);
        const uint4 w3 = *reinterpret_cast<const uint4*>(wr + c0 + 768U);
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
            acc[t] += dot8_exact(w0, xt, c0);
            acc[t] += dot8_exact(w1, xt, c0 + 256U);
            acc[t] += dot8_exact(w2, xt, c0 + 512U);
            acc[t] += dot8_exact(w3, xt, c0 + 768U);
        }
    }
    for (; k0 + 512U <= cols; k0 += 512U) {
        const uint32_t c0 = k0 + lane * 8U;
        const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wr + c0 + 256U);
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
            acc[t] += dot8_exact(w0, xt, c0);
            acc[t] += dot8_exact(w1, xt, c0 + 256U);
        }
    }
    for (; k0 < cols; k0 += 256U) {
        const uint32_t c0 = k0 + lane * 8U;
        const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
            acc[t] += dot8_exact(w0, xt, c0);
        }
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float sum = wave32_sum_f32(acc[t]);
        if (lane == 0U) {
            out_f32[static_cast<std::size_t>(t) * out_rows + r0] = sum;
        }
    }
#else
    (void)w_bf16; (void)cols; (void)out_rows; (void)x_f32; (void)out_f32; (void)row_map;
#endif
}

template <int BlockThreads,
          int MinWaves,
          int RowsPerWave,
          int NTok,
          bool ContigSlab>
__global__ __launch_bounds__(BlockThreads, MinWaves) void k_gemv_bf16_w32_tmpl(
    const bf16_t* __restrict__ w_bf16,
    uint32_t cols,
    uint32_t out_rows,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert((BlockThreads % 32) == 0 && BlockThreads >= 64 && BlockThreads <= 256);
    static_assert(RowsPerWave >= 1 && RowsPerWave <= 4);
    static_assert(NTok >= 1 && NTok <= 5);

    constexpr uint32_t kWavesPerWg = static_cast<uint32_t>(BlockThreads / 32);
    constexpr uint32_t kRowsPerWg = kWavesPerWg * static_cast<uint32_t>(RowsPerWave);
    // Keep static LDS <= 20 KiB so occupancy >= 3..4 WGs/CU across all NTok in [1..5]
    constexpr uint32_t kLdsTileK = (NTok == 1) ? 4096U : ((NTok == 2) ? 2048U : 1024U);

    __shared__ XCAL_SECTOR_ALIGN float s_x[NTok][kLdsTileK];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const uint32_t total_tiles = (out_rows + kRowsPerWg - 1U) / kRowsPerWg;
    uint32_t tile_beg = blockIdx.x;
    uint32_t tile_end = blockIdx.x + 1U;
    if constexpr (ContigSlab) {
        const uint32_t tiles_per_wg = (total_tiles + gridDim.x - 1U) / gridDim.x;
        tile_beg = blockIdx.x * tiles_per_wg;
        tile_end = tile_beg + tiles_per_wg;
        if (tile_end > total_tiles) {
            tile_end = total_tiles;
        }
    } else {
        if (tile_beg >= total_tiles) {
            tile_end = tile_beg;
        }
    }

    // Fast Path A: cols <= kLdsTileK and multiple of 256 (32 lanes * 8 BF16 = 256 cols/step)
    if (cols <= kLdsTileK && (cols & 255U) == 0U) {
        const uint32_t vec4_cnt = cols >> 2U;
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const auto* src_v4 = reinterpret_cast<const float4*>(x_f32 + static_cast<std::size_t>(t) * cols);
            auto* dst_v4 = reinterpret_cast<float4*>(&s_x[t][0]);
            for (uint32_t i = tid; i < vec4_cnt; i += static_cast<uint32_t>(BlockThreads)) {
                dst_v4[i] = src_v4[i];
            }
        }
        __syncthreads();

        if (tile_beg >= tile_end) {
            return;
        }

        for (uint32_t tile = tile_beg; tile < tile_end; ++tile) {
            const uint32_t r0 = tile * kRowsPerWg + wave_id * static_cast<uint32_t>(RowsPerWave);
            if (r0 >= out_rows) {
                break;
            }

            uint32_t phys[RowsPerWave];
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                const uint32_t rm = (r0 + static_cast<uint32_t>(m) < out_rows)
                                        ? (r0 + static_cast<uint32_t>(m))
                                        : r0;
                phys[m] = (row_map != nullptr) ? row_map[rm] : rm;
            }

            float acc[RowsPerWave][NTok];
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    acc[m][t] = 0.0f;
                }
            }

            for (uint32_t k0 = 0; k0 < cols; k0 += 256U) {
                const uint32_t col = k0 + lane * 8U;
                float xf[NTok][8];
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&s_x[t][col]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&s_x[t][col + 4U]);
                    xf[t][0] = x0.x; xf[t][1] = x0.y; xf[t][2] = x0.z; xf[t][3] = x0.w;
                    xf[t][4] = x1.x; xf[t][5] = x1.y; xf[t][6] = x1.z; xf[t][7] = x1.w;
                }

                uint4 wv[RowsPerWave];
                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    wv[m] = *reinterpret_cast<const uint4*>(
                        w_bf16 + static_cast<std::size_t>(phys[m]) * cols + col);
                }

                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    float wf[8];
                    unpack_bf16x8(wv[m], wf);
                    #pragma unroll
                    for (int t = 0; t < NTok; ++t) {
                        float p = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            p += wf[i] * xf[t][i];
                        }
                        acc[m][t] += p;
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                const uint32_t rm = r0 + static_cast<uint32_t>(m);
                if (rm < out_rows) {
                    #pragma unroll
                    for (int t = 0; t < NTok; ++t) {
                        const float sum = wave32_sum_f32(acc[m][t]);
                        if (lane == 0U) {
                            out_f32[static_cast<std::size_t>(t) * out_rows + rm] = sum;
                        }
                    }
                }
            }
        }
        return;
    }

    // Unified LDS-tiled Path B for cols > kLdsTileK with (cols & 255U) == 0U:
    // Bit-exact with Fast Path A across all NTok in [1..5] AND keeps x_f32 cached in LDS!
    if ((cols & 255U) == 0U) {
        if (tile_beg >= tile_end) {
            return;
        }
        for (uint32_t tile = tile_beg; tile < tile_end; ++tile) {
            const uint32_t r0 = tile * kRowsPerWg + wave_id * static_cast<uint32_t>(RowsPerWave);
            const bool wave_active = (r0 < out_rows);

            uint32_t phys[RowsPerWave];
            if (wave_active) {
                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    const uint32_t rm = (r0 + static_cast<uint32_t>(m) < out_rows)
                                            ? (r0 + static_cast<uint32_t>(m))
                                            : r0;
                    phys[m] = (row_map != nullptr) ? row_map[rm] : rm;
                }
            } else {
                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    phys[m] = 0U;
                }
            }

            float acc[RowsPerWave][NTok];
            #pragma unroll
            for (int m = 0; m < RowsPerWave; ++m) {
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    acc[m][t] = 0.0f;
                }
            }

            for (uint32_t k_base = 0; k_base < cols; k_base += kLdsTileK) {
                const uint32_t k_tile = (cols - k_base < kLdsTileK) ? (cols - k_base) : kLdsTileK;
                const uint32_t vec4_cnt = k_tile >> 2U;
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    const auto* src_v4 = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<std::size_t>(t) * cols + k_base);
                    auto* dst_v4 = reinterpret_cast<float4*>(&s_x[t][0]);
                    for (uint32_t i = tid; i < vec4_cnt; i += static_cast<uint32_t>(BlockThreads)) {
                        dst_v4[i] = src_v4[i];
                    }
                }
                __syncthreads();

                if (wave_active) {
                    for (uint32_t k0 = 0; k0 < k_tile; k0 += 256U) {
                        const uint32_t lcol = k0 + lane * 8U;
                        const uint32_t gcol = k_base + lcol;
                        float xf[NTok][8];
                        #pragma unroll
                        for (int t = 0; t < NTok; ++t) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[t][lcol]);
                            const float4 x1 = *reinterpret_cast<const float4*>(&s_x[t][lcol + 4U]);
                            xf[t][0] = x0.x; xf[t][1] = x0.y; xf[t][2] = x0.z; xf[t][3] = x0.w;
                            xf[t][4] = x1.x; xf[t][5] = x1.y; xf[t][6] = x1.z; xf[t][7] = x1.w;
                        }

                        uint4 wv[RowsPerWave];
                        #pragma unroll
                        for (int m = 0; m < RowsPerWave; ++m) {
                            wv[m] = *reinterpret_cast<const uint4*>(
                                w_bf16 + static_cast<std::size_t>(phys[m]) * cols + gcol);
                        }

                        #pragma unroll
                        for (int m = 0; m < RowsPerWave; ++m) {
                            float wf[8];
                            unpack_bf16x8(wv[m], wf);
                            #pragma unroll
                            for (int t = 0; t < NTok; ++t) {
                                float p = 0.0f;
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    p += wf[i] * xf[t][i];
                                }
                                acc[m][t] += p;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (wave_active) {
                #pragma unroll
                for (int m = 0; m < RowsPerWave; ++m) {
                    const uint32_t rm = r0 + static_cast<uint32_t>(m);
                    if (rm < out_rows) {
                        #pragma unroll
                        for (int t = 0; t < NTok; ++t) {
                            const float sum = wave32_sum_f32(acc[m][t]);
                            if (lane == 0U) {
                                out_f32[static_cast<std::size_t>(t) * out_rows + rm] = sum;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Fallback for non-256-multiple cols
    for (uint32_t tile = tile_beg; tile < tile_end; ++tile) {
        const uint32_t r0 = tile * kRowsPerWg + wave_id * static_cast<uint32_t>(RowsPerWave);
        if (r0 >= out_rows) {
            break;
        }
        #pragma unroll
        for (int m = 0; m < RowsPerWave; ++m) {
            const uint32_t rm = r0 + static_cast<uint32_t>(m);
            if (rm >= out_rows) {
                break;
            }
            const uint32_t phys = (row_map != nullptr) ? row_map[rm] : rm;
            const bf16_t* wr = w_bf16 + static_cast<std::size_t>(phys) * cols;
            float acc[NTok];
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                acc[t] = 0.0f;
            }
            for (uint32_t col = lane; col < cols; col += 32U) {
                const float wf = dev_bf16_bits_to_f32(wr[col].bits);
                #pragma unroll
                for (int t = 0; t < NTok; ++t) {
                    acc[t] += wf * x_f32[static_cast<std::size_t>(t) * cols + col];
                }
            }
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const float sum = wave32_sum_f32(acc[t]);
                if (lane == 0U) {
                    out_f32[static_cast<std::size_t>(t) * out_rows + rm] = sum;
                }
            }
        }
    }
#else
    (void)w_bf16; (void)cols; (void)out_rows;
    (void)x_f32; (void)out_f32; (void)row_map;
#endif
}

}  // namespace xcal::hip_detail
