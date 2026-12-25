#include "xcal/prefill_ops.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

#include "src/hip/hip_utils.hpp"

namespace xcal {

const char* bf16_gemm_backend_name(Bf16GemmBackend b) noexcept {
    switch (b) {
        case Bf16GemmBackend::kAutoBest:      return "auto_best";
        case Bf16GemmBackend::kCustomWmma128: return "wmma_bf16_128x128x32";
        case Bf16GemmBackend::kCustomWmma64:  return "wmma_bf16_64x64x32";
        case Bf16GemmBackend::kHipBlasLt:     return "hipblaslt_10.2_bb_hpa";
        default:                              return "unknown";
    }
}

namespace {

using namespace hip_detail;

using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

struct alignas(16) PairU4 {
    uint4 lo;
    uint4 hi;
};
static_assert(sizeof(PairU4) == 32);

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE uint16_t dev_f32_to_bf16_rne(float v) noexcept {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t bias = 0x00007fffU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint32_t pack_f32x2_to_bf16x2(float f0, float f1) noexcept {
    const uint32_t b0 = dev_f32_to_bf16_rne(f0);
    const uint32_t b1 = dev_f32_to_bf16_rne(f1);
    return b0 | (b1 << 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 pack_f32x8_to_bf16x8(const float4& lo,
                                                          const float4& hi) noexcept {
    return uint4{
        pack_f32x2_to_bf16x2(lo.x, lo.y),
        pack_f32x2_to_bf16x2(lo.z, lo.w),
        pack_f32x2_to_bf16x2(hi.x, hi.y),
        pack_f32x2_to_bf16x2(hi.z, hi.w),
    };
}
#endif

// ----------------------------------------------------------------------------
// 1. Vectorized FP32 <-> BF16 Conversion Kernels (ScratchSize == 0)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_cast_f32_to_bf16(
    const float* __restrict__ src,
    bf16_t* __restrict__ dst,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t vec_cnt = count >> 2U;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;

    const auto* src4 = reinterpret_cast<const float4*>(src);
    auto* dst2 = reinterpret_cast<uint2*>(dst);
    for (std::size_t i = tid; i < vec_cnt; i += stride) {
        const float4 v = src4[i];
        dst2[i] = uint2{pack_f32x2_to_bf16x2(v.x, v.y), pack_f32x2_to_bf16x2(v.z, v.w)};
    }
    const std::size_t tail_base = vec_cnt << 2U;
    for (std::size_t j = tail_base + tid; j < count; j += stride) {
        dst[j].bits = dev_f32_to_bf16_rne(src[j]);
    }
#else
    (void)src; (void)dst; (void)count;
#endif
}

__global__ __launch_bounds__(256, 4) void k_cast_bf16_to_f32(
    const bf16_t* __restrict__ src,
    float* __restrict__ dst,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t vec_cnt = count >> 2U;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;

    const auto* src2 = reinterpret_cast<const uint2*>(src);
    auto* dst4 = reinterpret_cast<float4*>(dst);
    for (std::size_t i = tid; i < vec_cnt; i += stride) {
        const uint2 p = src2[i];
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        unpack_bf16x2(p.x, f0, f1);
        unpack_bf16x2(p.y, f2, f3);
        dst4[i] = float4{f0, f1, f2, f3};
    }
    const std::size_t tail_base = vec_cnt << 2U;
    for (std::size_t j = tail_base + tid; j < count; j += stride) {
        dst[j] = dev_bf16_bits_to_f32(src[j].bits);
    }
#else
    (void)src; (void)dst; (void)count;
#endif
}

// High-precision 2-term BF16 split: X_f32 ≈ X_hi_bf16 + X_lo_bf16 (15-bit effective mantissa)
__global__ __launch_bounds__(256, 4) void k_split_f32_to_bf16_hi_lo(
    const float* __restrict__ src,
    bf16_t* __restrict__ dst_hi,
    bf16_t* __restrict__ dst_lo,
    std::size_t count) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t vec_cnt = count >> 1U;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;

    const auto* src2 = reinterpret_cast<const float2*>(src);
    auto* hi2 = reinterpret_cast<uint32_t*>(dst_hi);
    auto* lo2 = reinterpret_cast<uint32_t*>(dst_lo);
    for (std::size_t i = tid; i < vec_cnt; i += stride) {
        const float2 v = src2[i];
        const uint16_t h0 = dev_f32_to_bf16_rne(v.x);
        const uint16_t h1 = dev_f32_to_bf16_rne(v.y);
        const uint16_t l0 = dev_f32_to_bf16_rne(v.x - dev_bf16_bits_to_f32(h0));
        const uint16_t l1 = dev_f32_to_bf16_rne(v.y - dev_bf16_bits_to_f32(h1));
        hi2[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16U);
        lo2[i] = static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16U);
    }
    if ((count & 1U) != 0U && tid == 0U) {
        const float v = src[count - 1U];
        const uint16_t h = dev_f32_to_bf16_rne(v);
        dst_hi[count - 1U].bits = h;
        dst_lo[count - 1U].bits = dev_f32_to_bf16_rne(v - dev_bf16_bits_to_f32(h));
    }
#else
    (void)src; (void)dst_hi; (void)dst_lo; (void)count;
#endif
}

// ----------------------------------------------------------------------------
// 2. Zero-Bank-Conflict XOR-Swizzled Double-Buffered Wave32 BF16 WMMA GEMM
//    Row = 32 bf16 = 64 B = 4 x uint4. XOR swizzle: phys_u4 = u4 ^ ((r >> 1) & 3)
//    Guarantees 0 LDS bank conflicts on BOTH ds_write_b128 and ds_read_b128!
//    Template instantiated for (BM=128, BN=128, 8 Waves) & (BM=64, BN=64, 4 Waves).
// ----------------------------------------------------------------------------
template <int BM, int BN, int Threads, int MinWgs,
          bool InputF32, bool OutputBf16, bool RoundOutBf16, bool AccumulateC = false>
__global__ __launch_bounds__(Threads, MinWgs) void k_wmma_bf16_xor_db(
    const void* __restrict__ a_ptr,      // [M, K] float or bf16_t (K % 32 == 0)
    const bf16_t* __restrict__ b_bf16,   // [N, K] bf16_t
    void* __restrict__ c_ptr,            // [M, N] float or bf16_t
    uint32_t M,
    uint32_t N,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert((BM == 128 && BN == 128 && Threads == 256) ||
                  (BM == 64 && BN == 64 && Threads == 128));
    constexpr uint32_t kBK = 32U;
    constexpr uint32_t kLoadsA = (BM * 4U) / Threads;  // 2 for both 128x128/256 and 64x64/128
    constexpr uint32_t kLoadsB = (BN * 4U) / Threads;  // 2
    constexpr uint32_t kWaveCols = (BN == 128) ? 64U : 32U;
    constexpr uint32_t kNTilesPerWave = kWaveCols / 16U;  // 4 or 2

    __shared__ uint4 s_a[2][BM][4];
    __shared__ uint4 s_b[2][BN][4];

    // L2 cache-blocking 2D tile swizzle (group of 8 M-tiles)
    const uint32_t num_pid_m = (M + BM - 1U) / BM;
    const uint32_t num_pid_n = (N + BN - 1U) / BN;
    const uint32_t pid = blockIdx.x;
    const uint32_t group_span = 8U * num_pid_n;
    const uint32_t group_id = pid / group_span;
    const uint32_t first_m = group_id * 8U;
    const uint32_t group_m = min(num_pid_m - first_m, 8U);
    const uint32_t pid_m = first_m + (pid % group_m);
    const uint32_t pid_n = (pid % group_span) / group_m;

    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;
    if (bm >= M || bn >= N) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * kWaveCols;
    const bool full_tile = (bm + BM <= M) && (bn + BN <= N);

    auto load_a_u4 = [&](uint32_t r, uint32_t u4, uint32_t k0) noexcept -> uint4 {
        if (!full_tile && (bm + r >= M)) {
            return uint4{0U, 0U, 0U, 0U};
        }
        const std::size_t off = static_cast<std::size_t>(bm + r) * K + k0 + u4 * 8U;
        if constexpr (InputF32) {
            const auto* af = static_cast<const float*>(a_ptr) + off;
            const float4 lo = *reinterpret_cast<const float4*>(af);
            const float4 hi = *reinterpret_cast<const float4*>(af + 4U);
            return pack_f32x8_to_bf16x8(lo, hi);
        } else {
            const auto* ab = static_cast<const uint16_t*>(a_ptr) + off;
            return *reinterpret_cast<const uint4*>(ab);
        }
    };

    auto load_b_u4 = [&](uint32_t r, uint32_t u4, uint32_t k0) noexcept -> uint4 {
        if (!full_tile && (bn + r >= N)) {
            return uint4{0U, 0U, 0U, 0U};
        }
        const std::size_t off = static_cast<std::size_t>(bn + r) * K + k0 + u4 * 8U;
        return *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(b_bf16) + off);
    };

    v8f acc[2][kNTilesPerWave];
    #pragma unroll
    for (uint32_t m = 0; m < 2U; ++m) {
        #pragma unroll
        for (uint32_t n = 0; n < kNTilesPerWave; ++n) {
            acc[m][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Prologue: load k0 = 0 into stage 0
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t u4 = lin & 3U;
        s_a[0][r][u4 ^ ((r >> 1U) & 3U)] = load_a_u4(r, u4, 0U);
    }
    #pragma unroll
    for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
        const uint32_t lin = tid + ld * Threads;
        const uint32_t r = lin >> 2U;
        const uint32_t u4 = lin & 3U;
        s_b[0][r][u4 ^ ((r >> 1U) & 3U)] = load_b_u4(r, u4, 0U);
    }
    __syncthreads();

    uint32_t stage = 0U;
    for (uint32_t k0 = 0; k0 < K; k0 += kBK) {
        const uint32_t next_k = k0 + kBK;
        uint4 pre_a[kLoadsA];
        uint4 pre_b[kLoadsB];
        if (next_k < K) {
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                pre_a[ld] = load_a_u4(lin >> 2U, lin & 3U, next_k);
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                pre_b[ld] = load_b_u4(lin >> 2U, lin & 3U, next_k);
            }
        }

        #pragma unroll
        for (uint32_t kp = 0; kp < 2U; ++kp) {
            const uint32_t u0 = kp * 2U;
            const uint32_t u1 = u0 + 1U;

            v16s ra[2];
            #pragma unroll
            for (uint32_t m = 0; m < 2U; ++m) {
                const uint32_t r = wm + m * 16U + idx;
                const uint32_t sw = (r >> 1U) & 3U;
                ra[m] = __builtin_bit_cast(v16s, PairU4{s_a[stage][r][u0 ^ sw], s_a[stage][r][u1 ^ sw]});
            }

            #pragma unroll
            for (uint32_t n = 0; n < kNTilesPerWave; ++n) {
                const uint32_t c = wn + n * 16U + idx;
                const uint32_t sw = (c >> 1U) & 3U;
                const v16s rb = __builtin_bit_cast(
                    v16s, PairU4{s_b[stage][c][u0 ^ sw], s_b[stage][c][u1 ^ sw]});
                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra[0], rb, acc[0][n]);
                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra[1], rb, acc[1][n]);
            }
        }

        if (next_k < K) {
            const uint32_t nxt = stage ^ 1U;
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsA; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 2U;
                const uint32_t u4 = lin & 3U;
                s_a[nxt][r][u4 ^ ((r >> 1U) & 3U)] = pre_a[ld];
            }
            #pragma unroll
            for (uint32_t ld = 0; ld < kLoadsB; ++ld) {
                const uint32_t lin = tid + ld * Threads;
                const uint32_t r = lin >> 2U;
                const uint32_t u4 = lin & 3U;
                s_b[nxt][r][u4 ^ ((r >> 1U) & 3U)] = pre_b[ld];
            }
            stage = nxt;
            __syncthreads();
        }
    }

    // Epilogue store
    #pragma unroll
    for (uint32_t m = 0; m < 2U; ++m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t gm = bm + wm + m * 16U + static_cast<uint32_t>(i * 2) + half;
            if (full_tile || gm < M) {
                #pragma unroll
                for (uint32_t n = 0; n < kNTilesPerWave; ++n) {
                    const uint32_t gn = bn + wn + n * 16U + idx;
                    if (full_tile || gn < N) {
                        const float val = acc[m][n][i];
                        const std::size_t out_idx = static_cast<std::size_t>(gm) * N + gn;
                        if constexpr (OutputBf16) {
                            static_cast<bf16_t*>(c_ptr)[out_idx].bits = dev_f32_to_bf16_rne(val);
                        } else if constexpr (RoundOutBf16) {
                            static_cast<float*>(c_ptr)[out_idx] =
                                dev_bf16_bits_to_f32(dev_f32_to_bf16_rne(val));
                        } else if constexpr (AccumulateC) {
                            static_cast<float*>(c_ptr)[out_idx] += val;
                        } else {
                            static_cast<float*>(c_ptr)[out_idx] = val;
                        }
                    }
                }
            }
        }
    }
#else
    (void)a_ptr; (void)b_bf16; (void)c_ptr; (void)M; (void)N; (void)K;
#endif
}

// ----------------------------------------------------------------------------
// 3. Shared Expert Tile16 SwiGLU & Scalar Sigmoid Gate Kernels
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_swiglu_tile16_f32_prefill(
    const float* __restrict__ gate_up_f32,  // [n_tokens, 2 * ffn_dim] kTile16GateUp
    uint32_t ffn_dim,
    uint32_t total_elems,
    float* __restrict__ out_h_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    const uint32_t t = idx / ffn_dim;
    const uint32_t sub = idx % ffn_dim;
    const uint32_t g_col = gate_up_fused_row(false, sub);
    const uint32_t u_col = g_col + kGateUpTileRows;
    const std::size_t base = static_cast<std::size_t>(t) * (2U * ffn_dim);
    out_h_f32[idx] = dev_silu(gate_up_f32[base + g_col]) * gate_up_f32[base + u_col];
#else
    (void)gate_up_f32; (void)ffn_dim; (void)total_elems; (void)out_h_f32;
#endif
}

__global__ __launch_bounds__(256, 4) void k_shexp_gate_scale_prefill(
    const float* __restrict__ w_gate_f32,
    const float* __restrict__ x_f32,
    const float* __restrict__ shexp_in,
    uint32_t hidden_dim,
    float* __restrict__ shexp_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_dot[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* xt = x_f32 + static_cast<std::size_t>(t) * hidden_dim;
    float dot = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += 256U) {
        dot += w_gate_f32[i] * xt[i];
    }
    dot = wave32_sum_f32(dot);
    if (lane == 0U) {
        s_wave_dot[wave_id] = dot;
    }
    __syncthreads();

    float total = (tid < 8U) ? s_wave_dot[tid] : 0.0f;
    if (wave_id == 0U) {
        total = subwave_sum_f32<8>(total);
        if (lane == 0U) {
            s_wave_dot[0] = dev_sigmoid(total);
        }
    }
    __syncthreads();
    const float g_sh = s_wave_dot[0];

    const float* src = shexp_in + static_cast<std::size_t>(t) * hidden_dim;
    float* dst = shexp_out + static_cast<std::size_t>(t) * hidden_dim;
    for (uint32_t i = tid; i < hidden_dim; i += 256U) {
        dst[i] = src[i] * g_sh;
    }
#else
    (void)w_gate_f32; (void)x_f32; (void)shexp_in; (void)hidden_dim; (void)shexp_out;
#endif
}


__global__ __launch_bounds__(256, 4) void k_swiglu_tile16_bf16io_prefill(
    const bf16_t* __restrict__ gate_up_bf16,
    uint32_t ffn_dim,
    uint32_t total_elems,
    bf16_t* __restrict__ out_h_bf16) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    if (idx >= total_elems) return;
    const uint32_t t = idx / ffn_dim;
    const uint32_t sub = idx % ffn_dim;
    const uint32_t g_col = gate_up_fused_row(false, sub);
    const uint32_t u_col = g_col + kGateUpTileRows;
    const std::size_t base = static_cast<std::size_t>(t) * (2U * ffn_dim);
    const float gv = dev_bf16_bits_to_f32(gate_up_bf16[base + g_col].bits);
    const float uv = dev_bf16_bits_to_f32(gate_up_bf16[base + u_col].bits);
    out_h_bf16[idx].bits = dev_f32_to_bf16_rne(dev_silu(gv) * uv);
#else
    (void)gate_up_bf16; (void)ffn_dim; (void)total_elems; (void)out_h_bf16;
#endif
}

__global__ __launch_bounds__(256, 4) void k_shexp_gate_scale_bf16_prefill(
    const float* __restrict__ w_gate_f32,
    const float* __restrict__ x_f32,
    const bf16_t* __restrict__ shexp_in_bf16,
    uint32_t hidden_dim,
    float* __restrict__ shexp_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_dot[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* xt = x_f32 + static_cast<std::size_t>(t) * hidden_dim;
    float dot = 0.0f;
    for (uint32_t i = tid * 4U; i < hidden_dim; i += 256U * 4U) {
        const float4 wv = *reinterpret_cast<const float4*>(w_gate_f32 + i);
        const float4 xv = *reinterpret_cast<const float4*>(xt + i);
        dot += (wv.x * xv.x + wv.y * xv.y) + (wv.z * xv.z + wv.w * xv.w);
    }
    dot = wave32_sum_f32(dot);
    if (lane == 0U) s_wave_dot[wave_id] = dot;
    __syncthreads();

    float total = (tid < 8U) ? s_wave_dot[tid] : 0.0f;
    if (wave_id == 0U) {
        total = subwave_sum_f32<8>(total);
        if (lane == 0U) s_wave_dot[0] = dev_sigmoid(total);
    }
    __syncthreads();
    const float g_sh = s_wave_dot[0];

    const bf16_t* src = shexp_in_bf16 + static_cast<std::size_t>(t) * hidden_dim;
    float* dst = shexp_out + static_cast<std::size_t>(t) * hidden_dim;
    for (uint32_t i = tid * 4U; i < hidden_dim; i += 256U * 4U) {
        const uint2 p = *reinterpret_cast<const uint2*>(src + i);
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        unpack_bf16x2(p.x, f0, f1);
        unpack_bf16x2(p.y, f2, f3);
        *reinterpret_cast<float4*>(dst + i) = make_float4(f0 * g_sh, f1 * g_sh, f2 * g_sh, f3 * g_sh);
    }
#else
    (void)w_gate_f32; (void)x_f32; (void)shexp_in_bf16; (void)hidden_dim; (void)shexp_out;
#endif
}

template <bool InputF32, bool OutputBf16, bool RoundOutBf16, bool AccumulateC = false>
hipError_t launch_custom_wmma_bf16(Bf16GemmBackend variant,
                                   const void* d_a,
                                   const bf16_t* d_b,
                                   void* d_c,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   hipStream_t stream) noexcept {
    if (variant == Bf16GemmBackend::kCustomWmma64) {
        const uint32_t gm = (M + 63U) / 64U;
        const uint32_t gn = (N + 63U) / 64U;
        k_wmma_bf16_xor_db<64, 64, 128, 4, InputF32, OutputBf16, RoundOutBf16, AccumulateC>
            <<<dim3(gm * gn), dim3(128), 0, stream>>>(d_a, d_b, d_c, M, N, K);
    } else {
        const uint32_t gm = (M + 127U) / 128U;
        const uint32_t gn = (N + 127U) / 128U;
        k_wmma_bf16_xor_db<128, 128, 256, 4, InputF32, OutputBf16, RoundOutBf16, AccumulateC>
            <<<dim3(gm * gn), dim3(256), 0, stream>>>(d_a, d_b, d_c, M, N, K);
    }
    return hipGetLastError();
}

}  // namespace

// ============================================================================
// 4. PrefillBf16Context Implementation & Qwen4 Empirical Bake-Off
// ============================================================================

struct PrefillBf16Context::Impl {
    struct CachedLtPlan {
        uint32_t M = 0;
        uint32_t N = 0;
        uint32_t K = 0;
        bool valid_lt = false;
        hipblasLtMatmulDesc_t op_desc = nullptr;
        hipblasLtMatrixLayout_t w_desc = nullptr;
        hipblasLtMatrixLayout_t x_desc = nullptr;
        hipblasLtMatrixLayout_t c_desc = nullptr;
        hipblasLtMatmulAlgo_t algo{};
    };

    struct WinnerRule {
        uint32_t m_bucket = 0;  // 512 or 1024
        uint32_t N = 0;
        uint32_t K = 0;
        Bf16GemmBackend winner_bf16io = Bf16GemmBackend::kHipBlasLt;
        Bf16GemmBackend winner_f32io = Bf16GemmBackend::kHipBlasLt;
    };

    std::vector<CachedLtPlan> plans;
    std::vector<WinnerRule> rules;

    ~Impl() { clear(); }

    void clear() noexcept {
        for (auto& p : plans) {
            if (p.c_desc) (void)hipblasLtMatrixLayoutDestroy(p.c_desc);
            if (p.x_desc) (void)hipblasLtMatrixLayoutDestroy(p.x_desc);
            if (p.w_desc) (void)hipblasLtMatrixLayoutDestroy(p.w_desc);
            if (p.op_desc) (void)hipblasLtMatmulDescDestroy(p.op_desc);
        }
        plans.clear();
        rules.clear();
    }

    const CachedLtPlan* get_or_build_plan(hipblasLtHandle_t handle,
                                          uint32_t M,
                                          uint32_t N,
                                          uint32_t K,
                                          std::size_t ws_bytes,
                                          const hipblasLtMatmulAlgo_t* override_algo = nullptr) {
        for (auto& p : plans) {
            if (p.M == M && p.N == N && p.K == K) {
                if (override_algo != nullptr) {
                    p.algo = *override_algo;
                    p.valid_lt = true;
                }
                return &p;
            }
        }

        CachedLtPlan np{};
        np.M = M;
        np.N = N;
        np.K = K;

        if (hipblasLtMatmulDescCreate(&np.op_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) ==
            HIPBLAS_STATUS_SUCCESS) {
            hipblasOperation_t trans_a = HIPBLAS_OP_T;  // W_col[K, N]^T -> [N, K]
            hipblasOperation_t trans_b = HIPBLAS_OP_N;  // X_col[K, M]   -> [K, M]
            (void)hipblasLtMatmulDescSetAttribute(
                np.op_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
            (void)hipblasLtMatmulDescSetAttribute(
                np.op_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
            (void)hipblasLtMatrixLayoutCreate(&np.w_desc, HIP_R_16BF, K, N, K);
            (void)hipblasLtMatrixLayoutCreate(&np.x_desc, HIP_R_16BF, K, M, K);
            (void)hipblasLtMatrixLayoutCreate(&np.c_desc, HIP_R_16BF, N, M, N);

            if (override_algo != nullptr) {
                np.algo = *override_algo;
                np.valid_lt = true;
            } else {
                hipblasLtMatmulPreference_t pref = nullptr;
                (void)hipblasLtMatmulPreferenceCreate(&pref);
                (void)hipblasLtMatmulPreferenceSetAttribute(
                    pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                hipblasLtMatmulHeuristicResult_t heur[4]{};
                int returned = 0;
                const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
                    handle, np.op_desc, np.w_desc, np.x_desc, np.c_desc, np.c_desc,
                    pref, 4, heur, &returned);
                if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                    np.algo = heur[0].algo;
                    np.valid_lt = true;
                }
                if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            }
        }

        plans.push_back(np);
        return &plans.back();
    }

    Bf16GemmBackend pick_backend(uint32_t M, uint32_t N, uint32_t K, bool f32_io) const noexcept {
        const uint32_t bucket = (M <= 512U) ? 512U : 1024U;
        for (const auto& r : rules) {
            if (r.m_bucket == bucket && r.N == N && r.K == K) {
                if (M < 64U && (N <= 512U)) {
                    return Bf16GemmBackend::kCustomWmma64;
                }
                return f32_io ? r.winner_f32io : r.winner_bf16io;
            }
        }
        if (M <= 48U && N <= 512U) {
            return Bf16GemmBackend::kCustomWmma64;
        }
        return Bf16GemmBackend::kHipBlasLt;
    }
};

PrefillBf16Context::~PrefillBf16Context() {
    release();
}

bool PrefillBf16Context::init(VramArena& arena, uint32_t max_tokens) {
    release();
    if (max_tokens == 0) {
        return false;
    }

    d_lt_workspace_ = arena.suballoc(kLtWorkspaceBytes, 256);
    d_tmp_x_bf16_ = static_cast<bf16_t*>(
        arena.suballoc(static_cast<std::size_t>(max_tokens) * kMaxScratchK * sizeof(bf16_t), 256));
    d_tmp_y_bf16_ = static_cast<bf16_t*>(
        arena.suballoc(static_cast<std::size_t>(max_tokens) * kMaxScratchN * sizeof(bf16_t), 256));
    if (d_lt_workspace_ == nullptr || d_tmp_x_bf16_ == nullptr || d_tmp_y_bf16_ == nullptr) {
        return false;
    }

    hipblasLtHandle_t h = nullptr;
    if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS || h == nullptr) {
        return false;
    }
    lt_handle_ = reinterpret_cast<void*>(h);
    max_tokens_ = max_tokens;
    impl_ = new (std::nothrow) Impl();
    if (impl_ == nullptr) {
        release();
        return false;
    }
    return true;
}

bool PrefillBf16Context::init_deferred(uint32_t max_tokens) {
    release();
    if (max_tokens == 0) {
        return false;
    }
    hipblasLtHandle_t h = nullptr;
    if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS || h == nullptr) {
        return false;
    }
    lt_handle_ = reinterpret_cast<void*>(h);
    max_tokens_ = max_tokens;
    impl_ = new (std::nothrow) Impl();
    if (impl_ == nullptr) {
        release();
        return false;
    }
    return true;
}

bool PrefillBf16Context::bind_external_vram(void* base,
                                            std::size_t bytes,
                                            uint32_t eff_max_tokens) noexcept {
    if (lt_handle_ == nullptr || base == nullptr || eff_max_tokens == 0U ||
        bytes < required_vram_bytes(eff_max_tokens)) {
        return false;
    }
    auto* p = static_cast<uint8_t*>(base);
    const std::size_t lt_b = align_up(kLtWorkspaceBytes, 256);
    const std::size_t x_b = align_up(static_cast<std::size_t>(eff_max_tokens) * kMaxScratchK * sizeof(bf16_t), 256);
    const std::size_t y_b = align_up(static_cast<std::size_t>(eff_max_tokens) * kMaxScratchN * sizeof(bf16_t), 256);
    if (lt_b + x_b + y_b > bytes) {
        return false;
    }
    d_lt_workspace_ = p;
    d_tmp_x_bf16_ = reinterpret_cast<bf16_t*>(p + lt_b);
    d_tmp_y_bf16_ = reinterpret_cast<bf16_t*>(p + lt_b + x_b);
    max_tokens_ = eff_max_tokens;
    return true;
}

void PrefillBf16Context::release() noexcept {
    if (impl_ != nullptr) {
        delete impl_;
        impl_ = nullptr;
    }
    if (lt_handle_ != nullptr) {
        (void)hipblasLtDestroy(reinterpret_cast<hipblasLtHandle_t>(lt_handle_));
        lt_handle_ = nullptr;
    }
    d_lt_workspace_ = nullptr;
    d_tmp_x_bf16_ = nullptr;
    d_tmp_y_bf16_ = nullptr;
    max_tokens_ = 0;
}

hipError_t cast_f32_to_bf16_gpu(const float* d_src,
                                bf16_t* d_dst,
                                std::size_t count,
                                hipStream_t stream) noexcept {
    if (count == 0) return hipSuccess;
    if (d_src == nullptr || d_dst == nullptr) return hipErrorInvalidValue;
    const std::size_t vecs = (count + 3U) >> 2U;
    const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>((vecs + 255U) / 256U, 480U));
    k_cast_f32_to_bf16<<<dim3(std::max(1U, grid)), dim3(256), 0, stream>>>(d_src, d_dst, count);
    return hipGetLastError();
}

hipError_t cast_bf16_to_f32_gpu(const bf16_t* d_src,
                                float* d_dst,
                                std::size_t count,
                                hipStream_t stream) noexcept {
    if (count == 0) return hipSuccess;
    if (d_src == nullptr || d_dst == nullptr) return hipErrorInvalidValue;
    const std::size_t vecs = (count + 3U) >> 2U;
    const uint32_t grid = static_cast<uint32_t>(std::min<std::size_t>((vecs + 255U) / 256U, 480U));
    k_cast_bf16_to_f32<<<dim3(std::max(1U, grid)), dim3(256), 0, stream>>>(d_src, d_dst, count);
    return hipGetLastError();
}

hipError_t gemm_bf16_prefill_bf16io_gpu(PrefillBf16Context& ctx,
                                        const bf16_t* d_w_bf16,
                                        uint32_t N,
                                        uint32_t K,
                                        const bf16_t* d_x_bf16,
                                        uint32_t M,
                                        bf16_t* d_out_bf16,
                                        Bf16GemmBackend backend,
                                        hipStream_t stream) noexcept {
    if (M == 0 || N == 0) return hipSuccess;
    if (!ctx.is_initialized() || d_w_bf16 == nullptr || d_x_bf16 == nullptr ||
        d_out_bf16 == nullptr || (K % 32U) != 0U) {
        return hipErrorInvalidValue;
    }

    Bf16GemmBackend chosen =
        (backend == Bf16GemmBackend::kAutoBest) ? ctx.impl()->pick_backend(M, N, K, false) : backend;

    if (chosen == Bf16GemmBackend::kHipBlasLt) {
        auto* handle = reinterpret_cast<hipblasLtHandle_t>(ctx.lt_handle());
        const auto* plan = ctx.impl()->get_or_build_plan(
            handle, M, N, K, PrefillBf16Context::kLtWorkspaceBytes);
        if (plan != nullptr && plan->valid_lt) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const hipblasStatus_t st = hipblasLtMatmul(
                handle, plan->op_desc, &alpha,
                d_w_bf16, plan->w_desc,
                d_x_bf16, plan->x_desc,
                &beta,
                d_out_bf16, plan->c_desc,
                d_out_bf16, plan->c_desc,
                &plan->algo, ctx.lt_workspace(), PrefillBf16Context::kLtWorkspaceBytes, stream);
            if (st == HIPBLAS_STATUS_SUCCESS) {
                return hipSuccess;
            }
        }
        chosen = Bf16GemmBackend::kCustomWmma128;
    }

    return launch_custom_wmma_bf16<false, true, true>(
        chosen, d_x_bf16, d_w_bf16, d_out_bf16, M, N, K, stream);
}

hipError_t gemm_bf16_prefill_gpu(PrefillBf16Context& ctx,
                                 const bf16_t* d_w_bf16,
                                 uint32_t N,
                                 uint32_t K,
                                 const float* d_x_f32,
                                 uint32_t M,
                                 float* d_out_f32,
                                 Bf16GemmBackend backend,
                                 Bf16OutRounding rounding,
                                 hipStream_t stream) noexcept {
    if (M == 0 || N == 0) return hipSuccess;
    if (!ctx.is_initialized() || d_w_bf16 == nullptr || d_x_f32 == nullptr ||
        d_out_f32 == nullptr || (K % 32U) != 0U) {
        return hipErrorInvalidValue;
    }

    const uint32_t step = ctx.max_tokens();
    for (uint32_t m0 = 0; m0 < M; m0 += step) {
        const uint32_t cur_m = std::min(step, M - m0);
        const float* x_sub = d_x_f32 + static_cast<std::size_t>(m0) * K;
        float* y_sub = d_out_f32 + static_cast<std::size_t>(m0) * N;

        Bf16GemmBackend chosen = (backend == Bf16GemmBackend::kAutoBest)
                                     ? ctx.impl()->pick_backend(cur_m, N, K, true)
                                     : backend;

        if (chosen == Bf16GemmBackend::kHipBlasLt &&
            rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
            K <= PrefillBf16Context::kMaxScratchK &&
            N <= PrefillBf16Context::kMaxScratchN) {
            XCAL_HIP_RETURN_IF_ERR(cast_f32_to_bf16_gpu(
                x_sub, ctx.tmp_x_bf16(), static_cast<std::size_t>(cur_m) * K, stream));
            const hipError_t lt_err = gemm_bf16_prefill_bf16io_gpu(
                ctx, d_w_bf16, N, K, ctx.tmp_x_bf16(), cur_m, ctx.tmp_y_bf16(),
                Bf16GemmBackend::kHipBlasLt, stream);
            if (lt_err == hipSuccess) {
                XCAL_HIP_RETURN_IF_ERR(cast_bf16_to_f32_gpu(
                    ctx.tmp_y_bf16(), y_sub, static_cast<std::size_t>(cur_m) * N, stream));
                continue;
            }
            chosen = Bf16GemmBackend::kCustomWmma128;
        } else if (chosen == Bf16GemmBackend::kHipBlasLt) {
            chosen = Bf16GemmBackend::kCustomWmma128;
        }

        // High-precision FP32-input -> FP32-output mode (2-term BF16 split X ≈ X_hi + X_lo)
        if (rounding == Bf16OutRounding::kFullFp32 && K <= PrefillBf16Context::kMaxScratchK) {
            const std::size_t cnt = static_cast<std::size_t>(cur_m) * K;
            const std::size_t pairs = (cnt + 1U) >> 1U;
            const uint32_t grid =
                static_cast<uint32_t>(std::min<std::size_t>((pairs + 255U) / 256U, 480U));
            k_split_f32_to_bf16_hi_lo<<<dim3(std::max(1U, grid)), dim3(256), 0, stream>>>(
                x_sub, ctx.tmp_x_bf16(), ctx.tmp_y_bf16(), cnt);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<false, false, false, false>(
                chosen, ctx.tmp_x_bf16(), d_w_bf16, y_sub, cur_m, N, K, stream)));
            XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<false, false, false, true>(
                chosen, ctx.tmp_y_bf16(), d_w_bf16, y_sub, cur_m, N, K, stream)));
            continue;
        }

        // For large N, pre-casting X once to BF16 halves X memory reads across N/128 tiles
        if (N >= 1024U && K <= PrefillBf16Context::kMaxScratchK) {
            XCAL_HIP_RETURN_IF_ERR(cast_f32_to_bf16_gpu(
                x_sub, ctx.tmp_x_bf16(), static_cast<std::size_t>(cur_m) * K, stream));
            if (rounding == Bf16OutRounding::kMatchLlamaBf16Hpa) {
                XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<false, false, true>(
                    chosen, ctx.tmp_x_bf16(), d_w_bf16, y_sub, cur_m, N, K, stream)));
            } else {
                XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<false, false, false>(
                    chosen, ctx.tmp_x_bf16(), d_w_bf16, y_sub, cur_m, N, K, stream)));
            }
        } else {
            if (rounding == Bf16OutRounding::kMatchLlamaBf16Hpa) {
                XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<true, false, true>(
                    chosen, x_sub, d_w_bf16, y_sub, cur_m, N, K, stream)));
            } else {
                XCAL_HIP_RETURN_IF_ERR((launch_custom_wmma_bf16<true, false, false>(
                    chosen, x_sub, d_w_bf16, y_sub, cur_m, N, K, stream)));
            }
        }
    }
    return hipSuccess;
}

hipError_t swiglu_shexp_bf16_prefill_gpu(PrefillBf16Context& ctx,
                                         const bf16_t* d_gate_up_bf16,
                                         const bf16_t* d_down_bf16,
                                         const float* d_gate_inp_shexp_f32,
                                         const float* d_x_f32,
                                         uint32_t n_tokens,
                                         uint32_t hidden_dim,
                                         uint32_t ffn_dim,
                                         float* d_tmp_gu_f32,
                                         float* d_tmp_h_f32,
                                         float* d_out_gated_f32,
                                         float* d_out_unscaled_f32,
                                         Bf16OutRounding rounding,
                                         hipStream_t stream,
                                         bool x_precast_in_ctx) noexcept {
    if (n_tokens == 0) return hipSuccess;
    if (d_gate_up_bf16 == nullptr || d_down_bf16 == nullptr || d_x_f32 == nullptr ||
        d_tmp_gu_f32 == nullptr || d_tmp_h_f32 == nullptr || d_out_gated_f32 == nullptr) {
        return hipErrorInvalidValue;
    }

    // Fast zero-cast BF16-IO path (eliminates 4 casts/layer -> 100% bit-exact with hipBLASLt HPA!)
    if (n_tokens >= 512U && rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
        d_out_unscaled_f32 == nullptr && d_gate_inp_shexp_f32 != nullptr &&
        ctx.is_initialized() && n_tokens <= ctx.max_tokens() &&
        hidden_dim <= PrefillBf16Context::kMaxScratchK &&
        2U * ffn_dim <= PrefillBf16Context::kMaxScratchN &&
        hidden_dim <= PrefillBf16Context::kMaxScratchN) {
        if (!x_precast_in_ctx) {
            XCAL_HIP_RETURN_IF_ERR(cast_f32_to_bf16_gpu(
                d_x_f32, ctx.tmp_x_bf16(), static_cast<std::size_t>(n_tokens) * hidden_dim, stream));
        }
        const hipError_t e1 = gemm_bf16_prefill_bf16io_gpu(
            ctx, d_gate_up_bf16, 2U * ffn_dim, hidden_dim, ctx.tmp_x_bf16(), n_tokens,
            ctx.tmp_y_bf16(), Bf16GemmBackend::kAutoBest, stream);
        if (e1 == hipSuccess) {
            const uint32_t total_h = n_tokens * ffn_dim;
            k_swiglu_tile16_bf16io_prefill<<<dim3((total_h + 255U) / 256U), dim3(256), 0, stream>>>(
                ctx.tmp_y_bf16(), ffn_dim, total_h, ctx.tmp_x_bf16());
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            const hipError_t e2 = gemm_bf16_prefill_bf16io_gpu(
                ctx, d_down_bf16, hidden_dim, ffn_dim, ctx.tmp_x_bf16(), n_tokens,
                ctx.tmp_y_bf16(), Bf16GemmBackend::kAutoBest, stream);
            if (e2 == hipSuccess) {
                k_shexp_gate_scale_bf16_prefill<<<dim3(n_tokens), dim3(256), 0, stream>>>(
                    d_gate_inp_shexp_f32, d_x_f32, ctx.tmp_y_bf16(), hidden_dim, d_out_gated_f32);
                return hipGetLastError();
            }
        }
    }

    const Bf16GemmBackend sh_be =
        (n_tokens < 512U || rounding == Bf16OutRounding::kFullFp32)
            ? Bf16GemmBackend::kCustomWmma128
            : Bf16GemmBackend::kAutoBest;

    XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_gpu(
        ctx, d_gate_up_bf16, 2U * ffn_dim, hidden_dim, d_x_f32, n_tokens, d_tmp_gu_f32,
        sh_be, rounding, stream));

    const uint32_t total_h = n_tokens * ffn_dim;
    k_swiglu_tile16_f32_prefill<<<dim3((total_h + 255U) / 256U), dim3(256), 0, stream>>>(
        d_tmp_gu_f32, ffn_dim, total_h, d_tmp_h_f32);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    float* raw_dst = (d_out_unscaled_f32 != nullptr) ? d_out_unscaled_f32 : d_out_gated_f32;
    XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_gpu(
        ctx, d_down_bf16, hidden_dim, ffn_dim, d_tmp_h_f32, n_tokens, raw_dst,
        sh_be, rounding, stream));

    if (d_gate_inp_shexp_f32 != nullptr) {
        k_shexp_gate_scale_prefill<<<dim3(n_tokens), dim3(256), 0, stream>>>(
            d_gate_inp_shexp_f32, d_x_f32, raw_dst, hidden_dim, d_out_gated_f32);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    } else if (raw_dst != d_out_gated_f32) {
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            d_out_gated_f32, raw_dst, static_cast<std::size_t>(n_tokens) * hidden_dim * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
    }
    return hipSuccess;
}

bool PrefillBf16Context::run_qwen4_bakeoff(VramArena& arena,
                                           std::vector<Bf16BakeoffEntry>* out_entries) {
    if (!is_initialized()) return false;
    const std::size_t saved_cursor = arena.used();

    struct ShapeSpec {
        const char* tag;
        uint32_t N;
        uint32_t K;
    };
    static constexpr ShapeSpec kShapes[] = {
        {"SSM_In_16k",     16384, 2048},
        {"GDN_QKV_Gate",   12288, 2048},
        {"QKV_Gate_10k",   10240, 2048},
        {"QSA_Q_Gate",      8192, 2048},
        {"Attn_SSM_Out",    2048, 4096},
        {"HC_Up",           8192,  256},
        {"SharedExp_GU",    1024, 2048},
        {"SharedExp_Down",  2048,  512},
        {"Router_256",       256, 2048},
    };
    static constexpr uint32_t kChunks[] = {512, 1024};

    constexpr std::size_t kMaxW = 16384ULL * 2048;
    constexpr std::size_t kMaxX = 1024ULL * 4096;
    constexpr std::size_t kMaxY = 1024ULL * 16384;

    auto* d_w = static_cast<bf16_t*>(arena.suballoc(kMaxW * sizeof(bf16_t), 256));
    auto* d_x_bf16 = static_cast<bf16_t*>(arena.suballoc(kMaxX * sizeof(bf16_t), 256));
    auto* d_y_bf16 = static_cast<bf16_t*>(arena.suballoc(kMaxY * sizeof(bf16_t), 256));
    auto* d_x_f32 = static_cast<float*>(arena.suballoc(kMaxX * sizeof(float), 256));
    auto* d_y_f32 = static_cast<float*>(arena.suballoc(kMaxY * sizeof(float), 256));
    if (!d_w || !d_x_bf16 || !d_y_bf16 || !d_x_f32 || !d_y_f32) {
        return false;
    }

    // Populate deterministic non-zero BF16 / FP32 patterns (0x3c00 = 1.0 in FP16, 0x3f80 = 1.0 in BF16)
    (void)hipMemset(d_w, 0x3e, kMaxW * sizeof(bf16_t));
    (void)hipMemset(d_x_bf16, 0x3e, kMaxX * sizeof(bf16_t));
    (void)cast_bf16_to_f32_gpu(d_x_bf16, d_x_f32, kMaxX);
    (void)hipDeviceSynchronize();

    ScopedHipEvent ev0, ev1;
    if (ev0.init() != hipSuccess || ev1.init() != hipSuccess) return false;

    auto measure_med_ms = [&](auto&& fn, int warmup, int reps) -> double {
        for (int w = 0; w < warmup; ++w) {
            fn();
        }
        (void)hipDeviceSynchronize();
        std::vector<double> samples;
        samples.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            (void)hipEventRecord(ev0.get(), nullptr);
            fn();
            (void)hipEventRecord(ev1.get(), nullptr);
            (void)hipEventSynchronize(ev1.get());
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0.get(), ev1.get());
            samples.push_back(static_cast<double>(ms));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    auto* handle = reinterpret_cast<hipblasLtHandle_t>(lt_handle_);
    impl_->rules.clear();
    if (out_entries != nullptr) out_entries->clear();

    for (uint32_t M : kChunks) {
        for (const auto& sp : kShapes) {
            const uint32_t N = sp.N;
            const uint32_t K = sp.K;
            const double flops = 2.0 * static_cast<double>(M) * N * K;

            // 1. Find best hipBLASLt heuristic algorithm among top-4 candidates for (M, N, K)
            hipblasLtMatmulDesc_t op_d = nullptr;
            hipblasLtMatrixLayout_t w_d = nullptr, x_d = nullptr, c_d = nullptr;
            hipblasLtMatmulPreference_t pref = nullptr;
            (void)hipblasLtMatmulDescCreate(&op_d, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
            (void)hipblasLtMatmulDescSetAttribute(op_d, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
            (void)hipblasLtMatmulDescSetAttribute(op_d, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
            (void)hipblasLtMatrixLayoutCreate(&w_d, HIP_R_16BF, K, N, K);
            (void)hipblasLtMatrixLayoutCreate(&x_d, HIP_R_16BF, K, M, K);
            (void)hipblasLtMatrixLayoutCreate(&c_d, HIP_R_16BF, N, M, N);
            (void)hipblasLtMatmulPreferenceCreate(&pref);
            std::size_t ws_b = kLtWorkspaceBytes;
            (void)hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b));

            hipblasLtMatmulHeuristicResult_t heur[4]{};
            int n_alg = 0;
            (void)hipblasLtMatmulAlgoGetHeuristic(
                handle, op_d, w_d, x_d, c_d, c_d, pref, 4, heur, &n_alg);

            double best_lt_ms = 1e9;
            hipblasLtMatmulAlgo_t best_algo{};
            const float alpha = 1.0f, beta = 0.0f;
            for (int a = 0; a < n_alg; ++a) {
                const double ms = measure_med_ms([&]() {
                    (void)hipblasLtMatmul(handle, op_d, &alpha, d_w, w_d, d_x_bf16, x_d,
                                          &beta, d_y_bf16, c_d, d_y_bf16, c_d,
                                          &heur[a].algo, d_lt_workspace_, kLtWorkspaceBytes, nullptr);
                }, 2, 7);
                if (ms < best_lt_ms) {
                    best_lt_ms = ms;
                    best_algo = heur[a].algo;
                }
            }
            if (n_alg > 0) {
                (void)impl_->get_or_build_plan(handle, M, N, K, kLtWorkspaceBytes, &best_algo);
            }
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (c_d) (void)hipblasLtMatrixLayoutDestroy(c_d);
            if (x_d) (void)hipblasLtMatrixLayoutDestroy(x_d);
            if (w_d) (void)hipblasLtMatrixLayoutDestroy(w_d);
            if (op_d) (void)hipblasLtMatmulDescDestroy(op_d);

            // 2. Measure custom _bf16_w32 WMMA 128x128x32 and 64x64x32 + hipBLASLt F32-IO
            const double w128_ms = measure_med_ms([&]() {
                (void)launch_custom_wmma_bf16<false, true, true>(
                    Bf16GemmBackend::kCustomWmma128, d_x_bf16, d_w, d_y_bf16, M, N, K, nullptr);
            }, 2, 7);
            const double w64_ms = measure_med_ms([&]() {
                (void)launch_custom_wmma_bf16<false, true, true>(
                    Bf16GemmBackend::kCustomWmma64, d_x_bf16, d_w, d_y_bf16, M, N, K, nullptr);
            }, 2, 7);

            const double w128_f32_ms = measure_med_ms([&]() {
                (void)gemm_bf16_prefill_gpu(*this, d_w, N, K, d_x_f32, M, d_y_f32,
                                            Bf16GemmBackend::kCustomWmma128);
            }, 2, 7);
            const double w64_f32_ms = measure_med_ms([&]() {
                (void)gemm_bf16_prefill_gpu(*this, d_w, N, K, d_x_f32, M, d_y_f32,
                                            Bf16GemmBackend::kCustomWmma64);
            }, 2, 7);
            const double lt_f32_ms = (n_alg > 0) ? measure_med_ms([&]() {
                (void)gemm_bf16_prefill_gpu(*this, d_w, N, K, d_x_f32, M, d_y_f32,
                                            Bf16GemmBackend::kHipBlasLt);
            }, 2, 7) : 1e9;

            Bf16BakeoffEntry e{};
            e.shape_tag = sp.tag;
            e.M = M; e.N = N; e.K = K;
            e.wmma128_med_ms = w128_ms;
            e.wmma128_tflops = flops / (w128_ms * 1e-3) / 1e12;
            e.wmma64_med_ms = w64_ms;
            e.wmma64_tflops = flops / (w64_ms * 1e-3) / 1e12;
            e.lt_bf16io_med_ms = best_lt_ms;
            e.lt_bf16io_tflops = flops / (best_lt_ms * 1e-3) / 1e12;
            e.lt_f32io_med_ms = lt_f32_ms;
            e.lt_f32io_tflops = flops / (lt_f32_ms * 1e-3) / 1e12;

            // Winner for BF16-IO
            double best_bf_ms = best_lt_ms;
            e.winner_bf16io = Bf16GemmBackend::kHipBlasLt;
            if (w128_ms < best_bf_ms) {
                best_bf_ms = w128_ms;
                e.winner_bf16io = Bf16GemmBackend::kCustomWmma128;
            }
            if (w64_ms < best_bf_ms) {
                best_bf_ms = w64_ms;
                e.winner_bf16io = Bf16GemmBackend::kCustomWmma64;
            }
            e.best_bf16io_tflops = flops / (best_bf_ms * 1e-3) / 1e12;

            // Winner for F32-IO
            double best_f32_ms = lt_f32_ms;
            e.winner_f32io = Bf16GemmBackend::kHipBlasLt;
            if (w128_f32_ms < best_f32_ms) {
                best_f32_ms = w128_f32_ms;
                e.winner_f32io = Bf16GemmBackend::kCustomWmma128;
            }
            if (w64_f32_ms < best_f32_ms) {
                best_f32_ms = w64_f32_ms;
                e.winner_f32io = Bf16GemmBackend::kCustomWmma64;
            }
            e.best_f32io_tflops = flops / (best_f32_ms * 1e-3) / 1e12;

            impl_->rules.push_back(Impl::WinnerRule{M, N, K, e.winner_bf16io, e.winner_f32io});
            if (out_entries != nullptr) out_entries->push_back(e);
        }
    }

    // Rewind temporary bake-off buffers on VramArena? Note: VramArena only has reset_cursor(),
    // so only rewind if saved_cursor == 0; otherwise caller manages arena sizing cleanly.
    (void)saved_cursor;
    return true;
}

namespace {

template <bool EmitQ8, bool RoundScaleFp16 = true, bool WriteXnF32 = true,
          bool FusedCombine = false, bool InPlaceCombine = false>
__global__ __launch_bounds__(256, 4) void k_hc_prefill_norm_f32(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float eps,
    float* __restrict__ out_xn_f32,
    int8_t* __restrict__ out_xn_q8,
    float* __restrict__ out_xn_d,
    float* __restrict__ out_inv_rms = nullptr,
    const float* __restrict__ combine_block_out = nullptr,
    const float* __restrict__ combine_inject = nullptr,
    float* __restrict__ res_hc_inout = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_sq[8];
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim;
    const uint32_t e0 = tid * 8U;
    const float* res_src = InPlaceCombine ? res_hc_inout : res_hc;
    float4 x0 = *reinterpret_cast<const float4*>(res_src + base + e0);
    float4 x1 = *reinterpret_cast<const float4*>(res_src + base + e0 + 4U);
    (void)combine_block_out; (void)combine_inject; (void)res_hc_inout;
    if constexpr (FusedCombine) {
        const float w_inj = 2.0f * hip_detail::dev_sigmoid(
            0.25f * combine_inject[static_cast<std::size_t>(t) * kHcStreams + c]);
        const float4 b0 = *reinterpret_cast<const float4*>(
            combine_block_out + static_cast<std::size_t>(t) * kHiddenDim + e0);
        const float4 b1 = *reinterpret_cast<const float4*>(
            combine_block_out + static_cast<std::size_t>(t) * kHiddenDim + e0 + 4U);
        x0.x += b0.x * w_inj; x0.y += b0.y * w_inj; x0.z += b0.z * w_inj; x0.w += b0.w * w_inj;
        x1.x += b1.x * w_inj; x1.y += b1.y * w_inj; x1.z += b1.z * w_inj; x1.w += b1.w * w_inj;
        *reinterpret_cast<float4*>(res_hc_inout + base + e0) = x0;
        *reinterpret_cast<float4*>(res_hc_inout + base + e0 + 4U) = x1;
    }
    const float4 g0 = *reinterpret_cast<const float4*>(w_norm + c * kHiddenDim + e0);
    const float4 g1 = *reinterpret_cast<const float4*>(w_norm + c * kHiddenDim + e0 + 4U);

    float sq = (x0.x * x0.x + x0.y * x0.y) + (x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y) + (x1.z * x1.z + x1.w * x1.w);
    sq = hip_detail::wave32_sum_f32(sq);
    if (lane == 0U) s_wave_sq[wave_id] = sq;
    __syncthreads();

    float tot = (tid < 8U) ? s_wave_sq[tid] : 0.0f;
    if (wave_id == 0U) {
        tot = hip_detail::subwave_sum_f32<8>(tot);
        if (lane == 0U) {
            s_wave_sq[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_wave_sq[0];

    float yn[8];
    yn[0] = (x0.x * inv_rms) * g0.x;
    yn[1] = (x0.y * inv_rms) * g0.y;
    yn[2] = (x0.z * inv_rms) * g0.z;
    yn[3] = (x0.w * inv_rms) * g0.w;
    yn[4] = (x1.x * inv_rms) * g1.x;
    yn[5] = (x1.y * inv_rms) * g1.y;
    yn[6] = (x1.z * inv_rms) * g1.z;
    yn[7] = (x1.w * inv_rms) * g1.w;

    (void)out_inv_rms;
    if constexpr (WriteXnF32) {
        *reinterpret_cast<float4*>(out_xn_f32 + base + e0) = make_float4(yn[0], yn[1], yn[2], yn[3]);
        *reinterpret_cast<float4*>(out_xn_f32 + base + e0 + 4U) = make_float4(yn[4], yn[5], yn[6], yn[7]);
    } else if (tid == 0U && out_inv_rms != nullptr) {
        out_inv_rms[static_cast<std::size_t>(t) * kHcStreams + c] = inv_rms;
    }

    if constexpr (EmitQ8) {
        // 4 adjacent threads cover 1 exact 32-element Q8 block inside a Wave32 (0 extra LDS!)
        float amax = fmaxf(fmaxf(fabsf(yn[0]), fabsf(yn[1])), fmaxf(fabsf(yn[2]), fabsf(yn[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(yn[4]), fabsf(yn[5])), fmaxf(fabsf(yn[6]), fabsf(yn[7]))));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        const float d_raw = amax * (1.0f / 127.0f);
        const float d = RoundScaleFp16
                            ? hip_detail::dev_f16_bits_to_f32(hip_detail::dev_f32_to_f16_bits(d_raw))
                            : d_raw;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint32_t q0 = 0U, q1 = 0U;
        #pragma unroll
        for (uint32_t k = 0; k < 4U; ++k) {
            int v0 = __float2int_rn(yn[k] * inv_d);
            v0 = max(-127, min(127, v0));
            q0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0))) << (k * 8U));
            int v1 = __float2int_rn(yn[k + 4U] * inv_d);
            v1 = max(-127, min(127, v1));
            q1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1))) << (k * 8U));
        }
        *reinterpret_cast<uint2*>(out_xn_q8 + base + e0) = make_uint2(q0, q1);
        if ((tid & 3U) == 0U) {
            const uint32_t blk = c * (kHiddenDim / kQ8BlockSize) + (tid >> 2U);
            out_xn_d[static_cast<std::size_t>(t) * (kHcTotalWidth / kQ8BlockSize) + blk] = d;
        }
    }
#else
    (void)res_hc; (void)w_norm; (void)eps; (void)out_xn_f32; (void)out_xn_q8; (void)out_xn_d; (void)out_inv_rms;
    (void)combine_block_out; (void)combine_inject; (void)res_hc_inout;
#endif
}

// Fast 4-row Q8_0S x Q8_0 dot product for HC inject[0..3] (eliminates wasted 3rd BN=128 block in HC_Down!)
// Grid: (n_tokens), Block: 256 (8 waves = 2 waves/row, 64 cols/thread -> 4 uint4 loads/thread, 0 scratch!)
__global__ __launch_bounds__(256, 4) void k_hc_prefill_inject4_q8(
    const int8_t* __restrict__ w_qs_inj,  // [4, 8192] = w_down_inject.qs_plane + 256*8192
    const fp16_t* __restrict__ w_d_inj,   // [4, 256]  = w_down_inject.d_plane + 256*256
    const int8_t* __restrict__ x_qs,      // [n_tokens, 8192]
    const float* __restrict__ x_d,        // [n_tokens, 256]
    uint32_t n_tokens,
    float* __restrict__ out_inject) {     // [n_tokens, 4]
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_pair[4][2];
    const uint32_t t = blockIdx.x;
    if (t >= n_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;   // 0..7
    const uint32_t lane = tid & 31U;      // 0..31
    const uint32_t r = wave_id >> 1U;     // 0..3 (inject row)
    const uint32_t half_w = wave_id & 1U; // 0 or 1 (splits 256 Q8 blocks -> 128 blocks/wave = 4 blocks/lane)

    const int8_t* wr_qs = w_qs_inj + static_cast<std::size_t>(r) * kHcTotalWidth;
    const fp16_t* wr_d = w_d_inj + static_cast<std::size_t>(r) * (kHcTotalWidth / kQ8BlockSize);
    const int8_t* xt_qs = x_qs + static_cast<std::size_t>(t) * kHcTotalWidth;
    const float* xt_d = x_d + static_cast<std::size_t>(t) * (kHcTotalWidth / kQ8BlockSize);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t bi = 0; bi < 4U; ++bi) {
        const uint32_t blk = half_w * 128U + bi * 32U + lane;  // 0..255
        const uint32_t col = blk * 32U;
        const uint4 w0 = *reinterpret_cast<const uint4*>(wr_qs + col);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wr_qs + col + 16U);
        const uint4 x0 = *reinterpret_cast<const uint4*>(xt_qs + col);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xt_qs + col + 16U);
        int32_t si = 0;
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0.x), true, static_cast<int32_t>(x0.x), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0.y), true, static_cast<int32_t>(x0.y), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0.z), true, static_cast<int32_t>(x0.z), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0.w), true, static_cast<int32_t>(x0.w), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1.x), true, static_cast<int32_t>(x1.x), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1.y), true, static_cast<int32_t>(x1.y), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1.z), true, static_cast<int32_t>(x1.z), si, false);
        si = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1.w), true, static_cast<int32_t>(x1.w), si, false);
        const float sc = hip_detail::dev_f16_bits_to_f32(wr_d[blk].bits) * xt_d[blk];
        acc += sc * static_cast<float>(si);
    }
    acc = hip_detail::wave32_sum_f32(acc);
    if (lane == 0U) {
        s_pair[r][half_w] = acc;
    }
    __syncthreads();
    if (tid < kHcStreams) {
        out_inject[static_cast<std::size_t>(t) * kHcStreams + tid] = s_pair[tid][0] + s_pair[tid][1];
    }
#else
    (void)w_qs_inj; (void)w_d_inj; (void)x_qs; (void)x_d; (void)n_tokens; (void)out_inject;
#endif
}

template <bool EmitBf16Lo, uint32_t SplitKPlanes = 1U>
__global__ __launch_bounds__(256, 4) void k_hc_prefill_split_silu_inject(
    const float* __restrict__ down_out,
    uint32_t down_rows,
    uint32_t n_tokens,
    float* __restrict__ out_lo_f32,
    bf16_t* __restrict__ out_lo_bf16,
    float* __restrict__ out_inject) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    if (t >= n_tokens) return;
    const std::size_t plane_stride = static_cast<std::size_t>(n_tokens) * down_rows;
    const float* row = down_out + static_cast<std::size_t>(t) * down_rows;
    float acc = row[tid];
    if constexpr (SplitKPlanes == 4U) {
        acc = (acc + row[plane_stride + tid]) +
              (row[2ULL * plane_stride + tid] + row[3ULL * plane_stride + tid]);
    }
    const float v = 0.25f * acc;
    const float lo = v / (1.0f + expf(-v));
    if constexpr (EmitBf16Lo) {
        out_lo_bf16[static_cast<std::size_t>(t) * kHcLowRank + tid] =
            bf16_t{dev_f32_to_bf16_rne(lo)};
    } else {
        out_lo_f32[static_cast<std::size_t>(t) * kHcLowRank + tid] = lo;
    }
    if (out_inject != nullptr && tid < kHcStreams && down_rows >= kHcDownInjectDim) {
        out_inject[static_cast<std::size_t>(t) * kHcStreams + tid] = row[kHcLowRank + tid];
    }
#else
    (void)down_out; (void)down_rows; (void)n_tokens; (void)out_lo_f32; (void)out_lo_bf16; (void)out_inject;
#endif
}

// Fused HC_Up BF16 WMMA [8192, 256] + Sigmoid + 4-Stream Collapse (+ optional BF16 emit)
// BM=64, BE=64, 256 threads (8 waves: 4x2, WM=16, WN=32): only 1 uint4 load/thread for A & B,
// 16 VGPRs acc + 16 VGPRs mixed -> ~100 VGPRs, LDS=16 KiB -> 2 WGs/CU (16 waves/CU!), 0 scratch!
template <bool EmitOutBf16>
__global__ __launch_bounds__(256, 2) void k_wmma_bf16_hc_up_collapse_fused(
    const bf16_t* __restrict__ lo_bf16,      // [M, 256]
    const bf16_t* __restrict__ w_up_bf16,    // [4 * 2048, 256]
    const float* __restrict__ res_hc,        // [M, 4 * 2048]
    const float* __restrict__ w_norm,        // [4 * 2048]
    const float* __restrict__ inv_rms_arr,   // [M, 4]
    uint32_t M,
    float* __restrict__ out_mixed,           // [M, 2048]
    bf16_t* __restrict__ out_mixed_bf16) {   // optional [M, 2048]
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t BM = 64U;
    constexpr uint32_t BE = 64U;
    constexpr uint32_t kK = kHcLowRank;      // 256
    constexpr uint32_t kBK = 32U;

    __shared__ uint4 s_a[2][BM][4];          //  8,192 B
    __shared__ uint4 s_b[2][BE][4];          //  8,192 B (Total LDS = 16,384 B)

    const uint32_t num_pid_m = (M + BM - 1U) / BM;
    constexpr uint32_t num_pid_e = kHiddenDim / BE;  // 32
    const uint32_t pid = blockIdx.x;
    const uint32_t group_span = 8U * num_pid_e;
    const uint32_t group_id = pid / group_span;
    const uint32_t first_m = group_id * 8U;
    const uint32_t group_m = min(num_pid_m - first_m, 8U);
    const uint32_t local_pid = pid % group_span;
    const uint32_t pid_m = first_m + (local_pid % group_m);
    const uint32_t pid_e = local_pid / group_m;

    const uint32_t bm = pid_m * BM;
    const uint32_t be = pid_e * BE;
    if (bm >= M) return;

    const uint32_t tid = threadIdx.x;        // 0..255 (exact 1:1 with 64*4=256 uint4s!)
    const uint32_t wave_id = tid >> 5U;      // 0..7
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 16U;  // 0, 16, 32, 48
    const uint32_t wn = (wave_id & 1U) * 32U;   // 0, 32
    const bool full_m = (bm + BM <= M);

    const uint32_t ld_r = tid >> 2U;         // 0..63
    const uint32_t ld_u4 = tid & 3U;         // 0..3
    const uint32_t ld_sw = ld_u4 ^ ((ld_r >> 1U) & 3U);
    const uint32_t gm_ld = min(bm + ld_r, M - 1U);
    const uint32_t ra_row = wm + idx;
    const uint32_t ra_sw = (ra_row >> 1U) & 3U;
    const uint32_t rb_c0 = wn + idx;
    const uint32_t rb_c1 = wn + 16U + idx;
    const uint32_t rb_sw0 = (rb_c0 >> 1U) & 3U;
    const uint32_t rb_sw1 = (rb_c1 >> 1U) & 3U;
    const uint32_t gn0 = be + wn + idx;
    const uint32_t gn1 = gn0 + 16U;

    v8f mixed0 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f mixed1 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto load_a = [&](uint32_t k0) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(lo_bf16) +
            static_cast<std::size_t>(gm_ld) * kK + k0 + ld_u4 * 8U);
    };
    auto load_b = [&](uint32_t c_stream, uint32_t k0) noexcept -> uint4 {
        return *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(w_up_bf16) +
            static_cast<std::size_t>(c_stream * kHiddenDim + be + ld_r) * kK + k0 + ld_u4 * 8U);
    };

    // Prime c = 0, k0 = 0
    s_a[0][ld_r][ld_sw] = load_a(0U);
    s_b[0][ld_r][ld_sw] = load_b(0U, 0U);
    __syncthreads();
    uint32_t stage = 0U;

    #pragma clang loop unroll(disable)
    for (uint32_t c = 0; c < kHcStreams; ++c) {
        v8f acc0 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f acc1 = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t k0 = 0; k0 < kK; k0 += kBK) {
            const uint32_t next_k = k0 + kBK;
            uint4 pa{}, pb{};
            const bool has_next_k = (next_k < kK);
            const bool has_next_c = (!has_next_k && (c + 1U < kHcStreams));
            if (has_next_k) {
                pa = load_a(next_k);
                pb = load_b(c, next_k);
            } else if (has_next_c) {
                pa = load_a(0U);
                pb = load_b(c + 1U, 0U);
            }

            #pragma unroll
            for (uint32_t kp = 0; kp < 2U; ++kp) {
                const uint32_t u0 = kp * 2U;
                const uint32_t u1 = u0 + 1U;
                const v16s ra = __builtin_bit_cast(
                    v16s, PairU4{s_a[stage][ra_row][u0 ^ ra_sw], s_a[stage][ra_row][u1 ^ ra_sw]});
                const v16s rb0 = __builtin_bit_cast(
                    v16s, PairU4{s_b[stage][rb_c0][u0 ^ rb_sw0], s_b[stage][rb_c0][u1 ^ rb_sw0]});
                const v16s rb1 = __builtin_bit_cast(
                    v16s, PairU4{s_b[stage][rb_c1][u0 ^ rb_sw1], s_b[stage][rb_c1][u1 ^ rb_sw1]});
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra, rb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra, rb1, acc1);
            }

            if (has_next_k || has_next_c) {
                const uint32_t nxt = stage ^ 1U;
                s_a[nxt][ld_r][ld_sw] = pa;
                s_b[nxt][ld_r][ld_sw] = pb;
                stage = nxt;
                __syncthreads();
            }
        }

        const std::size_t c_off = static_cast<std::size_t>(c) * kHiddenDim;
        const float wn0 = w_norm[c_off + gn0];
        const float wn1 = w_norm[c_off + gn1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t gm = bm + wm + static_cast<uint32_t>(i * 2) + half;
            if (full_m || gm < M) {
                const float ir = inv_rms_arr[static_cast<std::size_t>(gm) * kHcStreams + c];
                const std::size_t rbase = static_cast<std::size_t>(gm) * kHcTotalWidth + c_off;
                const float x0 = (res_hc[rbase + gn0] * ir) * wn0;
                const float x1 = (res_hc[rbase + gn1] * ir) * wn1;
                const float g0 = hip_detail::dev_bf16_bits_to_f32(dev_f32_to_bf16_rne(acc0[i]));
                const float g1 = hip_detail::dev_bf16_bits_to_f32(dev_f32_to_bf16_rne(acc1[i]));
                mixed0[i] += x0 * (1.0f / (1.0f + expf(-g0)));
                mixed1[i] += x1 * (1.0f / (1.0f + expf(-g1)));
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t gm = bm + wm + static_cast<uint32_t>(i * 2) + half;
        if (full_m || gm < M) {
            const std::size_t obase = static_cast<std::size_t>(gm) * kHiddenDim;
            const float v0 = 0.25f * mixed0[i];
            const float v1 = 0.25f * mixed1[i];
            out_mixed[obase + gn0] = v0;
            out_mixed[obase + gn1] = v1;
            if constexpr (EmitOutBf16) {
                out_mixed_bf16[obase + gn0].bits = dev_f32_to_bf16_rne(v0);
                out_mixed_bf16[obase + gn1].bits = dev_f32_to_bf16_rne(v1);
            }
        }
    }
#else
    (void)lo_bf16; (void)w_up_bf16; (void)res_hc; (void)w_norm; (void)inv_rms_arr;
    (void)M; (void)out_mixed; (void)out_mixed_bf16;
#endif
}

// 128-bit float4 vectorized 4-stream collapse (fused res_hc * inv_rms * w_norm eliminates 32 MiB xn_f32 write!)
template <bool GateIsBf16, bool RecomputeNorm = false>
__global__ __launch_bounds__(256, 4) void k_hc_prefill_collapse_4stream(
    const float* __restrict__ xn_f32,
    const void* __restrict__ gate_ptr,
    uint32_t n_tokens,
    float* __restrict__ out_mixed,
    const float* __restrict__ w_norm = nullptr,
    const float* __restrict__ inv_rms_arr = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)w_norm; (void)inv_rms_arr;
    const uint32_t e4 = (blockIdx.x * 256U + threadIdx.x) * 4U;
    const uint32_t t = blockIdx.y;
    if (t >= n_tokens || e4 >= kHiddenDim) return;
    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + e4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < kHcStreams; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * kHiddenDim;
        float4 x = *reinterpret_cast<const float4*>(xn_f32 + off);
        if constexpr (RecomputeNorm) {
            const float ir = inv_rms_arr[static_cast<std::size_t>(t) * kHcStreams + c];
            const float4 w = *reinterpret_cast<const float4*>(w_norm + static_cast<std::size_t>(c) * kHiddenDim + e4);
            x.x = (x.x * ir) * w.x;
            x.y = (x.y * ir) * w.y;
            x.z = (x.z * ir) * w.z;
            x.w = (x.w * ir) * w.w;
        }
        float g0, g1, g2, g3;
        if constexpr (GateIsBf16) {
            const uint2 gb = *reinterpret_cast<const uint2*>(
                static_cast<const bf16_t*>(gate_ptr) + off);
            g0 = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(gb.x & 0xffffU));
            g1 = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(gb.x >> 16U));
            g2 = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(gb.y & 0xffffU));
            g3 = hip_detail::dev_bf16_bits_to_f32(static_cast<uint16_t>(gb.y >> 16U));
        } else {
            const float4 gf = *reinterpret_cast<const float4*>(
                static_cast<const float*>(gate_ptr) + off);
            g0 = gf.x; g1 = gf.y; g2 = gf.z; g3 = gf.w;
        }
        a0 += x.x * (1.0f / (1.0f + expf(-g0)));
        a1 += x.y * (1.0f / (1.0f + expf(-g1)));
        a2 += x.z * (1.0f / (1.0f + expf(-g2)));
        a3 += x.w * (1.0f / (1.0f + expf(-g3)));
    }
    *reinterpret_cast<float4*>(out_mixed + static_cast<std::size_t>(t) * kHiddenDim + e4) =
        make_float4(0.25f * a0, 0.25f * a1, 0.25f * a2, 0.25f * a3);
#else
    (void)xn_f32; (void)gate_ptr; (void)n_tokens; (void)out_mixed; (void)w_norm; (void)inv_rms_arr;
#endif
}

}  // namespace

hipError_t gemm_bf16_prefill_precast_x_gpu(PrefillBf16Context& ctx,
                                           const bf16_t* d_w_bf16,
                                           uint32_t N,
                                           uint32_t K,
                                           uint32_t M,
                                           float* d_out_f32,
                                           Bf16GemmBackend backend,
                                           Bf16OutRounding rounding,
                                           hipStream_t stream) noexcept {
    if (M == 0U || N == 0U) return hipSuccess;
    if (!ctx.is_initialized() || !d_w_bf16 || !d_out_f32 || M > ctx.max_tokens() ||
        K > PrefillBf16Context::kMaxScratchK || N > PrefillBf16Context::kMaxScratchN) {
        return hipErrorInvalidValue;
    }
    Bf16GemmBackend chosen = (backend == Bf16GemmBackend::kAutoBest)
                                 ? ctx.impl()->pick_backend(M, N, K, true)
                                 : backend;
    if (chosen == Bf16GemmBackend::kHipBlasLt &&
        rounding == Bf16OutRounding::kMatchLlamaBf16Hpa) {
        const hipError_t lt_err = gemm_bf16_prefill_bf16io_gpu(
            ctx, d_w_bf16, N, K, ctx.tmp_x_bf16(), M, ctx.tmp_y_bf16(),
            Bf16GemmBackend::kHipBlasLt, stream);
        if (lt_err == hipSuccess) {
            return cast_bf16_to_f32_gpu(
                ctx.tmp_y_bf16(), d_out_f32, static_cast<std::size_t>(M) * N, stream);
        }
        chosen = Bf16GemmBackend::kCustomWmma128;
    } else if (chosen == Bf16GemmBackend::kHipBlasLt) {
        chosen = Bf16GemmBackend::kCustomWmma128;
    }
    if (rounding == Bf16OutRounding::kMatchLlamaBf16Hpa) {
        return launch_custom_wmma_bf16<false, false, true>(
            chosen, ctx.tmp_x_bf16(), d_w_bf16, d_out_f32, M, N, K, stream);
    }
    return launch_custom_wmma_bf16<false, false, false>(
        chosen, ctx.tmp_x_bf16(), d_w_bf16, d_out_f32, M, N, K, stream);
}

hipError_t hc_mix_prefill_gpu(PrefillBf16Context& bf16_ctx,
                              const float* d_res_hc,
                              uint32_t n_tokens,
                              const HcMixWeightsGpu& weights,
                              HcMixWorkspaceGpu& hc_ws,
                              float* d_gate_scratch,
                              float* d_out_mixed,
                              float* d_out_inject,
                              float eps,
                              Bf16GemmBackend bf16_backend,
                              Bf16OutRounding bf16_rounding,
                              Q8ScaleMode q8_scale_mode,
                              hipStream_t stream,
                              const float* d_combine_block_out,
                              const float* d_combine_inject,
                              float* d_res_hc_inout,
                              bf16_t* d_out_mixed_bf16) noexcept {
    if (n_tokens == 0U) return hipSuccess;
    const bool do_fused_combine =
        (d_combine_block_out != nullptr && d_combine_inject != nullptr && d_res_hc_inout != nullptr);
    if (n_tokens <= 8U) {
        if (do_fused_combine) {
            XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
                d_res_hc, d_combine_block_out, d_combine_inject, n_tokens, d_res_hc_inout, stream));
        }
        XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(do_fused_combine ? d_res_hc_inout : d_res_hc,
                                n_tokens, weights, hc_ws, d_out_mixed, d_out_inject,
                                eps, HcPrecisionMode::kAutoLlamaCpp, stream));
        if (d_out_mixed_bf16 != nullptr) {
            return cast_f32_to_bf16_gpu(
                d_out_mixed, d_out_mixed_bf16, static_cast<std::size_t>(n_tokens) * kHiddenDim, stream);
        }
        return hipSuccess;
    }
    if (!d_res_hc || !weights.w_norm_f32 || !d_gate_scratch || !d_out_mixed ||
        hc_ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }

    const bool fast_bf16_up =
        (!weights.up_is_q8 && bf16_rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
         n_tokens <= bf16_ctx.max_tokens());
    const bool skip_xn_write = (!weights.down_is_bf16 && fast_bf16_up);
    // 1. 4-stream grouped RMSNorm [n_tokens, 8192] (+ fused Q8 quantization when down is Q8_0S!)
    //    When !down_is_bf16 && fast_bf16_up, skip 32 MiB xn_f32 write (store 16 KiB inv_rms in hc_ws.d_xn_f32)!
    if (!weights.down_is_bf16) {
        if (skip_xn_write) {
            if (do_fused_combine) {
                const bool inplace_combine = (d_res_hc == d_res_hc_inout);
                if (inplace_combine) {
                    if (q8_scale_mode == Q8ScaleMode::kRoundScaleFp16) {
                        k_hc_prefill_norm_f32<true, true, false, true, true><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                            nullptr, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32,
                            d_combine_block_out, d_combine_inject, d_res_hc_inout);
                    } else {
                        k_hc_prefill_norm_f32<true, false, false, true, true><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                            nullptr, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32,
                            d_combine_block_out, d_combine_inject, d_res_hc_inout);
                    }
                } else if (q8_scale_mode == Q8ScaleMode::kRoundScaleFp16) {
                    k_hc_prefill_norm_f32<true, true, false, true, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                        d_res_hc, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32,
                        d_combine_block_out, d_combine_inject, d_res_hc_inout);
                } else {
                    k_hc_prefill_norm_f32<true, false, false, true, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                        d_res_hc, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32,
                        d_combine_block_out, d_combine_inject, d_res_hc_inout);
                }
            } else if (q8_scale_mode == Q8ScaleMode::kRoundScaleFp16) {
                k_hc_prefill_norm_f32<true, true, false, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                    d_res_hc, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32);
            } else {
                k_hc_prefill_norm_f32<true, false, false, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                    d_res_hc, weights.w_norm_f32, eps, nullptr, hc_ws.d_xn_q8, hc_ws.d_xn_d, hc_ws.d_xn_f32);
            }
        } else {
            if (do_fused_combine) {
                XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
                    d_res_hc, d_combine_block_out, d_combine_inject, n_tokens, d_res_hc_inout, stream));
            }
            const float* r_in = do_fused_combine ? d_res_hc_inout : d_res_hc;
            if (q8_scale_mode == Q8ScaleMode::kRoundScaleFp16) {
                k_hc_prefill_norm_f32<true, true, true, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                    r_in, weights.w_norm_f32, eps, hc_ws.d_xn_f32, hc_ws.d_xn_q8, hc_ws.d_xn_d);
            } else {
                k_hc_prefill_norm_f32<true, false, true, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
                    r_in, weights.w_norm_f32, eps, hc_ws.d_xn_f32, hc_ws.d_xn_q8, hc_ws.d_xn_d);
            }
        }
    } else {
        if (do_fused_combine) {
            XCAL_HIP_RETURN_IF_ERR(hc_combine_gpu(
                d_res_hc, d_combine_block_out, d_combine_inject, n_tokens, d_res_hc_inout, stream));
        }
        const float* r_in = do_fused_combine ? d_res_hc_inout : d_res_hc;
        k_hc_prefill_norm_f32<false, true, true, false><<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
            r_in, weights.w_norm_f32, eps, hc_ws.d_xn_f32, nullptr, nullptr);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // 2. Stage A: w_down_inject [down_rows, 8192] @ xn^T -> d_gate_scratch [n_tokens, split_down_rows]
    //    Split Q8_0S [260, 8192] -> exact [256, 8192] (2 BN=128 tiles, 0 dead compute!) + fast 4-row inject!
    uint32_t down_rows = weights.has_inject ? kHcDownInjectDim : kHcLowRank;
    float* split_inj_ptr = weights.has_inject ? d_out_inject : nullptr;
    bool down_used_splitk4 = false;
    if (weights.down_is_bf16) {
        XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_gpu(
            bf16_ctx, weights.w_down_inject_bf16, down_rows, kHcTotalWidth,
            hc_ws.d_xn_f32, n_tokens, d_gate_scratch, bf16_backend, bf16_rounding, stream));
    } else if (weights.has_inject && d_out_inject != nullptr && weights.w_down_inject_q8.rows >= kHcDownInjectDim) {
        Q8_0SView w_lo = weights.w_down_inject_q8;
        w_lo.rows = kHcLowRank;
        // Planar SplitK=4 fills all 60 CUs (256 WGs vs 64 WGs -> ~1.7x faster, 0 atomicAdd, 100% deterministic!)
        const bool use_sk4 = (n_tokens >= 1024U && (w_lo.cols % 512U) == 0U);
        XCAL_HIP_RETURN_IF_ERR(gemm_q8s_wmma_prequant_prefill_gpu(
            w_lo, hc_ws.d_xn_q8, hc_ws.d_xn_d, n_tokens, d_gate_scratch, use_sk4 ? 104 : -1, stream));
        down_used_splitk4 = use_sk4;
        const int8_t* w_inj_qs = weights.w_down_inject_q8.qs_plane +
                                 static_cast<std::size_t>(kHcLowRank) * kHcTotalWidth;
        const fp16_t* w_inj_d = weights.w_down_inject_q8.d_plane +
                                static_cast<std::size_t>(kHcLowRank) * (kHcTotalWidth / kQ8BlockSize);
        k_hc_prefill_inject4_q8<<<dim3(n_tokens), dim3(256), 0, stream>>>(
            w_inj_qs, w_inj_d, hc_ws.d_xn_q8, hc_ws.d_xn_d, n_tokens, d_out_inject);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        down_rows = kHcLowRank;
        split_inj_ptr = nullptr;
    } else {
        XCAL_HIP_RETURN_IF_ERR(gemm_q8s_wmma_prequant_prefill_gpu(
            weights.w_down_inject_q8, hc_ws.d_xn_q8, hc_ws.d_xn_d,
            n_tokens, d_gate_scratch, -1, stream));
    }

    // 3. Stage B: Fused w_up [8192, 256] @ lo^T + Sigmoid + 4-Stream Collapse (+ optional BF16 emit)!
    if (fast_bf16_up) {
        if (skip_xn_write && (bf16_backend == Bf16GemmBackend::kAutoBest ||
                              bf16_backend == Bf16GemmBackend::kCustomWmma64)) {
            // Write lo_bf16 into tmp_y_bf16 so d_out_mixed_bf16 can safely alias tmp_x_bf16!
            bf16_t* d_lo_bf16 = bf16_ctx.tmp_y_bf16();
            if (down_used_splitk4) {
                k_hc_prefill_split_silu_inject<true, 4U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
                    d_gate_scratch, down_rows, n_tokens, nullptr, d_lo_bf16, split_inj_ptr);
            } else {
                k_hc_prefill_split_silu_inject<true, 1U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
                    d_gate_scratch, down_rows, n_tokens, nullptr, d_lo_bf16, split_inj_ptr);
            }
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

            const uint32_t grid_fused = ((n_tokens + 63U) / 64U) * (kHiddenDim / 64U);
            const float* res_src = do_fused_combine ? d_res_hc_inout : d_res_hc;
            if (d_out_mixed_bf16 != nullptr) {
                k_wmma_bf16_hc_up_collapse_fused<true><<<dim3(grid_fused), dim3(256), 0, stream>>>(
                    d_lo_bf16, weights.w_up_bf16, res_src, weights.w_norm_f32, hc_ws.d_xn_f32,
                    n_tokens, d_out_mixed, d_out_mixed_bf16);
            } else {
                k_wmma_bf16_hc_up_collapse_fused<false><<<dim3(grid_fused), dim3(256), 0, stream>>>(
                    d_lo_bf16, weights.w_up_bf16, res_src, weights.w_norm_f32, hc_ws.d_xn_f32,
                    n_tokens, d_out_mixed, nullptr);
            }
            return hipGetLastError();
        }
        if (down_used_splitk4) {
            k_hc_prefill_split_silu_inject<true, 4U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
                d_gate_scratch, down_rows, n_tokens, nullptr, bf16_ctx.tmp_x_bf16(), split_inj_ptr);
        } else {
            k_hc_prefill_split_silu_inject<true, 1U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
                d_gate_scratch, down_rows, n_tokens, nullptr, bf16_ctx.tmp_x_bf16(), split_inj_ptr);
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        const Bf16GemmBackend up_be =
            (bf16_backend == Bf16GemmBackend::kAutoBest)
                ? Bf16GemmBackend::kCustomWmma64
                : bf16_backend;
        XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_bf16io_gpu(
            bf16_ctx, weights.w_up_bf16, kHcTotalWidth, kHcLowRank,
            bf16_ctx.tmp_x_bf16(), n_tokens, bf16_ctx.tmp_y_bf16(), up_be, stream));

        if (skip_xn_write) {
            k_hc_prefill_collapse_4stream<true, true><<<dim3(kHiddenDim / 1024U, n_tokens), dim3(256), 0, stream>>>(
                do_fused_combine ? d_res_hc_inout : d_res_hc,
                bf16_ctx.tmp_y_bf16(), n_tokens, d_out_mixed, weights.w_norm_f32, hc_ws.d_xn_f32);
        } else {
            k_hc_prefill_collapse_4stream<true, false><<<dim3(kHiddenDim / 1024U, n_tokens), dim3(256), 0, stream>>>(
                hc_ws.d_xn_f32, bf16_ctx.tmp_y_bf16(), n_tokens, d_out_mixed);
        }
        if (d_out_mixed_bf16 != nullptr) {
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            return cast_f32_to_bf16_gpu(
                d_out_mixed, d_out_mixed_bf16, static_cast<std::size_t>(n_tokens) * kHiddenDim, stream);
        }
        return hipGetLastError();
    }

    if (down_used_splitk4) {
        k_hc_prefill_split_silu_inject<false, 4U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
            d_gate_scratch, down_rows, n_tokens, hc_ws.d_lo_f32, nullptr, split_inj_ptr);
    } else {
        k_hc_prefill_split_silu_inject<false, 1U><<<dim3(n_tokens), dim3(256), 0, stream>>>(
            d_gate_scratch, down_rows, n_tokens, hc_ws.d_lo_f32, nullptr, split_inj_ptr);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (!weights.up_is_q8) {
        XCAL_HIP_RETURN_IF_ERR(gemm_bf16_prefill_gpu(
            bf16_ctx, weights.w_up_bf16, kHcTotalWidth, kHcLowRank,
            hc_ws.d_lo_f32, n_tokens, d_gate_scratch, bf16_backend, bf16_rounding, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(gemm_q8s_wmma_prefill_gpu(
            weights.w_up_q8, hc_ws.d_lo_f32, hc_ws.d_lo_q8, hc_ws.d_lo_d,
            n_tokens, d_gate_scratch, -1, q8_scale_mode, stream));
    }

    k_hc_prefill_collapse_4stream<false><<<dim3(kHiddenDim / 1024U, n_tokens), dim3(256), 0, stream>>>(
        hc_ws.d_xn_f32, d_gate_scratch, n_tokens, d_out_mixed);
    if (d_out_mixed_bf16 != nullptr) {
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        return cast_f32_to_bf16_gpu(
            d_out_mixed, d_out_mixed_bf16, static_cast<std::size_t>(n_tokens) * kHiddenDim, stream);
    }
    return hipGetLastError();
}

}  // namespace xcal
