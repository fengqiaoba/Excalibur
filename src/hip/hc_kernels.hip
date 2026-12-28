#include "xcal/hip_ops.hpp"
#include "src/hip/hip_utils.hpp"

namespace xcal {

bool HcMixWorkspaceGpu::bind(void* dev_buf, std::size_t buf_bytes, uint32_t max_tok) noexcept {
    if (dev_buf == nullptr || max_tok == 0 || buf_bytes < required_bytes(max_tok)) {
        return false;
    }
    auto* cur = static_cast<uint8_t*>(dev_buf);
    const std::size_t t = max_tok;

    auto carve = [&](std::size_t nbytes) noexcept -> void* {
        void* p = cur;
        cur += align_up(nbytes, 128);
        return p;
    };

    d_xn_f32 = static_cast<float*>(carve(t * kHcTotalWidth * sizeof(float)));
    d_xn_f16 = static_cast<fp16_t*>(carve(t * kHcTotalWidth * sizeof(fp16_t)));
    d_xn_q8 = static_cast<int8_t*>(carve(t * kHcTotalWidth * sizeof(int8_t)));
    d_xn_d = static_cast<float*>(carve(t * (kHcTotalWidth / kQ8BlockSize) * sizeof(float)));
    d_lo_f32 = static_cast<float*>(carve(t * kHcLowRank * sizeof(float)));
    d_lo_q8 = static_cast<int8_t*>(carve(t * kHcLowRank * sizeof(int8_t)));
    d_lo_d = static_cast<float*>(carve(t * (kHcLowRank / kQ8BlockSize) * sizeof(float)));
    max_tokens = max_tok;
    return true;
}

namespace {

using namespace hip_detail;

// ----------------------------------------------------------------------------
// 1. Reusable Grouped / Row-wise RMSNorm Kernel (F32 or BF16 gamma)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_f32,
    const bf16_t* __restrict__ w_bf16,
    uint32_t dim,
    float eps,
    float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_sq[8];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* xr = x + static_cast<std::size_t>(row) * dim;
    float* yr = out + static_cast<std::size_t>(row) * dim;

    float sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256U) {
        const float v = xr[i];
        sq += v * v;
    }
    sq = wave32_sum_f32(sq);
    if (lane == 0U) {
        s_wave_sq[wave_id] = sq;
    }
    __syncthreads();

    float total_sq = (tid < 8U) ? s_wave_sq[tid] : 0.0f;
    if (wave_id == 0U) {
        total_sq = subwave_sum_f32<8>(total_sq);
        if (lane == 0U) {
            s_wave_sq[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_wave_sq[0];

    if (w_f32 != nullptr) {
        for (uint32_t i = tid; i < dim; i += 256U) {
            yr[i] = (xr[i] * inv_rms) * w_f32[i];
        }
    } else if (w_bf16 != nullptr) {
        for (uint32_t i = tid; i < dim; i += 256U) {
            yr[i] = (xr[i] * inv_rms) * dev_bf16_bits_to_f32(w_bf16[i].bits);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256U) {
            yr[i] = xr[i] * inv_rms;
        }
    }
#else
    (void)x; (void)w_f32; (void)w_bf16; (void)dim; (void)eps; (void)out;
#endif
}

// ----------------------------------------------------------------------------
// 2. HC Stage 0: Per-Stream RMSNorm_2048 * w_norm + Fused F16 / Q8 Cast
//    Grid: (kHcStreams=4, n_tokens), Block: 256 threads (8 floats / thread).
//    4 adjacent threads cover 1 exact 32-element Q8 block inside a single Wave32!
// ----------------------------------------------------------------------------
template <bool EmitF16, bool EmitQ8>
__global__ __launch_bounds__(256, 4) void k_hc_norm_prep(
    const float* __restrict__ res_hc,     // [n_tokens, 8192]
    const float* __restrict__ w_norm,     // [8192] = [4, 2048]
    float eps,
    float* __restrict__ out_xn_f32,       // [n_tokens, 8192]
    fp16_t* __restrict__ out_xn_f16,      // [n_tokens, 8192] (when EmitF16)
    int8_t* __restrict__ out_xn_q8,       // [n_tokens, 8192] (when EmitQ8)
    float* __restrict__ out_xn_d) {       // [n_tokens, 256]  (when EmitQ8)
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_sq[8];

    const uint32_t c = blockIdx.x;        // 0..3
    const uint32_t t = blockIdx.y;        // 0..n_tokens-1
    const uint32_t tid = threadIdx.x;     // 0..255
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim;
    const uint32_t e0 = tid * 8U;

    const float4 x0 = *reinterpret_cast<const float4*>(res_hc + base + e0);
    const float4 x1 = *reinterpret_cast<const float4*>(res_hc + base + e0 + 4U);
    const float4 g0 = *reinterpret_cast<const float4*>(w_norm + c * kHiddenDim + e0);
    const float4 g1 = *reinterpret_cast<const float4*>(w_norm + c * kHiddenDim + e0 + 4U);

    float sq = (x0.x * x0.x + x0.y * x0.y) + (x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y) + (x1.z * x1.z + x1.w * x1.w);
    sq = wave32_sum_f32(sq);
    if (lane == 0U) {
        s_wave_sq[wave_id] = sq;
    }
    __syncthreads();

    float total_sq = (tid < 8U) ? s_wave_sq[tid] : 0.0f;
    if (wave_id == 0U) {
        total_sq = subwave_sum_f32<8>(total_sq);
        if (lane == 0U) {
            s_wave_sq[0] = rsqrtf(total_sq * (1.0f / static_cast<float>(kHiddenDim)) + eps);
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

    *reinterpret_cast<float4*>(out_xn_f32 + base + e0) =
        make_float4(yn[0], yn[1], yn[2], yn[3]);
    *reinterpret_cast<float4*>(out_xn_f32 + base + e0 + 4U) =
        make_float4(yn[4], yn[5], yn[6], yn[7]);

    if constexpr (EmitF16) {
        uint4 h_pack;
        h_pack.x = static_cast<uint32_t>(dev_f32_to_f16_bits(yn[0])) |
                   (static_cast<uint32_t>(dev_f32_to_f16_bits(yn[1])) << 16U);
        h_pack.y = static_cast<uint32_t>(dev_f32_to_f16_bits(yn[2])) |
                   (static_cast<uint32_t>(dev_f32_to_f16_bits(yn[3])) << 16U);
        h_pack.z = static_cast<uint32_t>(dev_f32_to_f16_bits(yn[4])) |
                   (static_cast<uint32_t>(dev_f32_to_f16_bits(yn[5])) << 16U);
        h_pack.w = static_cast<uint32_t>(dev_f32_to_f16_bits(yn[6])) |
                   (static_cast<uint32_t>(dev_f32_to_f16_bits(yn[7])) << 16U);
        *reinterpret_cast<uint4*>(out_xn_f16 + base + e0) = h_pack;
    }

    if constexpr (EmitQ8) {
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(yn[k]));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

        const float d = amax / 127.0f;
        if ((tid & 3U) == 0U) {
            out_xn_d[t * (kHcTotalWidth / kQ8BlockSize) + c * 64U + (tid >> 2U)] =
                dev_round_via_f16(d);
        }
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t q_lo = 0;
        uint32_t q_hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int32_t q0 = static_cast<int32_t>(rintf(yn[k] * id));
            int32_t q1 = static_cast<int32_t>(rintf(yn[k + 4] * id));
            q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
            q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
            q_lo |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (k * 8));
            q_hi |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (k * 8));
        }
        *reinterpret_cast<uint2*>(out_xn_q8 + base + e0) = make_uint2(q_lo, q_hi);
    }
#else
    (void)res_hc; (void)w_norm; (void)eps;
    (void)out_xn_f32; (void)out_xn_f16; (void)out_xn_q8; (void)out_xn_d;
#endif
}

// ----------------------------------------------------------------------------
// 3. HC Stage A: w_down_inject [260 or 256, 8192] -> lo [256] (SiLU*0.25) & inject [4]
//    Grid: (rows, n_tokens), Block: 128 threads (4 Waves; 16 cols/thread * 4 steps = 8192)
// ----------------------------------------------------------------------------
template <bool DownIsBf16, bool UseF16Src>
__global__ __launch_bounds__(128, 4) void k_hc_down_inject(
    const int8_t* __restrict__ w_qs,
    const fp16_t* __restrict__ w_d,
    const bf16_t* __restrict__ w_bf16,
    const float* __restrict__ xn_f32,
    const fp16_t* __restrict__ xn_f16,
    const int8_t* __restrict__ xn_q8,
    const float* __restrict__ xn_d,
    float* __restrict__ out_lo_f32,
    float* __restrict__ out_inject_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_sum[4];

    const uint32_t r = blockIdx.x;    // 0..259 (or 0..255)
    const uint32_t t = blockIdx.y;    // 0..n_tokens-1
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t w_off = static_cast<std::size_t>(r) * kHcTotalWidth;
    const std::size_t x_off = static_cast<std::size_t>(t) * kHcTotalWidth;
    float acc = 0.0f;

    if constexpr (DownIsBf16) {
        const bf16_t* wr = w_bf16 + w_off;
        #pragma unroll
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 8U) {
            const uint32_t col = k0 + tid * 8U;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + col);
            float wf[8];
            unpack_bf16x8(wv, wf);
            if constexpr (UseF16Src) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xn_f16 + x_off + col);
                float xf[8];
                unpack_f16x8(xv, xf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc += wf[i] * xf[i];
                }
            } else {
                const float4 x0 = *reinterpret_cast<const float4*>(xn_f32 + x_off + col);
                const float4 x1 = *reinterpret_cast<const float4*>(xn_f32 + x_off + col + 4U);
                acc += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w +
                       wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
            }
        }
    } else if constexpr (UseF16Src) {
        // Exact qwen4exp.cpp T <= 8 rule: Q8_0S weight * F16 activation accumulated in FP32
        const int8_t* wr_qs = w_qs + w_off;
        const fp16_t* wr_d = w_d + static_cast<std::size_t>(r) * (kHcTotalWidth / kQ8BlockSize);
        const fp16_t* xt_f16 = xn_f16 + x_off;

        #pragma unroll
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 16U) {
            const uint32_t col = k0 + tid * 16U;
            const uint32_t blk = col >> 5U;
            const uint4 wq = *reinterpret_cast<const uint4*>(wr_qs + col);
            const uint4 xh0 = *reinterpret_cast<const uint4*>(xt_f16 + col);
            const uint4 xh1 = *reinterpret_cast<const uint4*>(xt_f16 + col + 8U);

            float xf0[8], xf1[8];
            unpack_f16x8(xh0, xf0);
            unpack_f16x8(xh1, xf1);

            const auto* wb = reinterpret_cast<const int8_t*>(&wq);
            float sub = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sub += static_cast<float>(wb[i]) * xf0[i];
                sub += static_cast<float>(wb[i + 8]) * xf1[i];
            }
            // Combine both 16-element halves of the 32-element Q8_0 block before scaling by w_d
            sub += __shfl_xor(sub, 1, 32);
            if ((lane & 1U) == 0U) {
                acc += dev_f16_bits_to_f32(wr_d[blk].bits) * sub;
            }
        }
    } else {
        // T > 8 rule: Q8_0S weight * Q8_1 activation via __builtin_amdgcn_sdot4
        const int8_t* wr_qs = w_qs + w_off;
        const fp16_t* wr_d = w_d + static_cast<std::size_t>(r) * (kHcTotalWidth / kQ8BlockSize);
        const int8_t* xt_q8 = xn_q8 + x_off;
        const float* xt_d = xn_d + static_cast<std::size_t>(t) * (kHcTotalWidth / kQ8BlockSize);

        #pragma unroll
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 16U) {
            const uint32_t col = k0 + tid * 16U;
            const uint32_t blk = col >> 5U;
            const uint4 wq = *reinterpret_cast<const uint4*>(wr_qs + col);
            const uint4 xq = *reinterpret_cast<const uint4*>(xt_q8 + col);
            int32_t sumi = sdot16_i8_u4(wq, xq);
            sumi += __shfl_xor(sumi, 1, 32);
            if ((lane & 1U) == 0U) {
                const float scale = dev_f16_bits_to_f32(wr_d[blk].bits) * xt_d[blk];
                acc += scale * static_cast<float>(sumi);
            }
        }
    }

    acc = wave32_sum_f32(acc);
    if (lane == 0U) {
        s_wave_sum[wave_id] = acc;
    }
    __syncthreads();

    if (tid < 4U) {
        float total = s_wave_sum[tid];
        total = subwave_sum_f32<4>(total);
        if (tid == 0U) {
            if (r < kHcLowRank) {
                out_lo_f32[t * kHcLowRank + r] = dev_silu(0.25f * total);
            } else if (out_inject_f32 != nullptr) {
                out_inject_f32[t * kHcStreams + (r - kHcLowRank)] = total;
            }
        }
    }
#else
    (void)w_qs; (void)w_d; (void)w_bf16;
    (void)xn_f32; (void)xn_f16; (void)xn_q8; (void)xn_d;
    (void)out_lo_f32; (void)out_inject_f32;
#endif
}

// Multi-token Stage A: loads w_down_inject ONCE for all NTok in [2..5] (4x less DRAM bandwidth!)
template <bool DownIsBf16, bool UseF16Src, int NTok>
__global__ __launch_bounds__(128, 4) void k_hc_down_inject_mt(
    const int8_t* __restrict__ w_qs,
    const fp16_t* __restrict__ w_d,
    const bf16_t* __restrict__ w_bf16,
    const float* __restrict__ xn_f32,
    const fp16_t* __restrict__ xn_f16,
    const int8_t* __restrict__ xn_q8,
    const float* __restrict__ xn_d,
    float* __restrict__ out_lo_f32,
    float* __restrict__ out_inject_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 2 && NTok <= 5);
    __shared__ float s_wave_sum[NTok][4];

    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t w_off = static_cast<std::size_t>(r) * kHcTotalWidth;
    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (DownIsBf16) {
        const bf16_t* wr = w_bf16 + w_off;
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 8U) {
            const uint32_t col = k0 + tid * 8U;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + col);
            float wf[8];
            unpack_bf16x8(wv, wf);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const std::size_t x_off = static_cast<std::size_t>(t) * kHcTotalWidth + col;
                if constexpr (UseF16Src) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xn_f16 + x_off);
                    float xf[8];
                    unpack_f16x8(xv, xf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t] += wf[i] * xf[i];
                    }
                } else {
                    const float4 x0 = *reinterpret_cast<const float4*>(xn_f32 + x_off);
                    const float4 x1 = *reinterpret_cast<const float4*>(xn_f32 + x_off + 4U);
                    acc[t] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w +
                              wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
                }
            }
        }
    } else if constexpr (UseF16Src) {
        const int8_t* wr_qs = w_qs + w_off;
        const fp16_t* wr_d = w_d + static_cast<std::size_t>(r) * (kHcTotalWidth / kQ8BlockSize);
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 16U) {
            const uint32_t col = k0 + tid * 16U;
            const uint32_t blk = col >> 5U;
            const uint4 wq = *reinterpret_cast<const uint4*>(wr_qs + col);
            const float wd = dev_f16_bits_to_f32(wr_d[blk].bits);
            const auto* wb = reinterpret_cast<const int8_t*>(&wq);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const fp16_t* xt_f16 = xn_f16 + static_cast<std::size_t>(t) * kHcTotalWidth + col;
                const uint4 xh0 = *reinterpret_cast<const uint4*>(xt_f16);
                const uint4 xh1 = *reinterpret_cast<const uint4*>(xt_f16 + 8U);
                float xf0[8], xf1[8];
                unpack_f16x8(xh0, xf0);
                unpack_f16x8(xh1, xf1);
                float sub = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sub += static_cast<float>(wb[i]) * xf0[i];
                    sub += static_cast<float>(wb[i + 8]) * xf1[i];
                }
                sub += __shfl_xor(sub, 1, 32);
                if ((lane & 1U) == 0U) {
                    acc[t] += wd * sub;
                }
            }
        }
    } else {
        const int8_t* wr_qs = w_qs + w_off;
        const fp16_t* wr_d = w_d + static_cast<std::size_t>(r) * (kHcTotalWidth / kQ8BlockSize);
        for (uint32_t k0 = 0; k0 < kHcTotalWidth; k0 += 128U * 16U) {
            const uint32_t col = k0 + tid * 16U;
            const uint32_t blk = col >> 5U;
            const uint4 wq = *reinterpret_cast<const uint4*>(wr_qs + col);
            const float wd = dev_f16_bits_to_f32(wr_d[blk].bits);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const uint4 xq = *reinterpret_cast<const uint4*>(
                    xn_q8 + static_cast<std::size_t>(t) * kHcTotalWidth + col);
                int32_t sumi = sdot16_i8_u4(wq, xq);
                sumi += __shfl_xor(sumi, 1, 32);
                if ((lane & 1U) == 0U) {
                    const float xd = xn_d[static_cast<std::size_t>(t) * (kHcTotalWidth / kQ8BlockSize) + blk];
                    acc[t] += (wd * xd) * static_cast<float>(sumi);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float wsum = wave32_sum_f32(acc[t]);
        if (lane == 0U) {
            s_wave_sum[t][wave_id] = wsum;
        }
    }
    __syncthreads();

    if (tid < 4U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            float total = s_wave_sum[t][tid];
            total = subwave_sum_f32<4>(total);
            if (tid == 0U) {
                if (r < kHcLowRank) {
                    out_lo_f32[static_cast<std::size_t>(t) * kHcLowRank + r] = dev_silu(0.25f * total);
                } else if (out_inject_f32 != nullptr) {
                    out_inject_f32[static_cast<std::size_t>(t) * kHcStreams + (r - kHcLowRank)] = total;
                }
            }
        }
    }
#else
    (void)w_qs; (void)w_d; (void)w_bf16;
    (void)xn_f32; (void)xn_f16; (void)xn_q8; (void)xn_d;
    (void)out_lo_f32; (void)out_inject_f32;
#endif
}

// ----------------------------------------------------------------------------
// 4. HC Stage B (k_hc_mix_fused): Fused w_up [8192, 256] @ lo + 4-Stream Gate Collapse
//    Never materializes gate[8192, T] to global VRAM!
//    Grid: (2048 / 8 = 256, n_tokens), Block: 256 threads (8 Waves = 8 coords `e` per WG).
//    Each Wave32 loads 1 uint4 (8 BF16 = 256/32) per stream c=0..3!
// ----------------------------------------------------------------------------
template <bool UpIsQ8, bool UseF32Lo>
__global__ __launch_bounds__(256, 4) void k_hc_mix_fused(
    const bf16_t* __restrict__ w_up_bf16,
    const int8_t* __restrict__ w_up_qs,
    const fp16_t* __restrict__ w_up_d,
    const float* __restrict__ lo_f32,
    const int8_t* __restrict__ lo_q8,
    const float* __restrict__ lo_d,
    const float* __restrict__ xn_f32,
    float* __restrict__ out_mixed) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_lo_f32[kHcLowRank];
    __shared__ int8_t s_lo_q8[kHcLowRank];
    __shared__ float s_lo_d[kHcLowRank / kQ8BlockSize];

    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U; // 0..7
    const uint32_t lane = tid & 31U;    // 0..31
    const uint32_t e = blockIdx.x * 8U + wave_id;

    if constexpr (!UpIsQ8 || UseF32Lo) {
        s_lo_f32[tid] = lo_f32[t * kHcLowRank + tid];
    } else {
        s_lo_q8[tid] = lo_q8[t * kHcLowRank + tid];
        if (tid < (kHcLowRank / kQ8BlockSize)) {
            s_lo_d[tid] = lo_d[t * (kHcLowRank / kQ8BlockSize) + tid];
        }
    }
    __syncthreads();

    const uint32_t col = lane * 8U;
    float gate[kHcStreams];

    if constexpr (!UpIsQ8) {
        float lf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lf[i] = s_lo_f32[col + i];
        }
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            const uint4 wv = *reinterpret_cast<const uint4*>(
                w_up_bf16 + static_cast<std::size_t>(row) * kHcLowRank + col);
            float wf[8];
            unpack_bf16x8(wv, wf);
            float p = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                p += wf[i] * lf[i];
            }
            gate[c] = wave32_sum_f32(p);
        }
    } else if constexpr (UseF32Lo) {
        // Exact qwen4exp.cpp T <= 8 rule for output_hc_up (Q8_0S * F32 lo)
        float lf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lf[i] = s_lo_f32[col + i];
        }
        const uint32_t blk = lane >> 2U; // 4 lanes * 8 elems = 32-elem Q8 block
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            const uint2 wq = *reinterpret_cast<const uint2*>(
                w_up_qs + static_cast<std::size_t>(row) * kHcLowRank + col);
            const auto* wb = reinterpret_cast<const int8_t*>(&wq);
            float sub = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sub += static_cast<float>(wb[i]) * lf[i];
            }
            sub = subwave_sum_f32<4>(sub);
            float blk_prod = 0.0f;
            if ((lane & 3U) == 0U) {
                const fp16_t wd = w_up_d[static_cast<std::size_t>(row) * 8U + blk];
                blk_prod = dev_f16_bits_to_f32(wd.bits) * sub;
            }
            gate[c] = wave32_sum_f32(blk_prod);
        }
    } else {
        // T > 8 rule for output_hc_up (Q8_0S * Q8_1 lo via sdot4)
        const uint2 xq = *reinterpret_cast<const uint2*>(s_lo_q8 + col);
        const uint32_t blk = lane >> 2U;
        const float xd = s_lo_d[blk];
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            const uint2 wq = *reinterpret_cast<const uint2*>(
                w_up_qs + static_cast<std::size_t>(row) * kHcLowRank + col);
            int32_t sumi = sdot8_i8_u2(wq, xq);
            sumi += __shfl_xor(sumi, 2, 32);
            sumi += __shfl_xor(sumi, 1, 32);
            float blk_prod = 0.0f;
            if ((lane & 3U) == 0U) {
                const fp16_t wd = w_up_d[static_cast<std::size_t>(row) * 8U + blk];
                blk_prod = (dev_f16_bits_to_f32(wd.bits) * xd) * static_cast<float>(sumi);
            }
            gate[c] = wave32_sum_f32(blk_prod);
        }
    }

    if (lane == 0U) {
        const float* xnt = xn_f32 + static_cast<std::size_t>(t) * kHcTotalWidth + e;
        float mixed = 0.0f;
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            mixed += xnt[c * kHiddenDim] * dev_sigmoid(gate[c]);
        }
        out_mixed[static_cast<std::size_t>(t) * kHiddenDim + e] = 0.25f * mixed;
    }
#else
    (void)w_up_bf16; (void)w_up_qs; (void)w_up_d;
    (void)lo_f32; (void)lo_q8; (void)lo_d;
    (void)xn_f32; (void)out_mixed;
#endif
}

// Multi-token Stage B: loads w_up ONCE for all NTok in [2..5] (4x less DRAM bandwidth!)
template <bool UpIsQ8, bool UseF32Lo, int NTok>
__global__ __launch_bounds__(256, 4) void k_hc_mix_fused_mt(
    const bf16_t* __restrict__ w_up_bf16,
    const int8_t* __restrict__ w_up_qs,
    const fp16_t* __restrict__ w_up_d,
    const float* __restrict__ lo_f32,
    const int8_t* __restrict__ lo_q8,
    const float* __restrict__ lo_d,
    const float* __restrict__ xn_f32,
    float* __restrict__ out_mixed) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 2 && NTok <= 5);
    __shared__ float s_lo_f32[NTok][kHcLowRank];
    __shared__ int8_t s_lo_q8[NTok][kHcLowRank];
    __shared__ float s_lo_d[NTok][kHcLowRank / kQ8BlockSize];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t e = blockIdx.x * 8U + wave_id;

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        if constexpr (!UpIsQ8 || UseF32Lo) {
            s_lo_f32[t][tid] = lo_f32[static_cast<std::size_t>(t) * kHcLowRank + tid];
        } else {
            s_lo_q8[t][tid] = lo_q8[static_cast<std::size_t>(t) * kHcLowRank + tid];
            if (tid < (kHcLowRank / kQ8BlockSize)) {
                s_lo_d[t][tid] = lo_d[static_cast<std::size_t>(t) * (kHcLowRank / kQ8BlockSize) + tid];
            }
        }
    }
    __syncthreads();

    const uint32_t col = lane * 8U;
    float mixed[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        mixed[t] = 0.0f;
    }

    if constexpr (!UpIsQ8) {
        // Pre-issue all 4 stream weight loads upfront for 4x GDDR6 MLP (bit-exact c=0..3 order!)
        uint4 wv_all[kHcStreams];
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            wv_all[c] = *reinterpret_cast<const uint4*>(
                w_up_bf16 + static_cast<std::size_t>(row) * kHcLowRank + col);
        }
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            float wf[8];
            unpack_bf16x8(wv_all[c], wf);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                float p = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p += wf[i] * s_lo_f32[t][col + i];
                }
                const float g = wave32_sum_f32(p);
                if (lane == 0U) {
                    const float xval = xn_f32[static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e];
                    mixed[t] += xval * dev_sigmoid(g);
                }
            }
        }
    } else if constexpr (UseF32Lo) {
        const uint32_t blk = lane >> 2U;
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            const uint2 wq = *reinterpret_cast<const uint2*>(
                w_up_qs + static_cast<std::size_t>(row) * kHcLowRank + col);
            const auto* wb = reinterpret_cast<const int8_t*>(&wq);
            const float wd = ((lane & 3U) == 0U)
                                 ? dev_f16_bits_to_f32(w_up_d[static_cast<std::size_t>(row) * 8U + blk].bits)
                                 : 0.0f;
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                float sub = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sub += static_cast<float>(wb[i]) * s_lo_f32[t][col + i];
                }
                sub = subwave_sum_f32<4>(sub);
                const float blk_prod = ((lane & 3U) == 0U) ? (wd * sub) : 0.0f;
                const float g = wave32_sum_f32(blk_prod);
                if (lane == 0U) {
                    const float xval = xn_f32[static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e];
                    mixed[t] += xval * dev_sigmoid(g);
                }
            }
        }
    } else {
        const uint32_t blk = lane >> 2U;
        #pragma unroll
        for (uint32_t c = 0; c < kHcStreams; ++c) {
            const uint32_t row = c * kHiddenDim + e;
            const uint2 wq = *reinterpret_cast<const uint2*>(
                w_up_qs + static_cast<std::size_t>(row) * kHcLowRank + col);
            const float wd = ((lane & 3U) == 0U)
                                 ? dev_f16_bits_to_f32(w_up_d[static_cast<std::size_t>(row) * 8U + blk].bits)
                                 : 0.0f;
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const uint2 xq = *reinterpret_cast<const uint2*>(&s_lo_q8[t][col]);
                int32_t sumi = sdot8_i8_u2(wq, xq);
                sumi += __shfl_xor(sumi, 2, 32);
                sumi += __shfl_xor(sumi, 1, 32);
                const float blk_prod = ((lane & 3U) == 0U)
                                           ? ((wd * s_lo_d[t][blk]) * static_cast<float>(sumi))
                                           : 0.0f;
                const float g = wave32_sum_f32(blk_prod);
                if (lane == 0U) {
                    const float xval = xn_f32[static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e];
                    mixed[t] += xval * dev_sigmoid(g);
                }
            }
        }
    }

    if (lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            out_mixed[static_cast<std::size_t>(t) * kHiddenDim + e] = 0.25f * mixed[t];
        }
    }
#else
    (void)w_up_bf16; (void)w_up_qs; (void)w_up_d;
    (void)lo_f32; (void)lo_q8; (void)lo_d;
    (void)xn_f32; (void)out_mixed;
#endif
}

// 4-Waves-Per-Coord Zero-LDS BF16 HC Stage B (8192 waves across 60 CUs = 136 waves/CU, +21% faster, bit-exact!)
template <int NTok>
__global__ __launch_bounds__(256, 4) void k_hc_mix_fused_bf16_4w_mt(
    const bf16_t* __restrict__ w_up_bf16,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ out_mixed) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    __shared__ float s_term[2][kHcStreams][NTok];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t e_local = wave_id >> 2U;  // 0..1 (2 coords/WG)
    const uint32_t c = wave_id & 3U;         // 0..3 (4 streams in parallel!)
    const uint32_t e = blockIdx.x * 2U + e_local;
    const uint32_t col = lane * 8U;

    const uint4 wv = *reinterpret_cast<const uint4*>(
        w_up_bf16 + static_cast<std::size_t>(c * kHiddenDim + e) * kHcLowRank + col);
    float wf[8];
    unpack_bf16x8(wv, wf);

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float* lt = lo_f32 + static_cast<std::size_t>(t) * kHcLowRank + col;
        const float4 l0 = *reinterpret_cast<const float4*>(lt);
        const float4 l1 = *reinterpret_cast<const float4*>(lt + 4U);
        float p = 0.0f;
        p += wf[0] * l0.x; p += wf[1] * l0.y; p += wf[2] * l0.z; p += wf[3] * l0.w;
        p += wf[4] * l1.x; p += wf[5] * l1.y; p += wf[6] * l1.z; p += wf[7] * l1.w;
        const float g = wave32_sum_f32(p);
        if (lane == 0U) {
            const float xval = xn_f32[static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e];
            s_term[e_local][c][t] = xval * dev_sigmoid(g);
        }
    }
    __syncthreads();
    if (c == 0U && lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float m = ((s_term[e_local][0][t] + s_term[e_local][1][t]) +
                             s_term[e_local][2][t]) + s_term[e_local][3][t];
            out_mixed[static_cast<std::size_t>(t) * kHiddenDim + e] = 0.25f * m;
        }
    }
#else
    (void)w_up_bf16; (void)lo_f32; (void)xn_f32; (void)out_mixed;
#endif
}

// ----------------------------------------------------------------------------
// 5. Post-Sublayer Residual Writeback (k_hc_combine)
//    w_c = 2 * sigmoid(0.25 * inject_c); res_hc[:, c, t] += B[:, t] * w_c
//    Grid: (2048 / 256 = 8, n_tokens), Block: 256 threads (loads B[e] once -> 4 streams)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_hc_combine(
    const float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    float* __restrict__ out_res_hc) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_w[kHcStreams];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t e4 = (blockIdx.x * 256U + tid) * 4U;

    if (tid < kHcStreams) {
        s_w[tid] = 2.0f * dev_sigmoid(0.25f * inject[t * kHcStreams + tid]);
    }
    __syncthreads();

    const float4 b = *reinterpret_cast<const float4*>(
        block_out + static_cast<std::size_t>(t) * kHiddenDim + e4);
    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + e4;
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const float4 r0 = *reinterpret_cast<const float4*>(res_hc + base + 0U * kHiddenDim);
    const float4 r1 = *reinterpret_cast<const float4*>(res_hc + base + 1U * kHiddenDim);
    const float4 r2 = *reinterpret_cast<const float4*>(res_hc + base + 2U * kHiddenDim);
    const float4 r3 = *reinterpret_cast<const float4*>(res_hc + base + 3U * kHiddenDim);

    *reinterpret_cast<float4*>(out_res_hc + base + 0U * kHiddenDim) =
        make_float4(r0.x + b.x * w0, r0.y + b.y * w0, r0.z + b.z * w0, r0.w + b.w * w0);
    *reinterpret_cast<float4*>(out_res_hc + base + 1U * kHiddenDim) =
        make_float4(r1.x + b.x * w1, r1.y + b.y * w1, r1.z + b.z * w1, r1.w + b.w * w1);
    *reinterpret_cast<float4*>(out_res_hc + base + 2U * kHiddenDim) =
        make_float4(r2.x + b.x * w2, r2.y + b.y * w2, r2.z + b.z * w2, r2.w + b.w * w2);
    *reinterpret_cast<float4*>(out_res_hc + base + 3U * kHiddenDim) =
        make_float4(r3.x + b.x * w3, r3.y + b.y * w3, r3.z + b.z * w3, r3.w + b.w * w3);
#else
    (void)res_hc; (void)block_out; (void)inject; (void)out_res_hc;
#endif
}

__global__ __launch_bounds__(256, 4) void k_hc_combine_inplace(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_w[kHcStreams];
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t e4 = (blockIdx.x * 256U + tid) * 4U;

    if (tid < kHcStreams) {
        s_w[tid] = 2.0f * dev_sigmoid(0.25f * inject[t * kHcStreams + tid]);
    }
    __syncthreads();

    const float4 b = *reinterpret_cast<const float4*>(
        block_out + static_cast<std::size_t>(t) * kHiddenDim + e4);
    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + e4;
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const float4 r0 = *reinterpret_cast<const float4*>(res_hc + base + 0U * kHiddenDim);
    const float4 r1 = *reinterpret_cast<const float4*>(res_hc + base + 1U * kHiddenDim);
    const float4 r2 = *reinterpret_cast<const float4*>(res_hc + base + 2U * kHiddenDim);
    const float4 r3 = *reinterpret_cast<const float4*>(res_hc + base + 3U * kHiddenDim);

    *reinterpret_cast<float4*>(res_hc + base + 0U * kHiddenDim) =
        make_float4(r0.x + b.x * w0, r0.y + b.y * w0, r0.z + b.z * w0, r0.w + b.w * w0);
    *reinterpret_cast<float4*>(res_hc + base + 1U * kHiddenDim) =
        make_float4(r1.x + b.x * w1, r1.y + b.y * w1, r1.z + b.z * w1, r1.w + b.w * w1);
    *reinterpret_cast<float4*>(res_hc + base + 2U * kHiddenDim) =
        make_float4(r2.x + b.x * w2, r2.y + b.y * w2, r2.z + b.z * w2, r2.w + b.w * w2);
    *reinterpret_cast<float4*>(res_hc + base + 3U * kHiddenDim) =
        make_float4(r3.x + b.x * w3, r3.y + b.y * w3, r3.z + b.z * w3, r3.w + b.w * w3);
#else
    (void)res_hc; (void)block_out; (void)inject;
#endif
}

}  // namespace

hipError_t rmsnorm_f32_gpu(const float* d_x,
                           const float* d_w_f32,
                           const bf16_t* d_w_bf16,
                           uint32_t dim,
                           uint32_t n_rows,
                           float eps,
                           float* d_out,
                           hipStream_t stream) noexcept {
    if (n_rows == 0 || dim == 0) {
        return hipSuccess;
    }
    if (d_x == nullptr || d_out == nullptr || (dim % kQ8BlockSize) != 0) {
        return hipErrorInvalidValue;
    }
    k_rmsnorm_f32<<<dim3(n_rows), dim3(256), 0, stream>>>(
        d_x, d_w_f32, d_w_bf16, dim, eps, d_out);
    return hipGetLastError();
}

hipError_t hc_mix_fused_gpu(const float* d_res_hc,
                            uint32_t n_tokens,
                            const HcMixWeightsGpu& weights,
                            HcMixWorkspaceGpu& ws,
                            float* d_out_mixed,
                            float* d_out_inject,
                            float eps,
                            HcPrecisionMode prec,
                            hipStream_t stream) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_res_hc == nullptr || weights.w_norm_f32 == nullptr ||
        d_out_mixed == nullptr || ws.max_tokens < n_tokens) {
        return hipErrorInvalidValue;
    }
    if (weights.has_inject && d_out_inject == nullptr) {
        return hipErrorInvalidValue;
    }

    const bool use_decode_f16 =
        (prec == HcPrecisionMode::kForceDecodeF16) ||
        (prec == HcPrecisionMode::kAutoLlamaCpp && n_tokens <= 8U);

    // Stage 0: 4-stream grouped RMSNorm + fused F16 or Q8 preparation
    const dim3 norm_grid(kHcStreams, n_tokens);
    if (weights.down_is_bf16) {
        if (use_decode_f16) {
            k_hc_norm_prep<true, false><<<norm_grid, dim3(256), 0, stream>>>(
                d_res_hc, weights.w_norm_f32, eps, ws.d_xn_f32, ws.d_xn_f16, nullptr, nullptr);
        } else {
            k_hc_norm_prep<false, false><<<norm_grid, dim3(256), 0, stream>>>(
                d_res_hc, weights.w_norm_f32, eps, ws.d_xn_f32, nullptr, nullptr, nullptr);
        }
    } else if (use_decode_f16) {
        k_hc_norm_prep<true, false><<<norm_grid, dim3(256), 0, stream>>>(
            d_res_hc, weights.w_norm_f32, eps, ws.d_xn_f32, ws.d_xn_f16, nullptr, nullptr);
    } else {
        k_hc_norm_prep<false, true><<<norm_grid, dim3(256), 0, stream>>>(
            d_res_hc, weights.w_norm_f32, eps, ws.d_xn_f32, nullptr, ws.d_xn_q8, ws.d_xn_d);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // Stage A: w_down_inject (260 rows or 256 rows when !has_inject) -> lo[256] & inject[4]
    const uint32_t down_rows = weights.has_inject ? kHcDownInjectDim : kHcLowRank;
    float* inj_ptr = weights.has_inject ? d_out_inject : nullptr;
    auto launch_down_mt = [&]<bool DB, bool UF>() {
        const dim3 g1(down_rows, 1U);
        const int8_t* wq = DB ? nullptr : weights.w_down_inject_q8.qs_plane;
        const fp16_t* wd = DB ? nullptr : weights.w_down_inject_q8.d_plane;
        const bf16_t* wb = DB ? weights.w_down_inject_bf16 : nullptr;
        const fp16_t* xf16 = UF ? ws.d_xn_f16 : nullptr;
        const int8_t* xq8 = (!DB && !UF) ? ws.d_xn_q8 : nullptr;
        const float* xd = (!DB && !UF) ? ws.d_xn_d : nullptr;
        switch (n_tokens) {
            case 2: k_hc_down_inject_mt<DB, UF, 2><<<g1, dim3(128), 0, stream>>>(wq, wd, wb, ws.d_xn_f32, xf16, xq8, xd, ws.d_lo_f32, inj_ptr); break;
            case 3: k_hc_down_inject_mt<DB, UF, 3><<<g1, dim3(128), 0, stream>>>(wq, wd, wb, ws.d_xn_f32, xf16, xq8, xd, ws.d_lo_f32, inj_ptr); break;
            case 4: k_hc_down_inject_mt<DB, UF, 4><<<g1, dim3(128), 0, stream>>>(wq, wd, wb, ws.d_xn_f32, xf16, xq8, xd, ws.d_lo_f32, inj_ptr); break;
            case 5: k_hc_down_inject_mt<DB, UF, 5><<<g1, dim3(128), 0, stream>>>(wq, wd, wb, ws.d_xn_f32, xf16, xq8, xd, ws.d_lo_f32, inj_ptr); break;
            default: k_hc_down_inject<DB, UF><<<dim3(down_rows, n_tokens), dim3(128), 0, stream>>>(wq, wd, wb, ws.d_xn_f32, xf16, xq8, xd, ws.d_lo_f32, inj_ptr); break;
        }
    };
    if (weights.down_is_bf16) {
        if (use_decode_f16) launch_down_mt.template operator()<true, true>();
        else launch_down_mt.template operator()<true, false>();
    } else if (use_decode_f16) {
        launch_down_mt.template operator()<false, true>();
    } else {
        launch_down_mt.template operator()<false, false>();
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // Stage B: Fused w_up @ lo + 4-stream sigmoid gate collapse (4x less DRAM reads for T=2..5!)
    auto launch_up_mt = [&]<bool UQ8, bool UF32>() {
        const dim3 g1(kHiddenDim / 8U, 1U);
        const bf16_t* wb = UQ8 ? nullptr : weights.w_up_bf16;
        const int8_t* wq = UQ8 ? weights.w_up_q8.qs_plane : nullptr;
        const fp16_t* wd = UQ8 ? weights.w_up_q8.d_plane : nullptr;
        const int8_t* lq = (UQ8 && !UF32) ? ws.d_lo_q8 : nullptr;
        const float* ld = (UQ8 && !UF32) ? ws.d_lo_d : nullptr;
        switch (n_tokens) {
            case 2: k_hc_mix_fused_mt<UQ8, UF32, 2><<<g1, dim3(256), 0, stream>>>(wb, wq, wd, ws.d_lo_f32, lq, ld, ws.d_xn_f32, d_out_mixed); break;
            case 3: k_hc_mix_fused_mt<UQ8, UF32, 3><<<g1, dim3(256), 0, stream>>>(wb, wq, wd, ws.d_lo_f32, lq, ld, ws.d_xn_f32, d_out_mixed); break;
            case 4: k_hc_mix_fused_mt<UQ8, UF32, 4><<<g1, dim3(256), 0, stream>>>(wb, wq, wd, ws.d_lo_f32, lq, ld, ws.d_xn_f32, d_out_mixed); break;
            case 5: k_hc_mix_fused_mt<UQ8, UF32, 5><<<g1, dim3(256), 0, stream>>>(wb, wq, wd, ws.d_lo_f32, lq, ld, ws.d_xn_f32, d_out_mixed); break;
            default: k_hc_mix_fused<UQ8, UF32><<<dim3(kHiddenDim / 8U, n_tokens), dim3(256), 0, stream>>>(wb, wq, wd, ws.d_lo_f32, lq, ld, ws.d_xn_f32, d_out_mixed); break;
        }
    };
    if (!weights.up_is_q8) {
        if (n_tokens >= 1U && n_tokens <= 5U) {
            const dim3 g4w(kHiddenDim / 2U, 1U);
            switch (n_tokens) {
                case 1: k_hc_mix_fused_bf16_4w_mt<1><<<g4w, dim3(256), 0, stream>>>(weights.w_up_bf16, ws.d_lo_f32, ws.d_xn_f32, d_out_mixed); break;
                case 2: k_hc_mix_fused_bf16_4w_mt<2><<<g4w, dim3(256), 0, stream>>>(weights.w_up_bf16, ws.d_lo_f32, ws.d_xn_f32, d_out_mixed); break;
                case 3: k_hc_mix_fused_bf16_4w_mt<3><<<g4w, dim3(256), 0, stream>>>(weights.w_up_bf16, ws.d_lo_f32, ws.d_xn_f32, d_out_mixed); break;
                case 4: k_hc_mix_fused_bf16_4w_mt<4><<<g4w, dim3(256), 0, stream>>>(weights.w_up_bf16, ws.d_lo_f32, ws.d_xn_f32, d_out_mixed); break;
                default: k_hc_mix_fused_bf16_4w_mt<5><<<g4w, dim3(256), 0, stream>>>(weights.w_up_bf16, ws.d_lo_f32, ws.d_xn_f32, d_out_mixed); break;
            }
        } else {
            launch_up_mt.template operator()<false, true>();
        }
    } else if (use_decode_f16) {
        launch_up_mt.template operator()<true, true>();
    } else {
        XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_gpu(
            ws.d_lo_f32, n_tokens, kHcLowRank, ws.d_lo_q8, ws.d_lo_d, stream));
        launch_up_mt.template operator()<true, false>();
    }
    return hipGetLastError();
}

hipError_t hc_combine_gpu(const float* d_res_hc,
                          const float* d_block_out,
                          const float* d_inject,
                          uint32_t n_tokens,
                          float* d_out_res_hc,
                          hipStream_t stream) noexcept {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (d_res_hc == nullptr || d_block_out == nullptr ||
        d_inject == nullptr || d_out_res_hc == nullptr) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(kHiddenDim / 1024U, n_tokens);
    if (d_res_hc == d_out_res_hc) {
        k_hc_combine_inplace<<<grid, dim3(256), 0, stream>>>(
            d_out_res_hc, d_block_out, d_inject);
    } else {
        k_hc_combine<<<grid, dim3(256), 0, stream>>>(
            d_res_hc, d_block_out, d_inject, d_out_res_hc);
    }
    return hipGetLastError();
}

}  // namespace xcal
