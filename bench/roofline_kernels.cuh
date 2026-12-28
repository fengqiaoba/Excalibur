#pragma once

#include <hip/hip_runtime.h>
#include <hip/atomic>

#include <cstddef>
#include <cstdint>

namespace xcal::bench {

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));
using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

// ----------------------------------------------------------------------------
// 1. VRAM Sequential Read Ceiling Kernel (Contiguous per-WG slabs + 128-bit uint4)
//    Eliminates 960-way GDDR6 DRAM bank/row thrashing by assigning each WG
//    a contiguous aligned region streamed coalesced by 256 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_vram_stream_read(
    const uint4* __restrict__ src,
    std::size_t n_vec4,
    uint32_t* __restrict__ sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t n_blocks = gridDim.x;
    const std::size_t vec_per_block = ((n_vec4 / n_blocks) & ~static_cast<std::size_t>(1023U));
    const std::size_t b_start = static_cast<std::size_t>(blockIdx.x) * vec_per_block;
    const std::size_t b_end =
        (blockIdx.x + 1U == n_blocks) ? n_vec4 : (b_start + vec_per_block);

    uint32_t acc = 0;
    std::size_t i = b_start + threadIdx.x;
    for (; i + 768U < b_end; i += 1024U) {
        const uint4 v0 = src[i];
        const uint4 v1 = src[i + 256U];
        const uint4 v2 = src[i + 512U];
        const uint4 v3 = src[i + 768U];
        acc ^= (v0.x ^ v0.z) ^ (v1.y ^ v1.w) ^ (v2.x ^ v2.w) ^ (v3.y ^ v3.z);
    }
    for (; i < b_end; i += 256U) {
        const uint4 v = src[i];
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xdeadbeefU) {
        *sink = acc;
    }
#else
    (void)src;
    (void)n_vec4;
    (void)sink;
#endif
}

// ----------------------------------------------------------------------------
// 2. 64 MiB MALL (Infinity Cache) Hit Read Bandwidth Kernel (32 MiB working set)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_mall_hit_read(
    const uint4* __restrict__ src,
    std::size_t n_vec4,
    uint32_t n_passes,
    uint32_t* __restrict__ sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    uint32_t acc = 0;
    for (uint32_t p = 0; p < n_passes; ++p) {
        for (std::size_t i = tid; i < n_vec4; i += stride) {
            const uint4 v = src[i];
            acc ^= (v.x + p) ^ v.z;
        }
    }
    if (acc == 0xdeadbeefU) {
        *sink = acc;
    }
#else
    (void)src;
    (void)n_vec4;
    (void)n_passes;
    (void)sink;
#endif
}

// ----------------------------------------------------------------------------
// 3. Peak Clang 24 Wave32 iu8 (16x16x16 -> i32) WMMA Compute Ceiling Kernel
//    16 WMMA ops per inner iteration * 8192 MAC-ops/WMMA = 131,072 INT8 ops/iter/wave
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_peak_wmma_iu8_w32(
    uint32_t iters,
    int32_t seed,
    int32_t* __restrict__ sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int32_t s = seed + static_cast<int32_t>(threadIdx.x);
    v4i a = {s, s ^ 0x13, s + 7, s ^ 0x5a};
    v4i b = {s ^ 0x31, s + 3, s ^ 0x27, s + 11};
    v8i c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i c1 = {1, 0, 0, 0, 0, 0, 0, 0};
    v8i c2 = {2, 0, 0, 0, 0, 0, 0, 0};
    v8i c3 = {3, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c1, false);
            c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c2, false);
            c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c3, false);
        }
    }

    const int32_t sum = c0[0] + c1[1] + c2[2] + c3[3];
    if (sum == 0x7f7f7f7f) {
        *sink = sum;
    }
#else
    (void)iters;
    (void)seed;
    (void)sink;
#endif
}

// ----------------------------------------------------------------------------
// 4. Peak Clang 24 Wave32 bf16 (16x16x16 -> f32) WMMA Compute Ceiling Kernel
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void k_peak_wmma_bf16_w32(
    uint32_t iters,
    uint16_t seed_bf16,
    float* __restrict__ sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const short sv = static_cast<short>(seed_bf16);
    v16s a = {sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv};
    v16s b = {sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv, sv};
    v8f c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f c1 = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f c2 = {2.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f c3 = {3.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c3);
        }
    }

    const float sum = c0[0] + c1[1] + c2[2] + c3[3];
    if (sum == -123456.75f) {
        *sink = sum;
    }
#else
    (void)iters;
    (void)seed_bf16;
    (void)sink;
#endif
}

// ----------------------------------------------------------------------------
// 5. Real Memory-Backed LDS-Tiled Wave32 BF16 GEMM Baseline (64x64x32 tile, 4 waves = 128 threads)
//    Computes C[M, N] = A[M, K] * B[N, K]^T (row-major A & B, row-major FP32 C)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void k_gemm_bf16_wmma_64x64(
    const uint16_t* __restrict__ a,  // [M, K]
    const uint16_t* __restrict__ b,  // [N, K]
    float* __restrict__ c,           // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Pad stride by +8 bf16 (16 B) to eliminate LDS bank conflicts
    __shared__ uint16_t s_a[64][40];
    __shared__ uint16_t s_b[64][40];

    const uint32_t tid = threadIdx.x;        // 0..127
    const uint32_t wave_id = tid >> 5U;      // 0..3 (2x2 wave grid, each wave computes 32x32 = 2x2 WMMAs)
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    const uint32_t wm = (wave_id >> 1U) * 32U;
    const uint32_t wn = (wave_id & 1U) * 32U;
    const uint32_t bm = blockIdx.y * 64U;
    const uint32_t bn = blockIdx.x * 64U;
    if (bm >= M || bn >= N) {
        return;
    }

    v8f acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 128 threads load 64 * 32 = 2048 bf16 = 256 uint4s (2 uint4 loads per thread for A and B)
    for (uint32_t k0 = 0; k0 < K; k0 += 32U) {
        #pragma unroll
        for (uint32_t ld = 0; ld < 2U; ++ld) {
            const uint32_t linear = tid + ld * 128U;  // 0..255
            const uint32_t r = linear >> 2U;          // 0..63
            const uint32_t c8 = (linear & 3U) * 8U;   // 0, 8, 16, 24
            *reinterpret_cast<uint4*>(&s_a[r][c8]) =
                *reinterpret_cast<const uint4*>(&a[(bm + r) * K + k0 + c8]);
            *reinterpret_cast<uint4*>(&s_b[r][c8]) =
                *reinterpret_cast<const uint4*>(&b[(bn + r) * K + k0 + c8]);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 32U; ks += 16U) {
            v16s ra0{}, ra1{}, rb0{}, rb1{};
            __builtin_memcpy(&ra0, &s_a[wm + idx][ks], 32);
            __builtin_memcpy(&ra1, &s_a[wm + 16U + idx][ks], 32);
            __builtin_memcpy(&rb0, &s_b[wn + idx][ks], 32);
            __builtin_memcpy(&rb1, &s_b[wn + 16U + idx][ks], 32);

            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra0, rb0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra0, rb1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra1, rb0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra1, rb1, acc11);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_off = static_cast<uint32_t>(i * 2) + half;
        c[(bm + wm + r_off) * N + (bn + wn + idx)] = acc00[i];
        c[(bm + wm + r_off) * N + (bn + wn + 16U + idx)] = acc01[i];
        c[(bm + wm + 16U + r_off) * N + (bn + wn + idx)] = acc10[i];
        c[(bm + wm + 16U + r_off) * N + (bn + wn + 16U + idx)] = acc11[i];
    }
#else
    (void)a;
    (void)b;
    (void)c;
    (void)M;
    (void)N;
    (void)K;
#endif
}

// ----------------------------------------------------------------------------
// 6. Zero-Sync 40-Layer GPU<->CPU Doorbell Round-Trip Kernel (with T=1 payload)
//    Simulates 1 full 40-layer step in a single launch:
//    - GPU writes 2 KiB quantized activation + gpu_ready_seq (system release)
//    - CPU 0 wakes, writes 8 KiB (2048 fp32) MoE reply + cpu_done_seq (release)
//    - GPU acquires cpu_done_seq and consumes the 8 KiB reply
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1) void k_doorbell_40layers(
    uint64_t step_seq_base,
    uint32_t n_layers,
    int8_t* __restrict__ gpu_to_cpu_act_2k,    // 2048 B
    uint64_t* __restrict__ gpu_ready_seq,      // 64 B cacheline
    const float* __restrict__ cpu_to_gpu_8k,   // 2048 floats = 8192 B
    uint64_t* __restrict__ cpu_done_seq,       // 64 B cacheline
    float* __restrict__ accum_sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_abort;
    const uint32_t tid = threadIdx.x;
    if (tid == 0U) {
        s_abort = 0U;
    }
    __syncthreads();
    float running = 0.0f;

    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint64_t seq = step_seq_base + l + 1ULL;

        // Write 2 KiB quantized activation (256 threads * 8 bytes)
        reinterpret_cast<uint64_t*>(gpu_to_cpu_act_2k)[tid] =
            seq ^ (static_cast<uint64_t>(tid) << 16U);

        __threadfence_system();
        __syncthreads();

        if (tid == 0U) {
            hip::atomic_ref<uint64_t, hip::thread_scope_system> g_bell(*gpu_ready_seq);
            g_bell.store(seq, hip::std::memory_order_release);

            hip::atomic_ref<uint64_t, hip::thread_scope_system> c_bell(*cpu_done_seq);
            uint32_t spins = 0;
            while (__builtin_nontemporal_load(cpu_done_seq) < seq &&
                   c_bell.load(hip::std::memory_order_acquire) < seq) {
                __builtin_amdgcn_s_sleep(1);
                if (++spins > 2000000U) {
                    s_abort = 1U;
                    g_bell.store(~0ULL, hip::std::memory_order_release);
                    break;
                }
            }
        }
        __syncthreads();
        if (s_abort != 0U) {
            return;
        }

        // Consume 8 KiB CPU MoE reply (nontemporal load bypasses L0/GL2C on ReBAR)
        #pragma unroll
        for (uint32_t j = 0; j < 8U; ++j) {
            running += __builtin_nontemporal_load(&cpu_to_gpu_8k[tid + j * 256U]);
        }
    }

    if (tid == 0U && running == -999999.0f) {
        *accum_sink = running;
    }
#else
    (void)step_seq_base;
    (void)n_layers;
    (void)gpu_to_cpu_act_2k;
    (void)gpu_ready_seq;
    (void)cpu_to_gpu_8k;
    (void)cpu_done_seq;
    (void)accum_sink;
#endif
}

__global__ __launch_bounds__(256, 1) void k_event_layer_step(
    uint64_t seq,
    int8_t* __restrict__ gpu_to_cpu_act_2k,
    const float* __restrict__ cpu_to_gpu_8k,
    float* __restrict__ accum_sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<uint64_t*>(gpu_to_cpu_act_2k)[tid] = seq;
    float s = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8U; ++j) {
        s += cpu_to_gpu_8k[tid + j * 256U];
    }
    if (tid == 0U && s == -999999.0f) {
        *accum_sink = s;
    }
#else
    (void)seq;
    (void)gpu_to_cpu_act_2k;
    (void)cpu_to_gpu_8k;
    (void)accum_sink;
#endif
}

}  // namespace xcal::bench
