#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "roofline_kernels.cuh"
#include "xcal/config.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/types.hpp"

namespace xcal::bench {

#define XCAL_HIP_CHECK(call)                                                                \
    do {                                                                                    \
        const hipError_t err__ = (call);                                                    \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error at %s:%d: %s (%d)\n", __FILE__, __LINE__,       \
                         hipGetErrorString(err__), static_cast<int>(err__));                \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct DramBwResult {
    double total_gbs = 0.0;       // Decimal GB/s (1e9 B/s, matching 42.7 GB/s DDR4-2666 spec)
    double p_per_core_gbs = 0.0;
    double e_per_core_gbs = 0.0;
    double pe_core_ratio = 0.0;
};

inline DramBwResult measure_dram_stream_read(
    const uint8_t* buf,
    std::size_t total_bytes,
    const std::vector<int>& core_ids,
    int runs = 3) {
#if !defined(__HIP_DEVICE_COMPILE__)
    constexpr std::size_t kSlabBytes = 4ULL * 1024 * 1024;  // 4 MiB = 2 x 2MiB hugepages
    const std::size_t n_slabs = total_bytes / kSlabBytes;
    const std::size_t n_threads = core_ids.size();

    DramBwResult best{};
    for (int r = -1; r < runs; ++r) {  // r == -1 is warmup
        std::atomic<std::size_t> ready_cnt{0};
        std::atomic<bool> go{false};
        std::atomic<std::size_t> next_slab{0};
        std::vector<std::size_t> bytes_per_thread(n_threads, 0);
        std::atomic<uint64_t> global_sink{0};

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (std::size_t t = 0; t < n_threads; ++t) {
            const int cpu_id = core_ids[t];
            workers.emplace_back([&, t, cpu_id]() {
                (void)xcal::pin_current_thread(cpu_id);
                ready_cnt.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {
                    _mm_pause();
                }

                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                std::size_t local_bytes = 0;

                while (true) {
                    const std::size_t slab = next_slab.fetch_add(1, std::memory_order_relaxed);
                    if (slab >= n_slabs) {
                        break;
                    }
                    const uint8_t* ptr = buf + slab * kSlabBytes;
                    const uint8_t* end = ptr + kSlabBytes;
                    for (; ptr < end; ptr += 256) {
                        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr));
                        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 32));
                        const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 64));
                        const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 96));
                        const __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 128));
                        const __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 160));
                        const __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 192));
                        const __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 224));
                        acc0 = _mm256_xor_si256(acc0, _mm256_xor_si256(v0, v4));
                        acc1 = _mm256_xor_si256(acc1, _mm256_xor_si256(v1, v5));
                        acc2 = _mm256_xor_si256(acc2, _mm256_xor_si256(v2, v6));
                        acc3 = _mm256_xor_si256(acc3, _mm256_xor_si256(v3, v7));
                    }
                    local_bytes += kSlabBytes;
                }

                const __m256i mix = _mm256_xor_si256(
                    _mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
                const uint64_t lane0 = static_cast<uint64_t>(_mm256_extract_epi64(mix, 0));
                if (lane0 == 0xdeadbeefcafebabeULL) {
                    global_sink.fetch_xor(lane0, std::memory_order_relaxed);
                }
                bytes_per_thread[t] = local_bytes;
            });
        }

        while (ready_cnt.load(std::memory_order_acquire) < n_threads) {
            _mm_pause();
        }
        const uint64_t t0_ns = xcal::monotonic_raw_ns();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) {
            w.join();
        }
        const uint64_t t1_ns = xcal::monotonic_raw_ns();
        if (r < 0) {
            continue;
        }

        const double sec = static_cast<double>(t1_ns - t0_ns) * 1e-9;
        const double total_gbs = static_cast<double>(n_slabs * kSlabBytes) / sec / 1e9;
        if (total_gbs > best.total_gbs) {
            best.total_gbs = total_gbs;
            double p_bytes = 0.0;
            int p_cnt = 0;
            double e_bytes = 0.0;
            int e_cnt = 0;
            for (std::size_t t = 0; t < n_threads; ++t) {
                if (core_ids[t] < 12) {
                    p_bytes += static_cast<double>(bytes_per_thread[t]);
                    ++p_cnt;
                } else {
                    e_bytes += static_cast<double>(bytes_per_thread[t]);
                    ++e_cnt;
                }
            }
            best.p_per_core_gbs = (p_cnt > 0) ? (p_bytes / sec / 1e9 / p_cnt) : 0.0;
            best.e_per_core_gbs = (e_cnt > 0) ? (e_bytes / sec / 1e9 / e_cnt) : 0.0;
            best.pe_core_ratio =
                (best.e_per_core_gbs > 0.0) ? (best.p_per_core_gbs / best.e_per_core_gbs) : 0.0;
        }
    }
    return best;
#else
    (void)buf;
    (void)total_bytes;
    (void)core_ids;
    (void)runs;
    return {};
#endif
}

// Benchmark ROCm 10.2 native gfx1101 hipBLASLt BF16 -> BF16 (FP32 HPA compute) GEMM:
// Matches native gfx1101 TensileLibrary_BB_BB_*_Type_BB_HPA_*_gfx1101.co assembly kernels!
// Computes row-major C[M, N] = A[M, K] * B[N, K]^T
// In column-major BLAS terms: C_col[N, M] = B_col[K, N]^T * A_col[K, M]
inline double bench_hipblaslt_bf16_f32(
    hipblasLtHandle_t lt_handle,
    const void* d_a_mk,   // [M, K] bf16
    const void* d_b_nk,   // [N, K] bf16
    void* d_c_mn,         // [M, N] bf16 (stored inside >= M*N*2 buffer)
    void* d_workspace,
    std::size_t workspace_bytes,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int warmup = 3,
    int iters = 12) {
    hipblasLtMatmulDesc_t op_desc = nullptr;
    hipblasLtMatrixLayout_t b_desc = nullptr;
    hipblasLtMatrixLayout_t a_desc = nullptr;
    hipblasLtMatrixLayout_t c_desc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;

    if (hipblasLtMatmulDescCreate(&op_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
        HIPBLAS_STATUS_SUCCESS) {
        return 0.0;
    }
    hipblasOperation_t trans_a = HIPBLAS_OP_T;  // B_col[K, N]^T -> [N, K]
    hipblasOperation_t trans_b = HIPBLAS_OP_N;  // A_col[K, M]   -> [K, M]
    (void)hipblasLtMatmulDescSetAttribute(
        op_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    (void)hipblasLtMatmulDescSetAttribute(
        op_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    (void)hipblasLtMatrixLayoutCreate(&b_desc, HIP_R_16BF, K, N, K);
    (void)hipblasLtMatrixLayoutCreate(&a_desc, HIP_R_16BF, K, M, K);
    (void)hipblasLtMatrixLayoutCreate(&c_desc, HIP_R_16BF, N, M, N);

    (void)hipblasLtMatmulPreferenceCreate(&pref);
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));

    hipblasLtMatmulHeuristicResult_t heur[8]{};
    int returned_algos = 0;
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        lt_handle, op_desc, b_desc, a_desc, c_desc, c_desc, pref, 8, heur, &returned_algos);
    if (st != HIPBLAS_STATUS_SUCCESS || returned_algos <= 0) {
        std::fprintf(stderr, "hipblasLtMatmulAlgoGetHeuristic returned %d algos (status=%d)\n",
                     returned_algos, static_cast<int>(st));
        (void)hipblasLtMatmulPreferenceDestroy(pref);
        (void)hipblasLtMatrixLayoutDestroy(c_desc);
        (void)hipblasLtMatrixLayoutDestroy(a_desc);
        (void)hipblasLtMatrixLayoutDestroy(b_desc);
        (void)hipblasLtMatmulDescDestroy(op_desc);
        return 0.0;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    hipEvent_t ev0{}, ev1{};
    XCAL_HIP_CHECK(hipEventCreate(&ev0));
    XCAL_HIP_CHECK(hipEventCreate(&ev1));

    double best_tflops = 0.0;
    const int n_try = std::min(returned_algos, 4);
    for (int a_idx = 0; a_idx < n_try; ++a_idx) {
        for (int w = 0; w < warmup; ++w) {
            (void)hipblasLtMatmul(lt_handle, op_desc, &alpha, d_b_nk, b_desc, d_a_mk, a_desc,
                                  &beta, d_c_mn, c_desc, d_c_mn, c_desc, &heur[a_idx].algo,
                                  d_workspace, workspace_bytes, nullptr);
        }
        XCAL_HIP_CHECK(hipEventRecord(ev0, nullptr));
        for (int i = 0; i < iters; ++i) {
            (void)hipblasLtMatmul(lt_handle, op_desc, &alpha, d_b_nk, b_desc, d_a_mk, a_desc,
                                  &beta, d_c_mn, c_desc, d_c_mn, c_desc, &heur[a_idx].algo,
                                  d_workspace, workspace_bytes, nullptr);
        }
        XCAL_HIP_CHECK(hipEventRecord(ev1, nullptr));
        XCAL_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        XCAL_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        const double flops = 2.0 * static_cast<double>(M) * N * K * iters;
        const double tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        if (tflops > best_tflops) {
            best_tflops = tflops;
        }
    }

    XCAL_HIP_CHECK(hipEventDestroy(ev1));
    XCAL_HIP_CHECK(hipEventDestroy(ev0));
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(c_desc);
    (void)hipblasLtMatrixLayoutDestroy(a_desc);
    (void)hipblasLtMatrixLayoutDestroy(b_desc);
    (void)hipblasLtMatmulDescDestroy(op_desc);
    return best_tflops;
}

struct DoorbellResult {
    double median_40layer_ms = 0.0;
    double p90_40layer_ms = 0.0;
    double per_layer_us = 0.0;
};

// Zero-sync 40-layer GPU<->CPU doorbell benchmark (pinned on CPU 0):
// If use_movdir64b_reply is true, CPU writes 8 KiB reply via 128 x _movdir64b + _mm_sfence()
// directly to ReBAR VRAM (or pinned reply buffer).
inline DoorbellResult bench_zero_sync_doorbell_40l(
    int8_t* h_gpu_act_2k,
    int8_t* d_gpu_act_2k,
    uint64_t* h_gpu_ready,
    uint64_t* d_gpu_ready,
    float* h_cpu_reply_8k,
    const float* d_cpu_reply_8k,
    uint64_t* h_cpu_done,
    uint64_t* d_cpu_done,
    float* d_sink,
    bool use_umwait,
    bool use_movdir64b_reply,
    int warmup_steps = 30,
    int timed_steps = 300) {
#if !defined(__HIP_DEVICE_COMPILE__)
    (void)xcal::pin_current_thread(xcal::kCpuMasterCoreId);  // Pin master controller to CPU 0
    *h_gpu_ready = 0ULL;
    *h_cpu_done = 0ULL;

    alignas(64) float local_moe_out[2048];
    for (int i = 0; i < 2048; ++i) {
        local_moe_out[i] = 0.001f * static_cast<float>(i & 63);
    }
    alignas(64) uint64_t done_cacheline[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    hipStream_t stream{};
    XCAL_HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    const int total_steps = warmup_steps + timed_steps;
    std::vector<double> step_ms;
    step_ms.reserve(timed_steps);
    uint64_t seq_cursor = 0;

    for (int step = 0; step < total_steps; ++step) {
        const uint64_t step_base = seq_cursor;
        const uint64_t t0_ns = xcal::monotonic_raw_ns();

        k_doorbell_40layers<<<1, 256, 0, stream>>>(
            step_base,
            xcal::kNumBackboneLayers,
            d_gpu_act_2k,
            d_gpu_ready,
            d_cpu_reply_8k,
            d_cpu_done,
            d_sink);

        std::atomic_ref<uint64_t> g_bell(*h_gpu_ready);
        std::atomic_ref<uint64_t> c_bell(*h_cpu_done);

        for (uint32_t l = 0; l < xcal::kNumBackboneLayers; ++l) {
            const uint64_t expected = step_base + l + 1ULL;
            const uint64_t wait0_ns = xcal::monotonic_raw_ns();
            while (g_bell.load(std::memory_order_acquire) < expected) {
                if (g_bell.load(std::memory_order_relaxed) == ~0ULL ||
                    (xcal::monotonic_raw_ns() - wait0_ns) > 250000000ULL) {
                    (void)hipStreamSynchronize(stream);
                    (void)hipStreamDestroy(stream);
                    return DoorbellResult{-1.0, -1.0, -1.0};
                }
                if (use_umwait) {
                    _umonitor(h_gpu_ready);
                    if (g_bell.load(std::memory_order_acquire) >= expected) {
                        break;
                    }
                    _umwait(0, xcal::rdtsc_now() + 2048ULL);
                } else {
                    _mm_pause();
                }
            }

            // Touch first cacheline of GPU->CPU 2 KiB activation to verify visibility
            const uint64_t act_tag = reinterpret_cast<const volatile uint64_t*>(h_gpu_act_2k)[0];
            local_moe_out[0] = static_cast<float>(act_tag & 0xffU) * 1e-4f;

            // Write 8 KiB CPU MoE reply + cpu_done_seq
            if (use_movdir64b_reply) {
                const auto* src_cl = reinterpret_cast<const uint8_t*>(local_moe_out);
                auto* dst_cl = reinterpret_cast<uint8_t*>(h_cpu_reply_8k);
                for (std::size_t off = 0; off < 8192; off += 64) {
                    _movdir64b(dst_cl + off, src_cl + off);
                }
                _mm_sfence();
                done_cacheline[0] = expected;
                _movdir64b(h_cpu_done, done_cacheline);
                _mm_sfence();
            } else {
                std::memcpy(h_cpu_reply_8k, local_moe_out, 8192);
                c_bell.store(expected, std::memory_order_release);
            }
        }

        XCAL_HIP_CHECK(hipStreamSynchronize(stream));
        const uint64_t t1_ns = xcal::monotonic_raw_ns();
        seq_cursor += xcal::kNumBackboneLayers;

        if (step >= warmup_steps) {
            step_ms.push_back(static_cast<double>(t1_ns - t0_ns) * 1e-6);
        }
    }

    XCAL_HIP_CHECK(hipStreamDestroy(stream));
    std::sort(step_ms.begin(), step_ms.end());

    DoorbellResult res{};
    res.median_40layer_ms = step_ms[step_ms.size() / 2];
    res.p90_40layer_ms = step_ms[static_cast<std::size_t>(step_ms.size() * 0.90)];
    res.per_layer_us = (res.median_40layer_ms * 1000.0) / xcal::kNumBackboneLayers;
    return res;
#else
    (void)h_gpu_act_2k;
    (void)d_gpu_act_2k;
    (void)h_gpu_ready;
    (void)d_gpu_ready;
    (void)h_cpu_reply_8k;
    (void)d_cpu_reply_8k;
    (void)h_cpu_done;
    (void)d_cpu_done;
    (void)d_sink;
    (void)use_umwait;
    (void)use_movdir64b_reply;
    (void)warmup_steps;
    (void)timed_steps;
    return {};
#endif
}

}  // namespace xcal::bench
