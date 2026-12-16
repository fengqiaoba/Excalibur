#include <hip/hip_runtime.h>
#include <hip/atomic>
#include <hipblaslt/hipblaslt.h>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/types.hpp"

namespace {

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        const hipError_t err__ = (call);                                                    \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error at %s:%d: %s (%d)\n", __FILE__, __LINE__,       \
                         hipGetErrorString(err__), static_cast<int>(err__));                \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));
using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

struct SmokeDeviceOut {
    int32_t wmma_iu8_c[16 * 16];
    float wmma_bf16_c[16 * 16];
    int32_t sdot4_out[32];
};

__global__ __launch_bounds__(32, 1) void k_smoke_gfx1101(
    const int8_t* __restrict__ a_i8,      // [16, 16] row-major
    const int8_t* __restrict__ b_i8_col,  // [16, 16] col-major (col * 16 + k)
    const uint16_t* __restrict__ a_bf16,  // [16, 16] row-major bf16 bits
    const uint16_t* __restrict__ b_bf16_col,  // [16, 16] col-major bf16 bits
    SmokeDeviceOut* __restrict__ out,
    uint32_t* __restrict__ doorbell_flag) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;

    // 1. Clang 24 Wave32 iu8 16x16x16 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
    v4i reg_a_i8{};
    v4i reg_b_i8{};
    __builtin_memcpy(&reg_a_i8, a_i8 + idx * 16U, 16);
    __builtin_memcpy(&reg_b_i8, b_i8_col + idx * 16U, 16);
    v8i acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
    acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
        true, reg_a_i8, true, reg_b_i8, acc_i32, false);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = static_cast<uint32_t>(i * 2) + half;
        const uint32_t col = idx;
        out->wmma_iu8_c[row * 16U + col] = acc_i32[i];
    }

    // 2. Clang 24 Wave32 bf16 16x16x16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
    v16s reg_a_bf16{};
    v16s reg_b_bf16{};
    __builtin_memcpy(&reg_a_bf16, a_bf16 + idx * 16U, 32);
    __builtin_memcpy(&reg_b_bf16, b_bf16_col + idx * 16U, 32);
    v8f acc_f32 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_f32 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        reg_a_bf16, reg_b_bf16, acc_f32);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = static_cast<uint32_t>(i * 2) + half;
        const uint32_t col = idx;
        out->wmma_bf16_c[row * 16U + col] = acc_f32[i];
    }

    // 3. Clang 24 RDNA3 gfx1101 INT8x4 dot (__builtin_amdgcn_sudot4 -> v_dot4_i32_iu8)
    int32_t pa = 0;
    int32_t pb = 0;
    __builtin_memcpy(&pa, a_i8 + (lane & 15U) * 16U, 4);
    __builtin_memcpy(&pb, b_i8_col + (lane & 15U) * 16U, 4);
    out->sdot4_out[lane] = __builtin_amdgcn_sudot4(true, pa, true, pb, 100, false);

    // Ensure global writes reach visibility before system-scope release doorbell
    __threadfence_system();
    __syncthreads();
    if (lane == 0U) {
        hip::atomic_ref<uint32_t, hip::thread_scope_system> bell(*doorbell_flag);
        bell.store(0xECA11020U, hip::std::memory_order_release);
    }
#else
    (void)a_i8;
    (void)b_i8_col;
    (void)a_bf16;
    (void)b_bf16_col;
    (void)out;
    (void)doorbell_flag;
#endif
}

bool test_host_raptorlake_vnni_and_waitpkg() {
#if !defined(__HIP_DEVICE_COMPILE__)
    // Test 1: AVX-VNNI _mm256_dpbusd_epi32 signed-activation * signed-weight via +128 bias
    alignas(32) int8_t act_s8[32];
    alignas(32) uint8_t act_u8[32];
    alignas(32) int8_t w_s8[32];

    int32_t ref_dot = 0;
    int32_t w_sum = 0;
    for (int i = 0; i < 32; ++i) {
        act_s8[i] = static_cast<int8_t>((i * 7 - 53));
        act_u8[i] = static_cast<uint8_t>(static_cast<int32_t>(act_s8[i]) + 128);
        w_s8[i] = static_cast<int8_t>((19 - i * 3));
        ref_dot += static_cast<int32_t>(act_s8[i]) * static_cast<int32_t>(w_s8[i]);
        w_sum += static_cast<int32_t>(w_s8[i]);
    }

    const __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(act_u8));
    const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_s8));
    const __m256i vprod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), va, vw);

    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vprod);
    int32_t vnni_sum = 0;
    for (int l = 0; l < 8; ++l) {
        vnni_sum += lanes[l];
    }
    const int32_t compensated = vnni_sum - 128 * w_sum;
    if (compensated != ref_dot) {
        std::fprintf(stderr, "AVX-VNNI mismatch: got %d vs ref %d\n", compensated, ref_dot);
        return false;
    }

    // Test 2: WAITPKG _tpause user-mode C0.2 light pause
    const uint64_t c0 = xcal::rdtsc_now();
    _tpause(0, c0 + 2048ULL);
    const uint64_t c1 = xcal::rdtsc_now();
    if (c1 <= c0) {
        std::fprintf(stderr, "WAITPKG _tpause failed: tsc did not advance\n");
        return false;
    }
    return true;
#else
    return true;
#endif
}

}  // namespace

int main() {
    std::printf("=== Excalibur M0.1 Hardware & Toolchain Smoke Test ===\n");

    // 1. CPU Topology, TSC, AVX-VNNI & WAITPKG
    const double tsc_ghz = xcal::calibrate_tsc_ghz(10);
    const bool isa_ok = test_host_raptorlake_vnni_and_waitpkg();
    std::vector<xcal::CoreAffinityRecord> core_recs;
    std::string aff_err;
    const bool aff_ok = xcal::verify_physical_cores_affinity(&core_recs, &aff_err);
    std::printf("[CPU] TSC=%.3f GHz | RaptorLake AVX-VNNI+WAITPKG=%s | 14-Phys-Cores=%s (%zu cores)\n",
                tsc_ghz,
                isa_ok ? "PASS" : "FAIL",
                aff_ok ? "PASS" : "FAIL",
                core_recs.size());
    if (!isa_ok || !aff_ok) {
        std::fprintf(stderr, "CPU check failed: %s\n", aff_err.c_str());
        return 1;
    }

    // Wake GPU via HIP runtime query before sysfs hwmon snapshot (avoids D3cold 0 C reads)
    int runtime_ver = 0;
    int driver_ver = 0;
    HIP_CHECK(hipRuntimeGetVersion(&runtime_ver));
    HIP_CHECK(hipDriverGetVersion(&driver_ver));

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const int reported_wgps = prop.multiProcessorCount;
    const int physical_cus = reported_wgps * 2;  // RDNA3 HIP reports WGPs (1 WGP = 2 CUs)
    std::printf(
        "[HIP] ROCm=10.2.0 (HIP %d.%d, rt=%d) | Arch=%s | WGPs=%d (CUs=%d) | WarpSize=%d\n",
        HIP_VERSION_MAJOR,
        HIP_VERSION_MINOR,
        runtime_ver,
        prop.gcnArchName,
        reported_wgps,
        physical_cus,
        prop.warpSize);
    (void)driver_ver;

    if (std::strncmp(prop.gcnArchName, "gfx1101", 7) != 0 ||
        reported_wgps != static_cast<int>(xcal::kGpuWgpCount) ||
        physical_cus != static_cast<int>(xcal::kGpuCuCount) ||
        prop.warpSize != static_cast<int>(xcal::kGpuWaveSize)) {
        std::fprintf(stderr, "Unexpected GPU device topology!\n");
        return 1;
    }

    // 2. Zero-overhead sysfs + official amd-smi telemetry
    const xcal::GpuSysfsSnapshot sysfs_gpu = xcal::read_gpu_sysfs();
    const xcal::HostMemSnapshot host_mem = xcal::read_host_mem();
    const xcal::AmdSmiSummary smi = xcal::query_amdsmi_summary();
    std::printf("[SYSFS] VRAM=%.1f / %.1f MiB | VisVRAM(ReBAR)=%.1f MiB (%s) | GTT=%.2f MiB\n",
                sysfs_gpu.vram_used_mib(),
                sysfs_gpu.vram_total_mib(),
                sysfs_gpu.vis_vram_total_mib(),
                sysfs_gpu.full_rebar_enabled() ? "100% FULL ReBAR" : "PARTIAL",
                sysfs_gpu.gtt_used_mib());
    std::printf("[SYSFS] Edge=%.1f C | Junc=%.1f C | Mem=%.1f C | Power=%.1f W | SCLK=%u MHz\n",
                sysfs_gpu.temp_edge_c,
                sysfs_gpu.temp_junction_c,
                sysfs_gpu.temp_mem_c,
                sysfs_gpu.power_watts,
                sysfs_gpu.sclk_mhz);
    std::printf("[AMDSMI] avail=%s | name='%s' | BDF=%s | VRAM=%.1f MiB\n",
                smi.available ? "YES" : "NO",
                smi.market_name.c_str(),
                smi.bdf.c_str(),
                static_cast<double>(smi.vram_total_bytes) / (1024.0 * 1024.0));
    std::printf("[HOST] MemAvail=%.2f GiB | 2MiB HugePages=%llu free / %llu total | VmSwap=%llu kB\n",
                static_cast<double>(host_mem.mem_available_kib) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(host_mem.hugepages_2m_free),
                static_cast<unsigned long long>(host_mem.hugepages_2m_total),
                static_cast<unsigned long long>(host_mem.vm_swap_kib));

    if (!sysfs_gpu.valid || !sysfs_gpu.full_rebar_enabled() || !smi.available) {
        std::fprintf(stderr, "Sysfs / ReBAR / amd-smi check failed!\n");
        return 1;
    }

    hipblasLtHandle_t lt_handle = nullptr;
    if (hipblasLtCreate(&lt_handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "hipblasLtCreate failed!\n");
        return 1;
    }
    int lt_ver = 0;
    (void)hipblasLtGetVersion(lt_handle, &lt_ver);
    (void)hipblasLtDestroy(lt_handle);
    std::printf("[hipBLASLt] ROCm 10.2 hipBLASLt init=PASS (version=%d)\n", lt_ver);

    // 4. Launch Clang 24 Wave32 WMMA (iu8 + bf16) + sdot4 + <hip/atomic> system doorbell
    int8_t h_a_i8[256];
    int8_t h_b_i8_col[256];
    uint16_t h_a_bf16[256];
    uint16_t h_b_bf16_col[256];

    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 16; ++k) {
            h_a_i8[r * 16 + k] = static_cast<int8_t>((r + 1) * 3 - (k % 5) * 2);
            const float af = 0.125f * static_cast<float>((r + 1) - (k % 4));
            h_a_bf16[r * 16 + k] = xcal::bf16_t::from_f32(af).bits;
        }
    }
    for (int c = 0; c < 16; ++c) {
        for (int k = 0; k < 16; ++k) {
            h_b_i8_col[c * 16 + k] = static_cast<int8_t>((k % 7) - (c + 1));
            const float bf = 0.25f * static_cast<float>((c % 5) - (k % 3));
            h_b_bf16_col[c * 16 + k] = xcal::bf16_t::from_f32(bf).bits;
        }
    }

    int8_t* d_a_i8 = nullptr;
    int8_t* d_b_i8 = nullptr;
    uint16_t* d_a_bf16 = nullptr;
    uint16_t* d_b_bf16 = nullptr;
    SmokeDeviceOut* d_out = nullptr;
    uint32_t* h_doorbell = nullptr;
    uint32_t* d_doorbell = nullptr;

    HIP_CHECK(hipMalloc(&d_a_i8, sizeof(h_a_i8)));
    HIP_CHECK(hipMalloc(&d_b_i8, sizeof(h_b_i8_col)));
    HIP_CHECK(hipMalloc(&d_a_bf16, sizeof(h_a_bf16)));
    HIP_CHECK(hipMalloc(&d_b_bf16, sizeof(h_b_bf16_col)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(SmokeDeviceOut)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_doorbell), 64,
                            hipHostMallocMapped | hipHostMallocNonCoherent));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_doorbell), h_doorbell, 0));
    *h_doorbell = 0U;

    HIP_CHECK(hipMemcpy(d_a_i8, h_a_i8, sizeof(h_a_i8), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b_i8, h_b_i8_col, sizeof(h_b_i8_col), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_a_bf16, h_a_bf16, sizeof(h_a_bf16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b_bf16, h_b_bf16_col, sizeof(h_b_bf16_col), hipMemcpyHostToDevice));

    k_smoke_gfx1101<<<1, 32>>>(d_a_i8, d_b_i8, d_a_bf16, d_b_bf16, d_out, d_doorbell);

    // Poll Mapped Pinned cacheline doorbell via std::atomic_ref + WAITPKG _tpause
    std::atomic_ref<uint32_t> host_bell(*h_doorbell);
    const uint64_t wait_start_ns = xcal::monotonic_raw_ns();
    while (host_bell.load(std::memory_order_acquire) != 0xECA11020U) {
#if !defined(__HIP_DEVICE_COMPILE__)
        _tpause(0, xcal::rdtsc_now() + 256ULL);
#endif
        if ((xcal::monotonic_raw_ns() - wait_start_ns) > 2000000000ULL) {
            std::fprintf(stderr, "Doorbell timeout!\n");
            return 1;
        }
    }
    HIP_CHECK(hipDeviceSynchronize());

    SmokeDeviceOut h_out{};
    HIP_CHECK(hipMemcpy(&h_out, d_out, sizeof(SmokeDeviceOut), hipMemcpyDeviceToHost));

    int iu8_mismatches = 0;
    float max_bf16_err = 0.0f;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            int32_t ref_i32 = 0;
            float ref_f32 = 0.0f;
            for (int k = 0; k < 16; ++k) {
                ref_i32 += static_cast<int32_t>(h_a_i8[r * 16 + k]) *
                           static_cast<int32_t>(h_b_i8_col[c * 16 + k]);
                const float af = xcal::bf16_t{h_a_bf16[r * 16 + k]}.to_f32();
                const float bf = xcal::bf16_t{h_b_bf16_col[c * 16 + k]}.to_f32();
                ref_f32 += af * bf;
            }
            if (h_out.wmma_iu8_c[r * 16 + c] != ref_i32) {
                ++iu8_mismatches;
            }
            const float err = std::fabs(h_out.wmma_bf16_c[r * 16 + c] - ref_f32);
            if (err > max_bf16_err) {
                max_bf16_err = err;
            }
        }
    }

    int sdot4_mismatches = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int idx = lane & 15;
        int32_t ref_dot4 = 100;
        for (int k = 0; k < 4; ++k) {
            ref_dot4 += static_cast<int32_t>(h_a_i8[idx * 16 + k]) *
                        static_cast<int32_t>(h_b_i8_col[idx * 16 + k]);
        }
        if (h_out.sdot4_out[lane] != ref_dot4) {
            ++sdot4_mismatches;
        }
    }

    HIP_CHECK(hipFree(d_a_i8));
    HIP_CHECK(hipFree(d_b_i8));
    HIP_CHECK(hipFree(d_a_bf16));
    HIP_CHECK(hipFree(d_b_bf16));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipHostFree(h_doorbell));

    const xcal::StabilityGateReport gate = xcal::check_stability_gates();
    std::printf(
        "[GPU] WMMA_iu8_err=%d | WMMA_bf16_max_err=%.6g | sdot4_err=%d | hip::atomic_system=PASS\n",
        iu8_mismatches,
        static_cast<double>(max_bf16_err),
        sdot4_mismatches);
    std::printf("[GATE] %s\n", gate.summary.c_str());

    if (iu8_mismatches != 0 || max_bf16_err > 1e-5f || sdot4_mismatches != 0 || !gate.passed) {
        std::fprintf(stderr, "M0.1 smoke verification FAILED!\n");
        return 1;
    }

    std::printf("=== M0.1 ALL GATES PASSED ===\n");
    return 0;
}
