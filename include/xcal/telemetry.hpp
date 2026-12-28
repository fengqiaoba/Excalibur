#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xcal/config.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace xcal {

// ============================================================================
// Cycle-Accurate & Monotonic Raw Timers
// ============================================================================

inline uint64_t rdtsc_now() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

inline uint64_t rdtscp_now(uint32_t* aux_out = nullptr) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int aux = 0;
    const uint64_t tsc = __rdtscp(&aux);
    if (aux_out != nullptr) {
        *aux_out = aux;
    }
    return tsc;
#else
    if (aux_out != nullptr) {
        *aux_out = 0;
    }
    return 0;
#endif
}

uint64_t monotonic_raw_ns() noexcept;
double calibrate_tsc_ghz(uint32_t sample_ms = 10) noexcept;

// ============================================================================
// Zero-Overhead /sys/class/drm/card1 + /proc Telemetry Snapshots
// ============================================================================

struct GpuSysfsSnapshot {
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t vis_vram_used_bytes = 0;
    uint64_t vis_vram_total_bytes = 0;
    uint64_t gtt_used_bytes = 0;
    uint64_t gtt_total_bytes = 0;
    uint32_t sclk_mhz = 0;
    uint32_t mclk_mhz = 0;
    double temp_edge_c = 0.0;
    double temp_junction_c = 0.0;
    double temp_mem_c = 0.0;
    double power_watts = 0.0;
    bool valid = false;

    double vram_used_mib() const noexcept {
        return static_cast<double>(vram_used_bytes) / (1024.0 * 1024.0);
    }
    double vram_total_mib() const noexcept {
        return static_cast<double>(vram_total_bytes) / (1024.0 * 1024.0);
    }
    double vis_vram_total_mib() const noexcept {
        return static_cast<double>(vis_vram_total_bytes) / (1024.0 * 1024.0);
    }
    double gtt_used_mib() const noexcept {
        return static_cast<double>(gtt_used_bytes) / (1024.0 * 1024.0);
    }
    bool full_rebar_enabled() const noexcept {
        return vram_total_bytes > 0 && vis_vram_total_bytes >= vram_total_bytes;
    }
};

struct HostMemSnapshot {
    uint64_t vm_rss_kib = 0;
    uint64_t vm_swap_kib = 0;
    uint64_t mem_total_kib = 0;
    uint64_t mem_available_kib = 0;
    uint64_t hugepages_2m_total = 0;
    uint64_t hugepages_2m_free = 0;
    uint64_t hugepages_1g_total = 0;
    uint64_t hugepages_1g_free = 0;
};

struct AmdSmiSummary {
    bool available = false;
    std::string market_name;
    std::string bdf;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t vis_vram_total_bytes = 0;
    uint64_t gtt_used_bytes = 0;
};

struct StabilityGateReport {
    bool passed = false;
    bool gtt_ok = false;
    bool swap_ok = false;
    uint64_t gtt_used_bytes = 0;
    uint64_t vm_swap_kib = 0;
    std::string summary;
};

GpuSysfsSnapshot read_gpu_sysfs(const char* card_dev_dir = "/sys/class/drm/card1/device");
HostMemSnapshot read_host_mem();
AmdSmiSummary query_amdsmi_summary();
StabilityGateReport check_stability_gates(
    uint64_t max_gtt_bytes = kGpuGttHardGateBytes,
    const char* card_dev_dir = "/sys/class/drm/card1/device");

// ============================================================================
// CPU Thread Pinning & 14-Physical-Core Affinity Verification
// ============================================================================

bool pin_current_thread(int logical_cpu_id) noexcept;
int current_logical_cpu() noexcept;

struct CoreAffinityRecord {
    int requested_cpu = -1;
    int observed_cpu = -1;
    int physical_core_id = -1;
    std::string thread_siblings;
    bool ok = false;
};

bool verify_physical_cores_affinity(
    std::vector<CoreAffinityRecord>* records_out = nullptr,
    std::string* err_out = nullptr);

}  // namespace xcal
