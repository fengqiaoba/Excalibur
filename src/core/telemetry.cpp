#include "xcal/telemetry.hpp"

#include <amd_smi/amdsmi.h>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>

namespace xcal {

namespace {

bool read_first_line(const std::string& path, std::string* out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    return static_cast<bool>(std::getline(ifs, *out));
}

bool read_u64_file(const std::string& path, uint64_t* out) {
    std::string line;
    if (!read_first_line(path, &line)) {
        return false;
    }
    const char* begin = line.data();
    const char* end = begin + line.size();
    while (begin < end && (*begin == ' ' || *begin == '\t')) {
        ++begin;
    }
    uint64_t val = 0;
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{}) {
        return false;
    }
    *out = val;
    return true;
}

uint32_t parse_active_dpm_mhz(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return 0;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.find('*') == std::string::npos) {
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const char* p = line.c_str() + colon + 1;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        char* endp = nullptr;
        const unsigned long mhz = std::strtoul(p, &endp, 10);
        if (endp != p) {
            return static_cast<uint32_t>(mhz);
        }
    }
    return 0;
}

std::string find_first_hwmon_dir(const std::string& card_dev_dir) {
    const std::string base = card_dev_dir + "/hwmon";
    DIR* dir = opendir(base.c_str());
    if (dir == nullptr) {
        return {};
    }
    std::string found;
    while (struct dirent* ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "hwmon", 5) == 0) {
            found = base + "/" + ent->d_name;
            break;
        }
    }
    closedir(dir);
    return found;
}

}  // namespace

uint64_t monotonic_raw_ns() noexcept {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

double calibrate_tsc_ghz(uint32_t sample_ms) noexcept {
    const uint64_t t0_ns = monotonic_raw_ns();
    const uint64_t c0 = rdtscp_now();
    const uint64_t target_ns = static_cast<uint64_t>(sample_ms) * 1000000ULL;
    while ((monotonic_raw_ns() - t0_ns) < target_ns) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    const uint64_t c1 = rdtscp_now();
    const uint64_t t1_ns = monotonic_raw_ns();
    const uint64_t dt_ns = (t1_ns > t0_ns) ? (t1_ns - t0_ns) : 1ULL;
    return static_cast<double>(c1 - c0) / static_cast<double>(dt_ns);
}

GpuSysfsSnapshot read_gpu_sysfs(const char* card_dev_dir) {
    GpuSysfsSnapshot snap{};
    const std::string base(card_dev_dir ? card_dev_dir : "/sys/class/drm/card1/device");

    const bool ok_vram = read_u64_file(base + "/mem_info_vram_used", &snap.vram_used_bytes) &&
                         read_u64_file(base + "/mem_info_vram_total", &snap.vram_total_bytes);
    if (!ok_vram) {
        return snap;
    }
    snap.valid = true;

    (void)read_u64_file(base + "/mem_info_vis_vram_used", &snap.vis_vram_used_bytes);
    (void)read_u64_file(base + "/mem_info_vis_vram_total", &snap.vis_vram_total_bytes);
    (void)read_u64_file(base + "/mem_info_gtt_used", &snap.gtt_used_bytes);
    (void)read_u64_file(base + "/mem_info_gtt_total", &snap.gtt_total_bytes);

    snap.sclk_mhz = parse_active_dpm_mhz(base + "/pp_dpm_sclk");
    snap.mclk_mhz = parse_active_dpm_mhz(base + "/pp_dpm_mclk");

    const std::string hwmon = find_first_hwmon_dir(base);
    if (!hwmon.empty()) {
        uint64_t raw = 0;
        if (read_u64_file(hwmon + "/temp1_input", &raw)) {
            snap.temp_edge_c = static_cast<double>(raw) / 1000.0;
        }
        if (read_u64_file(hwmon + "/temp2_input", &raw)) {
            snap.temp_junction_c = static_cast<double>(raw) / 1000.0;
        }
        if (read_u64_file(hwmon + "/temp3_input", &raw)) {
            snap.temp_mem_c = static_cast<double>(raw) / 1000.0;
        }
        if (read_u64_file(hwmon + "/power1_average", &raw) ||
            read_u64_file(hwmon + "/power1_input", &raw)) {
            snap.power_watts = static_cast<double>(raw) / 1000000.0;
        }
        if (snap.sclk_mhz == 0 && read_u64_file(hwmon + "/freq1_input", &raw)) {
            snap.sclk_mhz = static_cast<uint32_t>(raw / 1000000ULL);
        }
        if (snap.mclk_mhz == 0 && read_u64_file(hwmon + "/freq2_input", &raw)) {
            snap.mclk_mhz = static_cast<uint32_t>(raw / 1000000ULL);
        }
    }
    return snap;
}

HostMemSnapshot read_host_mem() {
    HostMemSnapshot snap{};
    {
        std::ifstream ifs("/proc/self/status");
        std::string key;
        while (ifs >> key) {
            if (key == "VmRSS:") {
                ifs >> snap.vm_rss_kib;
            } else if (key == "VmSwap:") {
                ifs >> snap.vm_swap_kib;
            }
            std::string rest;
            std::getline(ifs, rest);
        }
    }
    {
        std::ifstream ifs("/proc/meminfo");
        std::string key;
        while (ifs >> key) {
            if (key == "MemTotal:") {
                ifs >> snap.mem_total_kib;
            } else if (key == "MemAvailable:") {
                ifs >> snap.mem_available_kib;
            } else if (key == "HugePages_Total:") {
                ifs >> snap.hugepages_2m_total;
            } else if (key == "HugePages_Free:") {
                ifs >> snap.hugepages_2m_free;
            }
            std::string rest;
            std::getline(ifs, rest);
        }
    }
    (void)read_u64_file(
        "/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages",
        &snap.hugepages_1g_total);
    (void)read_u64_file(
        "/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages",
        &snap.hugepages_1g_free);
    return snap;
}

AmdSmiSummary query_amdsmi_summary() {
    AmdSmiSummary out{};
    if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) {
        return out;
    }

    uint32_t socket_count = 0;
    if (amdsmi_get_socket_handles(&socket_count, nullptr) == AMDSMI_STATUS_SUCCESS &&
        socket_count > 0) {
        std::vector<amdsmi_socket_handle> sockets(socket_count);
        if (amdsmi_get_socket_handles(&socket_count, sockets.data()) == AMDSMI_STATUS_SUCCESS) {
            for (uint32_t s = 0; s < socket_count && !out.available; ++s) {
                uint32_t proc_count = 0;
                if (amdsmi_get_processor_handles(sockets[s], &proc_count, nullptr) !=
                        AMDSMI_STATUS_SUCCESS ||
                    proc_count == 0) {
                    continue;
                }
                std::vector<amdsmi_processor_handle> procs(proc_count);
                if (amdsmi_get_processor_handles(sockets[s], &proc_count, procs.data()) !=
                    AMDSMI_STATUS_SUCCESS) {
                    continue;
                }
                amdsmi_processor_handle gpu = procs[0];
                amdsmi_asic_info_t asic{};
                if (amdsmi_get_gpu_asic_info(gpu, &asic) == AMDSMI_STATUS_SUCCESS) {
                    out.market_name = asic.market_name;
                    out.available = true;
                }
                uint64_t bdf_id = 0;
                if (amdsmi_get_gpu_bdf_id(gpu, &bdf_id) == AMDSMI_STATUS_SUCCESS) {
                    char buf[32];
                    const unsigned domain = static_cast<unsigned>((bdf_id >> 32) & 0xffffU);
                    const unsigned bus = static_cast<unsigned>((bdf_id >> 8) & 0xffU);
                    const unsigned dev = static_cast<unsigned>((bdf_id >> 3) & 0x1fU);
                    const unsigned func = static_cast<unsigned>(bdf_id & 0x7U);
                    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%u", domain, bus, dev, func);
                    out.bdf = buf;
                }
                (void)amdsmi_get_gpu_memory_total(gpu, AMDSMI_MEM_TYPE_VRAM, &out.vram_total_bytes);
                (void)amdsmi_get_gpu_memory_usage(gpu, AMDSMI_MEM_TYPE_VRAM, &out.vram_used_bytes);
                (void)amdsmi_get_gpu_memory_total(
                    gpu, AMDSMI_MEM_TYPE_VIS_VRAM, &out.vis_vram_total_bytes);
                (void)amdsmi_get_gpu_memory_usage(gpu, AMDSMI_MEM_TYPE_GTT, &out.gtt_used_bytes);
            }
        }
    }

    (void)amdsmi_shut_down();
    return out;
}

StabilityGateReport check_stability_gates(uint64_t max_gtt_bytes, const char* card_dev_dir) {
    const GpuSysfsSnapshot gpu = read_gpu_sysfs(card_dev_dir);
    const HostMemSnapshot host = read_host_mem();

    StabilityGateReport rep{};
    rep.gtt_used_bytes = gpu.gtt_used_bytes;
    rep.vm_swap_kib = host.vm_swap_kib;
    rep.gtt_ok = gpu.valid && (gpu.gtt_used_bytes < max_gtt_bytes);
    rep.swap_ok = (host.vm_swap_kib == 0);
    rep.passed = rep.gtt_ok && rep.swap_ok;

    char buf[256];
    std::snprintf(
        buf,
        sizeof(buf),
        "GTT=%.2f MiB (limit %.2f MiB, %s), VmSwap=%llu kB (%s)",
        gpu.gtt_used_mib(),
        static_cast<double>(max_gtt_bytes) / (1024.0 * 1024.0),
        rep.gtt_ok ? "PASS" : "FAIL",
        static_cast<unsigned long long>(host.vm_swap_kib),
        rep.swap_ok ? "PASS" : "FAIL");
    rep.summary = buf;
    return rep;
}

bool pin_current_thread(int logical_cpu_id) noexcept {
    if (logical_cpu_id < 0 || logical_cpu_id >= CPU_SETSIZE) {
        return false;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(logical_cpu_id, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0;
}

int current_logical_cpu() noexcept {
    return sched_getcpu();
}

bool verify_physical_cores_affinity(
    std::vector<CoreAffinityRecord>* records_out,
    std::string* err_out) {
    std::vector<CoreAffinityRecord> records;
    records.reserve(kCpuAllPhysicalCores.size());
    std::set<int> unique_phys_cores;

    for (int cpu_id : kCpuAllPhysicalCores) {
        CoreAffinityRecord rec{};
        rec.requested_cpu = cpu_id;

        std::thread probe([&rec, cpu_id]() {
            if (!pin_current_thread(cpu_id)) {
                rec.ok = false;
                return;
            }
            rec.observed_cpu = current_logical_cpu();
            const std::string topo_dir =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/topology";
            uint64_t phys_id = 0;
            if (read_u64_file(topo_dir + "/core_id", &phys_id)) {
                rec.physical_core_id = static_cast<int>(phys_id);
            }
            (void)read_first_line(topo_dir + "/thread_siblings_list", &rec.thread_siblings);
            rec.ok = (rec.observed_cpu == cpu_id) && (rec.physical_core_id >= 0);
        });
        probe.join();

        if (!rec.ok) {
            if (err_out != nullptr) {
                *err_out = "Failed to pin or observe thread on logical CPU " +
                           std::to_string(cpu_id);
            }
            if (records_out != nullptr) {
                *records_out = std::move(records);
            }
            return false;
        }
        if (!unique_phys_cores.insert(rec.physical_core_id).second) {
            if (err_out != nullptr) {
                *err_out = "Duplicate physical core_id detected for logical CPU " +
                           std::to_string(cpu_id);
            }
            if (records_out != nullptr) {
                *records_out = std::move(records);
            }
            return false;
        }
        records.push_back(std::move(rec));
    }

    if (records_out != nullptr) {
        *records_out = std::move(records);
    }
    return unique_phys_cores.size() == kCpuAllPhysicalCores.size();
}

}  // namespace xcal
