#include "xcal/memory_arena.hpp"

#include <hip/hip_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include "xcal/telemetry.hpp"

#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif

namespace xcal {

const char* hugepage_tier_name(HugePageTier tier) noexcept {
    switch (tier) {
        case HugePageTier::kHugetlb1GiB:
            return "1GiB-Hugetlb";
        case HugePageTier::kHugetlb2MiB:
            return "2MiB-Hugetlb";
        case HugePageTier::kMadviseThp:
            return "4KiB+MADV_HUGEPAGE";
        case HugePageTier::kNone:
        default:
            return "None";
    }
}

// ============================================================================
// HugePageArena
// ============================================================================

HugePageArena::~HugePageArena() {
    release();
}

HugePageArena::HugePageArena(HugePageArena&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      offset_(std::exchange(other.offset_, 0)),
      tier_(std::exchange(other.tier_, HugePageTier::kNone)) {}

HugePageArena& HugePageArena::operator=(HugePageArena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        offset_ = std::exchange(other.offset_, 0);
        tier_ = std::exchange(other.tier_, HugePageTier::kNone);
    }
    return *this;
}

bool HugePageArena::init(std::size_t requested_bytes, bool strict_hugetlb, bool prefault_pages) {
    release();
    if (requested_bytes == 0) {
        return false;
    }

    void* ptr = MAP_FAILED;
    std::size_t mapped = 0;
    HugePageTier chosen = HugePageTier::kNone;
    std::size_t page_stride = kPageSize4KiB;

    // Tier 1: 1 GiB static Hugetlb (only attempt if kernel actually configured 1G pages)
    const HostMemSnapshot hmem = read_host_mem();
    if (hmem.hugepages_1g_free > 0) {
        const std::size_t len_1g = align_up(requested_bytes, kHugePage1GiB);
        if (len_1g <= hmem.hugepages_1g_free * kHugePage1GiB) {
            ptr = ::mmap(nullptr,
                         len_1g,
                         PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB,
                         -1,
                         0);
            if (ptr != MAP_FAILED) {
                mapped = len_1g;
                chosen = HugePageTier::kHugetlb1GiB;
                page_stride = kHugePage1GiB;
            }
        }
    }

    // Tier 2: 2 MiB static Hugetlb (16,500 pages = 32.227 GiB reserved on fengqiao-ai-pc)
    if (ptr == MAP_FAILED) {
        const std::size_t len_2m = align_up(requested_bytes, kHugePage2MiB);
        ptr = ::mmap(nullptr,
                     len_2m,
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB,
                     -1,
                     0);
        if (ptr != MAP_FAILED) {
            mapped = len_2m;
            chosen = HugePageTier::kHugetlb2MiB;
            page_stride = kHugePage2MiB;
        }
    }

    // Tier 3: 2 MiB-aligned Anonymous mmap + MADV_HUGEPAGE fallback (immediate PMD THP fault)
    if (ptr == MAP_FAILED && !strict_hugetlb) {
        const std::size_t len_thp = align_up(requested_bytes, kHugePage2MiB);
        const std::size_t over_len = len_thp + kHugePage2MiB;
        void* raw = ::mmap(nullptr,
                           over_len,
                           PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS,
                           -1,
                           0);
        if (raw != MAP_FAILED) {
            const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw);
            const std::uintptr_t aligned_addr = align_up(raw_addr, kHugePage2MiB);
            const std::size_t lead_trim = aligned_addr - raw_addr;
            const std::size_t tail_trim = kHugePage2MiB - lead_trim;
            if (lead_trim > 0) {
                (void)::munmap(raw, lead_trim);
            }
            if (tail_trim > 0) {
                (void)::munmap(reinterpret_cast<void*>(aligned_addr + len_thp), tail_trim);
            }
            ptr = reinterpret_cast<void*>(aligned_addr);
            (void)::madvise(ptr, len_thp, MADV_HUGEPAGE);
            mapped = len_thp;
            chosen = HugePageTier::kMadviseThp;
            page_stride = kHugePage2MiB;
        }
    }

    if (ptr == MAP_FAILED) {
        return false;
    }

    if (prefault_pages) {
        auto* bytes = static_cast<volatile uint8_t*>(ptr);
        const std::size_t num_pages = mapped / page_stride;
        const std::size_t n_threads = (mapped >= (1ULL << 30)) ? 8U : 1U;
        if (n_threads == 1U || num_pages < n_threads) {
            for (std::size_t p = 0; p < num_pages; ++p) {
                bytes[p * page_stride] = 0;
            }
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            const std::size_t chunk = (num_pages + n_threads - 1U) / n_threads;
            for (std::size_t t = 0; t < n_threads; ++t) {
                const std::size_t p_begin = t * chunk;
                const std::size_t p_end =
                    (p_begin + chunk < num_pages) ? (p_begin + chunk) : num_pages;
                if (p_begin >= p_end) {
                    break;
                }
                workers.emplace_back([bytes, p_begin, p_end, page_stride]() {
                    for (std::size_t p = p_begin; p < p_end; ++p) {
                        bytes[p * page_stride] = 0;
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
        }
    }

    base_ = ptr;
    capacity_ = requested_bytes;
    mapped_bytes_ = mapped;
    offset_ = 0;
    tier_ = chosen;
    return true;
}

void HugePageArena::release() noexcept {
    if (base_ != nullptr && mapped_bytes_ > 0) {
        (void)::munmap(base_, mapped_bytes_);
    }
    base_ = nullptr;
    capacity_ = 0;
    mapped_bytes_ = 0;
    offset_ = 0;
    tier_ = HugePageTier::kNone;
}

void* HugePageArena::suballoc(std::size_t bytes, std::size_t alignment) noexcept {
    if (base_ == nullptr || bytes == 0) {
        return nullptr;
    }
    const std::size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off + bytes > mapped_bytes_) {
        return nullptr;
    }
    offset_ = aligned_off + bytes;
    return static_cast<uint8_t*>(base_) + aligned_off;
}

// ============================================================================
// PinnedHostArena
// ============================================================================

PinnedHostArena::~PinnedHostArena() {
    release();
}

PinnedHostArena::PinnedHostArena(PinnedHostArena&& other) noexcept
    : host_base_(std::exchange(other.host_base_, nullptr)),
      dev_base_(std::exchange(other.dev_base_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      offset_(std::exchange(other.offset_, 0)),
      mode_(other.mode_) {}

PinnedHostArena& PinnedHostArena::operator=(PinnedHostArena&& other) noexcept {
    if (this != &other) {
        release();
        host_base_ = std::exchange(other.host_base_, nullptr);
        dev_base_ = std::exchange(other.dev_base_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        offset_ = std::exchange(other.offset_, 0);
        mode_ = other.mode_;
    }
    return *this;
}

bool PinnedHostArena::init(std::size_t bytes, PinnedMode mode) {
    release();
    if (bytes == 0) {
        return false;
    }

    const std::size_t aligned_bytes = align_up(bytes, kPageSize4KiB);
    unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
    if (mode == PinnedMode::kNonCoherentDoorbell) {
        flags = hipHostMallocMapped | hipHostMallocCoherent;
    } else if (mode == PinnedMode::kUncachedDoorbell) {
        flags = hipHostMallocMapped | hipHostMallocUncached;
    }

    void* h_ptr = nullptr;
    hipError_t err = hipHostMalloc(&h_ptr, aligned_bytes, flags);
    if (err != hipSuccess && mode == PinnedMode::kUncachedDoorbell) {
        // Fallback to coherent mapped pinned memory if uncached flag unsupported
        (void)hipGetLastError();
        err = hipHostMalloc(&h_ptr, aligned_bytes, hipHostMallocMapped | hipHostMallocCoherent);
    }
    if (err != hipSuccess || h_ptr == nullptr) {
        return false;
    }

    void* d_ptr = nullptr;
    if (hipHostGetDevicePointer(&d_ptr, h_ptr, 0) != hipSuccess) {
        (void)hipHostFree(h_ptr);
        return false;
    }

    std::memset(h_ptr, 0, aligned_bytes);
    host_base_ = h_ptr;
    dev_base_ = d_ptr;
    capacity_ = aligned_bytes;
    offset_ = 0;
    mode_ = mode;
    return true;
}

void PinnedHostArena::release() noexcept {
    if (host_base_ != nullptr) {
        (void)hipHostFree(host_base_);
    }
    host_base_ = nullptr;
    dev_base_ = nullptr;
    capacity_ = 0;
    offset_ = 0;
}

bool PinnedHostArena::suballoc(std::size_t bytes,
                               void** host_out,
                               void** dev_out,
                               std::size_t alignment) noexcept {
    if (host_base_ == nullptr || bytes == 0 || host_out == nullptr) {
        return false;
    }
    const std::size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off + bytes > capacity_) {
        return false;
    }
    offset_ = aligned_off + bytes;
    *host_out = static_cast<uint8_t*>(host_base_) + aligned_off;
    if (dev_out != nullptr) {
        *dev_out = static_cast<uint8_t*>(dev_base_) + aligned_off;
    }
    return true;
}

// ============================================================================
// VramArena
// ============================================================================

VramArena::~VramArena() {
    release();
}

VramArena::VramArena(VramArena&& other) noexcept
    : dev_base_(std::exchange(other.dev_base_, nullptr)),
      host_base_(std::exchange(other.host_base_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      offset_(std::exchange(other.offset_, 0)),
      mode_(other.mode_) {}

VramArena& VramArena::operator=(VramArena&& other) noexcept {
    if (this != &other) {
        release();
        dev_base_ = std::exchange(other.dev_base_, nullptr);
        host_base_ = std::exchange(other.host_base_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        offset_ = std::exchange(other.offset_, 0);
        mode_ = other.mode_;
    }
    return *this;
}

bool VramArena::init(std::size_t bytes,
                     VramAllocMode mode,
                     std::size_t min_free_margin_bytes) {
    release();
    if (bytes == 0) {
        return false;
    }

    const std::size_t aligned_bytes = align_up(bytes, kPageSize4KiB);

    // Enforce VRAM safety margin to guarantee zero GTT spillover
    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess) {
        if (aligned_bytes + min_free_margin_bytes > free_vram) {
            return false;
        }
    }

    void* ptr = nullptr;
    void* h_ptr = nullptr;
    if (mode == VramAllocMode::kDeviceFast) {
        if (hipMalloc(&ptr, aligned_bytes) != hipSuccess || ptr == nullptr) {
            return false;
        }
    } else {
        // ReBAR BAR0 host-visible VRAM: verify CPU virtual address mapping safely via kernel pipe
        auto is_cpu_accessible = [](void* addr) -> bool {
            if (addr == nullptr) {
                return false;
            }
            int fds[2] = {-1, -1};
            if (::pipe(fds) != 0) {
                return false;
            }
            const ssize_t nw = ::write(fds[1], addr, 8);
            uint64_t tmp = 0;
            ssize_t nr = 0;
            if (nw == 8) {
                nr = ::read(fds[0], &tmp, 8);
            }
            ::close(fds[0]);
            ::close(fds[1]);
            return nw == 8 && nr == 8;
        };

        const unsigned int try_flags[2] = {hipDeviceMallocUncached, hipDeviceMallocFinegrained};
        for (unsigned int fl : try_flags) {
            void* cand = nullptr;
            if (hipExtMallocWithFlags(&cand, aligned_bytes, fl) == hipSuccess && cand != nullptr) {
                hipPointerAttribute_t attr{};
                void* host_cand = cand;
                if (hipPointerGetAttributes(&attr, cand) == hipSuccess &&
                    attr.hostPointer != nullptr) {
                    host_cand = attr.hostPointer;
                }
                if (is_cpu_accessible(host_cand)) {
                    ptr = cand;
                    h_ptr = host_cand;
                    break;
                }
                (void)hipFree(cand);
            } else {
                (void)hipGetLastError();
            }
        }
        if (ptr == nullptr || h_ptr == nullptr) {
            return false;
        }
    }

    dev_base_ = ptr;
    host_base_ = h_ptr;
    capacity_ = aligned_bytes;
    offset_ = 0;
    mode_ = mode;
    return true;
}

void VramArena::release() noexcept {
    if (dev_base_ != nullptr) {
        (void)hipFree(dev_base_);
    }
    dev_base_ = nullptr;
    host_base_ = nullptr;
    capacity_ = 0;
    offset_ = 0;
}

void* VramArena::suballoc(std::size_t bytes, std::size_t alignment) noexcept {
    if (dev_base_ == nullptr || bytes == 0) {
        return nullptr;
    }
    const std::size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off + bytes > capacity_) {
        return nullptr;
    }
    offset_ = aligned_off + bytes;
    return static_cast<uint8_t*>(dev_base_) + aligned_off;
}

}  // namespace xcal
