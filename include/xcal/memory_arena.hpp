#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "xcal/config.hpp"
#include "xcal/types.hpp"

namespace xcal {

enum class HugePageTier : uint8_t {
    kNone = 0,
    kHugetlb1GiB = 1,
    kHugetlb2MiB = 2,
    kMadviseThp = 3,
};

const char* hugepage_tier_name(HugePageTier tier) noexcept;

// ============================================================================
// 1. Host HugePage Arena (1 GiB Hugetlb -> 2 MiB Hugetlb -> THP Fallback)
// ============================================================================

class HugePageArena {
public:
    HugePageArena() noexcept = default;
    ~HugePageArena();

    HugePageArena(const HugePageArena&) = delete;
    HugePageArena& operator=(const HugePageArena&) = delete;
    HugePageArena(HugePageArena&& other) noexcept;
    HugePageArena& operator=(HugePageArena&& other) noexcept;

    // If strict_hugetlb is true, refuses THP fallback when static 1G/2M hugepages fail.
    bool init(std::size_t requested_bytes, bool strict_hugetlb = false, bool prefault_pages = true);
    void release() noexcept;

    void* suballoc(std::size_t bytes, std::size_t alignment = kGpuSectorAlignBytes) noexcept;
    void reset_cursor() noexcept { offset_ = 0; }

    void* base() const noexcept { return base_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return offset_; }
    HugePageTier tier() const noexcept { return tier_; }

private:
    void* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t offset_ = 0;
    HugePageTier tier_ = HugePageTier::kNone;
};

// ============================================================================
// 2. Pinned Host Arena (PCIe 4.0 x16 DMA Staging & Zero-Sync Mapped Doorbells)
// ============================================================================

enum class PinnedMode : uint8_t {
    kCachedDma = 0,          // hipHostMallocPortable | hipHostMallocMapped (fast CPU R/W + SDMA)
    kNonCoherentDoorbell = 1, // hipHostMallocMapped | hipHostMallocNonCoherent
    kUncachedDoorbell = 2,   // hipHostMallocMapped | hipHostMallocUncached (system-scope atomics)
};

class PinnedHostArena {
public:
    PinnedHostArena() noexcept = default;
    ~PinnedHostArena();

    PinnedHostArena(const PinnedHostArena&) = delete;
    PinnedHostArena& operator=(const PinnedHostArena&) = delete;
    PinnedHostArena(PinnedHostArena&& other) noexcept;
    PinnedHostArena& operator=(PinnedHostArena&& other) noexcept;

    bool init(std::size_t bytes, PinnedMode mode = PinnedMode::kCachedDma);
    void release() noexcept;

    bool suballoc(std::size_t bytes,
                  void** host_out,
                  void** dev_out = nullptr,
                  std::size_t alignment = kGpuSectorAlignBytes) noexcept;
    void reset_cursor() noexcept { offset_ = 0; }

    void* host_base() const noexcept { return host_base_; }
    void* device_base() const noexcept { return dev_base_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return offset_; }
    PinnedMode mode() const noexcept { return mode_; }

private:
    void* host_base_ = nullptr;
    void* dev_base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
    PinnedMode mode_ = PinnedMode::kCachedDma;
};

// ============================================================================
// 3. Static GPU VRAM & 16 GiB ReBAR Device Arena
// ============================================================================

enum class VramAllocMode : uint8_t {
    kDeviceFast = 0,         // Standard hipMalloc (MALL + L2 cached)
    kRebarHostVisible = 1,   // Host-mapped BAR0 VRAM (CPU direct write via MOVDIR64B/AVX2)
};

class VramArena {
public:
    VramArena() noexcept = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;
    VramArena(VramArena&& other) noexcept;
    VramArena& operator=(VramArena&& other) noexcept;

    bool init(std::size_t bytes,
              VramAllocMode mode = VramAllocMode::kDeviceFast,
              std::size_t min_free_margin_bytes = kGpuVramSafetyMarginBytes);
    void release() noexcept;

    void* suballoc(std::size_t bytes, std::size_t alignment = kGpuSectorAlignBytes) noexcept;
    void reset_cursor() noexcept { offset_ = 0; }

    void* device_base() const noexcept { return dev_base_; }
    void* rebar_host_base() const noexcept { return host_base_; }
    bool is_host_accessible() const noexcept { return host_base_ != nullptr; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return offset_; }
    VramAllocMode mode() const noexcept { return mode_; }

private:
    void* dev_base_ = nullptr;
    void* host_base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
    VramAllocMode mode_ = VramAllocMode::kDeviceFast;
};

}  // namespace xcal
