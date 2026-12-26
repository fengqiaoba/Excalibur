#include "xcal/prefix_cache.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>

#include <algorithm>
#include <limits>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <utility>

#include "xcal/pack_format.hpp"
#include "xcal/cpu_pool.hpp"
#include "xcal/telemetry.hpp"

namespace xcal {

namespace {

inline constexpr std::size_t kGdnMatrixElemsPerLayer =
    static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim;  // 524,288 floats = 2 MiB
inline constexpr std::size_t kHydrationPageAlign = 4096;

// The shared two-slot DMA ring remains bounded. Use the engine's idle P/E
// workers for large copies to feed SDMA at the available DRAM bandwidth.
inline constexpr std::size_t kDmaCopyTileBytes = 128ULL * 1024ULL;
void copy_dma_bounce(void* dst, const void* src, std::size_t bytes, CpuThreadPool* pool) noexcept {
    if (pool == nullptr || !pool->is_running() || bytes < (1ULL << 20)) {
        std::memcpy(dst, src, bytes);
        return;
    }
    struct CopyJob {
        uint8_t* dst;
        const uint8_t* src;
        std::size_t bytes;
    } job{static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes};
    auto copy_tile = [](uint32_t tile, uint32_t, bool, void* ctx) {
        const auto& j = *static_cast<CopyJob*>(ctx);
        const std::size_t off = static_cast<std::size_t>(tile) * kDmaCopyTileBytes;
        std::memcpy(j.dst + off, j.src + off, std::min(kDmaCopyTileBytes, j.bytes - off));
    };
    pool->run_tiles(copy_tile, &job, static_cast<uint32_t>((bytes + kDmaCopyTileBytes - 1U) / kDmaCopyTileBytes));
}
inline constexpr std::size_t kIoStripBytes = 4ULL * 1024 * 1024;  // 4 MiB L3-friendly I/O strip

inline constexpr uint32_t kHydFlagHasHostKv = 1U << 0;
inline constexpr uint32_t kHydFlagHasLastHNextn = 1U << 1;
inline constexpr uint32_t kHydFlagKvInt8 = 1U << 2;

enum HydrationSectionId : uint32_t {
    kSecTokens = 0,
    kSecMtpPending = 1,
    kSecGdnS = 2,
    kSecGdnConv = 3,
    kSecPleConv = 4,
    kSecQsaIdxPool = 5,
    kSecQsaIdxTail = 6,
    kSecQsaVramK = 7,
    kSecQsaVramV = 8,
    kSecHostKvK = 9,
    kSecHostKvV = 10,
    kSecLastHNextn = 11,
    kSecCount = 12,
};

struct HydrationSectionDesc {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t crc64 = 0;
};
static_assert(sizeof(HydrationSectionDesc) == 24);

struct alignas(64) HydrationFileHeader {
    char magic[8] = {};
    uint32_t format_version = kHydrationFormatVersion;
    uint32_t flags = 0;
    uint64_t model_fingerprint = 0;

    uint32_t seq_len = 0;
    uint32_t mtp_kv_len = 0;
    uint32_t vram_kv_window = 0;
    uint32_t active_vram_kv = 0;
    uint32_t active_pool_blocks = 0;
    uint32_t num_qsa_layers = 0;
    uint32_t gdn_conv_channels = 0;
    uint32_t ple_conv_channels = 0;
    uint32_t mtp_pending_count = 0;
    uint32_t kv_precision = 0;  // 0 = FP16 (1024 B/tok), 1 = INT8 Q8_0 (544 B/tok)

    uint64_t total_file_bytes = 0;
    uint64_t created_ns = 0;
    uint8_t prefix_sha256[32] = {};

    HydrationSectionDesc sections[16] = {};
    uint64_t idx_pool_layer_crc[16] = {};
    uint64_t vram_k_layer_crc[16] = {};
    uint64_t vram_v_layer_crc[16] = {};
    uint64_t host_k_layer_crc[16] = {};
    uint64_t host_v_layer_crc[16] = {};

    uint8_t reserved_pad[2952] = {};
    uint64_t header_crc64 = 0;
};
static_assert(sizeof(HydrationFileHeader) == 4096);

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

bool ensure_directory_recursive(const std::string& dir_path) {
    if (dir_path.empty()) {
        return false;
    }
    std::string acc;
    acc.reserve(dir_path.size() + 2);
    for (std::size_t i = 0; i < dir_path.size(); ++i) {
        acc.push_back(dir_path[i]);
        if ((dir_path[i] == '/' && i > 0) || (i + 1 == dir_path.size())) {
            struct stat st{};
            if (::stat(acc.c_str(), &st) != 0) {
                if (::mkdir(acc.c_str(), 0700) != 0 && ::stat(acc.c_str(), &st) != 0) {
                    return false;
                }
            }
        }
    }
    (void)::chmod(dir_path.c_str(), 0700);
    return true;
}

bool safe_align_up_u64(uint64_t v, uint64_t align, uint64_t* out) noexcept {
    if (align == 0ULL || (align & (align - 1ULL)) != 0ULL) {
        return false;
    }
    const uint64_t mask = align - 1ULL;
    if (v > UINT64_MAX - mask) {
        return false;
    }
    *out = (v + mask) & ~mask;
    return true;
}

bool validate_hydration_header(const HydrationFileHeader& hdr,
                               uint64_t file_size,
                               const StateManager* opt_sm,
                               std::string* err_out) {
    if (file_size < sizeof(HydrationFileHeader)) {
        return set_err(err_out, "Truncated NVMe session header");
    }
    if (std::memcmp(hdr.magic, kHydrationMagic.data(), kHydrationMagic.size()) != 0 ||
        hdr.format_version != kHydrationFormatVersion) {
        return set_err(err_out, "Invalid magic or format version in NVMe session");
    }
    const uint64_t expect_hdr_crc =
        crc64_ecma(&hdr, sizeof(HydrationFileHeader) - sizeof(uint64_t), 0);
    if (expect_hdr_crc != hdr.header_crc64) {
        return set_err(err_out, "Header CRC64 mismatch in NVMe session");
    }
    constexpr uint32_t kKnownFlags = kHydFlagHasHostKv | kHydFlagHasLastHNextn | kHydFlagKvInt8;
    if ((hdr.flags & ~kKnownFlags) != 0U || hdr.kv_precision > 1U) {
        return set_err(err_out, "Invalid flags or kv_precision in NVMe session header");
    }
    const bool flag_int8 = (hdr.flags & kHydFlagKvInt8) != 0U;
    if ((hdr.kv_precision == 1U) != flag_int8) {
        return set_err(err_out, "Inconsistent kv_precision and flags in NVMe session header");
    }

    const uint32_t max_seq_lim =
        (opt_sm != nullptr) ? opt_sm->max_seq_len() : kTargetMaxContext;
    if (hdr.seq_len == 0U || hdr.seq_len > max_seq_lim ||
        hdr.mtp_kv_len > hdr.seq_len ||
        hdr.vram_kv_window == 0U || hdr.vram_kv_window > kTargetMaxContext ||
        hdr.active_vram_kv != std::min(hdr.seq_len, hdr.vram_kv_window) ||
        hdr.active_pool_blocks != (hdr.seq_len / kIndexerPoolStride) ||
        hdr.num_qsa_layers == 0U || hdr.num_qsa_layers > 16U ||
        hdr.gdn_conv_channels == 0U || hdr.gdn_conv_channels > kGdnConvChannels * 4U ||
        hdr.ple_conv_channels == 0U || hdr.ple_conv_channels > kHcTotalWidth * 4U ||
        hdr.mtp_pending_count > hdr.seq_len) {
        return set_err(err_out, "Invalid dimensions or bounds in NVMe session header");
    }

    if (opt_sm != nullptr) {
        if (hdr.kv_precision != static_cast<uint32_t>(opt_sm->kv_precision())) {
            return set_err(err_out,
                           std::string("KV precision mismatch in NVMe session (file=") +
                               ((hdr.kv_precision == 1U) ? "int8" : "fp16") + ", engine=" +
                               kv_precision_name(opt_sm->kv_precision()) + ")");
        }
        if (hdr.vram_kv_window != opt_sm->vram_kv_window() ||
            hdr.num_qsa_layers != opt_sm->num_qsa_layers() ||
            hdr.gdn_conv_channels != opt_sm->config().gdn_conv_channels ||
            hdr.ple_conv_channels != opt_sm->config().ple_conv_channels) {
            return set_err(err_out, "StateManager dimensions incompatible with NVMe session");
        }
    }

    const bool has_host_kv = (hdr.flags & kHydFlagHasHostKv) != 0U;
    const bool has_last_h = (hdr.flags & kHydFlagHasLastHNextn) != 0U;
    const uint64_t cell_bytes = kv_cell_bytes(static_cast<KvPrecision>(hdr.kv_precision));

    const uint64_t exp_bytes[kSecCount] = {
        static_cast<uint64_t>(hdr.seq_len) * sizeof(int32_t),                                    // kSecTokens
        static_cast<uint64_t>(hdr.mtp_pending_count) * sizeof(MtpPendingRefresh),                // kSecMtpPending
        static_cast<uint64_t>(kNumGdnLayers) * kGdnMatrixElemsPerLayer * sizeof(float),          // kSecGdnS
        static_cast<uint64_t>(kNumGdnLayers) * kConvHistoryRingSlots * hdr.gdn_conv_channels *
            sizeof(float),                                                                        // kSecGdnConv
        static_cast<uint64_t>(kConvHistoryRingSlots) * hdr.ple_conv_channels * sizeof(float),    // kSecPleConv
        static_cast<uint64_t>(hdr.num_qsa_layers) * hdr.active_pool_blocks * kIndexerDim *
            sizeof(fp16_t),                                                                       // kSecQsaIdxPool
        static_cast<uint64_t>(hdr.num_qsa_layers) * kIndexerTailSlots * kIndexerDim *
            sizeof(fp16_t),                                                                       // kSecQsaIdxTail
        static_cast<uint64_t>(hdr.num_qsa_layers) * hdr.active_vram_kv * cell_bytes,             // kSecQsaVramK
        static_cast<uint64_t>(hdr.num_qsa_layers) * hdr.active_vram_kv * cell_bytes,             // kSecQsaVramV
        has_host_kv ? (static_cast<uint64_t>(hdr.num_qsa_layers) * hdr.seq_len * cell_bytes) : 0ULL,  // kSecHostKvK
        has_host_kv ? (static_cast<uint64_t>(hdr.num_qsa_layers) * hdr.seq_len * cell_bytes) : 0ULL,  // kSecHostKvV
        has_last_h ? (static_cast<uint64_t>(kHcTotalWidth) * sizeof(float)) : 0ULL,              // kSecLastHNextn
    };

    uint64_t cur_off = sizeof(HydrationFileHeader);
    for (uint32_t id = 0; id < kSecCount; ++id) {
        const HydrationSectionDesc& sec = hdr.sections[id];
        if (id == kSecLastHNextn && !has_last_h) {
            if (sec.offset != 0ULL || sec.bytes != 0ULL) {
                return set_err(err_out, "Unexpected non-zero LastHNextn section descriptor");
            }
            continue;
        }
        uint64_t aligned_off = 0ULL;
        if (!safe_align_up_u64(cur_off, kHydrationPageAlign, &aligned_off)) {
            return set_err(err_out, "Section offset overflow in NVMe session header");
        }
        if (sec.offset != aligned_off || sec.bytes != exp_bytes[id]) {
            return set_err(err_out, "Section offset or size mismatch in NVMe session header");
        }
        if (sec.bytes > UINT64_MAX - sec.offset || sec.offset + sec.bytes > file_size) {
            return set_err(err_out, "Section exceeds file size in NVMe session header");
        }
        cur_off = sec.offset + sec.bytes;
    }
    for (uint32_t id = kSecCount; id < 16U; ++id) {
        if (hdr.sections[id].offset != 0ULL || hdr.sections[id].bytes != 0ULL) {
            return set_err(err_out, "Unexpected trailing section descriptor in NVMe session header");
        }
    }
    uint64_t exp_total = 0ULL;
    if (!safe_align_up_u64(cur_off, kHydrationPageAlign, &exp_total) ||
        hdr.total_file_bytes != exp_total || file_size != hdr.total_file_bytes) {
        return set_err(err_out, "Total file size mismatch in NVMe session header");
    }
    return true;
}

bool pread_exact(int fd, void* dst, std::size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    std::size_t done = 0;
    while (done < len) {
        const std::size_t chunk = std::min<std::size_t>(len - done, 1ULL << 26);
        const ssize_t n = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
        if (n <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, std::size_t len, uint64_t offset) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    std::size_t done = 0;
    while (done < len) {
        const std::size_t chunk = std::min<std::size_t>(len - done, 1ULL << 26);
        const ssize_t n = ::pwrite(fd, p + done, chunk, static_cast<off_t>(offset + done));
        if (n <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

inline void unpin_io_worker_thread() noexcept {
#if defined(__linux__)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    const int limit = (ncpu > 0 && ncpu < CPU_SETSIZE) ? static_cast<int>(ncpu) : 64;
    for (int c = 0; c < limit; ++c) {
        CPU_SET(c, &cs);
    }
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
#endif
}

bool pread_and_crc64(int fd,
                     void* dst,
                     std::size_t len,
                     uint64_t offset,
                     uint64_t* crc_out) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t crc = 0;
    std::size_t done = 0;
    while (done < len) {
        const std::size_t strip = std::min<std::size_t>(len - done, kIoStripBytes);
        if (!pread_exact(fd, p + done, strip, offset + done)) {
            return false;
        }
        crc = crc64_ecma(p + done, strip, crc);
        done += strip;
    }
    *crc_out = crc;
    return true;
}

bool pwrite_and_crc64(int fd,
                      const void* src,
                      std::size_t len,
                      uint64_t offset,
                      uint64_t* crc_out) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t crc = 0;
    std::size_t done = 0;
    while (done < len) {
        const std::size_t strip = std::min<std::size_t>(len - done, kIoStripBytes);
        crc = crc64_ecma(p + done, strip, crc);
        if (!pwrite_exact(fd, p + done, strip, offset + done)) {
            return false;
        }
        done += strip;
    }
    *crc_out = crc;
    return true;
}

// Uninitialized anonymous mmap staging slab (avoids single-thread std::vector zeroing & frees RSS immediately)
class AnonStagingSlab {
public:
    AnonStagingSlab() = default;
    ~AnonStagingSlab() { release(); }

    AnonStagingSlab(const AnonStagingSlab&) = delete;
    AnonStagingSlab& operator=(const AnonStagingSlab&) = delete;

    bool init(std::size_t bytes) noexcept {
        release();
        if (bytes == 0) {
            return true;
        }
        const std::size_t len = align_up(bytes, kPageSize4KiB);
#if defined(MAP_ANONYMOUS)
        constexpr int kAnonFlag = MAP_PRIVATE | MAP_ANONYMOUS;
#else
        constexpr int kAnonFlag = MAP_PRIVATE | MAP_ANON;
#endif
        void* p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, kAnonFlag, -1, 0);
        if (p == MAP_FAILED) {
            return false;
        }
#if defined(MADV_HUGEPAGE)
        (void)::madvise(p, len, MADV_HUGEPAGE);
#endif
        base_ = static_cast<uint8_t*>(p);
        mapped_ = len;
        return true;
    }

    void release() noexcept {
        if (base_ != nullptr && mapped_ > 0) {
            (void)::munmap(base_, mapped_);
        }
        base_ = nullptr;
        mapped_ = 0;
    }

    uint8_t* data() noexcept { return base_; }
    const uint8_t* data() const noexcept { return base_; }

private:
    uint8_t* base_ = nullptr;
    std::size_t mapped_ = 0;
};

// ============================================================================
// Self-Contained FIPS 180-4 SHA-256
// ============================================================================

constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32U - n));
}

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24U) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16U) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8U) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7U) ^ rotr32(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
        const uint32_t s1 = rotr32(w[i - 2], 17U) ^ rotr32(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[static_cast<std::size_t>(i)] + w[i];
        const uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

uint64_t compute_ram_meta_crc(const PrefixCheckpoint& c) noexcept {
    uint64_t crc = 0;
    crc = crc64_ecma(&c.seq_len, sizeof(c.seq_len), crc);
    crc = crc64_ecma(&c.mtp_kv_len, sizeof(c.mtp_kv_len), crc);
    crc = crc64_ecma(&c.num_qsa_layers, sizeof(c.num_qsa_layers), crc);
    crc = crc64_ecma(&c.gdn_conv_channels, sizeof(c.gdn_conv_channels), crc);
    crc = crc64_ecma(&c.ple_conv_channels, sizeof(c.ple_conv_channels), crc);
    if (!c.tokens.empty()) {
        crc = crc64_ecma(c.tokens.data(), c.tokens.size() * sizeof(int32_t), crc);
    }
    return crc;
}


}  // namespace

Sha256Digest compute_sha256(const void* data, std::size_t len) noexcept {
    uint32_t state[8] = {0x6a09e667U,
                         0xbb67ae85U,
                         0x3c6ef372U,
                         0xa54ff53aU,
                         0x510e527fU,
                         0x9b05688cU,
                         0x1f83d9abU,
                         0x5be0cd19U};
    const auto* bytes = static_cast<const uint8_t*>(data);
    std::size_t off = 0;
    while (len - off >= 64U) {
        sha256_transform(state, bytes + off);
        off += 64U;
    }

    uint8_t tail[128] = {};
    const std::size_t rem = len - off;
    if (rem > 0 && bytes != nullptr) {
        std::memcpy(tail, bytes + off, rem);
    }
    tail[rem] = 0x80U;
    const std::size_t pad_blocks = (rem < 56U) ? 1U : 2U;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks * 64U - 1U - static_cast<std::size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFU);
    }
    sha256_transform(state, tail);
    if (pad_blocks == 2U) {
        sha256_transform(state, tail + 64U);
    }

    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i * 4)] = static_cast<uint8_t>((state[i] >> 24U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 1)] = static_cast<uint8_t>((state[i] >> 16U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 2)] = static_cast<uint8_t>((state[i] >> 8U) & 0xFFU);
        out[static_cast<std::size_t>(i * 4 + 3)] = static_cast<uint8_t>(state[i] & 0xFFU);
    }
    return out;
}

Sha256Digest compute_tokens_sha256(std::span<const int32_t> tokens) noexcept {
    return compute_sha256(tokens.data(), tokens.size() * sizeof(int32_t));
}

std::string sha256_to_hex(const Sha256Digest& digest, std::size_t max_chars) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(kHex[(b >> 4U) & 0xFU]);
        out.push_back(kHex[b & 0xFU]);
    }
    if (max_chars < out.size()) {
        out.resize(max_chars);
    }
    return out;
}

uint64_t compute_state_fingerprint(const StateManagerConfig& cfg, uint64_t model_salt) noexcept {
    const uint32_t num_qsa = cfg.include_mtp_layer ? kNumTotalQsaLayers : kNumBackboneQsaLayers;
    const uint32_t dims[8] = {num_qsa,
                              cfg.gdn_conv_channels,
                              cfg.ple_conv_channels,
                              kHiddenDim,
                              kAttnKVWidth,
                              kIndexerDim,
                              kNumGdnLayers,
                              static_cast<uint32_t>(cfg.kv_precision)};
    return crc64_ecma(dims, sizeof(dims), model_salt);
}

// ============================================================================
// PrefixCheckpoint Helpers
// ============================================================================

std::size_t PrefixCheckpoint::memory_bytes() const noexcept {
    return tokens.size() * sizeof(int32_t) + mtp_pending.size() * sizeof(MtpPendingRefresh) +
           gdn_s.size() * sizeof(float) + gdn_conv_ring.size() * sizeof(float) +
           ple_conv_ring.size() * sizeof(float) + qsa_idx_pool.size() * sizeof(fp16_t) +
           qsa_idx_tail.size() * sizeof(fp16_t) + qsa_vram_k.size() +
           qsa_vram_v.size() + host_kv_k.size() + host_kv_v.size();
}

// ============================================================================
// PrefixCache Core Lifecycle & Pinned Double-Buffered SDMA Engine
// ============================================================================

namespace {

const uint8_t* read_only_host_kv_k(const StateManager& sm, uint32_t q, uint32_t pos = 0) noexcept {
    return static_cast<const uint8_t*>(const_cast<StateManager&>(sm).host_kv_k_raw_by_slot(q, pos));
}

const uint8_t* read_only_host_kv_v(const StateManager& sm, uint32_t q, uint32_t pos = 0) noexcept {
    return static_cast<const uint8_t*>(const_cast<StateManager&>(sm).host_kv_v_raw_by_slot(q, pos));
}

}  // namespace

PrefixCache::~PrefixCache() {
    release();
}

bool PrefixCache::init(const PrefixCacheConfig& cfg, std::string* err_out) {
    release();
    std::unique_lock<std::mutex> lk(mu_);
    cfg_ = cfg;
    if (cfg_.io_threads == 0U) {
        cfg_.io_threads = 8U;
    }
    if (cfg_.dma_ring_slot_bytes < (256ULL * 1024)) {
        cfg_.dma_ring_slot_bytes = 256ULL * 1024;
    }
    if (!cfg_.nvme_hydration_dir.empty()) {
        if (!ensure_directory_recursive(cfg_.nvme_hydration_dir)) {
            return set_err(
                err_out, "Failed to create NVMe hydration directory: " + cfg_.nvme_hydration_dir);
        }
    }
    initialized_ = true;

    if (!cfg_.nvme_hydration_dir.empty() && cfg_.auto_discover_nvme_on_init) {
        lk.unlock();
        std::string disc_err;
        const bool ok = discover_nvme_sessions(&disc_err);
        if (!ok) {
            return set_err(err_out, disc_err);
        }
    }
    return true;
}

void PrefixCache::release() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
    for (hipEvent_t& ev : dma_events_) {
        if (ev != nullptr) {
            (void)hipEventDestroy(ev);
            ev = nullptr;
        }
    }
    dma_host_slots_ = {nullptr, nullptr};
    if (!dma_external_) {
        dma_arena_.release();
    }
    dma_slot_bytes_ = 0;
    dma_ring_cursor_ = 0;
    dma_external_ = false;
    dma_ready_ = false;

    ram_slots_.clear();
    ram_used_bytes_ = 0;
    nvme_index_.clear();
    stats_ = PrefixCacheStats{};
    tick_counter_ = 0;
    initialized_ = false;
}

void PrefixCache::clear_ram() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
    ram_slots_.clear();
    ram_used_bytes_ = 0;
}

PrefixCacheStats PrefixCache::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheStats s = stats_;
    s.resident_ram_slots = ram_slots_.size();
    s.resident_ram_bytes = ram_used_bytes_;
    s.indexed_nvme_sessions = nvme_index_.size();
    return s;
}

std::size_t PrefixCache::resident_ram_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ram_slots_.size();
}

std::vector<uint32_t> PrefixCache::resident_ram_seq_lens() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint32_t> out;
    out.reserve(ram_slots_.size());
    for (const auto& s : ram_slots_) {
        out.push_back(s.seq_len);
    }
    return out;
}

uint64_t PrefixCache::resolve_fingerprint_locked(const StateManagerConfig& sm_cfg) const noexcept {
    return (cfg_.model_fingerprint != 0ULL) ? cfg_.model_fingerprint
                                            : compute_state_fingerprint(sm_cfg);
}

bool PrefixCache::ensure_dma_ring_locked(std::string* err_out) {
    if (dma_ready_) {
        return true;
    }
    if (cfg_.external_dma_ring_host != nullptr &&
        cfg_.external_dma_ring_bytes >= 2ULL * kPageSize4KiB) {
        const std::size_t half =
            (cfg_.external_dma_ring_bytes / 2ULL) & ~(kPageSize4KiB - 1ULL);
        dma_slot_bytes_ = half;
        auto* base = static_cast<uint8_t*>(cfg_.external_dma_ring_host);
        dma_host_slots_[0] = base;
        dma_host_slots_[1] = base + half;
        dma_external_ = true;
    } else {
        const std::size_t slot_sz = align_up(cfg_.dma_ring_slot_bytes, kPageSize4KiB);
        if (!dma_arena_.init(slot_sz * 2ULL + kPageSize4KiB, PinnedMode::kCachedDma)) {
            return set_err(err_out, "Failed to allocate pinned DMA bounce ring");
        }
        if (!dma_arena_.suballoc(slot_sz, &dma_host_slots_[0], nullptr, kPageSize4KiB) ||
            !dma_arena_.suballoc(slot_sz, &dma_host_slots_[1], nullptr, kPageSize4KiB)) {
            dma_arena_.release();
            return set_err(err_out, "Failed to suballocate pinned DMA bounce slots");
        }
        dma_slot_bytes_ = slot_sz;
        dma_external_ = false;
    }
    for (int i = 0; i < 2; ++i) {
        if (hipEventCreateWithFlags(&dma_events_[static_cast<std::size_t>(i)],
                                    hipEventDisableTiming) != hipSuccess) {
            for (hipEvent_t& ev : dma_events_) {
                if (ev != nullptr) {
                    (void)hipEventDestroy(ev);
                    ev = nullptr;
                }
            }
            if (!dma_external_) {
                dma_arena_.release();
            }
            dma_host_slots_ = {nullptr, nullptr};
            dma_slot_bytes_ = 0;
            dma_external_ = false;
            return set_err(err_out, "Failed to create DMA ring hipEvent");
        }
    }
    dma_ready_ = true;
    return true;
}

bool PrefixCache::upload_vram_via_dma_ring_locked(void* d_dst,
                                                  const void* h_src,
                                                  std::size_t bytes,
                                                  hipStream_t stream) {
    if (bytes == 0) {
        return true;
    }
    if (!dma_ready_ && !ensure_dma_ring_locked(nullptr)) {
        return false;
    }
    const std::size_t slot_sz = dma_slot_bytes_;
    auto* dst = static_cast<uint8_t*>(d_dst);
    const auto* src = static_cast<const uint8_t*>(h_src);

    std::size_t off = 0;
    while (off < bytes) {
        const std::size_t chunk = std::min<std::size_t>(bytes - off, slot_sz);
        const std::size_t slot = static_cast<std::size_t>(dma_ring_cursor_ & 1ULL);
        if (hipEventSynchronize(dma_events_[slot]) != hipSuccess) {
            return false;
        }
        copy_dma_bounce(dma_host_slots_[slot], src + off, chunk, cfg_.dma_cpu_pool);
        if (hipMemcpyAsync(dst + off,
                           dma_host_slots_[slot],
                           chunk,
                           hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return false;
        }
        if (hipEventRecord(dma_events_[slot], stream) != hipSuccess) {
            return false;
        }
        off += chunk;
        ++dma_ring_cursor_;
    }
    return true;
}

bool PrefixCache::download_vram_via_dma_ring_locked(void* h_dst,
                                                    const void* d_src,
                                                    std::size_t bytes,
                                                    hipStream_t stream) {
    if (bytes == 0) {
        return true;
    }
    if (!dma_ready_ && !ensure_dma_ring_locked(nullptr)) {
        return false;
    }
    const std::size_t slot_sz = dma_slot_bytes_;
    auto* dst = static_cast<uint8_t*>(h_dst);
    const auto* src = static_cast<const uint8_t*>(d_src);

    std::size_t off = 0;
    std::size_t chunk_idx = 0;
    std::size_t prev_off = 0;
    std::size_t prev_chunk = 0;
    bool has_prev = false;

    while (off < bytes) {
        const std::size_t chunk = std::min<std::size_t>(bytes - off, slot_sz);
        const std::size_t slot = chunk_idx & 1U;
        if (hipMemcpyAsync(dma_host_slots_[slot],
                           src + off,
                           chunk,
                           hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipEventRecord(dma_events_[slot], stream) != hipSuccess) {
            return false;
        }
        if (has_prev) {
            const std::size_t prev_slot = (chunk_idx - 1U) & 1U;
            if (hipEventSynchronize(dma_events_[prev_slot]) != hipSuccess) {
                return false;
            }
            copy_dma_bounce(dst + prev_off, dma_host_slots_[prev_slot], prev_chunk, cfg_.dma_cpu_pool);
        }
        prev_off = off;
        prev_chunk = chunk;
        has_prev = true;
        off += chunk;
        ++chunk_idx;
    }
    if (has_prev) {
        const std::size_t last_slot = (chunk_idx - 1U) & 1U;
        if (hipEventSynchronize(dma_events_[last_slot]) != hipSuccess) {
            return false;
        }
        copy_dma_bounce(dst + prev_off, dma_host_slots_[last_slot], prev_chunk, cfg_.dma_cpu_pool);
    }
    return true;
}

void PrefixCache::flush_host_kv_barrier_cb(void* ctx) noexcept {
    auto* self = static_cast<PrefixCache*>(ctx);
    if (self != nullptr) {
        self->flush_deferred_bg_copy();
    }
}

void PrefixCache::wait_bg_kv_locked() const noexcept {
    if (bg_kv_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> blk(bg_kv_mu_);
            bg_kv_go_ = true;
        }
        bg_kv_cv_.notify_all();
        bg_kv_thread_.join();
    }
    if (bg_kv_target_sm_ != nullptr) {
        bg_kv_target_sm_->clear_host_kv_backfill_barrier();
        bg_kv_target_sm_ = nullptr;
    }
}

void PrefixCache::release_deferred_bg_copy() noexcept {
    {
        std::lock_guard<std::mutex> blk(bg_kv_mu_);
        bg_kv_go_ = true;
    }
    bg_kv_cv_.notify_all();
}

void PrefixCache::flush_deferred_bg_copy() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
}

bool PrefixCache::should_skip_short_side_locked(std::span<const int32_t> tokens,
                                                std::size_t incoming_bytes,
                                                bool* out_protect_long) const noexcept {
    if (out_protect_long != nullptr) {
        *out_protect_long = false;
    }
    if (cfg_.short_side_request_max_tokens == 0U ||
        cfg_.protected_long_session_min_tokens == 0U ||
        tokens.size() >= cfg_.short_side_request_max_tokens) {
        return false;
    }
    std::size_t long_slots = 0;
    std::size_t long_bytes = 0;
    bool shares_long_prefix = false;
    for (const auto& s : ram_slots_) {
        if (s.seq_len >= cfg_.protected_long_session_min_tokens) {
            ++long_slots;
            long_bytes += s.memory_bytes();
            if (!tokens.empty() && s.tokens.size() >= tokens.size() &&
                std::memcmp(s.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                shares_long_prefix = true;
            }
        }
    }
    if (long_slots == 0 || shares_long_prefix) {
        return false;
    }
    if (out_protect_long != nullptr) {
        *out_protect_long = true;
    }
    if (long_slots + 1U > cfg_.max_ram_slots) {
        return true;
    }
    if (cfg_.max_ram_bytes > 0U &&
        (incoming_bytes > cfg_.max_ram_bytes || long_bytes > cfg_.max_ram_bytes - incoming_bytes)) {
        return true;
    }
    return false;
}

void PrefixCache::enforce_ram_budget_locked(std::size_t incoming_bytes,
                                            const Sha256Digest* opt_protected_sha,
                                            uint32_t opt_protected_seq_len,
                                            bool protect_long_sessions) {
    wait_bg_kv_locked();
    if (cfg_.max_ram_slots == 0U) {
        ram_slots_.clear();
        ram_used_bytes_ = 0;
        return;
    }
    auto is_protected = [&](const PrefixCheckpoint& s) -> bool {
        if (protect_long_sessions &&
            cfg_.protected_long_session_min_tokens > 0U &&
            s.seq_len >= cfg_.protected_long_session_min_tokens) {
            return true;
        }
        return opt_protected_sha != nullptr &&
               s.seq_len == opt_protected_seq_len &&
               s.prefix_sha256 == *opt_protected_sha;
    };
    while (!ram_slots_.empty() &&
           (ram_slots_.size() >= cfg_.max_ram_slots ||
            (cfg_.max_ram_bytes > 0U &&
             (incoming_bytes > cfg_.max_ram_bytes ||
              ram_used_bytes_ > cfg_.max_ram_bytes - incoming_bytes)))) {
        auto victim = ram_slots_.end();
        for (auto it = ram_slots_.begin(); it != ram_slots_.end(); ++it) {
            if (is_protected(*it)) continue;
            if (victim == ram_slots_.end() || it->lru_tick < victim->lru_tick) {
                victim = it;
            }
        }
        if (victim == ram_slots_.end()) {
            if (protect_long_sessions) {
                break;  // Never evict protected long sessions for a short side-request
            }
            victim = std::min_element(ram_slots_.begin(),
                                      ram_slots_.end(),
                                      [](const PrefixCheckpoint& a, const PrefixCheckpoint& b) {
                                          return a.lru_tick < b.lru_tick;
                                      });
        }
        const std::size_t v_bytes = victim->memory_bytes();
        ram_used_bytes_ = (ram_used_bytes_ >= v_bytes) ? (ram_used_bytes_ - v_bytes) : 0U;
        ram_slots_.erase(victim);
        ++stats_.ram_evictions;
    }
}

void PrefixCache::enforce_nvme_budget_locked(const std::string& protect_path) {
    if (cfg_.nvme_hydration_dir.empty() ||
        (cfg_.max_nvme_sessions == 0U && cfg_.max_nvme_bytes == 0U)) {
        return;
    }
    const int dfd = ::open(cfg_.nvme_hydration_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        return;
    }
    const int dup_fd = ::dup(dfd);
    if (dup_fd < 0) {
        ::close(dfd);
        return;
    }
    DIR* dir = ::fdopendir(dup_fd);
    if (dir == nullptr) {
        ::close(dup_fd);
        ::close(dfd);
        return;
    }

    struct DiskXhyd {
        std::string name;
        std::string full_path;
        std::size_t bytes = 0;
        uint64_t lru_tick = 0;
        int64_t mtime_ns = 0;
    };
    std::vector<DiskXhyd> disk_files;
    std::size_t total_disk_bytes = 0;

    struct dirent* ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        const std::string_view name(ent->d_name);
        if (name.size() < 6U || name.substr(name.size() - 5U) != ".xhyd") {
            continue;
        }
        if (name.find('/') != std::string_view::npos || name == "." || name == "..") {
            continue;
        }
        struct stat st{};
        if (::fstatat(dfd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        DiskXhyd d{};
        d.name = std::string(name);
        d.full_path = cfg_.nvme_hydration_dir + "/" + d.name;
        d.bytes = static_cast<std::size_t>(st.st_size);
#if defined(__APPLE__)
        d.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                     static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        d.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                     static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        for (const auto& idx_e : nvme_index_) {
            if (idx_e.file_path == d.full_path) {
                d.lru_tick = idx_e.lru_tick;
                break;
            }
        }
        total_disk_bytes += d.bytes;
        disk_files.push_back(std::move(d));
    }
    ::closedir(dir);

    while (!disk_files.empty() &&
           ((cfg_.max_nvme_sessions > 0U && disk_files.size() > cfg_.max_nvme_sessions) ||
            (cfg_.max_nvme_bytes > 0U && total_disk_bytes > cfg_.max_nvme_bytes))) {
        auto victim = disk_files.end();
        for (auto it = disk_files.begin(); it != disk_files.end(); ++it) {
            if (!protect_path.empty() && it->full_path == protect_path) {
                continue;  // Never delete the just-persisted .xhyd file
            }
            if (victim == disk_files.end() ||
                it->lru_tick < victim->lru_tick ||
                (it->lru_tick == victim->lru_tick && it->mtime_ns < victim->mtime_ns)) {
                victim = it;
            }
        }
        if (victim == disk_files.end()) {
            break;
        }
        struct stat vst{};
        bool unlinked = false;
        const int st_rc = ::fstatat(dfd, victim->name.c_str(), &vst, AT_SYMLINK_NOFOLLOW);
        if (st_rc != 0) {
            unlinked = (errno == ENOENT);
        } else if (S_ISREG(vst.st_mode)) {
            const int u_rc = ::unlinkat(dfd, victim->name.c_str(), 0);
            unlinked = (u_rc == 0 || errno == ENOENT);
        }
        const std::string vpath = victim->full_path;
        const std::size_t vbytes = victim->bytes;
        disk_files.erase(victim);
        if (unlinked) {
            total_disk_bytes = (total_disk_bytes >= vbytes) ? (total_disk_bytes - vbytes) : 0U;
            for (auto nit = nvme_index_.begin(); nit != nvme_index_.end(); ++nit) {
                if (nit->file_path == vpath) {
                    nvme_index_.erase(nit);
                    break;
                }
            }
            ++stats_.nvme_evictions;
        }
    }
    ::close(dfd);
}

// ============================================================================
// NVMe Session Discovery, RAM LRU Operations & Parallel NVMe Hydration
// ============================================================================

bool PrefixCache::discover_nvme_sessions(std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        return set_err(err_out, "PrefixCache not initialized");
    }
    nvme_index_.clear();
    if (cfg_.nvme_hydration_dir.empty()) {
        return true;
    }

    DIR* dir = ::opendir(cfg_.nvme_hydration_dir.c_str());
    if (dir == nullptr) {
        return true;  // Empty / not yet populated
    }

    std::vector<std::pair<int64_t, NvmeSessionEntry>> discovered;
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        const std::string_view name(ent->d_name);
        if (name.find(".xhyd.tmp.") != std::string_view::npos) {
            const std::string tmp_path = cfg_.nvme_hydration_dir + "/" + std::string(name);
            struct stat tst{};
            if (::lstat(tmp_path.c_str(), &tst) == 0 && S_ISREG(tst.st_mode)) {
                (void)::unlink(tmp_path.c_str());
            }
            continue;
        }
        if (name.size() < 6U || name.substr(name.size() - 5U) != ".xhyd") {
            continue;
        }
        const std::string full_path = cfg_.nvme_hydration_dir + "/" + std::string(name);
        const int fd = ::open(full_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }

        struct stat st{};
        HydrationFileHeader hdr{};
        const bool stat_ok = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 4096);
        const bool hdr_ok = stat_ok && pread_exact(fd, &hdr, sizeof(hdr), 0);
        if (!hdr_ok ||
            !validate_hydration_header(hdr, static_cast<uint64_t>(st.st_size), nullptr, nullptr)) {
            ::close(fd);
            continue;
        }
        if (cfg_.model_fingerprint != 0ULL && hdr.model_fingerprint != cfg_.model_fingerprint) {
            ::close(fd);
            continue;
        }
        const HydrationSectionDesc& tok_sec = hdr.sections[kSecTokens];
        std::vector<int32_t> toks(hdr.seq_len);
        uint64_t tok_crc = 0;
        const bool tok_ok =
            pread_and_crc64(fd, toks.data(), tok_sec.bytes, tok_sec.offset, &tok_crc);
        ::close(fd);
        if (!tok_ok || tok_crc != tok_sec.crc64) {
            continue;
        }

        const Sha256Digest sha = compute_tokens_sha256(toks);
        if (std::memcmp(sha.data(), hdr.prefix_sha256, 32) != 0) {
            continue;
        }

        NvmeSessionEntry e{};
        e.file_path = full_path;
        e.model_fingerprint = hdr.model_fingerprint;
        e.seq_len = hdr.seq_len;
        e.kv_precision = (hdr.kv_precision == 1U) ? KvPrecision::kInt8 : KvPrecision::kFp16;
        e.file_bytes = static_cast<std::size_t>(st.st_size);
        e.prefix_sha256 = sha;
        e.tokens = std::move(toks);
#if defined(__APPLE__)
        const int64_t mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                                 static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        const int64_t mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                                 static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        discovered.emplace_back(mtime_ns, std::move(e));
    }
    ::closedir(dir);
    std::sort(discovered.begin(), discovered.end(),
              [](const auto& a, const auto& b) {
                  return (a.first != b.first) ? (a.first < b.first)
                                              : (a.second.file_path < b.second.file_path);
              });
    for (auto& [mt, e] : discovered) {
        (void)mt;
        e.lru_tick = ++tick_counter_;
        nvme_index_.push_back(std::move(e));
    }
    return true;
}

bool PrefixCache::insert_checkpoint_locked(PrefixCheckpoint ckpt,
                                           std::size_t deferred_extra_bytes,
                                           const Sha256Digest* opt_protected_sha,
                                           uint32_t opt_protected_seq_len,
                                           PrefixCheckpoint** out_slot_ptr,
                                           std::string* err_out) {
    if (out_slot_ptr != nullptr) {
        *out_slot_ptr = nullptr;
    }
    wait_bg_kv_locked();
    if (!initialized_) {
        return set_err(err_out, "PrefixCache not initialized");
    }
    if (ckpt.seq_len == 0 || ckpt.tokens.size() != ckpt.seq_len) {
        return set_err(err_out, "Invalid PrefixCheckpoint token length");
    }
    ckpt.prefix_sha256 = compute_tokens_sha256(ckpt.tokens);
    ckpt.payload_crc64 = compute_ram_meta_crc(ckpt);
    ckpt.lru_tick = ++tick_counter_;

    if (cfg_.max_ram_slots == 0U) {
        return true;
    }

    const std::size_t base_bytes = ckpt.memory_bytes();
    if (deferred_extra_bytes > (std::numeric_limits<std::size_t>::max() - base_bytes)) {
        return set_err(err_out, "Checkpoint byte size overflow");
    }
    const std::size_t total_incoming = base_bytes + deferred_extra_bytes;
    if (cfg_.max_ram_bytes > 0U && total_incoming > cfg_.max_ram_bytes) {
        return set_err(err_out, "Checkpoint exceeds PrefixCache max_ram_bytes cap");
    }

    // Check exact-match slot first; if not replacing an existing slot, enforce short side-request
    // anti-eviction protection so <512-token requests never evict >=4096-token long sessions.
    auto exact_it = ram_slots_.end();
    for (auto it = ram_slots_.begin(); it != ram_slots_.end(); ++it) {
        if (it->seq_len == ckpt.seq_len &&
            it->model_fingerprint == ckpt.model_fingerprint &&
            it->prefix_sha256 == ckpt.prefix_sha256) {
            exact_it = it;
            break;
        }
    }
    bool protect_long = false;
    if (exact_it == ram_slots_.end()) {
        if (should_skip_short_side_locked(ckpt.tokens, total_incoming, &protect_long)) {
            ++stats_.short_side_skips;
            return true;
        }
    } else {
        const std::size_t old_b = exact_it->memory_bytes();
        ram_used_bytes_ = (ram_used_bytes_ >= old_b) ? (ram_used_bytes_ - old_b) : 0U;
        ram_slots_.erase(exact_it);
    }

    enforce_ram_budget_locked(total_incoming, opt_protected_sha, opt_protected_seq_len, protect_long);
    ram_used_bytes_ += total_incoming;
    ram_slots_.push_back(std::move(ckpt));
    if (out_slot_ptr != nullptr) {
        *out_slot_ptr = &ram_slots_.back();
    }
    ++stats_.ram_captures;
    return true;
}

bool PrefixCache::insert_checkpoint(PrefixCheckpoint ckpt, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return insert_checkpoint_locked(std::move(ckpt), 0ULL, nullptr, 0U, nullptr, err_out);
}

bool PrefixCache::capture_checkpoint(const StateManager& sm,
                                     bool persist_to_nvme,
                                     hipStream_t stream,
                                     std::string* nvme_path_out,
                                     std::string* err_out,
                                     const float* opt_last_h_nextn,
                                     const uint32_t* opt_expert_counts,
                                     bool fresh_host_kv_synced,
                                     bool pause_bg_until_release) {
    if (!sm.is_initialized() || sm.seq_len() == 0 ||
        sm.token_history().size() != sm.seq_len()) {
        return set_err(err_out, "StateManager uninitialized or empty seq_len for checkpoint");
    }

    PrefixCheckpoint c{};
    {
        std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
        if (!initialized_) {
            return set_err(err_out, "PrefixCache not initialized");
        }
        c.model_fingerprint = resolve_fingerprint_locked(sm.config());
    }

    c.seq_len = sm.seq_len();
    c.mtp_kv_len = sm.mtp_kv_len();
    c.vram_kv_window = sm.vram_kv_window();
    c.num_qsa_layers = sm.num_qsa_layers();
    c.gdn_conv_channels = sm.config().gdn_conv_channels;
    c.ple_conv_channels = sm.config().ple_conv_channels;
    c.kv_precision = sm.kv_precision();
    c.tokens = sm.token_history();
    c.mtp_pending = sm.mtp_refresh_queue();

    auto resize_thp = [](auto& vec, std::size_t n) {
        vec.reserve(n);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        const std::size_t bytes = n * sizeof(typename std::decay_t<decltype(vec)>::value_type);
        if (bytes >= (4ULL * 1024ULL * 1024ULL) && vec.data() != nullptr) {
            (void)::madvise(vec.data(), bytes, MADV_HUGEPAGE);
        }
#endif
        vec.resize(n);
    };
    const uint32_t active_kv = std::min(c.seq_len, c.vram_kv_window);
    const uint32_t active_pool = sm.pooled_indexer_blocks();
    const std::size_t cell_bytes = sm.kv_cell_bytes();
    const std::size_t kv_total_bytes =
        static_cast<std::size_t>(c.num_qsa_layers) * active_kv * cell_bytes;
    const std::size_t pool_total_el =
        static_cast<std::size_t>(c.num_qsa_layers) * active_pool * kIndexerDim;

    const bool want_nvme_early =
        persist_to_nvme ||
        (!cfg_.nvme_hydration_dir.empty() && cfg_.auto_persist_long_checkpoints &&
         c.seq_len >= cfg_.auto_persist_min_tokens);
    if (!want_nvme_early && cfg_.max_ram_slots > 0U &&
        cfg_.short_side_request_max_tokens > 0U &&
        c.seq_len < cfg_.short_side_request_max_tokens) {
        const std::size_t est_bytes =
            static_cast<std::size_t>(c.tokens.size()) * sizeof(int32_t) +
            static_cast<std::size_t>(c.mtp_pending.size()) * sizeof(MtpPendingRefresh) +
            (kNumGdnLayers * kGdnMatrixElemsPerLayer) * sizeof(float) +
            (static_cast<std::size_t>(kNumGdnLayers) * kConvHistoryRingSlots * c.gdn_conv_channels) * sizeof(float) +
            (static_cast<std::size_t>(kConvHistoryRingSlots) * c.ple_conv_channels) * sizeof(float) +
            (pool_total_el + static_cast<std::size_t>(c.num_qsa_layers) * kIndexerTailSlots * kIndexerDim) * sizeof(fp16_t) +
            2ULL * kv_total_bytes;
        const Sha256Digest sha_early = compute_tokens_sha256(c.tokens);
        std::lock_guard<std::mutex> lk(mu_);
        wait_bg_kv_locked();
        bool exact_exists = false;
        for (const auto& s : ram_slots_) {
            if (s.seq_len == c.seq_len && s.model_fingerprint == c.model_fingerprint &&
                s.prefix_sha256 == sha_early) {
                exact_exists = true;
                break;
            }
        }
        bool dummy_prot = false;
        if (!exact_exists && should_skip_short_side_locked(c.tokens, est_bytes, &dummy_prot)) {
            ++stats_.short_side_skips;
            return true;
        }
    }
    bool defer_ram_kv = (!want_nvme_early && active_kv > 0U &&
                         ((fresh_host_kv_synced && active_kv <= c.vram_kv_window) ||
                          (active_kv == c.vram_kv_window && c.seq_len > c.vram_kv_window)) &&
                         !cfg_.store_host_kv_in_ram &&
                         read_only_host_kv_k(sm, 0, 0) != nullptr &&
                         read_only_host_kv_v(sm, 0, 0) != nullptr);
    if (defer_ram_kv) {
        for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
            if (read_only_host_kv_k(sm, q, 0) == nullptr ||
                read_only_host_kv_v(sm, q, 0) == nullptr ||
                (q >= kNumBackboneQsaLayers && c.mtp_kv_len != c.seq_len)) {
                defer_ram_kv = false;
                break;
            }
        }
    }

    // Check if we can also defer large parent qsa_idx_pool copy onto bg_kv_thread_.
    bool defer_ram_pool = false;
    uint32_t bg_parent_seq_len = 0U;
    uint32_t bg_parent_pool = 0U;
    uint32_t bg_safe_parent_pool = 0U;
    Sha256Digest bg_parent_sha{};
    std::vector<fp16_t> bg_pool_tail;
    if (defer_ram_kv && active_pool > 0U && pool_total_el >= (4ULL * 1024ULL * 1024ULL)) {
        std::lock_guard<std::mutex> lk(mu_);
        wait_bg_kv_locked();
        const std::size_t est_other_bytes =
            (kNumGdnLayers * kGdnMatrixElemsPerLayer) * sizeof(float) +
            2ULL * kv_total_bytes +
            pool_total_el * sizeof(fp16_t) + (16ULL << 20);
        if (cfg_.max_ram_slots >= 2U) {
            PrefixCheckpoint* best_parent = nullptr;
            for (auto& s_slot : ram_slots_) {
                if (s_slot.num_qsa_layers != c.num_qsa_layers ||
                    s_slot.seq_len == 0U || s_slot.seq_len >= c.seq_len ||
                    s_slot.qsa_idx_pool.empty()) {
                    continue;
                }
                const uint32_t sp = static_cast<uint32_t>(
                    s_slot.qsa_idx_pool.size() / (static_cast<std::size_t>(c.num_qsa_layers) * kIndexerDim));
                const uint32_t safe_sp = std::min<uint32_t>(sp, s_slot.seq_len / kIndexerPoolStride);
                if (safe_sp > bg_safe_parent_pool && safe_sp <= active_pool &&
                    std::memcmp(s_slot.tokens.data(), c.tokens.data(),
                                s_slot.seq_len * sizeof(int32_t)) == 0) {
                    best_parent = &s_slot;
                    bg_parent_seq_len = s_slot.seq_len;
                    bg_parent_pool = sp;
                    bg_safe_parent_pool = safe_sp;
                    bg_parent_sha = s_slot.prefix_sha256;
                }
            }
            if (best_parent != nullptr && bg_safe_parent_pool > 0U &&
                (active_pool - bg_safe_parent_pool) <= 2048U &&
                (cfg_.max_ram_bytes == 0U ||
                 best_parent->memory_bytes() + est_other_bytes <= cfg_.max_ram_bytes)) {
                // Pin parent as MRU so LRU eviction during insert_checkpoint never evicts it!
                best_parent->lru_tick = ++tick_counter_;
                defer_ram_pool = true;
            }
        }
    }

    // Overlap parallel THP allocation/zero-fault of QSA vectors with GDN/PLE DMA export!
    std::thread th_k, th_v, th_p;
    if (!defer_ram_kv) {
        if (kv_total_bytes >= (8ULL * 1024ULL * 1024ULL)) {
            th_k = std::thread([&]() { resize_thp(c.qsa_vram_k, kv_total_bytes); });
            th_v = std::thread([&]() { resize_thp(c.qsa_vram_v, kv_total_bytes); });
        } else {
            resize_thp(c.qsa_vram_k, kv_total_bytes);
            resize_thp(c.qsa_vram_v, kv_total_bytes);
        }
    }
    if (!defer_ram_pool) {
        if (pool_total_el >= (2ULL * 1024ULL * 1024ULL)) {
            th_p = std::thread([&]() { resize_thp(c.qsa_idx_pool, pool_total_el); });
        } else {
            resize_thp(c.qsa_idx_pool, pool_total_el);
        }
    }

    resize_thp(c.gdn_s, kNumGdnLayers * kGdnMatrixElemsPerLayer);
    c.gdn_conv_ring.resize(static_cast<std::size_t>(kNumGdnLayers) * kConvHistoryRingSlots *
                           c.gdn_conv_channels);
    c.ple_conv_ring.resize(static_cast<std::size_t>(kConvHistoryRingSlots) * c.ple_conv_channels);
    c.qsa_idx_tail.resize(
        static_cast<std::size_t>(c.num_qsa_layers) * kIndexerTailSlots * kIndexerDim);

    {
        std::lock_guard<std::mutex> lk(mu_);
        const bool gdn_ok =
            download_vram_via_dma_ring_locked(c.gdn_s.data(), sm.gdn_state_s_by_slot(0),
                                              c.gdn_s.size() * sizeof(float), stream) &&
            download_vram_via_dma_ring_locked(c.gdn_conv_ring.data(), sm.gdn_conv_ring_by_slot(0, 0),
                                              c.gdn_conv_ring.size() * sizeof(float), stream) &&
            download_vram_via_dma_ring_locked(c.ple_conv_ring.data(), sm.ple_conv_ring(0),
                                              c.ple_conv_ring.size() * sizeof(float), stream) &&
            download_vram_via_dma_ring_locked(c.qsa_idx_tail.data(), sm.qsa_indexer_tail_by_slot(0, 0),
                                              c.qsa_idx_tail.size() * sizeof(fp16_t), stream);
        if (th_k.joinable()) th_k.join();
        if (th_v.joinable()) th_v.join();
        if (th_p.joinable()) th_p.join();
        if (!gdn_ok) {
            return set_err(err_out, "DMA ring export failed for GDN/PLE/tail state");
        }
        // Fresh sessions explicitly mirror all active KV before capture.
        // Reuse that exact FP16 host image instead of a second PCIe download.
        bool can_ram_kv = (active_kv > 0U &&
                           (fresh_host_kv_synced || c.seq_len > c.vram_kv_window) &&
                           read_only_host_kv_k(sm, 0, 0) != nullptr &&
                           read_only_host_kv_v(sm, 0, 0) != nullptr);
        if (defer_ram_kv) {
            can_ram_kv = false;
        } else if (can_ram_kv) {
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                if (read_only_host_kv_k(sm, q, 0) == nullptr ||
                    read_only_host_kv_v(sm, q, 0) == nullptr ||
                    (q >= kNumBackboneQsaLayers && c.mtp_kv_len != c.seq_len)) {
                    can_ram_kv = false;
                    break;
                }
            }
        }
        if (defer_ram_kv) {
            // Populated asynchronously from immutable host_kv during Decode!
        } else if (can_ram_kv) {
            const uint32_t W = c.vram_kv_window;
            const uint32_t win_start = c.seq_len - active_kv;
            const uint32_t r0 = win_start % W;
            const uint32_t tail_n = active_kv - r0;
            const std::size_t layer_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
            auto copy_plane = [&](bool is_k, uint32_t q_beg, uint32_t q_end) {
                uint8_t* dst_all = is_k ? c.qsa_vram_k.data() : c.qsa_vram_v.data();
                for (uint32_t q = q_beg; q < q_end; ++q) {
                    const uint8_t* src = is_k ? read_only_host_kv_k(sm, q, 0) : read_only_host_kv_v(sm, q, 0);
                    uint8_t* dst = dst_all + static_cast<std::size_t>(q) * layer_bytes;
                    std::memcpy(dst + static_cast<std::size_t>(r0) * cell_bytes,
                                src + static_cast<std::size_t>(win_start) * cell_bytes,
                                static_cast<std::size_t>(tail_n) * cell_bytes);
                    if (r0 > 0U) {
                        std::memcpy(dst,
                                    src + static_cast<std::size_t>(win_start + tail_n) * cell_bytes,
                                    static_cast<std::size_t>(r0) * cell_bytes);
                    }
                }
            };
            const uint32_t mid_q = c.num_qsa_layers / 2U;
            std::thread tk0(copy_plane, true, 0U, mid_q);
            std::thread tk1(copy_plane, true, mid_q, c.num_qsa_layers);
            std::thread tv0(copy_plane, false, 0U, mid_q);
            copy_plane(false, mid_q, c.num_qsa_layers);
            tk0.join(); tk1.join(); tv0.join();
        } else if (active_kv > 0U && active_kv == c.vram_kv_window) {
            if (!download_vram_via_dma_ring_locked(c.qsa_vram_k.data(), sm.qsa_vram_k_raw_by_slot(0, 0),
                                                   kv_total_bytes, stream) ||
                !download_vram_via_dma_ring_locked(c.qsa_vram_v.data(), sm.qsa_vram_v_raw_by_slot(0, 0),
                                                   kv_total_bytes, stream)) {
                return set_err(err_out, "DMA ring export failed for bulk QSA VRAM KV");
            }
        } else if (active_kv > 0U) {
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                const std::size_t kv_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
                if (!download_vram_via_dma_ring_locked(c.qsa_vram_k.data() + q * kv_bytes,
                                                       sm.qsa_vram_k_raw_by_slot(q, 0),
                                                       kv_bytes, stream) ||
                    !download_vram_via_dma_ring_locked(c.qsa_vram_v.data() + q * kv_bytes,
                                                       sm.qsa_vram_v_raw_by_slot(q, 0),
                                                       kv_bytes, stream)) {
                    return set_err(err_out, "DMA ring export failed for QSA VRAM KV");
                }
            }
        }
        if (active_pool > 0U && defer_ram_pool) {
            const uint32_t rem_blks = active_pool - bg_safe_parent_pool;
            if (rem_blks > 0U) {
                const std::size_t rem_elems = static_cast<std::size_t>(rem_blks) * kIndexerDim;
                bg_pool_tail.resize(static_cast<std::size_t>(c.num_qsa_layers) * rem_elems);
                for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                    if (!download_vram_via_dma_ring_locked(
                            bg_pool_tail.data() + static_cast<std::size_t>(q) * rem_elems,
                            sm.qsa_indexer_pool_by_slot(q, bg_safe_parent_pool),
                            rem_elems * sizeof(fp16_t), stream)) {
                        return set_err(err_out, "DMA ring export failed for deferred QSA pooled indexer tail");
                    }
                }
            }
        } else if (active_pool > 0U) {
            wait_bg_kv_locked();
            const PrefixCheckpoint* parent_p = nullptr;
            uint32_t parent_pool = 0U;
            uint32_t safe_parent_pool = 0U;
            for (const auto& s_slot : ram_slots_) {
                if (s_slot.num_qsa_layers != c.num_qsa_layers ||
                    s_slot.seq_len == 0U || s_slot.seq_len > c.seq_len ||
                    s_slot.qsa_idx_pool.empty()) {
                    continue;
                }
                const uint32_t sp = static_cast<uint32_t>(
                    s_slot.qsa_idx_pool.size() / (static_cast<std::size_t>(c.num_qsa_layers) * kIndexerDim));
                const uint32_t safe_sp = std::min<uint32_t>(sp, s_slot.seq_len / kIndexerPoolStride);
                if (safe_sp > safe_parent_pool && safe_sp <= active_pool &&
                    std::memcmp(s_slot.tokens.data(), c.tokens.data(),
                                s_slot.seq_len * sizeof(int32_t)) == 0) {
                    parent_p = &s_slot;
                    parent_pool = sp;
                    safe_parent_pool = safe_sp;
                }
            }
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
                fp16_t* dst_q = c.qsa_idx_pool.data() + q * p_elems;
                if (parent_p != nullptr && safe_parent_pool > 0U) {
                    const std::size_t pp_elems = static_cast<std::size_t>(parent_pool) * kIndexerDim;
                    const std::size_t copy_bytes =
                        static_cast<std::size_t>(safe_parent_pool) * kIndexerDim * sizeof(fp16_t);
                    copy_dma_bounce(dst_q, parent_p->qsa_idx_pool.data() + q * pp_elems,
                                    copy_bytes, cfg_.dma_cpu_pool);
                    if (active_pool > safe_parent_pool) {
                        const std::size_t rem_elems =
                            static_cast<std::size_t>(active_pool - safe_parent_pool) * kIndexerDim;
                        if (!download_vram_via_dma_ring_locked(
                                dst_q + static_cast<std::size_t>(safe_parent_pool) * kIndexerDim,
                                sm.qsa_indexer_pool_by_slot(q, safe_parent_pool),
                                rem_elems * sizeof(fp16_t), stream)) {
                            return set_err(err_out, "DMA ring export failed for QSA pooled indexer tail");
                        }
                    }
                } else {
                    if (!download_vram_via_dma_ring_locked(dst_q,
                                                           sm.qsa_indexer_pool_by_slot(q, 0),
                                                           p_elems * sizeof(fp16_t), stream)) {
                        return set_err(err_out, "DMA ring export failed for QSA pooled indexer");
                    }
                }
            }
        }
    }

    const uint8_t* hk0 = read_only_host_kv_k(sm, 0, 0);
    const uint8_t* hv0 = read_only_host_kv_v(sm, 0, 0);
    if (hk0 != nullptr && hv0 != nullptr && cfg_.store_host_kv_in_ram) {
        const std::size_t per_layer_bytes = static_cast<std::size_t>(c.seq_len) * cell_bytes;
        const std::size_t need_host_bytes = 2ULL * c.num_qsa_layers * per_layer_bytes;
        if (cfg_.max_ram_bytes == 0U ||
            c.memory_bytes() + need_host_bytes <= cfg_.max_ram_bytes) {
            c.has_host_kv = true;
            c.host_kv_k.resize(static_cast<std::size_t>(c.num_qsa_layers) * per_layer_bytes);
            c.host_kv_v.resize(static_cast<std::size_t>(c.num_qsa_layers) * per_layer_bytes);
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                std::memcpy(c.host_kv_k.data() + q * per_layer_bytes,
                            read_only_host_kv_k(sm, q, 0),
                            per_layer_bytes);
                std::memcpy(c.host_kv_v.data() + q * per_layer_bytes,
                            read_only_host_kv_v(sm, q, 0),
                            per_layer_bytes);
            }
        }
    }

    if (opt_last_h_nextn != nullptr) {
        c.last_h_nextn.assign(opt_last_h_nextn, opt_last_h_nextn + kHcTotalWidth);
    }
    if (opt_expert_counts != nullptr) {
        c.expert_counts.assign(opt_expert_counts, opt_expert_counts + (kNumBackboneLayers * kNumExperts));
    }

    const bool want_nvme =
        persist_to_nvme ||
        (!cfg_.nvme_hydration_dir.empty() && cfg_.auto_persist_long_checkpoints &&
         c.seq_len >= cfg_.auto_persist_min_tokens);

    const uint32_t cap_seq_len = c.seq_len;
    const uint32_t cap_W = c.vram_kv_window;
    const uint32_t cap_active_kv = active_kv;
    const uint32_t cap_nq = c.num_qsa_layers;
    {
        std::lock_guard<std::mutex> lk(mu_);
        wait_bg_kv_locked();
        const std::size_t extra_kv_bytes = defer_ram_kv ? (2ULL * kv_total_bytes) : 0ULL;
        bool use_defer_pool = defer_ram_kv && defer_ram_pool;
        if (use_defer_pool) {
            bool parent_alive = false;
            std::size_t parent_bytes = 0ULL;
            for (const auto& s_slot : ram_slots_) {
                if (s_slot.seq_len == bg_parent_seq_len &&
                    s_slot.prefix_sha256 == bg_parent_sha &&
                    !s_slot.qsa_idx_pool.empty()) {
                    parent_alive = true;
                    parent_bytes = s_slot.memory_bytes();
                    break;
                }
            }
            const std::size_t needed_with_parent =
                c.memory_bytes() + extra_kv_bytes + pool_total_el * sizeof(fp16_t) + parent_bytes;
            if (!parent_alive || cfg_.max_ram_slots < 2U ||
                (cfg_.max_ram_bytes > 0U && needed_with_parent > cfg_.max_ram_bytes)) {
                use_defer_pool = false;
                if (active_pool > 0U) {
                    resize_thp(c.qsa_idx_pool, pool_total_el);
                    for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                        const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
                        if (!download_vram_via_dma_ring_locked(
                                c.qsa_idx_pool.data() + q * p_elems,
                                sm.qsa_indexer_pool_by_slot(q, 0),
                                p_elems * sizeof(fp16_t), stream)) {
                            return set_err(err_out, "DMA ring export failed for fallback QSA pooled indexer");
                        }
                    }
                }
            }
        }
        const std::size_t extra_pool_bytes = use_defer_pool ? (pool_total_el * sizeof(fp16_t)) : 0ULL;
        PrefixCheckpoint* slot_ptr = nullptr;
        if (!insert_checkpoint_locked(std::move(c),
                                      extra_kv_bytes + extra_pool_bytes,
                                      use_defer_pool ? &bg_parent_sha : nullptr,
                                      use_defer_pool ? bg_parent_seq_len : 0U,
                                      &slot_ptr,
                                      err_out)) {
            return false;
        }
        if (defer_ram_kv && slot_ptr != nullptr) {
            const fp16_t* parent_pool_src = nullptr;
            if (use_defer_pool) {
                for (const auto& s_slot : ram_slots_) {
                    if (s_slot.seq_len == bg_parent_seq_len &&
                        s_slot.prefix_sha256 == bg_parent_sha &&
                        !s_slot.qsa_idx_pool.empty()) {
                        parent_pool_src = s_slot.qsa_idx_pool.data();
                        break;
                    }
                }
                if (parent_pool_src == nullptr) {
                    ram_used_bytes_ =
                        (ram_used_bytes_ >= extra_pool_bytes) ? (ram_used_bytes_ - extra_pool_bytes) : 0U;
                }
            }
            const uint32_t win_start = cap_seq_len - cap_active_kv;
            const uint32_t r0 = win_start % cap_W;
            const uint32_t tail_n = cap_active_kv - r0;
            std::vector<const uint8_t*> src_k(cap_nq), src_v(cap_nq);
            for (uint32_t q = 0; q < cap_nq; ++q) {
                src_k[q] = read_only_host_kv_k(sm, q, 0);
                src_v[q] = read_only_host_kv_v(sm, q, 0);
            }
            {
                std::lock_guard<std::mutex> blk(bg_kv_mu_);
                bg_kv_go_ = !pause_bg_until_release;
            }
            bg_kv_thread_ = std::thread(
                [this, slot_ptr, kv_total_bytes, cap_active_kv, cell_bytes, win_start, r0, tail_n, cap_nq,
                 sk = std::move(src_k), sv = std::move(src_v),
                 parent_pool_src, pool_total_el, active_pool, bg_parent_pool, bg_safe_parent_pool,
                 ptail = std::move(bg_pool_tail)]() {
                    {
                        std::unique_lock<std::mutex> blk(bg_kv_mu_);
                        bg_kv_cv_.wait(blk, [this]() { return bg_kv_go_; });
                    }
                    auto alloc_thp = [](auto& vec, std::size_t n) {
                        vec.reserve(n);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                        const std::size_t b = n * sizeof(typename std::decay_t<decltype(vec)>::value_type);
                        if (b >= (4ULL * 1024ULL * 1024ULL) && vec.data() != nullptr) {
                            (void)::madvise(vec.data(), b, MADV_HUGEPAGE);
                        }
#endif
                        vec.resize(n);
                    };
                    const std::size_t layer_bytes = static_cast<std::size_t>(cap_active_kv) * cell_bytes;
                    std::thread tk([&]() {
                        alloc_thp(slot_ptr->qsa_vram_k, kv_total_bytes);
                        for (uint32_t q = 0; q < cap_nq; ++q) {
                            uint8_t* dst = slot_ptr->qsa_vram_k.data() + static_cast<std::size_t>(q) * layer_bytes;
                            std::memcpy(dst + static_cast<std::size_t>(r0) * cell_bytes,
                                        sk[q] + static_cast<std::size_t>(win_start) * cell_bytes,
                                        static_cast<std::size_t>(tail_n) * cell_bytes);
                            if (r0 > 0U) {
                                std::memcpy(dst,
                                            sk[q] + static_cast<std::size_t>(win_start + tail_n) * cell_bytes,
                                            static_cast<std::size_t>(r0) * cell_bytes);
                            }
                        }
                    });
                    std::thread tp;
                    if (parent_pool_src != nullptr && pool_total_el > 0U) {
                        tp = std::thread([&]() {
                            alloc_thp(slot_ptr->qsa_idx_pool, pool_total_el);
                            const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
                            const std::size_t pp_elems = static_cast<std::size_t>(bg_parent_pool) * kIndexerDim;
                            const std::size_t copy_bytes =
                                static_cast<std::size_t>(bg_safe_parent_pool) * kIndexerDim * sizeof(fp16_t);
                            const uint32_t rem_blks = active_pool - bg_safe_parent_pool;
                            const std::size_t rem_elems = static_cast<std::size_t>(rem_blks) * kIndexerDim;
                            for (uint32_t q = 0; q < cap_nq; ++q) {
                                fp16_t* dst_q = slot_ptr->qsa_idx_pool.data() + static_cast<std::size_t>(q) * p_elems;
                                std::memcpy(dst_q, parent_pool_src + static_cast<std::size_t>(q) * pp_elems, copy_bytes);
                                if (rem_blks > 0U) {
                                    std::memcpy(dst_q + static_cast<std::size_t>(bg_safe_parent_pool) * kIndexerDim,
                                                ptail.data() + static_cast<std::size_t>(q) * rem_elems,
                                                rem_elems * sizeof(fp16_t));
                                }
                            }
                        });
                    }
                    alloc_thp(slot_ptr->qsa_vram_v, kv_total_bytes);
                    for (uint32_t q = 0; q < cap_nq; ++q) {
                        uint8_t* dst = slot_ptr->qsa_vram_v.data() + static_cast<std::size_t>(q) * layer_bytes;
                        std::memcpy(dst + static_cast<std::size_t>(r0) * cell_bytes,
                                    sv[q] + static_cast<std::size_t>(win_start) * cell_bytes,
                                    static_cast<std::size_t>(tail_n) * cell_bytes);
                        if (r0 > 0U) {
                            std::memcpy(dst,
                                        sv[q] + static_cast<std::size_t>(win_start + tail_n) * cell_bytes,
                                        static_cast<std::size_t>(r0) * cell_bytes);
                        }
                    }
                    tk.join();
                    if (tp.joinable()) tp.join();
                });
        }
    }
    if (want_nvme) {
        return persist_session_to_nvme(
            sm, nvme_path_out, false, stream, nullptr, err_out, opt_last_h_nextn);
    }
    return true;
}

void PrefixCache::update_ram_expert_counts(std::span<const int32_t> prefix_tokens,
                                           const uint32_t* counts_40x256,
                                           const uint32_t* mtp_counts_256) noexcept {
    if (counts_40x256 == nullptr || prefix_tokens.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
    if (!initialized_) return;
    const std::size_t n = prefix_tokens.size();
    PrefixCheckpoint* best = nullptr;
    for (auto& s : ram_slots_) {
        if (s.seq_len > 0U && s.seq_len <= n && s.tokens.size() == s.seq_len &&
            std::memcmp(s.tokens.data(), prefix_tokens.data(), s.seq_len * sizeof(int32_t)) == 0) {
            if (best == nullptr || s.seq_len > best->seq_len) {
                best = &s;
            }
        }
    }
    if (best != nullptr) {
        best->expert_counts.assign(counts_40x256, counts_40x256 + (kNumBackboneLayers * kNumExperts));
        if (mtp_counts_256 != nullptr) {
            best->mtp_expert_counts.assign(mtp_counts_256, mtp_counts_256 + kNumExperts);
        }
    }
}

bool PrefixCache::peek_ram_expert_counts(int32_t ram_slot_index,
                                         std::vector<uint32_t>* out_counts) const {
    if (out_counts == nullptr || ram_slot_index < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || static_cast<std::size_t>(ram_slot_index) >= ram_slots_.size()) {
        return false;
    }
    const auto& ec = ram_slots_[static_cast<std::size_t>(ram_slot_index)].expert_counts;
    if (ec.size() != (kNumBackboneLayers * kNumExperts)) {
        return false;
    }
    *out_counts = ec;
    return true;
}

PrefixMatchResult PrefixCache::match_longest_prefix(
    std::span<const int32_t> query_tokens,
    uint32_t min_tail_tokens_to_eval,
    uint64_t expected_fingerprint,
    std::optional<KvPrecision> expected_kv_precision) const {
    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
    PrefixMatchResult best{};
    if (!initialized_ || query_tokens.size() <= min_tail_tokens_to_eval) {
        return best;
    }
    const std::size_t max_match = query_tokens.size() - min_tail_tokens_to_eval;
    const uint64_t want_fp =
        (expected_fingerprint != 0ULL) ? expected_fingerprint : cfg_.model_fingerprint;

    for (std::size_t i = 0; i < ram_slots_.size(); ++i) {
        const auto& s = ram_slots_[i];
        if (s.seq_len == 0 || s.seq_len > max_match) {
            continue;
        }
        if (expected_kv_precision.has_value() && s.kv_precision != *expected_kv_precision) {
            continue;
        }
        if (want_fp != 0ULL && s.model_fingerprint != 0ULL && s.model_fingerprint != want_fp) {
            continue;
        }
        if (s.seq_len > best.matched_tokens &&
            std::memcmp(s.tokens.data(),
                        query_tokens.data(),
                        s.seq_len * sizeof(int32_t)) == 0) {
            best.hit = true;
            best.from_nvme = false;
            best.ram_slot_index = static_cast<int32_t>(i);
            best.matched_tokens = s.seq_len;
            best.prefix_sha256 = s.prefix_sha256;
            best.nvme_path.clear();
        }
    }

    if (cfg_.auto_hydrate_nvme_on_miss) {
        for (const auto& e : nvme_index_) {
            if (e.seq_len == 0 || e.seq_len > max_match || e.seq_len <= best.matched_tokens) {
                continue;
            }
            if (expected_kv_precision.has_value() && e.kv_precision != *expected_kv_precision) {
                continue;
            }
            if (want_fp != 0ULL && e.model_fingerprint != 0ULL &&
                e.model_fingerprint != want_fp) {
                continue;
            }
            if (std::memcmp(e.tokens.data(),
                            query_tokens.data(),
                            e.seq_len * sizeof(int32_t)) == 0) {
                best.hit = true;
                best.from_nvme = true;
                best.ram_slot_index = -1;
                best.matched_tokens = e.seq_len;
                best.prefix_sha256 = e.prefix_sha256;
                best.nvme_path = e.file_path;
            }
        }
    }
    return best;
}

bool PrefixCache::restore_ram_checkpoint(std::size_t slot_idx,
                                         StateManager* sm,
                                         hipStream_t stream,
                                         HydrationStats* stats_out,
                                         std::string* err_out,
                                         bool defer_host_kv_backfill) {
    if (sm == nullptr || !sm->is_initialized()) {
        return set_err(err_out, "Target StateManager uninitialized");
    }
    const uint64_t t0 = monotonic_raw_ns();

    std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
    if (!initialized_ || slot_idx >= ram_slots_.size()) {
        return set_err(err_out, "RAM slot index out of range");
    }
    PrefixCheckpoint& c = ram_slots_[slot_idx];
    if (c.seq_len > sm->max_seq_len() || c.num_qsa_layers != sm->num_qsa_layers() ||
        c.gdn_conv_channels != sm->config().gdn_conv_channels ||
        c.ple_conv_channels != sm->config().ple_conv_channels ||
        c.kv_precision != sm->kv_precision()) {
        return set_err(err_out, "PrefixCheckpoint dimensions or KV precision incompatible with target StateManager");
    }
    if (compute_ram_meta_crc(c) != c.payload_crc64) {
        return set_err(err_out, "PrefixCheckpoint RAM CRC64 mismatch");
    }
    const bool live_prefix_matches =
        (sm->seq_len() >= c.seq_len &&
         sm->token_history().size() >= c.seq_len &&
         std::memcmp(sm->token_history().data(), c.tokens.data(), c.seq_len * sizeof(int32_t)) == 0);
    const bool live_host_kv_matches =
        (!c.has_host_kv && c.seq_len > sm->vram_kv_window() &&
         sm->has_host_kv_backing() && live_prefix_matches);
    const bool live_host_kv_clean =
        live_prefix_matches && sm->has_host_kv_backing() &&
        sm->host_kv_synced_len() >= c.seq_len &&
        (c.num_qsa_layers <= kNumBackboneQsaLayers ||
         sm->host_kv_mtp_synced_len() >= c.mtp_kv_len);
    if (c.seq_len > sm->vram_kv_window() &&
        (!sm->has_host_kv_backing() || (!c.has_host_kv && !live_host_kv_matches))) {
        return set_err(err_out, "Checkpoint > vram_kv_window requires Tier-512K host KV backing");
    }

    const uint32_t old_seq_len = sm->seq_len();
    const uint32_t old_mtp_kv_len = sm->mtp_kv_len();
    (void)sm->rollback_to(0, /*clean_rejected_vram_tail=*/false, stream);
    sm->clear_gdn_replay_pending();
    sm->set_mtp_kv_len(0);
    sm->clear_mtp_refresh_queue();

    if (!upload_vram_via_dma_ring_locked(sm->gdn_state_s_by_slot(0), c.gdn_s.data(),
                                         c.gdn_s.size() * sizeof(float), stream) ||
        !upload_vram_via_dma_ring_locked(sm->gdn_conv_ring_by_slot(0, 0), c.gdn_conv_ring.data(),
                                         c.gdn_conv_ring.size() * sizeof(float), stream) ||
        !upload_vram_via_dma_ring_locked(sm->ple_conv_ring(0), c.ple_conv_ring.data(),
                                         c.ple_conv_ring.size() * sizeof(float), stream) ||
        !upload_vram_via_dma_ring_locked(sm->qsa_indexer_tail_by_slot(0, 0), c.qsa_idx_tail.data(),
                                         c.qsa_idx_tail.size() * sizeof(fp16_t), stream)) {
        return set_err(err_out, "Failed uploading GDN/PLE/tail from RAM checkpoint");
    }

    const uint32_t win = sm->vram_kv_window();
    const uint32_t active_kv = std::min(c.seq_len, win);
    const uint32_t active_pool = c.seq_len / kIndexerPoolStride;
    const uint32_t max_pool = (sm->max_seq_len() + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    const uint32_t old_pool =
        std::min<uint32_t>(max_pool, (old_seq_len + kIndexerPoolStride) / kIndexerPoolStride);
    const bool mtp_live_intact = (c.num_qsa_layers <= kNumBackboneQsaLayers) ||
                                 (old_mtp_kv_len >= c.mtp_kv_len && c.mtp_kv_len == c.seq_len);
    const bool can_reuse_linear_vram =
        live_prefix_matches && mtp_live_intact && (old_seq_len <= win) && (c.seq_len <= win);
    const uint32_t ring_overwritten = (old_seq_len > c.seq_len) ? (old_seq_len - c.seq_len) : 0U;
    const bool can_reuse_ring_vram =
        live_prefix_matches && mtp_live_intact && (c.seq_len > win) && (ring_overwritten < win);

    const std::size_t cell_bytes = sm->kv_cell_bytes();
    if (can_reuse_linear_vram) {
        for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
            if (old_seq_len > active_kv) {
                const std::size_t rem_bytes =
                    static_cast<std::size_t>(old_seq_len - active_kv) * cell_bytes;
                (void)hipMemsetAsync(sm->qsa_vram_k_raw_by_slot(q, active_kv), 0, rem_bytes, stream);
                (void)hipMemsetAsync(sm->qsa_vram_v_raw_by_slot(q, active_kv), 0, rem_bytes, stream);
            }
            if (old_pool > active_pool) {
                const std::size_t rem_p_bytes =
                    static_cast<std::size_t>(old_pool - active_pool) * kIndexerDim * sizeof(fp16_t);
                (void)hipMemsetAsync(sm->qsa_indexer_pool_by_slot(q, active_pool), 0, rem_p_bytes, stream);
            }
        }
    } else if (can_reuse_ring_vram) {
        const std::size_t kv_layer_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
        for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
            uint32_t done_ov = 0U;
            while (done_ov < ring_overwritten) {
                const uint32_t slot = (c.seq_len + done_ov) % win;
                const uint32_t span = std::min<uint32_t>(ring_overwritten - done_ov, win - slot);
                const std::size_t off_b = static_cast<std::size_t>(slot) * cell_bytes;
                const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
                if (!upload_vram_via_dma_ring_locked(sm->qsa_vram_k_raw_by_slot(q, slot),
                                                     c.qsa_vram_k.data() + q * kv_layer_bytes + off_b,
                                                     bytes, stream) ||
                    !upload_vram_via_dma_ring_locked(sm->qsa_vram_v_raw_by_slot(q, slot),
                                                     c.qsa_vram_v.data() + q * kv_layer_bytes + off_b,
                                                     bytes, stream)) {
                    return set_err(err_out, "Failed restoring wrapped ring KV slots from RAM checkpoint");
                }
                done_ov += span;
            }
            if (old_pool > active_pool) {
                const std::size_t rem_p_bytes =
                    static_cast<std::size_t>(old_pool - active_pool) * kIndexerDim * sizeof(fp16_t);
                (void)hipMemsetAsync(sm->qsa_indexer_pool_by_slot(q, active_pool), 0, rem_p_bytes, stream);
            }
        }
    } else {
        if (active_kv > 0U && active_kv == win) {
            const std::size_t total_kv_bytes =
                static_cast<std::size_t>(c.num_qsa_layers) * active_kv * cell_bytes;
            if (!upload_vram_via_dma_ring_locked(sm->qsa_vram_k_raw_by_slot(0, 0),
                                                 c.qsa_vram_k.data(),
                                                 total_kv_bytes, stream) ||
                !upload_vram_via_dma_ring_locked(sm->qsa_vram_v_raw_by_slot(0, 0),
                                                 c.qsa_vram_v.data(),
                                                 total_kv_bytes, stream)) {
                return set_err(err_out, "Failed bulk uploading QSA VRAM KV from RAM checkpoint");
            }
        } else if (active_kv > 0U) {
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                const std::size_t kv_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
                if (!upload_vram_via_dma_ring_locked(sm->qsa_vram_k_raw_by_slot(q, 0),
                                                     c.qsa_vram_k.data() + q * kv_bytes,
                                                     kv_bytes, stream) ||
                    !upload_vram_via_dma_ring_locked(sm->qsa_vram_v_raw_by_slot(q, 0),
                                                     c.qsa_vram_v.data() + q * kv_bytes,
                                                     kv_bytes, stream)) {
                    return set_err(err_out, "Failed uploading QSA VRAM KV from RAM checkpoint");
                }
            }
        }
        for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
            if (old_seq_len > 0U && active_kv < win) {
                const std::size_t rem_bytes =
                    static_cast<std::size_t>(win - active_kv) * cell_bytes;
                (void)hipMemsetAsync(sm->qsa_vram_k_raw_by_slot(q, active_kv), 0, rem_bytes, stream);
                (void)hipMemsetAsync(sm->qsa_vram_v_raw_by_slot(q, active_kv), 0, rem_bytes, stream);
            }
            if (active_pool > 0U) {
                const std::size_t p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
                if (!upload_vram_via_dma_ring_locked(sm->qsa_indexer_pool_by_slot(q, 0),
                                                     c.qsa_idx_pool.data() + q * p_elems,
                                                     p_elems * sizeof(fp16_t), stream)) {
                    return set_err(err_out, "Failed uploading QSA pooled indexer from RAM checkpoint");
                }
            }
            if (old_seq_len > 0U && old_pool > active_pool) {
                (void)hipMemsetAsync(sm->qsa_indexer_pool_by_slot(q, active_pool),
                                     0,
                                     static_cast<std::size_t>(old_pool - active_pool) * kIndexerDim *
                                         sizeof(fp16_t),
                                     stream);
            }
        }
    }

    bool host_kv_backfill_deferred = false;
    if (c.has_host_kv && sm->has_host_kv_backing()) {
        const std::size_t per_layer_bytes = static_cast<std::size_t>(c.seq_len) * cell_bytes;
        for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
            std::memcpy(sm->host_kv_k_raw_by_slot(q, 0),
                        c.host_kv_k.data() + q * per_layer_bytes,
                        per_layer_bytes);
            std::memcpy(sm->host_kv_v_raw_by_slot(q, 0),
                        c.host_kv_v.data() + q * per_layer_bytes,
                        per_layer_bytes);
            if (old_seq_len > c.seq_len) {
                const std::size_t rem_b =
                    static_cast<std::size_t>(old_seq_len - c.seq_len) * cell_bytes;
                std::memset(sm->host_kv_k_raw_by_slot(q, c.seq_len), 0, rem_b);
                std::memset(sm->host_kv_v_raw_by_slot(q, c.seq_len), 0, rem_b);
            }
        }
        sm->mark_host_kv_synced(c.seq_len, std::min(c.seq_len, c.mtp_kv_len));
    } else if (live_host_kv_matches || live_host_kv_clean) {
        if (old_seq_len > c.seq_len) {
            const std::size_t rem_b =
                static_cast<std::size_t>(old_seq_len - c.seq_len) * cell_bytes;
            for (uint32_t q = 0; q < c.num_qsa_layers; ++q) {
                std::memset(sm->host_kv_k_raw_by_slot(q, c.seq_len), 0, rem_b);
                std::memset(sm->host_kv_v_raw_by_slot(q, c.seq_len), 0, rem_b);
            }
        }
        sm->mark_host_kv_synced(c.seq_len, std::min(c.seq_len, c.mtp_kv_len));
    } else if (sm->has_host_kv_backing() && c.seq_len <= win) {
        const std::size_t layer_bytes = static_cast<std::size_t>(active_kv) * cell_bytes;
        const std::size_t total_kv_b = static_cast<std::size_t>(c.num_qsa_layers) * layer_bytes;
        if (c.qsa_vram_k.size() >= total_kv_b && c.qsa_vram_v.size() >= total_kv_b) {
            if (defer_host_kv_backfill) {
                const uint32_t bg_nq = c.num_qsa_layers;
                const uint32_t bg_active_kv = active_kv;
                const uint32_t bg_seq_len = c.seq_len;
                const uint32_t bg_mtp_kv_len = c.mtp_kv_len;
                const uint32_t bg_clear_to = std::max(old_seq_len, c.seq_len);
                const uint8_t* src_k = c.qsa_vram_k.data();
                const uint8_t* src_v = c.qsa_vram_v.data();
                std::vector<uint8_t*> dst_k(bg_nq), dst_v(bg_nq);
                for (uint32_t q = 0; q < bg_nq; ++q) {
                    dst_k[q] = static_cast<uint8_t*>(sm->host_kv_k_raw_by_slot(q, 0));
                    dst_v[q] = static_cast<uint8_t*>(sm->host_kv_v_raw_by_slot(q, 0));
                }
                sm->mark_host_kv_synced(0U, 0U);
                sm->set_host_kv_backfill_barrier(&PrefixCache::flush_host_kv_barrier_cb, this);
                bg_kv_target_sm_ = sm;
                {
                    std::lock_guard<std::mutex> blk(bg_kv_mu_);
                    bg_kv_go_ = false;
                }
                // D4-P0-1: Deferred backfill copies [0..valid_len), zeroes internal gap [valid_len..bg_seq_len),
                // and only zeroes stale tail [protected_tail..bg_clear_to) where protected_tail skips any
                // newly written tail [bg_seq_len..synced_now), then advances watermarks monotonically!
                bg_kv_thread_ = std::thread(
                    [this, sm, bg_nq, bg_active_kv, bg_seq_len, bg_mtp_kv_len, bg_clear_to,
                     cell_bytes, layer_bytes, src_k, src_v,
                     dk = std::move(dst_k), dv = std::move(dst_v)]() {
                        unpin_io_worker_thread();
                        {
                            std::unique_lock<std::mutex> blk(bg_kv_mu_);
                            bg_kv_cv_.wait(blk, [this]() { return bg_kv_go_; });
                        }
                        const uint32_t bb_prot = std::max(bg_seq_len, sm->host_kv_synced_len());
                        const uint32_t mtp_prot = std::max(bg_seq_len, sm->host_kv_mtp_synced_len());
                        for (uint32_t q = 0; q < bg_nq; ++q) {
                            const bool is_bb = (q < kNumBackboneQsaLayers);
                            const uint32_t valid_len =
                                is_bb ? bg_active_kv : std::min(bg_active_kv, bg_mtp_kv_len);
                            if (valid_len > 0U) {
                                const std::size_t copy_bytes =
                                    static_cast<std::size_t>(valid_len) * cell_bytes;
                                std::memcpy(dk[q], src_k + static_cast<std::size_t>(q) * layer_bytes,
                                            copy_bytes);
                                std::memcpy(dv[q], src_v + static_cast<std::size_t>(q) * layer_bytes,
                                            copy_bytes);
                            }
                            if (bg_seq_len > valid_len) {
                                const std::size_t gap_b =
                                    static_cast<std::size_t>(bg_seq_len - valid_len) * cell_bytes;
                                std::memset(dk[q] + static_cast<std::size_t>(valid_len) * cell_bytes,
                                            0, gap_b);
                                std::memset(dv[q] + static_cast<std::size_t>(valid_len) * cell_bytes,
                                            0, gap_b);
                            }
                            const uint32_t prot_tail = is_bb ? bb_prot : mtp_prot;
                            if (bg_clear_to > prot_tail) {
                                const std::size_t rem_b =
                                    static_cast<std::size_t>(bg_clear_to - prot_tail) * cell_bytes;
                                std::memset(dk[q] + static_cast<std::size_t>(prot_tail) * cell_bytes,
                                            0, rem_b);
                                std::memset(dv[q] + static_cast<std::size_t>(prot_tail) * cell_bytes,
                                            0, rem_b);
                            }
                        }
                        sm->complete_host_kv_backfill(bg_seq_len, std::min(bg_seq_len, bg_mtp_kv_len));
                    });
                host_kv_backfill_deferred = true;
            } else {
                auto copy_host_layer = [&](uint32_t q) {
                    const uint32_t valid_len =
                        (q < kNumBackboneQsaLayers) ? active_kv : std::min(active_kv, c.mtp_kv_len);
                    if (valid_len > 0U) {
                        const std::size_t copy_bytes = static_cast<std::size_t>(valid_len) * cell_bytes;
                        std::memcpy(sm->host_kv_k_raw_by_slot(q, 0),
                                    c.qsa_vram_k.data() + static_cast<std::size_t>(q) * layer_bytes,
                                    copy_bytes);
                        std::memcpy(sm->host_kv_v_raw_by_slot(q, 0),
                                    c.qsa_vram_v.data() + static_cast<std::size_t>(q) * layer_bytes,
                                    copy_bytes);
                    }
                    const uint32_t clear_to = std::max(old_seq_len, c.seq_len);
                    if (clear_to > valid_len) {
                        const std::size_t rem_b =
                            static_cast<std::size_t>(clear_to - valid_len) * cell_bytes;
                        std::memset(sm->host_kv_k_raw_by_slot(q, valid_len), 0, rem_b);
                        std::memset(sm->host_kv_v_raw_by_slot(q, valid_len), 0, rem_b);
                    }
                };
                if (total_kv_b >= (4ULL << 20)) {
                    const uint32_t mid_q = c.num_qsa_layers / 2U;
                    std::thread t0([&]() {
                        for (uint32_t q = 0; q < mid_q; ++q) copy_host_layer(q);
                    });
                    for (uint32_t q = mid_q; q < c.num_qsa_layers; ++q) copy_host_layer(q);
                    t0.join();
                } else {
                    for (uint32_t q = 0; q < c.num_qsa_layers; ++q) copy_host_layer(q);
                }
                sm->mark_host_kv_synced(c.seq_len, std::min(c.seq_len, c.mtp_kv_len));
            }
        }
    }
    (void)host_kv_backfill_deferred;

    if (stream != nullptr) {
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
    } else {
        if (hipDeviceSynchronize() != hipSuccess) return false;
    }

    (void)sm->advance(c.seq_len, c.tokens.data(), 0);
    sm->set_mtp_kv_len(c.mtp_kv_len);
    for (const auto& item : c.mtp_pending) {
        sm->push_mtp_refresh(item);
    }
    c.lru_tick = ++tick_counter_;

    if (stats_out != nullptr) {
        const double ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
        const std::size_t bytes = c.memory_bytes();
        stats_out->ok = true;
        stats_out->from_nvme = false;
        stats_out->matched_tokens = c.seq_len;
        stats_out->total_bytes = bytes;
        stats_out->elapsed_ms = ms;
        stats_out->bandwidth_gbps = (ms > 0.0) ? (static_cast<double>(bytes) / (ms * 1e6)) : 0.0;
        stats_out->source_path = "ram_slot_" + std::to_string(slot_idx);
        stats_out->last_h_nextn = c.last_h_nextn;
        stats_out->expert_counts = c.expert_counts;
        stats_out->mtp_expert_counts = c.mtp_expert_counts;
    }
    return true;
}

bool PrefixCache::restore_longest_prefix(std::span<const int32_t> query_tokens,
                                         StateManager* sm,
                                         uint32_t min_tail_tokens_to_eval,
                                         hipStream_t stream,
                                         HydrationStats* stats_out,
                                         std::string* err_out,
                                         bool defer_host_kv_backfill) {
    if (sm == nullptr || !sm->is_initialized()) {
        return set_err(err_out, "Null or uninitialized StateManager");
    }
    uint64_t fp = 0;
    bool try_rescan = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.lookups;
        fp = resolve_fingerprint_locked(sm->config());
        try_rescan = !cfg_.nvme_hydration_dir.empty() && cfg_.auto_hydrate_nvme_on_miss &&
                     nvme_index_.empty();
    }
    if (try_rescan) {
        (void)discover_nvme_sessions(nullptr);
    }

    const KvPrecision want_prec = sm->kv_precision();
    PrefixMatchResult m = match_longest_prefix(query_tokens, min_tail_tokens_to_eval, fp, want_prec);
    if (!m.hit && !try_rescan && !cfg_.nvme_hydration_dir.empty() &&
        cfg_.auto_hydrate_nvme_on_miss) {
        (void)discover_nvme_sessions(nullptr);
        m = match_longest_prefix(query_tokens, min_tail_tokens_to_eval, fp, want_prec);
    }

    if (!m.hit) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.misses;
        return false;
    }

    if (!m.from_nvme && m.ram_slot_index >= 0) {
        std::string ram_err;
        const bool ok = restore_ram_checkpoint(
            static_cast<std::size_t>(m.ram_slot_index), sm, stream, stats_out, &ram_err,
            defer_host_kv_backfill);
        if (ok) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.ram_hits;
            return true;
        }
        std::string nvme_fallback_path;
        if (cfg_.auto_hydrate_nvme_on_miss) {
            std::lock_guard<std::mutex> lk(mu_);
            const std::size_t max_match =
                (query_tokens.size() > min_tail_tokens_to_eval)
                    ? (query_tokens.size() - min_tail_tokens_to_eval)
                    : 0U;
            uint32_t best_len = 0U;
            for (const auto& e : nvme_index_) {
                if (e.seq_len == 0 || e.seq_len > max_match || e.seq_len <= best_len) continue;
                if (e.kv_precision != want_prec) continue;
                if (fp != 0ULL && e.model_fingerprint != 0ULL && e.model_fingerprint != fp) continue;
                if (std::memcmp(e.tokens.data(), query_tokens.data(),
                                e.seq_len * sizeof(int32_t)) == 0) {
                    best_len = e.seq_len;
                    nvme_fallback_path = e.file_path;
                }
            }
        }
        if (nvme_fallback_path.empty()) {
            if (err_out != nullptr) *err_out = ram_err;
            return false;
        }
        m.from_nvme = true;
        m.nvme_path = std::move(nvme_fallback_path);
    }

    const bool ok = hydrate_session_from_nvme(m.nvme_path, sm, stream, stats_out, err_out);
    if (ok) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.nvme_hits;
        for (auto& e : nvme_index_) {
            if (e.file_path == m.nvme_path) {
                e.lru_tick = ++tick_counter_;
                break;
            }
        }
    }
    return ok;
}

bool PrefixCache::persist_session_to_nvme(const StateManager& sm,
                                          std::string* out_path,
                                          bool drop_os_page_cache,
                                          hipStream_t stream,
                                          HydrationStats* stats_out,
                                          std::string* err_out,
                                          const float* opt_last_h_nextn) {
    if (!sm.is_initialized() || sm.seq_len() == 0 ||
        sm.token_history().size() != sm.seq_len()) {
        return set_err(err_out, "StateManager uninitialized or empty seq_len for NVMe persist");
    }

    const uint64_t t0 = monotonic_raw_ns();
    std::string hyd_dir;
    uint32_t n_threads = 8;
    uint64_t fp = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
    wait_bg_kv_locked();
        if (!initialized_ || cfg_.nvme_hydration_dir.empty()) {
            return set_err(err_out, "NVMe hydration directory not configured");
        }
        if (!ensure_dma_ring_locked(err_out)) {
            return false;
        }
        hyd_dir = cfg_.nvme_hydration_dir;
        n_threads = cfg_.io_threads;
        fp = resolve_fingerprint_locked(sm.config());
    }
    if (!ensure_directory_recursive(hyd_dir)) {
        return set_err(err_out, "Failed to create NVMe hydration dir: " + hyd_dir);
    }

    HydrationFileHeader hdr{};
    std::memcpy(hdr.magic, kHydrationMagic.data(), kHydrationMagic.size());
    hdr.format_version = kHydrationFormatVersion;
    hdr.model_fingerprint = fp;
    hdr.seq_len = sm.seq_len();
    hdr.mtp_kv_len = sm.mtp_kv_len();
    hdr.vram_kv_window = sm.vram_kv_window();
    hdr.active_vram_kv = std::min(sm.seq_len(), sm.vram_kv_window());
    hdr.active_pool_blocks = sm.pooled_indexer_blocks();
    hdr.num_qsa_layers = sm.num_qsa_layers();
    hdr.gdn_conv_channels = sm.config().gdn_conv_channels;
    hdr.ple_conv_channels = sm.config().ple_conv_channels;
    hdr.mtp_pending_count = static_cast<uint32_t>(sm.mtp_refresh_queue().size());
    hdr.kv_precision = static_cast<uint32_t>(sm.kv_precision());
    hdr.created_ns = t0;

    const bool has_host_kv =
        (read_only_host_kv_k(sm, 0, 0) != nullptr && read_only_host_kv_v(sm, 0, 0) != nullptr);
    if (has_host_kv) {
        hdr.flags |= kHydFlagHasHostKv;
    }
    if (opt_last_h_nextn != nullptr) {
        hdr.flags |= kHydFlagHasLastHNextn;
    }
    if (sm.kv_precision() == KvPrecision::kInt8) {
        hdr.flags |= kHydFlagKvInt8;
    }

    const Sha256Digest sha = compute_tokens_sha256(sm.token_history());
    std::memcpy(hdr.prefix_sha256, sha.data(), 32);

    // Compute 4 KiB-aligned section layout (VRAM sections first, host_kv planes second)
    uint64_t cur_off = sizeof(HydrationFileHeader);
    auto alloc_sec = [&](HydrationSectionId id, std::size_t sz) {
        cur_off = align_up(cur_off, kHydrationPageAlign);
        hdr.sections[id].offset = cur_off;
        hdr.sections[id].bytes = sz;
        cur_off += sz;
    };

    const std::size_t gdn_s_bytes = kNumGdnLayers * kGdnMatrixElemsPerLayer * sizeof(float);
    const std::size_t gdn_conv_bytes = static_cast<std::size_t>(kNumGdnLayers) *
                                       kConvHistoryRingSlots * hdr.gdn_conv_channels *
                                       sizeof(float);
    const std::size_t ple_conv_bytes =
        static_cast<std::size_t>(kConvHistoryRingSlots) * hdr.ple_conv_channels * sizeof(float);
    const std::size_t pool_layer_bytes =
        static_cast<std::size_t>(hdr.active_pool_blocks) * kIndexerDim * sizeof(fp16_t);
    const std::size_t pool_total_bytes = hdr.num_qsa_layers * pool_layer_bytes;
    const std::size_t tail_total_bytes =
        static_cast<std::size_t>(hdr.num_qsa_layers) * kIndexerTailSlots * kIndexerDim *
        sizeof(fp16_t);
    const std::size_t cell_bytes = sm.kv_cell_bytes();
    const std::size_t vram_kv_layer_bytes =
        static_cast<std::size_t>(hdr.active_vram_kv) * cell_bytes;
    const std::size_t vram_kv_total_bytes = hdr.num_qsa_layers * vram_kv_layer_bytes;
    const std::size_t host_kv_layer_bytes =
        has_host_kv ? (static_cast<std::size_t>(hdr.seq_len) * cell_bytes) : 0U;
    const std::size_t host_kv_total_bytes = hdr.num_qsa_layers * host_kv_layer_bytes;

    alloc_sec(kSecTokens, static_cast<std::size_t>(hdr.seq_len) * sizeof(int32_t));
    alloc_sec(kSecMtpPending, static_cast<std::size_t>(hdr.mtp_pending_count) * sizeof(MtpPendingRefresh));
    alloc_sec(kSecGdnS, gdn_s_bytes);
    alloc_sec(kSecGdnConv, gdn_conv_bytes);
    alloc_sec(kSecPleConv, ple_conv_bytes);
    alloc_sec(kSecQsaIdxPool, pool_total_bytes);
    alloc_sec(kSecQsaIdxTail, tail_total_bytes);
    alloc_sec(kSecQsaVramK, vram_kv_total_bytes);
    alloc_sec(kSecQsaVramV, vram_kv_total_bytes);
    alloc_sec(kSecHostKvK, host_kv_total_bytes);
    alloc_sec(kSecHostKvV, host_kv_total_bytes);
    if (opt_last_h_nextn != nullptr) {
        alloc_sec(kSecLastHNextn, static_cast<std::size_t>(kHcTotalWidth) * sizeof(float));
    }
    hdr.total_file_bytes = align_up(cur_off, kHydrationPageAlign);

    // Stage VRAM sections via double-buffered 8 MiB pinned D2H ring
    const std::size_t vram_slab_bytes = gdn_s_bytes + gdn_conv_bytes + ple_conv_bytes +
                                        pool_total_bytes + tail_total_bytes +
                                        2ULL * vram_kv_total_bytes;
    AnonStagingSlab vram_slab;
    if (!vram_slab.init(vram_slab_bytes)) {
        return set_err(err_out, "Failed to mmap temporary VRAM D2H slab");
    }

    uint8_t* p_gdn_s = vram_slab.data();
    uint8_t* p_gdn_conv = p_gdn_s + gdn_s_bytes;
    uint8_t* p_ple_conv = p_gdn_conv + gdn_conv_bytes;
    uint8_t* p_pool = p_ple_conv + ple_conv_bytes;
    uint8_t* p_tail = p_pool + pool_total_bytes;
    uint8_t* p_vk = p_tail + tail_total_bytes;
    uint8_t* p_vv = p_vk + vram_kv_total_bytes;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!download_vram_via_dma_ring_locked(p_gdn_s, sm.gdn_state_s_by_slot(0), gdn_s_bytes, stream) ||
            !download_vram_via_dma_ring_locked(
                p_gdn_conv, sm.gdn_conv_ring_by_slot(0, 0), gdn_conv_bytes, stream) ||
            !download_vram_via_dma_ring_locked(p_ple_conv, sm.ple_conv_ring(0), ple_conv_bytes, stream) ||
            !download_vram_via_dma_ring_locked(
                p_tail, sm.qsa_indexer_tail_by_slot(0, 0), tail_total_bytes, stream)) {
            return set_err(err_out, "Failed downloading GDN/PLE/tail from VRAM");
        }
        for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
            if (pool_layer_bytes > 0U &&
                !download_vram_via_dma_ring_locked(p_pool + q * pool_layer_bytes,
                                                   sm.qsa_indexer_pool_by_slot(q, 0),
                                                   pool_layer_bytes,
                                                   stream)) {
                return set_err(err_out, "Failed downloading QSA pooled indexer from VRAM");
            }
        }
        if (hdr.active_vram_kv == hdr.vram_kv_window && vram_kv_total_bytes > 0U) {
            if (!download_vram_via_dma_ring_locked(
                    p_vk, sm.qsa_vram_k_by_slot(0, 0), vram_kv_total_bytes, stream) ||
                !download_vram_via_dma_ring_locked(
                    p_vv, sm.qsa_vram_v_by_slot(0, 0), vram_kv_total_bytes, stream)) {
                return set_err(err_out, "Failed downloading contiguous QSA VRAM KV");
            }
        } else {
            for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
                if (vram_kv_layer_bytes > 0U &&
                    (!download_vram_via_dma_ring_locked(p_vk + q * vram_kv_layer_bytes,
                                                        sm.qsa_vram_k_by_slot(q, 0),
                                                        vram_kv_layer_bytes,
                                                        stream) ||
                     !download_vram_via_dma_ring_locked(p_vv + q * vram_kv_layer_bytes,
                                                        sm.qsa_vram_v_by_slot(q, 0),
                                                        vram_kv_layer_bytes,
                                                        stream))) {
                    return set_err(err_out, "Failed downloading partial QSA VRAM KV");
                }
            }
        }
    }

    const std::string hex16 = sha256_to_hex(sha, 16);
    const std::string final_path =
        hyd_dir + "/session_" + kv_precision_name(sm.kv_precision()) + "_" +
        std::to_string(hdr.seq_len) + "_" + hex16 + ".xhyd";
    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t tmp_seq = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
    const std::string tmp_path =
        final_path + ".tmp." + std::to_string(::getpid()) + "." +
        std::to_string(t0) + "." + std::to_string(tmp_seq);

    const int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return set_err(err_out, "Failed to open temporary NVMe session file: " + tmp_path);
    }
    (void)::fchmod(fd, 0600);
    if (::ftruncate(fd, static_cast<off_t>(hdr.total_file_bytes)) != 0) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        return set_err(err_out, "ftruncate failed on temporary NVMe session file");
    }

    struct WriteJob {
        const void* src;
        std::size_t bytes;
        uint64_t offset;
        uint64_t* crc_dst;
    };
    std::vector<WriteJob> jobs;
    jobs.reserve(64);
    jobs.push_back({sm.token_history().data(),
                    hdr.sections[kSecTokens].bytes,
                    hdr.sections[kSecTokens].offset,
                    &hdr.sections[kSecTokens].crc64});
    if (hdr.sections[kSecMtpPending].bytes > 0U) {
        jobs.push_back({sm.mtp_refresh_queue().data(),
                        hdr.sections[kSecMtpPending].bytes,
                        hdr.sections[kSecMtpPending].offset,
                        &hdr.sections[kSecMtpPending].crc64});
    }
    if (opt_last_h_nextn != nullptr && hdr.sections[kSecLastHNextn].bytes > 0U) {
        jobs.push_back({opt_last_h_nextn,
                        hdr.sections[kSecLastHNextn].bytes,
                        hdr.sections[kSecLastHNextn].offset,
                        &hdr.sections[kSecLastHNextn].crc64});
    }
    jobs.push_back({p_gdn_s, gdn_s_bytes, hdr.sections[kSecGdnS].offset, &hdr.sections[kSecGdnS].crc64});
    jobs.push_back(
        {p_gdn_conv, gdn_conv_bytes, hdr.sections[kSecGdnConv].offset, &hdr.sections[kSecGdnConv].crc64});
    jobs.push_back(
        {p_ple_conv, ple_conv_bytes, hdr.sections[kSecPleConv].offset, &hdr.sections[kSecPleConv].crc64});
    jobs.push_back({p_tail,
                    tail_total_bytes,
                    hdr.sections[kSecQsaIdxTail].offset,
                    &hdr.sections[kSecQsaIdxTail].crc64});

    for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
        if (pool_layer_bytes > 0U) {
            jobs.push_back({p_pool + q * pool_layer_bytes,
                            pool_layer_bytes,
                            hdr.sections[kSecQsaIdxPool].offset + q * pool_layer_bytes,
                            &hdr.idx_pool_layer_crc[q]});
        }
        if (vram_kv_layer_bytes > 0U) {
            jobs.push_back({p_vk + q * vram_kv_layer_bytes,
                            vram_kv_layer_bytes,
                            hdr.sections[kSecQsaVramK].offset + q * vram_kv_layer_bytes,
                            &hdr.vram_k_layer_crc[q]});
            jobs.push_back({p_vv + q * vram_kv_layer_bytes,
                            vram_kv_layer_bytes,
                            hdr.sections[kSecQsaVramV].offset + q * vram_kv_layer_bytes,
                            &hdr.vram_v_layer_crc[q]});
        }
        if (has_host_kv && host_kv_layer_bytes > 0U) {
            jobs.push_back({read_only_host_kv_k(sm, q, 0),
                            host_kv_layer_bytes,
                            hdr.sections[kSecHostKvK].offset + q * host_kv_layer_bytes,
                            &hdr.host_k_layer_crc[q]});
            jobs.push_back({read_only_host_kv_v(sm, q, 0),
                            host_kv_layer_bytes,
                            hdr.sections[kSecHostKvV].offset + q * host_kv_layer_bytes,
                            &hdr.host_v_layer_crc[q]});
        }
    }

    std::atomic<std::size_t> next_job{0};
    std::atomic<bool> io_ok{true};
    const std::size_t workers_n = std::min<std::size_t>(n_threads, jobs.size());
    std::vector<std::thread> workers;
    workers.reserve(workers_n);
    for (std::size_t t = 0; t < workers_n; ++t) {
        workers.emplace_back([&]() {
            unpin_io_worker_thread();
            while (io_ok.load(std::memory_order_relaxed)) {
                const std::size_t idx = next_job.fetch_add(1U, std::memory_order_relaxed);
                if (idx >= jobs.size()) {
                    break;
                }
                const WriteJob& jb = jobs[idx];
                if (!pwrite_and_crc64(fd, jb.src, jb.bytes, jb.offset, jb.crc_dst)) {
                    io_ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    vram_slab.release();

    if (!io_ok.load()) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        return set_err(err_out, "Parallel pwrite64 failed writing NVMe session file");
    }

    hdr.header_crc64 = crc64_ecma(&hdr, sizeof(HydrationFileHeader) - sizeof(uint64_t), 0);
    if (!pwrite_exact(fd, &hdr, sizeof(hdr), 0) || ::fsync(fd) != 0) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        return set_err(err_out, "Header write or fsync failed on NVMe session file");
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (drop_os_page_cache) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)drop_os_page_cache;
#endif
    ::close(fd);

    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return set_err(err_out, "Atomic rename failed committing NVMe session file");
    }

    // Sync directory entry for crash-safe durability
    const int dfd = ::open(hyd_dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        bool updated = false;
        for (auto& e : nvme_index_) {
            if (e.file_path == final_path) {
                e.model_fingerprint = fp;
                e.seq_len = hdr.seq_len;
                e.kv_precision = sm.kv_precision();
                e.file_bytes = hdr.total_file_bytes;
                e.lru_tick = ++tick_counter_;
                e.prefix_sha256 = sha;
                e.tokens = sm.token_history();
                updated = true;
                break;
            }
        }
        if (!updated) {
            NvmeSessionEntry e{};
            e.file_path = final_path;
            e.model_fingerprint = fp;
            e.seq_len = hdr.seq_len;
            e.kv_precision = sm.kv_precision();
            e.file_bytes = hdr.total_file_bytes;
            e.lru_tick = ++tick_counter_;
            e.prefix_sha256 = sha;
            e.tokens = sm.token_history();
            nvme_index_.push_back(std::move(e));
        }
        ++stats_.nvme_persists;
        enforce_nvme_budget_locked(final_path);
    }

    if (out_path != nullptr) {
        *out_path = final_path;
    }
    if (stats_out != nullptr) {
        const double ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
        stats_out->ok = true;
        stats_out->from_nvme = true;
        stats_out->matched_tokens = hdr.seq_len;
        stats_out->total_bytes = hdr.total_file_bytes;
        stats_out->elapsed_ms = ms;
        stats_out->bandwidth_gbps =
            (ms > 0.0) ? (static_cast<double>(hdr.total_file_bytes) / (ms * 1e6)) : 0.0;
        stats_out->source_path = final_path;
    }
    return true;
}

bool PrefixCache::hydrate_session_from_nvme(const std::string& file_path,
                                            StateManager* sm,
                                            hipStream_t stream,
                                            HydrationStats* stats_out,
                                            std::string* err_out) {
    if (sm == nullptr || !sm->is_initialized()) {
        return set_err(err_out, "Target StateManager uninitialized for NVMe hydration");
    }
    const uint64_t t0 = monotonic_raw_ns();

    uint32_t n_threads = 8;
    uint64_t expected_fp = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        wait_bg_kv_locked();
        if (!initialized_) {
            return set_err(err_out, "PrefixCache not initialized");
        }
        if (!ensure_dma_ring_locked(err_out)) {
            return false;
        }
        n_threads = cfg_.io_threads;
        expected_fp = resolve_fingerprint_locked(sm->config());
    }

    const int fd = ::open(file_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return set_err(err_out, "Failed to open NVMe session file: " + file_path);
    }

#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    struct stat st{};
    HydrationFileHeader hdr{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4096 ||
        !pread_exact(fd, &hdr, sizeof(hdr), 0)) {
        ::close(fd);
        return set_err(err_out, "Truncated or unreadable NVMe session header: " + file_path);
    }
    std::string hdr_err;
    if (!validate_hydration_header(hdr, static_cast<uint64_t>(st.st_size), sm, &hdr_err)) {
        ::close(fd);
        return set_err(err_out, hdr_err + ": " + file_path);
    }
    if (expected_fp != 0ULL && hdr.model_fingerprint != 0ULL &&
        hdr.model_fingerprint != expected_fp) {
        ::close(fd);
        return set_err(err_out, "Model fingerprint mismatch in NVMe session: " + file_path);
    }

    const bool file_has_host_kv = (hdr.flags & kHydFlagHasHostKv) != 0U;
    const bool sm_has_host_kv =
        (sm->host_kv_k_by_slot(0, 0) != nullptr && sm->host_kv_v_by_slot(0, 0) != nullptr);
    if (hdr.seq_len > sm->vram_kv_window() && (!file_has_host_kv || !sm_has_host_kv)) {
        ::close(fd);
        return set_err(err_out, "Long-context NVMe session requires Tier-512K host KV backing");
    }

    // Read & verify token history + SHA-256 + MTP pending refresh entries
    std::vector<int32_t> tokens(hdr.seq_len);
    uint64_t tok_crc = 0;
    if (!pread_and_crc64(fd,
                         tokens.data(),
                         hdr.sections[kSecTokens].bytes,
                         hdr.sections[kSecTokens].offset,
                         &tok_crc) ||
        tok_crc != hdr.sections[kSecTokens].crc64) {
        ::close(fd);
        return set_err(err_out, "Token section CRC64 mismatch in NVMe session");
    }
    const Sha256Digest sha = compute_tokens_sha256(tokens);
    if (std::memcmp(sha.data(), hdr.prefix_sha256, 32) != 0) {
        ::close(fd);
        return set_err(err_out, "Token SHA-256 mismatch in NVMe session");
    }

    std::vector<MtpPendingRefresh> mtp_pending(hdr.mtp_pending_count);
    if (hdr.mtp_pending_count > 0U) {
        uint64_t mtp_crc = 0;
        if (!pread_and_crc64(fd,
                             mtp_pending.data(),
                             hdr.sections[kSecMtpPending].bytes,
                             hdr.sections[kSecMtpPending].offset,
                             &mtp_crc) ||
            mtp_crc != hdr.sections[kSecMtpPending].crc64) {
            ::close(fd);
            return set_err(err_out, "MTP pending section CRC64 mismatch");
        }
    }

    std::vector<float> hydrated_last_h_nextn;
    if ((hdr.flags & kHydFlagHasLastHNextn) != 0U &&
        hdr.sections[kSecLastHNextn].bytes == static_cast<std::size_t>(kHcTotalWidth) * sizeof(float)) {
        hydrated_last_h_nextn.resize(kHcTotalWidth);
        uint64_t h_crc = 0;
        if (!pread_and_crc64(fd,
                             hydrated_last_h_nextn.data(),
                             hdr.sections[kSecLastHNextn].bytes,
                             hdr.sections[kSecLastHNextn].offset,
                             &h_crc) ||
            h_crc != hdr.sections[kSecLastHNextn].crc64) {
            ::close(fd);
            return set_err(err_out, "Last h_nextn section CRC64 mismatch");
        }
    }

    // Phase 1: Parallel pread64 + L3-cache CRC64 of all VRAM sections (~870 MiB @ 135K)
    const std::size_t gdn_s_bytes = hdr.sections[kSecGdnS].bytes;
    const std::size_t gdn_conv_bytes = hdr.sections[kSecGdnConv].bytes;
    const std::size_t ple_conv_bytes = hdr.sections[kSecPleConv].bytes;
    const std::size_t pool_total_bytes = hdr.sections[kSecQsaIdxPool].bytes;
    const std::size_t pool_layer_bytes = pool_total_bytes / hdr.num_qsa_layers;
    const std::size_t tail_total_bytes = hdr.sections[kSecQsaIdxTail].bytes;
    const std::size_t vram_kv_total_bytes = hdr.sections[kSecQsaVramK].bytes;
    const std::size_t vram_kv_layer_bytes = vram_kv_total_bytes / hdr.num_qsa_layers;

    const std::size_t vram_slab_bytes = gdn_s_bytes + gdn_conv_bytes + ple_conv_bytes +
                                        pool_total_bytes + tail_total_bytes +
                                        2ULL * vram_kv_total_bytes;
    AnonStagingSlab vram_slab;
    if (!vram_slab.init(vram_slab_bytes)) {
        ::close(fd);
        return set_err(err_out, "Failed to mmap temporary VRAM hydration slab");
    }

    uint8_t* p_gdn_s = vram_slab.data();
    uint8_t* p_gdn_conv = p_gdn_s + gdn_s_bytes;
    uint8_t* p_ple_conv = p_gdn_conv + gdn_conv_bytes;
    uint8_t* p_pool = p_ple_conv + ple_conv_bytes;
    uint8_t* p_tail = p_pool + pool_total_bytes;
    uint8_t* p_vk = p_tail + tail_total_bytes;
    uint8_t* p_vv = p_vk + vram_kv_total_bytes;

    struct ReadJob {
        void* dst;
        std::size_t bytes;
        uint64_t offset;
        uint64_t expected_crc;
        std::size_t zero_tail_bytes;
    };

    auto run_read_jobs = [&](const std::vector<ReadJob>& jobs) -> bool {
        if (jobs.empty()) {
            return true;
        }
        std::atomic<std::size_t> next_idx{0};
        std::atomic<bool> ok{true};
        const std::size_t wn = std::min<std::size_t>(n_threads, jobs.size());
        std::vector<std::thread> pool;
        pool.reserve(wn);
        for (std::size_t t = 0; t < wn; ++t) {
            pool.emplace_back([&]() {
                unpin_io_worker_thread();
                while (ok.load(std::memory_order_relaxed)) {
                    const std::size_t i = next_idx.fetch_add(1U, std::memory_order_relaxed);
                    if (i >= jobs.size()) {
                        break;
                    }
                    const ReadJob& jb = jobs[i];
                    uint64_t got_crc = 0;
                    if (jb.bytes > 0U &&
                        (!pread_and_crc64(fd, jb.dst, jb.bytes, jb.offset, &got_crc) ||
                         got_crc != jb.expected_crc)) {
                        ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                    if (jb.zero_tail_bytes > 0U) {
                        std::memset(static_cast<uint8_t*>(jb.dst) + jb.bytes,
                                    0,
                                    jb.zero_tail_bytes);
                    }
                }
            });
        }
        for (auto& w : pool) {
            w.join();
        }
        return ok.load();
    };

    std::vector<ReadJob> vram_jobs;
    vram_jobs.reserve(40);
    vram_jobs.push_back(
        {p_gdn_s, gdn_s_bytes, hdr.sections[kSecGdnS].offset, hdr.sections[kSecGdnS].crc64, 0U});
    vram_jobs.push_back({p_gdn_conv,
                         gdn_conv_bytes,
                         hdr.sections[kSecGdnConv].offset,
                         hdr.sections[kSecGdnConv].crc64,
                         0U});
    vram_jobs.push_back({p_ple_conv,
                         ple_conv_bytes,
                         hdr.sections[kSecPleConv].offset,
                         hdr.sections[kSecPleConv].crc64,
                         0U});
    vram_jobs.push_back({p_tail,
                         tail_total_bytes,
                         hdr.sections[kSecQsaIdxTail].offset,
                         hdr.sections[kSecQsaIdxTail].crc64,
                         0U});
    for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
        if (pool_layer_bytes > 0U) {
            vram_jobs.push_back({p_pool + q * pool_layer_bytes,
                                 pool_layer_bytes,
                                 hdr.sections[kSecQsaIdxPool].offset + q * pool_layer_bytes,
                                 hdr.idx_pool_layer_crc[q],
                                 0U});
        }
        if (vram_kv_layer_bytes > 0U) {
            vram_jobs.push_back({p_vk + q * vram_kv_layer_bytes,
                                 vram_kv_layer_bytes,
                                 hdr.sections[kSecQsaVramK].offset + q * vram_kv_layer_bytes,
                                 hdr.vram_k_layer_crc[q],
                                 0U});
            vram_jobs.push_back({p_vv + q * vram_kv_layer_bytes,
                                 vram_kv_layer_bytes,
                                 hdr.sections[kSecQsaVramV].offset + q * vram_kv_layer_bytes,
                                 hdr.vram_v_layer_crc[q],
                                 0U});
        }
    }

    if (!run_read_jobs(vram_jobs)) {
        ::close(fd);
        return set_err(err_out, "VRAM section read or CRC64 verification failed: " + file_path);
    }

    // Phase 2: Overlap GPU 8 MiB double-buffered pinned SDMA upload WITH 12-thread NVMe host_kv pread64!
    const uint32_t old_seq_len = sm->seq_len();
    (void)sm->rollback_to(0, /*clean_rejected_vram_tail=*/false, stream);
    sm->clear_gdn_replay_pending();
    sm->set_mtp_kv_len(0);
    sm->clear_mtp_refresh_queue();

    std::vector<ReadJob> host_jobs;
    if (file_has_host_kv && sm_has_host_kv) {
        const std::size_t host_layer_bytes =
            hdr.sections[kSecHostKvK].bytes / hdr.num_qsa_layers;
        const std::size_t stale_tail_bytes =
            (old_seq_len > hdr.seq_len)
                ? (static_cast<std::size_t>(old_seq_len - hdr.seq_len) * sm->kv_cell_bytes())
                : 0U;
        host_jobs.reserve(hdr.num_qsa_layers * 2U);
        for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
            host_jobs.push_back({sm->host_kv_k_by_slot(q, 0),
                                 host_layer_bytes,
                                 hdr.sections[kSecHostKvK].offset + q * host_layer_bytes,
                                 hdr.host_k_layer_crc[q],
                                 stale_tail_bytes});
            host_jobs.push_back({sm->host_kv_v_by_slot(q, 0),
                                 host_layer_bytes,
                                 hdr.sections[kSecHostKvV].offset + q * host_layer_bytes,
                                 hdr.host_v_layer_crc[q],
                                 stale_tail_bytes});
        }
    }

    std::atomic<bool> host_io_ok{true};
    std::thread host_reader([&]() {
        if (!run_read_jobs(host_jobs)) {
            host_io_ok.store(false, std::memory_order_relaxed);
        }
    });

    bool gpu_ok = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gpu_ok =
            upload_vram_via_dma_ring_locked(
                sm->gdn_state_s_by_slot(0), p_gdn_s, gdn_s_bytes, stream) &&
            upload_vram_via_dma_ring_locked(
                sm->gdn_conv_ring_by_slot(0, 0), p_gdn_conv, gdn_conv_bytes, stream) &&
            upload_vram_via_dma_ring_locked(
                sm->ple_conv_ring(0), p_ple_conv, ple_conv_bytes, stream) &&
            upload_vram_via_dma_ring_locked(
                sm->qsa_indexer_tail_by_slot(0, 0), p_tail, tail_total_bytes, stream);

        for (uint32_t q = 0; gpu_ok && q < hdr.num_qsa_layers; ++q) {
            if (pool_layer_bytes > 0U) {
                gpu_ok = upload_vram_via_dma_ring_locked(sm->qsa_indexer_pool_by_slot(q, 0),
                                                         p_pool + q * pool_layer_bytes,
                                                         pool_layer_bytes,
                                                         stream);
            }
        }

        if (gpu_ok && vram_kv_total_bytes > 0U) {
            if (hdr.active_vram_kv == hdr.vram_kv_window) {
                gpu_ok = upload_vram_via_dma_ring_locked(
                             sm->qsa_vram_k_by_slot(0, 0), p_vk, vram_kv_total_bytes, stream) &&
                         upload_vram_via_dma_ring_locked(
                             sm->qsa_vram_v_by_slot(0, 0), p_vv, vram_kv_total_bytes, stream);
            } else {
                for (uint32_t q = 0; gpu_ok && q < hdr.num_qsa_layers; ++q) {
                    gpu_ok =
                        upload_vram_via_dma_ring_locked(sm->qsa_vram_k_by_slot(q, 0),
                                                        p_vk + q * vram_kv_layer_bytes,
                                                        vram_kv_layer_bytes,
                                                        stream) &&
                        upload_vram_via_dma_ring_locked(sm->qsa_vram_v_by_slot(q, 0),
                                                        p_vv + q * vram_kv_layer_bytes,
                                                        vram_kv_layer_bytes,
                                                        stream);
                }
            }
        }

        // Clean unused VRAM tails if StateManager had prior dirty state
        const uint32_t max_pool =
            (sm->max_seq_len() + kIndexerPoolStride - 1U) / kIndexerPoolStride;
        if (gpu_ok && old_seq_len > 0U) {
            if (sm->gdn_replay_stash_by_slot(0) != nullptr &&
                sm->budget().gdn_replay_stash_bytes > 0U) {
                (void)hipMemsetAsync(sm->gdn_replay_stash_by_slot(0),
                                     0,
                                     sm->budget().gdn_replay_stash_bytes,
                                     stream);
            }
            for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
                if (hdr.active_vram_kv < hdr.vram_kv_window) {
                    const std::size_t rem_kv =
                        static_cast<std::size_t>(hdr.vram_kv_window - hdr.active_vram_kv) *
                        sm->kv_cell_bytes();
                    (void)hipMemsetAsync(
                        sm->qsa_vram_k_raw_by_slot(q, hdr.active_vram_kv), 0, rem_kv, stream);
                    (void)hipMemsetAsync(
                        sm->qsa_vram_v_raw_by_slot(q, hdr.active_vram_kv), 0, rem_kv, stream);
                }
                if (hdr.active_pool_blocks < max_pool) {
                    const std::size_t rem_p =
                        static_cast<std::size_t>(max_pool - hdr.active_pool_blocks) * kIndexerDim *
                        sizeof(fp16_t);
                    (void)hipMemsetAsync(
                        sm->qsa_indexer_pool_by_slot(q, hdr.active_pool_blocks), 0, rem_p, stream);
                }
            }
        }
    }

    if (gpu_ok) {
        if (stream != nullptr) {
            gpu_ok = (hipStreamSynchronize(stream) == hipSuccess);
        } else {
            gpu_ok = (hipDeviceSynchronize() == hipSuccess);
        }
    }

    host_reader.join();
    ::close(fd);
    if (gpu_ok && host_io_ok.load() && !file_has_host_kv && sm_has_host_kv &&
        hdr.seq_len <= hdr.vram_kv_window && vram_kv_layer_bytes > 0U) {
        const std::size_t cell_b = sm->kv_cell_bytes();
        for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
            const uint32_t valid_len =
                (q < kNumBackboneQsaLayers) ? hdr.active_vram_kv
                                            : std::min(hdr.active_vram_kv, hdr.mtp_kv_len);
            if (valid_len > 0U) {
                const std::size_t copy_b = static_cast<std::size_t>(valid_len) * cell_b;
                std::memcpy(sm->host_kv_k_raw_by_slot(q, 0), p_vk + q * vram_kv_layer_bytes, copy_b);
                std::memcpy(sm->host_kv_v_raw_by_slot(q, 0), p_vv + q * vram_kv_layer_bytes, copy_b);
            }
            const uint32_t clear_to = std::max(old_seq_len, hdr.seq_len);
            if (clear_to > valid_len) {
                const std::size_t rem_b = static_cast<std::size_t>(clear_to - valid_len) * cell_b;
                std::memset(sm->host_kv_k_raw_by_slot(q, valid_len), 0, rem_b);
                std::memset(sm->host_kv_v_raw_by_slot(q, valid_len), 0, rem_b);
            }
        }
    }
    vram_slab.release();

    if (!gpu_ok || !host_io_ok.load()) {
        (void)sm->reset(stream);
        return set_err(err_out,
                       !gpu_ok ? "GPU SDMA upload failed during NVMe hydration"
                               : "Host KV read/CRC64 failed during NVMe hydration");
    }

    (void)sm->advance(hdr.seq_len, tokens.data(), 0);
    sm->set_mtp_kv_len(hdr.mtp_kv_len);
    for (const auto& item : mtp_pending) {
        sm->push_mtp_refresh(item);
    }
    if (sm_has_host_kv && (file_has_host_kv || hdr.seq_len <= hdr.vram_kv_window)) {
        sm->mark_host_kv_synced(hdr.seq_len, std::min(hdr.seq_len, hdr.mtp_kv_len));
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : nvme_index_) {
            if (e.file_path == file_path) {
                e.lru_tick = ++tick_counter_;
                break;
            }
        }
    }

    if (stats_out != nullptr) {
        const double ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
        stats_out->ok = true;
        stats_out->from_nvme = true;
        stats_out->matched_tokens = hdr.seq_len;
        stats_out->total_bytes = hdr.total_file_bytes;
        stats_out->elapsed_ms = ms;
        stats_out->bandwidth_gbps =
            (ms > 0.0) ? (static_cast<double>(hdr.total_file_bytes) / (ms * 1e6)) : 0.0;
        stats_out->source_path = file_path;
        stats_out->last_h_nextn = std::move(hydrated_last_h_nextn);
    }
    return true;
}

}  // namespace xcal
