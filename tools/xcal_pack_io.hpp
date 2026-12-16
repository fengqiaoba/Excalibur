#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "xcal/pack_format.hpp"

namespace xcal::packer {

// ============================================================================
// 1. O(log N) GF(2)^64 CRC64-ECMA Combine (Zero Re-Read Parallel Checksums)
// ============================================================================

inline uint64_t gf2_matrix_times(const std::array<uint64_t, 64>& mat, uint64_t vec) noexcept {
    uint64_t sum = 0;
    std::size_t idx = 0;
    while (vec != 0) {
        if ((vec & 1ULL) != 0ULL) {
            sum ^= mat[idx];
        }
        vec >>= 1;
        ++idx;
    }
    return sum;
}

inline void gf2_matrix_square(std::array<uint64_t, 64>& square,
                              const std::array<uint64_t, 64>& mat) noexcept {
    for (std::size_t n = 0; n < 64; ++n) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

// Apply linear operator T_{len} (feeding `len` zero bytes into raw reflected CRC64 state)
inline uint64_t crc64_linear_zero_bytes(uint64_t state, uint64_t len) noexcept {
    if (len == 0 || state == 0) {
        return state;
    }
    constexpr uint64_t kPoly = 0xC96C5795D7870F42ULL;
    std::array<uint64_t, 64> odd{};
    std::array<uint64_t, 64> even{};
    odd[0] = kPoly;
    for (std::size_t n = 1; n < 64; ++n) {
        odd[n] = 1ULL << (n - 1);
    }
    gf2_matrix_square(even, odd);  // 2 bits
    gf2_matrix_square(odd, even);  // 4 bits

    uint64_t len_bytes = len;
    // Advance once more so `even` represents 1 full byte (8 bits)
    gf2_matrix_square(even, odd);  // 8 bits = 1 byte
    bool use_even = true;
    while (len_bytes != 0) {
        if ((len_bytes & 1ULL) != 0ULL) {
            state = gf2_matrix_times(use_even ? even : odd, state);
        }
        len_bytes >>= 1;
        if (len_bytes == 0) break;
        if (use_even) {
            gf2_matrix_square(odd, even);
        } else {
            gf2_matrix_square(even, odd);
        }
        use_even = !use_even;
    }
    return state;
}

inline uint64_t crc64_ecma_combine(uint64_t crc1, uint64_t crc2, uint64_t len2) noexcept {
    if (len2 == 0) return crc1;
    return crc64_linear_zero_bytes(crc1, len2) ^ crc2;
}

inline uint64_t crc64_ecma_append_zeros(uint64_t crc1, uint64_t zero_len) noexcept {
    if (zero_len == 0) return crc1;
    return ~crc64_linear_zero_bytes(~crc1, zero_len);
}

inline bool verify_crc64_combine_selftest() noexcept {
    std::array<uint8_t, 1093> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    }
    buf[500] = 0;
    buf[501] = 0;
    buf[502] = 0;
    const uint64_t full = crc64_ecma(buf.data(), buf.size(), 0);
    const uint64_t c1 = crc64_ecma(buf.data(), 500, 0);
    const uint64_t c1z = crc64_ecma_append_zeros(c1, 3);
    const uint64_t c2 = crc64_ecma(buf.data() + 503, buf.size() - 503, 0);
    const uint64_t combined = crc64_ecma_combine(c1z, c2, buf.size() - 503);
    return full == combined;
}

// ============================================================================
// 2. Low-Memory Streaming Output File (pwrite + sync_file_range + DONTNEED)
// ============================================================================

class StreamOutFile {
public:
    StreamOutFile() = default;
    ~StreamOutFile() { close_quiet(); }

    StreamOutFile(const StreamOutFile&) = delete;
    StreamOutFile& operator=(const StreamOutFile&) = delete;

    bool open_prealloc(const std::string& path, uint64_t total_bytes, std::string* err_out) {
        close_quiet();
        path_ = path;
        total_bytes_ = total_bytes;
        fd_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd_ < 0) {
            if (err_out) *err_out = "Failed to create " + path;
            return false;
        }
        if (total_bytes > 0 && ::ftruncate(fd_, static_cast<off_t>(total_bytes)) != 0) {
            if (err_out) *err_out = "ftruncate failed for " + path;
            close_quiet();
            return false;
        }
        return true;
    }

    bool pwrite_at(const void* data, std::size_t len, uint64_t offset) const noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        std::size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(
                fd_, p + done, len - done, static_cast<off_t>(offset + done));
            if (w <= 0) {
                return false;
            }
            done += static_cast<std::size_t>(w);
        }
        return true;
    }

    void hint_async_writeout(uint64_t offset, uint64_t bytes) const noexcept {
#if defined(__linux__)
        if (fd_ >= 0 && bytes > 0) {
            ::sync_file_range(fd_, static_cast<off64_t>(offset),
                              static_cast<off64_t>(bytes), SYNC_FILE_RANGE_WRITE);
        }
#else
        (void)offset;
        (void)bytes;
#endif
    }

    void wait_and_evict_cache(uint64_t offset, uint64_t bytes) const noexcept {
#if defined(__linux__)
        if (fd_ >= 0 && bytes > 0) {
            ::sync_file_range(fd_, static_cast<off64_t>(offset),
                              static_cast<off64_t>(bytes),
                              SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE |
                                  SYNC_FILE_RANGE_WAIT_AFTER);
            ::posix_fadvise(fd_, static_cast<off_t>(offset),
                            static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
        }
#else
        (void)offset;
        (void)bytes;
#endif
    }

    bool finalize_and_close(std::string* err_out) {
        if (fd_ < 0) return true;
#if defined(__linux__)
        if (::fdatasync(fd_) != 0) {
            if (err_out) *err_out = "fdatasync failed for " + path_;
            close_quiet();
            return false;
        }
        if (total_bytes_ > 0) {
            ::posix_fadvise(fd_, 0, static_cast<off_t>(total_bytes_), POSIX_FADV_DONTNEED);
        }
#else
        ::fsync(fd_);
#endif
        ::close(fd_);
        fd_ = -1;
        return true;
    }

    void close_quiet() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

private:
    std::string path_;
    int fd_ = -1;
    uint64_t total_bytes_ = 0;
};

// ============================================================================
// 3. De-interleave Q8_0 -> (qs_plane, d_plane, w_sum_plane) & Optional BF16->Q8
// ============================================================================

inline void deinterleave_q8_rows(const RawBlockQ8_0* src_blocks,
                                 uint64_t num_rows,
                                 uint64_t cols,
                                 int8_t* dst_qs,
                                 fp16_t* dst_d,
                                 int16_t* dst_wsum) noexcept {
    const uint64_t bpr = cols / kQ8BlockSize;
    const uint64_t total_blocks = num_rows * bpr;
    for (uint64_t b = 0; b < total_blocks; ++b) {
        const RawBlockQ8_0& blk = src_blocks[b];
        dst_d[b] = blk.d;
        std::memcpy(dst_qs + b * kQ8BlockSize, blk.qs, kQ8BlockSize);
        int32_t sum = 0;
        for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
            sum += static_cast<int32_t>(blk.qs[k]);
        }
        dst_wsum[b] = static_cast<int16_t>(sum);
    }
}

inline void quantize_bf16_rows_to_q8s(const bf16_t* src_bf16,
                                      uint64_t num_rows,
                                      uint64_t cols,
                                      int8_t* dst_qs,
                                      fp16_t* dst_d,
                                      int16_t* dst_wsum) noexcept {
    const uint64_t bpr = cols / kQ8BlockSize;
    const uint64_t total_blocks = num_rows * bpr;
    for (uint64_t b = 0; b < total_blocks; ++b) {
        const bf16_t* x = src_bf16 + b * kQ8BlockSize;
        float amax = 0.0f;
        for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
            amax = std::max(amax, std::fabs(x[k].to_f32()));
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst_d[b] = fp16_t::from_f32(d);
        int32_t sum = 0;
        for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
            const int32_t q = std::clamp(
                static_cast<int32_t>(std::nearbyint(x[k].to_f32() * id)), -127, 127);
            dst_qs[b * kQ8BlockSize + k] = static_cast<int8_t>(q);
            sum += q;
        }
        dst_wsum[b] = static_cast<int16_t>(sum);
    }
}

// ============================================================================
// 4. manifest.json Writer
// ============================================================================

inline std::string hex_u64(uint64_t v) {
    std::ostringstream ss;
    ss << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return ss.str();
}

inline bool write_manifest_json(const std::string& path,
                                const std::string& shard1_path,
                                const std::string& shard2_path,
                                const VocabPackHeader& hdr,
                                const std::vector<PackFileRecord>& files,
                                const std::vector<PackTensorDesc>& tensors,
                                double elapsed_sec,
                                std::string* err_out) {
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        if (err_out) *err_out = "Failed to write " + path;
        return false;
    }

    uint64_t total_payload_bytes = 0;
    for (const auto& f : files) total_payload_bytes += f.payload_bytes;

    out << "{\n"
        << "  \"format\": \"xcal\",\n"
        << "  \"format_version\": " << hdr.format_version << ",\n"
        << "  \"architecture\": \"qwen4exp\",\n"
        << "  \"model_name\": \"Qwen4-35B-A3B-UD-Q8_K_XL\",\n"
        << "  \"shard1_source_path\": \"" << shard1_path << "\",\n"
        << "  \"shard2_source_path\": \"" << shard2_path << "\",\n"
        << "  \"pack_elapsed_seconds\": " << std::fixed << std::setprecision(3) << elapsed_sec << ",\n"
        << "  \"total_payload_bytes\": " << total_payload_bytes << ",\n"
        << "  \"num_files\": " << files.size() << ",\n"
        << "  \"num_tensors\": " << tensors.size() << ",\n"
        << "  \"mtp_experts_dtype\": \"" << ((hdr.flags & 1U) ? "Q8_0S" : "BF16") << "\",\n"
        << "  \"vocab\": {\n"
        << "    \"vocab_size\": " << hdr.vocab_size << ",\n"
        << "    \"merges_count\": " << hdr.merges_count << ",\n"
        << "    \"draft_vocab_size\": " << hdr.draft_vocab_size << ",\n"
        << "    \"eos_token_id\": " << hdr.eos_token_id << ",\n"
        << "    \"ple_eos_token_id\": " << hdr.ple_eos_token_id << ",\n"
        << "    \"pad_token_id\": " << hdr.pad_token_id << ",\n"
        << "    \"dense_draft_vocab_offset\": " << hdr.dense_draft_vocab_offset << "\n"
        << "  },\n"
        << "  \"ple_ngram\": {\n"
        << "    \"layer_idx\": " << hdr.ple_meta.layer_idx << ",\n"
        << "    \"ngram_size\": " << hdr.ple_meta.ngram_size << ",\n"
        << "    \"heads_per_ngram\": " << hdr.ple_meta.heads_per_ngram << ",\n"
        << "    \"total_heads\": " << hdr.ple_meta.total_heads << ",\n"
        << "    \"head_dim\": " << hdr.ple_meta.head_dim << ",\n"
        << "    \"total_rows\": " << hdr.ple_meta.total_rows << ",\n"
        << "    \"shard2_data_offset\": " << hdr.ple_meta.shard2_data_offset << "\n"
        << "  },\n"
        << "  \"header_index_crc64\": \"" << hex_u64(hdr.header_index_crc64) << "\",\n"
        << "  \"files\": [\n";

    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto& f = files[i];
        out << "    {\n"
            << "      \"filename\": \"" << f.filename << "\",\n"
            << "      \"file_kind\": " << static_cast<uint32_t>(f.file_kind) << ",\n"
            << "      \"is_external_symlink\": " << (f.is_external_symlink ? "true" : "false") << ",\n"
            << "      \"align_bytes\": " << f.align_bytes << ",\n"
            << "      \"size_bytes\": " << f.size_bytes << ",\n"
            << "      \"data_offset\": " << f.data_offset << ",\n"
            << "      \"payload_bytes\": " << f.payload_bytes << ",\n"
            << "      \"crc64\": \"" << hex_u64(f.crc64) << "\"\n"
            << "    }" << (i + 1 < files.size() ? "," : "") << "\n";
    }
    out << "  ],\n  \"tensors\": [\n";

    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        out << "    {\"name\": \"" << t.name << "\", "
            << "\"file\": \"" << pack_file_default_name(static_cast<PackFileKind>(t.file_kind)) << "\", "
            << "\"dtype\": \"" << dtype_name(static_cast<DType>(t.dtype)) << "\", "
            << "\"raw_ggml_type\": \"" << ggml_type_name(static_cast<GgmlType>(t.raw_ggml_type)) << "\", "
            << "\"fusion\": \"" << fusion_kind_name(static_cast<FusionKind>(t.fusion_kind)) << "\", "
            << "\"ndims\": " << static_cast<uint32_t>(t.ndims) << ", "
            << "\"ne\": [" << t.ne[0] << ", " << t.ne[1] << ", " << t.ne[2] << ", " << t.ne[3] << "], "
            << "\"data_offset\": " << t.data_offset << ", "
            << "\"data_bytes\": " << t.data_bytes << ", "
            << "\"scale_offset\": " << t.scale_offset << ", "
            << "\"scale_bytes\": " << t.scale_bytes << ", "
            << "\"wsum_offset\": " << t.wsum_offset << ", "
            << "\"wsum_bytes\": " << t.wsum_bytes << ", "
            << "\"flags\": " << t.flags << ", "
            << "\"crc64\": \"" << hex_u64(t.crc64) << "\"}"
            << (i + 1 < tensors.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.flush();
    return out.good();
}

}  // namespace xcal::packer
