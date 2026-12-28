#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#include "xcal/pack_format.hpp"

namespace xcal::gguf {

enum class ValType : uint32_t {
    kUint8 = 0,
    kInt8 = 1,
    kUint16 = 2,
    kInt16 = 3,
    kUint32 = 4,
    kInt32 = 5,
    kFloat32 = 6,
    kBool = 7,
    kString = 8,
    kArray = 9,
    kUint64 = 10,
    kInt64 = 11,
    kFloat64 = 12,
};

inline std::size_t scalar_val_bytes(ValType vt) noexcept {
    switch (vt) {
        case ValType::kUint8:
        case ValType::kInt8:
        case ValType::kBool:    return 1;
        case ValType::kUint16:
        case ValType::kInt16:   return 2;
        case ValType::kUint32:
        case ValType::kInt32:
        case ValType::kFloat32: return 4;
        case ValType::kUint64:
        case ValType::kInt64:
        case ValType::kFloat64: return 8;
        default:                return 0;
    }
}

inline std::size_t ggml_tensor_bytes(GgmlType gt, uint64_t num_elems) noexcept {
    switch (gt) {
        case GgmlType::kF32:  return static_cast<std::size_t>(num_elems * 4ULL);
        case GgmlType::kF16:
        case GgmlType::kBF16: return static_cast<std::size_t>(num_elems * 2ULL);
        case GgmlType::kQ8_0: return static_cast<std::size_t>((num_elems / kQ8BlockSize) * sizeof(RawBlockQ8_0));
    }
    return 0;
}

struct TensorInfo {
    std::string_view name;
    uint32_t ndims = 0;
    std::array<uint64_t, 4> ne = {1, 1, 1, 1};
    GgmlType type = GgmlType::kF32;
    uint64_t rel_offset = 0;
    uint64_t abs_offset = 0;
    uint64_t byte_size = 0;

    uint64_t num_elements() const noexcept { return ne[0] * ne[1] * ne[2] * ne[3]; }
    uint64_t num_rows() const noexcept { return ne[1] * ne[2] * ne[3]; }
    uint64_t row_bytes() const noexcept { return byte_size / num_rows(); }
};

struct KvSpan {
    ValType type = ValType::kUint32;
    ValType array_elem_type = ValType::kUint32;
    uint64_t count = 1;
    const uint8_t* raw_ptr = nullptr;
    std::string_view str_val;
};

class GgufReader {
public:
    GgufReader() = default;
    ~GgufReader() { close(); }

    GgufReader(const GgufReader&) = delete;
    GgufReader& operator=(const GgufReader&) = delete;

    void close() noexcept {
        if (base_ != nullptr && base_ != MAP_FAILED && size_ > 0) {
            ::munmap(base_, size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = -1;
        base_ = nullptr;
        size_ = 0;
        data_base_ = 0;
        kvs_.clear();
        tokens_.clear();
        merges_.clear();
        tensors_.clear();
        tensor_map_.clear();
    }

    bool open(const std::string& path, bool sequential_hint, std::string* err_out = nullptr) {
        close();
        path_ = path;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err_out) *err_out = "Failed to open GGUF: " + path;
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < 24) {
            if (err_out) *err_out = "Invalid GGUF file size: " + path;
            close();
            return false;
        }
        size_ = static_cast<std::size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            if (err_out) *err_out = "mmap failed: " + path;
            close();
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        if (sequential_hint) {
            ::madvise(base_, size_, MADV_SEQUENTIAL);
        }

        std::size_t cur = 0;
        auto need = [&](std::size_t n) -> bool { return cur <= size_ && n <= (size_ - cur); };
        auto read_u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, base_ + cur, 4);
            cur += 4;
            return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, base_ + cur, 8);
            cur += 8;
            return v;
        };
        auto read_str = [&](std::string_view* out) -> bool {
            if (!need(8)) return false;
            const uint64_t len = read_u64();
            if (!need(static_cast<std::size_t>(len))) return false;
            *out = std::string_view(reinterpret_cast<const char*>(base_ + cur),
                                    static_cast<std::size_t>(len));
            cur += static_cast<std::size_t>(len);
            return true;
        };

        if (std::memcmp(base_, "GGUF", 4) != 0) {
            if (err_out) *err_out = "Bad GGUF magic in " + path;
            close();
            return false;
        }
        cur = 4;
        const uint32_t ver = read_u32();
        if (ver != 3) {
            if (err_out) *err_out = "Unsupported GGUF version (expected v3)";
            close();
            return false;
        }
        const uint64_t n_tensors = read_u64();
        const uint64_t n_kv = read_u64();

        std::size_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string_view key;
            if (!read_str(&key) || !need(4)) {
                if (err_out) *err_out = "Truncated GGUF KV key";
                close();
                return false;
            }
            const auto vt = static_cast<ValType>(read_u32());
            KvSpan span{};
            span.type = vt;
            if (vt == ValType::kString) {
                if (!read_str(&span.str_val)) {
                    if (err_out) *err_out = "Truncated GGUF string value";
                    close();
                    return false;
                }
            } else if (vt == ValType::kArray) {
                if (!need(12)) {
                    if (err_out) *err_out = "Truncated GGUF array header";
                    close();
                    return false;
                }
                span.array_elem_type = static_cast<ValType>(read_u32());
                span.count = read_u64();
                span.raw_ptr = base_ + cur;
                if (span.array_elem_type == ValType::kString) {
                    std::vector<std::string_view>* dst = nullptr;
                    if (key == "tokenizer.ggml.tokens") {
                        tokens_.reserve(static_cast<std::size_t>(span.count));
                        dst = &tokens_;
                    } else if (key == "tokenizer.ggml.merges") {
                        merges_.reserve(static_cast<std::size_t>(span.count));
                        dst = &merges_;
                    }
                    for (uint64_t j = 0; j < span.count; ++j) {
                        std::string_view s;
                        if (!read_str(&s)) {
                            if (err_out) *err_out = "Truncated GGUF string array";
                            close();
                            return false;
                        }
                        if (dst != nullptr) dst->push_back(s);
                    }
                } else {
                    const std::size_t esz = scalar_val_bytes(span.array_elem_type);
                    if (esz == 0 || !need(static_cast<std::size_t>(span.count) * esz)) {
                        if (err_out) *err_out = "Invalid GGUF scalar array";
                        close();
                        return false;
                    }
                    cur += static_cast<std::size_t>(span.count) * esz;
                }
            } else {
                const std::size_t sz = scalar_val_bytes(vt);
                if (sz == 0 || !need(sz)) {
                    if (err_out) *err_out = "Invalid GGUF scalar value";
                    close();
                    return false;
                }
                span.raw_ptr = base_ + cur;
                if (key == "general.alignment" && vt == ValType::kUint32) {
                    uint32_t a = 32;
                    std::memcpy(&a, span.raw_ptr, 4);
                    if (a > 0) alignment = a;
                }
                cur += sz;
            }
            kvs_.emplace(key, span);
        }

        tensors_.reserve(static_cast<std::size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti{};
            if (!read_str(&ti.name) || !need(4)) {
                if (err_out) *err_out = "Truncated GGUF tensor entry";
                close();
                return false;
            }
            ti.ndims = read_u32();
            if (ti.ndims == 0 || ti.ndims > 4 || !need(ti.ndims * 8ULL + 12ULL)) {
                if (err_out) *err_out = "Invalid GGUF tensor ndims";
                close();
                return false;
            }
            for (uint32_t d = 0; d < ti.ndims; ++d) {
                ti.ne[d] = read_u64();
            }
            ti.type = static_cast<GgmlType>(read_u32());
            ti.rel_offset = read_u64();
            ti.byte_size = ggml_tensor_bytes(ti.type, ti.num_elements());
            if (ti.byte_size == 0) {
                if (err_out) *err_out = "Unsupported ggml_type for tensor " + std::string(ti.name);
                close();
                return false;
            }
            tensors_.push_back(ti);
        }

        data_base_ = align_up(cur, alignment);
        tensor_map_.reserve(tensors_.size() * 2U);
        for (auto& ti : tensors_) {
            ti.abs_offset = data_base_ + ti.rel_offset;
            if (ti.abs_offset > size_ || ti.byte_size > (size_ - ti.abs_offset)) {
                if (err_out) *err_out = "Tensor range out of file bounds: " + std::string(ti.name);
                close();
                return false;
            }
            tensor_map_.emplace(ti.name, &ti);
        }
        return true;
    }

    const std::string& path() const noexcept { return path_; }
    uint8_t* base() const noexcept { return base_; }
    std::size_t file_size() const noexcept { return size_; }
    std::size_t data_base() const noexcept { return data_base_; }
    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    const std::vector<std::string_view>& tokens() const noexcept { return tokens_; }
    const std::vector<std::string_view>& merges() const noexcept { return merges_; }

    const TensorInfo* find_tensor(std::string_view name) const noexcept {
        const auto it = tensor_map_.find(name);
        return (it != tensor_map_.end()) ? it->second : nullptr;
    }

    const uint8_t* tensor_ptr(const TensorInfo& ti) const noexcept {
        return base_ + ti.abs_offset;
    }

    const KvSpan* find_kv(std::string_view key) const noexcept {
        const auto it = kvs_.find(key);
        return (it != kvs_.end()) ? &it->second : nullptr;
    }

    template <typename T>
    T kv_scalar_or(std::string_view key, T fallback) const noexcept {
        const KvSpan* kv = find_kv(key);
        if (kv == nullptr || kv->raw_ptr == nullptr || scalar_val_bytes(kv->type) != sizeof(T)) {
            return fallback;
        }
        T val{};
        std::memcpy(&val, kv->raw_ptr, sizeof(T));
        return val;
    }

    std::string_view kv_str_or(std::string_view key, std::string_view fallback = {}) const noexcept {
        const KvSpan* kv = find_kv(key);
        return (kv != nullptr && kv->type == ValType::kString) ? kv->str_val : fallback;
    }

    void dontneed_range(std::size_t offset, std::size_t bytes) const noexcept {
        const std::size_t p0 = align_up(offset, kPageSize4KiB);
        const std::size_t p1 = ((offset + bytes) / kPageSize4KiB) * kPageSize4KiB;
        if (base_ != nullptr && p1 > p0 && p1 <= size_) {
            ::madvise(base_ + p0, p1 - p0, MADV_DONTNEED);
        }
    }

    // Hardware/IEEE-754 reference row dequantizer directly from raw GGUF bytes
    void dequant_row_ref_f32(const TensorInfo& ti, uint64_t row_idx, float* out) const noexcept {
        const uint64_t cols = ti.ne[0];
        const uint8_t* row_p = tensor_ptr(ti) + row_idx * ti.row_bytes();
        switch (ti.type) {
            case GgmlType::kF32:
                std::memcpy(out, row_p, cols * sizeof(float));
                return;
            case GgmlType::kBF16:
                for (uint64_t c = 0; c < cols; ++c) {
                    uint16_t b16 = 0;
                    std::memcpy(&b16, row_p + c * 2, 2);
                    out[c] = std::bit_cast<float>(static_cast<uint32_t>(b16) << 16);
                }
                return;
            case GgmlType::kF16:
                for (uint64_t c = 0; c < cols; ++c) {
                    uint16_t f16 = 0;
                    std::memcpy(&f16, row_p + c * 2, 2);
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
                    out[c] = _cvtsh_ss(f16);
#else
                    out[c] = fp16_t{f16}.to_f32();
#endif
                }
                return;
            case GgmlType::kQ8_0: {
                const auto* blks = reinterpret_cast<const RawBlockQ8_0*>(row_p);
                for (uint64_t b = 0; b < cols / kQ8BlockSize; ++b) {
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
                    const float d = _cvtsh_ss(blks[b].d.bits);
#else
                    const float d = blks[b].d.to_f32();
#endif
                    for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
                        out[b * kQ8BlockSize + k] = static_cast<float>(blks[b].qs[k]) * d;
                    }
                }
                return;
            }
        }
    }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    std::size_t size_ = 0;
    std::size_t data_base_ = 0;
    std::unordered_map<std::string_view, KvSpan> kvs_;
    std::vector<std::string_view> tokens_;
    std::vector<std::string_view> merges_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string_view, const TensorInfo*> tensor_map_;
};

}  // namespace xcal::gguf
