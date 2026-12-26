#include "xcal/pack_format.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>
#include <utility>

namespace xcal {

namespace {

constexpr std::array<std::array<uint64_t, 256>, 8> make_crc64_tables() noexcept {
    constexpr uint64_t kPoly = 0xC96C5795D7870F42ULL;
    std::array<std::array<uint64_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint64_t crc = i;
        for (int j = 0; j < 8; ++j) {
            crc = (crc & 1ULL) ? ((crc >> 1) ^ kPoly) : (crc >> 1);
        }
        t[0][i] = crc;
    }
    for (uint32_t k = 1; k < 8; ++k) {
        for (uint32_t i = 0; i < 256; ++i) {
            t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFU];
        }
    }
    return t;
}

inline constexpr auto kCrc64Tables = make_crc64_tables();

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

std::size_t safe_strnlen(const char* s, std::size_t max_len) noexcept {
    std::size_t i = 0;
    while (i < max_len && s[i] != '\0') {
        ++i;
    }
    return i;
}

// Compute parallel chunked or streaming CRC64 without polluting OS page cache
uint64_t crc64_streaming_dontneed(uint8_t* map_base,
                                  std::size_t map_size,
                                  std::size_t offset,
                                  std::size_t len) noexcept {
    constexpr std::size_t kChunk = 64ULL * 1024 * 1024;  // 64 MiB window
    uint64_t crc = 0;
    std::size_t pos = 0;
    while (pos < len) {
        const std::size_t step = std::min(kChunk, len - pos);
        crc = crc64_ecma(map_base + offset + pos, step, crc);
        const std::size_t adv_start = ((offset + pos) / kPageSize4KiB) * kPageSize4KiB;
        const std::size_t adv_end = ((offset + pos + step) / kPageSize4KiB) * kPageSize4KiB;
        if (adv_end > adv_start && adv_end <= map_size) {
            ::madvise(map_base + adv_start, adv_end - adv_start, MADV_DONTNEED);
        }
        pos += step;
    }
    return crc;
}

}  // namespace

uint64_t crc64_ecma(const void* data, std::size_t len, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t crc = ~seed;
    while (len >= 8) {
        uint64_t word = 0;
        std::memcpy(&word, p, sizeof(uint64_t));
        crc ^= word;
        crc = kCrc64Tables[7][crc & 0xFFU] ^
              kCrc64Tables[6][(crc >> 8) & 0xFFU] ^
              kCrc64Tables[5][(crc >> 16) & 0xFFU] ^
              kCrc64Tables[4][(crc >> 24) & 0xFFU] ^
              kCrc64Tables[3][(crc >> 32) & 0xFFU] ^
              kCrc64Tables[2][(crc >> 40) & 0xFFU] ^
              kCrc64Tables[1][(crc >> 48) & 0xFFU] ^
              kCrc64Tables[0][(crc >> 56) & 0xFFU];
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        crc = kCrc64Tables[0][(crc ^ *p++) & 0xFFU] ^ (crc >> 8);
        --len;
    }
    return ~crc;
}

const char* pack_file_default_name(PackFileKind kind) noexcept {
    switch (kind) {
        case PackFileKind::kDenseGpu:     return "dense_gpu.xcal";
        case PackFileKind::kTokEmbd:      return "tok_embd.xcal";
        case PackFileKind::kExpertsTrunk: return "experts_trunk.xcal";
        case PackFileKind::kExpertsMtp:   return "experts_mtp.xcal";
        case PackFileKind::kVocab:        return "vocab.xcal";
        case PackFileKind::kWsum:         return "wsum.xcal";
        case PackFileKind::kShard2Direct: return "ple_ngram.gguf";
        default:                          return "unknown.xcal";
    }
}

const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::kF32:   return "F32";
        case DType::kF16:   return "F16";
        case DType::kBF16:  return "BF16";
        case DType::kQ8_0S: return "Q8_0S";
        default:            return "UNKNOWN";
    }
}

const char* ggml_type_name(GgmlType gt) noexcept {
    switch (gt) {
        case GgmlType::kF32:  return "F32";
        case GgmlType::kF16:  return "F16";
        case GgmlType::kQ8_0: return "Q8_0";
        case GgmlType::kBF16: return "BF16";
        default:              return "UNKNOWN";
    }
}

const char* fusion_kind_name(FusionKind fk) noexcept {
    switch (fk) {
        case FusionKind::kNone:               return "none";
        case FusionKind::kShard1NativeMerged: return "shard1_native_merged";
        case FusionKind::kTile16GateUp:       return "tile16_gate_up";
        default:                              return "unknown";
    }
}

PackLoader::~PackLoader() { close(); }

PackLoader::PackLoader(PackLoader&& other) noexcept { *this = std::move(other); }

PackLoader& PackLoader::operator=(PackLoader&& other) noexcept {
    if (this != &other) {
        close();
        pack_dir_ = std::move(other.pack_dir_);
        mappings_ = other.mappings_;
        other.mappings_.fill(MappedFile{});
        vocab_hdr_ = std::exchange(other.vocab_hdr_, nullptr);
        files_ = std::exchange(other.files_, nullptr);
        tensors_ = std::exchange(other.tensors_, nullptr);
        token_offsets_ = std::exchange(other.token_offsets_, nullptr);
        token_bytes_ = std::exchange(other.token_bytes_, nullptr);
        token_types_ = std::exchange(other.token_types_, nullptr);
        merge_offsets_ = std::exchange(other.merge_offsets_, nullptr);
        merge_bytes_ = std::exchange(other.merge_bytes_, nullptr);
        chat_template_ = std::exchange(other.chat_template_, nullptr);
        draft_vocab_65k_ = std::exchange(other.draft_vocab_65k_, nullptr);
        tensor_map_ = std::move(other.tensor_map_);
    }
    return *this;
}

void PackLoader::close() noexcept {
    for (auto& m : mappings_) {
        if (m.base != nullptr && m.base != MAP_FAILED && m.size > 0) {
            ::munmap(m.base, m.size);
        }
        if (m.fd >= 0) {
            ::close(m.fd);
        }
        m = MappedFile{};
    }
    vocab_hdr_ = nullptr;
    files_ = nullptr;
    tensors_ = nullptr;
    token_offsets_ = nullptr;
    token_bytes_ = nullptr;
    token_types_ = nullptr;
    merge_offsets_ = nullptr;
    merge_bytes_ = nullptr;
    chat_template_ = nullptr;
    draft_vocab_65k_ = nullptr;
    tensor_map_.clear();
    pack_dir_.clear();
}

bool PackLoader::open(const std::string& pack_dir, bool verify_data_crc, std::string* err_out) {
    close();
    pack_dir_ = pack_dir;

    // 1. Validate manifest.json presence & basic format markers
    std::string fallback_shard2_path;
    {
        std::ifstream mf(pack_dir + "/manifest.json");
        if (!mf.is_open()) {
            return set_err(err_out, "Missing manifest.json in " + pack_dir);
        }
        std::ostringstream ss;
        ss << mf.rdbuf();
        const std::string json = ss.str();
        if (json.find("\"architecture\": \"qwen4exp\"") == std::string::npos ||
            json.find("\"format_version\": 1") == std::string::npos) {
            return set_err(err_out, "manifest.json header validation failed");
        }
        const auto key_pos = json.find("\"shard2_source_path\": \"");
        if (key_pos != std::string::npos) {
            const std::size_t val_beg = key_pos + std::strlen("\"shard2_source_path\": \"");
            const std::size_t val_end = json.find('"', val_beg);
            if (val_end != std::string::npos) {
                fallback_shard2_path = json.substr(val_beg, val_end - val_beg);
            }
        }
    }

    auto map_one = [&](PackFileKind kind, const std::string& path) -> bool {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return set_err(err_out, "Failed to open " + path);
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return set_err(err_out, "fstat failed or empty file: " + path);
        }
        void* ptr = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd);
            return set_err(err_out, "mmap failed for " + path);
        }
        auto& slot = mappings_[static_cast<std::size_t>(kind)];
        slot.fd = fd;
        slot.base = static_cast<uint8_t*>(ptr);
        slot.size = static_cast<std::size_t>(st.st_size);
        return true;
    };

    // 2. Map vocab.xcal first to inspect binary header & file/tensor index tables
    if (!map_one(PackFileKind::kVocab, pack_dir + "/vocab.xcal")) {
        close();
        return false;
    }
    const auto& vmap = mappings_[static_cast<std::size_t>(PackFileKind::kVocab)];
    if (vmap.size < sizeof(VocabPackHeader)) {
        close();
        return set_err(err_out, "vocab.xcal smaller than VocabPackHeader");
    }
    vocab_hdr_ = reinterpret_cast<const VocabPackHeader*>(vmap.base);
    if (std::memcmp(vocab_hdr_->magic, kXcalVocabMagic.data(), kXcalVocabMagic.size()) != 0 ||
        vocab_hdr_->format_version != kXcalFormatVersion ||
        vocab_hdr_->num_files != static_cast<uint32_t>(PackFileKind::kCount)) {
        close();
        return set_err(err_out, "Invalid VocabPackHeader magic/version/num_files");
    }

    const std::size_t files_bytes = vocab_hdr_->num_files * sizeof(PackFileRecord);
    const std::size_t tensors_bytes = vocab_hdr_->num_tensors * sizeof(PackTensorDesc);
    auto check_vrange = [&](uint64_t off, uint64_t len) -> bool {
        return off <= vmap.size && len <= (vmap.size - off);
    };
    if (!check_vrange(vocab_hdr_->files_table_offset, files_bytes) ||
        !check_vrange(vocab_hdr_->tensors_table_offset, tensors_bytes) ||
        !check_vrange(vocab_hdr_->token_offsets_offset, (vocab_hdr_->vocab_size + 1ULL) * 4ULL) ||
        !check_vrange(vocab_hdr_->token_bytes_offset, vocab_hdr_->token_bytes_len) ||
        !check_vrange(vocab_hdr_->token_types_offset, vocab_hdr_->vocab_size * 4ULL) ||
        !check_vrange(vocab_hdr_->merge_offsets_offset, (vocab_hdr_->merges_count + 1ULL) * 4ULL) ||
        !check_vrange(vocab_hdr_->merge_bytes_offset, vocab_hdr_->merge_bytes_len) ||
        !check_vrange(vocab_hdr_->chat_template_offset, vocab_hdr_->chat_template_len) ||
        !check_vrange(vocab_hdr_->draft_vocab_offset, vocab_hdr_->draft_vocab_size * 4ULL)) {
        close();
        return set_err(err_out, "vocab.xcal section offsets out of bounds");
    }

    files_ = reinterpret_cast<const PackFileRecord*>(vmap.base + vocab_hdr_->files_table_offset);
    tensors_ = reinterpret_cast<const PackTensorDesc*>(vmap.base + vocab_hdr_->tensors_table_offset);

    uint64_t idx_crc = crc64_ecma(files_, files_bytes, 0);
    idx_crc = crc64_ecma(tensors_, tensors_bytes, idx_crc);
    if (idx_crc != vocab_hdr_->header_index_crc64) {
        close();
        return set_err(err_out, "vocab.xcal index table CRC64 mismatch");
    }

    token_offsets_ = reinterpret_cast<const uint32_t*>(vmap.base + vocab_hdr_->token_offsets_offset);
    token_bytes_ = reinterpret_cast<const char*>(vmap.base + vocab_hdr_->token_bytes_offset);
    token_types_ = reinterpret_cast<const int32_t*>(vmap.base + vocab_hdr_->token_types_offset);
    merge_offsets_ = reinterpret_cast<const uint32_t*>(vmap.base + vocab_hdr_->merge_offsets_offset);
    merge_bytes_ = reinterpret_cast<const char*>(vmap.base + vocab_hdr_->merge_bytes_offset);
    chat_template_ = reinterpret_cast<const char*>(vmap.base + vocab_hdr_->chat_template_offset);
    draft_vocab_65k_ = reinterpret_cast<const uint32_t*>(vmap.base + vocab_hdr_->draft_vocab_offset);

    // 3. Map all remaining pack files and validate size & alignment
    for (uint32_t fk = 0; fk < vocab_hdr_->num_files; ++fk) {
        const auto kind = static_cast<PackFileKind>(fk);
        const PackFileRecord& rec = files_[fk];
        if (kind != PackFileKind::kVocab) {
            const std::string fname(rec.filename, safe_strnlen(rec.filename, sizeof(rec.filename)));
            std::string full_path = pack_dir + "/" + fname;
            if (kind == PackFileKind::kShard2Direct && ::access(full_path.c_str(), R_OK) != 0 &&
                !fallback_shard2_path.empty()) {
                full_path = fallback_shard2_path;
            }
            if (!map_one(kind, full_path)) {
                close();
                return false;
            }
        }
        const auto& m = mappings_[fk];
        if (m.size != rec.size_bytes ||
            rec.data_offset > m.size ||
            rec.payload_bytes > (m.size - rec.data_offset)) {
            close();
            return set_err(err_out, "File size mismatch for " + std::string(rec.filename));
        }
        if (verify_data_crc) {
            const uint64_t got = crc64_streaming_dontneed(
                m.base, m.size, rec.data_offset, rec.payload_bytes);
            if (got != rec.crc64) {
                close();
                return set_err(err_out, "Payload CRC64 mismatch for " + std::string(rec.filename));
            }
        }
    }

    // 4. Validate draft_vocab_65k ascending order & mirror identity in dense_gpu.xcal
    if (vocab_hdr_->draft_vocab_size != kDraftVocab65KSize) {
        close();
        return set_err(err_out, "Unexpected draft_vocab_size");
    }
    for (uint32_t i = 0; i < kDraftVocab65KSize; ++i) {
        if (draft_vocab_65k_[i] >= vocab_hdr_->vocab_size ||
            (i > 0 && draft_vocab_65k_[i] <= draft_vocab_65k_[i - 1])) {
            close();
            return set_err(err_out, "draft_vocab_65k violates strict ascending < vocab_size invariant");
        }
    }
    const uint32_t* dense_draft = dense_gpu_draft_vocab_65k();
    if (dense_draft == nullptr ||
        std::memcmp(draft_vocab_65k_, dense_draft, kDraftVocab65KSize * sizeof(uint32_t)) != 0) {
        close();
        return set_err(err_out, "dense_gpu.xcal draft_vocab_65k mirror mismatch");
    }

    // 5. Build O(1) tensor map and verify tensor offset bounds & 128 B plane alignment
    tensor_map_.reserve(vocab_hdr_->num_tensors * 2U);
    const auto& wmap = mappings_[static_cast<std::size_t>(PackFileKind::kWsum)];
    for (uint32_t i = 0; i < vocab_hdr_->num_tensors; ++i) {
        const PackTensorDesc& td = tensors_[i];
        if (td.file_kind >= static_cast<uint8_t>(PackFileKind::kCount)) {
            close();
            return set_err(err_out, "Invalid tensor file_kind");
        }
        const auto& fmap = mappings_[td.file_kind];
        if (td.data_offset > fmap.size || td.data_bytes > (fmap.size - td.data_offset)) {
            close();
            return set_err(err_out, "Tensor data_offset out of bounds");
        }
        if (static_cast<PackFileKind>(td.file_kind) != PackFileKind::kShard2Direct &&
            (td.data_offset % kPackPlaneAlign) != 0) {
            close();
            return set_err(err_out, "Tensor data_offset violates 128 B alignment");
        }
        if (static_cast<DType>(td.dtype) == DType::kQ8_0S) {
            if ((td.scale_offset % kPackPlaneAlign) != 0 ||
                td.scale_offset > fmap.size ||
                td.scale_bytes > (fmap.size - td.scale_offset)) {
                close();
                return set_err(err_out, "Q8_0S scale_offset invalid or unaligned");
            }
            if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane)) != 0U) {
                if ((td.wsum_offset % kPackPlaneAlign) != 0 ||
                    td.wsum_offset > wmap.size ||
                    td.wsum_bytes > (wmap.size - td.wsum_offset)) {
                    close();
                    return set_err(err_out, "Q8_0S wsum_offset invalid or unaligned");
                }
            }
        }
        const std::string_view tname(td.name, safe_strnlen(td.name, sizeof(td.name)));
        tensor_map_.emplace(tname, &td);
    }

    return true;
}

const PackFileRecord& PackLoader::file_record(PackFileKind kind) const noexcept {
    return files_[static_cast<std::size_t>(kind)];
}

const uint8_t* PackLoader::file_base(PackFileKind kind) const noexcept {
    return mappings_[static_cast<std::size_t>(kind)].base;
}

std::size_t PackLoader::file_mapped_size(PackFileKind kind) const noexcept {
    return mappings_[static_cast<std::size_t>(kind)].size;
}

int PackLoader::file_fd(PackFileKind kind) const noexcept {
    return mappings_[static_cast<std::size_t>(kind)].fd;
}

const PackTensorDesc* PackLoader::find_tensor(std::string_view name) const noexcept {
    const auto it = tensor_map_.find(name);
    return (it != tensor_map_.end()) ? it->second : nullptr;
}

const void* PackLoader::tensor_data_ptr(const PackTensorDesc& td) const noexcept {
    return mappings_[td.file_kind].base + td.data_offset;
}

Q8_0SView PackLoader::tensor_q8_view(const PackTensorDesc& td) const noexcept {
    Q8_0SView v{};
    if (static_cast<DType>(td.dtype) != DType::kQ8_0S) {
        return v;
    }
    const uint8_t* fbase = mappings_[td.file_kind].base;
    v.qs_plane = reinterpret_cast<const int8_t*>(fbase + td.data_offset);
    v.d_plane = reinterpret_cast<const fp16_t*>(fbase + td.scale_offset);
    if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane)) != 0U) {
        const uint8_t* wbase = mappings_[static_cast<std::size_t>(PackFileKind::kWsum)].base;
        v.w_sum_plane = reinterpret_cast<const int16_t*>(wbase + td.wsum_offset);
    }
    v.cols = static_cast<uint32_t>(td.ne[0]);
    v.rows = static_cast<uint32_t>(td.ne[1] * td.ne[2] * td.ne[3]);
    return v;
}

const bf16_t* PackLoader::tensor_bf16_ptr(const PackTensorDesc& td) const noexcept {
    return (static_cast<DType>(td.dtype) == DType::kBF16)
               ? reinterpret_cast<const bf16_t*>(tensor_data_ptr(td))
               : nullptr;
}

const float* PackLoader::tensor_f32_ptr(const PackTensorDesc& td) const noexcept {
    return (static_cast<DType>(td.dtype) == DType::kF32)
               ? reinterpret_cast<const float*>(tensor_data_ptr(td))
               : nullptr;
}

const void* PackLoader::trunk_expert_raw_slot(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    return file_base(PackFileKind::kExpertsTrunk) + idx * kTrunkExpertStrideBytes;
}

Q8_0SView PackLoader::trunk_expert_gate_up(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    const uint8_t* ebase = file_base(PackFileKind::kExpertsTrunk) + idx * kTrunkExpertStrideBytes;
    const uint8_t* wbase = file_base(PackFileKind::kWsum) + idx * kTrunkExpertWsumStrideBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertGateUpQsBytes);
    v.w_sum_plane = reinterpret_cast<const int16_t*>(wbase);
    v.rows = 2U * kExpertFfnDim;  // 1024
    v.cols = kHiddenDim;          // 2048
    return v;
}

Q8_0SView PackLoader::trunk_expert_down(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    const uint8_t* ebase = file_base(PackFileKind::kExpertsTrunk) + idx * kTrunkExpertStrideBytes +
                           kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
    const uint8_t* wbase = file_base(PackFileKind::kWsum) + idx * kTrunkExpertWsumStrideBytes +
                           kTrunkExpertGateUpWsumBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertDownQsBytes);
    v.w_sum_plane = reinterpret_cast<const int16_t*>(wbase);
    v.rows = kHiddenDim;     // 2048
    v.cols = kExpertFfnDim;  // 512
    return v;
}

bool PackLoader::mtp_experts_are_q8() const noexcept {
    return vocab_hdr_ != nullptr && ((vocab_hdr_->flags & 1U) != 0U);
}

const bf16_t* PackLoader::mtp_expert_gate_up_bf16(uint32_t expert_id) const noexcept {
    if (mtp_experts_are_q8()) {
        return nullptr;
    }
    const uint8_t* base = file_base(PackFileKind::kExpertsMtp) +
                          static_cast<std::size_t>(expert_id) * kMtpExpertBf16StrideBytes;
    return reinterpret_cast<const bf16_t*>(base);
}

const bf16_t* PackLoader::mtp_expert_down_bf16(uint32_t expert_id) const noexcept {
    if (mtp_experts_are_q8()) {
        return nullptr;
    }
    const uint8_t* base = file_base(PackFileKind::kExpertsMtp) +
                          static_cast<std::size_t>(expert_id) * kMtpExpertBf16StrideBytes +
                          kMtpExpertBf16GateUpBytes;
    return reinterpret_cast<const bf16_t*>(base);
}

Q8_0SView PackLoader::mtp_expert_gate_up_q8(uint32_t expert_id) const noexcept {
    if (!mtp_experts_are_q8()) {
        return {};
    }
    const auto* td = find_tensor("blk.40.ffn_gate_up_exps.weight");
    if (td == nullptr) {
        return {};
    }
    const uint8_t* ebase = file_base(PackFileKind::kExpertsMtp) +
                           static_cast<std::size_t>(expert_id) * kTrunkExpertStrideBytes;
    const uint8_t* wbase = file_base(PackFileKind::kWsum) + td->wsum_offset +
                           static_cast<std::size_t>(expert_id) * kTrunkExpertWsumStrideBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertGateUpQsBytes);
    v.w_sum_plane = reinterpret_cast<const int16_t*>(wbase);
    v.rows = 2U * kExpertFfnDim;
    v.cols = kHiddenDim;
    return v;
}

Q8_0SView PackLoader::mtp_expert_down_q8(uint32_t expert_id) const noexcept {
    if (!mtp_experts_are_q8()) {
        return {};
    }
    const auto* td = find_tensor("blk.40.ffn_down_exps.weight");
    if (td == nullptr) {
        return {};
    }
    const uint8_t* ebase = file_base(PackFileKind::kExpertsMtp) +
                           static_cast<std::size_t>(expert_id) * kTrunkExpertStrideBytes +
                           kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
    const uint8_t* wbase = file_base(PackFileKind::kWsum) + td->wsum_offset +
                           static_cast<std::size_t>(expert_id) * kTrunkExpertWsumStrideBytes +
                           kTrunkExpertGateUpWsumBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertDownQsBytes);
    v.w_sum_plane = reinterpret_cast<const int16_t*>(wbase);
    v.rows = kHiddenDim;
    v.cols = kExpertFfnDim;
    return v;
}

const RawBlockQ8_0* PackLoader::ple_row_blocks(uint64_t row_idx) const noexcept {
    if (vocab_hdr_ == nullptr || row_idx >= vocab_hdr_->ple_meta.total_rows) {
        return nullptr;
    }
    const uint8_t* base = file_base(PackFileKind::kShard2Direct) +
                          vocab_hdr_->ple_meta.shard2_data_offset +
                          row_idx * kPleRowBytes;
    return reinterpret_cast<const RawBlockQ8_0*>(base);
}

void PackLoader::dequant_ple_row_f32(uint64_t row_idx, float* out_128) const noexcept {
    const RawBlockQ8_0* blks = ple_row_blocks(row_idx);
    if (blks == nullptr) {
        return;
    }
    for (std::size_t b = 0; b < kPleRowQ8Blocks; ++b) {
        const float d = blks[b].d.to_f32();
        for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
            out_128[b * kQ8BlockSize + k] = static_cast<float>(blks[b].qs[k]) * d;
        }
    }
}

const uint32_t* PackLoader::dense_gpu_draft_vocab_65k() const noexcept {
    if (vocab_hdr_ == nullptr) {
        return nullptr;
    }
    const auto& dmap = mappings_[static_cast<std::size_t>(PackFileKind::kDenseGpu)];
    if (vocab_hdr_->dense_draft_vocab_offset + kDraftVocab65KSize * sizeof(uint32_t) > dmap.size) {
        return nullptr;
    }
    return reinterpret_cast<const uint32_t*>(dmap.base + vocab_hdr_->dense_draft_vocab_offset);
}

std::string_view PackLoader::token_bytes(uint32_t token_id) const noexcept {
    if (vocab_hdr_ == nullptr || token_id >= vocab_hdr_->vocab_size) {
        return {};
    }
    const uint32_t beg = token_offsets_[token_id];
    const uint32_t end = token_offsets_[token_id + 1];
    return std::string_view(token_bytes_ + beg, end - beg);
}

int32_t PackLoader::token_type(uint32_t token_id) const noexcept {
    return (vocab_hdr_ != nullptr && token_id < vocab_hdr_->vocab_size) ? token_types_[token_id] : 0;
}

std::string_view PackLoader::merge_bytes(uint32_t merge_rank) const noexcept {
    if (vocab_hdr_ == nullptr || merge_rank >= vocab_hdr_->merges_count) {
        return {};
    }
    const uint32_t beg = merge_offsets_[merge_rank];
    const uint32_t end = merge_offsets_[merge_rank + 1];
    return std::string_view(merge_bytes_ + beg, end - beg);
}

std::string_view PackLoader::chat_template() const noexcept {
    if (vocab_hdr_ == nullptr) {
        return {};
    }
    return std::string_view(chat_template_, vocab_hdr_->chat_template_len);
}

bool PackLoader::dequant_tensor_row_f32(const PackTensorDesc& td,
                                        uint64_t row_idx,
                                        float* out_cols) const noexcept {
    const uint64_t cols = td.ne[0];
    const uint64_t rows = td.ne[1] * td.ne[2] * td.ne[3];
    if (row_idx >= rows || (td.flags & static_cast<uint16_t>(PackTensorFlags::kPseudoIndexU32)) != 0U) {
        return false;
    }
    if (static_cast<PackFileKind>(td.file_kind) == PackFileKind::kShard2Direct) {
        dequant_ple_row_f32(row_idx, out_cols);
        return true;
    }
    if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kExpertSlotPacked)) != 0U) {
        const uint32_t exp_id = static_cast<uint32_t>(row_idx / td.ne[1]);
        const uint32_t sub_row = static_cast<uint32_t>(row_idx % td.ne[1]);
        const bool is_gate_up = (td.ne[1] == 2U * kExpertFfnDim);
        if (static_cast<PackFileKind>(td.file_kind) == PackFileKind::kExpertsTrunk) {
            const Q8_0SView v = is_gate_up ? trunk_expert_gate_up(static_cast<uint32_t>(td.layer_idx), exp_id)
                                           : trunk_expert_down(static_cast<uint32_t>(td.layer_idx), exp_id);
            const int8_t* qs = v.row_qs(sub_row);
            const fp16_t* ds = v.row_d(sub_row);
            for (uint64_t b = 0; b < cols / kQ8BlockSize; ++b) {
                const float d = ds[b].to_f32();
                for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
                    out_cols[b * kQ8BlockSize + k] = static_cast<float>(qs[b * kQ8BlockSize + k]) * d;
                }
            }
            return true;
        }
        if (!mtp_experts_are_q8()) {
            const bf16_t* base = is_gate_up ? mtp_expert_gate_up_bf16(exp_id) : mtp_expert_down_bf16(exp_id);
            const bf16_t* src = base + static_cast<std::size_t>(sub_row) * cols;
            for (uint64_t c = 0; c < cols; ++c) {
                out_cols[c] = src[c].to_f32();
            }
            return true;
        }
        const Q8_0SView v = is_gate_up ? mtp_expert_gate_up_q8(exp_id) : mtp_expert_down_q8(exp_id);
        const int8_t* qs = v.row_qs(sub_row);
        const fp16_t* ds = v.row_d(sub_row);
        for (uint64_t b = 0; b < cols / kQ8BlockSize; ++b) {
            const float d = ds[b].to_f32();
            for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
                out_cols[b * kQ8BlockSize + k] = static_cast<float>(qs[b * kQ8BlockSize + k]) * d;
            }
        }
        return true;
    }
    switch (static_cast<DType>(td.dtype)) {
        case DType::kF32: {
            const float* src = tensor_f32_ptr(td) + row_idx * cols;
            std::memcpy(out_cols, src, cols * sizeof(float));
            return true;
        }
        case DType::kBF16: {
            const bf16_t* src = tensor_bf16_ptr(td) + row_idx * cols;
            for (uint64_t c = 0; c < cols; ++c) {
                out_cols[c] = src[c].to_f32();
            }
            return true;
        }
        case DType::kF16: {
            const auto* src = static_cast<const fp16_t*>(tensor_data_ptr(td)) + row_idx * cols;
            for (uint64_t c = 0; c < cols; ++c) {
                out_cols[c] = src[c].to_f32();
            }
            return true;
        }
        case DType::kQ8_0S: {
            const Q8_0SView v = tensor_q8_view(td);
            const int8_t* qs = v.qs_plane + row_idx * cols;
            const fp16_t* ds = v.d_plane + row_idx * (cols / kQ8BlockSize);
            for (uint64_t b = 0; b < cols / kQ8BlockSize; ++b) {
                const float d = ds[b].to_f32();
                for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
                    out_cols[b * kQ8BlockSize + k] = static_cast<float>(qs[b * kQ8BlockSize + k]) * d;
                }
            }
            return true;
        }
    }
    return false;
}

}  // namespace xcal
