#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. .xcal Format Constants, Magic Numbers & Alignment Rules (docs/04 §1–2)
// ============================================================================

inline constexpr uint32_t kXcalFormatVersion = 1;
inline constexpr std::array<char, 8> kXcalVocabMagic = {'X', 'C', 'A', 'L', 'V', 'C', 'B', '1'};

inline constexpr std::size_t kPackVocabAlign = 64;             // 64 B CPU cache line
inline constexpr std::size_t kPackPlaneAlign = 128;            // 128 B GPU L0 sector / 2x cache line
inline constexpr std::size_t kPackTensorAlign = 256;           // 256 B dense tensor start alignment
inline constexpr std::size_t kPackFileAlign = 4096;            // 4 KiB OS page alignment
inline constexpr std::size_t kPackExpertSubplaneAlign = 65536; // 64 KiB golden expert subplane unit
inline constexpr std::size_t kPackHugeAlign = 2ULL * 1024 * 1024;  // 2 MiB static hugepage unit

inline constexpr uint32_t kGateUpTileRows = 16;  // 16-row WMMA/VNNI tile interleaving for gate+up

// Trunk single Q8_0S expert exact golden geometry (3,342,336 B = 51 * 64 KiB):
//   +0         (2,048 KiB): gate_up.qs [1024, 2048] int8_t  (16-row tile interleaved gate + up)
//   +2,097,152 (  128 KiB): gate_up.d  [1024,   64] fp16_t
//   +2,228,224 (1,024 KiB): down.qs    [2048,  512] int8_t
//   +3,276,800 (   64 KiB): down.d     [2048,   16] fp16_t
inline constexpr std::size_t kTrunkExpertGateUpQsBytes = 1024ULL * 2048;       // 2,097,152
inline constexpr std::size_t kTrunkExpertGateUpDBytes = 1024ULL * 64 * 2;      //   131,072
inline constexpr std::size_t kTrunkExpertDownQsBytes = 2048ULL * 512;          // 1,048,576
inline constexpr std::size_t kTrunkExpertDownDBytes = 2048ULL * 16 * 2;        //    65,536
inline constexpr std::size_t kTrunkExpertStrideBytes =
    kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes +
    kTrunkExpertDownQsBytes + kTrunkExpertDownDBytes;                          // 3,342,336
static_assert(kTrunkExpertStrideBytes == kRawExpertQ8Bytes);
static_assert((kTrunkExpertStrideBytes % kPackExpertSubplaneAlign) == 0);

// Trunk single expert precomputed int16_t w_sum geometry in wsum.xcal (196,608 B = 3 * 64 KiB):
inline constexpr std::size_t kTrunkExpertGateUpWsumBytes = 1024ULL * 64 * 2;   //   131,072
inline constexpr std::size_t kTrunkExpertDownWsumBytes = 2048ULL * 16 * 2;     //    65,536
inline constexpr std::size_t kTrunkExpertWsumStrideBytes =
    kTrunkExpertGateUpWsumBytes + kTrunkExpertDownWsumBytes;                   //   196,608

// MTP (blk.40) single BF16 expert geometry in experts_mtp.xcal (6,291,456 B = 3 * 2 MiB):
inline constexpr std::size_t kMtpExpertBf16GateUpBytes = 1024ULL * 2048 * 2;   // 4,194,304
inline constexpr std::size_t kMtpExpertBf16DownBytes = 2048ULL * 512 * 2;      // 2,097,152
inline constexpr std::size_t kMtpExpertBf16StrideBytes =
    kMtpExpertBf16GateUpBytes + kMtpExpertBf16DownBytes;                       // 6,291,456

// Direct-mapped shard2 PLE N-gram table row size ([128, 160003584] Q8_0 = 4 * 34 B = 136 B/row)
inline constexpr std::size_t kPleRowQ8Blocks = kPleHeadDim / kQ8BlockSize;     // 4
inline constexpr std::size_t kPleRowBytes = kPleRowQ8Blocks * sizeof(RawBlockQ8_0);  // 136

// ============================================================================
// 2. Enums & 16-Row Tile Gate+Up Interleaving Helpers
// ============================================================================

enum class GgmlType : uint32_t {
    kF32 = 0,
    kF16 = 1,
    kQ8_0 = 8,
    kBF16 = 30,
};

enum class PackFileKind : uint8_t {
    kDenseGpu = 0,      // dense_gpu.xcal (single-shot sequential upload to GPU VRAM)
    kTokEmbd = 1,       // tok_embd.xcal  (host mlock token_embd.weight [2048, 248320] Q8_0S)
    kExpertsTrunk = 2,  // experts_trunk.xcal (32,640 MiB -> 16,320 x 2 MiB static hugepages)
    kExpertsMtp = 3,    // experts_mtp.xcal   (1,536 MiB BF16 or 816 MiB Q8_0S)
    kVocab = 4,         // vocab.xcal     (binary index + 248,320 tokens/merges + draft_vocab_65k)
    kWsum = 5,          // wsum.xcal      (128 B-aligned int16_t w_sum planes for CPU vpdpbusd)
    kShard2Direct = 6,  // ple_ngram.gguf symlink -> direct mmap of shard2 at data_offset (192 B)
    kCount = 7,
};

enum class FusionKind : uint8_t {
    kNone = 0,
    kShard1NativeMerged = 1,  // Unsplit shard1 merged rows (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha)
    kTile16GateUp = 2,        // 16-row tile interleaved [gate_tile_t (16), up_tile_t (16)]_{t=0..31}
};

enum class PackTensorFlags : uint16_t {
    kNone = 0,
    kHasWsumPlane = 1U << 0,
    kConvertedF32ZeroLow16ToBf16 = 1U << 1,
    kPromotedF16ToF32 = 1U << 2,
    kPseudoIndexU32 = 1U << 3,   // e.g. draft_vocab_65k embedded in dense_gpu.xcal
    kExpertSlotPacked = 1U << 4, // Per-expert [gate_up | down] slot stride in experts_{trunk,mtp}.xcal
};

XCAL_HOST_DEVICE constexpr uint32_t gate_up_fused_row(bool is_up, uint32_t sub_row) noexcept {
    const uint32_t tile = sub_row / kGateUpTileRows;
    const uint32_t lane = sub_row % kGateUpTileRows;
    return tile * (2U * kGateUpTileRows) + (is_up ? kGateUpTileRows : 0U) + lane;
}

XCAL_HOST_DEVICE constexpr void gate_up_unfuse_row(uint32_t fused_row,
                                                   bool* is_up_out,
                                                   uint32_t* sub_row_out) noexcept {
    const uint32_t tile = fused_row / (2U * kGateUpTileRows);
    const uint32_t rem = fused_row % (2U * kGateUpTileRows);
    *is_up_out = (rem >= kGateUpTileRows);
    *sub_row_out = tile * kGateUpTileRows + (rem % kGateUpTileRows);
}

const char* pack_file_default_name(PackFileKind kind) noexcept;
const char* dtype_name(DType dt) noexcept;
const char* ggml_type_name(GgmlType gt) noexcept;
const char* fusion_kind_name(FusionKind fk) noexcept;

// Fast table-8 CRC64-ECMA-182 checksum (deterministic integrity verification)
uint64_t crc64_ecma(const void* data, std::size_t len, uint64_t seed = 0) noexcept;

// ============================================================================
// 3. Binary Index Structures (Stored in vocab.xcal & mirrored in manifest.json)
// ============================================================================

struct PleHashMeta {
    uint32_t layer_idx = kPleLayerIdx;
    uint32_t ngram_size = kPleNgram;
    uint32_t heads_per_ngram = 8;
    uint32_t total_heads = kPleNumHeads;
    uint32_t head_dim = kPleHeadDim;
    uint32_t conv_kernel = kPleConvKernel;
    uint32_t eos_token_id = kPleEosTokenId;
    uint32_t image_token_id = 248056;
    uint64_t total_rows = kPleTableRows;
    uint64_t shard2_data_offset = 192;
    uint64_t layer_multipliers[3] = {0, 0, 0};
    uint64_t head_offsets[16] = {};
    uint64_t head_vocab_sizes[16] = {};
};
static_assert(sizeof(PleHashMeta) == 328);

struct PackFileRecord {
    uint8_t file_kind = 0;
    uint8_t is_external_symlink = 0;
    uint16_t reserved0 = 0;
    uint32_t align_bytes = 0;
    uint64_t size_bytes = 0;
    uint64_t data_offset = 0;   // 0 for raw .xcal containers; 192 for direct-mapped shard2
    uint64_t payload_bytes = 0; // Exact active payload bytes within file
    uint64_t crc64 = 0;         // CRC64-ECMA over [data_offset, data_offset + payload_bytes)
    char filename[64] = {};
};
static_assert(sizeof(PackFileRecord) == 104);

struct PackTensorDesc {
    char name[64] = {};
    uint8_t file_kind = 0;       // PackFileKind
    uint8_t dtype = 0;           // DType (for kPseudoIndexU32, stored as kF32 width=4 with flag)
    uint8_t fusion_kind = 0;     // FusionKind
    uint8_t ndims = 0;           // 1..3 (GGML order: ne[0] = contiguous inner cols)
    uint16_t flags = 0;          // PackTensorFlags bitmask
    int16_t layer_idx = -1;      // -1 for global tensors, 0..40 for blk.N.*
    uint32_t raw_ggml_type = 0;  // Original GgmlType in shard1/shard2
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t data_offset = 0;    // Offset of qs_plane (Q8_0S) or raw data (BF16/F32/Q8_0) in target file
    uint64_t data_bytes = 0;     // Byte length of qs_plane or raw data
    uint64_t scale_offset = 0;   // Offset of d_plane (fp16_t) in target file (0 if non-Q8_0S)
    uint64_t scale_bytes = 0;    // Byte length of d_plane
    uint64_t wsum_offset = 0;    // Offset of int16_t w_sum plane in wsum.xcal (0 if none)
    uint64_t wsum_bytes = 0;     // Byte length of w_sum plane
    uint64_t crc64 = 0;          // Combined CRC64 of packed planes for this tensor
};
static_assert(sizeof(PackTensorDesc) == 168);

struct alignas(64) VocabPackHeader {
    char magic[8] = {};
    uint32_t format_version = kXcalFormatVersion;
    uint32_t num_files = 0;
    uint32_t num_tensors = 0;
    uint32_t vocab_size = kVocabSize;
    uint32_t merges_count = 0;
    uint32_t draft_vocab_size = kDraftVocab65KSize;
    uint32_t eos_token_id = kEosTokenId;
    uint32_t ple_eos_token_id = kPleEosTokenId;
    uint32_t pad_token_id = kPleEosTokenId;
    uint32_t flags = 0;  // bit0: mtp_experts_q8_0, bit1: add_bos, bit2: add_eos, bit3: clean_spaces

    // Byte offsets & lengths inside vocab.xcal (all 64 B-aligned; draft_vocab_65k is 256 B-aligned)
    uint64_t files_table_offset = 0;
    uint64_t tensors_table_offset = 0;
    uint64_t token_offsets_offset = 0;   // uint32_t[vocab_size + 1]
    uint64_t token_bytes_offset = 0;
    uint64_t token_bytes_len = 0;
    uint64_t token_types_offset = 0;     // int32_t[vocab_size]
    uint64_t merge_offsets_offset = 0;   // uint32_t[merges_count + 1]
    uint64_t merge_bytes_offset = 0;
    uint64_t merge_bytes_len = 0;
    uint64_t chat_template_offset = 0;
    uint64_t chat_template_len = 0;
    uint64_t draft_vocab_offset = 0;     // uint32_t[65536] (256 KiB)
    uint64_t dense_draft_vocab_offset = 0;  // Mirror offset inside dense_gpu.xcal
    uint64_t header_index_crc64 = 0;     // CRC64 over file + tensor tables

    PleHashMeta ple_meta{};
    uint8_t reserved_pad[32] = {};
};
static_assert((sizeof(VocabPackHeader) % 64) == 0);

// ============================================================================
// 4. Zero-Copy Runtime PackLoader (src/core/pack_loader.cpp)
// ============================================================================

class PackLoader {
public:
    PackLoader() = default;
    ~PackLoader();

    PackLoader(const PackLoader&) = delete;
    PackLoader& operator=(const PackLoader&) = delete;
    PackLoader(PackLoader&& other) noexcept;
    PackLoader& operator=(PackLoader&& other) noexcept;

    bool open(const std::string& pack_dir,
              bool verify_data_crc = false,
              std::string* err_out = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return vocab_hdr_ != nullptr; }
    const std::string& pack_dir() const noexcept { return pack_dir_; }
    const VocabPackHeader& header() const noexcept { return *vocab_hdr_; }
    const PleHashMeta& ple_meta() const noexcept { return vocab_hdr_->ple_meta; }

    uint32_t num_files() const noexcept { return vocab_hdr_ ? vocab_hdr_->num_files : 0; }
    const PackFileRecord& file_record(PackFileKind kind) const noexcept;
    const uint8_t* file_base(PackFileKind kind) const noexcept;
    std::size_t file_mapped_size(PackFileKind kind) const noexcept;
    int file_fd(PackFileKind kind) const noexcept;

    uint32_t num_tensors() const noexcept { return vocab_hdr_ ? vocab_hdr_->num_tensors : 0; }
    const PackTensorDesc* tensors_begin() const noexcept { return tensors_; }
    const PackTensorDesc* tensors_end() const noexcept {
        return tensors_ ? (tensors_ + vocab_hdr_->num_tensors) : nullptr;
    }
    const PackTensorDesc* find_tensor(std::string_view name) const noexcept;

    // Typed zero-copy views for dense & embedding tensors
    const void* tensor_data_ptr(const PackTensorDesc& td) const noexcept;
    Q8_0SView tensor_q8_view(const PackTensorDesc& td) const noexcept;
    const bf16_t* tensor_bf16_ptr(const PackTensorDesc& td) const noexcept;
    const float* tensor_f32_ptr(const PackTensorDesc& td) const noexcept;

    // Zero-copy views for single trunk routed experts (layer in [0..39], expert_id in [0..255])
    Q8_0SView trunk_expert_gate_up(uint32_t layer, uint32_t expert_id) const noexcept;
    Q8_0SView trunk_expert_down(uint32_t layer, uint32_t expert_id) const noexcept;
    const void* trunk_expert_raw_slot(uint32_t layer, uint32_t expert_id) const noexcept;

    // Zero-copy views for MTP (blk.40) routed experts (expert_id in [0..255])
    bool mtp_experts_are_q8() const noexcept;
    const bf16_t* mtp_expert_gate_up_bf16(uint32_t expert_id) const noexcept;
    const bf16_t* mtp_expert_down_bf16(uint32_t expert_id) const noexcept;
    Q8_0SView mtp_expert_gate_up_q8(uint32_t expert_id) const noexcept;
    Q8_0SView mtp_expert_down_q8(uint32_t expert_id) const noexcept;

    // Direct-mapped shard2 PLE N-gram row lookup (row_idx in [0, 160003584))
    const RawBlockQ8_0* ple_row_blocks(uint64_t row_idx) const noexcept;
    void dequant_ple_row_f32(uint64_t row_idx, float* out_128) const noexcept;

    // Vocabulary & 65K ascending draft proposal head index table
    const uint32_t* draft_vocab_65k() const noexcept { return draft_vocab_65k_; }
    const uint32_t* dense_gpu_draft_vocab_65k() const noexcept;
    std::string_view token_bytes(uint32_t token_id) const noexcept;
    int32_t token_type(uint32_t token_id) const noexcept;
    std::string_view merge_bytes(uint32_t merge_rank) const noexcept;
    std::string_view chat_template() const noexcept;

    // Lossless FP32 row dequantizer (supports Q8_0S, BF16, F32, and unfusing kTile16GateUp)
    bool dequant_tensor_row_f32(const PackTensorDesc& td,
                                uint64_t row_idx,
                                float* out_cols) const noexcept;

private:
    struct MappedFile {
        int fd = -1;
        uint8_t* base = nullptr;
        std::size_t size = 0;
    };

    std::string pack_dir_;
    std::array<MappedFile, static_cast<std::size_t>(PackFileKind::kCount)> mappings_{};
    const VocabPackHeader* vocab_hdr_ = nullptr;
    const PackFileRecord* files_ = nullptr;
    const PackTensorDesc* tensors_ = nullptr;
    const uint32_t* token_offsets_ = nullptr;
    const char* token_bytes_ = nullptr;
    const int32_t* token_types_ = nullptr;
    const uint32_t* merge_offsets_ = nullptr;
    const char* merge_bytes_ = nullptr;
    const char* chat_template_ = nullptr;
    const uint32_t* draft_vocab_65k_ = nullptr;
    std::unordered_map<std::string_view, const PackTensorDesc*> tensor_map_;
};

}  // namespace xcal
