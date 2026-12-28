#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace xcal {

// ============================================================================
// 1. Hardware Constants — Locked to RX 7800 XT (gfx1101) + i5-14600KF
//    GPU: AMD Radeon RX 7800 XT (Navi 32 XT, gfx1101, 60 CUs, 16 GiB ReBAR)
//    CPU: Intel Core i5-14600KF (Raptor Lake, 6P + 8E = 14 phys / 20 logical)
// ============================================================================

inline constexpr const char* kGpuArchName = "gfx1101";
inline constexpr uint32_t kGpuCuCount = 60;
inline constexpr uint32_t kGpuWgpCount = 30;
inline constexpr uint32_t kGpuWaveSize = 32;
inline constexpr uint32_t kGpuMaxWavesPerCu = 32;
inline constexpr std::size_t kGpuLdsMaxBytesPerWg = 64ULL * 1024;
inline constexpr std::size_t kGpuLdsTargetBytesPerWg = 32ULL * 1024;  // >= 2 WG/CU
inline constexpr std::size_t kGpuSectorAlignBytes = 128;              // L0 vector line & .xcal plane align
inline constexpr std::size_t kGpuL2Bytes = 4ULL * 1024 * 1024;        // 4 MiB L2
inline constexpr std::size_t kGpuMallBytes = 64ULL * 1024 * 1024;     // 64 MiB Infinity Cache (MALL)
inline constexpr std::size_t kGpuVramTotalBytes = 17163091968ULL;     // 16,368.0 MiB
inline constexpr std::size_t kGpuVramSafetyMarginBytes = 256ULL * 1024 * 1024;
inline constexpr std::size_t kGpuGttHardGateBytes = 64ULL * 1024 * 1024;  // Non-negotiable < 64 MiB

inline constexpr std::size_t kCpuCacheLineBytes = 64;
inline constexpr std::size_t kPageSize4KiB = 4096;
inline constexpr std::size_t kHugePage2MiB = 2ULL * 1024 * 1024;
inline constexpr std::size_t kHugePage1GiB = 1024ULL * 1024 * 1024;
inline constexpr std::size_t kStaticHugePages2MiBTarget = 16500;  // 32.227 GiB reserved pool

// Strict CPU core pinning topology (01-HARDWARE-AND-ENV.md §3.2):
// - CPU 0: Master scheduler & zero-sync GPU doorbell poller (5.3 GHz P-Core 0; sibling CPU 1 kept idle)
// - P-Workers (5 phys cores): 2, 4, 6, 8, 10 (siblings 3, 5, 7, 9, 11 reserved for async I/O / staging)
// - E-Workers (8 phys cores): 12..15 (L2#6 4 MiB), 16..19 (L2#7 4 MiB)
inline constexpr int kCpuMasterCoreId = 0;
inline constexpr int kCpuMasterIdleSiblingId = 1;
inline constexpr std::array<int, 5> kCpuPWorkerCores = {2, 4, 6, 8, 10};
inline constexpr std::array<int, 5> kCpuPSmtSiblingCores = {3, 5, 7, 9, 11};
inline constexpr std::array<int, 8> kCpuEWorkerCores = {12, 13, 14, 15, 16, 17, 18, 19};
inline constexpr std::array<int, 13> kCpuMoEWorkerCores = {
    2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19};
inline constexpr std::array<int, 14> kCpuAllPhysicalCores = {
    0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19};
inline constexpr std::array<int, 18> kCpuWorkersPlusSmtCores = {
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};

// ============================================================================
// 2. Qwen4-35B-A3B (qwen4exp, UD-Q8_K_XL) Compile-Time Architecture Constants
// ============================================================================

inline constexpr uint32_t kNumBackboneLayers = 40;  // blk.0 .. blk.39
inline constexpr uint32_t kNumMtpLayers = 1;        // blk.40 (NextN / MTP)
inline constexpr uint32_t kNumTotalBlocks = 41;
inline constexpr uint32_t kMtpLayerIdx = 40;
inline constexpr uint32_t kFullAttnInterval = 4;    // [GDN, GDN, GDN, QSA] x 10
inline constexpr uint32_t kNumGdnLayers = 30;
inline constexpr uint32_t kNumBackboneQsaLayers = 10;
inline constexpr uint32_t kNumTotalQsaLayers = 11;  // 10 backbone + blk.40

constexpr bool is_qsa_layer(uint32_t layer_idx) noexcept {
    return (layer_idx == kMtpLayerIdx) || ((layer_idx % kFullAttnInterval) == 3U);
}

constexpr bool is_gdn_layer(uint32_t layer_idx) noexcept {
    return (layer_idx < kNumBackboneLayers) && !is_qsa_layer(layer_idx);
}

constexpr bool has_ple_inject(uint32_t layer_idx) noexcept {
    return layer_idx == 1U;
}

// Residual streams & Hyper-Connections
inline constexpr uint32_t kHiddenDim = 2048;
inline constexpr uint32_t kHcStreams = 4;
inline constexpr uint32_t kHcTotalWidth = kHiddenDim * kHcStreams;  // 8192
inline constexpr uint32_t kHcLowRank = 256;
inline constexpr uint32_t kHcDownInjectDim = kHcLowRank + kHcStreams;  // 260
inline constexpr float kRmsNormEps = 1.0e-6f;

// MoE & Shared Expert (SwiGLU 2048 -> 512 -> 2048)
inline constexpr uint32_t kNumExperts = 256;
inline constexpr uint32_t kNumExpertsUsed = 8;
inline constexpr uint32_t kExpertFfnDim = 512;
inline constexpr uint32_t kSharedExpertFfnDim = 512;
inline constexpr std::size_t kRawExpertQ8Bytes = 3342336ULL;  // 3.1875 MiB per expert in GGUF

// QSA Full Attention (8:1 GQA) + 4-Token Pooled Lightning Indexer + Partial IMRoPE
inline constexpr uint32_t kAttnHeadsQ = 16;
inline constexpr uint32_t kAttnHeadsKV = 2;
inline constexpr uint32_t kAttnGqaRatio = kAttnHeadsQ / kAttnHeadsKV;  // 8
inline constexpr uint32_t kAttnHeadDim = 256;
inline constexpr uint32_t kAttnQGateWidth = kAttnHeadsQ * kAttnHeadDim * 2;  // 8192 ([Q_h|Gate_h])
inline constexpr uint32_t kAttnKVWidth = kAttnHeadsKV * kAttnHeadDim;        // 512
inline constexpr uint32_t kAttnOutWidth = kAttnHeadsQ * kAttnHeadDim;        // 4096

// QSA KV Cache Precision (dual-mode: Q8_0 default for 2x bandwidth & +103 VRAM slots, lossless FP16 retained)
enum class KvPrecision : uint8_t {
    kFp16 = 0,  // Lossless FP16 KV: [h_kv=2, 256] fp16_t = 1,024 B/tok/plane (512 B/head)
    kInt8 = 1,  // Compact Q8_0 KV:  [h_kv=2, qs[256] + d[8 fp16]] = 544 B/tok/plane (272 B/head)
};

constexpr const char* kv_precision_name(KvPrecision p) noexcept {
    return (p == KvPrecision::kInt8) ? "int8" : "fp16";
}

inline constexpr uint32_t kKvQ8BlockSize = 32U;
inline constexpr uint32_t kKvQ8GroupsPerHead = kAttnHeadDim / kKvQ8BlockSize;  // 8
inline constexpr std::size_t kKvHeadBytesFp16 = static_cast<std::size_t>(kAttnHeadDim) * 2ULL;  // 512 B
inline constexpr std::size_t kKvHeadBytesQ8 =
    static_cast<std::size_t>(kAttnHeadDim) + static_cast<std::size_t>(kKvQ8GroupsPerHead) * 2ULL;  // 272 B
inline constexpr std::size_t kKvCellBytesFp16 = static_cast<std::size_t>(kAttnHeadsKV) * kKvHeadBytesFp16;  // 1,024 B
inline constexpr std::size_t kKvCellBytesQ8 = static_cast<std::size_t>(kAttnHeadsKV) * kKvHeadBytesQ8;      // 544 B

constexpr std::size_t kv_head_bytes(KvPrecision p) noexcept {
    return (p == KvPrecision::kInt8) ? kKvHeadBytesQ8 : kKvHeadBytesFp16;
}

constexpr std::size_t kv_cell_bytes(KvPrecision p) noexcept {
    return (p == KvPrecision::kInt8) ? kKvCellBytesQ8 : kKvCellBytesFp16;
}

inline constexpr uint32_t kIndexerHeadsQ = 4;
inline constexpr uint32_t kIndexerHeadsK = 1;
inline constexpr uint32_t kIndexerDim = 128;
inline constexpr uint32_t kIndexerPoolStride = 4;
inline constexpr uint32_t kIndexerTopKTokens = 2048;
inline constexpr uint32_t kIndexerTopKBlocks = kIndexerTopKTokens / kIndexerPoolStride;  // 512

inline constexpr uint32_t kRopeDim = 64;
inline constexpr std::array<uint32_t, 4> kRopeSections = {11, 11, 10, 0};
inline constexpr float kRopeFreqBase = 1.0e7f;

// Gated DeltaNet (GDN) Recurrent Layers
inline constexpr uint32_t kGdnConvKernel = 4;
inline constexpr uint32_t kGdnConvChannels = 8192;    // Q(2048) + K(2048) + V(4096)
inline constexpr uint32_t kGdnQkvGateWidth = 12288;   // QKV(8192) + Gate z(4096)
inline constexpr uint32_t kGdnBetaAlphaWidth = 64;    // Beta(32) + Alpha(32)
inline constexpr uint32_t kGdnHeadsQK = 16;
inline constexpr uint32_t kGdnHeadsV = 32;
inline constexpr uint32_t kGdnStateDim = 128;         // 128 x 128 state matrix per V head
inline constexpr uint32_t kGdnInnerWidth = kGdnHeadsV * kGdnStateDim;  // 4096

// Per-Layer Token Embedding (PLE, blk.1 only, shard2 16 prime-modulo N-gram tables)
inline constexpr uint32_t kPleLayerIdx = 1;
inline constexpr uint32_t kPleNgram = 3;
inline constexpr uint32_t kPleNumHeads = 16;
inline constexpr uint32_t kPleHeadDim = 128;
inline constexpr uint32_t kPleTotalDim = kPleNumHeads * kPleHeadDim;  // 2048
inline constexpr std::size_t kPleTableRows = 160003584ULL;
inline constexpr uint32_t kPleConvKernel = 4;
inline constexpr uint32_t kPleConvDilation = 3;
inline constexpr uint32_t kPleEosTokenId = 248044;  // <|endoftext|>

// Vocabulary, Speculative MTP, and Context Tiers
inline constexpr uint32_t kVocabSize = 248320;
inline constexpr uint32_t kDraftVocab65KSize = 65536;
inline constexpr uint32_t kEosTokenId = 248046;  // <|im_end|>
inline constexpr uint32_t kModelMaxContext = 1048576;
inline constexpr uint32_t kTargetMaxContext = 524288;
inline constexpr uint32_t kMaxDraftSteps = 4;       // Adaptive MTP up to 4 drafts (T in [1..5])
inline constexpr uint32_t kMaxVerifyTokens = 5;       // T in [1..5]
inline constexpr uint32_t kPrefillChunkTokens = 1024; // Locks workspace to <= 48 MiB

}  // namespace xcal
