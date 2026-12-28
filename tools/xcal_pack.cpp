#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "tools/gguf_reader.hpp"
#include "tools/xcal_draft_vocab.hpp"
#include "tools/xcal_pack_io.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;
using namespace xcal::packer;

int16_t parse_block_layer(std::string_view name) noexcept {
    if (name.substr(0, 4) != "blk.") return -1;
    const std::size_t dot = name.find('.', 4);
    if (dot == std::string_view::npos) return -1;
    int val = 0;
    for (std::size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        val = val * 10 + (name[i] - '0');
    }
    return static_cast<int16_t>(val);
}

bool is_shard1_native_merged(std::string_view name) noexcept {
    return name.find("hc_attn_down_inject.weight") != std::string_view::npos ||
           name.find("hc_ffn_down_inject.weight") != std::string_view::npos ||
           name.find("attn_qkv_gate.weight") != std::string_view::npos ||
           name.find("ssm_beta_alpha.weight") != std::string_view::npos;
}

void copy_cstr(char* dst, std::size_t cap, std::string_view src) noexcept {
    const std::size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

struct DenseWorkItem {
    uint32_t tensor_desc_idx = 0;
    const gguf::TensorInfo* src_primary = nullptr;   // nullptr for draft_vocab_65k
    const gguf::TensorInfo* src_secondary = nullptr; // non-null for fused shexp (up)
    uint64_t sort_bytes = 0;
};

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    const std::string model_dir = env_or("XCAL_MODEL_DIR", "./models");
    std::string shard1_path = model_dir + "/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf";
    std::string shard2_path = model_dir + "/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf";
    std::string out_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    uint32_t num_threads = std::min<uint32_t>(20U, std::max<uint32_t>(1U, std::thread::hardware_concurrency()));
    bool mtp_q8 = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--shard1" && i + 1 < argc) {
            shard1_path = argv[++i];
        } else if (arg == "--shard2" && i + 1 < argc) {
            shard2_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            num_threads = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--mtp-experts" && i + 1 < argc) {
            const std::string_view m(argv[++i]);
            if (m == "q8_0") {
                mtp_q8 = true;
            } else if (m == "bf16") {
                mtp_q8 = false;
            } else {
                std::cerr << "Invalid --mtp-experts (expected bf16 or q8_0)\n";
                return 1;
            }
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: xcal_pack [--shard1 PATH] [--shard2 PATH] [--out DIR] "
                         "[--threads N] [--mtp-experts bf16|q8_0]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (!verify_crc64_combine_selftest()) {
        std::cerr << "FATAL: CRC64-ECMA GF(2) combine self-test failed\n";
        return 1;
    }

    const uint64_t t_start_ns = monotonic_raw_ns();
    std::filesystem::create_directories(out_dir);

    std::cout << "[xcal-pack] Opening GGUF shards with " << num_threads << " threads...\n"
              << "  shard1 : " << shard1_path << "\n"
              << "  shard2 : " << shard2_path << "\n"
              << "  out_dir: " << out_dir << " (mtp_experts=" << (mtp_q8 ? "Q8_0S" : "BF16") << ")\n";

    gguf::GgufReader shard1;
    gguf::GgufReader shard2;
    std::string err;
    if (!shard1.open(shard1_path, /*sequential_hint=*/true, &err) ||
        !shard2.open(shard2_path, /*sequential_hint=*/true, &err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    if (shard1.kv_str_or("general.architecture") != "qwen4exp" ||
        shard1.tensors().size() != 911 ||
        shard2.tensors().size() != 1) {
        std::cerr << "FATAL: Unexpected GGUF architecture or tensor count (shard1="
                  << shard1.tensors().size() << ", shard2=" << shard2.tensors().size() << ")\n";
        return 1;
    }

    const gguf::TensorInfo* ple_ti = shard2.find_tensor("per_layer_token_embd.weight");
    if (ple_ti == nullptr || ple_ti->type != GgmlType::kQ8_0 ||
        ple_ti->ne[0] != kPleHeadDim || ple_ti->ne[1] != kPleTableRows) {
        std::cerr << "FATAL: shard2 per_layer_token_embd.weight shape/type mismatch\n";
        return 1;
    }

    // 1. Extract tokenizer metadata, PLE hash params & build ascending draft_vocab_65k
    const gguf::KvSpan* ttypes_kv = shard1.find_kv("tokenizer.ggml.token_type");
    if (ttypes_kv == nullptr || ttypes_kv->count != shard1.tokens().size()) {
        std::cerr << "FATAL: Missing tokenizer.ggml.token_type\n";
        return 1;
    }
    const auto* token_types = reinterpret_cast<const int32_t*>(ttypes_kv->raw_ptr);

    std::vector<uint32_t> draft_vocab_65k;
    if (!build_draft_vocab_65k(shard1, token_types, &draft_vocab_65k, &err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    VocabPackHeader vhdr{};
    std::memcpy(vhdr.magic, kXcalVocabMagic.data(), kXcalVocabMagic.size());
    vhdr.format_version = kXcalFormatVersion;
    vhdr.num_files = static_cast<uint32_t>(PackFileKind::kCount);
    vhdr.vocab_size = static_cast<uint32_t>(shard1.tokens().size());
    vhdr.merges_count = static_cast<uint32_t>(shard1.merges().size());
    vhdr.draft_vocab_size = kDraftVocab65KSize;
    vhdr.eos_token_id = shard1.kv_scalar_or<uint32_t>("tokenizer.ggml.eos_token_id", kEosTokenId);
    vhdr.ple_eos_token_id = shard1.kv_scalar_or<uint32_t>("qwen4exp.ple.eos_token_id", kPleEosTokenId);
    vhdr.pad_token_id = shard1.kv_scalar_or<uint32_t>("tokenizer.ggml.padding_token_id", kPleEosTokenId);
    vhdr.flags = (mtp_q8 ? 1U : 0U) |
                 (shard1.kv_scalar_or<uint8_t>("tokenizer.ggml.add_bos_token", 0) ? 2U : 0U) |
                 (shard1.kv_scalar_or<uint8_t>("tokenizer.ggml.add_eos_token", 0) ? 4U : 0U) |
                 (shard1.kv_scalar_or<uint8_t>("tokenizer.ggml.clean_spaces", 0) ? 8U : 0U);

    vhdr.ple_meta.ngram_size = shard1.kv_scalar_or<uint32_t>("qwen4exp.ple.ngram_size", kPleNgram);
    vhdr.ple_meta.heads_per_ngram = shard1.kv_scalar_or<uint32_t>("qwen4exp.ple.heads_per_ngram", 8U);
    vhdr.ple_meta.total_heads = kPleNumHeads;
    vhdr.ple_meta.head_dim = shard1.kv_scalar_or<uint32_t>("qwen4exp.embedding_length_per_layer_input", kPleHeadDim);
    vhdr.ple_meta.conv_kernel = shard1.kv_scalar_or<uint32_t>("qwen4exp.ple.conv_kernel", kPleConvKernel);
    vhdr.ple_meta.eos_token_id = vhdr.ple_eos_token_id;
    vhdr.ple_meta.image_token_id = shard1.kv_scalar_or<uint32_t>("qwen4exp.ple.image_token_id", 248056U);
    vhdr.ple_meta.total_rows = ple_ti->ne[1];
    vhdr.ple_meta.shard2_data_offset = ple_ti->abs_offset;
    if (const auto* kv = shard1.find_kv("qwen4exp.ple.layer_multipliers"); kv && kv->count == 3) {
        std::memcpy(vhdr.ple_meta.layer_multipliers, kv->raw_ptr, 3 * sizeof(uint64_t));
    }
    if (const auto* kv = shard1.find_kv("qwen4exp.ple.head_offsets"); kv && kv->count == 16) {
        std::memcpy(vhdr.ple_meta.head_offsets, kv->raw_ptr, 16 * sizeof(uint64_t));
    }
    if (const auto* kv = shard1.find_kv("qwen4exp.ple.head_vocab_sizes"); kv && kv->count == 16) {
        std::memcpy(vhdr.ple_meta.head_vocab_sizes, kv->raw_ptr, 16 * sizeof(uint64_t));
    }

    // 2. Plan deterministic tensor table & exact aligned file offsets
    std::vector<PackTensorDesc> tdescs;
    tdescs.reserve(840);
    uint64_t wsum_cursor = kNumBackboneLayers * kNumExperts * kTrunkExpertWsumStrideBytes;

    // 2a. 40 x 256 trunk routed experts
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        const uint64_t l_exp_off = static_cast<uint64_t>(l) * kNumExperts * kTrunkExpertStrideBytes;
        const uint64_t l_wsum_off = static_cast<uint64_t>(l) * kNumExperts * kTrunkExpertWsumStrideBytes;
        PackTensorDesc gu{};
        copy_cstr(gu.name, sizeof(gu.name), "blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
        gu.file_kind = static_cast<uint8_t>(PackFileKind::kExpertsTrunk);
        gu.dtype = static_cast<uint8_t>(DType::kQ8_0S);
        gu.fusion_kind = static_cast<uint8_t>(FusionKind::kTile16GateUp);
        gu.ndims = 3;
        gu.flags = static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane) |
                   static_cast<uint16_t>(PackTensorFlags::kExpertSlotPacked);
        gu.layer_idx = static_cast<int16_t>(l);
        gu.raw_ggml_type = static_cast<uint32_t>(GgmlType::kQ8_0);
        gu.ne[0] = kHiddenDim;
        gu.ne[1] = 2ULL * kExpertFfnDim;
        gu.ne[2] = kNumExperts;
        gu.data_offset = l_exp_off;
        gu.data_bytes = kNumExperts * kTrunkExpertGateUpQsBytes;
        gu.scale_offset = l_exp_off + kTrunkExpertGateUpQsBytes;
        gu.scale_bytes = kNumExperts * kTrunkExpertGateUpDBytes;
        gu.wsum_offset = l_wsum_off;
        gu.wsum_bytes = kNumExperts * kTrunkExpertGateUpWsumBytes;
        tdescs.push_back(gu);

        PackTensorDesc dn = gu;
        copy_cstr(dn.name, sizeof(dn.name), "blk." + std::to_string(l) + ".ffn_down_exps.weight");
        dn.fusion_kind = static_cast<uint8_t>(FusionKind::kNone);
        dn.ne[0] = kExpertFfnDim;
        dn.ne[1] = kHiddenDim;
        dn.ne[2] = kNumExperts;
        dn.data_offset = l_exp_off + kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
        dn.data_bytes = kNumExperts * kTrunkExpertDownQsBytes;
        dn.scale_offset = dn.data_offset + kTrunkExpertDownQsBytes;
        dn.scale_bytes = kNumExperts * kTrunkExpertDownDBytes;
        dn.wsum_offset = l_wsum_off + kTrunkExpertGateUpWsumBytes;
        dn.wsum_bytes = kNumExperts * kTrunkExpertDownWsumBytes;
        tdescs.push_back(dn);
    }

    // 2b. MTP blk.40 256 routed experts
    const uint32_t mtp_gu_desc_idx = static_cast<uint32_t>(tdescs.size());
    {
        PackTensorDesc gu{};
        copy_cstr(gu.name, sizeof(gu.name), "blk.40.ffn_gate_up_exps.weight");
        gu.file_kind = static_cast<uint8_t>(PackFileKind::kExpertsMtp);
        gu.dtype = static_cast<uint8_t>(mtp_q8 ? DType::kQ8_0S : DType::kBF16);
        gu.fusion_kind = static_cast<uint8_t>(FusionKind::kTile16GateUp);
        gu.ndims = 3;
        gu.flags = static_cast<uint16_t>(PackTensorFlags::kExpertSlotPacked) |
                   (mtp_q8 ? static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane) : 0U);
        gu.layer_idx = 40;
        gu.raw_ggml_type = static_cast<uint32_t>(GgmlType::kBF16);
        gu.ne[0] = kHiddenDim;
        gu.ne[1] = 2ULL * kExpertFfnDim;
        gu.ne[2] = kNumExperts;
        if (mtp_q8) {
            wsum_cursor = align_up(wsum_cursor, kPackExpertSubplaneAlign);
            gu.data_offset = 0;
            gu.data_bytes = kNumExperts * kTrunkExpertGateUpQsBytes;
            gu.scale_offset = kTrunkExpertGateUpQsBytes;
            gu.scale_bytes = kNumExperts * kTrunkExpertGateUpDBytes;
            gu.wsum_offset = wsum_cursor;
            gu.wsum_bytes = kNumExperts * kTrunkExpertGateUpWsumBytes;
        } else {
            gu.data_offset = 0;
            gu.data_bytes = kNumExperts * kMtpExpertBf16GateUpBytes;
        }
        tdescs.push_back(gu);

        PackTensorDesc dn = gu;
        copy_cstr(dn.name, sizeof(dn.name), "blk.40.ffn_down_exps.weight");
        dn.fusion_kind = static_cast<uint8_t>(FusionKind::kNone);
        dn.ne[0] = kExpertFfnDim;
        dn.ne[1] = kHiddenDim;
        dn.ne[2] = kNumExperts;
        if (mtp_q8) {
            dn.data_offset = kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
            dn.data_bytes = kNumExperts * kTrunkExpertDownQsBytes;
            dn.scale_offset = dn.data_offset + kTrunkExpertDownQsBytes;
            dn.scale_bytes = kNumExperts * kTrunkExpertDownDBytes;
            dn.wsum_offset = wsum_cursor + kTrunkExpertGateUpWsumBytes;
            dn.wsum_bytes = kNumExperts * kTrunkExpertDownWsumBytes;
            wsum_cursor += kNumExperts * kTrunkExpertWsumStrideBytes;
        } else {
            dn.data_offset = kMtpExpertBf16GateUpBytes;
            dn.data_bytes = kNumExperts * kMtpExpertBf16DownBytes;
        }
        tdescs.push_back(dn);
    }

    // 2c. token_embd.weight -> tok_embd.xcal
    const uint32_t tok_embd_desc_idx = static_cast<uint32_t>(tdescs.size());
    const gguf::TensorInfo* tok_ti = shard1.find_tensor("token_embd.weight");
    if (tok_ti == nullptr) {
        std::cerr << "FATAL: Missing token_embd.weight\n";
        return 1;
    }
    {
        wsum_cursor = align_up(wsum_cursor, kPackPlaneAlign);
        PackTensorDesc td{};
        copy_cstr(td.name, sizeof(td.name), "token_embd.weight");
        td.file_kind = static_cast<uint8_t>(PackFileKind::kTokEmbd);
        td.dtype = static_cast<uint8_t>(DType::kQ8_0S);
        td.ndims = static_cast<uint8_t>(tok_ti->ndims);
        td.flags = static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane);
        td.raw_ggml_type = static_cast<uint32_t>(tok_ti->type);
        for (int d = 0; d < 4; ++d) td.ne[d] = tok_ti->ne[static_cast<std::size_t>(d)];
        td.data_offset = 0;
        td.data_bytes = tok_ti->num_elements();
        td.scale_offset = align_up(td.data_bytes, kPackPlaneAlign);
        td.scale_bytes = (tok_ti->num_elements() / kQ8BlockSize) * sizeof(fp16_t);
        td.wsum_offset = wsum_cursor;
        td.wsum_bytes = (tok_ti->num_elements() / kQ8BlockSize) * sizeof(int16_t);
        wsum_cursor += td.wsum_bytes;
        tdescs.push_back(td);
    }

    // 2d. Collect all dense_gpu.xcal tensors (705 direct + 41 fused shexp_gate_up + 1 draft_vocab_65k)
    std::vector<DenseWorkItem> dense_work;
    dense_work.reserve(750);
    uint64_t dense_cursor = 0;

    auto add_dense_item = [&](std::string_view name,
                              DType dt,
                              FusionKind fk,
                              uint16_t flags,
                              int16_t layer_idx,
                              GgmlType raw_gt,
                              uint8_t ndims,
                              std::array<uint64_t, 4> ne,
                              const gguf::TensorInfo* p0,
                              const gguf::TensorInfo* p1) {
        dense_cursor = align_up(dense_cursor, kPackTensorAlign);
        PackTensorDesc td{};
        copy_cstr(td.name, sizeof(td.name), name);
        td.file_kind = static_cast<uint8_t>(PackFileKind::kDenseGpu);
        td.dtype = static_cast<uint8_t>(dt);
        td.fusion_kind = static_cast<uint8_t>(fk);
        td.ndims = ndims;
        td.flags = flags;
        td.layer_idx = layer_idx;
        td.raw_ggml_type = static_cast<uint32_t>(raw_gt);
        for (int d = 0; d < 4; ++d) td.ne[d] = ne[static_cast<std::size_t>(d)];
        const uint64_t elems = ne[0] * ne[1] * ne[2] * ne[3];
        td.data_offset = dense_cursor;
        if (dt == DType::kQ8_0S) {
            td.data_bytes = elems;
            td.scale_offset = align_up(td.data_offset + td.data_bytes, kPackPlaneAlign);
            td.scale_bytes = (elems / kQ8BlockSize) * sizeof(fp16_t);
            dense_cursor = td.scale_offset + td.scale_bytes;
            wsum_cursor = align_up(wsum_cursor, kPackPlaneAlign);
            td.wsum_offset = wsum_cursor;
            td.wsum_bytes = (elems / kQ8BlockSize) * sizeof(int16_t);
            wsum_cursor += td.wsum_bytes;
        } else {
            const uint64_t elem_sz = (dt == DType::kF32) ? 4ULL : 2ULL;
            td.data_bytes = elems * elem_sz;
            dense_cursor += td.data_bytes;
        }
        const uint32_t idx = static_cast<uint32_t>(tdescs.size());
        tdescs.push_back(td);
        dense_work.push_back(DenseWorkItem{idx, p0, p1, td.data_bytes + td.scale_bytes});
    };

    for (const auto& ti : shard1.tensors()) {
        if (ti.name == "token_embd.weight") continue;
        if (ti.name.find("_exps.weight") != std::string_view::npos) continue;
        if (ti.name.find(".ffn_up_shexp.weight") != std::string_view::npos) continue;

        const int16_t lidx = parse_block_layer(ti.name);
        if (ti.name.find(".ffn_gate_shexp.weight") != std::string_view::npos) {
            const std::string prefix = "blk." + std::to_string(lidx);
            const gguf::TensorInfo* up_ti = shard1.find_tensor(prefix + ".ffn_up_shexp.weight");
            if (up_ti == nullptr || ti.type != GgmlType::kBF16 || up_ti->type != GgmlType::kBF16 ||
                ti.ne[0] != kHiddenDim || ti.ne[1] != kSharedExpertFfnDim) {
                std::cerr << "FATAL: Invalid shared expert gate/up pair at layer " << lidx << "\n";
                return 1;
            }
            add_dense_item(prefix + ".ffn_gate_up_shexp.weight",
                           DType::kBF16,
                           FusionKind::kTile16GateUp,
                           0U,
                           lidx,
                           GgmlType::kBF16,
                           2,
                           {kHiddenDim, 2ULL * kSharedExpertFfnDim, 1, 1},
                           &ti,
                           up_ti);
            continue;
        }

        const FusionKind fk = is_shard1_native_merged(ti.name) ? FusionKind::kShard1NativeMerged
                                                               : FusionKind::kNone;
        if (ti.name.find(".ffn_gate_inp.weight") != std::string_view::npos && ti.type == GgmlType::kF32) {
            add_dense_item(ti.name,
                           DType::kBF16,
                           fk,
                           static_cast<uint16_t>(PackTensorFlags::kConvertedF32ZeroLow16ToBf16),
                           lidx,
                           ti.type,
                           static_cast<uint8_t>(ti.ndims),
                           ti.ne,
                           &ti,
                           nullptr);
        } else if (ti.name == "blk.1.ple_conv1d.weight" && ti.type == GgmlType::kF16) {
            add_dense_item(ti.name,
                           DType::kF32,
                           fk,
                           static_cast<uint16_t>(PackTensorFlags::kPromotedF16ToF32),
                           lidx,
                           ti.type,
                           static_cast<uint8_t>(ti.ndims),
                           ti.ne,
                           &ti,
                           nullptr);
        } else if (ti.type == GgmlType::kQ8_0) {
            add_dense_item(ti.name,
                           DType::kQ8_0S,
                           fk,
                           static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane),
                           lidx,
                           ti.type,
                           static_cast<uint8_t>(ti.ndims),
                           ti.ne,
                           &ti,
                           nullptr);
        } else {
            const DType dt = (ti.type == GgmlType::kBF16) ? DType::kBF16 : DType::kF32;
            add_dense_item(ti.name, dt, fk, 0U, lidx, ti.type,
                           static_cast<uint8_t>(ti.ndims), ti.ne, &ti, nullptr);
        }
    }

    // Embed 256 KiB ascending draft_vocab_65k directly inside dense_gpu.xcal as well
    add_dense_item("draft_vocab_65k",
                   DType::kF32,
                   FusionKind::kNone,
                   static_cast<uint16_t>(PackTensorFlags::kPseudoIndexU32),
                   -1,
                   GgmlType::kF32,
                   1,
                   {kDraftVocab65KSize, 1, 1, 1},
                   nullptr,
                   nullptr);
    vhdr.dense_draft_vocab_offset = tdescs.back().data_offset;

    // 2e. Direct-mapped shard2 PLE descriptor
    const uint32_t ple_desc_idx = static_cast<uint32_t>(tdescs.size());
    {
        PackTensorDesc td{};
        copy_cstr(td.name, sizeof(td.name), "per_layer_token_embd.weight");
        td.file_kind = static_cast<uint8_t>(PackFileKind::kShard2Direct);
        td.dtype = static_cast<uint8_t>(DType::kQ8_0S);
        td.ndims = 2;
        td.layer_idx = 1;
        td.raw_ggml_type = static_cast<uint32_t>(GgmlType::kQ8_0);
        td.ne[0] = ple_ti->ne[0];
        td.ne[1] = ple_ti->ne[1];
        td.data_offset = ple_ti->abs_offset;
        td.data_bytes = ple_ti->byte_size;
        tdescs.push_back(td);
    }

    const uint64_t trunk_file_bytes = kNumBackboneLayers * kNumExperts * kTrunkExpertStrideBytes;
    const uint64_t mtp_file_bytes =
        kNumExperts * (mtp_q8 ? kTrunkExpertStrideBytes : kMtpExpertBf16StrideBytes);
    const uint64_t tok_payload_bytes =
        tdescs[tok_embd_desc_idx].scale_offset + tdescs[tok_embd_desc_idx].scale_bytes;
    const uint64_t tok_file_bytes = align_up(tok_payload_bytes, kPackFileAlign);
    const uint64_t dense_payload_bytes = dense_cursor;
    const uint64_t dense_file_bytes = align_up(dense_payload_bytes, kPackFileAlign);
    const uint64_t wsum_payload_bytes = wsum_cursor;
    const uint64_t wsum_file_bytes = align_up(wsum_payload_bytes, kPackFileAlign);

    StreamOutFile trunk_out, mtp_out, tok_out, dense_out, wsum_out;
    if (!trunk_out.open_prealloc(out_dir + "/experts_trunk.xcal", trunk_file_bytes, &err) ||
        !mtp_out.open_prealloc(out_dir + "/experts_mtp.xcal", mtp_file_bytes, &err) ||
        !tok_out.open_prealloc(out_dir + "/tok_embd.xcal", tok_file_bytes, &err) ||
        !dense_out.open_prealloc(out_dir + "/dense_gpu.xcal", dense_file_bytes, &err) ||
        !wsum_out.open_prealloc(out_dir + "/wsum.xcal", wsum_file_bytes, &err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    std::atomic<bool> failed{false};
    std::mutex err_mu;
    auto record_fail = [&](std::string msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!failed.exchange(true)) err = std::move(msg);
    };

    // 3a. Pack 40 x 256 trunk routed experts (32,640.00 MiB) with sliding-window page cache eviction
    std::cout << "[xcal-pack] Phase 1/4: Packing 40x256 trunk experts (32,640.00 MiB)...\n";
    struct LayerExpSrc {
        const gguf::TensorInfo* gate = nullptr;
        const gguf::TensorInfo* up = nullptr;
        const gguf::TensorInfo* down = nullptr;
    };
    std::array<LayerExpSrc, kNumBackboneLayers> trunk_srcs{};
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        const std::string p = "blk." + std::to_string(l);
        trunk_srcs[l].gate = shard1.find_tensor(p + ".ffn_gate_exps.weight");
        trunk_srcs[l].up = shard1.find_tensor(p + ".ffn_up_exps.weight");
        trunk_srcs[l].down = shard1.find_tensor(p + ".ffn_down_exps.weight");
        if (!trunk_srcs[l].gate || !trunk_srcs[l].up || !trunk_srcs[l].down) {
            std::cerr << "FATAL: Missing routed expert tensor at layer " << l << "\n";
            return 1;
        }
    }

    constexpr uint32_t kTotalTrunkExperts = kNumBackboneLayers * kNumExperts;
    std::vector<uint64_t> trunk_slot_crc(kTotalTrunkExperts, 0);
    std::vector<uint64_t> trunk_wsum_crc(kTotalTrunkExperts, 0);
    std::vector<uint64_t> trunk_gu_crc(kTotalTrunkExperts, 0);
    std::vector<uint64_t> trunk_dn_crc(kTotalTrunkExperts, 0);
    std::array<std::atomic<uint32_t>, kNumBackboneLayers> layer_done{};
    for (auto& a : layer_done) a.store(0);
    std::atomic<uint32_t> exp_cursor{0};

    {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        for (uint32_t tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&]() {
                std::vector<uint8_t> slot_buf(kTrunkExpertStrideBytes);
                std::vector<uint8_t> wsum_buf(kTrunkExpertWsumStrideBytes);
                constexpr std::size_t kRawSubExpBytes = 512ULL * 64 * sizeof(RawBlockQ8_0);
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint32_t idx = exp_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= kTotalTrunkExperts) break;
                    const uint32_t l = idx / kNumExperts;
                    const uint32_t e = idx % kNumExperts;

                    auto* gu_qs = reinterpret_cast<int8_t*>(slot_buf.data());
                    auto* gu_d = reinterpret_cast<fp16_t*>(slot_buf.data() + kTrunkExpertGateUpQsBytes);
                    auto* gu_w = reinterpret_cast<int16_t*>(wsum_buf.data());

                    const auto* g_base = reinterpret_cast<const RawBlockQ8_0*>(
                        shard1.tensor_ptr(*trunk_srcs[l].gate) + e * kRawSubExpBytes);
                    const auto* u_base = reinterpret_cast<const RawBlockQ8_0*>(
                        shard1.tensor_ptr(*trunk_srcs[l].up) + e * kRawSubExpBytes);

                    // 16-row tile-interleaved gate + up
                    for (uint32_t tile = 0; tile < kExpertFfnDim / kGateUpTileRows; ++tile) {
                        const uint32_t src_r = tile * kGateUpTileRows;
                        const uint32_t dst_g = tile * (2U * kGateUpTileRows);
                        const uint32_t dst_u = dst_g + kGateUpTileRows;
                        deinterleave_q8_rows(g_base + src_r * 64ULL, kGateUpTileRows, kHiddenDim,
                                             gu_qs + dst_g * kHiddenDim, gu_d + dst_g * 64ULL,
                                             gu_w + dst_g * 64ULL);
                        deinterleave_q8_rows(u_base + src_r * 64ULL, kGateUpTileRows, kHiddenDim,
                                             gu_qs + dst_u * kHiddenDim, gu_d + dst_u * 64ULL,
                                             gu_w + dst_u * 64ULL);
                    }

                    auto* dn_qs = reinterpret_cast<int8_t*>(
                        slot_buf.data() + kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes);
                    auto* dn_d = reinterpret_cast<fp16_t*>(
                        reinterpret_cast<uint8_t*>(dn_qs) + kTrunkExpertDownQsBytes);
                    auto* dn_w = reinterpret_cast<int16_t*>(
                        wsum_buf.data() + kTrunkExpertGateUpWsumBytes);
                    const auto* d_base = reinterpret_cast<const RawBlockQ8_0*>(
                        shard1.tensor_ptr(*trunk_srcs[l].down) + e * kRawSubExpBytes);
                    deinterleave_q8_rows(d_base, kHiddenDim, kExpertFfnDim, dn_qs, dn_d, dn_w);

                    constexpr std::size_t kGuBytes = kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
                    constexpr std::size_t kDnBytes = kTrunkExpertDownQsBytes + kTrunkExpertDownDBytes;
                    const uint64_t c_gu = crc64_ecma(slot_buf.data(), kGuBytes, 0);
                    const uint64_t c_dn = crc64_ecma(slot_buf.data() + kGuBytes, kDnBytes, 0);
                    trunk_gu_crc[idx] = crc64_ecma(wsum_buf.data(), kTrunkExpertGateUpWsumBytes, c_gu);
                    trunk_dn_crc[idx] = crc64_ecma(
                        wsum_buf.data() + kTrunkExpertGateUpWsumBytes, kTrunkExpertDownWsumBytes, c_dn);
                    trunk_slot_crc[idx] = crc64_ecma_combine(c_gu, c_dn, kDnBytes);
                    trunk_wsum_crc[idx] = crc64_ecma(wsum_buf.data(), wsum_buf.size(), 0);

                    if (!trunk_out.pwrite_at(slot_buf.data(), slot_buf.size(),
                                             static_cast<uint64_t>(idx) * kTrunkExpertStrideBytes) ||
                        !wsum_out.pwrite_at(wsum_buf.data(), wsum_buf.size(),
                                            static_cast<uint64_t>(idx) * kTrunkExpertWsumStrideBytes)) {
                        record_fail("pwrite failed on experts_trunk / wsum");
                        break;
                    }

                    if (layer_done[l].fetch_add(1, std::memory_order_acq_rel) + 1U == kNumExperts) {
                        const uint64_t l_bytes = kNumExperts * kTrunkExpertStrideBytes;
                        const uint64_t lw_bytes = kNumExperts * kTrunkExpertWsumStrideBytes;
                        trunk_out.hint_async_writeout(l * l_bytes, l_bytes);
                        wsum_out.hint_async_writeout(l * lw_bytes, lw_bytes);
                        shard1.dontneed_range(trunk_srcs[l].gate->abs_offset, trunk_srcs[l].gate->byte_size);
                        shard1.dontneed_range(trunk_srcs[l].up->abs_offset, trunk_srcs[l].up->byte_size);
                        shard1.dontneed_range(trunk_srcs[l].down->abs_offset, trunk_srcs[l].down->byte_size);
                        if (l >= 2) {
                            trunk_out.wait_and_evict_cache((l - 2) * l_bytes, l_bytes);
                            wsum_out.wait_and_evict_cache((l - 2) * lw_bytes, lw_bytes);
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    if (failed.load()) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    uint64_t trunk_file_crc = 0;
    uint64_t wsum_file_crc = 0;
    uint64_t wsum_crc_pos = 0;
    for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
        uint64_t l_gu = 0;
        uint64_t l_dn = 0;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            const uint32_t idx = l * kNumExperts + e;
            trunk_file_crc = crc64_ecma_combine(trunk_file_crc, trunk_slot_crc[idx], kTrunkExpertStrideBytes);
            wsum_file_crc = crc64_ecma_combine(wsum_file_crc, trunk_wsum_crc[idx], kTrunkExpertWsumStrideBytes);
            wsum_crc_pos += kTrunkExpertWsumStrideBytes;
            l_gu = crc64_ecma_combine(l_gu, trunk_gu_crc[idx],
                                      kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes + kTrunkExpertGateUpWsumBytes);
            l_dn = crc64_ecma_combine(l_dn, trunk_dn_crc[idx],
                                      kTrunkExpertDownQsBytes + kTrunkExpertDownDBytes + kTrunkExpertDownWsumBytes);
        }
        tdescs[l * 2].crc64 = l_gu;
        tdescs[l * 2 + 1].crc64 = l_dn;
    }

    // 3b. Pack blk.40 MTP 256 routed experts (1,536.00 MiB BF16 or 816.00 MiB Q8_0S)
    std::cout << "[xcal-pack] Phase 2/4: Packing blk.40 MTP experts & token_embd...\n";
    const auto* mtp_g = shard1.find_tensor("blk.40.ffn_gate_exps.weight");
    const auto* mtp_u = shard1.find_tensor("blk.40.ffn_up_exps.weight");
    const auto* mtp_d = shard1.find_tensor("blk.40.ffn_down_exps.weight");
    if (!mtp_g || !mtp_u || !mtp_d) {
        std::cerr << "FATAL: Missing blk.40 routed expert tensors\n";
        return 1;
    }
    std::vector<uint64_t> mtp_slot_crc(kNumExperts, 0);
    std::vector<uint64_t> mtp_wsum_crc(kNumExperts, 0);
    std::atomic<uint32_t> mtp_cursor{0};
    {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        for (uint32_t tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&]() {
                const std::size_t slot_sz = mtp_q8 ? kTrunkExpertStrideBytes : kMtpExpertBf16StrideBytes;
                std::vector<uint8_t> slot_buf(slot_sz);
                std::vector<uint8_t> wsum_buf(mtp_q8 ? kTrunkExpertWsumStrideBytes : 0);
                constexpr std::size_t kRawBf16SubBytes = 512ULL * 2048 * sizeof(bf16_t);
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint32_t e = mtp_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (e >= kNumExperts) break;
                    const auto* g_src = reinterpret_cast<const bf16_t*>(
                        shard1.tensor_ptr(*mtp_g) + e * kRawBf16SubBytes);
                    const auto* u_src = reinterpret_cast<const bf16_t*>(
                        shard1.tensor_ptr(*mtp_u) + e * kRawBf16SubBytes);
                    const auto* d_src = reinterpret_cast<const bf16_t*>(
                        shard1.tensor_ptr(*mtp_d) + e * kRawBf16SubBytes);

                    if (!mtp_q8) {
                        auto* gu_dst = reinterpret_cast<bf16_t*>(slot_buf.data());
                        for (uint32_t tile = 0; tile < kExpertFfnDim / kGateUpTileRows; ++tile) {
                            std::memcpy(gu_dst + tile * 32ULL * kHiddenDim,
                                        g_src + tile * 16ULL * kHiddenDim,
                                        16ULL * kHiddenDim * sizeof(bf16_t));
                            std::memcpy(gu_dst + (tile * 32ULL + 16ULL) * kHiddenDim,
                                        u_src + tile * 16ULL * kHiddenDim,
                                        16ULL * kHiddenDim * sizeof(bf16_t));
                        }
                        std::memcpy(slot_buf.data() + kMtpExpertBf16GateUpBytes,
                                    d_src, kMtpExpertBf16DownBytes);
                        mtp_slot_crc[e] = crc64_ecma(slot_buf.data(), slot_buf.size(), 0);
                        if (!mtp_out.pwrite_at(slot_buf.data(), slot_buf.size(),
                                               static_cast<uint64_t>(e) * kMtpExpertBf16StrideBytes)) {
                            record_fail("pwrite failed on experts_mtp.xcal");
                            break;
                        }
                    } else {
                        auto* gu_qs = reinterpret_cast<int8_t*>(slot_buf.data());
                        auto* gu_d = reinterpret_cast<fp16_t*>(slot_buf.data() + kTrunkExpertGateUpQsBytes);
                        auto* gu_w = reinterpret_cast<int16_t*>(wsum_buf.data());
                        for (uint32_t tile = 0; tile < kExpertFfnDim / kGateUpTileRows; ++tile) {
                            const uint32_t dst_g = tile * 32U;
                            const uint32_t dst_u = dst_g + 16U;
                            quantize_bf16_rows_to_q8s(g_src + tile * 16ULL * kHiddenDim, 16, kHiddenDim,
                                                      gu_qs + dst_g * kHiddenDim, gu_d + dst_g * 64ULL,
                                                      gu_w + dst_g * 64ULL);
                            quantize_bf16_rows_to_q8s(u_src + tile * 16ULL * kHiddenDim, 16, kHiddenDim,
                                                      gu_qs + dst_u * kHiddenDim, gu_d + dst_u * 64ULL,
                                                      gu_w + dst_u * 64ULL);
                        }
                        auto* dn_qs = reinterpret_cast<int8_t*>(
                            slot_buf.data() + kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes);
                        auto* dn_d = reinterpret_cast<fp16_t*>(
                            reinterpret_cast<uint8_t*>(dn_qs) + kTrunkExpertDownQsBytes);
                        auto* dn_w = reinterpret_cast<int16_t*>(
                            wsum_buf.data() + kTrunkExpertGateUpWsumBytes);
                        quantize_bf16_rows_to_q8s(d_src, kHiddenDim, kExpertFfnDim, dn_qs, dn_d, dn_w);
                        mtp_slot_crc[e] = crc64_ecma(slot_buf.data(), slot_buf.size(), 0);
                        mtp_wsum_crc[e] = crc64_ecma(wsum_buf.data(), wsum_buf.size(), 0);
                        const uint64_t w_off = tdescs[mtp_gu_desc_idx].wsum_offset +
                                               static_cast<uint64_t>(e) * kTrunkExpertWsumStrideBytes;
                        if (!mtp_out.pwrite_at(slot_buf.data(), slot_buf.size(),
                                               static_cast<uint64_t>(e) * kTrunkExpertStrideBytes) ||
                            !wsum_out.pwrite_at(wsum_buf.data(), wsum_buf.size(), w_off)) {
                            record_fail("pwrite failed on Q8 experts_mtp.xcal");
                            break;
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    if (failed.load()) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }
    shard1.dontneed_range(mtp_g->abs_offset, mtp_g->byte_size);
    shard1.dontneed_range(mtp_u->abs_offset, mtp_u->byte_size);
    shard1.dontneed_range(mtp_d->abs_offset, mtp_d->byte_size);

    uint64_t mtp_file_crc = 0;
    const uint64_t mtp_stride = mtp_q8 ? kTrunkExpertStrideBytes : kMtpExpertBf16StrideBytes;
    if (mtp_q8) {
        const uint64_t pad = tdescs[mtp_gu_desc_idx].wsum_offset - wsum_crc_pos;
        wsum_file_crc = crc64_ecma_append_zeros(wsum_file_crc, pad);
        wsum_crc_pos += pad;
    }
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        mtp_file_crc = crc64_ecma_combine(mtp_file_crc, mtp_slot_crc[e], mtp_stride);
        if (mtp_q8) {
            wsum_file_crc = crc64_ecma_combine(wsum_file_crc, mtp_wsum_crc[e], kTrunkExpertWsumStrideBytes);
            wsum_crc_pos += kTrunkExpertWsumStrideBytes;
        }
    }
    tdescs[mtp_gu_desc_idx].crc64 = mtp_file_crc;
    tdescs[mtp_gu_desc_idx + 1].crc64 = mtp_file_crc;

    // 3c. Pack token_embd.weight -> tok_embd.xcal (515.31 MiB) in 248 chunks across 20 threads
    constexpr uint32_t kTokRowsPerChunk = 1024;
    const uint32_t tok_chunks = (kVocabSize + kTokRowsPerChunk - 1) / kTokRowsPerChunk;
    std::vector<uint64_t> tok_qs_crc(tok_chunks, 0);
    std::vector<uint64_t> tok_d_crc(tok_chunks, 0);
    std::vector<uint64_t> tok_w_crc(tok_chunks, 0);
    std::atomic<uint32_t> tok_cursor{0};
    {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        for (uint32_t tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&]() {
                std::vector<int8_t> qs_buf(kTokRowsPerChunk * kHiddenDim);
                std::vector<fp16_t> d_buf(kTokRowsPerChunk * 64ULL);
                std::vector<int16_t> w_buf(kTokRowsPerChunk * 64ULL);
                const auto* raw_base = reinterpret_cast<const RawBlockQ8_0*>(shard1.tensor_ptr(*tok_ti));
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint32_t c = tok_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (c >= tok_chunks) break;
                    const uint64_t r0 = static_cast<uint64_t>(c) * kTokRowsPerChunk;
                    const uint64_t nrows = std::min<uint64_t>(kTokRowsPerChunk, kVocabSize - r0);
                    deinterleave_q8_rows(raw_base + r0 * 64ULL, nrows, kHiddenDim,
                                         qs_buf.data(), d_buf.data(), w_buf.data());
                    const std::size_t q_bytes = nrows * kHiddenDim;
                    const std::size_t d_bytes = nrows * 64ULL * sizeof(fp16_t);
                    tok_qs_crc[c] = crc64_ecma(qs_buf.data(), q_bytes, 0);
                    tok_d_crc[c] = crc64_ecma(d_buf.data(), d_bytes, 0);
                    tok_w_crc[c] = crc64_ecma(w_buf.data(), d_bytes, 0);
                    const PackTensorDesc& td = tdescs[tok_embd_desc_idx];
                    if (!tok_out.pwrite_at(qs_buf.data(), q_bytes, td.data_offset + r0 * kHiddenDim) ||
                        !tok_out.pwrite_at(d_buf.data(), d_bytes, td.scale_offset + r0 * 128ULL) ||
                        !wsum_out.pwrite_at(w_buf.data(), d_bytes, td.wsum_offset + r0 * 128ULL)) {
                        record_fail("pwrite failed on tok_embd.xcal");
                        break;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    if (failed.load()) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }
    shard1.dontneed_range(tok_ti->abs_offset, tok_ti->byte_size);

    uint64_t tok_file_crc = 0;
    uint64_t tok_wsum_total_crc = 0;
    for (uint32_t c = 0; c < tok_chunks; ++c) {
        const uint64_t r0 = static_cast<uint64_t>(c) * kTokRowsPerChunk;
        const uint64_t nrows = std::min<uint64_t>(kTokRowsPerChunk, kVocabSize - r0);
        tok_file_crc = crc64_ecma_combine(tok_file_crc, tok_qs_crc[c], nrows * kHiddenDim);
    }
    for (uint32_t c = 0; c < tok_chunks; ++c) {
        const uint64_t r0 = static_cast<uint64_t>(c) * kTokRowsPerChunk;
        const uint64_t nrows = std::min<uint64_t>(kTokRowsPerChunk, kVocabSize - r0);
        tok_file_crc = crc64_ecma_combine(tok_file_crc, tok_d_crc[c], nrows * 128ULL);
        tok_wsum_total_crc = crc64_ecma_combine(tok_wsum_total_crc, tok_w_crc[c], nrows * 128ULL);
    }
    {
        const PackTensorDesc& td = tdescs[tok_embd_desc_idx];
        const uint64_t pad = td.wsum_offset - wsum_crc_pos;
        wsum_file_crc = crc64_ecma_append_zeros(wsum_file_crc, pad);
        wsum_file_crc = crc64_ecma_combine(wsum_file_crc, tok_wsum_total_crc, td.wsum_bytes);
        wsum_crc_pos = td.wsum_offset + td.wsum_bytes;
        tdescs[tok_embd_desc_idx].crc64 =
            crc64_ecma_combine(tok_file_crc, tok_wsum_total_crc, td.wsum_bytes);
    }

    // 3d. Pack dense_gpu.xcal (747 items = ~3,910.1 MiB, largest-first scheduling)
    std::cout << "[xcal-pack] Phase 3/4: Packing dense_gpu.xcal (" << dense_work.size() << " tensors)...\n";
    std::vector<uint32_t> work_order(dense_work.size());
    for (std::size_t i = 0; i < dense_work.size(); ++i) work_order[i] = static_cast<uint32_t>(i);
    std::sort(work_order.begin(), work_order.end(), [&](uint32_t a, uint32_t b) {
        return dense_work[a].sort_bytes > dense_work[b].sort_bytes;
    });

    std::vector<uint64_t> dense_item_file_crc(dense_work.size(), 0);
    std::vector<uint64_t> dense_item_wsum_crc(dense_work.size(), 0);
    std::atomic<uint32_t> dense_idx_cursor{0};
    {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        for (uint32_t tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint32_t ord = dense_idx_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (ord >= work_order.size()) break;
                    const uint32_t wi = work_order[ord];
                    const DenseWorkItem& item = dense_work[wi];
                    PackTensorDesc& td = tdescs[item.tensor_desc_idx];

                    if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kPseudoIndexU32)) != 0U) {
                        const uint64_t c = crc64_ecma(draft_vocab_65k.data(), td.data_bytes, 0);
                        dense_item_file_crc[wi] = c;
                        td.crc64 = c;
                        if (!dense_out.pwrite_at(draft_vocab_65k.data(), td.data_bytes, td.data_offset)) {
                            record_fail("pwrite failed on dense draft_vocab_65k");
                            break;
                        }
                        continue;
                    }

                    if (item.src_secondary != nullptr) {
                        // Fused shared expert gate + up (BF16, 16-row tile interleaved)
                        std::vector<bf16_t> buf(td.ne[0] * td.ne[1]);
                        const auto* g_src = reinterpret_cast<const bf16_t*>(shard1.tensor_ptr(*item.src_primary));
                        const auto* u_src = reinterpret_cast<const bf16_t*>(shard1.tensor_ptr(*item.src_secondary));
                        for (uint32_t tile = 0; tile < kSharedExpertFfnDim / kGateUpTileRows; ++tile) {
                            std::memcpy(buf.data() + tile * 32ULL * kHiddenDim,
                                        g_src + tile * 16ULL * kHiddenDim,
                                        16ULL * kHiddenDim * sizeof(bf16_t));
                            std::memcpy(buf.data() + (tile * 32ULL + 16ULL) * kHiddenDim,
                                        u_src + tile * 16ULL * kHiddenDim,
                                        16ULL * kHiddenDim * sizeof(bf16_t));
                        }
                        const uint64_t c = crc64_ecma(buf.data(), td.data_bytes, 0);
                        dense_item_file_crc[wi] = c;
                        td.crc64 = c;
                        if (!dense_out.pwrite_at(buf.data(), td.data_bytes, td.data_offset)) {
                            record_fail("pwrite failed on fused shexp");
                            break;
                        }
                        shard1.dontneed_range(item.src_primary->abs_offset, item.src_primary->byte_size);
                        shard1.dontneed_range(item.src_secondary->abs_offset, item.src_secondary->byte_size);
                        continue;
                    }

                    const gguf::TensorInfo& ti = *item.src_primary;
                    if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kConvertedF32ZeroLow16ToBf16)) != 0U) {
                        const uint64_t n = ti.num_elements();
                        const auto* u32_src = reinterpret_cast<const uint32_t*>(shard1.tensor_ptr(ti));
                        std::vector<bf16_t> out_bf16(n);
                        for (uint64_t k = 0; k < n; ++k) {
                            const uint32_t u = u32_src[k];
                            if ((u & 0x0000FFFFU) != 0U || (u & 0x7FFFFFFFU) > 0x7F800000U) {
                                record_fail("Non-zero low 16 bits in " + std::string(ti.name));
                                break;
                            }
                            out_bf16[k] = bf16_t{static_cast<uint16_t>(u >> 16)};
                        }
                        if (failed.load(std::memory_order_relaxed)) break;
                        const uint64_t c = crc64_ecma(out_bf16.data(), td.data_bytes, 0);
                        dense_item_file_crc[wi] = c;
                        td.crc64 = c;
                        if (!dense_out.pwrite_at(out_bf16.data(), td.data_bytes, td.data_offset)) {
                            record_fail("pwrite failed on ffn_gate_inp BF16");
                            break;
                        }
                    } else if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kPromotedF16ToF32)) != 0U) {
                        const uint64_t n = ti.num_elements();
                        const auto* f16_src = reinterpret_cast<const fp16_t*>(shard1.tensor_ptr(ti));
                        std::vector<float> out_f32(n);
                        for (uint64_t k = 0; k < n; ++k) {
                            out_f32[k] = f16_src[k].to_f32();
                        }
                        const uint64_t c = crc64_ecma(out_f32.data(), td.data_bytes, 0);
                        dense_item_file_crc[wi] = c;
                        td.crc64 = c;
                        if (!dense_out.pwrite_at(out_f32.data(), td.data_bytes, td.data_offset)) {
                            record_fail("pwrite failed on ple_conv1d F32");
                            break;
                        }
                    } else if (static_cast<DType>(td.dtype) == DType::kQ8_0S) {
                        // Chunk by 4096 rows so even 515 MiB output.weight uses <= 9 MiB scratch!
                        const uint64_t total_rows = ti.num_rows();
                        const uint64_t cols = ti.ne[0];
                        const uint64_t bpr = cols / kQ8BlockSize;
                        const uint64_t step_rows = std::min<uint64_t>(4096ULL, total_rows);
                        std::vector<int8_t> qs_buf(step_rows * cols);
                        std::vector<fp16_t> d_buf(step_rows * bpr);
                        std::vector<int16_t> w_buf(step_rows * bpr);
                        const auto* raw_blks = reinterpret_cast<const RawBlockQ8_0*>(shard1.tensor_ptr(ti));

                        uint64_t c_qs = 0;
                        uint64_t c_d = 0;
                        uint64_t c_w = 0;
                        for (uint64_t r0 = 0; r0 < total_rows; r0 += step_rows) {
                            const uint64_t nr = std::min<uint64_t>(step_rows, total_rows - r0);
                            deinterleave_q8_rows(raw_blks + r0 * bpr, nr, cols,
                                                 qs_buf.data(), d_buf.data(), w_buf.data());
                            const std::size_t qb = nr * cols;
                            const std::size_t db = nr * bpr * 2ULL;
                            c_qs = crc64_ecma(qs_buf.data(), qb, c_qs);
                            c_d = crc64_ecma(d_buf.data(), db, c_d);
                            c_w = crc64_ecma(w_buf.data(), db, c_w);
                            if (!dense_out.pwrite_at(qs_buf.data(), qb, td.data_offset + r0 * cols) ||
                                !dense_out.pwrite_at(d_buf.data(), db, td.scale_offset + r0 * bpr * 2ULL) ||
                                !wsum_out.pwrite_at(w_buf.data(), db, td.wsum_offset + r0 * bpr * 2ULL)) {
                                record_fail("pwrite failed on dense Q8_0S");
                                break;
                            }
                        }
                        const uint64_t mid_pad = td.scale_offset - (td.data_offset + td.data_bytes);
                        uint64_t c_file = crc64_ecma_append_zeros(c_qs, mid_pad);
                        c_file = crc64_ecma_combine(c_file, c_d, td.scale_bytes);
                        dense_item_file_crc[wi] = c_file;
                        dense_item_wsum_crc[wi] = c_w;
                        td.crc64 = crc64_ecma_combine(c_file, c_w, td.wsum_bytes);
                    } else {
                        const uint8_t* raw = shard1.tensor_ptr(ti);
                        const uint64_t c = crc64_ecma(raw, td.data_bytes, 0);
                        dense_item_file_crc[wi] = c;
                        td.crc64 = c;
                        if (!dense_out.pwrite_at(raw, td.data_bytes, td.data_offset)) {
                            record_fail("pwrite failed on dense BF16/F32");
                            break;
                        }
                    }
                    shard1.dontneed_range(ti.abs_offset, ti.byte_size);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    if (failed.load()) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    uint64_t dense_file_crc = 0;
    uint64_t dense_crc_pos = 0;
    for (std::size_t wi = 0; wi < dense_work.size(); ++wi) {
        const PackTensorDesc& td = tdescs[dense_work[wi].tensor_desc_idx];
        const uint64_t pad = td.data_offset - dense_crc_pos;
        dense_file_crc = crc64_ecma_append_zeros(dense_file_crc, pad);
        const uint64_t span = (static_cast<DType>(td.dtype) == DType::kQ8_0S)
                                  ? ((td.scale_offset + td.scale_bytes) - td.data_offset)
                                  : td.data_bytes;
        dense_file_crc = crc64_ecma_combine(dense_file_crc, dense_item_file_crc[wi], span);
        dense_crc_pos = td.data_offset + span;

        if ((td.flags & static_cast<uint16_t>(PackTensorFlags::kHasWsumPlane)) != 0U) {
            const uint64_t wpad = td.wsum_offset - wsum_crc_pos;
            wsum_file_crc = crc64_ecma_append_zeros(wsum_file_crc, wpad);
            wsum_file_crc = crc64_ecma_combine(wsum_file_crc, dense_item_wsum_crc[wi], td.wsum_bytes);
            wsum_crc_pos = td.wsum_offset + td.wsum_bytes;
        }
    }

    if (!trunk_out.finalize_and_close(&err) ||
        !mtp_out.finalize_and_close(&err) ||
        !tok_out.finalize_and_close(&err) ||
        !dense_out.finalize_and_close(&err) ||
        !wsum_out.finalize_and_close(&err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    // 4. Direct-map shard2 via symlink & compute parallel streaming CRC64 (evicting 64 MiB chunks)
    std::cout << "[xcal-pack] Phase 4/4: Linking shard2 PLE (20.27 GiB) & computing parallel CRC64...\n";
    const std::string ple_link = out_dir + "/ple_ngram.gguf";
    ::unlink(ple_link.c_str());
    if (::symlink(shard2_path.c_str(), ple_link.c_str()) != 0) {
        std::cerr << "FATAL: Failed to symlink " << ple_link << " -> " << shard2_path << "\n";
        return 1;
    }

    constexpr uint64_t kShard2Chunk = 64ULL * 1024 * 1024;
    const uint32_t s2_chunks =
        static_cast<uint32_t>((ple_ti->byte_size + kShard2Chunk - 1) / kShard2Chunk);
    std::vector<uint64_t> s2_crcs(s2_chunks, 0);
    std::atomic<uint32_t> s2_cursor{0};
    {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        for (uint32_t tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&]() {
                while (true) {
                    const uint32_t c = s2_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (c >= s2_chunks) break;
                    const uint64_t off = static_cast<uint64_t>(c) * kShard2Chunk;
                    const uint64_t len = std::min<uint64_t>(kShard2Chunk, ple_ti->byte_size - off);
                    s2_crcs[c] = crc64_ecma(shard2.tensor_ptr(*ple_ti) + off, len, 0);
                    shard2.dontneed_range(ple_ti->abs_offset + off, len);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    uint64_t shard2_crc = 0;
    for (uint32_t c = 0; c < s2_chunks; ++c) {
        const uint64_t off = static_cast<uint64_t>(c) * kShard2Chunk;
        const uint64_t len = std::min<uint64_t>(kShard2Chunk, ple_ti->byte_size - off);
        shard2_crc = crc64_ecma_combine(shard2_crc, s2_crcs[c], len);
    }
    tdescs[ple_desc_idx].crc64 = shard2_crc;

    // 5. Assemble vocab.xcal + manifest.json
    vhdr.num_tensors = static_cast<uint32_t>(tdescs.size());
    std::vector<uint32_t> tok_offsets(vhdr.vocab_size + 1, 0);
    std::string tok_blob;
    tok_blob.reserve(4 * 1024 * 1024);
    for (uint32_t i = 0; i < vhdr.vocab_size; ++i) {
        tok_offsets[i] = static_cast<uint32_t>(tok_blob.size());
        tok_blob.append(shard1.tokens()[i]);
    }
    tok_offsets[vhdr.vocab_size] = static_cast<uint32_t>(tok_blob.size());

    std::vector<uint32_t> merge_offsets(vhdr.merges_count + 1, 0);
    std::string merge_blob;
    merge_blob.reserve(4 * 1024 * 1024);
    for (uint32_t i = 0; i < vhdr.merges_count; ++i) {
        merge_offsets[i] = static_cast<uint32_t>(merge_blob.size());
        merge_blob.append(shard1.merges()[i]);
    }
    merge_offsets[vhdr.merges_count] = static_cast<uint32_t>(merge_blob.size());
    const std::string_view chat_tmpl = shard1.kv_str_or("tokenizer.chat_template");

    std::vector<PackFileRecord> frecords(static_cast<std::size_t>(PackFileKind::kCount));
    uint64_t vcur = sizeof(VocabPackHeader);
    vhdr.files_table_offset = align_up(vcur, kPackVocabAlign);
    vcur = vhdr.files_table_offset + frecords.size() * sizeof(PackFileRecord);
    vhdr.tensors_table_offset = align_up(vcur, kPackVocabAlign);
    vcur = vhdr.tensors_table_offset + tdescs.size() * sizeof(PackTensorDesc);
    vhdr.token_offsets_offset = align_up(vcur, kPackVocabAlign);
    vcur = vhdr.token_offsets_offset + tok_offsets.size() * sizeof(uint32_t);
    vhdr.token_bytes_offset = align_up(vcur, kPackVocabAlign);
    vhdr.token_bytes_len = tok_blob.size();
    vcur = vhdr.token_bytes_offset + vhdr.token_bytes_len;
    vhdr.token_types_offset = align_up(vcur, kPackVocabAlign);
    vcur = vhdr.token_types_offset + vhdr.vocab_size * sizeof(int32_t);
    vhdr.merge_offsets_offset = align_up(vcur, kPackVocabAlign);
    vcur = vhdr.merge_offsets_offset + merge_offsets.size() * sizeof(uint32_t);
    vhdr.merge_bytes_offset = align_up(vcur, kPackVocabAlign);
    vhdr.merge_bytes_len = merge_blob.size();
    vcur = vhdr.merge_bytes_offset + vhdr.merge_bytes_len;
    vhdr.chat_template_offset = align_up(vcur, kPackVocabAlign);
    vhdr.chat_template_len = chat_tmpl.size();
    vcur = vhdr.chat_template_offset + vhdr.chat_template_len;
    vhdr.draft_vocab_offset = align_up(vcur, kPackTensorAlign);
    vcur = vhdr.draft_vocab_offset + kDraftVocab65KSize * sizeof(uint32_t);
    const uint64_t vocab_file_bytes = align_up(vcur, kPackVocabAlign);

    std::vector<uint8_t> vocab_buf(vocab_file_bytes, 0);
    std::memcpy(vocab_buf.data() + vhdr.token_offsets_offset, tok_offsets.data(), tok_offsets.size() * 4);
    std::memcpy(vocab_buf.data() + vhdr.token_bytes_offset, tok_blob.data(), tok_blob.size());
    std::memcpy(vocab_buf.data() + vhdr.token_types_offset, token_types, vhdr.vocab_size * 4);
    std::memcpy(vocab_buf.data() + vhdr.merge_offsets_offset, merge_offsets.data(), merge_offsets.size() * 4);
    std::memcpy(vocab_buf.data() + vhdr.merge_bytes_offset, merge_blob.data(), merge_blob.size());
    if (!chat_tmpl.empty()) {
        std::memcpy(vocab_buf.data() + vhdr.chat_template_offset, chat_tmpl.data(), chat_tmpl.size());
    }
    std::memcpy(vocab_buf.data() + vhdr.draft_vocab_offset,
                draft_vocab_65k.data(), kDraftVocab65KSize * sizeof(uint32_t));

    const uint64_t vocab_payload_bytes = vocab_file_bytes - vhdr.token_offsets_offset;
    const uint64_t vocab_payload_crc =
        crc64_ecma(vocab_buf.data() + vhdr.token_offsets_offset, vocab_payload_bytes, 0);

    auto set_frec = [&](PackFileKind k, bool sym, uint32_t align,
                        uint64_t sz, uint64_t off, uint64_t pay, uint64_t crc) {
        auto& r = frecords[static_cast<std::size_t>(k)];
        r.file_kind = static_cast<uint8_t>(k);
        r.is_external_symlink = sym ? 1 : 0;
        r.align_bytes = align;
        r.size_bytes = sz;
        r.data_offset = off;
        r.payload_bytes = pay;
        r.crc64 = crc;
        copy_cstr(r.filename, sizeof(r.filename), pack_file_default_name(k));
    };
    set_frec(PackFileKind::kDenseGpu, false, kPackFileAlign, dense_file_bytes, 0, dense_payload_bytes, dense_file_crc);
    set_frec(PackFileKind::kTokEmbd, false, kPackFileAlign, tok_file_bytes, 0, tok_payload_bytes, tok_file_crc);
    set_frec(PackFileKind::kExpertsTrunk, false, kPackHugeAlign, trunk_file_bytes, 0, trunk_file_bytes, trunk_file_crc);
    set_frec(PackFileKind::kExpertsMtp, false, kPackHugeAlign, mtp_file_bytes, 0, mtp_file_bytes, mtp_file_crc);
    set_frec(PackFileKind::kVocab, false, kPackVocabAlign, vocab_file_bytes, vhdr.token_offsets_offset, vocab_payload_bytes, vocab_payload_crc);
    set_frec(PackFileKind::kWsum, false, kPackFileAlign, wsum_file_bytes, 0, wsum_payload_bytes, wsum_file_crc);
    set_frec(PackFileKind::kShard2Direct, true, kPackFileAlign, shard2.file_size(), ple_ti->abs_offset, ple_ti->byte_size, shard2_crc);

    uint64_t idx_crc = crc64_ecma(frecords.data(), frecords.size() * sizeof(PackFileRecord), 0);
    idx_crc = crc64_ecma(tdescs.data(), tdescs.size() * sizeof(PackTensorDesc), idx_crc);
    vhdr.header_index_crc64 = idx_crc;

    std::memcpy(vocab_buf.data(), &vhdr, sizeof(VocabPackHeader));
    std::memcpy(vocab_buf.data() + vhdr.files_table_offset, frecords.data(), frecords.size() * sizeof(PackFileRecord));
    std::memcpy(vocab_buf.data() + vhdr.tensors_table_offset, tdescs.data(), tdescs.size() * sizeof(PackTensorDesc));

    StreamOutFile vocab_out;
    if (!vocab_out.open_prealloc(out_dir + "/vocab.xcal", vocab_file_bytes, &err) ||
        !vocab_out.pwrite_at(vocab_buf.data(), vocab_buf.size(), 0) ||
        !vocab_out.finalize_and_close(&err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    const double elapsed_s = static_cast<double>(monotonic_raw_ns() - t_start_ns) * 1e-9;
    if (!write_manifest_json(out_dir + "/manifest.json", shard1_path, shard2_path,
                             vhdr, frecords, tdescs, elapsed_s, &err)) {
        std::cerr << "FATAL: " << err << "\n";
        return 1;
    }

    uint64_t written_disk_bytes = 0;
    uint64_t total_logical_bytes = 0;
    for (const auto& r : frecords) {
        total_logical_bytes += r.payload_bytes;
        if (!r.is_external_symlink) written_disk_bytes += r.size_bytes;
    }
    const auto gate = check_stability_gates();
    std::printf(
        "\n[xcal-pack] DONE in %.2f s!\n"
        "  Packed tensors     : %u (covering 912 GGUF tensors + draft_vocab_65k)\n"
        "  New .xcal disk size: %.2f GiB (%.2f GB/s write; + 20.27 GiB zero-disk shard2 link)\n"
        "  Total payload hashed: %.2f GiB (%.2f GB/s effective read+pack+hash)\n"
        "  Stability gates    : %s (%s)\n",
        elapsed_s,
        vhdr.num_tensors,
        static_cast<double>(written_disk_bytes) / (1024.0 * 1024.0 * 1024.0),
        (static_cast<double>(written_disk_bytes) * 1e-9) / std::max(1e-6, elapsed_s),
        static_cast<double>(total_logical_bytes) / (1024.0 * 1024.0 * 1024.0),
        (static_cast<double>(total_logical_bytes) * 1e-9) / std::max(1e-6, elapsed_s),
        gate.passed ? "PASS" : "FAIL",
        gate.summary.c_str());

    return gate.passed ? 0 : 2;
}
