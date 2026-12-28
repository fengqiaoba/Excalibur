#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "tools/gguf_reader.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

struct DiffAcc {
    uint64_t floats_checked = 0;
    uint64_t blocks_wsum_checked = 0;
    uint64_t bitwise_mismatches = 0;
    uint64_t wsum_mismatches = 0;
    float max_abs_err = 0.0f;

    void compare_row(const float* got, const float* ref, uint64_t n) noexcept {
        for (uint64_t i = 0; i < n; ++i) {
            const float diff = std::fabs(got[i] - ref[i]);
            if (diff > max_abs_err) max_abs_err = diff;
            if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[i])) {
                ++bitwise_mismatches;
            }
        }
        floats_checked += n;
    }

    void check_q8_row_wsum(const Q8_0SView& v, uint32_t r) noexcept {
        const int8_t* qs = v.row_qs(r);
        const int16_t* ws = v.row_w_sum(r);
        if (ws == nullptr) {
            ++wsum_mismatches;
            return;
        }
        const uint32_t bpr = v.blocks_per_row();
        for (uint32_t b = 0; b < bpr; ++b) {
            int32_t s = 0;
            for (uint32_t k = 0; k < kQ8BlockSize; ++k) {
                s += static_cast<int32_t>(qs[b * kQ8BlockSize + k]);
            }
            if (ws[b] != static_cast<int16_t>(s)) {
                ++wsum_mismatches;
            }
        }
        blocks_wsum_checked += bpr;
    }
};

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    const std::string model_dir = env_or("XCAL_MODEL_DIR", "./models");
    std::string shard1_path = model_dir + "/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf";
    std::string shard2_path = model_dir + "/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf";
    bool verify_crc = true;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--pack" && i + 1 < argc) {
            pack_dir = argv[++i];
        } else if (arg == "--shard1" && i + 1 < argc) {
            shard1_path = argv[++i];
        } else if (arg == "--shard2" && i + 1 < argc) {
            shard2_path = argv[++i];
        } else if (arg == "--skip-crc") {
            verify_crc = false;
        } else {
            std::cerr << "Usage: test_xcal_pack [--pack DIR] [--shard1 PATH] [--shard2 PATH] [--skip-crc]\n";
            return 1;
        }
    }

    const uint64_t t0_ns = monotonic_raw_ns();
    std::cout << "[test_xcal_pack] Opening pack_dir=" << pack_dir
              << " (verify_data_crc=" << (verify_crc ? "true" : "false") << ")...\n";

    PackLoader loader;
    std::string err;
    if (!loader.open(pack_dir, verify_crc, &err)) {
        std::cerr << "FAIL: PackLoader::open failed: " << err << "\n";
        return 1;
    }

    gguf::GgufReader shard1;
    gguf::GgufReader shard2;
    if (!shard1.open(shard1_path, /*sequential_hint=*/false, &err) ||
        !shard2.open(shard2_path, /*sequential_hint=*/false, &err)) {
        std::cerr << "FAIL: GgufReader::open failed: " << err << "\n";
        return 1;
    }

    // 1. Validate vocabulary, BPE merges, chat_template, and draft_vocab_65k invariants
    const auto& hdr = loader.header();
    if (hdr.vocab_size != kVocabSize || hdr.num_tensors != 831) {
        std::cerr << "FAIL: Unexpected vocab_size=" << hdr.vocab_size
                  << " or num_tensors=" << hdr.num_tensors << "\n";
        return 1;
    }
    for (uint32_t tid = 0; tid < hdr.vocab_size; tid += 97) {
        if (loader.token_bytes(tid) != shard1.tokens()[tid]) {
            std::cerr << "FAIL: Token string mismatch at id=" << tid << "\n";
            return 1;
        }
    }
    for (uint32_t mid = 0; mid < hdr.merges_count; mid += 101) {
        if (loader.merge_bytes(mid) != shard1.merges()[mid]) {
            std::cerr << "FAIL: BPE merge string mismatch at rank=" << mid << "\n";
            return 1;
        }
    }
    if (loader.chat_template() != shard1.kv_str_or("tokenizer.chat_template")) {
        std::cerr << "FAIL: chat_template mismatch\n";
        return 1;
    }

    const uint32_t* dv = loader.draft_vocab_65k();
    const uint32_t* dv_dense = loader.dense_gpu_draft_vocab_65k();
    if (!is_aligned(dv, kPackPlaneAlign) || !is_aligned(dv_dense, kPackTensorAlign)) {
        std::cerr << "FAIL: draft_vocab_65k pointer alignment violation\n";
        return 1;
    }
    std::vector<uint8_t> in_draft(kVocabSize, 0);
    for (uint32_t i = 0; i < kDraftVocab65KSize; ++i) {
        if (dv[i] >= kVocabSize || (i > 0 && dv[i] <= dv[i - 1]) || dv[i] != dv_dense[i]) {
            std::cerr << "FAIL: draft_vocab_65k order/bounds/mirror check failed at " << i << "\n";
            return 1;
        }
        in_draft[dv[i]] = 1;
    }
    for (uint32_t b = 0; b < 256; ++b) {
        if (!in_draft[b]) {
            std::cerr << "FAIL: Byte fallback token " << b << " missing from draft_vocab_65k\n";
            return 1;
        }
    }
    if (!in_draft[kPleEosTokenId] || !in_draft[kEosTokenId]) {
        std::cerr << "FAIL: Critical EOS control tokens missing from draft_vocab_65k\n";
        return 1;
    }

    // 2. Select >= 64 dense tensors (mandatory coverage of all families + pseudo-random sample)
    std::vector<const PackTensorDesc*> all_dense;
    for (const PackTensorDesc* td = loader.tensors_begin(); td != loader.tensors_end(); ++td) {
        const auto fk = static_cast<PackFileKind>(td->file_kind);
        if ((fk == PackFileKind::kDenseGpu || fk == PackFileKind::kTokEmbd) &&
            (td->flags & static_cast<uint16_t>(PackTensorFlags::kPseudoIndexU32)) == 0U) {
            all_dense.push_back(td);
        }
    }

    std::set<std::string> picked_names;
    std::vector<const PackTensorDesc*> selected_dense;
    auto pick_by_name = [&](std::string_view name) {
        const PackTensorDesc* td = loader.find_tensor(name);
        if (td != nullptr && picked_names.insert(std::string(name)).second) {
            selected_dense.push_back(td);
        }
    };

    const char* kMandatoryDense[] = {
        "token_embd.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "output.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_ffn_down_inject.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.1.ple_conv1d.weight",
        "blk.1.ple_key.weight",
        "blk.1.ple_value.weight",
        "blk.1.ple_norm_conv.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.3.indexer.k_proj.weight",
        "blk.3.ffn_gate_up_shexp.weight",
        "blk.19.ffn_gate_inp.weight",
        "blk.39.ffn_gate_inp.weight",
        "blk.39.attn_q.weight",
        "blk.40.nextn.enorm.weight",
        "blk.40.nextn.hnorm.weight",
        "blk.40.nextn.eh_proj.weight",
        "blk.40.nextn.hc_head_down.weight",
        "blk.40.nextn.hc_head_up.weight",
        "blk.40.hc_attn_down_inject.weight",
        "blk.40.hc_ffn_down_inject.weight",
        "blk.40.ffn_gate_inp.weight",
        "blk.40.ffn_gate_inp_shexp.weight",
        "blk.40.ffn_gate_up_shexp.weight",
    };
    for (const char* nm : kMandatoryDense) {
        pick_by_name(nm);
    }

    std::mt19937_64 rng(0xE8CA11B04ULL);
    std::vector<const PackTensorDesc*> pool_copy = all_dense;
    std::shuffle(pool_copy.begin(), pool_copy.end(), rng);
    for (const PackTensorDesc* td : pool_copy) {
        if (selected_dense.size() >= 68) break;
        pick_by_name(td->name);
    }

    DiffAcc acc{};
    std::vector<float> got_row;
    std::vector<float> ref_row;

    for (const PackTensorDesc* td : selected_dense) {
        const std::string tname(td->name);
        const uint64_t cols = td->ne[0];
        const uint64_t total_rows = td->ne[1] * td->ne[2] * td->ne[3];
        got_row.resize(cols);
        ref_row.resize(cols);

        if (static_cast<DType>(td->dtype) == DType::kQ8_0S) {
            const Q8_0SView qv = loader.tensor_q8_view(*td);
            if (!is_aligned(qv.qs_plane, kPackPlaneAlign) ||
                !is_aligned(qv.d_plane, kPackPlaneAlign) ||
                !is_aligned(qv.w_sum_plane, kPackPlaneAlign)) {
                std::cerr << "FAIL: 128 B alignment violated on Q8_0S tensor " << tname << "\n";
                return 1;
            }
        }

        if (static_cast<FusionKind>(td->fusion_kind) == FusionKind::kTile16GateUp) {
            // Fused shared expert: unfuse all 512 gate rows and 512 up rows
            const std::string prefix = "blk." + std::to_string(td->layer_idx);
            const auto* g_ti = shard1.find_tensor(prefix + ".ffn_gate_shexp.weight");
            const auto* u_ti = shard1.find_tensor(prefix + ".ffn_up_shexp.weight");
            if (!g_ti || !u_ti) {
                std::cerr << "FAIL: Missing raw GGUF gate/up shexp for " << tname << "\n";
                return 1;
            }
            for (uint32_t r = 0; r < kSharedExpertFfnDim; ++r) {
                loader.dequant_tensor_row_f32(*td, gate_up_fused_row(false, r), got_row.data());
                shard1.dequant_row_ref_f32(*g_ti, r, ref_row.data());
                acc.compare_row(got_row.data(), ref_row.data(), cols);

                loader.dequant_tensor_row_f32(*td, gate_up_fused_row(true, r), got_row.data());
                shard1.dequant_row_ref_f32(*u_ti, r, ref_row.data());
                acc.compare_row(got_row.data(), ref_row.data(), cols);
            }
            continue;
        }

        const auto* raw_ti = shard1.find_tensor(tname);
        if (raw_ti == nullptr) {
            std::cerr << "FAIL: Missing raw GGUF tensor " << tname << "\n";
            return 1;
        }

        // For 248K-row vocab/output matrices, test 4,096 stratified + draft_vocab_65k rows;
        // for all other dense matrices, test 100% of every single row & element!
        std::vector<uint64_t> rows_to_check;
        if (total_rows > 16384) {
            rows_to_check.reserve(4096);
            rows_to_check.push_back(0);
            rows_to_check.push_back(total_rows - 1);
            for (uint32_t i = 0; i < 2047; ++i) {
                rows_to_check.push_back(dv[(i * 31U) % kDraftVocab65KSize]);
                rows_to_check.push_back(rng() % total_rows);
            }
        } else {
            rows_to_check.resize(total_rows);
            for (uint64_t r = 0; r < total_rows; ++r) rows_to_check[r] = r;
        }

        const Q8_0SView qv = loader.tensor_q8_view(*td);
        for (uint64_t r : rows_to_check) {
            loader.dequant_tensor_row_f32(*td, r, got_row.data());
            shard1.dequant_row_ref_f32(*raw_ti, r, ref_row.data());
            acc.compare_row(got_row.data(), ref_row.data(), cols);
            if (static_cast<DType>(td->dtype) == DType::kQ8_0S) {
                acc.check_q8_row_wsum(qv, static_cast<uint32_t>(r));
            }
        }
        shard1.dontneed_range(raw_ti->abs_offset, raw_ti->byte_size);
    }

    // 3. Select >= 64 routed experts across blk.0..40 (56 trunk Q8_0S + 8 blk.40 MTP BF16)
    std::set<std::pair<uint32_t, uint32_t>> picked_experts;
    picked_experts.insert({0, 0});
    picked_experts.insert({0, 255});
    picked_experts.insert({1, 7});
    picked_experts.insert({3, 42});
    picked_experts.insert({19, 128});
    picked_experts.insert({39, 255});
    while (picked_experts.size() < 56) {
        picked_experts.insert({static_cast<uint32_t>(rng() % kNumBackboneLayers),
                               static_cast<uint32_t>(rng() % kNumExperts)});
    }
    for (uint32_t k = 0; k < 8; ++k) {
        picked_experts.insert({40U, (k * 37U) % kNumExperts});
    }

    for (const auto& [layer, exp_id] : picked_experts) {
        const std::string prefix = "blk." + std::to_string(layer);
        const auto* g_ti = shard1.find_tensor(prefix + ".ffn_gate_exps.weight");
        const auto* u_ti = shard1.find_tensor(prefix + ".ffn_up_exps.weight");
        const auto* d_ti = shard1.find_tensor(prefix + ".ffn_down_exps.weight");
        const auto* gu_td = loader.find_tensor(prefix + ".ffn_gate_up_exps.weight");
        const auto* dn_td = loader.find_tensor(prefix + ".ffn_down_exps.weight");
        if (!g_ti || !u_ti || !d_ti || !gu_td || !dn_td) {
            std::cerr << "FAIL: Missing expert tensor descriptors at layer " << layer << "\n";
            return 1;
        }

        if (layer < kNumBackboneLayers) {
            const Q8_0SView gu_v = loader.trunk_expert_gate_up(layer, exp_id);
            const Q8_0SView dn_v = loader.trunk_expert_down(layer, exp_id);
            if (!is_aligned(gu_v.qs_plane, kPackExpertSubplaneAlign) ||
                !is_aligned(gu_v.d_plane, kPackExpertSubplaneAlign) ||
                !is_aligned(dn_v.qs_plane, kPackExpertSubplaneAlign) ||
                !is_aligned(dn_v.d_plane, kPackExpertSubplaneAlign) ||
                !is_aligned(gu_v.w_sum_plane, kPackExpertSubplaneAlign) ||
                !is_aligned(dn_v.w_sum_plane, kPackExpertSubplaneAlign)) {
                std::cerr << "FAIL: 64 KiB expert subplane alignment violated at ("
                          << layer << ", " << exp_id << ")\n";
                return 1;
            }
            for (uint32_t r = 0; r < 2U * kExpertFfnDim; ++r) acc.check_q8_row_wsum(gu_v, r);
            for (uint32_t r = 0; r < kHiddenDim; ++r) acc.check_q8_row_wsum(dn_v, r);
        }

        got_row.resize(kHiddenDim);
        ref_row.resize(kHiddenDim);
        for (uint32_t r = 0; r < kExpertFfnDim; ++r) {
            const uint64_t g_fused = static_cast<uint64_t>(exp_id) * (2ULL * kExpertFfnDim) +
                                     gate_up_fused_row(false, r);
            const uint64_t u_fused = static_cast<uint64_t>(exp_id) * (2ULL * kExpertFfnDim) +
                                     gate_up_fused_row(true, r);
            loader.dequant_tensor_row_f32(*gu_td, g_fused, got_row.data());
            shard1.dequant_row_ref_f32(*g_ti, static_cast<uint64_t>(exp_id) * kExpertFfnDim + r, ref_row.data());
            acc.compare_row(got_row.data(), ref_row.data(), kHiddenDim);

            loader.dequant_tensor_row_f32(*gu_td, u_fused, got_row.data());
            shard1.dequant_row_ref_f32(*u_ti, static_cast<uint64_t>(exp_id) * kExpertFfnDim + r, ref_row.data());
            acc.compare_row(got_row.data(), ref_row.data(), kHiddenDim);
        }

        got_row.resize(kExpertFfnDim);
        ref_row.resize(kExpertFfnDim);
        for (uint32_t r = 0; r < kHiddenDim; ++r) {
            const uint64_t dn_r = static_cast<uint64_t>(exp_id) * kHiddenDim + r;
            loader.dequant_tensor_row_f32(*dn_td, dn_r, got_row.data());
            shard1.dequant_row_ref_f32(*d_ti, dn_r, ref_row.data());
            acc.compare_row(got_row.data(), ref_row.data(), kExpertFfnDim);
        }
    }

    // 4. Direct-mapped shard2 PLE N-gram random row verification (1,024 rows across 16 heads)
    const auto* ple_ti = shard2.find_tensor("per_layer_token_embd.weight");
    const auto& pmeta = loader.ple_meta();
    got_row.resize(kPleHeadDim);
    ref_row.resize(kPleHeadDim);
    uint32_t ple_rows_checked = 0;
    for (uint32_t h = 0; h < kPleNumHeads; ++h) {
        for (uint32_t s = 0; s < 64; ++s) {
            uint64_t row = pmeta.head_offsets[h] + (rng() % pmeta.head_vocab_sizes[h]);
            if (h == 0 && s == 0) row = 0;
            if (h == 15 && s == 63) row = kPleTableRows - 1;
            loader.dequant_ple_row_f32(row, got_row.data());
            shard2.dequant_row_ref_f32(*ple_ti, row, ref_row.data());
            acc.compare_row(got_row.data(), ref_row.data(), kPleHeadDim);
            ++ple_rows_checked;
        }
    }

    const auto gate = check_stability_gates();
    const double elapsed_s = static_cast<double>(monotonic_raw_ns() - t0_ns) * 1e-9;

    const bool lossless_ok = (acc.max_abs_err == 0.0f) &&
                             (acc.bitwise_mismatches == 0) &&
                             (acc.wsum_mismatches == 0);
    const bool all_ok = lossless_ok && gate.passed;

    std::printf(
        "\n=== [test_xcal_pack] Lossless Roundtrip & Gate Summary (%.2f s) ===\n"
        "  Full payload CRC64 check : %s\n"
        "  Dense tensors checked    : %zu (>= 50 gate)\n"
        "  Routed experts checked   : %zu (>= 50 gate; 56 trunk Q8_0S + 8 MTP BF16)\n"
        "  shard2 PLE rows checked  : %u (across all 16 prime-modulo heads)\n"
        "  draft_vocab_65k          : PASS (65,536 ascending IDs < %u, dense mirror exact)\n"
        "  Total FP32 elems compared: %llu\n"
        "  Total w_sum blocks verif : %llu (mismatches=%llu)\n"
        "  max_abs_err              : %.9g (bitwise_mismatches=%llu)\n"
        "  Stability gates          : %s (%s)\n"
        "  OVERALL RESULT           : %s\n",
        elapsed_s,
        verify_crc ? "PASS (all 7 pack containers)" : "SKIPPED",
        selected_dense.size(),
        picked_experts.size(),
        ple_rows_checked,
        kVocabSize,
        static_cast<unsigned long long>(acc.floats_checked),
        static_cast<unsigned long long>(acc.blocks_wsum_checked),
        static_cast<unsigned long long>(acc.wsum_mismatches),
        static_cast<double>(acc.max_abs_err),
        static_cast<unsigned long long>(acc.bitwise_mismatches),
        gate.passed ? "PASS" : "FAIL",
        gate.summary.c_str(),
        all_ok ? "PASS" : "FAIL");

    return all_ok ? 0 : 1;
}
