#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tools/gguf_reader.hpp"

namespace xcal::packer {

// Build GPT-2 byte_to_unicode inverse table (codepoint 0..511 -> raw byte 0..255, or -1)
inline std::array<int16_t, 512> make_gpt2_unicode_to_byte() noexcept {
    std::array<int16_t, 512> inv{};
    inv.fill(-1);
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0; b < 256; ++b) {
        if (direct[static_cast<std::size_t>(b)]) {
            inv[static_cast<std::size_t>(b)] = static_cast<int16_t>(b);
        }
    }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!direct[static_cast<std::size_t>(b)]) {
            inv[static_cast<std::size_t>(256 + extra)] = static_cast<int16_t>(b);
            ++extra;
        }
    }
    return inv;
}

inline bool decode_utf8_codepoints(std::string_view bytes, std::vector<uint32_t>* cps_out) {
    cps_out->clear();
    std::size_t i = 0;
    const std::size_t n = bytes.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(bytes[i]);
        if (b0 < 0x80U) {
            cps_out->push_back(b0);
            ++i;
        } else if ((b0 & 0xE0U) == 0xC0U) {
            if (i + 1 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
            if ((b1 & 0xC0U) != 0x80U) return false;
            const uint32_t cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            if (cp < 0x80U) return false;
            cps_out->push_back(cp);
            i += 2;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(bytes[i + 2]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return false;
            const uint32_t cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) return false;
            cps_out->push_back(cp);
            i += 3;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(bytes[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(bytes[i + 3]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                return false;
            }
            const uint32_t cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) |
                                ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            if (cp < 0x10000U || cp > 0x10FFFFU) return false;
            cps_out->push_back(cp);
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline bool is_cjk_cp(uint32_t cp) noexcept {
    return (cp >= 0x4E00U && cp <= 0x9FFFU) ||
           (cp >= 0x3400U && cp <= 0x4DBFU) ||
           (cp >= 0x3000U && cp <= 0x303FU) ||
           (cp >= 0xFF00U && cp <= 0xFFEFU);
}

inline bool is_math_or_greek_cp(uint32_t cp) noexcept {
    return (cp >= 0x2000U && cp <= 0x2BFFU) || (cp >= 0x0370U && cp <= 0x03FFU);
}

inline bool build_draft_vocab_65k(const gguf::GgufReader& shard1,
                                  const int32_t* token_types,
                                  std::vector<uint32_t>* out_65k,
                                  std::string* err_out = nullptr) {
    const auto& g_tokens = shard1.tokens();
    const uint32_t n_vocab = static_cast<uint32_t>(g_tokens.size());
    if (n_vocab < kDraftVocab65KSize) {
        if (err_out) *err_out = "Vocabulary smaller than 65,536";
        return false;
    }

    const gguf::TensorInfo* out_w = shard1.find_tensor("output.weight");
    if (out_w == nullptr || out_w->type != GgmlType::kQ8_0 || out_w->ne[1] != n_vocab) {
        if (err_out) *err_out = "Missing or unexpected output.weight for draft_vocab_65k";
        return false;
    }
    const uint8_t* out_w_base = shard1.tensor_ptr(*out_w);
    const uint64_t blocks_per_row = out_w->ne[0] / kQ8BlockSize;
    const uint64_t row_bytes = blocks_per_row * sizeof(RawBlockQ8_0);

    std::vector<float> row_rms(n_vocab, 0.0f);
    for (uint32_t tid = 0; tid < n_vocab; ++tid) {
        const auto* blks = reinterpret_cast<const RawBlockQ8_0*>(out_w_base + tid * row_bytes);
        double s2 = 0.0;
        for (uint64_t b = 0; b < blocks_per_row; ++b) {
            const double d = static_cast<double>(blks[b].d.to_f32());
            s2 += d * d;
        }
        row_rms[tid] = static_cast<float>(std::sqrt(s2 / static_cast<double>(blocks_per_row)));
    }

    const auto u2b = make_gpt2_unicode_to_byte();
    std::vector<uint8_t> selected(n_vocab, 0);
    uint32_t selected_count = 0;
    auto mark = [&](uint32_t tid) {
        if (tid < n_vocab && selected[tid] == 0) {
            selected[tid] = 1;
            ++selected_count;
        }
    };

    // 1. Mandatory raw byte tokens [0..255] and all ttype == 3 control/special tokens
    for (uint32_t tid = 0; tid < 256 && tid < n_vocab; ++tid) {
        mark(tid);
    }
    for (uint32_t tid = 0; tid < n_vocab; ++tid) {
        if (token_types != nullptr && token_types[tid] == 3) {
            mark(tid);
        }
    }

    constexpr uint32_t kZhBlockStart = 95724;
    constexpr uint32_t kZhBlockEnd = 148300;
    std::vector<uint32_t> gpt2_cps;
    std::vector<uint32_t> utf8_cps;
    std::string raw_buf;

    std::vector<std::pair<double, uint32_t>> zh_candidates;
    std::vector<std::pair<double, uint32_t>> en_code_candidates;
    zh_candidates.reserve(55000);
    en_code_candidates.reserve(100000);

    for (uint32_t tid = 256; tid < n_vocab; ++tid) {
        if (selected[tid]) continue;
        if (token_types != nullptr && token_types[tid] != 1) continue;

        if (!decode_utf8_codepoints(g_tokens[tid], &gpt2_cps)) continue;
        raw_buf.clear();
        bool ok_map = true;
        for (uint32_t cp : gpt2_cps) {
            if (cp >= u2b.size() || u2b[cp] < 0) {
                ok_map = false;
                break;
            }
            raw_buf.push_back(static_cast<char>(static_cast<uint8_t>(u2b[cp])));
        }
        if (!ok_map) continue;

        if (!decode_utf8_codepoints(raw_buf, &utf8_cps)) {
            // Retain early 2-byte UTF-8 prefix tokens used when splitting rare Unicode/Han chars
            if (tid < 22000 || (tid >= kZhBlockStart && tid < kZhBlockStart + 1000)) {
                mark(tid);
            }
            continue;
        }

        bool has_cjk = false;
        bool other_script = false;
        bool has_code_punct = false;
        bool all_digits = !utf8_cps.empty();
        bool all_upper = false;
        uint32_t alpha_cnt = 0;
        uint32_t upper_internal = 0;
        uint32_t lower_cnt = 0;
        std::size_t idx = 0;
        for (uint32_t cp : utf8_cps) {
            if (cp < 0x80U) {
                const char ch = static_cast<char>(cp);
                if (!(ch >= '0' && ch <= '9') && ch != ' ') all_digits = false;
                if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) {
                    ++alpha_cnt;
                    if (ch >= 'A' && ch <= 'Z') {
                        if (idx > 1 || (idx == 1 && raw_buf[0] != ' ')) ++upper_internal;
                    } else {
                        ++lower_cnt;
                    }
                }
                if (std::string_view("*_`#[]()<>|:-=\n\t/{};+&!").find(ch) != std::string_view::npos) {
                    has_code_punct = true;
                }
            } else if (is_cjk_cp(cp)) {
                has_cjk = true;
                all_digits = false;
            } else if (is_math_or_greek_cp(cp)) {
                all_digits = false;
            } else {
                other_script = true;
                break;
            }
            ++idx;
        }
        if (other_script) continue;
        all_upper = (alpha_cnt > 4 && lower_cnt == 0);

        if (has_cjk) {
            if (utf8_cps.size() == 1 && selected_count + 1 < kDraftVocab65KSize) {
                mark(tid);  // 100% coverage of single-character Han ideographs & CJK punctuation
                continue;
            }
            if (tid < kZhBlockEnd) {
                const double sub_rank = (tid >= kZhBlockStart)
                                            ? static_cast<double>(tid - kZhBlockStart) / 52576.0
                                            : static_cast<double>(tid) / 95724.0;
                const double norm_bonus = static_cast<double>(row_rms[tid]) / 0.00040;
                const double len_bonus = (utf8_cps.size() <= 3) ? 0.12 : 0.0;
                const double score = (1.0 - 0.82 * sub_rank) + 0.25 * norm_bonus + len_bonus;
                zh_candidates.emplace_back(score, tid);
            }
        } else {
            if (tid >= kZhBlockStart && !has_code_punct) continue;
            const double sub_rank = (tid < kZhBlockStart)
                                        ? static_cast<double>(tid) / 95724.0
                                        : 0.45 + static_cast<double>(tid - kZhBlockEnd) / 200000.0;
            double penalty = 0.0;
            if (all_digits && utf8_cps.size() >= 4) penalty += 0.55;
            if (all_upper) penalty += 0.30;
            if (upper_internal > 0 && lower_cnt > 0 && utf8_cps.size() > 5) penalty += 0.22;
            const double norm_bonus = static_cast<double>(row_rms[tid]) / 0.00040;
            const double score = (1.0 - 0.80 * sub_rank) + 0.22 * norm_bonus - penalty;
            en_code_candidates.emplace_back(score, tid);
        }
    }

    std::sort(zh_candidates.begin(), zh_candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::sort(en_code_candidates.begin(), en_code_candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Balanced bilingual + code allocation (~27.5K multi-char ZH + ~5.5K single-char ZH = ~33K ZH,
    // plus ~32.5K pure English/Code/Markdown/Math + byte/control tokens = 65,536 total)
    constexpr uint32_t kMultiCharZhQuota = 27500;
    uint32_t zh_added = 0;
    for (const auto& [sc, tid] : zh_candidates) {
        (void)sc;
        if (zh_added >= kMultiCharZhQuota || selected_count >= kDraftVocab65KSize) break;
        mark(tid);
        ++zh_added;
    }
    for (const auto& [sc, tid] : en_code_candidates) {
        (void)sc;
        if (selected_count >= kDraftVocab65KSize) break;
        mark(tid);
    }
    for (const auto& [sc, tid] : zh_candidates) {
        (void)sc;
        if (selected_count >= kDraftVocab65KSize) break;
        mark(tid);
    }
    for (uint32_t tid = 0; tid < n_vocab && selected_count < kDraftVocab65KSize; ++tid) {
        mark(tid);
    }

    out_65k->clear();
    out_65k->reserve(kDraftVocab65KSize);
    for (uint32_t tid = 0; tid < n_vocab; ++tid) {
        if (selected[tid]) {
            out_65k->push_back(tid);
        }
    }
    if (out_65k->size() != kDraftVocab65KSize) {
        if (err_out) *err_out = "Failed to select exact 65,536 draft vocab entries";
        return false;
    }
    return true;
}

}  // namespace xcal::packer
