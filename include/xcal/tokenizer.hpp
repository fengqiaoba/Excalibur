#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/pack_format.hpp"

namespace xcal {

// ============================================================================
// Zero-Dependency Qwen4 (qwen4 / Qwen3.5 Pre-Tokenizer + Tiktoken Byte-Level BPE)
// - Reads 248,320 tokens, types, 247,587 merge ranks, and Jinja ChatML metadata
//   directly from `PackLoader` (`vocab.xcal`).
// - Exact parity with `llama.cpp` (`/data/Avalon-latest`) `LLAMA_VOCAB_PRE_TYPE_QWEN35`
//   + `ignore_merges = true` + GPT-2 byte-to-unicode BPE priority queue.
// - Streaming UTF-8 safe detokenizer (`StreamingDetokenizer`) for multi-token CJK/emoji.
// - Native Qwen4 ChatML formatter (`apply_chat_template` & anti-injection `encode_chat`)
//   supporting `system`/`developer`/`user`/`assistant`/`tool`, `<think>`/`</think>`,
//   `enable_thinking`, `reasoning_effort` (`xhigh`/`high`/`low`/`off`), and `<tool_call>`.
// ============================================================================

inline constexpr int32_t kTokenNull = -1;
inline constexpr int32_t kQwen4EndOfTextId = 248044;     // <|endoftext|> (PLE reset & pad)
inline constexpr int32_t kQwen4ImStartId = 248045;       // <|im_start|>
inline constexpr int32_t kQwen4ImEndId = 248046;         // <|im_end|> (primary EOS)
inline constexpr int32_t kQwen4ToolCallStartId = 248058; // <tool_call>
inline constexpr int32_t kQwen4ToolCallEndId = 248059;   // </tool_call>
inline constexpr int32_t kQwen4ToolRespStartId = 248066; // <tool_response>
inline constexpr int32_t kQwen4ToolRespEndId = 248067;   // </tool_response>
inline constexpr int32_t kQwen4ThinkStartId = 248068;    // <think>
inline constexpr int32_t kQwen4ThinkEndId = 248069;      // </think>

enum class TokenType : int32_t {
    kUndefined = 0,
    kNormal = 1,
    kUnknown = 2,
    kControl = 3,
    kUserDefined = 4,
    kUnused = 5,
    kByte = 6,
};

struct ToolCallParam {
    std::string name;
    std::string value;       // Raw string or JSON-serialized literal
    bool is_json_literal = false;
};

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::vector<ToolCallParam> arguments;
};

struct ChatContentPart {
    bool is_image = false;
    std::string text;
    uint32_t image_index = 0;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // Optional `<think>...</think>` reasoning for assistant
    std::string tool_call_id;       // Optional tool call ID for role == "tool"
    std::vector<ToolCallSpec> tool_calls;
    std::vector<ChatContentPart> content_parts{};  // Optional multimodal interleaving (user/system)
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking = std::nullopt;  // nullopt -> defaults to effort="high"
    std::string reasoning_effort;                        // "", "xhigh", "high", "low", "off"
    bool preserve_thinking = true;
    std::vector<std::string> tools_json;                 // Optional JSON schemas for `# Tools`
};

class Tokenizer;

// Incremental UTF-8 safe streaming detokenizer: holds 1..3 trailing incomplete UTF-8
// lead/continuation bytes across token boundaries so multi-token emojis/CJK never emit
// corrupted partial sequences mid-stream.
class StreamingDetokenizer {
public:
    StreamingDetokenizer() = default;
    explicit StreamingDetokenizer(const Tokenizer* tok, bool skip_special_tokens = true) noexcept
        : tok_(tok), skip_special_(skip_special_tokens) {}

    void reset(const Tokenizer* tok = nullptr, bool skip_special_tokens = true) noexcept {
        if (tok != nullptr) {
            tok_ = tok;
        }
        skip_special_ = skip_special_tokens;
        pending_.clear();
    }

    // Appends raw bytes for `token_id` and returns any newly completed valid UTF-8 prefix.
    std::string push(int32_t token_id);

    // Flushes any remaining incomplete bytes at end-of-stream.
    std::string flush();

    bool has_pending_bytes() const noexcept { return !pending_.empty(); }

private:
    const Tokenizer* tok_ = nullptr;
    bool skip_special_ = true;
    std::string pending_;
};

class Tokenizer {
public:
    Tokenizer() = default;
    ~Tokenizer() = default;

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;

    bool init(const PackLoader& pack, std::string* err_out = nullptr);
    bool is_initialized() const noexcept { return initialized_; }

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t merges_count() const noexcept { return merges_count_; }

    int32_t eos_token_id() const noexcept { return eos_token_id_; }
    int32_t eot_token_id() const noexcept { return ple_eos_token_id_; }  // 248044 <|endoftext|>
    int32_t pad_token_id() const noexcept { return pad_token_id_; }
    int32_t im_start_id() const noexcept { return im_start_id_; }
    int32_t im_end_id() const noexcept { return im_end_id_; }
    int32_t think_start_id() const noexcept { return think_start_id_; }
    int32_t think_end_id() const noexcept { return think_end_id_; }
    int32_t tool_call_start_id() const noexcept { return tool_call_start_id_; }
    int32_t tool_call_end_id() const noexcept { return tool_call_end_id_; }

    bool is_special_token(int32_t token_id) const noexcept;
    bool is_eog_token(int32_t token_id) const noexcept;
    TokenType token_type(int32_t token_id) const noexcept;

    // Exact piece lookup: for normal BPE tokens returns decoded raw bytes; for control
    // tokens returns literal text (e.g. "<|im_end|>") when `include_special == true`, else "".
    std::string_view token_raw_piece(int32_t token_id, bool include_special = true) const noexcept;
    int32_t special_token_to_id(std::string_view literal) const noexcept;

    // Tokenizes `text` into Qwen4 token IDs matching `llama_tokenize(vocab, ..., add_special, parse_special)`.
    std::vector<int32_t> encode(std::string_view text,
                                bool add_special = false,
                                bool parse_special = false) const;

    // Decodes a sequence of token IDs back into raw UTF-8 text.
    std::string decode(std::span<const int32_t> tokens,
                       bool skip_special_tokens = false) const;

    StreamingDetokenizer make_stream_decoder(bool skip_special_tokens = true) const noexcept {
        return StreamingDetokenizer(this, skip_special_tokens);
    }

    // Formats messages using the exact Qwen4 ChatML template (`vocab.xcal` `chat_template`).
    bool apply_chat_template(std::span<const ChatMessage> messages,
                             std::string* out_formatted,
                             const ChatTemplateOptions& opts = {},
                             std::string* err_out = nullptr) const;

    // Anti-injection direct ChatML tokenization: control tags emit exact control token IDs
    // while message/tool content is encoded with `parse_special = false` (matching Qwen4 HF spec).
    bool encode_chat(std::span<const ChatMessage> messages,
                     std::vector<int32_t>* out_tokens,
                     const ChatTemplateOptions& opts = {},
                     std::string* err_out = nullptr) const;

    // Anti-injection multimodal Qwen4 ChatML encoder: splits token output into
    // `out_text_chunks` (`size == out_image_indices.size() + 1`) cleanly at
    // `ChatContentPart::is_image` boundaries without using string sentinels.
    bool encode_chat_multimodal(std::span<const ChatMessage> messages,
                                std::vector<std::vector<int32_t>>* out_text_chunks,
                                std::vector<uint32_t>* out_image_indices,
                                const ChatTemplateOptions& opts = {},
                                std::string* err_out = nullptr) const;

private:
    struct TokHashEntry {
        uint32_t str_off = 0;
        uint32_t str_len = 0;
        int32_t token_id = kTokenNull;
    };

    struct MergeHashEntry {
        uint32_t merge_off = 0;
        uint16_t left_len = 0;
        uint16_t right_len = 0;
        int32_t rank = -1;
    };

    struct SpecialTokenEntry {
        std::string text;
        int32_t token_id = kTokenNull;
    };

    int32_t lookup_gpt2_token(std::string_view gpt2_piece) const noexcept;
    int32_t lookup_merge_rank(std::string_view left_gpt2,
                              std::string_view right_gpt2) const noexcept;
    void encode_raw_segment(std::string_view segment, std::vector<int32_t>* out) const;
    void encode_bpe_word_gpt2(std::string_view word_gpt2, std::vector<int32_t>* out) const;

    bool initialized_ = false;
    uint32_t vocab_size_ = 0;
    uint32_t merges_count_ = 0;
    bool add_bos_ = false;
    bool add_eos_ = false;
    bool ignore_merges_ = true;  // Qwen4 Tiktoken fast-path rule (llama.cpp 74e7f4465)

    int32_t eos_token_id_ = kQwen4ImEndId;
    int32_t ple_eos_token_id_ = kQwen4EndOfTextId;
    int32_t pad_token_id_ = kQwen4EndOfTextId;
    int32_t im_start_id_ = kQwen4ImStartId;
    int32_t im_end_id_ = kQwen4ImEndId;
    int32_t think_start_id_ = kQwen4ThinkStartId;
    int32_t think_end_id_ = kQwen4ThinkEndId;
    int32_t tool_call_start_id_ = kQwen4ToolCallStartId;
    int32_t tool_call_end_id_ = kQwen4ToolCallEndId;

    std::array<std::string, 256> byte_to_gpt2_{};
    std::array<int32_t, 256> single_byte_token_id_{};

    // Self-contained flat buffers so Tokenizer remains valid even if PackLoader is closed
    std::string gpt2_tok_blob_;
    std::vector<uint32_t> gpt2_tok_offsets_;
    std::vector<int32_t> token_types_;

    std::string raw_piece_blob_;
    std::vector<uint32_t> raw_piece_offsets_;

    std::string merge_blob_;
    std::vector<TokHashEntry> tok_ht_;
    uint32_t tok_ht_mask_ = 0;

    std::vector<MergeHashEntry> merge_ht_;
    uint32_t merge_ht_mask_ = 0;

    // Sorted by descending byte length so longest special token wins on prefix overlap
    std::vector<SpecialTokenEntry> special_tokens_;
};

}  // namespace xcal
