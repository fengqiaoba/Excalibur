#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "xcal/tokenizer.hpp"

namespace xcal {

// ============================================================================
// 1. Self-Contained Heap-Safe Fast JSON DOM & Serializer (`xcal::JsonValue`)
//    Handles multi-MB (290K-512K token) UTF-8 prompts, escaped `\uXXXX`
//    surrogate pairs, and bounded nesting depth without stack overflow.
// ============================================================================

struct JsonValue {
    enum class Kind : uint8_t {
        kNull = 0,
        kBool = 1,
        kNumber = 2,
        kString = 3,
        kArray = 4,
        kObject = 5,
    };

    Kind kind = Kind::kNull;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::string> obj_keys;
    std::vector<JsonValue> obj_vals;

    static JsonValue make_null() noexcept;
    static JsonValue make_bool(bool b) noexcept;
    static JsonValue make_int(int64_t x) noexcept;
    static JsonValue make_number(double x) noexcept;
    static JsonValue make_string(std::string s);
    static JsonValue make_array() noexcept;
    static JsonValue make_object() noexcept;

    bool is_null() const noexcept { return kind == Kind::kNull; }
    bool is_bool() const noexcept { return kind == Kind::kBool; }
    bool is_number() const noexcept { return kind == Kind::kNumber; }
    bool is_string() const noexcept { return kind == Kind::kString; }
    bool is_array() const noexcept { return kind == Kind::kArray; }
    bool is_object() const noexcept { return kind == Kind::kObject; }

    const JsonValue* find(std::string_view key) const noexcept;
    JsonValue* find(std::string_view key) noexcept;
    void set(std::string key, JsonValue val);

    std::string get_string(std::string_view key, std::string_view def = "") const;
    bool get_bool(std::string_view key, bool def = false) const noexcept;
    int64_t get_int(std::string_view key, int64_t def = 0) const noexcept;
    double get_number(std::string_view key, double def = 0.0) const noexcept;
};

inline JsonValue JsonValue::make_null() noexcept { return JsonValue{}; }
inline JsonValue JsonValue::make_bool(bool b) noexcept {
    JsonValue v{};
    v.kind = Kind::kBool;
    v.bool_val = b;
    return v;
}
inline JsonValue JsonValue::make_int(int64_t x) noexcept {
    JsonValue v{};
    v.kind = Kind::kNumber;
    v.int_val = x;
    v.num_val = static_cast<double>(x);
    v.is_int = true;
    return v;
}
inline JsonValue JsonValue::make_number(double x) noexcept {
    JsonValue v{};
    v.kind = Kind::kNumber;
    v.num_val = x;
    v.int_val = (std::isfinite(x) && x >= -9223372036854775808.0 && x < 9223372036854775808.0)
                    ? static_cast<int64_t>(x)
                    : 0;
    v.is_int = false;
    return v;
}
inline JsonValue JsonValue::make_string(std::string s) {
    JsonValue v{};
    v.kind = Kind::kString;
    v.str_val = std::move(s);
    return v;
}
inline JsonValue JsonValue::make_array() noexcept {
    JsonValue v{};
    v.kind = Kind::kArray;
    return v;
}
inline JsonValue JsonValue::make_object() noexcept {
    JsonValue v{};
    v.kind = Kind::kObject;
    return v;
}

bool parse_json(std::string_view input,
                JsonValue* out,
                std::string* err_out = nullptr,
                uint32_t max_depth = 128);
std::string serialize_json(const JsonValue& val);
void json_escape_append(std::string* out, std::string_view raw);

// ============================================================================
// 2. Streaming `<think>`, `<tool_call>`, and `stop` State Machine
// ============================================================================

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // Guaranteed valid JSON object string "{...}"
};

// Parses a single `<tool_call>...</tool_call>` inner body supporting both Qwen4 XML
// (`<function=name><parameter=k>v</parameter></function>`) and JSON (`{"name":...}`).
bool parse_qwen_tool_call_body(std::string_view body,
                               ParsedToolCall* out_call,
                               uint32_t call_idx,
                               uint64_t req_seq = 0U);

class ChatOutputStreamMachine {
public:
    using DeltaCallback = std::function<bool(std::string_view reasoning_delta,
                                             std::string_view content_delta,
                                             const ParsedToolCall* completed_tool_call)>;

    void reset(bool initial_in_thinking,
               std::vector<std::string> stop_sequences = {},
               DeltaCallback on_delta = nullptr,
               uint64_t req_seq = 0U);

    // Feeds a UTF-8 text piece; returns false when generation should stop (stop string or client abort).
    bool push_text(std::string_view piece);

    // Feeds a generated token ID via `Tokenizer` + `StreamingDetokenizer` (handling Qwen4
    // control tokens 248068/248069/248058/248059 & EOG tokens directly).
    bool push_token(int32_t token_id,
                    const Tokenizer* tok,
                    StreamingDetokenizer* detok,
                    const std::vector<int32_t>& stop_token_ids = {});

    // Flushes any remaining held-back prefix bytes at end of generation.
    bool finish();

    const std::string& accumulated_reasoning() const noexcept { return full_reasoning_; }
    const std::string& accumulated_content() const noexcept { return full_content_; }
    const std::vector<ParsedToolCall>& tool_calls() const noexcept { return tool_calls_; }
    bool stopped_by_sequence() const noexcept { return stopped_by_seq_; }
    bool stopped_by_eog() const noexcept { return stopped_by_eog_; }
    bool client_aborted() const noexcept { return client_aborted_; }

private:
    enum class Mode : uint8_t {
        kThinking = 0,
        kPostThinkTrim = 1,
        kContent = 2,
        kToolCall = 3,
    };

    bool emit_reasoning(std::string_view sv);
    bool emit_content(std::string_view sv);
    bool emit_tool_call(const ParsedToolCall& tc);
    bool process_buffer(bool final_flush);

    Mode mode_ = Mode::kContent;
    bool fresh_thinking_start_ = false;
    bool stopped_by_seq_ = false;
    bool stopped_by_eog_ = false;
    bool client_aborted_ = false;
    uint64_t req_seq_ = 0U;

    std::vector<std::string> stop_seqs_;
    DeltaCallback on_delta_;

    std::string buf_;
    std::string full_reasoning_;
    std::string full_content_;
    std::vector<ParsedToolCall> tool_calls_;
};

// ============================================================================
// 3. Abstract InferenceBackend & Production POSIX HTTP/1.1 + SSE Server (:18080)
// ============================================================================

inline constexpr uint32_t kHttpMaxImagesPerRequest = 8U;
inline constexpr std::size_t kHttpMaxSingleImageBytes = 16ULL * 1024ULL * 1024ULL;

struct ChatImageInput {
    std::string mime_type;         // Normalized lowercase: image/png, image/jpeg, image/webp
    std::vector<uint8_t> bytes;    // Decoded raw PNG/JPEG/WebP payload (<= 16 MiB)
    uint64_t content_hash = 0;     // FNV-1a 64-bit digest for active-session prefix reuse
};

struct ChatGenerationRequest {
    std::string request_id;
    std::string model;
    std::vector<ChatMessage> messages;
    ChatTemplateOptions template_opts;
    std::string resolved_reasoning_effort;  // "off", "low", "high", "xhigh"
    std::vector<int32_t> prompt_tokens;     // Populated if Tokenizer is attached to HttpServer (text-only)
    std::vector<ChatImageInput> images;     // Decoded OpenAI image_url payloads (empty for text-only)
    std::vector<std::vector<int32_t>> multimodal_text_chunks;  // size == multimodal_image_order.size() + 1
    std::vector<uint32_t> multimodal_image_order;              // indexes into `images`

    int32_t max_tokens = 4096;
    double temperature = 0.0;
    double top_p = 1.0;
    int32_t top_k = 0;
    double min_p = 0.0;
    double repeat_penalty = 1.0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    std::optional<int64_t> seed;

    std::vector<std::string> stop_sequences;
    std::vector<int32_t> stop_token_ids;
    bool stream = false;
    bool include_usage = true;
};

struct GenerationTimings {
    uint32_t prompt_tokens_total = 0;   // prompt_n + cache_n (reported in usage.prompt_tokens)
    uint32_t cache_n = 0;               // Reused prefix tokens (timings.cache_n & cached_tokens)
    uint32_t prompt_n = 0;              // Newly evaluated prompt tokens (timings.prompt_n)
    double prompt_ms = 0.0;
    uint32_t predicted_n = 0;           // Generated completion tokens
    double predicted_ms = 0.0;
    uint32_t draft_n = 0;               // MTP drafted tokens
    uint32_t draft_n_accepted = 0;      // MTP accepted draft tokens
    bool hit_max_tokens = false;        // True if generation stopped solely due to max_tokens

    double prompt_per_second() const noexcept {
        return (prompt_ms > 0.0) ? (static_cast<double>(prompt_n) * 1000.0 / prompt_ms) : 0.0;
    }
    double predicted_per_second() const noexcept {
        return (predicted_ms > 0.0) ? (static_cast<double>(predicted_n) * 1000.0 / predicted_ms)
                                    : 0.0;
    }
};

// Formats a single-line telemetry summary matching qwen4_ab_r2.py / stress_dilution_cache.py regexes
std::string format_generation_log_line(const GenerationTimings& tm);

struct StreamEmitSink {
    // Emit a raw token ID (requires Tokenizer attached to HttpServer) or UTF-8 text piece.
    // Returns false if stop sequence / EOG hit or HTTP client disconnected.
    std::function<bool(int32_t token_id)> on_token_id;
    std::function<bool(std::string_view utf8_piece)> on_text_piece;
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;

    // Runs synchronous prefill + token-by-token generation for `req`, streaming via `sink`,
    // and fills `timings_out`. Returns false with `err_out` only on internal/engine error.
    virtual bool generate(const ChatGenerationRequest& req,
                          const StreamEmitSink& sink,
                          GenerationTimings* timings_out,
                          std::string* err_out) = 0;

    // Optional vision capability & pre-stream image validation hook (called before sending 200/SSE).
    virtual bool vision_enabled() const noexcept { return false; }

    virtual bool validate_multimodal_images(const ChatGenerationRequest& req,
                                            int* http_status_out,
                                            std::string* err_out) const {
        if (req.images.empty()) {
            return true;
        }
        if (http_status_out != nullptr) {
            *http_status_out = 400;
        }
        if (err_out != nullptr) {
            *err_out = "Vision is disabled on this server (start with --mmproj <path> --vision dynamic)";
        }
        return false;
    }

    // Optional hook for explicit NVMe session flush / cache telemetry (`POST /cache/flush`).
    virtual bool flush_session_cache(std::string* info_json_out, std::string* err_out) {
        (void)err_out;
        if (info_json_out != nullptr) {
            *info_json_out = "{\"flushed\":true}";
        }
        return true;
    }
};

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 18080;  // Set 0 for ephemeral OS-assigned port in tests
    std::string model_id = "qwen4-35b-a3b-ud-q8_k_xl";
    std::string owned_by = "excalibur";
    std::string api_key;    // Optional Bearer / x-api-key check (empty = allow local gateway)
    uint32_t n_ctx = kTargetMaxContext;
    std::size_t max_body_bytes = 64ULL * 1024 * 1024;  // 64 MiB (handles >512K JSON prompts)
    uint32_t socket_timeout_sec = 900;
    uint32_t max_concurrent_connections = 32;
    bool log_requests_stderr = false;
};

class HttpServer {
public:
    HttpServer() = default;
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start(const HttpServerConfig& cfg,
               InferenceBackend* backend,
               const Tokenizer* tokenizer = nullptr,
               bool initial_ready = true,
               std::string* err_out = nullptr);

    void stop() noexcept;

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const noexcept { return bound_port_; }

    void set_ready(bool ready) noexcept { ready_.store(ready, std::memory_order_release); }
    bool is_ready() const noexcept { return ready_.load(std::memory_order_acquire); }
    bool is_busy() const noexcept { return busy_.load(std::memory_order_acquire); }
    uint32_t in_flight() const noexcept { return in_flight_.load(std::memory_order_acquire); }
    uint64_t completed_requests() const noexcept {
        return completed_reqs_.load(std::memory_order_relaxed);
    }

private:
    struct ConnWorker {
        int fd = -1;
        std::atomic<bool> finished{false};
        std::thread th;
    };

    void accept_loop();
    void reap_finished_workers() noexcept;
    void handle_connection_entry(ConnWorker* worker);
    void handle_connection(int client_fd);

    HttpServerConfig cfg_{};
    InferenceBackend* backend_ = nullptr;
    const Tokenizer* tokenizer_ = nullptr;

    std::atomic<int> listen_fd_{-1};
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<bool> ready_{false};
    std::atomic<bool> busy_{false};
    std::atomic<uint32_t> in_flight_{0};
    std::atomic<uint64_t> req_seq_{0};
    std::atomic<uint64_t> completed_reqs_{0};

    std::mutex infer_mu_;
    std::thread accept_thread_;
    std::mutex conn_threads_mu_;
    std::vector<std::unique_ptr<ConnWorker>> conn_workers_;
};

}  // namespace xcal
