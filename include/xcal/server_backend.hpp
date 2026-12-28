#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "xcal/config.hpp"
#include "xcal/engine.hpp"
#include "xcal/http_server.hpp"
#include "xcal/mtp_drafter.hpp"
#include "xcal/prefix_cache.hpp"

namespace xcal {

// ============================================================================
// M7.1 Production Server Configuration & InferenceBackend Adapter
//
// Parses both `deploy/excalibur.conf` (shell/INI key=value format) and CLI
// flags (CLI overrides conf file values). Connects:
//   - `Engine` (M3.1/M4.1 40-layer trunk + StateManager + Tokenizer)
//   - `MtpDrafter` (M5.1 optional zero-duplicate blk.40 drafter, MTP on/off)
//   - `PrefixCache` (8-slot RAM LRU + atomic NVMe session hydration)
//   - `HttpServer` (:18080 OpenAI-compatible SSE & JSON server)
// ============================================================================

struct ServerConfig {
    EngineConfig engine{};
    MtpDrafterConfig mtp{};
    PrefixCacheConfig prefix_cache{};
    HttpServerConfig http{};

    bool enable_mtp = true;
    bool hydrate_on_start = true;
    bool persist_on_shutdown = true;
    uint32_t checkpoint_min_new_tokens = 128;  // Capture RAM checkpoint when prompt_n >= threshold
    bool save_checkpoint_after_prefill = true;
    bool save_checkpoint_after_generation = false;
    bool allow_mtp_with_penalties = true;      // M10.3: Native GPU penalty support in GpuSampler/MtpDrafter
    bool answer_room = true;                   // Reference-parity thinking budget (max_tokens/2 when >=512)
    std::string rocm_path = "/opt/rocm/core-10.2";
    std::string profile_key = "excalibur";
    std::string profile_name = "Excalibur · Qwen4-35B-A3B";
    std::string config_file_path;
    bool dry_run_config = false;
    bool show_help = false;

    static ServerConfig make_default() noexcept;
};

// Loads key="value" / key=value settings from `deploy/excalibur.conf`-style file.
// Comments (`# ...`) and blank lines are skipped; quotes and trailing whitespace stripped.
bool load_server_config_file(const std::string& path,
                             ServerConfig* cfg,
                             std::string* err_out = nullptr);

// Parses CLI flags (supports `--config <file>` first, then applies CLI overrides).
bool parse_server_cli_args(int argc,
                           char** argv,
                           ServerConfig* cfg,
                           std::string* err_out = nullptr);

// Formats a concise human-readable configuration dump for `--dry-run-config` and startup logs.
std::string format_server_config_summary(const ServerConfig& cfg);
std::string format_server_cli_usage(const char* argv0);

// Deterministic full-vocabulary sampler supporting greedy (temp == 0) and
// temperature / top_k / top_p / min_p / repeat_penalty / presence_penalty /
// frequency_penalty / seed (SplitMix64 + XorShift64*).
struct RequestSamplerParams {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 0x5843414C53455256ULL;

    bool has_penalties() const noexcept {
        return (repeat_penalty != 1.0f && repeat_penalty > 0.0f) ||
               (presence_penalty != 0.0f) ||
               (frequency_penalty != 0.0f);
    }
};

int32_t sample_token_full_vocab(const float* logits_v,
                                uint32_t vocab_size,
                                const RequestSamplerParams& params,
                                const std::vector<int32_t>& token_history,
                                uint64_t* inout_rng_state);

// Ordered image span metadata tracked on the active GPU multimodal session (M10.4b).
// Covers the full [token_start, token_end) range including <|vision_start|>,
// n_tokens x <|image_pad|>, and <|vision_end|>, plus cumulative rope_pos_delta after the image.
struct MultimodalImageSpanMeta {
    uint32_t token_start = 0;         // Index of <|vision_start|> in full token sequence
    uint32_t pad_start = 0;           // Index of first <|image_pad|> (= token_start + 1)
    uint32_t token_end = 0;           // Exclusive end (= pad_start + n_tokens + 1, past <|vision_end|>)
    uint32_t n_tokens = 0;            // Number of <|image_pad|> tokens (= grid_x * grid_y)
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    std::size_t byte_size = 0;
    uint64_t content_hash = 0;
    int32_t rope_pos_delta_after = 0; // Cumulative rope_pos_delta after this image ends
};

struct SafeMultimodalLcpResult {
    uint32_t lcp = 0;                  // Safe token prefix length [0 .. min(active_n, new_n - 1)]
    uint32_t matched_images = 0;       // Count of retained images strictly before lcp (token_end <= lcp)
    int32_t rope_pos_delta = 0;        // Cumulative rope_pos_delta at lcp
    bool has_vision_prefix = false;    // True iff matched_images > 0
};

// Computes the longest safe multimodal prefix between an active GPU session and a new
// expanded multimodal prompt, strictly matching ordered image spans & content hashes,
// never bisecting any image [token_start, token_end), and leaving >= 1 trailing token.
SafeMultimodalLcpResult compute_safe_multimodal_lcp(
    const std::vector<int32_t>& active_tokens,
    const std::vector<MultimodalImageSpanMeta>& active_spans,
    const std::vector<int32_t>& new_tokens,
    const std::vector<MultimodalImageSpanMeta>& new_spans) noexcept;

struct ExcaliburBackendConfig {
    bool enable_mtp = true;
    uint32_t max_draft_steps = kMaxDraftSteps;
    bool allow_mtp_with_penalties = true;
    uint32_t checkpoint_min_new_tokens = 256;
    bool save_checkpoint_after_prefill = true;
    bool save_checkpoint_after_generation = false;
    bool persist_on_shutdown = true;
    bool log_timings_stderr = true;
    bool answer_room = true;
};

class ExcaliburBackend : public InferenceBackend {
public:
    using Config = ExcaliburBackendConfig;
    // Fixed chunk ceiling for prefill -> MTP h_nextn streaming (1024 x 8192 x 4 B = 32.0 MiB),
    // preventing [prompt_n, 8192] host RAM blowup (6.10-16.00 GiB @ 195K-512K) on 96 GB DDR4.
    static constexpr uint32_t kPrefillMtpChunkTokens = 1024U;

    ExcaliburBackend(Engine* engine,
                     MtpDrafter* mtp_drafter,
                     PrefixCache* prefix_cache,
                     const Config& cfg = {});

    bool generate(const ChatGenerationRequest& req,
                  const StreamEmitSink& sink,
                  GenerationTimings* timings_out,
                  std::string* err_out) override;

    bool vision_enabled() const noexcept override;
    bool validate_multimodal_images(const ChatGenerationRequest& req,
                                    int* http_status_out,
                                    std::string* err_out) const override;

    bool flush_session_cache(std::string* info_json_out, std::string* err_out) override;

    // Best-effort atomic NVMe session persistence invoked on SIGINT/SIGTERM teardown.
    bool persist_active_session_on_shutdown(std::string* path_out = nullptr,
                                            std::string* err_out = nullptr);

    void set_mtp_enabled(bool enabled) noexcept { cfg_.enable_mtp = enabled; }
    bool mtp_enabled() const noexcept { return cfg_.enable_mtp; }

    std::size_t active_session_len() const noexcept;

private:
    static constexpr std::size_t kMaxVisionCheckpoints = 8U;

    struct VisionSessionCheckpoint {
        EngineRecurrentCheckpoint eng_ckpt{};
        std::vector<float> last_h_nextn;      // [8192] trunk h_nextn at seq_len - 1 (32 KiB)
        std::vector<fp16_t> mtp_idx_tail;     // [tail_cnt * 128] FP16 (<= 768 B)
        std::vector<int32_t> mtp_idx_pos4d;   // [tail_cnt * 4] int32 (<= 48 B)
        bool mtp_kv_synced = false;
    };

    bool run_multimodal_plan_with_mtp(const MultimodalPromptPlan& plan,
                                      bool feed_mtp,
                                      std::vector<float>* carry_prev_h_nextn,
                                      DecodeOutputs* out_last,
                                      bool* out_mtp_synced,
                                      std::string* err_out);

    bool run_prefill_multimodal(const ChatGenerationRequest& req,
                                bool want_mtp,
                                DecodeOutputs* out_last,
                                std::vector<int32_t>* out_full_prompt_tokens,
                                uint32_t* out_cache_n,
                                uint32_t* out_prompt_n,
                                double* out_prompt_ms,
                                bool* out_mtp_kv_synced,
                                std::string* err_out);

    bool run_prefill_with_prefix_cache(const std::vector<int32_t>& prompt_tokens,
                                       bool need_all_nextn,
                                       DecodeOutputs* out_last,
                                       std::vector<float>* out_all_nextn,
                                       uint32_t* out_cache_n,
                                       uint32_t* out_prompt_n,
                                       double* out_prompt_ms,
                                       bool* out_mtp_kv_synced,
                                       std::string* err_out);

    bool run_decode_no_mtp(const RequestSamplerParams& sp,
                           const std::vector<int32_t>& prompt_tokens,
                           const float* first_logits_d,
                           int32_t max_tokens,
                           bool initial_in_thinking,
                           const StreamEmitSink& sink,
                           std::vector<int32_t>* all_tokens,
                           uint64_t* rng_state,
                           GenerationTimings* tm,
                           std::string* err_out);

    bool run_decode_with_mtp(const RequestSamplerParams& sp,
                             const std::vector<int32_t>& prompt_tokens,
                             const float* first_logits_d,
                             const float* first_h_nextn_d,
                             int32_t max_tokens,
                             bool initial_in_thinking,
                             const StreamEmitSink& sink,
                             std::vector<int32_t>* all_tokens,
                             uint64_t* rng_state,
                             GenerationTimings* tm,
                             std::string* err_out);

    bool emit_token(const StreamEmitSink& sink, int32_t tok, bool* stopped_by_sink) noexcept;
    bool copy_logits_d2h(const float* d_logits, std::vector<float>* h_buf, std::string* err_out) const;
    bool copy_h_nextn_d2h(const float* d_h_nextn, std::vector<float>* h_buf, std::string* err_out) const;
    void maybe_capture_checkpoint(uint32_t new_tokens_since_ckpt, bool force_persist, bool pause_bg_until_release = false);
    void clear_vision_session_state() noexcept;
    void capture_vision_checkpoint(bool mtp_kv_synced) noexcept;

    Engine* engine_ = nullptr;
    MtpDrafter* mtp_drafter_ = nullptr;
    PrefixCache* prefix_cache_ = nullptr;
    Config cfg_{};

    mutable std::mutex state_mu_;
    std::vector<int32_t> active_session_tokens_;
    bool active_session_has_vision_ = false;
    std::vector<MultimodalImageSpanMeta> active_session_image_spans_;
    std::vector<VisionSessionCheckpoint> active_vision_checkpoints_;
    std::vector<float> active_last_h_nextn_;  // [8192] h_nextn of active_session_tokens_.back() (32 KiB)
    uint32_t pending_phase2_swaps_ = 0;       // Phase-2 experts overlapped with Decode Step 1
    std::vector<float> h_logits_scratch_;
    std::vector<float> h_anchor_h_nextn_;
    std::vector<float> h_prefill_nextn_scratch_;
    uint64_t req_rng_counter_ = 0;
};

}  // namespace xcal
