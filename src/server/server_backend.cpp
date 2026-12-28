#include "xcal/server_backend.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace xcal {

namespace {

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

std::string trim_copy(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

std::string strip_quotes(std::string s) {
    if (s.size() >= 2U) {
        const char f = s.front();
        const char b = s.back();
        if ((f == '"' && b == '"') || (f == '\'' && b == '\'')) {
            return s.substr(1U, s.size() - 2U);
        }
    }
    return s;
}

std::string env_or(const char* name, std::string fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : std::move(fallback);
}

std::string to_lower_copy(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool parse_bool_str(std::string_view sv, bool* out) noexcept {
    const std::string low = to_lower_copy(trim_copy(sv));
    if (low == "1" || low == "true" || low == "yes" || low == "on") {
        *out = true;
        return true;
    }
    if (low == "0" || low == "false" || low == "no" || low == "off") {
        *out = false;
        return true;
    }
    return false;
}

bool parse_u32_str(const std::string& s, uint32_t* out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const unsigned long val = std::strtoul(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || val > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *out = static_cast<uint32_t>(val);
    return true;
}

bool parse_u64_str(const std::string& s, uint64_t* out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(val);
    return true;
}

bool parse_f32_str(const std::string& s, float* out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const float val = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    *out = val;
    return true;
}

bool parse_tier_str(std::string_view sv, ServerConfig* cfg) noexcept {
    const std::string low = to_lower_copy(trim_copy(sv));
    if (low == "32k") {
        cfg->engine.context_tier = ContextTier::kTier32K;
        cfg->engine.custom_max_seq_len = 32768;
        cfg->engine.custom_vram_kv_window = 32768;
        cfg->engine.active_hot_expert_slots = 0;  // auto-fit
        return true;
    }
    if (low == "512k") {
        cfg->engine.context_tier = ContextTier::kTier512K;
        cfg->engine.custom_max_seq_len = kTargetMaxContext;
        cfg->engine.custom_vram_kv_window = 32768;
        return true;
    }
    if (low == "custom") {
        cfg->engine.context_tier = ContextTier::kCustom;
        return true;
    }
    return false;
}

bool parse_kv_precision_str(std::string_view sv, KvPrecision* out) noexcept {
    const std::string low = to_lower_copy(trim_copy(sv));
    if (low == "int8" || low == "q8" || low == "q8_0") {
        *out = KvPrecision::kInt8;
        return true;
    }
    if (low == "fp16" || low == "f16") {
        *out = KvPrecision::kFp16;
        return true;
    }
    return false;
}

bool parse_sched_mode_str(std::string_view sv, SchedMode* out) noexcept {
    const std::string low = to_lower_copy(trim_copy(sv));
    if (low == "sync") {
        *out = SchedMode::kSync;
        return true;
    }
    if (low == "graph" || low == "zero_sync_graph") {
        *out = SchedMode::kZeroSyncGraph;
        return true;
    }
    if (low == "segmented" || low == "zero_sync_segmented") {
        *out = SchedMode::kZeroSyncSegmented;
        return true;
    }
    if (low == "eager" || low == "zero_sync_eager") {
        *out = SchedMode::kZeroSyncEager;
        return true;
    }
    if (low == "auto" || low == "auto_fastest") {
        *out = SchedMode::kAutoFastest;
        return true;
    }
    return false;
}

uint64_t splitmix64_next(uint64_t* state) noexcept {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

double rng_u01(uint64_t* state) noexcept {
    const uint64_t r = splitmix64_next(state);
    return static_cast<double>(r >> 11U) * (1.0 / 9007199254740992.0);
}

bool apply_config_kv(const std::string& raw_key,
                     const std::string& raw_val,
                     ServerConfig* cfg,
                     std::string* err_out) {
    const std::string key = trim_copy(raw_key);
    const std::string val = strip_quotes(trim_copy(raw_val));
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    float f32 = 0.0f;
    bool b = false;

    if (key == "PROFILE_KEY") {
        cfg->profile_key = val;
    } else if (key == "PROFILE_NAME") {
        cfg->profile_name = val;
    } else if (key == "MODEL_ID") {
        cfg->http.model_id = val;
    } else if (key == "XCAL_ROCM_PATH") {
        cfg->rocm_path = val;
    } else if (key == "XCAL_HOST") {
        cfg->http.host = val;
    } else if (key == "XCAL_PORT") {
        if (!parse_u32_str(val, &u32) || u32 > 65535U) {
            return set_err(err_out, "Invalid XCAL_PORT: " + val);
        }
        cfg->http.port = static_cast<uint16_t>(u32);
    } else if (key == "XCAL_OWNED_BY") {
        cfg->http.owned_by = val;
    } else if (key == "XCAL_API_KEY") {
        cfg->http.api_key = val;
    } else if (key == "XCAL_PACK_DIR") {
        cfg->engine.pack_dir = val;
    } else if (key == "XCAL_EXPERT_PROFILE") {
        cfg->engine.expert_profile_path = val;
    } else if (key == "XCAL_SESSION_CACHE_DIR") {
        cfg->prefix_cache.nvme_hydration_dir = val;
    } else if (key == "XCAL_CONTEXT_TIER") {
        if (!parse_tier_str(val, cfg)) {
            return set_err(err_out, "Invalid XCAL_CONTEXT_TIER: " + val);
        }
        cfg->http.n_ctx = cfg->engine.custom_max_seq_len;
        cfg->mtp.max_seq_len = cfg->engine.custom_max_seq_len;
        cfg->mtp.vram_kv_window = cfg->engine.custom_vram_kv_window;
    } else if (key == "XCAL_MAX_SEQ_LEN") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_MAX_SEQ_LEN: " + val);
        }
        cfg->engine.custom_max_seq_len = u32;
        cfg->http.n_ctx = u32;
        cfg->mtp.max_seq_len = u32;
    } else if (key == "XCAL_KV_CACHE" || key == "XCAL_KV_PRECISION") {
        KvPrecision kp = KvPrecision::kInt8;
        if (!parse_kv_precision_str(val, &kp)) {
            return set_err(err_out, "Invalid XCAL_KV_CACHE (expected int8|fp16): " + val);
        }
        cfg->engine.kv_precision = kp;
        cfg->mtp.kv_precision = kp;
    } else if (key == "XCAL_VRAM_KV_WINDOW") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_VRAM_KV_WINDOW: " + val);
        }
        cfg->engine.custom_vram_kv_window = u32;
        cfg->mtp.vram_kv_window = u32;
    } else if (key == "XCAL_VRAM_EXPERT_SLOTS") {
        if (!parse_u32_str(val, &u32)) {
            return set_err(err_out, "Invalid XCAL_VRAM_EXPERT_SLOTS: " + val);
        }
        cfg->engine.active_hot_expert_slots = u32;
    } else if (key == "XCAL_PREFIX_CACHE_SLOTS") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_PREFIX_CACHE_SLOTS: " + val);
        }
        cfg->prefix_cache.max_ram_slots = u32;
    } else if (key == "XCAL_MAX_RAM_CACHE_GB") {
        if (!parse_u64_str(val, &u64) || u64 == 0U) {
            return set_err(err_out, "Invalid XCAL_MAX_RAM_CACHE_GB: " + val);
        }
        cfg->prefix_cache.max_ram_bytes = static_cast<std::size_t>(u64) * 1024ULL * 1024ULL * 1024ULL;
    } else if (key == "XCAL_STORE_HOST_KV_IN_RAM") {
        if (!parse_bool_str(val, &b)) {
            return set_err(err_out, "Invalid XCAL_STORE_HOST_KV_IN_RAM: " + val);
        }
        cfg->prefix_cache.store_host_kv_in_ram = b;
    } else if (key == "XCAL_MAX_NVME_SESSIONS") {
        if (!parse_u32_str(val, &u32)) {
            return set_err(err_out, "Invalid XCAL_MAX_NVME_SESSIONS: " + val);
        }
        cfg->prefix_cache.max_nvme_sessions = u32;
    } else if (key == "XCAL_MAX_NVME_CACHE_GB" || key == "XCAL_MAX_NVME_GB") {
        if (!parse_u64_str(val, &u64)) {
            return set_err(err_out, "Invalid " + key + ": " + val);
        }
        cfg->prefix_cache.max_nvme_bytes = static_cast<std::size_t>(u64) * 1024ULL * 1024ULL * 1024ULL;
    } else if (key == "XCAL_AUTO_PERSIST_MIN_TOKENS") {
        if (!parse_u32_str(val, &u32)) {
            return set_err(err_out, "Invalid XCAL_AUTO_PERSIST_MIN_TOKENS: " + val);
        }
        cfg->prefix_cache.auto_persist_min_tokens = u32;
        cfg->prefix_cache.auto_persist_long_checkpoints = (u32 > 0U);
    } else if (key == "XCAL_IO_THREADS") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_IO_THREADS: " + val);
        }
        cfg->prefix_cache.io_threads = u32;
    } else if (key == "XCAL_SCHED_MODE") {
        if (!parse_sched_mode_str(val, &cfg->engine.sched_mode)) {
            return set_err(err_out, "Invalid XCAL_SCHED_MODE: " + val);
        }
    } else if (key == "XCAL_ONLINE_LFU") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_ONLINE_LFU: " + val);
        cfg->engine.enable_online_lfu = b;
    } else if (key == "XCAL_LOAD_HUGEPAGE_ARENA") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_LOAD_HUGEPAGE_ARENA: " + val);
        cfg->engine.load_hugepage_trunk_arena = b;
    } else if (key == "XCAL_STRICT_HUGETLB") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_STRICT_HUGETLB: " + val);
        cfg->engine.strict_2m_hugetlb = b;
    } else if (key == "XCAL_MTP_ENABLE") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_MTP_ENABLE: " + val);
        cfg->enable_mtp = b;
    } else if (key == "XCAL_MTP_DRAFT_STEPS") {
        if (!parse_u32_str(val, &u32) || u32 > kMaxDraftSteps) {
            return set_err(err_out, "Invalid XCAL_MTP_DRAFT_STEPS (0..3): " + val);
        }
        cfg->mtp.max_draft_steps = u32;
    } else if (key == "XCAL_MTP_MIN_P") {
        if (!parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
            return set_err(err_out, "Invalid XCAL_MTP_MIN_P [0..1]: " + val);
        }
        cfg->mtp.draft_min_p_threshold = f32;
    } else if (key == "XCAL_MTP_EXT_PREV_MIN_P") {
        if (!parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
            return set_err(err_out, "Invalid XCAL_MTP_EXT_PREV_MIN_P [0..1]: " + val);
        }
        cfg->mtp.draft_ext_prev_min_p = f32;
    } else if (key == "XCAL_MTP_EXT_MIN_P") {
        if (!parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
            return set_err(err_out, "Invalid XCAL_MTP_EXT_MIN_P [0..1]: " + val);
        }
        cfg->mtp.draft_ext_min_p = f32;
    } else if (key == "XCAL_MTP_GPU_EXPERT_SLOTS") {
        if (!parse_u32_str(val, &u32) || u32 > kNumExperts) {
            return set_err(err_out, "Invalid XCAL_MTP_GPU_EXPERT_SLOTS (0..256): " + val);
        }
        cfg->mtp.num_gpu_expert_slots = u32;
    } else if (key == "XCAL_MTP_VOCAB_65K") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_MTP_VOCAB_65K: " + val);
        cfg->mtp.use_draft_vocab_65k = b;
    } else if (key == "XCAL_MTP_SUFFIX_COPY") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_MTP_SUFFIX_COPY: " + val);
        cfg->mtp.enable_suffix_copy = b;
    } else if (key == "XCAL_ALLOW_MTP_WITH_PENALTIES") {
        if (!parse_bool_str(val, &b)) {
            return set_err(err_out, "Invalid XCAL_ALLOW_MTP_WITH_PENALTIES: " + val);
        }
        cfg->allow_mtp_with_penalties = b;
    } else if (key == "XCAL_CHECKPOINT_MIN_NEW_TOKENS") {
        if (!parse_u32_str(val, &u32)) {
            return set_err(err_out, "Invalid XCAL_CHECKPOINT_MIN_NEW_TOKENS: " + val);
        }
        cfg->checkpoint_min_new_tokens = u32;
    } else if (key == "XCAL_SAVE_CKPT_AFTER_PREFILL") {
        if (!parse_bool_str(val, &b)) {
            return set_err(err_out, "Invalid XCAL_SAVE_CKPT_AFTER_PREFILL: " + val);
        }
        cfg->save_checkpoint_after_prefill = b;
    } else if (key == "XCAL_SAVE_CKPT_AFTER_GEN") {
        if (!parse_bool_str(val, &b)) {
            return set_err(err_out, "Invalid XCAL_SAVE_CKPT_AFTER_GEN: " + val);
        }
        cfg->save_checkpoint_after_generation = b;
    } else if (key == "XCAL_HYDRATE_ON_START") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_HYDRATE_ON_START: " + val);
        cfg->hydrate_on_start = b;
    } else if (key == "XCAL_PERSIST_ON_SHUTDOWN") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_PERSIST_ON_SHUTDOWN: " + val);
        cfg->persist_on_shutdown = b;
    } else if (key == "XCAL_MMPROJ" || key == "XCAL_MMPROJ_PATH" || key == "MMPROJ_PATH") {
        cfg->engine.mmproj_path = val;
    } else if (key == "XCAL_VISION_MODE" || key == "VISION_MODE") {
        VisionMode vm = VisionMode::kDynamic;
        if (!parse_vision_mode_str(val, &vm)) {
            return set_err(err_out, "Invalid VISION_MODE/XCAL_VISION_MODE (expected off|dynamic): " + val);
        }
        cfg->engine.vision_mode = vm;
    } else if (key == "XCAL_LOG_REQUESTS") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_LOG_REQUESTS: " + val);
        cfg->http.log_requests_stderr = b;
    } else if (key == "XCAL_MAX_BODY_MIB") {
        if (!parse_u64_str(val, &u64) || u64 == 0U) {
            return set_err(err_out, "Invalid XCAL_MAX_BODY_MIB: " + val);
        }
        cfg->http.max_body_bytes = static_cast<std::size_t>(u64) * 1024ULL * 1024ULL;
    } else if (key == "XCAL_SOCKET_TIMEOUT_SEC") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_SOCKET_TIMEOUT_SEC: " + val);
        }
        cfg->http.socket_timeout_sec = u32;
    } else if (key == "XCAL_MAX_CONNECTIONS") {
        if (!parse_u32_str(val, &u32) || u32 == 0U) {
            return set_err(err_out, "Invalid XCAL_MAX_CONNECTIONS: " + val);
        }
        cfg->http.max_concurrent_connections = u32;
    }
    // Unknown keys (e.g. SYSTEMD_UNIT, MEM_PROFILE, NR_HUGEPAGES, REQUIRED_FILES)
    // are intentionally ignored so `deploy/excalibur.conf` loads verbatim.
    return true;
}

bool match_history_prefix(const std::vector<int32_t>& history,
                          const std::vector<int32_t>& prompt,
                          uint32_t len) noexcept {
    if (history.size() < len || prompt.size() < len) {
        return false;
    }
    for (uint32_t i = 0; i < len; ++i) {
        if (history[i] != prompt[i]) {
            return false;
        }
    }
    return true;
}

uint64_t resolve_image_content_hash(const ChatImageInput& img) noexcept {
    if (img.content_hash != 0ULL || img.bytes.empty()) {
        return img.content_hash;
    }
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : img.bytes) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace

SafeMultimodalLcpResult compute_safe_multimodal_lcp(
    const std::vector<int32_t>& active_tokens,
    const std::vector<MultimodalImageSpanMeta>& active_spans,
    const std::vector<int32_t>& new_tokens,
    const std::vector<MultimodalImageSpanMeta>& new_spans) noexcept {
    SafeMultimodalLcpResult res{};
    if (active_tokens.empty() || new_tokens.empty()) {
        return res;
    }

    const std::size_t max_cmp = std::min(active_tokens.size(), new_tokens.size());
    std::size_t lcp = 0U;
    while (lcp < max_cmp && active_tokens[lcp] == new_tokens[lcp]) {
        ++lcp;
    }

    // Guarantee at least 1 trailing token remains to compute final logits
    if (lcp >= new_tokens.size()) {
        lcp = new_tokens.size() - 1U;
    }

    // Strictly compare ordered image spans starting before lcp; clamp on any mismatch or bisection
    std::size_t matched = 0U;
    while (lcp > 0U) {
        const bool has_old = (matched < active_spans.size()) && (active_spans[matched].token_start < lcp);
        const bool has_new = (matched < new_spans.size()) && (new_spans[matched].token_start < lcp);
        if (!has_old && !has_new) {
            break;
        }
        if (has_old != has_new) {
            const uint32_t cut = has_old ? active_spans[matched].token_start
                                         : new_spans[matched].token_start;
            lcp = std::min<std::size_t>(lcp, cut);
            break;
        }
        const auto& o = active_spans[matched];
        const auto& n = new_spans[matched];
        const bool same = (o.token_start == n.token_start) &&
                          (o.pad_start == n.pad_start) &&
                          (o.token_end == n.token_end) &&
                          (o.n_tokens == n.n_tokens) &&
                          (o.grid_x == n.grid_x) &&
                          (o.grid_y == n.grid_y) &&
                          (o.byte_size == n.byte_size) &&
                          (o.content_hash == n.content_hash);
        if (!same) {
            const uint32_t cut = std::min(o.token_start, n.token_start);
            lcp = std::min<std::size_t>(lcp, cut);
            break;
        }
        if (lcp < o.token_end) {
            // Never bisect an image [token_start, token_end)
            lcp = o.token_start;
            break;
        }
        ++matched;
    }

    res.lcp = static_cast<uint32_t>(lcp);
    res.matched_images = static_cast<uint32_t>(matched);
    res.has_vision_prefix = (matched > 0U);
    res.rope_pos_delta = (matched > 0U) ? active_spans[matched - 1U].rope_pos_delta_after : 0;
    return res;
}

// ============================================================================
// ServerConfig Defaults, File Loader & CLI Parser
// ============================================================================

ServerConfig ServerConfig::make_default() noexcept {
    ServerConfig cfg{};
    const std::string root_dir = env_or("XCAL_ROOT", ".");
    cfg.engine.pack_dir = env_or("XCAL_PACK_DIR", root_dir + "/packs/qwen4-35b-a3b-q8");
    cfg.engine.expert_profile_path =
        env_or("XCAL_EXPERT_PROFILE", cfg.engine.pack_dir + "/expert-profile-excalibur-40x256.bin");
    cfg.engine.context_tier = ContextTier::kTier512K;
    cfg.engine.kv_precision = KvPrecision::kInt8;  // Default Q8_0 (544 B/tok); --kv fp16 retains lossless mode
    cfg.engine.custom_max_seq_len = kTargetMaxContext;
    cfg.engine.custom_vram_kv_window = 32768;
    cfg.engine.active_hot_expert_slots = 0;  // auto-fit within VRAM headroom
    cfg.engine.sched_mode = SchedMode::kAutoFastest;
    cfg.engine.enable_online_lfu = true;
    cfg.engine.lfu_check_window_steps = 1U;
    cfg.engine.lfu_hysteresis_delta = 128U;
    cfg.engine.lfu_cooldown_steps = 4U;
    cfg.engine.preserve_layer_quotas_online = false;
    cfg.engine.lfu_batch_max_swaps = 20U;
    cfg.engine.lfu_decay_num_256 = 248U;
    cfg.engine.include_mtp_kv_layer = true;
    cfg.engine.vram_safety_margin_bytes = 192ULL * 1024ULL * 1024ULL;
    cfg.engine.extra_vram_reserve_bytes = 64ULL * 1024ULL * 1024ULL;

    cfg.mtp.kv_precision = KvPrecision::kInt8;
    cfg.mtp.vram_safety_margin_bytes = 176ULL * 1024ULL * 1024ULL;
    cfg.mtp.max_draft_steps = kMaxDraftSteps;
    cfg.mtp.use_draft_vocab_65k = true;
    cfg.mtp.enable_suffix_copy = true;
    cfg.mtp.num_gpu_expert_slots = 56U;
    cfg.mtp.draft_min_p_threshold = 0.55f;

    // 96 GB DDR4 baseline: 6 GiB RAM PrefixCache cap; keep >32K host KV on NVMe (30 GiB LRU quota).
    cfg.prefix_cache.max_ram_slots = kDefaultPrefixCacheSlots;
    cfg.prefix_cache.max_ram_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.prefix_cache.max_nvme_bytes = 30ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.prefix_cache.store_host_kv_in_ram = false;
    cfg.prefix_cache.nvme_hydration_dir = env_or("XCAL_SESSION_CACHE_DIR", root_dir + "/cache/sessions");
    cfg.prefix_cache.auto_discover_nvme_on_init = true;
    cfg.prefix_cache.auto_hydrate_nvme_on_miss = true;
    cfg.prefix_cache.auto_persist_long_checkpoints = false;
    cfg.prefix_cache.auto_persist_min_tokens = 32768U;

    cfg.http.host = "127.0.0.1";
    cfg.http.port = 18080;
    cfg.http.model_id = "qwen4-35b-a3b-ud-q8_k_xl";
    cfg.http.owned_by = "excalibur";
    cfg.http.n_ctx = kTargetMaxContext;
    if (const char* env_k = std::getenv("XCAL_API_KEY"); env_k != nullptr && *env_k != '\0') {
        cfg.http.api_key = env_k;
    } else if (const char* env_s = std::getenv("EXCALIBUR_API_KEY"); env_s != nullptr && *env_s != '\0') {
        cfg.http.api_key = env_s;
    }
    return cfg;
}

bool load_server_config_file(const std::string& path,
                             ServerConfig* cfg,
                             std::string* err_out) {
    if (cfg == nullptr || path.empty()) {
        return set_err(err_out, "load_server_config_file: invalid arguments");
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return set_err(err_out, "Failed to open config file: " + path);
    }

    std::string line;
    uint32_t lineno = 0;
    while (std::getline(ifs, line)) {
        ++lineno;
        std::string trimmed = trim_copy(line);
        if (trimmed.empty() || trimmed[0] == '#' || trimmed[0] == ';' || trimmed[0] == '[') {
            continue;
        }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) {
            return set_err(err_out, path + ":" + std::to_string(lineno) + ": expected key=value");
        }
        const std::string key = trimmed.substr(0, eq);
        const std::string val = trimmed.substr(eq + 1U);
        if (!apply_config_kv(key, val, cfg, err_out)) {
            return false;
        }
    }
    cfg->config_file_path = path;
    return true;
}

bool parse_server_cli_args(int argc,
                           char** argv,
                           ServerConfig* cfg,
                           std::string* err_out) {
    if (cfg == nullptr) {
        return set_err(err_out, "parse_server_cli_args: null cfg");
    }

    // Pass 1: honor --config before applying CLI overrides
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--config" && i + 1 < argc) {
            if (!load_server_config_file(argv[++i], cfg, err_out)) {
                return false;
            }
        } else if (arg.rfind("--config=", 0) == 0) {
            if (!load_server_config_file(std::string(arg.substr(9)), cfg, err_out)) {
                return false;
            }
        }
    }

    auto require_next = [&](int& i, const std::string_view flag, std::string* out) -> bool {
        if (i + 1 >= argc) {
            return set_err(err_out, "Missing value for flag " + std::string(flag));
        }
        *out = argv[++i];
        return true;
    };

    // Pass 2: apply CLI flags over loaded conf values
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        std::string val;
        uint32_t u32 = 0;
        uint64_t u64 = 0;
        float f32 = 0.0f;
        bool b = false;

        if (arg == "-h" || arg == "--help") {
            cfg->show_help = true;
            return true;
        } else if (arg == "--config") {
            ++i;  // Already processed
        } else if (arg.rfind("--config=", 0) == 0) {
            // Already processed
        } else if (arg == "--dry-run-config") {
            cfg->dry_run_config = true;
        } else if (arg == "--host") {
            if (!require_next(i, arg, &val)) return false;
            cfg->http.host = val;
        } else if (arg == "--port") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 > 65535U) {
                return set_err(err_out, "Invalid --port value");
            }
            cfg->http.port = static_cast<uint16_t>(u32);
        } else if (arg == "--model") {
            if (!require_next(i, arg, &val)) return false;
            cfg->http.model_id = val;
        } else if (arg == "--owned-by") {
            if (!require_next(i, arg, &val)) return false;
            cfg->http.owned_by = val;
        } else if (arg == "--api-key") {
            if (!require_next(i, arg, &val)) return false;
            cfg->http.api_key = val;
        } else if (arg == "--pack") {
            if (!require_next(i, arg, &val)) return false;
            cfg->engine.pack_dir = val;
        } else if (arg == "--mmproj") {
            if (!require_next(i, arg, &val)) return false;
            cfg->engine.mmproj_path = val;
        } else if (arg.rfind("--mmproj=", 0) == 0) {
            cfg->engine.mmproj_path = std::string(arg.substr(9));
        } else if (arg == "--vision") {
            VisionMode vm = VisionMode::kDynamic;
            if (!require_next(i, arg, &val) || !parse_vision_mode_str(val, &vm)) {
                return set_err(err_out, "Invalid --vision value (expected off|dynamic)");
            }
            cfg->engine.vision_mode = vm;
        } else if (arg.rfind("--vision=", 0) == 0) {
            VisionMode vm = VisionMode::kDynamic;
            if (!parse_vision_mode_str(std::string(arg.substr(9)), &vm)) {
                return set_err(err_out, "Invalid --vision= value (expected off|dynamic)");
            }
            cfg->engine.vision_mode = vm;
        } else if (arg == "--expert-profile") {
            if (!require_next(i, arg, &val)) return false;
            cfg->engine.expert_profile_path = val;
        } else if (arg == "--session-cache-dir") {
            if (!require_next(i, arg, &val)) return false;
            cfg->prefix_cache.nvme_hydration_dir = val;
        } else if (arg == "--kv") {
            KvPrecision kp = KvPrecision::kInt8;
            if (!require_next(i, arg, &val) || !parse_kv_precision_str(val, &kp)) {
                return set_err(err_out, "Invalid --kv value (expected int8|fp16)");
            }
            cfg->engine.kv_precision = kp;
            cfg->mtp.kv_precision = kp;
        } else if (arg.rfind("--kv=", 0) == 0) {
            KvPrecision kp = KvPrecision::kInt8;
            if (!parse_kv_precision_str(arg.substr(5), &kp)) {
                return set_err(err_out, "Invalid --kv= value (expected int8|fp16)");
            }
            cfg->engine.kv_precision = kp;
            cfg->mtp.kv_precision = kp;
        } else if (arg == "--tier") {
            if (!require_next(i, arg, &val) || !parse_tier_str(val, cfg)) {
                return set_err(err_out, "Invalid --tier value (expected 32k|512k|custom)");
            }
            cfg->http.n_ctx = cfg->engine.custom_max_seq_len;
            cfg->mtp.max_seq_len = cfg->engine.custom_max_seq_len;
            cfg->mtp.vram_kv_window = cfg->engine.custom_vram_kv_window;
        } else if (arg == "--max-seq-len") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 == 0U) {
                return set_err(err_out, "Invalid --max-seq-len value");
            }
            cfg->engine.custom_max_seq_len = u32;
            cfg->http.n_ctx = u32;
            cfg->mtp.max_seq_len = u32;
        } else if (arg == "--vram-kv-window") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 == 0U) {
                return set_err(err_out, "Invalid --vram-kv-window value");
            }
            cfg->engine.custom_vram_kv_window = u32;
            cfg->mtp.vram_kv_window = u32;
        } else if (arg == "--vram-expert-slots") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32)) {
                return set_err(err_out, "Invalid --vram-expert-slots value");
            }
            cfg->engine.active_hot_expert_slots = u32;
        } else if (arg == "--prefix-slots") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 == 0U) {
                return set_err(err_out, "Invalid --prefix-slots value");
            }
            cfg->prefix_cache.max_ram_slots = u32;
        } else if (arg == "--max-ram-cache-gb") {
            if (!require_next(i, arg, &val) || !parse_u64_str(val, &u64) || u64 == 0U) {
                return set_err(err_out, "Invalid --max-ram-cache-gb value");
            }
            cfg->prefix_cache.max_ram_bytes =
                static_cast<std::size_t>(u64) * 1024ULL * 1024ULL * 1024ULL;
        } else if (arg == "--max-cache-disk-gb") {
            if (!require_next(i, arg, &val) || !parse_u64_str(val, &u64)) {
                return set_err(err_out, "Invalid --max-cache-disk-gb value");
            }
            cfg->prefix_cache.max_nvme_bytes =
                static_cast<std::size_t>(u64) * 1024ULL * 1024ULL * 1024ULL;
        } else if (arg.rfind("--max-cache-disk-gb=", 0) == 0) {
            if (!parse_u64_str(std::string(arg.substr(20)), &u64)) {
                return set_err(err_out, "Invalid --max-cache-disk-gb= value");
            }
            cfg->prefix_cache.max_nvme_bytes =
                static_cast<std::size_t>(u64) * 1024ULL * 1024ULL * 1024ULL;
        } else if (arg == "--store-host-kv-in-ram") {
            cfg->prefix_cache.store_host_kv_in_ram = true;
        } else if (arg == "--no-store-host-kv-in-ram") {
            cfg->prefix_cache.store_host_kv_in_ram = false;
        } else if (arg == "--sched-mode") {
            if (!require_next(i, arg, &val) || !parse_sched_mode_str(val, &cfg->engine.sched_mode)) {
                return set_err(err_out, "Invalid --sched-mode (sync|graph|segmented|eager|auto)");
            }
        } else if (arg == "--mtp") {
            if (!require_next(i, arg, &val) || !parse_bool_str(val, &b)) {
                return set_err(err_out, "Invalid --mtp value (on|off)");
            }
            cfg->enable_mtp = b;
        } else if (arg == "--no-mtp") {
            cfg->enable_mtp = false;
        } else if (arg == "--draft-steps") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 > kMaxDraftSteps) {
                return set_err(err_out, "Invalid --draft-steps (0..3)");
            }
            cfg->mtp.max_draft_steps = u32;
            } else if (arg == "--draft-min-p") {
            if (!require_next(i, arg, &val) || !parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
                return set_err(err_out, "Invalid --draft-min-p [0..1]");
            }
            cfg->mtp.draft_min_p_threshold = f32;
        } else if (arg == "--draft-ext-prev-min-p") {
            if (!require_next(i, arg, &val) || !parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
                return set_err(err_out, "Invalid --draft-ext-prev-min-p [0..1]");
            }
            cfg->mtp.draft_ext_prev_min_p = f32;
        } else if (arg == "--draft-ext-min-p") {
            if (!require_next(i, arg, &val) || !parse_f32_str(val, &f32) || f32 < 0.0f || f32 > 1.0f) {
                return set_err(err_out, "Invalid --draft-ext-min-p [0..1]");
            }
            cfg->mtp.draft_ext_min_p = f32;
        } else if (arg == "--mtp-gpu-slots") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 > kNumExperts) {
                return set_err(err_out, "Invalid --mtp-gpu-slots (0..256)");
            }
            cfg->mtp.num_gpu_expert_slots = u32;
        } else if (arg == "--mtp-full-vocab") {
            cfg->mtp.use_draft_vocab_65k = false;
        } else if (arg == "--no-suffix-copy") {
            cfg->mtp.enable_suffix_copy = false;
        } else if (arg == "--no-lfu") {
            cfg->engine.enable_online_lfu = false;
        } else if (arg == "--no-hugetlb") {
            cfg->engine.load_hugepage_trunk_arena = false;
        } else if (arg == "--no-strict-hugetlb") {
            cfg->engine.strict_2m_hugetlb = false;
        } else if (arg == "--auto-persist-min-tokens") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32)) {
                return set_err(err_out, "Invalid --auto-persist-min-tokens");
            }
            cfg->prefix_cache.auto_persist_min_tokens = u32;
            cfg->prefix_cache.auto_persist_long_checkpoints = (u32 > 0U);
        } else if (arg == "--max-nvme-sessions") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32)) {
                return set_err(err_out, "Invalid --max-nvme-sessions");
            }
            cfg->prefix_cache.max_nvme_sessions = u32;
        } else if (arg == "--io-threads") {
            if (!require_next(i, arg, &val) || !parse_u32_str(val, &u32) || u32 == 0U) {
                return set_err(err_out, "Invalid --io-threads");
            }
            cfg->prefix_cache.io_threads = u32;
        } else if (arg == "--no-hydrate-on-start") {
            cfg->hydrate_on_start = false;
        } else if (arg == "--no-persist-on-shutdown") {
            cfg->persist_on_shutdown = false;
        } else if (arg == "--log-requests") {
            cfg->http.log_requests_stderr = true;
        } else {
            return set_err(err_out, "Unknown CLI argument: " + std::string(arg));
        }
    }

    // Env-var API key fallback (for systemd EnvironmentFile= without exposing keys in argv).
    // Never log or print the key value.
    if (cfg->http.api_key.empty()) {
        const char* env_key = std::getenv("XCAL_API_KEY");
        if (env_key == nullptr || env_key[0] == '\0') {
            env_key = std::getenv("EXCALIBUR_API_KEY");
        }
        if (env_key != nullptr && env_key[0] != '\0') {
            cfg->http.api_key = env_key;
        }
    }

    cfg->http.n_ctx = cfg->engine.custom_max_seq_len;
    cfg->engine.include_mtp_kv_layer = true;
    return true;
}

std::string format_server_config_summary(const ServerConfig& cfg) {
    std::ostringstream oss;
    oss << "profile_key=" << cfg.profile_key << "\n"
        << "rocm_path=" << cfg.rocm_path << "\n"
        << "listen=" << cfg.http.host << ":" << cfg.http.port << "\n"
        << "model_id=" << cfg.http.model_id << "\n"
        << "pack_dir=" << cfg.engine.pack_dir << "\n"
        << "mmproj_path=" << (cfg.engine.mmproj_path.empty() ? "<none>" : cfg.engine.mmproj_path) << "\n"
        << "vision_mode=" << vision_mode_name(cfg.engine.mmproj_path.empty() ? VisionMode::kOff : cfg.engine.vision_mode) << "\n"
        << "expert_profile=" << cfg.engine.expert_profile_path << "\n"
        << "session_cache_dir=" << cfg.prefix_cache.nvme_hydration_dir << "\n"
        << "max_seq_len=" << cfg.engine.custom_max_seq_len << "\n"
        << "kv_precision=" << kv_precision_name(cfg.engine.kv_precision) << "\n"
      << "vram_kv_window=" << cfg.engine.custom_vram_kv_window << "\n"
        << "vram_expert_slots=" << cfg.engine.active_hot_expert_slots << "\n"
        << "api_key_configured=" << (!cfg.http.api_key.empty() ? "true" : "false") << "\n"
        << "prefix_slots=" << cfg.prefix_cache.max_ram_slots << "\n"
        << "max_ram_cache_gb="
        << (cfg.prefix_cache.max_ram_bytes / (1024ULL * 1024ULL * 1024ULL)) << "\n"
        << "max_nvme_cache_gb="
        << (cfg.prefix_cache.max_nvme_bytes / (1024ULL * 1024ULL * 1024ULL)) << "\n"
        << "store_host_kv_in_ram="
        << (cfg.prefix_cache.store_host_kv_in_ram ? "true" : "false") << "\n"
        << "sched_mode=" << sched_mode_name(cfg.engine.sched_mode) << "\n"
        << "enable_mtp=" << (cfg.enable_mtp ? "true" : "false") << "\n"
        << "allow_mtp_with_penalties="
        << (cfg.allow_mtp_with_penalties ? "true" : "false") << "\n"
        << "draft_steps=" << cfg.mtp.max_draft_steps << "\n"
        << "draft_min_p=" << cfg.mtp.draft_min_p_threshold << "\n"
        << "draft_vocab_65k=" << (cfg.mtp.use_draft_vocab_65k ? "true" : "false") << "\n"
        << "checkpoint_min_new_tokens=" << cfg.checkpoint_min_new_tokens << "\n"
        << "save_ckpt_after_prefill="
        << (cfg.save_checkpoint_after_prefill ? "true" : "false") << "\n"
        << "save_ckpt_after_gen="
        << (cfg.save_checkpoint_after_generation ? "true" : "false") << "\n"
        << "hydrate_on_start=" << (cfg.hydrate_on_start ? "true" : "false") << "\n"
        << "persist_on_shutdown=" << (cfg.persist_on_shutdown ? "true" : "false") << "\n";
    return oss.str();
}

std::string format_server_cli_usage(const char* argv0) {
    std::ostringstream oss;
    oss << "Usage: " << (argv0 ? argv0 : "xcal-server") << " [options]\n"
        << "  --config <path>                Load deploy/excalibur.conf key=value file\n"
        << "  --host <ip>                    Bind address (default 127.0.0.1)\n"
        << "  --port <port>                  Listen port (default 18080)\n"
        << "  -h, --help                     Show this usage text and exit 0\n"
        << "  --model <id>                   Model ID advertised on /v1/models\n"
        << "  --owned-by <name>              Owner label advertised on /v1/models\n"
        << "  --api-key <key>                API key (prefer XCAL_API_KEY/EXCALIBUR_API_KEY env)\n"
        << "  --pack <dir>                   .xcal pack directory\n"
        << "  --mmproj <path>                Qwen4 mmproj GGUF path (enables dynamic vision)\n"
        << "  --vision <off|dynamic>         Vision VRAM mode (default dynamic when --mmproj set; 0 B resident VRAM)\n"
        << "  --expert-profile <path>        40x256 expert profile binary\n"
        << "  --session-cache-dir <dir>      NVMe session hydration directory\n"
        << "  --kv <int8|fp16>               QSA KV cache precision (default int8=Q8_0; fp16=lossless)\n"
        << "  --tier <32k|512k|custom>       Context tier preset (32k auto-fits slots)\n"
        << "  --max-seq-len <n>              Override max context length\n"
        << "  --vram-kv-window <n>           Override resident GPU KV window\n"
        << "  --vram-expert-slots <n>        Active VRAM hot-expert slots (0 = auto-fit)\n"
        << "  --prefix-slots <n>             RAM LRU prefix cache slots (default 8)\n"
        << "  --max-ram-cache-gb <gb>        Host RAM cap for PrefixCache (default 6)\n"
        << "  --max-cache-disk-gb <gb>       NVMe .xhyd disk quota in GiB (default 30, 0=unlimited)\n"
        << "  --store-host-kv-in-ram         Keep >32K host KV checkpoints in RAM\n"
        << "  --no-store-host-kv-in-ram      Rely on NVMe for >32K host KV (96 GB default)\n"
        << "  --auto-persist-min-tokens <n>  Auto-persist checkpoints >= n tokens (0=off)\n"
        << "  --max-nvme-sessions <n>        Max NVMe-hydrated session files\n"
        << "  --io-threads <n>               PrefixCache NVMe parallel I/O workers\n"
        << "  --sched-mode <mode>            sync|graph|segmented|eager|auto\n"
        << "  --mtp <on|off> / --no-mtp      Enable/disable blk.40 MTP drafting\n"
        << "  --draft-steps <0..3>           Max MTP draft steps\n"
        << "  --draft-min-p <0..1>           MTP min-p confidence early-stop threshold\n"
        << "  --mtp-gpu-slots <0..256>       blk.40 BF16 VRAM hot-expert slots\n"
        << "  --mtp-full-vocab               Disable 65K draft proposal gather\n"
        << "  --no-suffix-copy               Disable prefix N-gram suffix copy bypass\n"
        << "  --no-lfu                       Disable online LFU expert swaps\n"
        << "  --no-hugetlb                   Disable 32 GiB static 2 MiB hugepage arena\n"
        << "  --no-strict-hugetlb            Allow THP fallback for trunk expert arena\n"
        << "  --no-hydrate-on-start          Skip NVMe hydration discovery on boot\n"
        << "  --no-persist-on-shutdown       Skip NVMe flush on SIGINT/SIGTERM\n"
        << "  --log-requests                 Log HTTP request metadata to stderr\n"
        << "  --dry-run-config               Print resolved config and exit 0\n";
    return oss.str();
}

// ============================================================================
// Full-Vocabulary Deterministic Sampler (Greedy & temp > 0 + Penalties)
// ============================================================================

int32_t sample_token_full_vocab(const float* logits_v,
                                uint32_t vocab_size,
                                const RequestSamplerParams& params,
                                const std::vector<int32_t>& token_history,
                                uint64_t* inout_rng_state) {
    if (logits_v == nullptr || vocab_size == 0U) {
        return 0;
    }

    const bool use_penalties = params.has_penalties() && !token_history.empty();
    std::unordered_map<int32_t, uint32_t> counts;
    if (use_penalties) {
        counts.reserve(std::min<std::size_t>(token_history.size(), 4096U));
        for (int32_t tid : token_history) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size) {
                ++counts[tid];
            }
        }
    }

    auto adj_logit = [&](uint32_t i) noexcept -> float {
        float l = logits_v[i];
        if (!use_penalties) {
            return l;
        }
        const auto it = counts.find(static_cast<int32_t>(i));
        if (it == counts.end()) {
            return l;
        }
        if (params.repeat_penalty != 1.0f && params.repeat_penalty > 0.0f) {
            l = (l > 0.0f) ? (l / params.repeat_penalty) : (l * params.repeat_penalty);
        }
        l -= params.presence_penalty;
        l -= params.frequency_penalty * static_cast<float>(it->second);
        return l;
    };

    // Fast exact greedy path (min token ID wins ties)
    if (params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < vocab_size; ++i) {
            const float v = adj_logit(i);
            if (v > best_val) {
                best_val = v;
                best_id = static_cast<int32_t>(i);
            }
        }
        return best_id;
    }

    // Stochastic sampling path
    struct Cand {
        int32_t id;
        float val;
    };
    const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < vocab_size)
                               ? static_cast<uint32_t>(params.top_k)
                               : vocab_size;

    std::vector<Cand> cands;
    cands.reserve(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        cands.push_back(Cand{static_cast<int32_t>(i), adj_logit(i)});
    }

    if (eff_k < vocab_size) {
        std::nth_element(cands.begin(), cands.begin() + eff_k, cands.end(),
                         [](const Cand& a, const Cand& b) {
                             return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
                         });
        cands.resize(eff_k);
    }

    const float inv_t = 1.0f / std::max(params.temperature, 1.0e-5f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (const Cand& c : cands) {
        if (c.val > max_l) max_l = c.val;
    }

    double sum_p = 0.0;
    double max_p = 0.0;
    for (Cand& c : cands) {
        const float p = std::exp((c.val - max_l) * inv_t);
        c.val = p;
        sum_p += p;
        if (p > max_p) max_p = p;
    }
    if (sum_p <= 0.0 || !std::isfinite(sum_p)) {
        return cands.front().id;
    }

    if (params.min_p > 0.0f) {
        const float p_thresh = params.min_p * static_cast<float>(max_p);
        std::vector<Cand> kept;
        kept.reserve(cands.size());
        for (const Cand& c : cands) {
            if (c.val >= p_thresh) {
                kept.push_back(c);
            }
        }
        if (!kept.empty()) {
            cands.swap(kept);
        }
    }

    if (params.top_p > 0.0f && params.top_p < 1.0f && cands.size() > 1U) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
        });
        double total = 0.0;
        for (const Cand& c : cands) total += c.val;
        const double cutoff = total * static_cast<double>(params.top_p);
        double cum = 0.0;
        std::size_t keep_n = 0;
        for (; keep_n < cands.size(); ++keep_n) {
            cum += cands[keep_n].val;
            if (cum >= cutoff) {
                ++keep_n;
                break;
            }
        }
        cands.resize(std::max<std::size_t>(1U, keep_n));
    }

    double final_sum = 0.0;
    for (const Cand& c : cands) final_sum += c.val;
    uint64_t dummy_rng = 0x5843414C53455256ULL;
    uint64_t* rng = inout_rng_state ? inout_rng_state : &dummy_rng;
    const double target = rng_u01(rng) * final_sum;
    double acc = 0.0;
    for (const Cand& c : cands) {
        acc += c.val;
        if (acc >= target) {
            return c.id;
        }
    }
    return cands.back().id;
}

// ============================================================================
// ExcaliburBackend Implementation
// ============================================================================

ExcaliburBackend::ExcaliburBackend(Engine* engine,
                                   MtpDrafter* mtp_drafter,
                                   PrefixCache* prefix_cache,
                                   const Config& cfg)
    : engine_(engine),
      mtp_drafter_(mtp_drafter),
      prefix_cache_(prefix_cache),
      cfg_(cfg) {
    h_logits_scratch_.resize(kVocabSize, 0.0f);
    h_anchor_h_nextn_.resize(kHcTotalWidth, 0.0f);
}

std::size_t ExcaliburBackend::active_session_len() const noexcept {
    std::lock_guard<std::mutex> lk(state_mu_);
    return active_session_tokens_.size();
}

bool ExcaliburBackend::emit_token(const StreamEmitSink& sink,
                                  int32_t tok,
                                  bool* stopped_by_sink) noexcept {
    if (sink.on_token_id) {
        if (!sink.on_token_id(tok)) {
            if (stopped_by_sink != nullptr) *stopped_by_sink = true;
            return false;
        }
        return true;
    }
    if (sink.on_text_piece && engine_ != nullptr && engine_->tokenizer().is_initialized()) {
        const std::string_view piece = engine_->tokenizer().token_raw_piece(tok, true);
        if (!sink.on_text_piece(piece)) {
            if (stopped_by_sink != nullptr) *stopped_by_sink = true;
            return false;
        }
    }
    return true;
}

bool ExcaliburBackend::copy_logits_d2h(const float* d_logits,
                                       std::vector<float>* h_buf,
                                       std::string* err_out) const {
    if (d_logits == nullptr || h_buf == nullptr) {
        return set_err(err_out, "copy_logits_d2h: null buffer");
    }
    h_buf->resize(kVocabSize);
    const hipError_t err = hipMemcpyAsync(h_buf->data(),
                                          d_logits,
                                          kVocabSize * sizeof(float),
                                          hipMemcpyDeviceToHost,
                                          engine_->compute_stream());
    if (err != hipSuccess) {
        return set_err(err_out, std::string("hipMemcpyAsync(logits D2H) failed: ") +
                                    hipGetErrorString(err));
    }
    const hipError_t sync = hipStreamSynchronize(engine_->compute_stream());
    if (sync != hipSuccess) {
        return set_err(err_out, std::string("hipStreamSynchronize(logits D2H) failed: ") +
                                    hipGetErrorString(sync));
    }
    return true;
}

bool ExcaliburBackend::copy_h_nextn_d2h(const float* d_h_nextn,
                                        std::vector<float>* h_buf,
                                        std::string* err_out) const {
    if (d_h_nextn == nullptr || h_buf == nullptr) {
        return set_err(err_out, "copy_h_nextn_d2h: null buffer");
    }
    h_buf->resize(kHcTotalWidth);
    const hipError_t err = hipMemcpyAsync(h_buf->data(),
                                          d_h_nextn,
                                          kHcTotalWidth * sizeof(float),
                                          hipMemcpyDeviceToHost,
                                          engine_->compute_stream());
    if (err != hipSuccess) {
        return set_err(err_out, std::string("hipMemcpyAsync(h_nextn D2H) failed: ") +
                                    hipGetErrorString(err));
    }
    const hipError_t sync = hipStreamSynchronize(engine_->compute_stream());
    if (sync != hipSuccess) {
        return set_err(err_out, std::string("hipStreamSynchronize(h_nextn D2H) failed: ") +
                                    hipGetErrorString(sync));
    }
    return true;
}

void ExcaliburBackend::maybe_capture_checkpoint(uint32_t new_tokens_since_ckpt, bool force_persist, bool pause_bg_until_release) {
    if (prefix_cache_ == nullptr || !prefix_cache_->is_initialized() || engine_ == nullptr ||
        engine_->session_has_vision()) {
        return;
    }
    const uint32_t seq_len = engine_->seq_len();
    if (seq_len == 0U) {
        return;
    }
    if (!force_persist && new_tokens_since_ckpt < cfg_.checkpoint_min_new_tokens) {
        return;
    }
    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        mtp_drafter_->pending_catchup_count() > 0U) {
        (void)mtp_drafter_->flush_catchup_kv(engine_->compute_stream());
    }
    if (!engine_->sync_state_to_state_manager()) {
        return;
    }
    const bool persist =
        force_persist || (prefix_cache_->config().auto_persist_long_checkpoints &&
                          !prefix_cache_->config().nvme_hydration_dir.empty() &&
                          prefix_cache_->config().auto_persist_min_tokens > 0U &&
                          seq_len >= prefix_cache_->config().auto_persist_min_tokens &&
                          new_tokens_since_ckpt >= prefix_cache_->config().auto_persist_min_tokens);
    const float* opt_h =
        (active_last_h_nextn_.size() == kHcTotalWidth) ? active_last_h_nextn_.data() : nullptr;
    std::vector<uint32_t> ema_snap;
    engine_->export_expert_ema(&ema_snap);
    const uint32_t* opt_exp =
        (ema_snap.size() == (kNumBackboneLayers * kNumExperts)) ? ema_snap.data() : nullptr;
    std::string nvme_path;
    std::string err;
    (void)prefix_cache_->capture_checkpoint(engine_->state_manager(),
                                            persist,
                                            engine_->compute_stream(),
                                            &nvme_path,
                                            &err,
                                            opt_h,
                                            opt_exp,
                                            /*fresh_host_kv_synced=*/seq_len == new_tokens_since_ckpt,
                                            pause_bg_until_release);
}

bool ExcaliburBackend::run_prefill_with_prefix_cache(const std::vector<int32_t>& prompt_tokens,
                                                     bool need_all_nextn,
                                                     DecodeOutputs* out_last,
                                                     std::vector<float>* out_all_nextn,
                                                     uint32_t* out_cache_n,
                                                     uint32_t* out_prompt_n,
                                                     double* out_prompt_ms,
                                                     bool* out_mtp_kv_synced,
                                                     std::string* err_out) {
    const auto t0 = std::chrono::steady_clock::now();
    pending_phase2_swaps_ = 0U;
    struct PrefillOverlapCleanup {
        Engine* eng = nullptr;
        PrefixCache* pcache = nullptr;
        uint32_t* pending_p2 = nullptr;
        bool armed = true;
        ~PrefillOverlapCleanup() noexcept {
            if (armed) {
                if (pending_p2 != nullptr) *pending_p2 = 0U;
                if (eng != nullptr) (void)eng->finish_overlapped_expert_adapt();
                if (pcache != nullptr) pcache->release_deferred_bg_copy();
            }
        }
    } pf_ovl_cleanup{engine_, prefix_cache_, &pending_phase2_swaps_, true};
    const bool prof_pf = (std::getenv("XCAL_PROF_PREFILL") != nullptr);
    double pf_restore_ms = 0.0, pf_adapt_rest_ms = 0.0, pf_reset_ms = 0.0;
    double pf_evict_ms = 0.0, pf_eng_ms = 0.0, pf_mtp_ms = 0.0, pf_end_ms = 0.0, pf_ckpt_ms = 0.0;
    const uint32_t total_n = static_cast<uint32_t>(prompt_tokens.size());
    uint32_t cache_n = 0;
    bool mtp_kv_synced = false;

    const hipStream_t stream = engine_->compute_stream();

    // Fast path 1: strict in-place continuation of active resident text-only session (always leaves >= 1 tail token!)
    if (!active_session_has_vision_ &&
        !engine_->session_has_vision() &&
        !active_session_tokens_.empty() &&
        active_session_tokens_.size() < prompt_tokens.size() &&
        engine_->seq_len() == active_session_tokens_.size() &&
        match_history_prefix(active_session_tokens_, prompt_tokens,
                             static_cast<uint32_t>(active_session_tokens_.size()))) {
        cache_n = static_cast<uint32_t>(active_session_tokens_.size());
        if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
            if (mtp_drafter_->true_kv_len() < cache_n &&
                mtp_drafter_->pending_catchup_count() > 0U) {
                (void)mtp_drafter_->flush_catchup_kv(stream);
            }
            mtp_kv_synced = (mtp_drafter_->true_kv_len() == cache_n) &&
                            (active_last_h_nextn_.size() == kHcTotalWidth);
        }
    } else if (prefix_cache_ != nullptr && prefix_cache_->is_initialized()) {
        // Fast path 2: RAM LRU or NVMe atomic session hydration (strictly leaves >= 1 tail token)
        const uint64_t fp = (prefix_cache_->config().model_fingerprint != 0U)
                                ? prefix_cache_->config().model_fingerprint
                                : compute_state_fingerprint(engine_->state_manager().config());
        const PrefixMatchResult match = prefix_cache_->match_longest_prefix(
            prompt_tokens, /*min_tail_tokens_to_eval=*/1U, fp,
            engine_->state_manager().kv_precision());
        if (match.hit && match.matched_tokens > 0U) {
            HydrationStats hyd{};
            std::string cache_err;
            const auto tr0 = std::chrono::steady_clock::now();
            const bool prev_same_doc =
                match_history_prefix(active_session_tokens_, prompt_tokens, match.matched_tokens);
            bool adapt_overlapped = false;
            if (!prev_same_doc && !match.from_nvme && match.ram_slot_index >= 0) {
                std::vector<uint32_t> peek_counts;
                if (prefix_cache_->peek_ram_expert_counts(match.ram_slot_index, &peek_counts)) {
                    adapt_overlapped = engine_->start_overlapped_expert_adapt(
                        peek_counts.data(), /*max_swaps=*/96U, /*min_delta=*/64U);
                    if (adapt_overlapped) {
                        pending_phase2_swaps_ = 224U;
                    }
                }
            }
            if (prefix_cache_->restore_longest_prefix(prompt_tokens,
                                                      &engine_->state_manager(),
                                                      /*min_tail_tokens_to_eval=*/1U,
                                                      stream,
                                                      &hyd,
                                                      &cache_err,
                                                      /*defer_host_kv_backfill=*/true)) {
                if (!engine_->sync_state_from_state_manager()) {
                    pending_phase2_swaps_ = 0U;
                    if (adapt_overlapped) {
                        (void)engine_->finish_overlapped_expert_adapt();
                    }
                    return set_err(err_out, "Engine::sync_state_from_state_manager failed after restore");
                }
                const auto tr1 = std::chrono::steady_clock::now();
                pf_restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                cache_n = hyd.matched_tokens;
                active_session_tokens_.assign(prompt_tokens.begin(),
                                              prompt_tokens.begin() + cache_n);
                clear_vision_session_state();
                active_last_h_nextn_ = std::move(hyd.last_h_nextn);
                if (!adapt_overlapped && !prev_same_doc &&
                    hyd.expert_counts.size() == (kNumBackboneLayers * kNumExperts)) {
                    (void)engine_->adapt_experts_from_counts(hyd.expert_counts.data(), 320U, 64U);
                } else if (adapt_overlapped) {
                    (void)engine_->finish_overlapped_expert_adapt();
                }
                pf_adapt_rest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr1).count();
                if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                    hyd.mtp_expert_counts.size() == kNumExperts) {
                    mtp_drafter_->adapt_gpu_hot_from_counts(hyd.mtp_expert_counts.data());
                }
                // Re-sync MTP metadata & suffix-copy index without zeroing restored blk.40 KV.
                if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
                    const bool kv_ok = (engine_->state_manager().mtp_kv_len() == cache_n) &&
                                       (active_last_h_nextn_.size() == kHcTotalWidth);
                    mtp_kv_synced = mtp_drafter_->sync_after_state_restore(
                        prompt_tokens.data(), cache_n, kv_ok) && kv_ok;
                }
            } else if (adapt_overlapped) {
                pending_phase2_swaps_ = 0U;
                (void)engine_->finish_overlapped_expert_adapt();
            }
        }
    }

    if (cache_n == 0U) {
        const auto tres0 = std::chrono::steady_clock::now();
        if (prefix_cache_ != nullptr) {
            prefix_cache_->flush_deferred_bg_copy();
        }
        if (!engine_->reset_session()) {
            return set_err(err_out, "Engine::reset_session failed");
        }
        if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
            if (!mtp_drafter_->reset(stream)) {
                return set_err(err_out, "MtpDrafter::reset failed");
            }
            mtp_kv_synced = true;
        }
        active_session_tokens_.clear();
        clear_vision_session_state();
        active_last_h_nextn_.clear();
        pf_reset_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tres0).count();
    }

    const uint32_t prompt_n = total_n - cache_n;
    if (prompt_n == 0U) {
        return set_err(err_out, "run_prefill_with_prefix_cache: prompt_n must be >= 1");
    }

    // Fast GPU-resident macro-batch prefill + WMMA BF16 blk.40 KV hydration (0 B host scratch for >=64 tok!).
    bool feed_mtp = need_all_nextn && mtp_kv_synced && out_all_nextn != nullptr &&
                    mtp_drafter_ != nullptr && mtp_drafter_->is_initialized();
    if (feed_mtp && cache_n > 0U && active_last_h_nextn_.size() != kHcTotalWidth) {
        feed_mtp = false;
        mtp_kv_synced = false;
    }

    std::vector<float> carry_prev_h_nextn =
        (cache_n > 0U && active_last_h_nextn_.size() == kHcTotalWidth)
            ? active_last_h_nextn_
            : std::vector<float>{};

    const uint32_t max_macro = std::max<uint32_t>(kPrefillMtpChunkTokens, engine_->prefill_max_macro_tokens());
    const bool use_fast_gpu_mtp = engine_->prefill_pipeline_enabled() && (max_macro >= 1024U);

    auto run_span = [&](uint32_t span_off, uint32_t span_len, bool span_is_final) -> bool {
        if (span_len == 0U) return true;
        const uint32_t step_cap = use_fast_gpu_mtp ? max_macro : kPrefillMtpChunkTokens;
        const uint32_t n_parts = (span_len + step_cap - 1U) / step_cap;
        const uint32_t base_p = span_len / n_parts;
        const uint32_t rem_p = span_len % n_parts;
        const bool use_pf_session =
            engine_->prefill_pipeline_enabled() &&
            (base_p >= 64U || (cache_n > 0U && base_p >= 32U));
        const bool span_needs_cold =
            (cache_n + span_off + span_len) > engine_->state_manager().vram_kv_window();
        if (use_pf_session) {
            const auto te0 = std::chrono::steady_clock::now();
            engine_->begin_prefill_session(span_needs_cold, span_len);
            pf_evict_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        }
        struct PfSessionGuard {
            Engine* eng;
            bool active;
            bool adapt;
            double* end_ms;
            ~PfSessionGuard() {
                if (active && eng != nullptr) {
                    const auto t = std::chrono::steady_clock::now();
                    eng->end_prefill_session(adapt);
                    *end_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                }
            }
        } pf_guard{engine_, use_pf_session,
                   /*adapt=*/(span_len > 1024U || (cache_n == 0U && span_off == 0U && span_len >= 128U)),
                   &pf_end_ms};
        uint32_t rel = 0U;
        for (uint32_t pi = 0U; pi < n_parts; ++pi) {
            const uint32_t chunk_n = base_p + ((pi < rem_p) ? 1U : 0U);
            const bool is_last = span_is_final && (pi + 1U == n_parts);
            const int32_t* chunk_ptr = prompt_tokens.data() + cache_n + span_off + rel;
            DecodeOutputs* chunk_out = is_last ? out_last : nullptr;

            const bool fast_chunk =
                feed_mtp && use_fast_gpu_mtp &&
                (chunk_n >= 64U || (cache_n > 0U && chunk_n >= 32U));
            float* chunk_nextn_ptr = nullptr;
            if (feed_mtp && !fast_chunk) {
                out_all_nextn->resize(static_cast<std::size_t>(chunk_n) * kHcTotalWidth);
                chunk_nextn_ptr = out_all_nextn->data();
            }

            const auto t_ep0 = std::chrono::steady_clock::now();
            if (!engine_->prefill_tokens(chunk_ptr, chunk_n, chunk_out, chunk_nextn_ptr, err_out)) {
                pf_guard.adapt = false;
                return false;
            }
            const auto t_ep1 = std::chrono::steady_clock::now();
            pf_eng_ms += std::chrono::duration<double, std::milli>(t_ep1 - t_ep0).count();

            if (feed_mtp) {
                const uint32_t abs_chunk_pos = cache_n + span_off + rel;
                const float* prev_ptr =
                    (abs_chunk_pos > 0U && carry_prev_h_nextn.size() == kHcTotalWidth)
                        ? carry_prev_h_nextn.data()
                        : nullptr;
                if (fast_chunk && engine_->last_prefill_h_nextn_dev() != nullptr) {
                    const float* d_all_h = engine_->last_prefill_h_nextn_dev();
                    const float* d_last_row =
                        d_all_h + static_cast<std::size_t>(chunk_n - 1U) * kHcTotalWidth;
                    std::vector<float> next_carry;
                    if (!copy_h_nextn_d2h(d_last_row, &next_carry, err_out)) {
                        return false;
                    }
                    if (!mtp_drafter_->prefill_kv_fast_bf16_gpu(engine_->prefill_bf16_ctx(),
                                                                engine_->prefill_scratch(),
                                                                chunk_ptr,
                                                                d_all_h,
                                                                prev_ptr,
                                                                chunk_n,
                                                                stream)) {
                        (void)mtp_drafter_->reset(stream);
                        feed_mtp = false;
                        mtp_kv_synced = false;
                    } else {
                        carry_prev_h_nextn = std::move(next_carry);
                    }
                } else {
                    if (!mtp_drafter_->prefill_kv_append(chunk_ptr,
                                                         chunk_nextn_ptr,
                                                         prev_ptr,
                                                         /*h_is_on_device=*/false,
                                                         chunk_n,
                                                         stream)) {
                        (void)mtp_drafter_->reset(stream);
                        feed_mtp = false;
                        mtp_kv_synced = false;
                    } else {
                        const float* last_row =
                            chunk_nextn_ptr + static_cast<std::size_t>(chunk_n - 1U) * kHcTotalWidth;
                        carry_prev_h_nextn.assign(last_row, last_row + kHcTotalWidth);
                    }
                }
            }
            if (feed_mtp) {
                pf_mtp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ep1).count();
            }
            rel += chunk_n;
        }
        return true;
    };

    const bool do_split_ckpt =
        cfg_.save_checkpoint_after_prefill &&
        prefix_cache_ != nullptr && prefix_cache_->is_initialized() &&
        prompt_n >= cfg_.checkpoint_min_new_tokens &&
        prompt_n > 8U;

    if (do_split_ckpt) {
        const uint32_t ckpt_target = align_checkpoint_boundary(total_n - 4U);
        const uint32_t first_len = (ckpt_target > cache_n) ? (ckpt_target - cache_n) : 0U;
        if (first_len >= 64U && first_len < prompt_n) {
            if (!run_span(0U, first_len, /*span_is_final=*/false)) {
                return false;
            }
            if (carry_prev_h_nextn.size() == kHcTotalWidth) {
                active_last_h_nextn_ = carry_prev_h_nextn;
            }
            active_session_tokens_.assign(prompt_tokens.begin(), prompt_tokens.begin() + cache_n + first_len);
            {
                const auto tck0 = std::chrono::steady_clock::now();
                maybe_capture_checkpoint(first_len, /*force_persist=*/false, /*pause_bg_until_release=*/true);
                pf_ckpt_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tck0).count();
            }
            if (!run_span(first_len, prompt_n - first_len, /*span_is_final=*/true)) {
                return false;
            }
        } else {
            if (!run_span(0U, prompt_n, /*span_is_final=*/true)) {
                return false;
            }
        }
    } else {
        if (!run_span(0U, prompt_n, /*span_is_final=*/true)) {
            return false;
        }
    }

    if (feed_mtp && carry_prev_h_nextn.size() == kHcTotalWidth) {
        active_last_h_nextn_ = std::move(carry_prev_h_nextn);
    } else if (feed_mtp && out_last != nullptr && out_last->d_h_nextn != nullptr) {
        (void)copy_h_nextn_d2h(out_last->d_h_nextn, &active_last_h_nextn_, nullptr);
    } else if (!feed_mtp) {
        active_last_h_nextn_.clear();
    }
    active_session_tokens_.assign(prompt_tokens.begin(), prompt_tokens.end());

    const auto t1 = std::chrono::steady_clock::now();
    *out_cache_n = cache_n;
    *out_prompt_n = prompt_n;
    *out_prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (prof_pf) {
        std::fprintf(stderr,
            "[pf-prof] total=%u cache=%u eval=%u | tot=%.1fms | rst=%.1f rest=%.1f adpR=%.1f ev=%.1f eng=%.1f mtp=%.1f end=%.1f ckpt=%.1f\n",
            total_n, cache_n, prompt_n, *out_prompt_ms,
            pf_reset_ms, pf_restore_ms, pf_adapt_rest_ms, pf_evict_ms,
            pf_eng_ms, pf_mtp_ms, pf_end_ms, pf_ckpt_ms);
    }
    *out_mtp_kv_synced = mtp_kv_synced;

    if (cfg_.save_checkpoint_after_prefill && !do_split_ckpt) {
        maybe_capture_checkpoint(prompt_n, /*force_persist=*/false);
    }
    if (prefix_cache_ != nullptr) {
        prefix_cache_->release_deferred_bg_copy();
    }
    pf_ovl_cleanup.armed = false;
    return true;
}

bool ExcaliburBackend::run_decode_no_mtp(const RequestSamplerParams& sp,
                                         const std::vector<int32_t>& prompt_tokens,
                                         const float* first_logits_d,
                                         int32_t max_tokens,
                                         bool initial_in_thinking,
                                         const StreamEmitSink& sink,
                                         std::vector<int32_t>* all_tokens,
                                         uint64_t* rng_state,
                                         GenerationTimings* tm,
                                         std::string* err_out) {
    if (max_tokens <= 0) {
        (void)engine_->finish_overlapped_expert_adapt();
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool stopped_by_sink = false;
    const int32_t think_end_id =
        engine_->tokenizer().is_initialized() ? engine_->tokenizer().think_end_id() : -1;
    const uint32_t think_budget =
        (cfg_.answer_room && initial_in_thinking && think_end_id >= 0 && max_tokens >= 512)
            ? static_cast<uint32_t>(max_tokens / 2)
            : 0U;
    bool in_thinking = initial_in_thinking;
    uint32_t think_tokens = 0U;

    if (!copy_logits_d2h(first_logits_d, &h_logits_scratch_, err_out)) {
        return false;
    }
    int32_t next_tok = sample_token_full_vocab(
        h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);

    for (int32_t step = 0; step < max_tokens; ++step) {
        if (think_budget > 0U && in_thinking) {
            if (next_tok == think_end_id) {
                in_thinking = false;
            } else if (think_tokens >= think_budget) {
                next_tok = think_end_id;
                in_thinking = false;
            } else {
                ++think_tokens;
            }
        }
        all_tokens->push_back(next_tok);
        ++tm->predicted_n;
        if (!emit_token(sink, next_tok, &stopped_by_sink)) {
            break;
        }
        if (step == 0 && pending_phase2_swaps_ > 0U) {
            (void)engine_->start_overlapped_expert_adapt(
                nullptr, pending_phase2_swaps_, /*min_delta=*/64U, /*skip_ema_blend=*/true);
            pending_phase2_swaps_ = 0U;
        }
        if (step + 1 >= max_tokens) {
            (void)engine_->finish_overlapped_expert_adapt();
            break;
        }
        if (engine_->seq_len() >= engine_->state_manager().max_seq_len()) {
            (void)engine_->finish_overlapped_expert_adapt();
            break;
        }

        DecodeOutputs out{};
        if (!engine_->forward_decode_tokens(&next_tok, 1U, &out,
                                            /*defer_gdn_commit=*/false,
                                            HcPrecisionMode::kAutoLlamaCpp,
                                            err_out)) {
            (void)engine_->finish_overlapped_expert_adapt();
            return false;
        }
        if (step == 0) {
            (void)engine_->finish_overlapped_expert_adapt();
        }
        active_session_tokens_.push_back(next_tok);
        if (!copy_logits_d2h(out.d_logits, &h_logits_scratch_, err_out)) {
            return false;
        }
        next_tok = sample_token_full_vocab(
            h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);
    }

    (void)prompt_tokens;
    const auto t1 = std::chrono::steady_clock::now();
    tm->predicted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tm->hit_max_tokens = (!stopped_by_sink && tm->predicted_n >= static_cast<uint32_t>(max_tokens));
    return true;
}

bool ExcaliburBackend::run_decode_with_mtp(const RequestSamplerParams& sp,
                                           const std::vector<int32_t>& prompt_tokens,
                                           const float* first_logits_d,
                                           const float* first_h_nextn_d,
                                           int32_t max_tokens,
                                           bool initial_in_thinking,
                                           const StreamEmitSink& sink,
                                           std::vector<int32_t>* all_tokens,
                                           uint64_t* rng_state,
                                           GenerationTimings* tm,
                                           std::string* err_out) {
    if (max_tokens <= 0) {
        (void)engine_->finish_overlapped_expert_adapt();
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool stopped_by_sink = false;
    const hipStream_t stream = engine_->compute_stream();
    const int32_t think_end_id =
        engine_->tokenizer().is_initialized() ? engine_->tokenizer().think_end_id() : -1;
    const uint32_t think_budget =
        (cfg_.answer_room && initial_in_thinking && think_end_id >= 0 && max_tokens >= 512)
            ? static_cast<uint32_t>(max_tokens / 2)
            : 0U;
    bool in_thinking = initial_in_thinking;
    uint32_t think_tokens = 0U;

    if (!copy_logits_d2h(first_logits_d, &h_logits_scratch_, err_out) ||
        !copy_h_nextn_d2h(first_h_nextn_d, &h_anchor_h_nextn_, err_out)) {
        return false;
    }
    active_last_h_nextn_ = h_anchor_h_nextn_;

    int32_t anchor_tok = sample_token_full_vocab(
        h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);
    uint32_t anchor_pos = static_cast<uint32_t>(prompt_tokens.size());

    if (in_thinking) {
        if (anchor_tok == think_end_id) {
            in_thinking = false;
        } else {
            ++think_tokens;
        }
    }
    all_tokens->push_back(anchor_tok);
    ++tm->predicted_n;
    if (!emit_token(sink, anchor_tok, &stopped_by_sink) ||
        tm->predicted_n >= static_cast<uint32_t>(max_tokens)) {
        pending_phase2_swaps_ = 0U;
        const auto t1 = std::chrono::steady_clock::now();
        tm->predicted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->hit_max_tokens =
            (!stopped_by_sink && tm->predicted_n >= static_cast<uint32_t>(max_tokens));
        return true;
    }
    bool overlapped_started = false;
    auto launch_phase2_slice = [&]() {
        if (overlapped_started || pending_phase2_swaps_ == 0U) {
            return;
        }
        const uint32_t slice = pending_phase2_swaps_;
        overlapped_started = engine_->start_overlapped_expert_adapt(
            nullptr, slice, /*min_delta=*/64U, /*skip_ema_blend=*/true);
        pending_phase2_swaps_ = 0U;
    };

    MtpSamplingParams msp{};
    msp.temperature = sp.temperature;
    msp.top_k = (sp.top_k > 0) ? static_cast<uint32_t>(sp.top_k) : 0U;
    msp.top_p = sp.top_p;
    msp.min_p = sp.min_p;
    msp.repeat_penalty = sp.repeat_penalty;
    msp.presence_penalty = sp.presence_penalty;
    msp.frequency_penalty = sp.frequency_penalty;
    if (msp.has_penalties()) {
        if (!mtp_drafter_->init_penalty_counts(
                all_tokens->data(), static_cast<uint32_t>(all_tokens->size()), stream)) {
            return set_err(err_out, "MtpDrafter::init_penalty_counts failed");
        }
    }

    const uint32_t max_ctx = engine_->state_manager().max_seq_len();
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(kMaxDraftSteps + 1U);
    double sum_draft_ms = 0.0, sum_eng_ms = 0.0, sum_acc_ms = 0.0, sum_rb_ms = 0.0;
    uint32_t verify_steps = 0U;
    const auto ec_stats0 = engine_->expert_cache().stats();
    const auto eng_tel0 = engine_->telemetry();

    while (!stopped_by_sink && tm->predicted_n < static_cast<uint32_t>(max_tokens)) {
        const uint32_t rem_tokens = static_cast<uint32_t>(max_tokens) - tm->predicted_n;
        const uint32_t max_ctx_rem = (anchor_pos + 1U < max_ctx) ? (max_ctx - anchor_pos - 1U) : 0U;
        if (anchor_pos >= max_ctx) {
            break;
        }
        launch_phase2_slice();
        const uint32_t eff_steps = std::min<uint32_t>(
            cfg_.max_draft_steps, std::min<uint32_t>(rem_tokens > 0U ? rem_tokens - 1U : 0U, max_ctx_rem));

        if (eff_steps == 0U) {
            DecodeOutputs vout{};
            if (!engine_->forward_decode_tokens(&anchor_tok,
                                                1U,
                                                &vout,
                                                /*defer_gdn_commit=*/false,
                                                HcPrecisionMode::kAutoLlamaCpp,
                                                err_out)) {
                if (overlapped_started) (void)engine_->finish_overlapped_expert_adapt();
                return false;
            }
            if (overlapped_started) {
                (void)engine_->finish_overlapped_expert_adapt();
                overlapped_started = false;
            }
            const uint32_t confirmed_pos = anchor_pos + 1U;
            if (rem_tokens == 1U || confirmed_pos >= max_ctx) {
                // Final token before max_tokens or max_ctx: decode & sample directly so no
                // penalty distortion occurs and no unrecorded anchor_pos hole affects drafting.
                if (!copy_logits_d2h(vout.d_logits, &h_logits_scratch_, err_out)) {
                    return false;
                }
                const int32_t bonus_tok = sample_token_full_vocab(
                    h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);
                active_session_tokens_.push_back(anchor_tok);
                mtp_drafter_->record_accepted_tokens(&anchor_tok, 1U);
                if (h_anchor_h_nextn_.size() == kHcTotalWidth) {
                    (void)mtp_drafter_->enqueue_catchup(
                        anchor_tok, anchor_pos, h_anchor_h_nextn_.data());
                }
                if (vout.d_h_nextn != nullptr) {
                    (void)copy_h_nextn_d2h(vout.d_h_nextn, &h_anchor_h_nextn_, nullptr);
                }
                all_tokens->push_back(bonus_tok);
                ++tm->predicted_n;
                (void)emit_token(sink, bonus_tok, &stopped_by_sink);
                anchor_tok = bonus_tok;
                anchor_pos = confirmed_pos;
                break;
            }
            // Defensive path if max_draft_steps == 0 while generation continues: reuse
            // verify_and_accept's used_suffix_copy queueing path (mtp_drafter.cpp:2564) so
            // (anchor_tok, anchor_pos) is preserved in catchup_queue_ with zero hole.
            MtpDraftProposal empty_prop{};
            empty_prop.num_drafts = 0U;
            empty_prop.used_suffix_copy = true;
            MtpVerifyResult vres{};
            if (!mtp_drafter_->verify_and_accept(anchor_tok,
                                                 anchor_pos,
                                                 h_anchor_h_nextn_.data(),
                                                 /*anchor_h_on_device=*/false,
                                                 empty_prop,
                                                 vout.d_logits,
                                                 /*logits_on_device=*/true,
                                                 vout.d_h_nextn,
                                                 /*h_nextn_on_device=*/true,
                                                 msp,
                                                 &vres,
                                                 rng_state,
                                                 stream)) {
                return set_err(err_out, "MtpDrafter::verify_and_accept failed (eff_steps==0)");
            }
            active_session_tokens_.push_back(anchor_tok);
            if (!copy_h_nextn_d2h(vout.d_h_nextn, &h_anchor_h_nextn_, err_out)) {
                return false;
            }
            const int32_t tok = vres.emitted_tokens[0];
            all_tokens->push_back(tok);
            if (msp.has_penalties()) {
                (void)mtp_drafter_->add_penalty_tokens(&tok, 1U, stream);
            }
            ++tm->predicted_n;
            if (!emit_token(sink, tok, &stopped_by_sink)) {
                break;
            }
            anchor_tok = vres.bonus_token;
            anchor_pos = confirmed_pos;
            continue;
        }

        const auto ts0 = std::chrono::steady_clock::now();
        MtpDraftProposal prop{};
        if (eff_steps > 0U) {
            if (!mtp_drafter_->draft(anchor_tok,
                                     anchor_pos,
                                     h_anchor_h_nextn_.data(),
                                     /*h_is_on_device=*/false,
                                     &prop,
                                     msp,
                                     eff_steps,
                                     stream)) {
                return set_err(err_out, "MtpDrafter::draft failed");
            }
        }
        const auto ts1 = std::chrono::steady_clock::now();

        verify_toks.clear();
        verify_toks.push_back(anchor_tok);
        for (uint32_t i = 0; i < prop.num_drafts; ++i) {
            verify_toks.push_back(prop.tokens[i]);
        }
        const uint32_t width = static_cast<uint32_t>(verify_toks.size());

        DecodeOutputs vout{};
        if (!engine_->forward_decode_tokens(verify_toks.data(),
                                            width,
                                            &vout,
                                            /*defer_gdn_commit=*/(width > 1U),
                                            HcPrecisionMode::kAutoLlamaCpp,
                                            err_out)) {
            if (overlapped_started) {
                (void)engine_->finish_overlapped_expert_adapt();
            }
            return false;
        }
        if (overlapped_started) {
            (void)engine_->finish_overlapped_expert_adapt();
            overlapped_started = false;
        }
        const auto ts2 = std::chrono::steady_clock::now();

        MtpVerifyResult vres{};
        if (!mtp_drafter_->verify_and_accept(anchor_tok,
                                             anchor_pos,
                                             h_anchor_h_nextn_.data(),
                                             /*anchor_h_on_device=*/false,
                                             prop,
                                             vout.d_logits,
                                             /*logits_on_device=*/true,
                                             vout.d_h_nextn,
                                             /*h_nextn_on_device=*/true,
                                             msp,
                                             &vres,
                                             rng_state,
                                             stream)) {
            return set_err(err_out, "MtpDrafter::verify_and_accept failed");
        }
        const auto ts3 = std::chrono::steady_clock::now();

        tm->draft_n += vres.num_drafts_submitted;
        tm->draft_n_accepted += vres.num_drafts_accepted;

        const uint32_t confirmed_pos = anchor_pos + 1U + vres.num_drafts_accepted;
        if (vres.num_rejected > 0U) {
            if (!engine_->rollback_to(confirmed_pos)) {
                return set_err(err_out, "Engine::rollback_to failed after MTP reject");
            }
        } else if (width > 1U) {
            if (!engine_->commit_pending_state()) {
                return set_err(err_out, "Engine::commit_pending_state failed after full MTP accept");
            }
        }

        for (uint32_t i = 0; i <= vres.num_drafts_accepted; ++i) {
            active_session_tokens_.push_back(verify_toks[i]);
        }

        const float* d_next_h =
            vout.d_h_nextn + static_cast<std::size_t>(vres.num_drafts_accepted) * kHcTotalWidth;
        if (!copy_h_nextn_d2h(d_next_h, &h_anchor_h_nextn_, err_out)) {
            return false;
        }
        const auto ts4 = std::chrono::steady_clock::now();
        sum_draft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        sum_eng_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        sum_acc_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
        sum_rb_ms += std::chrono::duration<double, std::milli>(ts4 - ts3).count();
        ++verify_steps;

        int32_t next_anchor_tok = vres.bonus_token;
        int32_t emitted_batch[kMaxVerifyTokens]{};
        uint32_t emitted_batch_n = 0U;
        for (uint32_t k = 0; k < vres.num_emitted; ++k) {
            if (tm->predicted_n >= static_cast<uint32_t>(max_tokens)) {
                break;
            }
            int32_t tok = vres.emitted_tokens[k];
            if (in_thinking) {
                if (tok == think_end_id) {
                    in_thinking = false;
                } else if (think_budget > 0U && (k + 1U == vres.num_emitted) &&
                           think_tokens >= think_budget) {
                    tok = think_end_id;
                    next_anchor_tok = think_end_id;
                    in_thinking = false;
                } else {
                    ++think_tokens;
                }
            }
            all_tokens->push_back(tok);
            if (emitted_batch_n < kMaxVerifyTokens) {
                emitted_batch[emitted_batch_n++] = tok;
            }
            ++tm->predicted_n;
            if (!emit_token(sink, tok, &stopped_by_sink)) {
                break;
            }
        }
        if (msp.has_penalties() && emitted_batch_n > 0U) {
            (void)mtp_drafter_->add_penalty_tokens(emitted_batch, emitted_batch_n, stream);
        }

        anchor_tok = next_anchor_tok;
        anchor_pos = confirmed_pos;
    }

    (void)engine_->commit_pending_state();
    // M10.3 [P1-1]: Flush remaining confirmed catch-up tokens into blk.40 VRAM/host KV so
    // `mtp_drafter_->true_kv_len() == active_session_tokens_.size()` on turn 2..N Fast Path 1!
    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
        (void)mtp_drafter_->flush_catchup_kv(stream);
    }
    if (h_anchor_h_nextn_.size() == kHcTotalWidth) {
        active_last_h_nextn_ = h_anchor_h_nextn_;
    }
    const auto t1 = std::chrono::steady_clock::now();
    tm->predicted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tm->hit_max_tokens = (!stopped_by_sink && tm->predicted_n >= static_cast<uint32_t>(max_tokens));
    if (cfg_.log_timings_stderr && verify_steps > 0U) {
        const auto ec_stats1 = engine_->expert_cache().stats();
        const auto eng_tel1 = engine_->telemetry();
        const uint64_t dhits = ec_stats1.vram_hits - ec_stats0.vram_hits;
        const uint64_t dlook = ec_stats1.routed_queries - ec_stats0.routed_queries;
        const double hit_pct = (dlook > 0U) ? (100.0 * static_cast<double>(dhits) / static_cast<double>(dlook)) : 0.0;
        const double d_vnni = (eng_tel1.total_cpu_vnni_ms - eng_tel0.total_cpu_vnni_ms) / verify_steps;
        const double d_db = (eng_tel1.total_doorbell_wait_ms - eng_tel0.total_doorbell_wait_ms) / verify_steps;
        std::fprintf(stderr,
                     "  [mtp-prof] steps=%u dr=%.1f eng=%.1f(vnni=%.1f db=%.1f) acc=%.1f rb=%.1f ms/step | slots=%u hit=%.1f%% (%llu/%llu) fg=%llu eg=%llu\n",
                     verify_steps,
                     sum_draft_ms / verify_steps,
                     sum_eng_ms / verify_steps,
                     d_vnni,
                     d_db,
                     sum_acc_ms / verify_steps,
                     sum_rb_ms / verify_steps,
                     engine_->expert_cache().max_active_slots(),
                     hit_pct,
                     static_cast<unsigned long long>(dhits),
                     static_cast<unsigned long long>(dlook),
                     static_cast<unsigned long long>(eng_tel1.full_graph_launches - eng_tel0.full_graph_launches),
                     static_cast<unsigned long long>(eng_tel1.eager_steps - eng_tel0.eager_steps));
    }
    return true;
}

bool ExcaliburBackend::vision_enabled() const noexcept {
    return (engine_ != nullptr && engine_->is_initialized() && engine_->vision_enabled());
}

bool ExcaliburBackend::validate_multimodal_images(const ChatGenerationRequest& req,
                                                  int* http_status_out,
                                                  std::string* err_out) const {
    if (req.images.empty()) {
        return true;
    }
    if (!vision_enabled()) {
        if (http_status_out != nullptr) *http_status_out = 400;
        return set_err(
            err_out,
            "Vision is disabled on this server (start with --mmproj <path> --vision dynamic)");
    }
    if (req.images.size() > kVisionMaxImagesPerRequest) {
        if (http_status_out != nullptr) *http_status_out = 400;
        return set_err(err_out, "Too many images in a single request (max 8)");
    }
    const VisionEncoder* venc = engine_->vision_encoder();
    const uint32_t total_slots = engine_->expert_cache().total_slots();
    for (std::size_t i = 0; i < req.images.size(); ++i) {
        const auto& img = req.images[i];
        if (img.bytes.empty()) {
            if (http_status_out != nullptr) *http_status_out = 400;
            return set_err(err_out, "Empty image payload at index " + std::to_string(i));
        }
        if (img.bytes.size() > kVisionMaxHttpImageBytes) {
            if (http_status_out != nullptr) *http_status_out = 413;
            return set_err(err_out, "Image payload exceeds 16 MiB limit at index " + std::to_string(i));
        }
        uint32_t img_w = 0U;
        uint32_t img_h = 0U;
        std::string dec_err;
        if (!vision_probe_image_memory(img.bytes.data(), img.bytes.size(), &img_w, &img_h, &dec_err)) {
            if (http_status_out != nullptr) {
                const bool too_big =
                    (dec_err.find("exceed") != std::string::npos ||
                     dec_err.find("too large") != std::string::npos);
                *http_status_out = too_big ? 413 : 400;
            }
            return set_err(err_out, "Invalid image[" + std::to_string(i) + "] header: " + dec_err);
        }
        if (venc != nullptr) {
            const std::size_t req_vram = venc->required_vram_bytes_for_image(img_w, img_h);
            const uint32_t need_slots = static_cast<uint32_t>(
                (req_vram + kTrunkExpertStrideBytes - 1U) / kTrunkExpertStrideBytes);
            if (req_vram == 0U || need_slots == 0U || need_slots >= total_slots) {
                if (http_status_out != nullptr) *http_status_out = 413;
                return set_err(err_out,
                               "Image[" + std::to_string(i) + "] exceeds transient VRAM borrow capacity");
            }
        }
    }
    return true;
}

void ExcaliburBackend::clear_vision_session_state() noexcept {
    active_session_has_vision_ = false;
    active_session_image_spans_.clear();
    active_vision_checkpoints_.clear();
    active_vision_checkpoints_.shrink_to_fit();
}

void ExcaliburBackend::capture_vision_checkpoint(bool mtp_kv_synced) noexcept {
    if (engine_ == nullptr || !engine_->is_initialized()) {
        return;
    }
    const uint32_t cur_seq = engine_->seq_len();
    if (cur_seq == 0U) {
        return;
    }
    VisionSessionCheckpoint vckpt{};
    if (!engine_->capture_recurrent_checkpoint(&vckpt.eng_ckpt)) {
        return;
    }
    if (mtp_kv_synced &&
        mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        mtp_drafter_->true_kv_len() == cur_seq &&
        active_last_h_nextn_.size() == kHcTotalWidth) {
        vckpt.last_h_nextn = active_last_h_nextn_;
        vckpt.mtp_kv_synced = mtp_drafter_->capture_indexer_tail(
            cur_seq, &vckpt.mtp_idx_tail, &vckpt.mtp_idx_pos4d, engine_->compute_stream());
    }
    for (auto& existing : active_vision_checkpoints_) {
        if (existing.eng_ckpt.seq_len == cur_seq) {
            existing = std::move(vckpt);
            return;
        }
    }
    if (active_vision_checkpoints_.size() >= kMaxVisionCheckpoints) {
        active_vision_checkpoints_.erase(active_vision_checkpoints_.begin());
    }
    active_vision_checkpoints_.push_back(std::move(vckpt));
}

bool ExcaliburBackend::run_multimodal_plan_with_mtp(const MultimodalPromptPlan& plan,
                                                    bool feed_mtp,
                                                    std::vector<float>* carry_prev_h_nextn,
                                                    DecodeOutputs* out_last,
                                                    bool* out_mtp_synced,
                                                    std::string* err_out) {
    if (out_mtp_synced != nullptr) {
        *out_mtp_synced = false;
    }
    if (!feed_mtp || mtp_drafter_ == nullptr || !mtp_drafter_->is_initialized() ||
        !engine_->prefill_pipeline_enabled()) {
        return engine_->prefill_multimodal(plan, out_last, nullptr, err_out);
    }

    const uint32_t total_n = static_cast<uint32_t>(plan.tokens.size());
    const uint32_t base_seq = engine_->seq_len();
    const int32_t base_delta = engine_->rope_pos_delta();
    const hipStream_t stream = engine_->compute_stream();

    if (total_n == 0U || plan.pos_4d.size() != static_cast<std::size_t>(total_n) * 4U) {
        return set_err(err_out, "run_multimodal_plan_with_mtp: invalid MultimodalPromptPlan");
    }
    if (base_seq + total_n > engine_->state_manager().max_seq_len()) {
        return set_err(err_out, "run_multimodal_plan_with_mtp: sequence exceeds max_seq_len");
    }

    const bool need_cold_slab =
        (base_seq + total_n) > engine_->state_manager().vram_kv_window();
    engine_->begin_prefill_session(need_cold_slab, total_n);
    struct MmPfSessionGuard {
        Engine* eng = nullptr;
        bool adapt = false;
        ~MmPfSessionGuard() noexcept {
            if (eng != nullptr) {
                eng->end_prefill_session(adapt);
            }
        }
    } pf_guard{engine_, false};

    const uint32_t eff_chunk = std::max<uint32_t>(1U, engine_->prefill_scratch().max_chunk_tokens);
    const uint32_t eff_macro = std::max<uint32_t>(eff_chunk, engine_->prefill_scratch().max_macro_tokens);

    auto delta_at = [&](uint32_t idx) noexcept -> int32_t {
        int32_t d = 0;
        for (const auto& sp : plan.image_spans) {
            if (sp.n_tokens == 0U) continue;
            if (sp.start_index + sp.n_tokens <= idx) {
                const int32_t adv = static_cast<int32_t>(std::max(sp.grid_x, sp.grid_y));
                d += static_cast<int32_t>(sp.n_tokens) - adv;
            }
        }
        return d;
    };

    struct MmPiece {
        uint32_t beg = 0;
        uint32_t end = 0;
        bool is_text_macro = false;
        int32_t rope_pos_delta = 0;
    };
    std::vector<MmPiece> pieces;

    auto push_non_macro = [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t p = r_beg; p < r_end; p += eff_chunk) {
            const uint32_t pe = std::min<uint32_t>(r_end, p + eff_chunk);
            pieces.push_back(MmPiece{p, pe, false, 0});
        }
    };

    auto check_text_gap_macro = [&](uint32_t g_beg, uint32_t g_end, int32_t* out_delta) -> bool {
        if (g_end <= g_beg || (g_end - g_beg) <= eff_chunk || eff_macro <= eff_chunk) {
            return false;
        }
        const int32_t seg_delta =
            static_cast<int32_t>(base_seq + g_beg) - plan.pos_4d[static_cast<std::size_t>(g_beg) * 4U];
        for (uint32_t i = g_beg; i < g_end; ++i) {
            const int32_t exp_p = static_cast<int32_t>(base_seq + i) - seg_delta;
            const std::size_t p_off = static_cast<std::size_t>(i) * 4U;
            if (plan.pos_4d[p_off + 0U] != exp_p ||
                plan.pos_4d[p_off + 1U] != exp_p ||
                plan.pos_4d[p_off + 2U] != exp_p ||
                plan.pos_4d[p_off + 3U] != exp_p) {
                return false;
            }
        }
        *out_delta = seg_delta;
        return true;
    };

    std::vector<std::pair<uint32_t, uint32_t>> img_ranges;
    img_ranges.reserve(plan.image_spans.size());
    for (const auto& sp : plan.image_spans) {
        if (sp.n_tokens == 0U) continue;
        if (sp.start_index > total_n || sp.n_tokens > (total_n - sp.start_index)) {
            return set_err(err_out, "run_multimodal_plan_with_mtp: image span out of bounds");
        }
        img_ranges.emplace_back(sp.start_index, sp.start_index + sp.n_tokens);
    }
    std::sort(img_ranges.begin(), img_ranges.end());

    uint32_t cursor = 0U;
    uint32_t pending_beg = total_n;
    auto flush_pending = [&](uint32_t pend_end) {
        if (pending_beg < pend_end) {
            push_non_macro(pending_beg, pend_end);
            pending_beg = total_n;
        }
    };
    auto handle_gap = [&](uint32_t g_beg, uint32_t g_end) {
        if (g_beg >= g_end) return;
        int32_t seg_delta = 0;
        if (check_text_gap_macro(g_beg, g_end, &seg_delta)) {
            flush_pending(g_beg);
            const uint32_t glen = g_end - g_beg;
            const uint32_t n_parts = (glen + eff_macro - 1U) / eff_macro;
            const uint32_t base_p = glen / n_parts;
            const uint32_t rem_p = glen % n_parts;
            uint32_t off = g_beg;
            for (uint32_t pi = 0U; pi < n_parts; ++pi) {
                const uint32_t cn = base_p + ((pi < rem_p) ? 1U : 0U);
                if (cn > eff_chunk) {
                    pieces.push_back(MmPiece{off, off + cn, true, seg_delta});
                } else {
                    push_non_macro(off, off + cn);
                }
                off += cn;
            }
        } else if (pending_beg == total_n) {
            pending_beg = g_beg;
        }
    };

    for (const auto& [ib, ie] : img_ranges) {
        if (ib > cursor) {
            handle_gap(cursor, ib);
        }
        if (pending_beg == total_n) {
            pending_beg = ib;
        }
        cursor = std::max(cursor, ie);
    }
    if (cursor < total_n) {
        handle_gap(cursor, total_n);
    }
    flush_pending(total_n);

    bool mtp_ok = (base_seq == 0U || (carry_prev_h_nextn != nullptr && carry_prev_h_nextn->size() == kHcTotalWidth));
    for (std::size_t pi = 0U; pi < pieces.size(); ++pi) {
        const MmPiece& pc = pieces[pi];
        const uint32_t pc_n = pc.end - pc.beg;
        const bool is_last = (pi + 1U == pieces.size());
        DecodeOutputs* pc_out = is_last ? out_last : nullptr;

        MultimodalPromptPlan sub{};
        if (pc.is_text_macro) {
            if (!engine_->prefill_tokens(plan.tokens.data() + pc.beg, pc_n, pc_out, nullptr, err_out)) {
                return false;
            }
        } else {
            sub.tokens.assign(plan.tokens.begin() + static_cast<std::ptrdiff_t>(pc.beg),
                              plan.tokens.begin() + static_cast<std::ptrdiff_t>(pc.end));
            sub.pos_4d.assign(plan.pos_4d.begin() + static_cast<std::ptrdiff_t>(pc.beg) * 4,
                              plan.pos_4d.begin() + static_cast<std::ptrdiff_t>(pc.end) * 4);
            sub.rope_pos_delta = delta_at(pc.end) - delta_at(pc.beg);
            for (const auto& sp : plan.image_spans) {
                if (sp.n_tokens == 0U) continue;
                const uint32_t s0 = sp.start_index;
                const uint32_t s1 = s0 + sp.n_tokens;
                const uint32_t ov0 = std::max(pc.beg, s0);
                const uint32_t ov1 = std::min(pc.end, s1);
                if (ov0 < ov1) {
                    MultimodalImageSpan sub_sp = sp;
                    sub_sp.start_index = ov0 - pc.beg;
                    sub_sp.n_tokens = ov1 - ov0;
                    if (sp.embeddings != nullptr) {
                        sub_sp.embeddings = sp.embeddings + static_cast<std::size_t>(ov0 - s0) * kHiddenDim;
                    }
                    sub.image_spans.push_back(sub_sp);
                }
            }
            if (!engine_->prefill_multimodal(sub, pc_out, nullptr, err_out,
                                             /*allow_macro_segmentation=*/false)) {
                return false;
            }
        }

        if (mtp_ok) {
            const float* d_all_h = engine_->last_prefill_h_nextn_dev();
            const uint32_t abs_pos = base_seq + pc.beg;
            const float* prev_ptr =
                (abs_pos > 0U && carry_prev_h_nextn != nullptr &&
                 carry_prev_h_nextn->size() == kHcTotalWidth)
                    ? carry_prev_h_nextn->data()
                    : nullptr;
            if (d_all_h == nullptr || (abs_pos > 0U && prev_ptr == nullptr)) {
                (void)mtp_drafter_->reset(stream);
                mtp_ok = false;
            } else {
                const float* d_last_row =
                    d_all_h + static_cast<std::size_t>(pc_n - 1U) * kHcTotalWidth;
                std::vector<float> next_carry;
                if (!copy_h_nextn_d2h(d_last_row, &next_carry, err_out)) {
                    return false;
                }
                mtp_drafter_->set_rope_pos_delta(pc.is_text_macro ? pc.rope_pos_delta : engine_->rope_pos_delta());
                const MultimodalImageSpan* sp_ptr =
                    (!pc.is_text_macro && !sub.image_spans.empty()) ? sub.image_spans.data() : nullptr;
                const uint32_t sp_cnt =
                    (!pc.is_text_macro) ? static_cast<uint32_t>(sub.image_spans.size()) : 0U;
                const int32_t* pos4d_ptr = pc.is_text_macro ? nullptr : sub.pos_4d.data();
                if (!mtp_drafter_->prefill_kv_fast_bf16_gpu(engine_->prefill_bf16_ctx(),
                                                            engine_->prefill_scratch(),
                                                            plan.tokens.data() + pc.beg,
                                                            d_all_h,
                                                            prev_ptr,
                                                            pc_n,
                                                            stream,
                                                            sp_ptr,
                                                            sp_cnt,
                                                            /*span_token_offset=*/0U,
                                                            pos4d_ptr)) {
                    (void)mtp_drafter_->reset(stream);
                    mtp_ok = false;
                } else if (carry_prev_h_nextn != nullptr) {
                    *carry_prev_h_nextn = std::move(next_carry);
                }
            }
        }
    }

    if (mtp_ok) {
        mtp_drafter_->set_rope_pos_delta(engine_->rope_pos_delta());
        mtp_ok = (mtp_drafter_->true_kv_len() == engine_->seq_len()) &&
                 (engine_->rope_pos_delta() == base_delta + plan.rope_pos_delta) &&
                 (carry_prev_h_nextn != nullptr && carry_prev_h_nextn->size() == kHcTotalWidth);
        if (!mtp_ok) {
            (void)mtp_drafter_->reset(stream);
        }
    }
    if (out_mtp_synced != nullptr) {
        *out_mtp_synced = mtp_ok;
    }
    pf_guard.adapt = true;
    return true;
}

bool ExcaliburBackend::run_prefill_multimodal(const ChatGenerationRequest& req,
                                              bool want_mtp,
                                              DecodeOutputs* out_last,
                                              std::vector<int32_t>* out_full_prompt_tokens,
                                              uint32_t* out_cache_n,
                                              uint32_t* out_prompt_n,
                                              double* out_prompt_ms,
                                              bool* out_mtp_kv_synced,
                                              std::string* err_out) {
    if (out_mtp_kv_synced != nullptr) {
        *out_mtp_kv_synced = false;
    }
    if (!engine_->vision_enabled()) {
        return set_err(err_out, "Vision is disabled on this server");
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<int32_t>> local_chunks;
    std::vector<uint32_t> local_order;
    const std::vector<std::vector<int32_t>>* text_chunks_ptr = &req.multimodal_text_chunks;
    const std::vector<uint32_t>* image_order_ptr = &req.multimodal_image_order;
    if (text_chunks_ptr->empty() || text_chunks_ptr->size() != image_order_ptr->size() + 1U) {
        if (!engine_->tokenizer().encode_chat_multimodal(
                req.messages, &local_chunks, &local_order, req.template_opts, err_out)) {
            return false;
        }
        text_chunks_ptr = &local_chunks;
        image_order_ptr = &local_order;
    }
    const auto& text_chunks = *text_chunks_ptr;
    const auto& image_order = *image_order_ptr;
    if (text_chunks.size() != image_order.size() + 1U || image_order.empty()) {
        return set_err(err_out, "run_prefill_multimodal: malformed multimodal chunks/image order");
    }
    for (uint32_t idx : image_order) {
        if (idx >= req.images.size()) {
            return set_err(err_out, "run_prefill_multimodal: image index out of bounds");
        }
    }

    const VisionEncoder* venc = engine_->vision_encoder();
    if (venc == nullptr || !venc->is_loaded()) {
        return set_err(err_out, "run_prefill_multimodal: VisionEncoder not loaded");
    }
    const auto& vhp = venc->hparams();
    const uint32_t valign = vhp.align_size();
    if (valign == 0U) {
        return set_err(err_out, "run_prefill_multimodal: invalid VisionEncoder align_size");
    }

    // 1. Cheaply probe unique image grid layouts (CPU header probe, zero GPU ViT encode!)
    //    to build exact expanded `full_tokens` and ordered `new_spans` before computing safe LCP.
    struct ProbedImgMeta {
        bool ready = false;
        uint32_t grid_x = 0;
        uint32_t grid_y = 0;
        uint32_t n_tokens = 0;
        std::size_t byte_size = 0;
        uint64_t content_hash = 0;
    };
    std::vector<ProbedImgMeta> probed(req.images.size());
    for (uint32_t idx : image_order) {
        if (probed[idx].ready) continue;
        const auto& img_in = req.images[idx];
        const uint64_t c_hash = resolve_image_content_hash(img_in);
        const std::size_t b_sz = img_in.bytes.size();

        bool matched_active = false;
        for (const auto& sp : active_session_image_spans_) {
            if (sp.content_hash == c_hash && sp.byte_size == b_sz && sp.n_tokens > 0U) {
                probed[idx].grid_x = sp.grid_x;
                probed[idx].grid_y = sp.grid_y;
                probed[idx].n_tokens = sp.n_tokens;
                probed[idx].byte_size = b_sz;
                probed[idx].content_hash = c_hash;
                probed[idx].ready = true;
                matched_active = true;
                break;
            }
        }
        if (!matched_active) {
            uint32_t src_w = 0U;
            uint32_t src_h = 0U;
            if (!vision_probe_image_memory(
                    img_in.bytes.data(), img_in.bytes.size(), &src_w, &src_h, err_out)) {
                return false;
            }
            const auto [rw, rh] = vision_smart_resize_dims(src_w, src_h, vhp);
            if (rw == 0U || rh == 0U || (rw % valign) != 0U || (rh % valign) != 0U) {
                return set_err(err_out, "run_prefill_multimodal: invalid smart-resized image dims");
            }
            probed[idx].grid_x = rw / valign;
            probed[idx].grid_y = rh / valign;
            probed[idx].n_tokens = probed[idx].grid_x * probed[idx].grid_y;
            probed[idx].byte_size = b_sz;
            probed[idx].content_hash = c_hash;
            probed[idx].ready = true;
        }
    }

    std::size_t est_tokens = 0U;
    for (const auto& ch : text_chunks) est_tokens += ch.size();
    for (uint32_t idx : image_order) est_tokens += 2U + probed[idx].n_tokens;

    const uint32_t max_seq = engine_->state_manager().max_seq_len();
    if (est_tokens == 0U || est_tokens >= max_seq) {
        return set_err(err_out, "run_prefill_multimodal: prompt length out of bounds");
    }

    std::vector<int32_t> full_tokens;
    full_tokens.reserve(est_tokens);
    std::vector<MultimodalImageSpanMeta> new_spans;
    new_spans.reserve(image_order.size());
    int32_t cum_delta = 0;

    for (std::size_t ci = 0U; ci < text_chunks.size(); ++ci) {
        const auto& ch = text_chunks[ci];
        full_tokens.insert(full_tokens.end(), ch.begin(), ch.end());
        if (ci < image_order.size()) {
            const auto& pm = probed[image_order[ci]];
            MultimodalImageSpanMeta sp{};
            sp.token_start = static_cast<uint32_t>(full_tokens.size());
            sp.pad_start = sp.token_start + 1U;
            sp.n_tokens = pm.n_tokens;
            sp.token_end = sp.pad_start + sp.n_tokens + 1U;
            sp.grid_x = pm.grid_x;
            sp.grid_y = pm.grid_y;
            sp.byte_size = pm.byte_size;
            sp.content_hash = pm.content_hash;
            const int32_t adv = static_cast<int32_t>(std::max(pm.grid_x, pm.grid_y));
            cum_delta += static_cast<int32_t>(pm.n_tokens) - adv;
            sp.rope_pos_delta_after = cum_delta;
            new_spans.push_back(sp);

            full_tokens.push_back(kQwen4VisionStartTokenId);
            full_tokens.insert(full_tokens.end(), pm.n_tokens, kQwen4ImagePadTokenId);
            full_tokens.push_back(kQwen4VisionEndTokenId);
        }
    }

    // 2. Compute safe multimodal LCP (strict image span & content-hash match, zero bisection)
    //    and either continue in-place (`lcp == active_n`) or roll back to exact recurrent checkpoint.
    const hipStream_t stream = engine_->compute_stream();
    uint32_t reuse_pos = 0U;
    std::size_t reuse_matched_images = 0U;
    bool mtp_kv_synced = false;

    if (active_session_has_vision_ &&
        engine_->session_has_vision() &&
        !active_session_tokens_.empty() &&
        engine_->seq_len() == active_session_tokens_.size()) {
        const uint32_t active_n = static_cast<uint32_t>(active_session_tokens_.size());
        const SafeMultimodalLcpResult safe = compute_safe_multimodal_lcp(
            active_session_tokens_, active_session_image_spans_, full_tokens, new_spans);

        if (safe.lcp == active_n && safe.lcp > 0U) {
            // Fast path A: exact full-length in-place live continuation
            reuse_pos = active_n;
            reuse_matched_images = safe.matched_images;
            if (want_mtp && mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
                if (mtp_drafter_->true_kv_len() < reuse_pos &&
                    mtp_drafter_->pending_catchup_count() > 0U) {
                    (void)mtp_drafter_->flush_catchup_kv(stream);
                }
                mtp_kv_synced = (mtp_drafter_->true_kv_len() == reuse_pos) &&
                                (active_last_h_nextn_.size() == kHcTotalWidth);
                if (mtp_kv_synced) {
                    mtp_drafter_->set_rope_pos_delta(engine_->rope_pos_delta());
                }
            }
        } else if (safe.lcp > 0U && safe.lcp < active_n) {
            // Fast path B (M10.4b P0-2 + M10.4c P0-3): partial LCP rollback via exact checkpoint
            const VisionSessionCheckpoint* best_ckpt = nullptr;
            for (const auto& vckpt : active_vision_checkpoints_) {
                const auto& ckpt = vckpt.eng_ckpt;
                if (ckpt.seq_len == 0U || ckpt.seq_len > safe.lcp) {
                    continue;
                }
                bool bisects_img = false;
                uint32_t ckpt_imgs = 0U;
                int32_t expected_delta = 0;
                for (const auto& ns : new_spans) {
                    if (ns.token_start < ckpt.seq_len && ckpt.seq_len < ns.token_end) {
                        bisects_img = true;
                        break;
                    }
                    if (ns.token_end <= ckpt.seq_len) {
                        ++ckpt_imgs;
                        expected_delta = ns.rope_pos_delta_after;
                    }
                }
                if (bisects_img ||
                    ckpt.rope_pos_delta != expected_delta ||
                    ckpt.has_vision != (ckpt_imgs > 0U)) {
                    continue;
                }
                if (best_ckpt == nullptr || ckpt.seq_len > best_ckpt->eng_ckpt.seq_len) {
                    best_ckpt = &vckpt;
                }
            }

            if (best_ckpt != nullptr) {
                if (want_mtp && best_ckpt->mtp_kv_synced &&
                    mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                    mtp_drafter_->true_kv_len() < best_ckpt->eng_ckpt.seq_len &&
                    mtp_drafter_->pending_catchup_count() > 0U) {
                    (void)mtp_drafter_->flush_catchup_kv(stream);
                }
                if (engine_->rollback_to_recurrent_checkpoint(best_ckpt->eng_ckpt)) {
                    reuse_pos = best_ckpt->eng_ckpt.seq_len;
                    if (want_mtp && mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
                        if (best_ckpt->mtp_kv_synced &&
                            best_ckpt->last_h_nextn.size() == kHcTotalWidth &&
                            mtp_drafter_->true_kv_len() >= reuse_pos &&
                            mtp_drafter_->rollback_kv_to(reuse_pos, stream) &&
                            mtp_drafter_->restore_indexer_tail(
                                reuse_pos, best_ckpt->mtp_idx_tail, best_ckpt->mtp_idx_pos4d, stream)) {
                            mtp_drafter_->set_rope_pos_delta(best_ckpt->eng_ckpt.rope_pos_delta);
                            active_last_h_nextn_ = best_ckpt->last_h_nextn;
                            mtp_kv_synced = true;
                        } else {
                            (void)mtp_drafter_->reset(stream);
                            active_last_h_nextn_.clear();
                            mtp_kv_synced = false;
                        }
                    } else {
                        if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
                            (void)mtp_drafter_->reset(stream);
                        }
                        active_last_h_nextn_.clear();
                        mtp_kv_synced = false;
                    }
                    active_session_tokens_.resize(reuse_pos);
                    while (!active_session_image_spans_.empty() &&
                           active_session_image_spans_.back().token_end > reuse_pos) {
                        active_session_image_spans_.pop_back();
                    }
                    reuse_matched_images = active_session_image_spans_.size();
                    active_session_has_vision_ = (reuse_matched_images > 0U);
                    active_vision_checkpoints_.erase(
                        std::remove_if(active_vision_checkpoints_.begin(),
                                       active_vision_checkpoints_.end(),
                                       [reuse_pos](const VisionSessionCheckpoint& c) {
                                           return c.eng_ckpt.seq_len > reuse_pos;
                                       }),
                        active_vision_checkpoints_.end());
                }
            }
        }
    }

    // 3. Incremental suffix prefill (both full-length live continuation & partial LCP rollback)
    if (reuse_pos > 0U) {
        const uint32_t chunk_start =
            (reuse_matched_images == 0U) ? 0U : new_spans[reuse_matched_images - 1U].token_end;
        if (reuse_pos < chunk_start ||
            reuse_pos - chunk_start > text_chunks[reuse_matched_images].size()) {
            return set_err(err_out, "run_prefill_multimodal: internal suffix slice out of range");
        }
        const std::size_t reuse_tail_offset = reuse_pos - chunk_start;

        std::vector<std::vector<int32_t>> suf_chunks;
        suf_chunks.reserve(text_chunks.size() - reuse_matched_images);
        {
            const auto& first = text_chunks[reuse_matched_images];
            suf_chunks.emplace_back(first.begin() + static_cast<std::ptrdiff_t>(reuse_tail_offset),
                                    first.end());
            for (std::size_t ci = reuse_matched_images + 1U; ci < text_chunks.size(); ++ci) {
                suf_chunks.push_back(text_chunks[ci]);
            }
        }

        const std::size_t new_img_count = image_order.size() - reuse_matched_images;
        uint32_t prompt_n = 0U;
        if (new_img_count == 0U) {
            const auto& suf_toks = suf_chunks[0];
            if (suf_toks.empty()) {
                return set_err(err_out, "run_prefill_multimodal: empty follow-up suffix");
            }
            const uint32_t suf_n = static_cast<uint32_t>(suf_toks.size());
            if (reuse_pos + suf_n >= max_seq) {
                return set_err(err_out, "run_prefill_multimodal: follow-up exceeds max_seq_len");
            }
            bool feed_mtp = want_mtp && mtp_kv_synced &&
                            mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                            (active_last_h_nextn_.size() == kHcTotalWidth);
            if (feed_mtp) {
                mtp_drafter_->set_rope_pos_delta(engine_->rope_pos_delta());
                std::vector<float> carry_prev = active_last_h_nextn_;
                const uint32_t max_macro =
                    std::max<uint32_t>(kPrefillMtpChunkTokens, engine_->prefill_max_macro_tokens());
                const bool use_fast_gpu_mtp = engine_->prefill_pipeline_enabled() && (max_macro >= 1024U);
                const uint32_t step_cap = use_fast_gpu_mtp ? max_macro : kPrefillMtpChunkTokens;
                const uint32_t n_parts = (suf_n + step_cap - 1U) / step_cap;
                const uint32_t base_p = suf_n / n_parts;
                const uint32_t rem_p = suf_n % n_parts;
                const bool use_pf_session = engine_->prefill_pipeline_enabled() && (base_p >= 32U);
                const bool span_needs_cold =
                    (reuse_pos + suf_n) > engine_->state_manager().vram_kv_window();
                if (use_pf_session) {
                    engine_->begin_prefill_session(span_needs_cold, suf_n);
                }
                struct SufPfGuard {
                    Engine* eng = nullptr;
                    bool active = false;
                    bool adapt = false;
                    ~SufPfGuard() noexcept {
                        if (active && eng != nullptr) {
                            eng->end_prefill_session(adapt);
                        }
                    }
                } pf_guard{engine_, use_pf_session, (suf_n > 1024U)};

                uint32_t rel = 0U;
                for (uint32_t pi = 0U; pi < n_parts; ++pi) {
                    const uint32_t chunk_n = base_p + ((pi < rem_p) ? 1U : 0U);
                    const bool is_last = (pi + 1U == n_parts);
                    const int32_t* chunk_ptr = suf_toks.data() + rel;
                    DecodeOutputs* chunk_out = is_last ? out_last : nullptr;

                    const bool fast_chunk = feed_mtp && use_fast_gpu_mtp && (chunk_n >= 32U);
                    float* chunk_nextn_ptr = nullptr;
                    if (feed_mtp && !fast_chunk) {
                        h_prefill_nextn_scratch_.resize(
                            static_cast<std::size_t>(chunk_n) * kHcTotalWidth);
                        chunk_nextn_ptr = h_prefill_nextn_scratch_.data();
                    }
                    if (!engine_->prefill_tokens(chunk_ptr, chunk_n, chunk_out, chunk_nextn_ptr, err_out)) {
                        pf_guard.adapt = false;
                        return false;
                    }
                    if (feed_mtp) {
                        const float* prev_ptr =
                            (carry_prev.size() == kHcTotalWidth) ? carry_prev.data() : nullptr;
                        if (fast_chunk && engine_->last_prefill_h_nextn_dev() != nullptr) {
                            const float* d_all_h = engine_->last_prefill_h_nextn_dev();
                            const float* d_last_row =
                                d_all_h + static_cast<std::size_t>(chunk_n - 1U) * kHcTotalWidth;
                            std::vector<float> next_carry;
                            if (!copy_h_nextn_d2h(d_last_row, &next_carry, err_out)) {
                                pf_guard.adapt = false;
                                return false;
                            }
                            if (!mtp_drafter_->prefill_kv_fast_bf16_gpu(engine_->prefill_bf16_ctx(),
                                                                        engine_->prefill_scratch(),
                                                                        chunk_ptr,
                                                                        d_all_h,
                                                                        prev_ptr,
                                                                        chunk_n,
                                                                        stream)) {
                                (void)mtp_drafter_->reset(stream);
                                feed_mtp = false;
                                mtp_kv_synced = false;
                            } else {
                                carry_prev = std::move(next_carry);
                            }
                        } else {
                            if (!mtp_drafter_->prefill_kv_append(chunk_ptr,
                                                                 chunk_nextn_ptr,
                                                                 prev_ptr,
                                                                 /*h_is_on_device=*/false,
                                                                 chunk_n,
                                                                 stream)) {
                                (void)mtp_drafter_->reset(stream);
                                feed_mtp = false;
                                mtp_kv_synced = false;
                            } else {
                                const float* last_row =
                                    chunk_nextn_ptr +
                                    static_cast<std::size_t>(chunk_n - 1U) * kHcTotalWidth;
                                carry_prev.assign(last_row, last_row + kHcTotalWidth);
                            }
                        }
                    }
                    rel += chunk_n;
                }
                if (feed_mtp && carry_prev.size() == kHcTotalWidth &&
                    mtp_drafter_->true_kv_len() == reuse_pos + suf_n) {
                    active_last_h_nextn_ = std::move(carry_prev);
                    mtp_kv_synced = true;
                } else {
                    active_last_h_nextn_.clear();
                    mtp_kv_synced = false;
                }
            } else {
                // M10.4a scalar rope_pos_delta Macro-Batch handles post-vision text suffix directly!
                if (!engine_->prefill_tokens(suf_toks.data(),
                                             suf_n,
                                             out_last,
                                             nullptr,
                                             err_out)) {
                    return false;
                }
                active_last_h_nextn_.clear();
                mtp_kv_synced = false;
            }
            active_session_tokens_.insert(active_session_tokens_.end(),
                                          suf_toks.begin(),
                                          suf_toks.end());
            prompt_n = suf_n;
        } else {
            std::vector<VisionEncodedImage> encoded_unique(req.images.size());
            std::vector<bool> encoded_done(req.images.size(), false);
            std::vector<const VisionEncodedImage*> new_ptrs;
            new_ptrs.reserve(new_img_count);
            for (std::size_t k = 0U; k < new_img_count; ++k) {
                const uint32_t idx = image_order[reuse_matched_images + k];
                if (!encoded_done[idx]) {
                    const auto& img_in = req.images[idx];
                    if (!engine_->encode_image_memory(img_in.bytes.data(),
                                                      img_in.bytes.size(),
                                                      &encoded_unique[idx],
                                                      err_out)) {
                        return false;
                    }
                    encoded_done[idx] = true;
                }
                new_ptrs.push_back(&encoded_unique[idx]);
            }
            const int32_t logical_start_i32 =
                static_cast<int32_t>(reuse_pos) - engine_->rope_pos_delta();
            if (logical_start_i32 < 0) {
                return set_err(err_out, "run_prefill_multimodal: negative logical_start_pos");
            }
            MultimodalPromptPlan suf_plan{};
            if (!build_multimodal_prompt_plan(suf_chunks,
                                              new_ptrs,
                                              static_cast<uint32_t>(logical_start_i32),
                                              &suf_plan,
                                              err_out)) {
                return false;
            }
            if (reuse_pos + suf_plan.tokens.size() >= max_seq) {
                return set_err(err_out, "run_prefill_multimodal: multimodal follow-up exceeds max_seq_len");
            }
            const bool feed_mtp = want_mtp && mtp_kv_synced &&
                                  mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                                  (active_last_h_nextn_.size() == kHcTotalWidth);
            std::vector<float> carry_prev = feed_mtp ? active_last_h_nextn_ : std::vector<float>{};
            if (!run_multimodal_plan_with_mtp(
                    suf_plan, feed_mtp, &carry_prev, out_last, &mtp_kv_synced, err_out)) {
                return false;
            }
            if (mtp_kv_synced && carry_prev.size() == kHcTotalWidth) {
                active_last_h_nextn_ = std::move(carry_prev);
            } else {
                active_last_h_nextn_.clear();
                mtp_kv_synced = false;
            }
            int32_t cur_delta = active_session_image_spans_.empty()
                                    ? 0
                                    : active_session_image_spans_.back().rope_pos_delta_after;
            for (std::size_t k = 0U; k < suf_plan.image_spans.size(); ++k) {
                const auto& sp = suf_plan.image_spans[k];
                const auto& img_in = req.images[image_order[reuse_matched_images + k]];
                MultimodalImageSpanMeta meta{};
                meta.pad_start = reuse_pos + sp.start_index;
                meta.token_start = meta.pad_start - 1U;
                meta.n_tokens = sp.n_tokens;
                meta.token_end = meta.pad_start + sp.n_tokens + 1U;
                meta.grid_x = sp.grid_x;
                meta.grid_y = sp.grid_y;
                meta.byte_size = img_in.bytes.size();
                meta.content_hash = resolve_image_content_hash(img_in);
                const int32_t adv = static_cast<int32_t>(std::max(sp.grid_x, sp.grid_y));
                cur_delta += static_cast<int32_t>(sp.n_tokens) - adv;
                meta.rope_pos_delta_after = cur_delta;
                active_session_image_spans_.push_back(meta);
            }
            active_session_has_vision_ = !active_session_image_spans_.empty();
            active_session_tokens_.insert(active_session_tokens_.end(),
                                          suf_plan.tokens.begin(),
                                          suf_plan.tokens.end());
            prompt_n = static_cast<uint32_t>(suf_plan.tokens.size());
        }

        capture_vision_checkpoint(mtp_kv_synced);
        const auto t1 = std::chrono::steady_clock::now();
        if (out_full_prompt_tokens != nullptr) *out_full_prompt_tokens = active_session_tokens_;
        if (out_cache_n != nullptr) *out_cache_n = reuse_pos;
        if (out_prompt_n != nullptr) *out_prompt_n = prompt_n;
        if (out_prompt_ms != nullptr) {
            *out_prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (out_mtp_kv_synced != nullptr) *out_mtp_kv_synced = mtp_kv_synced;
        return true;
    }

    // 4. Cold multimodal session: clean reset (isolated from pure-text PrefixCache)
    if (prefix_cache_ != nullptr) {
        prefix_cache_->flush_deferred_bg_copy();
    }
    if (!engine_->reset_session()) {
        return set_err(err_out, "Engine::reset_session failed before multimodal prefill");
    }
    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
        if (!mtp_drafter_->reset(stream)) {
            return set_err(err_out, "MtpDrafter::reset failed before multimodal prefill");
        }
        mtp_kv_synced = true;
    }
    active_session_tokens_.clear();
    clear_vision_session_state();
    active_last_h_nextn_.clear();

    std::vector<VisionEncodedImage> encoded_unique(req.images.size());
    std::vector<bool> encoded_done(req.images.size(), false);
    std::vector<const VisionEncodedImage*> ordered_ptrs;
    ordered_ptrs.reserve(image_order.size());

    for (uint32_t idx : image_order) {
        if (!encoded_done[idx]) {
            const auto& img_in = req.images[idx];
            if (!engine_->encode_image_memory(img_in.bytes.data(),
                                              img_in.bytes.size(),
                                              &encoded_unique[idx],
                                              err_out)) {
                return false;
            }
            encoded_done[idx] = true;
        }
        ordered_ptrs.push_back(&encoded_unique[idx]);
    }

    MultimodalPromptPlan plan{};
    if (!build_multimodal_prompt_plan(text_chunks, ordered_ptrs, /*start_logical_pos=*/0U, &plan, err_out)) {
        return false;
    }
    if (plan.tokens.empty() || plan.tokens.size() >= max_seq) {
        return set_err(err_out, "run_prefill_multimodal: prompt length out of bounds");
    }
    const bool feed_mtp = want_mtp && mtp_kv_synced &&
                          mtp_drafter_ != nullptr && mtp_drafter_->is_initialized();
    std::vector<float> carry_prev;
    if (!run_multimodal_plan_with_mtp(
            plan, feed_mtp, &carry_prev, out_last, &mtp_kv_synced, err_out)) {
        return false;
    }
    if (mtp_kv_synced && carry_prev.size() == kHcTotalWidth) {
        active_last_h_nextn_ = std::move(carry_prev);
    } else {
        active_last_h_nextn_.clear();
        mtp_kv_synced = false;
    }

    active_session_tokens_ = plan.tokens;
    active_session_has_vision_ = true;
    active_session_image_spans_.reserve(plan.image_spans.size());
    int32_t cold_delta = 0;
    for (std::size_t k = 0U; k < plan.image_spans.size(); ++k) {
        const auto& sp = plan.image_spans[k];
        const auto& img_in = req.images[image_order[k]];
        MultimodalImageSpanMeta meta{};
        meta.pad_start = sp.start_index;
        meta.token_start = sp.start_index - 1U;
        meta.n_tokens = sp.n_tokens;
        meta.token_end = sp.start_index + sp.n_tokens + 1U;
        meta.grid_x = sp.grid_x;
        meta.grid_y = sp.grid_y;
        meta.byte_size = img_in.bytes.size();
        meta.content_hash = resolve_image_content_hash(img_in);
        const int32_t adv = static_cast<int32_t>(std::max(sp.grid_x, sp.grid_y));
        cold_delta += static_cast<int32_t>(sp.n_tokens) - adv;
        meta.rope_pos_delta_after = cold_delta;
        active_session_image_spans_.push_back(meta);
    }
    capture_vision_checkpoint(mtp_kv_synced);

    const auto t1 = std::chrono::steady_clock::now();
    if (out_full_prompt_tokens != nullptr) *out_full_prompt_tokens = active_session_tokens_;
    if (out_cache_n != nullptr) *out_cache_n = 0U;
    if (out_prompt_n != nullptr) *out_prompt_n = static_cast<uint32_t>(plan.tokens.size());
    if (out_prompt_ms != nullptr) {
        *out_prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (out_mtp_kv_synced != nullptr) *out_mtp_kv_synced = mtp_kv_synced;
    return true;
}

bool ExcaliburBackend::generate(const ChatGenerationRequest& req,
                                const StreamEmitSink& sink,
                                GenerationTimings* timings_out,
                                std::string* err_out) {
    if (engine_ == nullptr || !engine_->is_initialized()) {
        return set_err(err_out, "ExcaliburBackend: Engine is not initialized");
    }

    std::lock_guard<std::mutex> lk(state_mu_);

    const bool is_multimodal = !req.images.empty();
    std::vector<int32_t> prompt_tokens;
    if (!is_multimodal) {
        prompt_tokens = req.prompt_tokens;
        if (prompt_tokens.empty() && !req.messages.empty() && engine_->tokenizer().is_initialized()) {
            if (!engine_->tokenizer().encode_chat(req.messages, &prompt_tokens, req.template_opts, err_out)) {
                return false;
            }
        }
        if (prompt_tokens.empty()) {
            return set_err(err_out, "ExcaliburBackend::generate: empty prompt_tokens");
        }
        if (prompt_tokens.size() >= engine_->state_manager().max_seq_len()) {
            return set_err(err_out, "ExcaliburBackend::generate: prompt exceeds max_seq_len");
        }
    }

    RequestSamplerParams sp{};
    sp.temperature = static_cast<float>(req.temperature);
    sp.top_k = req.top_k;
    sp.top_p = static_cast<float>(req.top_p);
    sp.min_p = static_cast<float>(req.min_p);
    sp.repeat_penalty = static_cast<float>(req.repeat_penalty);
    sp.presence_penalty = static_cast<float>(req.presence_penalty);
    sp.frequency_penalty = static_cast<float>(req.frequency_penalty);
    sp.seed = req.seed.has_value()
                  ? static_cast<uint64_t>(*req.seed)
                  : (0x5843414C53455256ULL ^ (++req_rng_counter_ * 0x9e3779b97f4a7c15ULL));
    uint64_t rng_state = sp.seed;

    const bool use_mtp =
        cfg_.enable_mtp && cfg_.max_draft_steps > 0U &&
        mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        (cfg_.allow_mtp_with_penalties || !sp.has_penalties());

    DecodeOutputs prefill_out{};
    uint32_t cache_n = 0;
    uint32_t prompt_n = 0;
    double prompt_ms = 0.0;
    bool mtp_kv_synced = false;

    engine_->expert_cache().reset_session_counts();
    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
        mtp_drafter_->reset_session_expert_counts();
    }
    if (is_multimodal) {
        if (!run_prefill_multimodal(req,
                                    use_mtp,
                                    &prefill_out,
                                    &prompt_tokens,
                                    &cache_n,
                                    &prompt_n,
                                    &prompt_ms,
                                    &mtp_kv_synced,
                                    err_out)) {
            return false;
        }
    } else {
        if (!run_prefill_with_prefix_cache(prompt_tokens,
                                           use_mtp,
                                           &prefill_out,
                                           &h_prefill_nextn_scratch_,
                                           &cache_n,
                                           &prompt_n,
                                           &prompt_ms,
                                           &mtp_kv_synced,
                                           err_out)) {
            return false;
        }
    }

    GenerationTimings tm{};
    tm.prompt_tokens_total = static_cast<uint32_t>(prompt_tokens.size());
    tm.cache_n = cache_n;
    tm.prompt_n = prompt_n;
    tm.prompt_ms = prompt_ms;

    struct OverlappedRequestGuard {
        Engine* eng = nullptr;
        PrefixCache* pcache = nullptr;
        uint32_t* pending_p2 = nullptr;
        ~OverlappedRequestGuard() noexcept {
            if (pending_p2 != nullptr) *pending_p2 = 0U;
            if (eng != nullptr) (void)eng->finish_overlapped_expert_adapt();
            if (pcache != nullptr) pcache->release_deferred_bg_copy();
        }
    } req_cleanup_guard{engine_, prefix_cache_, &pending_phase2_swaps_};

    std::vector<int32_t> all_tokens = prompt_tokens;
    const int32_t max_new = std::max<int32_t>(0, req.max_tokens);

    // D4-P1-2: Only enter thinking mode when resolved_reasoning_effort is non-empty and != "off"
    // so /v1/completions (empty effort) never force-injects </think> at max_tokens >= 512!
    const bool init_thinking =
        !req.resolved_reasoning_effort.empty() && (req.resolved_reasoning_effort != "off");
    const bool can_run_mtp =
        use_mtp && mtp_kv_synced &&
        mtp_drafter_->true_kv_len() == prompt_tokens.size() &&
        mtp_drafter_->rope_pos_delta() == engine_->rope_pos_delta();
    const bool ok = can_run_mtp
                        ? run_decode_with_mtp(sp, prompt_tokens, prefill_out.d_logits,
                                              prefill_out.d_h_nextn, max_new, init_thinking, sink,
                                              &all_tokens, &rng_state, &tm, err_out)
                        : run_decode_no_mtp(sp, prompt_tokens, prefill_out.d_logits,
                                            max_new, init_thinking, sink, &all_tokens, &rng_state, &tm, err_out);
    pending_phase2_swaps_ = 0U;
    (void)engine_->finish_overlapped_expert_adapt();
    if (prefix_cache_ != nullptr) {
        prefix_cache_->release_deferred_bg_copy();
    }
    if (!ok) {
        return false;
    }

    if (!engine_->session_has_vision() &&
        prefix_cache_ != nullptr && prefix_cache_->is_initialized() &&
        prompt_tokens.size() > 1U) {
        std::vector<uint32_t> post_cnt;
        engine_->expert_cache().export_session_counts(&post_cnt);
        std::vector<uint32_t> mtp_cnt;
        if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized()) {
            mtp_drafter_->export_session_expert_counts(&mtp_cnt);
        }
        if (post_cnt.size() == (kNumBackboneLayers * kNumExperts)) {
            prefix_cache_->update_ram_expert_counts(
                std::span<const int32_t>(prompt_tokens.data(), prompt_tokens.size() - 1U),
                post_cnt.data(),
                (mtp_cnt.size() == kNumExperts) ? mtp_cnt.data() : nullptr);
        }
    }
    if (cfg_.save_checkpoint_after_generation) {
        maybe_capture_checkpoint(tm.prompt_n + tm.predicted_n, /*force_persist=*/false);
    }

    if (cfg_.log_timings_stderr) {
        const std::string line = format_generation_log_line(tm);
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    if (timings_out != nullptr) {
        *timings_out = tm;
    }
    return true;
}

bool ExcaliburBackend::flush_session_cache(std::string* info_json_out, std::string* err_out) {
    std::lock_guard<std::mutex> lk(state_mu_);
    if (prefix_cache_ == nullptr || !prefix_cache_->is_initialized() || engine_ == nullptr) {
        if (info_json_out != nullptr) {
            *info_json_out = "{\"flushed\":false,\"reason\":\"cache_disabled\"}";
        }
        return true;
    }
    if (engine_->session_has_vision()) {
        if (info_json_out != nullptr) {
            *info_json_out = "{\"flushed\":false,\"reason\":\"vision_session_not_persisted\"}";
        }
        return true;
    }
    if (engine_->seq_len() == 0U || prefix_cache_->config().nvme_hydration_dir.empty()) {
        if (info_json_out != nullptr) {
            *info_json_out = "{\"flushed\":false,\"reason\":\"no_active_session_or_dir\"}";
        }
        return true;
    }

    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        mtp_drafter_->pending_catchup_count() > 0U) {
        (void)mtp_drafter_->flush_catchup_kv(engine_->compute_stream());
    }
    if (!engine_->sync_state_to_state_manager()) {
        return set_err(err_out, "Engine::sync_state_to_state_manager failed during flush");
    }
    const float* opt_h =
        (active_last_h_nextn_.size() == kHcTotalWidth) ? active_last_h_nextn_.data() : nullptr;
    std::string path;
    HydrationStats st{};
    if (!prefix_cache_->persist_session_to_nvme(engine_->state_manager(),
                                                &path,
                                                /*drop_os_page_cache=*/false,
                                                engine_->compute_stream(),
                                                &st,
                                                err_out,
                                                opt_h)) {
        return false;
    }
    if (info_json_out != nullptr) {
        std::ostringstream oss;
        oss << "{\"flushed\":true,\"seq_len\":" << engine_->seq_len()
            << ",\"bytes\":" << st.total_bytes
            << ",\"elapsed_ms\":" << st.elapsed_ms
            << ",\"path\":\"";
        *info_json_out = oss.str();
        json_escape_append(info_json_out, path);
        *info_json_out += "\"}";
    }
    return true;
}

bool ExcaliburBackend::persist_active_session_on_shutdown(std::string* path_out,
                                                          std::string* err_out) {
    std::lock_guard<std::mutex> lk(state_mu_);
    if (!cfg_.persist_on_shutdown || prefix_cache_ == nullptr ||
        !prefix_cache_->is_initialized() || engine_ == nullptr ||
        engine_->session_has_vision() ||
        engine_->seq_len() == 0U || prefix_cache_->config().nvme_hydration_dir.empty()) {
        return true;
    }
    if (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        mtp_drafter_->pending_catchup_count() > 0U) {
        (void)mtp_drafter_->flush_catchup_kv(engine_->compute_stream());
    }
    if (!engine_->sync_state_to_state_manager()) {
        return set_err(err_out, "Engine::sync_state_to_state_manager failed on shutdown");
    }
    const float* opt_h =
        (active_last_h_nextn_.size() == kHcTotalWidth) ? active_last_h_nextn_.data() : nullptr;
    return prefix_cache_->persist_session_to_nvme(engine_->state_manager(),
                                                  path_out,
                                                  /*drop_os_page_cache=*/false,
                                                  engine_->compute_stream(),
                                                  nullptr,
                                                  err_out,
                                                  opt_h);
}

}  // namespace xcal
