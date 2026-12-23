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
    } else if (key == "XCAL_MAX_NVME_SESSIONS") {
        if (!parse_u32_str(val, &u32)) {
            return set_err(err_out, "Invalid XCAL_MAX_NVME_SESSIONS: " + val);
        }
        cfg->prefix_cache.max_nvme_sessions = u32;
    } else if (key == "XCAL_MAX_NVME_GB") {
        if (!parse_u64_str(val, &u64)) {
            return set_err(err_out, "Invalid XCAL_MAX_NVME_GB: " + val);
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
    } else if (key == "XCAL_HYDRATE_ON_START") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_HYDRATE_ON_START: " + val);
        cfg->hydrate_on_start = b;
    } else if (key == "XCAL_PERSIST_ON_SHUTDOWN") {
        if (!parse_bool_str(val, &b)) return set_err(err_out, "Invalid XCAL_PERSIST_ON_SHUTDOWN: " + val);
        cfg->persist_on_shutdown = b;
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

}  // namespace

// ============================================================================
// ServerConfig Defaults, File Loader & CLI Parser
// ============================================================================

ServerConfig ServerConfig::make_default() noexcept {
    ServerConfig cfg{};
    cfg.engine.context_tier = ContextTier::kTier512K;
    cfg.engine.custom_max_seq_len = kTargetMaxContext;
    cfg.engine.custom_vram_kv_window = 32768;
    cfg.engine.active_hot_expert_slots = kExpertSlotsTier512K;
    cfg.engine.sched_mode = SchedMode::kAutoFastest;
    cfg.engine.enable_online_lfu = true;
    cfg.engine.include_mtp_kv_layer = true;

    cfg.mtp.max_draft_steps = kMaxDraftSteps;
    cfg.mtp.use_draft_vocab_65k = true;
    cfg.mtp.enable_suffix_copy = true;
    cfg.mtp.num_gpu_expert_slots = 0;

    cfg.prefix_cache.max_ram_slots = kDefaultPrefixCacheSlots;
    cfg.prefix_cache.nvme_hydration_dir = "/data/Excalibur/cache/sessions";
    cfg.prefix_cache.auto_discover_nvme_on_init = true;
    cfg.prefix_cache.auto_hydrate_nvme_on_miss = true;

    cfg.http.host = "127.0.0.1";
    cfg.http.port = 18080;
    cfg.http.model_id = "qwen4-35b-a3b-ud-q8_k_xl";
    cfg.http.owned_by = "excalibur";
    cfg.http.n_ctx = kTargetMaxContext;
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
        } else if (arg == "--expert-profile") {
            if (!require_next(i, arg, &val)) return false;
            cfg->engine.expert_profile_path = val;
        } else if (arg == "--session-cache-dir") {
            if (!require_next(i, arg, &val)) return false;
            cfg->prefix_cache.nvme_hydration_dir = val;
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
        << "expert_profile=" << cfg.engine.expert_profile_path << "\n"
        << "session_cache_dir=" << cfg.prefix_cache.nvme_hydration_dir << "\n"
        << "max_seq_len=" << cfg.engine.custom_max_seq_len << "\n"
        << "vram_kv_window=" << cfg.engine.custom_vram_kv_window << "\n"
        << "vram_expert_slots=" << cfg.engine.active_hot_expert_slots << "\n"
        << "prefix_slots=" << cfg.prefix_cache.max_ram_slots << "\n"
        << "sched_mode=" << sched_mode_name(cfg.engine.sched_mode) << "\n"
        << "enable_mtp=" << (cfg.enable_mtp ? "true" : "false") << "\n"
        << "draft_steps=" << cfg.mtp.max_draft_steps << "\n"
        << "draft_min_p=" << cfg.mtp.draft_min_p_threshold << "\n"
        << "draft_vocab_65k=" << (cfg.mtp.use_draft_vocab_65k ? "true" : "false") << "\n"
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
        << "  --model <id>                   Model ID advertised on /v1/models\n"
        << "  --pack <dir>                   .xcal pack directory\n"
        << "  --expert-profile <path>        40x256 expert profile binary\n"
        << "  --session-cache-dir <dir>      NVMe session hydration directory\n"
        << "  --tier <32k|512k|custom>       Context tier preset\n"
        << "  --max-seq-len <n>              Override max context length\n"
        << "  --vram-kv-window <n>           Override resident GPU KV window\n"
        << "  --vram-expert-slots <n>        Active VRAM hot-expert slots\n"
        << "  --prefix-slots <n>             RAM LRU prefix cache slots (default 8)\n"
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

void ExcaliburBackend::maybe_capture_checkpoint(uint32_t new_tokens_since_ckpt, bool force_persist) {
    if (prefix_cache_ == nullptr || !prefix_cache_->is_initialized() || engine_ == nullptr) {
        return;
    }
    const uint32_t seq_len = engine_->seq_len();
    if (seq_len == 0U) {
        return;
    }
    if (!force_persist && new_tokens_since_ckpt < cfg_.checkpoint_min_new_tokens) {
        return;
    }
    const bool persist =
        force_persist || (prefix_cache_->config().auto_persist_long_checkpoints &&
                          seq_len >= prefix_cache_->config().auto_persist_min_tokens);
    std::string nvme_path;
    std::string err;
    (void)prefix_cache_->capture_checkpoint(engine_->state_manager(),
                                            persist,
                                            engine_->compute_stream(),
                                            &nvme_path,
                                            &err);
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
    const uint32_t total_n = static_cast<uint32_t>(prompt_tokens.size());
    uint32_t cache_n = 0;
    bool mtp_kv_synced = false;

    const hipStream_t stream = engine_->compute_stream();

    // Fast path 1: strict in-place continuation of active resident session (always leaves >= 1 tail token!)
    if (!active_session_tokens_.empty() &&
        active_session_tokens_.size() < prompt_tokens.size() &&
        engine_->seq_len() == active_session_tokens_.size() &&
        match_history_prefix(active_session_tokens_, prompt_tokens,
                             static_cast<uint32_t>(active_session_tokens_.size()))) {
        cache_n = static_cast<uint32_t>(active_session_tokens_.size());
        mtp_kv_synced = (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                         mtp_drafter_->true_kv_len() == cache_n);
    } else if (prefix_cache_ != nullptr && prefix_cache_->is_initialized()) {
        // Fast path 2: RAM LRU or NVMe atomic session hydration (strictly leaves >= 1 tail token)
        const uint64_t fp = (prefix_cache_->config().model_fingerprint != 0U)
                                ? prefix_cache_->config().model_fingerprint
                                : compute_state_fingerprint(engine_->state_manager().config());
        const PrefixMatchResult match = prefix_cache_->match_longest_prefix(
            prompt_tokens, /*min_tail_tokens_to_eval=*/1U, fp);
        if (match.hit && match.matched_tokens > 0U) {
            HydrationStats hyd{};
            std::string cache_err;
            if (prefix_cache_->restore_longest_prefix(prompt_tokens,
                                                      &engine_->state_manager(),
                                                      /*min_tail_tokens_to_eval=*/1U,
                                                      stream,
                                                      &hyd,
                                                      &cache_err)) {
                cache_n = hyd.matched_tokens;
                active_session_tokens_.assign(prompt_tokens.begin(),
                                              prompt_tokens.begin() + cache_n);
                // Safe conservative check: MtpDrafter does not yet expose sync_after_state_restore().
                mtp_kv_synced = (mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
                                 mtp_drafter_->true_kv_len() == cache_n &&
                                 match_history_prefix(mtp_drafter_->token_history(),
                                                      prompt_tokens, cache_n));
            }
        }
    }

    if (cache_n == 0U) {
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
    }

    const uint32_t prompt_n = total_n - cache_n;
    float* all_nextn_ptr = nullptr;
    if (need_all_nextn && mtp_kv_synced && out_all_nextn != nullptr) {
        out_all_nextn->resize(static_cast<std::size_t>(prompt_n) * kHcTotalWidth);
        all_nextn_ptr = out_all_nextn->data();
    }

    if (!engine_->prefill_tokens(prompt_tokens.data() + cache_n,
                                 prompt_n,
                                 out_last,
                                 all_nextn_ptr,
                                 err_out)) {
        return false;
    }
    active_session_tokens_.assign(prompt_tokens.begin(), prompt_tokens.end());

    // Hydrate blk.40 MTP KV for the newly evaluated prompt tail if synced
    if (mtp_kv_synced && mtp_drafter_ != nullptr && mtp_drafter_->is_initialized() &&
        all_nextn_ptr != nullptr && prompt_n > 0U) {
        if (!mtp_drafter_->prefill_kv(prompt_tokens.data() + cache_n,
                                      all_nextn_ptr,
                                      /*h_is_on_device=*/false,
                                      prompt_n,
                                      stream)) {
            mtp_kv_synced = false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    *out_cache_n = cache_n;
    *out_prompt_n = prompt_n;
    *out_prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_mtp_kv_synced = mtp_kv_synced;

    if (cfg_.save_checkpoint_after_prefill) {
        maybe_capture_checkpoint(prompt_n, /*force_persist=*/false);
    }
    return true;
}

bool ExcaliburBackend::run_decode_no_mtp(const RequestSamplerParams& sp,
                                         const std::vector<int32_t>& prompt_tokens,
                                         const float* first_logits_d,
                                         int32_t max_tokens,
                                         const StreamEmitSink& sink,
                                         std::vector<int32_t>* all_tokens,
                                         uint64_t* rng_state,
                                         GenerationTimings* tm,
                                         std::string* err_out) {
    if (max_tokens <= 0) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool stopped_by_sink = false;

    if (!copy_logits_d2h(first_logits_d, &h_logits_scratch_, err_out)) {
        return false;
    }
    int32_t next_tok = sample_token_full_vocab(
        h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);

    for (int32_t step = 0; step < max_tokens; ++step) {
        all_tokens->push_back(next_tok);
        ++tm->predicted_n;
        if (!emit_token(sink, next_tok, &stopped_by_sink)) {
            break;
        }
        if (step + 1 >= max_tokens) {
            break;
        }
        if (engine_->seq_len() >= engine_->state_manager().max_seq_len()) {
            break;
        }

        DecodeOutputs out{};
        if (!engine_->forward_decode_tokens(&next_tok, 1U, &out,
                                            /*defer_gdn_commit=*/false,
                                            HcPrecisionMode::kAutoLlamaCpp,
                                            err_out)) {
            return false;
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
                                           const StreamEmitSink& sink,
                                           std::vector<int32_t>* all_tokens,
                                           uint64_t* rng_state,
                                           GenerationTimings* tm,
                                           std::string* err_out) {
    if (max_tokens <= 0) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool stopped_by_sink = false;
    const hipStream_t stream = engine_->compute_stream();

    if (!copy_logits_d2h(first_logits_d, &h_logits_scratch_, err_out) ||
        !copy_h_nextn_d2h(first_h_nextn_d, &h_anchor_h_nextn_, err_out)) {
        return false;
    }

    int32_t anchor_tok = sample_token_full_vocab(
        h_logits_scratch_.data(), kVocabSize, sp, *all_tokens, rng_state);
    uint32_t anchor_pos = static_cast<uint32_t>(prompt_tokens.size());

    all_tokens->push_back(anchor_tok);
    ++tm->predicted_n;
    if (!emit_token(sink, anchor_tok, &stopped_by_sink) ||
        tm->predicted_n >= static_cast<uint32_t>(max_tokens)) {
        const auto t1 = std::chrono::steady_clock::now();
        tm->predicted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->hit_max_tokens =
            (!stopped_by_sink && tm->predicted_n >= static_cast<uint32_t>(max_tokens));
        return true;
    }

    MtpSamplingParams msp{};
    msp.temperature = sp.temperature;
    msp.top_k = (sp.top_k > 0) ? static_cast<uint32_t>(sp.top_k) : 0U;
    msp.top_p = sp.top_p;
    msp.min_p = sp.min_p;

    const uint32_t max_ctx = engine_->state_manager().max_seq_len();
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(kMaxDraftSteps + 1U);

    while (!stopped_by_sink && tm->predicted_n < static_cast<uint32_t>(max_tokens)) {
        const uint32_t rem_tokens = static_cast<uint32_t>(max_tokens) - tm->predicted_n;
        const uint32_t max_ctx_rem = (anchor_pos + 1U < max_ctx) ? (max_ctx - anchor_pos - 1U) : 0U;
        if (anchor_pos >= max_ctx) {
            break;
        }
        const uint32_t eff_steps = std::min<uint32_t>(
            cfg_.max_draft_steps, std::min<uint32_t>(rem_tokens > 0U ? rem_tokens - 1U : 0U, max_ctx_rem));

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
            return false;
        }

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

        tm->draft_n += vres.num_drafts_submitted;
        tm->draft_n_accepted += vres.num_drafts_accepted;

        const uint32_t confirmed_pos = anchor_pos + 1U + vres.num_drafts_accepted;
        if (vres.num_rejected > 0U) {
            if (!engine_->rollback_to(confirmed_pos)) {
                return set_err(err_out, "Engine::rollback_to failed after MTP reject");
            }
        }

        for (uint32_t i = 0; i <= vres.num_drafts_accepted; ++i) {
            active_session_tokens_.push_back(verify_toks[i]);
        }

        // Preserve exact row `a = num_drafts_accepted` of h_nextn for next anchor
        const float* d_next_h =
            vout.d_h_nextn + static_cast<std::size_t>(vres.num_drafts_accepted) * kHcTotalWidth;
        if (!copy_h_nextn_d2h(d_next_h, &h_anchor_h_nextn_, err_out)) {
            return false;
        }

        for (uint32_t k = 0; k < vres.num_emitted; ++k) {
            if (tm->predicted_n >= static_cast<uint32_t>(max_tokens)) {
                break;
            }
            const int32_t tok = vres.emitted_tokens[k];
            all_tokens->push_back(tok);
            ++tm->predicted_n;
            if (!emit_token(sink, tok, &stopped_by_sink)) {
                break;
            }
        }

        anchor_tok = vres.bonus_token;
        anchor_pos = confirmed_pos;
    }

    (void)engine_->commit_pending_state();
    const auto t1 = std::chrono::steady_clock::now();
    tm->predicted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tm->hit_max_tokens = (!stopped_by_sink && tm->predicted_n >= static_cast<uint32_t>(max_tokens));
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

    std::vector<int32_t> prompt_tokens = req.prompt_tokens;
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

    GenerationTimings tm{};
    tm.prompt_tokens_total = static_cast<uint32_t>(prompt_tokens.size());
    tm.cache_n = cache_n;
    tm.prompt_n = prompt_n;
    tm.prompt_ms = prompt_ms;

    std::vector<int32_t> all_tokens = prompt_tokens;
    const int32_t max_new = std::max<int32_t>(0, req.max_tokens);

    const bool ok = (use_mtp && mtp_kv_synced)
                        ? run_decode_with_mtp(sp, prompt_tokens, prefill_out.d_logits,
                                              prefill_out.d_h_nextn, max_new, sink,
                                              &all_tokens, &rng_state, &tm, err_out)
                        : run_decode_no_mtp(sp, prompt_tokens, prefill_out.d_logits,
                                            max_new, sink, &all_tokens, &rng_state, &tm, err_out);
    if (!ok) {
        return false;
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
    if (engine_->seq_len() == 0U || prefix_cache_->config().nvme_hydration_dir.empty()) {
        if (info_json_out != nullptr) {
            *info_json_out = "{\"flushed\":false,\"reason\":\"no_active_session_or_dir\"}";
        }
        return true;
    }

    std::string path;
    HydrationStats st{};
    if (!prefix_cache_->persist_session_to_nvme(engine_->state_manager(),
                                                &path,
                                                /*drop_os_page_cache=*/false,
                                                engine_->compute_stream(),
                                                &st,
                                                err_out)) {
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
        engine_->seq_len() == 0U || prefix_cache_->config().nvme_hydration_dir.empty()) {
        return true;
    }
    return prefix_cache_->persist_session_to_nvme(engine_->state_manager(),
                                                  path_out,
                                                  /*drop_os_page_cache=*/false,
                                                  engine_->compute_stream(),
                                                  nullptr,
                                                  err_out);
}

}  // namespace xcal
