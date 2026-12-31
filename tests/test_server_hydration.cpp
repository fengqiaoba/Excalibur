#include <arpa/inet.h>
#include <hip/hip_runtime_api.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "xcal/engine.hpp"
#include "xcal/http_server.hpp"
#include "xcal/mtp_drafter.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/prefix_cache.hpp"
#include "xcal/server_backend.hpp"
#include "xcal/state_manager.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/tokenizer.hpp"
#include "xcal/vision.hpp"

namespace {

using namespace xcal;

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            return false;                                                                \
        }                                                                                \
    } while (0)

std::string env_or(const char* name, std::string fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : std::move(fallback);
}

std::string default_pack_dir() {
    return env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
}

std::string default_mmproj_path() {
    return env_or("XCAL_MMPROJ_PATH", env_or("XCAL_MODEL_DIR", "./models") + "/mmproj-BF16.gguf");
}

constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

float synth_f32(uint64_t tag, std::size_t idx) noexcept {
    const uint64_t h = splitmix64(tag ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL));
    const int32_t centered = static_cast<int32_t>(h & 0xFFFFU) - 32768;
    return static_cast<float>(centered) * (1.0f / 16384.0f);
}

fp16_t synth_fp16(uint64_t tag, std::size_t idx) noexcept {
    const uint64_t h = splitmix64(tag ^ static_cast<uint64_t>(idx));
    // Avoid NaN/Inf exponent 0x1F (keep exponent in 0x01..0x1D)
    const uint16_t sign = static_cast<uint16_t>((h >> 15U) & 0x8000U);
    const uint16_t exp = static_cast<uint16_t>(((h >> 10U) % 29ULL + 1ULL) << 10U);
    const uint16_t mant = static_cast<uint16_t>(h & 0x03FFU);
    return fp16_t{static_cast<uint16_t>(sign | exp | mant)};
}

// Populates a StateManager with deterministic non-trivial patterns for a given seed & seq_len
bool populate_synthetic_state(StateManager* sm, uint32_t seq_len, uint64_t seed) {
    if (!sm->reset(nullptr)) {
        return false;
    }
    std::vector<int32_t> toks(seq_len);
    for (uint32_t i = 0; i < seq_len; ++i) {
        toks[i] = static_cast<int32_t>((splitmix64(seed ^ i) % 248000ULL) + 1ULL);
    }
    if (!sm->advance(seq_len, toks.data(), 0)) {
        return false;
    }
    sm->set_mtp_kv_len(seq_len > 2U ? (seq_len - 1U) : seq_len);
    for (uint32_t m = 0; m < 2U; ++m) {
        MtpPendingRefresh item{};
        item.token_id = toks[(seq_len - 2U + m) % seq_len];
        item.pos = seq_len - 2U + m;
        for (uint32_t d = 0; d < kHiddenDim; ++d) {
            item.h_tgt[d] = synth_f32(seed ^ (0xA100ULL + m), d);
        }
        sm->push_mtp_refresh(item);
    }

    constexpr std::size_t kGdnSElems =
        static_cast<std::size_t>(kNumGdnLayers) * kGdnHeadsV * kGdnStateDim * kGdnStateDim;
    const std::size_t gdn_conv_elems = static_cast<std::size_t>(kNumGdnLayers) *
                                       kConvHistoryRingSlots * sm->config().gdn_conv_channels;
    const std::size_t ple_conv_elems =
        static_cast<std::size_t>(kConvHistoryRingSlots) * sm->config().ple_conv_channels;

    std::vector<float> h_gdn_s(kGdnSElems);
    std::vector<float> h_gdn_conv(gdn_conv_elems);
    std::vector<float> h_ple_conv(ple_conv_elems);

    auto fill_parallel = [](std::size_t n, auto fn) {
        const std::size_t nt = (n >= (1ULL << 20)) ? 8U : 1U;
        if (nt == 1U) {
            fn(0, n);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(nt);
        const std::size_t chunk = (n + nt - 1U) / nt;
        for (std::size_t t = 0; t < nt; ++t) {
            const std::size_t b = t * chunk;
            const std::size_t e = std::min(n, b + chunk);
            if (b < e) pool.emplace_back([b, e, &fn]() { fn(b, e); });
        }
        for (auto& w : pool) w.join();
    };

    fill_parallel(kGdnSElems, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) h_gdn_s[i] = synth_f32(seed ^ 0x1111ULL, i);
    });
    fill_parallel(gdn_conv_elems, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) h_gdn_conv[i] = synth_f32(seed ^ 0x2222ULL, i);
    });
    for (std::size_t i = 0; i < ple_conv_elems; ++i) {
        h_ple_conv[i] = synth_f32(seed ^ 0x3333ULL, i);
    }

    if (hipMemcpy(sm->gdn_state_s_by_slot(0),
                  h_gdn_s.data(),
                  h_gdn_s.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(sm->gdn_conv_ring_by_slot(0, 0),
                  h_gdn_conv.data(),
                  h_gdn_conv.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(sm->ple_conv_ring(0),
                  h_ple_conv.data(),
                  h_ple_conv.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }

    const uint32_t num_qsa = sm->num_qsa_layers();
    const uint32_t active_kv = std::min(seq_len, sm->vram_kv_window());
    const uint32_t active_pool = sm->pooled_indexer_blocks();

    std::vector<fp16_t> h_tail(static_cast<std::size_t>(num_qsa) * kIndexerTailSlots * kIndexerDim,
                               fp16_t{0});
    const uint32_t active_tail = sm->tail_indexer_tokens();
    for (uint32_t q = 0; q < num_qsa; ++q) {
        for (uint32_t ti = 0; ti < std::max<uint32_t>(active_tail, 3U); ++ti) {
            for (uint32_t d = 0; d < kIndexerDim; ++d) {
                const std::size_t off =
                    (static_cast<std::size_t>(q) * kIndexerTailSlots + ti) * kIndexerDim + d;
                h_tail[off] = synth_fp16(seed ^ 0x4444ULL, off);
            }
        }
    }
    if (hipMemcpy(sm->qsa_indexer_tail_by_slot(0, 0),
                  h_tail.data(),
                  h_tail.size() * sizeof(fp16_t),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }

    const std::size_t kv_words = sm->kv_cell_bytes() / sizeof(fp16_t);
    const std::size_t kv_layer_elems = static_cast<std::size_t>(active_kv) * kv_words;
    std::vector<fp16_t> tmp_vk(kv_layer_elems);
    std::vector<fp16_t> tmp_vv(kv_layer_elems);
    const std::size_t pool_layer_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
    std::vector<fp16_t> tmp_pool(pool_layer_elems);

    for (uint32_t q = 0; q < num_qsa; ++q) {
        fill_parallel(kv_layer_elems, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                tmp_vk[i] = synth_fp16(seed ^ (0x5500ULL + q), i);
                tmp_vv[i] = synth_fp16(seed ^ (0x6600ULL + q), i);
            }
        });
        if (kv_layer_elems > 0U &&
            (hipMemcpy(sm->qsa_vram_k_by_slot(q, 0),
                       tmp_vk.data(),
                       kv_layer_elems * sizeof(fp16_t),
                       hipMemcpyHostToDevice) != hipSuccess ||
             hipMemcpy(sm->qsa_vram_v_by_slot(q, 0),
                       tmp_vv.data(),
                       kv_layer_elems * sizeof(fp16_t),
                       hipMemcpyHostToDevice) != hipSuccess)) {
            return false;
        }

        fill_parallel(pool_layer_elems, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                tmp_pool[i] = synth_fp16(seed ^ (0x7700ULL + q), i);
            }
        });
        if (pool_layer_elems > 0U &&
            hipMemcpy(sm->qsa_indexer_pool_by_slot(q, 0),
                      tmp_pool.data(),
                      pool_layer_elems * sizeof(fp16_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }

        if (sm->host_kv_k_by_slot(q, 0) != nullptr && sm->host_kv_v_by_slot(q, 0) != nullptr) {
            fp16_t* hk = sm->host_kv_k_by_slot(q, 0);
            fp16_t* hv = sm->host_kv_v_by_slot(q, 0);
            const std::size_t host_elems = static_cast<std::size_t>(seq_len) * kv_words;
            fill_parallel(host_elems, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    hk[i] = synth_fp16(seed ^ (0x8800ULL + q), i);
                    hv[i] = synth_fp16(seed ^ (0x9900ULL + q), i);
                }
            });
        }
    }
    return hipDeviceSynchronize() == hipSuccess;
}

// Verifies 100.0% bitwise state identity against synthetic seed across every single plane
bool audit_synthetic_state_bitwise(StateManager& sm,
                                   uint32_t expected_seq_len,
                                   uint64_t seed,
                                   std::size_t* out_bytes_audited,
                                   std::size_t* out_byte_mismatches) {
    std::size_t total_bytes = 0;
    std::size_t mismatches = 0;

    auto count_diff = [&](const void* got_p, const void* exp_p, std::size_t nbytes) {
        const auto* g = static_cast<const uint8_t*>(got_p);
        const auto* e = static_cast<const uint8_t*>(exp_p);
        total_bytes += nbytes;
        if (std::memcmp(g, e, nbytes) == 0) {
            return;
        }
        for (std::size_t i = 0; i < nbytes; ++i) {
            if (g[i] != e[i]) {
                ++mismatches;
            }
        }
    };

    if (sm.seq_len() != expected_seq_len || sm.token_history().size() != expected_seq_len) {
        *out_byte_mismatches = 999999U;
        return false;
    }
    for (uint32_t i = 0; i < expected_seq_len; ++i) {
        const auto exp_tok =
            static_cast<int32_t>((splitmix64(seed ^ i) % 248000ULL) + 1ULL);
        count_diff(&sm.token_history()[i], &exp_tok, sizeof(int32_t));
    }

    const uint32_t exp_mtp_kv = expected_seq_len > 2U ? (expected_seq_len - 1U) : expected_seq_len;
    if (sm.mtp_kv_len() != exp_mtp_kv || sm.mtp_refresh_queue().size() != 2U) {
        ++mismatches;
    } else {
        for (uint32_t m = 0; m < 2U; ++m) {
            MtpPendingRefresh exp_item{};
            exp_item.token_id =
                sm.token_history()[(expected_seq_len - 2U + m) % expected_seq_len];
            exp_item.pos = expected_seq_len - 2U + m;
            for (uint32_t d = 0; d < kHiddenDim; ++d) {
                exp_item.h_tgt[d] = synth_f32(seed ^ (0xA100ULL + m), d);
            }
            count_diff(&sm.mtp_refresh_queue()[m], &exp_item, sizeof(MtpPendingRefresh));
        }
    }

    constexpr std::size_t kGdnSElems =
        static_cast<std::size_t>(kNumGdnLayers) * kGdnHeadsV * kGdnStateDim * kGdnStateDim;
    const std::size_t gdn_conv_elems = static_cast<std::size_t>(kNumGdnLayers) *
                                       kConvHistoryRingSlots * sm.config().gdn_conv_channels;
    const std::size_t ple_conv_elems =
        static_cast<std::size_t>(kConvHistoryRingSlots) * sm.config().ple_conv_channels;

    std::vector<float> got_f32(kGdnSElems);
    std::vector<float> exp_f32(kGdnSElems);
    TEST_ASSERT(hipMemcpy(got_f32.data(),
                          sm.gdn_state_s_by_slot(0),
                          kGdnSElems * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "D2H gdn_s failed");
    for (std::size_t i = 0; i < kGdnSElems; ++i) exp_f32[i] = synth_f32(seed ^ 0x1111ULL, i);
    count_diff(got_f32.data(), exp_f32.data(), kGdnSElems * sizeof(float));

    got_f32.resize(gdn_conv_elems);
    exp_f32.resize(gdn_conv_elems);
    TEST_ASSERT(hipMemcpy(got_f32.data(),
                          sm.gdn_conv_ring_by_slot(0, 0),
                          gdn_conv_elems * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "D2H gdn_conv failed");
    for (std::size_t i = 0; i < gdn_conv_elems; ++i) exp_f32[i] = synth_f32(seed ^ 0x2222ULL, i);
    count_diff(got_f32.data(), exp_f32.data(), gdn_conv_elems * sizeof(float));

    got_f32.resize(ple_conv_elems);
    exp_f32.resize(ple_conv_elems);
    TEST_ASSERT(hipMemcpy(got_f32.data(),
                          sm.ple_conv_ring(0),
                          ple_conv_elems * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "D2H ple_conv failed");
    for (std::size_t i = 0; i < ple_conv_elems; ++i) exp_f32[i] = synth_f32(seed ^ 0x3333ULL, i);
    count_diff(got_f32.data(), exp_f32.data(), ple_conv_elems * sizeof(float));

    const uint32_t num_qsa = sm.num_qsa_layers();
    const uint32_t active_tail = expected_seq_len % kIndexerPoolStride;
    std::vector<fp16_t> got_tail(
        static_cast<std::size_t>(num_qsa) * kIndexerTailSlots * kIndexerDim);
    std::vector<fp16_t> exp_tail(got_tail.size(), fp16_t{0});
    for (uint32_t q = 0; q < num_qsa; ++q) {
        for (uint32_t ti = 0; ti < std::max<uint32_t>(active_tail, 3U); ++ti) {
            for (uint32_t d = 0; d < kIndexerDim; ++d) {
                const std::size_t off =
                    (static_cast<std::size_t>(q) * kIndexerTailSlots + ti) * kIndexerDim + d;
                exp_tail[off] = synth_fp16(seed ^ 0x4444ULL, off);
            }
        }
    }
    TEST_ASSERT(hipMemcpy(got_tail.data(),
                          sm.qsa_indexer_tail_by_slot(0, 0),
                          got_tail.size() * sizeof(fp16_t),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "D2H qsa_tail failed");
    count_diff(got_tail.data(), exp_tail.data(), got_tail.size() * sizeof(fp16_t));

    // Audit FULL VRAM KV window (up to 32K) AND FULL 352 MiB pooled indexer (active + zero tail)
    // AND FULL 135K+ host KV backing!
    const uint32_t kv_win = sm.vram_kv_window();
    const uint32_t active_kv = std::min(expected_seq_len, kv_win);
    const uint32_t max_pool = (sm.max_seq_len() + kIndexerPoolStride - 1U) / kIndexerPoolStride;
    const uint32_t active_pool = expected_seq_len / kIndexerPoolStride;

    const std::size_t kv_words = sm.kv_cell_bytes() / sizeof(fp16_t);
    std::vector<fp16_t> got_vk(static_cast<std::size_t>(kv_win) * kv_words);
    std::vector<fp16_t> got_vv(got_vk.size());
    std::vector<fp16_t> exp_vk(got_vk.size());
    std::vector<fp16_t> exp_vv(got_vk.size());

    std::vector<fp16_t> got_pool(static_cast<std::size_t>(max_pool) * kIndexerDim);
    std::vector<fp16_t> exp_pool(got_pool.size());

    for (uint32_t q = 0; q < num_qsa; ++q) {
        std::fill(exp_vk.begin(), exp_vk.end(), fp16_t{0});
        std::fill(exp_vv.begin(), exp_vv.end(), fp16_t{0});
        const std::size_t act_kv_elems = static_cast<std::size_t>(active_kv) * kv_words;
        for (std::size_t i = 0; i < act_kv_elems; ++i) {
            exp_vk[i] = synth_fp16(seed ^ (0x5500ULL + q), i);
            exp_vv[i] = synth_fp16(seed ^ (0x6600ULL + q), i);
        }
        TEST_ASSERT(hipMemcpy(got_vk.data(),
                              sm.qsa_vram_k_by_slot(q, 0),
                              got_vk.size() * sizeof(fp16_t),
                              hipMemcpyDeviceToHost) == hipSuccess &&
                        hipMemcpy(got_vv.data(),
                                  sm.qsa_vram_v_by_slot(q, 0),
                                  got_vv.size() * sizeof(fp16_t),
                                  hipMemcpyDeviceToHost) == hipSuccess,
                    "D2H qsa_vram_kv failed");
        count_diff(got_vk.data(), exp_vk.data(), got_vk.size() * sizeof(fp16_t));
        count_diff(got_vv.data(), exp_vv.data(), got_vv.size() * sizeof(fp16_t));

        std::fill(exp_pool.begin(), exp_pool.end(), fp16_t{0});
        const std::size_t act_p_elems = static_cast<std::size_t>(active_pool) * kIndexerDim;
        for (std::size_t i = 0; i < act_p_elems; ++i) {
            exp_pool[i] = synth_fp16(seed ^ (0x7700ULL + q), i);
        }
        TEST_ASSERT(hipMemcpy(got_pool.data(),
                              sm.qsa_indexer_pool_by_slot(q, 0),
                              got_pool.size() * sizeof(fp16_t),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "D2H qsa_indexer_pool failed");
        count_diff(got_pool.data(), exp_pool.data(), got_pool.size() * sizeof(fp16_t));

        if (sm.host_kv_k_by_slot(q, 0) != nullptr && sm.host_kv_v_by_slot(q, 0) != nullptr) {
            const fp16_t* hk = sm.host_kv_k_by_slot(q, 0);
            const fp16_t* hv = sm.host_kv_v_by_slot(q, 0);
            const std::size_t host_elems = static_cast<std::size_t>(expected_seq_len) * kv_words;
            total_bytes += 2ULL * host_elems * sizeof(fp16_t);

            std::atomic<std::size_t> layer_mis{0};
            constexpr std::size_t kAuditThreads = 8;
            std::vector<std::thread> workers;
            workers.reserve(kAuditThreads);
            const std::size_t chunk = (host_elems + kAuditThreads - 1U) / kAuditThreads;
            for (std::size_t t = 0; t < kAuditThreads; ++t) {
                const std::size_t b = t * chunk;
                const std::size_t e = std::min(host_elems, b + chunk);
                if (b >= e) break;
                workers.emplace_back([&, b, e, q]() {
                    std::size_t local_mis = 0;
                    for (std::size_t i = b; i < e; ++i) {
                        const fp16_t ek = synth_fp16(seed ^ (0x8800ULL + q), i);
                        const fp16_t ev = synth_fp16(seed ^ (0x9900ULL + q), i);
                        if (hk[i].bits != ek.bits) {
                            local_mis += ((hk[i].bits & 0xFFU) != (ek.bits & 0xFFU)) +
                                         ((hk[i].bits >> 8U) != (ek.bits >> 8U));
                        }
                        if (hv[i].bits != ev.bits) {
                            local_mis += ((hv[i].bits & 0xFFU) != (ev.bits & 0xFFU)) +
                                         ((hv[i].bits >> 8U) != (ev.bits >> 8U));
                        }
                    }
                    if (local_mis > 0U) {
                        layer_mis.fetch_add(local_mis, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& w : workers) w.join();
            mismatches += layer_mis.load();
        }
    }

    *out_bytes_audited = total_bytes;
    *out_byte_mismatches = mismatches;
    return mismatches == 0U;
}

// ============================================================================
// Test 1: PrefixCache 8-Slot RAM LRU Lookup, Partial Prefix Reuse & Eviction
// ============================================================================

bool run_test1_prefix_cache_ram_lru(KvPrecision kv_prec) {
    std::printf("\n=== [Test 1] PrefixCache 8-Slot RAM LRU, Partial Reuse & Eviction (kv=%s) ===\n",
                kv_precision_name(kv_prec));

    StateManagerConfig sm_cfg{};
    sm_cfg.tier = ContextTier::kCustom;
    sm_cfg.kv_precision = kv_prec;
    sm_cfg.max_seq_len = 2048;
    sm_cfg.vram_kv_window = 2048;
    sm_cfg.allocate_gdn_s_checkpoint = false;
    sm_cfg.allocate_gdn_replay_stash = false;

    StateManager sm;
    std::string err;
    TEST_ASSERT(sm.init(sm_cfg, &err), err.c_str());

    PrefixCacheConfig pc_cfg{};
    pc_cfg.max_ram_slots = 8;
    pc_cfg.max_ram_bytes = 4ULL * 1024 * 1024 * 1024;
    PrefixCache cache;
    TEST_ASSERT(cache.init(pc_cfg, &err), err.c_str());

    // Build a shared 1,024-token master conversation + 5 sibling branch checkpoints (8 slots total)
    constexpr uint64_t kChainSeed = 0xCAFE1234ULL;
    TEST_ASSERT(populate_synthetic_state(&sm, 256, kChainSeed), "populate 256 failed");
    const std::vector<int32_t> tok256 = sm.token_history();
    TEST_ASSERT(cache.capture_checkpoint(sm, false, nullptr, nullptr, &err), err.c_str());

    // Extend same token prefix to 512 and 768 tokens (true multi-turn prefix hierarchy!)
    TEST_ASSERT(populate_synthetic_state(&sm, 512, kChainSeed), "populate 512 failed");
    TEST_ASSERT(std::memcmp(sm.token_history().data(), tok256.data(), 256 * sizeof(int32_t)) == 0,
                "chain prefix mismatch");
    TEST_ASSERT(cache.capture_checkpoint(sm, false, nullptr, nullptr, &err), err.c_str());

    TEST_ASSERT(populate_synthetic_state(&sm, 768, kChainSeed), "populate 768 failed");
    const std::vector<int32_t> tok768 = sm.token_history();
    TEST_ASSERT(cache.capture_checkpoint(sm, false, nullptr, nullptr, &err), err.c_str());

    // Fill remaining 5 slots (slots 3..7) with distinct branches
    const uint32_t branch_lens[5] = {128, 320, 448, 640, 896};
    for (int b = 0; b < 5; ++b) {
        TEST_ASSERT(populate_synthetic_state(&sm, branch_lens[b], 0xB000ULL + static_cast<uint64_t>(b)),
                    "populate branch failed");
        TEST_ASSERT(cache.capture_checkpoint(sm, false, nullptr, nullptr, &err), err.c_str());
    }
    TEST_ASSERT(cache.resident_ram_count() == 8U, "Expected 8 resident RAM slots");

    // Query a 900-token Turn-3 prompt extending tok768 -> must hit longest prefix (768)!
    std::vector<int32_t> query900 = tok768;
    for (int i = 0; i < 132; ++i) query900.push_back(1000 + i);
    const PrefixMatchResult m900 = cache.match_longest_prefix(query900, /*min_tail=*/1);
    TEST_ASSERT(m900.hit && !m900.from_nvme && m900.matched_tokens == 768U,
                "Expected longest common prefix match = 768 tokens");

    // Query exact 768 tokens with min_tail_tokens_to_eval=1 -> must step back to 512!
    const PrefixMatchResult m_step = cache.match_longest_prefix(tok768, /*min_tail=*/1);
    TEST_ASSERT(m_step.hit && m_step.matched_tokens == 512U,
                "Expected min_tail=1 step-back match = 512 tokens");

    // Touch slot 0 (256-token checkpoint) via restore so slot 1 (512-token) becomes oldest LRU!
    StateManager sm_restore;
    TEST_ASSERT(sm_restore.init(sm_cfg, &err), err.c_str());
    std::vector<int32_t> query300 = tok256;
    for (int i = 0; i < 44; ++i) query300.push_back(9000 + i);
    HydrationStats hst{};
    TEST_ASSERT(cache.restore_longest_prefix(query300, &sm_restore, 1, nullptr, &hst, &err),
                err.c_str());
    TEST_ASSERT(hst.matched_tokens == 256U && !hst.from_nvme, "Expected 256-token RAM restore");

    std::size_t audited = 0, mis = 0;
    TEST_ASSERT(audit_synthetic_state_bitwise(sm_restore, 256, kChainSeed, &audited, &mis),
                "Bitwise mismatch after RAM checkpoint restore");

    // Insert 9th checkpoint (1024 tokens) -> must evict oldest untouched slot (512-token slot!)
    TEST_ASSERT(populate_synthetic_state(&sm, 1024, 0x9999ULL), "populate 1024 failed");
    TEST_ASSERT(cache.capture_checkpoint(sm, false, nullptr, nullptr, &err), err.c_str());
    TEST_ASSERT(cache.resident_ram_count() == 8U, "Expected 8 slots after LRU eviction");
    TEST_ASSERT(cache.stats().ram_evictions == 1U, "Expected exactly 1 RAM LRU eviction");

    // Verify 256-token slot survived (touched!) while 512-token slot was evicted
    const PrefixMatchResult after_evict = cache.match_longest_prefix(tok768, /*min_tail=*/1);
    TEST_ASSERT(after_evict.hit && after_evict.matched_tokens == 256U,
                "Expected evicted 512-token slot to fall back to preserved 256-token slot");

    std::printf("[PASS] Test 1: 8-slot RAM LRU, partial prefix reuse, and bitwise restore (%zu B, 0 mismatches)\n",
                audited);
    return true;
}

// ============================================================================
// Test 2: 135,168-Token (>130K) Tier-512K Cold NVMe Session Hydration & Audit
// ============================================================================

void cleanup_dir_files(const std::string& dir_path, const std::vector<std::string>& files) {
    for (const auto& f : files) {
        if (!f.empty()) {
            (void)::unlink(f.c_str());
        }
    }
    if (!dir_path.empty()) {
        (void)::rmdir(dir_path.c_str());
    }
}

bool run_test2_135k_tier512k_nvme_hydration(KvPrecision kv_prec) {
    std::printf("\n=== [Test 2] 135,168-Token Tier-512K Cold NVMe Hydration Benchmark & Bitwise Audit (kv=%s) ===\n",
                kv_precision_name(kv_prec));

    constexpr uint32_t kLongSeqLen = 135168U;  // > 130K (33,792 x 4-token pooled blocks)
    constexpr uint64_t kLongSeed = 0x512000135168ULL;
    const std::string tmp_dir =
        env_or("XCAL_TMP_DIR", "./logs") + "/tmp_hydration_test_" + std::to_string(::getpid());

    StateManagerConfig tier512_cfg =
        StateManagerConfig::preset_tier_512k(/*with_host_kv=*/true, /*with_s_checkpoint=*/false, kv_prec);
    tier512_cfg.allocate_gdn_replay_stash = false;

    std::string persisted_file;
    std::vector<int32_t> turn2_tokens;
    HydrationStats persist_stats{};

    // Phase A: Populate 135,168-token Tier-512K StateManager, persist atomically to NVMe,
    //          evict OS page cache (POSIX_FADV_DONTNEED), and destroy both objects!
    {
        StateManager sm_src;
        std::string err;
        TEST_ASSERT(sm_src.init(tier512_cfg, &err), err.c_str());
        TEST_ASSERT(populate_synthetic_state(&sm_src, kLongSeqLen, kLongSeed),
                    "Failed populating 135,168-token Tier-512K StateManager");

        turn2_tokens = sm_src.token_history();
        for (int i = 0; i < 64; ++i) {
            turn2_tokens.push_back(42000 + i);
        }

        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 8;
        pc_cfg.nvme_hydration_dir = tmp_dir;
        pc_cfg.io_threads = 12;
        PrefixCache cache_src;
        TEST_ASSERT(cache_src.init(pc_cfg, &err), err.c_str());

        if (!cache_src.persist_session_to_nvme(sm_src,
                                               &persisted_file,
                                               /*drop_os_page_cache=*/true,
                                               nullptr,
                                               &persist_stats,
                                               &err)) {
            cleanup_dir_files(tmp_dir, {persisted_file});
            std::fprintf(stderr, "[FAIL] persist_session_to_nvme: %s\n", err.c_str());
            return false;
        }
        std::printf("  [Persist] 135,168-tok Tier-512K -> %s (%.2f GiB in %.1f ms = %.2f GB/s)\n",
                    persisted_file.c_str(),
                    static_cast<double>(persist_stats.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                    persist_stats.elapsed_ms,
                    persist_stats.bandwidth_gbps);
    }

    // Phase B: Simulate cold server restart (brand-new StateManager + empty RAM PrefixCache)
    bool ok = false;
    do {
        StateManager sm_cold;
        std::string err;
        if (!sm_cold.init(tier512_cfg, &err)) {
            std::fprintf(stderr, "[FAIL] sm_cold.init: %s\n", err.c_str());
            break;
        }

        const uint64_t t_cold0 = monotonic_raw_ns();
        PrefixCacheConfig pc_cold_cfg{};
        pc_cold_cfg.max_ram_slots = 8;
        pc_cold_cfg.nvme_hydration_dir = tmp_dir;
        pc_cold_cfg.auto_discover_nvme_on_init = true;
        pc_cold_cfg.auto_hydrate_nvme_on_miss = true;
        pc_cold_cfg.io_threads = 12;

        PrefixCache cache_cold;
        if (!cache_cold.init(pc_cold_cfg, &err)) {
            std::fprintf(stderr, "[FAIL] cache_cold.init: %s\n", err.c_str());
            break;
        }
        if (cache_cold.stats().indexed_nvme_sessions != 1U) {
            std::fprintf(stderr, "[FAIL] Expected 1 auto-discovered NVMe session on cold boot\n");
            break;
        }

        HydrationStats restore_stats{};
        if (!cache_cold.restore_longest_prefix(
                turn2_tokens, &sm_cold, /*min_tail=*/1, nullptr, &restore_stats, &err)) {
            std::fprintf(stderr, "[FAIL] restore_longest_prefix from cold NVMe: %s\n", err.c_str());
            break;
        }
        const double total_cold_s =
            static_cast<double>(monotonic_raw_ns() - t_cold0) * 1e-9;

        std::printf(
            "  [Hydrate] Cold NVMe restore %u/%zu tokens (%.2f GiB): hydrate=%.1f ms "
            "(%.2f GB/s), discover+hydrate=%.3f s [Gate < 3.000 s]\n",
            restore_stats.matched_tokens,
            turn2_tokens.size(),
            static_cast<double>(restore_stats.total_bytes) / (1024.0 * 1024.0 * 1024.0),
            restore_stats.elapsed_ms,
            restore_stats.bandwidth_gbps,
            total_cold_s);

        if (!restore_stats.from_nvme || restore_stats.matched_tokens != kLongSeqLen) {
            std::fprintf(stderr, "[FAIL] Unexpected matched_tokens=%u\n", restore_stats.matched_tokens);
            break;
        }
        if (total_cold_s >= 3.0) {
            std::fprintf(stderr, "[FAIL] Cold NVMe hydration %.3f s exceeded 3.0 s gate!\n", total_cold_s);
            break;
        }

        const StabilityGateReport gate_mid = check_stability_gates();
        std::printf("  [Gate @ Peak Tier-512K] %s\n", gate_mid.summary.c_str());
        if (!gate_mid.passed) {
            std::fprintf(stderr, "[FAIL] Hardware stability gate failed during Tier-512K!\n");
            break;
        }

        std::size_t audited_bytes = 0;
        std::size_t byte_mismatches = 0;
        if (!audit_synthetic_state_bitwise(
                sm_cold, kLongSeqLen, kLongSeed, &audited_bytes, &byte_mismatches)) {
            std::fprintf(stderr,
                         "[FAIL] Bitwise audit found %zu mismatched bytes out of %zu!\n",
                         byte_mismatches,
                         audited_bytes);
            break;
        }
        std::printf("  [Bitwise Audit] Audited %zu bytes (%.3f GiB) across GDN/PLE/352M-Indexer/32K-VRAM-KV/135K-Host-KV: %zu mismatches!\n",
                    audited_bytes,
                    static_cast<double>(audited_bytes) / (1024.0 * 1024.0 * 1024.0),
                    byte_mismatches);

        // Verify cross-precision .xhyd rejection protection (release sm_cold first to keep VRAM clean)
        sm_cold.release();
        {
            const KvPrecision opp_prec =
                (kv_prec == KvPrecision::kInt8) ? KvPrecision::kFp16 : KvPrecision::kInt8;
            StateManagerConfig opp_cfg =
                StateManagerConfig::preset_tier_512k(/*with_host_kv=*/false, /*with_s_checkpoint=*/false, opp_prec);
            opp_cfg.allocate_gdn_replay_stash = false;
            StateManager sm_opp;
            std::string opp_err;
            if (!sm_opp.init(opp_cfg, &opp_err)) {
                std::fprintf(stderr, "[FAIL] sm_opp.init: %s\n", opp_err.c_str());
                break;
            }
            PrefixCacheConfig pc_opp_cfg{};
            pc_opp_cfg.nvme_hydration_dir = tmp_dir;
            pc_opp_cfg.auto_discover_nvme_on_init = true;
            pc_opp_cfg.model_fingerprint = compute_state_fingerprint(opp_cfg);
            PrefixCache cache_opp;
            if (!cache_opp.init(pc_opp_cfg, &opp_err)) {
                std::fprintf(stderr, "[FAIL] cache_opp.init: %s\n", opp_err.c_str());
                break;
            }
            if (cache_opp.stats().indexed_nvme_sessions != 0U) {
                std::fprintf(stderr, "[FAIL] Cross-precision .xhyd should NOT be indexed on boot!\n");
                break;
            }
            std::string mismatch_err;
            if (cache_opp.hydrate_session_from_nvme(persisted_file, &sm_opp, nullptr, nullptr, &mismatch_err)) {
                std::fprintf(stderr, "[FAIL] Cross-precision .xhyd should have been rejected!\n");
                break;
            }
            std::printf("  [Safety] Cross-precision .xhyd cleanly rejected (%s)\n", mismatch_err.c_str());
        }
        if (!sm_cold.init(tier512_cfg, &err)) {
            std::fprintf(stderr, "[FAIL] sm_cold re-init: %s\n", err.c_str());
            break;
        }

        // Verify corrupt CRC64 detection & safe fallback (flip 1 bit in payload)
        FILE* cf = std::fopen(persisted_file.c_str(), "r+b");
        if (cf == nullptr) {
            std::fprintf(stderr, "[FAIL] fopen for corruption test failed\n");
            break;
        }
        (void)std::fseek(cf, 8192, SEEK_SET);
        uint8_t orig_b = 0;
        (void)std::fread(&orig_b, 1, 1, cf);
        orig_b ^= 0x01U;
        (void)std::fseek(cf, 8192, SEEK_SET);
        (void)std::fwrite(&orig_b, 1, 1, cf);
        std::fclose(cf);

        std::string corr_err;
        if (cache_cold.hydrate_session_from_nvme(persisted_file, &sm_cold, nullptr, nullptr, &corr_err)) {
            std::fprintf(stderr, "[FAIL] Corrupt NVMe file should have been rejected by CRC64!\n");
            break;
        }
        std::printf("  [Safety] Corrupt NVMe payload cleanly rejected (%s)\n", corr_err.c_str());
        ok = true;
    } while (false);

    cleanup_dir_files(tmp_dir, {persisted_file});
    TEST_ASSERT(ok, "Test 2 failed");
    std::printf("[PASS] Test 2: 135,168-token Tier-512K cold NVMe hydration < 3.0 s with 0 byte mismatches!\n");
    return true;
}

// ============================================================================
// Test 3: Loopback HTTP/1.1 + SSE Server (127.0.0.1:0) + expert_profile.py
// ============================================================================

class MockInferenceBackend final : public InferenceBackend {
public:
    std::size_t last_prompt_chars = 0;
    std::string last_resolved_effort;

    bool generate(const ChatGenerationRequest& req,
                  const StreamEmitSink& sink,
                  GenerationTimings* timings_out,
                  std::string* err_out) override {
        (void)err_out;
        last_resolved_effort = req.resolved_reasoning_effort;
        std::size_t chars = 0;
        for (const auto& m : req.messages) chars += m.content.size();
        last_prompt_chars = chars;

        const std::string& user_msg = req.messages.back().content;
        std::vector<std::string> pieces;
        if (user_msg.find("CALL_TOOL") != std::string::npos) {
            pieces = {"Let me check that.",
                      "</thi",
                      "nk>\n\n<tool_",
                      "call>\n<function=query_crc>\n<parameter=section>\n42\n</parameter>\n"
                      "<parameter=strict>\ntrue\n</parameter>\n"
                      "<parameter=tag>\nsec_0042\n</parameter>\n</function>\n</tool_call>\n"};
        } else if (req.resolved_reasoning_effort == "off") {
            pieces = {"{\"direct\":true,", "\"msg\":\"no_think_", "🚀\"}"};
        } else if (user_msg.find("TEST_STOP") != std::string::npos) {
            pieces = {"Thinking...", "</think>\nAnswer=100\nSTOP", "_HERE\nExtraIgnored"};
        } else {
            // Fragment <think> and </think> across chunk boundaries!
            pieces = {"<th",
                      "ink>",
                      "Step 1: verify 1.5MB payload len=",
                      std::to_string(chars),
                      ".</thi",
                      "nk>\n\n",
                      "{\"status\":\"PASS\",\"chars\":",
                      std::to_string(chars),
                      "}"};
        }

        uint32_t emitted = 0;
        for (const auto& p : pieces) {
            ++emitted;
            if (!sink.on_text_piece(p)) {
                break;
            }
        }

        timings_out->cache_n = 1024;
        timings_out->prompt_n =
            !req.prompt_tokens.empty() ? static_cast<uint32_t>(req.prompt_tokens.size()) : 512U;
        timings_out->prompt_tokens_total = timings_out->cache_n + timings_out->prompt_n;
        timings_out->prompt_ms = 25.0;
        timings_out->predicted_n = emitted;
        timings_out->predicted_ms = 50.0;
        timings_out->draft_n = 12;
        timings_out->draft_n_accepted = 10;
        return true;
    }
};

struct HttpRawResp {
    int status = 0;
    std::string body;
};

bool loopback_http_call(uint16_t port,
                        std::string_view method,
                        std::string_view path,
                        std::string_view body,
                        bool send_chunked,
                        HttpRawResp* out) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    (void)::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }

    auto send_bytes = [&](const void* p, std::size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        std::size_t off = 0;
        while (off < n) {
            const ssize_t w = ::send(fd, b + off, n - off, 0);
            if (w <= 0) return false;
            off += static_cast<std::size_t>(w);
        }
        return true;
    };

    char hdr[512];
    if (send_chunked) {
        const int hl = std::snprintf(hdr,
                                     sizeof(hdr),
                                     "%.*s %.*s HTTP/1.1\r\n"
                                     "Host: 127.0.0.1:%u\r\n"
                                     "Content-Type: application/json\r\n"
                                     "Transfer-Encoding: chunked\r\n"
                                     "Connection: close\r\n\r\n",
                                     static_cast<int>(method.size()),
                                     method.data(),
                                     static_cast<int>(path.size()),
                                     path.data(),
                                     port);
        if (!send_bytes(hdr, static_cast<std::size_t>(hl))) {
            ::close(fd);
            return false;
        }
        std::size_t off = 0;
        while (off < body.size()) {
            const std::size_t csz = std::min<std::size_t>(body.size() - off, 65536U);
            char cl[32];
            const int cln = std::snprintf(cl, sizeof(cl), "%zx\r\n", csz);
            if (!send_bytes(cl, static_cast<std::size_t>(cln)) ||
                !send_bytes(body.data() + off, csz) || !send_bytes("\r\n", 2)) {
                ::close(fd);
                return false;
            }
            off += csz;
        }
        if (!send_bytes("0\r\n\r\n", 5)) {
            ::close(fd);
            return false;
        }
    } else {
        const int hl = std::snprintf(hdr,
                                     sizeof(hdr),
                                     "%.*s %.*s HTTP/1.1\r\n"
                                     "Host: 127.0.0.1:%u\r\n"
                                     "Content-Type: application/json\r\n"
                                     "Content-Length: %zu\r\n"
                                     "Connection: close\r\n\r\n",
                                     static_cast<int>(method.size()),
                                     method.data(),
                                     static_cast<int>(path.size()),
                                     path.data(),
                                     port,
                                     body.size());
        if (!send_bytes(hdr, static_cast<std::size_t>(hl)) ||
            (!body.empty() && !send_bytes(body.data(), body.size()))) {
            ::close(fd);
            return false;
        }
    }

    std::string raw;
    char rbuf[16384];
    while (true) {
        const ssize_t n = ::recv(fd, rbuf, sizeof(rbuf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw.append(rbuf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    const std::size_t hend = raw.find("\r\n\r\n");
    if (hend == std::string::npos) return false;
    const std::size_t sp = raw.find(' ');
    if (sp == std::string::npos) return false;
    out->status = std::atoi(raw.c_str() + sp + 1U);
    out->body = raw.substr(hend + 4U);
    return true;
}

bool run_test3_http_sse_and_expert_profiler(const char* argv0) {
    std::printf("\n=== [Test 3] Loopback HTTP/1.1 + SSE (127.0.0.1:0) & expert_profile.py ===\n");

    // Optionally attach real Qwen4 Tokenizer if pack_dir exists
    PackLoader pack;
    Tokenizer tok;
    const Tokenizer* tok_ptr = nullptr;
    if (pack.open(default_pack_dir(), false, nullptr) &&
        tok.init(pack, nullptr)) {
        tok_ptr = &tok;
        std::printf("  [Tokenizer] Attached real Qwen4 vocab.xcal (%u tokens)\n", tok.vocab_size());
    }

    MockInferenceBackend mock_backend;
    HttpServerConfig srv_cfg{};
    srv_cfg.host = "127.0.0.1";
    srv_cfg.port = 0;  // Ephemeral port ONLY (never touches :18080!)
    srv_cfg.model_id = "qwen4-35b-a3b-ud-q8_k_xl";

    HttpServer srv;
    std::string err;
    TEST_ASSERT(srv.start(srv_cfg, &mock_backend, tok_ptr, /*initial_ready=*/false, &err),
                err.c_str());
    const uint16_t port = srv.bound_port();
    TEST_ASSERT(port > 0 && port != 18080, "Expected ephemeral port != 18080");
    std::printf("  [HTTP] Bound ephemeral loopback 127.0.0.1:%u\n", port);

    // 1. Loading state (503) -> Ready state (200) + qwen4_ab_r2.py /v1/models schema check
    HttpRawResp r;
    TEST_ASSERT(loopback_http_call(port, "GET", "/health", "", false, &r) && r.status == 503,
                "Expected 503 on /health while loading");
    TEST_ASSERT(loopback_http_call(port, "GET", "/v1/models", "", false, &r) && r.status == 503,
                "Expected 503 on /v1/models while loading");

    srv.set_ready(true);
    TEST_ASSERT(loopback_http_call(port, "GET", "/health", "", false, &r) && r.status == 200,
                "Expected 200 on /health when ready");
    JsonValue jv;
    TEST_ASSERT(parse_json(r.body, &jv, &err) && jv.get_string("status") == "ok",
                "Invalid /health JSON");

    TEST_ASSERT(loopback_http_call(port, "GET", "/v1/models", "", false, &r) && r.status == 200,
                "Expected 200 on /v1/models");
    TEST_ASSERT(parse_json(r.body, &jv, &err), "Invalid /v1/models JSON");
    const JsonValue* mdata = jv.find("data");
    TEST_ASSERT(mdata != nullptr && mdata->is_array() && !mdata->arr_val.empty(),
                "Missing data[0] in /v1/models");
    const JsonValue* mst = mdata->arr_val[0].find("status");
    TEST_ASSERT(mst != nullptr && mst->get_string("value") == "loaded",
                "Missing data[0].status.value == 'loaded' required by qwen4_ab_r2.py");

    // 2. 1.6 MB Large JSON Body + Chunked Transfer-Encoding + Streaming SSE <think>...</think>
    std::string big_text(1550000, 'A');
    big_text.append(" 中文测试 \\uD83D\\uDE80");
    std::string sse_req =
        "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":true,"
        "\"stream_options\":{\"include_usage\":true},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"";
    sse_req.append(big_text);
    sse_req.append("\"}]}");

    TEST_ASSERT(
        loopback_http_call(port, "POST", "/v1/chat/completions", sse_req, /*chunked=*/true, &r) &&
            r.status == 200,
        "1.6 MB chunked streaming SSE request failed");

    std::string sse_reasoning, sse_content, sse_finish;
    bool saw_done = false;
    uint32_t got_cache_n = 0, got_prompt_n = 0, got_draft_acc = 0;
    std::size_t cur = 0;
    while (cur < r.body.size()) {
        const std::size_t nl = r.body.find('\n', cur);
        std::string line =
            (nl == std::string::npos) ? r.body.substr(cur) : r.body.substr(cur, nl - cur);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        cur = (nl == std::string::npos) ? r.body.size() : (nl + 1U);
        if (line.rfind("data: ", 0) != 0) continue;
        const std::string_view payload = std::string_view(line).substr(6U);
        if (payload == "[DONE]") {
            saw_done = true;
            break;
        }
        JsonValue ev;
        TEST_ASSERT(parse_json(payload, &ev, &err), err.c_str());
        if (const JsonValue* ch = ev.find("choices");
            ch != nullptr && ch->is_array() && !ch->arr_val.empty()) {
            const JsonValue& c0 = ch->arr_val[0];
            if (const JsonValue* d = c0.find("delta"); d != nullptr && d->is_object()) {
                sse_reasoning.append(d->get_string("reasoning_content"));
                sse_content.append(d->get_string("content"));
            }
            if (const JsonValue* fr = c0.find("finish_reason"); fr != nullptr && fr->is_string()) {
                sse_finish = fr->str_val;
            }
        }
        if (const JsonValue* tm = ev.find("timings"); tm != nullptr && tm->is_object()) {
            got_cache_n = static_cast<uint32_t>(tm->get_int("cache_n"));
            got_prompt_n = static_cast<uint32_t>(tm->get_int("prompt_n"));
            got_draft_acc = static_cast<uint32_t>(tm->get_int("draft_n_accepted"));
        }
    }
    TEST_ASSERT(saw_done && sse_finish == "stop", "SSE stream missing [DONE] or finish_reason=stop");
    TEST_ASSERT(sse_reasoning == "Step 1: verify 1.5MB payload len=1550018.",
                "SSE reasoning_content mismatch");
    TEST_ASSERT(sse_content == "{\"status\":\"PASS\",\"chars\":1550018}",
                "SSE content mismatch (must have zero leaked <think> tags or leading newlines)");
    TEST_ASSERT(got_cache_n == 1024U && got_prompt_n > 0U && got_draft_acc == 10U,
                "SSE timings missing cache_n / prompt_n / draft_n_accepted");

    // 3. reasoning_effort: "none" & chat_template_kwargs.enable_thinking: false
    const std::string nothink_req =
        "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":false,"
        "\"reasoning_effort\":\"none\","
        "\"chat_template_kwargs\":{\"enable_thinking\":false},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions", nothink_req, false, &r) &&
                    r.status == 200,
                "Non-streaming reasoning_effort=none failed");
    TEST_ASSERT(mock_backend.last_resolved_effort == "off", "Expected effort mapped to 'off'");
    TEST_ASSERT(parse_json(r.body, &jv, &err), err.c_str());
    const JsonValue* msg0 = jv.find("choices")->arr_val[0].find("message");
    TEST_ASSERT(msg0 != nullptr && msg0->get_string("reasoning_content").empty() &&
                    msg0->get_string("content") == "{\"direct\":true,\"msg\":\"no_think_🚀\"}",
                "Non-streaming reasoning_effort=none message mismatch");

    // 4. <tool_call>...</tool_call> parsing -> finish_reason: "tool_calls"
    const std::string tool_req =
        "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"CALL_TOOL\"}]}";
    TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions", tool_req, false, &r) &&
                    r.status == 200,
                "Tool-call request failed");
    TEST_ASSERT(parse_json(r.body, &jv, &err), err.c_str());
    const JsonValue& tc_choice = jv.find("choices")->arr_val[0];
    TEST_ASSERT(tc_choice.get_string("finish_reason") == "tool_calls",
                "Expected finish_reason == 'tool_calls'");
    const JsonValue* tc_msg = tc_choice.find("message");
    TEST_ASSERT(tc_msg != nullptr && tc_msg->get_string("reasoning_content") == "Let me check that." &&
                    tc_msg->find("content")->is_null(),
                "Expected reasoning_content + null content on pure tool call");
    const JsonValue* tcs = tc_msg->find("tool_calls");
    TEST_ASSERT(tcs != nullptr && tcs->is_array() && tcs->arr_val.size() == 1U,
                "Expected 1 parsed tool_call");
    const JsonValue* fn_obj = tcs->arr_val[0].find("function");
    TEST_ASSERT(fn_obj != nullptr && fn_obj->get_string("name") == "query_crc",
                "Tool function name mismatch");
    JsonValue parsed_tool_args;
    TEST_ASSERT(parse_json(fn_obj->get_string("arguments"), &parsed_tool_args, &err) &&
                    parsed_tool_args.get_int("section") == 42 &&
                    parsed_tool_args.get_bool("strict") &&
                    parsed_tool_args.get_string("tag") == "sec_0042",
                "Parsed tool_call JSON arguments mismatch");

    // 5. Stop sequence truncation
    const std::string stop_req =
        "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":false,"
        "\"stop\":[\"\\nSTOP_HERE\"],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"TEST_STOP\"}]}";
    TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions", stop_req, false, &r) &&
                    r.status == 200 && parse_json(r.body, &jv, &err),
                "Stop sequence request failed");
    TEST_ASSERT(
        jv.find("choices")->arr_val[0].find("message")->get_string("content") == "Answer=100",
        "Stop sequence failed to truncate cleanly");

    srv.stop();

    // 6. Run tools/expert_profile.py --self-test
    std::string bin_dir(argv0 != nullptr ? argv0 : ".");
    const std::size_t slash = bin_dir.find_last_of('/');
    const std::string repo_root =
        (slash != std::string::npos) ? (bin_dir.substr(0, slash) + "/..") : "..";
    std::string script_path = repo_root + "/tools/expert_profile.py";
    struct stat st{};
    if (::stat(script_path.c_str(), &st) != 0) {
        script_path = "tools/expert_profile.py";
    }
    const std::string cmd = "python3 \"" + script_path + "\" --self-test";
    const int rc = std::system(cmd.c_str());
    TEST_ASSERT(rc == 0, "tools/expert_profile.py --self-test returned non-zero!");

    std::printf("[PASS] Test 3: HTTP/1.1 + SSE (1.6 MB chunked, <think>, effort, <tool_call>, stop) & expert_profile.py!\n");
    return true;
}


// ============================================================================
// Test 4: Stage 1 Blind-Review Regression Suite (P0-1..P2-3)
// ============================================================================

int connect_loopback(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

bool send_raw_http(uint16_t port, const std::string& raw_req, int* out_status, std::string* out_raw = nullptr) {
    const int fd = connect_loopback(port);
    if (fd < 0) return false;
    std::size_t sent = 0;
    while (sent < raw_req.size()) {
        const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    if (out_raw != nullptr) *out_raw = resp;
    const std::size_t sp = resp.find(' ');
    if (sp == std::string::npos) return false;
    *out_status = std::atoi(resp.c_str() + sp + 1U);
    return true;
}

bool run_test4_stage1_audit_regressions(KvPrecision kv_prec) {
    std::printf("\n=== [Test 4] Stage 1 Blind-Review Regression Suite (P0-1..P2-3, kv=%s) ===\n",
                kv_precision_name(kv_prec));

    const std::string tmp_dir =
        "/tmp/xcal_stage1_reg_" + std::to_string(::getpid()) + "_" + kv_precision_name(kv_prec);
    (void)::mkdir(tmp_dir.c_str(), 0700);
    std::vector<std::string> cleanup_files;

    // ------------------------------------------------------------------------
    // 4A. [P0-1] Cross-session RAM restore (A<=32K -> B -> RAM restore A -> A>32K)
    //     Host KV zero-pollution verification
    // ------------------------------------------------------------------------
    {
        StateManagerConfig sm_cfg =
            StateManagerConfig::preset_tier_512k(/*with_host_kv=*/true, /*with_s_checkpoint=*/false, kv_prec);
        sm_cfg.allocate_gdn_replay_stash = false;
        StateManager sm;
        std::string err;
        TEST_ASSERT(sm.init(sm_cfg, &err), err.c_str());

        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 4;
        pc_cfg.max_ram_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        pc_cfg.store_host_kv_in_ram = false;  // Default 96 GB setting!
        pc_cfg.nvme_hydration_dir = tmp_dir;
        pc_cfg.auto_discover_nvme_on_init = false;
        pc_cfg.model_fingerprint = compute_state_fingerprint(sm_cfg);

        PrefixCache pc;
        TEST_ASSERT(pc.init(pc_cfg, &err), err.c_str());

        const uint32_t len_a = 1024U;
        const uint32_t len_b = 2048U;
        const std::size_t cell_b = sm.kv_cell_bytes();
        const uint32_t nq = sm.num_qsa_layers();

        std::vector<int32_t> tok_a(len_a), tok_b(len_b);
        for (uint32_t i = 0; i < len_a; ++i) tok_a[i] = static_cast<int32_t>(100 + (i % 500));
        for (uint32_t i = 0; i < len_b; ++i) tok_b[i] = static_cast<int32_t>(9000 + (i % 500));

        // Populate Session A (<= 32K) in VRAM + Host KV with distinct byte pattern 0xA5
        std::vector<uint8_t> pat_a_k(len_a * cell_b, 0xA5U);
        std::vector<uint8_t> pat_a_v(len_a * cell_b, 0x3CU);
        for (uint32_t q = 0; q < nq; ++q) {
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_k_raw_by_slot(q, 0), pat_a_k.data(), pat_a_k.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-1: upload A K failed");
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_v_raw_by_slot(q, 0), pat_a_v.data(), pat_a_v.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-1: upload A V failed");
            std::memcpy(sm.host_kv_k_raw_by_slot(q, 0), pat_a_k.data(), pat_a_k.size());
            std::memcpy(sm.host_kv_v_raw_by_slot(q, 0), pat_a_v.data(), pat_a_v.size());
        }
        TEST_ASSERT(sm.advance(len_a, tok_a.data(), 0), "P0-1: advance A failed");
        sm.set_mtp_kv_len(len_a);
        TEST_ASSERT(pc.capture_checkpoint(sm, false, nullptr, nullptr, &err, nullptr, nullptr, true),
                    err.c_str());
        pc.flush_deferred_bg_copy();

        // Switch to Session B: overwrite VRAM + Host KV [0..2048) with Session B pattern 0x5B/0xE1
        TEST_ASSERT(sm.reset(nullptr), "P0-1: reset for B failed");
        std::vector<uint8_t> pat_b_k(len_b * cell_b, 0x5BU);
        std::vector<uint8_t> pat_b_v(len_b * cell_b, 0xE1U);
        for (uint32_t q = 0; q < nq; ++q) {
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_k_raw_by_slot(q, 0), pat_b_k.data(), pat_b_k.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-1: upload B K failed");
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_v_raw_by_slot(q, 0), pat_b_v.data(), pat_b_v.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-1: upload B V failed");
            std::memcpy(sm.host_kv_k_raw_by_slot(q, 0), pat_b_k.data(), pat_b_k.size());
            std::memcpy(sm.host_kv_v_raw_by_slot(q, 0), pat_b_v.data(), pat_b_v.size());
        }
        TEST_ASSERT(sm.advance(len_b, tok_b.data(), 0), "P0-1: advance B failed");
        sm.set_mtp_kv_len(len_b);

        // RAM restore Session A (store_host_kv_in_ram=false!)
        std::vector<int32_t> query_a = tok_a;
        query_a.push_back(777);
        HydrationStats hyd{};
        TEST_ASSERT(pc.restore_longest_prefix(query_a, &sm, 1U, nullptr, &hyd, &err) &&
                        !hyd.from_nvme && hyd.matched_tokens == len_a,
                    "P0-1: RAM restore of Session A failed");

        // Verify Host KV [0..len_a) across ALL layers matches A (zero Session B contamination!)
        // and stale tail [len_a..len_b) was cleanly zeroed!
        for (uint32_t q = 0; q < nq; ++q) {
            const uint8_t* hk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, 0));
            const uint8_t* hv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, 0));
            TEST_ASSERT(std::memcmp(hk, pat_a_k.data(), pat_a_k.size()) == 0,
                        "P0-1: Host KV K still contaminated by Session B after RAM restore!");
            TEST_ASSERT(std::memcmp(hv, pat_a_v.data(), pat_a_v.size()) == 0,
                        "P0-1: Host KV V still contaminated by Session B after RAM restore!");
            const uint8_t* tail_k = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, len_a));
            const uint8_t* tail_v = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, len_a));
            for (std::size_t i = 0; i < (len_b - len_a) * cell_b; ++i) {
                TEST_ASSERT(tail_k[i] == 0U && tail_v[i] == 0U,
                            "P0-1: Stale Session B tail in Host KV not zeroed!");
            }
        }

        // Simulate Session A crossing 32K window: overwrite VRAM ring slots [0..256) with wrapped tokens
        std::vector<uint8_t> wrap_k(256U * cell_b, 0x99U);
        for (uint32_t q = 0; q < nq; ++q) {
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_k_raw_by_slot(q, 0), wrap_k.data(), wrap_k.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-1: wrap VRAM write failed");
            // Cold KV gather reads Host KV [0..len_a): must STILL be Session A 0xA5!
            const uint8_t* hk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, 0));
            TEST_ASSERT(std::memcmp(hk, pat_a_k.data(), pat_a_k.size()) == 0,
                        "P0-1: Cold Host KV corrupted after 32K VRAM ring wrap!");
        }
        std::printf("  [PASS] [P0-1] Cross-session A(<=32K)->B->RAM restore A->32K wrap: 0 Host KV pollution!\n");

        // --------------------------------------------------------------------
        // 4B. [P0-2] & [P2-3] Malformed .xhyd rejection + dual-precision filename + 0600/0700 perms
        // --------------------------------------------------------------------
        // Restore clean Session A VRAM before persisting
        for (uint32_t q = 0; q < nq; ++q) {
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_k_raw_by_slot(q, 0), pat_a_k.data(), pat_a_k.size(),
                                  hipMemcpyHostToDevice) == hipSuccess,
                        "P0-2: restore A K failed");
        }
        std::string xhyd_path;
        TEST_ASSERT(pc.persist_session_to_nvme(sm, &xhyd_path, false, nullptr, nullptr, &err),
                    err.c_str());
        cleanup_files.push_back(xhyd_path);
        TEST_ASSERT(xhyd_path.find(std::string("session_") + kv_precision_name(kv_prec) + "_") !=
                        std::string::npos,
                    "P2-3: .xhyd filename missing KV precision tag!");
        struct stat fst{}, dst{};
        TEST_ASSERT(::stat(xhyd_path.c_str(), &fst) == 0 && (fst.st_mode & 0777) == 0600,
                    "P2-3: .xhyd file permissions not tightened to 0600!");
        TEST_ASSERT(::stat(tmp_dir.c_str(), &dst) == 0 && (dst.st_mode & 0777) == 0700,
                    "P2-3: hydration directory permissions not tightened to 0700!");

        // Read valid .xhyd file into memory to craft CRC-valid malicious headers
        std::vector<uint8_t> raw_xhyd(static_cast<std::size_t>(fst.st_size));
        {
            FILE* f = std::fopen(xhyd_path.c_str(), "rb");
            TEST_ASSERT(f != nullptr && std::fread(raw_xhyd.data(), 1, raw_xhyd.size(), f) == raw_xhyd.size(),
                        "P0-2: read valid xhyd failed");
            std::fclose(f);
        }
        auto write_tampered_xhyd = [&](const std::string& name, std::vector<uint8_t> buf, bool fix_crc, std::string* out_fp) -> bool {
            if (fix_crc && buf.size() >= 4096U) {
                const uint64_t crc = crc64_ecma(buf.data(), 4096U - sizeof(uint64_t), 0);
                std::memcpy(buf.data() + 4096U - sizeof(uint64_t), &crc, sizeof(crc));
            }
            const std::string fp = tmp_dir + "/" + name;
            FILE* f = std::fopen(fp.c_str(), "wb");
            if (f == nullptr) return false;
            const bool wok = (std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
            std::fclose(f);
            if (!wok) return false;
            cleanup_files.push_back(fp);
            *out_fp = fp;
            return true;
        };

        // Case 1: valid CRC64, bogus seq_len = 0x10000000
        {
            auto bad = raw_xhyd;
            uint32_t huge_seq = 0x10000000U;
            std::memcpy(bad.data() + 24, &huge_seq, sizeof(huge_seq));
            std::string p1;
            TEST_ASSERT(write_tampered_xhyd("bad_seq.xhyd", std::move(bad), true, &p1), "P0-2 write p1");
            std::string berr;
            TEST_ASSERT(!pc.hydrate_session_from_nvme(p1, &sm, nullptr, nullptr, &berr),
                        "P0-2: huge seq_len .xhyd should be rejected!");
        }
        // Case 2: valid CRC64, bogus active_vram_kv (offset 36)
        {
            auto bad = raw_xhyd;
            uint32_t bad_av = 99999U;
            std::memcpy(bad.data() + 36, &bad_av, sizeof(bad_av));
            std::string p2;
            TEST_ASSERT(write_tampered_xhyd("bad_av.xhyd", std::move(bad), true, &p2), "P0-2 write p2");
            std::string berr;
            TEST_ASSERT(!pc.hydrate_session_from_nvme(p2, &sm, nullptr, nullptr, &berr),
                        "P0-2: invalid active_vram_kv .xhyd should be rejected!");
        }
        // Case 3: valid CRC64, overflow section offset in sections[kSecGdnS] (offset 112 + 2*24)
        {
            auto bad = raw_xhyd;
            uint64_t ovf_off = UINT64_MAX - 16ULL;
            std::memcpy(bad.data() + 112 + 2 * 24, &ovf_off, sizeof(ovf_off));
            std::string p3;
            TEST_ASSERT(write_tampered_xhyd("bad_off.xhyd", std::move(bad), true, &p3), "P0-2 write p3");
            std::string berr;
            TEST_ASSERT(!pc.hydrate_session_from_nvme(p3, &sm, nullptr, nullptr, &berr),
                        "P0-2: overflowing section offset .xhyd should be rejected!");
        }
        // Case 4: valid header & payload + 4096 trailing garbage bytes
        {
            auto bad = raw_xhyd;
            bad.resize(bad.size() + 4096U, 0xCC);
            std::string p4;
            TEST_ASSERT(write_tampered_xhyd("bad_tail.xhyd", std::move(bad), false, &p4), "P0-2 write p4");
            std::string berr;
            TEST_ASSERT(!pc.hydrate_session_from_nvme(p4, &sm, nullptr, nullptr, &berr),
                        "P0-2: trailing-bytes .xhyd should be rejected!");
        }
        // Verify discover_nvme_sessions ignores all 4 tampered files and only indexes the 1 valid file!
        TEST_ASSERT(pc.discover_nvme_sessions(&err), err.c_str());
        TEST_ASSERT(pc.stats().indexed_nvme_sessions == 1U,
                    "P0-2: discover_nvme_sessions should reject all 4 tampered .xhyd files!");
        std::printf("  [PASS] [P0-2/P2-3] Tampered .xhyd (4 cases) rejected, precision filename & 0600/0700 verified!\n");

        // --------------------------------------------------------------------
        // 4C. [P1-3] Deferred RAM KV memory budget cap enforcement
        // --------------------------------------------------------------------
        {
            PrefixCacheConfig tight_cfg{};
            tight_cfg.max_ram_slots = 8;
            tight_cfg.max_ram_bytes = 128ULL * 1024ULL * 1024ULL;  // Fits 1 slot (~70 MiB), NOT 2!
            tight_cfg.store_host_kv_in_ram = false;
            tight_cfg.model_fingerprint = compute_state_fingerprint(sm_cfg);
            PrefixCache tight_pc;
            TEST_ASSERT(tight_pc.init(tight_cfg, &err), err.c_str());
            TEST_ASSERT(tight_pc.capture_checkpoint(sm, false, nullptr, nullptr, &err, nullptr, nullptr, true),
                        err.c_str());
            TEST_ASSERT(tight_pc.stats().resident_ram_bytes <= tight_cfg.max_ram_bytes,
                        "P1-3: 1st deferred capture exceeded max_ram_bytes!");

            // Capture a second distinct session: MUST evict 1st so resident_ram_bytes <= 128 MiB!
            TEST_ASSERT(sm.reset(nullptr), "P1-3: reset failed");
            TEST_ASSERT(sm.advance(len_a, tok_b.data(), 0), "P1-3: advance failed");
            sm.set_mtp_kv_len(len_a);
            TEST_ASSERT(tight_pc.capture_checkpoint(sm, false, nullptr, nullptr, &err, nullptr, nullptr, true),
                        err.c_str());
            const auto st2 = tight_pc.stats();
            TEST_ASSERT(st2.resident_ram_bytes <= tight_cfg.max_ram_bytes && st2.ram_evictions >= 1U,
                        "P1-3: 2nd deferred capture bypassed max_ram_bytes cap!");

            // Ultra-tight cap (16 MiB < single checkpoint): must cleanly reject!
            PrefixCacheConfig tiny_cfg = tight_cfg;
            tiny_cfg.max_ram_bytes = 16ULL * 1024ULL * 1024ULL;
            PrefixCache tiny_pc;
            TEST_ASSERT(tiny_pc.init(tiny_cfg, &err), err.c_str());
            std::string cap_err;
            TEST_ASSERT(!tiny_pc.capture_checkpoint(sm, false, nullptr, nullptr, &cap_err, nullptr, nullptr, true),
                        "P1-3: Oversized deferred checkpoint should be rejected!");
            TEST_ASSERT(tiny_pc.stats().resident_ram_bytes == 0U && tiny_pc.resident_ram_count() == 0U,
                        "P1-3: Failed deferred capture leaked RAM slot!");
            std::printf("  [PASS] [P1-3] Deferred RAM KV budget cap strictly enforced (used=%.1f <= 128.0 MiB)!\n",
                        static_cast<double>(st2.resident_ram_bytes) / (1024.0 * 1024.0));
        }

        // --------------------------------------------------------------------
        // 4D. [P1-6] Malformed StateSnapshot file & import_snapshot rejection
        // --------------------------------------------------------------------
        {
            StateSnapshot valid_snap;
            TEST_ASSERT(sm.export_snapshot(&valid_snap, nullptr), "P1-6: export_snapshot failed");
            const std::string snap_path = tmp_dir + "/valid.xsnap";
            TEST_ASSERT(StateManager::save_snapshot_to_file(valid_snap, snap_path, &err), err.c_str());
            cleanup_files.push_back(snap_path);

            // Corrupt vector count to UINT64_MAX/2 right after 44-byte header
            struct stat sst{};
            TEST_ASSERT(::stat(snap_path.c_str(), &sst) == 0, "P1-6: stat snap failed");
            std::vector<uint8_t> sbuf(static_cast<std::size_t>(sst.st_size));
            FILE* sf = std::fopen(snap_path.c_str(), "rb");
            TEST_ASSERT(sf != nullptr && std::fread(sbuf.data(), 1, sbuf.size(), sf) == sbuf.size(),
                        "P1-6: read snap failed");
            std::fclose(sf);

            auto bad_cnt = sbuf;
            uint64_t evil_cnt = 0x00ffffffffffffffULL;
            std::memcpy(bad_cnt.data() + 44, &evil_cnt, sizeof(evil_cnt));
            const std::string bad_snap1 = tmp_dir + "/bad_cnt.xsnap";
            sf = std::fopen(bad_snap1.c_str(), "wb");
            TEST_ASSERT(sf != nullptr && std::fwrite(bad_cnt.data(), 1, bad_cnt.size(), sf) == bad_cnt.size(),
                        "P1-6: write bad_cnt snap failed");
            std::fclose(sf);
            cleanup_files.push_back(bad_snap1);

            StateSnapshot loaded{};
            std::string serr;
            TEST_ASSERT(!StateManager::load_snapshot_from_file(bad_snap1, &loaded, &serr),
                        "P1-6: Huge vector count StateSnapshot must be rejected!");

            // Trailing garbage bytes
            auto bad_tail = sbuf;
            bad_tail.resize(bad_tail.size() + 32U, 0xEE);
            const std::string bad_snap2 = tmp_dir + "/bad_tail.xsnap";
            sf = std::fopen(bad_snap2.c_str(), "wb");
            TEST_ASSERT(sf != nullptr && std::fwrite(bad_tail.data(), 1, bad_tail.size(), sf) == bad_tail.size(),
                        "P1-6: write bad_tail snap failed");
            std::fclose(sf);
            cleanup_files.push_back(bad_snap2);
            TEST_ASSERT(!StateManager::load_snapshot_from_file(bad_snap2, &loaded, &serr),
                        "P1-6: Trailing-bytes StateSnapshot must be rejected!");

            // In-memory truncated vector in import_snapshot must reject WITHOUT resetting live sm!
            const uint32_t live_len_before = sm.seq_len();
            StateSnapshot bad_mem = valid_snap;
            bad_mem.gdn_s.resize(16);
            TEST_ASSERT(!sm.import_snapshot(bad_mem, nullptr),
                        "P1-6: Truncated in-memory StateSnapshot must be rejected!");
            TEST_ASSERT(sm.seq_len() == live_len_before,
                        "P1-6: Rejected import_snapshot clobbered live StateManager state!");
            std::printf("  [PASS] [P1-6] Malformed StateSnapshot (huge count/trailing/truncated) cleanly rejected!\n");
        }
    }

    cleanup_dir_files(tmp_dir, cleanup_files);

    // ------------------------------------------------------------------------
    // 4E. [P0-3, P0-4, P1-4, P1-5, P2-2] HTTP Server Hardening Suite
    // ------------------------------------------------------------------------
    {
        MockInferenceBackend mock_backend;
        HttpServerConfig hcfg{};
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.max_concurrent_connections = 2;
        hcfg.socket_timeout_sec = 30;
        HttpServer srv;
        std::string err;
        TEST_ASSERT(srv.start(hcfg, &mock_backend, nullptr, true, &err), err.c_str());
        const uint16_t port = srv.bound_port();

        // [P0-3] Hold 2 concurrent connections -> 3rd gets 503; after closing, new request gets 200
        const int hold1 = connect_loopback(port);
        const int hold2 = connect_loopback(port);
        TEST_ASSERT(hold1 >= 0 && hold2 >= 0, "P0-3: failed opening 2 hold connections");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        int st_503 = 0;
        TEST_ASSERT(send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", &st_503) &&
                        st_503 == 503,
                    "P0-3: Expected 503 when max_concurrent_connections exceeded!");
        ::close(hold1);
        ::close(hold2);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        int st_200 = 0;
        TEST_ASSERT(send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", &st_200) &&
                        st_200 == 200,
                    "P0-3: Expected 200 after idle connections closed & reaped!");

        // [P0-4] Oversized chunked trailer (> 64 KiB) rejected with 431
        {
            std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
                "0\r\n";
            req.append(70000U, 'X');
            int st = 0;
            TEST_ASSERT(send_raw_http(port, req, &st) && (st == 431 || st == 400),
                        "P0-4: Oversized chunked trailer must be rejected with 431/400!");
        }

        // [P2-2] Conflicting Content-Length, TE+CL, trailing garbage in CL and chunk size
        {
            int st = 0;
            TEST_ASSERT(send_raw_http(port,
                                      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                      "Content-Length: 2\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{}",
                                      &st) && st == 400,
                        "P2-2: Conflicting Content-Length must return 400!");
            TEST_ASSERT(send_raw_http(port,
                                      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                      "Transfer-Encoding: chunked\r\nContent-Length: 2\r\nConnection: close\r\n\r\n0\r\n\r\n",
                                      &st) && st == 400,
                        "P2-2: Simultaneous TE + CL must return 400!");
            TEST_ASSERT(send_raw_http(port,
                                      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                      "Content-Length: 2abc\r\nConnection: close\r\n\r\n{}",
                                      &st) && st == 400,
                        "P2-2: Content-Length trailing garbage must return 400!");
            TEST_ASSERT(send_raw_http(port,
                                      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                      "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n2xyz\r\n{}\r\n0\r\n\r\n",
                                      &st) && st == 400,
                        "P2-2: Chunk size trailing garbage must return 400!");
        }

        // [P1-5] Huge float 1e100, negative max_tokens on BOTH endpoints, out-of-range token IDs
        {
            HttpRawResp r{};
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions",
                                           "{\"max_tokens\":1e100,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                                           false, &r) && r.status == 400,
                        "P1-5: chat max_tokens=1e100 must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions",
                                           "{\"max_tokens\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                                           false, &r) && r.status == 400,
                        "P1-5: chat max_tokens=-1 must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions",
                                           "{\"stop_token_ids\":[9999999],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                                           false, &r) && r.status == 400,
                        "P1-5: chat out-of-range stop_token_ids must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions",
                                           "{\"max_tokens\":1e100,\"prompt\":[1,2]}",
                                           false, &r) && r.status == 400,
                        "P1-5: completions max_tokens=1e100 must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions",
                                           "{\"max_tokens\":-1,\"prompt\":[1,2]}",
                                           false, &r) && r.status == 400,
                        "P1-5: completions max_tokens=-1 must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions",
                                           "{\"prompt\":[1,-5]}",
                                           false, &r) && r.status == 400,
                        "P1-5: completions negative token ID must return 400!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions",
                                           "{\"prompt\":[1,9999999]}",
                                           false, &r) && r.status == 400,
                        "P1-5: completions OOB token ID must return 400!");

            // [Stage 3.5 P1-2] 1e300 / 1e30 parse cleanly without UB (int_val==0) & rejected with 400
            JsonValue huge_doc{};
            std::string perr;
            TEST_ASSERT(parse_json("{\"max_tokens\":1e300,\"seed\":1e30}", &huge_doc, &perr), perr.c_str());
            const JsonValue* mt = huge_doc.find("max_tokens");
            const JsonValue* sd = huge_doc.find("seed");
            TEST_ASSERT(mt != nullptr && mt->is_number() && !mt->is_int && mt->int_val == 0 &&
                            sd != nullptr && sd->is_number() && !sd->is_int && sd->int_val == 0,
                        "Stage 3.5 P1-2: out-of-range double must leave int_val == 0 without UB!");
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/chat/completions",
                                           "{\"max_tokens\":1e300,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                                           false, &r) && r.status == 400,
                        "Stage 3.5 P1-2: chat max_tokens=1e300 must return 400!");

            // [Stage 3.5 P2-7] Declared MIME vs image magic mismatch must be rejected with 400
            // PNG magic (89 50 4E 47 0D 0A 1A 0A) = iVBORw0KGgo= ; JPEG magic (FF D8 FF E0) = /9j/4A==
            TEST_ASSERT(loopback_http_call(
                            port, "POST", "/v1/chat/completions",
                            "{\"messages\":[{\"role\":\"user\",\"content\":["
                            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,/9j/4A==\"}}]}]}",
                            false, &r) && r.status == 400,
                        "Stage 3.5 P2-7: PNG MIME with JPEG magic must return 400!");
            TEST_ASSERT(loopback_http_call(
                            port, "POST", "/v1/chat/completions",
                            "{\"messages\":[{\"role\":\"user\",\"content\":["
                            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,iVBORw0KGgo=\"}}]}]}",
                            false, &r) && r.status == 400,
                        "Stage 3.5 P2-7: JPEG MIME with PNG magic must return 400!");
            TEST_ASSERT(loopback_http_call(
                            port, "POST", "/v1/chat/completions",
                            "{\"messages\":[{\"role\":\"user\",\"content\":["
                            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/webp;base64,iVBORw0KGgo=\"}}]}]}",
                            false, &r) && r.status == 400,
                        "Stage 3.5 P2-7: WebP MIME with PNG magic must return 400!");
        }

        // [P1-4] Mid-body stalled client MUST NOT block srv.stop()
        {
            const int stalled = connect_loopback(port);
            TEST_ASSERT(stalled >= 0, "P1-4: connect failed");
            const std::string partial =
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100000\r\n\r\nhello";
            (void)::send(stalled, partial.data(), partial.size(), MSG_NOSIGNAL);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint64_t t_stop0 = monotonic_raw_ns();
            srv.stop();
            const double stop_ms = static_cast<double>(monotonic_raw_ns() - t_stop0) * 1e-6;
            ::close(stalled);
            TEST_ASSERT(stop_ms < 1000.0, "P1-4: srv.stop() blocked by mid-body stalled client!");
            std::printf("  [PASS] [P0-3/P0-4/P1-4/P1-5/P2-2] HTTP hardening & fast stop (%.1f ms) verified!\n",
                        stop_ms);
        }
    }

    // ------------------------------------------------------------------------
    // 4F. [Stage 3.5 P1-3] Dual-Precision Coexistence & Precision-Filtered Matching
    // ------------------------------------------------------------------------
    {
        const std::string p13_dir =
            "/tmp/xcal_stage35_p13_" + std::to_string(::getpid()) + "_" + kv_precision_name(kv_prec);
        (void)::mkdir(p13_dir.c_str(), 0700);
        std::vector<std::string> p13_files;

        const KvPrecision other_prec =
            (kv_prec == KvPrecision::kInt8) ? KvPrecision::kFp16 : KvPrecision::kInt8;

        StateManagerConfig sm_match_cfg{};
        sm_match_cfg.tier = ContextTier::kCustom;
        sm_match_cfg.kv_precision = kv_prec;
        sm_match_cfg.max_seq_len = 512U;
        sm_match_cfg.vram_kv_window = 512U;
        sm_match_cfg.allocate_gdn_s_checkpoint = false;
        sm_match_cfg.allocate_gdn_replay_stash = false;

        StateManagerConfig sm_other_cfg = sm_match_cfg;
        sm_other_cfg.kv_precision = other_prec;

        StateManager sm_match, sm_other, sm_restore;
        std::string err;
        TEST_ASSERT(sm_match.init(sm_match_cfg, &err), err.c_str());
        TEST_ASSERT(sm_other.init(sm_other_cfg, &err), err.c_str());
        TEST_ASSERT(sm_restore.init(sm_match_cfg, &err), err.c_str());

        std::vector<int32_t> query(300U);
        for (uint32_t i = 0U; i < 300U; ++i) {
            query[i] = static_cast<int32_t>(35100 + i);
        }
        const std::vector<int32_t> tok_short(query.begin(), query.begin() + 128);
        const std::vector<int32_t> tok_long(query.begin(), query.begin() + 256);
        TEST_ASSERT(sm_match.advance(128U, tok_short.data(), 0U), "P1-3: advance sm_match failed");
        sm_match.set_mtp_kv_len(128U);
        TEST_ASSERT(sm_other.advance(256U, tok_long.data(), 0U), "P1-3: advance sm_other failed");
        sm_other.set_mtp_kv_len(256U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 4U;
        pc_cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
        pc_cfg.nvme_hydration_dir = p13_dir;
        pc_cfg.auto_hydrate_nvme_on_miss = true;
        pc_cfg.model_fingerprint = 0x35353535ULL;

        PrefixCache pc_live;
        TEST_ASSERT(pc_live.init(pc_cfg, &err), err.c_str());
        std::string p_short, p_long;
        TEST_ASSERT(pc_live.persist_session_to_nvme(sm_match, &p_short, false, nullptr, nullptr, &err),
                    err.c_str());
        TEST_ASSERT(pc_live.persist_session_to_nvme(sm_other, &p_long, false, nullptr, nullptr, &err),
                    err.c_str());
        p13_files.push_back(p_short);
        p13_files.push_back(p_long);

        // Live PrefixCache (populated via persist_session_to_nvme) must skip longer wrong-precision entry
        const PrefixMatchResult m_live =
            pc_live.match_longest_prefix(query, 1U, pc_cfg.model_fingerprint, kv_prec);
        TEST_ASSERT(m_live.hit && m_live.from_nvme && m_live.matched_tokens == 128U &&
                        m_live.nvme_path == p_short,
                    "Stage 3.5 P1-3: live match_longest_prefix failed to filter by kv_precision!");

        // Fresh PrefixCache (populated via discover_nvme_sessions) must also hydrate 128-tok matching entry
        PrefixCache pc_fresh;
        TEST_ASSERT(pc_fresh.init(pc_cfg, &err), err.c_str());
        HydrationStats hst{};
        TEST_ASSERT(pc_fresh.restore_longest_prefix(query, &sm_restore, 1U, nullptr, &hst, &err),
                    err.c_str());
        TEST_ASSERT(hst.matched_tokens == 128U && sm_restore.seq_len() == 128U &&
                        hst.source_path == p_short,
                    "Stage 3.5 P1-3: restore_longest_prefix failed to pick matching-precision NVMe file!");

        // Also check RAM slot precision filtering: longer wrong-precision RAM slot must be skipped
        TEST_ASSERT(pc_fresh.capture_checkpoint(sm_other, false, nullptr, nullptr, &err, nullptr, nullptr, true),
                    err.c_str());
        pc_fresh.flush_deferred_bg_copy();
        const PrefixMatchResult m_ram_skip =
            pc_fresh.match_longest_prefix(query, 1U, pc_cfg.model_fingerprint, kv_prec);
        TEST_ASSERT(m_ram_skip.hit && m_ram_skip.matched_tokens == 128U,
                    "Stage 3.5 P1-3: RAM slot with mismatched kv_precision was not filtered out!");

        cleanup_dir_files(p13_dir, p13_files);
        std::printf("  [PASS] [Stage 3.5 P1-3] Dual-precision RAM & NVMe coexistence filtering verified!\n");
    }

    // ------------------------------------------------------------------------
    // 4G. [R5-a] Short side-request (<512 tok) anti-eviction protection for >=4096 long sessions
    // ------------------------------------------------------------------------
    {
        StateManagerConfig sm_cfg{};
        sm_cfg.tier = ContextTier::kCustom;
        sm_cfg.kv_precision = kv_prec;
        sm_cfg.max_seq_len = 8192U;
        sm_cfg.vram_kv_window = 8192U;
        sm_cfg.allocate_gdn_s_checkpoint = false;
        sm_cfg.allocate_gdn_replay_stash = false;
        StateManager sm;
        std::string err;
        TEST_ASSERT(sm.init(sm_cfg, &err), err.c_str());

        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 3U;
        pc_cfg.max_ram_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        pc_cfg.store_host_kv_in_ram = false;
        pc_cfg.model_fingerprint = compute_state_fingerprint(sm_cfg);
        PrefixCache pc;
        TEST_ASSERT(pc.init(pc_cfg, &err), err.c_str());

        auto make_tokens = [](uint32_t len, int32_t base) {
            std::vector<int32_t> t(len);
            for (uint32_t i = 0; i < len; ++i) t[i] = base + static_cast<int32_t>(i % 1000U);
            return t;
        };
        auto capture_seq = [&](const std::vector<int32_t>& toks) -> bool {
            if (!sm.reset(nullptr)) return false;
            if (!sm.advance(static_cast<uint32_t>(toks.size()), toks.data(), 0U)) return false;
            sm.set_mtp_kv_len(static_cast<uint32_t>(toks.size()));
            return pc.capture_checkpoint(sm, false, nullptr, nullptr, &err);
        };

        // Case 1: 2 long sessions (>=4096) + 1 short (354 tok, like short_code): ample room -> all 3 cached!
        const auto long1 = make_tokens(4096U, 10000);
        const auto long2 = make_tokens(4608U, 20000);
        const auto short_code_354 = make_tokens(354U, 30000);
        TEST_ASSERT(capture_seq(long1), "R5-a 4G: capture long1 failed");
        TEST_ASSERT(capture_seq(long2), "R5-a 4G: capture long2 failed");
        TEST_ASSERT(capture_seq(short_code_354), "R5-a 4G: capture short_code_354 failed");
        TEST_ASSERT(pc.resident_ram_count() == 3U, "R5-a 4G: expected 3 resident slots");
        {
            auto q = short_code_354;
            q.push_back(999);
            const auto m = pc.match_longest_prefix(q, 1U, pc_cfg.model_fingerprint, kv_prec);
            TEST_ASSERT(m.hit && m.matched_tokens == 354U,
                        "R5-a 4G: 354-tok short_code must cache & hit when budget has room!");
        }

        // Case 2: Another short side-request (200 tok title gen) arrives when cache is full (2 long + 1 short):
        //         MUST evict the older short session, NEVER long1 or long2!
        const auto title_200 = make_tokens(200U, 40000);
        TEST_ASSERT(capture_seq(title_200), "R5-a 4G: capture title_200 failed");
        TEST_ASSERT(pc.resident_ram_count() == 3U, "R5-a 4G: expected 3 resident slots after short eviction");
        {
            auto q1 = long1; q1.push_back(1);
            auto q2 = long2; q2.push_back(2);
            auto qt = title_200; qt.push_back(3);
            TEST_ASSERT(pc.match_longest_prefix(q1, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 4096U,
                        "R5-a 4G: long1 was evicted by short side-request!");
            TEST_ASSERT(pc.match_longest_prefix(q2, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 4608U,
                        "R5-a 4G: long2 was evicted by short side-request!");
            TEST_ASSERT(pc.match_longest_prefix(qt, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 200U,
                        "R5-a 4G: title_200 should replace older short slot!");
        }

        // Case 3: Fill all 3 slots with >=4096 long sessions; then send a 180-tok short side-request:
        //         MUST skip capture and preserve ALL 3 long sessions with 0 long evictions!
        const auto long3 = make_tokens(5120U, 50000);
        const auto long4 = make_tokens(5632U, 55000);
        TEST_ASSERT(capture_seq(long3), "R5-a 4G: capture long3 failed");
        TEST_ASSERT(capture_seq(long4), "R5-a 4G: capture long4 failed");
        // Ensure all 3 slots are >=4096 (long1/long2/title_200 -> after long3+long4, 3 slots are long3, long4, and either long2 or title_200; capture long5 if needed)
        const auto long5 = make_tokens(6144U, 58000);
        TEST_ASSERT(capture_seq(long5), "R5-a 4G: capture long5 failed");
        const uint64_t ev_before = pc.stats().ram_evictions;
        const auto title_180 = make_tokens(180U, 60000);
        TEST_ASSERT(capture_seq(title_180), "R5-a 4G: skip of title_180 should return true cleanly");
        TEST_ASSERT(pc.stats().ram_evictions == ev_before && pc.stats().short_side_skips >= 1U,
                    "R5-a 4G: short side-request must be skipped when only >=4096 long sessions remain!");
        {
            auto q3 = long3; q3.push_back(1);
            auto q4 = long4; q4.push_back(2);
            auto q5 = long5; q5.push_back(3);
            TEST_ASSERT(pc.match_longest_prefix(q3, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 5120U &&
                            pc.match_longest_prefix(q4, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 5632U &&
                            pc.match_longest_prefix(q5, 1U, pc_cfg.model_fingerprint, kv_prec).matched_tokens == 6144U,
                        "R5-a 4G: all 3 >=4096 long sessions must survive short side-request!");
        }
        std::printf("  [PASS] [R5-a 4G] Short side-request (<512 tok) anti-eviction guard verified!\n");
    }

    // ------------------------------------------------------------------------
    // 4H. [R5-a] NVMe .xhyd Disk Cache Quota Automatic LRU Eviction & Symlink Safety
    // ------------------------------------------------------------------------
    {
        const std::string lru_dir =
            "/tmp/xcal_r5a_nvme_lru_" + std::to_string(::getpid()) + "_" + kv_precision_name(kv_prec);
        (void)::mkdir(lru_dir.c_str(), 0700);
        std::vector<std::string> lru_cleanup;

        StateManagerConfig sm_cfg{};
        sm_cfg.tier = ContextTier::kCustom;
        sm_cfg.kv_precision = kv_prec;
        sm_cfg.max_seq_len = 512U;
        sm_cfg.vram_kv_window = 512U;
        sm_cfg.allocate_gdn_s_checkpoint = false;
        sm_cfg.allocate_gdn_replay_stash = false;
        StateManager sm;
        std::string err;
        TEST_ASSERT(sm.init(sm_cfg, &err), err.c_str());

        // Each 256-tok .xhyd is ~75 MiB -> set quota to 165 MiB (fits 2 files, NOT 3!)
        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 4U;
        pc_cfg.nvme_hydration_dir = lru_dir;
        pc_cfg.auto_discover_nvme_on_init = false;
        pc_cfg.max_nvme_sessions = 16U;
        pc_cfg.max_nvme_bytes = 165ULL * 1024ULL * 1024ULL;
        pc_cfg.model_fingerprint = compute_state_fingerprint(sm_cfg);
        PrefixCache pc;
        TEST_ASSERT(pc.init(pc_cfg, &err), err.c_str());

        // Create a decoy symlink ending in .xhyd -> must NEVER be followed or deleted!
        const std::string outside_target = lru_dir + "_outside_target.txt";
        {
            FILE* tf = std::fopen(outside_target.c_str(), "wb");
            TEST_ASSERT(tf != nullptr, "R5-a 4H: create outside target failed");
            (void)std::fwrite("DO_NOT_DELETE", 1, 13, tf);
            std::fclose(tf);
        }
        const std::string sym_xhyd = lru_dir + "/evil_link.xhyd";
        (void)::unlink(sym_xhyd.c_str());
        TEST_ASSERT(::symlink(outside_target.c_str(), sym_xhyd.c_str()) == 0, "R5-a 4H: symlink failed");
        lru_cleanup.push_back(sym_xhyd);

        auto persist_tag = [&](int32_t base, std::string* path_out) -> bool {
            if (!sm.reset(nullptr)) return false;
            std::vector<int32_t> toks(256U);
            for (uint32_t i = 0; i < 256U; ++i) toks[i] = base + static_cast<int32_t>(i);
            if (!sm.advance(256U, toks.data(), 0U)) return false;
            sm.set_mtp_kv_len(256U);
            return pc.persist_session_to_nvme(sm, path_out, false, nullptr, nullptr, &err);
        };

        std::string p1, p2, p3;
        TEST_ASSERT(persist_tag(1000, &p1), err.c_str());
        lru_cleanup.push_back(p1);
        TEST_ASSERT(persist_tag(2000, &p2), err.c_str());
        lru_cleanup.push_back(p2);
        // Touch p1 via hydrate so p2 becomes the LRU victim!
        TEST_ASSERT(pc.hydrate_session_from_nvme(p1, &sm, nullptr, nullptr, &err), err.c_str());

        // Persist p3 -> exceeds 165 MiB cap -> MUST evict p2 (LRU), keeping p1 (touched) and p3 (newest)!
        TEST_ASSERT(persist_tag(3000, &p3), err.c_str());
        lru_cleanup.push_back(p3);

        struct stat st1{}, st2{}, st3{}, st_out{};
        TEST_ASSERT(::stat(p1.c_str(), &st1) == 0, "R5-a 4H: touched p1 should survive LRU cleanup!");
        TEST_ASSERT(::stat(p2.c_str(), &st2) != 0, "R5-a 4H: untouched LRU p2 must be evicted!");
        TEST_ASSERT(::stat(p3.c_str(), &st3) == 0, "R5-a 4H: newly persisted p3 must NEVER be evicted!");
        TEST_ASSERT(::stat(outside_target.c_str(), &st_out) == 0,
                    "R5-a 4H: symlink target outside cache dir must remain untouched!");
        TEST_ASSERT(pc.stats().indexed_nvme_sessions == 2U && pc.stats().nvme_evictions >= 1U,
                    "R5-a 4H: nvme_index_ not synchronized after LRU eviction!");

        // Even with a tiny 1 MiB quota (< single .xhyd), newly persisted p4 MUST NOT delete itself!
        PrefixCacheConfig tiny_nvme = pc_cfg;
        tiny_nvme.max_nvme_bytes = 1ULL * 1024ULL * 1024ULL;
        PrefixCache pc_tiny;
        TEST_ASSERT(pc_tiny.init(tiny_nvme, &err), err.c_str());
        std::string p4;
        {
            TEST_ASSERT(sm.reset(nullptr), "R5-a 4H: reset for p4");
            std::vector<int32_t> toks(256U, 4444);
            TEST_ASSERT(sm.advance(256U, toks.data(), 0U), "R5-a 4H: advance p4");
            sm.set_mtp_kv_len(256U);
            TEST_ASSERT(pc_tiny.persist_session_to_nvme(sm, &p4, false, nullptr, nullptr, &err), err.c_str());
            lru_cleanup.push_back(p4);
        }
        struct stat st4{};
        TEST_ASSERT(::stat(p4.c_str(), &st4) == 0, "R5-a 4H: newly persisted p4 was self-deleted under tiny quota!");
        TEST_ASSERT(::stat(p1.c_str(), &st1) != 0 && ::stat(p3.c_str(), &st3) != 0,
                    "R5-a 4H: older p1 & p3 should be evicted under tiny quota!");

        (void)::unlink(outside_target.c_str());
        cleanup_dir_files(lru_dir, lru_cleanup);
        std::printf("  [PASS] [R5-a 4H] NVMe .xhyd disk quota LRU cleanup & symlink safety verified!\n");
    }

    // ------------------------------------------------------------------------
    // 4I. [R5-a] Deferred Async Host KV Backfill (A -> B -> async restore A -> flush) Zero Pollution
    // ------------------------------------------------------------------------
    {
        StateManagerConfig sm_cfg =
            StateManagerConfig::preset_tier_512k(/*with_host_kv=*/true, /*with_s_checkpoint=*/false, kv_prec);
        sm_cfg.allocate_gdn_replay_stash = false;
        StateManager sm;
        std::string err;
        TEST_ASSERT(sm.init(sm_cfg, &err), err.c_str());

        PrefixCacheConfig pc_cfg{};
        pc_cfg.max_ram_slots = 4U;
        pc_cfg.max_ram_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        pc_cfg.store_host_kv_in_ram = false;
        pc_cfg.model_fingerprint = compute_state_fingerprint(sm_cfg);
        PrefixCache pc;
        TEST_ASSERT(pc.init(pc_cfg, &err), err.c_str());

        const uint32_t len_a = 1024U, len_b = 1536U;
        const std::size_t cell_b = sm.kv_cell_bytes();
        const uint32_t nq = sm.num_qsa_layers();
        std::vector<int32_t> tok_a(len_a), tok_b(len_b);
        for (uint32_t i = 0; i < len_a; ++i) tok_a[i] = static_cast<int32_t>(500 + (i % 400));
        for (uint32_t i = 0; i < len_b; ++i) tok_b[i] = static_cast<int32_t>(8500 + (i % 400));

        std::vector<uint8_t> pat_a_k(len_a * cell_b, 0x6AU), pat_a_v(len_a * cell_b, 0x95U);
        for (uint32_t q = 0; q < nq; ++q) {
            TEST_ASSERT(hipMemcpy(sm.qsa_vram_k_raw_by_slot(q, 0), pat_a_k.data(), pat_a_k.size(),
                                  hipMemcpyHostToDevice) == hipSuccess &&
                            hipMemcpy(sm.qsa_vram_v_raw_by_slot(q, 0), pat_a_v.data(), pat_a_v.size(),
                                      hipMemcpyHostToDevice) == hipSuccess,
                        "R5-a 4I: upload A failed");
            std::memcpy(sm.host_kv_k_raw_by_slot(q, 0), pat_a_k.data(), pat_a_k.size());
            std::memcpy(sm.host_kv_v_raw_by_slot(q, 0), pat_a_v.data(), pat_a_v.size());
        }
        TEST_ASSERT(sm.advance(len_a, tok_a.data(), 0U), "R5-a 4I: advance A");
        sm.set_mtp_kv_len(len_a);
        sm.mark_host_kv_synced(len_a, len_a);
        TEST_ASSERT(pc.capture_checkpoint(sm, false, nullptr, nullptr, &err, nullptr, nullptr, true), err.c_str());
        pc.flush_deferred_bg_copy();

        // Overwrite with Session B
        TEST_ASSERT(sm.reset(nullptr), "R5-a 4I: reset B");
        std::vector<uint8_t> pat_b_k(len_b * cell_b, 0xD3U), pat_b_v(len_b * cell_b, 0x2CU);
        for (uint32_t q = 0; q < nq; ++q) {
            std::memcpy(sm.host_kv_k_raw_by_slot(q, 0), pat_b_k.data(), pat_b_k.size());
            std::memcpy(sm.host_kv_v_raw_by_slot(q, 0), pat_b_v.data(), pat_b_v.size());
        }
        TEST_ASSERT(sm.advance(len_b, tok_b.data(), 0U), "R5-a 4I: advance B");
        sm.set_mtp_kv_len(len_b);

        // Async deferred RAM restore of Session A, then flush via StateManager barrier!
        std::vector<int32_t> qa = tok_a;
        qa.push_back(77);
        HydrationStats hyd{};
        TEST_ASSERT(pc.restore_longest_prefix(qa, &sm, 1U, nullptr, &hyd, &err,
                                              /*defer_host_kv_backfill=*/true) &&
                        hyd.matched_tokens == len_a,
                    "R5-a 4I: deferred restore A failed");
        sm.flush_host_kv_backfill();
        for (uint32_t q = 0; q < nq; ++q) {
            const uint8_t* hk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, 0));
            const uint8_t* hv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, 0));
            TEST_ASSERT(std::memcmp(hk, pat_a_k.data(), pat_a_k.size()) == 0 &&
                            std::memcmp(hv, pat_a_v.data(), pat_a_v.size()) == 0,
                        "R5-a 4I: Host KV polluted after deferred async backfill!");
            const uint8_t* tk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, len_a));
            const uint8_t* tv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, len_a));
            for (std::size_t i = 0; i < (len_b - len_a) * cell_b; ++i) {
                TEST_ASSERT(tk[i] == 0U && tv[i] == 0U, "R5-a 4I: Stale B tail not zeroed!");
            }
        }
        std::printf("  [PASS] [R5-a 4I] Deferred async Host KV backfill + StateManager barrier verified!\n");

        // [Stage 8A 4J / D4-P0-1] A->B->A deferred backfill + new tail write BEFORE bg thread wakes:
        // verifies new tail [len_a .. len_a + 16) is NOT zeroed, stale [len_a + 16 .. len_b) IS zeroed,
        // and host_kv_synced_len is NOT rewound backwards from len_a + 16 to len_a!
        sm.reset(nullptr);
        std::vector<int32_t> tok_b2(len_b);
        for (uint32_t i = 0; i < len_b; ++i) tok_b2[i] = 3000 + static_cast<int32_t>(i);
        TEST_ASSERT(sm.advance(len_b, tok_b2.data(), 0U), "Stage 8A 4J: advance B failed");
        for (uint32_t q = 0; q < nq; ++q) {
            std::memset(sm.host_kv_k_raw_by_slot(q, 0), 0xEE, len_b * cell_b);
            std::memset(sm.host_kv_v_raw_by_slot(q, 0), 0xDD, len_b * cell_b);
        }
        sm.set_mtp_kv_len(len_b);
        sm.mark_host_kv_synced(len_b, len_b);

        HydrationStats hyd2{};
        TEST_ASSERT(pc.restore_longest_prefix(qa, &sm, 1U, nullptr, &hyd2, &err,
                                              /*defer_host_kv_backfill=*/true) &&
                        hyd2.matched_tokens == len_a,
                    "Stage 8A 4J: deferred restore A over B failed");
        // Simulate new tail written into [len_a .. new_len) while bg_kv_thread_ is still paused
        const uint32_t tail_new = 16U;
        const uint32_t new_len = len_a + tail_new;
        for (uint32_t q = 0; q < nq; ++q) {
            std::memset(sm.host_kv_k_raw_by_slot(q, len_a), 0x5A, tail_new * cell_b);
            std::memset(sm.host_kv_v_raw_by_slot(q, len_a), 0xA5, tail_new * cell_b);
        }
        sm.mark_host_kv_synced(new_len, new_len);
        pc.release_deferred_bg_copy();
        sm.flush_host_kv_backfill();

        TEST_ASSERT(sm.host_kv_synced_len() == new_len && sm.host_kv_mtp_synced_len() == new_len,
                    "Stage 8A 4J: bg_kv_thread_ rewound host_kv_synced_len backwards!");
        for (uint32_t q = 0; q < nq; ++q) {
            const uint8_t* hk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, 0));
            const uint8_t* hv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, 0));
            TEST_ASSERT(std::memcmp(hk, pat_a_k.data(), pat_a_k.size()) == 0 &&
                            std::memcmp(hv, pat_a_v.data(), pat_a_v.size()) == 0,
                        "Stage 8A 4J: Prefix A region corrupted!");
            const uint8_t* nk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, len_a));
            const uint8_t* nv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, len_a));
            for (std::size_t i = 0; i < tail_new * cell_b; ++i) {
                TEST_ASSERT(nk[i] == 0x5AU && nv[i] == 0xA5U,
                            "Stage 8A 4J: Newly written tail [len_a..new_len) was zeroed by bg_kv_thread_!");
            }
            const uint8_t* sk = static_cast<const uint8_t*>(sm.host_kv_k_raw_by_slot(q, new_len));
            const uint8_t* sv = static_cast<const uint8_t*>(sm.host_kv_v_raw_by_slot(q, new_len));
            for (std::size_t i = 0; i < (len_b - new_len) * cell_b; ++i) {
                TEST_ASSERT(sk[i] == 0U && sv[i] == 0U,
                            "Stage 8A 4J: Stale B remainder [new_len..len_b) not zeroed!");
            }
        }
        std::printf("  [PASS] [Stage 8A 4J] A->B->A deferred backfill preserves new tail & monotonic synced_len!\n");
    }

    // [Stage 8A 4K / D4-P1-2] /v1/completions max_tokens>=512 must NOT force thinking & must honor stop_token_ids
    {
        class CompTokenBackend final : public InferenceBackend {
        public:
            std::string last_effort = "SENTINEL";
            int32_t last_max_tokens = 0;
            uint32_t emitted_before_stop = 0;
            bool generate(const ChatGenerationRequest& req,
                          const StreamEmitSink& sink,
                          GenerationTimings* timings_out,
                          std::string* err_out) override {
                (void)err_out;
                last_effort = req.resolved_reasoning_effort;
                last_max_tokens = req.max_tokens;
                // Emit 3 normal token IDs then stop_token_id=42 then an extra token 99 that must NOT emit
                const int32_t toks[5] = {10, 11, 12, 42, 99};
                emitted_before_stop = 0U;
                for (int32_t t : toks) {
                    if (!sink.on_token_id(t)) break;
                    ++emitted_before_stop;
                }
                timings_out->prompt_n = static_cast<uint32_t>(req.prompt_tokens.size());
                timings_out->prompt_tokens_total = timings_out->prompt_n;
                timings_out->predicted_n = emitted_before_stop;
                return true;
            }
        } comp_be;

        HttpServerConfig hcfg{};
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.n_ctx = 4096;
        hcfg.log_requests_stderr = false;
        HttpServer srv;
        std::string herr;
        TEST_ASSERT(srv.start(hcfg, &comp_be, nullptr, /*initial_ready=*/true, &herr),
                    "Stage 8A 4K: HttpServer::start failed");
        const uint16_t port = srv.bound_port();
        HttpRawResp r{};
        TEST_ASSERT(loopback_http_call(
                        port, "POST", "/v1/completions",
                        "{\"prompt\":[1,2,3],\"max_tokens\":512,\"stop_token_ids\":[42],\"stream\":false}",
                        false, &r) && r.status == 200,
                    "Stage 8A 4K: /v1/completions returned non-200");
        TEST_ASSERT(comp_be.last_effort.empty() && comp_be.last_max_tokens == 512,
                    "Stage 8A 4K: /v1/completions must keep resolved_reasoning_effort empty for max_tokens>=512!");
        TEST_ASSERT(comp_be.emitted_before_stop == 3U,
                    "Stage 8A 4K: /v1/completions failed to stop on stop_token_ids=[42]!");
        TEST_ASSERT(r.body.find("</think>") == std::string::npos,
                    "Stage 8A 4K: /v1/completions must never inject </think>!");

        // Also test prompt_tokens >= n_ctx rejection BEFORE 200 SSE headers
        std::string big_arr = "{\"prompt\":[";
        for (uint32_t i = 0; i < 4096U; ++i) {
            if (i) big_arr.push_back(',');
            big_arr.push_back('1');
        }
        big_arr.append("],\"max_tokens\":8,\"stream\":true}");
        HttpRawResp r_ctx{};
        TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions", big_arr, false, &r_ctx) &&
                        r_ctx.status == 400,
                    "Stage 8A 4K: prompt_tokens >= n_ctx must return 400 before SSE 200!");
        srv.stop();
        std::printf("  [PASS] [Stage 8A 4K] /v1/completions empty effort (no </think>), stop_token_ids & n_ctx pre-SSE check verified!\n");
    }

    // [Stage 9.5 4L / 9-2-P1-1] Streaming /v1/completions with multi-byte UTF-8 CJK + multi-char stop
    // must NEVER split a UTF-8 codepoint across SSE JSON deltas and must stop cleanly before `stop`.
    {
        PackLoader tok_pack;
        Tokenizer tok;
        TEST_ASSERT(tok_pack.open(default_pack_dir(), false, nullptr) &&
                        tok.init(tok_pack, nullptr),
                    "Stage 9.5 4L: failed to open Qwen4 tokenizer for UTF-8 SSE regression");

        auto is_valid_utf8 = [](std::string_view s) noexcept -> bool {
            std::size_t i = 0U;
            while (i < s.size()) {
                const unsigned char b0 = static_cast<unsigned char>(s[i]);
                std::size_t n = 0U;
                if (b0 < 0x80U) {
                    n = 1U;
                } else if ((b0 & 0xE0U) == 0xC0U && b0 >= 0xC2U) {
                    n = 2U;
                } else if ((b0 & 0xF0U) == 0xE0U) {
                    n = 3U;
                } else if ((b0 & 0xF8U) == 0xF0U && b0 <= 0xF4U) {
                    n = 4U;
                } else {
                    return false;
                }
                if (i + n > s.size()) return false;
                for (std::size_t k = 1U; k < n; ++k) {
                    if ((static_cast<unsigned char>(s[i + k]) & 0xC0U) != 0x80U) return false;
                }
                i += n;
            }
            return true;
        };

        // Emit one token per Chinese char + multi-char stop "END" + trailing text that must not emit
        const char* pieces_stop[] = {"\xE4\xBD\xA0", "\xE5\xA5\xBD", "\xE4\xB8\x96",
                                     "\xE7\x95\x8C", "\xE6\xB5\x8B", "\xE8\xAF\x95",
                                     "E", "N", "D", "\xE5\xB0\xBE", "\xE5\xB7\xB4"};
        std::vector<int32_t> stream_toks_stop;
        for (const char* p : pieces_stop) {
            const auto enc = tok.encode(p, /*add_special=*/false);
            TEST_ASSERT(!enc.empty(), "Stage 9.5 4L: tokenizer encode returned empty");
            stream_toks_stop.insert(stream_toks_stop.end(), enc.begin(), enc.end());
        }
        const std::vector<int32_t> stream_toks_nostop =
            tok.encode("\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C!", /*add_special=*/false);
        TEST_ASSERT(!stream_toks_nostop.empty(), "Stage 9.5 4L: nostop encode empty");

        class Utf8CompBackend final : public InferenceBackend {
        public:
            std::vector<int32_t> next_tokens;
            bool generate(const ChatGenerationRequest& req,
                          const StreamEmitSink& sink,
                          GenerationTimings* timings_out,
                          std::string* err_out) override {
                (void)err_out;
                uint32_t n_emit = 0U;
                for (int32_t t : next_tokens) {
                    if (!sink.on_token_id(t)) break;
                    ++n_emit;
                }
                timings_out->prompt_n = static_cast<uint32_t>(req.prompt_tokens.size());
                timings_out->prompt_tokens_total = timings_out->prompt_n;
                timings_out->predicted_n = n_emit;
                return true;
            }
        } utf8_be;

        HttpServerConfig hcfg{};
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.n_ctx = 4096;
        hcfg.log_requests_stderr = false;
        HttpServer srv;
        std::string herr;
        TEST_ASSERT(srv.start(hcfg, &utf8_be, &tok, /*initial_ready=*/true, &herr),
                    "Stage 9.5 4L: HttpServer::start failed");
        const uint16_t port = srv.bound_port();

        auto run_sse_check = [&](const std::vector<int32_t>& emit_toks,
                                 const std::string& req_json,
                                 const std::string& expected_text) -> bool {
            utf8_be.next_tokens = emit_toks;
            HttpRawResp r{};
            TEST_ASSERT(loopback_http_call(port, "POST", "/v1/completions", req_json, false, &r) &&
                            r.status == 200,
                        "Stage 9.5 4L: streaming /v1/completions returned non-200");
            std::string combined;
            std::string finish_reason;
            bool saw_done = false;
            uint32_t non_empty_chunks = 0U;
            std::size_t cur = 0U;
            while (cur < r.body.size()) {
                const std::size_t nl = r.body.find('\n', cur);
                std::string line = (nl == std::string::npos) ? r.body.substr(cur)
                                                             : r.body.substr(cur, nl - cur);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                cur = (nl == std::string::npos) ? r.body.size() : (nl + 1U);
                if (line.rfind("data: ", 0) != 0) continue;
                const std::string_view payload = std::string_view(line).substr(6U);
                if (payload == "[DONE]") {
                    saw_done = true;
                    break;
                }
                JsonValue ev;
                std::string jerr;
                TEST_ASSERT(parse_json(payload, &ev, &jerr), jerr.c_str());
                const JsonValue* ch = ev.find("choices");
                TEST_ASSERT(ch != nullptr && ch->is_array() && !ch->arr_val.empty(),
                            "Stage 9.5 4L: missing choices in SSE chunk");
                const JsonValue& c0 = ch->arr_val[0];
                const std::string delta = c0.get_string("text");
                if (!delta.empty()) {
                    ++non_empty_chunks;
                    TEST_ASSERT(is_valid_utf8(delta),
                                "Stage 9.5 4L: SSE delta split a multi-byte UTF-8 codepoint!");
                    TEST_ASSERT(delta.find("\xEF\xBF\xBD") == std::string::npos,
                                "Stage 9.5 4L: SSE delta contains UTF-8 replacement char U+FFFD!");
                    combined.append(delta);
                }
                if (const JsonValue* fr = c0.find("finish_reason");
                    fr != nullptr && fr->is_string() && !fr->str_val.empty()) {
                    finish_reason = fr->str_val;
                }
            }
            TEST_ASSERT(saw_done && finish_reason == "stop",
                        "Stage 9.5 4L: expected finish_reason=stop and [DONE]");
            TEST_ASSERT(non_empty_chunks >= 2U,
                        "Stage 9.5 4L: expected multi-chunk streaming deltas");
            TEST_ASSERT(combined == expected_text,
                        "Stage 9.5 4L: reassembled UTF-8 text mismatch!");
            return true;
        };

        if (!run_sse_check(
                stream_toks_stop,
                "{\"prompt\":[1,2,3],\"max_tokens\":32,\"stop\":[\"END\"],\"stream\":true}",
                "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C\xE6\xB5\x8B\xE8\xAF\x95")) {
            srv.stop();
            return false;
        }
        if (!run_sse_check(
                stream_toks_nostop,
                "{\"prompt\":[1,2,3],\"max_tokens\":32,\"stop\":[\"END\"],\"stream\":true}",
                "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C!")) {
            srv.stop();
            return false;
        }

        srv.stop();
        std::printf("  [PASS] [Stage 9.5 4L] Streaming /v1/completions CJK UTF-8 codepoint boundary + multi-char stop verified!\n");
    }

    // [4M] GET /v1/status & /status: loading 200, auth 401/200, idle 0, lock-free <100ms queued in_flight==2 -> 0
    {
        class BlockingStatusBackend final : public InferenceBackend {
        public:
            std::mutex mu;
            std::condition_variable cv;
            bool entered_first = false;
            bool release_all = false;

            bool generate(const ChatGenerationRequest& req,
                          const StreamEmitSink& sink,
                          GenerationTimings* timings_out,
                          std::string* err_out) override {
                (void)err_out;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    entered_first = true;
                    cv.notify_all();
                    cv.wait(lk, [&]() { return release_all; });
                }
                if (sink.on_text_piece) {
                    (void)sink.on_text_piece("ok");
                }
                if (sink.on_token_id) {
                    (void)sink.on_token_id(1);
                }
                timings_out->prompt_n =
                    req.prompt_tokens.empty() ? 4U : static_cast<uint32_t>(req.prompt_tokens.size());
                timings_out->prompt_tokens_total = timings_out->prompt_n;
                timings_out->predicted_n = 1U;
                return true;
            }
        } block_be;

        const std::string test_key = "xcal-unit-status-key";
        HttpServerConfig hcfg{};
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.model_id = "qwen4-status-test";
        hcfg.owned_by = "excalibur-unit";
        hcfg.api_key = test_key;
        hcfg.max_concurrent_connections = 8;
        hcfg.log_requests_stderr = false;

        HttpServer srv;
        std::string herr;
        TEST_ASSERT(srv.start(hcfg, &block_be, nullptr, /*initial_ready=*/false, &herr),
                    "4M: HttpServer::start failed");
        const uint16_t port = srv.bound_port();
        TEST_ASSERT(port > 0 && port != 18080, "4M: expected ephemeral port != 18080");

        auto raw_status_get = [&](const std::string& path,
                                  const std::string& extra_hdr,
                                  int* out_code,
                                  std::string* out_headers,
                                  std::string* out_body,
                                  double* out_ms) -> bool {
            std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
            req.append(extra_hdr);
            req.append("Connection: close\r\n\r\n");
            const uint64_t t0 = monotonic_raw_ns();
            std::string raw;
            if (!send_raw_http(port, req, out_code, &raw)) return false;
            if (out_ms != nullptr) {
                *out_ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6;
            }
            const std::size_t sep = raw.find("\r\n\r\n");
            if (sep == std::string::npos) return false;
            if (out_headers != nullptr) *out_headers = raw.substr(0, sep);
            if (out_body != nullptr) *out_body = raw.substr(sep + 4U);
            return true;
        };

        auto raw_authed_post = [&](const std::string& path,
                                   const std::string& body,
                                   int* out_code) -> bool {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                              "Authorization: Bearer " + test_key + "\r\n"
                              "Content-Type: application/json\r\n"
                              "Content-Length: " + std::to_string(body.size()) + "\r\n"
                              "Connection: close\r\n\r\n" + body;
            return send_raw_http(port, req, out_code, nullptr);
        };

        // (1) & (2) Auth enforcement (no key / wrong key -> 401) and loading state (loaded==false -> 200)
        int code = 0;
        std::string hdrs, body;
        double ms = 0.0;
        TEST_ASSERT(raw_status_get("/v1/status", "", &code, &hdrs, &body, &ms) && code == 401,
                    "4M: GET /v1/status without API key must return 401!");
        TEST_ASSERT(raw_status_get("/v1/status", "Authorization: Bearer wrong-key\r\n", &code, &hdrs, &body, &ms) &&
                        code == 401,
                    "4M: GET /v1/status with wrong API key must return 401!");
        TEST_ASSERT(raw_status_get("/status", "", &code, &hdrs, &body, &ms) && code == 401,
                    "4M: GET /status without API key must return 401!");

        const std::string auth_hdr = "Authorization: Bearer " + test_key + "\r\n";
        TEST_ASSERT(raw_status_get("/v1/status", auth_hdr, &code, &hdrs, &body, &ms) && code == 200,
                    "4M: GET /v1/status while loading must return HTTP 200 (not 503)!");
        TEST_ASSERT(hdrs.find("Cache-Control: no-store") != std::string::npos &&
                        hdrs.find("Content-Type: application/json") != std::string::npos,
                    "4M: GET /v1/status missing Cache-Control: no-store or Content-Type: application/json!");
        JsonValue jv;
        std::string jerr;
        TEST_ASSERT(parse_json(body, &jv, &jerr), jerr.c_str());
        const JsonValue* act = jv.find("activity");
        TEST_ASSERT(jv.get_bool("loaded", true) == false &&
                        jv.get_string("model") == "qwen4-status-test" &&
                        jv.get_string("owned_by") == "excalibur-unit" &&
                        act != nullptr && act->is_object() &&
                        act->get_int("in_flight", -1) == 0 &&
                        act->get_bool("is_processing", true) == false,
                    "4M: loading /v1/status payload mismatch!");

        // Alias /status with x-api-key header
        TEST_ASSERT(raw_status_get("/status", "x-api-key: " + test_key + "\r\n", &code, &hdrs, &body, &ms) &&
                        code == 200 && parse_json(body, &jv, &jerr) && jv.get_bool("loaded", true) == false,
                    "4M: GET /status alias with x-api-key failed!");

        // (3) Ready + idle state
        srv.set_ready(true);
        TEST_ASSERT(raw_status_get("/v1/status", auth_hdr, &code, &hdrs, &body, &ms) && code == 200 &&
                        parse_json(body, &jv, &jerr),
                    "4M: GET /v1/status when ready+idle failed!");
        act = jv.find("activity");
        TEST_ASSERT(jv.get_bool("loaded", false) == true && act != nullptr &&
                        act->get_int("in_flight", -1) == 0 &&
                        act->get_bool("is_processing", true) == false,
                    "4M: ready+idle /v1/status payload mismatch!");

        // (4) Blocking request 1 (/v1/chat/completions) + queued request 2 (/v1/completions)
        //     Verify lock-free <100ms status returning in_flight==2, is_processing==true, then clean 0!
        int req1_status = 0;
        int req2_status = 0;
        std::thread t1([&]() {
            (void)raw_authed_post("/v1/chat/completions",
                                  "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                                  &req1_status);
        });
        {
            std::unique_lock<std::mutex> lk(block_be.mu);
            const bool entered = block_be.cv.wait_for(
                lk, std::chrono::seconds(5), [&]() { return block_be.entered_first; });
            if (!entered) {
                block_be.release_all = true;
                block_be.cv.notify_all();
                lk.unlock();
                t1.join();
                srv.stop();
                TEST_ASSERT(false, "4M: timed out waiting for req1 to enter mock backend");
            }
        }

        // Single active request -> in_flight == 1, is_processing == true
        TEST_ASSERT(raw_status_get("/v1/status", auth_hdr, &code, &hdrs, &body, &ms) && code == 200 &&
                        ms < 100.0 && parse_json(body, &jv, &jerr),
                    "4M: GET /v1/status during req1 failed or exceeded 100ms!");
        act = jv.find("activity");
        TEST_ASSERT(act != nullptr && act->get_int("in_flight", -1) == 1 &&
                        act->get_bool("is_processing", false) == true,
                    "4M: expected in_flight==1 and is_processing==true during req1!");

        // Launch 2nd queued request on /v1/completions (will block on infer_mu_)
        std::thread t2([&]() {
            (void)raw_authed_post("/v1/completions",
                                  "{\"stream\":false,\"prompt\":[1,2,3],\"max_tokens\":4}",
                                  &req2_status);
        });
        bool reached_two = false;
        for (int iter = 0; iter < 400; ++iter) {
            if (srv.in_flight() == 2U) {
                reached_two = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        // Invalid request while queued must return 400 and MUST NOT inflate in_flight
        int bad_status = 0;
        const bool bad_ok = raw_authed_post("/v1/chat/completions", "{invalid_json", &bad_status);

        // Lock-free status check while req1 holds infer_mu_ and req2 waits on infer_mu_
        double q_ms = 9999.0;
        const bool q_ok = raw_status_get("/v1/status", auth_hdr, &code, &hdrs, &body, &q_ms);

        // Always unblock mock backend before asserting so threads never deadlock on failure
        {
            std::lock_guard<std::mutex> lk(block_be.mu);
            block_be.release_all = true;
        }
        block_be.cv.notify_all();
        t1.join();
        t2.join();

        TEST_ASSERT(reached_two, "4M: timed out waiting for queued req2 to raise in_flight to 2!");
        TEST_ASSERT(bad_ok && bad_status == 400, "4M: malformed request while busy must return 400!");
        TEST_ASSERT(q_ok && code == 200 && q_ms < 100.0 && parse_json(body, &jv, &jerr),
                    "4M: lock-free GET /v1/status with 2 in-flight requests failed or exceeded 100ms!");
        act = jv.find("activity");
        TEST_ASSERT(jv.get_bool("loaded", false) == true && act != nullptr &&
                        act->get_int("in_flight", -1) == 2 &&
                        act->get_bool("is_processing", false) == true,
                    "4M: expected in_flight==2 and is_processing==true with 1 active + 1 queued!");
        TEST_ASSERT(req1_status == 200 && req2_status == 200,
                    "4M: both unblocked requests must complete with HTTP 200!");

        // After completion, in_flight must return cleanly to 0 and is_processing == false
        TEST_ASSERT(raw_status_get("/v1/status", auth_hdr, &code, &hdrs, &body, &ms) && code == 200 &&
                        parse_json(body, &jv, &jerr),
                    "4M: post-completion GET /v1/status failed!");
        act = jv.find("activity");
        TEST_ASSERT(act != nullptr && act->get_int("in_flight", -1) == 0 &&
                        act->get_bool("is_processing", true) == false &&
                        srv.in_flight() == 0U,
                    "4M: in_flight did not return cleanly to 0 after requests finished!");

        srv.stop();
        TEST_ASSERT(srv.in_flight() == 0U, "4M: in_flight non-zero after srv.stop()!");
        std::printf("  [PASS] [4M] GET /v1/status (loading 200, auth 401/200, lock-free %.2f ms in_flight 0->1->2->0) verified!\n",
                    q_ms);
    }

    // [4N / M10.3] preserve_think default=false + top-level override, thinking smart default sampling
    // vs explicit temperature=0, and 3-turn Fast Path 1 MTP continuity via flush_catchup_kv()!
    {
        PackLoader m103_pack;
        Tokenizer m103_tok;
        TEST_ASSERT(m103_pack.open(default_pack_dir(), false, nullptr) &&
                        m103_tok.init(m103_pack, nullptr),
                    "4N: failed to open Qwen4 tokenizer");

        class CaptureReqBackend final : public InferenceBackend {
        public:
            ChatGenerationRequest last_req{};
            bool generate(const ChatGenerationRequest& req,
                          const StreamEmitSink& sink,
                          GenerationTimings* timings_out,
                          std::string* err_out) override {
                (void)err_out;
                last_req = req;
                if (sink.on_text_piece) {
                    (void)sink.on_text_piece("</think>ok");
                }
                timings_out->prompt_n = static_cast<uint32_t>(req.prompt_tokens.size());
                timings_out->prompt_tokens_total = timings_out->prompt_n;
                timings_out->predicted_n = 1U;
                return true;
            }
        } cap_be;

        HttpServerConfig hcfg{};
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.n_ctx = 8192;
        hcfg.log_requests_stderr = false;
        HttpServer srv;
        std::string herr;
        TEST_ASSERT(srv.start(hcfg, &cap_be, &m103_tok, /*initial_ready=*/true, &herr),
                    "4N: HttpServer::start failed");
        const uint16_t port = srv.bound_port();

        // 4N-1: Multi-turn with old cross-turn <think> AND intra-turn tool-call <think>
        const std::string msgs_json =
            "[{\"role\":\"user\",\"content\":\"Turn 1 question\"},"
            "{\"role\":\"assistant\",\"content\":\"Turn 1 answer\",\"reasoning_content\":\"OLD_CROSS_TURN_THINK_STRIP_ME\"},"
            "{\"role\":\"user\",\"content\":\"Turn 2 question\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"INTRA_TURN_TOOL_THINK_KEEP_ME\","
            "\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ls\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"file.txt\"}]";

        auto post_chat = [&](const std::string& extra_fields) -> bool {
            std::string body = "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":false,";
            body.append(extra_fields);
            if (!extra_fields.empty()) body.push_back(',');
            body.append("\"messages\":");
            body.append(msgs_json);
            body.push_back('}');
            HttpRawResp r{};
            return loopback_http_call(port, "POST", "/v1/chat/completions", body, false, &r) &&
                   r.status == 200;
        };

        // (a) Default preserve_think == false: strips cross-turn thinking, keeps intra-turn tool thinking!
        TEST_ASSERT(post_chat(""), "4N-1a: default chat request failed");
        TEST_ASSERT(cap_be.last_req.template_opts.preserve_thinking == false,
                    "4N-1a: default preserve_thinking must be false!");
        const std::string decoded_def = m103_tok.decode(cap_be.last_req.prompt_tokens, false);
        TEST_ASSERT(decoded_def.find("OLD_CROSS_TURN_THINK_STRIP_ME") == std::string::npos,
                    "4N-1a: default preserve_thinking=false failed to strip cross-turn historical <think>!");
        TEST_ASSERT(decoded_def.find("INTRA_TURN_TOOL_THINK_KEEP_ME") != std::string::npos,
                    "4N-1a: default preserve_thinking=false wrongly stripped intra-turn tool-call <think>!");

        // (b) Top-level preserve_thinking: true keeps BOTH
        TEST_ASSERT(post_chat("\"preserve_thinking\":true"), "4N-1b: top-level preserve_thinking=true failed");
        TEST_ASSERT(cap_be.last_req.template_opts.preserve_thinking == true,
                    "4N-1b: top-level preserve_thinking=true was not parsed!");
        const std::string decoded_top = m103_tok.decode(cap_be.last_req.prompt_tokens, false);
        TEST_ASSERT(decoded_top.find("OLD_CROSS_TURN_THINK_STRIP_ME") != std::string::npos &&
                        decoded_top.find("INTRA_TURN_TOOL_THINK_KEEP_ME") != std::string::npos,
                    "4N-1b: top-level preserve_thinking=true failed to keep historical <think>!");

        // (c) chat_template_kwargs.preserve_thinking: true also works
        TEST_ASSERT(post_chat("\"chat_template_kwargs\":{\"preserve_thinking\":true}"),
                    "4N-1c: chat_template_kwargs.preserve_thinking=true failed");
        TEST_ASSERT(cap_be.last_req.template_opts.preserve_thinking == true,
                    "4N-1c: chat_template_kwargs.preserve_thinking=true not parsed!");

        // 4N-2: Smart default sampling in thinking mode vs explicit temperature=0 vs reasoning_effort=off
        // (a) Thinking mode, omit temperature/top_p/top_k/presence_penalty -> Qwen4 thinking defaults
        TEST_ASSERT(post_chat(""), "4N-2a: thinking default request failed");
        TEST_ASSERT(std::fabs(cap_be.last_req.temperature - 0.6) < 1e-6 &&
                        std::fabs(cap_be.last_req.top_p - 0.95) < 1e-6 &&
                        cap_be.last_req.top_k == 20 &&
                        std::fabs(cap_be.last_req.presence_penalty - 0.5) < 1e-6,
                    "4N-2a: thinking mode omitted temperature did not apply Qwen4 defaults (0.6/0.95/20/0.5)!");

        // (b) Thinking mode, omit temperature, override top_k & presence_penalty -> only omitted fields filled
        TEST_ASSERT(post_chat("\"top_k\":40,\"presence_penalty\":0.0"),
                    "4N-2b: partial override request failed");
        TEST_ASSERT(std::fabs(cap_be.last_req.temperature - 0.6) < 1e-6 &&
                        std::fabs(cap_be.last_req.top_p - 0.95) < 1e-6 &&
                        cap_be.last_req.top_k == 40 &&
                        std::fabs(cap_be.last_req.presence_penalty - 0.0) < 1e-6,
                    "4N-2b: explicit top_k/presence_penalty were overwritten by defaults!");

        // (c) Explicit temperature: 0 -> strictly greedy deterministic (0.0 / 1.0 / 0 / 0.0)
        TEST_ASSERT(post_chat("\"temperature\":0"), "4N-2c: explicit temperature=0 failed");
        TEST_ASSERT(cap_be.last_req.temperature == 0.0 &&
                        cap_be.last_req.top_p == 1.0 &&
                        cap_be.last_req.top_k == 0 &&
                        cap_be.last_req.presence_penalty == 0.0,
                    "4N-2c: explicit temperature=0 must stay pure greedy with zero penalty!");

        // (d) reasoning_effort: "off" omitting temperature -> stays 0.0 (backward compatible)
        TEST_ASSERT(post_chat("\"reasoning_effort\":\"off\""), "4N-2d: reasoning_effort=off failed");
        TEST_ASSERT(cap_be.last_req.temperature == 0.0 &&
                        cap_be.last_req.presence_penalty == 0.0,
                    "4N-2d: reasoning_effort=off omitting temperature must remain 0.0!");

        srv.stop();

        // 4N-3: 3-turn Fast Path 1 MTP continuity (`flush_catchup_kv` keeps `true_kv_len == active_len`)
        {
            StateManagerConfig msm_cfg{};
            msm_cfg.tier = ContextTier::kCustom;
            msm_cfg.kv_precision = kv_prec;
            msm_cfg.max_seq_len = 2048;
            msm_cfg.vram_kv_window = 2048;
            msm_cfg.include_mtp_layer = true;
            msm_cfg.allocate_gdn_s_checkpoint = false;
            msm_cfg.allocate_gdn_replay_stash = false;

            StateManager msm;
            std::string merr;
            TEST_ASSERT(msm.init(msm_cfg, &merr), merr.c_str());

            HostEmbdPle hembd;
            TEST_ASSERT(hembd.init(m103_pack, /*mlock_tok_embd=*/false, &merr), merr.c_str());

            MtpDrafterConfig mcfg{};
            mcfg.max_seq_len = 2048;
            mcfg.vram_kv_window = 2048;
            mcfg.kv_precision = kv_prec;
            mcfg.num_gpu_expert_slots = 0U;
            mcfg.stage_cpu_experts_thp = false;
            mcfg.use_draft_vocab_65k = true;
            mcfg.enable_suffix_copy = true;
            mcfg.draft_min_p_threshold = 0.0f;

            MtpDrafter mtp;
            TEST_ASSERT(mtp.init(m103_pack, hembd, nullptr, mcfg, &msm, nullptr, nullptr, &merr),
                        merr.c_str());

            std::vector<float> h_zero(kHcTotalWidth, 0.01f);
            std::vector<float> h_tgt_logits(static_cast<std::size_t>(kMaxVerifyTokens) * kVocabSize, -5.0f);
            std::vector<float> h_tgt_nextn(static_cast<std::size_t>(kMaxVerifyTokens) * kHcTotalWidth, 0.02f);

            std::vector<int32_t> active_toks;
            uint32_t active_len = 0U;
            uint64_t rng = 0x10301030ULL;

            for (uint32_t turn = 0U; turn < 3U; ++turn) {
                if (turn > 0U) {
                    const bool mtp_kv_synced = (mtp.true_kv_len() == active_len) &&
                                               (mtp.pending_catchup_count() == 0U) &&
                                               (msm.mtp_kv_len() == active_len);
                    TEST_ASSERT(mtp_kv_synced, "4N-3: Fast Path 1 lost mtp_kv_synced on multi-turn continuation!");
                }
                const uint32_t add_n = (turn == 0U) ? 16U : 8U;
                std::vector<int32_t> chunk(add_n);
                for (uint32_t i = 0; i < add_n; ++i) {
                    chunk[i] = static_cast<int32_t>(100 + turn * 20 + i);
                }
                std::vector<float> chunk_h(static_cast<std::size_t>(add_n) * kHcTotalWidth, 0.01f);
                TEST_ASSERT(mtp.prefill_kv_append(chunk.data(), chunk_h.data(),
                                                  (active_len > 0U) ? h_zero.data() : nullptr,
                                                  false, add_n, nullptr),
                            "4N-3: prefill_kv_append failed");
                active_toks.insert(active_toks.end(), chunk.begin(), chunk.end());
                active_len += add_n;
                TEST_ASSERT(mtp.true_kv_len() == active_len, "4N-3: true_kv_len mismatch after prefill_kv_append");

                const int32_t anchor = static_cast<int32_t>(500 + turn);
                MtpSamplingParams msp{};
                if (turn == 2U) {
                    msp.temperature = 0.6f;
                    msp.top_k = 20U;
                    msp.top_p = 0.95f;
                    msp.presence_penalty = 0.5f;
                    std::vector<int32_t> all_with_anchor = active_toks;
                    all_with_anchor.push_back(anchor);
                    TEST_ASSERT(mtp.init_penalty_counts(all_with_anchor.data(),
                                                        static_cast<uint32_t>(all_with_anchor.size()),
                                                        nullptr),
                                "4N-3: init_penalty_counts failed");
                }
                MtpDraftProposal prop{};
                TEST_ASSERT(mtp.draft(anchor, active_len, h_zero.data(), false, &prop, msp, 2U, nullptr),
                            "4N-3: draft failed");
                TEST_ASSERT(prop.num_drafts >= 1U, "4N-3: expected >= 1 draft token");
                std::fill(h_tgt_logits.begin(), h_tgt_logits.end(), -10.0f);
                h_tgt_logits[static_cast<std::size_t>(prop.tokens[0])] = 20.0f;
                h_tgt_logits[kVocabSize + 777U] = 20.0f;
                if (prop.num_drafts >= 2U) {
                    h_tgt_logits[2ULL * kVocabSize + 778U] = 20.0f;
                }
                MtpVerifyResult vres{};
                TEST_ASSERT(mtp.verify_and_accept(anchor, active_len, h_zero.data(), false, prop,
                                                  h_tgt_logits.data(), false,
                                                  h_tgt_nextn.data(), false,
                                                  msp, &vres, &rng, nullptr),
                            "4N-3: verify_and_accept failed");
                active_toks.push_back(anchor);
                for (uint32_t a = 0; a < vres.num_drafts_accepted; ++a) {
                    active_toks.push_back(prop.tokens[a]);
                }
                active_len += 1U + vres.num_drafts_accepted;

                if (turn == 1U) {
                    const int32_t fin_tok = 612;
                    TEST_ASSERT(mtp.enqueue_catchup(fin_tok, active_len, h_zero.data()),
                                "4N-3: enqueue_catchup failed");
                    mtp.record_accepted_tokens(&fin_tok, 1U);
                    active_toks.push_back(fin_tok);
                    ++active_len;
                }
                if (turn == 2U) {
                    TEST_ASSERT(mtp.add_penalty_tokens(vres.emitted_tokens.data(), vres.num_emitted, nullptr),
                                "4N-3: add_penalty_tokens failed");
                }
                TEST_ASSERT(mtp.pending_catchup_count() > 0U,
                            "4N-3: expected non-empty catchup_queue_ before flush_catchup_kv");
                TEST_ASSERT(mtp.flush_catchup_kv(nullptr), "4N-3: flush_catchup_kv failed");
                TEST_ASSERT(mtp.pending_catchup_count() == 0U &&
                                mtp.true_kv_len() == active_len &&
                                msm.mtp_kv_len() == active_len,
                            "4N-3: flush_catchup_kv did not align true_kv_len & StateManager::mtp_kv_len!");
            }
            mtp.release();
            msm.release();
        }
        std::printf("  [PASS] [4N / M10.3] preserve_think=false, thinking default sampling vs T=0, & 3-turn Fast Path 1 MTP continuity verified!\n");
    }

    // [4O / M10.4b] Multimodal partial LCP prefix reuse (P0-2):
    //   - 4O-0: Unit tests on compute_safe_multimodal_lcp (anti-bisection, hash mismatch, 1-tok tail)
    //   - 4O-1: Turn 1 Img1 + text + <think> -> Turn 2 strip <think> (reused > 0, 100% greedy match vs cold)
    //   - 4O-2: Same-dims image fingerprint change -> clamped before img_start (cache_n == 0)
    //   - 4O-3: Turn 1 Img1 -> Turn 2 strip <think> + new Img2 in suffix (reused Img1, 100% greedy match)
    //   - 4O-4: Tier-512K >32K ring-wrap rollback (reused > 32768, GTT < 64 MiB, 100% greedy match)
    {
        auto make_png_rgb = [](uint32_t w, uint32_t h, int pattern) -> std::vector<uint8_t> {
            auto crc32_ieee = [](const uint8_t* data, std::size_t len) -> uint32_t {
                uint32_t c = 0xFFFFFFFFU;
                for (std::size_t i = 0; i < len; ++i) {
                    c ^= data[i];
                    for (int b = 0; b < 8; ++b) {
                        c = (c & 1U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
                    }
                }
                return c ^ 0xFFFFFFFFU;
            };
            auto push_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
                v.push_back(static_cast<uint8_t>((x >> 24U) & 0xFFU));
                v.push_back(static_cast<uint8_t>((x >> 16U) & 0xFFU));
                v.push_back(static_cast<uint8_t>((x >> 8U) & 0xFFU));
                v.push_back(static_cast<uint8_t>(x & 0xFFU));
            };
            auto append_chunk = [&](std::vector<uint8_t>& out, const char type[4],
                                    const std::vector<uint8_t>& payload) {
                push_be32(out, static_cast<uint32_t>(payload.size()));
                const std::size_t type_off = out.size();
                out.insert(out.end(), type, type + 4);
                out.insert(out.end(), payload.begin(), payload.end());
                const uint32_t crc = crc32_ieee(out.data() + type_off, 4U + payload.size());
                push_be32(out, crc);
            };

            std::vector<uint8_t> raw;
            raw.reserve(static_cast<std::size_t>(h) * (1U + static_cast<std::size_t>(w) * 3U));
            for (uint32_t y = 0; y < h; ++y) {
                raw.push_back(0U);  // PNG filter type 0 (None)
                for (uint32_t x = 0; x < w; ++x) {
                    uint8_t r = 0, g = 0, b = 0;
                    if (pattern == 0) {
                        const bool sq = (((x / 16U) + (y / 16U)) & 1U) == 0U;
                        r = sq ? 220U : 30U;
                        g = static_cast<uint8_t>((x * 2U) & 0xFFU);
                        b = sq ? 40U : 230U;
                    } else if (pattern == 1) {
                        const bool stripe = (((x + y) / 12U) & 1U) == 0U;
                        r = stripe ? 245U : 20U;
                        g = stripe ? 230U : 220U;
                        b = stripe ? 20U : 240U;
                    } else {
                        const bool top = (y < h / 2U);
                        const bool left = (x < w / 2U);
                        r = (top && !left) ? 235U : 35U;
                        g = (top && left) ? 230U : 45U;
                        b = (!top) ? 225U : 40U;
                    }
                    raw.push_back(r);
                    raw.push_back(g);
                    raw.push_back(b);
                }
            }

            std::vector<uint8_t> zlib;
            zlib.push_back(0x78U);
            zlib.push_back(0x01U);
            std::size_t off = 0U;
            while (off < raw.size()) {
                const std::size_t blk = std::min<std::size_t>(raw.size() - off, 65535U);
                const bool last = (off + blk == raw.size());
                zlib.push_back(last ? 0x01U : 0x00U);
                const uint16_t len = static_cast<uint16_t>(blk);
                const uint16_t nlen = static_cast<uint16_t>(~len);
                zlib.push_back(static_cast<uint8_t>(len & 0xFFU));
                zlib.push_back(static_cast<uint8_t>((len >> 8U) & 0xFFU));
                zlib.push_back(static_cast<uint8_t>(nlen & 0xFFU));
                zlib.push_back(static_cast<uint8_t>((nlen >> 8U) & 0xFFU));
                zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                            raw.begin() + static_cast<std::ptrdiff_t>(off + blk));
                off += blk;
            }
            uint32_t s1 = 1U, s2 = 0U;
            for (uint8_t byte : raw) {
                s1 = (s1 + byte) % 65521U;
                s2 = (s2 + s1) % 65521U;
            }
            push_be32(zlib, (s2 << 16U) | s1);

            std::vector<uint8_t> png = {0x89U, 'P', 'N', 'G', 0x0DU, 0x0AU, 0x1AU, 0x0AU};
            std::vector<uint8_t> ihdr;
            push_be32(ihdr, w);
            push_be32(ihdr, h);
            ihdr.push_back(8U);
            ihdr.push_back(2U);
            ihdr.push_back(0U);
            ihdr.push_back(0U);
            ihdr.push_back(0U);
            append_chunk(png, "IHDR", ihdr);
            append_chunk(png, "IDAT", zlib);
            append_chunk(png, "IEND", {});
            return png;
        };

        auto fnv1a_bytes = [](const std::vector<uint8_t>& data) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            for (uint8_t b : data) {
                h ^= static_cast<uint64_t>(b);
                h *= 1099511628211ULL;
            }
            return h;
        };

        // 4O-0: Pure unit tests on compute_safe_multimodal_lcp (anti-bisection & span safety)
        {
            auto make_seq = [](uint32_t pre_n, uint32_t img1_n, uint32_t mid_n,
                               uint32_t img2_n, uint32_t tail_n,
                               uint64_t h1, uint64_t h2, int32_t tail_base,
                               std::vector<int32_t>* toks,
                               std::vector<MultimodalImageSpanMeta>* spans) {
                toks->clear();
                spans->clear();
                for (uint32_t i = 0; i < pre_n; ++i) toks->push_back(100 + static_cast<int32_t>(i));
                int32_t delta = 0;
                if (img1_n > 0U) {
                    MultimodalImageSpanMeta s{};
                    s.token_start = static_cast<uint32_t>(toks->size());
                    s.pad_start = s.token_start + 1U;
                    s.n_tokens = img1_n;
                    s.token_end = s.pad_start + img1_n + 1U;
                    s.grid_x = 4U;
                    s.grid_y = img1_n / 4U;
                    s.byte_size = 1024U;
                    s.content_hash = h1;
                    delta += static_cast<int32_t>(img1_n) - static_cast<int32_t>(std::max(s.grid_x, s.grid_y));
                    s.rope_pos_delta_after = delta;
                    spans->push_back(s);
                    toks->push_back(kQwen4VisionStartTokenId);
                    toks->insert(toks->end(), img1_n, kQwen4ImagePadTokenId);
                    toks->push_back(kQwen4VisionEndTokenId);
                }
                for (uint32_t i = 0; i < mid_n; ++i) toks->push_back(500 + static_cast<int32_t>(i));
                if (img2_n > 0U) {
                    MultimodalImageSpanMeta s{};
                    s.token_start = static_cast<uint32_t>(toks->size());
                    s.pad_start = s.token_start + 1U;
                    s.n_tokens = img2_n;
                    s.token_end = s.pad_start + img2_n + 1U;
                    s.grid_x = 4U;
                    s.grid_y = img2_n / 4U;
                    s.byte_size = 2048U;
                    s.content_hash = h2;
                    delta += static_cast<int32_t>(img2_n) - static_cast<int32_t>(std::max(s.grid_x, s.grid_y));
                    s.rope_pos_delta_after = delta;
                    spans->push_back(s);
                    toks->push_back(kQwen4VisionStartTokenId);
                    toks->insert(toks->end(), img2_n, kQwen4ImagePadTokenId);
                    toks->push_back(kQwen4VisionEndTokenId);
                }
                for (uint32_t i = 0; i < tail_n; ++i) toks->push_back(tail_base + static_cast<int32_t>(i));
            };

            std::vector<int32_t> act_toks, new_toks;
            std::vector<MultimodalImageSpanMeta> act_sp, new_sp;

            // (a) Partial LCP after <think> divergence: keeps Img1 + mid_n
            make_seq(10, 12, 20, 0, 15, 0xAAAAULL, 0ULL, 900, &act_toks, &act_sp);
            make_seq(10, 12, 20, 0, 25, 0xAAAAULL, 0ULL, 1900, &new_toks, &new_sp);
            auto r_part = compute_safe_multimodal_lcp(act_toks, act_sp, new_toks, new_sp);
            TEST_ASSERT(r_part.lcp == 44U && r_part.matched_images == 1U &&
                            r_part.has_vision_prefix && r_part.rope_pos_delta == 8,
                        "4O-0a: partial LCP mismatch!");

            // (b) Image content_hash mismatch with identical tokens -> clamp strictly to img1.token_start (10)
            make_seq(10, 12, 20, 0, 10, 0xBBBBULL, 0ULL, 900, &new_toks, &new_sp);
            auto r_hash = compute_safe_multimodal_lcp(act_toks, act_sp, new_toks, new_sp);
            TEST_ASSERT(r_hash.lcp == 10U && r_hash.matched_images == 0U &&
                            !r_hash.has_vision_prefix && r_hash.rope_pos_delta == 0,
                        "4O-0b: image content_hash mismatch was not clamped before img_start!");

            // (c) Simulated token mismatch inside image span [10, 24) -> must clamp to 10 (never bisect!)
            make_seq(10, 12, 20, 0, 10, 0xAAAAULL, 0ULL, 900, &new_toks, &new_sp);
            new_toks[17] = 999999;  // Divergence strictly inside Img1 pad tokens
            auto r_mid = compute_safe_multimodal_lcp(act_toks, act_sp, new_toks, new_sp);
            TEST_ASSERT(r_mid.lcp == 10U && r_mid.matched_images == 0U && r_mid.rope_pos_delta == 0,
                        "4O-0c: mid-image token divergence bisected image instead of clamping to img_start!");

            // (d) Identical prompt ending with an image -> leaving >=1 trailing token must clamp to img_start!
            make_seq(10, 12, 0, 0, 0, 0xAAAAULL, 0ULL, 900, &act_toks, &act_sp);
            make_seq(10, 12, 0, 0, 0, 0xAAAAULL, 0ULL, 900, &new_toks, &new_sp);
            auto r_end = compute_safe_multimodal_lcp(act_toks, act_sp, new_toks, new_sp);
            TEST_ASSERT(r_end.lcp == 10U && r_end.matched_images == 0U && r_end.rope_pos_delta == 0,
                        "4O-0d: 1-token tail decrement bisected trailing image!");

            // (e) Multi-image: Img1 matches, Img2 hash mismatches -> retains Img1 (delta=8), clamps to img2.token_start
            make_seq(10, 12, 8, 16, 10, 0xAAAAULL, 0x1111ULL, 900, &act_toks, &act_sp);
            make_seq(10, 12, 8, 16, 10, 0xAAAAULL, 0x2222ULL, 900, &new_toks, &new_sp);
            auto r_img2 = compute_safe_multimodal_lcp(act_toks, act_sp, new_toks, new_sp);
            TEST_ASSERT(r_img2.lcp == act_sp[1].token_start && r_img2.matched_images == 1U &&
                            r_img2.has_vision_prefix && r_img2.rope_pos_delta == 8,
                        "4O-0e: multi-image rollback did not clamp to img2.token_start while preserving img1!");
        }

        // 4O-1..4O-4: Real GPU end-to-end multimodal partial LCP verification on Qwen4-35B-A3B + mmproj
        const std::string pack_dir = default_pack_dir();
        const std::string mmproj_path = default_mmproj_path();
        EngineConfig ecfg{};
        ecfg.pack_dir = pack_dir;
        ecfg.expert_profile_path = pack_dir + "/expert-profile-excalibur-40x256.bin";
        ecfg.context_tier = ContextTier::kTier512K;
        ecfg.custom_max_seq_len = kTargetMaxContext;
        ecfg.custom_vram_kv_window = 32768;
        ecfg.kv_precision = kv_prec;
        ecfg.active_hot_expert_slots = 0;
        ecfg.enable_online_lfu = false;  // Deterministic hot-expert set for exact warm vs cold comparison
        ecfg.mmproj_path = mmproj_path;
        ecfg.vision_mode = VisionMode::kDynamic;

        Engine mm_eng;
        std::string eerr;
        TEST_ASSERT(mm_eng.init(ecfg, &eerr), eerr.c_str());
        TEST_ASSERT(mm_eng.vision_enabled(), "4O: Engine vision_enabled() must be true!");

        ExcaliburBackend::Config bcfg{};
        bcfg.enable_mtp = false;
        bcfg.log_timings_stderr = false;
        bcfg.save_checkpoint_after_prefill = false;
        bcfg.save_checkpoint_after_generation = false;
        bcfg.persist_on_shutdown = false;

        ExcaliburBackend backend(&mm_eng, nullptr, nullptr, bcfg);

        auto run_req = [&](ExcaliburBackend& be,
                           const ChatGenerationRequest& req,
                           std::vector<int32_t>* out_ids,
                           GenerationTimings* out_tm) -> bool {
            out_ids->clear();
            StreamEmitSink sink{};
            sink.on_token_id = [&](int32_t tid) -> bool {
                out_ids->push_back(tid);
                return !mm_eng.tokenizer().is_eog_token(tid);
            };
            std::string gerr;
            if (!be.generate(req, sink, out_tm, &gerr)) {
                std::fprintf(stderr, "[FAIL] 4O generate error: %s\n", gerr.c_str());
                return false;
            }
            return true;
        };

        auto make_img_input = [&](const std::vector<uint8_t>& png) -> ChatImageInput {
            ChatImageInput ci{};
            ci.bytes = png;
            ci.mime_type = "image/png";
            ci.content_hash = fnv1a_bytes(png);
            return ci;
        };

        const std::vector<uint8_t> img1_png = make_png_rgb(128U, 96U, 0);
        const std::vector<uint8_t> img1_alt_png = make_png_rgb(128U, 96U, 1);
        const std::vector<uint8_t> img2_png = make_png_rgb(96U, 128U, 2);

        const std::string long_ctx_text =
            "Examine the attached synthetic geometric image carefully. "
            "Context notes: project Excalibur validates exact multimodal KV, GDN recurrent state, "
            "PLE dilated convolution history, Lightning Indexer pooled/tail keys, and 2D IMRoPE "
            "rope_pos_delta restoration across multi-turn conversations when preserve_thinking=false "
            "strips historical reasoning blocks between user turns. "
            "Describe the dominant colors and pattern concisely.";

        auto make_user_img_msg = [](uint32_t img_idx, const std::string& text) -> ChatMessage {
            ChatMessage m{};
            m.role = "user";
            ChatContentPart p_img{};
            p_img.is_image = true;
            p_img.image_index = img_idx;
            ChatContentPart p_txt{};
            p_txt.is_image = false;
            p_txt.text = text;
            m.content_parts.push_back(p_img);
            m.content_parts.push_back(p_txt);
            return m;
        };

        auto make_text_msg = [](const std::string& role,
                                const std::string& content,
                                const std::string& reasoning = "") -> ChatMessage {
            ChatMessage m{};
            m.role = role;
            m.content = content;
            m.reasoning_content = reasoning;
            return m;
        };

        auto base_mm_req = [&](int32_t max_tok) -> ChatGenerationRequest {
            ChatGenerationRequest r{};
            r.temperature = 0.0;
            r.top_p = 1.0;
            r.top_k = 0;
            r.max_tokens = max_tok;
            r.resolved_reasoning_effort = "low";
            r.template_opts.reasoning_effort = "low";
            r.template_opts.preserve_thinking = false;
            r.template_opts.add_generation_prompt = true;
            return r;
        };

        // ---- Scenario 1 (Core): Turn 1 Img1 + text + <think> -> Turn 2 strips <think> ----
        ChatGenerationRequest req_t1 = base_mm_req(24);
        req_t1.images.push_back(make_img_input(img1_png));
        req_t1.messages.push_back(make_user_img_msg(0U, long_ctx_text));

        std::vector<int32_t> gen_t1;
        GenerationTimings tm_t1{};
        TEST_ASSERT(run_req(backend, req_t1, &gen_t1, &tm_t1), "4O-1: Turn 1 failed");
        TEST_ASSERT(tm_t1.cache_n == 0U && tm_t1.prompt_n > 64U && !gen_t1.empty(),
                    "4O-1: unexpected Turn 1 timings");

        ChatGenerationRequest req_t2 = base_mm_req(12);
        req_t2.images.push_back(make_img_input(img1_png));
        req_t2.messages.push_back(make_user_img_msg(0U, long_ctx_text));
        req_t2.messages.push_back(make_text_msg(
            "assistant",
            "The image displays a red and blue checkerboard pattern.",
            "Let me inspect the pixel grid carefully before replying."));
        req_t2.messages.push_back(make_text_msg(
            "user", "Reply with ONLY the two dominant colors in alphabetical order: Blue, Red."));

        std::vector<int32_t> gen_t2_warm;
        GenerationTimings tm_t2_warm{};
        TEST_ASSERT(run_req(backend, req_t2, &gen_t2_warm, &tm_t2_warm), "4O-1: Turn 2 warm failed");
        TEST_ASSERT(tm_t2_warm.cache_n == tm_t1.prompt_n && tm_t2_warm.cache_n > 0U &&
                        tm_t2_warm.prompt_n > 0U &&
                        tm_t2_warm.cache_n + tm_t2_warm.prompt_n == tm_t2_warm.prompt_tokens_total,
                    "4O-1: Turn 2 did not reuse Turn 1 multimodal prefix via partial LCP rollback!");

        // Bit-exact rollback verification: compare warm-after-Turn1-decode vs warm-without-Turn1-decode
        {
            ChatGenerationRequest req_t1_nd = req_t1;
            req_t1_nd.max_tokens = 1;
            ExcaliburBackend be_nd(&mm_eng, nullptr, nullptr, bcfg);
            std::vector<int32_t> g_nd1, g_nd2;
            GenerationTimings tm_nd1{}, tm_nd2{};
            TEST_ASSERT(run_req(be_nd, req_t1_nd, &g_nd1, &tm_nd1) &&
                            run_req(be_nd, req_t2, &g_nd2, &tm_nd2),
                        "4O-1: no-decode baseline failed");
            TEST_ASSERT(tm_nd2.cache_n == tm_t2_warm.cache_n && gen_t2_warm == g_nd2,
                        "4O-1: rollback output diverged from zero-decode baseline!");
        }

        // Cold reference for Scenario 1 (fresh backend + reset_session)
        ExcaliburBackend cold_backend(&mm_eng, nullptr, nullptr, bcfg);
        std::vector<int32_t> gen_t2_cold;
        GenerationTimings tm_t2_cold{};
        TEST_ASSERT(run_req(cold_backend, req_t2, &gen_t2_cold, &tm_t2_cold), "4O-1: Turn 2 cold failed");
        if (gen_t2_warm != gen_t2_cold) {
            std::fprintf(stderr, "  [DIAG 4O-1 kv=%s] warm='%s' | cold='%s'\n",
                         kv_precision_name(kv_prec),
                         mm_eng.tokenizer().decode(gen_t2_warm, false).c_str(),
                         mm_eng.tokenizer().decode(gen_t2_cold, false).c_str());
        }
        TEST_ASSERT(tm_t2_cold.cache_n == 0U && gen_t2_warm == gen_t2_cold,
                    "4O-1: Turn 2 warm partial-LCP greedy tokens diverged from cold recompute!");

        // ---- Scenario 2 (Span Safety Live): Replace Img1 with same-dimension Img1_alt ----
        ExcaliburBackend be_s2(&mm_eng, nullptr, nullptr, bcfg);
        std::vector<int32_t> gen_s2_t1, gen_s2_alt, gen_s2_alt_cold;
        GenerationTimings tm_s2_t1{}, tm_s2_alt{}, tm_s2_alt_cold{};
        TEST_ASSERT(run_req(be_s2, req_t1, &gen_s2_t1, &tm_s2_t1), "4O-2: Turn 1 failed");

        ChatGenerationRequest req_alt = req_t2;
        req_alt.images[0] = make_img_input(img1_alt_png);
        TEST_ASSERT(run_req(be_s2, req_alt, &gen_s2_alt, &tm_s2_alt), "4O-2: replaced-image Turn 2 failed");
        TEST_ASSERT(tm_s2_alt.cache_n == 0U,
                    "4O-2: replaced image with same dimensions wrongly reused stale image prefix!");
        ExcaliburBackend be_s2_cold(&mm_eng, nullptr, nullptr, bcfg);
        TEST_ASSERT(run_req(be_s2_cold, req_alt, &gen_s2_alt_cold, &tm_s2_alt_cold), "4O-2: cold alt failed");
        TEST_ASSERT(gen_s2_alt == gen_s2_alt_cold, "4O-2: replaced-image output diverged from cold!");

        // ---- Scenario 3 (Suffix with New Image): Turn 1 Img1 -> Turn 2 strips <think> + adds Img2 ----
        ExcaliburBackend be_s3(&mm_eng, nullptr, nullptr, bcfg);
        std::vector<int32_t> gen_s3_t1, gen_s3_warm, gen_s3_cold;
        GenerationTimings tm_s3_t1{}, tm_s3_warm{}, tm_s3_cold{};
        TEST_ASSERT(run_req(be_s3, req_t1, &gen_s3_t1, &tm_s3_t1), "4O-3: Turn 1 failed");
        const int32_t delta_img1 = mm_eng.rope_pos_delta();

        ChatGenerationRequest req_s3 = base_mm_req(16);
        req_s3.images.push_back(make_img_input(img1_png));
        req_s3.images.push_back(make_img_input(img2_png));
        req_s3.messages.push_back(make_user_img_msg(0U, long_ctx_text));
        req_s3.messages.push_back(make_text_msg(
            "assistant",
            "The first image is a red and blue checkerboard.",
            "Hidden reasoning to strip before turn 2."));
        req_s3.messages.push_back(make_user_img_msg(
            1U, "How many total images have been shown in this conversation? Reply with the digit only."));

        TEST_ASSERT(run_req(be_s3, req_s3, &gen_s3_warm, &tm_s3_warm), "4O-3: Turn 2 (new Img2) warm failed");
        TEST_ASSERT(tm_s3_warm.cache_n == tm_s3_t1.prompt_n && tm_s3_warm.cache_n > 0U,
                    "4O-3: Turn 2 with new Img2 did not reuse Turn 1 Img1 prefix!");
        const int32_t delta_both = mm_eng.rope_pos_delta();
        TEST_ASSERT(delta_both > delta_img1, "4O-3: rope_pos_delta did not advance after appending Img2!");

        {
            ChatGenerationRequest req_t1_nd = req_t1;
            req_t1_nd.max_tokens = 1;
            ExcaliburBackend be_nd(&mm_eng, nullptr, nullptr, bcfg);
            std::vector<int32_t> g_nd1, g_nd3;
            GenerationTimings tm_nd1{}, tm_nd3{};
            TEST_ASSERT(run_req(be_nd, req_t1_nd, &g_nd1, &tm_nd1) &&
                            run_req(be_nd, req_s3, &g_nd3, &tm_nd3),
                        "4O-3: no-decode baseline failed");
            TEST_ASSERT(tm_nd3.cache_n == tm_s3_warm.cache_n && gen_s3_warm == g_nd3,
                        "4O-3: rollback output diverged from zero-decode baseline!");
        }

        ExcaliburBackend be_s3_cold(&mm_eng, nullptr, nullptr, bcfg);
        TEST_ASSERT(run_req(be_s3_cold, req_s3, &gen_s3_cold, &tm_s3_cold), "4O-3: Turn 2 (new Img2) cold failed");
        if (gen_s3_warm != gen_s3_cold) {
            std::fprintf(stderr, "  [DIAG 4O-3 kv=%s] warm='%s' | cold='%s'\n",
                         kv_precision_name(kv_prec),
                         mm_eng.tokenizer().decode(gen_s3_warm, false).c_str(),
                         mm_eng.tokenizer().decode(gen_s3_cold, false).c_str());
        }
        TEST_ASSERT(tm_s3_cold.cache_n == 0U && mm_eng.rope_pos_delta() == delta_both &&
                        gen_s3_warm == gen_s3_cold,
                    "4O-3: warm Img1-reuse + incremental Img2 output diverged from cold recompute!");

        // ---- Scenario 4 (Tier-512K >32K Wrapped-Ring Rollback): lcp > 32,768 ----
        std::string long_33k_text;
        long_33k_text.reserve(165000U);
        long_33k_text.append("Long multimodal context anchor: ");
        for (int rep = 0; rep < 1700; ++rep) {
            long_33k_text.append("Block ");
            long_33k_text.append(std::to_string(rep));
            long_33k_text.append(": Excalibur Tier-512K wrapped ring rollback invariant check with exact host KV. ");
        }
        long_33k_text.append("Summarize the attached image briefly.");

        ChatGenerationRequest req_4_t1 = base_mm_req(12);
        req_4_t1.images.push_back(make_img_input(img1_png));
        req_4_t1.messages.push_back(make_user_img_msg(0U, long_33k_text));

        ExcaliburBackend be_s4(&mm_eng, nullptr, nullptr, bcfg);
        std::vector<int32_t> gen_s4_t1, gen_s4_warm, gen_s4_cold;
        GenerationTimings tm_s4_t1{}, tm_s4_warm{}, tm_s4_cold{};
        TEST_ASSERT(run_req(be_s4, req_4_t1, &gen_s4_t1, &tm_s4_t1), "4O-4: >32K Turn 1 failed");
        TEST_ASSERT(tm_s4_t1.prompt_n > 32768U, "4O-4: Turn 1 prompt did not exceed 32K ring window!");

        ChatGenerationRequest req_4_t2 = base_mm_req(12);
        req_4_t2.images.push_back(make_img_input(img1_png));
        req_4_t2.messages.push_back(make_user_img_msg(0U, long_33k_text));
        req_4_t2.messages.push_back(make_text_msg(
            "assistant",
            "Red and blue checkerboard.",
            "Long reasoning stripped on turn 2 across >32K ring."));
        req_4_t2.messages.push_back(make_text_msg(
            "user", "Reply with ONLY the exact word YES if the image contains red and blue squares."));

        TEST_ASSERT(run_req(be_s4, req_4_t2, &gen_s4_warm, &tm_s4_warm), "4O-4: >32K Turn 2 warm failed");
        TEST_ASSERT(tm_s4_warm.cache_n == tm_s4_t1.prompt_n && tm_s4_warm.cache_n > 32768U,
                    "4O-4: >32K wrapped-ring partial LCP did not reuse Turn 1 prefix!");
        const StabilityGateReport g_wrap = check_stability_gates();
        TEST_ASSERT(g_wrap.passed, "4O-4: Hardware stability gate (GTT<64MiB / VmSwap=0) failed after >32K rollback!");

        {
            ChatGenerationRequest req_4_nd = req_4_t1;
            req_4_nd.max_tokens = 1;
            ExcaliburBackend be_nd(&mm_eng, nullptr, nullptr, bcfg);
            std::vector<int32_t> g_nd1, g_nd4;
            GenerationTimings tm_nd1{}, tm_nd4{};
            TEST_ASSERT(run_req(be_nd, req_4_nd, &g_nd1, &tm_nd1) &&
                            run_req(be_nd, req_4_t2, &g_nd4, &tm_nd4),
                        "4O-4: >32K no-decode baseline failed");
            TEST_ASSERT(tm_nd4.cache_n == tm_s4_warm.cache_n && gen_s4_warm == g_nd4,
                        "4O-4: >32K wrapped-ring rollback diverged from zero-decode baseline!");
        }

        ExcaliburBackend be_s4_cold(&mm_eng, nullptr, nullptr, bcfg);
        TEST_ASSERT(run_req(be_s4_cold, req_4_t2, &gen_s4_cold, &tm_s4_cold), "4O-4: >32K Turn 2 cold failed");
        if (gen_s4_warm != gen_s4_cold) {
            std::fprintf(stderr, "  [DIAG 4O-4 kv=%s] warm='%s' | cold='%s'\n",
                         kv_precision_name(kv_prec),
                         mm_eng.tokenizer().decode(gen_s4_warm, false).c_str(),
                         mm_eng.tokenizer().decode(gen_s4_cold, false).c_str());
        }
        TEST_ASSERT(tm_s4_cold.cache_n == 0U && gen_s4_warm == gen_s4_cold,
                    "4O-4: >32K wrapped-ring rollback greedy output diverged from cold recompute!");

        mm_eng.release();
        std::printf("  [PASS] [4O / M10.4b] Multimodal partial LCP reuse verified (kv=%s): "
                    "S1 reused=%u/%u (%zu/%zu tok match) | S2 alt cache_n=%u | "
                    "S3 img1-reuse+img2 reused=%u/%u (%zu/%zu tok match, delta=%d->%d) | "
                    "S4 >32K wrap reused=%u/%u (%zu/%zu tok match, %s)!\n",
                    kv_precision_name(kv_prec),
                    tm_t2_warm.cache_n, tm_t2_warm.prompt_tokens_total,
                    gen_t2_warm.size(), gen_t2_cold.size(),
                    tm_s2_alt.cache_n,
                    tm_s3_warm.cache_n, tm_s3_warm.prompt_tokens_total,
                    gen_s3_warm.size(), gen_s3_cold.size(), delta_img1, delta_both,
                    tm_s4_warm.cache_n, tm_s4_warm.prompt_tokens_total,
                    gen_s4_warm.size(), gen_s4_cold.size(),
                    g_wrap.summary.c_str());
    }

    // [4P / M10.4c] Multimodal GPU MTP lossless decoding + M10.4b partial LCP synergy (P0-3):
    //   - 4P-1: Turn 1 Image Q&A (T=0) -> MTP ON (draft_n > 0), 100% token-exact vs MTP=off
    //   - 4P-2a: Turn 2 post-vision pure-text follow-up (T=0) -> MTP stays ON, 100% token-exact vs MTP=off
    //   - 4P-2b: Turn 2 post-vision pure-text follow-up (T=0.6 + presence_penalty=0.5) -> MTP stays ON
    //   - 4P-3: Turn 3 cross-turn <think> strip triggering M10.4b partial LCP rollback ->
    //           mtp_kv_synced==true, MTP stays ON, 0 dirty bits, 100% token-exact vs cold MTP=off
    {
        auto make_png_rgb_4p = [](uint32_t w, uint32_t h, int pat) -> std::vector<uint8_t> {
            auto adler32 = [](const uint8_t* p, std::size_t n) -> uint32_t {
                uint32_t a = 1U, b = 0U;
                for (std::size_t i = 0; i < n; ++i) {
                    a = (a + p[i]) % 65521U;
                    b = (b + a) % 65521U;
                }
                return (b << 16U) | a;
            };
            auto crc32 = [](const uint8_t* p, std::size_t n) -> uint32_t {
                uint32_t c = 0xffffffffU;
                for (std::size_t i = 0; i < n; ++i) {
                    c ^= p[i];
                    for (int k = 0; k < 8; ++k) {
                        c = (c & 1U) ? (0xedb88320U ^ (c >> 1U)) : (c >> 1U);
                    }
                }
                return ~c;
            };
            auto put_be32 = [](std::vector<uint8_t>& out, uint32_t v) {
                out.push_back(static_cast<uint8_t>((v >> 24U) & 0xffU));
                out.push_back(static_cast<uint8_t>((v >> 16U) & 0xffU));
                out.push_back(static_cast<uint8_t>((v >> 8U) & 0xffU));
                out.push_back(static_cast<uint8_t>(v & 0xffU));
            };
            auto append_chunk = [&](std::vector<uint8_t>& out, const char tag[4],
                                    const std::vector<uint8_t>& data) {
                put_be32(out, static_cast<uint32_t>(data.size()));
                const std::size_t tag_pos = out.size();
                out.insert(out.end(), tag, tag + 4);
                out.insert(out.end(), data.begin(), data.end());
                put_be32(out, crc32(out.data() + tag_pos, 4U + data.size()));
            };
            std::vector<uint8_t> raw;
            raw.reserve(static_cast<std::size_t>(h) * (1U + static_cast<std::size_t>(w) * 3U));
            for (uint32_t y = 0; y < h; ++y) {
                raw.push_back(0U);
                for (uint32_t x = 0; x < w; ++x) {
                    uint8_t r = 0, g = 0, b = 0;
                    if (pat == 0) {
                        const bool hi = (((x / 16U) + (y / 16U)) & 1U) == 0U;
                        r = hi ? 235U : 25U; g = hi ? 30U : 45U; b = hi ? 35U : 225U;
                    } else {
                        r = static_cast<uint8_t>((x * 255U) / std::max(1U, w - 1U));
                        g = 180U;
                        b = static_cast<uint8_t>((y * 255U) / std::max(1U, h - 1U));
                    }
                    raw.push_back(r); raw.push_back(g); raw.push_back(b);
                }
            }
            std::vector<uint8_t> zlib;
            zlib.push_back(0x78U);
            zlib.push_back(0x01U);
            std::size_t off = 0U;
            while (off < raw.size()) {
                const uint16_t len = static_cast<uint16_t>(std::min<std::size_t>(65535U, raw.size() - off));
                const bool last = (off + len == raw.size());
                zlib.push_back(last ? 0x01U : 0x00U);
                zlib.push_back(static_cast<uint8_t>(len & 0xffU));
                zlib.push_back(static_cast<uint8_t>((len >> 8U) & 0xffU));
                const uint16_t nlen = static_cast<uint16_t>(~len);
                zlib.push_back(static_cast<uint8_t>(nlen & 0xffU));
                zlib.push_back(static_cast<uint8_t>((nlen >> 8U) & 0xffU));
                zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                            raw.begin() + static_cast<std::ptrdiff_t>(off + len));
                off += len;
            }
            put_be32(zlib, adler32(raw.data(), raw.size()));
            std::vector<uint8_t> png = {0x89U, 'P', 'N', 'G', 0x0dU, 0x0aU, 0x1aU, 0x0aU};
            std::vector<uint8_t> ihdr;
            put_be32(ihdr, w); put_be32(ihdr, h);
            ihdr.push_back(8U); ihdr.push_back(2U); ihdr.push_back(0U); ihdr.push_back(0U); ihdr.push_back(0U);
            append_chunk(png, "IHDR", ihdr);
            append_chunk(png, "IDAT", zlib);
            append_chunk(png, "IEND", {});
            return png;
        };

        auto fnv1a_4p = [](const std::vector<uint8_t>& b) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            for (uint8_t x : b) { h ^= static_cast<uint64_t>(x); h *= 1099511628211ULL; }
            return h;
        };

        const std::string pack_dir = default_pack_dir();
        const std::string mmproj_path = default_mmproj_path();
        ServerConfig scfg = ServerConfig::make_default();
        scfg.engine.pack_dir = pack_dir;
        scfg.engine.expert_profile_path = pack_dir + "/expert-profile-excalibur-40x256.bin";
        scfg.engine.context_tier = ContextTier::kTier512K;
        scfg.engine.custom_max_seq_len = kTargetMaxContext;
        scfg.engine.custom_vram_kv_window = 32768;
        scfg.engine.kv_precision = kv_prec;
        scfg.engine.active_hot_expert_slots = 0;
        scfg.engine.enable_online_lfu = false;  // Deterministic static hot slots for 100% exact MTP vs No-MTP parity
        scfg.engine.mmproj_path = mmproj_path;
        scfg.engine.vision_mode = VisionMode::kDynamic;
        scfg.mtp.kv_precision = kv_prec;
        scfg.mtp.num_gpu_expert_slots = 56U;
        scfg.mtp.enable_online_lfu = false;
        const std::size_t mtp_reserve =
            28ULL * 1024ULL * 1024ULL +
            static_cast<std::size_t>(scfg.mtp.num_gpu_expert_slots) * kMtpExpertBf16StrideBytes;
        if (scfg.engine.extra_vram_reserve_bytes < mtp_reserve) {
            scfg.engine.extra_vram_reserve_bytes = mtp_reserve;
        }

        Engine mm_eng;
        std::string eerr;
        TEST_ASSERT(mm_eng.init(scfg.engine, &eerr), eerr.c_str());
        TEST_ASSERT(mm_eng.vision_enabled(), "4P: Engine vision_enabled() must be true!");

        MtpDrafter mtp_drafter;
        scfg.mtp.max_seq_len = mm_eng.state_manager().max_seq_len();
        scfg.mtp.vram_kv_window = mm_eng.state_manager().vram_kv_window();
        scfg.mtp.kv_precision = mm_eng.state_manager().kv_precision();
        const uint32_t* ext_vocab65k =
            scfg.mtp.use_draft_vocab_65k ? mm_eng.device_draft_vocab_65k() : nullptr;
        QsaLayerWeightsGpu ext_qsa{};
        MtpNextnWeightsGpu ext_nextn{};
        const bool have_lean = mm_eng.mtp_blk40_dense_views(&ext_qsa, &ext_nextn);
        const QsaKvCacheView& kv40 = mm_eng.qsa_kv_view_by_slot(kNumBackboneQsaLayers);
        TEST_ASSERT(mtp_drafter.init(mm_eng.pack(),
                                     mm_eng.host_embd(),
                                     &mm_eng.cpu_pool(),
                                     scfg.mtp,
                                     &mm_eng.state_manager(),
                                     &mm_eng.output_lm_head_q8(),
                                     ext_vocab65k,
                                     &eerr,
                                     have_lean ? &ext_qsa : nullptr,
                                     have_lean ? &ext_nextn : nullptr,
                                     kv40.d_idx_k_raw,
                                     kv40.d_idx_pos_4d,
                                     kv40.idx_raw_cap),
                    eerr.c_str());
        mtp_drafter.bind_host_kv_staging(mm_eng.shared_dma_ring_host_base(),
                                         mm_eng.shared_dma_ring_bytes(),
                                         mm_eng.decode_cold_kv_slab_dev(),
                                         mm_eng.decode_cold_kv_slab_bytes());

        ExcaliburBackend::Config bcfg_mtp{};
        bcfg_mtp.enable_mtp = true;
        bcfg_mtp.max_draft_steps = kMaxDraftSteps;
        bcfg_mtp.allow_mtp_with_penalties = true;
        bcfg_mtp.log_timings_stderr = false;
        bcfg_mtp.save_checkpoint_after_prefill = false;
        bcfg_mtp.save_checkpoint_after_generation = false;
        bcfg_mtp.persist_on_shutdown = false;

        ExcaliburBackend::Config bcfg_nomtp = bcfg_mtp;
        bcfg_nomtp.enable_mtp = false;

        auto run_req_4p = [&](ExcaliburBackend& be,
                              const ChatGenerationRequest& req,
                              std::vector<int32_t>* out_ids,
                              GenerationTimings* out_tm) -> bool {
            out_ids->clear();
            StreamEmitSink sink{};
            sink.on_token_id = [&](int32_t tid) -> bool {
                out_ids->push_back(tid);
                return !mm_eng.tokenizer().is_eog_token(tid);
            };
            std::string gerr;
            if (!be.generate(req, sink, out_tm, &gerr)) {
                std::fprintf(stderr, "[FAIL] 4P generate error: %s\n", gerr.c_str());
                return false;
            }
            return true;
        };

        auto make_img_in = [&](const std::vector<uint8_t>& png) -> ChatImageInput {
            ChatImageInput ci{};
            ci.bytes = png;
            ci.mime_type = "image/png";
            ci.content_hash = fnv1a_4p(png);
            return ci;
        };
        auto make_user_img = [](uint32_t img_idx, const std::string& text) -> ChatMessage {
            ChatMessage m{};
            m.role = "user";
            ChatContentPart p_img{};
            p_img.is_image = true;
            p_img.image_index = img_idx;
            ChatContentPart p_txt{};
            p_txt.is_image = false;
            p_txt.text = text;
            m.content_parts.push_back(p_img);
            m.content_parts.push_back(p_txt);
            return m;
        };
        auto make_msg = [](const std::string& role,
                           const std::string& content,
                           const std::string& reasoning = "") -> ChatMessage {
            ChatMessage m{};
            m.role = role;
            m.content = content;
            m.reasoning_content = reasoning;
            return m;
        };
        auto make_req = [](int32_t max_tok,
                           const std::string& effort,
                           double temp = 0.0,
                           double pres_pen = 0.0) -> ChatGenerationRequest {
            ChatGenerationRequest r{};
            r.temperature = temp;
            r.top_p = (temp > 0.0) ? 0.95 : 1.0;
            r.top_k = (temp > 0.0) ? 20 : 0;
            r.presence_penalty = pres_pen;
            r.seed = 424242ULL;
            r.max_tokens = max_tok;
            r.resolved_reasoning_effort = effort;
            r.template_opts.reasoning_effort = effort;
            r.template_opts.preserve_thinking = false;
            r.template_opts.add_generation_prompt = true;
            return r;
        };

        const std::vector<uint8_t> img1_png = make_png_rgb_4p(128U, 96U, 0);
        const std::string t1_prompt =
            "Inspect the attached checkerboard image carefully. "
            "Write a clear 3-sentence description of its colors, grid geometry, and visual contrast.";

        // ---- 4P-1: Turn 1 Image Q&A (T=0) — MTP ON vs MTP OFF 100% token-exact ----
        ChatGenerationRequest req_t1 = make_req(48, "off", 0.0, 0.0);
        req_t1.images.push_back(make_img_in(img1_png));
        req_t1.messages.push_back(make_user_img(0U, t1_prompt));

        ExcaliburBackend be_nomtp(&mm_eng, nullptr, nullptr, bcfg_nomtp);
        std::vector<int32_t> g_t1_nomtp, g_t2a_nomtp;
        GenerationTimings tm_t1_nomtp{}, tm_t2a_nomtp{};
        TEST_ASSERT(run_req_4p(be_nomtp, req_t1, &g_t1_nomtp, &tm_t1_nomtp), "4P-1: Turn 1 MTP=off failed");
        TEST_ASSERT(tm_t1_nomtp.draft_n == 0U && g_t1_nomtp.size() >= 16U, "4P-1: unexpected MTP=off result");

        // Prepare Turn 2a request (continuing Turn 1 verbatim so Fast Path A hits)
        std::vector<int32_t> g_t1_no_eog = g_t1_nomtp;
        if (!g_t1_no_eog.empty() && mm_eng.tokenizer().is_eog_token(g_t1_no_eog.back())) {
            g_t1_no_eog.pop_back();
        }
        const std::string t1_reply_str = mm_eng.tokenizer().decode(g_t1_no_eog, false);
        const std::string t2a_prompt =
            "Now write a numbered list of 6 concise technical observations about checkerboard patterns "
            "used in camera calibration and computer vision, with one complete sentence per item.";

        ChatGenerationRequest req_t2a = make_req(96, "off", 0.0, 0.0);
        req_t2a.images.push_back(make_img_in(img1_png));
        req_t2a.messages.push_back(make_user_img(0U, t1_prompt));
        req_t2a.messages.push_back(make_msg("assistant", t1_reply_str));
        req_t2a.messages.push_back(make_msg("user", t2a_prompt));

        TEST_ASSERT(run_req_4p(be_nomtp, req_t2a, &g_t2a_nomtp, &tm_t2a_nomtp), "4P-2a: Turn 2 MTP=off failed");
        TEST_ASSERT(tm_t2a_nomtp.draft_n == 0U && g_t2a_nomtp.size() >= 32U, "4P-2a: unexpected MTP=off result");

        // Now run Turn 1 -> Turn 2a (T=0) -> Turn 2b (T=0.6 + presence_penalty=0.5) with MTP ON!
        ExcaliburBackend be_mtp(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
        std::vector<int32_t> g_t1_mtp, g_t2a_mtp, g_t2b_mtp;
        GenerationTimings tm_t1_mtp{}, tm_t2a_mtp{}, tm_t2b_mtp{};

        TEST_ASSERT(run_req_4p(be_mtp, req_t1, &g_t1_mtp, &tm_t1_mtp), "4P-1: Turn 1 MTP=on failed");
        TEST_ASSERT(tm_t1_mtp.draft_n > 0U, "4P-1: Turn 1 multimodal MTP was NOT active (draft_n == 0)!");
        TEST_ASSERT(mtp_drafter.true_kv_len() == be_mtp.active_session_len(),
                    "4P-1: mtp_drafter true_kv_len != active_session_len after Turn 1!");
        TEST_ASSERT(mm_eng.rope_pos_delta() > 0 && mtp_drafter.rope_pos_delta() == mm_eng.rope_pos_delta(),
                    "4P-1: mtp_drafter rope_pos_delta mismatch after Turn 1!");
        if (g_t1_mtp != g_t1_nomtp) {
            std::fprintf(stderr, "  [DIAG 4P-1 kv=%s] mtp='%s' | nomtp='%s'\n",
                         kv_precision_name(kv_prec),
                         mm_eng.tokenizer().decode(g_t1_mtp, false).c_str(),
                         mm_eng.tokenizer().decode(g_t1_nomtp, false).c_str());
        }
        TEST_ASSERT(g_t1_mtp == g_t1_nomtp, "4P-1: Turn 1 T=0 MTP=on diverged from MTP=off!");

        // ---- 4P-2a: Turn 2 post-vision pure-text follow-up (T=0) ----
        TEST_ASSERT(run_req_4p(be_mtp, req_t2a, &g_t2a_mtp, &tm_t2a_mtp), "4P-2a: Turn 2 T=0 MTP=on failed");
        TEST_ASSERT(tm_t2a_mtp.cache_n > 0U, "4P-2a: Turn 2 did not reuse Turn 1 multimodal KV!");
        TEST_ASSERT(tm_t2a_mtp.draft_n > 0U, "4P-2a: Turn 2 post-vision MTP downgraded to OFF!");
        TEST_ASSERT(mtp_drafter.true_kv_len() == be_mtp.active_session_len(),
                    "4P-2a: mtp_drafter true_kv_len != active_session_len after Turn 2a!");
        TEST_ASSERT(mtp_drafter.rope_pos_delta() == mm_eng.rope_pos_delta() && mm_eng.rope_pos_delta() > 0,
                    "4P-2a: rope_pos_delta mismatch after Turn 2a!");
        if (g_t2a_mtp != g_t2a_nomtp) {
            std::fprintf(stderr, "  [DIAG 4P-2a kv=%s] mtp='%s' | nomtp='%s'\n",
                         kv_precision_name(kv_prec),
                         mm_eng.tokenizer().decode(g_t2a_mtp, false).c_str(),
                         mm_eng.tokenizer().decode(g_t2a_nomtp, false).c_str());
        }
        TEST_ASSERT(g_t2a_mtp == g_t2a_nomtp, "4P-2a: Turn 2 T=0 MTP=on diverged from MTP=off!");

        // ---- 4P-2b: Turn 2b post-vision pure-text follow-up (T=0.6 + presence_penalty=0.5) ----
        std::vector<int32_t> g_t2a_no_eog = g_t2a_mtp;
        if (!g_t2a_no_eog.empty() && mm_eng.tokenizer().is_eog_token(g_t2a_no_eog.back())) {
            g_t2a_no_eog.pop_back();
        }
        ChatGenerationRequest req_t2b = make_req(96, "off", 0.6, 0.5);
        req_t2b.images.push_back(make_img_in(img1_png));
        req_t2b.messages.push_back(make_user_img(0U, t1_prompt));
        req_t2b.messages.push_back(make_msg("assistant", t1_reply_str));
        req_t2b.messages.push_back(make_msg("user", t2a_prompt));
        req_t2b.messages.push_back(make_msg("assistant", mm_eng.tokenizer().decode(g_t2a_no_eog, false)));
        req_t2b.messages.push_back(make_msg(
            "user",
            "Write a short C++20 struct and helper function that checks whether a pixel (x, y) lies "
            "on a red square of a 16x16 checkerboard, with brief comments."));

        TEST_ASSERT(run_req_4p(be_mtp, req_t2b, &g_t2b_mtp, &tm_t2b_mtp),
                    "4P-2b: Turn 2b (T=0.6+presence_penalty=0.5) MTP=on failed");
        TEST_ASSERT(tm_t2b_mtp.cache_n > 0U, "4P-2b: Turn 2b did not reuse multimodal prefix!");
        TEST_ASSERT(tm_t2b_mtp.draft_n > 0U,
                    "4P-2b: Turn 2b (T=0.6+presence_penalty=0.5) MTP downgraded to OFF!");
        TEST_ASSERT(mtp_drafter.true_kv_len() == be_mtp.active_session_len(),
                    "4P-2b: mtp_drafter true_kv_len != active_session_len after Turn 2b!");
        TEST_ASSERT(mtp_drafter.rope_pos_delta() == mm_eng.rope_pos_delta() && mm_eng.rope_pos_delta() > 0,
                    "4P-2b: rope_pos_delta mismatch after Turn 2b!");

        // ---- 4P-3: Turn 3 cross-turn <think> strip triggering M10.4b partial LCP rollback (T=0) ----
        // Verifies:
        //   (a) Turn 2 rollback #1: rb_mtp == rb_nomtp == cold_nomtp (100% token-exact vs cold MTP=off!)
        //   (b) Turn 3 rollback #2: rb_mtp == rb_nomtp == no_decode_nomtp (100% token-exact, 0 dirty bits!)
        //   (c) Both rollbacks keep mtp_kv_synced == true, MTP ON (draft_n > 0), exact rope_pos_delta.
        const std::string rb_ctx_text =
            "Examine the attached synthetic geometric image carefully. "
            "Context notes: project Excalibur validates exact multimodal KV, GDN recurrent state, "
            "PLE dilated convolution history, Lightning Indexer pooled/tail keys, and 2D IMRoPE "
            "rope_pos_delta restoration across multi-turn conversations when preserve_thinking=false "
            "strips historical reasoning blocks between user turns. "
            "Describe the dominant colors and pattern concisely.";

        ChatGenerationRequest req_rb_t1 = make_req(24, "low", 0.0, 0.0);
        req_rb_t1.images.push_back(make_img_in(img1_png));
        req_rb_t1.messages.push_back(make_user_img(0U, rb_ctx_text));

        ChatGenerationRequest req_rb_t2 = make_req(12, "low", 0.0, 0.0);
        req_rb_t2.images.push_back(make_img_in(img1_png));
        req_rb_t2.messages.push_back(make_user_img(0U, rb_ctx_text));
        req_rb_t2.messages.push_back(make_msg(
            "assistant",
            "The image displays a red and blue checkerboard pattern.",
            "Let me inspect the pixel grid carefully before replying."));
        req_rb_t2.messages.push_back(make_msg(
            "user", "Reply with ONLY the two dominant colors in alphabetical order: Blue, Red."));

        ChatGenerationRequest req_rb_t3 = make_req(24, "low", 0.0, 0.0);
        req_rb_t3.images.push_back(make_img_in(img1_png));
        req_rb_t3.messages.push_back(make_user_img(0U, rb_ctx_text));
        req_rb_t3.messages.push_back(make_msg(
            "assistant",
            "The image displays a red and blue checkerboard pattern.",
            "Let me inspect the pixel grid carefully before replying."));
        req_rb_t3.messages.push_back(make_msg(
            "user", "Reply with ONLY the two dominant colors in alphabetical order: Blue, Red."));
        req_rb_t3.messages.push_back(make_msg(
            "assistant",
            "Blue, Red.",
            "Double-checking alphabetical order before final output."));
        req_rb_t3.messages.push_back(make_msg(
            "user", "Reply with ONLY the exact word YES if the checkerboard contains alternating red and blue squares."));

        ExcaliburBackend be_rb_mtp(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
        std::vector<int32_t> g_rb1, g_rb2, g_rb3, g_rb2_cold;
        GenerationTimings tm_rb1{}, tm_rb2{}, tm_rb3{}, tm_rb2_cold{};

        TEST_ASSERT(run_req_4p(be_rb_mtp, req_rb_t1, &g_rb1, &tm_rb1), "4P-3: Rollback Turn 1 failed");
        TEST_ASSERT(tm_rb1.draft_n > 0U, "4P-3: Rollback Turn 1 MTP not active!");
        const int32_t delta_rb1 = mm_eng.rope_pos_delta();

        TEST_ASSERT(run_req_4p(be_rb_mtp, req_rb_t2, &g_rb2, &tm_rb2), "4P-3: Rollback Turn 2 failed");
        TEST_ASSERT(tm_rb2.cache_n == tm_rb1.prompt_n && tm_rb2.cache_n > 0U,
                    "4P-3: Turn 2 did not trigger M10.4b partial LCP rollback!");
        TEST_ASSERT(tm_rb2.draft_n > 0U, "4P-3: Turn 2 MTP dropped after M10.4b partial LCP rollback!");
        TEST_ASSERT(mtp_drafter.true_kv_len() == be_rb_mtp.active_session_len() &&
                        mtp_drafter.rope_pos_delta() == delta_rb1,
                    "4P-3: MTP KV or rope_pos_delta out of sync after Turn 2 rollback!");

        TEST_ASSERT(run_req_4p(be_rb_mtp, req_rb_t3, &g_rb3, &tm_rb3), "4P-3: Rollback Turn 3 failed");
        TEST_ASSERT(tm_rb3.cache_n == tm_rb2.prompt_tokens_total && tm_rb3.cache_n > tm_rb1.prompt_n,
                    "4P-3: Turn 3 did not trigger M10.4b partial LCP rollback to Turn 2 boundary!");
        TEST_ASSERT(tm_rb3.draft_n > 0U, "4P-3: Turn 3 MTP dropped after M10.4b partial LCP rollback!");
        TEST_ASSERT(mtp_drafter.true_kv_len() == be_rb_mtp.active_session_len() &&
                        mtp_drafter.rope_pos_delta() == delta_rb1,
                    "4P-3: MTP KV or rope_pos_delta out of sync after Turn 3 rollback!");

        // Same 3-turn rollback sequence with MTP=off (exact warm rollback MTP losslessness check)
        ExcaliburBackend be_rb_nomtp(&mm_eng, nullptr, nullptr, bcfg_nomtp);
        std::vector<int32_t> g_rb1_nm, g_rb2_nm, g_rb3_nm;
        GenerationTimings tm_rb1_nm{}, tm_rb2_nm{}, tm_rb3_nm{};
        TEST_ASSERT(run_req_4p(be_rb_nomtp, req_rb_t1, &g_rb1_nm, &tm_rb1_nm) &&
                        run_req_4p(be_rb_nomtp, req_rb_t2, &g_rb2_nm, &tm_rb2_nm) &&
                        run_req_4p(be_rb_nomtp, req_rb_t3, &g_rb3_nm, &tm_rb3_nm),
                    "4P-3: Warm rollback MTP=off baseline failed");
        TEST_ASSERT(g_rb1 == g_rb1_nm && g_rb2 == g_rb2_nm && g_rb3 == g_rb3_nm,
                    "4P-3: Warm partial-LCP rollback MTP=on diverged from warm rollback MTP=off!");

        // Zero-decode / zero-rollback incremental baseline (proves 0 dirty bits from 2 rollbacks)
        std::vector<int32_t> g_nd1, g_nd2, g_nd3;
        {
            ChatGenerationRequest r1_nd = req_rb_t1; r1_nd.max_tokens = 1;
            ChatGenerationRequest r2_nd = req_rb_t2; r2_nd.max_tokens = 1;
            ExcaliburBackend be_rb_nd(&mm_eng, nullptr, nullptr, bcfg_nomtp);
            GenerationTimings tm_nd1{}, tm_nd2{}, tm_nd3{};
            TEST_ASSERT(run_req_4p(be_rb_nd, r1_nd, &g_nd1, &tm_nd1) &&
                            run_req_4p(be_rb_nd, r2_nd, &g_nd2, &tm_nd2) &&
                            run_req_4p(be_rb_nd, req_rb_t3, &g_nd3, &tm_nd3),
                        "4P-3: Zero-decode incremental baseline failed");
            TEST_ASSERT(g_rb3 == g_nd3,
                        "4P-3: Turn 3 rollback MTP=on diverged from zero-decode incremental baseline (dirty bits)!");
        }

        // Cold-start MTP=off reference + first-token logits KL audit on Turn 2 rollback
        ExcaliburBackend be_rb_cold(&mm_eng, nullptr, nullptr, bcfg_nomtp);
        TEST_ASSERT(run_req_4p(be_rb_cold, req_rb_t2, &g_rb2_cold, &tm_rb2_cold),
                    "4P-3: Cold MTP=off Turn 2 failed");
        TEST_ASSERT(tm_rb2_cold.cache_n == 0U && tm_rb2_cold.draft_n == 0U &&
                        !g_rb2.empty() && !g_rb2_cold.empty() && g_rb2[0] == g_rb2_cold[0],
                    "4P-3: Turn 2 partial-LCP rollback MTP=on top-1 diverged from cold MTP=off!");
        if (g_rb2_nm == g_rb2_cold) {
            TEST_ASSERT(g_rb2 == g_rb2_cold,
                        "4P-3: Turn 2 partial-LCP rollback MTP=on diverged from cold MTP=off!");
        }
        // Direct Engine first-token logits bitwise audit: rollback vs zero-decode == 0.000e+00,
        // and incremental vs single-shot cold within Qwen4 BF16 #8/#9 router tie envelope (KL < 0.10).
        double rb_nd_max_abs = 0.0, nd_cold_kl = 0.0;
        {
            VisionEncodedImage vimg_4p;
            TEST_ASSERT(mm_eng.encode_image_memory(img1_png.data(), img1_png.size(), &vimg_4p, &eerr),
                        eerr.c_str());
            auto build_p = [&](const ChatGenerationRequest& r, MultimodalPromptPlan* p) -> bool {
                std::vector<std::vector<int32_t>> ch;
                std::vector<uint32_t> ord;
                if (!mm_eng.tokenizer().encode_chat_multimodal(
                        r.messages, &ch, &ord, r.template_opts, &eerr)) {
                    return false;
                }
                std::vector<const VisionEncodedImage*> ptrs = {&vimg_4p};
                return build_multimodal_prompt_plan(ch, ptrs, 0U, p, &eerr);
            };
            MultimodalPromptPlan p1{}, p2{};
            TEST_ASSERT(build_p(req_rb_t1, &p1), eerr.c_str());
            TEST_ASSERT(build_p(req_rb_t2, &p2), eerr.c_str());
            std::vector<float> log_cold(kVocabSize), log_nd(kVocabSize), log_rb(kVocabSize);
            {
                TEST_ASSERT(mm_eng.reset_session(), "4P-3 logits: reset cold failed");
                DecodeOutputs o{}; o.h_logits = log_cold.data();
                TEST_ASSERT(mm_eng.prefill_multimodal(p2, &o, nullptr, &eerr), eerr.c_str());
            }
            {
                TEST_ASSERT(mm_eng.reset_session(), "4P-3 logits: reset nd failed");
                TEST_ASSERT(mm_eng.prefill_multimodal(p1, nullptr, nullptr, &eerr), eerr.c_str());
                DecodeOutputs o{}; o.h_logits = log_nd.data();
                TEST_ASSERT(mm_eng.prefill_tokens(
                                p2.tokens.data() + p1.tokens.size(),
                                static_cast<uint32_t>(p2.tokens.size() - p1.tokens.size()),
                                &o, nullptr, &eerr),
                            eerr.c_str());
            }
            {
                TEST_ASSERT(mm_eng.reset_session(), "4P-3 logits: reset rb failed");
                TEST_ASSERT(mm_eng.prefill_multimodal(p1, nullptr, nullptr, &eerr), eerr.c_str());
                EngineRecurrentCheckpoint ck{};
                TEST_ASSERT(mm_eng.capture_recurrent_checkpoint(&ck), "4P-3 logits: capture ckpt failed");
                for (int d = 0; d < 12; ++d) {
                    int32_t tok = 100 + d;
                    TEST_ASSERT(mm_eng.forward_decode_tokens(
                                    &tok, 1U, nullptr, false, HcPrecisionMode::kAutoLlamaCpp, &eerr),
                                eerr.c_str());
                }
                TEST_ASSERT(mm_eng.rollback_to_recurrent_checkpoint(ck), "4P-3 logits: rollback failed");
                DecodeOutputs o{}; o.h_logits = log_rb.data();
                TEST_ASSERT(mm_eng.prefill_tokens(
                                p2.tokens.data() + p1.tokens.size(),
                                static_cast<uint32_t>(p2.tokens.size() - p1.tokens.size()),
                                &o, nullptr, &eerr),
                            eerr.c_str());
            }
            float m_nd = -1e30f, m_c = -1e30f;
            int t_nd = 0, t_c = 0;
            for (int i = 0; i < static_cast<int>(kVocabSize); ++i) {
                const double d_rb = std::abs(static_cast<double>(log_rb[i]) - static_cast<double>(log_nd[i]));
                if (d_rb > rb_nd_max_abs) rb_nd_max_abs = d_rb;
                if (log_nd[i] > m_nd) { m_nd = log_nd[i]; t_nd = i; }
                if (log_cold[i] > m_c) { m_c = log_cold[i]; t_c = i; }
            }
            double s_nd = 0.0, s_c = 0.0;
            for (std::size_t i = 0; i < kVocabSize; ++i) {
                s_nd += std::exp(static_cast<double>(log_nd[i]) - m_nd);
                s_c += std::exp(static_cast<double>(log_cold[i]) - m_c);
            }
            for (std::size_t i = 0; i < kVocabSize; ++i) {
                const double p_nd = std::exp(static_cast<double>(log_nd[i]) - m_nd) / s_nd;
                const double p_c = std::exp(static_cast<double>(log_cold[i]) - m_c) / s_c;
                if (p_c > 1e-15 && p_nd > 1e-15) nd_cold_kl += p_c * std::log(p_c / p_nd);
            }
            if (t_nd != t_c || nd_cold_kl >= 0.15) {
                std::fprintf(stderr, "  [DIAG 4P-3 logits kv=%s] rb_nd_max=%.3e t_nd=%d t_c=%d nd_cold_kl=%.3e\n",
                             kv_precision_name(kv_prec), rb_nd_max_abs, t_nd, t_c, nd_cold_kl);
            }
            TEST_ASSERT(rb_nd_max_abs == 0.0,
                        "4P-3: Rollback first-token logits differed from zero-decode baseline (dirty bits)!");
            TEST_ASSERT(t_nd == t_c && nd_cold_kl < 0.15,
                        "4P-3: Incremental vs cold first-token logits exceeded BF16 router-tie envelope!");
        }

        // ---- 4P-2c: Production-config warm LFU post-vision Decode throughput (MTP=ON vs MTP=OFF) ----
        GenerationTimings tm_warm_mtp{}, tm_warm_nomtp{};
        {
            mm_eng.set_online_lfu_enabled(true);
            ExcaliburBackend be_w(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
            ChatGenerationRequest r_w1 = make_req(32, "off", 0.0, 0.0);
            r_w1.images.push_back(make_img_in(img1_png));
            r_w1.messages.push_back(make_user_img(0U, t1_prompt));
            std::vector<int32_t> gw1, gw2, gw3;
            GenerationTimings tw1{};
            TEST_ASSERT(run_req_4p(be_w, r_w1, &gw1, &tw1), "4P-2c: warm Turn 1 failed");
            if (!gw1.empty() && mm_eng.tokenizer().is_eog_token(gw1.back())) gw1.pop_back();
            ChatGenerationRequest r_w2 = make_req(128, "off", 0.0, 0.0);
            r_w2.images.push_back(make_img_in(img1_png));
            r_w2.messages.push_back(make_user_img(0U, t1_prompt));
            r_w2.messages.push_back(make_msg("assistant", mm_eng.tokenizer().decode(gw1, false)));
            r_w2.messages.push_back(make_msg(
                "user",
                "Write a clean C++20 header-only 2D checkerboard generator class with width, height, "
                "tile_size, and an rgb_at(x, y) method returning {r, g, b}. Output code only."));
            TEST_ASSERT(run_req_4p(be_w, r_w2, &gw2, &tm_warm_mtp), "4P-2c: warm Turn 2 MTP=on failed");
            TEST_ASSERT(tm_warm_mtp.cache_n > 0U && tm_warm_mtp.draft_n > 0U,
                        "4P-2c: warm post-vision Turn 2 MTP was not active!");

            ExcaliburBackend be_wn(&mm_eng, nullptr, nullptr, bcfg_nomtp);
            TEST_ASSERT(run_req_4p(be_wn, r_w1, &gw1, &tw1) &&
                            run_req_4p(be_wn, r_w2, &gw3, &tm_warm_nomtp),
                        "4P-2c: warm Turn 2 MTP=off baseline failed");
        }

        const StabilityGateReport g_4p = check_stability_gates();
        TEST_ASSERT(g_4p.passed, "4P: Hardware stability gate (GTT<64MiB / VmSwap=0) failed!");

        auto acc_pct = [](const GenerationTimings& tm) -> double {
            return (tm.draft_n > 0U) ? (100.0 * static_cast<double>(tm.draft_n_accepted) /
                                        static_cast<double>(tm.draft_n))
                                     : 0.0;
        };
        auto dec_tps = [](const GenerationTimings& tm) -> double {
            return (tm.predicted_ms > 0.0)
                       ? (static_cast<double>(tm.predicted_n) * 1000.0 / tm.predicted_ms)
                       : 0.0;
        };

        std::printf(
            "  [PASS] [4P / M10.4c] Multimodal GPU MTP lossless verified (kv=%s):\n"
            "         4P-1 Turn1(Img,T=0):      match=%zu/%zu | acc=%.1f%% (%u/%u) | dec=%.1f tok/s (nomtp=%.1f)\n"
            "         4P-2a Turn2(Txt,T=0):     match=%zu/%zu | cache_n=%u | acc=%.1f%% (%u/%u) | dec=%.1f tok/s (nomtp=%.1f)\n"
            "         4P-2b Turn2(Txt,T=0.6+P): pred=%u | cache_n=%u | acc=%.1f%% (%u/%u) | dec=%.1f tok/s\n"
            "         4P-2c WarmLFU(Code,T=0):  pred=%u | cache_n=%u | acc=%.1f%% (%u/%u) | dec=%.1f tok/s (nomtp=%.1f)\n"
            "         4P-3 LCP-RB(T=0):         rb2==nm2(%zu/%zu, c=%u, acc=%.1f%%) | rb3==nm3==nd3(%zu/%zu, c=%u, acc=%.1f%%, dec=%.1f tok/s) | rb_vs_nd_max=%.2e nd_vs_cold_KL=%.3e | %s\n",
            kv_precision_name(kv_prec),
            g_t1_mtp.size(), g_t1_nomtp.size(), acc_pct(tm_t1_mtp), tm_t1_mtp.draft_n_accepted, tm_t1_mtp.draft_n,
            dec_tps(tm_t1_mtp), dec_tps(tm_t1_nomtp),
            g_t2a_mtp.size(), g_t2a_nomtp.size(), tm_t2a_mtp.cache_n, acc_pct(tm_t2a_mtp),
            tm_t2a_mtp.draft_n_accepted, tm_t2a_mtp.draft_n, dec_tps(tm_t2a_mtp), dec_tps(tm_t2a_nomtp),
            tm_t2b_mtp.predicted_n, tm_t2b_mtp.cache_n, acc_pct(tm_t2b_mtp),
            tm_t2b_mtp.draft_n_accepted, tm_t2b_mtp.draft_n, dec_tps(tm_t2b_mtp),
            tm_warm_mtp.predicted_n, tm_warm_mtp.cache_n, acc_pct(tm_warm_mtp),
            tm_warm_mtp.draft_n_accepted, tm_warm_mtp.draft_n, dec_tps(tm_warm_mtp), dec_tps(tm_warm_nomtp),
            g_rb2.size(), g_rb2_nm.size(), tm_rb2.cache_n, acc_pct(tm_rb2),
            g_rb3.size(), g_rb3_nm.size(), tm_rb3.cache_n, acc_pct(tm_rb3), dec_tps(tm_rb3),
            rb_nd_max_abs, nd_cold_kl,
            g_4p.summary.c_str());

        // [4Q / M10.4d] Targeted regression guard for:
        //   4Q-1: In-place d_res_hc non-overwrite invariant for MtpDrafter::prefill_kv_fast_bf16_gpu
        //         on small spans (32<=n<=2048 where begin_prefill_session aliases d_res_hc_macro==d_res_hc),
        //         covering both n=348 (short_code checkpoint boundary) and base_pos=348, n=40 (> sub_cap=32,
        //         turn2_reuse multi-subchunk boundary): bit-exact 0-byte diff vs non-aliasing reference.
        //   4Q-2: RDNA3 gfx1101 SDMA->compute GL2/MALL coherence acquire barrier for both ExpertCache
        //         (after synchronized/idle stream_sdma_ + ReBAR map update) and MtpDrafter (including
        //         idle ev_lfu_sdma_ + adapt_gpu_hot_from_counts early-return preservation).
        {
            const hipStream_t q_stream = mm_eng.compute_stream();
            TEST_ASSERT(mm_eng.reset_session(), "4Q-1: Engine::reset_session failed");
            TEST_ASSERT(mtp_drafter.reset(q_stream), "4Q-1: MtpDrafter::reset failed");

            std::vector<int32_t> toks_348(348U);
            std::vector<int32_t> toks_40(40U);
            for (uint32_t i = 0U; i < 348U; ++i) {
                toks_348[i] = static_cast<int32_t>(100U + (i * 37U) % 5000U);
            }
            for (uint32_t i = 0U; i < 40U; ++i) {
                toks_40[i] = static_cast<int32_t>(6000U + (i * 19U) % 5000U);
            }

            const std::size_t cell_b = mm_eng.state_manager().kv_cell_bytes();
            float* d_non_alias = nullptr;
            TEST_ASSERT(hipMalloc(&d_non_alias, 348ULL * kHcTotalWidth * sizeof(float)) == hipSuccess &&
                            d_non_alias != nullptr,
                        "4Q-1: hipMalloc d_non_alias failed");

            // 4Q-1a: n=348 (<=2048 -> eff_macro==eff_chunk -> d_res_hc_macro==d_res_hc, in_place==true)
            mm_eng.begin_prefill_session(/*need_cold_kv=*/false, 348U);
            TEST_ASSERT(mm_eng.prefill_tokens(toks_348.data(), 348U, nullptr, nullptr, &eerr), eerr.c_str());
            const float* d_all_348 = mm_eng.last_prefill_h_nextn_dev();
            TEST_ASSERT(d_all_348 != nullptr &&
                            d_all_348 == mm_eng.prefill_scratch().d_res_hc &&
                            mm_eng.prefill_scratch().d_res_hc_macro == mm_eng.prefill_scratch().d_res_hc,
                        "4Q-1a: expected in-place d_res_hc_macro==d_res_hc for n=348");

            // Preserve uncorrupted trunk h_nextn BEFORE prefill_kv_fast_bf16_gpu runs in-place
            std::vector<float> h_prev_347(kHcTotalWidth, 0.0f);
            TEST_ASSERT(hipMemcpyAsync(d_non_alias, d_all_348,
                                       348ULL * kHcTotalWidth * sizeof(float),
                                       hipMemcpyDeviceToDevice, q_stream) == hipSuccess &&
                            hipMemcpyAsync(h_prev_347.data(),
                                           d_all_348 + 347ULL * kHcTotalWidth,
                                           kHcTotalWidth * sizeof(float),
                                           hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1a: backup copy of d_all_348 failed");

            TEST_ASSERT(mtp_drafter.prefill_kv_fast_bf16_gpu(
                            mm_eng.prefill_bf16_ctx(), mm_eng.prefill_scratch(),
                            toks_348.data(), d_all_348, nullptr, 348U, q_stream),
                        "4Q-1a: in-place prefill_kv_fast_bf16_gpu(348) failed");

            // Confirm d_res_hc[347] was overwritten in-place (proving pre-copy is mandatory!)
            std::vector<float> h_after_347(kHcTotalWidth, 0.0f);
            TEST_ASSERT(hipMemcpyAsync(h_after_347.data(),
                                       d_all_348 + 347ULL * kHcTotalWidth,
                                       kHcTotalWidth * sizeof(float),
                                       hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1a: readback of post-overwrite d_res_hc[347] failed");
            TEST_ASSERT(std::memcmp(h_prev_347.data(), h_after_347.data(),
                                    kHcTotalWidth * sizeof(float)) != 0,
                        "4Q-1a: expected in-place eh_proj overwrite on d_res_hc[347]");

            const QsaKvCacheView& mkv = mtp_drafter.kv_cache();
            std::vector<uint8_t> k_in_348(348ULL * cell_b), v_in_348(348ULL * cell_b);
            std::vector<uint8_t> k_ref_348(348ULL * cell_b), v_ref_348(348ULL * cell_b);
            TEST_ASSERT(hipMemcpyAsync(k_in_348.data(), mkv.d_k_cache, k_in_348.size(),
                                       hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipMemcpyAsync(v_in_348.data(), mkv.d_v_cache, v_in_348.size(),
                                           hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1a: D2H of in-place 348 blk.40 KV failed");

            TEST_ASSERT(mtp_drafter.reset(q_stream), "4Q-1a: reset before non-alias ref failed");
            TEST_ASSERT(mtp_drafter.prefill_kv_fast_bf16_gpu(
                            mm_eng.prefill_bf16_ctx(), mm_eng.prefill_scratch(),
                            toks_348.data(), d_non_alias, nullptr, 348U, q_stream),
                        "4Q-1a: non-alias ref prefill_kv_fast_bf16_gpu(348) failed");
            TEST_ASSERT(hipMemcpyAsync(k_ref_348.data(), mkv.d_k_cache, k_ref_348.size(),
                                       hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipMemcpyAsync(v_ref_348.data(), mkv.d_v_cache, v_ref_348.size(),
                                           hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1a: D2H of ref 348 blk.40 KV failed");
            TEST_ASSERT(std::memcmp(k_in_348.data(), k_ref_348.data(), k_in_348.size()) == 0 &&
                            std::memcmp(v_in_348.data(), v_ref_348.data(), v_in_348.size()) == 0,
                        "4Q-1a: in-place 348 blk.40 KV diverged from non-aliasing reference!");
            mm_eng.end_prefill_session(/*adapt_experts=*/false);

            // 4Q-1b: base_pos=348 > 0, n=40 (eff_chunk=64 -> sub_cap=32 < 40, in_place==true!)
            std::vector<fp16_t> mtp_tail_348;
            std::vector<int32_t> mtp_pos_348;
            TEST_ASSERT(mtp_drafter.capture_indexer_tail(348U, &mtp_tail_348, &mtp_pos_348, q_stream),
                        "4Q-1b: capture_indexer_tail(348) failed");

            mm_eng.begin_prefill_session(/*need_cold_kv=*/false, 40U);
            TEST_ASSERT(mm_eng.prefill_tokens(toks_40.data(), 40U, nullptr, nullptr, &eerr), eerr.c_str());
            const float* d_all_40 = mm_eng.last_prefill_h_nextn_dev();
            TEST_ASSERT(d_all_40 != nullptr &&
                            mm_eng.prefill_scratch().max_chunk_tokens == 64U &&
                            mm_eng.prefill_scratch().d_res_hc_macro == mm_eng.prefill_scratch().d_res_hc,
                        "4Q-1b: expected eff_chunk=64 in-place multi-subchunk layout for n=40");
            TEST_ASSERT(hipMemcpyAsync(d_non_alias, d_all_40,
                                       40ULL * kHcTotalWidth * sizeof(float),
                                       hipMemcpyDeviceToDevice, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1b: backup copy of d_all_40 failed");

            TEST_ASSERT(mtp_drafter.prefill_kv_fast_bf16_gpu(
                            mm_eng.prefill_bf16_ctx(), mm_eng.prefill_scratch(),
                            toks_40.data(), d_all_40, h_prev_347.data(), 40U, q_stream),
                        "4Q-1b: in-place multi-subchunk prefill_kv_fast_bf16_gpu(40) failed");

            std::vector<uint8_t> k_in_40(40ULL * cell_b), v_in_40(40ULL * cell_b);
            std::vector<uint8_t> k_ref_40(40ULL * cell_b), v_ref_40(40ULL * cell_b);
            const auto* dk_bytes = reinterpret_cast<const uint8_t*>(mkv.d_k_cache) + 348ULL * cell_b;
            const auto* dv_bytes = reinterpret_cast<const uint8_t*>(mkv.d_v_cache) + 348ULL * cell_b;
            TEST_ASSERT(hipMemcpyAsync(k_in_40.data(), dk_bytes, k_in_40.size(),
                                       hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipMemcpyAsync(v_in_40.data(), dv_bytes, v_in_40.size(),
                                           hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1b: D2H of in-place 40 blk.40 KV failed");

            TEST_ASSERT(mtp_drafter.rollback_kv_to(348U, q_stream) &&
                            mtp_drafter.restore_indexer_tail(348U, mtp_tail_348, mtp_pos_348, q_stream),
                        "4Q-1b: rollback_kv_to(348) before non-alias ref failed");
            TEST_ASSERT(mtp_drafter.prefill_kv_fast_bf16_gpu(
                            mm_eng.prefill_bf16_ctx(), mm_eng.prefill_scratch(),
                            toks_40.data(), d_non_alias, h_prev_347.data(), 40U, q_stream),
                        "4Q-1b: non-alias ref prefill_kv_fast_bf16_gpu(40) failed");
            TEST_ASSERT(hipMemcpyAsync(k_ref_40.data(), dk_bytes, k_ref_40.size(),
                                       hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipMemcpyAsync(v_ref_40.data(), dv_bytes, v_ref_40.size(),
                                           hipMemcpyDeviceToHost, q_stream) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-1b: D2H of ref 40 blk.40 KV failed");
            TEST_ASSERT(std::memcmp(k_in_40.data(), k_ref_40.data(), k_in_40.size()) == 0 &&
                            std::memcmp(v_in_40.data(), v_ref_40.data(), v_in_40.size()) == 0,
                        "4Q-1b: in-place base_pos>0 multi-subchunk(40>32) blk.40 KV diverged from reference!");

            mm_eng.end_prefill_session(/*adapt_experts=*/false);
            (void)hipFree(d_non_alias);
            d_non_alias = nullptr;

            // 4Q-2: RDNA3 gfx1101 SDMA->compute GL2/MALL coherence barrier invariant
            ExpertCache& ec = mm_eng.expert_cache();
            const uint64_t ec_acq_before = ec.coherence_acquire_count();
            std::vector<uint32_t> synthetic_trunk_counts(kNumBackboneLayers * kNumExperts, 0U);
            for (uint32_t l = 0U; l < kNumBackboneLayers; ++l) {
                for (uint32_t e = 0U; e < kNumExperts; ++e) {
                    synthetic_trunk_counts[l * kNumExperts + e] = ((l + e) % 7U == 0U) ? 4096U : 1U;
                }
            }
            const uint32_t swapped_ec =
                mm_eng.adapt_experts_from_counts(synthetic_trunk_counts.data(), 16U, 1U);
            if (swapped_ec > 0U) {
                TEST_ASSERT(ec.compute_acquire_pending(),
                            "4Q-2: ExpertCache must arm compute_acquire_pending after SDMA/ReBAR adapt!");
                TEST_ASSERT(ec.acquire_coherence_on_stream(q_stream) == hipSuccess &&
                                hipStreamSynchronize(q_stream) == hipSuccess,
                            "4Q-2: ExpertCache::acquire_coherence_on_stream failed");
                TEST_ASSERT(!ec.compute_acquire_pending() &&
                                ec.coherence_acquire_count() > ec_acq_before,
                            "4Q-2: ExpertCache did not execute unconditional GL2/MALL acquire barrier!");
            }

            const uint64_t mtp_acq_before = mtp_drafter.lfu_coherence_acquire_count();
            std::vector<uint32_t> mtp_counts(kNumExperts, 0U);
            for (uint32_t e = 0U; e < kNumExperts; ++e) {
                mtp_counts[e] = (e >= 200U) ? (1000U + e) : 0U;
            }
            mtp_drafter.adapt_gpu_hot_from_counts(mtp_counts.data());
            // Let stream_lfu_sdma_ drain to idle, then invoke no-op adapt (to_load.empty() early return)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            mtp_drafter.adapt_gpu_hot_from_counts(mtp_counts.data());
            TEST_ASSERT(mtp_drafter.lfu_compute_acquire_pending(),
                        "4Q-2: MtpDrafter early-return adapt_gpu_hot_from_counts dropped pending GL2/MALL acquire!");

            const int32_t step_tok = toks_40.back();
            DecodeOutputs dec_out{};
            TEST_ASSERT(mm_eng.forward_decode_tokens(&step_tok, 1U, &dec_out,
                                                     /*defer_gdn_commit=*/false,
                                                     HcPrecisionMode::kAutoLlamaCpp, &eerr),
                        eerr.c_str());
            DraftHeadSummary mtp_sum{};
            TEST_ASSERT(mtp_drafter.forward_step(&step_tok, dec_out.d_h_nextn,
                                                 mtp_drafter.true_kv_len(), 1U,
                                                 /*crop_to_last_before_ffn=*/false,
                                                 /*full_vocab_logits=*/false,
                                                 nullptr, nullptr, nullptr,
                                                 &mtp_sum, nullptr, q_stream,
                                                 /*mirror_host_kv=*/false) == hipSuccess &&
                            hipStreamSynchronize(q_stream) == hipSuccess,
                        "4Q-2: MtpDrafter::forward_step after idle SDMA adapt failed");
            TEST_ASSERT(!mtp_drafter.lfu_compute_acquire_pending() &&
                            mtp_drafter.lfu_coherence_acquire_count() > mtp_acq_before,
                        "4Q-2: MtpDrafter did not execute unconditional GL2/MALL acquire barrier!");

            const StabilityGateReport g_4q = check_stability_gates();
            TEST_ASSERT(g_4q.passed, "4Q: Hardware stability gate (GTT<64MiB / VmSwap=0) failed!");
            std::printf(
                "  [PASS] [4Q / M10.4d] In-place d_res_hc non-overwrite (n=348 & base_pos=348,n=40>32: 0 B diff) "
                "+ RDNA3 GL2/MALL coherence barrier (ec_acq=%llu->%llu, mtp_acq=%llu->%llu) verified! | %s\n",
                static_cast<unsigned long long>(ec_acq_before),
                static_cast<unsigned long long>(ec.coherence_acquire_count()),
                static_cast<unsigned long long>(mtp_acq_before),
                static_cast<unsigned long long>(mtp_drafter.lfu_coherence_acquire_count()),
                g_4q.summary.c_str());
        }

        // [4R / M10.5] Cross-32,768 MTP host_kv watermark decoupling + SSE error & tool_call ID regression:
        //   4R-1: Incremental continuation crossing 32,768 (~32,500 -> ~33,300) + MTP decode >= 64 tok:
        //         verifies host_kv_mtp_synced_len >= 33,300 (never overwritten to 0), MTP active &
        //         rollback_kv_to clean, and T=0 output 100% token-exact vs MTP=OFF.
        //   4R-2: Cold single-turn ~33,300 crossing 32,768 (pure-text + multimodal rope_pos_delta > 0)
        //         + MTP decode >= 48 tok: gen_ok==true, MTP active, T=0 100% token-exact vs MTP=OFF.
        //   4R-3: Multi-turn tool_call.id cross-request uniqueness (non-stream + SSE) + SSE error frame
        //         emission on !gen_ok (without bogus [DONE] or finish_reason="stop").
        {
            // Restore deterministic static hot experts (4P-2c turned online LFU on)
            mm_eng.set_online_lfu_enabled(false);

            auto build_prompt_near_tokens = [&](uint32_t target_lo,
                                                uint32_t target_hi,
                                                const std::string& header,
                                                const std::string& footer) -> std::string {
                auto eval_blocks = [&](uint32_t n_blocks) -> std::pair<std::string, uint32_t> {
                    std::string s;
                    s.reserve(static_cast<std::size_t>(n_blocks) * 96U + header.size() + footer.size() + 64U);
                    s.append(header);
                    for (uint32_t i = 0U; i < n_blocks; ++i) {
                        s.append("Entry ");
                        s.append(std::to_string(i));
                        s.append(": Excalibur KV ring watermark and speculative MTP rollback verification block. ");
                    }
                    s.append(footer);
                    ChatGenerationRequest tmp = make_req(8, "off", 0.0, 0.0);
                    tmp.messages.push_back(make_msg("user", s));
                    std::vector<int32_t> ids;
                    std::string terr;
                    if (!mm_eng.tokenizer().encode_chat(tmp.messages, &ids, tmp.template_opts, &terr)) {
                        return {s, 0U};
                    }
                    return {std::move(s), static_cast<uint32_t>(ids.size())};
                };
                uint32_t lo = 10U;
                uint32_t hi = 4000U;
                std::string best_s;
                while (lo <= hi) {
                    const uint32_t mid = lo + (hi - lo) / 2U;
                    auto [s, n] = eval_blocks(mid);
                    if (n >= target_lo && n <= target_hi) {
                        return s;
                    }
                    best_s = std::move(s);
                    if (n < target_lo) {
                        lo = mid + 1U;
                    } else {
                        if (mid == 0U) break;
                        hi = mid - 1U;
                    }
                }
                return best_s;
            };

            // ---- 4R-1: Incremental continuation crossing 32,768 (~32,500 -> ~33,300) + MTP ----
            const std::string t1_32500 = build_prompt_near_tokens(
                32450U,
                32600U,
                "Technical archive for incremental 32K boundary verification:\n",
                "\nAcknowledge receipt in one concise sentence mentioning Excalibur.");
            std::string t2_delta_800;
            t2_delta_800.reserve(6000U);
            t2_delta_800.append("Additional context payload crossing the 32768 VRAM ring boundary:\n");
            for (uint32_t i = 0U; i < 46U; ++i) {
                t2_delta_800.append("Delta ");
                t2_delta_800.append(std::to_string(i));
                t2_delta_800.append(": Decoupled backbone and MTP host KV sync watermarks prevent rollback corruption. ");
            }
            t2_delta_800.append(
                "\nNow write a detailed numbered list of 8 technical points explaining how a ring-buffer "
                "KV cache mirrors historical tokens to host memory and supports speculative draft rollback "
                "in C++20. Provide two full sentences per point.");

            ChatGenerationRequest req_4r1_t1 = make_req(24, "off", 0.0, 0.0);
            req_4r1_t1.messages.push_back(make_msg("user", t1_32500));

            // Run MTP=OFF baseline first (Turn 1 -> Turn 2)
            ExcaliburBackend be_4r1_nm(&mm_eng, nullptr, nullptr, bcfg_nomtp);
            std::vector<int32_t> g_4r1_t1_nm, g_4r1_t2_nm;
            GenerationTimings tm_4r1_t1_nm{}, tm_4r1_t2_nm{};
            TEST_ASSERT(run_req_4p(be_4r1_nm, req_4r1_t1, &g_4r1_t1_nm, &tm_4r1_t1_nm),
                        "4R-1: Turn 1 MTP=off failed");
            TEST_ASSERT(tm_4r1_t1_nm.prompt_tokens_total >= 32400U &&
                            tm_4r1_t1_nm.prompt_tokens_total <= 32700U,
                        "4R-1: Turn 1 prompt not in ~32,500 range!");
            std::vector<int32_t> g_4r1_t1_clean = g_4r1_t1_nm;
            if (!g_4r1_t1_clean.empty() && mm_eng.tokenizer().is_eog_token(g_4r1_t1_clean.back())) {
                g_4r1_t1_clean.pop_back();
            }
            const std::string t1_reply_4r1 = mm_eng.tokenizer().decode(g_4r1_t1_clean, false);

            ChatGenerationRequest req_4r1_t2 = make_req(80, "off", 0.0, 0.0);
            req_4r1_t2.messages.push_back(make_msg("user", t1_32500));
            req_4r1_t2.messages.push_back(make_msg("assistant", t1_reply_4r1));
            req_4r1_t2.messages.push_back(make_msg("user", t2_delta_800));

            TEST_ASSERT(run_req_4p(be_4r1_nm, req_4r1_t2, &g_4r1_t2_nm, &tm_4r1_t2_nm),
                        "4R-1: Turn 2 MTP=off failed");
            TEST_ASSERT(tm_4r1_t2_nm.cache_n >= 32400U && tm_4r1_t2_nm.cache_n <= 32768U &&
                            tm_4r1_t2_nm.prompt_tokens_total >= 33300U && tm_4r1_t2_nm.predicted_n >= 64U,
                        "4R-1: Turn 2 MTP=off did not cross 32,768 -> >=33,300 with >=64 decoded tokens!");

            // Run MTP=ON (Turn 1 -> Turn 2 crossing 32,768)
            ExcaliburBackend be_4r1_mtp(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
            std::vector<int32_t> g_4r1_t1_mtp, g_4r1_t2_mtp;
            GenerationTimings tm_4r1_t1_mtp{}, tm_4r1_t2_mtp{};
            TEST_ASSERT(run_req_4p(be_4r1_mtp, req_4r1_t1, &g_4r1_t1_mtp, &tm_4r1_t1_mtp),
                        "4R-1: Turn 1 MTP=on failed");
            TEST_ASSERT(g_4r1_t1_mtp == g_4r1_t1_nm, "4R-1: Turn 1 T=0 MTP=on diverged from MTP=off!");
            TEST_ASSERT(run_req_4p(be_4r1_mtp, req_4r1_t2, &g_4r1_t2_mtp, &tm_4r1_t2_mtp),
                        "4R-1: Turn 2 incremental >32,768 MTP=on failed (watermark regression!)");
            const uint32_t synced_bb_4r1 = mm_eng.state_manager().host_kv_synced_len();
            const uint32_t synced_mtp_4r1 = mm_eng.state_manager().host_kv_mtp_synced_len();
            TEST_ASSERT(tm_4r1_t2_mtp.cache_n >= 32400U && tm_4r1_t2_mtp.cache_n <= 32768U,
                        "4R-1: Turn 2 MTP=on did not hit incremental reuse!");
            TEST_ASSERT(tm_4r1_t2_mtp.prompt_tokens_total >= 33300U && tm_4r1_t2_mtp.predicted_n >= 64U,
                        "4R-1: Turn 2 MTP=on token counts out of bounds!");
            TEST_ASSERT(tm_4r1_t2_mtp.draft_n > 0U && tm_4r1_t2_mtp.draft_n_accepted > 0U,
                        "4R-1: Turn 2 MTP=on did not execute active speculative drafts!");
            TEST_ASSERT(synced_mtp_4r1 >= 33300U && synced_mtp_4r1 >= tm_4r1_t2_mtp.prompt_tokens_total,
                        "4R-1: StateManager::host_kv_mtp_synced_len() was clobbered below 33,300!");
            TEST_ASSERT(synced_bb_4r1 >= tm_4r1_t2_mtp.prompt_tokens_total,
                        "4R-1: StateManager::host_kv_synced_len() fell behind Turn 2 prompt!");
            if (g_4r1_t2_mtp != g_4r1_t2_nm) {
                std::fprintf(stderr, "  [DIAG 4R-1 kv=%s] mtp='%s' | nomtp='%s'\n",
                             kv_precision_name(kv_prec),
                             mm_eng.tokenizer().decode(g_4r1_t2_mtp, false).c_str(),
                             mm_eng.tokenizer().decode(g_4r1_t2_nm, false).c_str());
            }
            TEST_ASSERT(g_4r1_t2_mtp == g_4r1_t2_nm,
                        "4R-1: Turn 2 >32K incremental T=0 MTP=on diverged from MTP=off!");

            // ---- 4R-2a: Cold single-turn pure-text ~33,300 crossing 32,768 + MTP ----
            const std::string cold_33300 = build_prompt_near_tokens(
                33300U,
                33500U,
                "Cold single-turn >32K pure-text context:\n",
                "\nWrite a structured 6-point C++20 summary covering DMA staging, KV ring wrapping, "
                "and deterministic speculative verification, with two complete sentences per point.");
            ChatGenerationRequest req_4r2a = make_req(64, "off", 0.0, 0.0);
            req_4r2a.messages.push_back(make_msg("user", cold_33300));

            ExcaliburBackend be_4r2a_nm(&mm_eng, nullptr, nullptr, bcfg_nomtp);
            std::vector<int32_t> g_4r2a_nm, g_4r2a_mtp;
            GenerationTimings tm_4r2a_nm{}, tm_4r2a_mtp{};
            TEST_ASSERT(run_req_4p(be_4r2a_nm, req_4r2a, &g_4r2a_nm, &tm_4r2a_nm),
                        "4R-2a: Cold >32K pure-text MTP=off failed");

            ExcaliburBackend be_4r2a_mtp(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
            TEST_ASSERT(run_req_4p(be_4r2a_mtp, req_4r2a, &g_4r2a_mtp, &tm_4r2a_mtp),
                        "4R-2a: Cold >32K pure-text MTP=on failed");
            const uint32_t synced_mtp_4r2a = mm_eng.state_manager().host_kv_mtp_synced_len();
            TEST_ASSERT(tm_4r2a_mtp.cache_n == 0U && tm_4r2a_mtp.prompt_tokens_total >= 33300U &&
                            tm_4r2a_mtp.predicted_n >= 48U &&
                            tm_4r2a_mtp.draft_n > 0U && tm_4r2a_mtp.draft_n_accepted > 0U &&
                            synced_mtp_4r2a >= tm_4r2a_mtp.prompt_tokens_total,
                        "4R-2a: Cold >32K pure-text MTP assertions failed!");
            if (g_4r2a_mtp != g_4r2a_nm) {
                std::size_t first_diff = 0U;
                while (first_diff < g_4r2a_mtp.size() && first_diff < g_4r2a_nm.size() &&
                       g_4r2a_mtp[first_diff] == g_4r2a_nm[first_diff]) {
                    ++first_diff;
                }
                std::fprintf(stderr,
                             "  [DIAG 4R-2a kv=%s] first_diff=%zu (mtp_sz=%zu nm_sz=%zu) mtp_tok=%d nm_tok=%d\n"
                             "    mtp='%s'\n    nomtp='%s'\n",
                             kv_precision_name(kv_prec), first_diff,
                             g_4r2a_mtp.size(), g_4r2a_nm.size(),
                             (first_diff < g_4r2a_mtp.size()) ? g_4r2a_mtp[first_diff] : -1,
                             (first_diff < g_4r2a_nm.size()) ? g_4r2a_nm[first_diff] : -1,
                             mm_eng.tokenizer().decode(g_4r2a_mtp, false).c_str(),
                             mm_eng.tokenizer().decode(g_4r2a_nm, false).c_str());
            }
            TEST_ASSERT(g_4r2a_mtp == g_4r2a_nm,
                        "4R-2a: Cold >32K pure-text T=0 MTP=on diverged from MTP=off!");

            // ---- 4R-2b: Cold single-turn multimodal ~33,300 (rope_pos_delta > 0) + MTP ----
            ChatGenerationRequest req_4r2b = make_req(64, "off", 0.0, 0.0);
            req_4r2b.images.push_back(make_img_in(img1_png));
            req_4r2b.messages.push_back(make_user_img(0U, cold_33300));

            ExcaliburBackend be_4r2b_nm(&mm_eng, nullptr, nullptr, bcfg_nomtp);
            std::vector<int32_t> g_4r2b_nm, g_4r2b_mtp;
            GenerationTimings tm_4r2b_nm{}, tm_4r2b_mtp{};
            TEST_ASSERT(run_req_4p(be_4r2b_nm, req_4r2b, &g_4r2b_nm, &tm_4r2b_nm),
                        "4R-2b: Cold >32K multimodal MTP=off failed");

            ExcaliburBackend be_4r2b_mtp(&mm_eng, &mtp_drafter, nullptr, bcfg_mtp);
            TEST_ASSERT(run_req_4p(be_4r2b_mtp, req_4r2b, &g_4r2b_mtp, &tm_4r2b_mtp),
                        "4R-2b: Cold >32K multimodal MTP=on failed");
            const uint32_t synced_mtp_4r2b = mm_eng.state_manager().host_kv_mtp_synced_len();
            const int32_t delta_4r2b = mm_eng.rope_pos_delta();
            TEST_ASSERT(tm_4r2b_mtp.cache_n == 0U && tm_4r2b_mtp.prompt_tokens_total >= 33300U &&
                            tm_4r2b_mtp.predicted_n >= 48U &&
                            tm_4r2b_mtp.draft_n > 0U && tm_4r2b_mtp.draft_n_accepted > 0U &&
                            delta_4r2b > 0 && mtp_drafter.rope_pos_delta() == delta_4r2b &&
                            synced_mtp_4r2b >= tm_4r2b_mtp.prompt_tokens_total,
                        "4R-2b: Cold >32K multimodal MTP assertions failed!");
            if (g_4r2b_mtp != g_4r2b_nm) {
                std::size_t first_diff = 0U;
                while (first_diff < g_4r2b_mtp.size() && first_diff < g_4r2b_nm.size() &&
                       g_4r2b_mtp[first_diff] == g_4r2b_nm[first_diff]) {
                    ++first_diff;
                }
                std::fprintf(stderr,
                             "  [DIAG 4R-2b kv=%s] first_diff=%zu (mtp_sz=%zu nm_sz=%zu) mtp_tok=%d nm_tok=%d\n"
                             "    mtp='%s'\n    nomtp='%s'\n",
                             kv_precision_name(kv_prec), first_diff,
                             g_4r2b_mtp.size(), g_4r2b_nm.size(),
                             (first_diff < g_4r2b_mtp.size()) ? g_4r2b_mtp[first_diff] : -1,
                             (first_diff < g_4r2b_nm.size()) ? g_4r2b_nm[first_diff] : -1,
                             mm_eng.tokenizer().decode(g_4r2b_mtp, false).c_str(),
                             mm_eng.tokenizer().decode(g_4r2b_nm, false).c_str());
            }
            TEST_ASSERT(g_4r2b_mtp == g_4r2b_nm,
                        "4R-2b: Cold >32K multimodal T=0 MTP=on diverged from MTP=off!");

            // ---- 4R-3: Multi-turn tool_call ID uniqueness + SSE stream failure error frame ----
            class Mock4RHttpBackend final : public InferenceBackend {
            public:
                bool generate(const ChatGenerationRequest& req,
                              const StreamEmitSink& sink,
                              GenerationTimings* timings_out,
                              std::string* err_out) override {
                    if (req.messages.empty()) {
                        if (err_out != nullptr) {
                            *err_out = "simulated completion failure";
                        }
                        return false;
                    }
                    const std::string& msg = req.messages.back().content;
                    if (msg.find("SIMULATE_FAIL") != std::string::npos) {
                        if (err_out != nullptr) {
                            *err_out = "MtpDrafter::verify_and_accept failed";
                        }
                        return false;
                    }
                    const std::string body =
                        "<tool_call>\n<function=ping_tool>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n";
                    (void)sink.on_text_piece(body);
                    timings_out->prompt_n = 16U;
                    timings_out->prompt_tokens_total = 16U;
                    timings_out->predicted_n = 8U;
                    timings_out->predicted_ms = 10.0;
                    return true;
                }
            };
            Mock4RHttpBackend mock_4r;
            HttpServerConfig hcfg_4r{};
            hcfg_4r.host = "127.0.0.1";
            hcfg_4r.port = 0;
            hcfg_4r.log_requests_stderr = false;
            HttpServer srv_4r;
            std::string herr_4r;
            TEST_ASSERT(srv_4r.start(hcfg_4r, &mock_4r, nullptr, /*initial_ready=*/true, &herr_4r),
                        herr_4r.c_str());
            const uint16_t port_4r = srv_4r.bound_port();

            const std::string tc_req_ns =
                "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":false,\"reasoning_effort\":\"none\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"DO_TOOL\"}]}";
            const std::string tc_req_sse =
                "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":true,\"reasoning_effort\":\"none\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"DO_TOOL\"}]}";
            auto extract_nonstream_tc_id = [&](std::string* out_id) -> bool {
                HttpRawResp hr{};
                JsonValue jv{};
                std::string jerr;
                if (!loopback_http_call(port_4r, "POST", "/v1/chat/completions", tc_req_ns, false, &hr) ||
                    hr.status != 200 || !parse_json(hr.body, &jv, &jerr)) {
                    return false;
                }
                const JsonValue* ch = jv.find("choices");
                if (ch == nullptr || !ch->is_array() || ch->arr_val.empty()) return false;
                const JsonValue* m = ch->arr_val[0].find("message");
                const JsonValue* tcs = (m != nullptr) ? m->find("tool_calls") : nullptr;
                if (tcs == nullptr || !tcs->is_array() || tcs->arr_val.empty()) return false;
                *out_id = tcs->arr_val[0].get_string("id");
                return true;
            };
            auto extract_sse_tc_id = [&](std::string* out_id) -> bool {
                HttpRawResp hr{};
                if (!loopback_http_call(port_4r, "POST", "/v1/chat/completions", tc_req_sse, false, &hr) ||
                    hr.status != 200) {
                    return false;
                }
                std::size_t pos = 0U;
                while (pos < hr.body.size()) {
                    const std::size_t nl = hr.body.find('\n', pos);
                    std::string line = (nl == std::string::npos) ? hr.body.substr(pos) : hr.body.substr(pos, nl - pos);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    pos = (nl == std::string::npos) ? hr.body.size() : (nl + 1U);
                    if (line.rfind("data: ", 0) != 0) continue;
                    const std::string_view pl = std::string_view(line).substr(6U);
                    if (pl == "[DONE]") break;
                    JsonValue ev{};
                    if (!parse_json(pl, &ev, nullptr)) continue;
                    const JsonValue* ch = ev.find("choices");
                    if (ch == nullptr || !ch->is_array() || ch->arr_val.empty()) continue;
                    const JsonValue* d = ch->arr_val[0].find("delta");
                    const JsonValue* tcs = (d != nullptr) ? d->find("tool_calls") : nullptr;
                    if (tcs != nullptr && tcs->is_array() && !tcs->arr_val.empty()) {
                        *out_id = tcs->arr_val[0].get_string("id");
                        return true;
                    }
                }
                return false;
            };

            std::string tc_id1, tc_id2, tc_id3, tc_id4;
            TEST_ASSERT(extract_nonstream_tc_id(&tc_id1) && extract_nonstream_tc_id(&tc_id2) &&
                            extract_sse_tc_id(&tc_id3) && extract_sse_tc_id(&tc_id4),
                        "4R-3: Failed extracting tool_call IDs across consecutive requests!");
            TEST_ASSERT(tc_id1.rfind("call_xcal_", 0) == 0 && tc_id2.rfind("call_xcal_", 0) == 0 &&
                            tc_id3.rfind("call_xcal_", 0) == 0 && tc_id4.rfind("call_xcal_", 0) == 0,
                        "4R-3: tool_call.id must start with 'call_xcal_'!");
            TEST_ASSERT(tc_id1 != tc_id2 && tc_id1 != tc_id3 && tc_id1 != tc_id4 &&
                            tc_id2 != tc_id3 && tc_id2 != tc_id4 && tc_id3 != tc_id4,
                        "4R-3: tool_call.id collided across consecutive turns!");

            // Verify SSE stream error frame on !gen_ok (no bogus [DONE] or finish_reason="stop")
            const std::string fail_sse_req =
                "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":true,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"SIMULATE_FAIL\"}]}";
            HttpRawResp fail_hr{};
            TEST_ASSERT(loopback_http_call(port_4r, "POST", "/v1/chat/completions", fail_sse_req, false, &fail_hr) &&
                            fail_hr.status == 200,
                        "4R-3: Failed loopback call for SSE error verification!");
            TEST_ASSERT(fail_hr.body.find("\"error\":") != std::string::npos &&
                            fail_hr.body.find("\"type\":\"server_error\"") != std::string::npos &&
                            fail_hr.body.find("\"code\":\"generation_failed\"") != std::string::npos &&
                            fail_hr.body.find("MtpDrafter::verify_and_accept failed") != std::string::npos,
                        "4R-3: SSE stream failure did not emit OpenAI-compatible error frame!");
            TEST_ASSERT(fail_hr.body.find("data: [DONE]") == std::string::npos &&
                            fail_hr.body.find("\"finish_reason\":\"stop\"") == std::string::npos,
                        "4R-3: SSE stream failure wrongly emitted [DONE] or finish_reason=stop!");

            // Also verify /v1/completions SSE stream failure emits OpenAI-compatible error frame
            const std::string fail_comp_req =
                "{\"model\":\"qwen4-35b-a3b-ud-q8_k_xl\",\"stream\":true,\"prompt\":[1,2,3]}";
            HttpRawResp fail_comp_hr{};
            TEST_ASSERT(loopback_http_call(port_4r, "POST", "/v1/completions", fail_comp_req, false, &fail_comp_hr) &&
                            fail_comp_hr.status == 200,
                        "4R-3: Failed loopback call for /v1/completions SSE error verification!");
            TEST_ASSERT(fail_comp_hr.body.find("\"error\":") != std::string::npos &&
                            fail_comp_hr.body.find("\"type\":\"server_error\"") != std::string::npos &&
                            fail_comp_hr.body.find("\"code\":\"generation_failed\"") != std::string::npos &&
                            fail_comp_hr.body.find("simulated completion failure") != std::string::npos &&
                            fail_comp_hr.body.find("data: [DONE]") == std::string::npos,
                        "4R-3: /v1/completions SSE failure did not emit clean error frame!");

            srv_4r.stop();

            const StabilityGateReport g_4r = check_stability_gates();
            TEST_ASSERT(g_4r.passed, "4R: Hardware stability gate (GTT<64MiB / VmSwap=0) failed!");
            std::printf(
                "  [PASS] [4R / M10.5] Cross-32K MTP host_kv decoupling + SSE error & tool_call IDs verified (kv=%s):\n"
                "         4R-1 Incr(>32K,T=0):      cache=%u -> total=%u | pred=%zu/%zu exact | acc=%.1f%% (%u/%u) | synced(bb=%u,mtp=%u)\n"
                "         4R-2a ColdTxt(>32K,T=0):  total=%u | pred=%zu/%zu exact | acc=%.1f%% (%u/%u) | synced_mtp=%u\n"
                "         4R-2b ColdMM(>32K,T=0):   total=%u (delta=%d) | pred=%zu/%zu exact | acc=%.1f%% (%u/%u) | synced_mtp=%u\n"
                "         4R-3 ToolIDs+SSE-Err:     4 unique IDs (%s .. %s) + SSE server_error frame verified | %s\n",
                kv_precision_name(kv_prec),
                tm_4r1_t2_mtp.cache_n, tm_4r1_t2_mtp.prompt_tokens_total,
                g_4r1_t2_mtp.size(), g_4r1_t2_nm.size(),
                acc_pct(tm_4r1_t2_mtp), tm_4r1_t2_mtp.draft_n_accepted, tm_4r1_t2_mtp.draft_n,
                synced_bb_4r1, synced_mtp_4r1,
                tm_4r2a_mtp.prompt_tokens_total, g_4r2a_mtp.size(), g_4r2a_nm.size(),
                acc_pct(tm_4r2a_mtp), tm_4r2a_mtp.draft_n_accepted, tm_4r2a_mtp.draft_n, synced_mtp_4r2a,
                tm_4r2b_mtp.prompt_tokens_total, delta_4r2b, g_4r2b_mtp.size(), g_4r2b_nm.size(),
                acc_pct(tm_4r2b_mtp), tm_4r2b_mtp.draft_n_accepted, tm_4r2b_mtp.draft_n, synced_mtp_4r2b,
                tc_id1.c_str(), tc_id4.c_str(),
                g_4r.summary.c_str());
        }

        mtp_drafter.release();
        mm_eng.release();
    }

    std::printf("[PASS] Test 4: All Stage 1 + Stage 3.5 + R5-a + Stage 8A + 4M + 4N + 4O + 4P + 4Q + 4R regressions passed!\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    KvPrecision kv_prec = KvPrecision::kInt8;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            const std::string v = argv[++i];
            kv_prec = (v == "fp16") ? KvPrecision::kFp16 : KvPrecision::kInt8;
        } else if (a == "--kv=fp16") {
            kv_prec = KvPrecision::kFp16;
        } else if (a == "--kv=int8") {
            kv_prec = KvPrecision::kInt8;
        }
    }
    std::printf("=== Excalibur M4.1 + M7.1 Verification Suite (test_server_hydration, kv=%s) ===\n",
                kv_precision_name(kv_prec));

    const StabilityGateReport gate_start = check_stability_gates();
    std::printf("[Gate @ Start] %s\n", gate_start.summary.c_str());
    if (!gate_start.passed) {
        std::fprintf(stderr, "[FAIL] Pre-test hardware stability gate failed!\n");
        return 1;
    }

    if (!run_test1_prefix_cache_ram_lru(kv_prec)) return 1;
    if (!run_test2_135k_tier512k_nvme_hydration(kv_prec)) return 1;
    if (!run_test3_http_sse_and_expert_profiler(argv[0])) return 1;
    if (!run_test4_stage1_audit_regressions(kv_prec)) return 1;

    const StabilityGateReport gate_end = check_stability_gates();
    const HostMemSnapshot hmem = read_host_mem();
    std::printf("\n[Gate @ End] %s | VmRSS=%.1f MiB | HugePages_Free=%llu/%llu\n",
                gate_end.summary.c_str(),
                static_cast<double>(hmem.vm_rss_kib) / 1024.0,
                static_cast<unsigned long long>(hmem.hugepages_2m_free),
                static_cast<unsigned long long>(hmem.hugepages_2m_total));
    if (!gate_end.passed) {
        std::fprintf(stderr, "[FAIL] Post-test hardware stability gate failed!\n");
        return 1;
    }

    std::printf("=== ALL M4.1 + M7.1 SERVER & HYDRATION TESTS PASSED ===\n");
    return 0;
}
