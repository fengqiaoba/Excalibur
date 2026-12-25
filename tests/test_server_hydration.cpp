#include <arpa/inet.h>
#include <hip/hip_runtime_api.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "xcal/http_server.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/prefix_cache.hpp"
#include "xcal/state_manager.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/tokenizer.hpp"

namespace {

using namespace xcal;

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            return false;                                                                \
        }                                                                                \
    } while (0)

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
        "/data/Excalibur/logs/tmp_hydration_test_" + std::to_string(::getpid());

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

    // Optionally attach real Qwen4 Tokenizer if /data/Excalibur/packs/qwen4-35b-a3b-q8 exists
    PackLoader pack;
    Tokenizer tok;
    const Tokenizer* tok_ptr = nullptr;
    if (pack.open("/data/Excalibur/packs/qwen4-35b-a3b-q8", false, nullptr) &&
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
