#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "tools/ref_prompts.hpp"
#include "xcal/config.hpp"
#include "xcal/engine.hpp"
#include "xcal/mtp_drafter.hpp"
#include "xcal/telemetry.hpp"

using namespace xcal;

namespace {

bool load_npy_raw(const std::string& path, std::vector<uint8_t>* payload, std::string* hdr_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint8_t magic[10]{};
    ifs.read(reinterpret_cast<char*>(magic), 10);
    if (ifs.gcount() != 10 || magic[0] != 0x93 || std::memcmp(magic + 1, "NUMPY", 5) != 0) {
        return false;
    }
    uint32_t hlen = 0;
    if (magic[6] == 1) {
        hlen = static_cast<uint32_t>(magic[8]) | (static_cast<uint32_t>(magic[9]) << 8);
    } else if (magic[6] == 2) {
        uint8_t ex[2]{};
        ifs.read(reinterpret_cast<char*>(ex), 2);
        hlen = static_cast<uint32_t>(magic[8]) | (static_cast<uint32_t>(magic[9]) << 8) |
               (static_cast<uint32_t>(ex[0]) << 16) | (static_cast<uint32_t>(ex[1]) << 24);
    } else {
        return false;
    }
    hdr_out->assign(hlen, '\0');
    ifs.read(hdr_out->data(), hlen);
    if (static_cast<uint32_t>(ifs.gcount()) != hlen) return false;
    const auto cur = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    const auto end = ifs.tellg();
    const std::size_t rem = static_cast<std::size_t>(end - cur);
    ifs.seekg(cur);
    payload->resize(rem);
    ifs.read(reinterpret_cast<char*>(payload->data()), static_cast<std::streamsize>(rem));
    return static_cast<std::size_t>(ifs.gcount()) == rem;
}

template <typename T>
std::vector<T> must_load_npy(const std::string& path, const char* descr) {
    std::vector<uint8_t> raw;
    std::string hdr;
    if (!load_npy_raw(path, &raw, &hdr) || hdr.find(descr) == std::string::npos ||
        (raw.size() % sizeof(T)) != 0) {
        std::fprintf(stderr, "FATAL: failed to load %s (%s)\n", path.c_str(), descr);
        std::exit(1);
    }
    std::vector<T> out(raw.size() / sizeof(T));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

struct MemSnap {
    double vram_used_mib = 0.0;
    double vram_free_hip_mib = 0.0;
    double vram_total_hip_mib = 0.0;
    double gtt_used_mib = 0.0;
    uint64_t vm_swap_kb = 0;
    double vm_rss_mib = 0.0;
    uint64_t huge_free = 0;
};

uint64_t read_u64_file(const char* path) {
    std::ifstream ifs(path);
    uint64_t v = 0;
    if (ifs) ifs >> v;
    return v;
}

MemSnap capture_mem() {
    MemSnap s{};
    std::size_t free_b = 0, tot_b = 0;
    if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) {
        s.vram_free_hip_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
        s.vram_total_hip_mib = static_cast<double>(tot_b) / (1024.0 * 1024.0);
    }
    s.vram_used_mib = static_cast<double>(read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used")) / (1024.0 * 1024.0);
    s.gtt_used_mib = static_cast<double>(read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used")) / (1024.0 * 1024.0);
    {
        std::ifstream ifs("/proc/self/status");
        std::string key;
        while (ifs >> key) {
            if (key == "VmSwap:") { ifs >> s.vm_swap_kb; }
            else if (key == "VmRSS:") { uint64_t kb = 0; ifs >> kb; s.vm_rss_mib = static_cast<double>(kb) / 1024.0; }
            else { std::string rest; std::getline(ifs, rest); }
        }
    }
    {
        std::ifstream ifs("/proc/meminfo");
        std::string key;
        while (ifs >> key) {
            if (key == "HugePages_Free:") { ifs >> s.huge_free; break; }
            std::string rest;
            std::getline(ifs, rest);
        }
    }
    return s;
}

void log_mem(const char* tag, const MemSnap& s, double* peak_gtt, double* min_free_vram) {
    if (peak_gtt && s.gtt_used_mib > *peak_gtt) *peak_gtt = s.gtt_used_mib;
    if (min_free_vram && s.vram_free_hip_mib < *min_free_vram) *min_free_vram = s.vram_free_hip_mib;
    std::printf("[MEM %-18s] VRAM_used=%8.2f MiB  HIP_free=%7.2f/%7.2f MiB  GTT=%6.2f MiB  RSS=%8.1f MiB  VmSwap=%llu kB  HP_free=%llu\n",
                tag, s.vram_used_mib, s.vram_free_hip_mib, s.vram_total_hip_mib,
                s.gtt_used_mib, s.vm_rss_mib,
                static_cast<unsigned long long>(s.vm_swap_kb),
                static_cast<unsigned long long>(s.huge_free));
    std::fflush(stdout);
}

int32_t d2h_argmax_last(const float* d_logits_row, hipStream_t stream, std::vector<float>* tmp) {
    tmp->resize(kVocabSize);
    if (hipMemcpyAsync(tmp->data(), d_logits_row, kVocabSize * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "FATAL: logits D2H failed\n");
        std::exit(2);
    }
    int32_t best = 0;
    float best_v = (*tmp)[0];
    for (uint32_t v = 1; v < kVocabSize; ++v) {
        if ((*tmp)[v] > best_v) {
            best_v = (*tmp)[v];
            best = static_cast<int32_t>(v);
        }
    }
    return best;
}

std::vector<uint8_t> d2h_bytes(const void* d_ptr, std::size_t nbytes, hipStream_t stream) {
    std::vector<uint8_t> out(nbytes);
    if (nbytes > 0) {
        if (hipMemcpyAsync(out.data(), d_ptr, nbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            std::fprintf(stderr, "FATAL: state D2H failed\n");
            std::exit(2);
        }
    }
    return out;
}

bool init_lean_mtp(Engine& engine, MtpDrafter& mtp, uint32_t max_seq, uint32_t vram_win,
                   uint32_t gpu_slots, float min_p, bool suffix_copy, std::string* err) {
    QsaLayerWeightsGpu ext_qsa{};
    MtpNextnWeightsGpu ext_nextn{};
    if (!engine.mtp_blk40_dense_views(&ext_qsa, &ext_nextn)) {
        if (err) *err = "Engine::mtp_blk40_dense_views failed";
        return false;
    }
    QsaKvCacheView& kv40 = engine.qsa_kv_view_by_slot(kNumBackboneQsaLayers);
    MtpDrafterConfig mcfg{};
    mcfg.max_seq_len = max_seq;
    mcfg.vram_kv_window = vram_win;
    mcfg.max_batch_tokens = 8;
    mcfg.max_draft_steps = kMaxDraftSteps;
    mcfg.num_gpu_expert_slots = gpu_slots;
    mcfg.stage_cpu_experts_thp = true;
    mcfg.use_draft_vocab_65k = true;
    mcfg.draft_min_p_threshold = min_p;
    mcfg.enable_suffix_copy = suffix_copy;
    return mtp.init(engine.pack(), engine.host_embd(), &engine.cpu_pool(), mcfg,
                    &engine.state_manager(), &engine.output_lm_head_q8(),
                    engine.device_draft_vocab_65k(), err,
                    &ext_qsa, &ext_nextn,
                    kv40.d_idx_k_raw, kv40.d_idx_pos_4d, kv40.idx_raw_cap);
}

bool run_baseline_t1(Engine& engine, const std::vector<int32_t>& prompt, uint32_t gen_n,
                     std::vector<int32_t>* out_toks, double* out_ms, bool allow_lfu,
                     std::vector<float>* logits_tmp) {
    if (!engine.reset_session()) return false;
    DecodeOutputs dout{};
    std::string err;
    if (!engine.prefill_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), &dout, nullptr, &err)) {
        std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return false;
    }
    out_toks->clear();
    out_toks->reserve(gen_n);
    hipStream_t s = engine.compute_stream();
    int32_t next_tok = d2h_argmax_last(dout.d_logits, s, logits_tmp);
    out_toks->push_back(next_tok);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 1; step < gen_n; ++step) {
        if (!engine.forward_decode_tokens(&next_tok, 1U, &dout, false,
                                          HcPrecisionMode::kAutoLlamaCpp, &err, allow_lfu)) {
            std::fprintf(stderr, "decode T=1 failed: %s\n", err.c_str());
            return false;
        }
        if (dout.d_greedy_tokens != nullptr) {
            if (hipMemcpyAsync(&next_tok, dout.d_greedy_tokens, sizeof(int32_t),
                               hipMemcpyDeviceToHost, s) != hipSuccess ||
                hipStreamSynchronize(s) != hipSuccess) return false;
        } else {
            next_tok = d2h_argmax_last(dout.d_logits, s, logits_tmp);
        }
        out_toks->push_back(next_tok);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

struct MtpRunStats {
    uint64_t steps = 0;
    uint64_t drafts_sub = 0;
    uint64_t drafts_acc = 0;
    uint64_t emitted = 0;
    uint64_t suffix_steps = 0;
    double decode_ms = 0.0;
    double draft_ms = 0.0;
    double verify_eng_ms = 0.0;
    double accept_ms = 0.0;
    double rb_anchor_ms = 0.0;
};

bool run_mtp_greedy(Engine& engine, MtpDrafter& mtp, const std::vector<int32_t>& prompt,
                    uint32_t gen_n, float min_p, bool suffix_copy, bool allow_lfu,
                    std::vector<int32_t>* out_toks, MtpRunStats* stats,
                    std::vector<float>* logits_tmp) {
    (void)min_p;
    if (!engine.reset_session() || !mtp.reset(engine.compute_stream())) return false;
    hipStream_t s = engine.compute_stream();
    const uint32_t pn = static_cast<uint32_t>(prompt.size());
    std::vector<float> h_all_nextn(static_cast<std::size_t>(pn) * kHcTotalWidth, 0.0f);
    DecodeOutputs dout{};
    std::string err;
    if (!engine.prefill_tokens(prompt.data(), pn, &dout, h_all_nextn.data(), &err)) {
        std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return false;
    }
    if (!mtp.prefill_kv(prompt.data(), h_all_nextn.data(), false, pn, s)) {
        std::fprintf(stderr, "mtp.prefill_kv failed\n");
        return false;
    }
    out_toks->clear();
    out_toks->reserve(gen_n);
    std::array<float, kHcTotalWidth> h_anchor{};
    std::memcpy(h_anchor.data(), h_all_nextn.data() + static_cast<std::size_t>(pn - 1U) * kHcTotalWidth,
                kHcTotalWidth * sizeof(float));
    int32_t anchor_tok = d2h_argmax_last(dout.d_logits, s, logits_tmp);
    uint32_t anchor_pos = pn;
    out_toks->push_back(anchor_tok);

    MtpSamplingParams msp{};
    msp.temperature = 0.0f;
    std::vector<int32_t> batch;
    batch.reserve(kMaxDraftSteps + 1U);
    (void)suffix_copy;

    const auto t0 = std::chrono::steady_clock::now();
    while (out_toks->size() < gen_n) {
        const uint32_t rem = gen_n - static_cast<uint32_t>(out_toks->size());
        const uint32_t eff_steps = std::min<uint32_t>(kMaxDraftSteps, rem - 1U);
        if (eff_steps == 0U) {
            DecodeOutputs vout{};
            if (!engine.forward_decode_tokens(&anchor_tok, 1U, &vout, false,
                                              HcPrecisionMode::kAutoLlamaCpp, &err, allow_lfu)) {
                return false;
            }
            const int32_t tok = d2h_argmax_last(vout.d_logits, s, logits_tmp);
            out_toks->push_back(tok);
            if (stats) { ++stats->steps; ++stats->emitted; }
            break;
        }
        const auto ts0 = std::chrono::steady_clock::now();
        MtpDraftProposal prop{};
        if (!mtp.draft(anchor_tok, anchor_pos, h_anchor.data(), false, &prop, msp, eff_steps, s)) {
            std::fprintf(stderr, "mtp.draft failed at pos=%u\n", anchor_pos);
            return false;
        }
        const auto ts1 = std::chrono::steady_clock::now();
        batch.clear();
        batch.push_back(anchor_tok);
        for (uint32_t i = 0; i < prop.num_drafts; ++i) batch.push_back(prop.tokens[i]);
        const uint32_t w = static_cast<uint32_t>(batch.size());
        DecodeOutputs vout{};
        if (!engine.forward_decode_tokens(batch.data(), w, &vout, /*defer_gdn_commit=*/(w > 1U),
                                          HcPrecisionMode::kAutoLlamaCpp, &err, allow_lfu)) {
            std::fprintf(stderr, "verify forward failed at pos=%u w=%u: %s\n", anchor_pos, w, err.c_str());
            return false;
        }
        const auto ts2 = std::chrono::steady_clock::now();
        MtpVerifyResult vres{};
        if (!mtp.verify_and_accept(anchor_tok, anchor_pos, h_anchor.data(), false, prop,
                                   vout.d_logits, true, vout.d_h_nextn, true, msp, &vres, nullptr, s)) {
            std::fprintf(stderr, "verify_and_accept failed\n");
            return false;
        }
        const auto ts3 = std::chrono::steady_clock::now();
        const uint32_t confirmed_pos = anchor_pos + 1U + vres.num_drafts_accepted;
        if (vres.num_rejected > 0U) {
            if (!engine.rollback_to(confirmed_pos)) {
                std::fprintf(stderr, "rollback_to(%u) failed\n", confirmed_pos);
                return false;
            }
        } else if (w > 1U) {
            if (!engine.commit_pending_state()) {
                std::fprintf(stderr, "commit_pending_state failed\n");
                return false;
            }
        }
        if (hipMemcpyAsync(h_anchor.data(),
                           vout.d_h_nextn + static_cast<std::size_t>(vres.num_drafts_accepted) * kHcTotalWidth,
                           kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            return false;
        }
        const auto ts4 = std::chrono::steady_clock::now();
        if (stats) {
            stats->draft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            stats->verify_eng_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
            stats->accept_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
            stats->rb_anchor_ms += std::chrono::duration<double, std::milli>(ts4 - ts3).count();
        }
        for (uint32_t i = 0; i < vres.num_emitted && out_toks->size() < gen_n; ++i) {
            out_toks->push_back(vres.emitted_tokens[i]);
        }
        if (stats) {
            ++stats->steps;
            stats->drafts_sub += vres.num_drafts_submitted;
            stats->drafts_acc += vres.num_drafts_accepted;
            stats->emitted += vres.num_emitted;
            if (prop.used_suffix_copy) ++stats->suffix_steps;
        }
        anchor_tok = vres.bonus_token;
        anchor_pos = confirmed_pos;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (stats) stats->decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool run_rollback_1000(Engine& engine, MtpDrafter& mtp, const std::vector<int32_t>& prompt,
                       uint32_t n_steps, std::string* err_out) {
    hipStream_t s = engine.compute_stream();
    const uint32_t pn = static_cast<uint32_t>(prompt.size());
    std::vector<int32_t> stream_toks(n_steps);
    for (uint32_t i = 0; i < n_steps; ++i) {
        if (i % 37U == 11U) stream_toks[i] = static_cast<int32_t>(kPleEosTokenId);
        else stream_toks[i] = 1000 + static_cast<int32_t>((i * 73U) % 5000U);
    }

    auto capture_all_state = [&](std::vector<std::vector<uint8_t>>* gdn_s,
                                 std::vector<std::vector<uint8_t>>* gdn_conv,
                                 std::vector<uint8_t>* ple_conv,
                                 std::vector<std::vector<uint8_t>>* qsa_k,
                                 std::vector<std::vector<uint8_t>>* qsa_v,
                                 std::vector<std::vector<uint8_t>>* qsa_pool,
                                 std::vector<std::vector<uint8_t>>* qsa_raw,
                                 std::vector<float>* rnorm) {
        (void)hipStreamSynchronize(s);
        gdn_s->resize(kNumGdnLayers);
        gdn_conv->resize(kNumGdnLayers);
        for (uint32_t g = 0; g < kNumGdnLayers; ++g) {
            const auto& gs = engine.gdn_state_by_slot(g);
            (*gdn_s)[g] = d2h_bytes(gs.d_state_s, GdnLayerStateGpu::kStateFloats * sizeof(float), s);
            const float* cslot = gs.d_conv_banks[gs.conv_bank] +
                                 static_cast<std::size_t>(gs.conv_read_slot) * kGdnConvHistory * kGdnConvChannels;
            (*gdn_conv)[g] = d2h_bytes(cslot, kGdnConvHistory * kGdnConvChannels * sizeof(float), s);
        }
        const auto& ps = engine.ple_state_view();
        const float* pslot = ps.d_conv_banks[ps.conv_bank] +
                             static_cast<std::size_t>(ps.conv_read_slot) * kPleConvHistory * kHcTotalWidth;
        *ple_conv = d2h_bytes(pslot, kPleConvHistory * kHcTotalWidth * sizeof(float), s);

        const uint32_t nq = engine.state_manager().num_qsa_layers();
        const uint32_t seq = engine.state_manager().seq_len();
        const uint32_t pools = seq / kIndexerPoolStride;
        qsa_k->resize(nq); qsa_v->resize(nq); qsa_pool->resize(nq); qsa_raw->resize(nq);
        for (uint32_t q = 0; q < nq; ++q) {
            const auto& kv = engine.qsa_kv_view_by_slot(q);
            const std::size_t kv_rows = std::min<uint32_t>(seq, kv.vram_kv_cap);
            const std::size_t cell_b = kv_cell_bytes(kv.kv_precision);
            (*qsa_k)[q] = d2h_bytes(kv.d_k_cache, kv_rows * cell_b, s);
            (*qsa_v)[q] = d2h_bytes(kv.d_v_cache, kv_rows * cell_b, s);
            (*qsa_pool)[q] = d2h_bytes(kv.d_idx_k_pool, static_cast<std::size_t>(pools) * kIndexerDim * sizeof(fp16_t), s);
            (*qsa_raw)[q] = d2h_bytes(kv.d_idx_k_raw, static_cast<std::size_t>(kv.idx_raw_cap) * kIndexerDim * sizeof(fp16_t), s);
        }
        rnorm->resize(kHiddenDim);
        // captured separately from DecodeOutputs
    };

    // Arm A: Clean T=1
    if (!engine.reset_session()) return false;
    DecodeOutputs dout{};
    if (!engine.prefill_tokens(prompt.data(), pn, &dout, nullptr, err_out)) return false;
    for (uint32_t i = 0; i < n_steps; ++i) {
        if (!engine.forward_decode_tokens(&stream_toks[i], 1U, &dout, false,
                                          HcPrecisionMode::kAutoLlamaCpp, err_out, false)) return false;
    }
    std::vector<std::vector<uint8_t>> gs_a, gc_a, qk_a, qv_a, qp_a, qr_a;
    std::vector<uint8_t> pc_a;
    std::vector<float> rn_a(kHiddenDim);
    (void)hipMemcpy(rn_a.data(), dout.d_result_norm, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost);
    capture_all_state(&gs_a, &gc_a, &pc_a, &qk_a, &qv_a, &qp_a, &qr_a, &rn_a);

    // Arm B: 1,000 steps forced T=5 (max verify width) reject + rollback_to(pos) + true T=1 replay
    if (!engine.reset_session() || !mtp.reset(s)) return false;
    if (!engine.prefill_tokens(prompt.data(), pn, &dout, nullptr, err_out)) return false;
    for (uint32_t i = 0; i < n_steps; ++i) {
        const uint32_t cur_pos = pn + i;
        int32_t adv[5] = {
            stream_toks[i],
            static_cast<int32_t>(kPleEosTokenId),
            12345 + static_cast<int32_t>(i % 997U),
            static_cast<int32_t>(kPleEosTokenId),
            23456 + static_cast<int32_t>((i * 7U) % 991U)
        };
        if (!engine.forward_decode_tokens(adv, 5U, &dout, /*defer_gdn_commit=*/true,
                                          HcPrecisionMode::kAutoLlamaCpp, err_out, false)) return false;
        if (!engine.rollback_to(cur_pos + 1U)) {
            if (err_out) *err_out = "rollback_to failed at step " + std::to_string(i);
            return false;
        }
    }
    if (!engine.commit_pending_state()) {
        if (err_out) *err_out = "commit_pending_state failed at end of 1000-step T=5 rollback";
        return false;
    }
    std::vector<std::vector<uint8_t>> gs_b, gc_b, qk_b, qv_b, qp_b, qr_b;
    std::vector<uint8_t> pc_b;
    std::vector<float> rn_b(kHiddenDim);
    (void)hipMemcpy(rn_b.data(), dout.d_result_norm, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost);
    capture_all_state(&gs_b, &gc_b, &pc_b, &qk_b, &qv_b, &qp_b, &qr_b, &rn_b);

    uint64_t diff_gs = 0, diff_gc = 0, diff_pc = (pc_a != pc_b ? 1 : 0);
    uint64_t diff_qk = 0, diff_qv = 0, diff_qp = 0, diff_qr = 0;
    for (uint32_t g = 0; g < kNumGdnLayers; ++g) {
        if (gs_a[g] != gs_b[g]) ++diff_gs;
        if (gc_a[g] != gc_b[g]) ++diff_gc;
    }
    for (std::size_t q = 0; q < qk_a.size(); ++q) {
        if (qk_a[q] != qk_b[q]) ++diff_qk;
        if (qv_a[q] != qv_b[q]) ++diff_qv;
        if (qp_a[q] != qp_b[q]) ++diff_qp;
        if (qr_a[q] != qr_b[q]) ++diff_qr;
    }
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < kHiddenDim; ++i) {
        const double d = static_cast<double>(rn_a[i]) - static_cast<double>(rn_b[i]);
        num += d * d;
        den += static_cast<double>(rn_a[i]) * static_cast<double>(rn_a[i]);
    }
    const double rn_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const bool ok = (diff_gs == 0 && diff_gc == 0 && diff_pc == 0 &&
                     diff_qk == 0 && diff_qv == 0 && diff_qp == 0 && diff_qr == 0 && rn_l2 < 1.0e-6);
    std::printf("[GATE 3 ROLLBACK 1000] %s | gdn_s=%llu gdn_conv=%llu ple_conv=%llu qsa_k=%llu qsa_v=%llu qsa_pool=%llu qsa_raw=%llu | rn_rel_L2=%.3e\n",
                ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(diff_gs), static_cast<unsigned long long>(diff_gc),
                static_cast<unsigned long long>(diff_pc), static_cast<unsigned long long>(diff_qk),
                static_cast<unsigned long long>(diff_qv), static_cast<unsigned long long>(diff_qp),
                static_cast<unsigned long long>(diff_qr), rn_l2);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string tier = "32k";
    std::string kv_str = "fp16";
    auto env_or = [](const char* k, const std::string& fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : fb;
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string prof_path = env_or("XCAL_EXPERT_PROFILE", pack_dir + "/expert-profile-excalibur-40x256.bin");
    std::string ref_root = env_or("XCAL_REF_DIR", "./ref_dumps");
    uint32_t gen_n = 256;
    uint32_t extra_res_mb = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--tier" && i + 1 < argc) tier = argv[++i];
        else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
        else if (a.rfind("--kv=", 0) == 0) kv_str = a.substr(5);
        else if (a == "--profile" && i + 1 < argc) prof_path = argv[++i];
        else if (a == "--gen-tokens" && i + 1 < argc) gen_n = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--extra-reserve-mb" && i + 1 < argc) extra_res_mb = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    const bool is_512k = (tier == "512k");
    const uint32_t max_seq = is_512k ? 524288U : 32768U;
    const uint32_t vram_win = 32768U;

    double peak_gtt = 0.0, min_free_vram = 1e9;
    log_mem("00_pre_init", capture_mem(), &peak_gtt, &min_free_vram);

    EngineConfig ecfg{};
    ecfg.pack_dir = pack_dir;
    ecfg.expert_profile_path = prof_path;
    ecfg.context_tier = is_512k ? ContextTier::kTier512K : ContextTier::kTier32K;
    ecfg.kv_precision = (kv_str == "int8") ? KvPrecision::kInt8 : KvPrecision::kFp16;
    ecfg.custom_max_seq_len = max_seq;
    ecfg.custom_vram_kv_window = vram_win;
    ecfg.active_hot_expert_slots = 0;  // Auto-fit
    ecfg.sched_mode = SchedMode::kAutoFastest;
    ecfg.enable_online_lfu = true;
    ecfg.include_mtp_kv_layer = true;
    ecfg.pre_capture_hip_graphs = true;
    ecfg.vram_safety_margin_bytes = 320ULL * 1024 * 1024;
    ecfg.extra_vram_reserve_bytes = static_cast<std::size_t>(extra_res_mb) * 1024ULL * 1024ULL;

    Engine engine;
    std::string err;
    if (!engine.init(ecfg, &err)) {
        std::fprintf(stderr, "FATAL: Engine::init failed: %s\n", err.c_str());
        return 1;
    }
    log_mem("01_post_engine", capture_mem(), &peak_gtt, &min_free_vram);
    std::printf("[INFO] tier=%s active_hot_slots=%u spare=%u rebar=%s mode=%s\n",
                tier.c_str(), engine.expert_cache().max_active_slots(),
                ecfg.allocate_lfu_spare_slot ? 1U : 0U,
                engine.uses_rebar_doorbell() ? "ON" : "OFF(PinnedFallback)",
                mode.c_str());

    MtpDrafter mtp;
    if (!init_lean_mtp(engine, mtp, max_seq, vram_win, 0U, 0.0f, false, &err)) {
        std::fprintf(stderr, "FATAL: lean MtpDrafter::init failed: %s\n", err.c_str());
        return 1;
    }
    log_mem("02_post_mtp", capture_mem(), &peak_gtt, &min_free_vram);

    bool all_ok = true;
    std::vector<float> logits_tmp;
    const auto prompts = xcal_ref::greedy20_prompts();

    if (mode == "all" || mode == "parity") {
        std::printf("\n=== [GATE 2] 20-Prompt temp=0 MTP=3 vs MTP=off (64 tokens, 1,280 tok) ===\n");
        std::vector<std::vector<int32_t>> base_out(prompts.size());
        for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
            const auto pt = must_load_npy<int32_t>(ref_root + "/greedy20/" + prompts[pi].id + "/prompt_tokens.npy", "<i4");
            if (!run_baseline_t1(engine, pt, 64U, &base_out[pi], nullptr, false, &logits_tmp)) return 2;
        }
        for (int sc = 0; sc <= 1; ++sc) {
            if (!init_lean_mtp(engine, mtp, max_seq, vram_win, 0U, 0.0f, sc != 0, &err)) {
                std::fprintf(stderr, "FATAL: re-init mtp failed: %s\n", err.c_str());
                return 2;
            }
            uint64_t exact = 0, total = 0;
            uint32_t exact_prompts = 0;
            MtpRunStats st{};
            for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
                const auto pt = must_load_npy<int32_t>(ref_root + "/greedy20/" + prompts[pi].id + "/prompt_tokens.npy", "<i4");
                std::vector<int32_t> mtp_out;
                if (!run_mtp_greedy(engine, mtp, pt, 64U, 0.0f, sc != 0, false, &mtp_out, &st, &logits_tmp)) return 2;
                uint32_t m = 0;
                int32_t first_div = -1;
                for (uint32_t t = 0; t < 64U; ++t) {
                    if (mtp_out[t] == base_out[pi][t]) ++m;
                    else if (first_div < 0) first_div = static_cast<int32_t>(t);
                }
                if (m == 64U) ++exact_prompts;
                else std::printf("  [DIV suffix=%d] %s match=%u/64 first_t=%d (base=%d mtp=%d)\n",
                                 sc, prompts[pi].id.c_str(), m, first_div, base_out[pi][first_div], mtp_out[first_div]);
                exact += m; total += 64U;
            }
            const double pct = 100.0 * static_cast<double>(exact) / static_cast<double>(total);
            const double alpha = (st.steps > 0) ? (static_cast<double>(st.emitted) / static_cast<double>(st.steps)) : 0.0;
            std::printf("[GATE 2 suffix=%d] match=%llu/%llu (%.2f%%) exact_prompts=%u/20 mean_alpha=%.3f suffix_steps=%llu/%llu %s\n",
                        sc, static_cast<unsigned long long>(exact), static_cast<unsigned long long>(total),
                        pct, exact_prompts, alpha,
                        static_cast<unsigned long long>(st.suffix_steps),
                        static_cast<unsigned long long>(st.steps),
                        pct >= 99.0 ? "PASS" : "FAIL");
            if (pct < 99.0) all_ok = false;
        }
        log_mem("03_post_parity", capture_mem(), &peak_gtt, &min_free_vram);
    }

    if (mode == "all" || mode == "rollback") {
        std::printf("\n=== [GATE 3] 1,000-Step Forced All-Reject Rollback (with 248044 PLE resets) ===\n");
        const auto pt0 = must_load_npy<int32_t>(ref_root + "/greedy20/" + prompts[0].id + "/prompt_tokens.npy", "<i4");
        if (!run_rollback_1000(engine, mtp, pt0, 1000U, &err)) {
            std::fprintf(stderr, "Rollback gate failed: %s\n", err.c_str());
            all_ok = false;
        }
        log_mem("04_post_rollback", capture_mem(), &peak_gtt, &min_free_vram);
    }

    if (mode == "all" || mode == "bench") {
        std::printf("\n=== [GATE 4] DDR4-2666 Decode Sweep (5 diverse prompts x %u tokens) ===\n", gen_n);
        const std::array<std::size_t, 5> bidx = {0, 5, 10, 12, 18};
        std::vector<std::vector<int32_t>> bprompts;
        for (std::size_t idx : bidx) {
            bprompts.push_back(must_load_npy<int32_t>(ref_root + "/greedy20/" + prompts[idx].id + "/prompt_tokens.npy", "<i4"));
        }
        auto bench_t1 = [&](bool lfu) {
            (void)engine.reload_static_expert_cache(&err);
            engine.reset_telemetry();
            double ms = 0.0; uint64_t toks = 0;
            for (const auto& pt : bprompts) {
                std::vector<int32_t> o; double m = 0.0;
                if (!run_baseline_t1(engine, pt, gen_n, &o, &m, lfu, &logits_tmp)) return false;
                ms += m; toks += (gen_n - 1U);
            }
            const auto tm = engine.telemetry();
            const double tps = static_cast<double>(toks) / (ms * 1e-3);
            const double denom = static_cast<double>(std::max<uint64_t>(1, tm.decode_steps));
            std::printf("  [T=1   lfu=%d] %6.2f tok/s | %5.2f ms/tok | vnni=%5.2f db=%4.2f ple=%4.2f ms | hit=%.1f%% | zmiss=%.1f%%\n",
                        lfu ? 1 : 0, tps, ms / static_cast<double>(toks),
                        tm.total_cpu_vnni_ms / denom, tm.total_doorbell_wait_ms / denom, tm.total_cpu_ple_ms / denom,
                        100.0 * engine.expert_cache().stats().hit_rate(),
                        100.0 * static_cast<double>(tm.fastpath_zero_miss_layers) /
                            static_cast<double>(std::max<uint64_t>(1, tm.fastpath_zero_miss_layers + tm.cold_miss_layers)));
            std::fflush(stdout);
            return true;
        };
        if (!bench_t1(false) || !bench_t1(true)) return 2;

        const std::array<float, 4> minps = {0.0f, 0.45f, 0.55f, 0.65f};
        for (int lfu = 0; lfu <= 1; ++lfu) {
            for (float mp : minps) {
                const bool sc = (lfu == 1);
                (void)engine.reload_static_expert_cache(&err);
                if (!init_lean_mtp(engine, mtp, max_seq, vram_win, 0U, mp, sc, &err)) return 2;
                engine.reset_telemetry();
                MtpRunStats st{};
                for (const auto& pt : bprompts) {
                    std::vector<int32_t> o;
                    if (!run_mtp_greedy(engine, mtp, pt, gen_n, mp, sc, lfu != 0, &o, &st, &logits_tmp)) return 2;
                }
                const auto tm = engine.telemetry();
                const double tps = static_cast<double>(st.emitted) / (st.decode_ms * 1e-3);
                const double alpha = static_cast<double>(st.emitted) / static_cast<double>(st.steps);
                const double acc_rate = st.drafts_sub ? (100.0 * static_cast<double>(st.drafts_acc) / static_cast<double>(st.drafts_sub)) : 0.0;
                const double ds = static_cast<double>(std::max<uint64_t>(1, st.steps));
                const double es = static_cast<double>(std::max<uint64_t>(1, tm.decode_steps));
                std::printf("  [MTP=3 lfu=%d suf=%d minp=%.2f] %6.2f tok/s | %5.2f ms/st (dr=%4.1f eng=%4.1f[vnni=%4.1f] acc=%3.1f rb=%3.1f) | alpha=%.3f (%.1f%%) | hit=%.1f%%\n",
                            lfu, sc ? 1 : 0, mp, tps, st.decode_ms / ds,
                            st.draft_ms / ds, st.verify_eng_ms / ds, tm.total_cpu_vnni_ms / es,
                            st.accept_ms / ds, st.rb_anchor_ms / ds,
                            alpha, acc_rate, 100.0 * engine.expert_cache().stats().hit_rate());
                std::fflush(stdout);
            }
        }
        log_mem("05_post_bench", capture_mem(), &peak_gtt, &min_free_vram);
    }

    const MemSnap end_s = capture_mem();
    const bool mem_ok = (peak_gtt < 64.0) && (end_s.vm_swap_kb == 0ULL) && (min_free_vram >= 256.0);
    std::printf("\n[GATE 1 MEM] %s | peak_GTT=%.2f MiB (<64) | min_HIP_free=%.2f MiB (>=256) | VmSwap=%llu kB (==0)\n",
                mem_ok ? "PASS" : "FAIL", peak_gtt, min_free_vram,
                static_cast<unsigned long long>(end_s.vm_swap_kb));
    mtp.release();
    engine.release();
    log_mem("06_post_release", capture_mem(), nullptr, nullptr);
    return (all_ok && mem_ok) ? 0 : 1;
}
