#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xcal/engine.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/tokenizer.hpp"
#include "xcal/vision.hpp"

namespace {

struct EmbeddingDiffStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cosine = 0.0;
    bool finite = true;
};

bool load_f32_bin(const std::string& path, std::vector<float>* out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamsize>(sizeof(float))) != 0) return false;
    out->resize(static_cast<std::size_t>(sz) / sizeof(float));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out->data()), sz));
}

double compute_kl_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    const std::size_t n = std::min(ref.size(), got.size());
    double mr = -1e30, mg = -1e30;
    for (std::size_t i = 0; i < n; ++i) {
        if (ref[i] > mr) mr = ref[i];
        if (got[i] > mg) mg = got[i];
    }
    double sr = 0.0, sg = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sr += std::exp(static_cast<double>(ref[i]) - mr);
        sg += std::exp(static_cast<double>(got[i]) - mg);
    }
    const double lzr = mr + std::log(sr);
    const double lzg = mg + std::log(sg);
    double kl = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double pr = std::exp(static_cast<double>(ref[i]) - lzr);
        if (pr > 1e-12) {
            kl += pr * ((static_cast<double>(ref[i]) - lzr) - (static_cast<double>(got[i]) - lzg));
        }
    }
    return kl;
}

EmbeddingDiffStats compare_embeddings(const std::vector<float>& got,
                                      const std::vector<float>& ref) {
    EmbeddingDiffStats st{};
    const std::size_t n = std::min(got.size(), ref.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.finite = false;
        }
        const double d = static_cast<double>(g) - static_cast<double>(r);
        diff_sq += d * d;
        ref_sq += static_cast<double>(r) * static_cast<double>(r);
        got_sq += static_cast<double>(g) * static_cast<double>(g);
        dot += static_cast<double>(g) * static_cast<double>(r);
        const double a = std::abs(d);
        if (a > st.max_abs) st.max_abs = a;
    }
    st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    st.cosine = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 0.0;
    return st;
}

std::string run_multimodal_greedy(xcal::Engine& eng,
                                  const xcal::Tokenizer& tok,
                                  const xcal::VisionEncodedImage& enc,
                                  const std::string& user_question,
                                  uint32_t max_gen,
                                  std::vector<int32_t>* out_gen_ids,
                                  std::string* err_out) {
    if (!eng.reset_session()) {
        if (err_out) *err_out = "Engine::reset failed";
        return {};
    }

    // Qwen4 chat template (non-thinking assistant prefix for crisp deterministic visual answer)
    const std::string pre_text = "<|im_start|>user\n";
    const std::string post_text =
        user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    std::vector<int32_t> pre_ids = tok.encode(pre_text, /*add_special=*/false, /*parse_special=*/true);
    std::vector<int32_t> post_ids = tok.encode(post_text, /*add_special=*/false, /*parse_special=*/true);

    xcal::MultimodalPromptPlan plan{};
    std::vector<std::vector<int32_t>> chunks = {pre_ids, post_ids};
    std::vector<const xcal::VisionEncodedImage*> imgs = {&enc};
    if (!xcal::build_multimodal_prompt_plan(chunks, imgs, /*start_logical_pos=*/0U, &plan, err_out)) {
        return {};
    }

    int32_t first_tok = -1;
    xcal::DecodeOutputs pf_out{};
    pf_out.h_greedy_tokens = &first_tok;
    if (!eng.prefill_multimodal(plan, &pf_out, nullptr, err_out)) {
        return {};
    }

    std::printf("  [prefill_mm] n_tokens=%zu (img=%ux%u=%u), logical_end=%u, rope_pos_delta=%d, first_tok=%d\n",
                plan.tokens.size(), enc.grid_x, enc.grid_y, enc.n_tokens,
                plan.logical_end_pos, eng.rope_pos_delta(), first_tok);

    out_gen_ids->clear();
    int32_t cur_tok = first_tok;
    for (uint32_t step = 0; step < max_gen; ++step) {
        if (cur_tok < 0 || tok.is_eog_token(cur_tok)) {
            break;
        }
        out_gen_ids->push_back(cur_tok);
        if (step + 1U >= max_gen) break;

        int32_t next_tok = -1;
        xcal::DecodeOutputs dec_out{};
        dec_out.h_greedy_tokens = &next_tok;
        if (!eng.forward_decode_tokens(&cur_tok, 1U, &dec_out, false, xcal::HcPrecisionMode::kAutoLlamaCpp, err_out)) {
            return {};
        }
        cur_tok = next_tok;
    }

    return tok.decode(*out_gen_ids, /*skip_special=*/true);
}

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const std::string& fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : fb;
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string mmproj_path = env_or("XCAL_MMPROJ_PATH", env_or("XCAL_MODEL_DIR", "./models") + "/mmproj-BF16.gguf");
    std::string img1_path;
    std::string img2_path;
    std::string ref_emb1_path;
    std::string ref_emb2_path;
    std::string q1 = "What exact text, numbers, colors, and shapes appear in this image? Answer concisely.";
    std::string q2 = "Describe the objects, colors, and spatial positions (left, right, top, bottom) in this image concisely.";
    uint32_t max_gen = 96;
    bool baseline_only = false;
    uint32_t expected_active_slots = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto next_val = [&](std::string* dst) {
            if (i + 1 < argc) *dst = argv[++i];
        };
        if (arg == "--pack") next_val(&pack_dir);
        else if (arg == "--mmproj") next_val(&mmproj_path);
        else if (arg == "--img1") next_val(&img1_path);
        else if (arg == "--img2") next_val(&img2_path);
        else if (arg == "--ref-emb1") next_val(&ref_emb1_path);
        else if (arg == "--ref-emb2") next_val(&ref_emb2_path);
        else if (arg == "--q1") next_val(&q1);
        else if (arg == "--q2") next_val(&q2);
        else if (arg == "--max-gen" && i + 1 < argc) max_gen = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--baseline-only") baseline_only = true;
        else if (arg == "--expected-active-slots" && i + 1 < argc) expected_active_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
    }

    // [Stage 3.5 P2-6] Extreme aspect-ratio smart_resize bound verification (<= max_image_tokens)
    {
        xcal::VisionModelHparams hp_def{};
        const uint32_t align = hp_def.align_size();
        const std::pair<uint32_t, uint32_t> cases[] = {
            {16384U, 1U}, {1U, 16384U}, {16384U, 257U}, {16384U, 273U},
            {16384U, 300U}, {200000U, 1U}, {1U, 200000U}, {16384U, 3900U},
        };
        for (const auto& [sw, sh] : cases) {
            const auto [rw, rh] = xcal::vision_smart_resize_dims(sw, sh, hp_def);
            const uint64_t toks = (static_cast<uint64_t>(rw) / align) * (static_cast<uint64_t>(rh) / align);
            if (rw == 0U || rh == 0U || (rw % align) != 0U || (rh % align) != 0U ||
                toks > hp_def.max_image_tokens) {
                std::fprintf(stderr,
                             "FAIL [P2-6]: smart_resize(%ux%u) -> %ux%u (%llu toks > %u)\n",
                             sw, sh, rw, rh, static_cast<unsigned long long>(toks),
                             hp_def.max_image_tokens);
                return 1;
            }
        }
        xcal::VisionModelHparams hp_small{};
        hp_small.max_image_tokens = 128U;
        const auto [rw_s, rh_s] = xcal::vision_smart_resize_dims(16384U, 1U, hp_small);
        const uint64_t toks_s = (static_cast<uint64_t>(rw_s) / align) * (static_cast<uint64_t>(rh_s) / align);
        if (rw_s == 0U || rh_s == 0U || (rw_s % align) != 0U || (rh_s % align) != 0U ||
            toks_s > hp_small.max_image_tokens) {
            std::fprintf(stderr,
                         "FAIL [P2-6]: smart_resize(16384x1, max=128) -> %ux%u (%llu toks > 128)\n",
                         rw_s, rh_s, static_cast<unsigned long long>(toks_s));
            return 1;
        }
        std::printf("[PASS] [P2-6] smart_resize extreme aspect-ratio bounds verified (<= 4096 & <= 128 toks)\n");
    }

    if (!baseline_only && (img1_path.empty() || img2_path.empty())) {
        std::fprintf(stderr, "Usage: %s --img1 <p1> --img2 <p2> [--ref-emb1 <f1>] [--ref-emb2 <f2>] [--mmproj <gguf>] [--pack <dir>]\n", argv[0]);
        return 2;
    }

    auto check_hw = [](const char* tag) -> bool {
        const auto gpu = xcal::read_gpu_sysfs();
        const auto host = xcal::read_host_mem();
        std::printf("[HW %s] VRAM=%.2f/%.1f MiB | GTT=%.2f MiB | VmSwap=%llu KiB\n",
                    tag, gpu.vram_used_mib(), gpu.vram_total_mib(), gpu.gtt_used_mib(),
                    static_cast<unsigned long long>(host.vm_swap_kib));
        if (gpu.valid && gpu.gtt_used_mib() >= 64.0) {
            std::fprintf(stderr, "FAIL: GTT %.2f MiB >= 64 MiB at %s\n", gpu.gtt_used_mib(), tag);
            return false;
        }
        if (host.vm_swap_kib > 0ULL) {
            std::fprintf(stderr, "FAIL: VmSwap %llu KiB > 0 at %s\n",
                         static_cast<unsigned long long>(host.vm_swap_kib), tag);
            return false;
        }
        return true;
    };

    // 1. Measure baseline text-only hot-expert slot count (in isolated fresh process via --baseline-only)
    uint32_t baseline_total_slots = 0;
    uint32_t baseline_active_slots = expected_active_slots;
    if (baseline_only) {
        xcal::EngineConfig base_cfg{};
        base_cfg.pack_dir = pack_dir;
        base_cfg.expert_profile_path = pack_dir + "/expert-profile-excalibur-40x256.bin";
        base_cfg.context_tier = xcal::ContextTier::kTier512K;
        base_cfg.custom_max_seq_len = xcal::kTargetMaxContext;
        base_cfg.custom_vram_kv_window = 32768;
        base_cfg.kv_precision = xcal::KvPrecision::kInt8;
        base_cfg.active_hot_expert_slots = 0;
        base_cfg.mmproj_path.clear();
        base_cfg.vision_mode = xcal::VisionMode::kOff;

        xcal::Engine base_eng;
        std::string err;
        if (!base_eng.init(base_cfg, &err)) {
            std::fprintf(stderr, "FATAL baseline init: %s\n", err.c_str());
            return 1;
        }
        baseline_total_slots = base_eng.expert_cache().total_slots();
        baseline_active_slots = base_eng.expert_cache().active_resident_count();
        std::printf("[Baseline Vision=OFF] total_slots=%u active_slots=%u\n",
                    baseline_total_slots, baseline_active_slots);
        if (!check_hw("baseline_idle")) return 1;
        return 0;
    }

    // 2. Initialize Engine WITH --mmproj --vision dynamic
    xcal::EngineConfig cfg{};
    cfg.pack_dir = pack_dir;
    cfg.expert_profile_path = pack_dir + "/expert-profile-excalibur-40x256.bin";
    cfg.context_tier = xcal::ContextTier::kTier512K;
    cfg.custom_max_seq_len = xcal::kTargetMaxContext;
    cfg.custom_vram_kv_window = 32768;
    cfg.kv_precision = xcal::KvPrecision::kInt8;
    cfg.active_hot_expert_slots = 0;
    cfg.mmproj_path = mmproj_path;
    cfg.vision_mode = xcal::VisionMode::kDynamic;

    xcal::Engine eng;
    std::string err;
    if (!eng.init(cfg, &err)) {
        std::fprintf(stderr, "FATAL vision init: %s\n", err.c_str());
        return 1;
    }

    const uint32_t dyn_total_slots = eng.expert_cache().total_slots();
    const uint32_t dyn_active_before = eng.expert_cache().active_resident_count();
    std::printf("[Dynamic Vision=ON] host_mmproj=%.2f MiB | total_slots=%u (baseline=%u) | active_slots=%u (baseline=%u)\n",
                static_cast<double>(eng.vision_encoder()->host_weight_bytes()) / (1024.0 * 1024.0),
                dyn_total_slots, baseline_total_slots, dyn_active_before, baseline_active_slots);

    if (baseline_active_slots > 0U && dyn_active_before != baseline_active_slots) {
        std::fprintf(stderr, "FAIL: Dynamic vision changed hot-expert VRAM slot count (%u vs baseline %u)\n",
                     dyn_active_before, baseline_active_slots);
        return 1;
    }
    if (!check_hw("dynamic_idle")) return 1;

    const xcal::Tokenizer& tok = eng.tokenizer();
    if (!tok.is_initialized()) {
        std::fprintf(stderr, "FATAL: Engine tokenizer not initialized\n");
        return 1;
    }

    // 3. Encode + Verify Image 1 and Image 2
    const std::string imgs[2] = {img1_path, img2_path};
    const std::string refs[2] = {ref_emb1_path, ref_emb2_path};
    const std::string qs[2] = {q1, q2};
    xcal::VisionEncodedImage enc_first{};

    for (int idx = 0; idx < 2; ++idx) {
        std::printf("\n=== IMAGE %d: %s ===\n", idx + 1, imgs[idx].c_str());
        xcal::VisionEncodedImage enc{};
        if (!eng.encode_image_file(imgs[idx], &enc, &err)) {
            std::fprintf(stderr, "FAIL encode_image_file(%d): %s\n", idx + 1, err.c_str());
            return 1;
        }
        if (idx == 0) {
            enc_first = enc;
        }
        const uint32_t active_after_enc = eng.expert_cache().active_resident_count();
        std::printf("  [encode] resized=%ux%u grid=%ux%u n_tokens=%u borrowed_slots=%u peak_vram=%.2f MiB preproc=%.2f ms encode=%.2f ms refill=%.2f ms | active_slots_after=%u\n",
                    enc.resized_width, enc.resized_height, enc.grid_x, enc.grid_y, enc.n_tokens,
                    enc.borrowed_vram_slots,
                    static_cast<double>(enc.peak_vram_bytes) / (1024.0 * 1024.0),
                    enc.preprocess_ms, enc.encode_ms, enc.refill_ms, active_after_enc);
        if (active_after_enc != dyn_active_before) {
            std::fprintf(stderr, "FAIL: ExpertCache slots leaked after encode (%u != %u)\n",
                         active_after_enc, dyn_active_before);
            return 1;
        }
        if (!check_hw(idx == 0 ? "after_enc1" : "after_enc2")) return 1;

        if (!refs[idx].empty()) {
            std::vector<float> ref_emb;
            if (!load_f32_bin(refs[idx], &ref_emb)) {
                std::fprintf(stderr, "FAIL loading ref embedding %s\n", refs[idx].c_str());
                return 1;
            }
            if (ref_emb.size() != enc.embeddings.size()) {
                std::fprintf(stderr, "FAIL ref embedding size mismatch: got %zu vs ref %zu\n",
                             enc.embeddings.size(), ref_emb.size());
                return 1;
            }
            const auto st = compare_embeddings(enc.embeddings, ref_emb);
            std::printf("  [parity vs ref] elems=%zu rel_L2=%.6e max_abs=%.6e cosine=%.8f finite=%s\n",
                        enc.embeddings.size(), st.rel_l2, st.max_abs, st.cosine,
                        st.finite ? "true" : "false");
            std::printf("  [emb head] got=%.6f %.6f %.6f %.6f | ref=%.6f %.6f %.6f %.6f\n", enc.embeddings[0], enc.embeddings[1], enc.embeddings[2], enc.embeddings[3], ref_emb[0], ref_emb[1], ref_emb[2], ref_emb[3]);
            if (!st.finite || st.rel_l2 > 2e-2 || st.cosine < 0.9998) {
                std::fprintf(stderr, "FAIL: Vision embedding parity exceeded threshold!\n");
                return 1;
            }
        }

        std::vector<int32_t> gen_ids;
        const std::string reply = run_multimodal_greedy(eng, tok, enc, qs[idx], max_gen, &gen_ids, &err);
        if (!err.empty()) {
            std::fprintf(stderr, "FAIL multimodal E2E(%d): %s\n", idx + 1, err.c_str());
            return 1;
        }
        std::printf("  [E2E output (%zu toks)]: %s\n", gen_ids.size(), reply.c_str());
        if (gen_ids.empty()) {
            std::fprintf(stderr, "FAIL: empty generation for image %d\n", idx + 1);
            return 1;
        }
        const uint32_t active_after_e2e = eng.expert_cache().active_resident_count();
        if (active_after_e2e != dyn_active_before) {
            std::fprintf(stderr, "FAIL: ExpertCache slots changed after E2E (%u != %u)\n",
                         active_after_e2e, dyn_active_before);
            return 1;
        }
        if (!check_hw(idx == 0 ? "after_e2e1" : "after_e2e2")) return 1;
    }

    // 3b. [M10.4a P0-1] Scalar rope_pos_delta Macro-Batch & Segmented Multimodal Parity + Throughput
    if (enc_first.n_tokens > 0U) {
        std::printf("\n=== [M10.4a P0-1] Scalar rope_pos_delta Macro-Batch & Segmented Prefill Parity ===\n");
        const char* kSnippets[] = {
            "Section %u: Qwen4-35B-A3B combines thirty Gated DeltaNet recurrent layers with ten Sparse Attention layers. ",
            "Section %u: During long-context prefill, Wave32 WMMA kernels tile matrix products across 60 RDNA3 compute units. ",
            "Section %u: Deterministic Q22 fixed-point MoE accumulation guarantees bit-identical routing across runs. ",
            "Section %u: Static 2 MiB hugepages prevent TLB thrashing when streaming cold routed experts from DDR4. ",
        };
        auto make_prose_tokens = [&](uint32_t target_len) {
            std::vector<int32_t> out;
            out.reserve(target_len + 64U);
            uint32_t sec = 1U;
            char buf[256];
            while (out.size() < target_len) {
                std::snprintf(buf, sizeof(buf), kSnippets[(sec - 1U) % 4U], sec);
                const auto piece = tok.encode(buf, /*add_special=*/false, /*parse_special=*/false);
                out.insert(out.end(), piece.begin(), piece.end());
                ++sec;
            }
            out.resize(target_len);
            return out;
        };
        auto decode_greedy_n = [&](int32_t first_tok, uint32_t count, std::vector<int32_t>* out_ids) -> bool {
            out_ids->clear();
            int32_t cur = first_tok;
            for (uint32_t s = 0U; s < count; ++s) {
                if (cur < 0 || tok.is_eog_token(cur)) break;
                out_ids->push_back(cur);
                if (s + 1U >= count) break;
                int32_t nxt = -1;
                xcal::DecodeOutputs d{};
                d.h_greedy_tokens = &nxt;
                if (!eng.forward_decode_tokens(&cur, 1U, &d, false, xcal::HcPrecisionMode::kAutoLlamaCpp, &err)) {
                    return false;
                }
                cur = nxt;
            }
            return true;
        };

        // Disable online LFU during A/B parity compare so both runs start from identical static hot slots
        const bool saved_lfu = eng.online_lfu_enabled();
        eng.set_online_lfu_enabled(false);

        const std::vector<int32_t> pre_user = tok.encode("<|im_start|>user\n", false, true);
        const std::vector<int32_t> empty_post{};
        xcal::MultimodalPromptPlan img_pfx{};
        if (!xcal::build_multimodal_prompt_plan({pre_user, empty_post}, {&enc_first}, 0U, &img_pfx, &err)) {
            std::fprintf(stderr, "FAIL [M10.4a] build img_pfx: %s\n", err.c_str());
            return 1;
        }

        // --- Test A0 & A1: Post-vision pure-text follow-up (N=4096 > 2051 sparse + non-4-aligned start!) ---
        {
            const std::vector<int32_t> a1_q_tail = tok.encode(
                "\n" + q1 + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                false, true);
            std::vector<int32_t> long_prose = make_prose_tokens(4096U - static_cast<uint32_t>(a1_q_tail.size()));
            long_prose.insert(long_prose.end(), a1_q_tail.begin(), a1_q_tail.end());

            // Reference: explicit h_pos_4d single-chunk path (allow_macro_segmentation = false)
            if (!eng.reload_static_expert_cache(&err) ||
                !eng.reset_session() || !eng.prefill_multimodal(img_pfx, nullptr, nullptr, &err, false)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] ref img_pfx: %s\n", err.c_str());
                return 1;
            }
            const uint32_t pos_start = eng.seq_len();
            const int32_t delta = eng.rope_pos_delta();
            if (delta == 0) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] expected non-zero rope_pos_delta after image\n");
                return 1;
            }
            xcal::MultimodalPromptPlan ref_plan{};
            ref_plan.tokens = long_prose;
            ref_plan.pos_4d.resize(long_prose.size() * 4U);
            for (std::size_t t = 0; t < long_prose.size(); ++t) {
                const int32_t lp = static_cast<int32_t>(pos_start + t) - delta;
                ref_plan.pos_4d[t * 4U + 0U] = lp;
                ref_plan.pos_4d[t * 4U + 1U] = lp;
                ref_plan.pos_4d[t * 4U + 2U] = lp;
                ref_plan.pos_4d[t * 4U + 3U] = lp;
            }
            std::vector<float> ref_logits(xcal::kVocabSize, 0.0f);
            int32_t ref_first = -1;
            xcal::DecodeOutputs ref_out{};
            ref_out.h_logits = ref_logits.data();
            ref_out.h_greedy_tokens = &ref_first;
            if (!eng.prefill_multimodal(ref_plan, &ref_out, nullptr, &err, /*allow_macro_segmentation=*/false)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] ref single-chunk prefill: %s\n", err.c_str());
                return 1;
            }
            const double ref_tps = eng.last_prefill_timing().tokens_per_sec();
            const double ref_ms = eng.last_prefill_timing().total_ms;
            std::vector<int32_t> ref_toks;
            if (!decode_greedy_n(ref_first, 32U, &ref_toks)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] ref greedy decode: %s\n", err.c_str());
                return 1;
            }
            const std::string ref_str = tok.decode(ref_toks, true);

            // A0: Same single-chunk path with scalar rope_pos_delta (chunked <=2048 -> bit-exact!)
            if (!eng.reload_static_expert_cache(&err) ||
                !eng.reset_session() || !eng.prefill_multimodal(img_pfx, nullptr, nullptr, &err, false)) {
                std::fprintf(stderr, "FAIL [M10.4a-A0] img_pfx: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> sc_logits(xcal::kVocabSize, 0.0f);
            int32_t sc_first = -1;
            xcal::DecodeOutputs sc_out{};
            sc_out.h_logits = sc_logits.data();
            sc_out.h_greedy_tokens = &sc_first;
            eng.begin_prefill_session(/*need_cold_kv=*/false, static_cast<uint32_t>(long_prose.size()));
            bool sc_ok = true;
            for (std::size_t off = 0; off < long_prose.size() && sc_ok; off += 2048U) {
                const uint32_t cn = static_cast<uint32_t>(std::min<std::size_t>(2048U, long_prose.size() - off));
                const bool is_last = (off + cn == long_prose.size());
                sc_ok = eng.prefill_tokens(long_prose.data() + off, cn, is_last ? &sc_out : nullptr, nullptr, &err);
            }
            eng.end_prefill_session(/*adapt_experts=*/false);
            if (!sc_ok) {
                std::fprintf(stderr, "FAIL [M10.4a-A0] scalar chunked prefill: %s\n", err.c_str());
                return 1;
            }
            const auto st_a0 = compare_embeddings(sc_logits, ref_logits);
            const double kl_a0 = compute_kl_f32(ref_logits, sc_logits);
            std::printf("  [M10.4a-A0 scalar vs h_pos_4d bit-exact (delta=%d, pos_start=%u, n=%zu)] "
                        "cos=%.9f max_abs=%.3e KL=%.3e top1=%d/%d\n",
                        delta, pos_start, long_prose.size(), st_a0.cosine, st_a0.max_abs, kl_a0, ref_first, sc_first);
            if (!st_a0.finite || st_a0.cosine < 0.999999 || st_a0.max_abs >= 1e-3 || sc_first != ref_first) {
                std::fprintf(stderr, "FAIL [M10.4a-A0]: scalar vs h_pos_4d bit-parity gate failed!\n");
                return 1;
            }

            // A1: Full Macro-Batch path with scalar rope_pos_delta via single prefill_tokens(N)
            if (!eng.reload_static_expert_cache(&err) ||
                !eng.reset_session() || !eng.prefill_multimodal(img_pfx, nullptr, nullptr, &err, false)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] macro img_pfx: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> mac_logits(xcal::kVocabSize, 0.0f);
            int32_t mac_first = -1;
            xcal::DecodeOutputs mac_out{};
            mac_out.h_logits = mac_logits.data();
            mac_out.h_greedy_tokens = &mac_first;
            if (!eng.prefill_tokens(long_prose.data(), static_cast<uint32_t>(long_prose.size()),
                                    &mac_out, nullptr, &err)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] macro prefill_tokens: %s\n", err.c_str());
                return 1;
            }
            const double mac_tps = eng.last_prefill_timing().tokens_per_sec();
            const double mac_ms = eng.last_prefill_timing().total_ms;
            std::vector<int32_t> mac_toks;
            if (!decode_greedy_n(mac_first, 32U, &mac_toks)) {
                std::fprintf(stderr, "FAIL [M10.4a-A1] macro greedy decode: %s\n", err.c_str());
                return 1;
            }
            const std::string mac_str = tok.decode(mac_toks, true);

            const auto st_a1 = compare_embeddings(mac_logits, ref_logits);
            const double kl_a1 = compute_kl_f32(ref_logits, mac_logits);
            const bool greedy_eq = (mac_toks == ref_toks) && !mac_toks.empty();
            const bool vqa_facts = (mac_str.find("EXCALIBUR 2026") != std::string::npos) &&
                                   (mac_str.find("7491") != std::string::npos);
            std::printf("  [M10.4a-A1 scalar macro (delta=%d, n=%zu)] cos=%.6f KL=%.3e | greedy_32=%s vqa_facts=%s | "
                        "single=%.1f tok/s (%.1f ms) -> macro=%.1f tok/s (%.1f ms, %.2fx)\n",
                        delta, long_prose.size(), st_a1.cosine, kl_a1,
                        greedy_eq ? "EXACT_MATCH" : "MISMATCH",
                        vqa_facts ? "PASS" : "FAIL",
                        ref_tps, ref_ms, mac_tps, mac_ms, (ref_tps > 0.0) ? (mac_tps / ref_tps) : 0.0);
            if (!st_a1.finite || !greedy_eq || !vqa_facts) {
                std::fprintf(stderr, "FAIL [M10.4a-A1]: macro parity gate failed (KL=%.3e, greedy=%s)\n  ref: %s\n  mac: %s\n",
                             kl_a1, greedy_eq ? "OK" : "MISMATCH", ref_str.c_str(), mac_str.c_str());
                return 1;
            }
            if (mac_tps <= ref_tps * 1.8) {
                std::fprintf(stderr, "FAIL [M10.4a-A1]: expected macro speedup > 1.8x (got %.2fx)\n",
                             (ref_tps > 0.0) ? (mac_tps / ref_tps) : 0.0);
                return 1;
            }
            if (eng.expert_cache().active_resident_count() != dyn_active_before) {
                std::fprintf(stderr, "FAIL [M10.4a-A1]: active_slots changed (%u != %u)\n",
                             eng.expert_cache().active_resident_count(), dyn_active_before);
                return 1;
            }
            if (!check_hw("m10_4a_a1")) return 1;
        }

        // --- Test A2: Segmented Multimodal Macro-Batch ([4.2K text] + [Image 1] + [4.2K text + VQA]) ---
        {
            std::vector<int32_t> pre_long = pre_user;
            const std::vector<int32_t> pre_fill = make_prose_tokens(4200U);
            pre_long.insert(pre_long.end(), pre_fill.begin(), pre_fill.end());

            std::vector<int32_t> post_long = make_prose_tokens(4200U);
            const std::vector<int32_t> q_tail = tok.encode(
                "\n" + q1 + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                false, true);
            post_long.insert(post_long.end(), q_tail.begin(), q_tail.end());

            xcal::MultimodalPromptPlan seg_plan{};
            if (!xcal::build_multimodal_prompt_plan({pre_long, post_long}, {&enc_first}, 0U, &seg_plan, &err)) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] build seg_plan: %s\n", err.c_str());
                return 1;
            }

            // Reference: unsegmented single-chunk 4D M-RoPE
            if (!eng.reload_static_expert_cache(&err) || !eng.reset_session()) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] ref reset\n");
                return 1;
            }
            std::vector<float> ref_logits(xcal::kVocabSize, 0.0f);
            int32_t ref_first = -1;
            xcal::DecodeOutputs ref_out{};
            ref_out.h_logits = ref_logits.data();
            ref_out.h_greedy_tokens = &ref_first;
            if (!eng.prefill_multimodal(seg_plan, &ref_out, nullptr, &err, /*allow_macro_segmentation=*/false)) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] unsegmented prefill: %s\n", err.c_str());
                return 1;
            }
            const double ref_tps = eng.last_prefill_timing().tokens_per_sec();
            const double ref_ms = eng.last_prefill_timing().total_ms;
            std::vector<int32_t> ref_toks;
            if (!decode_greedy_n(ref_first, 32U, &ref_toks)) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] ref greedy decode: %s\n", err.c_str());
                return 1;
            }
            const std::string ref_str = tok.decode(ref_toks, true);

            // Candidate: segmented [Macro-Batch prefix] -> [compact 4D image] -> [Macro-Batch suffix]
            if (!eng.reload_static_expert_cache(&err) || !eng.reset_session()) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] seg reset\n");
                return 1;
            }
            std::vector<float> seg_logits(xcal::kVocabSize, 0.0f);
            int32_t seg_first = -1;
            xcal::DecodeOutputs seg_out{};
            seg_out.h_logits = seg_logits.data();
            seg_out.h_greedy_tokens = &seg_first;
            if (!eng.prefill_multimodal(seg_plan, &seg_out, nullptr, &err, /*allow_macro_segmentation=*/true)) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] segmented prefill: %s\n", err.c_str());
                return 1;
            }
            const double seg_tps = eng.last_prefill_timing().tokens_per_sec();
            const double seg_ms = eng.last_prefill_timing().total_ms;
            if (eng.rope_pos_delta() != seg_plan.rope_pos_delta || !eng.session_has_vision()) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] vision state mismatch after segmented prefill (delta=%d vs %d)\n",
                             eng.rope_pos_delta(), seg_plan.rope_pos_delta);
                return 1;
            }
            std::vector<int32_t> seg_toks;
            if (!decode_greedy_n(seg_first, 32U, &seg_toks)) {
                std::fprintf(stderr, "FAIL [M10.4a-A2] seg greedy decode: %s\n", err.c_str());
                return 1;
            }
            const std::string seg_str = tok.decode(seg_toks, true);

            const auto st_a2 = compare_embeddings(seg_logits, ref_logits);
            const double kl_a2 = compute_kl_f32(ref_logits, seg_logits);
            const bool greedy_eq = (seg_toks == ref_toks) && !seg_toks.empty();
            const bool vqa_facts = (seg_str.find("EXCALIBUR 2026") != std::string::npos) &&
                                   (seg_str.find("7491") != std::string::npos);
            std::printf("  [M10.4a-A2 segmented n=%zu (img=%u)] cos=%.6f KL=%.3e | greedy_32=%s vqa_facts=%s | "
                        "unseg=%.1f tok/s (%.1f ms) -> seg=%.1f tok/s (%.1f ms, %.2fx)\n",
                        seg_plan.tokens.size(), enc_first.n_tokens, st_a2.cosine, kl_a2,
                        greedy_eq ? "EXACT_MATCH" : "MISMATCH",
                        vqa_facts ? "PASS" : "FAIL",
                        ref_tps, ref_ms, seg_tps, seg_ms, (ref_tps > 0.0) ? (seg_tps / ref_tps) : 0.0);
            if (!st_a2.finite || !greedy_eq || !vqa_facts) {
                std::fprintf(stderr, "FAIL [M10.4a-A2]: segmented VQA parity failed!\n  ref: %s\n  seg: %s\n",
                             ref_str.c_str(), seg_str.c_str());
                return 1;
            }
            if (seg_tps <= ref_tps * 1.6) {
                std::fprintf(stderr, "FAIL [M10.4a-A2]: expected segmented speedup > 1.6x (got %.2fx)\n",
                             (ref_tps > 0.0) ? (seg_tps / ref_tps) : 0.0);
                return 1;
            }
            if (eng.expert_cache().active_resident_count() != dyn_active_before) {
                std::fprintf(stderr, "FAIL [M10.4a-A2]: active_slots changed (%u != %u)\n",
                             eng.expert_cache().active_resident_count(), dyn_active_before);
                return 1;
            }
            if (!check_hw("m10_4a_a2")) return 1;
        }

        eng.set_online_lfu_enabled(saved_lfu);
    }

    // 4. Verify reset() cleanly restores pure-text mode (rope_pos_delta == 0, session_has_vision == false)
    if (!eng.reset_session() || eng.rope_pos_delta() != 0 || eng.session_has_vision()) {
        std::fprintf(stderr, "FAIL: reset did not clear vision state\n");
        return 1;
    }
    const std::vector<int32_t> text_ids = tok.encode("<|im_start|>user\nWhat is 7 * 8?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false, true);
    int32_t txt_tok = -1;
    xcal::DecodeOutputs txt_out{};
    txt_out.h_greedy_tokens = &txt_tok;
    if (!eng.prefill_tokens(text_ids.data(), static_cast<uint32_t>(text_ids.size()), &txt_out, nullptr, &err)) {
        std::fprintf(stderr, "FAIL post-vision pure-text prefill: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> txt_gen;
    int32_t cur = txt_tok;
    for (int s = 0; s < 16; ++s) {
        if (cur < 0 || tok.is_eog_token(cur)) break;
        txt_gen.push_back(cur);
        int32_t nxt = -1;
        xcal::DecodeOutputs d{};
        d.h_greedy_tokens = &nxt;
        if (!eng.forward_decode_tokens(&cur, 1U, &d, false, xcal::HcPrecisionMode::kAutoLlamaCpp, &err)) break;
        cur = nxt;
    }
    std::printf("\n[Post-Vision Pure-Text Sanity] reply: %s | active_slots=%u\n",
                tok.decode(txt_gen, true).c_str(), eng.expert_cache().active_resident_count());
    if (eng.expert_cache().active_resident_count() != dyn_active_before) {
        std::fprintf(stderr, "FAIL: Post-vision pure-text active_slots mismatch\n");
        return 1;
    }
    if (!check_hw("final")) return 1;

    std::printf("\n=== TEST_VISION_PARITY: PASS ===\n");
    return 0;
}
