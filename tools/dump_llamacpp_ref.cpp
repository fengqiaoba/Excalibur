#include "llama.h"
#include "llama-ext.h"
#include "fit.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "ref_dump_io.hpp"
#include "ref_prompts.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

enum class CaptureMode {
    NONE = 0,
    HEAD_ONLY,
    PREFILL_KEY,
    FULL_LAYERS
};

struct EvalCaptureState {
    CaptureMode mode = CaptureMode::NONE;
    fs::path out_dir;
    std::set<int> target_layers;
    bool dump_all_l_last = false;
    std::unordered_map<std::string, int> occ_counts;
    std::vector<xcal_ref::TensorRecord> records;
    std::vector<uint8_t> scratch_raw;
    int64_t saved_bytes = 0;

    void reset(CaptureMode m, const fs::path & dir, std::set<int> layers, bool all_l_last) {
        mode = m;
        out_dir = dir;
        target_layers = std::move(layers);
        dump_all_l_last = all_l_last;
        occ_counts.clear();
        records.clear();
        saved_bytes = 0;
        if (!dir.empty()) {
            fs::create_directories(dir);
        }
    }
};

static bool parse_layer_suffix(const std::string & name, std::string & stem, int & il) {
    auto pos = name.rfind('-');
    if (pos == std::string::npos || pos + 1 >= name.size()) {
        return false;
    }
    for (size_t i = pos + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return false;
        }
    }
    stem = name.substr(0, pos);
    il = std::atoi(name.c_str() + pos + 1);
    return true;
}

static bool is_head_global_name(const std::string & name) {
    return name == "h_nextn" || name == "result_norm" || name == "result_output";
}

static bool is_global_checkpoint(const std::string & name) {
    return name == "model.input_embed" || name == "ple_embd" || name == "ple_host_wait" ||
           name == "hc_init" || name == "mtp_h_input" || name == "mtp_h_input_dev" ||
           is_head_global_name(name);
}

static bool is_prefill_key_stem(const std::string & stem) {
    static const std::set<std::string> stems = {
        "ple_gate", "ple_gated_value", "ple_conv_out", "ple_mix",
        "hc_mixed", "linear_attn_out",
        "indexer_k_raw", "indexer_pool_k_new", "indexer_k", "indexer_q",
        "indexer_score", "indexer_top_k", "indexer_rows", "indexer_sel",
        "kq_mask_qsa", "kqv_out", "attn_output",
        "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights_norm", "ffn_moe_out",
        "ffn_out", "l_last"
    };
    return stems.count(stem) > 0;
}

static bool is_full_checkpoint_stem(const std::string & stem) {
    static const std::set<std::string> stems = {
        "hc_norm", "hc_inject", "hc_gate", "hc_mixed", "hc_combine",
        "ple_gate", "ple_gated_value", "ple_conv_out", "ple_mix",
        "linear_attn_qkv_mixed", "z", "beta", "beta_sigmoid", "alpha", "a_softplus", "gate",
        "conv_output_raw", "conv_output_silu", "q_conv", "k_conv", "v_conv",
        "state_predelta", "q_conv_predelta", "k_conv_predelta", "v_conv_predelta",
        "final_output", "linear_attn_out",
        "indexer_k_raw", "indexer_pool_k_new", "indexer_k", "indexer_q",
        "indexer_score", "indexer_top_k", "indexer_rows", "indexer_sel",
        "qsa_k_sel", "qsa_v_sel", "kq_mask_qsa",
        "Qcur_full", "Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "Vcur", "gate_reshaped",
        "kqv_out", "attn_pregate", "gate_sigmoid", "attn_gated", "attn_output",
        "ffn_shexp", "shared_expert_gate", "shared_expert_gate_sigmoid", "ffn_shexp_gated",
        "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights_norm", "ffn_moe_out",
        "ffn_out", "l_last",
        "mtp_tok_embd", "mtp_hnorm", "mtp_enorm", "mtp_eh_proj", "h_nextn"
    };
    return stems.count(stem) > 0;
}

static bool should_capture_name(const EvalCaptureState & st, const char * cname) {
    if (!cname || cname[0] == '\0' || st.mode == CaptureMode::NONE) {
        return false;
    }
    std::string name(cname);
    if (st.mode == CaptureMode::HEAD_ONLY) {
        return is_head_global_name(name);
    }
    if (is_global_checkpoint(name)) {
        return true;
    }
    std::string stem;
    int il = -1;
    if (!parse_layer_suffix(name, stem, il)) {
        return false;
    }
    if (st.dump_all_l_last && stem == "l_last") {
        return true;
    }
    if (st.target_layers.count(il) == 0) {
        return false;
    }
    if (st.mode == CaptureMode::FULL_LAYERS) {
        return is_full_checkpoint_stem(stem);
    }
    return is_prefill_key_stem(stem);
}

static bool ref_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<EvalCaptureState *>(user_data);
    if (!st || st->mode == CaptureMode::NONE) {
        return false;
    }
    const char * cname = ggml_get_name(t);
    if (ask) {
        return should_capture_name(*st, cname);
    }
    if (!should_capture_name(*st, cname)) {
        return true;
    }

    std::string base_name(cname);
    // Keep canonical name for ple_host_wait fallback if host_embd was active
    if (base_name == "ple_host_wait") {
        base_name = "ple_embd";
    }
    int occ = st->occ_counts[base_name]++;
    std::string logical_name = (occ == 0) ? base_name : (base_name + "#" + std::to_string(occ));

    xcal_ref::TensorRecord rec;
    if (xcal_ref::dump_ggml_tensor(t, st->out_dir, logical_name, occ, st->scratch_raw, rec)) {
        st->saved_bytes += rec.n_elem * (rec.dtype == "<i8" ? 8 : 4);
        st->records.push_back(std::move(rec));
    }
    return true;
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special = false) {
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, false);
    int32_t cap = std::max<int32_t>(1, -n + 8);
    std::vector<llama_token> toks(static_cast<size_t>(cap));
    int32_t got = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), cap, add_special, false);
    if (got < 0) {
        std::fprintf(stderr, "ERROR: llama_tokenize failed (got=%d)\n", got);
        std::exit(2);
    }
    toks.resize(static_cast<size_t>(got));
    return toks;
}

static std::string utf8_truncate(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s;
    }
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) {
        --n;
    }
    return s.substr(0, n);
}

static std::string detokenize_tokens(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string out;
    char buf[256];
    for (llama_token tok : toks) {
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        }
    }
    return out;
}

static int32_t argmax_f32(const float * x, int32_t n) {
    int32_t best = 0;
    float best_v = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best = i;
        }
    }
    return best;
}

static void eval_tokens_tgt(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        int32_t pos0,
        bool output_last_only,
        std::vector<float> * h_out_append,
        int32_t n_embd_out) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t n_tok = static_cast<int32_t>(tokens.size());
    for (int32_t i = 0; i < n_tok; ++i) {
        llama_pos p = pos0 + i;
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        if (idx < 0) {
            std::fprintf(stderr, "ERROR: llama_batch_ext_add_token failed at %d (%d)\n", i, idx);
            std::exit(3);
        }
        llama_batch_ext_set_pos(batch, idx, &p);
        bool want_out = !output_last_only || (i == n_tok - 1);
        llama_batch_ext_set_output_logits(batch, idx, want_out);
    }
    int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: llama_process(tgt) failed rc=%d (n_tok=%d, pos0=%d)\n", rc, n_tok, pos0);
        std::exit(4);
    }
    if (h_out_append) {
        const float * h = llama_get_embeddings_nextn(ctx);
        if (!h) {
            std::fprintf(stderr, "ERROR: llama_get_embeddings_nextn returned null\n");
            std::exit(5);
        }
        h_out_append->insert(h_out_append->end(), h, h + static_cast<size_t>(n_tok) * n_embd_out);
    }
}

static void run_mtp_case(
        llama_context * ctx_mtp,
        EvalCaptureState & cap,
        const fs::path & out_dir,
        const std::string & case_name,
        const std::string & desc,
        const std::vector<llama_token> & prefix_tokens,
        const std::vector<float> & prefix_h,
        llama_token draft_in_tok,
        int32_t n_embd_out,
        const std::set<int> & layers_mtp) {
    llama_memory_clear(llama_get_memory(ctx_mtp), true);
    const int32_t L = static_cast<int32_t>(prefix_tokens.size());
    std::vector<float> zero_h(static_cast<size_t>(n_embd_out), 0.0f);

    // 1. Replay prefix [0 .. L-1] into blk.40 KV & indexer cache
    cap.reset(CaptureMode::NONE, "", {}, false);
    {
        llama_batch_ext * b = llama_batch_ext_init(ctx_mtp);
        for (int32_t i = 0; i < L; ++i) {
            llama_pos p = i;
            int32_t idx = llama_batch_ext_add_token(b, 0, prefix_tokens[static_cast<size_t>(i)]);
            llama_batch_ext_set_pos(b, idx, &p);
            const float * h_row = (i == 0) ? zero_h.data() : (prefix_h.data() + static_cast<size_t>(i - 1) * n_embd_out);
            llama_batch_ext_set_embd_token(b, idx, {h_row, 1, static_cast<size_t>(n_embd_out)});
            llama_batch_ext_set_output_logits(b, idx, false);
        }
        int32_t rc = llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (rc != 0) {
            std::fprintf(stderr, "ERROR: llama_process(ctx_mtp prefix) failed rc=%d\n", rc);
            std::exit(6);
        }
    }

    // 2. Run 1-token MTP draft prediction step at pos = L with h_{L-1} and tok_pred
    cap.reset(CaptureMode::FULL_LAYERS, out_dir, layers_mtp, false);
    {
        llama_batch_ext * b = llama_batch_ext_init(ctx_mtp);
        llama_pos p = L;
        int32_t idx = llama_batch_ext_add_token(b, 0, draft_in_tok);
        llama_batch_ext_set_pos(b, idx, &p);
        const float * h_row = prefix_h.data() + static_cast<size_t>(L - 1) * n_embd_out;
        llama_batch_ext_set_embd_token(b, idx, {h_row, 1, static_cast<size_t>(n_embd_out)});
        llama_batch_ext_set_output_logits(b, idx, true);
        int32_t rc = llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (rc != 0) {
            std::fprintf(stderr, "ERROR: llama_process(ctx_mtp step) failed rc=%d\n", rc);
            std::exit(7);
        }
    }
    cap.mode = CaptureMode::NONE;
    xcal_ref::write_case_manifest(out_dir, case_name, desc, {draft_in_tok}, L, L + 1, cap.records);
    std::printf("[MTP] %-26s L=%d tensors=%zu (%.2f MiB)\n",
                case_name.c_str(), L, cap.records.size(), cap.saved_bytes / (1024.0 * 1024.0));
}

static void run_short_case_with_decode_and_mtp(
        llama_context * ctx_tgt,
        llama_context * ctx_mtp,
        const llama_vocab * vocab,
        EvalCaptureState & cap,
        const fs::path & base_dir,
        const std::string & name,
        const std::string & desc,
        const std::vector<llama_token> & tokens,
        int32_t n_embd_out,
        int32_t n_vocab,
        bool with_mtp) {
    const std::set<int> trunk_layers = {0, 1, 3, 39};
    const std::set<int> mtp_layers = {40};

    // Prefill pass
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    std::vector<float> h_hist;
    h_hist.reserve(tokens.size() * static_cast<size_t>(n_embd_out));
    cap.reset(CaptureMode::FULL_LAYERS, base_dir / name, trunk_layers, true);
    eval_tokens_tgt(ctx_tgt, tokens, 0, true, &h_hist, n_embd_out);
    cap.mode = CaptureMode::NONE;

    const float * logits = llama_get_logits_ith(ctx_tgt, -1);
    const llama_token next_tok = argmax_f32(logits, n_vocab);
    const int32_t L = static_cast<int32_t>(tokens.size());
    xcal_ref::write_case_manifest(base_dir / name, name, desc, tokens, 0, L, cap.records);
    std::printf("[CASE] %-25s T=%d tensors=%zu next_tok=%d (%.2f MiB)\n",
                name.c_str(), L, cap.records.size(), next_tok, cap.saved_bytes / (1024.0 * 1024.0));

    // Single-token decode step at pos = L
    const std::string dec_name = name + "_decode";
    cap.reset(CaptureMode::FULL_LAYERS, base_dir / dec_name, trunk_layers, false);
    eval_tokens_tgt(ctx_tgt, {next_tok}, L, true, nullptr, n_embd_out);
    cap.mode = CaptureMode::NONE;
    xcal_ref::write_case_manifest(base_dir / dec_name, dec_name, desc + " (1-tok decode)", {next_tok}, L, L + 1, cap.records);
    std::printf("[CASE] %-25s T=1 pos=%d tensors=%zu (%.2f MiB)\n",
                dec_name.c_str(), L, cap.records.size(), cap.saved_bytes / (1024.0 * 1024.0));

    if (with_mtp && ctx_mtp) {
        run_mtp_case(ctx_mtp, cap, base_dir / (name + "_mtp"), name + "_mtp",
                     desc + " (blk.40 MTP)", tokens, h_hist, next_tok, n_embd_out, mtp_layers);
    }
    (void) vocab;
}

static void run_qsa_boundary_suite(
        llama_context * ctx_tgt,
        llama_context * ctx_mtp,
        const llama_vocab * vocab,
        EvalCaptureState & cap,
        const fs::path & base_dir,
        int32_t n_embd_out,
        int32_t n_vocab) {
    std::vector<llama_token> long_toks = tokenize_text(vocab, xcal_ref::seq4_qsa_source_text(), false);
    if (long_toks.size() < 2100) {
        std::fprintf(stderr, "ERROR: seq4 source tokenized to %zu < 2100 tokens\n", long_toks.size());
        std::exit(8);
    }
    long_toks.resize(2100);
    const std::set<int> trunk_layers = {0, 1, 3, 39};

    // 4a. Full 2100-token prefill (crosses L > 2051 in one ubatch)
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    std::vector<float> h_hist_2100;
    cap.reset(CaptureMode::PREFILL_KEY, base_dir / "seq4_qsa_prefill_2100", trunk_layers, false);
    eval_tokens_tgt(ctx_tgt, long_toks, 0, true, &h_hist_2100, n_embd_out);
    cap.mode = CaptureMode::NONE;
    const float * logits_2100 = llama_get_logits_ith(ctx_tgt, -1);
    const llama_token pred_2100 = argmax_f32(logits_2100, n_vocab);
    xcal_ref::write_case_manifest(
        base_dir / "seq4_qsa_prefill_2100", "seq4_qsa_prefill_2100",
        "2100-token prefill crossing L > 2051 QSA Top-512 boundary", long_toks, 0, 2100, cap.records);
    std::printf("[CASE] %-25s T=2100 tensors=%zu pred=%d (%.2f MiB)\n",
                "seq4_qsa_prefill_2100", cap.records.size(), pred_2100, cap.saved_bytes / (1024.0 * 1024.0));

    // 4b. Decode at exact boundary L = 2051 (<= 2051) and L = 2100 (> 2051)
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    cap.reset(CaptureMode::NONE, "", {}, false);
    std::vector<llama_token> prefix_2050(long_toks.begin(), long_toks.begin() + 2050);
    eval_tokens_tgt(ctx_tgt, prefix_2050, 0, true, nullptr, n_embd_out);

    // Step at pos=2050 -> n_kv = 2051 (<= 2051)
    cap.reset(CaptureMode::FULL_LAYERS, base_dir / "seq4_qsa_decode_le2051", trunk_layers, false);
    eval_tokens_tgt(ctx_tgt, {long_toks[2050]}, 2050, true, nullptr, n_embd_out);
    cap.mode = CaptureMode::NONE;
    xcal_ref::write_case_manifest(
        base_dir / "seq4_qsa_decode_le2051", "seq4_qsa_decode_le2051",
        "1-token decode at L=2051 (QSA short-context all-blocks path)", {long_toks[2050]}, 2050, 2051, cap.records);
    std::printf("[CASE] %-25s T=1 n_kv=2051 tensors=%zu (%.2f MiB)\n",
                "seq4_qsa_decode_le2051", cap.records.size(), cap.saved_bytes / (1024.0 * 1024.0));

    // Advance pos 2051..2098 (48 tokens)
    cap.reset(CaptureMode::NONE, "", {}, false);
    std::vector<llama_token> mid_48(long_toks.begin() + 2051, long_toks.begin() + 2099);
    eval_tokens_tgt(ctx_tgt, mid_48, 2051, true, nullptr, n_embd_out);

    // Step at pos=2099 -> n_kv = 2100 (> 2051, Top-512 Lightning Indexer)
    cap.reset(CaptureMode::FULL_LAYERS, base_dir / "seq4_qsa_decode_gt2051", trunk_layers, false);
    eval_tokens_tgt(ctx_tgt, {long_toks[2099]}, 2099, true, nullptr, n_embd_out);
    cap.mode = CaptureMode::NONE;
    xcal_ref::write_case_manifest(
        base_dir / "seq4_qsa_decode_gt2051", "seq4_qsa_decode_gt2051",
        "1-token decode at L=2100 (QSA Top-512 block-sparse path)", {long_toks[2099]}, 2099, 2100, cap.records);
    std::printf("[CASE] %-25s T=1 n_kv=2100 tensors=%zu (%.2f MiB)\n",
                "seq4_qsa_decode_gt2051", cap.records.size(), cap.saved_bytes / (1024.0 * 1024.0));

    if (ctx_mtp) {
        run_mtp_case(ctx_mtp, cap, base_dir / "seq4_qsa_mtp", "seq4_qsa_mtp",
                     "blk.40 MTP at L=2100 (QSA Top-512 in MTP layer)", long_toks, h_hist_2100, pred_2100, n_embd_out, {40});
    }
}

static void run_greedy20_suite(
        llama_context * ctx_tgt,
        const llama_vocab * vocab,
        EvalCaptureState & cap,
        const fs::path & base_dir,
        int32_t n_embd_out,
        int32_t n_vocab) {
    const fs::path gdir = base_dir / "greedy20";
    fs::create_directories(gdir);
    const auto prompts = xcal_ref::greedy20_prompts();

    std::ofstream mf(gdir / "greedy20_manifest.json", std::ios::trunc);
    mf << "{\n  \"n_prompts\": " << prompts.size() << ",\n  \"n_greedy_steps\": 64,\n  \"prompts\": [\n";

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto & pr = prompts[pi];
        const fs::path pdir = gdir / pr.id;
        fs::create_directories(pdir);

        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        std::vector<llama_token> ptoks = tokenize_text(vocab, pr.text, false);

        cap.reset(CaptureMode::HEAD_ONLY, pdir, {}, false);
        eval_tokens_tgt(ctx_tgt, ptoks, 0, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;

        const float * logits0 = llama_get_logits_ith(ctx_tgt, -1);
        std::vector<int32_t> ptoks_i32(ptoks.begin(), ptoks.end());
        xcal_ref::write_npy_file(pdir / "prompt_tokens.npy", "<i4", {static_cast<int64_t>(ptoks_i32.size())},
                                 ptoks_i32.data(), ptoks_i32.size() * sizeof(int32_t));
        xcal_ref::write_npy_file(pdir / "step0_logits.npy", "<f4", {n_vocab},
                                 logits0, static_cast<size_t>(n_vocab) * sizeof(float));

        std::vector<int32_t> gen_toks;
        gen_toks.reserve(64);
        llama_token cur = argmax_f32(logits0, n_vocab);
        gen_toks.push_back(cur);

        int32_t pos = static_cast<int32_t>(ptoks.size());
        for (int step = 1; step < 64; ++step) {
            eval_tokens_tgt(ctx_tgt, {cur}, pos++, true, nullptr, n_embd_out);
            const float * lg = llama_get_logits_ith(ctx_tgt, -1);
            cur = argmax_f32(lg, n_vocab);
            gen_toks.push_back(cur);
        }

        xcal_ref::write_npy_file(pdir / "greedy_64_tokens.npy", "<i4", {64},
                                 gen_toks.data(), gen_toks.size() * sizeof(int32_t));
        xcal_ref::write_case_manifest(pdir, pr.id, pr.text, ptoks, 0, pos, cap.records);

        std::vector<llama_token> gen_ltoks(gen_toks.begin(), gen_toks.end());
        std::string gen_text = detokenize_tokens(vocab, gen_ltoks);
        mf << "    {\"id\": \"" << xcal_ref::json_escape(pr.id) << "\", "
           << "\"category\": \"" << xcal_ref::json_escape(pr.category) << "\", "
           << "\"n_prompt_tokens\": " << ptoks.size() << ", "
           << "\"step0_argmax\": " << gen_toks[0] << ", "
           << "\"generated_preview\": \"" << xcal_ref::json_escape(utf8_truncate(gen_text, 120)) << "\"}";
        if (pi + 1 < prompts.size()) mf << ",";
        mf << "\n";
        std::printf("[GREEDY %02zu/20] %-18s n_prompt=%3zu step0_tok=%d\n",
                    pi + 1, pr.id.c_str(), ptoks.size(), gen_toks[0]);
    }
    mf << "  ]\n}\n";
}

} // namespace

int main(int argc, char ** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    const std::string model_dir = env_or("XCAL_MODEL_DIR", "./models");
    std::string model_path = model_dir + "/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf";
    std::string out_dir = env_or("XCAL_REF_DIR", "./ref_dumps");
    std::string mode = "layers"; // "layers" | "greedy20" | "head_only_seq1"
    int32_t force_ngl = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "-m" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "-o" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--ngl" && i + 1 < argc) {
            force_ngl = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "Usage: %s [-m model.gguf] [-o ref_dumps] [--mode layers|greedy20|head_only_seq1] [--ngl N]\n", argv[0]);
            return 1;
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    llama_backend_init();

    const bool need_mtp = (mode == "layers");
    auto mparams = llama_model_default_params();
    mparams.load_mtp = true;

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = 4096;
    cparams.n_ubatch = 2560;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 1;
    cparams.n_outputs_max = 1;
    cparams.n_outputs_max_per_seq = 1;
    cparams.n_threads = 14;
    cparams.n_threads_batch = 14;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.moe_cache_reserve_mib = 512;
    cparams.defer_reserve = need_mtp;

    auto mparams_dft = llama_model_default_params();
    mparams_dft.load_mtp = true;
    auto cparams_dft = cparams;
    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_ubatch = 1024;
    cparams_dft.n_rs_seq = 0;
    cparams_dft.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
    cparams_dft.defer_reserve = false;

    std::vector<float> tensor_split(llama_max_devices(), 0.0f);
    std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    std::vector<size_t> margins(llama_max_devices(), 512ULL * 1024 * 1024);

    const common_fit_extra_model extra = {model_path.c_str(), &mparams_dft, &cparams_dft, true};
    if (force_ngl >= 0) {
        mparams.n_gpu_layers = force_ngl;
        if (force_ngl == 0) {
            cparams.offload_kqv = false;
            cparams.op_offload = false;
            cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
        }
    } else {
        auto fit_rc = common_fit_params(
            model_path.c_str(), &mparams, &cparams,
            tensor_split.data(), tbo.data(), margins.data(),
            4096, need_mtp ? &extra : nullptr, GGML_LOG_LEVEL_ERROR);
        std::printf("[INIT] common_fit_params status=%d ngl=%d\n", static_cast<int>(fit_rc), mparams.n_gpu_layers);
    }

    EvalCaptureState cap;
    cparams.cb_eval = ref_cb_eval;
    cparams.cb_eval_user_data = &cap;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 10;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t n_embd_out = llama_model_n_embd_out(model);
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_nextn = llama_model_n_layer_nextn(model);
    std::printf("[MODEL] n_vocab=%d n_embd=%d n_embd_out=%d n_layer=%d n_nextn=%d vocab_eos=%d\n",
                n_vocab, n_embd, n_embd_out, n_layer, n_nextn, llama_vocab_eos(vocab));

    llama_context * ctx_tgt = llama_init_from_model(model, cparams);
    if (!ctx_tgt) {
        std::fprintf(stderr, "ERROR: llama_init_from_model(ctx_tgt) failed\n");
        return 11;
    }
    llama_set_embeddings_nextn(ctx_tgt, true, false);

    llama_context * ctx_mtp = nullptr;
    if (need_mtp) {
        cparams_dft.ctx_other = ctx_tgt;
        cparams_dft.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
        cparams_dft.defer_reserve = false;
        cparams_dft.cb_eval = ref_cb_eval;
        cparams_dft.cb_eval_user_data = &cap;
        ctx_mtp = llama_init_from_model(model, cparams_dft);
        if (!ctx_mtp) {
            std::fprintf(stderr, "ERROR: llama_init_from_model(ctx_mtp) failed\n");
            return 12;
        }
        llama_reserve_pending(ctx_tgt);
        std::printf("[INIT] ctx_mtp initialized (CPU BF16 blk.40 experts) + ctx_tgt reserved\n");
    }

    fs::path base_dir(out_dir);
    fs::create_directories(base_dir);

    if (mode == "layers") {
        // 1. Pure Chinese
        auto tok_zh = tokenize_text(vocab, xcal_ref::seq1_zh_text(), false);
        run_short_case_with_decode_and_mtp(
            ctx_tgt, ctx_mtp, vocab, cap, base_dir,
            "seq1_zh", "Pure Chinese sequence", tok_zh, n_embd_out, n_vocab, true);

        // 2. C++ Code
        auto tok_cpp = tokenize_text(vocab, xcal_ref::seq2_cpp_text(), false);
        run_short_case_with_decode_and_mtp(
            ctx_tgt, ctx_mtp, vocab, cap, base_dir,
            "seq2_cpp", "C++20/HIP kernel code sequence", tok_cpp, n_embd_out, n_vocab, true);

        // 3. Explicit 248044 (<|endoftext|>) PLE reset sequence
        auto parts = xcal_ref::seq3_ple_eos_parts();
        auto tok_p1 = tokenize_text(vocab, parts.first, false);
        auto tok_p2 = tokenize_text(vocab, parts.second, false);
        std::vector<llama_token> tok_ple = tok_p1;
        tok_ple.push_back(248044);
        tok_ple.insert(tok_ple.end(), tok_p2.begin(), tok_p2.end());
        run_short_case_with_decode_and_mtp(
            ctx_tgt, ctx_mtp, vocab, cap, base_dir,
            "seq3_ple_eos", "Sequence with explicit 248044 <|endoftext|> triggering PLE reset",
            tok_ple, n_embd_out, n_vocab, false);

        // Also test 1-token decode immediately after 248044
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        std::vector<llama_token> pre_eos = tok_p1;
        pre_eos.push_back(248044);
        cap.reset(CaptureMode::NONE, "", {}, false);
        eval_tokens_tgt(ctx_tgt, pre_eos, 0, true, nullptr, n_embd_out);
        cap.reset(CaptureMode::FULL_LAYERS, base_dir / "seq3_ple_eos_after1", {0, 1, 3, 39}, false);
        eval_tokens_tgt(ctx_tgt, {tok_p2[0]}, static_cast<int32_t>(pre_eos.size()), true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            base_dir / "seq3_ple_eos_after1", "seq3_ple_eos_after1",
            "1-token decode immediately following 248044 <|endoftext|>",
            {tok_p2[0]}, static_cast<int32_t>(pre_eos.size()), static_cast<int32_t>(pre_eos.size() + 1), cap.records);

        // 4. QSA L=2100 boundary sequence (both L<=2051 and L>2051)
        run_qsa_boundary_suite(ctx_tgt, ctx_mtp, vocab, cap, base_dir, n_embd_out, n_vocab);
    } else if (mode == "greedy20") {
        // 5. 20-prompt greedy-64 + step-0 FP32 logits benchmark set
        run_greedy20_suite(ctx_tgt, vocab, cap, base_dir, n_embd_out, n_vocab);

        // Also capture default-fused head check on seq1_zh & seq4_qsa_decode_gt2051 for consistency check
        const fs::path fdir = base_dir / "fused_check";
        auto tok_zh = tokenize_text(vocab, xcal_ref::seq1_zh_text(), false);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::HEAD_ONLY, fdir / "seq1_zh", {}, false);
        eval_tokens_tgt(ctx_tgt, tok_zh, 0, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            fdir / "seq1_zh", "fused_seq1_zh", "Default fused head outputs for seq1_zh",
            tok_zh, 0, static_cast<int32_t>(tok_zh.size()), cap.records);

        std::vector<llama_token> long_toks = tokenize_text(vocab, xcal_ref::seq4_qsa_source_text(), false);
        long_toks.resize(2100);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::NONE, "", {}, false);
        std::vector<llama_token> p2099(long_toks.begin(), long_toks.begin() + 2099);
        eval_tokens_tgt(ctx_tgt, p2099, 0, true, nullptr, n_embd_out);
        cap.reset(CaptureMode::HEAD_ONLY, fdir / "seq4_qsa_decode_gt2051", {}, false);
        eval_tokens_tgt(ctx_tgt, {long_toks[2099]}, 2099, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            fdir / "seq4_qsa_decode_gt2051", "fused_seq4_qsa_decode_gt2051",
            "Default fused head outputs for seq4 decode L=2100", {long_toks[2099]}, 2099, 2100, cap.records);
    } else if (mode == "head_only_seq1") {
        auto tok_zh = tokenize_text(vocab, xcal_ref::seq1_zh_text(), false);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::HEAD_ONLY, base_dir, {}, false);
        eval_tokens_tgt(ctx_tgt, tok_zh, 0, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            base_dir, "head_only_seq1", "Ablation head outputs for seq1_zh",
            tok_zh, 0, static_cast<int32_t>(tok_zh.size()), cap.records);
    } else if (mode == "layers_seq1") {
        auto tok_zh = tokenize_text(vocab, xcal_ref::seq1_zh_text(), false);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::FULL_LAYERS, base_dir, {0, 1, 3, 39}, true);
        eval_tokens_tgt(ctx_tgt, tok_zh, 0, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            base_dir, "layers_seq1", "Layer-by-layer ablation for seq1_zh",
            tok_zh, 0, static_cast<int32_t>(tok_zh.size()), cap.records);
    } else if (mode == "fused_check") {
        auto tok_zh = tokenize_text(vocab, xcal_ref::seq1_zh_text(), false);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::HEAD_ONLY, base_dir / "seq1_zh", {}, false);
        eval_tokens_tgt(ctx_tgt, tok_zh, 0, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            base_dir / "seq1_zh", "fused_seq1_zh", "Head outputs for seq1_zh",
            tok_zh, 0, static_cast<int32_t>(tok_zh.size()), cap.records);

        std::vector<llama_token> long_toks = tokenize_text(vocab, xcal_ref::seq4_qsa_source_text(), false);
        long_toks.resize(2100);
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        cap.reset(CaptureMode::NONE, "", {}, false);
        std::vector<llama_token> p2099(long_toks.begin(), long_toks.begin() + 2099);
        eval_tokens_tgt(ctx_tgt, p2099, 0, true, nullptr, n_embd_out);
        cap.reset(CaptureMode::HEAD_ONLY, base_dir / "seq4_qsa_decode_gt2051", {}, false);
        eval_tokens_tgt(ctx_tgt, {long_toks[2099]}, 2099, true, nullptr, n_embd_out);
        cap.mode = CaptureMode::NONE;
        xcal_ref::write_case_manifest(
            base_dir / "seq4_qsa_decode_gt2051", "fused_seq4_qsa_decode_gt2051",
            "Head outputs for seq4 decode L=2100", {long_toks[2099]}, 2099, 2100, cap.records);
    }

    if (ctx_mtp) llama_free(ctx_mtp);
    llama_free(ctx_tgt);
    llama_model_free(model);
    llama_backend_free();

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[DONE] mode=%s elapsed=%.2fs\n", mode.c_str(), elapsed_s);
    return 0;
}
