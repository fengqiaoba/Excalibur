#include "xcal/prefill_pipeline.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace xcal {

namespace {

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

bool check_hip_err(hipError_t err, const char* op, std::string* err_out) {
    if (err == hipSuccess) {
        return true;
    }
    return set_err(err_out, std::string(op) + " failed: " + hipGetErrorString(err));
}

const PackTensorDesc* require_tensor(const PackLoader& pack,
                                     const std::string& name,
                                     std::string* err_out) {
    const PackTensorDesc* td = pack.find_tensor(name);
    if (td == nullptr) {
        set_err(err_out, "Missing tensor in .xcal pack: " + name);
        return nullptr;
    }
    if (static_cast<PackFileKind>(td->file_kind) != PackFileKind::kDenseGpu) {
        set_err(err_out, "Tensor is not in dense_gpu.xcal: " + name);
        return nullptr;
    }
    return td;
}

const void* dense_ptr(const uint8_t* d_dense_base, const PackTensorDesc& td) noexcept {
    return d_dense_base + td.data_offset;
}

Q8_0SView dense_q8_view(const uint8_t* d_dense_base, const PackTensorDesc& td) noexcept {
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(d_dense_base + td.data_offset);
    v.d_plane = reinterpret_cast<const fp16_t*>(d_dense_base + td.scale_offset);
    v.cols = static_cast<uint32_t>(td.ne[0]);
    v.rows = static_cast<uint32_t>(td.ne[1]);
    return v;
}

bool load_hc_weights(const PackLoader& pack,
                     const uint8_t* d_dense_base,
                     const std::string& prefix,
                     bool has_inject,
                     HcMixWeightsGpu* out,
                     std::string* err_out) {
    const auto* td_norm = require_tensor(pack, prefix + "_norm.weight", err_out);
    const std::string down_name = has_inject ? (prefix + "_down_inject.weight")
                                             : (prefix + "_down.weight");
    const auto* td_down = require_tensor(pack, down_name, err_out);
    const auto* td_up = require_tensor(pack, prefix + "_up.weight", err_out);
    if (td_norm == nullptr || td_down == nullptr || td_up == nullptr) {
        return false;
    }

    out->w_norm_f32 = static_cast<const float*>(dense_ptr(d_dense_base, *td_norm));
    out->has_inject = has_inject;

    const DType down_dt = static_cast<DType>(td_down->dtype);
    if (down_dt == DType::kQ8_0S) {
        out->down_is_bf16 = false;
        out->w_down_inject_q8 = dense_q8_view(d_dense_base, *td_down);
    } else if (down_dt == DType::kBF16) {
        out->down_is_bf16 = true;
        out->w_down_inject_bf16 = static_cast<const bf16_t*>(dense_ptr(d_dense_base, *td_down));
    } else {
        return set_err(err_out, "Unsupported dtype for " + down_name);
    }

    const DType up_dt = static_cast<DType>(td_up->dtype);
    if (up_dt == DType::kBF16) {
        out->up_is_q8 = false;
        out->w_up_bf16 = static_cast<const bf16_t*>(dense_ptr(d_dense_base, *td_up));
    } else if (up_dt == DType::kQ8_0S) {
        out->up_is_q8 = true;
        out->w_up_q8 = dense_q8_view(d_dense_base, *td_up);
    } else {
        return set_err(err_out, "Unsupported dtype for " + prefix + "_up.weight");
    }
    return true;
}

int32_t gdn_slot_index(uint32_t layer_idx) noexcept {
    if (!is_gdn_layer(layer_idx)) {
        return -1;
    }
    return static_cast<int32_t>((layer_idx / kFullAttnInterval) * 3U +
                                (layer_idx % kFullAttnInterval));
}

int32_t qsa_slot_index(uint32_t layer_idx) noexcept {
    if (layer_idx >= kNumBackboneLayers || !is_qsa_layer(layer_idx)) {
        return -1;
    }
    return static_cast<int32_t>(layer_idx / kFullAttnInterval);
}

int32_t argmax_f32_min_id(const float* logits, uint32_t n) noexcept {
    int32_t best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

}  // namespace

// ============================================================================
// Pack-to-Views Weight Binder & Chunk Size Recommender
// ============================================================================

bool populate_prefill_weights_from_pack(const PackLoader& pack,
                                        const uint8_t* device_dense_base,
                                        PrefillEngineViews* out_views,
                                        std::string* err_out) {
    if (!pack.is_open() || device_dense_base == nullptr || out_views == nullptr) {
        return set_err(err_out, "populate_prefill_weights_from_pack: invalid arguments");
    }

    out_views->device_dense_base = device_dense_base;
    out_views->pack = &pack;

    for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        PrefillLayerWeightsGpu& lw = out_views->layers[il];

        if (!load_hc_weights(pack, device_dense_base, pfx + "hc_attn", true, &lw.hc_attn, err_out) ||
            !load_hc_weights(pack, device_dense_base, pfx + "hc_ffn", true, &lw.hc_ffn, err_out)) {
            return false;
        }

        const auto* td_gate_inp = require_tensor(pack, pfx + "ffn_gate_inp.weight", err_out);
        const auto* td_shexp_inp = require_tensor(pack, pfx + "ffn_gate_inp_shexp.weight", err_out);
        const auto* td_shexp_gu = require_tensor(pack, pfx + "ffn_gate_up_shexp.weight", err_out);
        const auto* td_shexp_dn = require_tensor(pack, pfx + "ffn_down_shexp.weight", err_out);
        if (!td_gate_inp || !td_shexp_inp || !td_shexp_gu || !td_shexp_dn) {
            return false;
        }
        lw.w_ffn_gate_inp_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_gate_inp));
        lw.w_shexp_gate_inp_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_shexp_inp));
        lw.w_shexp_gate_up_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_shexp_gu));
        lw.w_shexp_down_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_shexp_dn));

        if (has_ple_inject(il)) {
            const auto* td_pk = require_tensor(pack, pfx + "ple_key.weight", err_out);
            const auto* td_pv = require_tensor(pack, pfx + "ple_value.weight", err_out);
            const auto* td_nk = require_tensor(pack, pfx + "ple_norm_key.weight", err_out);
            const auto* td_nq = require_tensor(pack, pfx + "ple_norm_query.weight", err_out);
            const auto* td_nc = require_tensor(pack, pfx + "ple_norm_conv.weight", err_out);
            const auto* td_cv = require_tensor(pack, pfx + "ple_conv1d.weight", err_out);
            if (!td_pk || !td_pv || !td_nk || !td_nq || !td_nc || !td_cv) {
                return false;
            }
            out_views->ple_weights.w_key_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_pk));
            out_views->ple_weights.w_value_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_pv));
            out_views->ple_weights.w_norm_key_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_nk));
            out_views->ple_weights.w_norm_query_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_nq));
            out_views->ple_weights.w_norm_conv_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_nc));
            out_views->ple_weights.w_conv1d_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_cv));
        }

        if (is_gdn_layer(il)) {
            const auto* td_qkvg = require_tensor(pack, pfx + "attn_qkv_gate.weight", err_out);
            const auto* td_ba = require_tensor(pack, pfx + "ssm_beta_alpha.weight", err_out);
            const auto* td_out = require_tensor(pack, pfx + "ssm_out.weight", err_out);
            const auto* td_conv = require_tensor(pack, pfx + "ssm_conv1d.weight", err_out);
            const auto* td_dt = require_tensor(pack, pfx + "ssm_dt.bias", err_out);
            const auto* td_a = require_tensor(pack, pfx + "ssm_a", err_out);
            const auto* td_norm = require_tensor(pack, pfx + "ssm_norm.weight", err_out);
            if (!td_qkvg || !td_ba || !td_out || !td_conv || !td_dt || !td_a || !td_norm) {
                return false;
            }
            lw.gdn.w_qkv_gate_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_qkvg));
            lw.gdn.w_beta_alpha_q8 = dense_q8_view(device_dense_base, *td_ba);
            lw.gdn.w_ssm_out_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_out));
            lw.gdn.w_conv1d_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_conv));
            lw.gdn.w_dt_bias_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_dt));
            lw.gdn.w_ssm_a_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_a));
            lw.gdn.w_ssm_norm_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_norm));
        } else {
            const auto* td_qg = require_tensor(pack, pfx + "attn_q.weight", err_out);
            const auto* td_k = require_tensor(pack, pfx + "attn_k.weight", err_out);
            const auto* td_v = require_tensor(pack, pfx + "attn_v.weight", err_out);
            const auto* td_iq = require_tensor(pack, pfx + "indexer.q_proj.weight", err_out);
            const auto* td_ik = require_tensor(pack, pfx + "indexer.k_proj.weight", err_out);
            const auto* td_out = require_tensor(pack, pfx + "attn_output.weight", err_out);
            const auto* td_qn = require_tensor(pack, pfx + "attn_q_norm.weight", err_out);
            const auto* td_kn = require_tensor(pack, pfx + "attn_k_norm.weight", err_out);
            const auto* td_iqn = require_tensor(pack, pfx + "indexer.q_norm.weight", err_out);
            const auto* td_ikn = require_tensor(pack, pfx + "indexer.k_norm.weight", err_out);
            if (!td_qg || !td_k || !td_v || !td_iq || !td_ik ||
                !td_out || !td_qn || !td_kn || !td_iqn || !td_ikn) {
                return false;
            }
            lw.qsa.w_q_gate_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_qg));
            lw.qsa.w_k_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_k));
            lw.qsa.w_v_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_v));
            lw.qsa.w_idx_q_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_iq));
            lw.qsa.w_idx_k_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_ik));
            lw.qsa.w_out_bf16 = static_cast<const bf16_t*>(dense_ptr(device_dense_base, *td_out));
            lw.qsa.w_q_norm_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_qn));
            lw.qsa.w_k_norm_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_kn));
            lw.qsa.w_idx_q_norm_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_iqn));
            lw.qsa.w_idx_k_norm_f32 = static_cast<const float*>(dense_ptr(device_dense_base, *td_ikn));
        }
    }

    if (!load_hc_weights(pack, device_dense_base, "output_hc", false, &out_views->output_hc, err_out)) {
        return false;
    }
    const auto* td_lm = require_tensor(pack, "output.weight", err_out);
    if (td_lm == nullptr) {
        return false;
    }
    out_views->output_lm_head_q8 = dense_q8_view(device_dense_base, *td_lm);
    return true;
}

uint32_t recommend_prefill_chunk_tokens(uint32_t max_ctx,
                                        std::size_t free_vram_bytes,
                                        std::size_t safety_margin_bytes) noexcept {
    constexpr std::array<uint32_t, 4> kCandidates = {1024U, 512U, 256U, 128U};
    for (uint32_t chunk : kCandidates) {
        PrefillPipelineConfig probe{};
        probe.max_chunk_tokens = chunk;
        probe.max_ctx = max_ctx;
        const std::size_t need = PrefillPipeline::total_required_vram_bytes(probe);
        if (free_vram_bytes >= need + safety_margin_bytes) {
            return chunk;
        }
    }
    return 0U;
}

// ============================================================================
// PrefillScratchLayout Binding
// ============================================================================

bool PrefillScratchLayout::bind_vram(void* dev_buf,
                                     std::size_t buf_bytes,
                                     uint32_t max_chunk,
                                     uint32_t max_ctx_len,
                                     uint32_t max_macro) noexcept {
    if (dev_buf == nullptr || max_chunk == 0U || max_ctx_len == 0U) {
        return false;
    }
    const uint32_t eff_macro = (max_macro > max_chunk) ? max_macro : max_chunk;
    const std::size_t need = required_vram_bytes(max_chunk, max_ctx_len, eff_macro);
    if (buf_bytes < need) {
        return false;
    }

    auto* p = static_cast<uint8_t*>(dev_buf);
    auto take = [&](std::size_t bytes) -> void* {
        void* out = p;
        p += align_up(bytes, 128);
        return out;
    };

    const std::size_t c = max_chunk;
    d_res_hc = static_cast<float*>(take(c * kHcTotalWidth * sizeof(float)));
    d_hc_mixed = static_cast<float*>(take(c * kHiddenDim * sizeof(float)));
    d_hc_inject = static_cast<float*>(take(c * kHcStreams * sizeof(float)));
    d_sublayer_out = static_cast<float*>(take(c * kHiddenDim * sizeof(float)));
    d_attn_gated = static_cast<float*>(take(c * kAttnOutWidth * sizeof(float)));
    d_moe_out = static_cast<float*>(take(c * kHiddenDim * sizeof(float)));
    d_ffn_out = static_cast<float*>(take(c * kHiddenDim * sizeof(float)));
    d_tok_embd = d_ffn_out;  // Safe alias: tok_embd consumed before layer 0 FFN
    d_ple_embd = static_cast<float*>(take(c * kPleTotalDim * sizeof(float)));

    d_last_norm = static_cast<float*>(take(kHiddenDim * sizeof(float)));
    d_last_logits = static_cast<float*>(take(kVocabSize * sizeof(float)));
    d_head_q8 = static_cast<int8_t*>(take(kHiddenDim * sizeof(int8_t)));
    d_head_d = static_cast<float*>(take((kHiddenDim / kQ8BlockSize) * sizeof(float)));
    d_inp_pos_4d_scratch = static_cast<int32_t*>(take(4U * c * sizeof(int32_t)));

    const std::size_t hc_bytes = align_up(HcMixWorkspaceGpu::required_bytes(max_chunk), 128);
    void* hc_buf = take(hc_bytes);
    if (!hc_ws.bind(hc_buf, hc_bytes, max_chunk)) {
        return false;
    }

    // Mutually exclusive sublayer workspaces overlaid on one aligned slab
    const std::size_t ov_bytes = overlay_bytes(max_chunk, max_ctx_len, eff_macro);
    void* ov_buf = take(ov_bytes);
    d_hc_gate_scratch = static_cast<float*>(ov_buf);
    if (!ple_ws.bind(ov_buf, ov_bytes, max_chunk) ||
        !gdn_ws.bind(ov_buf, ov_bytes, max_chunk) ||
        !qsa_ws.bind(ov_buf, ov_bytes, max_chunk, max_ctx_len) ||
        !moe_ws.bind(ov_buf, ov_bytes, max_chunk)) {
        return false;
    }

    if (eff_macro > max_chunk) {
        const std::size_t m = eff_macro;
        d_res_hc_macro = static_cast<float*>(take(m * kHcTotalWidth * sizeof(float)));
        d_ple_embd_macro = static_cast<float*>(take(m * kPleTotalDim * sizeof(float)));
        d_hc_inject_macro = static_cast<float*>(take(m * kHcStreams * sizeof(float)));
        d_ffn_out_macro = static_cast<float*>(take(m * kHiddenDim * sizeof(float)));
        d_x_qs_macro = static_cast<int8_t*>(take(m * kHiddenDim * sizeof(int8_t)));
        d_x_d_macro = static_cast<float*>(take(m * (kHiddenDim / kQ8BlockSize) * sizeof(float)));
        d_topk_ids_macro = static_cast<int32_t*>(take(m * kNumExpertsUsed * sizeof(int32_t)));
        d_topk_w_macro = static_cast<float*>(take(m * kNumExpertsUsed * sizeof(float)));
        d_hot_layer_ptrs = static_cast<DeviceExpertPtrs*>(
            take(static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * sizeof(DeviceExpertPtrs)));
        d_cold_batch_ptrs = static_cast<DeviceExpertPtrs*>(
            take(static_cast<std::size_t>(kMaxTotalColdBatches) * kNumExperts * sizeof(DeviceExpertPtrs)));
        d_all_expert_counts = static_cast<uint32_t*>(
            take(static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * sizeof(uint32_t)));

        // Bind lightweight macro_moe_ws sort/tile buffers directly onto ov_buf (0 B extra VRAM!)
        auto* mp = static_cast<uint8_t*>(ov_buf);
        auto mtake = [&](std::size_t bytes) -> void* {
            void* out = mp;
            mp += align_up(bytes, 128);
            return out;
        };
        const std::size_t pairs = m * kNumExpertsUsed;
        const std::size_t tiles = kNumExperts + (pairs + 15U) / 16U;
        macro_moe_ws = PrefillMoeWorkspace{};
        macro_moe_ws.d_x_qs = d_x_qs_macro;
        macro_moe_ws.d_x_d = d_x_d_macro;
        macro_moe_ws.d_topk_ids = d_topk_ids_macro;
        macro_moe_ws.d_topk_w = d_topk_w_macro;
        macro_moe_ws.d_h_sorted_qs = static_cast<int8_t*>(mtake(pairs * kExpertFfnDim));
        macro_moe_ws.d_h_sorted_d = static_cast<float*>(mtake(pairs * (kExpertFfnDim / kQ8BlockSize) * sizeof(float)));
        macro_moe_ws.d_sorted_tok_ids = static_cast<uint32_t*>(mtake(pairs * sizeof(uint32_t)));
        macro_moe_ws.d_sorted_weights = static_cast<float*>(mtake(pairs * sizeof(float)));
        macro_moe_ws.d_work_tiles = static_cast<MoeWorkTile*>(mtake(tiles * sizeof(MoeWorkTile)));
        macro_moe_ws.d_num_work_tiles = static_cast<uint32_t*>(mtake(128U));
        macro_moe_ws.d_expert_counts = static_cast<uint32_t*>(mtake(kNumExperts * sizeof(uint32_t)));
        macro_moe_ws.d_expert_offsets = static_cast<uint32_t*>(mtake(kNumExperts * sizeof(uint32_t)));
        macro_moe_ws.d_expert_cursors = static_cast<uint32_t*>(mtake(kNumExperts * sizeof(uint32_t)));
        macro_moe_ws.max_tokens = eff_macro;
        macro_moe_ws.max_work_tiles = static_cast<uint32_t>(tiles);
    } else {
        d_res_hc_macro = d_res_hc;
        macro_moe_ws = moe_ws;
    }

    max_chunk_tokens = max_chunk;
    max_macro_tokens = eff_macro;
    max_ctx = max_ctx_len;
    return true;
}

// ============================================================================
// PrefillPipeline Lifecycle
// ============================================================================

PrefillPipeline::~PrefillPipeline() {
    release();
}

bool PrefillPipeline::init_common(VramArena& vram_arena,
                                  PinnedHostArena* opt_pinned_arena,
                                  std::string* err_out) {
    if (cfg_.max_chunk_tokens == 0U || cfg_.max_ctx == 0U) {
        return set_err(err_out, "PrefillPipeline: max_chunk_tokens and max_ctx must be > 0");
    }
    uint8_t* ext_ring_base = cfg_.external_streamer_pinned_base;
    std::size_t ext_ring_bytes = cfg_.external_streamer_pinned_bytes;
    if (ext_ring_base == nullptr && cfg_.external_streamer_pinned_arena != nullptr) {
        ext_ring_base = static_cast<uint8_t*>(cfg_.external_streamer_pinned_arena->host_base());
        ext_ring_bytes = cfg_.external_streamer_pinned_arena->capacity();
    }

    const uint32_t eff_macro =
        (cfg_.max_macro_tokens > cfg_.max_chunk_tokens) ? cfg_.max_macro_tokens : cfg_.max_chunk_tokens;
    if (!cfg_.defer_scratch_vram_bind) {
        const std::size_t scratch_bytes =
            PrefillScratchLayout::required_vram_bytes(cfg_.max_chunk_tokens, cfg_.max_ctx, eff_macro);
        void* d_scratch = vram_arena.suballoc(scratch_bytes, 128);
        if (d_scratch == nullptr ||
            !scratch_.bind_vram(d_scratch, scratch_bytes, cfg_.max_chunk_tokens, cfg_.max_ctx, eff_macro)) {
            return set_err(err_out, "PrefillPipeline: failed to bind VRAM scratch layout");
        }
    }

    const std::size_t c = cfg_.max_chunk_tokens;
    if (cfg_.use_pinned_io_staging) {
        if (opt_pinned_arena == nullptr) {
            return set_err(err_out,
                           "PrefillPipeline: use_pinned_io_staging=true requires a PinnedHostArena");
        }
        void* p_tok = nullptr;
        void* p_ple = nullptr;
        void* p_logits = nullptr;
        if (!opt_pinned_arena->suballoc(c * kHiddenDim * sizeof(float), &p_tok, nullptr, 128) ||
            !opt_pinned_arena->suballoc(c * kPleTotalDim * sizeof(float), &p_ple, nullptr, 128) ||
            !opt_pinned_arena->suballoc(kVocabSize * sizeof(float), &p_logits, nullptr, 128)) {
            return set_err(err_out, "PrefillPipeline: failed to suballoc pinned host buffers");
        }
        h_tok_embd_ = static_cast<float*>(p_tok);
        h_ple_embd_ = static_cast<float*>(p_ple);
        h_last_logits_ = static_cast<float*>(p_logits);
    } else {
        // Pageable host RAM staging: 0.00 MiB GTT delta (eliminates 17.01 MiB owned_pinned_).
        h_tok_embd_buf_.assign(c * kHiddenDim, 0.0f);
        h_ple_embd_buf_.assign(c * kPleTotalDim, 0.0f);
        h_last_logits_buf_.assign(kVocabSize, 0.0f);
        h_tok_embd_ = h_tok_embd_buf_.data();
        h_ple_embd_ = h_ple_embd_buf_.data();
        h_last_logits_ = h_last_logits_buf_.data();
    }
    if (stream_ple_h2d_ == nullptr) {
        (void)hipStreamCreateWithFlags(&stream_ple_h2d_, hipStreamNonBlocking);
    }
    if (ev_ple_ready_ == nullptr) {
        (void)hipEventCreateWithFlags(&ev_ple_ready_, hipEventDisableTiming);
    }

    if (defers_bf16_vram(cfg_)) {
        if (!bf16_ctx_.init_deferred(cfg_.max_chunk_tokens)) {
            return set_err(err_out, "PrefillPipeline: PrefillBf16Context::init_deferred failed");
        }
    } else if (!bf16_ctx_.init(vram_arena, cfg_.max_chunk_tokens)) {
        return set_err(err_out, "PrefillPipeline: PrefillBf16Context::init failed");
    }
    if (cfg_.run_bf16_bakeoff_on_init && !bf16_ctx_.run_qwen4_bakeoff(vram_arena, nullptr)) {
        return set_err(err_out, "PrefillPipeline: PrefillBf16Context::run_qwen4_bakeoff failed");
    }
    const uint32_t n_vbufs =
        (cfg_.streamer_vram_bufs >= 2U && cfg_.streamer_vram_bufs <= PrefillMoeStreamer::kMaxVramBufs)
            ? cfg_.streamer_vram_bufs
            : 2U;
    const uint32_t exp_per_b =
        (cfg_.streamer_experts_per_vbuf > 0U &&
         cfg_.streamer_experts_per_vbuf <= PrefillMoeStreamer::kMaxExpertsPerVbufCap)
            ? cfg_.streamer_experts_per_vbuf
            : kMaxExpertsPerPingPongBuf;
    if (!moe_streamer_.init(vram_arena, cfg_.streamer_ring_slots, ext_ring_base, ext_ring_bytes,
                            n_vbufs, cfg_.use_direct_hugetlb_dma, exp_per_b,
                            cfg_.defer_streamer_vram_bind)) {
        return set_err(err_out, "PrefillPipeline: PrefillMoeStreamer::init failed");
    }

    if (cfg_.enable_phase_timing || std::getenv("XCAL_PROF_DETAIL") != nullptr) {
        for (int i = 0; i < kNumTimingPhases; ++i) {
            if (!check_hip_err(hipEventCreate(&ev_start_[i]), "hipEventCreate(start)", err_out) ||
                !check_hip_err(hipEventCreate(&ev_stop_[i]), "hipEventCreate(stop)", err_out)) {
                release();
                return false;
            }
        }
        events_ready_ = true;
    }

    for (int i = 0; i < 2; ++i) {
        if (hipEventCreateWithFlags(&cold_kv_ctx_.dma_ev[i], hipEventDisableTiming) != hipSuccess) {
            release();
            return set_err(err_out, "PrefillPipeline: failed creating cold_kv DMA events");
        }
    }
    if (hipStreamCreateWithFlags(&cold_kv_ctx_.stream_cold_dma, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&cold_kv_ctx_.ev_dedup_ready, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&cold_kv_ctx_.ev_cold_ready, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&cold_kv_ctx_.ev_qsa_kv_ready, hipEventDisableTiming) != hipSuccess) {
        release();
        return set_err(err_out, "PrefillPipeline: failed creating async cold_kv stream/events");
    }
    {
        std::lock_guard<std::mutex> lk(kv_mirror_mu_);
        kv_mirror_stop_ = false;
        kv_mirror_busy_ = false;
        kv_mirror_err_ = hipSuccess;
    }
    kv_mirror_thread_ = std::thread(&PrefillPipeline::kv_mirror_worker_loop, this);
    initialized_ = true;
    return true;
}

bool PrefillPipeline::init_with_arenas(VramArena& vram_arena,
                                       PinnedHostArena& pinned_arena,
                                       const PrefillPipelineConfig& cfg,
                                       std::string* err_out) {
    release();
    cfg_ = cfg;
    if (!init_common(vram_arena, cfg_.use_pinned_io_staging ? &pinned_arena : nullptr, err_out)) {
        release();
        return false;
    }
    return true;
}

bool PrefillPipeline::init_with_vram_arena(VramArena& vram_arena,
                                           const PrefillPipelineConfig& cfg,
                                           std::string* err_out) {
    release();
    if (cfg.use_pinned_io_staging) {
        return set_err(err_out,
                       "PrefillPipeline::init_with_vram_arena: use_pinned_io_staging=true "
                       "requires init_with_arenas() or init()");
    }
    cfg_ = cfg;
    if (!init_common(vram_arena, nullptr, err_out)) {
        release();
        return false;
    }
    return true;
}

bool PrefillPipeline::init(const PrefillPipelineConfig& cfg, std::string* err_out) {
    release();
    cfg_ = cfg;
    const std::size_t vram_bytes = total_required_vram_bytes(cfg_);

    if (vram_bytes > 0ULL &&
        !owned_vram_.init(vram_bytes, VramAllocMode::kDeviceFast, cfg_.vram_safety_margin_bytes)) {
        return set_err(err_out, "PrefillPipeline: VramArena::init failed");
    }
    PinnedHostArena* opt_pinned = nullptr;
    if (cfg_.use_pinned_io_staging) {
        const std::size_t pinned_bytes =
            PrefillScratchLayout::required_pinned_bytes(cfg_.max_chunk_tokens) + 65536ULL;
        if (!owned_pinned_.init(pinned_bytes, PinnedMode::kCachedDma)) {
            release();
            return set_err(err_out, "PrefillPipeline: PinnedHostArena::init failed");
        }
        opt_pinned = &owned_pinned_;
    }
    if (!init_common(owned_vram_, opt_pinned, err_out)) {
        release();
        return false;
    }
    return true;
}

void PrefillPipeline::kv_mirror_worker_loop() noexcept {
    while (true) {
        QsaKvCacheGpu kv{};
        uint32_t pos = 0;
        uint32_t n = 0;
        {
            std::unique_lock<std::mutex> lk(kv_mirror_mu_);
            kv_mirror_cv_.wait(lk, [&]() { return kv_mirror_stop_ || kv_mirror_busy_; });
            if (kv_mirror_stop_ && !kv_mirror_busy_) {
                return;
            }
            kv = kv_mirror_job_kv_;
            pos = kv_mirror_job_pos_;
            n = kv_mirror_job_n_;
        }
        hipError_t err = hipSuccess;
        if (cold_kv_ctx_.stream_cold_dma != nullptr && cold_kv_ctx_.ev_qsa_kv_ready != nullptr) {
            err = hipStreamWaitEvent(cold_kv_ctx_.stream_cold_dma, cold_kv_ctx_.ev_qsa_kv_ready, 0);
            if (err == hipSuccess) {
                err = qsa_mirror_host_kv_range_gpu(
                    kv, pos, n, cold_kv_ctx_.stream_cold_dma,
                    cold_kv_ctx_.dma_ev, cold_kv_ctx_.cpu_pool);
            }
        }
        {
            std::lock_guard<std::mutex> lk(kv_mirror_mu_);
            if (err != hipSuccess && kv_mirror_err_ == hipSuccess) {
                kv_mirror_err_ = err;
            }
            kv_mirror_busy_ = false;
        }
        kv_mirror_cv_.notify_all();
    }
}

void PrefillPipeline::enqueue_async_kv_mirror(const QsaKvCacheGpu& kv,
                                              uint32_t pos_start,
                                              uint32_t n_tokens) noexcept {
    {
        std::lock_guard<std::mutex> lk(kv_mirror_mu_);
        kv_mirror_job_kv_ = kv;
        kv_mirror_job_pos_ = pos_start;
        kv_mirror_job_n_ = n_tokens;
        kv_mirror_busy_ = true;
    }
    kv_mirror_cv_.notify_one();
}

bool PrefillPipeline::wait_async_kv_mirror(std::string* err_out) noexcept {
    hipError_t err = hipSuccess;
    {
        std::unique_lock<std::mutex> lk(kv_mirror_mu_);
        kv_mirror_cv_.wait(lk, [&]() { return !kv_mirror_busy_; });
        err = kv_mirror_err_;
        kv_mirror_err_ = hipSuccess;
    }
    if (err != hipSuccess) {
        return check_hip_err(err, "async_qsa_mirror_host_kv", err_out);
    }
    return true;
}

void PrefillPipeline::release() noexcept {
    if (kv_mirror_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(kv_mirror_mu_);
            kv_mirror_stop_ = true;
        }
        kv_mirror_cv_.notify_all();
        kv_mirror_thread_.join();
    }
    if (cold_kv_ctx_.ev_qsa_kv_ready != nullptr) {
        (void)hipEventDestroy(cold_kv_ctx_.ev_qsa_kv_ready);
        cold_kv_ctx_.ev_qsa_kv_ready = nullptr;
    }
    if (cold_kv_ctx_.ev_cold_ready != nullptr) {
        (void)hipEventDestroy(cold_kv_ctx_.ev_cold_ready);
        cold_kv_ctx_.ev_cold_ready = nullptr;
    }
    if (cold_kv_ctx_.ev_dedup_ready != nullptr) {
        (void)hipEventDestroy(cold_kv_ctx_.ev_dedup_ready);
        cold_kv_ctx_.ev_dedup_ready = nullptr;
    }
    if (cold_kv_ctx_.stream_cold_dma != nullptr) {
        (void)hipStreamDestroy(cold_kv_ctx_.stream_cold_dma);
        cold_kv_ctx_.stream_cold_dma = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (cold_kv_ctx_.dma_ev[i] != nullptr) {
            (void)hipEventDestroy(cold_kv_ctx_.dma_ev[i]);
            cold_kv_ctx_.dma_ev[i] = nullptr;
        }
    }
    cold_kv_ctx_.pool_to_slot.clear();
    cold_kv_ctx_.n_staged = 0;
    if (events_ready_) {
        for (int i = 0; i < kNumTimingPhases; ++i) {
            if (ev_start_[i] != nullptr) {
                (void)hipEventDestroy(ev_start_[i]);
                ev_start_[i] = nullptr;
            }
            if (ev_stop_[i] != nullptr) {
                (void)hipEventDestroy(ev_stop_[i]);
                ev_stop_[i] = nullptr;
            }
        }
        events_ready_ = false;
    }
    moe_streamer_.release();
    bf16_ctx_.release();
    owned_pinned_.release();
    owned_vram_.release();
    std::vector<float>().swap(h_tok_embd_buf_);
    std::vector<float>().swap(h_ple_embd_buf_);
    if (ev_ple_ready_ != nullptr) {
        (void)hipEventDestroy(ev_ple_ready_);
        ev_ple_ready_ = nullptr;
    }
    if (stream_ple_h2d_ != nullptr) {
        (void)hipStreamDestroy(stream_ple_h2d_);
        stream_ple_h2d_ = nullptr;
    }
    std::vector<float>().swap(h_last_logits_buf_);
    scratch_ = PrefillScratchLayout{};
    h_tok_embd_ = nullptr;
    h_ple_embd_ = nullptr;
    h_last_logits_ = nullptr;
    initialized_ = false;
}

hipError_t PrefillPipeline::run_phase_begin(int phase_idx, hipStream_t stream) noexcept {
    if (!events_ready_ || phase_idx < 0 || phase_idx >= kNumTimingPhases) {
        return hipSuccess;
    }
    return hipEventRecord(ev_start_[phase_idx], stream);
}

hipError_t PrefillPipeline::run_phase_end(int phase_idx,
                                          hipStream_t stream,
                                          double* acc_ms) noexcept {
    if (!events_ready_ || acc_ms == nullptr || phase_idx < 0 || phase_idx >= kNumTimingPhases) {
        return hipSuccess;
    }
    hipError_t err = hipEventRecord(ev_stop_[phase_idx], stream);
    if (err != hipSuccess) return err;
    err = hipEventSynchronize(ev_stop_[phase_idx]);
    if (err != hipSuccess) return err;
    float ms = 0.0f;
    err = hipEventElapsedTime(&ms, ev_start_[phase_idx], ev_stop_[phase_idx]);
    if (err != hipSuccess) return err;
    *acc_ms += static_cast<double>(ms);
    return hipSuccess;
}

bool PrefillPipeline::validate_views(const PrefillEngineViews& views,
                                     uint32_t pos_end,
                                     std::string* err_out) const {
    if (pos_end > cfg_.max_ctx) {
        return set_err(err_out, "PrefillPipeline: pos_end exceeds configured max_ctx");
    }
    if (views.host_embd == nullptr || !views.host_embd->is_initialized()) {
        return set_err(err_out, "PrefillPipeline: HostEmbdPle is null or uninitialized");
    }
    if (views.ple_state.d_conv_ring16 == nullptr) {
        return set_err(err_out, "PrefillPipeline: ple_state.d_conv_ring16 is null");
    }
    for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
        const GdnPrefillStateGpu& gs = views.gdn_states[s];
        if (gs.d_ssm_state_slots == nullptr || gs.d_conv_ring6 == nullptr) {
            return set_err(err_out, "PrefillPipeline: null GDN state buffers at slot " + std::to_string(s));
        }
        if (cfg_.require_rollback_slots && gs.n_state_slots < cfg_.min_gdn_rollback_slots) {
            return set_err(err_out, "PrefillPipeline: GDN slot " + std::to_string(s) +
                                        " has fewer rollback slots than required (need >= " +
                                        std::to_string(cfg_.min_gdn_rollback_slots) + ")");
        }
    }
    for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
        const QsaKvCacheGpu& kv = views.qsa_kv[q];
        if (kv.d_k_f16 == nullptr || kv.d_v_f16 == nullptr ||
            kv.d_idx_k_raw_f16 == nullptr || kv.d_idx_k_pool_f16 == nullptr) {
            return set_err(err_out, "PrefillPipeline: null QSA KV cache at slot " + std::to_string(q));
        }
        if (pos_end > kv.max_ctx) {
            return set_err(err_out, "PrefillPipeline: pos_end exceeds QSA KV max_ctx at slot " +
                                        std::to_string(q));
        }
    }
    return true;
}

void PrefillPipeline::refresh_expert_ptr_cache(const PrefillEngineViews& views) {
    const bool have_cache = (views.expert_cache != nullptr && views.expert_cache->is_initialized());
    const bool have_arena = (views.trunk_arena != nullptr && views.trunk_arena->is_loaded());
    const bool have_pack = (views.pack != nullptr && views.pack->is_open());

    for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
        const PrefillLayerWeightsGpu& lw = views.layers[il];
        if (lw.vram_hot_ptrs_256 == nullptr) {
            auto& hot = cached_hot_ptrs_[il];
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                if (have_cache) {
                    const int16_t slot = views.expert_cache->host_slot(il, e);
                    hot[e] = (slot >= 0)
                                 ? PrefillMoeStreamer::make_expert_ptrs(
                                       views.expert_cache->slot_raw_device_ptr(slot))
                                 : DeviceExpertPtrs{};
                } else {
                    hot[e] = DeviceExpertPtrs{};
                }
            }
        }
        if (lw.host_raw_slots_256 == nullptr) {
            auto& host = cached_host_slots_[il];
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                if (have_arena) {
                    host[e] = views.trunk_arena->raw_expert_slot(il, e);
                } else if (have_pack) {
                    host[e] = views.pack->trunk_expert_raw_slot(il, e);
                } else {
                    host[e] = nullptr;
                }
            }
        }
    }
}

// ============================================================================
// Single-Chunk & Full-Sequence 40-Layer Execution
// ============================================================================

bool PrefillPipeline::prefill_single_chunk(PrefillEngineViews& views,
                                           const int32_t* h_chunk_tokens,
                                           uint32_t pos_start,
                                           uint32_t n_tokens,
                                           bool is_final_chunk,
                                           const PrefillRequestOptions& opts,
                                           PrefillResult* out_result,
                                           std::string* err_out) {
    if (!initialized_) {
        return set_err(err_out, "PrefillPipeline: not initialized");
    }
    const uint32_t eff_max_chunk =
        (scratch_.max_chunk_tokens > 0U)
            ? std::min<uint32_t>(cfg_.max_chunk_tokens, scratch_.max_chunk_tokens)
            : cfg_.max_chunk_tokens;
    if (h_chunk_tokens == nullptr || n_tokens == 0U || n_tokens > eff_max_chunk) {
        return set_err(err_out, "PrefillPipeline::prefill_single_chunk: invalid chunk length");
    }
    const uint32_t pos_end = pos_start + n_tokens;
    if (!validate_views(views, pos_end, err_out)) {
        return false;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    const hipStream_t stream = views.stream_compute;
    PrefillTimingBreakdown tm{};
    tm.total_tokens = n_tokens;
    tm.num_chunks = 1U;

    refresh_expert_ptr_cache(views);

    // 1. Host token embedding + blk.1 PLE N-gram lookup (preserves 248044 boundary history!)
    const auto embd_t0 = std::chrono::steady_clock::now();
    if (!views.host_embd->lookup_token_embd(h_chunk_tokens, n_tokens, h_tok_embd_, views.cpu_pool)) {
        return set_err(err_out, "PrefillPipeline: HostEmbdPle::lookup_token_embd failed");
    }
    if (opts.image_spans != nullptr && opts.num_image_spans > 0U) {
        const uint32_t c0 = opts.span_token_offset;
        const uint32_t c1 = c0 + n_tokens;
        for (uint32_t si = 0U; si < opts.num_image_spans; ++si) {
            const auto& sp = opts.image_spans[si];
            if (sp.embeddings == nullptr || sp.n_tokens == 0U) continue;
            const uint32_t s0 = sp.start_index;
            const uint32_t s1 = s0 + sp.n_tokens;
            const uint32_t ov0 = std::max(c0, s0);
            const uint32_t ov1 = std::min(c1, s1);
            if (ov0 < ov1) {
                const uint32_t cnt = ov1 - ov0;
                std::memcpy(
                    h_tok_embd_ + static_cast<std::size_t>(ov0 - c0) * kHiddenDim,
                    sp.embeddings + static_cast<std::size_t>(ov0 - s0) * kHiddenDim,
                    static_cast<std::size_t>(cnt) * kHiddenDim * sizeof(float));
            }
        }
    }
    if (!views.host_embd->lookup_ple_sync(h_chunk_tokens,
                                          n_tokens,
                                          views.ple_state.prev_tok_minus2,
                                          views.ple_state.prev_tok_minus1,
                                          h_ple_embd_,
                                          views.cpu_pool)) {
        return set_err(err_out, "PrefillPipeline: HostEmbdPle::lookup_ple_sync failed");
    }
    const auto embd_t1 = std::chrono::steady_clock::now();
    tm.embd_ple_ms += std::chrono::duration<double, std::milli>(embd_t1 - embd_t0).count();

    uint8_t* h_bounce = (cfg_.external_io_bounce_base != nullptr && cfg_.external_io_bounce_bytes > 0U)
                            ? cfg_.external_io_bounce_base
                            : moe_streamer_.ring_slot_host_ptr(0U);
    const std::size_t bounce_cap = (cfg_.external_io_bounce_base != nullptr && cfg_.external_io_bounce_bytes > 0U)
                                       ? cfg_.external_io_bounce_bytes
                                       : ((h_bounce != nullptr) ? kTrunkExpertStrideBytes : 0U);

    auto bounced_h2d = [&](void* d_dst, const void* h_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (cfg_.use_pinned_io_staging || bounce_cap == 0U) {
            return check_hip_err(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream),
                                 label, err_out);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        while (off < nbytes) {
            const std::size_t step = std::min(bounce_cap, nbytes - off);
            std::memcpy(h_bounce, src_b + off, step);
            if (!check_hip_err(hipMemcpyAsync(dst_b + off, h_bounce, step, hipMemcpyHostToDevice, stream),
                               label, err_out) ||
                !check_hip_err(hipStreamSynchronize(stream), label, err_out)) {
                return false;
            }
            off += step;
        }
        return true;
    };

    auto bounced_d2h = [&](void* h_dst, const void* d_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (cfg_.use_pinned_io_staging || bounce_cap == 0U) {
            return check_hip_err(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream),
                                 label, err_out);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(h_dst);
        const auto* src_b = static_cast<const uint8_t*>(d_src);
        while (off < nbytes) {
            const std::size_t step = std::min(bounce_cap, nbytes - off);
            if (!check_hip_err(hipMemcpyAsync(h_bounce, src_b + off, step, hipMemcpyDeviceToHost, stream),
                               label, err_out) ||
                !check_hip_err(hipStreamSynchronize(stream), label, err_out)) {
                return false;
            }
            std::memcpy(dst_b + off, h_bounce, step);
            off += step;
        }
        return true;
    };

    const std::size_t tok_bytes = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
    const std::size_t ple_bytes = static_cast<std::size_t>(n_tokens) * kPleTotalDim * sizeof(float);
    if (!bounced_h2d(scratch_.d_tok_embd, h_tok_embd_, tok_bytes, "hipMemcpyAsync(tok_embd)") ||
        !bounced_h2d(scratch_.d_ple_embd, h_ple_embd_, ple_bytes, "hipMemcpyAsync(ple_embd)")) {
        return false;
    }

    const int32_t* d_chunk_pos_4d = opts.d_inp_pos_4d;
    if (opts.h_pos_4d != nullptr && scratch_.d_inp_pos_4d_scratch != nullptr) {
        std::vector<int32_t> h_pos_sec(static_cast<std::size_t>(n_tokens) * 4U);
        for (uint32_t t = 0U; t < n_tokens; ++t) {
            h_pos_sec[0U * n_tokens + t] = opts.h_pos_4d[static_cast<std::size_t>(t) * 4U + 0U];
            h_pos_sec[1U * n_tokens + t] = opts.h_pos_4d[static_cast<std::size_t>(t) * 4U + 1U];
            h_pos_sec[2U * n_tokens + t] = opts.h_pos_4d[static_cast<std::size_t>(t) * 4U + 2U];
            h_pos_sec[3U * n_tokens + t] = opts.h_pos_4d[static_cast<std::size_t>(t) * 4U + 3U];
        }
        if (!bounced_h2d(scratch_.d_inp_pos_4d_scratch, h_pos_sec.data(),
                         h_pos_sec.size() * sizeof(int32_t), "hipMemcpyAsync(pos_4d)")) {
            return false;
        }
        if ((cfg_.use_pinned_io_staging || bounce_cap == 0U) &&
            !check_hip_err(hipStreamSynchronize(stream), "hipStreamSynchronize(pos_4d)", err_out)) {
            return false;
        }
        d_chunk_pos_4d = scratch_.d_inp_pos_4d_scratch;
    }

    // Broadcast [n_tokens, 2048] token embeddings into 4 HC residual streams [n_tokens, 8192]
    for (uint32_t s = 0; s < kHcStreams; ++s) {
        if (!check_hip_err(hipMemcpy2DAsync(
                               scratch_.d_res_hc + static_cast<std::size_t>(s) * kHiddenDim,
                               kHcTotalWidth * sizeof(float),
                               scratch_.d_tok_embd,
                               kHiddenDim * sizeof(float),
                               kHiddenDim * sizeof(float),
                               n_tokens,
                               hipMemcpyDeviceToDevice,
                               stream),
                           "hipMemcpy2DAsync(hc_init)", err_out)) {
            return false;
        }
    }

    // Mutable copy of ple_state for kernel invocation (advance host tokens right after blk.1)
    PlePrefillStateGpu ple_state_local = views.ple_state;
    const float eps = cfg_.rms_norm_eps;
    moe_streamer_.reset_sdma_wait_ms();

    // 2. 40-layer trunk forward loop
    for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
        const PrefillLayerWeightsGpu& lw = views.layers[il];

        // 2a. Layer-1 PLE injection (runs before blk.1 attention HC mix)
        if (has_ple_inject(il)) {
            if (!check_hip_err(run_phase_begin(0, stream), "ple_phase_begin", err_out)) return false;
            const float* d_ple_key = nullptr;
            const float* d_ple_val = nullptr;
            if (cfg_.use_m61_dual_track_bf16_proj) {
                if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_,
                                                         views.ple_weights.w_key_bf16,
                                                         kHcTotalWidth, kHiddenDim,
                                                         scratch_.d_ple_embd, n_tokens,
                                                         scratch_.ple_ws.d_key_f32,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(ple_key)", err_out) ||
                    !check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_,
                                                         views.ple_weights.w_value_bf16,
                                                         kHiddenDim, kHiddenDim,
                                                         scratch_.d_ple_embd, n_tokens,
                                                         scratch_.ple_ws.d_val_f32,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(ple_value)", err_out)) {
                    return false;
                }
                d_ple_key = scratch_.ple_ws.d_key_f32;
                d_ple_val = scratch_.ple_ws.d_val_f32;
            }
            if (!check_hip_err(ple_prefill_chunk_gpu(scratch_.d_res_hc,
                                                     scratch_.d_ple_embd,
                                                     pos_start,
                                                     n_tokens,
                                                     views.ple_weights,
                                                     ple_state_local,
                                                     scratch_.ple_ws,
                                                     scratch_.d_res_hc,
                                                     d_ple_key,
                                                     d_ple_val,
                                                     nullptr,
                                                     eps,
                                                     stream),
                               "ple_prefill_chunk_gpu", err_out) ||
                !check_hip_err(run_phase_end(0, stream, &tm.embd_ple_ms), "ple_phase_end", err_out)) {
                return false;
            }
        }

        // 2b. Pre-attention Hyper-Connection mix (WMMA GEMM when n_tokens > 8 -> 14x faster!)
        if (!check_hip_err(run_phase_begin(1, stream), "hc_phase_begin", err_out) ||
            !check_hip_err(hc_mix_prefill_gpu(bf16_ctx_,
                                              scratch_.d_res_hc,
                                              n_tokens,
                                              lw.hc_attn,
                                              scratch_.hc_ws,
                                              scratch_.d_hc_gate_scratch,
                                              scratch_.d_hc_mixed,
                                              scratch_.d_hc_inject,
                                              eps,
                                              cfg_.bf16_backend,
                                              cfg_.bf16_rounding,
                                              cfg_.q8_scale_mode,
                                              stream),
                           "hc_mix_prefill(attn)", err_out) ||
            !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_phase_end", err_out)) {
            return false;
        }

        // 2c. Token mixer: 30 GDN layers vs 10 QSA layers
        if (is_gdn_layer(il)) {
            const int32_t slot = gdn_slot_index(il);
            GdnPrefillStateGpu gdn_state_local = views.gdn_states[slot];

            if (!check_hip_err(run_phase_begin(2, stream), "gdn_phase_begin", err_out)) return false;
            const float* d_qkv_gate = nullptr;
            const float* d_beta_alpha = nullptr;
            if (cfg_.use_m61_dual_track_bf16_proj) {
                if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_,
                                                         lw.gdn.w_qkv_gate_bf16,
                                                         kGdnQkvGateWidth, kHiddenDim,
                                                         scratch_.d_hc_mixed, n_tokens,
                                                         scratch_.gdn_ws.d_qkv_gate_proj,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(attn_qkv_gate)", err_out)) {
                    return false;
                }
                d_qkv_gate = scratch_.gdn_ws.d_qkv_gate_proj;
            }
            if (cfg_.use_q8_wmma_beta_alpha && n_tokens > 32U) {
                if (!check_hip_err(gemm_q8s_wmma_prefill_gpu(lw.gdn.w_beta_alpha_q8,
                                                             scratch_.d_hc_mixed,
                                                             scratch_.gdn_ws.d_act_q8,
                                                             scratch_.gdn_ws.d_act_d,
                                                             n_tokens,
                                                             scratch_.gdn_ws.d_beta_alpha_proj,
                                                             -1,
                                                             cfg_.q8_scale_mode,
                                                             stream),
                                   "gemm_q8s_wmma(ssm_beta_alpha)", err_out)) {
                    return false;
                }
                d_beta_alpha = scratch_.gdn_ws.d_beta_alpha_proj;
            }

            float* direct_ssm_out =
                cfg_.use_m61_dual_track_bf16_proj ? nullptr : scratch_.d_sublayer_out;
            if (!check_hip_err(gdn_prefill_chunk64_gpu(pos_start,
                                                       n_tokens,
                                                       lw.gdn,
                                                       gdn_state_local,
                                                       scratch_.gdn_ws,
                                                       scratch_.d_attn_gated,
                                                       scratch_.d_hc_mixed,
                                                       d_qkv_gate,
                                                       d_beta_alpha,
                                                       nullptr, nullptr, nullptr, nullptr,
                                                       direct_ssm_out,
                                                       nullptr,
                                                       eps,
                                                       stream),
                               "gdn_prefill_chunk64_gpu", err_out)) {
                return false;
            }
                        if (cfg_.use_m61_dual_track_bf16_proj) {
                if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_,
                                                         lw.gdn.w_ssm_out_bf16,
                                                         kHiddenDim, kGdnInnerWidth,
                                                         scratch_.d_attn_gated, n_tokens,
                                                         scratch_.d_sublayer_out,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(ssm_out)", err_out)) {
                    return false;
                }
            }
            if (!check_hip_err(run_phase_end(2, stream, &tm.gdn_ms), "gdn_phase_end", err_out)) {
                return false;
            }
        } else {
            const int32_t slot = qsa_slot_index(il);
            QsaKvCacheGpu kv_local = views.qsa_kv[slot];
            if (kv_local.h_spill_bounce_pinned == nullptr && h_bounce != nullptr) {
                kv_local.h_spill_bounce_pinned = h_bounce;
                kv_local.spill_bounce_bytes = bounce_cap;
            }
            const bool need_sparse = (pos_end > kQsaDenseThresholdLen);

            if (!check_hip_err(run_phase_begin(3, stream), "qsa_phase_begin", err_out)) return false;
            const float* d_qg = nullptr;
            const float* d_k = nullptr;
            const float* d_v = nullptr;
            const float* d_ik = nullptr;
            const float* d_iq = nullptr;
            if (cfg_.use_m61_dual_track_bf16_proj) {
                if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_q_gate_bf16,
                                                         kAttnQGateWidth, kHiddenDim,
                                                         scratch_.d_hc_mixed, n_tokens,
                                                         scratch_.qsa_ws.d_q_gate_proj,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(q_gate)", err_out) ||
                    !check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_k_bf16,
                                                         kAttnKVWidth, kHiddenDim,
                                                         scratch_.d_hc_mixed, n_tokens,
                                                         scratch_.qsa_ws.d_k_proj,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(attn_k)", err_out) ||
                    !check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_v_bf16,
                                                         kAttnKVWidth, kHiddenDim,
                                                         scratch_.d_hc_mixed, n_tokens,
                                                         scratch_.qsa_ws.d_v_proj,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(attn_v)", err_out) ||
                    !check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_idx_k_bf16,
                                                         kIndexerDim, kHiddenDim,
                                                         scratch_.d_hc_mixed, n_tokens,
                                                         scratch_.qsa_ws.d_idx_k_proj,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(idx_k)", err_out)) {
                    return false;
                }
                d_qg = scratch_.qsa_ws.d_q_gate_proj;
                d_k = scratch_.qsa_ws.d_k_proj;
                d_v = scratch_.qsa_ws.d_v_proj;
                d_ik = scratch_.qsa_ws.d_idx_k_proj;
                if (need_sparse) {
                    if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_idx_q_bf16,
                                                             kIndexerHeadsQ * kIndexerDim, kHiddenDim,
                                                             scratch_.d_hc_mixed, n_tokens,
                                                             scratch_.qsa_ws.d_idx_q_proj,
                                                             cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(idx_q)", err_out)) {
                        return false;
                    }
                    d_iq = scratch_.qsa_ws.d_idx_q_proj;
                }
            }

            float* direct_attn_out =
                cfg_.use_m61_dual_track_bf16_proj ? nullptr : scratch_.d_sublayer_out;
            cold_kv_ctx_.defer_host_kv_mirror =
                !opts.force_host_kv_mirror &&
                (kv_local.vram_ring_capacity > 0U && pos_end <= kv_local.vram_ring_capacity);
            cold_kv_ctx_.persistent_layer_mode = false;
            if (!check_hip_err(qsa_prefill_fa2_gpu(pos_start,
                                                   n_tokens,
                                                   lw.qsa,
                                                   kv_local,
                                                   scratch_.qsa_ws,
                                                   scratch_.d_attn_gated,
                                                   scratch_.d_hc_mixed,
                                                   d_qg, d_k, d_v, d_ik, d_iq,
                                                   d_chunk_pos_4d,
                                                   direct_attn_out,
                                                   nullptr,
                                                   cfg_.fa2_accum_mode,
                                                   eps,
                                                   stream,
                                                   nullptr,
                                                   nullptr,
                                                   &cold_kv_ctx_,
                                                   opts.rope_pos_delta),
                               "qsa_prefill_fa2_gpu", err_out)) {
                return false;
            }
            if (cfg_.use_m61_dual_track_bf16_proj) {
                if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_out_bf16,
                                                         kHiddenDim, kAttnOutWidth,
                                                         scratch_.d_attn_gated, n_tokens,
                                                         scratch_.d_sublayer_out,
                                                         cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                   "gemm_bf16(attn_output)", err_out)) {
                    return false;
                }
            }
            if (!check_hip_err(run_phase_end(3, stream, &tm.qsa_ms), "qsa_phase_end", err_out)) {
                return false;
            }
        }

        // 2d. Post-attention HC combine + pre-FFN HC mix
        if (!check_hip_err(run_phase_begin(1, stream), "hc_ffn_begin", err_out) ||
            !check_hip_err(hc_combine_gpu(scratch_.d_res_hc,
                                          scratch_.d_sublayer_out,
                                          scratch_.d_hc_inject,
                                          n_tokens,
                                          scratch_.d_res_hc,
                                          stream),
                           "hc_combine(attn)", err_out) ||
            !check_hip_err(hc_mix_prefill_gpu(bf16_ctx_,
                                              scratch_.d_res_hc,
                                              n_tokens,
                                              lw.hc_ffn,
                                              scratch_.hc_ws,
                                              scratch_.d_hc_gate_scratch,
                                              scratch_.d_hc_mixed,
                                              scratch_.d_hc_inject,
                                              eps,
                                              cfg_.bf16_backend,
                                              cfg_.bf16_rounding,
                                              cfg_.q8_scale_mode,
                                              stream),
                           "hc_mix_prefill(ffn)", err_out) ||
            !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_ffn_end", err_out)) {
            return false;
        }

        // 2e. Grouped iu8 WMMA MoE + BF16 Shared Expert (double-buffered stream_sdma DMA)
        const DeviceExpertPtrs* hot_ptrs =
            lw.vram_hot_ptrs_256 ? lw.vram_hot_ptrs_256 : cached_hot_ptrs_[il].data();
        const void* const* host_slots =
            lw.host_raw_slots_256 ? lw.host_raw_slots_256 : cached_host_slots_[il].data();

        if (!check_hip_err(run_phase_begin(4, stream), "moe_phase_begin", err_out) ||
            !check_hip_err(moe_wmma_iu8_prefill_gpu(&bf16_ctx_,
                                                    scratch_.d_hc_mixed,
                                                    n_tokens,
                                                    lw.w_ffn_gate_inp_bf16,
                                                    nullptr,
                                                    nullptr,
                                                    hot_ptrs,
                                                    host_slots,
                                                    &moe_streamer_,
                                                    scratch_.moe_ws,
                                                    scratch_.d_moe_out,
                                                    lw.w_shexp_gate_up_bf16,
                                                    lw.w_shexp_down_bf16,
                                                    lw.w_shexp_gate_inp_f32,
                                                    scratch_.d_ffn_out,
                                                    nullptr,
                                                    cfg_.q8_scale_mode,
                                                    cfg_.bf16_rounding,
                                                    stream,
                                                    last_expert_counts_.data() +
                                                        static_cast<std::size_t>(il) * kNumExperts,
                                                    views.trunk_arena,
                                                    il,
                                                    views.cpu_pool,
                                                    h_bounce,
                                                    bounce_cap),
                           "moe_wmma_iu8_prefill_gpu", err_out) ||
            !check_hip_err(run_phase_end(4, stream, &tm.moe_ms), "moe_phase_end", err_out)) {
            return false;
        }

        // 2f. Post-FFN HC combine
        if (!check_hip_err(run_phase_begin(1, stream), "hc_post_ffn_begin", err_out) ||
            !check_hip_err(hc_combine_gpu(scratch_.d_res_hc,
                                          scratch_.d_ffn_out,
                                          scratch_.d_hc_inject,
                                          n_tokens,
                                          scratch_.d_res_hc,
                                          stream),
                           "hc_combine(ffn)", err_out) ||
            !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_post_ffn_end", err_out)) {
            return false;
        }
    }

    // Advance host-side PLE N-gram predecessor tokens for the next chunk / Decode handoff
    ple_advance_token_history(views.ple_state, h_chunk_tokens, n_tokens);

    // 3. Optional all-token h_nextn export for MtpDrafter::prefill_kv
    const std::size_t nextn_elems = static_cast<std::size_t>(n_tokens) * kHcTotalWidth;
    if (opts.d_all_nextn_out != nullptr) {
        if (!check_hip_err(hipMemcpyAsync(opts.d_all_nextn_out,
                                          scratch_.d_res_hc,
                                          nextn_elems * sizeof(float),
                                          hipMemcpyDeviceToDevice,
                                          stream),
                           "hipMemcpyAsync(d_all_nextn_out)", err_out)) {
            return false;
        }
    }
    if (opts.h_all_nextn_out != nullptr) {
        if (!bounced_d2h(opts.h_all_nextn_out,
                         scratch_.d_res_hc,
                         nextn_elems * sizeof(float),
                         "hipMemcpyAsync(h_all_nextn_out)")) {
            return false;
        }
    }

    PrefillResult res{};
    res.end_pos = pos_end;
    res.d_last_res_hc = scratch_.d_res_hc + static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth;
    res.ple_prev_tok_minus2 = views.ple_state.prev_tok_minus2;
    res.ple_prev_tok_minus1 = views.ple_state.prev_tok_minus1;

    // 4. Final-chunk, final-token-only output_hc + output_lm_head [1, 248320] FP32
    if (is_final_chunk && (opts.compute_last_logits || opts.compute_last_argmax)) {
        if (views.output_lm_head_q8.qs_plane == nullptr || views.output_hc.w_norm_f32 == nullptr) {
            return set_err(err_out, "PrefillPipeline: output_hc or output_lm_head_q8 is null");
        }
        if (!check_hip_err(run_phase_begin(5, stream), "head_phase_begin", err_out) ||
            !check_hip_err(hc_mix_fused_gpu(res.d_last_res_hc,
                                            1U,
                                            views.output_hc,
                                            scratch_.hc_ws,
                                            scratch_.d_last_norm,
                                            nullptr,
                                            eps,
                                            cfg_.hc_precision,
                                            stream),
                           "hc_mix_fused(output_hc)", err_out) ||
            !check_hip_err(gemv_q8s_decode_gpu(views.output_lm_head_q8,
                                               scratch_.d_last_norm,
                                               scratch_.d_head_q8,
                                               scratch_.d_head_d,
                                               1U,
                                               scratch_.d_last_logits,
                                               nullptr,
                                               0U,
                                               stream),
                           "gemv_q8s_decode(output_lm_head)", err_out)) {
            return false;
        }
        if (opts.d_last_logits_out != nullptr) {
            if (!check_hip_err(hipMemcpyAsync(opts.d_last_logits_out,
                                              scratch_.d_last_logits,
                                              kVocabSize * sizeof(float),
                                              hipMemcpyDeviceToDevice,
                                              stream),
                               "hipMemcpyAsync(d_last_logits_out)", err_out)) {
                return false;
            }
        }
        if (opts.h_last_logits_out != nullptr || opts.compute_last_argmax) {
            float* dst = opts.h_last_logits_out ? opts.h_last_logits_out : h_last_logits_;
            if (!bounced_d2h(dst,
                             scratch_.d_last_logits,
                             kVocabSize * sizeof(float),
                             "hipMemcpyAsync(h_last_logits)")) {
                return false;
            }
        }
        if (!check_hip_err(run_phase_end(5, stream, &tm.head_ms), "head_phase_end", err_out)) {
            return false;
        }
        res.has_last_logits = true;
        res.d_last_logits = scratch_.d_last_logits;
        res.d_last_norm = scratch_.d_last_norm;
    }

    if (!check_hip_err(hipStreamSynchronize(stream), "hipStreamSynchronize(prefill_chunk)", err_out)) {
        return false;
    }

    if (res.has_last_logits && opts.compute_last_argmax) {
        const float* src = opts.h_last_logits_out ? opts.h_last_logits_out : h_last_logits_;
        res.last_argmax_token = argmax_f32_min_id(src, kVocabSize);
        res.has_last_argmax = true;
    }

    has_last_expert_counts_ = true;
    const auto wall_t1 = std::chrono::steady_clock::now();
    tm.total_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    tm.sdma_wait_est_ms = moe_streamer_.sdma_wait_ms();
    res.timings = tm;
    res.ok = true;

    if (out_result != nullptr) {
        *out_result = std::move(res);
    }
    return true;
}

bool PrefillPipeline::prefill_macro_batch(PrefillEngineViews& views,
                                          const int32_t* h_macro_tokens,
                                          uint32_t pos_start,
                                          uint32_t n_tokens,
                                          bool is_final_macro,
                                          const PrefillRequestOptions& opts,
                                          PrefillResult* out_result,
                                          std::string* err_out) {
    const uint32_t pos_end = pos_start + n_tokens;
    if (!validate_views(views, pos_end, err_out)) {
        return false;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    const hipStream_t stream = views.stream_compute;
    const uint32_t cmax = cfg_.max_chunk_tokens;
    const float eps = cfg_.rms_norm_eps;
    PrefillTimingBreakdown tm{};
    tm.total_tokens = n_tokens;
    tm.num_chunks = (n_tokens + cmax - 1U) / cmax;

    refresh_expert_ptr_cache(views);

    uint8_t* h_bounce = (cfg_.external_io_bounce_base != nullptr && cfg_.external_io_bounce_bytes > 0U)
                            ? cfg_.external_io_bounce_base
                            : moe_streamer_.ring_slot_host_ptr(0U);
    const std::size_t bounce_cap = (cfg_.external_io_bounce_base != nullptr && cfg_.external_io_bounce_bytes > 0U)
                                       ? cfg_.external_io_bounce_bytes
                                       : ((h_bounce != nullptr) ? kTrunkExpertStrideBytes : 0U);

    auto bounced_h2d = [&](void* d_dst, const void* h_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (bounce_cap == 0U) {
            return check_hip_err(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream),
                                 label, err_out);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        while (off < nbytes) {
            const std::size_t step = std::min(bounce_cap, nbytes - off);
            std::memcpy(h_bounce, src_b + off, step);
            if (!check_hip_err(hipMemcpyAsync(dst_b + off, h_bounce, step, hipMemcpyHostToDevice, stream),
                               label, err_out) ||
                !check_hip_err(hipStreamSynchronize(stream), label, err_out)) {
                return false;
            }
            off += step;
        }
        return true;
    };

    auto bounced_d2h = [&](void* h_dst, const void* d_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (bounce_cap == 0U) {
            return check_hip_err(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream),
                                 label, err_out);
        }
        std::size_t off = 0U;
        auto* dst_b = static_cast<uint8_t*>(h_dst);
        const auto* src_b = static_cast<const uint8_t*>(d_src);
        while (off < nbytes) {
            const std::size_t step = std::min(bounce_cap, nbytes - off);
            if (!check_hip_err(hipMemcpyAsync(h_bounce, src_b + off, step, hipMemcpyDeviceToHost, stream),
                               label, err_out) ||
                !check_hip_err(hipStreamSynchronize(stream), label, err_out)) {
                return false;
            }
            std::memcpy(dst_b + off, h_bounce, step);
            off += step;
        }
        return true;
    };

    // 1. Host token embedding -> VRAM macro slab; overlap blk.1 PLE lookup on 14 CPU cores with GPU Layer 0!
    const auto embd_t0 = std::chrono::steady_clock::now();
    const bool use_async_ple = (stream_ple_h2d_ != nullptr && ev_ple_ready_ != nullptr);
    PlePrefillStateGpu ple_hist_cursor = views.ple_state;
    for (uint32_t off = 0U; off < n_tokens; off += cmax) {
        const uint32_t cn = std::min<uint32_t>(cmax, n_tokens - off);
        if (!views.host_embd->lookup_token_embd(h_macro_tokens + off, cn, h_tok_embd_, views.cpu_pool)) {
            return set_err(err_out, "PrefillPipeline::prefill_macro_batch: host token embd lookup failed");
        }
        const std::size_t tb = static_cast<std::size_t>(cn) * kHiddenDim * sizeof(float);
        if (!bounced_h2d(scratch_.d_tok_embd, h_tok_embd_, tb, "macro_h2d(tok_embd)")) {
            return false;
        }
        if (!use_async_ple) {
            if (!views.host_embd->lookup_ple_sync(h_macro_tokens + off, cn,
                                                  ple_hist_cursor.prev_tok_minus2,
                                                  ple_hist_cursor.prev_tok_minus1,
                                                  h_ple_embd_, views.cpu_pool)) {
                return set_err(err_out, "PrefillPipeline::prefill_macro_batch: host PLE lookup failed");
            }
            ple_advance_token_history(ple_hist_cursor, h_macro_tokens + off, cn);
            const std::size_t pb = static_cast<std::size_t>(cn) * kPleTotalDim * sizeof(float);
            if (!bounced_h2d(scratch_.d_ple_embd_macro + static_cast<std::size_t>(off) * kPleTotalDim,
                             h_ple_embd_, pb, "macro_h2d(ple_embd)")) {
                return false;
            }
        }
        float* d_res_dst = scratch_.d_res_hc_macro + static_cast<std::size_t>(off) * kHcTotalWidth;
        for (uint32_t s = 0; s < kHcStreams; ++s) {
            if (!check_hip_err(hipMemcpy2DAsync(d_res_dst + static_cast<std::size_t>(s) * kHiddenDim,
                                                kHcTotalWidth * sizeof(float),
                                                scratch_.d_tok_embd,
                                                kHiddenDim * sizeof(float),
                                                kHiddenDim * sizeof(float),
                                                cn,
                                                hipMemcpyDeviceToDevice, stream),
                               "macro_hc_init", err_out)) {
                return false;
            }
        }
    }
    const auto embd_t1 = std::chrono::steady_clock::now();
    tm.embd_ple_ms += std::chrono::duration<double, std::milli>(embd_t1 - embd_t0).count();

    // 2. Pre-build deterministic 40-layer cold-expert streaming schedule & upload pointer tables ONCE
    struct ColdBatchPlan {
        uint32_t slot = 0;
        uint32_t count = 0;
        std::array<uint32_t, PrefillMoeStreamer::kMaxExpertsPerVbufCap> eids{};
        std::array<const void*, PrefillMoeStreamer::kMaxExpertsPerVbufCap> h_slots{};
    };
    const uint32_t batch_cap = moe_streamer_.experts_per_vbuf();
    std::vector<DeviceExpertPtrs> h_hot_all(static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts);
    std::vector<ColdBatchPlan> cold_plans;
    cold_plans.reserve(kNumBackboneLayers * 6U);
    std::vector<DeviceExpertPtrs> h_cold_all;
    h_cold_all.reserve(kNumBackboneLayers * 6U * kNumExperts);
    std::array<uint32_t, kNumBackboneLayers> layer_cold_beg{};
    std::array<uint32_t, kNumBackboneLayers> layer_cold_cnt{};
    std::array<bool, kNumBackboneLayers> layer_has_hot{};

    for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
        const PrefillLayerWeightsGpu& lw = views.layers[il];
        const DeviceExpertPtrs* hot_ptrs =
            lw.vram_hot_ptrs_256 ? lw.vram_hot_ptrs_256 : cached_hot_ptrs_[il].data();
        const void* const* host_slots =
            lw.host_raw_slots_256 ? lw.host_raw_slots_256 : cached_host_slots_[il].data();

        DeviceExpertPtrs* dst_hot = h_hot_all.data() + static_cast<std::size_t>(il) * kNumExperts;
        std::vector<uint32_t> cold_eids;
        cold_eids.reserve(kNumExperts);
        bool any_hot = false;
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            dst_hot[e] = hot_ptrs[e];
            if (hot_ptrs[e].gu_qs != nullptr) {
                any_hot = true;
            } else if (host_slots[e] != nullptr) {
                cold_eids.push_back(e);
            }
        }
        layer_has_hot[il] = any_hot;
        layer_cold_beg[il] = static_cast<uint32_t>(cold_plans.size());
        const uint32_t n_cold = static_cast<uint32_t>(cold_eids.size());
        for (uint32_t b0 = 0; b0 < n_cold; b0 += batch_cap) {
            const uint32_t cnt = std::min<uint32_t>(batch_cap, n_cold - b0);
            const uint32_t gb = static_cast<uint32_t>(cold_plans.size());
            const uint32_t n_vbufs = moe_streamer_.num_vram_bufs();
            const uint32_t slot = gb % n_vbufs;
            ColdBatchPlan plan{};
            plan.slot = slot;
            plan.count = cnt;
            const std::size_t prev_sz = h_cold_all.size();
            h_cold_all.resize(prev_sz + kNumExperts);
            DeviceExpertPtrs* bptrs = h_cold_all.data() + prev_sz;
            uint8_t* vbuf = moe_streamer_.vram_buf(slot);
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t e = cold_eids[b0 + i];
                plan.eids[i] = e;
                plan.h_slots[i] = host_slots[e];
                bptrs[e] = PrefillMoeStreamer::make_expert_ptrs(
                    vbuf + static_cast<std::size_t>(i) * kTrunkExpertStrideBytes);
            }
            cold_plans.push_back(plan);
        }
        layer_cold_cnt[il] = static_cast<uint32_t>(cold_plans.size()) - layer_cold_beg[il];
    }

    if (cold_plans.size() > PrefillScratchLayout::kMaxTotalColdBatches) {
        return set_err(err_out, "PrefillPipeline: exceeded kMaxTotalColdBatches");
    }
    if (!bounced_h2d(scratch_.d_hot_layer_ptrs, h_hot_all.data(),
                     h_hot_all.size() * sizeof(DeviceExpertPtrs), "macro_h2d(hot_ptrs)") ||
        (!h_cold_all.empty() &&
         !bounced_h2d(scratch_.d_cold_batch_ptrs, h_cold_all.data(),
                      h_cold_all.size() * sizeof(DeviceExpertPtrs), "macro_h2d(cold_ptrs)"))) {
        return false;
    }

    // Prime continuous cross-layer SDMA ring (all N VRAM buffers = entire Layer 0!) BEFORE Layer 0 compute begins!
    moe_streamer_.reset_sdma_wait_ms();
    const uint32_t n_vbufs = moe_streamer_.num_vram_bufs();
    auto enqueue_global_batch = [&](uint32_t gb) -> bool {
        const auto& pl = cold_plans[gb];
        return moe_streamer_.enqueue_prefetch_async(
            pl.slot, pl.h_slots.data(), pl.eids.data(), pl.count, nullptr);
    };
    const uint32_t prime_n = std::min<uint32_t>(n_vbufs, static_cast<uint32_t>(cold_plans.size()));
    for (uint32_t gb = 0U; gb < prime_n; ++gb) {
        if (!enqueue_global_batch(gb)) {
            return set_err(err_out, "PrefillPipeline::prefill_macro_batch: initial SDMA enqueue failed");
        }
    }

    PlePrefillStateGpu ple_state_local = views.ple_state;
    const int moe_arm = (n_tokens >= 1024U) ? 4 : 1;  // v4 VGPR-pipelined 64x128x128 (49T class!)

    // 3. Layer-major 40-layer loop: micro-chunked PLE/HC/GDN/QSA/Router/Shexp + full-macro MoE!
    // Layer 0 kernels enqueue in <1 ms on CPU; immediately after il==0 enqueues, CPU computes + streams
    // blk.1 PLE chunks on stream_ple_h2d_ IN PARALLEL with Layer 0 GPU execution (0 extra RAM, 0 GPU bubble!).
    auto bounced_h2d_ple = [&](void* dst, const void* src, std::size_t nbytes, const char* label) -> bool {
        if (h_bounce == nullptr || bounce_cap == 0U) {
            return check_hip_err(hipMemcpyAsync(dst, src, nbytes, hipMemcpyHostToDevice, stream_ple_h2d_),
                                 label, err_out);
        }
        auto* dst_b = static_cast<uint8_t*>(dst);
        const auto* src_b = static_cast<const uint8_t*>(src);
        std::size_t boff = 0;
        while (boff < nbytes) {
            const std::size_t step = std::min(bounce_cap, nbytes - boff);
            std::memcpy(h_bounce, src_b + boff, step);
            if (!check_hip_err(hipMemcpyAsync(dst_b + boff, h_bounce, step, hipMemcpyHostToDevice, stream_ple_h2d_),
                               label, err_out) ||
                !check_hip_err(hipStreamSynchronize(stream_ple_h2d_), label, err_out)) {
                return false;
            }
            boff += step;
        }
        return true;
    };

    struct KvMirrorGuard {
        PrefillPipeline* self;
        ~KvMirrorGuard() { (void)self->wait_async_kv_mirror(nullptr); }
    } kv_mirror_guard{this};

    for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
        if (il == 1U && use_async_ple) {
            const auto ple_w0 = std::chrono::steady_clock::now();
            PlePrefillStateGpu ple_c = views.ple_state;
            for (uint32_t off = 0U; off < n_tokens; off += cmax) {
                const uint32_t cn = std::min<uint32_t>(cmax, n_tokens - off);
                if (!views.host_embd->lookup_ple_sync(h_macro_tokens + off, cn,
                                                      ple_c.prev_tok_minus2,
                                                      ple_c.prev_tok_minus1,
                                                      h_ple_embd_, views.cpu_pool)) {
                    return set_err(err_out, "PrefillPipeline::prefill_macro_batch: overlapped PLE lookup failed");
                }
                ple_advance_token_history(ple_c, h_macro_tokens + off, cn);
                const std::size_t pb = static_cast<std::size_t>(cn) * kPleTotalDim * sizeof(float);
                if (!bounced_h2d_ple(scratch_.d_ple_embd_macro + static_cast<std::size_t>(off) * kPleTotalDim,
                                     h_ple_embd_, pb, "macro_h2d(ple_embd_ovl)")) {
                    return false;
                }
            }
            if (!check_hip_err(hipEventRecord(ev_ple_ready_, stream_ple_h2d_), "ple_ev_rec", err_out) ||
                !check_hip_err(hipStreamWaitEvent(stream, ev_ple_ready_, 0), "ple_ev_wait", err_out)) {
                return false;
            }
            const auto ple_w1 = std::chrono::steady_clock::now();
            tm.embd_ple_ms += std::chrono::duration<double, std::milli>(ple_w1 - ple_w0).count();
        }
        const PrefillLayerWeightsGpu& lw = views.layers[il];
        const bool is_qsa_il = !is_gdn_layer(il);
        if (is_qsa_il) {
            if (!wait_async_kv_mirror(err_out)) {
                return false;
            }
            const int32_t qslot = qsa_slot_index(il);
            const auto& qkv = views.qsa_kv[qslot];
            cold_kv_ctx_.defer_host_kv_mirror = !opts.force_host_kv_mirror;
            if (qkv.vram_ring_capacity > 0U && (pos_start + n_tokens) > qkv.vram_ring_capacity) {
                const uint32_t max_evict = (pos_start + n_tokens) - qkv.vram_ring_capacity;
                const uint32_t max_ep = (max_evict + kIndexerPoolStride - 1U) / kIndexerPoolStride;
                cold_kv_ctx_.persistent_layer_mode = true;
                cold_kv_ctx_.reset_layer(max_ep);
            } else {
                cold_kv_ctx_.persistent_layer_mode = false;
            }
        }

        for (uint32_t off = 0U; off < n_tokens; off += cmax) {
            const uint32_t cn = std::min<uint32_t>(cmax, n_tokens - off);
            const uint32_t c_pos = pos_start + off;
            const uint32_t c_end = c_pos + cn;
            float* d_res_c = scratch_.d_res_hc_macro + static_cast<std::size_t>(off) * kHcTotalWidth;

            // 3a. Layer-1 PLE injection
            if (has_ple_inject(il)) {
                if (!check_hip_err(run_phase_begin(0, stream), "ple_phase_begin", err_out)) return false;
                const float* d_ple_c =
                    scratch_.d_ple_embd_macro + static_cast<std::size_t>(off) * kPleTotalDim;
                const float* d_ple_key = nullptr;
                const float* d_ple_val = nullptr;
                if (cfg_.use_m61_dual_track_bf16_proj) {
                    if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, views.ple_weights.w_key_bf16,
                                                             kHcTotalWidth, kHiddenDim,
                                                             d_ple_c, cn, scratch_.ple_ws.d_key_f32,
                                                             cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(ple_key)", err_out) ||
                        !check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, views.ple_weights.w_value_bf16,
                                                             kHiddenDim, kHiddenDim,
                                                             d_ple_c, cn, scratch_.ple_ws.d_val_f32,
                                                             cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(ple_value)", err_out)) {
                        return false;
                    }
                    d_ple_key = scratch_.ple_ws.d_key_f32;
                    d_ple_val = scratch_.ple_ws.d_val_f32;
                }
                if (!check_hip_err(ple_prefill_chunk_gpu(d_res_c, d_ple_c, c_pos, cn,
                                                         views.ple_weights, ple_state_local,
                                                         scratch_.ple_ws, d_res_c,
                                                         d_ple_key, d_ple_val, nullptr, eps, stream),
                                   "ple_prefill_chunk_gpu", err_out) ||
                    !check_hip_err(run_phase_end(0, stream, &tm.embd_ple_ms), "ple_phase_end", err_out)) {
                    return false;
                }
            }

            // 3b. Pre-attention HC mix (for il > 0 && !has_ple_inject(il), fuses prev-layer post-FFN hc_combine!)
            const bool fuse_prev_ffn = (il > 0U && !has_ple_inject(il));
            const float* prev_ffn_c = fuse_prev_ffn
                ? (scratch_.d_ffn_out_macro + static_cast<std::size_t>(off) * kHiddenDim)
                : nullptr;
            const float* prev_inj_c = fuse_prev_ffn
                ? (scratch_.d_hc_inject_macro + static_cast<std::size_t>(off) * kHcStreams)
                : nullptr;
            const bool emit_attn_bf16 =
                cfg_.use_m61_dual_track_bf16_proj && (cn <= bf16_ctx_.max_tokens());
            if (!check_hip_err(run_phase_begin(1, stream), "hc_attn_begin", err_out) ||
                !check_hip_err(hc_mix_prefill_gpu(bf16_ctx_, d_res_c, cn, lw.hc_attn,
                                                  scratch_.hc_ws, scratch_.d_hc_gate_scratch,
                                                  scratch_.d_hc_mixed, scratch_.d_hc_inject,
                                                  eps, cfg_.bf16_backend, cfg_.bf16_rounding,
                                                  cfg_.q8_scale_mode, stream,
                                                  prev_ffn_c, prev_inj_c, fuse_prev_ffn ? d_res_c : nullptr,
                                                  emit_attn_bf16 ? bf16_ctx_.tmp_x_bf16() : nullptr),
                               "hc_mix_prefill(attn)", err_out) ||
                !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_attn_end", err_out)) {
                return false;
            }

            // 3c. Token mixer: 30 GDN layers vs 10 QSA layers
            if (is_gdn_layer(il)) {
                const int32_t slot = gdn_slot_index(il);
                GdnPrefillStateGpu gdn_state_local = views.gdn_states[slot];
                if (!check_hip_err(run_phase_begin(2, stream), "gdn_phase_begin", err_out)) return false;
                const float* d_qkv_gate = nullptr;
                const bf16_t* d_qkv_gate_bf16 = nullptr;
                bf16_t* d_gdn_out_bf16 = nullptr;
                const float* d_beta_alpha = nullptr;
                const bool gdn_direct_bf16 =
                    (cfg_.use_m61_dual_track_bf16_proj &&
                     cfg_.bf16_rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
                     cn >= 512U && cn <= bf16_ctx_.max_tokens());
                if (cfg_.use_m61_dual_track_bf16_proj) {
                    if (gdn_direct_bf16) {
                        if ((!emit_attn_bf16 &&
                             !check_hip_err(cast_f32_to_bf16_gpu(scratch_.d_hc_mixed, bf16_ctx_.tmp_x_bf16(),
                                                                 static_cast<std::size_t>(cn) * kHiddenDim, stream),
                                            "cast_bf16(gdn_x)", err_out)) ||
                            !check_hip_err(gemm_bf16_prefill_bf16io_gpu(
                                               bf16_ctx_, lw.gdn.w_qkv_gate_bf16,
                                               kGdnQkvGateWidth, kHiddenDim,
                                               bf16_ctx_.tmp_x_bf16(), cn, bf16_ctx_.tmp_y_bf16(),
                                               cfg_.bf16_backend, stream),
                                           "gemm_bf16io(attn_qkv_gate)", err_out)) {
                            return false;
                        }
                        d_qkv_gate_bf16 = bf16_ctx_.tmp_y_bf16();
                        d_gdn_out_bf16 = bf16_ctx_.tmp_x_bf16();
                    } else {
                        if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.gdn.w_qkv_gate_bf16,
                                                                 kGdnQkvGateWidth, kHiddenDim,
                                                                 scratch_.d_hc_mixed, cn,
                                                                 scratch_.gdn_ws.d_qkv_gate_proj,
                                                                 cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16(attn_qkv_gate)", err_out)) {
                            return false;
                        }
                        d_qkv_gate = scratch_.gdn_ws.d_qkv_gate_proj;
                    }
                }
                if (cfg_.use_q8_wmma_beta_alpha && cn > 32U) {
                    if (!check_hip_err(gemm_q8s_wmma_prefill_gpu(lw.gdn.w_beta_alpha_q8,
                                                                 scratch_.d_hc_mixed,
                                                                 scratch_.gdn_ws.d_act_q8,
                                                                 scratch_.gdn_ws.d_act_d,
                                                                 cn, scratch_.gdn_ws.d_beta_alpha_proj,
                                                                 -1, cfg_.q8_scale_mode, stream),
                                       "gemm_q8s_wmma(ssm_beta_alpha)", err_out)) {
                        return false;
                    }
                    d_beta_alpha = scratch_.gdn_ws.d_beta_alpha_proj;
                }
                float* direct_ssm_out =
                    cfg_.use_m61_dual_track_bf16_proj ? nullptr : scratch_.d_sublayer_out;
                if (!check_hip_err(gdn_prefill_chunk64_gpu(c_pos, cn, lw.gdn, gdn_state_local,
                                                           scratch_.gdn_ws, scratch_.d_attn_gated,
                                                           scratch_.d_hc_mixed, d_qkv_gate, d_beta_alpha,
                                                           nullptr, nullptr, nullptr, nullptr,
                                                           direct_ssm_out, nullptr, eps, stream,
                                                           d_qkv_gate_bf16, d_gdn_out_bf16),
                                   "gdn_prefill_chunk64_gpu", err_out)) {
                    return false;
                }
                if (cfg_.use_m61_dual_track_bf16_proj) {
                    if (d_gdn_out_bf16 != nullptr) {
                        if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.gdn.w_ssm_out_bf16,
                                                                           kHiddenDim, kGdnInnerWidth, cn,
                                                                           scratch_.d_sublayer_out,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16_precast(ssm_out)", err_out)) {
                            return false;
                        }
                    } else if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.gdn.w_ssm_out_bf16,
                                                                    kHiddenDim, kGdnInnerWidth,
                                                                    scratch_.d_attn_gated, cn,
                                                                    scratch_.d_sublayer_out,
                                                                    cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                              "gemm_bf16(ssm_out)", err_out)) {
                        return false;
                    }
                }
                if (!check_hip_err(run_phase_end(2, stream, &tm.gdn_ms), "gdn_phase_end", err_out)) {
                    return false;
                }
            } else {
                const int32_t slot = qsa_slot_index(il);
                QsaKvCacheGpu kv_local = views.qsa_kv[slot];
                if (kv_local.h_spill_bounce_pinned == nullptr && h_bounce != nullptr) {
                    kv_local.h_spill_bounce_pinned = h_bounce;
                    kv_local.spill_bounce_bytes = bounce_cap;
                }
                const bool need_sparse = (c_end > kQsaDenseThresholdLen);
                if (!check_hip_err(run_phase_begin(3, stream), "qsa_phase_begin", err_out)) return false;
                const bool qg_direct_bf16 =
                    (cfg_.use_m61_dual_track_bf16_proj &&
                     cfg_.bf16_rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
                     cn >= 512U && cn <= bf16_ctx_.max_tokens());
                const bool qsa_direct_out_bf16 =
                    (cfg_.use_m61_dual_track_bf16_proj &&
                     cfg_.bf16_rounding == Bf16OutRounding::kMatchLlamaBf16Hpa &&
                     cn >= 64U && cn <= bf16_ctx_.max_tokens());
                bf16_t* d_qsa_out_bf16 = qsa_direct_out_bf16 ? bf16_ctx_.tmp_x_bf16() : nullptr;

                // Split-stage >32K fast path: run Indexer + Top-512 + GPU Dedup first, then overlap
                // 14-core cold-KV gather & H2D DMA on stream_cold_dma with K/V/Q_gate GEMMs + QKV norm!
                const bool use_split_cold =
                    cfg_.use_m61_dual_track_bf16_proj &&
                    (kv_local.vram_ring_capacity > 0U) &&
                    (c_end > kv_local.vram_ring_capacity) &&
                    cold_kv_ctx_.persistent_layer_mode &&
                    (cold_kv_ctx_.d_ext_cold_slab != nullptr) &&
                    (cold_kv_ctx_.stream_cold_dma != nullptr) &&
                    (kv_local.h_k_host_kv != nullptr) &&
                    (kv_local.h_v_host_kv != nullptr) &&
                    (kv_local.h_spill_bounce_pinned != nullptr) &&
                    (kv_local.spill_bounce_bytes >= 65536ULL);

                if (use_split_cold) {
                    // Stage A: idx_k + idx_q GEMMs -> Indexer + Top-512 + GPU Dedup + record ev_dedup_ready
                    if ((!emit_attn_bf16 &&
                         !check_hip_err(cast_f32_to_bf16_gpu(scratch_.d_hc_mixed, bf16_ctx_.tmp_x_bf16(),
                                                             static_cast<std::size_t>(cn) * kHiddenDim, stream),
                                        "cast_bf16(qsa_x)", err_out)) ||
                        !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_idx_k_bf16,
                                                                       kIndexerDim, kHiddenDim, cn,
                                                                       scratch_.qsa_ws.d_idx_k_proj,
                                                                       cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(idx_k)", err_out) ||
                        !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_idx_q_bf16,
                                                                       kIndexerHeadsQ * kIndexerDim, kHiddenDim, cn,
                                                                       scratch_.qsa_ws.d_idx_q_proj,
                                                                       cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(idx_q)", err_out) ||
                        !check_hip_err(qsa_prefill_indexer_dedup_stage_gpu(
                                           c_pos, cn, lw.qsa, kv_local, scratch_.qsa_ws,
                                           scratch_.qsa_ws.d_idx_k_proj, scratch_.qsa_ws.d_idx_q_proj,
                                           nullptr, eps, stream, cold_kv_ctx_, opts.rope_pos_delta),
                                       "qsa_prefill_indexer_dedup_stage_gpu", err_out)) {
                        return false;
                    }

                    // Stage B: enqueue K, V, Q_gate GEMMs + QKV norm/rope on compute stream BEFORE CPU waits!
                    const float* d_qg = nullptr;
                    const bf16_t* d_qg_bf16 = nullptr;
                    if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_k_bf16,
                                                                       kAttnKVWidth, kHiddenDim, cn,
                                                                       scratch_.qsa_ws.d_k_proj,
                                                                       cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(attn_k)", err_out) ||
                        !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_v_bf16,
                                                                       kAttnKVWidth, kHiddenDim, cn,
                                                                       scratch_.qsa_ws.d_v_proj,
                                                                       cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                       "gemm_bf16(attn_v)", err_out)) {
                        return false;
                    }
                    if (qg_direct_bf16) {
                        if (!check_hip_err(gemm_bf16_prefill_bf16io_gpu(
                                               bf16_ctx_, lw.qsa.w_q_gate_bf16,
                                               kAttnQGateWidth, kHiddenDim,
                                               bf16_ctx_.tmp_x_bf16(), cn, bf16_ctx_.tmp_y_bf16(),
                                               cfg_.bf16_backend, stream),
                                           "gemm_bf16io(q_gate)", err_out)) {
                            return false;
                        }
                        d_qg_bf16 = bf16_ctx_.tmp_y_bf16();
                    } else {
                        if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_q_gate_bf16,
                                                                           kAttnQGateWidth, kHiddenDim, cn,
                                                                           scratch_.qsa_ws.d_q_gate_proj,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16(q_gate)", err_out)) {
                            return false;
                        }
                        d_qg = scratch_.qsa_ws.d_q_gate_proj;
                    }
                    if (!check_hip_err(qsa_prefill_qkv_norm_stage_gpu(
                                           c_pos, cn, lw.qsa, kv_local, scratch_.qsa_ws,
                                           d_qg, d_qg_bf16,
                                           scratch_.qsa_ws.d_k_proj, scratch_.qsa_ws.d_v_proj,
                                           nullptr, cfg_.fa2_accum_mode, eps, stream, opts.rope_pos_delta),
                                       "qsa_prefill_qkv_norm_stage_gpu", err_out)) {
                        return false;
                    }

                    // Stage C+D: concurrent 14-core cold-KV gather + H2D on stream_cold_dma -> wait -> FA-2
                    if (!check_hip_err(qsa_prefill_cold_stage_and_fa2_gpu(
                                           c_pos, cn, kv_local, scratch_.qsa_ws,
                                           scratch_.d_attn_gated, d_qsa_out_bf16,
                                           cfg_.fa2_accum_mode, stream, cold_kv_ctx_),
                                       "qsa_prefill_cold_stage_and_fa2_gpu", err_out)) {
                        return false;
                    }
                } else {
                    const float* d_qg = nullptr;
                    const bf16_t* d_qg_bf16 = nullptr;
                    const float* d_k = nullptr;
                    const float* d_v = nullptr;
                    const float* d_ik = nullptr;
                    const float* d_iq = nullptr;
                    if (cfg_.use_m61_dual_track_bf16_proj) {
                        // Pre-cast d_hc_mixed -> tmp_x_bf16 ONCE across all 4-5 QSA projections (already emitted by HC!)
                        if ((!emit_attn_bf16 &&
                             !check_hip_err(cast_f32_to_bf16_gpu(scratch_.d_hc_mixed, bf16_ctx_.tmp_x_bf16(),
                                                                 static_cast<std::size_t>(cn) * kHiddenDim, stream),
                                            "cast_bf16(qsa_x)", err_out)) ||
                            !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_k_bf16,
                                                                           kAttnKVWidth, kHiddenDim, cn,
                                                                           scratch_.qsa_ws.d_k_proj,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16(attn_k)", err_out) ||
                            !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_v_bf16,
                                                                           kAttnKVWidth, kHiddenDim, cn,
                                                                           scratch_.qsa_ws.d_v_proj,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16(attn_v)", err_out) ||
                            !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_idx_k_bf16,
                                                                           kIndexerDim, kHiddenDim, cn,
                                                                           scratch_.qsa_ws.d_idx_k_proj,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16(idx_k)", err_out)) {
                            return false;
                        }
                        d_k = scratch_.qsa_ws.d_k_proj;
                        d_v = scratch_.qsa_ws.d_v_proj;
                        d_ik = scratch_.qsa_ws.d_idx_k_proj;
                        if (need_sparse) {
                            if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_idx_q_bf16,
                                                                               kIndexerHeadsQ * kIndexerDim, kHiddenDim, cn,
                                                                               scratch_.qsa_ws.d_idx_q_proj,
                                                                               cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                               "gemm_bf16(idx_q)", err_out)) {
                                return false;
                            }
                            d_iq = scratch_.qsa_ws.d_idx_q_proj;
                        }
                        if (qg_direct_bf16) {
                            if (!check_hip_err(gemm_bf16_prefill_bf16io_gpu(
                                                   bf16_ctx_, lw.qsa.w_q_gate_bf16,
                                                   kAttnQGateWidth, kHiddenDim,
                                                   bf16_ctx_.tmp_x_bf16(), cn, bf16_ctx_.tmp_y_bf16(),
                                                   cfg_.bf16_backend, stream),
                                               "gemm_bf16io(q_gate)", err_out)) {
                                return false;
                            }
                            d_qg_bf16 = bf16_ctx_.tmp_y_bf16();
                        } else {
                            if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_q_gate_bf16,
                                                                               kAttnQGateWidth, kHiddenDim, cn,
                                                                               scratch_.qsa_ws.d_q_gate_proj,
                                                                               cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                               "gemm_bf16(q_gate)", err_out)) {
                                return false;
                            }
                            d_qg = scratch_.qsa_ws.d_q_gate_proj;
                        }
                    }
                    float* direct_attn_out =
                        cfg_.use_m61_dual_track_bf16_proj ? nullptr : scratch_.d_sublayer_out;
                    if (!check_hip_err(qsa_prefill_fa2_gpu(c_pos, cn, lw.qsa, kv_local, scratch_.qsa_ws,
                                                           scratch_.d_attn_gated, scratch_.d_hc_mixed,
                                                           d_qg, d_k, d_v, d_ik, d_iq, nullptr,
                                                           direct_attn_out, nullptr,
                                                           cfg_.fa2_accum_mode, eps, stream, d_qsa_out_bf16, d_qg_bf16,
                                                           &cold_kv_ctx_, opts.rope_pos_delta),
                                       "qsa_prefill_fa2_gpu", err_out)) {
                        return false;
                    }
                }
                if (cfg_.use_m61_dual_track_bf16_proj) {
                    if (d_qsa_out_bf16 != nullptr) {
                        if (!check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.qsa.w_out_bf16,
                                                                           kHiddenDim, kAttnOutWidth, cn,
                                                                           scratch_.d_sublayer_out,
                                                                           cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                           "gemm_bf16_precast(attn_output)", err_out)) {
                            return false;
                        }
                    } else if (!check_hip_err(gemm_bf16_prefill_gpu(bf16_ctx_, lw.qsa.w_out_bf16,
                                                                    kHiddenDim, kAttnOutWidth,
                                                                    scratch_.d_attn_gated, cn,
                                                                    scratch_.d_sublayer_out,
                                                                    cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                                              "gemm_bf16(attn_output)", err_out)) {
                        return false;
                    }
                }
                if (!check_hip_err(run_phase_end(3, stream, &tm.qsa_ms), "qsa_phase_end", err_out)) {
                    return false;
                }
            }

            // 3d. Fused Post-attention HC combine + pre-FFN HC mix (0 extra 32 MiB read!)
            float* d_inj_c = scratch_.d_hc_inject_macro + static_cast<std::size_t>(off) * kHcStreams;
            const bool emit_ffn_bf16 = (cn <= bf16_ctx_.max_tokens());
            if (!check_hip_err(run_phase_begin(1, stream), "hc_ffn_begin", err_out) ||
                !check_hip_err(hc_mix_prefill_gpu(bf16_ctx_, d_res_c, cn, lw.hc_ffn,
                                                  scratch_.hc_ws, scratch_.d_hc_gate_scratch,
                                                  scratch_.d_hc_mixed, d_inj_c,
                                                  eps, cfg_.bf16_backend, cfg_.bf16_rounding,
                                                  cfg_.q8_scale_mode, stream,
                                                  scratch_.d_sublayer_out, scratch_.d_hc_inject, d_res_c,
                                                  emit_ffn_bf16 ? bf16_ctx_.tmp_x_bf16() : nullptr),
                               "hc_mix_prefill(ffn_fused)", err_out) ||
                !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_ffn_end", err_out)) {
                return false;
            }

            // 3e. Quantize FFN input + Route Top-8 + BF16 Shared Expert into d_ffn_out_macro[off..+cn]
            if (!check_hip_err(run_phase_begin(4, stream), "moe_prep_begin", err_out) ||
                !check_hip_err(quantize_act_q8_prefill_gpu(
                                   scratch_.d_hc_mixed, cn, kHiddenDim,
                                   scratch_.d_x_qs_macro + static_cast<std::size_t>(off) * kHiddenDim,
                                   scratch_.d_x_d_macro + static_cast<std::size_t>(off) * (kHiddenDim / kQ8BlockSize),
                                   cfg_.q8_scale_mode, stream),
                               "quantize_act_q8(macro)", err_out) ||
                (!emit_ffn_bf16 &&
                 !check_hip_err(cast_f32_to_bf16_gpu(scratch_.d_hc_mixed, bf16_ctx_.tmp_x_bf16(),
                                                     static_cast<std::size_t>(cn) * kHiddenDim, stream),
                                "cast_bf16(ffn_x)", err_out)) ||
                !check_hip_err(gemm_bf16_prefill_precast_x_gpu(bf16_ctx_, lw.w_ffn_gate_inp_bf16,
                                                               kNumExperts, kHiddenDim, cn,
                                                               scratch_.moe_ws.d_logits_256,
                                                               cfg_.bf16_backend, cfg_.bf16_rounding, stream),
                               "gemm_bf16(moe_router)", err_out) ||
                !check_hip_err(moe_route_topk_prefill_gpu(
                                   scratch_.moe_ws.d_logits_256, cn,
                                   scratch_.d_topk_ids_macro + static_cast<std::size_t>(off) * kNumExpertsUsed,
                                   scratch_.d_topk_w_macro + static_cast<std::size_t>(off) * kNumExpertsUsed,
                                   stream),
                               "moe_route_topk(macro)", err_out) ||
                !check_hip_err(swiglu_shexp_bf16_prefill_gpu(
                                   bf16_ctx_, lw.w_shexp_gate_up_bf16, lw.w_shexp_down_bf16,
                                   lw.w_shexp_gate_inp_f32, scratch_.d_hc_mixed, cn,
                                   kHiddenDim, kSharedExpertFfnDim,
                                   scratch_.moe_ws.d_shexp_gu, scratch_.moe_ws.d_shexp_h,
                                   scratch_.d_ffn_out_macro + static_cast<std::size_t>(off) * kHiddenDim,
                                   nullptr, cfg_.bf16_rounding, stream, /*x_precast_in_ctx=*/true),
                               "swiglu_shexp(macro)", err_out) ||
                !check_hip_err(run_phase_end(4, stream, &tm.moe_ms), "moe_prep_end", err_out)) {
                return false;
            }
        }  // end micro-chunk loop

        // Async once-per-layer D2H host KV mirror overlapped with Full-Macro MoE + next 3 GDN layers!
        if (is_qsa_il) {
            const int32_t qslot = qsa_slot_index(il);
            QsaKvCacheGpu kv_m = views.qsa_kv[qslot];
            if (kv_m.h_spill_bounce_pinned == nullptr && h_bounce != nullptr) {
                kv_m.h_spill_bounce_pinned = h_bounce;
                kv_m.spill_bounce_bytes = bounce_cap;
            }
            const bool need_host_mirror =
                (kv_m.h_k_host_kv != nullptr && kv_m.h_v_host_kv != nullptr) &&
                (kv_m.vram_ring_capacity == 0U ||
                 (pos_start + n_tokens) > kv_m.vram_ring_capacity ||
                 opts.force_host_kv_mirror);
            if (need_host_mirror) {
                if (cold_kv_ctx_.stream_cold_dma != nullptr &&
                    cold_kv_ctx_.ev_qsa_kv_ready != nullptr &&
                    kv_mirror_thread_.joinable()) {
                    if (!check_hip_err(hipEventRecord(cold_kv_ctx_.ev_qsa_kv_ready, stream),
                                       "ev_qsa_kv_ready", err_out)) {
                        return false;
                    }
                    enqueue_async_kv_mirror(kv_m, pos_start, n_tokens);
                } else {
                    if (!check_hip_err(qsa_mirror_host_kv_range_gpu(kv_m, pos_start, n_tokens, stream, cold_kv_ctx_.dma_ev, cold_kv_ctx_.cpu_pool),
                                       "qsa_mirror_host_kv_range_gpu", err_out)) {
                        return false;
                    }
                }
            }
        }

        // 3f. Full-Macro MoE (presort all 256 experts ONCE per layer -> ~2 us tile emit per batch!)
        if (!check_hip_err(run_phase_begin(4, stream), "moe_macro_begin", err_out) ||
            !check_hip_err(moe_f32_to_i32_inplace_gpu(scratch_.d_ffn_out_macro, n_tokens, stream),
                           "moe_f32_to_i32(macro)", err_out) ||
            !check_hip_err(moe_presort_layer_gpu(scratch_.d_topk_ids_macro, scratch_.d_topk_w_macro,
                                                 n_tokens, scratch_.macro_moe_ws, stream),
                           "moe_presort_layer", err_out)) {
            return false;
        }
        if (scratch_.d_all_expert_counts != nullptr) {
            (void)hipMemcpyAsync(scratch_.d_all_expert_counts + static_cast<std::size_t>(il) * kNumExperts,
                                 scratch_.macro_moe_ws.d_expert_counts,
                                 kNumExperts * sizeof(uint32_t),
                                 hipMemcpyDeviceToDevice, stream);
        }

        if (layer_has_hot[il]) {
            const DeviceExpertPtrs* d_hot_l =
                scratch_.d_hot_layer_ptrs + static_cast<std::size_t>(il) * kNumExperts;
            if (!check_hip_err(moe_grouped_iu8_on_presorted_gpu(
                                   scratch_.d_x_qs_macro, scratch_.d_x_d_macro,
                                   n_tokens, d_hot_l, scratch_.macro_moe_ws,
                                   scratch_.d_ffn_out_macro, /*zero_output_first=*/false,
                                   moe_arm, cfg_.q8_scale_mode, stream, kNumExperts,
                                   /*accumulate_only=*/true),
                               "moe_grouped_iu8(hot_macro)", err_out)) {
                return false;
            }
        }
        const uint32_t gb_beg = layer_cold_beg[il];
        const uint32_t gb_end = gb_beg + layer_cold_cnt[il];
        for (uint32_t gb = gb_beg; gb < gb_end; ++gb) {
            const uint32_t slot = cold_plans[gb].slot;
            const DeviceExpertPtrs* d_cold_b =
                scratch_.d_cold_batch_ptrs + static_cast<std::size_t>(gb) * kNumExperts;
            if (!check_hip_err(moe_streamer_.wait_ready_on_compute(slot, stream),
                               "sdma_wait_ready", err_out) ||
                !check_hip_err(moe_grouped_iu8_on_presorted_gpu(
                                   scratch_.d_x_qs_macro, scratch_.d_x_d_macro,
                                   n_tokens, d_cold_b, scratch_.macro_moe_ws,
                                   scratch_.d_ffn_out_macro, /*zero_output_first=*/false,
                                   moe_arm, cfg_.q8_scale_mode, stream, cold_plans[gb].count,
                                   /*accumulate_only=*/true),
                               "moe_grouped_iu8(cold_macro)", err_out) ||
                !check_hip_err(moe_streamer_.mark_consumed_on_compute(slot, stream),
                               "sdma_mark_consumed", err_out)) {
                return false;
            }
            if (gb + n_vbufs < static_cast<uint32_t>(cold_plans.size())) {
                if (!enqueue_global_batch(gb + n_vbufs)) {
                    return set_err(err_out, "PrefillPipeline: SDMA cross-layer enqueue failed");
                }
            }
        }

        if (!check_hip_err(moe_i32_to_f32_inplace_gpu(scratch_.d_ffn_out_macro, n_tokens, stream),
                           "moe_i32_to_f32(macro)", err_out) ||
            !check_hip_err(run_phase_end(4, stream, &tm.moe_ms), "moe_macro_end", err_out)) {
            return false;
        }

        // 3g. Post-FFN HC combine: standalone before PLE inject (il==0) and final layer (il==39); 38 layers fuse into 3b!
        if (il + 1U == kNumBackboneLayers || has_ple_inject(il + 1U)) {
            if (!check_hip_err(run_phase_begin(1, stream), "hc_post_ffn_begin", err_out) ||
                !check_hip_err(hc_combine_gpu(scratch_.d_res_hc_macro, scratch_.d_ffn_out_macro,
                                              scratch_.d_hc_inject_macro, n_tokens,
                                              scratch_.d_res_hc_macro, stream),
                               "hc_combine(ffn_macro)", err_out) ||
                !check_hip_err(run_phase_end(1, stream, &tm.hc_ms), "hc_post_ffn_end", err_out)) {
                return false;
            }
        }
    }  // end 40-layer loop

    if (scratch_.d_all_expert_counts != nullptr) {
        (void)hipMemcpyAsync(last_expert_counts_.data(),
                             scratch_.d_all_expert_counts,
                             static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * sizeof(uint32_t),
                             hipMemcpyDeviceToHost, stream);
    }
    has_last_expert_counts_ = true;
    // Advance host-side PLE N-gram predecessor tokens for next macro-batch / Decode handoff
    ple_advance_token_history(views.ple_state, h_macro_tokens, n_tokens);

    // 4. Optional all-token h_nextn export
    const std::size_t nextn_elems = static_cast<std::size_t>(n_tokens) * kHcTotalWidth;
    if (opts.d_all_nextn_out != nullptr) {
        if (!check_hip_err(hipMemcpyAsync(opts.d_all_nextn_out, scratch_.d_res_hc_macro,
                                          nextn_elems * sizeof(float), hipMemcpyDeviceToDevice, stream),
                           "macro_d2d(d_all_nextn_out)", err_out)) {
            return false;
        }
    }
    if (opts.h_all_nextn_out != nullptr) {
        if (!wait_async_kv_mirror(err_out)) {
            return false;
        }
        if (!bounced_d2h(opts.h_all_nextn_out, scratch_.d_res_hc_macro,
                         nextn_elems * sizeof(float), "macro_d2h(h_all_nextn_out)")) {
            return false;
        }
    }

    PrefillResult res{};
    res.end_pos = pos_end;
    res.d_last_res_hc = scratch_.d_res_hc_macro + static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth;
    res.ple_prev_tok_minus2 = views.ple_state.prev_tok_minus2;
    res.ple_prev_tok_minus1 = views.ple_state.prev_tok_minus1;

    // 5. Final-macro, final-token-only output_hc + output_lm_head [1, 248320] FP32
    if (is_final_macro && (opts.compute_last_logits || opts.compute_last_argmax)) {
        if (views.output_lm_head_q8.qs_plane == nullptr || views.output_hc.w_norm_f32 == nullptr) {
            return set_err(err_out, "PrefillPipeline: output_hc or output_lm_head_q8 is null");
        }
        if (!check_hip_err(run_phase_begin(5, stream), "head_phase_begin", err_out) ||
            !check_hip_err(hc_mix_fused_gpu(res.d_last_res_hc, 1U, views.output_hc,
                                            scratch_.hc_ws, scratch_.d_last_norm, nullptr,
                                            eps, cfg_.hc_precision, stream),
                           "hc_mix_fused(output_hc)", err_out) ||
            !check_hip_err(gemv_q8s_decode_gpu(views.output_lm_head_q8, scratch_.d_last_norm,
                                               scratch_.d_head_q8, scratch_.d_head_d, 1U,
                                               scratch_.d_last_logits, nullptr, 0U, stream),
                           "gemv_q8s_decode(output_lm_head)", err_out)) {
            return false;
        }
        if (opts.d_last_logits_out != nullptr) {
            if (!check_hip_err(hipMemcpyAsync(opts.d_last_logits_out, scratch_.d_last_logits,
                                              kVocabSize * sizeof(float), hipMemcpyDeviceToDevice, stream),
                               "macro_d2d(d_last_logits_out)", err_out)) {
                return false;
            }
        }
        if (opts.h_last_logits_out != nullptr || opts.compute_last_argmax) {
            if (!wait_async_kv_mirror(err_out)) {
                return false;
            }
            float* dst = opts.h_last_logits_out ? opts.h_last_logits_out : h_last_logits_;
            if (!bounced_d2h(dst, scratch_.d_last_logits, kVocabSize * sizeof(float),
                             "macro_d2h(h_last_logits)")) {
                return false;
            }
        }
        if (!check_hip_err(run_phase_end(5, stream, &tm.head_ms), "head_phase_end", err_out)) {
            return false;
        }
        res.has_last_logits = true;
        res.d_last_logits = scratch_.d_last_logits;
        res.d_last_norm = scratch_.d_last_norm;
    }

    if (!wait_async_kv_mirror(err_out)) {
        return false;
    }
    if (!check_hip_err(hipStreamSynchronize(stream), "hipStreamSynchronize(macro_batch)", err_out)) {
        return false;
    }

    if (res.has_last_logits && opts.compute_last_argmax) {
        const float* src = opts.h_last_logits_out ? opts.h_last_logits_out : h_last_logits_;
        res.last_argmax_token = argmax_f32_min_id(src, kVocabSize);
        res.has_last_argmax = true;
    }

    const auto wall_t1 = std::chrono::steady_clock::now();
    tm.total_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    tm.sdma_wait_est_ms = moe_streamer_.sdma_wait_ms();
    res.timings = tm;
    res.ok = true;

    if (std::getenv("XCAL_PROF_DETAIL") != nullptr) {
        std::fprintf(stderr,
            "[macro-det] pos=%u n=%u | tot=%.1fms | embd=%.1f hc=%.1f gdn=%.1f qsa=%.1f moe=%.1f head=%.1f\n",
            pos_start, n_tokens, res.timings.total_ms,
            res.timings.embd_ple_ms, res.timings.hc_ms, res.timings.gdn_ms,
            res.timings.qsa_ms, res.timings.moe_ms, res.timings.head_ms);
    }
    if (out_result != nullptr) {
        *out_result = std::move(res);
    }
    return true;
}

bool PrefillPipeline::prefill_sequence(PrefillEngineViews& views,
                                       const int32_t* h_tokens,
                                       uint32_t pos_start,
                                       uint32_t n_tokens,
                                       const PrefillRequestOptions& opts,
                                       PrefillResult* out_result,
                                       const PrefillChunkCallback& on_chunk_done,
                                       std::string* err_out) {
    if (!initialized_) {
        return set_err(err_out, "PrefillPipeline: not initialized");
    }
    if (h_tokens == nullptr || n_tokens == 0U) {
        return set_err(err_out, "PrefillPipeline::prefill_sequence: empty token sequence");
    }
    if (pos_start + n_tokens > cfg_.max_ctx) {
        return set_err(err_out, "PrefillPipeline::prefill_sequence: sequence exceeds max_ctx");
    }

    PrefillTimingBreakdown total_tm{};
    PrefillResult last_res{};
    last_expert_counts_.fill(0U);
    has_last_expert_counts_ = false;

    // Layer-major macro-batch fast path for long prompts (> max_chunk_tokens, text M-RoPE):
    // amortizes 23.4 GB cold-expert PCIe streaming across M <= max_macro_tokens (8192) with
    // balanced macro splits (e.g. 4K -> 4096, 12K -> 6144+6144, 32K -> 4x8192).
    const bool use_macro =
        (opts.d_inp_pos_4d == nullptr) &&
        (opts.h_pos_4d == nullptr) &&
        (opts.num_image_spans == 0U) &&
        (n_tokens > cfg_.max_chunk_tokens) &&
        (scratch_.max_macro_tokens > cfg_.max_chunk_tokens);

    if (use_macro) {
        const uint32_t n_macros =
            (n_tokens + scratch_.max_macro_tokens - 1U) / scratch_.max_macro_tokens;
        const uint32_t base_m = n_tokens / n_macros;
        const uint32_t rem_m = n_tokens % n_macros;
        uint32_t off = 0U;
        for (uint32_t mi = 0U; mi < n_macros; ++mi) {
            const uint32_t macro_n = base_m + ((mi < rem_m) ? 1U : 0U);
            const bool is_final = (mi + 1U == n_macros);
            PrefillRequestOptions m_opts{};
            m_opts.rope_pos_delta = opts.rope_pos_delta;
            m_opts.force_host_kv_mirror = opts.force_host_kv_mirror;
            m_opts.compute_last_logits = is_final && opts.compute_last_logits;
            m_opts.compute_last_argmax = is_final && opts.compute_last_argmax;
            m_opts.h_last_logits_out = is_final ? opts.h_last_logits_out : nullptr;
            m_opts.d_last_logits_out = is_final ? opts.d_last_logits_out : nullptr;
            m_opts.h_all_nextn_out = opts.h_all_nextn_out
                                         ? (opts.h_all_nextn_out +
                                            static_cast<std::size_t>(off) * kHcTotalWidth)
                                         : nullptr;
            m_opts.d_all_nextn_out = opts.d_all_nextn_out
                                         ? (opts.d_all_nextn_out +
                                            static_cast<std::size_t>(off) * kHcTotalWidth)
                                         : nullptr;
            if (!prefill_macro_batch(views, h_tokens + off, pos_start + off, macro_n,
                                     is_final, m_opts, &last_res, err_out)) {
                return false;
            }
            total_tm.total_tokens += last_res.timings.total_tokens;
            total_tm.num_chunks += last_res.timings.num_chunks;
            total_tm.total_ms += last_res.timings.total_ms;
            total_tm.embd_ple_ms += last_res.timings.embd_ple_ms;
            total_tm.hc_ms += last_res.timings.hc_ms;
            total_tm.gdn_ms += last_res.timings.gdn_ms;
            total_tm.qsa_ms += last_res.timings.qsa_ms;
            total_tm.moe_ms += last_res.timings.moe_ms;
            total_tm.sdma_wait_est_ms += last_res.timings.sdma_wait_est_ms;
            total_tm.head_ms += last_res.timings.head_ms;
            if (on_chunk_done && !on_chunk_done(pos_start + off, macro_n, last_res.end_pos)) {
                return set_err(err_out, "PrefillPipeline::prefill_sequence: cancelled by callback");
            }
            off += macro_n;
        }
        last_res.timings = total_tm;
        if (out_result != nullptr) {
            *out_result = std::move(last_res);
        }
        return true;
    }

    for (uint32_t off = 0; off < n_tokens; off += cfg_.max_chunk_tokens) {
        const uint32_t chunk_n = std::min<uint32_t>(cfg_.max_chunk_tokens, n_tokens - off);
        const bool is_final = (off + chunk_n == n_tokens);

        PrefillRequestOptions chunk_opts{};
        chunk_opts.rope_pos_delta = opts.rope_pos_delta;
        chunk_opts.force_host_kv_mirror = opts.force_host_kv_mirror;
        chunk_opts.d_inp_pos_4d = opts.d_inp_pos_4d
                                      ? (opts.d_inp_pos_4d + static_cast<std::size_t>(off) * 4U)
                                      : nullptr;
        chunk_opts.h_pos_4d = opts.h_pos_4d
                                  ? (opts.h_pos_4d + static_cast<std::size_t>(off) * 4U)
                                  : nullptr;
        chunk_opts.image_spans = opts.image_spans;
        chunk_opts.num_image_spans = opts.num_image_spans;
        chunk_opts.span_token_offset = opts.span_token_offset + off;
        chunk_opts.compute_last_logits = is_final && opts.compute_last_logits;
        chunk_opts.compute_last_argmax = is_final && opts.compute_last_argmax;
        chunk_opts.h_last_logits_out = is_final ? opts.h_last_logits_out : nullptr;
        chunk_opts.d_last_logits_out = is_final ? opts.d_last_logits_out : nullptr;
        chunk_opts.h_all_nextn_out = opts.h_all_nextn_out
                                         ? (opts.h_all_nextn_out +
                                            static_cast<std::size_t>(off) * kHcTotalWidth)
                                         : nullptr;
        chunk_opts.d_all_nextn_out = opts.d_all_nextn_out
                                         ? (opts.d_all_nextn_out +
                                            static_cast<std::size_t>(off) * kHcTotalWidth)
                                         : nullptr;

        if (!prefill_single_chunk(views,
                                  h_tokens + off,
                                  pos_start + off,
                                  chunk_n,
                                  is_final,
                                  chunk_opts,
                                  &last_res,
                                  err_out)) {
            return false;
        }

        total_tm.total_tokens += last_res.timings.total_tokens;
        total_tm.num_chunks += 1U;
        total_tm.total_ms += last_res.timings.total_ms;
        total_tm.embd_ple_ms += last_res.timings.embd_ple_ms;
        total_tm.hc_ms += last_res.timings.hc_ms;
        total_tm.gdn_ms += last_res.timings.gdn_ms;
        total_tm.qsa_ms += last_res.timings.qsa_ms;
        total_tm.moe_ms += last_res.timings.moe_ms;
        total_tm.sdma_wait_est_ms += last_res.timings.sdma_wait_est_ms;
        total_tm.head_ms += last_res.timings.head_ms;

        if (on_chunk_done && !on_chunk_done(pos_start + off, chunk_n, last_res.end_pos)) {
            return set_err(err_out, "PrefillPipeline::prefill_sequence: cancelled by callback");
        }
    }

    last_res.timings = total_tm;
    if (out_result != nullptr) {
        *out_result = std::move(last_res);
    }
    return true;
}

}  // namespace xcal
