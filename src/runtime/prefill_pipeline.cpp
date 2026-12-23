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
                                     uint32_t max_ctx_len) noexcept {
    if (dev_buf == nullptr || max_chunk == 0U || max_ctx_len == 0U) {
        return false;
    }
    const std::size_t need = required_vram_bytes(max_chunk, max_ctx_len);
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

    const std::size_t hc_bytes = align_up(HcMixWorkspaceGpu::required_bytes(max_chunk), 128);
    void* hc_buf = take(hc_bytes);
    if (!hc_ws.bind(hc_buf, hc_bytes, max_chunk)) {
        return false;
    }

    // Mutually exclusive sublayer workspaces overlaid on one aligned slab
    const std::size_t ov_bytes = overlay_bytes(max_chunk, max_ctx_len);
    void* ov_buf = take(ov_bytes);
    if (!ple_ws.bind(ov_buf, ov_bytes, max_chunk) ||
        !gdn_ws.bind(ov_buf, ov_bytes, max_chunk) ||
        !qsa_ws.bind(ov_buf, ov_bytes, max_chunk, max_ctx_len) ||
        !moe_ws.bind(ov_buf, ov_bytes, max_chunk)) {
        return false;
    }

    max_chunk_tokens = max_chunk;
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
                                  PinnedHostArena& pinned_arena,
                                  std::string* err_out) {
    if (cfg_.max_chunk_tokens == 0U || cfg_.max_ctx == 0U) {
        return set_err(err_out, "PrefillPipeline: max_chunk_tokens and max_ctx must be > 0");
    }

    const std::size_t scratch_bytes =
        PrefillScratchLayout::required_vram_bytes(cfg_.max_chunk_tokens, cfg_.max_ctx);
    void* d_scratch = vram_arena.suballoc(scratch_bytes, 128);
    if (d_scratch == nullptr ||
        !scratch_.bind_vram(d_scratch, scratch_bytes, cfg_.max_chunk_tokens, cfg_.max_ctx)) {
        return set_err(err_out, "PrefillPipeline: failed to bind VRAM scratch layout");
    }

    const std::size_t c = cfg_.max_chunk_tokens;
    void* p_tok = nullptr;
    void* p_ple = nullptr;
    void* p_logits = nullptr;
    if (!pinned_arena.suballoc(c * kHiddenDim * sizeof(float), &p_tok, nullptr, 128) ||
        !pinned_arena.suballoc(c * kPleTotalDim * sizeof(float), &p_ple, nullptr, 128) ||
        !pinned_arena.suballoc(kVocabSize * sizeof(float), &p_logits, nullptr, 128)) {
        return set_err(err_out, "PrefillPipeline: failed to suballoc pinned host buffers");
    }
    h_tok_embd_ = static_cast<float*>(p_tok);
    h_ple_embd_ = static_cast<float*>(p_ple);
    h_last_logits_ = static_cast<float*>(p_logits);

    if (!bf16_ctx_.init(vram_arena, cfg_.max_chunk_tokens)) {
        return set_err(err_out, "PrefillPipeline: PrefillBf16Context::init failed");
    }
    if (cfg_.run_bf16_bakeoff_on_init && !bf16_ctx_.run_qwen4_bakeoff(vram_arena, nullptr)) {
        return set_err(err_out, "PrefillPipeline: PrefillBf16Context::run_qwen4_bakeoff failed");
    }
    if (!moe_streamer_.init(vram_arena, cfg_.streamer_ring_slots)) {
        return set_err(err_out, "PrefillPipeline: PrefillMoeStreamer::init failed");
    }

    if (cfg_.enable_phase_timing) {
        for (int i = 0; i < kNumTimingPhases; ++i) {
            if (!check_hip_err(hipEventCreate(&ev_start_[i]), "hipEventCreate(start)", err_out) ||
                !check_hip_err(hipEventCreate(&ev_stop_[i]), "hipEventCreate(stop)", err_out)) {
                release();
                return false;
            }
        }
        events_ready_ = true;
    }

    initialized_ = true;
    return true;
}

bool PrefillPipeline::init_with_arenas(VramArena& vram_arena,
                                       PinnedHostArena& pinned_arena,
                                       const PrefillPipelineConfig& cfg,
                                       std::string* err_out) {
    release();
    cfg_ = cfg;
    if (!init_common(vram_arena, pinned_arena, err_out)) {
        release();
        return false;
    }
    return true;
}

bool PrefillPipeline::init(const PrefillPipelineConfig& cfg, std::string* err_out) {
    release();
    cfg_ = cfg;
    const std::size_t vram_bytes = total_required_vram_bytes(cfg_);
    const std::size_t pinned_bytes =
        PrefillScratchLayout::required_pinned_bytes(cfg_.max_chunk_tokens) + 65536ULL;

    if (!owned_vram_.init(vram_bytes, VramAllocMode::kDeviceFast, cfg_.vram_safety_margin_bytes)) {
        return set_err(err_out, "PrefillPipeline: VramArena::init failed");
    }
    if (!owned_pinned_.init(pinned_bytes, PinnedMode::kCachedDma)) {
        release();
        return set_err(err_out, "PrefillPipeline: PinnedHostArena::init failed");
    }
    if (!init_common(owned_vram_, owned_pinned_, err_out)) {
        release();
        return false;
    }
    return true;
}

void PrefillPipeline::release() noexcept {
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

bool PrefillPipeline::prefill_single_chunk(const PrefillEngineViews& views,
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
    if (h_chunk_tokens == nullptr || n_tokens == 0U || n_tokens > cfg_.max_chunk_tokens) {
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

    const std::size_t tok_bytes = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
    const std::size_t ple_bytes = static_cast<std::size_t>(n_tokens) * kPleTotalDim * sizeof(float);
    if (!check_hip_err(hipMemcpyAsync(scratch_.d_tok_embd, h_tok_embd_, tok_bytes,
                                      hipMemcpyHostToDevice, stream),
                       "hipMemcpyAsync(tok_embd)", err_out) ||
        !check_hip_err(hipMemcpyAsync(scratch_.d_ple_embd, h_ple_embd_, ple_bytes,
                                      hipMemcpyHostToDevice, stream),
                       "hipMemcpyAsync(ple_embd)", err_out)) {
        return false;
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

        // 2b. Pre-attention Hyper-Connection mix
        if (!check_hip_err(run_phase_begin(1, stream), "hc_phase_begin", err_out) ||
            !check_hip_err(hc_mix_fused_gpu(scratch_.d_res_hc,
                                            n_tokens,
                                            lw.hc_attn,
                                            scratch_.hc_ws,
                                            scratch_.d_hc_mixed,
                                            scratch_.d_hc_inject,
                                            eps,
                                            cfg_.hc_precision,
                                            stream),
                           "hc_mix_fused(attn)", err_out) ||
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
            if (!check_hip_err(qsa_prefill_fa2_gpu(pos_start,
                                                   n_tokens,
                                                   lw.qsa,
                                                   kv_local,
                                                   scratch_.qsa_ws,
                                                   scratch_.d_attn_gated,
                                                   scratch_.d_hc_mixed,
                                                   d_qg, d_k, d_v, d_ik, d_iq,
                                                   opts.d_inp_pos_4d,
                                                   direct_attn_out,
                                                   nullptr,
                                                   cfg_.fa2_accum_mode,
                                                   eps,
                                                   stream),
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
            !check_hip_err(hc_mix_fused_gpu(scratch_.d_res_hc,
                                            n_tokens,
                                            lw.hc_ffn,
                                            scratch_.hc_ws,
                                            scratch_.d_hc_mixed,
                                            scratch_.d_hc_inject,
                                            eps,
                                            cfg_.hc_precision,
                                            stream),
                           "hc_mix_fused(ffn)", err_out) ||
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
                                                    stream),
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
    ple_advance_token_history(const_cast<PlePrefillStateGpu&>(views.ple_state),
                              h_chunk_tokens, n_tokens);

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
        if (!check_hip_err(hipMemcpyAsync(opts.h_all_nextn_out,
                                          scratch_.d_res_hc,
                                          nextn_elems * sizeof(float),
                                          hipMemcpyDeviceToHost,
                                          stream),
                           "hipMemcpyAsync(h_all_nextn_out)", err_out)) {
            return false;
        }
    }

    PrefillResult res{};
    res.end_pos = pos_end;
    res.d_last_res_hc = scratch_.d_res_hc + static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth;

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
            if (!check_hip_err(hipMemcpyAsync(dst,
                                              scratch_.d_last_logits,
                                              kVocabSize * sizeof(float),
                                              hipMemcpyDeviceToHost,
                                              stream),
                               "hipMemcpyAsync(h_last_logits)", err_out)) {
                return false;
            }
        }
        if (!check_hip_err(run_phase_end(5, stream, &tm.head_ms), "head_phase_end", err_out)) {
            return false;
        }
        res.has_last_logits = true;
        res.d_last_logits = scratch_.d_last_logits;
    }

    if (!check_hip_err(hipStreamSynchronize(stream), "hipStreamSynchronize(prefill_chunk)", err_out)) {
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

    if (out_result != nullptr) {
        *out_result = std::move(res);
    }
    return true;
}

bool PrefillPipeline::prefill_sequence(const PrefillEngineViews& views,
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

    for (uint32_t off = 0; off < n_tokens; off += cfg_.max_chunk_tokens) {
        const uint32_t chunk_n = std::min<uint32_t>(cfg_.max_chunk_tokens, n_tokens - off);
        const bool is_final = (off + chunk_n == n_tokens);

        PrefillRequestOptions chunk_opts{};
        chunk_opts.d_inp_pos_4d = opts.d_inp_pos_4d
                                      ? (opts.d_inp_pos_4d + static_cast<std::size_t>(off) * 4U)
                                      : nullptr;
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
