#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "xcal/config.hpp"
#include "xcal/memory_arena.hpp"

namespace xcal {

// ============================================================================
// M10.2 GPU Wave32 Stochastic Sampler & Lossless Rejection Sampler (gfx1101)
//   - 100% ScratchSize == 0 & Spill == 0, zero dynamic hipMalloc, ~100 KiB VRAM
//   - Exact parity (< 1e-5) with CPU filtered distribution (T, min_p, top_k, top_p)
//   - Supports V=65,536 (ascending row_map) & V=248,320 full vocab
//   - Supports Leviathan/DeepMind residual resampling max(0, p - q) &
//     lossless suffix_copy (q(d)=1, conditional p(x)/(1-p(d))) in 1 sync!
// ============================================================================

inline constexpr uint32_t kGpuSamplePartBlocks = 64U;
inline constexpr uint32_t kGpuSampleHistBins = 256U;
inline constexpr uint32_t kGpuSampleMaxBinCands = 2048U;

struct GpuPenaltyParams {
    const uint16_t* d_token_counts = nullptr;  // [kVocabSize] confirmed counts (nullptr => disabled fast path)
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint32_t num_extra = 0U;                   // 0..kMaxDraftSteps extra speculative tokens
    uint32_t per_row_progressive = 0U;         // 1 => verify row r uses extra_tokens[0..r-1]
    int32_t extra_tokens[kMaxDraftSteps]{};

    bool enabled() const noexcept {
        return d_token_counts != nullptr &&
               ((repeat_penalty != 1.0f && repeat_penalty > 0.0f) ||
                presence_penalty != 0.0f ||
                frequency_penalty != 0.0f);
    }
};

struct alignas(16) GpuTokenUpdateBatch {
    uint32_t count = 0U;
    int32_t tokens[kMaxVerifyTokens]{};
};

struct GpuSamplingConfig {
    float temperature = 1.0f;
    uint32_t top_k = 0U;
    float top_p = 1.0f;
    float min_p = 0.0f;
    GpuPenaltyParams penalty{};
};

struct alignas(16) GpuFilteredDistDesc {
    float max_logit = 0.0f;
    float inv_temp = 1.0f;
    float z_raw_t = 0.0f;               // sum exp((l - max_l) / T)
    float p_max_t = 0.0f;               // 1.0f / z_raw_t (temperature-aware top-1 prob)
    float min_p = 0.0f;                 // threshold on unnormalized w = exp((l - max_l) / T)
    float cutoff_w = 0.0f;              // smallest kept w
    uint32_t cutoff_tok = 0xFFFFFFFFU;  // largest kept tok at w == cutoff_w
    float z_kept = 0.0f;                // sum of kept w_i
    uint32_t argmax_tok = 0U;
    uint32_t gather_bin = 256U;
    uint32_t k_rem = 0U;
    uint32_t needs_cpu_fallback = 0U;
    double sum_before_bin = 0.0;
    double target_cum = 0.0;
    float sampled_q = 0.0f;             // populated for draft steps (q(d_i))
    uint32_t second_gather_bin = 256U;
};

struct alignas(16) GpuSampleDraftResult {
    int32_t token_id = 0;
    float p_max_t = 0.0f;
    float sampled_q = 0.0f;
    uint32_t needs_cpu_fallback = 0U;
};

enum class GpuVerifySampleMode : uint32_t {
    kPureP = 0U,           // All drafts accepted -> sample from target row s_act
    kExcludeOne = 1U,      // suffix_copy rejected -> sample p_j(v) for v != exclude_tok
    kResidualPMinusQ = 2U  // MTP draft rejected -> sample norm(max(0, p_j(v) - q_j(v)))
};

struct alignas(16) GpuVerifyRejectArgs {
    uint32_t s_act = 0U;
    uint32_t used_suffix_copy = 0U;
    int32_t proposal_tokens[kMaxDraftSteps]{};
    double u_acc[kMaxDraftSteps]{};
    double u_bonus_at[kMaxVerifyTokens]{};
};

struct alignas(16) GpuVerifyRejectResult {
    uint32_t num_accepted = 0U;
    uint32_t sample_row = 0U;
    uint32_t mode = 0U;
    int32_t exclude_tok = -1;
    int32_t bonus_token = 0;
    uint32_t needs_cpu_fallback = 0U;
    double u_bonus = 0.0;
    int32_t emitted_tokens[kMaxVerifyTokens]{};
};

struct GpuSamplerWorkspace {
    GpuFilteredDistDesc* d_descs = nullptr;       // [kMaxVerifyTokens]
    GpuFilteredDistDesc* d_draft_descs = nullptr; // [kMaxDraftSteps]
    float* d_part_max = nullptr;                  // [kMaxVerifyTokens * 64]
    float* d_part_sum = nullptr;                  // [kMaxVerifyTokens * 64]
    uint32_t* d_part_idx = nullptr;               // [kMaxVerifyTokens * 64]
    uint32_t* d_hist_cnt = nullptr;               // [kMaxVerifyTokens * 256]
    unsigned long long* d_hist_sum_u64 = nullptr; // [kMaxVerifyTokens * 256]
    float* d_bin_w = nullptr;                     // [kMaxVerifyTokens * 2048]
    uint32_t* d_bin_tok = nullptr;                // [kMaxVerifyTokens * 2048]
    uint32_t* d_bin_cnt = nullptr;                // [kMaxVerifyTokens]
    double* d_chunk_sum_a = nullptr;              // [64]
    double* d_chunk_sum_b = nullptr;              // [64]
    int32_t* d_chunk_last_a = nullptr;            // [64]
    int32_t* d_chunk_last_b = nullptr;            // [64]
    GpuSampleDraftResult* d_draft_out = nullptr;  // [1]
    GpuVerifyRejectResult* d_verify_out = nullptr;// [1]
    uint16_t* d_token_counts = nullptr;           // [kVocabSize] (~485 KiB, 0 slot loss)

    static constexpr std::size_t required_vram_bytes() noexcept {
        return align_up(static_cast<std::size_t>(kMaxVerifyTokens) * sizeof(GpuFilteredDistDesc), 256) +
               align_up(static_cast<std::size_t>(kMaxDraftSteps) * sizeof(GpuFilteredDistDesc), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(float), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(float), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(uint32_t), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleHistBins * sizeof(uint32_t), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleHistBins * sizeof(unsigned long long), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleMaxBinCands * sizeof(float), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleMaxBinCands * sizeof(uint32_t), 256) +
               align_up(static_cast<std::size_t>(kMaxVerifyTokens) * sizeof(uint32_t), 256) +
               2ULL * align_up(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(double), 256) +
               2ULL * align_up(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(int32_t), 256) +
               align_up(sizeof(GpuSampleDraftResult), 256) +
               align_up(sizeof(GpuVerifyRejectResult), 256) +
               align_up(static_cast<std::size_t>(kVocabSize) * sizeof(uint16_t), 256);
    }

    bool bind_vram(void* base, std::size_t bytes) noexcept {
        if (base == nullptr || bytes < required_vram_bytes()) {
            return false;
        }
        auto* p = static_cast<uint8_t*>(base);
        auto take = [&](std::size_t n) noexcept -> void* {
            void* out = p;
            p += align_up(n, 256);
            return out;
        };
        d_descs = static_cast<GpuFilteredDistDesc*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * sizeof(GpuFilteredDistDesc)));
        d_draft_descs = static_cast<GpuFilteredDistDesc*>(
            take(static_cast<std::size_t>(kMaxDraftSteps) * sizeof(GpuFilteredDistDesc)));
        d_part_max = static_cast<float*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(float)));
        d_part_sum = static_cast<float*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(float)));
        d_part_idx = static_cast<uint32_t*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSamplePartBlocks * sizeof(uint32_t)));
        d_hist_cnt = static_cast<uint32_t*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleHistBins * sizeof(uint32_t)));
        d_hist_sum_u64 = static_cast<unsigned long long*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleHistBins * sizeof(unsigned long long)));
        d_bin_w = static_cast<float*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleMaxBinCands * sizeof(float)));
        d_bin_tok = static_cast<uint32_t*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * kGpuSampleMaxBinCands * sizeof(uint32_t)));
        d_bin_cnt = static_cast<uint32_t*>(
            take(static_cast<std::size_t>(kMaxVerifyTokens) * sizeof(uint32_t)));
        d_chunk_sum_a = static_cast<double*>(
            take(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(double)));
        d_chunk_sum_b = static_cast<double*>(
            take(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(double)));
        d_chunk_last_a = static_cast<int32_t*>(
            take(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(int32_t)));
        d_chunk_last_b = static_cast<int32_t*>(
            take(static_cast<std::size_t>(kGpuSamplePartBlocks) * sizeof(int32_t)));
        d_draft_out = static_cast<GpuSampleDraftResult*>(take(sizeof(GpuSampleDraftResult)));
        d_verify_out = static_cast<GpuVerifyRejectResult*>(take(sizeof(GpuVerifyRejectResult)));
        d_token_counts = static_cast<uint16_t*>(
            take(static_cast<std::size_t>(kVocabSize) * sizeof(uint16_t)));
        return true;
    }
};

// Increments device-side saturated uint16_t token frequency counts for 1..kMaxVerifyTokens confirmed tokens.
hipError_t gpu_token_counts_add(uint16_t* d_token_counts,
                                const GpuTokenUpdateBatch& batch,
                                hipStream_t stream) noexcept;

// Greedy argmax + temperature-1.0 p_max stats with GPU penalties applied (writes ws.d_descs[0..n_rows-1]).
hipError_t gpu_greedy_argmax_penalized(const float* d_logits,
                                       uint32_t n_rows,
                                       uint32_t vocab_len,
                                       const uint32_t* d_row_map,
                                       const GpuPenaltyParams& pen,
                                       GpuSamplerWorkspace& ws,
                                       hipStream_t stream) noexcept;

// Computes exact GpuFilteredDistDesc for `n_rows` (1..kMaxVerifyTokens) rows of `[n_rows, vocab_len]`.
hipError_t gpu_build_filtered_dist(const float* d_logits,
                                   uint32_t n_rows,
                                   uint32_t vocab_len,
                                   const uint32_t* d_row_map,
                                   const GpuSamplingConfig& cfg,
                                   GpuSamplerWorkspace& ws,
                                   hipStream_t stream) noexcept;

// Computes filtered dist + temperature-aware p_max(T) + samples 1 draft token for draft `step_idx`,
// saving its descriptor & sampled_q into `ws.d_draft_descs[step_idx]` and writing result to `ws.d_draft_out`.
hipError_t gpu_sample_draft_step(const float* d_draft_logits_row,
                                 uint32_t vocab_len,
                                 const uint32_t* d_row_map,
                                 uint32_t step_idx,
                                 const GpuSamplingConfig& cfg,
                                 double u_draw,
                                 GpuSamplerWorkspace& ws,
                                 hipStream_t stream) noexcept;

// Full GPU Verify Rejection Sampling + Residual/Bonus Categorical Resampling in a single async launch chain.
// Reads target logits `[1 + args.s_act, kVocabSize]`, draft logits `[s_act, draft_vocab_len]` (when
// `!args.used_suffix_copy`), and uses `d_q_full_scratch` (`[kVocabSize]` floats, e.g. unused row 4 of
// `d_logits_buf_`) when scattering 65K draft probabilities for residual resampling.
// Final result is written to `ws.d_verify_out`.
hipError_t gpu_verify_and_accept_stochastic(const float* d_target_logits,
                                            const float* d_draft_logits,
                                            uint32_t draft_vocab_len,
                                            const uint32_t* d_draft_row_map,
                                            float* d_q_full_scratch,
                                            const GpuSamplingConfig& cfg,
                                            const GpuVerifyRejectArgs& args,
                                            GpuSamplerWorkspace& ws,
                                            hipStream_t stream) noexcept;

// Debug / Unit-Test helper: materializes exact full-vocab [kVocabSize] probabilities for row `row_idx`
// of `ws.d_descs` into `d_out_probs` (for < 1e-5 element-wise parity checks against CPU reference).
hipError_t gpu_materialize_filtered_probs_debug(const float* d_logits_row,
                                                uint32_t vocab_len,
                                                const uint32_t* d_row_map,
                                                const GpuFilteredDistDesc* d_desc,
                                                float* d_out_full_probs,
                                                hipStream_t stream,
                                                const GpuPenaltyParams& pen = {}) noexcept;

// Debug / Unit-Test helper: materializes normalized residual distribution norm(max(0, p - q))
// (or suffix_copy conditional p(x)/(1-p(d)) when `used_suffix_copy` is true) into `d_out_resid[kVocabSize]`.
hipError_t gpu_materialize_residual_probs_debug(const float* d_target_logits_row,
                                                const GpuFilteredDistDesc* d_target_desc,
                                                const float* d_draft_logits_row,
                                                uint32_t draft_vocab_len,
                                                const uint32_t* d_draft_row_map,
                                                const GpuFilteredDistDesc* d_draft_desc,
                                                bool used_suffix_copy,
                                                int32_t exclude_tok,
                                                float* d_q_full_scratch,
                                                GpuSamplerWorkspace& ws,
                                                float* d_out_resid,
                                                hipStream_t stream,
                                                const GpuPenaltyParams& pen = {}) noexcept;

}  // namespace xcal
