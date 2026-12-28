#include "xcal/engine.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "src/hip/hip_utils.hpp"
#include "xcal/mtp_drafter.hpp"
#include "xcal/prefill_ops.hpp"
#include "xcal/prefill_pipeline.hpp"
#include "xcal/telemetry.hpp"

namespace xcal {

const char* sched_mode_name(SchedMode mode) noexcept {
    switch (mode) {
        case SchedMode::kSync:              return "M3.1-Sync";
        case SchedMode::kZeroSyncGraph:     return "M4.1-ZeroSync-Full40L-Graph";
        case SchedMode::kZeroSyncSegmented: return "M4.1-ZeroSync-Segmented-Graph";
        case SchedMode::kZeroSyncEager:     return "M4.1-ZeroSync-Eager";
        case SchedMode::kAutoFastest:       return "M4.1-AutoFastest";
        default:                            return "Unknown";
    }
}

namespace {

using namespace hip_detail;

inline bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

inline constexpr uint32_t kQsaIdxRawRingCap = 2048U;  // Power-of-2 >= chunk(1024) + verify(5)
inline constexpr uint32_t kArgmaxBlocks = 256U;
inline constexpr uint32_t kMaxQsaBuckets = 10U;       // Bucket 0: L<=2051; 1..9: 1K..256K pools

// Single 64-byte cacheline in 16 GiB ReBAR VRAM posted by CPU 0 via MOVDIR64B prior to
// hipGraphLaunch so a single captured 40-layer hipGraphExec_t per T in {1..4} runs across
// arbitrary positions and conv/replay bank flips with zero graph recapture!
struct alignas(64) DecodeStepCtlDev {
    uint32_t start_pos = 0;
    uint32_t n_tokens = 1;
    int32_t rope_pos_delta = 0;  // kv_cell_pos - logical_rope_pos (0 for text-only)
    uint32_t reserved_hdr = 0;
    PleConvCtlDev ple_ctl{};    // 16 B
    GdnReplayCtlDev gdn_ctl{};  // 32 B
};
static_assert(sizeof(DecodeStepCtlDev) == 64, "DecodeStepCtlDev must fit in 1 x 64B cacheline");

// ============================================================================
// 1. blk.1 PLE Async ReBAR Consumer Kernel (ScratchSize == 0)
//    Overlaps CPU HostEmbdPle shard2 16-head gather during blk.0 GPU execution!
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_ple_wait_rebar_box(
    const uint64_t* __restrict__ d_step_base_seq,
    uint32_t n_tokens,
    CpuReplyBox* __restrict__ d_ple_box,
    LayerDoorbell* __restrict__ d_abort_bell,
    uint32_t* __restrict__ d_abort_flag,
    float* __restrict__ d_out_ple_embd) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_abort;
    const uint32_t tid = threadIdx.x;
    if (tid == 0U) {
        if (d_abort_flag != nullptr && *d_abort_flag != 0U) {
            s_abort = 1U;
        } else {
            const uint64_t seq = doorbell_make_seq(*d_step_base_seq, 0U);
            uint64_t* ab_ptr = (d_abort_bell != nullptr) ? &d_abort_bell->gpu_ready_seq : nullptr;
            const bool ok = doorbell_gpu_poll_acquire(&d_ple_box->cpu_done_seq, seq, ab_ptr);
            if (!ok && d_abort_flag != nullptr) {
                *d_abort_flag = 1U;
            }
            s_abort = ok ? 0U : 1U;
        }
    }
    __syncthreads();
    if (s_abort != 0U) {
        return;
    }
    const uint32_t total = n_tokens * kHiddenDim;
    for (uint32_t i = tid; i < total; i += 256U) {
        d_out_ple_embd[i] = __builtin_nontemporal_load(&d_ple_box->cpu_moe_out[i]);
    }
#else
    (void)d_step_base_seq; (void)n_tokens; (void)d_ple_box;
    (void)d_abort_bell; (void)d_abort_flag; (void)d_out_ple_embd;
#endif
}

// ============================================================================
// 2. Device-Indirect GPU Hot-Expert SwiGLU Kernels (ScratchSize == 0)
//    Reads `d_part->num_gpu_experts`, `d_part->gpu_vram_slots[m]`, and
//    `d_part->gpu_weights[m * NTok + t]` directly on GPU (0 host sync, Graph-safe,
//    and bit-exact with M1.2/M3.1 sequential `swiglu_expert_q8s_gpu`!).
// ============================================================================

template <int NTok>
__global__ __launch_bounds__(256, 4) void k_indirect_hot_gate_up_q8s(
    const uint8_t* __restrict__ d_slots_base,
    const MoeRoutePartition* __restrict__ d_part,
    const int8_t* __restrict__ d_x_qs,
    const float* __restrict__ d_x_d,
    float* __restrict__ d_out_gu) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kCols = kHiddenDim;                    // 2048
    constexpr uint32_t kBlocks = kCols / kQ8BlockSize;        // 64
    constexpr uint32_t kOutRows = 2U * kExpertFfnDim;         // 1024

    const uint32_t m = blockIdx.y;
    if (m >= d_part->num_gpu_experts) {
        return;
    }
    const int32_t slot = d_part->gpu_vram_slots[m];
    if (slot < 0) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t row = blockIdx.x * 8U + wave_id;
    if (row >= kOutRows) {
        return;
    }

    const uint8_t* slot_base = d_slots_base + static_cast<std::size_t>(slot) * kTrunkExpertStrideBytes;
    const auto* w_qs = reinterpret_cast<const int8_t*>(slot_base) + static_cast<std::size_t>(row) * kCols;
    const auto* w_d = reinterpret_cast<const fp16_t*>(slot_base + kTrunkExpertGateUpQsBytes) +
                      static_cast<std::size_t>(row) * kBlocks;

    const uint32_t c0 = lane * 16U;
    const uint32_t b0 = c0 >> 5U;
    const uint4 wq0 = *reinterpret_cast<const uint4*>(w_qs + c0);
    const uint4 wq1 = *reinterpret_cast<const uint4*>(w_qs + c0 + 512U);
    const uint4 wq2 = *reinterpret_cast<const uint4*>(w_qs + c0 + 1024U);
    const uint4 wq3 = *reinterpret_cast<const uint4*>(w_qs + c0 + 1536U);
    const float ws0 = dev_f16_bits_to_f32(w_d[b0].bits);
    const float ws1 = dev_f16_bits_to_f32(w_d[b0 + 16U].bits);
    const float ws2 = dev_f16_bits_to_f32(w_d[b0 + 32U].bits);
    const float ws3 = dev_f16_bits_to_f32(w_d[b0 + 48U].bits);
    const bool even = ((lane & 1U) == 0U);

    float* gu_m = d_out_gu + static_cast<std::size_t>(m) * (NTok * kOutRows);
    const float* mw = d_part->gpu_weights + static_cast<std::size_t>(m) * NTok;
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        if (mw[t] == 0.0f) {
            continue;
        }
        const int8_t* xqt = d_x_qs + static_cast<std::size_t>(t) * kCols;
        const float* xdt = d_x_d + static_cast<std::size_t>(t) * kBlocks;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xqt + c0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xqt + c0 + 512U);
        const uint4 x2 = *reinterpret_cast<const uint4*>(xqt + c0 + 1024U);
        const uint4 x3 = *reinterpret_cast<const uint4*>(xqt + c0 + 1536U);

        int32_t s0 = sdot16_i8_u4(wq0, x0); s0 += __shfl_xor(s0, 1, 32);
        int32_t s1 = sdot16_i8_u4(wq1, x1); s1 += __shfl_xor(s1, 1, 32);
        int32_t s2 = sdot16_i8_u4(wq2, x2); s2 += __shfl_xor(s2, 1, 32);
        int32_t s3 = sdot16_i8_u4(wq3, x3); s3 += __shfl_xor(s3, 1, 32);

        float v = 0.0f;
        if (even) {
            v += (ws0 * xdt[b0]) * static_cast<float>(s0);
            v += (ws1 * xdt[b0 + 16U]) * static_cast<float>(s1);
            v += (ws2 * xdt[b0 + 32U]) * static_cast<float>(s2);
            v += (ws3 * xdt[b0 + 48U]) * static_cast<float>(s3);
        }
        v += __shfl_xor(v, 16, 32);
        v += __shfl_xor(v, 8, 32);
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        if (lane == 0U) {
            gu_m[static_cast<std::size_t>(t) * kOutRows + row] = v;
        }
    }
#else
    (void)d_slots_base; (void)d_part; (void)d_x_qs; (void)d_x_d; (void)d_out_gu;
#endif
}

template <int NTok, bool RoundScaleFp16 = true>
__global__ __launch_bounds__(256, 4) void k_indirect_hot_swiglu_q8(
    const MoeRoutePartition* __restrict__ d_part,
    const float* __restrict__ d_hot_gu,
    int8_t* __restrict__ d_out_h_qs,
    float* __restrict__ d_out_h_d) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kFfnDim = kExpertFfnDim;              // 512
    constexpr uint32_t kBlocksPerTok = kFfnDim / 32U;        // 16
    constexpr uint32_t kTotalBlocks = NTok * kBlocksPerTok;

    const uint32_t m = blockIdx.y;
    if (m >= d_part->num_gpu_experts) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t g_blk = blockIdx.x * 8U + wave_id;
    if (g_blk >= kTotalBlocks) {
        return;
    }

    const uint32_t t = g_blk / kBlocksPerTok;
    if (d_part->gpu_weights[static_cast<std::size_t>(m) * NTok + t] == 0.0f) {
        return;
    }
    const uint32_t b = g_blk % kBlocksPerTok;
    const uint32_t sub_tile = lane >> 4U;
    const uint32_t lane16 = lane & 15U;

    const float* gu_m = d_hot_gu + static_cast<std::size_t>(m) * (NTok * 2U * kFfnDim);
    const std::size_t gu_tok_base = static_cast<std::size_t>(t) * (2U * kFfnDim);
    const uint32_t gate_idx = (b * 2U + sub_tile) * 32U + lane16;
    const float g = gu_m[gu_tok_base + gate_idx];
    const float u = gu_m[gu_tok_base + gate_idx + 16U];
    const float h = dev_silu(g) * u;

    int8_t q = 0;
    float d = 0.0f;
    if constexpr (RoundScaleFp16) {
        wave32_quantize_q8_lane(h, q, d);
    } else {
        const float amax = wave32_max_f32(fabsf(h));
        d = amax * (1.0f / 127.0f);
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qi = static_cast<int32_t>(roundf(h * id));
        qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
        q = static_cast<int8_t>(qi);
    }

    int8_t* hq_m = d_out_h_qs + static_cast<std::size_t>(m) * (NTok * kFfnDim);
    float* hd_m = d_out_h_d + static_cast<std::size_t>(m) * kTotalBlocks;
    hq_m[static_cast<std::size_t>(t) * kFfnDim + b * 32U + lane] = q;
    if (lane == 0U) {
        hd_m[g_blk] = d;
    }
#else
    (void)d_part; (void)d_hot_gu; (void)d_out_h_qs; (void)d_out_h_d;
#endif
}

template <int NTok>
__global__ __launch_bounds__(128, 4) void k_indirect_hot_down_accum_q8s(
    const uint8_t* __restrict__ d_slots_base,
    const MoeRoutePartition* __restrict__ d_part,
    const int8_t* __restrict__ d_hot_h_qs,
    const float* __restrict__ d_hot_h_d,
    float* __restrict__ d_out_gpu_moe) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kCols = kExpertFfnDim;                 // 512
    constexpr uint32_t kBlocks = kCols / kQ8BlockSize;        // 16
    constexpr uint32_t kOutRows = kHiddenDim;                 // 2048
    constexpr std::size_t kDownQsOff = kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
    constexpr std::size_t kDownDOff = kDownQsOff + kTrunkExpertDownQsBytes;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t row = blockIdx.x * 4U + wave_id;
    if (row >= kOutRows) {
        return;
    }
    const uint32_t n_gpu = d_part->num_gpu_experts;

    float total_acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        total_acc[t] = 0.0f;
    }

    const uint32_t col = lane * 16U;
    const uint32_t blk = col >> 5U;
    const bool even = ((lane & 1U) == 0U);
    const std::size_t row_qs_off = static_cast<std::size_t>(row) * kCols + col;
    const std::size_t row_d_off = static_cast<std::size_t>(row) * kBlocks + blk;

    auto accum_one = [&](uint32_t m, uint4 wq, uint16_t wd_bits) {
        const float w_scale = dev_f16_bits_to_f32(wd_bits);
        const int8_t* hq_m = d_hot_h_qs + static_cast<std::size_t>(m) * (NTok * kCols);
        const float* hd_m = d_hot_h_d + static_cast<std::size_t>(m) * (NTok * kBlocks);
        const float* mw = d_part->gpu_weights + static_cast<std::size_t>(m) * NTok;
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float tw = mw[t];
            if (tw == 0.0f) {
                continue;
            }
            const uint4 xq = *reinterpret_cast<const uint4*>(hq_m + static_cast<std::size_t>(t) * kCols + col);
            int32_t sumi = sdot16_i8_u4(wq, xq);
            sumi += __shfl_xor(sumi, 1, 32);
            float part = even ? ((w_scale * hd_m[static_cast<std::size_t>(t) * kBlocks + blk]) *
                                 static_cast<float>(sumi))
                              : 0.0f;
            part += __shfl_xor(part, 16, 32);
            part += __shfl_xor(part, 8, 32);
            part += __shfl_xor(part, 4, 32);
            part += __shfl_xor(part, 2, 32);
            if (lane == 0U) {
                float sv = part * tw;
                __asm__ volatile("" : "+v"(sv));
                total_acc[t] = total_acc[t] + sv;
            }
        }
    };

    // Zero-LDS, zero-barrier 4-expert pipelined DRAM prefetch (4x MLP, bit-exact sequential m order!)
    uint32_t m = 0U;
    for (; m + 3U < n_gpu; m += 4U) {
        const int32_t s0 = d_part->gpu_vram_slots[m];
        const int32_t s1 = d_part->gpu_vram_slots[m + 1U];
        const int32_t s2 = d_part->gpu_vram_slots[m + 2U];
        const int32_t s3 = d_part->gpu_vram_slots[m + 3U];
        uint4 wq0{}, wq1{}, wq2{}, wq3{};
        uint16_t wd0 = 0U, wd1 = 0U, wd2 = 0U, wd3 = 0U;
        if (s0 >= 0) {
            const uint8_t* sb = d_slots_base + static_cast<std::size_t>(s0) * kTrunkExpertStrideBytes;
            wq0 = *reinterpret_cast<const uint4*>(sb + kDownQsOff + row_qs_off);
            wd0 = reinterpret_cast<const fp16_t*>(sb + kDownDOff)[row_d_off].bits;
        }
        if (s1 >= 0) {
            const uint8_t* sb = d_slots_base + static_cast<std::size_t>(s1) * kTrunkExpertStrideBytes;
            wq1 = *reinterpret_cast<const uint4*>(sb + kDownQsOff + row_qs_off);
            wd1 = reinterpret_cast<const fp16_t*>(sb + kDownDOff)[row_d_off].bits;
        }
        if (s2 >= 0) {
            const uint8_t* sb = d_slots_base + static_cast<std::size_t>(s2) * kTrunkExpertStrideBytes;
            wq2 = *reinterpret_cast<const uint4*>(sb + kDownQsOff + row_qs_off);
            wd2 = reinterpret_cast<const fp16_t*>(sb + kDownDOff)[row_d_off].bits;
        }
        if (s3 >= 0) {
            const uint8_t* sb = d_slots_base + static_cast<std::size_t>(s3) * kTrunkExpertStrideBytes;
            wq3 = *reinterpret_cast<const uint4*>(sb + kDownQsOff + row_qs_off);
            wd3 = reinterpret_cast<const fp16_t*>(sb + kDownDOff)[row_d_off].bits;
        }
        if (s0 >= 0) accum_one(m, wq0, wd0);
        if (s1 >= 0) accum_one(m + 1U, wq1, wd1);
        if (s2 >= 0) accum_one(m + 2U, wq2, wd2);
        if (s3 >= 0) accum_one(m + 3U, wq3, wd3);
    }
    for (; m < n_gpu; ++m) {
        const int32_t s0 = d_part->gpu_vram_slots[m];
        if (s0 >= 0) {
            const uint8_t* sb0 = d_slots_base + static_cast<std::size_t>(s0) * kTrunkExpertStrideBytes;
            const uint4 wq0 = *reinterpret_cast<const uint4*>(sb0 + kDownQsOff + row_qs_off);
            const uint16_t wd0 = reinterpret_cast<const fp16_t*>(sb0 + kDownDOff)[row_d_off].bits;
            accum_one(m, wq0, wd0);
        }
    }

    if (lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            d_out_gpu_moe[static_cast<std::size_t>(t) * kOutRows + row] = total_acc[t];
        }
    }
#else
    (void)d_slots_base; (void)d_part; (void)d_hot_h_qs; (void)d_hot_h_d; (void)d_out_gpu_moe;
#endif
}

hipError_t launch_indirect_hot_moe_gpu(const uint8_t* d_slots_base,
                                       const MoeRoutePartition* d_part,
                                       const float* d_x_f32,
                                       uint32_t n_tokens,
                                       int8_t* d_x_qs,
                                       float* d_x_d,
                                       float* d_hot_gu,
                                       int8_t* d_hot_h_qs,
                                       float* d_hot_h_d,
                                       float* d_out_gpu_moe,
                                       hipStream_t stream,
                                       bool moe_f32_scale = false) noexcept {
    if (n_tokens == 0 || n_tokens > kMaxVerifyTokens) {
        return hipErrorInvalidValue;
    }
    if (moe_f32_scale) {
        XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_prefill_gpu(
            d_x_f32, n_tokens, kHiddenDim, d_x_qs, d_x_d, Q8ScaleMode::kFullScaleFp32, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(
            quantize_act_q8_gpu(d_x_f32, n_tokens, kHiddenDim, d_x_qs, d_x_d, stream));
    }

    const uint32_t max_m = kNumExpertsUsed * n_tokens;
    const dim3 gu_grid(128U, max_m);
    const dim3 sw_grid(2U * n_tokens, max_m);
    const dim3 dn_grid(512U);

    auto launch_nt = [&]<int NT>() {
        k_indirect_hot_gate_up_q8s<NT><<<gu_grid, dim3(256), 0, stream>>>(
            d_slots_base, d_part, d_x_qs, d_x_d, d_hot_gu);
        if (moe_f32_scale) {
            k_indirect_hot_swiglu_q8<NT, false><<<sw_grid, dim3(256), 0, stream>>>(
                d_part, d_hot_gu, d_hot_h_qs, d_hot_h_d);
        } else {
            k_indirect_hot_swiglu_q8<NT, true><<<sw_grid, dim3(256), 0, stream>>>(
                d_part, d_hot_gu, d_hot_h_qs, d_hot_h_d);
        }
        k_indirect_hot_down_accum_q8s<NT><<<dn_grid, dim3(128), 0, stream>>>(
            d_slots_base, d_part, d_hot_h_qs, d_hot_h_d, d_out_gpu_moe);
    };

    switch (n_tokens) {
        case 1: launch_nt.template operator()<1>(); break;
        case 2: launch_nt.template operator()<2>(); break;
        case 3: launch_nt.template operator()<3>(); break;
        case 4: launch_nt.template operator()<4>(); break;
        default: launch_nt.template operator()<5>(); break;
    }
    return hipGetLastError();
}

// ============================================================================
// 3. Full-Vocab (248,320) Exact Deterministic GPU Argmax (ScratchSize == 0)
//    Eliminates 1 MiB/tok PCIe D2H copy during greedy / benchmark decoding!
// ============================================================================

__global__ __launch_bounds__(256, 4) void k_argmax_vocab_part(
    const float* __restrict__ d_logits,
    uint32_t vocab_size,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const uint32_t b = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const float* row = d_logits + static_cast<std::size_t>(t) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;

    const uint32_t stride = gridDim.x * 256U;
    for (uint32_t i = b * 256U + tid; i < vocab_size; i += stride) {
        const float v = row[i];
        if ((v > best_v) || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }

    wave32_argmax_f32(best_v, best_i);
    if (lane == 0U) {
        s_val[wave_id] = best_v;
        s_idx[wave_id] = best_i;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float v = (lane < 8U) ? s_val[lane] : -INFINITY;
        int32_t idx = (lane < 8U) ? s_idx[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(idx, off, 32);
            if ((ov > v) || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0U) {
            d_part_val[t * kArgmaxBlocks + b] = v;
            d_part_idx[t * kArgmaxBlocks + b] = idx;
        }
    }
#else
    (void)d_logits; (void)vocab_size; (void)d_part_val; (void)d_part_idx;
#endif
}

__global__ __launch_bounds__(256, 4) void k_argmax_vocab_final(
    const float* __restrict__ d_part_val,
    const int32_t* __restrict__ d_part_idx,
    int32_t* __restrict__ d_out_toks) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    float v = d_part_val[t * kArgmaxBlocks + tid];
    int32_t idx = d_part_idx[t * kArgmaxBlocks + tid];
    wave32_argmax_f32(v, idx);
    if (lane == 0U) {
        s_val[wave_id] = v;
        s_idx[wave_id] = idx;
    }
    __syncthreads();

    if (wave_id == 0U) {
        float bv = (lane < 8U) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8U) ? s_idx[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            d_out_toks[t] = bi;
        }
    }
#else
    (void)d_part_val; (void)d_part_idx; (void)d_out_toks;
#endif
}

hipError_t launch_argmax_vocab_gpu(const float* d_logits,
                                   uint32_t n_tokens,
                                   float* d_part_val,
                                   int32_t* d_part_idx,
                                   int32_t* d_out_toks,
                                   hipStream_t stream) noexcept {
    k_argmax_vocab_part<<<dim3(kArgmaxBlocks, n_tokens), dim3(256), 0, stream>>>(
        d_logits, kVocabSize, d_part_val, d_part_idx);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    k_argmax_vocab_final<<<dim3(n_tokens), dim3(256), 0, stream>>>(
        d_part_val, d_part_idx, d_out_toks);
    return hipGetLastError();
}

// ============================================================================
// 3b. Prompt Prefill Numerical-Alignment Kernels (ScratchSize == 0)
//     Matches llama.cpp ROCm RDNA3 BF16 regimes:
//       - T <= 8:        MMVF exact FP32 input -> FP32 output (all Decode & MTP verify)
//       - 8 < T < 512:   BB_BB_HPA (BF16 RNE input, FP32 HPA acc, BF16 RNE output)
//       - T >= 512:      dense-f16.cu (FP16 RNE input, FP32 output)
// ============================================================================

enum class PrefillGemmMode : uint8_t {
    kDecodeExactFp32  = 0,  // T <= 8: MMVF exact FP32 + F16 HC + FP16-scale Q8
    kLlamaBf16HpaLe32 = 1,  // 8 < T <= 32: _bf16_w32 WMMA HPA + FP32-scale MUL_MAT Q8 + FP16-scale MoE Q8
    kLlamaBf16HpaGt32 = 2,  // 32 < T < 512: _bf16_w32 WMMA HPA + FP32-scale Q8 everywhere
    kLlamaDenseF16    = 3,  // T >= 512: _f16_w32 WMMA FP32-out + F16 HC + FP32-scale Q8
};

constexpr bool pmode_is_bf16_hpa(PrefillGemmMode m) noexcept {
    return m == PrefillGemmMode::kLlamaBf16HpaLe32 || m == PrefillGemmMode::kLlamaBf16HpaGt32;
}
constexpr bool pmode_mul_mat_q8_f32d(PrefillGemmMode m) noexcept {
    return m != PrefillGemmMode::kDecodeExactFp32;
}
constexpr bool pmode_moe_q8_f32d(PrefillGemmMode m) noexcept {
    (void)m;
    return false;
}

using eng_v16s = short __attribute__((ext_vector_type(16)));
using eng_v16h = _Float16 __attribute__((ext_vector_type(16)));
using eng_v8f = float __attribute__((ext_vector_type(8)));

struct alignas(16) EngPairU4 {
    uint4 lo;
    uint4 hi;
};

#if defined(__HIP_DEVICE_COMPILE__)
XCAL_DEVICE XCAL_ALWAYS_INLINE uint16_t dev_f32_to_bf16_bits_rne(float v) noexcept {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t bias = 0x00007fffU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_round_bf16_rne(float v) noexcept {
    return __builtin_bit_cast(float, static_cast<uint32_t>(dev_f32_to_bf16_bits_rne(v)) << 16U);
}

template <bool ToBf16>
XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 pack_f32x8_16b(const float4& a, const float4& b) noexcept {
    auto p2 = [](float x, float y) -> uint32_t {
        const uint32_t lo = ToBf16 ? dev_f32_to_bf16_bits_rne(x) : dev_f32_to_f16_bits(x);
        const uint32_t hi = ToBf16 ? dev_f32_to_bf16_bits_rne(y) : dev_f32_to_f16_bits(y);
        return lo | (hi << 16U);
    };
    return uint4{p2(a.x, a.y), p2(a.z, a.w), p2(b.x, b.y), p2(b.z, b.w)};
}
#endif

template <bool IsBf16Hpa>
__global__ __launch_bounds__(256, 4) void k_eng_wmma_proj_m5(
    const bf16_t* __restrict__ w_bf16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict__ x_f32,
    uint32_t n_tokens,
    float* __restrict__ out_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint4 s_a[16][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;
    const uint32_t gn = blockIdx.x * 128U + wave_id * 16U + idx;

    eng_v8f acc0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    eng_v8f acc1{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t k_mid = ((cols >> 6U) << 5U);
    for (uint32_t k0 = 0; k0 < cols; k0 += 32U) {
        if (tid < 64U) {
            const uint32_t r = tid >> 2U;
            const uint32_t u4 = tid & 3U;
            uint4 pk{0U, 0U, 0U, 0U};
            if (r < n_tokens) {
                const float* xp = x_f32 + static_cast<std::size_t>(r) * cols + k0 + u4 * 8U;
                pk = pack_f32x8_16b<IsBf16Hpa>(*reinterpret_cast<const float4*>(xp),
                                               *reinterpret_cast<const float4*>(xp + 4U));
            }
            s_a[r][u4] = pk;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kp = 0; kp < 2U; ++kp) {
            const EngPairU4 ra_u4{s_a[idx][kp * 2U], s_a[idx][kp * 2U + 1U]};
            EngPairU4 rb_u4{uint4{0U, 0U, 0U, 0U}, uint4{0U, 0U, 0U, 0U}};
            if (gn < rows) {
                const auto* wp = reinterpret_cast<const uint16_t*>(w_bf16) +
                                 static_cast<std::size_t>(gn) * cols + k0 + kp * 16U;
                rb_u4.lo = *reinterpret_cast<const uint4*>(wp);
                rb_u4.hi = *reinterpret_cast<const uint4*>(wp + 8U);
            }
            if constexpr (IsBf16Hpa) {
                if (k_mid > 0U && k0 >= k_mid) {
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        __builtin_bit_cast(eng_v16s, ra_u4),
                        __builtin_bit_cast(eng_v16s, rb_u4), acc1);
                } else {
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        __builtin_bit_cast(eng_v16s, ra_u4),
                        __builtin_bit_cast(eng_v16s, rb_u4), acc0);
                }
            } else {
                const eng_v16s wb = __builtin_bit_cast(eng_v16s, rb_u4);
                eng_v16h wh;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float wf = __builtin_bit_cast(
                        float, static_cast<uint32_t>(static_cast<uint16_t>(wb[j])) << 16U);
                    wh[j] = static_cast<_Float16>(wf);
                }
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    __builtin_bit_cast(eng_v16h, ra_u4), wh, acc0);
            }
        }
        __syncthreads();
    }

    const eng_v8f acc = IsBf16Hpa ? (acc0 + acc1) : acc0;

    if (gn < rows) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t gm = static_cast<uint32_t>(i * 2) + half;
            if (gm < n_tokens) {
                const float val = acc[i];
                out_f32[static_cast<std::size_t>(gm) * rows + gn] =
                    IsBf16Hpa ? dev_round_bf16_rne(val) : val;
            }
        }
    }
#else
    (void)w_bf16; (void)rows; (void)cols; (void)x_f32; (void)n_tokens; (void)out_f32;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_q8s_wmma_f16_proj_m5(
    Q8_0SView w_q8,
    const float* __restrict__ x_f32,
    uint32_t n_tokens,
    float* __restrict__ out_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint4 s_a[16][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t idx = lane & 15U;
    const uint32_t half = lane >> 4U;
    const uint32_t gn = blockIdx.x * 128U + wave_id * 16U + idx;
    const uint32_t rows = w_q8.rows;
    const uint32_t cols = w_q8.cols;
    const uint32_t n_blks = cols >> 5U;

    eng_v8f acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = 0; k0 < cols; k0 += 32U) {
        if (tid < 64U) {
            const uint32_t r = tid >> 2U;
            const uint32_t u4 = tid & 3U;
            uint4 pk{0U, 0U, 0U, 0U};
            if (r < n_tokens) {
                const float* xp = x_f32 + static_cast<std::size_t>(r) * cols + k0 + u4 * 8U;
                pk = pack_f32x8_16b<false>(*reinterpret_cast<const float4*>(xp),
                                           *reinterpret_cast<const float4*>(xp + 4U));
            }
            s_a[r][u4] = pk;
        }
        __syncthreads();

        float wd = 0.0f;
        const int8_t* qp = nullptr;
        if (gn < rows) {
            const uint16_t db = w_q8.d_plane[static_cast<std::size_t>(gn) * n_blks + (k0 >> 5U)].bits;
            wd = static_cast<float>(__builtin_bit_cast(_Float16, db));
            qp = w_q8.qs_plane + static_cast<std::size_t>(gn) * cols + k0;
        }
        #pragma unroll
        for (uint32_t kp = 0; kp < 2U; ++kp) {
            const EngPairU4 ra_u4{s_a[idx][kp * 2U], s_a[idx][kp * 2U + 1U]};
            uint4 q_u4{0U, 0U, 0U, 0U};
            if (gn < rows) {
                q_u4 = *reinterpret_cast<const uint4*>(qp + kp * 16U);
            }
            const auto* qb = reinterpret_cast<const int8_t*>(&q_u4);
            eng_v16h wh;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wh[j] = static_cast<_Float16>(wd * static_cast<float>(qb[j]));
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                __builtin_bit_cast(eng_v16h, ra_u4), wh, acc);
        }
        __syncthreads();
    }
    if (gn < rows) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t gm = static_cast<uint32_t>(i * 2) + half;
            if (gm < n_tokens) {
                out_f32[static_cast<std::size_t>(gm) * rows + gn] = acc[i];
            }
        }
    }
#else
    (void)w_q8; (void)x_f32; (void)n_tokens; (void)out_f32;
#endif
}

__global__ __launch_bounds__(512, 2) void k_eng_hc_norm_512(
    const float* __restrict__ res_hc_in,
    const float* __restrict__ w_norm,
    float eps,
    float* __restrict__ out_xn_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_sum[16];
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const std::size_t s_off = static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim;
    const float4 xs = reinterpret_cast<const float4*>(res_hc_in + s_off)[tid];
    const float4 mw = reinterpret_cast<const float4*>(w_norm + c * kHiddenDim)[tid];

    float tmp = xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w;
    tmp = wave32_sum_f32(tmp);
    if (lane == 0U) {
        s_sum[wave_id] = tmp;
    }
    __syncthreads();

    if (wave_id == 0U) {
        const float tot = subwave_sum_f32<16>((lane < 16U) ? s_sum[lane] : 0.0f);
        if (lane == 0U) {
            s_sum[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();
    const float sc = s_sum[0];
    reinterpret_cast<float4*>(out_xn_f32 + s_off)[tid] =
        make_float4((sc * xs.x) * mw.x, (sc * xs.y) * mw.y,
                    (sc * xs.z) * mw.z, (sc * xs.w) * mw.w);
#else
    (void)res_hc_in; (void)w_norm; (void)eps; (void)out_xn_f32;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_hc_split_down_inject(
    const float* __restrict__ di_f32,
    uint32_t di_rows,
    float* __restrict__ out_lo_f32,
    float* __restrict__ out_inject_f32) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t r = blockIdx.x * 256U + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= di_rows) return;
    const float v = di_f32[static_cast<std::size_t>(t) * di_rows + r];
    if (r < kHcLowRank) {
        out_lo_f32[t * kHcLowRank + r] = dev_silu(0.25f * v);
    } else if (out_inject_f32 != nullptr && r < kHcLowRank + kHcStreams) {
        out_inject_f32[t * kHcStreams + (r - kHcLowRank)] = v;
    }
#else
    (void)di_f32; (void)di_rows; (void)out_lo_f32; (void)out_inject_f32;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_hc_collapse_4stream(
    const float* __restrict__ xn_f32,
    const float* __restrict__ gate_f32,
    float* __restrict__ out_mixed) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t e = blockIdx.x * 256U + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const std::size_t base = static_cast<std::size_t>(t) * kHcTotalWidth + e;
    float mixed = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < kHcStreams; ++c) {
        mixed += xn_f32[base + c * kHiddenDim] * dev_sigmoid(gate_f32[base + c * kHiddenDim]);
    }
    out_mixed[static_cast<std::size_t>(t) * kHiddenDim + e] = 0.25f * mixed;
#else
    (void)xn_f32; (void)gate_f32; (void)out_mixed;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_ple_gate_only(
    const float* __restrict__ res_hc_in,
    const float* __restrict__ v_base,
    const float* __restrict__ k_base,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    float eps,
    float* __restrict__ out_gated) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t e0 = tid * 8U;

    const std::size_t hc_off = static_cast<std::size_t>(t) * kHcTotalWidth + c * kHiddenDim + e0;
    const std::size_t w_off = static_cast<std::size_t>(c) * kHiddenDim + e0;
    const float4 k0 = *reinterpret_cast<const float4*>(k_base + hc_off);
    const float4 k1 = *reinterpret_cast<const float4*>(k_base + hc_off + 4U);
    const float4 q0 = *reinterpret_cast<const float4*>(res_hc_in + hc_off);
    const float4 q1 = *reinterpret_cast<const float4*>(res_hc_in + hc_off + 4U);

    float sq_k = (k0.x * k0.x + k0.y * k0.y) + (k0.z * k0.z + k0.w * k0.w) +
                 (k1.x * k1.x + k1.y * k1.y) + (k1.z * k1.z + k1.w * k1.w);
    float sq_q = (q0.x * q0.x + q0.y * q0.y) + (q0.z * q0.z + q0.w * q0.w) +
                 (q1.x * q1.x + q1.y * q1.y) + (q1.z * q1.z + q1.w * q1.w);
    sq_k = wave32_sum_f32(sq_k);
    sq_q = wave32_sum_f32(sq_q);
    if (lane == 0U) { s_red0[wave_id] = sq_k; s_red1[wave_id] = sq_q; }
    __syncthreads();

    if (wave_id == 0U) {
        const float tk = subwave_sum_f32<8>((lane < 8U) ? s_red0[lane] : 0.0f);
        const float tq = subwave_sum_f32<8>((lane < 8U) ? s_red1[lane] : 0.0f);
        if (lane == 0U) {
            s_red0[0] = rsqrtf(tk * (1.0f / static_cast<float>(kHiddenDim)) + eps);
            s_red1[0] = rsqrtf(tq * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        }
    }
    __syncthreads();
    const float ir_k = s_red0[0], ir_q = s_red1[0];
    const float4 nk0 = *reinterpret_cast<const float4*>(w_norm_key + w_off);
    const float4 nk1 = *reinterpret_cast<const float4*>(w_norm_key + w_off + 4U);
    const float4 nq0 = *reinterpret_cast<const float4*>(w_norm_query + w_off);
    const float4 nq1 = *reinterpret_cast<const float4*>(w_norm_query + w_off + 4U);
    float dot = ((k0.x * ir_k) * nk0.x) * ((q0.x * ir_q) * nq0.x) +
                ((k0.y * ir_k) * nk0.y) * ((q0.y * ir_q) * nq0.y) +
                ((k0.z * ir_k) * nk0.z) * ((q0.z * ir_q) * nq0.z) +
                ((k0.w * ir_k) * nk0.w) * ((q0.w * ir_q) * nq0.w) +
                ((k1.x * ir_k) * nk1.x) * ((q1.x * ir_q) * nq1.x) +
                ((k1.y * ir_k) * nk1.y) * ((q1.y * ir_q) * nq1.y) +
                ((k1.z * ir_k) * nk1.z) * ((q1.z * ir_q) * nq1.z) +
                ((k1.w * ir_k) * nk1.w) * ((q1.w * ir_q) * nq1.w);
    dot = wave32_sum_f32(dot);
    if (lane == 0U) s_red0[wave_id] = dot;
    __syncthreads();
    if (wave_id == 0U) {
        const float s = subwave_sum_f32<8>((lane < 8U) ? s_red0[lane] : 0.0f);
        if (lane == 0U) {
            const float sc = s * 0.022097086912079608f;
            const float mag = sqrtf(fmaxf(fabsf(sc), 1.0e-6f));
            const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            s_red0[0] = dev_sigmoid(sgn * mag);
        }
    }
    __syncthreads();
    const float gate = s_red0[0];
    const std::size_t v_off = static_cast<std::size_t>(t) * kHiddenDim + e0;
    const float4 v0 = *reinterpret_cast<const float4*>(v_base + v_off);
    const float4 v1 = *reinterpret_cast<const float4*>(v_base + v_off + 4U);
    *reinterpret_cast<float4*>(out_gated + hc_off) =
        make_float4(v0.x * gate, v0.y * gate, v0.z * gate, v0.w * gate);
    *reinterpret_cast<float4*>(out_gated + hc_off + 4U) =
        make_float4(v1.x * gate, v1.y * gate, v1.z * gate, v1.w * gate);
#else
    (void)res_hc_in; (void)v_base; (void)k_base;
    (void)w_norm_key; (void)w_norm_query; (void)eps; (void)out_gated;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_shexp_gate_scale(
    const float* __restrict__ w_gate_f32,
    const float* __restrict__ x_f32,
    const float* __restrict__ shexp_in,
    float* __restrict__ shexp_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float s_wave_dot[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const float* xt = x_f32 + static_cast<std::size_t>(t) * kHiddenDim;
    float dot = 0.0f;
    for (uint32_t i = tid; i < kHiddenDim; i += 256U) dot += w_gate_f32[i] * xt[i];
    dot = wave32_sum_f32(dot);
    if (lane == 0U) s_wave_dot[wave_id] = dot;
    __syncthreads();
    if (wave_id == 0U) {
        const float tot = subwave_sum_f32<8>((lane < 8U) ? s_wave_dot[lane] : 0.0f);
        if (lane == 0U) s_wave_dot[0] = dev_sigmoid(tot);
    }
    __syncthreads();
    const float g_sh = s_wave_dot[0];
    const float* src = shexp_in + static_cast<std::size_t>(t) * kHiddenDim;
    float* dst = shexp_out + static_cast<std::size_t>(t) * kHiddenDim;
    for (uint32_t i = tid; i < kHiddenDim; i += 256U) dst[i] = src[i] * g_sh;
#else
    (void)w_gate_f32; (void)x_f32; (void)shexp_in; (void)shexp_out;
#endif
}

struct EngRocblasCtx {
    rocblas_handle handle = nullptr;
    bf16_t* d_x16 = nullptr;
    bf16_t* d_y16 = nullptr;
    bf16_t* d_sh_wg = nullptr;  // [512, 2048] split shared-expert gate scratch
    bf16_t* d_sh_wu = nullptr;  // [512, 2048] split shared-expert up scratch
};
inline EngRocblasCtx g_eng_rb_ctx{};

__global__ __launch_bounds__(256, 4) void k_eng_deinterleave_shexp_tile16(
    const bf16_t* __restrict__ w_gu,
    bf16_t* __restrict__ w_g,
    bf16_t* __restrict__ w_u) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t row512 = blockIdx.x;
    const uint32_t tile = row512 >> 4U;
    const uint32_t lane = row512 & 15U;
    const auto* sg = reinterpret_cast<const uint4*>(
        w_gu + static_cast<std::size_t>(tile * 32U + lane) * kHiddenDim);
    const auto* su = reinterpret_cast<const uint4*>(
        w_gu + static_cast<std::size_t>(tile * 32U + 16U + lane) * kHiddenDim);
    auto* dg = reinterpret_cast<uint4*>(w_g + static_cast<std::size_t>(row512) * kHiddenDim);
    auto* du = reinterpret_cast<uint4*>(w_u + static_cast<std::size_t>(row512) * kHiddenDim);
    const uint32_t i = threadIdx.x;
    dg[i] = sg[i];
    du[i] = su[i];
#else
    (void)w_gu; (void)w_g; (void)w_u;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_silu_mul_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    uint32_t n,
    float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i < n) {
        out[i] = dev_silu(g[i]) * u[i];
    }
#else
    (void)g; (void)u; (void)n; (void)out;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_moe_route_part_bitonic(
    const float* __restrict__ logits_f32,
    uint32_t n_tokens,
    const int16_t* __restrict__ vram_slot_map,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    MoeRoutePartition* __restrict__ out_part) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kMaxU = MoeRoutePartition::kMaxUnique;
    __shared__ float s_red[8];
    __shared__ float s_prob[kNumExperts];
    __shared__ int32_t s_dst[kNumExperts];
    __shared__ int32_t s_topk_ids[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ float s_topk_w[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ int16_t s_gpu_rank[kNumExperts];
    __shared__ int16_t s_cpu_rank[kNumExperts];
    __shared__ uint8_t s_cpu_miss[kNumExperts];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float logit = logits_f32[static_cast<std::size_t>(t) * kNumExperts + tid];
        const float wmax = wave32_max_f32(logit);
        if (lane == 0U) s_red[wave_id] = wmax;
        __syncthreads();
        if (wave_id == 0U) {
            float bmax = (lane < 8U) ? s_red[lane] : -INFINITY;
            for (int off = 4; off >= 1; off >>= 1) bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
            if (lane == 0U) s_red[0] = bmax;
        }
        __syncthreads();
        const float ex = expf(logit - s_red[0]);
        const float wsum = wave32_sum_f32(ex);
        if (lane == 0U) s_red[wave_id] = wsum;
        __syncthreads();
        if (wave_id == 0U) {
            const float bsum = subwave_sum_f32<8>((lane < 8U) ? s_red[lane] : 0.0f);
            if (lane == 0U) s_red[0] = bsum;
        }
        __syncthreads();
        s_prob[tid] = ex / s_red[0];
        s_dst[tid] = static_cast<int32_t>(tid);
        __syncthreads();

        for (uint32_t k = 2U; k <= kNumExperts; k <<= 1U) {
            for (uint32_t j = k >> 1U; j > 0U; j >>= 1U) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const int32_t a = s_dst[tid];
                    const int32_t b = s_dst[ixj];
                    const bool swp = ((tid & k) == 0U) ? (s_prob[a] < s_prob[b])
                                                       : (s_prob[a] > s_prob[b]);
                    if (swp) {
                        s_dst[tid] = b;
                        s_dst[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (tid < kNumExpertsUsed) {
            const int32_t eid = s_dst[tid];
            s_topk_ids[t][tid] = eid;
            s_topk_w[t][tid] = s_prob[eid];
        }
        __syncthreads();
        if (tid == 0U) {
            float ts = 0.0f;
            for (uint32_t r = 0; r < kNumExpertsUsed; ++r) ts += s_topk_w[t][r];
            const float inv = 1.0f / fmaxf(ts, 6.103515625e-5f);
            for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
                s_topk_w[t][r] *= inv;
                if (out_topk_ids != nullptr) {
                    out_topk_ids[t * kNumExpertsUsed + r] = s_topk_ids[t][r];
                }
                if (out_topk_weights != nullptr) {
                    out_topk_weights[t * kNumExpertsUsed + r] = s_topk_w[t][r];
                }
            }
        }
        __syncthreads();
    }

    s_gpu_rank[tid] = -1;
    s_cpu_rank[tid] = -1;
    s_cpu_miss[tid] = 0U;
    if (tid < kMaxU) {
        for (uint32_t t = 0; t < kMaxVerifyTokens; ++t) {
            out_part->gpu_weights[tid * kMaxVerifyTokens + t] = 0.0f;
            out_part->cpu_weights[tid * kMaxVerifyTokens + t] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0U) {
        uint32_t ng = 0U;
        uint32_t nc = 0U;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
                const int32_t eid = s_topk_ids[t][r];
                const float w = s_topk_w[t][r];
                out_part->topk_ids[t * kNumExpertsUsed + r] = eid;
                out_part->topk_weights[t * kNumExpertsUsed + r] = w;
                const int16_t slot = (vram_slot_map != nullptr) ? vram_slot_map[eid] : int16_t(-1);
                if (slot >= 0) {
                    int16_t rk = s_gpu_rank[eid];
                    if (rk < 0) {
                        rk = static_cast<int16_t>(ng++);
                        s_gpu_rank[eid] = rk;
                        out_part->gpu_expert_ids[rk] = static_cast<uint32_t>(eid);
                        out_part->gpu_vram_slots[rk] = static_cast<int32_t>(slot);
                    }
                    out_part->gpu_weights[static_cast<uint32_t>(rk) * n_tokens + t] += w;
                } else {
                    int16_t rk = s_cpu_rank[eid];
                    if (rk < 0) {
                        rk = static_cast<int16_t>(nc++);
                        s_cpu_rank[eid] = rk;
                        s_cpu_miss[eid] = 1U;
                        out_part->cpu_expert_ids[rk] = static_cast<uint32_t>(eid);
                    }
                    out_part->cpu_weights[static_cast<uint32_t>(rk) * n_tokens + t] += w;
                }
            }
        }
        for (uint32_t i = 1U; i < ng; ++i) {
            const uint32_t key_e = out_part->gpu_expert_ids[i];
            const int32_t key_s = out_part->gpu_vram_slots[i];
            float key_w[kMaxVerifyTokens];
            for (uint32_t t = 0; t < n_tokens; ++t) key_w[t] = out_part->gpu_weights[i * n_tokens + t];
            uint32_t j = i;
            while (j > 0U && out_part->gpu_expert_ids[j - 1U] > key_e) {
                out_part->gpu_expert_ids[j] = out_part->gpu_expert_ids[j - 1U];
                out_part->gpu_vram_slots[j] = out_part->gpu_vram_slots[j - 1U];
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    out_part->gpu_weights[j * n_tokens + t] = out_part->gpu_weights[(j - 1U) * n_tokens + t];
                }
                --j;
            }
            out_part->gpu_expert_ids[j] = key_e;
            out_part->gpu_vram_slots[j] = key_s;
            for (uint32_t t = 0; t < n_tokens; ++t) out_part->gpu_weights[j * n_tokens + t] = key_w[t];
        }
        for (uint32_t i = 1U; i < nc; ++i) {
            const uint32_t key_e = out_part->cpu_expert_ids[i];
            float key_w[kMaxVerifyTokens];
            for (uint32_t t = 0; t < n_tokens; ++t) key_w[t] = out_part->cpu_weights[i * n_tokens + t];
            uint32_t j = i;
            while (j > 0U && out_part->cpu_expert_ids[j - 1U] > key_e) {
                out_part->cpu_expert_ids[j] = out_part->cpu_expert_ids[j - 1U];
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    out_part->cpu_weights[j * n_tokens + t] = out_part->cpu_weights[(j - 1U) * n_tokens + t];
                }
                --j;
            }
            out_part->cpu_expert_ids[j] = key_e;
            for (uint32_t t = 0; t < n_tokens; ++t) out_part->cpu_weights[j * n_tokens + t] = key_w[t];
        }
        out_part->n_tokens = n_tokens;
        out_part->num_gpu_experts = ng;
        out_part->num_cpu_experts = nc;
    }
    __syncthreads();
    out_part->cpu_missed_mask[tid] = s_cpu_miss[tid];
#else
    (void)logits_f32; (void)n_tokens; (void)vram_slot_map;
    (void)out_topk_ids; (void)out_topk_weights; (void)out_part;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_moe_route_part_and_doorbell(
    const float* __restrict__ logits_f32,
    uint32_t n_tokens,
    const int16_t* __restrict__ vram_slot_map,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_weights,
    MoeRoutePartition* __restrict__ out_part,
    const uint64_t* __restrict__ d_step_base_seq,
    uint32_t layer_id,
    const float* __restrict__ d_act_f32,
    LayerDoorbell* __restrict__ d_bell,
    LayerActBox* __restrict__ d_act_box) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kFp16MinNorm = 6.103515625e-5f;
    constexpr uint32_t kMaxU = MoeRoutePartition::kMaxUnique;
    __shared__ int32_t s_topk_ids[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ float s_topk_w[kMaxVerifyTokens][kNumExpertsUsed];
    __shared__ uint16_t s_gpu_wave_cnt[8];
    __shared__ uint16_t s_cpu_wave_cnt[8];
    __shared__ uint32_t s_tc_total;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;

    // 1. Parallel Wave32 256-way Softmax + Top-8 (bit-exact with k_moe_route_part)
    if (wave_id < n_tokens) {
        const float* tok_logits = logits_f32 + static_cast<std::size_t>(wave_id) * kNumExperts;
        float vals[8];
        float vmax = -INFINITY;
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const float lv = tok_logits[k * 32U + lane];
            vals[k] = lv;
            vmax = fmaxf(vmax, lv);
        }
        const float max_logit = wave32_max_f32(vmax);

        float ex_sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const float ex = expf(vals[k] - max_logit);
            vals[k] = ex;
            ex_sum += ex;
        }
        const float inv_sum = 1.0f / wave32_sum_f32(ex_sum);
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            vals[k] *= inv_sum;
        }

        int32_t top_ids[kNumExpertsUsed];
        float top_w[kNumExpertsUsed];
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            float bv = -1.0f;
            int32_t bi = 0x7fffffff;
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                const float v = vals[k];
                const int32_t eid = static_cast<int32_t>(k * 32U + lane);
                if (v > bv || (v == bv && eid < bi)) {
                    bv = v;
                    bi = eid;
                }
            }
            wave32_argmax_f32(bv, bi);
            if (bi < 0) {
                bi = static_cast<int32_t>(r);
                bv = 0.0f;
            }
            top_ids[r] = bi;
            top_w[r] = bv;
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                if (static_cast<int32_t>(k * 32U + lane) == bi) {
                    vals[k] = -1.0f;
                }
            }
        }

        float top_sum = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            top_sum += top_w[r];
        }
        const float inv_denom = 1.0f / fmaxf(top_sum, kFp16MinNorm);
        if (lane < kNumExpertsUsed) {
            const int32_t eid = top_ids[lane];
            const float wn = top_w[lane] * inv_denom;
            s_topk_ids[wave_id][lane] = eid;
            s_topk_w[wave_id][lane] = wn;
            if (out_topk_ids != nullptr) {
                out_topk_ids[wave_id * kNumExpertsUsed + lane] = eid;
            }
            if (out_topk_weights != nullptr) {
                out_topk_weights[wave_id * kNumExpertsUsed + lane] = wn;
            }
        }
    }
    __syncthreads();

    // 2. 256-thread ascending GPU/CPU partition + direct doorbell publication
    float my_w[kMaxVerifyTokens];
    #pragma unroll
    for (uint32_t t = 0; t < kMaxVerifyTokens; ++t) {
        my_w[t] = 0.0f;
    }
    bool active = false;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        #pragma unroll
        for (uint32_t r = 0; r < kNumExpertsUsed; ++r) {
            if (s_topk_ids[t][r] == static_cast<int32_t>(tid)) {
                my_w[t] += s_topk_w[t][r];
                active = true;
            }
        }
    }
    const int16_t slot = (vram_slot_map != nullptr) ? vram_slot_map[tid] : int16_t{-1};
    const bool is_gpu = active && (slot >= 0);
    const bool is_cpu = active && (slot < 0);

    const uint32_t gpu_ballot = static_cast<uint32_t>(__ballot(is_gpu));
    const uint32_t cpu_ballot = static_cast<uint32_t>(__ballot(is_cpu));
    if (lane == 0U) {
        s_gpu_wave_cnt[wave_id] = static_cast<uint16_t>(__popc(gpu_ballot));
        s_cpu_wave_cnt[wave_id] = static_cast<uint16_t>(__popc(cpu_ballot));
    }
    __syncthreads();

    uint32_t gpu_pref = 0U, cpu_pref = 0U;
    #pragma unroll
    for (uint32_t w = 0; w < 8U; ++w) {
        if (w < wave_id) {
            gpu_pref += s_gpu_wave_cnt[w];
            cpu_pref += s_cpu_wave_cnt[w];
        }
    }
    if (tid == 0U) {
        uint32_t tg = 0U, tc = 0U;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            tg += s_gpu_wave_cnt[w];
            tc += s_cpu_wave_cnt[w];
        }
        out_part->n_tokens = n_tokens;
        out_part->num_gpu_experts = tg;
        out_part->num_cpu_experts = tc;
        out_part->reserved0 = 0U;
        s_tc_total = tc;
        d_bell->n_tokens = static_cast<uint16_t>(n_tokens);
        d_bell->n_miss_unique = static_cast<uint16_t>(tc);
        d_bell->layer_id = static_cast<uint16_t>(layer_id);
        d_bell->flags = 0U;
    }

    if (is_gpu) {
        const uint32_t m = gpu_pref + __popc(gpu_ballot & lane_mask);
        if (m < kMaxU) {
            out_part->gpu_expert_ids[m] = tid;
            out_part->gpu_vram_slots[m] = static_cast<int32_t>(slot);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                out_part->gpu_weights[m * n_tokens + t] = my_w[t];
            }
        }
    }
    if (is_cpu) {
        const uint32_t m = cpu_pref + __popc(cpu_ballot & lane_mask);
        if (m < kMaxU) {
            out_part->cpu_expert_ids[m] = tid;
            d_bell->miss_expert_ids[m] = static_cast<uint16_t>(tid);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                out_part->cpu_weights[m * n_tokens + t] = my_w[t];
                d_bell->miss_weights[m * n_tokens + t] = my_w[t];
            }
        }
    }
    out_part->cpu_missed_mask[tid] = is_cpu ? 1U : 0U;
    if (tid < n_tokens * kNumExpertsUsed) {
        const uint32_t t = tid / kNumExpertsUsed;
        const uint32_t r = tid % kNumExpertsUsed;
        out_part->topk_ids[tid] = s_topk_ids[t][r];
        out_part->topk_weights[tid] = s_topk_w[t][r];
    }
    __syncthreads();

    // 3. Coalesced float4 PCIe burst copy of activations ONLY when n_miss > 0, then ring doorbell!
    const uint32_t tc = s_tc_total;
    if (tc > 0U && d_act_box != nullptr && d_act_f32 != nullptr) {
        const uint32_t vec4_cnt = (n_tokens * kHiddenDim) >> 2U;
        const auto* src4 = reinterpret_cast<const float4*>(d_act_f32);
        auto* dst4 = reinterpret_cast<float4*>(d_act_box->x_f32);
        for (uint32_t i = tid; i < vec4_cnt; i += 256U) {
            dst4[i] = src4[i];
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0U) {
        const uint64_t seq = doorbell_make_seq(*d_step_base_seq, layer_id);
        doorbell_gpu_store_release(&d_bell->gpu_ready_seq, seq);
    }
#else
    (void)logits_f32; (void)n_tokens; (void)vram_slot_map;
    (void)out_topk_ids; (void)out_topk_weights; (void)out_part;
    (void)d_step_base_seq; (void)layer_id; (void)d_act_f32;
    (void)d_bell; (void)d_act_box;
#endif
}

inline hipError_t eng_moe_route_part_gpu(const float* d_logits,
                                         uint32_t n_tokens,
                                         const int16_t* d_vram_slot_map,
                                         int32_t* d_topk_ids,
                                         float* d_topk_w,
                                         MoeRoutePartition* d_part,
                                         PrefillGemmMode pmode,
                                         hipStream_t stream) noexcept {
    if (pmode != PrefillGemmMode::kDecodeExactFp32) {
        k_eng_moe_route_part_bitonic<<<dim3(1), dim3(256), 0, stream>>>(
            d_logits, n_tokens, d_vram_slot_map, d_topk_ids, d_topk_w, d_part);
        return hipGetLastError();
    }
    return moe_route_part_gpu(
        d_logits, n_tokens, d_vram_slot_map, d_topk_ids, d_topk_w, d_part, nullptr, 0, stream);
}

inline hipError_t eng_moe_route_part_and_doorbell_gpu(
    const float* d_logits,
    uint32_t n_tokens,
    const int16_t* d_vram_slot_map,
    int32_t* d_topk_ids,
    float* d_topk_w,
    MoeRoutePartition* d_part,
    const uint64_t* d_step_base_seq,
    uint32_t layer_id,
    const float* d_act_f32,
    LayerDoorbell* d_bell,
    LayerActBox* d_act_box,
    PrefillGemmMode pmode,
    hipStream_t stream) noexcept {
    if (pmode == PrefillGemmMode::kDecodeExactFp32) {
        k_eng_moe_route_part_and_doorbell<<<dim3(1), dim3(256), 0, stream>>>(
            d_logits, n_tokens, d_vram_slot_map, d_topk_ids, d_topk_w, d_part,
            d_step_base_seq, layer_id, d_act_f32, d_bell, d_act_box);
        return hipGetLastError();
    }
    XCAL_HIP_RETURN_IF_ERR(eng_moe_route_part_gpu(
        d_logits, n_tokens, d_vram_slot_map, d_topk_ids, d_topk_w, d_part, pmode, stream));
    k_doorbell_signal_from_partition<<<dim3(1), dim3(256), 0, stream>>>(
        d_step_base_seq, layer_id, d_part, d_act_f32, nullptr, nullptr, d_bell, d_act_box);
    return hipGetLastError();
}

inline hipError_t eng_bf16_proj_gpu(const bf16_t* w_bf16,
                                    uint32_t rows,
                                    uint32_t cols,
                                    const float* d_x,
                                    uint32_t n_tokens,
                                    float* d_tmp_x,
                                    float* d_y,
                                    PrefillGemmMode pmode,
                                    hipStream_t stream) noexcept {
    (void)d_tmp_x;
    if (pmode == PrefillGemmMode::kDecodeExactFp32) {
        return gemv_bf16_decode_gpu(w_bf16, rows, cols, d_x, n_tokens, d_y, nullptr, 0, stream);
    }
    if (pmode_is_bf16_hpa(pmode) && g_eng_rb_ctx.handle != nullptr) {
        if (rocblas_set_stream(g_eng_rb_ctx.handle, stream) != rocblas_status_success) {
            return hipErrorUnknown;
        }
        XCAL_HIP_RETURN_IF_ERR(cast_f32_to_bf16_gpu(
            d_x, g_eng_rb_ctx.d_x16, static_cast<std::size_t>(n_tokens) * cols, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (rocblas_gemm_ex(g_eng_rb_ctx.handle,
                            rocblas_operation_transpose,
                            rocblas_operation_none,
                            static_cast<rocblas_int>(rows),
                            static_cast<rocblas_int>(n_tokens),
                            static_cast<rocblas_int>(cols),
                            &alpha,
                            w_bf16, rocblas_datatype_bf16_r, static_cast<rocblas_int>(cols),
                            g_eng_rb_ctx.d_x16, rocblas_datatype_bf16_r, static_cast<rocblas_int>(cols),
                            &beta,
                            g_eng_rb_ctx.d_y16, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
                            g_eng_rb_ctx.d_y16, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
                            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0) !=
            rocblas_status_success) {
            return hipErrorUnknown;
        }
        return cast_bf16_to_f32_gpu(
            g_eng_rb_ctx.d_y16, d_y, static_cast<std::size_t>(n_tokens) * rows, stream);
    }
    const dim3 grid((rows + 127U) / 128U);
    if (pmode_is_bf16_hpa(pmode)) {
        k_eng_wmma_proj_m5<true><<<grid, dim3(256), 0, stream>>>(
            w_bf16, rows, cols, d_x, n_tokens, d_y);
    } else {
        k_eng_wmma_proj_m5<false><<<grid, dim3(256), 0, stream>>>(
            w_bf16, rows, cols, d_x, n_tokens, d_y);
    }
    return hipGetLastError();
}

__global__ __launch_bounds__(256, 4) void k_eng_mmq_quant_q8_div(
    const float* __restrict__ x_f32,
    uint32_t cols,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t n_blks = cols >> 5U;
    const uint32_t b = blockIdx.x * 8U + wave_id;
    const uint32_t t = blockIdx.y;
    if (b >= n_blks) return;
    const std::size_t off = static_cast<std::size_t>(t) * cols + b * 32U;
    const float val = x_f32[off + lane];
    const float amax = wave32_max_f32(fabsf(val));
    const float id = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const float d = (amax == 0.0f) ? 0.0f : (1.0f / id);
    const int8_t q = (amax == 0.0f) ? int8_t(0) : static_cast<int8_t>(roundf(val * id));
    out_qs[off + lane] = q;
    if (lane == 0U) out_d[static_cast<std::size_t>(t) * n_blks + b] = d;
#else
    (void)x_f32; (void)cols; (void)out_qs; (void)out_d;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_mmq_q8s_seq(
    Q8_0SView w_q8,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ out_y) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 7U;
    const uint32_t row = blockIdx.x * 32U + (tid >> 3U);
    const uint32_t t = blockIdx.y;
    if (row >= w_q8.rows) return;
    const uint32_t cols = w_q8.cols;
    const uint32_t n_blks = cols >> 5U;
    const auto* w_row = reinterpret_cast<const int32_t*>(
        w_q8.qs_plane + static_cast<std::size_t>(row) * cols);
    const fp16_t* wd_row = w_q8.d_plane + static_cast<std::size_t>(row) * n_blks;
    const auto* x_tok = reinterpret_cast<const int32_t*>(
        x_qs + static_cast<std::size_t>(t) * cols);
    const float* xd_tok = x_d + static_cast<std::size_t>(t) * n_blks;

    float sum = 0.0f;
    #pragma nounroll
    for (uint32_t b = 0; b < n_blks; ++b) {
        int32_t dot = sdot4_i8(w_row[b * 8U + sub], x_tok[b * 8U + sub]);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        const float dA = static_cast<float>(__builtin_bit_cast(_Float16, wd_row[b].bits));
        sum = fmaf(static_cast<float>(dot) * dA, xd_tok[b], sum);
    }
    if (sub == 0U) out_y[static_cast<std::size_t>(t) * w_q8.rows + row] = sum;
#else
    (void)w_q8; (void)x_qs; (void)x_d; (void)out_y;
#endif
}

inline hipError_t eng_q8s_mul_mat_gpu(const Q8_0SView& w_q8,
                                      const float* d_x,
                                      int8_t* d_x_qs,
                                      float* d_x_d,
                                      uint32_t n_tokens,
                                      float* d_y,
                                      PrefillGemmMode pmode,
                                      hipStream_t stream) noexcept {
    if (!pmode_mul_mat_q8_f32d(pmode)) {
        return gemv_q8s_decode_gpu(w_q8, d_x, d_x_qs, d_x_d, n_tokens, d_y, nullptr, 0, stream);
    }
    if (pmode == PrefillGemmMode::kLlamaDenseF16 && w_q8.rows >= 512U) {
        const dim3 grid((w_q8.rows + 127U) / 128U);
        k_eng_q8s_wmma_f16_proj_m5<<<grid, dim3(256), 0, stream>>>(
            w_q8, d_x, n_tokens, d_y);
        return hipGetLastError();
    }
    const uint32_t n_blks = w_q8.cols >> 5U;
    k_eng_mmq_quant_q8_div<<<dim3((n_blks + 7U) / 8U, n_tokens), dim3(256), 0, stream>>>(
        d_x, w_q8.cols, d_x_qs, d_x_d);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    k_eng_mmq_q8s_seq<<<dim3((w_q8.rows + 31U) / 32U, n_tokens), dim3(256), 0, stream>>>(
        w_q8, d_x_qs, d_x_d, d_y);
    return hipGetLastError();
}

__global__ __launch_bounds__(256, 4) void k_eng_avx2_quant_q8_rne(
    const float* __restrict__ x_f32,
    uint32_t cols,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t n_blks = cols >> 5U;
    const uint32_t b = blockIdx.x * 8U + wave_id;
    const uint32_t t = blockIdx.y;
    if (b >= n_blks) return;
    const std::size_t off = static_cast<std::size_t>(t) * cols + b * 32U;
    const float val = x_f32[off + lane];
    const float amax = wave32_max_f32(fabsf(val));
    const uint16_t d16 = dev_f32_to_f16_bits(amax / 127.0f);
    const float d_f16 = static_cast<float>(__builtin_bit_cast(_Float16, d16));
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    out_qs[off + lane] = static_cast<int8_t>(rintf(val * id));
    if (lane == 0U) out_d[static_cast<std::size_t>(t) * n_blks + b] = d_f16;
#else
    (void)x_f32; (void)cols; (void)out_qs; (void)out_d;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_avx2_q8s_dot(
    Q8_0SView w_q8,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ out_y) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid & 7U;
    const uint32_t row = blockIdx.x * 32U + (tid >> 3U);
    const uint32_t t = blockIdx.y;
    if (row >= w_q8.rows) return;
    const uint32_t cols = w_q8.cols;
    const uint32_t n_blks = cols >> 5U;
    const auto* w_row = reinterpret_cast<const int32_t*>(
        w_q8.qs_plane + static_cast<std::size_t>(row) * cols);
    const fp16_t* wd_row = w_q8.d_plane + static_cast<std::size_t>(row) * n_blks;
    const auto* x_tok = reinterpret_cast<const int32_t*>(
        x_qs + static_cast<std::size_t>(t) * cols);
    const float* xd_tok = x_d + static_cast<std::size_t>(t) * n_blks;

    float acc = 0.0f;
    #pragma nounroll
    for (uint32_t b = 0; b < n_blks; ++b) {
        const int32_t dot4 = sdot4_i8(w_row[b * 8U + sub], x_tok[b * 8U + sub]);
        const float dA = static_cast<float>(__builtin_bit_cast(_Float16, wd_row[b].bits));
        const float d = dA * xd_tok[b];
        acc = fmaf(d, static_cast<float>(dot4), acc);
    }
    float s = __shfl_xor(acc, 4, 32) + acc;
    s = s + __shfl_xor(s, 2, 32);
    s = s + __shfl_xor(s, 1, 32);
    if (sub == 0U) out_y[static_cast<std::size_t>(t) * w_q8.rows + row] = s;
#else
    (void)w_q8; (void)x_qs; (void)x_d; (void)out_y;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_moe_rank_sum8(
    const float* __restrict__ u_out,
    const int32_t* __restrict__ rank_u_idx,
    const float* __restrict__ topk_w,
    uint32_t n_tokens,
    float* __restrict__ moe_out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t col = blockIdx.x * 256U + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const int32_t* ru = rank_u_idx + t * kNumExpertsUsed;
    const float* rw = topk_w + t * kNumExpertsUsed;
    float sum = __fmul_rn(
        u_out[(static_cast<std::size_t>(ru[0]) * n_tokens + t) * kHiddenDim + col], rw[0]);
    #pragma unroll
    for (uint32_t r = 1U; r < kNumExpertsUsed; ++r) {
        const float term = __fmul_rn(
            u_out[(static_cast<std::size_t>(ru[r]) * n_tokens + t) * kHiddenDim + col], rw[r]);
        sum = __fadd_rn(sum, term);
    }
    moe_out[static_cast<std::size_t>(t) * kHiddenDim + col] = sum;
#else
    (void)u_out; (void)rank_u_idx; (void)topk_w; (void)n_tokens; (void)moe_out;
#endif
}

inline hipError_t eng_hc_mix_gpu(const float* d_res_in,
                                 uint32_t n_tokens,
                                 const HcMixWeightsGpu& hc_w,
                                 HcMixWorkspaceGpu& hc_ws,
                                 float* d_mixed,
                                 float* d_inject,
                                 HcPrecisionMode hc_prec,
                                 PrefillGemmMode pmode,
                                 hipStream_t stream,
                                 float* d_gate_tmp = nullptr) noexcept {
    if (pmode == PrefillGemmMode::kDecodeExactFp32 || d_gate_tmp == nullptr) {
        return hc_mix_fused_gpu(
            d_res_in, n_tokens, hc_w, hc_ws, d_mixed, d_inject, kRmsNormEps, hc_prec, stream);
    }

    k_eng_hc_norm_512<<<dim3(kHcStreams, n_tokens), dim3(512), 0, stream>>>(
        d_res_in, hc_w.w_norm_f32, kRmsNormEps, hc_ws.d_xn_f32);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    const uint32_t di_rows = hc_w.has_inject ? (kHcLowRank + kHcStreams) : kHcLowRank;
    if (hc_w.down_is_bf16) {
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            hc_w.w_down_inject_bf16, di_rows, kHcTotalWidth, hc_ws.d_xn_f32, n_tokens,
            nullptr, d_gate_tmp, pmode, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(eng_q8s_mul_mat_gpu(
            hc_w.w_down_inject_q8, hc_ws.d_xn_f32, hc_ws.d_xn_q8, hc_ws.d_xn_d,
            n_tokens, d_gate_tmp, pmode, stream));
    }
    k_eng_hc_split_down_inject<<<dim3((di_rows + 255U) / 256U, n_tokens), dim3(256), 0, stream>>>(
        d_gate_tmp, di_rows, hc_ws.d_lo_f32, d_inject);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (hc_w.up_is_q8) {
        XCAL_HIP_RETURN_IF_ERR(eng_q8s_mul_mat_gpu(
            hc_w.w_up_q8, hc_ws.d_lo_f32, hc_ws.d_lo_q8, hc_ws.d_lo_d,
            n_tokens, d_gate_tmp, pmode, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            hc_w.w_up_bf16, kHcTotalWidth, kHcLowRank, hc_ws.d_lo_f32, n_tokens,
            nullptr, d_gate_tmp, pmode, stream));
    }
    k_eng_hc_collapse_4stream<<<dim3(kHiddenDim / 256U, n_tokens), dim3(256), 0, stream>>>(
        hc_ws.d_xn_f32, d_gate_tmp, d_mixed);
    return hipGetLastError();
}

inline hipError_t eng_shexp_bf16_gpu(const bf16_t* w_gu_bf16,
                                     const bf16_t* w_dn_bf16,
                                     const float* w_ginp_f32,
                                     const float* d_x_unrounded,
                                     uint32_t n_tokens,
                                     float* d_tmp_x,
                                     float* d_gu_tmp,
                                     float* d_h_f32,
                                     float* d_shexp_gated,
                                     PrefillGemmMode pmode,
                                     hipStream_t stream) noexcept {
    if (pmode == PrefillGemmMode::kDecodeExactFp32) {
        return swiglu_shexp_bf16_gpu(
            w_gu_bf16, w_dn_bf16, w_ginp_f32, d_x_unrounded, n_tokens,
            kHiddenDim, kSharedExpertFfnDim, d_gu_tmp, d_h_f32, d_shexp_gated, nullptr, stream);
    }
    if (pmode_is_bf16_hpa(pmode) && g_eng_rb_ctx.handle != nullptr &&
        g_eng_rb_ctx.d_sh_wg != nullptr && g_eng_rb_ctx.d_sh_wu != nullptr) {
        // Match llama.cpp separate gate[512,2048] + up[512,2048] rocBLAS BF16 GEMMs
        // (avoids Tensile tile/reduction shift from fused M=1024).
        k_eng_deinterleave_shexp_tile16<<<dim3(kSharedExpertFfnDim), dim3(256), 0, stream>>>(
            w_gu_bf16, g_eng_rb_ctx.d_sh_wg, g_eng_rb_ctx.d_sh_wu);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
        float* d_g = d_gu_tmp;
        float* d_u = d_gu_tmp + static_cast<std::size_t>(n_tokens) * kSharedExpertFfnDim;
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            g_eng_rb_ctx.d_sh_wg, kSharedExpertFfnDim, kHiddenDim, d_x_unrounded, n_tokens,
            d_tmp_x, d_g, pmode, stream));
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            g_eng_rb_ctx.d_sh_wu, kSharedExpertFfnDim, kHiddenDim, d_x_unrounded, n_tokens,
            d_tmp_x, d_u, pmode, stream));
        const uint32_t total = n_tokens * kSharedExpertFfnDim;
        k_eng_silu_mul_f32<<<dim3((total + 255U) / 256U), dim3(256), 0, stream>>>(
            d_g, d_u, total, d_h_f32);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    } else {
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            w_gu_bf16, 2U * kSharedExpertFfnDim, kHiddenDim, d_x_unrounded, n_tokens,
            d_tmp_x, d_gu_tmp, pmode, stream));
        XCAL_HIP_RETURN_IF_ERR(swiglu_tile16_quant_q8_gpu(
            d_gu_tmp, n_tokens, kSharedExpertFfnDim, nullptr, nullptr, d_h_f32, stream));
    }
    XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
        w_dn_bf16, kHiddenDim, kSharedExpertFfnDim, d_h_f32, n_tokens,
        d_tmp_x, d_shexp_gated, pmode, stream));
    k_eng_shexp_gate_scale<<<dim3(n_tokens), dim3(256), 0, stream>>>(
        w_ginp_f32, d_x_unrounded, d_shexp_gated, d_shexp_gated);
    return hipGetLastError();
}

inline hipError_t eng_ple_inject_l1_gpu(const float* d_res_in,
                                        const float* d_ple_embd,
                                        uint32_t n_tokens,
                                        const PleLayerWeightsGpu& ple_w,
                                        PleConvStateGpu& ple_state,
                                        PleWorkspaceGpu& ple_ws,
                                        float* d_tmp_x,
                                        float* d_res_out,
                                        const PleConvCtlDev* d_ctl,
                                        PrefillGemmMode pmode,
                                        hipStream_t stream) noexcept {
    if (pmode == PrefillGemmMode::kDecodeExactFp32) {
        return ple_inject_l1_gpu(
            d_res_in, d_ple_embd, n_tokens, ple_w, ple_state, ple_ws,
            d_res_out, kRmsNormEps, d_ctl, nullptr, stream);
    }
    float* d_v = ple_ws.d_vk_f32;
    float* d_k = ple_ws.d_vk_f32 + static_cast<std::size_t>(n_tokens) * kHiddenDim;
    XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
        ple_w.w_ple_value_bf16, kHiddenDim, kHiddenDim, d_ple_embd, n_tokens,
        d_tmp_x, d_v, pmode, stream));
    XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
        ple_w.w_ple_key_bf16, kHcTotalWidth, kHiddenDim, d_ple_embd, n_tokens,
        d_tmp_x, d_k, pmode, stream));
    k_eng_ple_gate_only<<<dim3(kHcStreams, n_tokens), dim3(256), 0, stream>>>(
        d_res_in, d_v, d_k, ple_w.w_norm_key_f32, ple_w.w_norm_query_f32,
        kRmsNormEps, ple_ws.d_gated_f32);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    return ple_conv_residual_from_gated_gpu(
        d_res_in, ple_ws.d_gated_f32, n_tokens, ple_w, ple_state, ple_ws,
        d_res_out, kRmsNormEps, d_ctl, nullptr, stream);
}

inline hipError_t eng_gdn_attn_sublayer_gpu(const float* d_res_in,
                                            uint32_t n_tokens,
                                            const HcMixWeightsGpu& hc_attn,
                                            const GdnAttnWeightsGpu& gdn_w,
                                            GdnLayerStateGpu& gst,
                                            GdnDecodeWorkspaceGpu& ws,
                                            float* d_tmp_x,
                                            float* d_res_out,
                                            HcPrecisionMode hc_prec,
                                            const GdnReplayCtlDev* d_ctl,
                                            PrefillGemmMode pmode,
                                            hipStream_t stream) noexcept {
    if (pmode == PrefillGemmMode::kDecodeExactFp32) {
        return gdn_attn_sublayer_decode_gpu(
            d_res_in, n_tokens, hc_attn, gdn_w, gst, ws,
            d_res_out, kRmsNormEps, hc_prec, d_ctl, nullptr, stream);
    }
    XCAL_HIP_RETURN_IF_ERR(eng_hc_mix_gpu(
        d_res_in, n_tokens, hc_attn, ws.hc_ws, ws.d_mixed, ws.d_inject,
        hc_prec, pmode, stream, d_tmp_x));
    XCAL_HIP_RETURN_IF_ERR(eng_q8s_mul_mat_gpu(
        gdn_w.w_ssm_beta_alpha_q8, ws.d_mixed, ws.d_x_qs, ws.d_x_d,
        n_tokens, ws.d_ba, pmode, stream));
    XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
        gdn_w.w_qkv_gate_bf16, kGdnQkvGateWidth, kHiddenDim, ws.d_mixed, n_tokens,
        d_tmp_x, ws.d_qkv_gate, pmode, stream));
    XCAL_HIP_RETURN_IF_ERR(gdn_step_32h_gpu(
        ws.d_qkv_gate, ws.d_ba, n_tokens, gdn_w, gst,
        ws.d_final_out, kRmsNormEps, d_ctl, nullptr, stream));
    if (gdn_w.ssm_out_is_q8) {
        XCAL_HIP_RETURN_IF_ERR(eng_q8s_mul_mat_gpu(
            gdn_w.w_ssm_out_q8, ws.d_final_out, ws.d_x_qs, ws.d_x_d,
            n_tokens, ws.d_ssm_out, pmode, stream));
    } else {
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            gdn_w.w_ssm_out_bf16, kHiddenDim, kGdnInnerWidth, ws.d_final_out, n_tokens,
            d_tmp_x, ws.d_ssm_out, pmode, stream));
    }
    return hc_combine_gpu(d_res_in, ws.d_ssm_out, ws.d_inject, n_tokens, d_res_out, stream);
}

// ============================================================================
// 4. Device-Driven QSA Full-Attention Kernels for HIP Graph Capture
//    Reads `start_pos = d_ctl->start_pos` directly from ReBAR VRAM control line
//    so captured 40-layer HIP Graphs never require per-step recapture!
// ============================================================================

struct QsaGraphBucketSpec {
    uint32_t bucket_id = 0;
    bool is_sparse = false;
    uint32_t score_stride = 0;
    uint32_t num_splits = 16U;
};

inline QsaGraphBucketSpec qsa_bucket_for_end_pos(uint32_t end_pos) noexcept {
    QsaGraphBucketSpec s{};
    if (end_pos <= kQsaShortDenseMaxTokens) {
        s.bucket_id = 0U;
        s.is_sparse = false;
        s.score_stride = 0U;
        s.num_splits = 16U;
        return s;
    }
    const uint32_t vis_pools = end_pos / kIndexerPoolStride;
    uint32_t b = 1U;
    uint32_t stride = 1024U;
    while (stride < vis_pools && (b + 1U) < kMaxQsaBuckets) {
        stride <<= 1U;
        ++b;
    }
    s.bucket_id = b;
    s.is_sparse = true;
    s.score_stride = stride;
    s.num_splits = kQsaMaxFlashSplits;  // 32
    return s;
}

inline QsaGraphBucketSpec qsa_bucket_by_id(uint32_t bucket_id) noexcept {
    if (bucket_id == 0U) {
        return QsaGraphBucketSpec{0U, false, 0U, 16U};
    }
    return QsaGraphBucketSpec{bucket_id, true, 1024U << (bucket_id - 1U), kQsaMaxFlashSplits};
}

#if defined(__HIP_DEVICE_COMPILE__)

inline constexpr float kEngInvSqrt128 = 0.08838834764831845f;
inline constexpr float kEngAttnKqScale = 0.0625f;

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t eng_imrope_pick_pos(uint32_t pair_m,
                                                           int32_t p_t,
                                                           int32_t p_h,
                                                           int32_t p_w,
                                                           int32_t p_e) noexcept {
    const uint32_t rem = pair_m % 3U;
    if (rem == 1U && pair_m < 33U) return p_h;
    if (rem == 2U && pair_m < 30U) return p_w;
    if (rem == 0U && pair_m < 33U) return p_t;
    return p_e;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void eng_apply_imrope_lane32(uint32_t lane,
                                                            int32_t p_t,
                                                            int32_t p_h,
                                                            int32_t p_w,
                                                            int32_t p_e,
                                                            float& x_lo,
                                                            float& x_hi) noexcept {
    const int32_t p_m = eng_imrope_pick_pos(lane, p_t, p_h, p_w, p_e);
    const float theta_scale = powf(kRopeFreqBase, -2.0f / static_cast<float>(kRopeDim));
    const float theta = static_cast<float>(p_m) * powf(theta_scale, static_cast<float>(lane));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float r0 = x_lo * c - x_hi * s;
    const float r1 = x_lo * s + x_hi * c;
    x_lo = r0;
    x_hi = r1;
}

#endif  // defined(__HIP_DEVICE_COMPILE__)

template <int NTok, bool NeedIdxQ>
__global__ __launch_bounds__(256, 4) void k_eng_qsa_multi_gemv_bf16_w32(
    const bf16_t* __restrict__ w_q_gate,
    const bf16_t* __restrict__ w_k,
    const bf16_t* __restrict__ w_v,
    const bf16_t* __restrict__ w_idx_k,
    const bf16_t* __restrict__ w_idx_q,
    const float* __restrict__ x_f32,
    float* __restrict__ out_q_gate,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_idx_k,
    float* __restrict__ out_idx_q) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    constexpr uint32_t kCols = kHiddenDim;
    constexpr uint32_t kTotalRows =
        kAttnQGateWidth + kAttnKVWidth * 2U + kIndexerDim +
        (NeedIdxQ ? (kIndexerHeadsQ * kIndexerDim) : 0U);

    __shared__ float s_part[2][4][NTok];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t row_in_wg = wave_id >> 2U;  // 0..1 (2 rows/WG)
    const uint32_t sk = wave_id & 3U;          // 0..3 (4 waves/row = 512 cols/wave!)
    const uint32_t vr = blockIdx.x * 2U + row_in_wg;
    if (vr >= kTotalRows) {
        return;
    }

    const bf16_t* wr = nullptr;
    float* dst_base = nullptr;
    uint32_t dst_stride = 0U;
    uint32_t dst_row = 0U;

    if (vr < 8192U) {
        dst_row = vr;
        wr = w_q_gate + static_cast<std::size_t>(dst_row) * kCols;
        dst_base = out_q_gate;
        dst_stride = 8192U;
    } else if (vr < 8704U) {
        dst_row = vr - 8192U;
        wr = w_k + static_cast<std::size_t>(dst_row) * kCols;
        dst_base = out_k;
        dst_stride = 512U;
    } else if (vr < 9216U) {
        dst_row = vr - 8704U;
        wr = w_v + static_cast<std::size_t>(dst_row) * kCols;
        dst_base = out_v;
        dst_stride = 512U;
    } else if (vr < 9344U) {
        dst_row = vr - 9216U;
        wr = w_idx_k + static_cast<std::size_t>(dst_row) * kCols;
        dst_base = out_idx_k;
        dst_stride = 128U;
    } else if constexpr (NeedIdxQ) {
        dst_row = vr - 9344U;
        wr = w_idx_q + static_cast<std::size_t>(dst_row) * kCols;
        dst_base = out_idx_q;
        dst_stride = 512U;
    }

    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    auto dot8_exact = [](uint4 w, const float* xt, uint32_t c) noexcept -> float {
        const float4 x0 = *reinterpret_cast<const float4*>(xt + c);
        const float4 x1 = *reinterpret_cast<const float4*>(xt + c + 4U);
        float wf[8];
        unpack_bf16x8(w, wf);
        float p = 0.0f;
        p += wf[0] * x0.x; p += wf[1] * x0.y; p += wf[2] * x0.z; p += wf[3] * x0.w;
        p += wf[4] * x1.x; p += wf[5] * x1.y; p += wf[6] * x1.z; p += wf[7] * x1.w;
        return p;
    };

    const uint32_t c0 = sk * 512U + lane * 8U;
    const uint4 w0 = *reinterpret_cast<const uint4*>(wr + c0);
    const uint4 w1 = *reinterpret_cast<const uint4*>(wr + c0 + 256U);
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float* xt = x_f32 + static_cast<std::size_t>(t) * kCols;
        acc[t] += dot8_exact(w0, xt, c0);
        acc[t] += dot8_exact(w1, xt, c0 + 256U);
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float s = wave32_sum_f32(acc[t]);
        if (lane == 0U) {
            s_part[row_in_wg][sk][t] = s;
        }
    }
    __syncthreads();
    if (wr != nullptr && sk == 0U && lane == 0U) {
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            dst_base[static_cast<std::size_t>(t) * dst_stride + dst_row] =
                (s_part[row_in_wg][0][t] + s_part[row_in_wg][1][t]) +
                (s_part[row_in_wg][2][t] + s_part[row_in_wg][3][t]);
        }
    }
#else
    (void)w_q_gate; (void)w_k; (void)w_v; (void)w_idx_k; (void)w_idx_q;
    (void)x_f32; (void)out_q_gate; (void)out_k; (void)out_v; (void)out_idx_k; (void)out_idx_q;
#endif
}

template <bool KvIsQ8 = false>
__global__ __launch_bounds__(32, 8) void k_eng_qsa_norm_imrope_kv_append_dev(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    const float* __restrict__ q_gate,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ idx_k_raw_f32,
    const float* __restrict__ idx_q_raw,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ w_idx_q_norm,
    float eps,
    fp16_t* __restrict__ d_k_cache,
    fp16_t* __restrict__ d_v_cache,
    fp16_t* __restrict__ d_host_mapped_k,
    fp16_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    fp16_t* __restrict__ d_idx_k_raw_ring,
    int32_t* __restrict__ d_idx_pos_ring,
    uint32_t idx_raw_cap,
    float* __restrict__ out_q_rot,
    float* __restrict__ out_idx_q) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t role = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos_t = d_ctl->start_pos + t;
    const int32_t p_t = static_cast<int32_t>(pos_t) - d_ctl->rope_pos_delta;

    if (role < kAttnHeadsQ) {
        const uint32_t h = role;
        const float* q_src = q_gate + static_cast<std::size_t>(t) * kAttnQGateWidth + h * 512U;
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = q_src[lane + static_cast<uint32_t>(k) * 32U];
            sq += v[k] * v[k];
        }
        const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = (v[k] * inv_rms) * w_q_norm[lane + static_cast<uint32_t>(k) * 32U];
        }
        eng_apply_imrope_lane32(lane, p_t, p_t, p_t, p_t, v[0], v[1]);
        float* q_dst = out_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_dst[lane + static_cast<uint32_t>(k) * 32U] = v[k];
        }
        return;
    }

    if (role < kAttnHeadsQ + kAttnHeadsKV) {
        const uint32_t h_kv = role - kAttnHeadsQ;
        const float* ks = k_raw + static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U;
        const float* vs = v_raw + static_cast<std::size_t>(t) * kAttnKVWidth + h_kv * 256U;
        float kv[8], vv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            kv[k] = ks[d];
            vv[k] = vs[d];
            sq += kv[k] * kv[k];
        }
        const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            kv[k] = (kv[k] * inv_rms) * w_k_norm[d];
        }
        eng_apply_imrope_lane32(lane, p_t, p_t, p_t, p_t, kv[0], kv[1]);

        if constexpr (KvIsQ8) {
            const std::size_t vram_b =
                static_cast<std::size_t>(pos_t % vram_kv_cap) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
            const std::size_t host_b =
                static_cast<std::size_t>(pos_t) * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
            wave32_store_kv_head_q8(kv, reinterpret_cast<uint8_t*>(d_k_cache) + vram_b, lane);
            wave32_store_kv_head_q8(vv, reinterpret_cast<uint8_t*>(d_v_cache) + vram_b, lane);
            if (d_host_mapped_k != nullptr) {
                wave32_store_kv_head_q8(kv, reinterpret_cast<uint8_t*>(d_host_mapped_k) + host_b, lane);
            }
            if (d_host_mapped_v != nullptr) {
                wave32_store_kv_head_q8(vv, reinterpret_cast<uint8_t*>(d_host_mapped_v) + host_b, lane);
            }
        } else {
            const std::size_t vram_off =
                static_cast<std::size_t>(pos_t % vram_kv_cap) * kAttnKVWidth + h_kv * 256U;
            const std::size_t host_off =
                static_cast<std::size_t>(pos_t) * kAttnKVWidth + h_kv * 256U;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
                const fp16_t kh{dev_f32_to_f16_bits(kv[k])};
                const fp16_t vh{dev_f32_to_f16_bits(vv[k])};
                d_k_cache[vram_off + d] = kh;
                d_v_cache[vram_off + d] = vh;
                if (d_host_mapped_k != nullptr) d_host_mapped_k[host_off + d] = kh;
                if (d_host_mapped_v != nullptr) d_host_mapped_v[host_off + d] = vh;
            }
        }
        return;
    }

    if (role == kAttnHeadsQ + kAttnHeadsKV) {
        const uint32_t slot = pos_t % idx_raw_cap;
        const float* src = idx_k_raw_f32 + static_cast<std::size_t>(t) * kIndexerDim;
        fp16_t* dst = d_idx_k_raw_ring + static_cast<std::size_t>(slot) * kIndexerDim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t d = lane + static_cast<uint32_t>(k) * 32U;
            dst[d] = fp16_t{dev_f32_to_f16_bits(src[d])};
        }
        if (lane < 4U) {
            d_idx_pos_ring[static_cast<std::size_t>(slot) * 4U + lane] = p_t;
        }
        return;
    }

    const uint32_t h_iq = role - (kAttnHeadsQ + kAttnHeadsKV + 1U);
    if (h_iq < kIndexerHeadsQ) {
        const std::size_t off =
            static_cast<std::size_t>(t) * (kIndexerHeadsQ * kIndexerDim) + h_iq * kIndexerDim;
        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = idx_q_raw[off + lane + static_cast<uint32_t>(k) * 32U];
            sq += v[k] * v[k];
        }
        const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = (v[k] * inv_rms) * w_idx_q_norm[lane + static_cast<uint32_t>(k) * 32U];
        }
        eng_apply_imrope_lane32(lane, p_t, p_t, p_t, p_t, v[0], v[1]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_idx_q[off + lane + static_cast<uint32_t>(k) * 32U] = v[k];
        }
    }
#else
    (void)d_ctl; (void)q_gate; (void)k_raw; (void)v_raw; (void)idx_k_raw_f32; (void)idx_q_raw;
    (void)w_q_norm; (void)w_k_norm; (void)w_idx_q_norm; (void)eps;
    (void)d_k_cache; (void)d_v_cache; (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)d_idx_k_raw_ring; (void)d_idx_pos_ring; (void)idx_raw_cap; (void)out_q_rot; (void)out_idx_q;
#endif
}

__global__ __launch_bounds__(32, 8) void k_eng_qsa_update_kpool_dev(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    uint32_t n_tokens,
    const fp16_t* __restrict__ d_idx_k_raw_ring,
    const int32_t* __restrict__ d_idx_pos_ring,
    uint32_t idx_raw_cap,
    const float* __restrict__ w_idx_k_norm,
    float eps,
    fp16_t* __restrict__ d_idx_k_pool) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t start_pos = d_ctl->start_pos;
    const uint32_t first_pool = start_pos / kIndexerPoolStride;
    const uint32_t end_pool = (start_pos + n_tokens) / kIndexerPoolStride;
    const uint32_t num_new = (end_pool > first_pool) ? (end_pool - first_pool) : 0U;
    if (blockIdx.x >= num_new) {
        return;
    }

    const uint32_t p = first_pool + blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t c0 = p * kIndexerPoolStride;

    float mean[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t r = 0; r < kIndexerPoolStride; ++r) {
        const uint32_t slot = (c0 + r) % idx_raw_cap;
        const fp16_t* row = d_idx_k_raw_ring + static_cast<std::size_t>(slot) * kIndexerDim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            mean[k] += dev_f16_bits_to_f32(row[lane + static_cast<uint32_t>(k) * 32U].bits);
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mean[k] *= 0.25f;
        sq += mean[k] * mean[k];
    }
    const float inv_rms = rsqrtf(wave32_sum_f32(sq) * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mean[k] = (mean[k] * inv_rms) * w_idx_k_norm[lane + static_cast<uint32_t>(k) * 32U];
    }

    const uint32_t first_slot = c0 % idx_raw_cap;
    const int32_t* pos4 = d_idx_pos_ring + static_cast<std::size_t>(first_slot) * 4U;
    eng_apply_imrope_lane32(lane, pos4[0], pos4[1], pos4[2], pos4[3], mean[0], mean[1]);

    fp16_t* dst = d_idx_k_pool + static_cast<std::size_t>(p) * kIndexerDim;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[lane + static_cast<uint32_t>(k) * 32U] = fp16_t{dev_f32_to_f16_bits(mean[k])};
    }
#else
    (void)d_ctl; (void)n_tokens; (void)d_idx_k_raw_ring; (void)d_idx_pos_ring;
    (void)idx_raw_cap; (void)w_idx_k_norm; (void)eps; (void)d_idx_k_pool;
#endif
}

template <int NTok>
__global__ __launch_bounds__(256, 4) void k_eng_qsa_indexer_score_dev(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    const float* __restrict__ d_idx_q,
    const fp16_t* __restrict__ d_idx_k_pool,
    uint32_t score_stride,
    float* __restrict__ d_out_scores) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NTok >= 1 && NTok <= 5);
    __shared__ XCAL_SECTOR_ALIGN float s_q[NTok][kIndexerHeadsQ][kIndexerDim];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;

    constexpr uint32_t kTotalQ = static_cast<uint32_t>(NTok) * kIndexerHeadsQ * kIndexerDim;
    for (uint32_t i = tid; i < kTotalQ; i += 256U) {
        (&s_q[0][0][0])[i] = d_idx_q[i];
    }
    __syncthreads();

    const uint32_t p = blockIdx.x * 8U + wave_id;
    if (p >= score_stride) {
        return;
    }

    const uint32_t start_pos = d_ctl->start_pos;
    const uint32_t max_pool_vis = (start_pos + static_cast<uint32_t>(NTok)) >> 2U;

    float kf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t col = lane * 4U;
    if (p < max_pool_vis) {
        const uint2 kv = *reinterpret_cast<const uint2*>(
            d_idx_k_pool + static_cast<std::size_t>(p) * kIndexerDim + col);
        unpack_f16x2(kv.x, kf[0], kf[1]);
        unpack_f16x2(kv.y, kf[2], kf[3]);
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const uint32_t n_pool_vis = (start_pos + static_cast<uint32_t>(t) + 1U) >> 2U;
        float score = -INFINITY;
        if (p < n_pool_vis) {
            float sum_relu = 0.0f;
            #pragma unroll
            for (uint32_t h = 0; h < kIndexerHeadsQ; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&s_q[t][h][col]);
                const float partial = qv.x * kf[0] + qv.y * kf[1] + qv.z * kf[2] + qv.w * kf[3];
                const float dot = wave32_sum_f32(partial);
                sum_relu += fmaxf(dot, 0.0f);
            }
            score = (sum_relu * kEngInvSqrt128) + 0.0f;
        }
        if (lane == 0U) {
            d_out_scores[static_cast<std::size_t>(t) * score_stride + p] = score;
        }
    }
#else
    (void)d_ctl; (void)d_idx_q; (void)d_idx_k_pool; (void)score_stride; (void)d_out_scores;
#endif
}

__global__ __launch_bounds__(256, 2) void k_eng_qsa_topk_512_dev(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    const float* __restrict__ d_scores,
    uint32_t score_stride,
    int32_t* __restrict__ d_out_topk_pools,
    int32_t* __restrict__ d_out_vis_cells,
    uint32_t* __restrict__ d_out_vis_counts) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_u[2048];
    __shared__ uint32_t s_cand_p[2048];
    __shared__ uint32_t s_out[512];
    __shared__ uint32_t s_ctrl[8];
    __shared__ uint16_t s_eq_flag[8];
    __shared__ uint16_t s_take_flag[8];

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t lane_mask = (1U << lane) - 1U;

    const uint32_t pos_t = d_ctl->start_pos + t;
    const uint32_t n_pool_vis = (pos_t + 1U) >> 2U;
    const uint32_t k_top = (n_pool_vis < kIndexerTopKBlocks) ? n_pool_vis : kIndexerTopKBlocks;

    int32_t* top_dst = d_out_topk_pools + static_cast<std::size_t>(t) * kIndexerTopKBlocks;
    int32_t* vis_dst = d_out_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;

    if (n_pool_vis <= kIndexerTopKBlocks) {
        for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
            top_dst[i] = static_cast<int32_t>(i);
            if (i < k_top) {
                const int32_t c0 = static_cast<int32_t>(i * 4U);
                vis_dst[i * 4U + 0U] = c0;
                vis_dst[i * 4U + 1U] = c0 + 1;
                vis_dst[i * 4U + 2U] = c0 + 2;
                vis_dst[i * 4U + 3U] = c0 + 3;
            }
        }
        if (tid == 0U) {
            const uint32_t tail_start = n_pool_vis * 4U;
            const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
            for (uint32_t r = 0; r < tail_cnt; ++r) {
                vis_dst[k_top * 4U + r] = static_cast<int32_t>(tail_start + r);
            }
            d_out_vis_counts[t] = k_top * 4U + tail_cnt;
        }
        return;
    }

    const float* row = d_scores + static_cast<std::size_t>(t) * score_stride;
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        s_hist[tid + i * 256U] = 0U;
    }
    __syncthreads();

    const uint32_t n_vec = n_pool_vis >> 2U;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (uint32_t v = tid; v < n_vec; v += 256U) {
        const uint4 qv = row4[v];
        const uint32_t b0 = (qv.x & 0x80000000U) ? 0U : ((qv.x >> 20U) & 0x7ffU);
        const uint32_t b1 = (qv.y & 0x80000000U) ? 0U : ((qv.y >> 20U) & 0x7ffU);
        const uint32_t b2 = (qv.z & 0x80000000U) ? 0U : ((qv.z >> 20U) & 0x7ffU);
        const uint32_t b3 = (qv.w & 0x80000000U) ? 0U : ((qv.w >> 20U) & 0x7ffU);
        const bool all4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
        const uint32_t first_b = __shfl(b0, 0, 32);
        const uint64_t uni_mask = __ballot(all4 && (b0 == first_b));
        if (static_cast<uint32_t>(uni_mask) == 0xffffffffU) {
            if (lane == 0U) atomicAdd(&s_hist[first_b], 128U);
        } else if (all4) {
            atomicAdd(&s_hist[b0], 4U);
        } else {
            atomicAdd(&s_hist[b0], 1U);
            atomicAdd(&s_hist[b1], 1U);
            atomicAdd(&s_hist[b2], 1U);
            atomicAdd(&s_hist[b3], 1U);
        }
    }
    for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
        const uint32_t u = __float_as_uint(row[p]);
        const uint32_t b = (u & 0x80000000U) ? 0U : ((u >> 20U) & 0x7ffU);
        atomicAdd(&s_hist[b], 1U);
    }
    __syncthreads();

    {
        uint32_t sum8 = 0U;
        const uint32_t hi_bin = 2047U - tid * 8U;
        #pragma unroll
        for (uint32_t j = 0; j < 8U; ++j) sum8 += s_hist[hi_bin - j];
        s_cand_u[tid] = sum8;
    }
    __syncthreads();

    if (tid == 0U) {
        uint32_t krem = kIndexerTopKBlocks;
        uint32_t chosen_bin = 0U;
        for (uint32_t blk = 0U; blk < 256U; ++blk) {
            const uint32_t s8 = s_cand_u[blk];
            if (s8 >= krem) {
                const uint32_t hi_b = 2047U - blk * 8U;
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint32_t b = hi_b - j;
                    const uint32_t c = s_hist[b];
                    if (c >= krem) { chosen_bin = b; break; }
                    krem -= c;
                }
                break;
            }
            krem -= s8;
        }
        s_ctrl[0] = chosen_bin;
        s_ctrl[1] = krem;
        s_ctrl[4] = 0U;
        s_ctrl[5] = 0U;
        s_ctrl[6] = s_hist[chosen_bin];
    }
    __syncthreads();

    const uint32_t chosen_bin = s_ctrl[0];
    const uint32_t krem_after_p1 = s_ctrl[1];
    const uint32_t bin_cnt = s_ctrl[6];

    auto bitonic_sort_asc = [&](uint32_t* arr, uint32_t pow2_n) {
        for (uint32_t k = 2U; k <= pow2_n; k <<= 1U) {
            for (uint32_t j = k >> 1U; j > 0U; j >>= 1U) {
                for (uint32_t i = tid; i < pow2_n; i += 256U) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = arr[i];
                        const uint32_t b = arr[ixj];
                        const bool asc = ((i & k) == 0U);
                        if ((asc && a > b) || (!asc && a < b)) {
                            arr[i] = b;
                            arr[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    if (bin_cnt <= 2048U) {
        for (uint32_t v = tid; v < n_vec; v += 256U) {
            const uint4 qv = row4[v];
            const uint32_t p0 = v << 2U;
            const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                const uint32_t b = (u >> 20U) & 0x7ffU;
                if (b > chosen_bin) {
                    const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                    if (idx < kIndexerTopKBlocks) s_out[idx] = p0 + k;
                } else if (b == chosen_bin) {
                    const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                    if (cidx < 2048U) {
                        s_cand_u[cidx] = u;
                        s_cand_p[cidx] = p0 + k;
                    }
                }
            }
        }
        for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
            const uint32_t raw_u = __float_as_uint(row[p]);
            const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
            const uint32_t b = (u >> 20U) & 0x7ffU;
            if (b > chosen_bin) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) s_out[idx] = p;
            } else if (b == chosen_bin) {
                const uint32_t cidx = atomicAdd(&s_ctrl[5], 1U);
                if (cidx < 2048U) {
                    s_cand_u[cidx] = u;
                    s_cand_p[cidx] = p;
                }
            }
        }
        __syncthreads();

        const uint32_t n_cand = s_ctrl[5];
        uint32_t prefix = (chosen_bin << 20U);
        uint32_t mask = 0xfff00000U;
        if (tid == 0U) s_ctrl[1] = krem_after_p1;
        __syncthreads();

        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t shift = (pass == 0U) ? 10U : 0U;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) s_hist[tid + i * 256U] = 0U;
            __syncthreads();
            for (uint32_t i = tid; i < n_cand; i += 256U) {
                const uint32_t u = s_cand_u[i];
                if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
            }
            __syncthreads();
            {
                const uint32_t hi_b = 1023U - tid * 4U;
                s_hist[1024U + tid] = s_hist[hi_b] + s_hist[hi_b - 1U] +
                                      s_hist[hi_b - 2U] + s_hist[hi_b - 3U];
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t krem = s_ctrl[1];
                uint32_t ch = 0U;
                for (uint32_t blk = 0U; blk < 256U; ++blk) {
                    const uint32_t s4 = s_hist[1024U + blk];
                    if (s4 >= krem) {
                        const uint32_t hi_b = 1023U - blk * 4U;
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            const uint32_t b = hi_b - j;
                            const uint32_t c = s_hist[b];
                            if (c >= krem) { ch = b; break; }
                            krem -= c;
                        }
                        break;
                    }
                    krem -= s4;
                }
                s_ctrl[0] = ch;
                s_ctrl[1] = krem;
            }
            __syncthreads();
            prefix |= (s_ctrl[0] << shift);
            mask |= (0x3ffU << shift);
        }

        const uint32_t thresh_u = prefix;
        const uint32_t need_eq = s_ctrl[1];
        if (tid == 0U) s_ctrl[2] = 0U;
        __syncthreads();

        for (uint32_t i = tid; i < n_cand; i += 256U) {
            const uint32_t u = s_cand_u[i];
            if (u > thresh_u) {
                const uint32_t idx = atomicAdd(&s_ctrl[4], 1U);
                if (idx < kIndexerTopKBlocks) s_out[idx] = s_cand_p[i];
            } else if (u == thresh_u) {
                const uint32_t eidx = atomicAdd(&s_ctrl[2], 1U);
                if (eidx < 2048U) s_hist[eidx] = s_cand_p[i];
            }
        }
        __syncthreads();

        const uint32_t n_eq = s_ctrl[2];
        if (need_eq > 0U) {
            if (n_eq > need_eq) {
                uint32_t pow2_eq = 1U;
                while (pow2_eq < n_eq) pow2_eq <<= 1U;
                for (uint32_t i = n_eq + tid; i < pow2_eq; i += 256U) s_hist[i] = 0xffffffffU;
                __syncthreads();
                bitonic_sort_asc(s_hist, pow2_eq);
            }
            const uint32_t base_out = s_ctrl[4];
            for (uint32_t i = tid; i < need_eq; i += 256U) {
                if (base_out + i < kIndexerTopKBlocks) s_out[base_out + i] = s_hist[i];
            }
            __syncthreads();
        }
        bitonic_sort_asc(s_out, 512U);
    } else {
        uint32_t prefix = (chosen_bin << 20U);
        uint32_t mask = 0xfff00000U;
        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const uint32_t shift = (pass == 0U) ? 10U : 0U;
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) s_hist[tid + i * 256U] = 0U;
            __syncthreads();
            for (uint32_t v = tid; v < n_vec; v += 256U) {
                const uint4 qv = row4[v];
                const uint32_t us[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (uint32_t k = 0; k < 4U; ++k) {
                    const uint32_t u = (us[k] & 0x80000000U) ? 0U : us[k];
                    if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
                }
            }
            for (uint32_t p = (n_vec << 2U) + tid; p < n_pool_vis; p += 256U) {
                const uint32_t raw_u = __float_as_uint(row[p]);
                const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
                if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 0x3ffU], 1U);
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t krem = s_ctrl[1];
                uint32_t ch = 0U;
                for (int b = 1023; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (c >= krem) { ch = static_cast<uint32_t>(b); break; }
                    krem -= c;
                }
                s_ctrl[0] = ch;
                s_ctrl[1] = krem;
            }
            __syncthreads();
            prefix |= (s_ctrl[0] << shift);
            mask |= (0x3ffU << shift);
        }
        const uint32_t thresh_u = prefix;
        const uint32_t need_eq = s_ctrl[1];
        if (tid == 0U) { s_ctrl[2] = 0U; s_ctrl[3] = 0U; }
        __syncthreads();
        for (uint32_t p_base = 0; p_base < n_pool_vis; p_base += 256U) {
            const uint32_t p = p_base + tid;
            bool is_gt = false, is_eq = false;
            if (p < n_pool_vis) {
                const uint32_t raw_u = __float_as_uint(row[p]);
                const uint32_t u = (raw_u & 0x80000000U) ? 0U : raw_u;
                is_gt = (u > thresh_u);
                is_eq = (u == thresh_u);
            }
            const uint32_t eq_ballot = static_cast<uint32_t>(__ballot(is_eq));
            if (lane == 0U) s_eq_flag[wave_id] = static_cast<uint16_t>(__popc(eq_ballot));
            __syncthreads();
            uint32_t eq_wave_pref = 0U;
            #pragma unroll
            for (uint32_t w = 0; w < 8U; ++w) { if (w < wave_id) eq_wave_pref += s_eq_flag[w]; }
            const uint32_t eq_before = eq_wave_pref + __popc(eq_ballot & lane_mask);
            const bool take = is_gt || (is_eq && (s_ctrl[2] + eq_before < need_eq));
            const uint32_t tk_ballot = static_cast<uint32_t>(__ballot(take));
            if (lane == 0U) s_take_flag[wave_id] = static_cast<uint16_t>(__popc(tk_ballot));
            __syncthreads();
            uint32_t tk_wave_pref = 0U;
            #pragma unroll
            for (uint32_t w = 0; w < 8U; ++w) { if (w < wave_id) tk_wave_pref += s_take_flag[w]; }
            if (take) {
                const uint32_t out_idx = s_ctrl[3] + tk_wave_pref + __popc(tk_ballot & lane_mask);
                if (out_idx < kIndexerTopKBlocks) s_out[out_idx] = p;
            }
            __syncthreads();
            if (tid == 0U) {
                uint32_t blk_eq = 0U, blk_take = 0U;
                #pragma unroll
                for (uint32_t w = 0; w < 8U; ++w) { blk_eq += s_eq_flag[w]; blk_take += s_take_flag[w]; }
                s_ctrl[2] += blk_eq;
                s_ctrl[3] += blk_take;
            }
            __syncthreads();
        }
    }

    for (uint32_t i = tid; i < kIndexerTopKBlocks; i += 256U) {
        const int32_t pid = static_cast<int32_t>(s_out[i]);
        top_dst[i] = pid;
        const int32_t c0 = pid * 4;
        vis_dst[i * 4U + 0U] = c0;
        vis_dst[i * 4U + 1U] = c0 + 1;
        vis_dst[i * 4U + 2U] = c0 + 2;
        vis_dst[i * 4U + 3U] = c0 + 3;
    }
    if (tid == 0U) {
        const uint32_t tail_start = n_pool_vis * 4U;
        const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
        for (uint32_t r = 0; r < tail_cnt; ++r) {
            vis_dst[kIndexerTopKBlocks * 4U + r] = static_cast<int32_t>(tail_start + r);
        }
        d_out_vis_counts[t] = kIndexerTopKBlocks * 4U + tail_cnt;
    }
#else
    (void)d_ctl; (void)d_scores; (void)score_stride;
    (void)d_out_topk_pools; (void)d_out_vis_cells; (void)d_out_vis_counts;
#endif
}

template <bool IsSparse, bool UseFp32TileAcc = false>
__global__ __launch_bounds__(256, 4) void k_eng_qsa_flash_decode_splitk_dev(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    uint32_t n_tokens,
    const float* __restrict__ d_q_rot,
    const fp16_t* __restrict__ d_k_cache,
    const fp16_t* __restrict__ d_v_cache,
    const fp16_t* __restrict__ d_host_mapped_k,
    const fp16_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    const int32_t* __restrict__ d_vis_cells,
    const uint32_t* __restrict__ d_vis_counts,
    uint32_t num_splits,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_part_o) {
#if defined(__HIP_DEVICE_COMPILE__)
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    constexpr float kKqMaxOffset = 3.0f * 0.6931f;
    constexpr float kNegHalfMax = -1.7014118e38f;

    __shared__ XCAL_SECTOR_ALIGN uint4 s_kv_tile[8][33];

    const uint32_t split_id = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t t = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t h_q = h_kv * kAttnGqaRatio + wave_id;
    const uint32_t col8 = lane * 8U;

    const uint32_t start_pos = d_ctl->start_pos;
    const uint32_t end_pos = start_pos + n_tokens;
    const uint32_t window_min_pos = (end_pos > vram_kv_cap) ? (end_pos - vram_kv_cap) : 0U;

    const uint32_t n_vis = IsSparse ? d_vis_counts[t] : (start_pos + t + 1U);
    const uint32_t cells_per_split = ((n_vis + num_splits - 1U) / num_splits + 31U) & ~31U;
    const uint32_t idx_beg = split_id * cells_per_split;
    const uint32_t idx_end =
        (idx_beg < n_vis)
            ? ((idx_beg + cells_per_split < n_vis) ? (idx_beg + cells_per_split) : n_vis)
            : idx_beg;

    const float* q_ptr = d_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h_q * 256U + col8;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4U);
    auto make_q_h = [](float qv) noexcept -> _Float16 {
        if constexpr (UseFp32TileAcc) {
            return static_cast<_Float16>(qv) * static_cast<_Float16>(kEngAttnKqScale);
        } else {
            return static_cast<_Float16>(qv * kEngAttnKqScale);
        }
    };
    const f16x2_t q_h2[4] = {
        f16x2_t{make_q_h(q0.x), make_q_h(q0.y)},
        f16x2_t{make_q_h(q0.z), make_q_h(q0.w)},
        f16x2_t{make_q_h(q1.x), make_q_h(q1.y)},
        f16x2_t{make_q_h(q1.z), make_q_h(q1.w)},
    };

    float m_i = kNegHalfMax;
    float l_i = 0.0f;
    float o_split[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t* vis_t =
        IsSparse ? (d_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells) : nullptr;

    for (uint32_t win_base = idx_beg; win_base < idx_end; win_base += 32U) {
        const uint32_t win_cnt = (idx_end - win_base < 32U) ? (idx_end - win_base) : 32U;
        float my_score = kNegHalfMax;

        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_k == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const fp16_t* k_base = in_vram ? d_k_cache : d_host_mapped_k;
                s_kv_tile[wave_id][lane] =
                    *reinterpret_cast<const uint4*>(k_base + slot * kAttnKVWidth + h_kv * 256U + col8);
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint4 kv = s_kv_tile[j][lane];
                float dot = 0.0f;
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.x), q_h2[0], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.y), q_h2[1], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.z), q_h2[2], dot, false);
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, kv.w), q_h2[3], dot, false);
                const float sc = wave32_sum_f32(dot);
                if (lane == sub + j) {
                    my_score = sc;
                }
            }
            __syncthreads();
        }

        const bool lane_valid = (lane < win_cnt);
        const float cand_max = lane_valid ? (my_score + kKqMaxOffset) : kNegHalfMax;
        const float m_tile = wave32_max_f32(cand_max);
        const float my_val = lane_valid ? expf(my_score - m_tile) : 0.0f;
        const float l_tile = wave32_sum_f32(my_val);
        const int my_w_bits = static_cast<int>(dev_f32_to_f16_bits(my_val));

        f16x2_t tile_o_h2[4] = {
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
            f16x2_t{_Float16(0.0f), _Float16(0.0f)},
        };
        float tile_o_f32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_v == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const fp16_t* v_base = in_vram ? d_v_cache : d_host_mapped_v;
                s_kv_tile[wave_id][lane] =
                    *reinterpret_cast<const uint4*>(v_base + slot * kAttnKVWidth + h_kv * 256U + col8);
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint16_t wb = static_cast<uint16_t>(__shfl(my_w_bits, static_cast<int>(sub + j), 32));
                const uint4 vv = s_kv_tile[j][lane];
                if constexpr (UseFp32TileAcc) {
                    const float wf = dev_f16_bits_to_f32(wb);
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
                    unpack_f16x2(vv.x, v0, v1);
                    unpack_f16x2(vv.y, v2, v3);
                    unpack_f16x2(vv.z, v4, v5);
                    unpack_f16x2(vv.w, v6, v7);
                    tile_o_f32[0] += v0 * wf;
                    tile_o_f32[1] += v1 * wf;
                    tile_o_f32[2] += v2 * wf;
                    tile_o_f32[3] += v3 * wf;
                    tile_o_f32[4] += v4 * wf;
                    tile_o_f32[5] += v5 * wf;
                    tile_o_f32[6] += v6 * wf;
                    tile_o_f32[7] += v7 * wf;
                } else {
                    const _Float16 wh = __builtin_bit_cast(_Float16, wb);
                    const f16x2_t wh2{wh, wh};
                    tile_o_h2[0] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.x), wh2, tile_o_h2[0]);
                    tile_o_h2[1] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.y), wh2, tile_o_h2[1]);
                    tile_o_h2[2] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.z), wh2, tile_o_h2[2]);
                    tile_o_h2[3] = __builtin_elementwise_fma(__builtin_bit_cast(f16x2_t, vv.w), wh2, tile_o_h2[3]);
                }
            }
            __syncthreads();
        }

        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = expf(m_i - m_new);
        const float beta = expf(m_tile - m_new);
        m_i = m_new;
        l_i = l_i * alpha + l_tile * beta;
        if constexpr (UseFp32TileAcc) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                o_split[k] = o_split[k] * alpha + tile_o_f32[k] * beta;
            }
        } else {
            o_split[0] = o_split[0] * alpha + static_cast<float>(tile_o_h2[0][0]) * beta;
            o_split[1] = o_split[1] * alpha + static_cast<float>(tile_o_h2[0][1]) * beta;
            o_split[2] = o_split[2] * alpha + static_cast<float>(tile_o_h2[1][0]) * beta;
            o_split[3] = o_split[3] * alpha + static_cast<float>(tile_o_h2[1][1]) * beta;
            o_split[4] = o_split[4] * alpha + static_cast<float>(tile_o_h2[2][0]) * beta;
            o_split[5] = o_split[5] * alpha + static_cast<float>(tile_o_h2[2][1]) * beta;
            o_split[6] = o_split[6] * alpha + static_cast<float>(tile_o_h2[3][0]) * beta;
            o_split[7] = o_split[7] * alpha + static_cast<float>(tile_o_h2[3][1]) * beta;
        }
    }

    const std::size_t meta_idx =
        (static_cast<std::size_t>(t) * num_splits + split_id) * kAttnHeadsQ + h_q;
    if (lane == 0U) {
        d_part_m[meta_idx] = m_i;
        d_part_l[meta_idx] = l_i;
    }
    float* o_dst = d_part_o + meta_idx * 256U + col8;
    *reinterpret_cast<float4*>(o_dst) = make_float4(o_split[0], o_split[1], o_split[2], o_split[3]);
    *reinterpret_cast<float4*>(o_dst + 4U) = make_float4(o_split[4], o_split[5], o_split[6], o_split[7]);
#else
    (void)d_ctl; (void)n_tokens; (void)d_q_rot; (void)d_k_cache; (void)d_v_cache;
    (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)d_vis_cells; (void)d_vis_counts; (void)num_splits;
    (void)d_part_m; (void)d_part_l; (void)d_part_o;
#endif
}

template <bool IsSparse>
__global__ __launch_bounds__(256, 4) void k_eng_qsa_flash_decode_splitk_dev_q8(
    const DecodeStepCtlDev* __restrict__ d_ctl,
    uint32_t n_tokens,
    const float* __restrict__ d_q_rot,
    const uint8_t* __restrict__ d_k_cache,
    const uint8_t* __restrict__ d_v_cache,
    const uint8_t* __restrict__ d_host_mapped_k,
    const uint8_t* __restrict__ d_host_mapped_v,
    uint32_t vram_kv_cap,
    const int32_t* __restrict__ d_vis_cells,
    const uint32_t* __restrict__ d_vis_counts,
    uint32_t num_splits,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_part_o) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr float kNegHalfMax = -1.7014118e38f;
    __shared__ XCAL_SECTOR_ALIGN uint2 s_kv_q8[8][33];
    __shared__ uint16_t s_kv_d[8][10];

    const uint32_t split_id = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t t = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5U;
    const uint32_t lane = tid & 31U;
    const uint32_t h_q = h_kv * kAttnGqaRatio + wave_id;
    const uint32_t col8 = lane * 8U;
    const uint32_t g_idx = lane >> 2U;

    const uint32_t start_pos = d_ctl->start_pos;
    const uint32_t end_pos = start_pos + n_tokens;
    const uint32_t window_min_pos = (end_pos > vram_kv_cap) ? (end_pos - vram_kv_cap) : 0U;

    const uint32_t n_vis = IsSparse ? d_vis_counts[t] : (start_pos + t + 1U);
    const uint32_t cells_per_split = ((n_vis + num_splits - 1U) / num_splits + 31U) & ~31U;
    const uint32_t idx_beg = split_id * cells_per_split;
    const uint32_t idx_end =
        (idx_beg < n_vis)
            ? ((idx_beg + cells_per_split < n_vis) ? (idx_beg + cells_per_split) : n_vis)
            : idx_beg;

    const float* q_ptr = d_q_rot + static_cast<std::size_t>(t) * kAttnOutWidth + h_q * 256U + col8;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4U);
    const float qs0x = q0.x * kEngAttnKqScale;
    const float qs0y = q0.y * kEngAttnKqScale;
    const float qs0z = q0.z * kEngAttnKqScale;
    const float qs0w = q0.w * kEngAttnKqScale;
    const float qs1x = q1.x * kEngAttnKqScale;
    const float qs1y = q1.y * kEngAttnKqScale;
    const float qs1z = q1.z * kEngAttnKqScale;
    const float qs1w = q1.w * kEngAttnKqScale;

    float m_i = kNegHalfMax;
    float l_i = 0.0f;
    float o_split[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t* vis_t =
        IsSparse ? (d_vis_cells + static_cast<std::size_t>(t) * kQsaMaxSelectedCells) : nullptr;

    for (uint32_t win_base = idx_beg; win_base < idx_end; win_base += 32U) {
        const uint32_t win_cnt = (idx_end - win_base < 32U) ? (idx_end - win_base) : 32U;
        float my_score = kNegHalfMax;

        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_k == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const uint8_t* k_base = in_vram ? d_k_cache : d_host_mapped_k;
                const std::size_t head_off = slot * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
                s_kv_q8[wave_id][lane] = *reinterpret_cast<const uint2*>(k_base + head_off + col8);
                if (lane < 8U) {
                    s_kv_d[wave_id][lane] = *reinterpret_cast<const uint16_t*>(k_base + head_off + 256U + lane * 2U);
                }
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const uint2 qv = s_kv_q8[j][lane];
                const float sc = dev_f16_bits_to_f32(s_kv_d[j][g_idx]);
                const int32_t x0 = static_cast<int32_t>(qv.x);
                const int32_t x1 = static_cast<int32_t>(qv.y);
                const float dot = (static_cast<float>(static_cast<int8_t>(x0)) * qs0x +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 8)) * qs0y +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 16)) * qs0z +
                                   static_cast<float>(static_cast<int8_t>(x0 >> 24)) * qs0w +
                                   static_cast<float>(static_cast<int8_t>(x1)) * qs1x +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 8)) * qs1y +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 16)) * qs1z +
                                   static_cast<float>(static_cast<int8_t>(x1 >> 24)) * qs1w) * sc;
                const float sc_sum = wave32_sum_f32(dot);
                if (lane == sub + j) {
                    my_score = sc_sum;
                }
            }
            __syncthreads();
        }

        const bool lane_valid = (lane < win_cnt);
        const float m_tile = wave32_max_f32(lane_valid ? my_score : kNegHalfMax);
        const float my_val = lane_valid ? expf(my_score - m_tile) : 0.0f;
        const float l_tile = wave32_sum_f32(my_val);

        float tile_o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sub = 0U; sub < win_cnt; sub += 8U) {
            const uint32_t sub_cnt = (win_cnt - sub < 8U) ? (win_cnt - sub) : 8U;
            if (wave_id < sub_cnt) {
                const int32_t raw_cell = IsSparse
                                             ? vis_t[win_base + sub + wave_id]
                                             : static_cast<int32_t>(win_base + sub + wave_id);
                const bool is_staged = (raw_cell < 0);
                const uint32_t cell = is_staged ? static_cast<uint32_t>(-(raw_cell + 1))
                                                : static_cast<uint32_t>(raw_cell);
                const bool in_vram = !is_staged && (cell >= window_min_pos || d_host_mapped_v == nullptr);
                const std::size_t slot = is_staged ? cell : (in_vram ? (cell % vram_kv_cap) : cell);
                const uint8_t* v_base = in_vram ? d_v_cache : d_host_mapped_v;
                const std::size_t head_off = slot * kKvCellBytesQ8 + h_kv * kKvHeadBytesQ8;
                s_kv_q8[wave_id][lane] = *reinterpret_cast<const uint2*>(v_base + head_off + col8);
                if (lane < 8U) {
                    s_kv_d[wave_id][lane] = *reinterpret_cast<const uint16_t*>(v_base + head_off + 256U + lane * 2U);
                }
            }
            __syncthreads();

            for (uint32_t j = 0U; j < sub_cnt; ++j) {
                const float wf = __shfl(my_val, static_cast<int>(sub + j), 32);
                const float wsc = wf * dev_f16_bits_to_f32(s_kv_d[j][g_idx]);
                const uint2 vv = s_kv_q8[j][lane];
                const int32_t y0 = static_cast<int32_t>(vv.x);
                const int32_t y1 = static_cast<int32_t>(vv.y);
                tile_o[0] += static_cast<float>(static_cast<int8_t>(y0)) * wsc;
                tile_o[1] += static_cast<float>(static_cast<int8_t>(y0 >> 8)) * wsc;
                tile_o[2] += static_cast<float>(static_cast<int8_t>(y0 >> 16)) * wsc;
                tile_o[3] += static_cast<float>(static_cast<int8_t>(y0 >> 24)) * wsc;
                tile_o[4] += static_cast<float>(static_cast<int8_t>(y1)) * wsc;
                tile_o[5] += static_cast<float>(static_cast<int8_t>(y1 >> 8)) * wsc;
                tile_o[6] += static_cast<float>(static_cast<int8_t>(y1 >> 16)) * wsc;
                tile_o[7] += static_cast<float>(static_cast<int8_t>(y1 >> 24)) * wsc;
            }
            __syncthreads();
        }

        const float m_new = fmaxf(m_i, m_tile);
        const float alpha = expf(m_i - m_new);
        const float beta = expf(m_tile - m_new);
        m_i = m_new;
        l_i = l_i * alpha + l_tile * beta;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            o_split[k] = o_split[k] * alpha + tile_o[k] * beta;
        }
    }

    const std::size_t meta_idx =
        (static_cast<std::size_t>(t) * num_splits + split_id) * kAttnHeadsQ + h_q;
    if (lane == 0U) {
        d_part_m[meta_idx] = m_i;
        d_part_l[meta_idx] = l_i;
    }
    float* o_dst = d_part_o + meta_idx * 256U + col8;
    *reinterpret_cast<float4*>(o_dst) = make_float4(o_split[0], o_split[1], o_split[2], o_split[3]);
    *reinterpret_cast<float4*>(o_dst + 4U) = make_float4(o_split[4], o_split[5], o_split[6], o_split[7]);
#else
    (void)d_ctl; (void)n_tokens; (void)d_q_rot; (void)d_k_cache; (void)d_v_cache;
    (void)d_host_mapped_k; (void)d_host_mapped_v; (void)vram_kv_cap;
    (void)d_vis_cells; (void)d_vis_counts; (void)num_splits;
    (void)d_part_m; (void)d_part_l; (void)d_part_o;
#endif
}

__global__ __launch_bounds__(256, 4) void k_eng_qsa_flash_reduce_gate(
    const float* __restrict__ d_part_m,
    const float* __restrict__ d_part_l,
    const float* __restrict__ d_part_o,
    const float* __restrict__ d_q_gate,
    uint32_t num_splits,
    float* __restrict__ d_out_attn_gated) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;

    float m_max = -INFINITY;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const std::size_t idx = (static_cast<std::size_t>(t) * num_splits + s) * kAttnHeadsQ + h;
        if (d_part_l[idx] > 0.0f) {
            m_max = fmaxf(m_max, d_part_m[idx]);
        }
    }
    float denom = 0.0f;
    float numer = 0.0f;
    for (uint32_t s = 0; s < num_splits; ++s) {
        const std::size_t idx = (static_cast<std::size_t>(t) * num_splits + s) * kAttnHeadsQ + h;
        const float ls = d_part_l[idx];
        if (ls <= 0.0f) continue;
        const float w = expf(d_part_m[idx] - m_max);
        denom += ls * w;
        numer += d_part_o[idx * 256U + d] * w;
    }

    const float pregate = (denom > 0.0f) ? (numer / denom) : 0.0f;
    const float gate_raw =
        d_q_gate[static_cast<std::size_t>(t) * kAttnQGateWidth + h * 512U + 256U + d];
    d_out_attn_gated[static_cast<std::size_t>(t) * kAttnOutWidth + h * 256U + d] =
        pregate * dev_sigmoid(gate_raw);
#else
    (void)d_part_m; (void)d_part_l; (void)d_part_o; (void)d_q_gate;
    (void)num_splits; (void)d_out_attn_gated;
#endif
}

hipError_t launch_qsa_attn_partA_graph_gpu(const float* d_res_hc_in,
                                           uint32_t n_tokens,
                                           const QsaLayerWeightsGpu& lw,
                                           QsaKvCacheView& kv_cache,
                                           QsaDecodeWorkspaceGpu& ws,
                                           const DecodeStepCtlDev* d_ctl,
                                           const QsaGraphBucketSpec& bspec,
                                           HcPrecisionMode hc_prec,
                                           hipStream_t stream,
                                           float* d_tmp_x = nullptr,
                                           PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32) noexcept {
    if (n_tokens == 0 || n_tokens > kMaxVerifyTokens) {
        return hipErrorInvalidValue;
    }

    XCAL_HIP_RETURN_IF_ERR(eng_hc_mix_gpu(
        d_res_hc_in, n_tokens, lw.hc_attn, ws.hc_ws,
        ws.d_cur_mixed, ws.d_hc_inject, hc_prec, pmode, stream, d_tmp_x));

    const auto& aw = lw.attn;
    if (pmode != PrefillGemmMode::kDecodeExactFp32) {
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            aw.w_q_gate_bf16, kAttnQGateWidth, kHiddenDim, ws.d_cur_mixed, n_tokens,
            d_tmp_x, ws.d_q_gate, pmode, stream));
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            aw.w_k_bf16, kAttnKVWidth, kHiddenDim, ws.d_cur_mixed, n_tokens,
            d_tmp_x, ws.d_k_raw, pmode, stream));
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            aw.w_v_bf16, kAttnKVWidth, kHiddenDim, ws.d_cur_mixed, n_tokens,
            d_tmp_x, ws.d_v_raw, pmode, stream));
        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            aw.w_idx_k_bf16, kIndexerDim, kHiddenDim, ws.d_cur_mixed, n_tokens,
            d_tmp_x, ws.d_idx_k_raw_f32, pmode, stream));
        if (bspec.is_sparse) {
            XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
                aw.w_idx_q_bf16, kIndexerHeadsQ * kIndexerDim, kHiddenDim, ws.d_cur_mixed,
                n_tokens, d_tmp_x, ws.d_idx_q_raw, pmode, stream));
        }
    } else if (bspec.is_sparse) {
        constexpr uint32_t kRows = kAttnQGateWidth + kAttnKVWidth * 2U + kIndexerDim +
                                   kIndexerHeadsQ * kIndexerDim;  // 9856
        const dim3 mg_grid((kRows + 1U) / 2U);
        switch (n_tokens) {
            case 1: k_eng_qsa_multi_gemv_bf16_w32<1, true><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, aw.w_idx_q_bf16,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw); break;
            case 2: k_eng_qsa_multi_gemv_bf16_w32<2, true><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, aw.w_idx_q_bf16,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw); break;
            case 3: k_eng_qsa_multi_gemv_bf16_w32<3, true><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, aw.w_idx_q_bf16,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw); break;
            case 4: k_eng_qsa_multi_gemv_bf16_w32<4, true><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, aw.w_idx_q_bf16,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw); break;
            default: k_eng_qsa_multi_gemv_bf16_w32<5, true><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, aw.w_idx_q_bf16,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw); break;
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    } else {
        constexpr uint32_t kRows = kAttnQGateWidth + kAttnKVWidth * 2U + kIndexerDim;  // 9344
        const dim3 mg_grid((kRows + 1U) / 2U);
        switch (n_tokens) {
            case 1: k_eng_qsa_multi_gemv_bf16_w32<1, false><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, nullptr,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr); break;
            case 2: k_eng_qsa_multi_gemv_bf16_w32<2, false><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, nullptr,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr); break;
            case 3: k_eng_qsa_multi_gemv_bf16_w32<3, false><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, nullptr,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr); break;
            case 4: k_eng_qsa_multi_gemv_bf16_w32<4, false><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, nullptr,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr); break;
            default: k_eng_qsa_multi_gemv_bf16_w32<5, false><<<mg_grid, dim3(256), 0, stream>>>(
                aw.w_q_gate_bf16, aw.w_k_bf16, aw.w_v_bf16, aw.w_idx_k_bf16, nullptr,
                ws.d_cur_mixed, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, nullptr); break;
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    const uint32_t num_roles = bspec.is_sparse ? 23U : 19U;
    if (kv_cache.kv_precision == KvPrecision::kInt8) {
        k_eng_qsa_norm_imrope_kv_append_dev<true><<<dim3(num_roles, n_tokens), dim3(32), 0, stream>>>(
            d_ctl, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw,
            aw.w_q_norm_f32, aw.w_k_norm_f32, aw.w_idx_q_norm_f32, kRmsNormEps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            ws.d_q_rot, ws.d_idx_q);
    } else {
        k_eng_qsa_norm_imrope_kv_append_dev<false><<<dim3(num_roles, n_tokens), dim3(32), 0, stream>>>(
            d_ctl, ws.d_q_gate, ws.d_k_raw, ws.d_v_raw, ws.d_idx_k_raw_f32, ws.d_idx_q_raw,
            aw.w_q_norm_f32, aw.w_k_norm_f32, aw.w_idx_q_norm_f32, kRmsNormEps,
            kv_cache.d_k_cache, kv_cache.d_v_cache,
            kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
            kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
            ws.d_q_rot, ws.d_idx_q);
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    // For n_tokens <= 5, at most 2 new 4-token pools can complete in one step.
    k_eng_qsa_update_kpool_dev<<<dim3(2U), dim3(32), 0, stream>>>(
        d_ctl, n_tokens, kv_cache.d_idx_k_raw, kv_cache.d_idx_pos_4d, kv_cache.idx_raw_cap,
        aw.w_idx_k_norm_f32, kRmsNormEps, kv_cache.d_idx_k_pool);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    if (bspec.is_sparse) {
        if (bspec.score_stride > ws.max_pools_padded) {
            return hipErrorInvalidValue;
        }
        const dim3 idx_grid((bspec.score_stride + 7U) / 8U);
        switch (n_tokens) {
            case 1: k_eng_qsa_indexer_score_dev<1><<<idx_grid, dim3(256), 0, stream>>>(
                d_ctl, ws.d_idx_q, kv_cache.d_idx_k_pool, bspec.score_stride, ws.d_idx_scores); break;
            case 2: k_eng_qsa_indexer_score_dev<2><<<idx_grid, dim3(256), 0, stream>>>(
                d_ctl, ws.d_idx_q, kv_cache.d_idx_k_pool, bspec.score_stride, ws.d_idx_scores); break;
            case 3: k_eng_qsa_indexer_score_dev<3><<<idx_grid, dim3(256), 0, stream>>>(
                d_ctl, ws.d_idx_q, kv_cache.d_idx_k_pool, bspec.score_stride, ws.d_idx_scores); break;
            case 4: k_eng_qsa_indexer_score_dev<4><<<idx_grid, dim3(256), 0, stream>>>(
                d_ctl, ws.d_idx_q, kv_cache.d_idx_k_pool, bspec.score_stride, ws.d_idx_scores); break;
            default: k_eng_qsa_indexer_score_dev<5><<<idx_grid, dim3(256), 0, stream>>>(
                d_ctl, ws.d_idx_q, kv_cache.d_idx_k_pool, bspec.score_stride, ws.d_idx_scores); break;
        }
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        k_eng_qsa_topk_512_dev<<<dim3(n_tokens), dim3(256), 0, stream>>>(
            d_ctl, ws.d_idx_scores, bspec.score_stride,
            ws.d_topk_pools, ws.d_vis_cells, ws.d_vis_counts);
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
    }

    return hipSuccess;
}

struct ColdKvGather14Job {
    const uint32_t* u_beg = nullptr;
    std::size_t n_blks = 0;
    std::size_t blk_bytes = 0;
    const uint8_t* src_kv = nullptr;
    uint8_t* dst_kv = nullptr;
    uint32_t blks_per_tile = 16U;
    uint32_t total_tiles = 0;
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_tile{0};
};

void cold_kv_gather14_worker(uint32_t, bool, void* vctx) noexcept {
    auto* j = static_cast<ColdKvGather14Job*>(vctx);
    const std::size_t blk_bytes = j->blk_bytes;
    while (true) {
        const uint32_t tile = j->next_tile.fetch_add(1U, std::memory_order_relaxed);
        if (tile >= j->total_tiles) break;
        const std::size_t b0 = static_cast<std::size_t>(tile) * j->blks_per_tile;
        const std::size_t b1 = std::min(j->n_blks, b0 + j->blks_per_tile);
        for (std::size_t bi = b0; bi < b1; ++bi) {
            const std::size_t src_b = static_cast<std::size_t>(j->u_beg[bi]) * blk_bytes;
            std::memcpy(j->dst_kv + bi * blk_bytes, j->src_kv + src_b, blk_bytes);
        }
    }
}

hipError_t stage_qsa_cold_kv_host_fast(uint32_t n_tokens,
                                       QsaKvCacheView& kv_cache,
                                       QsaDecodeWorkspaceGpu& ws,
                                       const QsaGraphBucketSpec& bspec,
                                       uint32_t host_start_pos,
                                       bool topk_already_in_pinned,
                                       int32_t* h_topk_pinned,
                                       int32_t* h_vis_pinned,
                                       std::size_t safe_bounce_bytes,
                                       CpuThreadPool* pool,
                                       std::vector<uint8_t>* h_stage_scratch,
                                       const fp16_t** out_eff_host_k,
                                       const fp16_t** out_eff_host_v,
                                       hipStream_t stream) noexcept {
    const fp16_t* eff_host_k = kv_cache.d_host_mapped_k;
    const fp16_t* eff_host_v = kv_cache.d_host_mapped_v;
    const uint32_t host_end_pos = host_start_pos + n_tokens;
    const uint32_t host_win_min =
        (host_end_pos > kv_cache.vram_kv_cap) ? (host_end_pos - kv_cache.vram_kv_cap) : 0U;

    if (bspec.is_sparse && host_win_min > 0U && eff_host_k == nullptr &&
        kv_cache.h_k_host_kv != nullptr && kv_cache.h_v_host_kv != nullptr &&
        kv_cache.d_cold_kv_slab != nullptr && kv_cache.cold_kv_slab_bytes >= 16384U) {
        const std::size_t topk_count = static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks;
        const std::size_t vis_count = static_cast<std::size_t>(n_tokens) * kQsaMaxSelectedCells;
        std::array<int32_t, kMaxVerifyTokens * kIndexerTopKBlocks> h_topk_stack{};
        std::array<int32_t, kMaxVerifyTokens * kQsaMaxSelectedCells> h_vis_stack{};
        int32_t* h_topk = (h_topk_pinned != nullptr) ? h_topk_pinned : h_topk_stack.data();
        int32_t* h_vis = (h_vis_pinned != nullptr) ? h_vis_pinned : h_vis_stack.data();

        if (!topk_already_in_pinned) {
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                h_topk, ws.d_topk_pools, topk_count * sizeof(int32_t),
                hipMemcpyDeviceToHost, stream));
            XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
        }

        const std::size_t kCellBytes = kv_cell_bytes(kv_cache.kv_precision);
        const std::size_t kBlkBytes = kIndexerPoolStride * kCellBytes;
        const std::size_t half_slab_off = (kv_cache.cold_kv_slab_bytes / 2ULL) & ~127ULL;
        const uint32_t max_cold_blks = static_cast<uint32_t>(half_slab_off / kBlkBytes);

        // O(T * 512) linear K-way merge over strictly-sorted ascending topk_pools:
        // simultaneously deduplicates cold blocks AND builds remapped h_vis with 0 sort / 0 lower_bound!
        std::array<uint32_t, kMaxVerifyTokens * kIndexerTopKBlocks> uniq_arr{};
        const uint32_t cold_pool_end = (host_win_min + 3U) >> 2U;
        uint32_t ptr[kMaxVerifyTokens]{};
        uint32_t uniq_n = 0U;

        if (n_tokens == 1U) {
            uint32_t i = 0U;
            for (; i < kIndexerTopKBlocks; ++i) {
                const uint32_t p = static_cast<uint32_t>(h_topk[i]);
                if (p >= cold_pool_end) break;
                const uint32_t slot_blk = uniq_n;
                uniq_arr[uniq_n++] = p;
                const uint32_t c0 = p * 4U;
                for (uint32_t r = 0U; r < 4U; ++r) {
                    const uint32_t c = c0 + r;
                    h_vis[i * 4U + r] = (c < host_win_min)
                                            ? -static_cast<int32_t>(slot_blk * 4U + r + 1U)
                                            : static_cast<int32_t>(c);
                }
            }
            ptr[0] = i;
        } else {
            while (true) {
                uint32_t min_p = cold_pool_end;
                for (uint32_t t = 0U; t < n_tokens; ++t) {
                    if (ptr[t] < kIndexerTopKBlocks) {
                        const uint32_t p = static_cast<uint32_t>(h_topk[t * kIndexerTopKBlocks + ptr[t]]);
                        if (p < min_p) min_p = p;
                    }
                }
                if (min_p >= cold_pool_end) break;
                const uint32_t slot_blk = uniq_n;
                uniq_arr[uniq_n++] = min_p;
                const uint32_t c0 = min_p * 4U;
                for (uint32_t t = 0U; t < n_tokens; ++t) {
                    if (ptr[t] < kIndexerTopKBlocks &&
                        static_cast<uint32_t>(h_topk[t * kIndexerTopKBlocks + ptr[t]]) == min_p) {
                        const uint32_t idx = ptr[t]++;
                        int32_t* dst = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells + idx * 4U;
                        for (uint32_t r = 0U; r < 4U; ++r) {
                            const uint32_t c = c0 + r;
                            dst[r] = (c < host_win_min)
                                         ? -static_cast<int32_t>(slot_blk * 4U + r + 1U)
                                         : static_cast<int32_t>(c);
                        }
                    }
                }
            }
        }

        if (uniq_n > 0U) {
            if (uniq_n > max_cold_blks) {
                return hipErrorOutOfMemory;
            }
            const std::size_t n_blks = uniq_n;
            const std::size_t plane_bytes = n_blks * kBlkBytes;
            const std::size_t plane_aligned = align_up(plane_bytes, 128U);
            auto* d_slab_k = static_cast<fp16_t*>(kv_cache.d_cold_kv_slab);
            auto* d_slab_v = reinterpret_cast<fp16_t*>(
                static_cast<uint8_t*>(kv_cache.d_cold_kv_slab) + half_slab_off);
            auto* bounce = static_cast<uint8_t*>(kv_cache.h_bounce_pinned);
            const std::size_t avail_bounce =
                (safe_bounce_bytes > 0U && safe_bounce_bytes <= kv_cache.bounce_bytes)
                    ? safe_bounce_bytes
                    : kv_cache.bounce_bytes;
            const auto* hk_src_b = reinterpret_cast<const uint8_t*>(kv_cache.h_k_host_kv);
            const auto* hv_src_b = reinterpret_cast<const uint8_t*>(kv_cache.h_v_host_kv);

            auto run_gather_plane = [&](const uint8_t* src_kv, uint8_t* dst_kv) {
                if (pool != nullptr && pool->is_running() && n_blks >= 32U) {
                    ColdKvGather14Job job{};
                    job.u_beg = uniq_arr.data();
                    job.n_blks = n_blks;
                    job.blk_bytes = kBlkBytes;
                    job.src_kv = src_kv;
                    job.dst_kv = dst_kv;
                    job.blks_per_tile = 16U;
                    job.total_tiles = static_cast<uint32_t>((n_blks + 15U) / 16U);
                    pool->run_custom_with_caller(&cold_kv_gather14_worker, &job);
                } else {
                    for (std::size_t bi = 0; bi < n_blks; ++bi) {
                        const std::size_t src_b = static_cast<std::size_t>(uniq_arr[bi]) * kBlkBytes;
                        std::memcpy(dst_kv + bi * kBlkBytes, src_kv + src_b, kBlkBytes);
                    }
                }
            };

            // Pipeline: 14-core K gather -> H2D K -> 14-core V gather (overlaps K DMA!) -> H2D V!
            if (bounce != nullptr && avail_bounce >= 2ULL * plane_aligned) {
                uint8_t* bk = bounce;
                uint8_t* bv = bounce + plane_aligned;
                run_gather_plane(hk_src_b, bk);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_k, bk, plane_bytes, hipMemcpyHostToDevice, stream));
                run_gather_plane(hv_src_b, bv);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_v, bv, plane_bytes, hipMemcpyHostToDevice, stream));
            } else if (bounce != nullptr && avail_bounce >= plane_aligned) {
                run_gather_plane(hk_src_b, bounce);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_k, bounce, plane_bytes, hipMemcpyHostToDevice, stream));
                XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
                run_gather_plane(hv_src_b, bounce);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_v, bounce, plane_bytes, hipMemcpyHostToDevice, stream));
            } else if (h_stage_scratch != nullptr) {
                if (h_stage_scratch->size() < 2U * plane_bytes) {
                    h_stage_scratch->resize(2U * plane_bytes);
                }
                uint8_t* sk = h_stage_scratch->data();
                uint8_t* sv = sk + plane_bytes;
                run_gather_plane(hk_src_b, sk);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_k, sk, plane_bytes, hipMemcpyHostToDevice, stream));
                run_gather_plane(hv_src_b, sv);
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    d_slab_v, sv, plane_bytes, hipMemcpyHostToDevice, stream));
            } else {
                std::vector<uint8_t> h_stage_k(plane_bytes);
                std::vector<uint8_t> h_stage_v(plane_bytes);
                run_gather_plane(hk_src_b, h_stage_k.data());
                run_gather_plane(hv_src_b, h_stage_v.data());
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_slab_k, h_stage_k.data(), plane_bytes,
                                                      hipMemcpyHostToDevice, stream));
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(d_slab_v, h_stage_v.data(), plane_bytes,
                                                      hipMemcpyHostToDevice, stream));
                XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
            }

            // Fill remaining hot VRAM cells + tail cells while V DMA transfers over PCIe!
            for (uint32_t t = 0U; t < n_tokens; ++t) {
                int32_t* row = h_vis + static_cast<std::size_t>(t) * kQsaMaxSelectedCells;
                for (uint32_t i = ptr[t]; i < kIndexerTopKBlocks; ++i) {
                    const int32_t c0 = h_topk[t * kIndexerTopKBlocks + i] * 4;
                    row[i * 4U + 0U] = c0;
                    row[i * 4U + 1U] = c0 + 1;
                    row[i * 4U + 2U] = c0 + 2;
                    row[i * 4U + 3U] = c0 + 3;
                }
                const uint32_t pos_t = host_start_pos + t;
                const uint32_t tail_start = ((pos_t + 1U) >> 2U) * 4U;
                const uint32_t tail_cnt = (pos_t + 1U) - tail_start;
                for (uint32_t r = 0U; r < tail_cnt; ++r) {
                    row[kIndexerTopKBlocks * 4U + r] = static_cast<int32_t>(tail_start + r);
                }
            }
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                ws.d_vis_cells, h_vis, vis_count * sizeof(int32_t),
                hipMemcpyHostToDevice, stream));
            if (h_vis_pinned == nullptr) {
                XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream));
            }
            eff_host_k = d_slab_k;
            eff_host_v = d_slab_v;
        }
    }

    *out_eff_host_k = eff_host_k;
    *out_eff_host_v = eff_host_v;
    return hipSuccess;
}

hipError_t launch_qsa_attn_partB_graph_gpu(const float* d_res_hc_in,
                                           uint32_t n_tokens,
                                           const QsaLayerWeightsGpu& lw,
                                           QsaKvCacheView& kv_cache,
                                           QsaDecodeWorkspaceGpu& ws,
                                           const DecodeStepCtlDev* d_ctl,
                                           const QsaGraphBucketSpec& bspec,
                                           const fp16_t* eff_host_k,
                                           const fp16_t* eff_host_v,
                                           float* d_out_res_hc_mid,
                                           hipStream_t stream,
                                           float* d_tmp_x = nullptr,
                                           PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32) noexcept {
    const auto& aw = lw.attn;
    const dim3 flash_grid(bspec.num_splits, kAttnHeadsKV, n_tokens);
    const bool fp32_tile_acc = (pmode != PrefillGemmMode::kDecodeExactFp32);
    if (kv_cache.kv_precision == KvPrecision::kInt8) {
        if (bspec.is_sparse) {
            k_eng_qsa_flash_decode_splitk_dev_q8<true><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot,
                reinterpret_cast<const uint8_t*>(kv_cache.d_k_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_v_cache),
                reinterpret_cast<const uint8_t*>(eff_host_k),
                reinterpret_cast<const uint8_t*>(eff_host_v),
                kv_cache.vram_kv_cap,
                ws.d_vis_cells, ws.d_vis_counts, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        } else {
            k_eng_qsa_flash_decode_splitk_dev_q8<false><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot,
                reinterpret_cast<const uint8_t*>(kv_cache.d_k_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_v_cache),
                reinterpret_cast<const uint8_t*>(kv_cache.d_host_mapped_k),
                reinterpret_cast<const uint8_t*>(kv_cache.d_host_mapped_v),
                kv_cache.vram_kv_cap,
                nullptr, nullptr, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        }
    } else if (bspec.is_sparse) {
        if (fp32_tile_acc) {
            k_eng_qsa_flash_decode_splitk_dev<true, true><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
                eff_host_k, eff_host_v, kv_cache.vram_kv_cap,
                ws.d_vis_cells, ws.d_vis_counts, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        } else {
            k_eng_qsa_flash_decode_splitk_dev<true, false><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
                eff_host_k, eff_host_v, kv_cache.vram_kv_cap,
                ws.d_vis_cells, ws.d_vis_counts, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        }
    } else {
        if (fp32_tile_acc) {
            k_eng_qsa_flash_decode_splitk_dev<false, true><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
                kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
                nullptr, nullptr, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        } else {
            k_eng_qsa_flash_decode_splitk_dev<false, false><<<flash_grid, dim3(256), 0, stream>>>(
                d_ctl, n_tokens, ws.d_q_rot, kv_cache.d_k_cache, kv_cache.d_v_cache,
                kv_cache.d_host_mapped_k, kv_cache.d_host_mapped_v, kv_cache.vram_kv_cap,
                nullptr, nullptr, bspec.num_splits,
                ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o);
        }
    }
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    k_eng_qsa_flash_reduce_gate<<<dim3(kAttnHeadsQ, n_tokens), dim3(256), 0, stream>>>(
        ws.d_flash_part_m, ws.d_flash_part_l, ws.d_flash_part_o,
        ws.d_q_gate, bspec.num_splits, ws.d_attn_gated);
    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

    XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
        aw.w_out_bf16, kHiddenDim, kAttnOutWidth,
        ws.d_attn_gated, n_tokens, d_tmp_x, ws.d_attn_out, pmode, stream));

    return hc_combine_gpu(
        d_res_hc_in, ws.d_attn_out, ws.d_hc_inject, n_tokens, d_out_res_hc_mid, stream);
}

hipError_t launch_qsa_attn_sublayer_graph_gpu(const float* d_res_hc_in,
                                              uint32_t n_tokens,
                                              const QsaLayerWeightsGpu& lw,
                                              QsaKvCacheView& kv_cache,
                                              QsaDecodeWorkspaceGpu& ws,
                                              const DecodeStepCtlDev* d_ctl,
                                              const QsaGraphBucketSpec& bspec,
                                              float* d_out_res_hc_mid,
                                              HcPrecisionMode hc_prec,
                                              hipStream_t stream,
                                              float* d_tmp_x = nullptr,
                                              PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32,
                                              bool stage_cold_host_kv = false,
                                              uint32_t host_start_pos = 0U) noexcept {
    XCAL_HIP_RETURN_IF_ERR(launch_qsa_attn_partA_graph_gpu(
        d_res_hc_in, n_tokens, lw, kv_cache, ws, d_ctl, bspec, hc_prec, stream, d_tmp_x, pmode));
    const fp16_t* eff_k = kv_cache.d_host_mapped_k;
    const fp16_t* eff_v = kv_cache.d_host_mapped_v;
    if (stage_cold_host_kv) {
        XCAL_HIP_RETURN_IF_ERR(stage_qsa_cold_kv_host_fast(
            n_tokens, kv_cache, ws, bspec, host_start_pos,
            false, nullptr, nullptr, 0U, nullptr, nullptr, &eff_k, &eff_v, stream));
    }
    return launch_qsa_attn_partB_graph_gpu(
        d_res_hc_in, n_tokens, lw, kv_cache, ws, d_ctl, bspec, eff_k, eff_v,
        d_out_res_hc_mid, stream, d_tmp_x, pmode);
}

}  // namespace

// ============================================================================
// 5. Engine::Impl — Static Arenas, Weight Views, State & HIP Graph Cache
// ============================================================================

struct LongCtxGraphSet {
    bool ready = false;
    std::array<hipGraphExec_t, kNumBackboneQsaLayers + 1U> segs{};

    void destroy() noexcept {
        for (auto& g : segs) {
            if (g != nullptr) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        ready = false;
    }
};

struct SegmentedGraphSet {
    bool ready = false;
    hipGraphExec_t prolog = nullptr;
    std::array<hipGraphExec_t, kNumBackboneLayers> layers{};
    hipGraphExec_t epilog = nullptr;

    void destroy() noexcept {
        if (prolog != nullptr) {
            (void)hipGraphExecDestroy(prolog);
            prolog = nullptr;
        }
        for (auto& g : layers) {
            if (g != nullptr) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
        if (epilog != nullptr) {
            (void)hipGraphExecDestroy(epilog);
            epilog = nullptr;
        }
        ready = false;
    }
};

// Strictly disjoint 4-slice layout within the single bounded 8 MiB+4 KiB pinned DMA ring
// (`shared_dma_ring_`, zero extra GTT):
//   Slice 0 [lfu_off, cold_kv_off)     : Online LFU SDMA swap (3,342,336 B = kTrunkExpertStrideBytes)
//   Slice 1 [cold_kv_off, d2h_off)     : Decode cold-KV host gather bounce (~3.75 MiB, zero-sync 2-plane)
//   Slice 2 [d2h_off, meta_off)        : d2h_bounced (logits/nextn/result_norm) & batched decode KV mirror (1 MiB)
//   Slice 3 [meta_off, ring_cap)       : 64 KiB meta tail (h_topk_pin / h_vis_pin)
// Exclusive whole-ring phases (dense upload, PrefillPipeline, mirror_host_kv_up_to, encode_image_rgb,
// PrefixCache hydration/capture) MUST flush async LFU replacement and synchronize streams before reuse.
inline constexpr std::size_t kSharedDmaRingMinBytes = 8ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kSharedDmaMetaTailBytes = 65536ULL;
inline constexpr std::size_t kSharedDmaD2hSliceBytes = 1024ULL * 1024ULL;

struct SharedDmaRingLayout {
    std::size_t lfu_off = 0;
    std::size_t lfu_bytes = 0;
    std::size_t cold_kv_off = 0;
    std::size_t cold_kv_bytes = 0;
    std::size_t d2h_off = 0;
    std::size_t d2h_bytes = 0;
    std::size_t meta_off = 0;
    std::size_t meta_bytes = 0;
    bool valid = false;
};

constexpr SharedDmaRingLayout compute_shared_dma_ring_layout(std::size_t ring_cap) noexcept {
    SharedDmaRingLayout l{};
    constexpr std::size_t kMinColdKvBounceBytes = 2ULL * 1024ULL * 1024ULL;
    if (ring_cap < kTrunkExpertStrideBytes + kMinColdKvBounceBytes +
                       kSharedDmaD2hSliceBytes + kSharedDmaMetaTailBytes) {
        return l;
    }
    l.lfu_off = 0ULL;
    l.lfu_bytes = kTrunkExpertStrideBytes;
    l.meta_bytes = kSharedDmaMetaTailBytes;
    l.meta_off = ring_cap - l.meta_bytes;
    l.d2h_bytes = kSharedDmaD2hSliceBytes;
    l.d2h_off = l.meta_off - l.d2h_bytes;
    l.cold_kv_off = l.lfu_off + l.lfu_bytes;
    l.cold_kv_bytes = l.d2h_off - l.cold_kv_off;
    l.valid = (l.lfu_off + l.lfu_bytes <= l.cold_kv_off) &&
              (l.cold_kv_off + l.cold_kv_bytes <= l.d2h_off) &&
              (l.d2h_off + l.d2h_bytes <= l.meta_off) &&
              (l.meta_off + l.meta_bytes <= ring_cap);
    return l;
}

static_assert(compute_shared_dma_ring_layout(kSharedDmaRingMinBytes + 4096ULL).valid,
              "shared_dma_ring_ must fit 4 strictly disjoint slices");
static_assert(compute_shared_dma_ring_layout(kSharedDmaRingMinBytes + 4096ULL).cold_kv_bytes >=
                  3800000ULL,
              "Decode cold-KV bounce slice must retain >= 3.6 MiB for zero-sync 2-plane gather");
static_assert(compute_shared_dma_ring_layout(kSharedDmaRingMinBytes + 4096ULL).d2h_bytes >=
                  static_cast<std::size_t>(kVocabSize) * sizeof(float),
              "D2H slice must hold >= 1 full token of FP32 logits without splitting");

struct Engine::Impl {
    EngineConfig cfg_{};
    SchedMode active_mode_ = SchedMode::kZeroSyncGraph;
    SchedMode default_fastest_mode_ = SchedMode::kZeroSyncGraph;
    bool online_lfu_ = true;
    bool initialized_ = false;

    PackLoader pack_;
    Tokenizer tokenizer_;
    CpuThreadPool cpu_pool_;
    TrunkExpertArena trunk_arena_;
    std::vector<uint8_t> h_cold_kv_stage_scratch_;
    HostEmbdPle host_embd_;
    VnniMoEWorkspace cpu_moe_ws_;
    StateManager state_mgr_;
    ExpertCache expert_cache_;
    AsymmetricDoorbellPool doorbells_;

    hipStream_t stream_compute_ = nullptr;
    hipStream_t stream_capture_ = nullptr;

    // Static VRAM & Pinned/ReBAR Arenas (zero dynamic hipMalloc during inference!)
    VramArena dense_vram_;
    VramArena sidecar_state_vram_;
    VramArena workspace_vram_;
    VramArena rebar_io_vram_;
    PinnedHostArena io_pinned_fb_;
    bool use_rebar_io_ = false;
    PinnedHostArena pinned_io_;
    // Single bounded pinned DMA ring shared by dense upload, ExpertCache, PrefillMoeStreamer,
    // PrefillPipeline IO bounce, QSA host-KV bounce, and M7.1 PrefixCache (GTT < 64 MiB!).
    PinnedHostArena shared_dma_ring_;

    // M6.2 Chunked PrefillPipeline & compact GDN/PLE state bridge VRAM (66.1 MiB)
    VramArena prefill_state_vram_;
    PrefillPipeline prefill_pipeline_;
    PrefillEngineViews prefill_views_{};
    PrefillTimingBreakdown last_prefill_timing_{};
    std::array<float*, kNumGdnLayers> prefill_gdn_s_rb1_{};
    std::array<float*, kNumGdnLayers> prefill_gdn_conv_ring6_{};
    float* prefill_ple_conv_ring16_ = nullptr;
    bool prefill_rb1_valid_ = false;
    VisionEncoder vision_encoder_;
    int32_t rope_pos_delta_ = 0;
    bool session_has_vision_ = false;
    const float* last_prefill_h_nextn_dev_ = nullptr;
    uint32_t host_kv_synced_len_ = 0;
    uint32_t mtp_host_kv_synced_len_ = 0;

    bool mirror_host_kv_up_to(uint32_t target_pos, bool include_mtp) noexcept {
        if (!state_mgr_.has_host_kv_backing()) {
            return true;
        }
        state_mgr_.flush_host_kv_backfill();
        host_kv_synced_len_ = std::max(host_kv_synced_len_, state_mgr_.host_kv_synced_len());
        mtp_host_kv_synced_len_ = std::max(mtp_host_kv_synced_len_, state_mgr_.host_kv_mtp_synced_len());
        const uint32_t total_qsa = state_mgr_.num_qsa_layers();
        const uint32_t backbone_qsa = std::min<uint32_t>(kNumBackboneQsaLayers, total_qsa);
        const uint32_t win = state_mgr_.vram_kv_window();

        const bool bb_need = (target_pos > host_kv_synced_len_);
        const uint32_t bb_min_vram = (target_pos > win) ? (target_pos - win) : 0U;
        const uint32_t bb_from = std::max(host_kv_synced_len_, bb_min_vram);
        const bool bb_copy = bb_need && (bb_from < target_pos);
        if (bb_need && !bb_copy) {
            host_kv_synced_len_ = target_pos;
        }

        const uint32_t mtp_target = std::min(target_pos, state_mgr_.mtp_kv_len());
        const bool mtp_need =
            include_mtp && (total_qsa > kNumBackboneQsaLayers) && (mtp_target > mtp_host_kv_synced_len_);
        const uint32_t mtp_min_vram = (mtp_target > win) ? (mtp_target - win) : 0U;
        const uint32_t mtp_from = std::max(mtp_host_kv_synced_len_, mtp_min_vram);
        const bool mtp_copy = mtp_need && (mtp_from < mtp_target);
        if (mtp_need && !mtp_copy) {
            mtp_host_kv_synced_len_ = mtp_target;
        }

        if (!bb_copy && !mtp_copy) {
            state_mgr_.mark_host_kv_synced(host_kv_synced_len_, mtp_host_kv_synced_len_);
            return true;
        }

        // Exclusive whole-ring barrier: flush any in-flight LFU SDMA using Slice 0 before borrowing shared_dma_ring_.
        (void)expert_cache_.flush_async_replacement();

        struct MirrorEvents {
            hipEvent_t events[2]{};
            ~MirrorEvents() {
                for (hipEvent_t event : events) {
                    if (event != nullptr) (void)hipEventDestroy(event);
                }
            }
        } dma;
        for (auto& event : dma.events) {
            if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) {
                return false;
            }
        }
        auto mirror_layer = [&](uint32_t q, uint32_t from_pos, uint32_t end_pos) -> bool {
            QsaKvCacheGpu kv{};
            kv.kv_precision = state_mgr_.kv_precision();
            kv.d_k_f16 = state_mgr_.qsa_vram_k_by_slot(q, 0);
            kv.d_v_f16 = state_mgr_.qsa_vram_v_by_slot(q, 0);
            kv.h_k_host_kv = state_mgr_.host_kv_k_by_slot(q, 0);
            kv.h_v_host_kv = state_mgr_.host_kv_v_by_slot(q, 0);
            kv.vram_ring_capacity = win;
            kv.h_spill_bounce_pinned = static_cast<uint8_t*>(shared_dma_ring_.host_base());
            kv.spill_bounce_bytes = shared_dma_ring_.capacity();
            if (qsa_mirror_host_kv_range_gpu(kv, from_pos, end_pos - from_pos,
                                             stream_compute_, dma.events, &cpu_pool_) != hipSuccess) {
                (void)hipStreamSynchronize(stream_compute_);
                return false;
            }
            return true;
        };
        if (bb_copy) {
            for (uint32_t q = 0; q < backbone_qsa; ++q) {
                if (!mirror_layer(q, bb_from, target_pos)) {
                    return false;
                }
            }
            host_kv_synced_len_ = target_pos;
        }
        if (mtp_copy) {
            for (uint32_t q = kNumBackboneQsaLayers; q < total_qsa; ++q) {
                if (!mirror_layer(q, mtp_from, mtp_target)) {
                    return false;
                }
            }
            mtp_host_kv_synced_len_ = mtp_target;
        }
        state_mgr_.mark_host_kv_synced(host_kv_synced_len_, mtp_host_kv_synced_len_);
        return true;
    }

    bool bounced_d2h(void* h_dst, const void* d_src, std::size_t bytes) noexcept {
        if (bytes == 0U) return true;
        auto* dst = static_cast<uint8_t*>(h_dst);
        const auto* src = static_cast<const uint8_t*>(d_src);
        uint8_t* bounce = static_cast<uint8_t*>(shared_dma_ring_.host_base());
        const std::size_t chunk_cap =
            (bounce != nullptr && shared_dma_ring_.capacity() > 0U)
                ? std::min<std::size_t>(shared_dma_ring_.capacity(), 4ULL * 1024ULL * 1024ULL)
                : 0U;
        if (chunk_cap == 0U) {
            return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream_compute_) == hipSuccess &&
                   hipStreamSynchronize(stream_compute_) == hipSuccess;
        }
        std::size_t off = 0U;
        while (off < bytes) {
            const std::size_t n = std::min<std::size_t>(bytes - off, chunk_cap);
            if (hipMemcpyAsync(bounce, src + off, n, hipMemcpyDeviceToHost, stream_compute_) != hipSuccess ||
                hipStreamSynchronize(stream_compute_) != hipSuccess) {
                return false;
            }
            std::memcpy(dst + off, bounce, n);
            off += n;
        }
        return true;
    }

    bool bounced_h2d(void* d_dst, const void* h_src, std::size_t bytes) noexcept {
        if (bytes == 0U) return true;
        auto* dst = static_cast<uint8_t*>(d_dst);
        const auto* src = static_cast<const uint8_t*>(h_src);
        uint8_t* bounce = static_cast<uint8_t*>(shared_dma_ring_.host_base());
        const std::size_t chunk_cap =
            (bounce != nullptr && shared_dma_ring_.capacity() > 0U)
                ? std::min<std::size_t>(shared_dma_ring_.capacity(), 4ULL * 1024ULL * 1024ULL)
                : 0U;
        if (chunk_cap == 0U) {
            return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream_compute_) == hipSuccess &&
                   hipStreamSynchronize(stream_compute_) == hipSuccess;
        }
        std::size_t off = 0U;
        while (off < bytes) {
            const std::size_t n = std::min<std::size_t>(bytes - off, chunk_cap);
            std::memcpy(bounce, src + off, n);
            if (hipMemcpyAsync(dst + off, bounce, n, hipMemcpyHostToDevice, stream_compute_) != hipSuccess ||
                hipStreamSynchronize(stream_compute_) != hipSuccess) {
                return false;
            }
            off += n;
        }
        return true;
    }
    uint32_t streamer_alias_slots_ = 0;
    uint32_t streamer_alias_start_slot_ = 0;
    uint32_t prefill_alias_start_slot_ = 0;
    uint32_t prefill_cold_alias_start_slot_ = 0;
    void* d_decode_cold_kv_slab_ = nullptr;
    std::size_t decode_cold_kv_slab_bytes_ = 0;
    bool in_prefill_session_ = false;
    bool prefill_session_need_cold_kv_ = false;
    uint32_t active_evict_start_slot_ = 0xffffffffU;
    bool prefill_session_has_counts_ = false;
    std::array<uint32_t, kNumBackboneLayers * kNumExperts> prefill_session_expert_counts_{};

    uint8_t* d_dense_base_ = nullptr;

    // Resolved GPU dense weight views across 40 trunk layers + Final HC + LM Head
    std::array<GdnFullLayerWeightsGpu, kNumGdnLayers> gdn_weights_{};
    std::array<QsaLayerWeightsGpu, kNumBackboneQsaLayers> qsa_weights_{};
    HcMixWeightsGpu output_hc_w_{};
    Q8_0SView output_lm_head_w_{};
    const uint32_t* d_draft_vocab_65k_ = nullptr;

    // Host array of device Q8_0SViews per ExpertCache slot (used by M3.1 kSync path)
    std::vector<Q8_0SView> h_slot_gate_up_views_;
    std::vector<Q8_0SView> h_slot_down_views_;

    // Per-layer recurrent / conv / KV / indexer views bound to StateManager + sidecar VRAM
    std::array<GdnLayerStateGpu, kNumGdnLayers> gdn_states_{};
    PleConvStateGpu ple_state_{};
    std::array<QsaKvCacheView, kNumTotalQsaLayers> qsa_kv_views_{};

    // Shared GPU decode workspaces (T <= kMaxVerifyTokens = 5)
    GdnDecodeWorkspaceGpu gdn_ws_{};
    QsaDecodeWorkspaceGpu qsa_ws_{};

    float* d_res_ping_[2]{nullptr, nullptr};  // [5, 8192] ping-pong (d_res_ping_[0] == d_h_nextn!)
    float* d_tok_embd_dev_ = nullptr;         // [5, 2048] fallback device tok_embd (kSync)
    float* d_ple_embd_dev_ = nullptr;         // [5, 2048] device ple_embd
    float* d_result_norm_ = nullptr;          // [5, 2048] post-output-HC `result_norm`
    float* d_logits_ = nullptr;               // [5, 248320] full-vocab FP32 `result_output`

    // Indirect GPU hot-expert SwiGLU scratch (< 1 MiB total)
    float* d_hot_gu_ = nullptr;               // [40, 5, 1024]
    int8_t* d_hot_h_qs_ = nullptr;            // [40, 5, 512]
    float* d_hot_h_d_ = nullptr;              // [40, 5, 16]
    MoeRoutePartition* d_layer_parts_ = nullptr;  // [40] in fast MALL-cached VRAM

    // GPU argmax reduction scratch & prefill BF16/FP16 rounding scratch
    float* d_argmax_part_val_ = nullptr;      // [5, 256]
    int32_t* d_argmax_part_idx_ = nullptr;    // [5, 256]
    float* d_prefill_round_tmp_ = nullptr;    // [5, 8192]
    rocblas_handle rb_handle_ = nullptr;
    bf16_t* d_rb_x16_ = nullptr;              // [5, 16384]
    bf16_t* d_rb_y16_ = nullptr;              // [5, 16384]
    bf16_t* d_sh_wg_ = nullptr;               // [512, 2048]
    bf16_t* d_sh_wu_ = nullptr;               // [512, 2048]

    // ReBAR host-visible VRAM control & input boxes (CPU 0 MOVDIR64B -> GPU fast VRAM read)
    DecodeStepCtlDev* h_rebar_step_ctl_ = nullptr;
    DecodeStepCtlDev* d_rebar_step_ctl_ = nullptr;
    float* h_rebar_tok_embd_ = nullptr;
    float* d_rebar_tok_embd_ = nullptr;
    CpuReplyBox* h_rebar_ple_box_ = nullptr;
    CpuReplyBox* d_rebar_ple_box_ = nullptr;

    // Mapped pinned host buffers (kSync MoeRoutePartition, online LFU topk_ids, greedy tokens)
    MoeRoutePartition* h_sync_part_ = nullptr;
    MoeRoutePartition* d_sync_part_ = nullptr;
    int32_t* h_pinned_topk_ids_ = nullptr;    // [40, 5 * 8]
    int32_t* d_pinned_topk_ids_ = nullptr;
    int32_t* h_pinned_greedy_toks_ = nullptr; // [8]
    int32_t* d_pinned_greedy_toks_ = nullptr;
    float* h_pinned_tok_staging_ = nullptr;   // [5, 2048]
    float* h_pinned_ple_staging_ = nullptr;   // [5, 2048]

    XCAL_CACHELINE_ALIGN std::array<float, kMaxVerifyTokens * kHiddenDim> h_cpu_out_64b_{};

    // Cached HIP Graph executables: indexed by [qsa_bucket][T - 1] for T in {1, 2, 3, 4}
    std::array<std::array<hipGraphExec_t, kMaxVerifyTokens>, kMaxQsaBuckets> full_graphs_{};
    std::array<std::array<SegmentedGraphSet, kMaxVerifyTokens>, kMaxQsaBuckets> seg_graphs_{};
    std::array<std::array<LongCtxGraphSet, kMaxVerifyTokens>, kMaxQsaBuckets> long_ctx_graphs_{};

    EngineTelemetry telemetry_{};

    ~Impl() { release(); }

    void destroy_full_graphs() noexcept {
        for (auto& row : full_graphs_) {
            for (auto& g : row) {
                if (g != nullptr) {
                    (void)hipGraphExecDestroy(g);
                    g = nullptr;
                }
            }
        }
    }

    void destroy_seg_graphs() noexcept {
        for (auto& row : seg_graphs_) {
            for (auto& sg : row) {
                sg.destroy();
            }
        }
    }

    void destroy_long_ctx_graphs() noexcept {
        for (auto& row : long_ctx_graphs_) {
            for (auto& lg : row) {
                lg.destroy();
            }
        }
    }

    void destroy_all_graphs() noexcept {
        destroy_full_graphs();
        destroy_seg_graphs();
        destroy_long_ctx_graphs();
    }

    void release() noexcept {
        if (stream_compute_ != nullptr) {
            (void)hipStreamSynchronize(stream_compute_);
        }
        destroy_all_graphs();
        vision_encoder_.release();
        rope_pos_delta_ = 0;
        session_has_vision_ = false;
        g_eng_rb_ctx = EngRocblasCtx{};
        if (rb_handle_ != nullptr) {
            (void)rocblas_destroy_handle(rb_handle_);
            rb_handle_ = nullptr;
        }
        d_rb_x16_ = nullptr;
        d_rb_y16_ = nullptr;
        d_sh_wg_ = nullptr;
        d_sh_wu_ = nullptr;
        if (stream_capture_ != nullptr) {
            (void)hipStreamDestroy(stream_capture_);
            stream_capture_ = nullptr;
        }
        if (stream_compute_ != nullptr) {
            (void)hipStreamDestroy(stream_compute_);
            stream_compute_ = nullptr;
        }

        prefill_pipeline_.release();
        prefill_state_vram_.release();
        prefill_gdn_s_rb1_.fill(nullptr);
        prefill_gdn_conv_ring6_.fill(nullptr);
        prefill_ple_conv_ring16_ = nullptr;
        prefill_rb1_valid_ = false;
        rope_pos_delta_ = 0;
        session_has_vision_ = false;
        host_kv_synced_len_ = 0U;
        mtp_host_kv_synced_len_ = 0U;
        last_prefill_h_nextn_dev_ = nullptr;
        d_decode_cold_kv_slab_ = nullptr;
        decode_cold_kv_slab_bytes_ = 0U;
        streamer_alias_slots_ = 0U;
        prefill_alias_start_slot_ = 0U;
        prefill_cold_alias_start_slot_ = 0U;
        in_prefill_session_ = false;
        prefill_session_need_cold_kv_ = false;
        prefill_session_has_counts_ = false;
        prefill_session_expert_counts_.fill(0U);
        active_evict_start_slot_ = 0xffffffffU;
        prefill_views_ = PrefillEngineViews{};
        last_prefill_timing_ = PrefillTimingBreakdown{};

        doorbells_.release();
        expert_cache_.release();
        state_mgr_.release();
        pinned_io_.release();
        io_pinned_fb_.release();
        shared_dma_ring_.release();
        rebar_io_vram_.release();
        use_rebar_io_ = false;
        workspace_vram_.release();
        sidecar_state_vram_.release();
        dense_vram_.release();
        trunk_arena_.release();
        cpu_pool_.stop();
        pack_.close();

        d_dense_base_ = nullptr;
        d_draft_vocab_65k_ = nullptr;
        h_slot_gate_up_views_.clear();
        h_slot_down_views_.clear();
        initialized_ = false;
    }

    const void* dense_dev_ptr(const PackTensorDesc& td) const noexcept {
        if (d_dense_base_ == nullptr ||
            static_cast<PackFileKind>(td.file_kind) != PackFileKind::kDenseGpu) {
            return nullptr;
        }
        return d_dense_base_ + td.data_offset;
    }

    Q8_0SView dense_dev_q8(const PackTensorDesc& td) const noexcept {
        Q8_0SView v{};
        if (d_dense_base_ == nullptr ||
            static_cast<PackFileKind>(td.file_kind) != PackFileKind::kDenseGpu ||
            static_cast<DType>(td.dtype) != DType::kQ8_0S) {
            return v;
        }
        v.qs_plane = reinterpret_cast<const int8_t*>(d_dense_base_ + td.data_offset);
        v.d_plane = reinterpret_cast<const fp16_t*>(d_dense_base_ + td.scale_offset);
        v.w_sum_plane = nullptr;
        v.cols = static_cast<uint32_t>(td.ne[0]);
        v.rows = static_cast<uint32_t>(td.ne[1] * td.ne[2] * td.ne[3]);
        return v;
    }

    bool bind_all_dense_weights(bf16_t* d_ple_vk_fused, std::string* err_out) {
        auto req_td = [&](const std::string& name) -> const PackTensorDesc* {
            const PackTensorDesc* td = pack_.find_tensor(name);
            if (td == nullptr ||
                static_cast<PackFileKind>(td->file_kind) != PackFileKind::kDenseGpu) {
                set_err(err_out, "Missing dense_gpu tensor: " + name);
                return nullptr;
            }
            return td;
        };

        auto bind_hc = [&](const std::string& prefix,
                           bool has_inject,
                           HcMixWeightsGpu* out_hc) -> bool {
            const auto* td_norm = req_td(prefix + "_norm.weight");
            const auto* td_down = req_td(prefix + (has_inject ? "_down_inject.weight" : "_down.weight"));
            const auto* td_up = req_td(prefix + "_up.weight");
            if (!td_norm || !td_down || !td_up) return false;

            out_hc->w_norm_f32 = static_cast<const float*>(dense_dev_ptr(*td_norm));
            out_hc->has_inject = has_inject;
            if (static_cast<DType>(td_down->dtype) == DType::kBF16) {
                out_hc->down_is_bf16 = true;
                out_hc->w_down_inject_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*td_down));
            } else {
                out_hc->down_is_bf16 = false;
                out_hc->w_down_inject_q8 = dense_dev_q8(*td_down);
            }
            if (static_cast<DType>(td_up->dtype) == DType::kQ8_0S) {
                out_hc->up_is_q8 = true;
                out_hc->w_up_q8 = dense_dev_q8(*td_up);
            } else {
                out_hc->up_is_q8 = false;
                out_hc->w_up_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*td_up));
            }
            return true;
        };

        for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            if (is_gdn_layer(il)) {
                const uint32_t gs = static_cast<uint32_t>(gdn_slot_for_layer(il));
                auto& lw = gdn_weights_[gs];
                lw = GdnFullLayerWeightsGpu{};
                lw.layer_idx = il;
                lw.has_ple = has_ple_inject(il);

                if (lw.has_ple) {
                    const auto* tv = req_td(pfx + "ple_value.weight");
                    const auto* tk = req_td(pfx + "ple_key.weight");
                    const auto* tnk = req_td(pfx + "ple_norm_key.weight");
                    const auto* tnq = req_td(pfx + "ple_norm_query.weight");
                    const auto* tnc = req_td(pfx + "ple_norm_conv.weight");
                    const auto* tcv = req_td(pfx + "ple_conv1d.weight");
                    if (!tv || !tk || !tnk || !tnq || !tnc || !tcv) return false;

                    lw.ple.w_ple_value_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tv));
                    lw.ple.w_ple_key_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tk));
                    lw.ple.w_norm_key_f32 = static_cast<const float*>(dense_dev_ptr(*tnk));
                    lw.ple.w_norm_query_f32 = static_cast<const float*>(dense_dev_ptr(*tnq));
                    lw.ple.w_norm_conv_f32 = static_cast<const float*>(dense_dev_ptr(*tnc));
                    lw.ple.w_conv1d_f32 = static_cast<const float*>(dense_dev_ptr(*tcv));
                    if (d_ple_vk_fused != nullptr) {
                        const std::size_t val_b = static_cast<std::size_t>(kHiddenDim) * kHiddenDim * sizeof(bf16_t);
                        const std::size_t key_b = static_cast<std::size_t>(kHcTotalWidth) * kHiddenDim * sizeof(bf16_t);
                        if (hipMemcpy(d_ple_vk_fused, lw.ple.w_ple_value_bf16, val_b, hipMemcpyDeviceToDevice) != hipSuccess ||
                            hipMemcpy(reinterpret_cast<uint8_t*>(d_ple_vk_fused) + val_b, lw.ple.w_ple_key_bf16, key_b, hipMemcpyDeviceToDevice) != hipSuccess) {
                            return set_err(err_out, "Failed to build fused blk.1 PLE VK matrix");
                        }
                        lw.ple.w_ple_vk_fused_bf16 = d_ple_vk_fused;
                    }
                }

                if (!bind_hc(pfx + "hc_attn", true, &lw.hc_attn) ||
                    !bind_hc(pfx + "hc_ffn", true, &lw.ffn.hc_ffn)) {
                    return false;
                }

                const auto* tqkv = req_td(pfx + "attn_qkv_gate.weight");
                const auto* tba = req_td(pfx + "ssm_beta_alpha.weight");
                const auto* tdt = req_td(pfx + "ssm_dt.bias");
                const auto* tsa = req_td(pfx + "ssm_a");
                const auto* tsc = req_td(pfx + "ssm_conv1d.weight");
                const auto* tsn = req_td(pfx + "ssm_norm.weight");
                const auto* tso = req_td(pfx + "ssm_out.weight");
                if (!tqkv || !tba || !tdt || !tsa || !tsc || !tsn || !tso) return false;

                lw.gdn.w_qkv_gate_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tqkv));
                lw.gdn.w_ssm_beta_alpha_q8 = dense_dev_q8(*tba);
                lw.gdn.w_ssm_dt_bias_f32 = static_cast<const float*>(dense_dev_ptr(*tdt));
                lw.gdn.w_ssm_a_f32 = static_cast<const float*>(dense_dev_ptr(*tsa));
                lw.gdn.w_ssm_conv1d_f32 = static_cast<const float*>(dense_dev_ptr(*tsc));
                lw.gdn.w_ssm_norm_f32 = static_cast<const float*>(dense_dev_ptr(*tsn));
                if (static_cast<DType>(tso->dtype) == DType::kQ8_0S) {
                    lw.gdn.ssm_out_is_q8 = true;
                    lw.gdn.w_ssm_out_q8 = dense_dev_q8(*tso);
                } else {
                    lw.gdn.ssm_out_is_q8 = false;
                    lw.gdn.w_ssm_out_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tso));
                }

                const auto* tgi = req_td(pfx + "ffn_gate_inp.weight");
                const auto* tsgi = req_td(pfx + "ffn_gate_inp_shexp.weight");
                const auto* tsgu = req_td(pfx + "ffn_gate_up_shexp.weight");
                const auto* tsdn = req_td(pfx + "ffn_down_shexp.weight");
                if (!tgi || !tsgi || !tsgu || !tsdn) return false;

                lw.ffn.w_gate_inp_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tgi));
                lw.ffn.w_shexp_gate_inp_f32 = static_cast<const float*>(dense_dev_ptr(*tsgi));
                lw.ffn.w_shexp_gate_up_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tsgu));
                lw.ffn.w_shexp_down_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tsdn));
                lw.ffn.d_vram_slot_map = expert_cache_.device_layer_slot_map(il);
                lw.ffn.h_hot_gate_up = h_slot_gate_up_views_.data();
                lw.ffn.h_hot_down = h_slot_down_views_.data();
            } else {
                const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(il));
                auto& qw = qsa_weights_[qs];
                qw = QsaLayerWeightsGpu{};
                qw.layer_idx = il;
                if (!bind_hc(pfx + "hc_attn", true, &qw.hc_attn) ||
                    !bind_hc(pfx + "hc_ffn", true, &qw.hc_ffn)) {
                    return false;
                }
                const auto* tq = req_td(pfx + "attn_q.weight");
                const auto* tk = req_td(pfx + "attn_k.weight");
                const auto* tv = req_td(pfx + "attn_v.weight");
                const auto* to = req_td(pfx + "attn_output.weight");
                const auto* tqn = req_td(pfx + "attn_q_norm.weight");
                const auto* tkn = req_td(pfx + "attn_k_norm.weight");
                const auto* tiq = req_td(pfx + "indexer.q_proj.weight");
                const auto* tik = req_td(pfx + "indexer.k_proj.weight");
                const auto* tiqn = req_td(pfx + "indexer.q_norm.weight");
                const auto* tikn = req_td(pfx + "indexer.k_norm.weight");
                const auto* tgi = req_td(pfx + "ffn_gate_inp.weight");
                const auto* tsgi = req_td(pfx + "ffn_gate_inp_shexp.weight");
                const auto* tsgu = req_td(pfx + "ffn_gate_up_shexp.weight");
                const auto* tsdn = req_td(pfx + "ffn_down_shexp.weight");
                if (!tq || !tk || !tv || !to || !tqn || !tkn || !tiq || !tik || !tiqn || !tikn ||
                    !tgi || !tsgi || !tsgu || !tsdn) {
                    return false;
                }

                qw.attn.w_q_gate_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tq));
                qw.attn.w_k_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tk));
                qw.attn.w_v_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tv));
                qw.attn.w_out_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*to));
                qw.attn.w_q_norm_f32 = static_cast<const float*>(dense_dev_ptr(*tqn));
                qw.attn.w_k_norm_f32 = static_cast<const float*>(dense_dev_ptr(*tkn));
                qw.attn.w_idx_q_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tiq));
                qw.attn.w_idx_k_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tik));
                qw.attn.w_idx_q_norm_f32 = static_cast<const float*>(dense_dev_ptr(*tiqn));
                qw.attn.w_idx_k_norm_f32 = static_cast<const float*>(dense_dev_ptr(*tikn));

                qw.w_ffn_gate_inp_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tgi));
                qw.w_shexp_gate_inp_f32 = static_cast<const float*>(dense_dev_ptr(*tsgi));
                qw.w_shexp_gate_up_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tsgu));
                qw.w_shexp_down_bf16 = static_cast<const bf16_t*>(dense_dev_ptr(*tsdn));
            }
        }

        if (!bind_hc("output_hc", false, &output_hc_w_)) {
            return false;
        }
        const auto* tout = req_td("output.weight");
        if (!tout) return false;
        output_lm_head_w_ = dense_dev_q8(*tout);
        d_draft_vocab_65k_ = reinterpret_cast<const uint32_t*>(
            d_dense_base_ + pack_.header().dense_draft_vocab_offset);
        return true;
    }

    // Emits 1 layer's complete Zero-Sync GPU node sequence onto `stream` (100% Graph-capturable!)
    hipError_t emit_zerosync_layer_gpu(uint32_t il,
                                       const float* d_res_in,
                                       uint32_t n_tokens,
                                       const QsaGraphBucketSpec& bspec,
                                       float* d_res_out,
                                       HcPrecisionMode hc_prec,
                                       bool use_rebar_async_ple,
                                       hipStream_t stream,
                                       PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32) noexcept {
        const uint8_t* d_slots_base =
            static_cast<const uint8_t*>(expert_cache_.slot_raw_device_ptr(0));
        MoeRoutePartition* d_part = &d_layer_parts_[il];
        int32_t* d_tk_out =
            d_pinned_topk_ids_ + static_cast<std::size_t>(il) * (kMaxVerifyTokens * kNumExpertsUsed);

        if (is_gdn_layer(il)) {
            const uint32_t gs = static_cast<uint32_t>(gdn_slot_for_layer(il));
            const auto& lw = gdn_weights_[gs];
            auto& gst = gdn_states_[gs];

            const float* d_attn_in = d_res_in;
            if (lw.has_ple) {
                if (use_rebar_async_ple) {
                    k_ple_wait_rebar_box<<<dim3(1), dim3(256), 0, stream>>>(
                        doorbells_.device_step_base_seq(), n_tokens,
                        d_rebar_ple_box_, doorbells_.device_bell(il),
                        doorbells_.device_abort_flag(), d_ple_embd_dev_);
                    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
                }
                XCAL_HIP_RETURN_IF_ERR(eng_ple_inject_l1_gpu(
                    d_res_in, d_ple_embd_dev_, n_tokens, lw.ple, ple_state_, gdn_ws_.ple_ws,
                    d_prefill_round_tmp_, gdn_ws_.d_res_tmp,
                    &d_rebar_step_ctl_->ple_ctl, pmode, stream));
                d_attn_in = gdn_ws_.d_res_tmp;
            }

            XCAL_HIP_RETURN_IF_ERR(eng_gdn_attn_sublayer_gpu(
                d_attn_in, n_tokens, lw.hc_attn, lw.gdn, gst, gdn_ws_,
                d_prefill_round_tmp_, gdn_ws_.d_res_tmp, hc_prec,
                &d_rebar_step_ctl_->gdn_ctl, pmode, stream));

            const auto& ffn = lw.ffn;
            XCAL_HIP_RETURN_IF_ERR(eng_hc_mix_gpu(
                gdn_ws_.d_res_tmp, n_tokens, ffn.hc_ffn, gdn_ws_.hc_ws,
                gdn_ws_.d_mixed, gdn_ws_.d_inject, hc_prec, pmode, stream, d_prefill_round_tmp_));

            XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
                ffn.w_gate_inp_bf16, kNumExperts, kHiddenDim,
                gdn_ws_.d_mixed, n_tokens, d_prefill_round_tmp_, gdn_ws_.d_logits, pmode, stream));

            // Fused Route + Partition + Coalesced float4 PCIe Act Copy + System Doorbell!
            XCAL_HIP_RETURN_IF_ERR(eng_moe_route_part_and_doorbell_gpu(
                gdn_ws_.d_logits, n_tokens, expert_cache_.device_layer_slot_map(il),
                d_tk_out, gdn_ws_.d_topk_w, d_part,
                doorbells_.device_step_base_seq(), il, gdn_ws_.d_mixed,
                doorbells_.device_bell(il), doorbells_.device_act(il), pmode, stream));

            // Concurrent GPU work: BF16 Shared Expert + All VRAM Hot Experts!
            XCAL_HIP_RETURN_IF_ERR(eng_shexp_bf16_gpu(
                ffn.w_shexp_gate_up_bf16, ffn.w_shexp_down_bf16, ffn.w_shexp_gate_inp_f32,
                gdn_ws_.d_mixed, n_tokens, d_prefill_round_tmp_,
                gdn_ws_.d_gu_tmp, gdn_ws_.d_h_f32, gdn_ws_.d_shexp_gated, pmode, stream));

            XCAL_HIP_RETURN_IF_ERR(launch_indirect_hot_moe_gpu(
                d_slots_base, d_part, gdn_ws_.d_mixed, n_tokens,
                gdn_ws_.d_x_qs, gdn_ws_.d_x_d,
                d_hot_gu_, d_hot_h_qs_, d_hot_h_d_, gdn_ws_.d_gpu_moe, stream,
                pmode_moe_q8_f32d(pmode)));

            // Fast-path bypasses CPU wait when num_cpu_experts == 0!
            k_doorbell_wait_cpu_reply<<<dim3(1), dim3(256), 0, stream>>>(
                doorbells_.device_step_base_seq(), il, n_tokens, d_part,
                doorbells_.device_reply(il), doorbells_.device_bell(il),
                gdn_ws_.d_cpu_moe, doorbells_.device_abort_flag());
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

            return moe_merge_gpu(
                gdn_ws_.d_gpu_moe, gdn_ws_.d_cpu_moe, gdn_ws_.d_shexp_gated,
                n_tokens, kHiddenDim, gdn_ws_.d_ffn_out,
                gdn_ws_.d_res_tmp, gdn_ws_.d_inject, d_res_out, stream);
        }

        // QSA Full-Attention Layer ({3,7,11,15,19,23,27,31,35,39})
        const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(il));
        const auto& qw = qsa_weights_[qs];
        auto& kv = qsa_kv_views_[qs];

        XCAL_HIP_RETURN_IF_ERR(launch_qsa_attn_sublayer_graph_gpu(
            d_res_in, n_tokens, qw, kv, qsa_ws_, d_rebar_step_ctl_, bspec,
            qsa_ws_.d_res_hc_mid, hc_prec, stream, d_prefill_round_tmp_, pmode));

        XCAL_HIP_RETURN_IF_ERR(eng_hc_mix_gpu(
            qsa_ws_.d_res_hc_mid, n_tokens, qw.hc_ffn, qsa_ws_.hc_ws,
            qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject, hc_prec, pmode, stream, d_prefill_round_tmp_));

        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            qw.w_ffn_gate_inp_bf16, kNumExperts, kHiddenDim,
            qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_, qsa_ws_.d_moe_logits, pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(eng_moe_route_part_and_doorbell_gpu(
            qsa_ws_.d_moe_logits, n_tokens, expert_cache_.device_layer_slot_map(il),
            d_tk_out, qsa_ws_.d_topk_weights, d_part,
            doorbells_.device_step_base_seq(), il, qsa_ws_.d_cur_mixed,
            doorbells_.device_bell(il), doorbells_.device_act(il), pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(eng_shexp_bf16_gpu(
            qw.w_shexp_gate_up_bf16, qw.w_shexp_down_bf16, qw.w_shexp_gate_inp_f32,
            qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_,
            qsa_ws_.d_gu_tmp, qsa_ws_.d_h_f32, qsa_ws_.d_shexp_gated, pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(launch_indirect_hot_moe_gpu(
            d_slots_base, d_part, qsa_ws_.d_cur_mixed, n_tokens,
            qsa_ws_.d_x_qs, qsa_ws_.d_x_d,
            d_hot_gu_, d_hot_h_qs_, d_hot_h_d_, qsa_ws_.d_gpu_moe, stream,
            pmode_moe_q8_f32d(pmode)));

        k_doorbell_wait_cpu_reply<<<dim3(1), dim3(256), 0, stream>>>(
            doorbells_.device_step_base_seq(), il, n_tokens, d_part,
            doorbells_.device_reply(il), doorbells_.device_bell(il),
            qsa_ws_.d_cpu_moe, doorbells_.device_abort_flag());
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        return moe_merge_gpu(
            qsa_ws_.d_gpu_moe, qsa_ws_.d_cpu_moe, qsa_ws_.d_shexp_gated,
            n_tokens, kHiddenDim, qsa_ws_.d_ffn_out,
            qsa_ws_.d_res_hc_mid, qsa_ws_.d_hc_inject, d_res_out, stream);
    }

    hipError_t emit_qsa_layer_partB_and_ffn_zerosync_gpu(
        uint32_t il,
        const float* d_res_in,
        uint32_t n_tokens,
        const QsaGraphBucketSpec& bspec,
        const fp16_t* eff_host_k,
        const fp16_t* eff_host_v,
        float* d_res_out,
        HcPrecisionMode hc_prec,
        hipStream_t stream,
        PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32) noexcept {
        const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(il));
        const auto& qw = qsa_weights_[qs];
        auto& kv = qsa_kv_views_[qs];
        const uint8_t* d_slots_base =
            static_cast<const uint8_t*>(expert_cache_.slot_raw_device_ptr(0));
        MoeRoutePartition* d_part = d_layer_parts_ + il;
        int32_t* d_tk_out =
            d_pinned_topk_ids_ + static_cast<std::size_t>(il) * (kMaxVerifyTokens * kNumExpertsUsed);

        XCAL_HIP_RETURN_IF_ERR(launch_qsa_attn_partB_graph_gpu(
            d_res_in, n_tokens, qw, kv, qsa_ws_, d_rebar_step_ctl_, bspec,
            eff_host_k, eff_host_v, qsa_ws_.d_res_hc_mid, stream, d_prefill_round_tmp_, pmode));

        XCAL_HIP_RETURN_IF_ERR(eng_hc_mix_gpu(
            qsa_ws_.d_res_hc_mid, n_tokens, qw.hc_ffn, qsa_ws_.hc_ws,
            qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject, hc_prec, pmode, stream, d_prefill_round_tmp_));

        XCAL_HIP_RETURN_IF_ERR(eng_bf16_proj_gpu(
            qw.w_ffn_gate_inp_bf16, kNumExperts, kHiddenDim,
            qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_, qsa_ws_.d_moe_logits, pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(eng_moe_route_part_and_doorbell_gpu(
            qsa_ws_.d_moe_logits, n_tokens, expert_cache_.device_layer_slot_map(il),
            d_tk_out, qsa_ws_.d_topk_weights, d_part,
            doorbells_.device_step_base_seq(), il, qsa_ws_.d_cur_mixed,
            doorbells_.device_bell(il), doorbells_.device_act(il), pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(eng_shexp_bf16_gpu(
            qw.w_shexp_gate_up_bf16, qw.w_shexp_down_bf16, qw.w_shexp_gate_inp_f32,
            qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_,
            qsa_ws_.d_gu_tmp, qsa_ws_.d_h_f32, qsa_ws_.d_shexp_gated, pmode, stream));

        XCAL_HIP_RETURN_IF_ERR(launch_indirect_hot_moe_gpu(
            d_slots_base, d_part, qsa_ws_.d_cur_mixed, n_tokens,
            qsa_ws_.d_x_qs, qsa_ws_.d_x_d,
            d_hot_gu_, d_hot_h_qs_, d_hot_h_d_, qsa_ws_.d_gpu_moe, stream,
            pmode_moe_q8_f32d(pmode)));

        k_doorbell_wait_cpu_reply<<<dim3(1), dim3(256), 0, stream>>>(
            doorbells_.device_step_base_seq(), il, n_tokens, d_part,
            doorbells_.device_reply(il), doorbells_.device_bell(il),
            qsa_ws_.d_cpu_moe, doorbells_.device_abort_flag());
        XCAL_HIP_RETURN_IF_ERR(hipGetLastError());

        return moe_merge_gpu(
            qsa_ws_.d_gpu_moe, qsa_ws_.d_cpu_moe, qsa_ws_.d_shexp_gated,
            n_tokens, kHiddenDim, qsa_ws_.d_ffn_out,
            qsa_ws_.d_res_hc_mid, qsa_ws_.d_hc_inject, d_res_out, stream);
    }

    hipError_t emit_head_epilog_gpu(const float* d_final_res_hc,
                                    uint32_t n_tokens,
                                    bool advance_doorbell_seq,
                                    hipStream_t stream) noexcept {
        XCAL_HIP_RETURN_IF_ERR(hc_mix_fused_gpu(
            d_final_res_hc, n_tokens, output_hc_w_, gdn_ws_.hc_ws,
            d_result_norm_, nullptr, kRmsNormEps, HcPrecisionMode::kAutoLlamaCpp, stream));

        XCAL_HIP_RETURN_IF_ERR(gemv_q8s_decode_gpu(
            output_lm_head_w_, d_result_norm_, gdn_ws_.d_x_qs, gdn_ws_.d_x_d,
            n_tokens, d_logits_, nullptr, 0, stream));

        XCAL_HIP_RETURN_IF_ERR(launch_argmax_vocab_gpu(
            d_logits_, n_tokens, d_argmax_part_val_, d_argmax_part_idx_,
            d_pinned_greedy_toks_, stream));

        if (advance_doorbell_seq) {
            k_doorbell_advance_step<<<dim3(1), dim3(32), 0, stream>>>(
                doorbells_.device_step_base_seq(), kDoorbellStepStride);
            return hipGetLastError();
        }
        return hipSuccess;
    }

    bool ensure_full_graph(uint32_t bucket_id, uint32_t n_tokens, std::string* err_out) {
        if (n_tokens < 1U || n_tokens > kMaxVerifyTokens || bucket_id >= kMaxQsaBuckets) {
            return set_err(err_out, "Full HIP Graph supports T in [1..5] and valid QSA bucket");
        }
        hipGraphExec_t& exec = full_graphs_[bucket_id][n_tokens - 1U];
        if (exec != nullptr) {
            return true;
        }
        {
            std::size_t fv = 0, tv = 0;
            if (hipMemGetInfo(&fv, &tv) == hipSuccess && fv < 192ULL * 1024 * 1024) {
                if (stream_compute_ != nullptr) (void)hipStreamSynchronize(stream_compute_);
                destroy_seg_graphs();
            }
        }

        const QsaGraphBucketSpec bspec = qsa_bucket_by_id(bucket_id);
        if (hipStreamBeginCapture(stream_capture_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            return set_err(err_out, "hipStreamBeginCapture failed for Full-40L Graph");
        }

        hipError_t st = hc_init_from_embd_gpu(
            d_rebar_tok_embd_, n_tokens, d_res_ping_[0], stream_capture_);
        for (uint32_t il = 0; il < kNumBackboneLayers && st == hipSuccess; ++il) {
            st = emit_zerosync_layer_gpu(
                il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                HcPrecisionMode::kAutoLlamaCpp, /*use_rebar_async_ple=*/true, stream_capture_);
        }
        if (st == hipSuccess) {
            st = emit_head_epilog_gpu(
                d_res_ping_[0], n_tokens, /*advance_doorbell_seq=*/true, stream_capture_);
        }

        hipGraph_t graph = nullptr;
        const hipError_t end_st = hipStreamEndCapture(stream_capture_, &graph);
        if (st != hipSuccess || end_st != hipSuccess || graph == nullptr) {
            if (graph != nullptr) (void)hipGraphDestroy(graph);
            return set_err(err_out, "Failed capturing Full-40L HIP Graph");
        }

        const hipError_t inst_st = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (inst_st != hipSuccess || exec == nullptr) {
            return set_err(err_out, "hipGraphInstantiate failed for Full-40L HIP Graph");
        }
        ++telemetry_.graph_captures;
        return true;
    }

    bool ensure_segmented_graphs(uint32_t bucket_id, uint32_t n_tokens, std::string* err_out) {
        if (n_tokens < 1U || n_tokens > kMaxVerifyTokens || bucket_id >= kMaxQsaBuckets) {
            return set_err(err_out, "Segmented HIP Graph supports T in [1..5]");
        }
        SegmentedGraphSet& sg = seg_graphs_[bucket_id][n_tokens - 1U];
        if (sg.ready) {
            return true;
        }
        {
            std::size_t fv = 0, tv = 0;
            if (hipMemGetInfo(&fv, &tv) == hipSuccess && fv < 192ULL * 1024 * 1024) {
                if (stream_compute_ != nullptr) (void)hipStreamSynchronize(stream_compute_);
                destroy_full_graphs();
            }
        }
        sg.destroy();

        const QsaGraphBucketSpec bspec = qsa_bucket_by_id(bucket_id);
        auto cap_one = [&](hipGraphExec_t* out_exec, auto&& fn) -> bool {
            if (hipStreamBeginCapture(stream_capture_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
                return false;
            }
            const hipError_t body_st = fn(stream_capture_);
            hipGraph_t g = nullptr;
            const hipError_t end_st = hipStreamEndCapture(stream_capture_, &g);
            if (body_st != hipSuccess || end_st != hipSuccess || g == nullptr) {
                if (g != nullptr) (void)hipGraphDestroy(g);
                return false;
            }
            const hipError_t inst_st = hipGraphInstantiate(out_exec, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            return inst_st == hipSuccess && *out_exec != nullptr;
        };

        if (!cap_one(&sg.prolog, [&](hipStream_t s) {
                return hc_init_from_embd_gpu(d_rebar_tok_embd_, n_tokens, d_res_ping_[0], s);
            })) {
            sg.destroy();
            return set_err(err_out, "Failed capturing Segmented prolog graph");
        }

        for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
            if (!cap_one(&sg.layers[il], [&](hipStream_t s) {
                    return emit_zerosync_layer_gpu(
                        il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                        HcPrecisionMode::kAutoLlamaCpp, /*use_rebar_async_ple=*/true, s);
                })) {
                sg.destroy();
                return set_err(err_out, "Failed capturing Segmented layer graph");
            }
        }

        if (!cap_one(&sg.epilog, [&](hipStream_t s) {
                return emit_head_epilog_gpu(d_res_ping_[0], n_tokens, true, s);
            })) {
            sg.destroy();
            return set_err(err_out, "Failed capturing Segmented epilog graph");
        }

        sg.ready = true;
        telemetry_.graph_captures += (kNumBackboneLayers + 2U);
        return true;
    }

    bool ensure_long_ctx_graphs(uint32_t bucket_id,
                                uint32_t n_tokens,
                                int32_t* h_topk_pin,
                                std::string* err_out) {
        if (n_tokens < 1U || n_tokens > kMaxVerifyTokens || bucket_id >= kMaxQsaBuckets ||
            d_decode_cold_kv_slab_ == nullptr || decode_cold_kv_slab_bytes_ < 16384U ||
            h_topk_pin == nullptr) {
            return set_err(err_out, "LongCtx HIP Graph invalid parameters");
        }
        LongCtxGraphSet& lg = long_ctx_graphs_[bucket_id][n_tokens - 1U];
        if (lg.ready) {
            return true;
        }
        {
            std::size_t fv = 0, tv = 0;
            if (hipMemGetInfo(&fv, &tv) == hipSuccess && fv < 192ULL * 1024 * 1024) {
                if (stream_compute_ != nullptr) (void)hipStreamSynchronize(stream_compute_);
                destroy_seg_graphs();
            }
        }
        lg.destroy();

        const QsaGraphBucketSpec bspec = qsa_bucket_by_id(bucket_id);
        const std::size_t topk_bytes =
            static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks * sizeof(int32_t);
        const std::size_t half_slab_off = (decode_cold_kv_slab_bytes_ / 2ULL) & ~127ULL;
        const auto* d_slab_k = static_cast<const fp16_t*>(d_decode_cold_kv_slab_);
        const auto* d_slab_v = reinterpret_cast<const fp16_t*>(
            static_cast<const uint8_t*>(d_decode_cold_kv_slab_) + half_slab_off);

        auto cap_one = [&](hipGraphExec_t* out_exec, auto&& fn) -> bool {
            if (hipStreamBeginCapture(stream_capture_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
                return false;
            }
            const hipError_t body_st = fn(stream_capture_);
            hipGraph_t g = nullptr;
            const hipError_t end_st = hipStreamEndCapture(stream_capture_, &g);
            if (body_st != hipSuccess || end_st != hipSuccess || g == nullptr) {
                if (g != nullptr) (void)hipGraphDestroy(g);
                return false;
            }
            const hipError_t inst_st = hipGraphInstantiate(out_exec, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            return inst_st == hipSuccess && *out_exec != nullptr;
        };

        auto emit_partA_and_d2h = [&](uint32_t q_il, hipStream_t strm) -> hipError_t {
            const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(q_il));
            XCAL_HIP_RETURN_IF_ERR(launch_qsa_attn_partA_graph_gpu(
                d_res_ping_[q_il & 1U], n_tokens, qsa_weights_[qs], qsa_kv_views_[qs],
                qsa_ws_, d_rebar_step_ctl_, bspec, HcPrecisionMode::kAutoLlamaCpp, strm,
                d_prefill_round_tmp_, PrefillGemmMode::kDecodeExactFp32));
            if (bspec.is_sparse) {
                XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                    h_topk_pin, qsa_ws_.d_topk_pools, topk_bytes,
                    hipMemcpyDeviceToHost, strm));
            }
            return hipSuccess;
        };

        // Segment 0: hc_init + GDN 0..2 + QSA 3 partA + D2H topk
        if (!cap_one(&lg.segs[0], [&](hipStream_t strm) -> hipError_t {
                hipError_t st = hc_init_from_embd_gpu(
                    d_rebar_tok_embd_, n_tokens, d_res_ping_[0], strm);
                for (uint32_t il = 0; il < 3U && st == hipSuccess; ++il) {
                    st = emit_zerosync_layer_gpu(
                        il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                        HcPrecisionMode::kAutoLlamaCpp, /*use_rebar_async_ple=*/true, strm);
                }
                if (st == hipSuccess) st = emit_partA_and_d2h(3U, strm);
                return st;
            })) {
            lg.destroy();
            return set_err(err_out, "Failed capturing LongCtx Seg 0 graph");
        }

        // Segments 1..10: QSA qs partB+FFN + 3 GDN + (next QSA partA+D2H | LM Head epilog)
        for (uint32_t qs = 0; qs < kNumBackboneQsaLayers; ++qs) {
            const uint32_t q_il = qs * 4U + 3U;
            const uint32_t seg_end = (qs + 1U < kNumBackboneQsaLayers) ? (q_il + 4U) : kNumBackboneLayers;
            if (!cap_one(&lg.segs[qs + 1U], [&](hipStream_t strm) -> hipError_t {
                    hipError_t st = emit_qsa_layer_partB_and_ffn_zerosync_gpu(
                        q_il, d_res_ping_[q_il & 1U], n_tokens, bspec, d_slab_k, d_slab_v,
                        d_res_ping_[(q_il + 1U) & 1U], HcPrecisionMode::kAutoLlamaCpp, strm);
                    for (uint32_t il = q_il + 1U; il < seg_end && st == hipSuccess; ++il) {
                        st = emit_zerosync_layer_gpu(
                            il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                            HcPrecisionMode::kAutoLlamaCpp, /*use_rebar_async_ple=*/true, strm);
                    }
                    if (st == hipSuccess) {
                        if (qs + 1U < kNumBackboneQsaLayers) {
                            st = emit_partA_and_d2h(q_il + 4U, strm);
                        } else {
                            st = emit_head_epilog_gpu(
                                d_res_ping_[0], n_tokens, /*advance_doorbell_seq=*/true, strm);
                        }
                    }
                    return st;
                })) {
                lg.destroy();
                return set_err(err_out, "Failed capturing LongCtx Seg graph");
            }
        }

        lg.ready = true;
        telemetry_.graph_captures += (kNumBackboneQsaLayers + 1U);
        return true;
    }

    bool reload_static_cache(std::string* err_out) {
        expert_cache_.reset_stats();
        if (!cfg_.expert_profile_path.empty()) {
            std::string prof_err;
            if (expert_cache_.warmup_from_profile_file(
                    cfg_.expert_profile_path, &pack_, &trunk_arena_, &prof_err)) {
                return true;
            }
        }
        return expert_cache_.warmup_uniform(&pack_, &trunk_arena_, err_out);
    }

    bool init(const EngineConfig& cfg, std::string* err_out) {
        release();
        cfg_ = cfg;
        active_mode_ = (cfg.sched_mode == SchedMode::kAutoFastest)
                           ? default_fastest_mode_
                           : cfg.sched_mode;
        online_lfu_ = cfg.enable_online_lfu && (active_mode_ != SchedMode::kSync);

        if (!pack_.open(cfg.pack_dir, /*verify_data_crc=*/false, err_out)) {
            return false;
        }
        if (!tokenizer_.init(pack_, err_out)) {
            release();
            return false;
        }
        if (!cpu_pool_.start(cfg.pin_master_to_cpu0)) {
            release();
            return set_err(err_out, "Failed to start 5P+8E CpuThreadPool");
        }
        if (!host_embd_.init(pack_, cfg.mlock_tok_embd, err_out)) {
            release();
            return false;
        }
        if (cfg.load_hugepage_trunk_arena) {
            if (!trunk_arena_.load_from_pack(pack_, &cpu_pool_, cfg.strict_2m_hugetlb, err_out)) {
                release();
                return false;
            }
        }

        if (hipStreamCreateWithFlags(&stream_compute_, hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&stream_capture_, hipStreamNonBlocking) != hipSuccess) {
            release();
            return set_err(err_out, "Failed to create HIP compute/capture streams");
        }

        // 1. Upload dense_gpu.xcal (3,910.09 MiB) in 64 MiB pinned chunks & drop OS page cache
        const PackFileRecord& dense_rec = pack_.file_record(PackFileKind::kDenseGpu);
        const uint8_t* h_dense_src = pack_.file_base(PackFileKind::kDenseGpu);
        if (!dense_vram_.init(dense_rec.payload_bytes + kPageSize4KiB,
                              VramAllocMode::kDeviceFast,
                              cfg.vram_safety_margin_bytes)) {
            release();
            return set_err(err_out, "Failed to allocate VRAM for dense_gpu.xcal");
        }
        d_dense_base_ = static_cast<uint8_t*>(
            dense_vram_.suballoc(dense_rec.payload_bytes, kPackTensorAlign));
        if (d_dense_base_ == nullptr) {
            release();
            return set_err(err_out, "Failed to suballoc dense_gpu.xcal VRAM");
        }
        // Allocate ONE bounded 4 MiB pinned DMA bounce buffer shared across dense upload,
        // ExpertCache LFU staging, PrefillPipeline IO bounce, QSA host-KV bounce, and PrefixCache
        // (PrefillMoeStreamer uses direct coalesced ROCm 10.2 Hugetlb DMA at 24-27 GB/s!).
        {
            constexpr std::size_t kSharedBounceBytes = kSharedDmaRingMinBytes;
            if (!shared_dma_ring_.init(kSharedBounceBytes + 4096U, PinnedMode::kCachedDma) ||
                !compute_shared_dma_ring_layout(shared_dma_ring_.capacity()).valid) {
                release();
                return set_err(err_out, "Failed to allocate shared bounded pinned DMA ring");
            }
            constexpr std::size_t kUploadChunk = 4ULL * 1024 * 1024;
            void* h_chunk = shared_dma_ring_.host_base();
            std::size_t off = 0;
            while (off < dense_rec.payload_bytes) {
                const std::size_t step = std::min(kUploadChunk, dense_rec.payload_bytes - off);
                std::memcpy(h_chunk, h_dense_src + off, step);
                if (hipMemcpyAsync(d_dense_base_ + off, h_chunk, step,
                                   hipMemcpyHostToDevice, stream_compute_) != hipSuccess ||
                    hipStreamSynchronize(stream_compute_) != hipSuccess) {
                    release();
                    return set_err(err_out, "hipMemcpyAsync failed uploading dense_gpu.xcal");
                }
                const std::size_t adv_beg = (off / kPageSize4KiB) * kPageSize4KiB;
                const std::size_t adv_end = ((off + step) / kPageSize4KiB) * kPageSize4KiB;
                if (adv_end > adv_beg) {
                    (void)::madvise(const_cast<uint8_t*>(h_dense_src) + adv_beg,
                                    adv_end - adv_beg, MADV_DONTNEED);
                }
                off += step;
            }
        }

        // 2. Initialize StateManager (Tier-32K or Tier-512K, gdn_replay zero-checkpoint mode)
        StateManagerConfig sm_cfg{};
        if (cfg.context_tier == ContextTier::kTier32K) {
            sm_cfg = StateManagerConfig::preset_tier_32k(/*with_s_checkpoint=*/false);
        } else if (cfg.context_tier == ContextTier::kTier512K) {
            sm_cfg = StateManagerConfig::preset_tier_512k(/*with_host_kv=*/true,
                                                          /*with_s_checkpoint=*/false);
            sm_cfg.host_kv_use_pinned = false;
        } else {
            sm_cfg.tier = ContextTier::kCustom;
            sm_cfg.max_seq_len = cfg.custom_max_seq_len;
            sm_cfg.vram_kv_window = cfg.custom_vram_kv_window;
            sm_cfg.allocate_gdn_s_checkpoint = false;
        }
        sm_cfg.kv_precision = cfg.kv_precision;
        sm_cfg.include_mtp_layer = cfg.include_mtp_kv_layer;
        sm_cfg.ple_conv_channels = kHcTotalWidth;  // blk.1 PLE conv operates on 8,192-wide HC stream
        sm_cfg.vram_safety_margin_bytes = cfg.vram_safety_margin_bytes;
        if (!state_mgr_.init(sm_cfg, err_out)) {
            release();
            return false;
        }

        // 3. Reuse StateManager's 30-layer GDN stash + conv_bank0 (max_rb=4 => 5 slots <= 16-slot ring)
        //    and allocate compact sidecar VRAM (~22.7 MiB) for conv_bank1, blk.1 PLE conv, and QSA raw ring.
        constexpr uint32_t kEngMaxRollback = 4U;  // Supports T in [1..5] verify rollback R in [1..4]
        const std::size_t gdn_conv_b =
            align_up(GdnLayerStateGpu::conv_bank_floats(kEngMaxRollback) * sizeof(float), 128U);
        const std::size_t ple_side_b = PleConvStateGpu::required_bytes(kEngMaxRollback);
        const uint32_t num_qsa_all = state_mgr_.num_qsa_layers();
        const std::size_t qsa_raw_one_b =
            align_up(kQsaIdxRawRingCap * kIndexerDim * sizeof(fp16_t), 128U) +
            align_up(kQsaIdxRawRingCap * 4ULL * sizeof(int32_t), 128U);

        const std::size_t total_sidecar_b =
            kNumGdnLayers * gdn_conv_b +
            ple_side_b +
            num_qsa_all * qsa_raw_one_b + 8192U;

        if (!sidecar_state_vram_.init(total_sidecar_b,
                                      VramAllocMode::kDeviceFast,
                                      cfg.vram_safety_margin_bytes)) {
            release();
            return set_err(err_out, "Failed to allocate sidecar state VRAM");
        }

        for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
            auto& gs = gdn_states_[s];
            gs = GdnLayerStateGpu{};
            gs.d_state_s = state_mgr_.gdn_state_s_by_slot(s);
            gs.d_stash_pingpong = state_mgr_.gdn_replay_stash_by_slot(s);
            gs.d_conv_banks[0] = state_mgr_.gdn_conv_ring_by_slot(s);
            gs.d_conv_banks[1] = static_cast<float*>(sidecar_state_vram_.suballoc(gdn_conv_b, 128U));
            gs.max_rollback = kEngMaxRollback;
            gs.replay_enabled = true;
        }
        void* d_ple_conv_buf = sidecar_state_vram_.suballoc(ple_side_b, 128U);
        if (!ple_state_.bind(d_ple_conv_buf, ple_side_b, kEngMaxRollback)) {
            release();
            return set_err(err_out, "Failed to bind PleConvStateGpu");
        }

        const uint32_t max_seq = state_mgr_.max_seq_len();
        const uint32_t kv_win = state_mgr_.vram_kv_window();
        const uint32_t max_pools = (max_seq + 3U) / 4U;
        for (uint32_t q = 0; q < num_qsa_all; ++q) {
            auto& kv = qsa_kv_views_[q];
            kv = QsaKvCacheView{};
            kv.d_k_cache = state_mgr_.qsa_vram_k_by_slot(q);
            kv.d_v_cache = state_mgr_.qsa_vram_v_by_slot(q);
            kv.d_idx_k_pool = state_mgr_.qsa_indexer_pool_by_slot(q);
            kv.d_idx_k_raw = static_cast<fp16_t*>(
                sidecar_state_vram_.suballoc(kQsaIdxRawRingCap * kIndexerDim * sizeof(fp16_t), 128U));
            kv.d_idx_pos_4d = static_cast<int32_t*>(
                sidecar_state_vram_.suballoc(kQsaIdxRawRingCap * 4ULL * sizeof(int32_t), 128U));
            kv.max_seq = max_seq;
            kv.vram_kv_cap = kv_win;
            kv.idx_raw_cap = kQsaIdxRawRingCap;
            kv.max_pools = max_pools;
            kv.kv_precision = state_mgr_.kv_precision();
        }
        bf16_t* d_ple_vk_fused = nullptr;

        // 4. Allocate Decode Workspaces + Doorbell Pool + ReBAR & Pinned I/O
        const std::size_t gdn_ws_b = GdnDecodeWorkspaceGpu::required_bytes(kMaxVerifyTokens);
        const std::size_t qsa_ws_b = QsaDecodeWorkspaceGpu::required_bytes(kMaxVerifyTokens, max_pools);
        const std::size_t res_b = align_up(kMaxVerifyTokens * kHcTotalWidth * sizeof(float), 128U);
        const std::size_t emb_b = align_up(kMaxVerifyTokens * kHiddenDim * sizeof(float), 128U);
        const std::size_t log_b = align_up(static_cast<std::size_t>(kMaxVerifyTokens) * kVocabSize * sizeof(float), 128U);
        const std::size_t hot_gu_b = align_up(MoeRoutePartition::kMaxUnique * kMaxVerifyTokens * 2ULL * kExpertFfnDim * sizeof(float), 128U);
        const std::size_t hot_hq_b = align_up(MoeRoutePartition::kMaxUnique * kMaxVerifyTokens * kExpertFfnDim, 128U);
        const std::size_t hot_hd_b = align_up(MoeRoutePartition::kMaxUnique * kMaxVerifyTokens * (kExpertFfnDim / 32ULL) * sizeof(float), 128U);
        const std::size_t parts_b = align_up(kNumBackboneLayers * sizeof(MoeRoutePartition), 128U);
        const std::size_t argm_b = align_up(kMaxVerifyTokens * kArgmaxBlocks * sizeof(float), 128U);
        const std::size_t pf_rnd_b = align_up(kMaxVerifyTokens * kHcTotalWidth * sizeof(float), 128U);
        const std::size_t rb_bf16_b = align_up(kMaxVerifyTokens * 16384ULL * sizeof(bf16_t), 128U);
        const std::size_t sh_half_b =
            align_up(static_cast<std::size_t>(kSharedExpertFfnDim) * kHiddenDim * sizeof(bf16_t), 128U);

        const std::size_t total_ws_b =
            gdn_ws_b + qsa_ws_b + 2ULL * res_b + 3ULL * emb_b + log_b +
            hot_gu_b + hot_hq_b + hot_hd_b + parts_b + 2ULL * argm_b +
            pf_rnd_b + 2ULL * rb_bf16_b + 2ULL * sh_half_b + 8192U;

        if (!workspace_vram_.init(total_ws_b, VramAllocMode::kDeviceFast, cfg.vram_safety_margin_bytes)) {
            release();
            return set_err(err_out, "Failed to allocate decode workspace VRAM");
        }
        if (!gdn_ws_.bind(workspace_vram_.suballoc(gdn_ws_b, 128U), gdn_ws_b, kMaxVerifyTokens) ||
            !qsa_ws_.bind(workspace_vram_.suballoc(qsa_ws_b, 128U), qsa_ws_b, kMaxVerifyTokens, max_pools)) {
            release();
            return set_err(err_out, "Failed to bind GDN/QSA GPU workspaces");
        }
        d_res_ping_[0] = static_cast<float*>(workspace_vram_.suballoc(res_b, 128U));
        d_res_ping_[1] = static_cast<float*>(workspace_vram_.suballoc(res_b, 128U));
        d_tok_embd_dev_ = static_cast<float*>(workspace_vram_.suballoc(emb_b, 128U));
        d_ple_embd_dev_ = static_cast<float*>(workspace_vram_.suballoc(emb_b, 128U));
        d_result_norm_ = static_cast<float*>(workspace_vram_.suballoc(emb_b, 128U));
        d_logits_ = static_cast<float*>(workspace_vram_.suballoc(log_b, 128U));
        d_hot_gu_ = static_cast<float*>(workspace_vram_.suballoc(hot_gu_b, 128U));
        d_hot_h_qs_ = static_cast<int8_t*>(workspace_vram_.suballoc(hot_hq_b, 128U));
        d_hot_h_d_ = static_cast<float*>(workspace_vram_.suballoc(hot_hd_b, 128U));
        d_layer_parts_ = static_cast<MoeRoutePartition*>(workspace_vram_.suballoc(parts_b, 128U));
        d_argmax_part_val_ = static_cast<float*>(workspace_vram_.suballoc(argm_b, 128U));
        d_argmax_part_idx_ = static_cast<int32_t*>(workspace_vram_.suballoc(argm_b, 128U));
        d_prefill_round_tmp_ = static_cast<float*>(workspace_vram_.suballoc(pf_rnd_b, 128U));
        d_rb_x16_ = static_cast<bf16_t*>(workspace_vram_.suballoc(rb_bf16_b, 128U));
        d_rb_y16_ = static_cast<bf16_t*>(workspace_vram_.suballoc(rb_bf16_b, 128U));
        d_sh_wg_ = static_cast<bf16_t*>(workspace_vram_.suballoc(sh_half_b, 128U));
        d_sh_wu_ = static_cast<bf16_t*>(workspace_vram_.suballoc(sh_half_b, 128U));

        if (rocblas_create_handle(&rb_handle_) != rocblas_status_success ||
            rocblas_set_workspace(rb_handle_, nullptr, 0) != rocblas_status_success ||
            rocblas_set_stream(rb_handle_, stream_compute_) != rocblas_status_success) {
            release();
            return set_err(err_out, "Failed to initialize zero-workspace rocBLAS handle");
        }
        {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            (void)hipMemsetAsync(d_rb_x16_, 0, 64U * 64U * sizeof(bf16_t), stream_compute_);
            (void)rocblas_gemm_ex(rb_handle_, rocblas_operation_transpose, rocblas_operation_none,
                                  64, 1, 64, &alpha,
                                  d_rb_x16_, rocblas_datatype_bf16_r, 64,
                                  d_rb_x16_, rocblas_datatype_bf16_r, 64, &beta,
                                  d_rb_y16_, rocblas_datatype_bf16_r, 64,
                                  d_rb_y16_, rocblas_datatype_bf16_r, 64,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void)hipStreamSynchronize(stream_compute_);
        }
        g_eng_rb_ctx = EngRocblasCtx{rb_handle_, d_rb_x16_, d_rb_y16_, d_sh_wg_, d_sh_wu_};

        if (!doorbells_.init(kNumBackboneLayers)) {
            release();
            return set_err(err_out, "Failed to initialize AsymmetricDoorbellPool");
        }

        const std::size_t rebar_io_b =
            sizeof(DecodeStepCtlDev) + emb_b + sizeof(CpuReplyBox) + 4096U;
        int is_large_bar = 0;
        (void)hipDeviceGetAttribute(&is_large_bar, hipDeviceAttributeIsLargeBar, 0);
        use_rebar_io_ = (is_large_bar != 0) &&
                        rebar_io_vram_.init(rebar_io_b, VramAllocMode::kRebarHostVisible, 0) &&
                        rebar_io_vram_.is_host_accessible();
        if (!use_rebar_io_) {
            rebar_io_vram_.release();
            if (!io_pinned_fb_.init(rebar_io_b, PinnedMode::kNonCoherentDoorbell)) {
                release();
                return set_err(err_out, "Failed to allocate PinnedHostArena I/O fallback");
            }
        }
        auto rebar_carve = [&](std::size_t nb, void** h_out, void** d_out) {
            if (use_rebar_io_) {
                void* dp = rebar_io_vram_.suballoc(nb, kCpuCacheLineBytes);
                const std::size_t off =
                    static_cast<const uint8_t*>(dp) -
                    static_cast<const uint8_t*>(rebar_io_vram_.device_base());
                *d_out = dp;
                *h_out = static_cast<uint8_t*>(rebar_io_vram_.rebar_host_base()) + off;
            } else {
                (void)io_pinned_fb_.suballoc(nb, h_out, d_out, kCpuCacheLineBytes);
            }
        };
        rebar_carve(sizeof(DecodeStepCtlDev),
                    reinterpret_cast<void**>(&h_rebar_step_ctl_),
                    reinterpret_cast<void**>(&d_rebar_step_ctl_));
        rebar_carve(emb_b,
                    reinterpret_cast<void**>(&h_rebar_tok_embd_),
                    reinterpret_cast<void**>(&d_rebar_tok_embd_));
        rebar_carve(sizeof(CpuReplyBox),
                    reinterpret_cast<void**>(&h_rebar_ple_box_),
                    reinterpret_cast<void**>(&d_rebar_ple_box_));

        const std::size_t tk_pin_b =
            align_up(kNumBackboneLayers * kMaxVerifyTokens * kNumExpertsUsed * sizeof(int32_t), 64U);
        const std::size_t pin_total_b =
            sizeof(MoeRoutePartition) + tk_pin_b + 64U + 2ULL * emb_b + 4096U;
        if (!pinned_io_.init(pin_total_b, PinnedMode::kCachedDma)) {
            release();
            return set_err(err_out, "Failed to allocate mapped pinned I/O arena");
        }
        (void)pinned_io_.suballoc(sizeof(MoeRoutePartition),
                                  reinterpret_cast<void**>(&h_sync_part_),
                                  reinterpret_cast<void**>(&d_sync_part_), 64U);
        (void)pinned_io_.suballoc(tk_pin_b,
                                  reinterpret_cast<void**>(&h_pinned_topk_ids_),
                                  reinterpret_cast<void**>(&d_pinned_topk_ids_), 64U);
        (void)pinned_io_.suballoc(64U,
                                  reinterpret_cast<void**>(&h_pinned_greedy_toks_),
                                  reinterpret_cast<void**>(&d_pinned_greedy_toks_), 64U);
        (void)pinned_io_.suballoc(emb_b,
                                  reinterpret_cast<void**>(&h_pinned_tok_staging_), nullptr, 64U);
        (void)pinned_io_.suballoc(emb_b,
                                  reinterpret_cast<void**>(&h_pinned_ple_staging_), nullptr, 64U);

        // 4b. Initialize M6.2 Chunked PrefillPipeline + GDN/PLE state bridge BEFORE ExpertCache
        //     so ExpertCache auto-sizes hot slots into remaining VRAM with HIP_free >= 256 MiB!
        if (cfg.enable_prefill_pipeline) {
            constexpr std::size_t kOneSsmBytes =
                static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim * sizeof(float);
            constexpr std::size_t kGdnConv6Bytes =
                static_cast<std::size_t>(kGdnConvHistoryRingSlots) * kGdnConvChannels * sizeof(float);
            constexpr std::size_t kPleConv16Bytes =
                static_cast<std::size_t>(kPleConvHistoryRingSlots) * kHcTotalWidth * sizeof(float);
            const std::size_t dec_cold_bytes =
                (state_mgr_.host_kv_k_by_slot(0) != nullptr) ? (32ULL * 1024ULL * 1024ULL) : 0ULL;
            const std::size_t pf_state_bytes =
                kNumGdnLayers * (align_up(kOneSsmBytes, 128U) + align_up(kGdnConv6Bytes, 128U)) +
                align_up(kPleConv16Bytes, 128U) + align_up(dec_cold_bytes, 256U) + 4096U;
            if (!prefill_state_vram_.init(pf_state_bytes, VramAllocMode::kDeviceFast,
                                          cfg.vram_safety_margin_bytes)) {
                release();
                return set_err(err_out, "Failed to allocate M6.2 prefill state bridge VRAM");
            }
            for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
                prefill_gdn_s_rb1_[s] =
                    static_cast<float*>(prefill_state_vram_.suballoc(kOneSsmBytes, 128U));
                prefill_gdn_conv_ring6_[s] =
                    static_cast<float*>(prefill_state_vram_.suballoc(kGdnConv6Bytes, 128U));
                if (!prefill_gdn_s_rb1_[s] || !prefill_gdn_conv_ring6_[s]) {
                    release();
                    return set_err(err_out, "Failed to suballoc M6.2 GDN prefill state bridge");
                }
            }
            prefill_ple_conv_ring16_ =
                static_cast<float*>(prefill_state_vram_.suballoc(kPleConv16Bytes, 128U));
            if (!prefill_ple_conv_ring16_) {
                release();
                return set_err(err_out, "Failed to suballoc M6.2 PLE prefill state bridge");
            }
            if (dec_cold_bytes > 0ULL) {
                d_decode_cold_kv_slab_ = prefill_state_vram_.suballoc(dec_cold_bytes, 256U);
                decode_cold_kv_slab_bytes_ = (d_decode_cold_kv_slab_ != nullptr) ? dec_cold_bytes : 0ULL;
            }

            PrefillPipelineConfig pf_cfg{};
            const uint32_t default_chunk =
                (state_mgr_.max_seq_len() >= 32768U && std::getenv("XCAL_CHUNK_1024") == nullptr)
                    ? 2048U : kPrefillChunkTokens;
            pf_cfg.max_chunk_tokens =
                (cfg.prefill_chunk_tokens > 0U && cfg.prefill_chunk_tokens != kPrefillChunkTokens)
                    ? cfg.prefill_chunk_tokens : default_chunk;
            pf_cfg.max_ctx = state_mgr_.max_seq_len();
            pf_cfg.streamer_vram_bufs = 3U;
            pf_cfg.streamer_experts_per_vbuf = 68U;
            pf_cfg.use_direct_hugetlb_dma = true;
            pf_cfg.external_io_bounce_base =
                static_cast<uint8_t*>(shared_dma_ring_.host_base());
            pf_cfg.external_io_bounce_bytes = 4ULL * 1024 * 1024;
            pf_cfg.max_macro_tokens = std::min<uint32_t>(32768U, state_mgr_.max_seq_len());
            pf_cfg.use_pinned_io_staging = false;  // 0.00 MiB IO GTT (bounces via shared_dma_ring_)
            pf_cfg.defer_streamer_vram_bind = true;  // Alias 593 MiB ping-pong onto ExpertCache tail!
            pf_cfg.defer_scratch_vram_bind = true;   // Alias 8K macro scratch onto ExpertCache tail (+87 Decode slots!)
            pf_cfg.enable_phase_timing = cfg.prefill_enable_phase_timing;
            pf_cfg.run_bf16_bakeoff_on_init = cfg.prefill_run_bf16_bakeoff;
            pf_cfg.vram_safety_margin_bytes = cfg.vram_safety_margin_bytes;
            if (!prefill_pipeline_.init(pf_cfg, err_out)) {
                release();
                return false;
            }
            if (!populate_prefill_weights_from_pack(pack_, d_dense_base_, &prefill_views_, err_out)) {
                release();
                return false;
            }
            prefill_views_.device_dense_base = d_dense_base_;
            prefill_views_.stream_compute = stream_compute_;
            prefill_views_.stream_sdma = prefill_pipeline_.moe_streamer().sdma_stream();
            prefill_views_.trunk_arena = &trunk_arena_;
            prefill_views_.pack = &pack_;
            prefill_views_.host_embd = &host_embd_;
            prefill_views_.expert_cache = &expert_cache_;
            prefill_views_.cpu_pool = &cpu_pool_;
            for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
                auto& gs = prefill_views_.gdn_states[s];
                gs.d_ssm_state_slots = state_mgr_.gdn_state_s_by_slot(s);
                gs.d_ssm_rollback_slot1 = prefill_gdn_s_rb1_[s];
                gs.n_state_slots = 2U;
                gs.d_conv_ring6 = prefill_gdn_conv_ring6_[s];
                gs.d_conv_rollback_slots = nullptr;
            }
            prefill_views_.ple_state.d_conv_ring16 = prefill_ple_conv_ring16_;
            for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                auto& pkv = prefill_views_.qsa_kv[q];
                const auto& ekv = qsa_kv_views_[q];
                pkv.d_k_f16 = ekv.d_k_cache;
                pkv.d_v_f16 = ekv.d_v_cache;
                pkv.d_idx_k_raw_f16 = ekv.d_idx_k_raw;
                pkv.d_idx_k_pool_f16 = ekv.d_idx_k_pool;
                pkv.d_cell_pos_4d = ekv.d_idx_pos_4d;
                pkv.max_ctx = ekv.max_seq;
                pkv.kv_precision = ekv.kv_precision;
                pkv.idx_raw_ring_capacity = ekv.idx_raw_cap;
                pkv.vram_ring_capacity = (ekv.vram_kv_cap < ekv.max_seq) ? ekv.vram_kv_cap : 0U;
                pkv.h_k_host_kv = state_mgr_.host_kv_k_by_slot(q);
                pkv.h_v_host_kv = state_mgr_.host_kv_v_by_slot(q);
                pkv.h_spill_bounce_pinned = pf_cfg.external_io_bounce_base;
                pkv.spill_bounce_bytes = pf_cfg.external_io_bounce_bytes;
            }
        }
        {
            void* d_slab = d_decode_cold_kv_slab_;
            const std::size_t slab_b = decode_cold_kv_slab_bytes_;
            // Strictly disjoint Slice 1 [kTrunkExpertStrideBytes, d2h_off): ~3.75 MiB pinned
            // decode cold-KV bounce, zero overlap with LFU Slice 0, D2H Slice 2, or meta tail Slice 3.
            uint8_t* dma_base = static_cast<uint8_t*>(shared_dma_ring_.host_base());
            const std::size_t ring_cap = shared_dma_ring_.capacity();
            const SharedDmaRingLayout ring_layout = compute_shared_dma_ring_layout(ring_cap);
            void* dec_bounce = (dma_base != nullptr && ring_layout.valid)
                                   ? (dma_base + ring_layout.cold_kv_off)
                                   : nullptr;
            std::size_t dec_bounce_b = (dec_bounce != nullptr) ? ring_layout.cold_kv_bytes : 0ULL;
            for (uint32_t q = 0; q < num_qsa_all; ++q) {
                auto& ekv = qsa_kv_views_[q];
                ekv.h_k_host_kv = state_mgr_.host_kv_k_by_slot(q);
                ekv.h_v_host_kv = state_mgr_.host_kv_v_by_slot(q);
                ekv.h_bounce_pinned = dec_bounce;
                ekv.bounce_bytes = dec_bounce_b;
                ekv.d_cold_kv_slab = d_slab;
                ekv.cold_kv_slab_bytes = slab_b;
            }
        }

        // 5. Initialize ExpertCache: auto-fit converts 100% of available VRAM (including +330 MiB
        //    freed by Q8_0 KV -> +103 extra hot expert slots) into active VRAM hot-expert slots!
        uint32_t target_active = cfg.active_hot_expert_slots;
        if (target_active == 0U) {
            target_active = kNumBackboneLayers * kNumExperts;
        }
        const uint32_t spare_slots =
            cfg.allocate_lfu_spare_slot
                ? ((cfg.enable_online_lfu && cfg.lfu_batch_max_swaps > 1U)
                       ? std::min<uint32_t>(cfg.lfu_batch_max_swaps, 24U)
                       : 1U)
                : 0U;
        uint32_t total_slots = target_active + spare_slots;

        const std::size_t graph_reserve =
            cfg.pre_capture_hip_graphs ? (64ULL * 1024 * 1024) : 0ULL;
        const std::size_t ec_margin = cfg.vram_safety_margin_bytes;
        const std::size_t fit_reserve = ec_margin + graph_reserve + cfg.extra_vram_reserve_bytes;

        std::size_t free_vram = 0;
        std::size_t tot_vram = 0;
        if (hipMemGetInfo(&free_vram, &tot_vram) == hipSuccess) {
            if (free_vram > fit_reserve + 4ULL * 1024 * 1024) {
                const uint32_t max_fit = static_cast<uint32_t>(
                    (free_vram - fit_reserve - 2ULL * 1024 * 1024) /
                    kTrunkExpertStrideBytes);
                if (total_slots > max_fit && max_fit > spare_slots) {
                    total_slots = max_fit;
                }
            }
        }

        ExpertCacheConfig ec_cfg{};
        ec_cfg.total_vram_slots = total_slots;
        ec_cfg.spare_staging_slots = spare_slots;
        ec_cfg.lfu_check_window_steps = cfg.lfu_check_window_steps;
        ec_cfg.lfu_hysteresis_delta = cfg.lfu_hysteresis_delta;
        ec_cfg.lfu_cooldown_steps = cfg.lfu_cooldown_steps;
        ec_cfg.preserve_layer_quotas_online = cfg.preserve_layer_quotas_online;
        ec_cfg.lfu_batch_max_swaps = cfg.lfu_batch_max_swaps;
        ec_cfg.lfu_decay_num_256 = cfg.lfu_decay_num_256;
        ec_cfg.vram_safety_margin_bytes = ec_margin;
        ec_cfg.external_dma_staging_host = shared_dma_ring_.host_base();
        if (!expert_cache_.init(ec_cfg, err_out)) {
            release();
            return false;
        }
        expert_cache_.set_gpu_coherence_fence_hook(&hip_system_acquire_fence_gpu);

        if (prefill_pipeline_.is_initialized() &&
            (prefill_pipeline_.config().defer_streamer_vram_bind ||
             prefill_pipeline_.config().defer_scratch_vram_bind)) {
            const uint32_t total_ec = expert_cache_.total_slots();
            uint32_t cursor_slot = total_ec;
            if (prefill_pipeline_.config().defer_streamer_vram_bind) {
                const uint32_t need_st = prefill_pipeline_.moe_streamer().total_vram_expert_slots();
                if (cursor_slot <= need_st + 32U) {
                    release();
                    return set_err(err_out, "ExpertCache too small to alias PrefillMoeStreamer VRAM");
                }
                cursor_slot -= need_st;
                auto* st_base = static_cast<uint8_t*>(
                    expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(cursor_slot)));
                if (!prefill_pipeline_.bind_external_streamer_vram(
                        st_base, static_cast<std::size_t>(need_st) * kTrunkExpertStrideBytes)) {
                    release();
                    return set_err(err_out, "Failed to bind aliased PrefillMoeStreamer VRAM onto ExpertCache");
                }
            }
            if (prefill_pipeline_.config().defer_scratch_vram_bind) {
                const auto& pfc = prefill_pipeline_.config();
                const uint32_t eff_m = (pfc.max_macro_tokens > pfc.max_chunk_tokens)
                                           ? pfc.max_macro_tokens : pfc.max_chunk_tokens;
                const std::size_t sc_need_b =
                    PrefillPipeline::required_external_scratch_bytes(
                        pfc, pfc.max_chunk_tokens, pfc.max_ctx, eff_m);
                const uint32_t need_sc = static_cast<uint32_t>(
                    (sc_need_b + kTrunkExpertStrideBytes - 1ULL) / kTrunkExpertStrideBytes);
                if (cursor_slot <= need_sc + 64U) {
                    release();
                    return set_err(err_out, "ExpertCache too small to alias PrefillScratchLayout VRAM");
                }
                cursor_slot -= need_sc;
                auto* sc_base = static_cast<uint8_t*>(
                    expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(cursor_slot)));
                if (!prefill_pipeline_.bind_external_scratch_vram(
                        sc_base, static_cast<std::size_t>(need_sc) * kTrunkExpertStrideBytes)) {
                    release();
                    return set_err(err_out, "Failed to bind aliased PrefillScratchLayout VRAM onto ExpertCache");
                }
            }
            prefill_alias_start_slot_ = cursor_slot;
            streamer_alias_slots_ = total_ec - cursor_slot;
            streamer_alias_start_slot_ = cursor_slot;

            // Optional 536 MiB (168 slots = 68,608 cold KV blocks = 307K ctx in 1 pass!) >32K cold-KV slab
            prefill_cold_alias_start_slot_ = cursor_slot;
            if (state_mgr_.host_kv_k_by_slot(0) != nullptr && cursor_slot > 512U) {
                const uint32_t cold_slots = std::min<uint32_t>(168U, cursor_slot - 512U);
                if (cold_slots >= 32U) {
                    prefill_cold_alias_start_slot_ = cursor_slot - cold_slots;
                    auto* cold_base = static_cast<uint8_t*>(
                        expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(prefill_cold_alias_start_slot_)));
                    prefill_pipeline_.bind_external_cold_kv_slab(
                        cold_base, static_cast<std::size_t>(cold_slots) * kTrunkExpertStrideBytes, &cpu_pool_);
                }
            }
        } else if (prefill_pipeline_.is_initialized()) {
            prefill_pipeline_.bind_external_cold_kv_slab(nullptr, 0ULL, &cpu_pool_);
        }

        h_slot_gate_up_views_.resize(expert_cache_.total_slots());
        h_slot_down_views_.resize(expert_cache_.total_slots());
        for (uint32_t s = 0; s < expert_cache_.total_slots(); ++s) {
            h_slot_gate_up_views_[s] = expert_cache_.slot_gate_up_view(static_cast<int32_t>(s));
            h_slot_down_views_[s] = expert_cache_.slot_down_view(static_cast<int32_t>(s));
        }

        if (!bind_all_dense_weights(d_ple_vk_fused, err_out)) {
            release();
            return false;
        }
        if (!reload_static_cache(err_out)) {
            release();
            return false;
        }

        if (!cfg.mmproj_path.empty() && cfg.vision_mode != VisionMode::kOff) {
            if (!vision_encoder_.load_mmproj_gguf(cfg.mmproj_path, err_out)) {
                release();
                return false;
            }
        }

        initialized_ = true;
        if (!reset_session()) {
            release();
            return set_err(err_out, "Failed initial Engine::reset_session()");
        }

        if (cfg.pre_capture_hip_graphs) {
            const bool want_seg = (active_mode_ == SchedMode::kZeroSyncSegmented);
            for (uint32_t kt = 1U; kt <= kMaxVerifyTokens; ++kt) {
                const bool ok = want_seg ? ensure_segmented_graphs(0U, kt, err_out)
                                         : ensure_full_graph(0U, kt, err_out);
                if (!ok) {
                    release();
                    return false;
                }
            }
        }
        return true;
    }

    bool reset_session() noexcept {
        if (!initialized_) {
            return false;
        }
        (void)expert_cache_.flush_async_replacement();
        if (in_prefill_session_ || active_evict_start_slot_ != 0xffffffffU) {
            in_prefill_session_ = false;
            prefill_session_need_cold_kv_ = false;
            prefill_session_has_counts_ = false;
            prefill_session_expert_counts_.fill(0U);
            if (active_evict_start_slot_ != 0xffffffffU) {
                (void)expert_cache_.refill_evicted_tail_slots(
                    &pack_, trunk_arena_.is_loaded() ? &trunk_arena_ : nullptr);
                active_evict_start_slot_ = 0xffffffffU;
            }
        }
        last_prefill_h_nextn_dev_ = nullptr;
        if (prefill_pipeline_.is_initialized()) {
            prefill_pipeline_.bind_external_cold_kv_slab(nullptr, 0U, nullptr);
        }
        if (!state_mgr_.reset(stream_compute_)) {
            return false;
        }
        for (auto& gs : gdn_states_) {
            if (gs.reset(stream_compute_) != hipSuccess) {
                return false;
            }
        }
        if (ple_state_.reset(stream_compute_) != hipSuccess) {
            return false;
        }
        prefill_rb1_valid_ = false;
        rope_pos_delta_ = 0;
        session_has_vision_ = false;
        host_kv_synced_len_ = 0U;
        mtp_host_kv_synced_len_ = 0U;
        if (prefill_state_vram_.device_base() != nullptr && prefill_state_vram_.used() > 0U) {
            if (hipMemsetAsync(prefill_state_vram_.device_base(), 0,
                               prefill_state_vram_.used(), stream_compute_) != hipSuccess) {
                return false;
            }
        }
        prefill_views_.ple_state.prev_tok_minus2 = -1;
        prefill_views_.ple_state.prev_tok_minus1 = -1;
        for (uint32_t q = 0; q < state_mgr_.num_qsa_layers(); ++q) {
            auto& kv = qsa_kv_views_[q];
            if (hipMemsetAsync(kv.d_idx_k_raw, 0,
                               static_cast<std::size_t>(kv.idx_raw_cap) * kIndexerDim * sizeof(fp16_t),
                               stream_compute_) != hipSuccess ||
                hipMemsetAsync(kv.d_idx_pos_4d, 0,
                               static_cast<std::size_t>(kv.idx_raw_cap) * 4ULL * sizeof(int32_t),
                               stream_compute_) != hipSuccess) {
                return false;
            }
        }
        if (hipStreamSynchronize(stream_compute_) != hipSuccess) {
            return false;
        }
        if (!doorbells_.reset()) {
            return false;
        }
        if (use_rebar_io_) {
            doorbell_cpu_post_u64_rebar(&h_rebar_ple_box_->cpu_done_seq, 0ULL);
        } else {
            std::atomic_ref<uint64_t>(h_rebar_ple_box_->cpu_done_seq)
                .store(0ULL, std::memory_order_release);
        }
        return true;
    }

    void run_cpu_moe_avx2_unweighted_prefill(const ExpertViewPair* views,
                                             uint32_t n_experts,
                                             const float* h_x,
                                             uint32_t n_tokens,
                                             float* h_u_out) noexcept {
        auto quant_f16d_rne = [](const float* src, uint32_t cols, int8_t* qs, float* ds) {
            const uint32_t n_blk = cols / 32U;
            for (uint32_t b = 0; b < n_blk; ++b) {
                const float* sb = src + b * 32U;
                float amax = 0.0f;
                for (uint32_t i = 0; i < 32U; ++i) amax = std::max(amax, std::fabs(sb[i]));
                ds[b] = fp16_t::from_f32(amax / 127.0f).to_f32();
                const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
                for (uint32_t i = 0; i < 32U; ++i) {
                    qs[b * 32U + i] = static_cast<int8_t>(std::nearbyint(sb[i] * id));
                }
            }
        };
        auto dot_avx2_exact = [](const int8_t* wq, const fp16_t* wd,
                                 const int8_t* xq, const float* xd, uint32_t n_blk) -> float {
#if defined(__AVX2__) && defined(__FMA__)
            __m256 acc = _mm256_setzero_ps();
            const __m128i ones = _mm_set1_epi16(1);
            for (uint32_t b = 0; b < n_blk; ++b) {
                const __m256 d = _mm256_set1_ps(wd[b].to_f32() * xd[b]);
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32U));
                const __m256i vy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32U));
                const __m128i xl = _mm256_castsi256_si128(vx);
                const __m128i xh = _mm256_extracti128_si256(vx, 1);
                const __m128i yl = _mm256_castsi256_si128(vy);
                const __m128i yh = _mm256_extracti128_si256(vy, 1);
                const __m128i dl = _mm_madd_epi16(ones, _mm_maddubs_epi16(_mm_sign_epi8(xl, xl), _mm_sign_epi8(yl, xl)));
                const __m128i dh = _mm_madd_epi16(ones, _mm_maddubs_epi16(_mm_sign_epi8(xh, xh), _mm_sign_epi8(yh, xh)));
                const __m256 q = _mm256_cvtepi32_ps(_mm256_set_m128i(dh, dl));
                acc = _mm256_fmadd_ps(d, q, acc);
            }
            __m128 r = _mm_add_ps(_mm256_extractf128_ps(acc, 1), _mm256_castps256_ps128(acc));
            r = _mm_add_ps(r, _mm_movehl_ps(r, r));
            r = _mm_add_ss(r, _mm_movehdup_ps(r));
            return _mm_cvtss_f32(r);
#else
            float acc[8]{};
            for (uint32_t b = 0; b < n_blk; ++b) {
                const float d = wd[b].to_f32() * xd[b];
                for (uint32_t l = 0; l < 8U; ++l) {
                    int32_t s4 = 0;
                    for (uint32_t j = 0; j < 4U; ++j) {
                        s4 += int32_t(wq[b * 32U + l * 4U + j]) * int32_t(xq[b * 32U + l * 4U + j]);
                    }
                    acc[l] = std::fma(d, static_cast<float>(s4), acc[l]);
                }
            }
            return ((acc[4] + acc[0]) + (acc[6] + acc[2])) + ((acc[5] + acc[1]) + (acc[7] + acc[3]));
#endif
        };

        alignas(64) int8_t x_qs[kMaxVerifyTokens][kHiddenDim]{};
        alignas(64) float x_d[kMaxVerifyTokens][kHiddenDim / 32U]{};
        for (uint32_t t = 0; t < n_tokens; ++t) {
            quant_f16d_rne(h_x + static_cast<std::size_t>(t) * kHiddenDim, kHiddenDim, x_qs[t], x_d[t]);
        }

        alignas(64) float gu_out[kMaxVerifyTokens][2U * kExpertFfnDim]{};
        alignas(64) int8_t h_qs[kMaxVerifyTokens][kExpertFfnDim]{};
        alignas(64) float h_d[kMaxVerifyTokens][kExpertFfnDim / 32U]{};

        for (uint32_t m = 0; m < n_experts; ++m) {
            const Q8_0SView& gu = views[m].first;
            const Q8_0SView& dn = views[m].second;
            float* m_out = h_u_out + static_cast<std::size_t>(m) * n_tokens * kHiddenDim;

            struct GuCtx {
                const Q8_0SView* w;
                const int8_t (*xq)[kHiddenDim];
                const float (*xd)[kHiddenDim / 32U];
                float (*out)[2U * kExpertFfnDim];
                uint32_t nt;
                decltype(dot_avx2_exact) dot_fn;
            } gctx{&gu, x_qs, x_d, gu_out, n_tokens, dot_avx2_exact};

            cpu_pool_.run_tiles(
                [](uint32_t tile, uint32_t, bool, void* p) {
                    auto* c = static_cast<GuCtx*>(p);
                    const uint32_t r0 = tile * 32U;
                    const uint32_t r1 = std::min<uint32_t>(r0 + 32U, 2U * kExpertFfnDim);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const int8_t* wq = c->w->qs_plane + static_cast<std::size_t>(r) * kHiddenDim;
                        const fp16_t* wd = c->w->d_plane + static_cast<std::size_t>(r) * 64U;
                        for (uint32_t t = 0; t < c->nt; ++t) {
                            c->out[t][r] = c->dot_fn(wq, wd, c->xq[t], c->xd[t], 64U);
                        }
                    }
                },
                &gctx, 32U);

            for (uint32_t t = 0; t < n_tokens; ++t) {
                float h_f[kExpertFfnDim];
                for (uint32_t j = 0; j < kExpertFfnDim; ++j) {
                    const uint32_t tile = j >> 4U;
                    const uint32_t lane = j & 15U;
                    const float g = gu_out[t][tile * 32U + lane];
                    const float u = gu_out[t][tile * 32U + 16U + lane];
                    h_f[j] = (g / (1.0f + std::exp(-g))) * u;
                }
                quant_f16d_rne(h_f, kExpertFfnDim, h_qs[t], h_d[t]);
            }

            struct DnCtx {
                const Q8_0SView* w;
                const int8_t (*hq)[kExpertFfnDim];
                const float (*hd)[kExpertFfnDim / 32U];
                float* out;
                uint32_t nt;
                decltype(dot_avx2_exact) dot_fn;
            } dctx{&dn, h_qs, h_d, m_out, n_tokens, dot_avx2_exact};

            cpu_pool_.run_tiles(
                [](uint32_t tile, uint32_t, bool, void* p) {
                    auto* c = static_cast<DnCtx*>(p);
                    const uint32_t r0 = tile * 64U;
                    const uint32_t r1 = std::min<uint32_t>(r0 + 64U, kHiddenDim);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const int8_t* wq = c->w->qs_plane + static_cast<std::size_t>(r) * kExpertFfnDim;
                        const fp16_t* wd = c->w->d_plane + static_cast<std::size_t>(r) * 16U;
                        for (uint32_t t = 0; t < c->nt; ++t) {
                            c->out[static_cast<std::size_t>(t) * kHiddenDim + r] =
                                c->dot_fn(wq, wd, c->hq[t], c->hd[t], 16U);
                        }
                    }
                },
                &dctx, 32U);
        }
    }

    hipError_t run_sync_moe_and_merge(uint32_t il,
                                      uint32_t n_tokens,
                                      const float* d_mixed,
                                      const float* d_logits,
                                      int32_t* d_topk_ids,
                                      float* d_topk_w,
                                      int8_t* d_x_qs,
                                      float* d_x_d,
                                      float* d_gu_tmp,
                                      int8_t* d_h_qs,
                                      float* d_h_d,
                                      float* d_gpu_moe,
                                      float* d_cpu_moe,
                                      const float* d_shexp_gated,
                                      float* d_ffn_out,
                                      const float* d_res_mid,
                                      const float* d_inject,
                                      float* d_res_out,
                                      PrefillGemmMode pmode) noexcept {
        const bool moe_f32_scale = pmode_moe_q8_f32d(pmode);
        const std::size_t vec_b = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_gpu_moe, 0, vec_b, stream_compute_));
        XCAL_HIP_RETURN_IF_ERR(hipMemsetAsync(d_cpu_moe, 0, vec_b, stream_compute_));
        XCAL_HIP_RETURN_IF_ERR(eng_moe_route_part_gpu(
            d_logits, n_tokens, expert_cache_.device_layer_slot_map(il),
            d_topk_ids, d_topk_w, d_sync_part_, pmode, stream_compute_));

        float h_x_slice[kMaxVerifyTokens * kHiddenDim]{};
        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
            h_x_slice, d_mixed, vec_b, hipMemcpyDeviceToHost, stream_compute_));
        XCAL_HIP_RETURN_IF_ERR(hipStreamSynchronize(stream_compute_));

        const bool any_gpu = (h_sync_part_->num_gpu_experts > 0U);
        const bool any_cpu = (h_sync_part_->num_cpu_experts > 0U);

        if (pmode != PrefillGemmMode::kDecodeExactFp32) {
            const uint32_t ng = h_sync_part_->num_gpu_experts;
            const uint32_t nc = h_sync_part_->num_cpu_experts;
            int32_t u_of_eid[kNumExperts];
            for (uint32_t e = 0; e < kNumExperts; ++e) u_of_eid[e] = -1;
            for (uint32_t m = 0; m < ng; ++m) u_of_eid[h_sync_part_->gpu_expert_ids[m]] = static_cast<int32_t>(m);
            for (uint32_t m = 0; m < nc; ++m) u_of_eid[h_sync_part_->cpu_expert_ids[m]] = static_cast<int32_t>(ng + m);

            int32_t h_rank_u[kMaxVerifyTokens * kNumExpertsUsed]{};
            for (uint32_t i = 0; i < n_tokens * kNumExpertsUsed; ++i) {
                h_rank_u[i] = u_of_eid[h_sync_part_->topk_ids[i]];
            }
            float* d_u_out = d_logits_;
            auto* d_rank_u = reinterpret_cast<int32_t*>(
                d_logits_ + MoeRoutePartition::kMaxUnique * kMaxVerifyTokens * kHiddenDim);
            XCAL_HIP_RETURN_IF_ERR(hipMemcpy(
                d_rank_u, h_rank_u, n_tokens * kNumExpertsUsed * sizeof(int32_t),
                hipMemcpyHostToDevice));

            if (any_gpu) {
                k_eng_avx2_quant_q8_rne<<<dim3(8U, n_tokens), dim3(256), 0, stream_compute_>>>(
                    d_mixed, kHiddenDim, d_x_qs, d_x_d);
                XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
                for (uint32_t m = 0; m < ng; ++m) {
                    const int32_t slot = h_sync_part_->gpu_vram_slots[m];
                    k_eng_avx2_q8s_dot<<<dim3((2U * kExpertFfnDim) / 32U, n_tokens), dim3(256), 0, stream_compute_>>>(
                        h_slot_gate_up_views_[static_cast<std::size_t>(slot)],
                        d_x_qs, d_x_d, d_gu_tmp);
                    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
                    XCAL_HIP_RETURN_IF_ERR(swiglu_tile16_quant_q8_gpu(
                        d_gu_tmp, n_tokens, kExpertFfnDim, nullptr, nullptr,
                        d_prefill_round_tmp_, stream_compute_));
                    k_eng_avx2_quant_q8_rne<<<dim3(2U, n_tokens), dim3(256), 0, stream_compute_>>>(
                        d_prefill_round_tmp_, kExpertFfnDim, d_h_qs, d_h_d);
                    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
                    k_eng_avx2_q8s_dot<<<dim3(kHiddenDim / 32U, n_tokens), dim3(256), 0, stream_compute_>>>(
                        h_slot_down_views_[static_cast<std::size_t>(slot)],
                        d_h_qs, d_h_d, d_u_out + static_cast<std::size_t>(m) * n_tokens * kHiddenDim);
                    XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
                }
            }
            if (any_cpu) {
                ExpertViewPair cviews[MoeRoutePartition::kMaxUnique]{};
                for (uint32_t m = 0; m < nc; ++m) {
                    const uint32_t eid = h_sync_part_->cpu_expert_ids[m];
                    if (trunk_arena_.is_loaded()) {
                        cviews[m] = {trunk_arena_.gate_up_view(il, eid), trunk_arena_.down_view(il, eid)};
                    } else {
                        cviews[m] = {pack_.trunk_expert_gate_up(il, eid), pack_.trunk_expert_down(il, eid)};
                    }
                }
                std::vector<float> h_cu(static_cast<std::size_t>(nc) * n_tokens * kHiddenDim);
                run_cpu_moe_avx2_unweighted_prefill(cviews, nc, h_x_slice, n_tokens, h_cu.data());
                XCAL_HIP_RETURN_IF_ERR(hipMemcpy(
                    d_u_out + static_cast<std::size_t>(ng) * n_tokens * kHiddenDim,
                    h_cu.data(), h_cu.size() * sizeof(float),
                    hipMemcpyHostToDevice));
            }
            k_eng_moe_rank_sum8<<<dim3(kHiddenDim / 256U, n_tokens), dim3(256), 0, stream_compute_>>>(
                d_u_out, d_rank_u, d_sync_part_->topk_weights, n_tokens, d_gpu_moe);
            XCAL_HIP_RETURN_IF_ERR(hipGetLastError());
            return moe_merge_gpu(
                d_gpu_moe, nullptr, d_shexp_gated, n_tokens, kHiddenDim,
                d_ffn_out, d_res_mid, d_inject, d_res_out, stream_compute_);
        }

        (void)moe_f32_scale;
        if (any_gpu) {
            XCAL_HIP_RETURN_IF_ERR(quantize_act_q8_gpu(
                d_mixed, n_tokens, kHiddenDim, d_x_qs, d_x_d, stream_compute_));
            for (uint32_t m = 0; m < h_sync_part_->num_gpu_experts; ++m) {
                const int32_t slot = h_sync_part_->gpu_vram_slots[m];
                const float* d_wm = d_sync_part_->gpu_weights + m * n_tokens;
                XCAL_HIP_RETURN_IF_ERR(swiglu_expert_q8s_gpu(
                    h_slot_gate_up_views_[static_cast<std::size_t>(slot)],
                    h_slot_down_views_[static_cast<std::size_t>(slot)],
                    d_x_qs, d_x_d, n_tokens, d_gu_tmp, d_h_qs, d_h_d,
                    d_gpu_moe, d_wm, /*accumulate=*/true, stream_compute_));
            }
        }
        if (any_cpu) {
            if (trunk_arena_.is_loaded()) {
                RoutedMoEBatch rbatch{};
                rbatch.n_tokens = n_tokens;
                rbatch.num_unique_experts = h_sync_part_->num_cpu_experts;
                for (uint32_t m = 0; m < h_sync_part_->num_cpu_experts; ++m) {
                    rbatch.expert_ids[m] = h_sync_part_->cpu_expert_ids[m];
                }
                std::memcpy(rbatch.weights.data(), h_sync_part_->cpu_weights,
                            static_cast<std::size_t>(h_sync_part_->num_cpu_experts) * n_tokens * sizeof(float));
                run_vnni_q8_moe_layer(
                    trunk_arena_, il, rbatch, h_x_slice, h_cpu_out_64b_.data(),
                    cpu_moe_ws_, cpu_pool_, false);
            } else {
                ExpertViewPair cviews[MoeRoutePartition::kMaxUnique]{};
                for (uint32_t m = 0; m < h_sync_part_->num_cpu_experts; ++m) {
                    const uint32_t eid = h_sync_part_->cpu_expert_ids[m];
                    cviews[m] = {pack_.trunk_expert_gate_up(il, eid), pack_.trunk_expert_down(il, eid)};
                }
                run_vnni_q8_moe_views(
                    cviews, h_sync_part_->cpu_weights, h_sync_part_->num_cpu_experts,
                    h_x_slice, n_tokens, h_cpu_out_64b_.data(), cpu_moe_ws_, cpu_pool_, false);
            }
            XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                d_cpu_moe, h_cpu_out_64b_.data(), vec_b, hipMemcpyHostToDevice, stream_compute_));
        }
        return moe_merge_gpu(
            any_gpu ? d_gpu_moe : nullptr, any_cpu ? d_cpu_moe : nullptr,
            d_shexp_gated, n_tokens, kHiddenDim, d_ffn_out,
            d_res_mid, d_inject, d_res_out, stream_compute_);
    }

    // M3.1 Synchronous 40-Layer Forward Step
    bool forward_step_sync(const int32_t* tokens,
                           uint32_t n_tokens,
                           bool compute_lm_head,
                           bool head_last_token_only,
                           bool defer_gdn_commit,
                           HcPrecisionMode hc_prec,
                           DecodeOutputs* out,
                           std::string* err_out,
                           PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32,
                           bool allow_lfu_update = false) {
        const uint64_t t0_ns = monotonic_raw_ns();
        const uint32_t start_pos = state_mgr_.seq_len();
        const int32_t prev_m2 = state_mgr_.prev_token_minus2();
        const int32_t prev_m1 = state_mgr_.prev_token_minus1();

        for (auto& gs : gdn_states_) {
            gs.replay_enabled = defer_gdn_commit;
            if (!defer_gdn_commit && gs.replay_pending > 0U) {
                if (gs.commit_pending(stream_compute_) != hipSuccess) {
                    return set_err(err_out, "commit_pending failed in forward_step_sync");
                }
            }
        }

        if (!host_embd_.lookup_token_embd(tokens, n_tokens, h_pinned_tok_staging_, nullptr)) {
            return set_err(err_out, "lookup_token_embd failed");
        }
        const uint64_t ple_t0 = monotonic_raw_ns();
        if (!host_embd_.lookup_ple_sync(
                tokens, n_tokens, prev_m2, prev_m1, h_pinned_ple_staging_, &cpu_pool_)) {
            return set_err(err_out, "lookup_ple_sync failed");
        }
        telemetry_.total_cpu_ple_ms += static_cast<double>(monotonic_raw_ns() - ple_t0) * 1e-6;

        const std::size_t emb_bytes = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
        if (hipMemcpyAsync(d_tok_embd_dev_, h_pinned_tok_staging_, emb_bytes,
                           hipMemcpyHostToDevice, stream_compute_) != hipSuccess ||
            hipMemcpyAsync(d_ple_embd_dev_, h_pinned_ple_staging_, emb_bytes,
                           hipMemcpyHostToDevice, stream_compute_) != hipSuccess ||
            hc_init_from_embd_gpu(d_tok_embd_dev_, n_tokens, d_res_ping_[0], stream_compute_) !=
                hipSuccess) {
            return set_err(err_out, "Failed initializing hc_init in forward_step_sync");
        }

        QsaMoEBackendConfig qsa_moe{};
        qsa_moe.h_gpu_hot_gate_up = h_slot_gate_up_views_.data();
        qsa_moe.h_gpu_hot_down = h_slot_down_views_.data();
        qsa_moe.h_pinned_part = h_sync_part_;
        qsa_moe.d_pinned_part = d_sync_part_;
        qsa_moe.cpu_expert_arena = trunk_arena_.is_loaded() ? &trunk_arena_ : nullptr;
        qsa_moe.pack_fallback = &pack_;
        qsa_moe.cpu_pool = &cpu_pool_;
        qsa_moe.cpu_moe_ws = &cpu_moe_ws_;

        const QsaGraphBucketSpec bspec = qsa_bucket_for_end_pos(start_pos + n_tokens);
        {
            DecodeStepCtlDev ctl{};
            ctl.start_pos = start_pos;
            ctl.n_tokens = n_tokens;
            ctl.rope_pos_delta = rope_pos_delta_;
            if (use_rebar_io_) {
#if defined(__x86_64__) || defined(_M_X64)
                _movdir64b(h_rebar_step_ctl_, &ctl);
                _mm_sfence();
#else
                *h_rebar_step_ctl_ = ctl;
#endif
            } else {
                std::memcpy(h_rebar_step_ctl_, &ctl, sizeof(ctl));
                std::atomic_thread_fence(std::memory_order_release);
            }
        }

        for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
            const float* d_in = d_res_ping_[il & 1U];
            float* d_out = d_res_ping_[(il + 1U) & 1U];
            if (is_gdn_layer(il)) {
                const uint32_t gs = static_cast<uint32_t>(gdn_slot_for_layer(il));
                if (pmode == PrefillGemmMode::kDecodeExactFp32) {
                    if (gdn_layer_forward_decode(
                            d_in, d_ple_embd_dev_, n_tokens, gdn_weights_[gs], gdn_states_[gs],
                            has_ple_inject(il) ? &ple_state_ : nullptr, gdn_ws_,
                            h_sync_part_, d_sync_part_, &pack_,
                            trunk_arena_.is_loaded() ? &trunk_arena_ : nullptr,
                            cpu_moe_ws_, cpu_pool_, d_out, kRmsNormEps, hc_prec, nullptr,
                            stream_compute_) != hipSuccess) {
                        return set_err(err_out, "gdn_layer_forward_decode failed at layer " + std::to_string(il));
                    }
                } else {
                    const auto& lw = gdn_weights_[gs];
                    const float* d_attn_in = d_in;
                    if (lw.has_ple) {
                        if (eng_ple_inject_l1_gpu(
                                d_in, d_ple_embd_dev_, n_tokens, lw.ple, ple_state_, gdn_ws_.ple_ws,
                                d_prefill_round_tmp_, gdn_ws_.d_res_tmp, nullptr, pmode,
                                stream_compute_) != hipSuccess) {
                            return set_err(err_out, "eng_ple_inject_l1_gpu failed");
                        }
                        d_attn_in = gdn_ws_.d_res_tmp;
                    }
                    const auto& ffn = lw.ffn;
                    if (eng_gdn_attn_sublayer_gpu(
                            d_attn_in, n_tokens, lw.hc_attn, lw.gdn, gdn_states_[gs], gdn_ws_,
                            d_prefill_round_tmp_, gdn_ws_.d_res_tmp, hc_prec, nullptr, pmode,
                            stream_compute_) != hipSuccess) {
                        return set_err(err_out, "sync prefill GDN attn failed");
                    }
                    if (eng_hc_mix_gpu(
                            gdn_ws_.d_res_tmp, n_tokens, ffn.hc_ffn, gdn_ws_.hc_ws,
                            gdn_ws_.d_mixed, gdn_ws_.d_inject, hc_prec, pmode, stream_compute_,
                            d_prefill_round_tmp_) != hipSuccess ||
                        eng_bf16_proj_gpu(
                            ffn.w_gate_inp_bf16, kNumExperts, kHiddenDim,
                            gdn_ws_.d_mixed, n_tokens, d_prefill_round_tmp_, gdn_ws_.d_logits,
                            pmode, stream_compute_) != hipSuccess ||
                        eng_shexp_bf16_gpu(
                            ffn.w_shexp_gate_up_bf16, ffn.w_shexp_down_bf16, ffn.w_shexp_gate_inp_f32,
                            gdn_ws_.d_mixed, n_tokens, d_prefill_round_tmp_,
                            gdn_ws_.d_gu_tmp, gdn_ws_.d_h_f32, gdn_ws_.d_shexp_gated,
                            pmode, stream_compute_) != hipSuccess ||
                        run_sync_moe_and_merge(
                            il, n_tokens, gdn_ws_.d_mixed, gdn_ws_.d_logits,
                            gdn_ws_.d_topk_ids, gdn_ws_.d_topk_w,
                            gdn_ws_.d_x_qs, gdn_ws_.d_x_d,
                            gdn_ws_.d_gu_tmp, gdn_ws_.d_h_qs, gdn_ws_.d_h_d,
                            gdn_ws_.d_gpu_moe, gdn_ws_.d_cpu_moe,
                            gdn_ws_.d_shexp_gated, gdn_ws_.d_ffn_out,
                            gdn_ws_.d_res_tmp, gdn_ws_.d_inject, d_out,
                            pmode) != hipSuccess) {
                        return set_err(err_out, "sync prefill GDN layer failed at " + std::to_string(il));
                    }
                }
            } else {
                const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(il));
                const auto& qw = qsa_weights_[qs];
                qsa_moe.d_vram_slot_map = expert_cache_.device_layer_slot_map(il);
                // Always route Sync QSA through the exact same `k_eng_qsa_*` kernels as
                // Zero-Sync Graph/Eager so K-norm/imRoPE/Flash-Decode codegen is bit-exact
                // (avoids 1-ULP FP16 rounding ties between duplicate TU compilations).
                if (launch_qsa_attn_sublayer_graph_gpu(
                        d_in, n_tokens, qw, qsa_kv_views_[qs], qsa_ws_, d_rebar_step_ctl_,
                        bspec, qsa_ws_.d_res_hc_mid, hc_prec, stream_compute_,
                        d_prefill_round_tmp_, pmode, /*stage_cold_host_kv=*/true, start_pos) != hipSuccess ||
                    eng_hc_mix_gpu(
                        qsa_ws_.d_res_hc_mid, n_tokens, qw.hc_ffn, qsa_ws_.hc_ws,
                        qsa_ws_.d_cur_mixed, qsa_ws_.d_hc_inject, hc_prec, pmode,
                        stream_compute_, d_prefill_round_tmp_) != hipSuccess ||
                    eng_bf16_proj_gpu(
                        qw.w_ffn_gate_inp_bf16, kNumExperts, kHiddenDim,
                        qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_, qsa_ws_.d_moe_logits,
                        pmode, stream_compute_) != hipSuccess ||
                    eng_shexp_bf16_gpu(
                        qw.w_shexp_gate_up_bf16, qw.w_shexp_down_bf16, qw.w_shexp_gate_inp_f32,
                        qsa_ws_.d_cur_mixed, n_tokens, d_prefill_round_tmp_,
                        qsa_ws_.d_gu_tmp, qsa_ws_.d_h_f32, qsa_ws_.d_shexp_gated,
                        pmode, stream_compute_) != hipSuccess ||
                    run_sync_moe_and_merge(
                        il, n_tokens, qsa_ws_.d_cur_mixed, qsa_ws_.d_moe_logits,
                        qsa_ws_.d_topk_ids, qsa_ws_.d_topk_weights,
                        qsa_ws_.d_x_qs, qsa_ws_.d_x_d,
                        qsa_ws_.d_gu_tmp, qsa_ws_.d_h_qs, qsa_ws_.d_h_d,
                        qsa_ws_.d_gpu_moe, qsa_ws_.d_cpu_moe,
                        qsa_ws_.d_shexp_gated, qsa_ws_.d_ffn_out,
                        qsa_ws_.d_res_hc_mid, qsa_ws_.d_hc_inject, d_out,
                        pmode) != hipSuccess) {
                    return set_err(err_out, "sync QSA layer failed at " + std::to_string(il));
                }
            }
            expert_cache_.record_routing(il, h_sync_part_->topk_ids, n_tokens * kNumExpertsUsed);
            if (h_sync_part_->num_cpu_experts == 0U) {
                ++telemetry_.fastpath_zero_miss_layers;
            } else {
                ++telemetry_.cold_miss_layers;
            }
        }

        if (compute_lm_head) {
            const uint32_t head_toks = head_last_token_only ? 1U : n_tokens;
            const float* d_head_in =
                head_last_token_only
                    ? (d_res_ping_[0] + static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth)
                    : d_res_ping_[0];
            if (emit_head_epilog_gpu(d_head_in, head_toks, false, stream_compute_) != hipSuccess) {
                return set_err(err_out, "emit_head_epilog_gpu failed in forward_step_sync");
            }
        }

        if (hipStreamSynchronize(stream_compute_) != hipSuccess) {
            return set_err(err_out, "hipStreamSynchronize failed in forward_step_sync");
        }
        if (!state_mgr_.advance(n_tokens, tokens, defer_gdn_commit ? n_tokens : 0U)) {
            return set_err(err_out, "StateManager::advance exceeded max_seq_len");
        }
        if (allow_lfu_update && online_lfu_) {
            (void)expert_cache_.step_maintenance(&pack_, &trunk_arena_);
        }

        const double step_ms = static_cast<double>(monotonic_raw_ns() - t0_ns) * 1e-6;
        if (compute_lm_head && !head_last_token_only) {
            ++telemetry_.decode_steps;
            telemetry_.decode_tokens += n_tokens;
            ++telemetry_.eager_steps;
            telemetry_.total_step_ms += step_ms;
            telemetry_.last_step_ms = step_ms;
        }
        return populate_outputs(n_tokens, compute_lm_head, head_last_token_only, out, err_out);
    }

    // M4.1 Zero-Sync Doorbell + Full-40L HIP Graph / Segmented Graph / Eager Forward Step
    bool forward_step_zerosync(const int32_t* tokens,
                               uint32_t n_tokens,
                               SchedMode mode,
                               bool compute_lm_head,
                               bool head_last_token_only,
                               bool defer_gdn_commit,
                               HcPrecisionMode hc_prec,
                               bool allow_lfu_update,
                               DecodeOutputs* out,
                               std::string* err_out,
                               PrefillGemmMode pmode = PrefillGemmMode::kDecodeExactFp32,
                               bool need_cold_kv_sync = false) {
        const uint64_t t0_ns = monotonic_raw_ns();
        const uint32_t start_pos = state_mgr_.seq_len();
        const uint32_t end_pos = start_pos + n_tokens;
        if (end_pos > state_mgr_.max_seq_len()) {
            return set_err(err_out, "Sequence position exceeds StateManager max_seq_len");
        }

        const int32_t prev_m2 = state_mgr_.prev_token_minus2();
        const int32_t prev_m1 = state_mgr_.prev_token_minus1();
        const QsaGraphBucketSpec bspec = qsa_bucket_for_end_pos(end_pos);

        const bool can_use_graph =
            !need_cold_kv_sync &&
            compute_lm_head && !head_last_token_only &&
            (pmode == PrefillGemmMode::kDecodeExactFp32) &&
            (hc_prec == HcPrecisionMode::kAutoLlamaCpp) &&
            (n_tokens >= 1U && n_tokens <= kMaxVerifyTokens) &&
            (mode == SchedMode::kZeroSyncGraph || mode == SchedMode::kZeroSyncSegmented);

        if (can_use_graph) {
            if (mode == SchedMode::kZeroSyncGraph) {
                if (!ensure_full_graph(bspec.bucket_id, n_tokens, err_out)) {
                    return false;
                }
            } else {
                if (!ensure_segmented_graphs(bspec.bucket_id, n_tokens, err_out)) {
                    return false;
                }
            }
        }

        // 1. CPU 0 fast token_embd lookup + 1-cacheline ReBAR DecodeStepCtlDev MOVDIR64B post
        if (!host_embd_.lookup_token_embd(tokens, n_tokens, h_pinned_tok_staging_, nullptr)) {
            return set_err(err_out, "lookup_token_embd failed");
        }
        const std::size_t emb_bytes = static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(float);
        if (use_rebar_io_) {
#if defined(__x86_64__) || defined(_M_X64)
            for (std::size_t off = 0; off < emb_bytes; off += 64U) {
                _movdir64b(reinterpret_cast<uint8_t*>(h_rebar_tok_embd_) + off,
                           reinterpret_cast<const uint8_t*>(h_pinned_tok_staging_) + off);
            }
#else
            std::memcpy(h_rebar_tok_embd_, h_pinned_tok_staging_, emb_bytes);
#endif
        } else {
            std::memcpy(h_rebar_tok_embd_, h_pinned_tok_staging_, emb_bytes);
        }

        DecodeStepCtlDev ctl{};
        ctl.start_pos = start_pos;
        ctl.n_tokens = n_tokens;
        ctl.rope_pos_delta = rope_pos_delta_;
        ctl.ple_ctl.conv_bank = ple_state_.conv_bank;
        ctl.ple_ctl.conv_read_slot = ple_state_.conv_read_slot;
        ctl.ple_ctl.update_state = 1U;
        ctl.gdn_ctl.replay_n_prefix = gdn_states_[0].replay_pending;
        ctl.gdn_ctl.stash_read_half = gdn_states_[0].stash_half;
        ctl.gdn_ctl.defer_commit = defer_gdn_commit ? 1U : 0U;
        ctl.gdn_ctl.conv_bank = gdn_states_[0].conv_bank;
        ctl.gdn_ctl.conv_read_slot = gdn_states_[0].conv_read_slot;
        ctl.gdn_ctl.update_state = 1U;
        if (use_rebar_io_) {
#if defined(__x86_64__) || defined(_M_X64)
            _movdir64b(h_rebar_step_ctl_, &ctl);
            _mm_sfence();
#else
            *h_rebar_step_ctl_ = ctl;
#endif
        } else {
            std::memcpy(h_rebar_step_ctl_, &ctl, sizeof(ctl));
            std::atomic_thread_fence(std::memory_order_release);
        }

        const uint64_t step_base = doorbells_.host_step_base_seq();

        auto service_doorbell_layer = [&](uint32_t il) -> bool {
            const uint64_t seq = doorbell_make_seq(step_base, il);
            LayerDoorbell* bell = doorbells_.host_bell(il);

            const uint64_t w0_ns = monotonic_raw_ns();
            if (!doorbell_cpu_wait_layer(bell, seq, /*use_umwait=*/true)) {
                return set_err(err_out,
                               "Zero-sync doorbell timeout/abort at layer " + std::to_string(il));
            }
            telemetry_.total_doorbell_wait_ms +=
                static_cast<double>(monotonic_raw_ns() - w0_ns) * 1e-6;

            const uint32_t n_miss = bell->n_miss_unique;
            if (n_miss == 0U) {
                ++telemetry_.fastpath_zero_miss_layers;
                return true;
            }

            ++telemetry_.cold_miss_layers;
            const uint64_t c0_ns = monotonic_raw_ns();
            const float* h_x = doorbells_.host_act(il)->x_f32;

            (void)pmode;
            if (trunk_arena_.is_loaded()) {
                RoutedMoEBatch batch{};
                batch.num_unique_experts = n_miss;
                batch.n_tokens = n_tokens;
                for (uint32_t m = 0; m < n_miss; ++m) {
                    batch.expert_ids[m] = bell->miss_expert_ids[m];
                    for (uint32_t t = 0; t < n_tokens; ++t) {
                        batch.weights[m * n_tokens + t] = bell->miss_weights[m * n_tokens + t];
                    }
                }
                run_vnni_q8_moe_layer(trunk_arena_, il, batch, h_x, h_cpu_out_64b_.data(),
                                      cpu_moe_ws_, cpu_pool_, /*accumulate_into_out=*/false);
            } else {
                ExpertViewPair views[MoeRoutePartition::kMaxUnique]{};
                for (uint32_t m = 0; m < n_miss; ++m) {
                    const uint32_t eid = bell->miss_expert_ids[m];
                    views[m] = {pack_.trunk_expert_gate_up(il, eid),
                                pack_.trunk_expert_down(il, eid)};
                }
                run_vnni_q8_moe_views(views, bell->miss_weights, n_miss, h_x, n_tokens,
                                      h_cpu_out_64b_.data(), cpu_moe_ws_, cpu_pool_, false);
            }
            const uint64_t c1_ns = monotonic_raw_ns();
            telemetry_.total_cpu_vnni_ms += static_cast<double>(c1_ns - c0_ns) * 1e-6;

            doorbell_cpu_post_reply_auto(
                doorbells_.rebar_host_reply(il), h_cpu_out_64b_.data(), emb_bytes, seq,
                doorbells_.uses_rebar_replies());
            telemetry_.total_rebar_post_ms +=
                static_cast<double>(monotonic_raw_ns() - c1_ns) * 1e-6;
            return true;
        };

        if (need_cold_kv_sync) {
            uint8_t* dma_base = static_cast<uint8_t*>(shared_dma_ring_.host_base());
            const std::size_t topk_bytes =
                static_cast<std::size_t>(n_tokens) * kIndexerTopKBlocks * sizeof(int32_t);
            const std::size_t vis_bytes =
                static_cast<std::size_t>(n_tokens) * kQsaMaxSelectedCells * sizeof(int32_t);
            const std::size_t ring_cap = shared_dma_ring_.capacity();
            const SharedDmaRingLayout ring_layout = compute_shared_dma_ring_layout(ring_cap);
            const std::size_t safe_bounce_bytes = ring_layout.valid ? ring_layout.cold_kv_bytes : 0ULL;
            int32_t* h_topk_pin =
                (dma_base && ring_layout.valid &&
                 align_up(topk_bytes, 256U) + align_up(vis_bytes, 256U) <= ring_layout.meta_bytes)
                    ? reinterpret_cast<int32_t*>(dma_base + ring_layout.meta_off)
                    : nullptr;
            int32_t* h_vis_pin =
                h_topk_pin ? reinterpret_cast<int32_t*>(
                                 reinterpret_cast<uint8_t*>(h_topk_pin) + align_up(topk_bytes, 256U))
                           : nullptr;

            const bool can_use_long_graph =
                compute_lm_head && !head_last_token_only &&
                (pmode == PrefillGemmMode::kDecodeExactFp32) &&
                (hc_prec == HcPrecisionMode::kAutoLlamaCpp) &&
                bspec.is_sparse &&
                (n_tokens >= 1U && n_tokens <= kMaxVerifyTokens) &&
                (mode == SchedMode::kZeroSyncGraph || mode == SchedMode::kZeroSyncSegmented) &&
                (d_decode_cold_kv_slab_ != nullptr) &&
                (h_topk_pin != nullptr && h_vis_pin != nullptr);

            if (can_use_long_graph) {
                if (!ensure_long_ctx_graphs(bspec.bucket_id, n_tokens, h_topk_pin, err_out)) {
                    return false;
                }
                const LongCtxGraphSet& lg = long_ctx_graphs_[bspec.bucket_id][n_tokens - 1U];
                if (hipGraphLaunch(lg.segs[0], stream_compute_) != hipSuccess) {
                    return set_err(err_out, "hipGraphLaunch failed for LongCtx Seg 0");
                }

                const uint64_t ple_t0 = monotonic_raw_ns();
                if (!host_embd_.dispatch_ple_async(
                        tokens, n_tokens, prev_m2, prev_m1, h_pinned_ple_staging_, cpu_pool_)) {
                    return set_err(err_out, "dispatch_ple_async failed");
                }
                host_embd_.wait_ple_async(cpu_pool_);
                doorbell_cpu_post_reply_auto(
                    h_rebar_ple_box_, h_pinned_ple_staging_, emb_bytes,
                    doorbell_make_seq(step_base, 0U), use_rebar_io_);
                telemetry_.total_cpu_ple_ms += static_cast<double>(monotonic_raw_ns() - ple_t0) * 1e-6;

                for (uint32_t il = 0; il < 3U; ++il) {
                    if (!service_doorbell_layer(il)) {
                        return false;
                    }
                }

                for (uint32_t qs = 0; qs < kNumBackboneQsaLayers; ++qs) {
                    const uint32_t q_il = qs * 4U + 3U;
                    if (hipStreamSynchronize(stream_compute_) != hipSuccess) {
                        return set_err(err_out, "LongCtx Graph sync failed before cold KV gather");
                    }
                    const fp16_t* eff_k = nullptr;
                    const fp16_t* eff_v = nullptr;
                    const hipError_t st = stage_qsa_cold_kv_host_fast(
                        n_tokens, qsa_kv_views_[qs], qsa_ws_, bspec, start_pos,
                        /*topk_already_in_pinned=*/true,
                        h_topk_pin, h_vis_pin, safe_bounce_bytes,
                        &cpu_pool_, &h_cold_kv_stage_scratch_,
                        &eff_k, &eff_v, stream_compute_);
                    if (st != hipSuccess) {
                        return set_err(err_out, "LongCtx stage_qsa_cold_kv_host_fast failed");
                    }
                    if (hipGraphLaunch(lg.segs[qs + 1U], stream_compute_) != hipSuccess) {
                        return set_err(err_out, "hipGraphLaunch failed for LongCtx Seg");
                    }
                    const uint32_t seg_end =
                        (qs + 1U < kNumBackboneQsaLayers) ? (q_il + 4U) : kNumBackboneLayers;
                    for (uint32_t il = q_il; il < seg_end; ++il) {
                        if (!service_doorbell_layer(il)) {
                            return false;
                        }
                    }
                }
                ++telemetry_.segmented_graph_launches;
            } else {
                auto enqueue_qsa_partA_and_d2h = [&](uint32_t q_il) -> hipError_t {
                    const uint32_t qs = static_cast<uint32_t>(qsa_slot_for_layer(q_il));
                    XCAL_HIP_RETURN_IF_ERR(launch_qsa_attn_partA_graph_gpu(
                        d_res_ping_[q_il & 1U], n_tokens, qsa_weights_[qs], qsa_kv_views_[qs],
                        qsa_ws_, d_rebar_step_ctl_, bspec, hc_prec, stream_compute_,
                        d_prefill_round_tmp_, pmode));
                    if (bspec.is_sparse && h_topk_pin != nullptr) {
                        XCAL_HIP_RETURN_IF_ERR(hipMemcpyAsync(
                            h_topk_pin, qsa_ws_.d_topk_pools, topk_bytes,
                            hipMemcpyDeviceToHost, stream_compute_));
                    }
                    return hipSuccess;
                };

                hipError_t st = hc_init_from_embd_gpu(
                    d_rebar_tok_embd_, n_tokens, d_res_ping_[0], stream_compute_);
                for (uint32_t il = 0; il < 3U && st == hipSuccess; ++il) {
                    st = emit_zerosync_layer_gpu(
                        il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                        hc_prec, /*use_rebar_async_ple=*/true, stream_compute_, pmode);
                }
                if (st == hipSuccess) {
                    st = enqueue_qsa_partA_and_d2h(3U);
                }
                if (st != hipSuccess) {
                    return set_err(err_out, "Long-ctx ZeroSync Segment 0 launch failed");
                }

                const uint64_t ple_t0 = monotonic_raw_ns();
                if (!host_embd_.dispatch_ple_async(
                        tokens, n_tokens, prev_m2, prev_m1, h_pinned_ple_staging_, cpu_pool_)) {
                    return set_err(err_out, "dispatch_ple_async failed");
                }
                host_embd_.wait_ple_async(cpu_pool_);
                doorbell_cpu_post_reply_auto(
                    h_rebar_ple_box_, h_pinned_ple_staging_, emb_bytes,
                    doorbell_make_seq(step_base, 0U), use_rebar_io_);
                telemetry_.total_cpu_ple_ms += static_cast<double>(monotonic_raw_ns() - ple_t0) * 1e-6;

                for (uint32_t il = 0; il < 3U; ++il) {
                    if (!service_doorbell_layer(il)) {
                        return false;
                    }
                }

                for (uint32_t qs = 0; qs < kNumBackboneQsaLayers; ++qs) {
                    const uint32_t q_il = qs * 4U + 3U;
                    if (hipStreamSynchronize(stream_compute_) != hipSuccess) {
                        return set_err(err_out, "Long-ctx ZeroSync sync failed before cold KV gather");
                    }
                    const fp16_t* eff_k = nullptr;
                    const fp16_t* eff_v = nullptr;
                    st = stage_qsa_cold_kv_host_fast(
                        n_tokens, qsa_kv_views_[qs], qsa_ws_, bspec, start_pos,
                        /*topk_already_in_pinned=*/(h_topk_pin != nullptr),
                        h_topk_pin, h_vis_pin, safe_bounce_bytes,
                        &cpu_pool_, &h_cold_kv_stage_scratch_,
                        &eff_k, &eff_v, stream_compute_);
                    if (st == hipSuccess) {
                        st = emit_qsa_layer_partB_and_ffn_zerosync_gpu(
                            q_il, d_res_ping_[q_il & 1U], n_tokens, bspec, eff_k, eff_v,
                            d_res_ping_[(q_il + 1U) & 1U], hc_prec, stream_compute_, pmode);
                    }
                    const uint32_t seg_end = (qs + 1U < kNumBackboneQsaLayers) ? (q_il + 4U) : kNumBackboneLayers;
                    for (uint32_t il = q_il + 1U; il < seg_end && st == hipSuccess; ++il) {
                        st = emit_zerosync_layer_gpu(
                            il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                            hc_prec, /*use_rebar_async_ple=*/true, stream_compute_, pmode);
                    }
                    if (st == hipSuccess) {
                        if (qs + 1U < kNumBackboneQsaLayers) {
                            st = enqueue_qsa_partA_and_d2h(q_il + 4U);
                        } else if (compute_lm_head) {
                            const uint32_t head_toks = head_last_token_only ? 1U : n_tokens;
                            const float* d_head_in =
                                head_last_token_only
                                    ? (d_res_ping_[0] +
                                       static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth)
                                    : d_res_ping_[0];
                            st = emit_head_epilog_gpu(d_head_in, head_toks, true, stream_compute_);
                        } else {
                            k_doorbell_advance_step<<<dim3(1), dim3(32), 0, stream_compute_>>>(
                                doorbells_.device_step_base_seq(), kDoorbellStepStride);
                            st = hipGetLastError();
                        }
                    }
                    if (st != hipSuccess) {
                        return set_err(err_out, "Long-ctx ZeroSync segment launch failed");
                    }
                    for (uint32_t il = q_il; il < seg_end; ++il) {
                        if (!service_doorbell_layer(il)) {
                            return false;
                        }
                    }
                }
                if (compute_lm_head && !head_last_token_only) {
                    ++telemetry_.eager_steps;
                }
            }
        } else {
            if (can_use_graph && mode == SchedMode::kZeroSyncGraph) {
                if (hipGraphLaunch(full_graphs_[bspec.bucket_id][n_tokens - 1U], stream_compute_) !=
                    hipSuccess) {
                    return set_err(err_out, "hipGraphLaunch failed for Full-40L Graph");
                }
                ++telemetry_.full_graph_launches;
            } else if (can_use_graph && mode == SchedMode::kZeroSyncSegmented) {
                const SegmentedGraphSet& sg = seg_graphs_[bspec.bucket_id][n_tokens - 1U];
                if (hipGraphLaunch(sg.prolog, stream_compute_) != hipSuccess) {
                    return set_err(err_out, "hipGraphLaunch failed on Segmented prolog");
                }
                for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
                    if (hipGraphLaunch(sg.layers[il], stream_compute_) != hipSuccess) {
                        return set_err(err_out, "hipGraphLaunch failed on Segmented layer");
                    }
                }
                if (hipGraphLaunch(sg.epilog, stream_compute_) != hipSuccess) {
                    return set_err(err_out, "hipGraphLaunch failed on Segmented epilog");
                }
                ++telemetry_.segmented_graph_launches;
            } else {
                hipError_t st = hc_init_from_embd_gpu(
                    d_rebar_tok_embd_, n_tokens, d_res_ping_[0], stream_compute_);
                for (uint32_t il = 0; il < kNumBackboneLayers && st == hipSuccess; ++il) {
                    st = emit_zerosync_layer_gpu(
                        il, d_res_ping_[il & 1U], n_tokens, bspec, d_res_ping_[(il + 1U) & 1U],
                        hc_prec, /*use_rebar_async_ple=*/true, stream_compute_, pmode);
                }
                if (st == hipSuccess) {
                    if (compute_lm_head) {
                        const uint32_t head_toks = head_last_token_only ? 1U : n_tokens;
                        const float* d_head_in =
                            head_last_token_only
                                ? (d_res_ping_[0] +
                                   static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth)
                                : d_res_ping_[0];
                        st = emit_head_epilog_gpu(d_head_in, head_toks, true, stream_compute_);
                    } else {
                        k_doorbell_advance_step<<<dim3(1), dim3(32), 0, stream_compute_>>>(
                            doorbells_.device_step_base_seq(), kDoorbellStepStride);
                        st = hipGetLastError();
                    }
                }
                if (st != hipSuccess) {
                    return set_err(err_out, "ZeroSync Eager GPU launch failed");
                }
                if (compute_lm_head && !head_last_token_only) {
                    ++telemetry_.eager_steps;
                }
            }

            const uint64_t ple_t0 = monotonic_raw_ns();
            if (!host_embd_.dispatch_ple_async(
                    tokens, n_tokens, prev_m2, prev_m1, h_pinned_ple_staging_, cpu_pool_)) {
                return set_err(err_out, "dispatch_ple_async failed");
            }
            host_embd_.wait_ple_async(cpu_pool_);
            doorbell_cpu_post_reply_auto(
                h_rebar_ple_box_, h_pinned_ple_staging_, emb_bytes,
                doorbell_make_seq(step_base, 0U), use_rebar_io_);
            telemetry_.total_cpu_ple_ms += static_cast<double>(monotonic_raw_ns() - ple_t0) * 1e-6;

            for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
                if (!service_doorbell_layer(il)) {
                    return false;
                }
            }
        }

        // 5. Update host state mirrors & record LFU EMA behind GPU's 510 MiB LM Head execution!
        doorbells_.advance_host_step();
        ple_state_.conv_bank ^= 1U;
        ple_state_.conv_read_slot = 0U;
        for (auto& gs : gdn_states_) {
            gs.conv_bank ^= 1U;
            gs.conv_read_slot = 0U;
            gs.replay_enabled = true;
            if (defer_gdn_commit) {
                gs.stash_half ^= 1U;
                gs.replay_pending = n_tokens;
            } else {
                gs.replay_pending = 0U;
            }
        }

        if (hipStreamSynchronize(stream_compute_) != hipSuccess) {
            return set_err(err_out, "hipStreamSynchronize failed at end of Zero-Sync step");
        }
        // Read non-coherent kCachedDma h_pinned_topk_ids_ strictly AFTER stream_compute_ sync
        // so GPU GL2 writes for all 40 layers are 100% flushed to host RAM (fixes Gate 2 race).
        for (uint32_t il = 0; il < kNumBackboneLayers; ++il) {
            const int32_t* tk_il =
                h_pinned_topk_ids_ +
                static_cast<std::size_t>(il) * (kMaxVerifyTokens * kNumExpertsUsed);
            expert_cache_.record_routing(il, tk_il, n_tokens * kNumExpertsUsed);
        }
        if (!state_mgr_.advance(n_tokens, tokens, defer_gdn_commit ? n_tokens : 0U)) {
            return set_err(err_out, "StateManager::advance failed");
        }

        // 6. Between-step non-blocking stream_sdma online LFU replacement (0 GPU stall!)
        if (allow_lfu_update && online_lfu_) {
            (void)expert_cache_.step_maintenance(&pack_, &trunk_arena_);
        }

        const double step_ms = static_cast<double>(monotonic_raw_ns() - t0_ns) * 1e-6;
        if (compute_lm_head && !head_last_token_only) {
            ++telemetry_.decode_steps;
            telemetry_.decode_tokens += n_tokens;
            telemetry_.total_step_ms += step_ms;
            telemetry_.last_step_ms = step_ms;
        }
        return populate_outputs(n_tokens, compute_lm_head, head_last_token_only, out, err_out);
    }

    bool populate_outputs(uint32_t n_tokens,
                          bool compute_lm_head,
                          bool head_last_token_only,
                          DecodeOutputs* out,
                          std::string* err_out) {
        if (out == nullptr) {
            return true;
        }
        const uint32_t head_toks = head_last_token_only ? 1U : n_tokens;
        const float* d_nextn_src =
            head_last_token_only
                ? (d_res_ping_[0] + static_cast<std::size_t>(n_tokens - 1U) * kHcTotalWidth)
                : d_res_ping_[0];

        out->d_h_nextn = d_nextn_src;
        out->d_result_norm = compute_lm_head ? d_result_norm_ : nullptr;
        out->d_logits = compute_lm_head ? d_logits_ : nullptr;
        out->d_greedy_tokens = compute_lm_head ? d_pinned_greedy_toks_ : nullptr;

        auto d2h_bounced = [&](void* h_dst, const void* d_src, std::size_t nbytes,
                               const char* msg) -> bool {
            if (nbytes == 0U) return true;
            if (shared_dma_ring_.host_base() == nullptr) {
                if (hipMemcpy(h_dst, d_src, nbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return set_err(err_out, msg);
                }
                return true;
            }
            uint8_t* dma_base = static_cast<uint8_t*>(shared_dma_ring_.host_base());
            const std::size_t ring_cap = shared_dma_ring_.capacity();
            const SharedDmaRingLayout ring_layout = compute_shared_dma_ring_layout(ring_cap);
            uint8_t* bounce = dma_base;
            std::size_t bcap = std::min<std::size_t>(kTrunkExpertStrideBytes, ring_cap);
            if (ring_layout.valid) {
                // Strictly disjoint Slice 2 [d2h_off, meta_off): zero overlap with LFU Slice 0,
                // decode cold-KV bounce Slice 1, or meta tail Slice 3.
                bounce = dma_base + ring_layout.d2h_off;
                bcap = ring_layout.d2h_bytes;
            } else {
                (void)expert_cache_.flush_async_replacement();
            }
            auto* dst_b = static_cast<uint8_t*>(h_dst);
            const auto* src_b = static_cast<const uint8_t*>(d_src);
            std::size_t off = 0U;
            while (off < nbytes) {
                const std::size_t step = std::min(bcap, nbytes - off);
                if (hipMemcpyAsync(bounce, src_b + off, step, hipMemcpyDeviceToHost,
                                   stream_compute_) != hipSuccess ||
                    hipStreamSynchronize(stream_compute_) != hipSuccess) {
                    return set_err(err_out, msg);
                }
                std::memcpy(dst_b + off, bounce, step);
                off += step;
            }
            return true;
        };

        if (out->h_nextn != nullptr) {
            if (!d2h_bounced(out->h_nextn, d_nextn_src,
                             static_cast<std::size_t>(head_toks) * kHcTotalWidth * sizeof(float),
                             "Failed D2H copy of h_nextn")) {
                return false;
            }
        }
        if (compute_lm_head && out->h_result_norm != nullptr) {
            if (!d2h_bounced(out->h_result_norm, d_result_norm_,
                             static_cast<std::size_t>(head_toks) * kHiddenDim * sizeof(float),
                             "Failed D2H copy of result_norm")) {
                return false;
            }
        }
        if (compute_lm_head && out->h_logits != nullptr) {
            if (!d2h_bounced(out->h_logits, d_logits_,
                             static_cast<std::size_t>(head_toks) * kVocabSize * sizeof(float),
                             "Failed D2H copy of logits")) {
                return false;
            }
        }
        if (compute_lm_head && out->h_greedy_tokens != nullptr) {
            std::memcpy(out->h_greedy_tokens, h_pinned_greedy_toks_, head_toks * sizeof(int32_t));
        }
        return true;
    }
};

// ============================================================================
// 6. Public Engine Interface Implementation
// ============================================================================

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

bool Engine::init(const EngineConfig& cfg, std::string* err_out) {
    return impl_->init(cfg, err_out);
}

void Engine::release() noexcept {
    impl_->release();
}

bool Engine::is_initialized() const noexcept {
    return impl_->initialized_;
}

bool Engine::reset_session() noexcept {
    impl_->host_kv_synced_len_ = 0U;
    impl_->mtp_host_kv_synced_len_ = 0U;
    return impl_->reset_session();
}

bool Engine::set_sched_mode(SchedMode mode, std::string* err_out) noexcept {
    if (!impl_->initialized_) {
        return set_err(err_out, "Engine not initialized");
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    impl_->active_mode_ =
        (mode == SchedMode::kAutoFastest) ? impl_->default_fastest_mode_ : mode;
    if (impl_->active_mode_ == SchedMode::kSync) {
        impl_->online_lfu_ = false;
    }
    return true;
}

SchedMode Engine::active_sched_mode() const noexcept {
    return impl_->active_mode_;
}

void Engine::set_default_fastest_mode(SchedMode mode) noexcept {
    if (mode == SchedMode::kZeroSyncGraph ||
        mode == SchedMode::kZeroSyncSegmented ||
        mode == SchedMode::kZeroSyncEager) {
        impl_->default_fastest_mode_ = mode;
        if (impl_->cfg_.sched_mode == SchedMode::kAutoFastest) {
            impl_->active_mode_ = mode;
        }
    }
}

void Engine::set_online_lfu_enabled(bool enabled) noexcept {
    (void)impl_->expert_cache_.flush_async_replacement();
    impl_->online_lfu_ = enabled && (impl_->active_mode_ != SchedMode::kSync);
}

bool Engine::online_lfu_enabled() const noexcept {
    return impl_->online_lfu_;
}

bool Engine::reload_static_expert_cache(std::string* err_out) {
    return impl_->reload_static_cache(err_out);
}

void Engine::begin_prefill_session(bool need_cold_kv, uint32_t span_len) noexcept {
    if (!impl_->initialized_ || impl_->in_prefill_session_) {
        return;
    }
    impl_->in_prefill_session_ = true;
    impl_->prefill_session_need_cold_kv_ = need_cold_kv;
    impl_->prefill_session_has_counts_ = false;
    impl_->prefill_session_expert_counts_.fill(0U);
    impl_->active_evict_start_slot_ = 0xffffffffU;
    (void)impl_->expert_cache_.flush_async_replacement();
    impl_->prefill_pipeline_.bind_external_cold_kv_slab(nullptr, 0U, nullptr);
    auto bind_static_cold_slab = [&]() noexcept -> bool {
        if (!need_cold_kv || impl_->state_mgr_.host_kv_k_by_slot(0) == nullptr) {
            return false;
        }
        if (impl_->prefill_cold_alias_start_slot_ < impl_->prefill_alias_start_slot_) {
            const uint32_t cold_slots =
                impl_->prefill_alias_start_slot_ - impl_->prefill_cold_alias_start_slot_;
            auto* cold_base = static_cast<uint8_t*>(
                impl_->expert_cache_.slot_raw_device_ptr(
                    static_cast<int32_t>(impl_->prefill_cold_alias_start_slot_)));
            impl_->prefill_pipeline_.bind_external_cold_kv_slab(
                cold_base, static_cast<std::size_t>(cold_slots) * kTrunkExpertStrideBytes,
                &impl_->cpu_pool_);
            return true;
        }
        return false;
    };
    if (impl_->streamer_alias_slots_ > 0U &&
        impl_->prefill_pipeline_.config().defer_streamer_vram_bind &&
        impl_->prefill_pipeline_.config().defer_scratch_vram_bind) {
        const auto& pfc = impl_->prefill_pipeline_.config();
        const uint32_t total_ec = impl_->expert_cache_.total_slots();
        const uint32_t eff_span = (span_len > 0U) ? span_len : pfc.max_macro_tokens;
        const bool use_cpu_cold_small =
            (eff_span <= 256U) && impl_->trunk_arena_.is_loaded() && impl_->cpu_pool_.is_running();
        const uint32_t eff_chunk = use_cpu_cold_small
            ? ((eff_span <= 64U) ? 64U : std::min<uint32_t>(pfc.max_chunk_tokens, 256U))
            : pfc.max_chunk_tokens;
        const uint32_t eff_ctx = use_cpu_cold_small
            ? std::min<uint32_t>(
                  pfc.max_ctx,
                  std::max<uint32_t>(4096U, ((impl_->state_mgr_.seq_len() + eff_span + 319U) & ~255U)))
            : pfc.max_ctx;
        uint32_t eff_macro = eff_chunk;
        if (eff_span > pfc.max_chunk_tokens) {
            const uint32_t aligned_span = static_cast<uint32_t>(
                align_up(static_cast<std::size_t>(eff_span), 1024ULL));
            const uint32_t max_macro_cap = std::max<uint32_t>(eff_chunk, pfc.max_macro_tokens);
            eff_macro = std::clamp<uint32_t>(aligned_span, eff_chunk, max_macro_cap);
        }
        const uint32_t epv = (eff_span <= 64U) ? 12U :
            ((eff_span <= pfc.max_chunk_tokens) ? 24U :
             ((eff_span > 4096U && eff_span <= 12288U) ? 48U : pfc.streamer_experts_per_vbuf));
        const uint32_t n_vbufs = impl_->prefill_pipeline_.moe_streamer().num_vram_bufs();
        const uint32_t need_st = use_cpu_cold_small ? 0U : (n_vbufs * epv);
        const std::size_t sc_need_b =
            PrefillPipeline::required_external_scratch_bytes(pfc, eff_chunk, eff_ctx, eff_macro);
        const uint32_t need_sc = static_cast<uint32_t>(
            (sc_need_b + kTrunkExpertStrideBytes - 1ULL) / kTrunkExpertStrideBytes);
        uint32_t cursor = total_ec;
        bool dyn_ok = (cursor > need_st + need_sc + 64U);
        if (dyn_ok) {
            if (need_st > 0U) {
                cursor -= need_st;
                auto* st_base = static_cast<uint8_t*>(
                    impl_->expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(cursor)));
                if (!impl_->prefill_pipeline_.bind_external_streamer_vram(
                        st_base, static_cast<std::size_t>(need_st) * kTrunkExpertStrideBytes, epv)) {
                    dyn_ok = false;
                }
            }
            if (dyn_ok) {
                cursor -= need_sc;
                auto* sc_base = static_cast<uint8_t*>(
                    impl_->expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(cursor)));
                if (!impl_->prefill_pipeline_.bind_external_scratch_vram(
                        sc_base, static_cast<std::size_t>(need_sc) * kTrunkExpertStrideBytes,
                        eff_macro, eff_chunk, eff_ctx)) {
                    dyn_ok = false;
                }
            }
        }
        if (dyn_ok) {
            bool cold_bound = false;
            if (need_cold_kv && impl_->state_mgr_.host_kv_k_by_slot(0) != nullptr && cursor > 512U) {
                const uint32_t want_cold = (eff_span <= 256U) ? 16U : ((eff_span <= pfc.max_chunk_tokens) ? 24U : 168U);
                const uint32_t cold_slots = std::min<uint32_t>(want_cold, cursor - 512U);
                if (cold_slots >= 16U) {
                    cursor -= cold_slots;
                    auto* cold_base = static_cast<uint8_t*>(
                        impl_->expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(cursor)));
                    impl_->prefill_pipeline_.bind_external_cold_kv_slab(
                        cold_base, static_cast<std::size_t>(cold_slots) * kTrunkExpertStrideBytes,
                        &impl_->cpu_pool_);
                    cold_bound = true;
                }
            }
            if (need_cold_kv && !cold_bound && cursor >= impl_->prefill_alias_start_slot_ &&
                bind_static_cold_slab()) {
                cursor = impl_->prefill_cold_alias_start_slot_;
                cold_bound = true;
            }
            impl_->prefill_session_need_cold_kv_ = cold_bound;
            (void)impl_->expert_cache_.evict_slots_at_or_above(cursor);
            impl_->active_evict_start_slot_ = cursor;
        } else {
            const bool cold_bound = bind_static_cold_slab();
            impl_->prefill_session_need_cold_kv_ = cold_bound;
            const uint32_t target = cold_bound
                                        ? impl_->prefill_cold_alias_start_slot_
                                        : impl_->prefill_alias_start_slot_;
            (void)impl_->expert_cache_.evict_slots_at_or_above(target);
            impl_->active_evict_start_slot_ = target;
        }
    } else if (impl_->streamer_alias_slots_ > 0U) {
        const bool cold_bound = bind_static_cold_slab();
        impl_->prefill_session_need_cold_kv_ = cold_bound;
        const uint32_t target = cold_bound
                                    ? impl_->prefill_cold_alias_start_slot_
                                    : impl_->prefill_alias_start_slot_;
        (void)impl_->expert_cache_.evict_slots_at_or_above(target);
        impl_->active_evict_start_slot_ = target;
    } else {
        impl_->prefill_session_need_cold_kv_ = false;
    }
}

void Engine::end_prefill_session(bool adapt_experts) noexcept {
    if (!impl_->initialized_ || !impl_->in_prefill_session_) {
        return;
    }
    impl_->in_prefill_session_ = false;
    impl_->prefill_session_need_cold_kv_ = false;
    if (adapt_experts && impl_->online_lfu_ && impl_->cfg_.lfu_batch_max_swaps > 0U &&
        impl_->prefill_session_has_counts_) {
        const auto* ta = impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr;
        (void)impl_->expert_cache_.adapt_from_counts(
            impl_->prefill_session_expert_counts_.data(), &impl_->pack_, ta, 64U);
    } else if (impl_->active_evict_start_slot_ != 0xffffffffU) {
        (void)impl_->expert_cache_.refill_evicted_tail_slots(
            &impl_->pack_, impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr);
    }
    impl_->active_evict_start_slot_ = 0xffffffffU;
    impl_->prefill_session_has_counts_ = false;
    impl_->last_prefill_h_nextn_dev_ = nullptr;
    if (impl_->prefill_pipeline_.is_initialized()) {
        impl_->prefill_pipeline_.bind_external_cold_kv_slab(nullptr, 0U, nullptr);
    }
}

bool Engine::vision_enabled() const noexcept {
    return impl_->initialized_ && impl_->vision_encoder_.is_loaded();
}

const VisionEncoder* Engine::vision_encoder() const noexcept {
    return impl_->vision_encoder_.is_loaded() ? &impl_->vision_encoder_ : nullptr;
}

int32_t Engine::rope_pos_delta() const noexcept {
    return impl_->rope_pos_delta_;
}

bool Engine::session_has_vision() const noexcept {
    return impl_->session_has_vision_;
}

bool Engine::encode_image_rgb(const VisionRgbImage& rgb,
                              VisionEncodedImage* out,
                              std::string* err_out) {
    if (!impl_->initialized_) {
        return set_err(err_out, "Engine not initialized");
    }
    if (!impl_->vision_encoder_.is_loaded()) {
        return set_err(err_out, "Vision encoder not loaded (pass --mmproj <path>)");
    }
    if (impl_->in_prefill_session_) {
        return set_err(err_out, "encode_image_rgb cannot be called inside an active prefill session");
    }
    if (!rgb.valid() || out == nullptr) {
        return set_err(err_out, "encode_image_rgb: invalid rgb image or null output");
    }

    const std::size_t req_bytes =
        impl_->vision_encoder_.required_vram_bytes_for_image(rgb.width, rgb.height);
    if (req_bytes == 0U) {
        return set_err(err_out, "encode_image_rgb: invalid image dimensions");
    }
    const uint32_t need_slots = static_cast<uint32_t>(
        (req_bytes + kTrunkExpertStrideBytes - 1U) / kTrunkExpertStrideBytes);
    const uint32_t total_slots = impl_->expert_cache_.total_slots();
    if (need_slots == 0U || need_slots >= total_slots) {
        return set_err(err_out, "encode_image_rgb: image requires more VRAM slots (" +
                                    std::to_string(need_slots) + ") than ExpertCache capacity (" +
                                    std::to_string(total_slots) + ")");
    }

    const hipStream_t stream = impl_->stream_compute_;
    if (hipStreamSynchronize(stream) != hipSuccess) {
        return set_err(err_out, "encode_image_rgb: stream sync before borrow failed");
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    if (impl_->expert_cache_.sdma_stream() != nullptr &&
        hipStreamSynchronize(impl_->expert_cache_.sdma_stream()) != hipSuccess) {
        return set_err(err_out, "encode_image_rgb: sdma_stream sync before borrow failed");
    }

    const uint32_t borrow_start = total_slots - need_slots;
    const auto t_evict0 = std::chrono::steady_clock::now();
    (void)impl_->expert_cache_.evict_slots_at_or_above(borrow_start);
    const auto t_evict1 = std::chrono::steady_clock::now();
    void* d_borrow_base =
        impl_->expert_cache_.slot_raw_device_ptr(static_cast<int32_t>(borrow_start));
    const std::size_t d_borrow_bytes =
        static_cast<std::size_t>(need_slots) * kTrunkExpertStrideBytes;

    // Exclusive whole-ring phase: stream_compute_, LFU async replacement, and sdma_stream are all
    // synchronized above (and synced again before return), so borrowing the full DMA ring is safe.
    void* h_bounce = impl_->shared_dma_ring_.host_base();
    const std::size_t h_bounce_bytes = impl_->shared_dma_ring_.capacity();

    const bool ok = impl_->vision_encoder_.encode_rgb_on_borrowed_vram(
        rgb, d_borrow_base, d_borrow_bytes, h_bounce, h_bounce_bytes, stream, out, err_out,
        impl_->expert_cache_.sdma_stream());

    const hipError_t sync_comp = hipStreamSynchronize(stream);
    const hipError_t sync_sdma =
        (impl_->expert_cache_.sdma_stream() != nullptr)
            ? hipStreamSynchronize(impl_->expert_cache_.sdma_stream())
            : hipSuccess;
    // Immediately restore all borrowed tail slots -> 0 permanent VRAM slots lost!
    const auto t_refill0 = std::chrono::steady_clock::now();
    (void)impl_->expert_cache_.refill_evicted_tail_slots(
        &impl_->pack_, impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr);
    const hipError_t coh_err = impl_->expert_cache_.acquire_coherence_on_stream(stream);
    const auto t_refill1 = std::chrono::steady_clock::now();

    if (sync_comp != hipSuccess || sync_sdma != hipSuccess || coh_err != hipSuccess) {
        return set_err(err_out, "encode_image_rgb: stream sync or ExpertCache coherence acquire failed");
    }
    if (ok) {
        out->borrowed_vram_slots = need_slots;
        out->refill_ms = std::chrono::duration<double, std::milli>(t_evict1 - t_evict0).count() +
                         std::chrono::duration<double, std::milli>(t_refill1 - t_refill0).count();
    }
    return ok;
}

bool Engine::encode_image_memory(const uint8_t* data,
                                 std::size_t size,
                                 VisionEncodedImage* out,
                                 std::string* err_out) {
    VisionRgbImage rgb{};
    if (!vision_decode_image_memory(data, size, &rgb, err_out)) {
        return false;
    }
    return encode_image_rgb(rgb, out, err_out);
}

bool Engine::encode_image_file(const std::string& path,
                               VisionEncodedImage* out,
                               std::string* err_out) {
    VisionRgbImage rgb{};
    if (!vision_decode_image_file(path, &rgb, err_out)) {
        return false;
    }
    return encode_image_rgb(rgb, out, err_out);
}

namespace {
thread_local const MultimodalPromptPlan* g_active_mm_plan = nullptr;
}  // namespace

bool Engine::prefill_multimodal(const MultimodalPromptPlan& plan,
                                DecodeOutputs* last_token_out,
                                float* h_all_nextn_out,
                                std::string* err_out,
                                bool allow_macro_segmentation) {
    if (!impl_->initialized_) {
        return set_err(err_out, "Engine not initialized");
    }
    if (!impl_->prefill_pipeline_.is_initialized()) {
        return set_err(err_out, "prefill_multimodal requires PrefillPipeline enabled");
    }
    if (plan.tokens.empty() || plan.pos_4d.size() != plan.tokens.size() * 4U) {
        return set_err(err_out, "prefill_multimodal: invalid MultimodalPromptPlan");
    }

    struct MmPlanGuard {
        const MultimodalPromptPlan* prev;
        explicit MmPlanGuard(const MultimodalPromptPlan* p) noexcept : prev(g_active_mm_plan) {
            g_active_mm_plan = p;
        }
        ~MmPlanGuard() noexcept { g_active_mm_plan = prev; }
    };

    const uint32_t total_n = static_cast<uint32_t>(plan.tokens.size());
    const uint32_t base_seq = impl_->state_mgr_.seq_len();
    const int32_t base_delta = impl_->rope_pos_delta_;
    const uint32_t max_chunk = impl_->prefill_pipeline_.config().max_chunk_tokens;
    const uint32_t max_macro = impl_->prefill_pipeline_.config().max_macro_tokens;

    struct MmSeg {
        uint32_t beg = 0;
        uint32_t end = 0;
        bool is_text_macro = false;
        int32_t rope_pos_delta = 0;
    };
    std::vector<MmSeg> segs;

    if (allow_macro_segmentation && total_n > max_chunk && max_macro > max_chunk) {
        auto check_text_gap_macro = [&](uint32_t g_beg, uint32_t g_end, int32_t* out_delta) -> bool {
            if (g_end <= g_beg || (g_end - g_beg) <= max_chunk) {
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
                return set_err(err_out, "prefill_multimodal: image span out of bounds");
            }
            img_ranges.emplace_back(sp.start_index, sp.start_index + sp.n_tokens);
        }
        std::sort(img_ranges.begin(), img_ranges.end());

        uint32_t cursor = 0U;
        uint32_t pending_mm_beg = total_n;
        auto flush_pending_mm = [&](uint32_t mm_end) {
            if (pending_mm_beg < mm_end) {
                segs.push_back(MmSeg{pending_mm_beg, mm_end, false, 0});
                pending_mm_beg = total_n;
            }
        };
        auto handle_gap = [&](uint32_t g_beg, uint32_t g_end) {
            if (g_beg >= g_end) return;
            int32_t seg_delta = 0;
            if (check_text_gap_macro(g_beg, g_end, &seg_delta)) {
                flush_pending_mm(g_beg);
                segs.push_back(MmSeg{g_beg, g_end, true, seg_delta});
            } else if (pending_mm_beg == total_n) {
                pending_mm_beg = g_beg;
            }
        };

        for (const auto& [ib, ie] : img_ranges) {
            if (ib > cursor) {
                handle_gap(cursor, ib);
            }
            if (pending_mm_beg == total_n) {
                pending_mm_beg = ib;
            }
            cursor = std::max(cursor, ie);
        }
        if (cursor < total_n) {
            handle_gap(cursor, total_n);
        }
        flush_pending_mm(total_n);
    }

    const bool use_segmented =
        !segs.empty() && (segs.size() > 1U || segs[0].is_text_macro);

    if (!use_segmented) {
        MmPlanGuard mm_guard(&plan);
        const bool ok = prefill_tokens(plan.tokens.data(),
                                       total_n,
                                       last_token_out,
                                       h_all_nextn_out,
                                       err_out);
        if (ok) {
            impl_->rope_pos_delta_ += plan.rope_pos_delta;
            if (!plan.image_spans.empty()) {
                impl_->session_has_vision_ = true;
            }
        }
        return ok;
    }

    if (base_seq + total_n > impl_->state_mgr_.max_seq_len()) {
        return set_err(err_out, "prefill_multimodal: sequence exceeds configured max_seq_len");
    }

    const bool has_host_kv_pf = impl_->state_mgr_.has_host_kv_backing();
    const uint32_t win_pf = impl_->state_mgr_.vram_kv_window();
    const bool need_cold_slab = has_host_kv_pf && ((base_seq + total_n) > win_pf);
    const bool own_session = !impl_->in_prefill_session_ && (impl_->streamer_alias_slots_ > 0U);
    if (own_session) {
        begin_prefill_session(need_cold_slab, total_n);
    } else if (impl_->in_prefill_session_ && need_cold_slab &&
               !impl_->prefill_session_need_cold_kv_ && impl_->streamer_alias_slots_ > 0U) {
        end_prefill_session(/*adapt_experts=*/false);
        begin_prefill_session(/*need_cold_kv=*/true, total_n);
    }
    struct SegSessionGuard {
        Engine* eng = nullptr;
        bool own = false;
        bool adapt = false;
        ~SegSessionGuard() noexcept {
            if (own && eng != nullptr && eng->impl_->in_prefill_session_) {
                eng->end_prefill_session(adapt);
            }
        }
    } seg_guard{this, own_session, false};

    PrefillTimingBreakdown total_tm{};
    for (std::size_t si = 0U; si < segs.size(); ++si) {
        const MmSeg& seg = segs[si];
        const uint32_t seg_n = seg.end - seg.beg;
        const bool is_last = (si + 1U == segs.size());
        DecodeOutputs* seg_out = is_last ? last_token_out : nullptr;
        float* seg_nextn = h_all_nextn_out
                               ? (h_all_nextn_out + static_cast<std::size_t>(seg.beg) * kHcTotalWidth)
                               : nullptr;

        bool seg_ok = false;
        if (seg.is_text_macro) {
            impl_->rope_pos_delta_ = seg.rope_pos_delta;
            MmPlanGuard mm_guard(nullptr);
            seg_ok = prefill_tokens(plan.tokens.data() + seg.beg, seg_n, seg_out, seg_nextn, err_out);
        } else {
            MultimodalPromptPlan sub{};
            sub.tokens.assign(plan.tokens.begin() + static_cast<std::ptrdiff_t>(seg.beg),
                              plan.tokens.begin() + static_cast<std::ptrdiff_t>(seg.end));
            sub.pos_4d.assign(plan.pos_4d.begin() + static_cast<std::ptrdiff_t>(seg.beg) * 4,
                              plan.pos_4d.begin() + static_cast<std::ptrdiff_t>(seg.end) * 4);
            for (const auto& sp : plan.image_spans) {
                if (sp.n_tokens == 0U) continue;
                if (sp.start_index >= seg.beg && (sp.start_index + sp.n_tokens) <= seg.end) {
                    MultimodalImageSpan sub_sp = sp;
                    sub_sp.start_index -= seg.beg;
                    sub.image_spans.push_back(sub_sp);
                }
            }
            MmPlanGuard mm_guard(&sub);
            seg_ok = prefill_tokens(sub.tokens.data(), seg_n, seg_out, seg_nextn, err_out);
        }
        if (!seg_ok) {
            return false;
        }
        const auto& st = impl_->last_prefill_timing_;
        total_tm.total_tokens += st.total_tokens;
        total_tm.num_chunks += st.num_chunks;
        total_tm.total_ms += st.total_ms;
        total_tm.embd_ple_ms += st.embd_ple_ms;
        total_tm.hc_ms += st.hc_ms;
        total_tm.gdn_ms += st.gdn_ms;
        total_tm.qsa_ms += st.qsa_ms;
        total_tm.moe_ms += st.moe_ms;
        total_tm.sdma_wait_est_ms += st.sdma_wait_est_ms;
        total_tm.head_ms += st.head_ms;
    }

    impl_->last_prefill_timing_ = total_tm;
    if (segs.size() > 1U) {
        impl_->last_prefill_h_nextn_dev_ = nullptr;
    }
    impl_->rope_pos_delta_ = base_delta + plan.rope_pos_delta;
    if (!plan.image_spans.empty()) {
        impl_->session_has_vision_ = true;
    }
    seg_guard.adapt = true;
    return true;
}

bool Engine::prefill_tokens(const int32_t* tokens,
                            uint32_t n_tokens,
                            DecodeOutputs* last_token_out,
                            float* h_all_nextn_out,
                            std::string* err_out) {
    if (!impl_->initialized_) {
        return set_err(err_out, "Engine not initialized");
    }
    if (tokens == nullptr || n_tokens == 0U) {
        return set_err(err_out, "prefill_tokens requires n_tokens >= 1");
    }

    const MultimodalPromptPlan* mm_plan = g_active_mm_plan;

    // M6.2 Fast Chunked Prefill Path (chunk = 1024, WY Chunk-64 GDN + Wave32 FA-2 QSA + iu8 WMMA MoE)
    if (impl_->prefill_pipeline_.is_initialized() &&
        (mm_plan != nullptr || n_tokens >= 64U || (impl_->state_mgr_.seq_len() > 0U && n_tokens >= 32U))) {
        const uint32_t pos_start = impl_->state_mgr_.seq_len();
        if (pos_start + n_tokens > impl_->state_mgr_.max_seq_len()) {
            return set_err(err_out, "prefill_tokens: sequence exceeds configured max_seq_len");
        }
        // Flush any pending decode LFU swap & deferred GDN replay before borrowing shared_dma_ring_
        (void)impl_->expert_cache_.flush_async_replacement();
        if (impl_->state_mgr_.gdn_replay_pending() > 0U) {
            if (!commit_pending_state()) {
                return set_err(err_out, "prefill_tokens: commit_pending_state failed");
            }
        }

        const hipStream_t stream = impl_->stream_compute_;

        // Sync Engine decode conv states -> Prefill conv rings (for pos_start > 0 continuations)
        if (pos_start == 0U) {
            if (hipMemsetAsync(impl_->prefill_state_vram_.device_base(), 0,
                               impl_->prefill_state_vram_.used(), stream) != hipSuccess) {
                return set_err(err_out, "prefill_tokens: failed zeroing prefill state rings");
            }
            impl_->prefill_views_.ple_state.prev_tok_minus2 = -1;
            impl_->prefill_views_.ple_state.prev_tok_minus1 = -1;
        } else {
            for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
                const auto& gs = impl_->gdn_states_[s];
                float* ring6 = impl_->prefill_gdn_conv_ring6_[s];
                if (hipMemsetAsync(ring6, 0,
                                   3ULL * kGdnConvChannels * sizeof(float), stream) != hipSuccess ||
                    hipMemcpyAsync(ring6 + 3ULL * kGdnConvChannels,
                                   gs.current_conv_slot_dev_ptr(),
                                   static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    return set_err(err_out, "prefill_tokens: failed syncing GDN decode conv -> prefill ring");
                }
            }
            if (hipMemsetAsync(impl_->prefill_ple_conv_ring16_, 0,
                               7ULL * kHcTotalWidth * sizeof(float), stream) != hipSuccess ||
                hipMemcpyAsync(impl_->prefill_ple_conv_ring16_ + 7ULL * kHcTotalWidth,
                               impl_->ple_state_.current_slot_dev_ptr(),
                               static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return set_err(err_out, "prefill_tokens: failed syncing PLE decode conv -> prefill ring");
            }
            impl_->prefill_views_.ple_state.prev_tok_minus2 = impl_->state_mgr_.prev_token_minus2();
            impl_->prefill_views_.ple_state.prev_tok_minus1 = impl_->state_mgr_.prev_token_minus1();
        }

        // Refresh QSA KV views (host_kv / ring pointers are invariant, re-verify for safety)
        for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
            auto& pkv = impl_->prefill_views_.qsa_kv[q];
            const auto& ekv = impl_->qsa_kv_views_[q];
            pkv.d_k_f16 = ekv.d_k_cache;
            pkv.d_v_f16 = ekv.d_v_cache;
            pkv.d_idx_k_raw_f16 = ekv.d_idx_k_raw;
            pkv.d_idx_k_pool_f16 = ekv.d_idx_k_pool;
            pkv.d_cell_pos_4d = ekv.d_idx_pos_4d;
            pkv.max_ctx = ekv.max_seq;
            pkv.kv_precision = ekv.kv_precision;
            pkv.idx_raw_ring_capacity = ekv.idx_raw_cap;
            pkv.vram_ring_capacity = (ekv.vram_kv_cap < ekv.max_seq) ? ekv.vram_kv_cap : 0U;
            pkv.h_k_host_kv = impl_->state_mgr_.host_kv_k_by_slot(q);
            pkv.h_v_host_kv = impl_->state_mgr_.host_kv_v_by_slot(q);
            pkv.h_spill_bounce_pinned = impl_->prefill_pipeline_.config().external_io_bounce_base;
            pkv.spill_bounce_bytes = impl_->prefill_pipeline_.config().external_io_bounce_bytes;
        }

        PrefillRequestOptions req{};
        req.compute_last_logits = (last_token_out != nullptr);
        req.compute_last_argmax = (last_token_out != nullptr);
        req.h_all_nextn_out = h_all_nextn_out;
        req.d_last_logits_out = (last_token_out != nullptr) ? impl_->d_logits_ : nullptr;
        req.h_last_logits_out = (last_token_out != nullptr) ? last_token_out->h_logits : nullptr;
        if (mm_plan != nullptr) {
            req.h_pos_4d = mm_plan->pos_4d.data();
            req.image_spans = mm_plan->image_spans.empty() ? nullptr : mm_plan->image_spans.data();
            req.num_image_spans = static_cast<uint32_t>(mm_plan->image_spans.size());
        } else if (impl_->rope_pos_delta_ != 0) {
            // M10.4a [P0-1]: Pass scalar rope_pos_delta directly into QSA IMRoPE so post-vision
            // pure-text follow-ups run full Macro-Batch (3,800-4,000 tok/s) instead of h_pos_4d!
            req.rope_pos_delta = impl_->rope_pos_delta_;
        }

        const bool has_host_kv_pf = impl_->state_mgr_.has_host_kv_backing();
        const uint32_t win_pf = impl_->state_mgr_.vram_kv_window();
        const bool need_cold_slab = has_host_kv_pf && ((pos_start + n_tokens) > win_pf);
        req.force_host_kv_mirror =
            has_host_kv_pf && (need_cold_slab || (impl_->in_prefill_session_ && impl_->prefill_session_need_cold_kv_));
        if (need_cold_slab || req.force_host_kv_mirror) {
            impl_->state_mgr_.flush_host_kv_backfill();
            impl_->host_kv_synced_len_ =
                std::max(impl_->host_kv_synced_len_, impl_->state_mgr_.host_kv_synced_len());
            impl_->mtp_host_kv_synced_len_ =
                std::max(impl_->mtp_host_kv_synced_len_, impl_->state_mgr_.host_kv_mtp_synced_len());
        }
        if ((need_cold_slab || req.force_host_kv_mirror) && impl_->host_kv_synced_len_ < pos_start) {
            if (!impl_->mirror_host_kv_up_to(pos_start, /*include_mtp=*/false)) {
                return set_err(err_out, "prefill_tokens: lazy pre-wrap host KV mirror failed");
            }
        }
        const bool own_temp_session = !impl_->in_prefill_session_;
        if (own_temp_session && impl_->streamer_alias_slots_ > 0U) {
            begin_prefill_session(need_cold_slab, n_tokens);
        } else if (!own_temp_session && need_cold_slab && !impl_->prefill_session_need_cold_kv_ &&
                   impl_->streamer_alias_slots_ > 0U) {
            // Session was opened without cold KV slab but now crosses 32K: safely upgrade eviction!
            end_prefill_session(/*adapt_experts=*/false);
            begin_prefill_session(/*need_cold_kv=*/true, n_tokens);
        }
        if (impl_->expert_cache_.acquire_coherence_on_stream(stream) != hipSuccess) {
            if (own_temp_session && impl_->in_prefill_session_) {
                end_prefill_session(/*adapt_experts=*/false);
            }
            return set_err(err_out, "prefill_tokens: ExpertCache coherence acquire failed");
        }
        PrefillResult pf_res{};
        const bool pf_ok = impl_->prefill_pipeline_.prefill_sequence(impl_->prefill_views_,
                                                                     tokens,
                                                                     pos_start,
                                                                     n_tokens,
                                                                     req,
                                                                     &pf_res,
                                                                     nullptr,
                                                                     err_out);
        (void)hipStreamSynchronize(stream);
        if (impl_->prefill_pipeline_.moe_streamer().sdma_stream() != nullptr) {
            (void)hipStreamSynchronize(impl_->prefill_pipeline_.moe_streamer().sdma_stream());
        }
        if (!pf_ok) {
            if (own_temp_session && impl_->in_prefill_session_) {
                end_prefill_session(/*adapt_experts=*/false);
            }
            return false;
        }
        impl_->last_prefill_timing_ = pf_res.timings;
        if (!has_host_kv_pf || (pos_start + n_tokens) > win_pf || req.force_host_kv_mirror) {
            impl_->host_kv_synced_len_ = pos_start + n_tokens;
            if (has_host_kv_pf) {
                impl_->state_mgr_.mark_host_kv_synced(impl_->host_kv_synced_len_,
                                                      impl_->mtp_host_kv_synced_len_);
            }
        }
        {
            const auto& sc = impl_->prefill_pipeline_.scratch();
            const bool used_macro =
                (req.d_inp_pos_4d == nullptr) &&
                (req.h_pos_4d == nullptr) &&
                (req.num_image_spans == 0U) &&
                (n_tokens > impl_->prefill_pipeline_.config().max_chunk_tokens) &&
                (sc.max_macro_tokens > impl_->prefill_pipeline_.config().max_chunk_tokens);
            impl_->last_prefill_h_nextn_dev_ =
                (used_macro && n_tokens <= sc.max_macro_tokens) ? sc.d_res_hc_macro
                : ((n_tokens <= sc.max_chunk_tokens) ? sc.d_res_hc : nullptr);
        }
        // Sync Prefill conv rings & final-token outputs BEFORE returning/refilling aliased ExpertCache
        // tail slots (pf_res.d_last_res_hc / pf_res.d_last_norm alias borrowed tail VRAM!).
        for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
            auto& gs = impl_->gdn_states_[s];
            const float* ring6 = impl_->prefill_gdn_conv_ring6_[s];
            float* bank0 = gs.d_conv_banks[0];
            const uint32_t copy_slots = std::min<uint32_t>(gs.num_slots(), 4U);
            for (uint32_t slot = 0; slot < copy_slots; ++slot) {
                const uint32_t src_row = 3U - slot;  // slot 0 -> rows[3..5], slot 1 -> rows[2..4], ...
                if (hipMemcpyAsync(bank0 + static_cast<std::size_t>(slot) * kGdnConvHistory * kGdnConvChannels,
                                   ring6 + static_cast<std::size_t>(src_row) * kGdnConvChannels,
                                   static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    if (own_temp_session && impl_->in_prefill_session_) {
                        end_prefill_session(/*adapt_experts=*/false);
                    }
                    return set_err(err_out, "prefill_tokens: failed syncing GDN prefill ring -> decode bank");
                }
            }
            gs.conv_bank = 0U;
            gs.conv_read_slot = 0U;
            gs.replay_pending = 0U;
        }
        {
            const float* ring16 = impl_->prefill_ple_conv_ring16_;
            float* bank0 = impl_->ple_state_.d_conv_banks[0];
            const uint32_t copy_slots = std::min<uint32_t>(impl_->ple_state_.num_slots(), 8U);
            for (uint32_t slot = 0; slot < copy_slots; ++slot) {
                const uint32_t src_row = 7U - slot;  // slot 0 -> rows[7..15], slot 1 -> rows[6..14], ...
                if (hipMemcpyAsync(bank0 + static_cast<std::size_t>(slot) * kPleConvHistory * kHcTotalWidth,
                                   ring16 + static_cast<std::size_t>(src_row) * kHcTotalWidth,
                                   static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    if (own_temp_session && impl_->in_prefill_session_) {
                        end_prefill_session(/*adapt_experts=*/false);
                    }
                    return set_err(err_out, "prefill_tokens: failed syncing PLE prefill ring -> decode bank");
                }
            }
            impl_->ple_state_.conv_bank = 0U;
            impl_->ple_state_.conv_read_slot = 0U;
        }

        // Copy final-token h_nextn & result_norm into Engine's canonical device output slots FIRST
        if (pf_res.d_last_res_hc != nullptr) {
            if (hipMemcpyAsync(impl_->d_res_ping_[0],
                               pf_res.d_last_res_hc,
                               kHcTotalWidth * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                if (own_temp_session && impl_->in_prefill_session_) {
                    end_prefill_session(/*adapt_experts=*/false);
                }
                return set_err(err_out, "prefill_tokens: failed copying d_last_res_hc");
            }
        }
        if (last_token_out != nullptr && pf_res.d_last_norm != nullptr) {
            if (hipMemcpyAsync(impl_->d_result_norm_,
                               pf_res.d_last_norm,
                               kHiddenDim * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                if (own_temp_session && impl_->in_prefill_session_) {
                    end_prefill_session(/*adapt_experts=*/false);
                }
                return set_err(err_out, "prefill_tokens: failed copying d_last_norm");
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            if (own_temp_session && impl_->in_prefill_session_) {
                end_prefill_session(/*adapt_experts=*/false);
            }
            return set_err(err_out, "prefill_tokens: hipStreamSynchronize failed");
        }

        if (impl_->in_prefill_session_) {
            if (impl_->prefill_pipeline_.has_last_expert_counts()) {
                const uint32_t* cnt = impl_->prefill_pipeline_.last_expert_counts();
                for (std::size_t i = 0; i < impl_->prefill_session_expert_counts_.size(); ++i) {
                    impl_->prefill_session_expert_counts_[i] += cnt[i];
                }
                impl_->prefill_session_has_counts_ = true;
            }
            if (own_temp_session) {
                end_prefill_session(/*adapt_experts=*/true);
            }
        } else if (impl_->online_lfu_ && impl_->cfg_.lfu_batch_max_swaps > 0U &&
                   impl_->prefill_pipeline_.has_last_expert_counts()) {
            (void)impl_->expert_cache_.adapt_from_counts(
                impl_->prefill_pipeline_.last_expert_counts(),
                &impl_->pack_,
                impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr,
                400U);
            impl_->active_evict_start_slot_ = 0xffffffffU;
            impl_->last_prefill_h_nextn_dev_ = nullptr;
        } else if (impl_->streamer_alias_slots_ > 0U) {
            (void)impl_->expert_cache_.refill_evicted_tail_slots(
                &impl_->pack_, impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr);
            impl_->active_evict_start_slot_ = 0xffffffffU;
            impl_->last_prefill_h_nextn_dev_ = nullptr;
        }

        if (!impl_->state_mgr_.advance(n_tokens, tokens, /*gdn_replay_added=*/0U)) {
            return set_err(err_out, "prefill_tokens: StateManager::advance failed");
        }
        impl_->prefill_rb1_valid_ = (pos_start + n_tokens >= 2U);

        if (last_token_out != nullptr) {
            if (pf_res.has_last_argmax) {
                impl_->h_pinned_greedy_toks_[0] = pf_res.last_argmax_token;
            }
            // Note: h_logits was already copied by PrefillPipeline if last_token_out->h_logits != nullptr.
            float* saved_h_logits = last_token_out->h_logits;
            last_token_out->h_logits = nullptr;
            const bool ok = impl_->populate_outputs(
                /*n_tokens=*/1U, /*compute_lm_head=*/true, /*head_last_token_only=*/true,
                last_token_out, err_out);
            last_token_out->h_logits = saved_h_logits;
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    // Short-prompt / fallback path (n_tokens <= 5 or prefill_pipeline disabled):
    // Match llama.cpp qwen4exp.cpp + ROCm RDNA3 prompt batch precision rules:
    const HcPrecisionMode trunk_prec =
        (n_tokens <= 8U)
            ? HcPrecisionMode::kAutoLlamaCpp
            : ((n_tokens < 512U) ? HcPrecisionMode::kForceBatchQ8
                                 : HcPrecisionMode::kForceDecodeF16);
    const PrefillGemmMode pmode =
        (n_tokens <= 8U)
            ? PrefillGemmMode::kDecodeExactFp32
            : ((n_tokens <= 32U)
                   ? PrefillGemmMode::kLlamaBf16HpaLe32
                   : ((n_tokens < 512U) ? PrefillGemmMode::kLlamaBf16HpaGt32
                                        : PrefillGemmMode::kLlamaDenseF16));

    impl_->prefill_rb1_valid_ = false;
    const bool use_zs = (impl_->active_mode_ != SchedMode::kSync) && !impl_->in_prefill_session_;
    const bool has_host_kv = (impl_->state_mgr_.host_kv_k_by_slot(0) != nullptr &&
                              impl_->state_mgr_.host_kv_v_by_slot(0) != nullptr);
    const uint32_t kv_cap = impl_->state_mgr_.vram_kv_window();
    uint32_t t0 = 0U;
    while (t0 < n_tokens) {
        const uint32_t max_kt =
            (use_zs && n_tokens <= 8U)
                ? ((n_tokens == kMaxVerifyTokens) ? kMaxVerifyTokens : 4U)
                : kMaxVerifyTokens;
        uint32_t kt = std::min<uint32_t>(max_kt, n_tokens - t0);
        const uint32_t cur_pos = impl_->state_mgr_.seq_len();
        if (cur_pos < kQsaShortDenseMaxTokens && (cur_pos + kt) > kQsaShortDenseMaxTokens) {
            kt = kQsaShortDenseMaxTokens - cur_pos;
        }
        const bool is_last_chunk = (t0 + kt == n_tokens);
        const bool need_head = is_last_chunk && (last_token_out != nullptr);
        DecodeOutputs* chunk_out = is_last_chunk ? last_token_out : nullptr;

        const bool need_cold_kv_short = has_host_kv && ((cur_pos + kt) > kv_cap);
        if (need_cold_kv_short) {
            impl_->state_mgr_.flush_host_kv_backfill();
            impl_->host_kv_synced_len_ =
                std::max(impl_->host_kv_synced_len_, impl_->state_mgr_.host_kv_synced_len());
            if (impl_->host_kv_synced_len_ < cur_pos) {
                if (!impl_->mirror_host_kv_up_to(cur_pos, /*include_mtp=*/false)) {
                    return set_err(err_out, "prefill_tokens: short pre-wrap host KV mirror failed");
                }
            }
        }
        if (impl_->expert_cache_.acquire_coherence_on_stream(impl_->stream_compute_) != hipSuccess) {
            return set_err(err_out, "prefill_tokens: ExpertCache coherence acquire failed");
        }
        if (use_zs) {
            const bool need_cold_kv = need_cold_kv_short;
            const bool hit_full_graph =
                !need_cold_kv && (kt <= kMaxVerifyTokens) &&
                (pmode == PrefillGemmMode::kDecodeExactFp32) &&
                (trunk_prec == HcPrecisionMode::kAutoLlamaCpp);
            if (hit_full_graph) {
                if (!impl_->forward_step_zerosync(
                        tokens + t0, kt, impl_->active_mode_, /*compute_lm_head=*/true,
                        /*head_last_token_only=*/false, /*defer_gdn_commit=*/false,
                        trunk_prec, /*allow_lfu_update=*/false, nullptr, err_out, pmode, false)) {
                    return false;
                }
                if (chunk_out != nullptr) {
                    const uint32_t last_i = kt - 1U;
                    chunk_out->d_h_nextn =
                        impl_->d_res_ping_[0] + static_cast<std::size_t>(last_i) * kHcTotalWidth;
                    chunk_out->d_result_norm =
                        impl_->d_result_norm_ + static_cast<std::size_t>(last_i) * kHiddenDim;
                    chunk_out->d_logits =
                        impl_->d_logits_ + static_cast<std::size_t>(last_i) * kVocabSize;
                    chunk_out->d_greedy_tokens = impl_->d_pinned_greedy_toks_ + last_i;
                    if (chunk_out->h_nextn != nullptr &&
                        hipMemcpy(chunk_out->h_nextn, chunk_out->d_h_nextn,
                                  kHcTotalWidth * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                        return set_err(err_out, "Failed copying last h_nextn from ZeroSync graph prefill");
                    }
                    if (chunk_out->h_result_norm != nullptr &&
                        hipMemcpy(chunk_out->h_result_norm, chunk_out->d_result_norm,
                                  kHiddenDim * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                        return set_err(err_out, "Failed copying last result_norm from ZeroSync graph prefill");
                    }
                    if (chunk_out->h_logits != nullptr &&
                        hipMemcpy(chunk_out->h_logits, chunk_out->d_logits,
                                  kVocabSize * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                        return set_err(err_out, "Failed copying last logits from ZeroSync graph prefill");
                    }
                    if (chunk_out->h_greedy_tokens != nullptr) {
                        chunk_out->h_greedy_tokens[0] = impl_->h_pinned_greedy_toks_[last_i];
                    }
                }
            } else {
                if (!impl_->forward_step_zerosync(
                        tokens + t0, kt, impl_->active_mode_, need_head,
                        /*head_last_token_only=*/true, /*defer_gdn_commit=*/false,
                        trunk_prec, /*allow_lfu_update=*/false, chunk_out, err_out, pmode, need_cold_kv)) {
                    return false;
                }
            }
            if (has_host_kv && (cur_pos + kt) > kv_cap) {
                for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                    if (mirror_qsa_kv_range_to_host(
                            impl_->qsa_kv_views_[q], cur_pos, kt, impl_->stream_compute_) != hipSuccess) {
                        return set_err(err_out, "Failed mirroring short-prefill KV to host");
                    }
                }
                impl_->host_kv_synced_len_ = cur_pos + kt;
                impl_->state_mgr_.mark_host_kv_synced(impl_->host_kv_synced_len_,
                                                      impl_->mtp_host_kv_synced_len_);
            }
        } else {
            if (!impl_->forward_step_sync(
                    tokens + t0, kt, need_head, /*head_last_token_only=*/true,
                    /*defer_gdn_commit=*/false, trunk_prec, chunk_out, err_out, pmode)) {
                return false;
            }
            if (need_cold_kv_short) {
                for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                    if (mirror_qsa_kv_range_to_host(
                            impl_->qsa_kv_views_[q], cur_pos, kt, impl_->stream_compute_) != hipSuccess) {
                        return set_err(err_out, "Failed mirroring sync short-prefill KV to host");
                    }
                }
                impl_->host_kv_synced_len_ = cur_pos + kt;
                impl_->state_mgr_.mark_host_kv_synced(impl_->host_kv_synced_len_,
                                                      impl_->mtp_host_kv_synced_len_);
            }
        }

        if (h_all_nextn_out != nullptr) {
            if (hipMemcpy(h_all_nextn_out + static_cast<std::size_t>(t0) * kHcTotalWidth,
                          impl_->d_res_ping_[0],
                          static_cast<std::size_t>(kt) * kHcTotalWidth * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess) {
                return set_err(err_out, "Failed copying full prefill h_nextn slice");
            }
        }
        t0 += kt;
    }
    return true;
}

bool Engine::forward_decode_tokens(const int32_t* tokens,
                                   uint32_t n_tokens,
                                   DecodeOutputs* out,
                                   bool defer_gdn_commit,
                                   HcPrecisionMode hc_prec,
                                   std::string* err_out,
                                   bool allow_lfu_update) {
    if (!impl_->initialized_) {
        return set_err(err_out, "Engine not initialized");
    }
    if (tokens == nullptr || n_tokens == 0U || n_tokens > kMaxVerifyTokens) {
        return set_err(err_out, "forward_decode_tokens requires n_tokens in [1..5]");
    }
    impl_->prefill_rb1_valid_ = false;
    (void)impl_->expert_cache_.poll_async_replacement();
    if (impl_->expert_cache_.acquire_coherence_on_stream(impl_->stream_compute_) != hipSuccess) {
        return set_err(err_out, "forward_decode_tokens: ExpertCache coherence acquire failed");
    }
    const uint32_t step_start_pos = impl_->state_mgr_.seq_len();
    const bool has_host_kv = (impl_->state_mgr_.host_kv_k_by_slot(0) != nullptr &&
                              impl_->state_mgr_.host_kv_v_by_slot(0) != nullptr);
    const bool need_cold_kv_sync =
        has_host_kv && ((step_start_pos + n_tokens) > impl_->state_mgr_.vram_kv_window());
    if (need_cold_kv_sync) {
        impl_->state_mgr_.flush_host_kv_backfill();
        impl_->host_kv_synced_len_ =
            std::max(impl_->host_kv_synced_len_, impl_->state_mgr_.host_kv_synced_len());
        if (impl_->host_kv_synced_len_ < step_start_pos) {
            if (!impl_->mirror_host_kv_up_to(step_start_pos, /*include_mtp=*/false)) {
                return set_err(err_out, "forward_decode_tokens: lazy pre-wrap host KV mirror failed");
            }
        }
    }
    const bool use_defer = defer_gdn_commit || (n_tokens > 1U);
    bool ok = false;
    if (impl_->active_mode_ == SchedMode::kSync) {
        ok = impl_->forward_step_sync(
            tokens, n_tokens, /*compute_lm_head=*/true, /*head_last_token_only=*/false,
            use_defer, hc_prec, out, err_out,
            PrefillGemmMode::kDecodeExactFp32, allow_lfu_update);
    } else {
        ok = impl_->forward_step_zerosync(
            tokens, n_tokens, impl_->active_mode_, /*compute_lm_head=*/true,
            /*head_last_token_only=*/false, use_defer, hc_prec,
            allow_lfu_update, out, err_out,
            PrefillGemmMode::kDecodeExactFp32, need_cold_kv_sync);
    }
    if (ok && has_host_kv && (step_start_pos + n_tokens) > impl_->state_mgr_.vram_kv_window()) {
        const uint32_t kv_cap = impl_->state_mgr_.vram_kv_window();
        const std::size_t cell_bytes = impl_->state_mgr_.kv_cell_bytes();
        uint8_t* dma_base = static_cast<uint8_t*>(impl_->shared_dma_ring_.host_base());
        const std::size_t ring_cap = impl_->shared_dma_ring_.capacity();
        const SharedDmaRingLayout ring_layout = compute_shared_dma_ring_layout(ring_cap);
        uint8_t* bounce = nullptr;
        std::size_t bounce_cap = 0U;
        if (dma_base != nullptr && ring_layout.valid) {
            // Strictly disjoint Slice 2 [d2h_off, meta_off): zero overlap with LFU Slice 0,
            // decode cold-KV bounce Slice 1, or meta tail Slice 3.
            bounce = dma_base + ring_layout.d2h_off;
            bounce_cap = ring_layout.d2h_bytes;
        }
        const std::size_t stride_bytes = static_cast<std::size_t>(n_tokens) * cell_bytes;
        // Batch all 10 QSA layers (K+V = <=100 KiB << 4 MiB) with ONE single stream sync!
        if (bounce != nullptr && (20ULL * stride_bytes <= bounce_cap)) {
            for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                const auto& ekv = impl_->qsa_kv_views_[q];
                const auto* dk_b = reinterpret_cast<const uint8_t*>(ekv.d_k_cache);
                const auto* dv_b = reinterpret_cast<const uint8_t*>(ekv.d_v_cache);
                uint8_t* bk = bounce + static_cast<std::size_t>(q * 2U) * stride_bytes;
                uint8_t* bv = bounce + static_cast<std::size_t>(q * 2U + 1U) * stride_bytes;
                uint32_t done = 0U;
                while (done < n_tokens) {
                    const uint32_t pos = step_start_pos + done;
                    const uint32_t slot = pos % kv_cap;
                    const uint32_t span = std::min<uint32_t>(n_tokens - done, kv_cap - slot);
                    const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
                    const std::size_t d_off = static_cast<std::size_t>(slot) * cell_bytes;
                    const std::size_t b_off = static_cast<std::size_t>(done) * cell_bytes;
                    if (hipMemcpyAsync(bk + b_off, dk_b + d_off, bytes,
                                       hipMemcpyDeviceToHost, impl_->stream_compute_) != hipSuccess ||
                        hipMemcpyAsync(bv + b_off, dv_b + d_off, bytes,
                                       hipMemcpyDeviceToHost, impl_->stream_compute_) != hipSuccess) {
                        return set_err(err_out, "Failed batched decode KV mirror");
                    }
                    done += span;
                }
            }
            if (hipStreamSynchronize(impl_->stream_compute_) != hipSuccess) {
                return set_err(err_out, "Failed sync on batched decode KV mirror");
            }
            const std::size_t h_off = static_cast<std::size_t>(step_start_pos) * cell_bytes;
            for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                const auto& ekv = impl_->qsa_kv_views_[q];
                std::memcpy(reinterpret_cast<uint8_t*>(ekv.h_k_host_kv) + h_off,
                            bounce + static_cast<std::size_t>(q * 2U) * stride_bytes, stride_bytes);
                std::memcpy(reinterpret_cast<uint8_t*>(ekv.h_v_host_kv) + h_off,
                            bounce + static_cast<std::size_t>(q * 2U + 1U) * stride_bytes, stride_bytes);
            }
        } else {
            for (uint32_t q = 0; q < kNumBackboneQsaLayers; ++q) {
                if (mirror_qsa_kv_range_to_host(
                        impl_->qsa_kv_views_[q], step_start_pos, n_tokens, impl_->stream_compute_) != hipSuccess) {
                    return set_err(err_out, "Failed fallback decode KV mirror");
                }
            }
        }
        impl_->host_kv_synced_len_ = step_start_pos + n_tokens;
        impl_->state_mgr_.mark_host_kv_synced(impl_->host_kv_synced_len_,
                                              impl_->mtp_host_kv_synced_len_);
    }
    return ok;
}

bool Engine::rollback_to(uint32_t target_pos) noexcept {
    if (!impl_->initialized_) {
        return false;
    }
    const uint32_t cur = impl_->state_mgr_.seq_len();
    if (target_pos > cur) {
        return false;
    }
    if (target_pos == cur) {
        if (target_pos == 0U) {
            impl_->rope_pos_delta_ = 0;
            impl_->session_has_vision_ = false;
        }
        return true;
    }
    const uint32_t rejected = cur - target_pos;
    if (!impl_->state_mgr_.rollback_to(target_pos, /*clean_rejected_vram_tail=*/true,
                                       impl_->stream_compute_)) {
        return false;
    }
    if (target_pos == 0U) {
        impl_->rope_pos_delta_ = 0;
        impl_->session_has_vision_ = false;
    }
    impl_->host_kv_synced_len_ = std::min(impl_->host_kv_synced_len_, target_pos);
    impl_->mtp_host_kv_synced_len_ =
        std::min(impl_->mtp_host_kv_synced_len_,
                 std::min(target_pos, impl_->state_mgr_.mtp_kv_len()));
    for (uint32_t q = 0; q < impl_->state_mgr_.num_qsa_layers(); ++q) {
        auto& kv = impl_->qsa_kv_views_[q];
        if (kv.d_idx_k_raw == nullptr || kv.idx_raw_cap == 0U) {
            continue;
        }
        const uint32_t clear_n = std::min(rejected, kv.idx_raw_cap);
        for (uint32_t r = 0; r < clear_n; ++r) {
            const uint32_t rslot = (target_pos + r) % kv.idx_raw_cap;
            if (hipMemsetAsync(kv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                               0, kIndexerDim * sizeof(fp16_t),
                               impl_->stream_compute_) != hipSuccess) {
                return false;
            }
            if (kv.d_idx_pos_4d != nullptr &&
                hipMemsetAsync(kv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                               0, 4U * sizeof(int32_t),
                               impl_->stream_compute_) != hipSuccess) {
                return false;
            }
        }
    }
    if (impl_->prefill_rb1_valid_ && rejected == 1U && impl_->gdn_states_[0].replay_pending == 0U) {
        // Immediate 1-token rollback right after chunked prefill using preserved S_{T-1} rollback slot!
        constexpr std::size_t kOneSsmBytes =
            static_cast<std::size_t>(kGdnHeadsV) * kGdnStateDim * kGdnStateDim * sizeof(float);
        for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
            auto& gs = impl_->gdn_states_[s];
            if (impl_->prefill_gdn_s_rb1_[s] == nullptr ||
                (gs.conv_read_slot + 1U) > gs.max_rollback ||
                hipMemcpyAsync(gs.d_state_s, impl_->prefill_gdn_s_rb1_[s], kOneSsmBytes,
                               hipMemcpyDeviceToDevice, impl_->stream_compute_) != hipSuccess) {
                return false;
            }
            gs.conv_read_slot += 1U;
        }
        if (!impl_->ple_state_.rollback(1U)) {
            return false;
        }
        impl_->prefill_rb1_valid_ = false;
    } else {
        for (auto& gs : impl_->gdn_states_) {
            if (!gs.rollback(rejected)) {
                return false;
            }
        }
        if (!impl_->ple_state_.rollback(rejected)) {
            return false;
        }
    }
    return hipStreamSynchronize(impl_->stream_compute_) == hipSuccess;
}

bool Engine::commit_pending_state() noexcept {
    if (!impl_->initialized_) {
        return false;
    }
    for (auto& gs : impl_->gdn_states_) {
        if (gs.commit_pending(impl_->stream_compute_) != hipSuccess) {
            return false;
        }
    }
    if (impl_->ple_state_.commit_pending(impl_->stream_compute_) != hipSuccess) {
        return false;
    }
    impl_->state_mgr_.clear_gdn_replay_pending();
    return hipStreamSynchronize(impl_->stream_compute_) == hipSuccess;
}

bool Engine::capture_recurrent_checkpoint(EngineRecurrentCheckpoint* out) noexcept {
    if (!impl_->initialized_ || out == nullptr) {
        return false;
    }
    const uint32_t seq_len = impl_->state_mgr_.seq_len();
    if (seq_len == 0U) {
        return false;
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    if (impl_->state_mgr_.gdn_replay_pending() > 0U && !commit_pending_state()) {
        return false;
    }

    constexpr std::size_t kGdnSElems =
        static_cast<std::size_t>(kNumGdnLayers) * kGdnHeadsV * kGdnStateDim * kGdnStateDim;
    constexpr std::size_t kOneGdnConvElems =
        static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels;
    constexpr std::size_t kPleConvElems =
        static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth;
    const uint32_t tail_cnt = seq_len % kIndexerPoolStride;
    const uint32_t tail_base = seq_len - tail_cnt;
    const uint32_t bb_qsa = std::min<uint32_t>(kNumBackboneQsaLayers, impl_->state_mgr_.num_qsa_layers());

    try {
        out->gdn_s.resize(kGdnSElems);
        out->gdn_conv.resize(static_cast<std::size_t>(kNumGdnLayers) * kOneGdnConvElems);
        out->ple_conv.resize(kPleConvElems);
        out->qsa_idx_tail.resize(static_cast<std::size_t>(bb_qsa) * tail_cnt * kIndexerDim);
        out->qsa_idx_pos4d.resize(static_cast<std::size_t>(bb_qsa) * tail_cnt * 4U);
    } catch (...) {
        return false;
    }

    if (!impl_->bounced_d2h(out->gdn_s.data(),
                            impl_->state_mgr_.gdn_state_s_by_slot(0),
                            kGdnSElems * sizeof(float))) {
        return false;
    }
    for (uint32_t s = 0U; s < kNumGdnLayers; ++s) {
        const float* src = impl_->gdn_states_[s].current_conv_slot_dev_ptr();
        float* dst = out->gdn_conv.data() + static_cast<std::size_t>(s) * kOneGdnConvElems;
        if (!impl_->bounced_d2h(dst, src, kOneGdnConvElems * sizeof(float))) {
            return false;
        }
    }
    if (!impl_->bounced_d2h(out->ple_conv.data(),
                            impl_->ple_state_.current_slot_dev_ptr(),
                            kPleConvElems * sizeof(float))) {
        return false;
    }
    for (uint32_t q = 0U; q < bb_qsa; ++q) {
        const auto& ekv = impl_->qsa_kv_views_[q];
        for (uint32_t r = 0U; r < tail_cnt; ++r) {
            const uint32_t rslot = (tail_base + r) % ekv.idx_raw_cap;
            fp16_t* k_dst = out->qsa_idx_tail.data() +
                            (static_cast<std::size_t>(q) * tail_cnt + r) * kIndexerDim;
            int32_t* p_dst = out->qsa_idx_pos4d.data() +
                             (static_cast<std::size_t>(q) * tail_cnt + r) * 4U;
            if (!impl_->bounced_d2h(k_dst,
                                    ekv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                                    kIndexerDim * sizeof(fp16_t)) ||
                !impl_->bounced_d2h(p_dst,
                                    ekv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                                    4U * sizeof(int32_t))) {
                return false;
            }
        }
    }

    out->seq_len = seq_len;
    out->rope_pos_delta = impl_->rope_pos_delta_;
    out->has_vision = impl_->session_has_vision_;
    out->tail_cnt = tail_cnt;
    return true;
}

bool Engine::rollback_to_recurrent_checkpoint(const EngineRecurrentCheckpoint& ckpt) noexcept {
    if (!impl_->initialized_) {
        return false;
    }
    const uint32_t cur = impl_->state_mgr_.seq_len();
    const uint32_t target_pos = ckpt.seq_len;
    if (target_pos == 0U || target_pos > cur) {
        return false;
    }

    constexpr std::size_t kGdnSElems =
        static_cast<std::size_t>(kNumGdnLayers) * kGdnHeadsV * kGdnStateDim * kGdnStateDim;
    constexpr std::size_t kOneGdnConvElems =
        static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels;
    constexpr std::size_t kPleConvElems =
        static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth;
    const uint32_t tail_cnt = target_pos % kIndexerPoolStride;
    const uint32_t total_qsa = impl_->state_mgr_.num_qsa_layers();
    const uint32_t bb_qsa = std::min<uint32_t>(kNumBackboneQsaLayers, total_qsa);
    if (ckpt.tail_cnt != tail_cnt ||
        ckpt.gdn_s.size() != kGdnSElems ||
        ckpt.gdn_conv.size() != static_cast<std::size_t>(kNumGdnLayers) * kOneGdnConvElems ||
        ckpt.ple_conv.size() != kPleConvElems ||
        ckpt.qsa_idx_tail.size() != static_cast<std::size_t>(bb_qsa) * tail_cnt * kIndexerDim ||
        ckpt.qsa_idx_pos4d.size() != static_cast<std::size_t>(bb_qsa) * tail_cnt * 4U) {
        return false;
    }

    (void)impl_->expert_cache_.flush_async_replacement();
    if (impl_->state_mgr_.gdn_replay_pending() > 0U && !commit_pending_state()) {
        return false;
    }
    impl_->state_mgr_.flush_host_kv_backfill();
    impl_->host_kv_synced_len_ =
        std::max(impl_->host_kv_synced_len_, impl_->state_mgr_.host_kv_synced_len());
    impl_->mtp_host_kv_synced_len_ =
        std::max(impl_->mtp_host_kv_synced_len_, impl_->state_mgr_.host_kv_mtp_synced_len());

    if (target_pos == cur) {
        impl_->rope_pos_delta_ = ckpt.rope_pos_delta;
        impl_->session_has_vision_ = ckpt.has_vision;
        return true;
    }

    const hipStream_t stream = impl_->stream_compute_;
    const uint32_t win = impl_->state_mgr_.vram_kv_window();
    const uint32_t rejected = cur - target_pos;
    const bool wrapped = (cur > win);

    uint32_t kv_zero_count = 0U;
    uint32_t restore_beg = target_pos;
    uint32_t restore_cnt = 0U;
    if (wrapped) {
        const uint32_t kv_clear_count = std::min(rejected, win);
        kv_zero_count = (target_pos < win) ? std::min(kv_clear_count, win - target_pos) : 0U;
        restore_beg = target_pos + kv_zero_count;
        restore_cnt = kv_clear_count - kv_zero_count;
        if (restore_cnt > 0U) {
            const uint32_t max_hist_end = (restore_beg + restore_cnt) - win;
            if (!impl_->state_mgr_.has_host_kv_backing() ||
                impl_->host_kv_synced_len_ < max_hist_end) {
                return false;
            }
        }
    }

    // Rewind StateManager cursor & token history (deferring >32K host->VRAM restore to bounded DMA)
    if (!impl_->state_mgr_.rollback_to(target_pos, /*clean_rejected_vram_tail=*/!wrapped, stream)) {
        return false;
    }

    if (wrapped) {
        const uint32_t pool_old = cur / kIndexerPoolStride;
        const uint32_t pool_new = target_pos / kIndexerPoolStride;
        const uint32_t pool_clear_count = (pool_old > pool_new) ? (pool_old - pool_new) : 0U;
        const std::size_t cell_bytes = impl_->state_mgr_.kv_cell_bytes();
        for (uint32_t q = 0U; q < total_qsa; ++q) {
            if (pool_clear_count > 0U &&
                hipMemsetAsync(impl_->state_mgr_.qsa_indexer_pool_by_slot(q, pool_new),
                               0,
                               static_cast<std::size_t>(pool_clear_count) * kIndexerDim * sizeof(fp16_t),
                               stream) != hipSuccess) {
                return false;
            }
            if (kv_zero_count > 0U) {
                const std::size_t zbytes = static_cast<std::size_t>(kv_zero_count) * cell_bytes;
                if (hipMemsetAsync(impl_->state_mgr_.qsa_vram_k_raw_by_slot(q, target_pos),
                                   0, zbytes, stream) != hipSuccess ||
                    hipMemsetAsync(impl_->state_mgr_.qsa_vram_v_raw_by_slot(q, target_pos),
                                   0, zbytes, stream) != hipSuccess) {
                    return false;
                }
            }
        }
        // Restore overwritten ring slots from host_kv via bounded shared_dma_ring_ (0 B extra GTT!)
        for (uint32_t q = 0U; q < bb_qsa && restore_cnt > 0U; ++q) {
            uint32_t done = 0U;
            while (done < restore_cnt) {
                const uint32_t p_rej = restore_beg + done;
                const uint32_t p_hist = p_rej - win;
                const uint32_t slot = p_rej % win;
                const uint32_t span = std::min<uint32_t>(restore_cnt - done, win - slot);
                const std::size_t bytes = static_cast<std::size_t>(span) * cell_bytes;
                if (!impl_->bounced_h2d(impl_->state_mgr_.qsa_vram_k_raw_by_slot(q, slot),
                                        impl_->state_mgr_.host_kv_k_raw_by_slot(q, p_hist),
                                        bytes) ||
                    !impl_->bounced_h2d(impl_->state_mgr_.qsa_vram_v_raw_by_slot(q, slot),
                                        impl_->state_mgr_.host_kv_v_raw_by_slot(q, p_hist),
                                        bytes)) {
                    return false;
                }
                done += span;
            }
        }
    }

    // Restore 30-layer GDN S + 3-tap conv + blk.1 PLE 9-tap conv via bounded pinned DMA
    if (!impl_->bounced_h2d(impl_->state_mgr_.gdn_state_s_by_slot(0),
                            ckpt.gdn_s.data(),
                            kGdnSElems * sizeof(float))) {
        return false;
    }
    for (uint32_t s = 0U; s < kNumGdnLayers; ++s) {
        auto& gs = impl_->gdn_states_[s];
        const float* src = ckpt.gdn_conv.data() + static_cast<std::size_t>(s) * kOneGdnConvElems;
        if (!impl_->bounced_h2d(gs.d_conv_banks[0], src, kOneGdnConvElems * sizeof(float))) {
            return false;
        }
        gs.conv_bank = 0U;
        gs.conv_read_slot = 0U;
        gs.replay_pending = 0U;
        gs.stash_half = 0U;
    }
    if (impl_->ple_state_.reset(stream) != hipSuccess ||
        !impl_->bounced_h2d(impl_->ple_state_.d_conv_banks[0],
                            ckpt.ple_conv.data(),
                            kPleConvElems * sizeof(float))) {
        return false;
    }
    impl_->ple_state_.conv_bank = 0U;
    impl_->ple_state_.conv_read_slot = 0U;

    // Clear QSA raw indexer ring and restore exact unpooled tail + 4D IMRoPE coordinates
    const uint32_t tail_base = target_pos - tail_cnt;
    for (uint32_t q = 0U; q < total_qsa; ++q) {
        auto& ekv = impl_->qsa_kv_views_[q];
        if (ekv.d_idx_k_raw != nullptr && ekv.idx_raw_cap > 0U) {
            if (hipMemsetAsync(ekv.d_idx_k_raw, 0,
                               static_cast<std::size_t>(ekv.idx_raw_cap) * kIndexerDim * sizeof(fp16_t),
                               stream) != hipSuccess) {
                return false;
            }
        }
        if (ekv.d_idx_pos_4d != nullptr && ekv.idx_raw_cap > 0U) {
            if (hipMemsetAsync(ekv.d_idx_pos_4d, 0,
                               static_cast<std::size_t>(ekv.idx_raw_cap) * 4ULL * sizeof(int32_t),
                               stream) != hipSuccess) {
                return false;
            }
        }
    }
    for (uint32_t q = 0U; q < bb_qsa; ++q) {
        auto& ekv = impl_->qsa_kv_views_[q];
        for (uint32_t r = 0U; r < tail_cnt; ++r) {
            const uint32_t rslot = (tail_base + r) % ekv.idx_raw_cap;
            const fp16_t* k_src = ckpt.qsa_idx_tail.data() +
                                  (static_cast<std::size_t>(q) * tail_cnt + r) * kIndexerDim;
            const int32_t* p_src = ckpt.qsa_idx_pos4d.data() +
                                   (static_cast<std::size_t>(q) * tail_cnt + r) * 4U;
            if (!impl_->bounced_h2d(ekv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                                    k_src, kIndexerDim * sizeof(fp16_t)) ||
                !impl_->bounced_h2d(ekv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                                    p_src, 4U * sizeof(int32_t))) {
                return false;
            }
        }
    }

    impl_->prefill_rb1_valid_ = false;
    impl_->rope_pos_delta_ = ckpt.rope_pos_delta;
    impl_->session_has_vision_ = ckpt.has_vision;
    impl_->host_kv_synced_len_ = std::min(impl_->host_kv_synced_len_, target_pos);
    impl_->mtp_host_kv_synced_len_ =
        std::min(impl_->mtp_host_kv_synced_len_,
                 std::min(target_pos, impl_->state_mgr_.mtp_kv_len()));
    return hipStreamSynchronize(stream) == hipSuccess;
}

bool Engine::generate_greedy(const int32_t* prompt_tokens,
                             uint32_t n_prompt,
                             uint32_t max_new_tokens,
                             std::vector<int32_t>* out_tokens,
                             bool stop_on_eog,
                             std::string* err_out) {
    if (out_tokens == nullptr) {
        return set_err(err_out, "out_tokens is null");
    }
    out_tokens->clear();
    if (max_new_tokens == 0U) {
        return true;
    }
    out_tokens->reserve(max_new_tokens);

    int32_t next_tok = 0;
    DecodeOutputs dout{};
    dout.h_greedy_tokens = &next_tok;
    if (!prefill_tokens(prompt_tokens, n_prompt, &dout, nullptr, err_out)) {
        return false;
    }
    out_tokens->push_back(next_tok);
    if (stop_on_eog && impl_->tokenizer_.is_eog_token(next_tok)) {
        return true;
    }

    for (uint32_t step = 1U; step < max_new_tokens; ++step) {
        const int32_t cur_tok = next_tok;
        if (!forward_decode_tokens(&cur_tok, 1U, &dout, /*defer_gdn_commit=*/false,
                                   HcPrecisionMode::kAutoLlamaCpp, err_out)) {
            return false;
        }
        out_tokens->push_back(next_tok);
        if (stop_on_eog && impl_->tokenizer_.is_eog_token(next_tok)) {
            break;
        }
    }
    return true;
}

bool Engine::benchmark_doorbell_handoff(uint32_t warmup_steps,
                                        uint32_t bench_steps,
                                        DoorbellHandoffBenchResult* out_res) noexcept {
    if (!impl_->initialized_ || out_res == nullptr || bench_steps == 0U) {
        return false;
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    (void)hipStreamSynchronize(impl_->stream_compute_);

    auto& db = impl_->doorbells_;
    float* d_accum = impl_->d_result_norm_;  // 2048 FP32 scratch

    // 1. Capture Single 40-Layer Doorbell Graph vs 40-Segment Doorbell Graphs
    hipGraphExec_t full_exec = nullptr;
    {
        if (hipStreamBeginCapture(impl_->stream_capture_, hipStreamCaptureModeThreadLocal) !=
            hipSuccess) {
            return false;
        }
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            k_doorbell_graph_hop_t1<<<dim3(1), dim3(256), 0, impl_->stream_capture_>>>(
                db.device_step_base_seq(), l, db.device_bell(l), db.device_act(l),
                db.device_reply(l), d_accum, db.device_abort_flag());
        }
        k_doorbell_advance_step<<<dim3(1), dim3(32), 0, impl_->stream_capture_>>>(
            db.device_step_base_seq(), kDoorbellStepStride);
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->stream_capture_, &g) != hipSuccess || g == nullptr ||
            hipGraphInstantiate(&full_exec, g, nullptr, nullptr, 0) != hipSuccess) {
            if (g != nullptr) (void)hipGraphDestroy(g);
            return false;
        }
        (void)hipGraphDestroy(g);
    }

    std::array<hipGraphExec_t, kNumBackboneLayers + 1U> seg_execs{};
    auto destroy_bench_graphs = [&]() {
        if (full_exec != nullptr) (void)hipGraphExecDestroy(full_exec);
        for (auto& e : seg_execs) {
            if (e != nullptr) (void)hipGraphExecDestroy(e);
        }
    };

    for (uint32_t l = 0; l <= kNumBackboneLayers; ++l) {
        if (hipStreamBeginCapture(impl_->stream_capture_, hipStreamCaptureModeThreadLocal) !=
            hipSuccess) {
            destroy_bench_graphs();
            return false;
        }
        if (l < kNumBackboneLayers) {
            k_doorbell_graph_hop_t1<<<dim3(1), dim3(256), 0, impl_->stream_capture_>>>(
                db.device_step_base_seq(), l, db.device_bell(l), db.device_act(l),
                db.device_reply(l), d_accum, db.device_abort_flag());
        } else {
            k_doorbell_advance_step<<<dim3(1), dim3(32), 0, impl_->stream_capture_>>>(
                db.device_step_base_seq(), kDoorbellStepStride);
        }
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(impl_->stream_capture_, &g) != hipSuccess || g == nullptr ||
            hipGraphInstantiate(&seg_execs[l], g, nullptr, nullptr, 0) != hipSuccess) {
            if (g != nullptr) (void)hipGraphDestroy(g);
            destroy_bench_graphs();
            return false;
        }
        (void)hipGraphDestroy(g);
    }

    XCAL_CACHELINE_ALIGN std::array<float, kHiddenDim> payload{};
    for (uint32_t i = 0; i < kHiddenDim; ++i) {
        payload[i] = 0.25f;
    }

    auto run_mode = [&](bool use_full, uint32_t steps, double* out_ms) -> bool {
        if (!db.reset()) return false;
        const uint64_t t0 = monotonic_raw_ns();
        for (uint32_t s = 0; s < steps; ++s) {
            const uint64_t base = db.host_step_base_seq();
            if (use_full) {
                if (hipGraphLaunch(full_exec, impl_->stream_compute_) != hipSuccess) return false;
            } else {
                for (uint32_t l = 0; l <= kNumBackboneLayers; ++l) {
                    if (hipGraphLaunch(seg_execs[l], impl_->stream_compute_) != hipSuccess) {
                        return false;
                    }
                }
            }
            for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
                const uint64_t seq = doorbell_make_seq(base, l);
                if (!doorbell_cpu_wait_layer(db.host_bell(l), seq, true)) return false;
                doorbell_cpu_post_reply_auto(
                    db.rebar_host_reply(l), payload.data(), kHiddenDim * sizeof(float), seq,
                    db.uses_rebar_replies());
            }
            db.advance_host_step();
            if (hipStreamSynchronize(impl_->stream_compute_) != hipSuccess) return false;
        }
        *out_ms = static_cast<double>(monotonic_raw_ns() - t0) * 1e-6 / static_cast<double>(steps);
        return true;
    };

    double dummy = 0.0;
    double full_ms = 0.0;
    double seg_ms = 0.0;
    const bool ok = run_mode(true, warmup_steps, &dummy) &&
                    run_mode(true, bench_steps, &full_ms) &&
                    run_mode(false, warmup_steps, &dummy) &&
                    run_mode(false, bench_steps, &seg_ms);

    std::vector<float> h_acc(kHiddenDim, 0.0f);
    if (ok) {
        (void)hipMemcpy(h_acc.data(), d_accum, kHiddenDim * sizeof(float), hipMemcpyDeviceToHost);
    }
    destroy_bench_graphs();
    (void)db.reset();
    if (!ok) {
        return false;
    }

    bool chk = true;
    for (uint32_t i = 0; i < kHiddenDim; ++i) {
        if (std::fabs(h_acc[i] - 10.0f) > 1e-5f) {  // 40 layers * 0.25f == 10.0f
            chk = false;
            break;
        }
    }
    out_res->full_graph_40l_ms_per_step = full_ms;
    out_res->segmented_40l_ms_per_step = seg_ms;
    out_res->full_graph_us_per_layer = (full_ms * 1000.0) / kNumBackboneLayers;
    out_res->segmented_us_per_layer = (seg_ms * 1000.0) / kNumBackboneLayers;
    out_res->checksum_ok = chk;
    return chk;
}

void Engine::reset_telemetry() noexcept {
    impl_->telemetry_ = EngineTelemetry{};
}

EngineTelemetry Engine::telemetry() const noexcept {
    return impl_->telemetry_;
}

const EngineConfig& Engine::config() const noexcept { return impl_->cfg_; }
uint32_t Engine::seq_len() const noexcept { return impl_->state_mgr_.seq_len(); }

PackLoader& Engine::pack() noexcept { return impl_->pack_; }
const PackLoader& Engine::pack() const noexcept { return impl_->pack_; }
Tokenizer& Engine::tokenizer() noexcept { return impl_->tokenizer_; }
const Tokenizer& Engine::tokenizer() const noexcept { return impl_->tokenizer_; }
StateManager& Engine::state_manager() noexcept { return impl_->state_mgr_; }
const StateManager& Engine::state_manager() const noexcept { return impl_->state_mgr_; }
ExpertCache& Engine::expert_cache() noexcept { return impl_->expert_cache_; }
const ExpertCache& Engine::expert_cache() const noexcept { return impl_->expert_cache_; }

void Engine::export_expert_ema(std::vector<uint32_t>* out) const {
    if (impl_ != nullptr) {
        impl_->expert_cache_.export_freq_ema(out);
    }
}

uint32_t Engine::adapt_experts_from_counts(const uint32_t* counts_40x256,
                                           uint32_t max_swaps,
                                           uint32_t min_delta) noexcept {
    if (impl_ == nullptr || counts_40x256 == nullptr) return 0U;
    return impl_->expert_cache_.adapt_from_counts(
        counts_40x256, &impl_->pack_,
        impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr,
        max_swaps, min_delta);
}

bool Engine::start_overlapped_expert_adapt(const uint32_t* counts_40x256,
                                           uint32_t max_swaps,
                                           uint32_t min_delta,
                                           bool skip_ema_blend) noexcept {
    if (impl_ == nullptr || !impl_->initialized_ || (!skip_ema_blend && counts_40x256 == nullptr)) return false;
    return impl_->expert_cache_.start_overlapped_adapt_from_counts(
        counts_40x256, &impl_->pack_,
        impl_->trunk_arena_.is_loaded() ? &impl_->trunk_arena_ : nullptr,
        max_swaps, min_delta, skip_ema_blend);
}

bool Engine::finish_overlapped_expert_adapt() noexcept {
    if (impl_ == nullptr || !impl_->initialized_) return false;
    return impl_->expert_cache_.finish_overlapped_adapt();
}

TrunkExpertArena& Engine::trunk_arena() noexcept { return impl_->trunk_arena_; }
const TrunkExpertArena& Engine::trunk_arena() const noexcept { return impl_->trunk_arena_; }
CpuThreadPool& Engine::cpu_pool() noexcept { return impl_->cpu_pool_; }
HostEmbdPle& Engine::host_embd() noexcept { return impl_->host_embd_; }
AsymmetricDoorbellPool& Engine::doorbell_pool() noexcept { return impl_->doorbells_; }
bool Engine::uses_rebar_doorbell() const noexcept {
    return impl_->doorbells_.uses_rebar_replies() && impl_->use_rebar_io_;
}

hipStream_t Engine::compute_stream() const noexcept { return impl_->stream_compute_; }
const uint8_t* Engine::device_dense_base() const noexcept { return impl_->d_dense_base_; }
const void* Engine::device_dense_tensor_ptr(const PackTensorDesc& td) const noexcept {
    return impl_->dense_dev_ptr(td);
}
Q8_0SView Engine::device_dense_q8_view(const PackTensorDesc& td) const noexcept {
    return impl_->dense_dev_q8(td);
}
const HcMixWeightsGpu& Engine::output_hc_weights() const noexcept { return impl_->output_hc_w_; }
const Q8_0SView& Engine::output_lm_head_q8() const noexcept { return impl_->output_lm_head_w_; }
const uint32_t* Engine::device_draft_vocab_65k() const noexcept { return impl_->d_draft_vocab_65k_; }
QsaKvCacheView& Engine::qsa_kv_view_by_slot(uint32_t qsa_slot) noexcept {
    return impl_->qsa_kv_views_[qsa_slot];
}

bool Engine::mtp_blk40_dense_views(QsaLayerWeightsGpu* out_qsa,
                                   MtpNextnWeightsGpu* out_nextn) const noexcept {
    if (!impl_->initialized_ || impl_->d_dense_base_ == nullptr ||
        out_qsa == nullptr || out_nextn == nullptr) {
        return false;
    }
    auto req_td = [&](const std::string& name) -> const PackTensorDesc* {
        const PackTensorDesc* td = impl_->pack_.find_tensor(name);
        if (td == nullptr ||
            static_cast<PackFileKind>(td->file_kind) != PackFileKind::kDenseGpu) {
            return nullptr;
        }
        return td;
    };
    auto bind_hc = [&](const std::string& prefix, bool has_inject, HcMixWeightsGpu* out_hc) -> bool {
        const auto* td_norm = req_td(prefix + "_norm.weight");
        const auto* td_down = req_td(has_inject ? (prefix + "_down_inject.weight") : (prefix + "_down.weight"));
        const auto* td_up = req_td(prefix + "_up.weight");
        if (!td_norm || !td_down || !td_up) return false;
        out_hc->w_norm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*td_norm));
        out_hc->has_inject = has_inject;
        if (static_cast<DType>(td_down->dtype) == DType::kBF16) {
            out_hc->down_is_bf16 = true;
            out_hc->w_down_inject_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*td_down));
        } else {
            out_hc->down_is_bf16 = false;
            out_hc->w_down_inject_q8 = impl_->dense_dev_q8(*td_down);
        }
        if (static_cast<DType>(td_up->dtype) == DType::kQ8_0S) {
            out_hc->up_is_q8 = true;
            out_hc->w_up_q8 = impl_->dense_dev_q8(*td_up);
        } else {
            out_hc->up_is_q8 = false;
            out_hc->w_up_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*td_up));
        }
        return out_hc->w_norm_f32 != nullptr &&
               (out_hc->down_is_bf16 ? (out_hc->w_down_inject_bf16 != nullptr)
                                     : (out_hc->w_down_inject_q8.qs_plane != nullptr)) &&
               (out_hc->up_is_q8 ? (out_hc->w_up_q8.qs_plane != nullptr)
                                 : (out_hc->w_up_bf16 != nullptr));
    };

    QsaLayerWeightsGpu qw{};
    qw.layer_idx = kMtpLayerIdx;
    const std::string pfx = "blk." + std::to_string(kMtpLayerIdx) + ".";
    if (!bind_hc(pfx + "hc_attn", true, &qw.hc_attn) ||
        !bind_hc(pfx + "hc_ffn", true, &qw.hc_ffn)) {
        return false;
    }
    const auto* tq = req_td(pfx + "attn_q.weight");
    const auto* tk = req_td(pfx + "attn_k.weight");
    const auto* tv = req_td(pfx + "attn_v.weight");
    const auto* to = req_td(pfx + "attn_output.weight");
    const auto* tqn = req_td(pfx + "attn_q_norm.weight");
    const auto* tkn = req_td(pfx + "attn_k_norm.weight");
    const auto* tiq = req_td(pfx + "indexer.q_proj.weight");
    const auto* tik = req_td(pfx + "indexer.k_proj.weight");
    const auto* tiqn = req_td(pfx + "indexer.q_norm.weight");
    const auto* tikn = req_td(pfx + "indexer.k_norm.weight");
    const auto* tgi = req_td(pfx + "ffn_gate_inp.weight");
    const auto* tsgi = req_td(pfx + "ffn_gate_inp_shexp.weight");
    const auto* tsgu = req_td(pfx + "ffn_gate_up_shexp.weight");
    const auto* tsdn = req_td(pfx + "ffn_down_shexp.weight");
    if (!tq || !tk || !tv || !to || !tqn || !tkn || !tiq || !tik || !tiqn || !tikn ||
        !tgi || !tsgi || !tsgu || !tsdn) {
        return false;
    }
    qw.attn.w_q_gate_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tq));
    qw.attn.w_k_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tk));
    qw.attn.w_v_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tv));
    qw.attn.w_out_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*to));
    qw.attn.w_q_norm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*tqn));
    qw.attn.w_k_norm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*tkn));
    qw.attn.w_idx_q_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tiq));
    qw.attn.w_idx_k_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tik));
    qw.attn.w_idx_q_norm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*tiqn));
    qw.attn.w_idx_k_norm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*tikn));
    qw.w_ffn_gate_inp_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tgi));
    qw.w_shexp_gate_inp_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*tsgi));
    qw.w_shexp_gate_up_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tsgu));
    qw.w_shexp_down_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*tsdn));

    MtpNextnWeightsGpu nw{};
    const auto* td_en = req_td(pfx + "nextn.enorm.weight");
    const auto* td_hn = req_td(pfx + "nextn.hnorm.weight");
    const auto* td_eh = req_td(pfx + "nextn.eh_proj.weight");
    if (!td_en || !td_hn || !td_eh || !bind_hc(pfx + "nextn.hc_head", false, &nw.hc_head)) {
        return false;
    }
    nw.w_enorm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*td_en));
    nw.w_hnorm_f32 = static_cast<const float*>(impl_->dense_dev_ptr(*td_hn));
    nw.w_eh_proj_bf16 = static_cast<const bf16_t*>(impl_->dense_dev_ptr(*td_eh));
    if (!nw.w_enorm_f32 || !nw.w_hnorm_f32 || !nw.w_eh_proj_bf16) {
        return false;
    }
    *out_qsa = qw;
    *out_nextn = nw;
    return true;
}

const GdnLayerStateGpu& Engine::gdn_state_by_slot(uint32_t gdn_slot) const noexcept {
    return impl_->gdn_states_[gdn_slot];
}

const PleConvStateGpu& Engine::ple_state_view() const noexcept {
    return impl_->ple_state_;
}

bool Engine::prefill_pipeline_enabled() const noexcept {
    return impl_->prefill_pipeline_.is_initialized();
}

const PrefillTimingBreakdown& Engine::last_prefill_timing() const noexcept {
    return impl_->last_prefill_timing_;
}

const float* Engine::prefill_gdn_rollback_slot1_by_slot(uint32_t gdn_slot) const noexcept {
    return (gdn_slot < kNumGdnLayers) ? impl_->prefill_gdn_s_rb1_[gdn_slot] : nullptr;
}

void* Engine::shared_dma_ring_host_base() noexcept {
    return impl_->shared_dma_ring_.host_base();
}

std::size_t Engine::shared_dma_ring_bytes() const noexcept {
    return impl_->shared_dma_ring_.capacity();
}

void* Engine::decode_cold_kv_slab_dev() noexcept {
    return impl_->d_decode_cold_kv_slab_;
}

std::size_t Engine::decode_cold_kv_slab_bytes() const noexcept {
    return impl_->decode_cold_kv_slab_bytes_;
}

PrefillBf16Context& Engine::prefill_bf16_ctx() noexcept {
    return impl_->prefill_pipeline_.bf16_ctx();
}

const PrefillScratchLayout& Engine::prefill_scratch() const noexcept {
    return impl_->prefill_pipeline_.scratch();
}

uint32_t Engine::prefill_max_macro_tokens() const noexcept {
    return impl_->prefill_pipeline_.is_initialized()
               ? impl_->prefill_pipeline_.config().max_macro_tokens
               : 0U;
}

const float* Engine::last_prefill_h_nextn_dev() const noexcept {
    return impl_->last_prefill_h_nextn_dev_;
}

bool Engine::sync_state_to_state_manager() noexcept {
    if (!impl_->initialized_) {
        return false;
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    if (impl_->state_mgr_.gdn_replay_pending() > 0U && !commit_pending_state()) {
        return false;
    }
    const hipStream_t stream = impl_->stream_compute_;
    for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
        auto& gs = impl_->gdn_states_[s];
        float* dst_slot0 = impl_->state_mgr_.gdn_conv_ring_by_slot(s, 0);
        const float* cur_src = gs.current_conv_slot_dev_ptr();
        if (cur_src != dst_slot0) {
            if (hipMemcpyAsync(dst_slot0, cur_src,
                               static_cast<std::size_t>(kGdnConvHistory) * kGdnConvChannels * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return false;
            }
        }
        gs.conv_bank = 0U;
        gs.conv_read_slot = 0U;
    }
    if (hipMemcpyAsync(impl_->state_mgr_.ple_conv_ring(0),
                       impl_->ple_state_.current_slot_dev_ptr(),
                       static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth * sizeof(float),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
    }
    const uint32_t seq_len = impl_->state_mgr_.seq_len();
    const uint32_t tail_cnt = seq_len % kIndexerPoolStride;
    const uint32_t tail_base = seq_len - tail_cnt;
    const uint32_t num_qsa = impl_->state_mgr_.num_qsa_layers();
    if (!impl_->mirror_host_kv_up_to(seq_len, /*include_mtp=*/true)) {
        return false;
    }
    for (uint32_t q = 0; q < num_qsa; ++q) {
        const auto& ekv = impl_->qsa_kv_views_[q];
        for (uint32_t r = 0; r < tail_cnt; ++r) {
            const uint32_t rslot = (tail_base + r) % ekv.idx_raw_cap;
            if (hipMemcpyAsync(impl_->state_mgr_.qsa_indexer_tail_by_slot(q, r),
                               ekv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                               kIndexerDim * sizeof(fp16_t),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                return false;
            }
        }
    }
    return hipStreamSynchronize(stream) == hipSuccess;
}

bool Engine::sync_state_from_state_manager() noexcept {
    if (!impl_->initialized_) {
        return false;
    }
    (void)impl_->expert_cache_.flush_async_replacement();
    impl_->prefill_rb1_valid_ = false;
    impl_->rope_pos_delta_ = 0;
    impl_->session_has_vision_ = false;
    impl_->host_kv_synced_len_ = impl_->state_mgr_.host_kv_synced_len();
    impl_->mtp_host_kv_synced_len_ = impl_->state_mgr_.host_kv_mtp_synced_len();
    const hipStream_t stream = impl_->stream_compute_;
    for (uint32_t s = 0; s < kNumGdnLayers; ++s) {
        auto& gs = impl_->gdn_states_[s];
        gs.conv_bank = 0U;
        gs.conv_read_slot = 0U;
        gs.replay_pending = 0U;
        gs.stash_half = 0U;
    }
    if (impl_->ple_state_.reset(stream) != hipSuccess ||
        hipMemcpyAsync(impl_->ple_state_.d_conv_banks[0],
                       impl_->state_mgr_.ple_conv_ring(0),
                       static_cast<std::size_t>(kPleConvHistory) * kHcTotalWidth * sizeof(float),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
    }
    impl_->ple_state_.conv_bank = 0U;
    impl_->ple_state_.conv_read_slot = 0U;
    const uint32_t seq_len = impl_->state_mgr_.seq_len();
    const uint32_t tail_cnt = seq_len % kIndexerPoolStride;
    const uint32_t tail_base = seq_len - tail_cnt;
    const uint32_t num_qsa = impl_->state_mgr_.num_qsa_layers();
    for (uint32_t q = 0; q < num_qsa; ++q) {
        auto& ekv = impl_->qsa_kv_views_[q];
        if (hipMemsetAsync(ekv.d_idx_k_raw, 0,
                           static_cast<std::size_t>(ekv.idx_raw_cap) * kIndexerDim * sizeof(fp16_t),
                           stream) != hipSuccess ||
            hipMemsetAsync(ekv.d_idx_pos_4d, 0,
                           static_cast<std::size_t>(ekv.idx_raw_cap) * 4ULL * sizeof(int32_t),
                           stream) != hipSuccess) {
            return false;
        }
        int32_t p4_buf[kIndexerPoolStride][4]{};
        for (uint32_t r = 0; r < tail_cnt; ++r) {
            const uint32_t pos = tail_base + r;
            const uint32_t rslot = pos % ekv.idx_raw_cap;
            p4_buf[r][0] = static_cast<int32_t>(pos);
            p4_buf[r][1] = static_cast<int32_t>(pos);
            p4_buf[r][2] = static_cast<int32_t>(pos);
            p4_buf[r][3] = static_cast<int32_t>(pos);
            if (hipMemcpyAsync(ekv.d_idx_k_raw + static_cast<std::size_t>(rslot) * kIndexerDim,
                               impl_->state_mgr_.qsa_indexer_tail_by_slot(q, r),
                               kIndexerDim * sizeof(fp16_t),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(ekv.d_idx_pos_4d + static_cast<std::size_t>(rslot) * 4U,
                               p4_buf[r], sizeof(p4_buf[r]), hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
        }
    }
    return hipStreamSynchronize(stream) == hipSuccess;
}

}  // namespace xcal
