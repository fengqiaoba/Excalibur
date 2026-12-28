#pragma once

#include <hip/hip_runtime_api.h>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/atomic>
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "xcal/config.hpp"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/telemetry.hpp"
#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// 1. Asymmetric Posted-Write Zero-Sync Doorbell Protocol (docs/06 §1 & M0.2)
//    - GPU -> CPU: GPU system-scope release store into Uncached Mapped Pinned
//      host memory; CPU 0 waits via Raptor Lake WAITPKG (_umonitor + _umwait C0.1).
//    - CPU -> GPU: CPU 0 streams 64 B posted writes (_movdir64b + _mm_sfence())
//      directly into 16 GiB ReBAR BAR0 device VRAM; GPU polls local VRAM with
//      __hip_atomic_load(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + s_sleep(1).
//    - HIP Graph Safe: monotonic sequence numbers are derived on-device from
//      `*d_step_base_seq + layer_id + 1` and incremented by a graph epilog node,
//      requiring zero kernel parameter updates across infinite hipGraphLaunch steps.
// ============================================================================

inline constexpr uint64_t kDoorbellStepStride = 64ULL;
inline constexpr uint64_t kDoorbellAbortSeq = ~0ULL;
inline constexpr uint32_t kDoorbellMaxUniqueMiss = kNumExpertsUsed * kMaxVerifyTokens;  // 40
inline constexpr uint32_t kDoorbellDefaultGpuMaxSpins = 4000000U;

XCAL_HOST_DEVICE constexpr uint64_t doorbell_make_seq(uint64_t step_base,
                                                      uint32_t layer_id) noexcept {
    return step_base + static_cast<uint64_t>(layer_id) + 1ULL;
}

// Allocated in Uncached/Coherent Mapped Pinned Host Memory (GPU write -> CPU 0 read)
struct alignas(64) LayerDoorbell {
    // Cacheline 0 (bytes 0..63): isolated monitor line for CPU 0 _umonitor/_umwait
    uint64_t gpu_ready_seq = 0;  // Monotonic seq (step_id * 64 + layer_id + 1)
    uint16_t n_tokens = 0;       // T in [1..kMaxVerifyTokens]
    uint16_t n_miss_unique = 0;  // Deduplicated CPU cold experts in [0..40] (0 => GPU fast-path!)
    uint16_t layer_id = 0;
    uint16_t flags = 0;
    uint8_t pad_cl0[48]{};

    // Cachelines 1..2 (bytes 64..191): deduplicated missed expert IDs (0..255)
    uint16_t miss_expert_ids[kDoorbellMaxUniqueMiss]{};
    uint8_t pad_ids[48]{};

    // Cachelines 3..15 (bytes 192..1023): routing weights [m * n_tokens + t]
    float miss_weights[kDoorbellMaxUniqueMiss * kMaxVerifyTokens]{};
    uint8_t pad_weights[32]{};
};
static_assert(sizeof(LayerDoorbell) == 1024, "LayerDoorbell must be 16 x 64 B cachelines");

// Allocated in Mapped Pinned Host Memory (GPU burst write -> CPU AVX-VNNI read)
struct alignas(64) LayerActBox {
    float x_f32[kMaxVerifyTokens * kHiddenDim]{};                           // 40,960 B (640 CLs)
    int8_t x_q8[kMaxVerifyTokens * kHiddenDim]{};                           // 10,240 B (160 CLs)
    float x_d[kMaxVerifyTokens * (kHiddenDim / kQ8BlockSize)]{};            //  1,280 B ( 20 CLs)
};
static_assert((sizeof(LayerActBox) % 64) == 0, "LayerActBox must be cacheline-aligned");

// Allocated in 16 GiB ReBAR Host-Visible VRAM (CPU 0 MOVDIR64B write -> GPU read)
struct alignas(64) CpuReplyBox {
    // Cachelines 0..639 (bytes 0..40959): CPU accumulated missed-expert output [T, 2048]
    float cpu_moe_out[kMaxVerifyTokens * kHiddenDim]{};

    // Cacheline 640 (bytes 40960..41023): posted AFTER _mm_sfence() on cpu_moe_out
    uint64_t cpu_done_seq = 0;
    uint64_t reserved[7]{};
};
static_assert(sizeof(CpuReplyBox) == 41024, "CpuReplyBox must be 641 x 64 B cachelines");

// ============================================================================
// 2. CPU 0 Master Thread Primitives (WAITPKG _umonitor/_umwait + MOVDIR64B)
// ============================================================================

// Waits for `h_bell->gpu_ready_seq >= expected_seq` on CPU 0 using WAITPKG C0.1 (_umwait).
// Returns false if timeout expires or GPU writes `kDoorbellAbortSeq`.
inline bool doorbell_cpu_wait_layer(LayerDoorbell* h_bell,
                                    uint64_t expected_seq,
                                    bool use_umwait = true,
                                    uint64_t umwait_cycles = 2048ULL,
                                    uint64_t timeout_ns = 500000000ULL) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
    std::atomic_ref<uint64_t> bell(h_bell->gpu_ready_seq);
    const uint64_t cur0 = bell.load(std::memory_order_acquire);
    if (cur0 == kDoorbellAbortSeq) {
        return false;
    }
    if (cur0 >= expected_seq) {
        return true;
    }

    const uint64_t t0_ns = monotonic_raw_ns();
    while (true) {
        const uint64_t v = bell.load(std::memory_order_acquire);
        if (v == kDoorbellAbortSeq) {
            return false;
        }
        if (v >= expected_seq) {
            return true;
        }
        if ((monotonic_raw_ns() - t0_ns) > timeout_ns) {
            return false;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (use_umwait) {
            _umonitor(&h_bell->gpu_ready_seq);
            const uint64_t v2 = bell.load(std::memory_order_acquire);
            if (v2 == kDoorbellAbortSeq) {
                return false;
            }
            if (v2 >= expected_seq) {
                return true;
            }
            // Control bit 0 == 0 -> C0.1 rapid-wakeup light power/clock throttle
            _umwait(1, rdtsc_now() + umwait_cycles);
        } else {
            _mm_pause();
        }
#endif
    }
#else
    (void)h_bell;
    (void)expected_seq;
    (void)use_umwait;
    (void)umwait_cycles;
    (void)timeout_ns;
    return false;
#endif
}

// Posts `payload_bytes` (must be 64 B-aligned, <= 40,960 B) from 64 B-aligned `src_64b`
// into ReBAR VRAM `h_rebar_reply->cpu_moe_out` via MOVDIR64B + SFENCE, then posts the
// 64 B `cpu_done_seq` cacheline via MOVDIR64B + SFENCE.
inline void doorbell_cpu_post_reply_rebar(CpuReplyBox* h_rebar_reply,
                                          const float* src_64b,
                                          std::size_t payload_bytes,
                                          uint64_t done_seq) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
    if (payload_bytes > 0 && src_64b != nullptr) {
        const auto* src_cl = reinterpret_cast<const uint8_t*>(src_64b);
        auto* dst_cl = reinterpret_cast<uint8_t*>(h_rebar_reply->cpu_moe_out);
        for (std::size_t off = 0; off < payload_bytes; off += 64) {
            _movdir64b(dst_cl + off, src_cl + off);
        }
        _mm_sfence();
    }
    alignas(64) uint64_t done_cl[8] = {done_seq, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    _movdir64b(&h_rebar_reply->cpu_done_seq, done_cl);
    _mm_sfence();
#elif !defined(__HIP_DEVICE_COMPILE__)
    if (payload_bytes > 0 && src_64b != nullptr) {
        std::memcpy(h_rebar_reply->cpu_moe_out, src_64b, payload_bytes);
    }
    std::atomic_ref<uint64_t> c_bell(h_rebar_reply->cpu_done_seq);
    c_bell.store(done_seq, std::memory_order_release);
#else
    (void)h_rebar_reply;
    (void)src_64b;
    (void)payload_bytes;
    (void)done_seq;
#endif
}

inline void doorbell_cpu_post_reply_pinned(CpuReplyBox* h_pinned_reply,
                                           const float* src_64b,
                                           std::size_t payload_bytes,
                                           uint64_t done_seq) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
    if (payload_bytes > 0 && src_64b != nullptr) {
        std::memcpy(h_pinned_reply->cpu_moe_out, src_64b, payload_bytes);
    }
    std::atomic_ref<uint64_t> c_bell(h_pinned_reply->cpu_done_seq);
    c_bell.store(done_seq, std::memory_order_release);
#else
    (void)h_pinned_reply;
    (void)src_64b;
    (void)payload_bytes;
    (void)done_seq;
#endif
}

inline void doorbell_cpu_post_reply_auto(CpuReplyBox* h_reply,
                                         const float* src_64b,
                                         std::size_t payload_bytes,
                                         uint64_t done_seq,
                                         bool use_rebar) noexcept {
    if (use_rebar) {
        doorbell_cpu_post_reply_rebar(h_reply, src_64b, payload_bytes, done_seq);
    } else {
        doorbell_cpu_post_reply_pinned(h_reply, src_64b, payload_bytes, done_seq);
    }
}

inline void doorbell_cpu_post_u64_rebar(void* rebar_dst_64b, uint64_t value) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
    alignas(64) uint64_t cl[8] = {value, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    _movdir64b(rebar_dst_64b, cl);
    _mm_sfence();
#elif !defined(__HIP_DEVICE_COMPILE__)
    *static_cast<uint64_t*>(rebar_dst_64b) = value;
#else
    (void)rebar_dst_64b;
    (void)value;
#endif
}

// ============================================================================
// 3. GPU Device Inline Primitives & HIP-Graph-Capturable Kernels (ScratchSize == 0)
// ============================================================================

#if defined(__HIPCC__)

XCAL_DEVICE XCAL_ALWAYS_INLINE void doorbell_gpu_store_release(uint64_t* d_gpu_ready_seq,
                                                               uint64_t seq) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    hip::atomic_ref<uint64_t, hip::thread_scope_system> bell(*d_gpu_ready_seq);
    bell.store(seq, hip::std::memory_order_release);
#else
    (void)d_gpu_ready_seq;
    (void)seq;
#endif
}

// Polls ReBAR VRAM `d_cpu_done_seq` with system-scope acquire semantics and `s_sleep(1)`.
// Returns true when `*d_cpu_done_seq >= expected_seq`, false on watchdog timeout.
XCAL_DEVICE XCAL_ALWAYS_INLINE bool doorbell_gpu_poll_acquire(
    uint64_t* d_cpu_done_seq,
    uint64_t expected_seq,
    uint64_t* d_abort_notify_bell = nullptr,
    uint32_t max_spins = kDoorbellDefaultGpuMaxSpins) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t spins = 0;
    while (__builtin_nontemporal_load(d_cpu_done_seq) < expected_seq &&
           __hip_atomic_load(d_cpu_done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) <
               expected_seq) {
        __builtin_amdgcn_s_sleep(1);
        if (++spins > max_spins) {
            if (d_abort_notify_bell != nullptr) {
                doorbell_gpu_store_release(d_abort_notify_bell, kDoorbellAbortSeq);
            }
            return false;
        }
    }
    hip::atomic_thread_fence(hip::std::memory_order_acquire, hip::thread_scope_system);
    return true;
#else
    (void)d_cpu_done_seq;
    (void)expected_seq;
    (void)d_abort_notify_bell;
    (void)max_spins;
    return true;
#endif
}

// Publishes `MoeRoutePartition` missed-expert metadata (+ optional FP32/Q8 activations)
// into mapped pinned host memory and rings `d_bell->gpu_ready_seq`.
// Compatible with HIP Graph capture because `seq` is computed from `*d_step_base_seq`.
__global__ __launch_bounds__(256, 4) void k_doorbell_signal_from_partition(
    const uint64_t* __restrict__ d_step_base_seq,
    uint32_t layer_id,
    const MoeRoutePartition* __restrict__ d_part,
    const float* __restrict__ d_act_f32,
    const int8_t* __restrict__ d_act_q8,
    const float* __restrict__ d_act_d,
    LayerDoorbell* __restrict__ d_bell,
    LayerActBox* __restrict__ d_act_box) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t tid = threadIdx.x;
    const uint32_t n_tok = d_part->n_tokens;
    const uint32_t n_miss = d_part->num_cpu_experts;

    if (tid < kDoorbellMaxUniqueMiss) {
        d_bell->miss_expert_ids[tid] =
            (tid < n_miss) ? static_cast<uint16_t>(d_part->cpu_expert_ids[tid]) : uint16_t{0};
    }
    if (tid < kDoorbellMaxUniqueMiss * kMaxVerifyTokens) {
        d_bell->miss_weights[tid] = (tid < n_miss * n_tok) ? d_part->cpu_weights[tid] : 0.0f;
    }

    if (n_miss > 0U && d_act_box != nullptr) {
        const uint32_t total_elems = n_tok * kHiddenDim;
        if (d_act_f32 != nullptr) {
            const uint32_t vec4_cnt = total_elems >> 2U;
            const auto* src4 = reinterpret_cast<const float4*>(d_act_f32);
            auto* dst4 = reinterpret_cast<float4*>(d_act_box->x_f32);
            for (uint32_t i = tid; i < vec4_cnt; i += 256U) {
                dst4[i] = src4[i];
            }
        }
        if (d_act_q8 != nullptr) {
            const uint32_t vec_cnt = total_elems >> 2U;
            const auto* src4 = reinterpret_cast<const uint32_t*>(d_act_q8);
            auto* dst4 = reinterpret_cast<uint32_t*>(d_act_box->x_q8);
            for (uint32_t i = tid; i < vec_cnt; i += 256U) {
                dst4[i] = src4[i];
            }
        }
        if (d_act_d != nullptr) {
            const uint32_t n_blocks = n_tok * (kHiddenDim / kQ8BlockSize);
            for (uint32_t i = tid; i < n_blocks; i += 256U) {
                d_act_box->x_d[i] = d_act_d[i];
            }
        }
    }

    if (tid == 0U) {
        d_bell->n_tokens = static_cast<uint16_t>(n_tok);
        d_bell->n_miss_unique = static_cast<uint16_t>(n_miss);
        d_bell->layer_id = static_cast<uint16_t>(layer_id);
        d_bell->flags = 0U;
    }

    __syncthreads();
    __threadfence_system();
    if (tid == 0U) {
        const uint64_t seq = doorbell_make_seq(*d_step_base_seq, layer_id);
        doorbell_gpu_store_release(&d_bell->gpu_ready_seq, seq);
    }
#else
    (void)d_step_base_seq;
    (void)layer_id;
    (void)d_part;
    (void)d_act_f32;
    (void)d_act_q8;
    (void)d_act_d;
    (void)d_bell;
    (void)d_act_box;
#endif
}

//HIP-Graph-capturable consumer kernel with automatic Fast-Path Bypass:
// - If `d_part != nullptr && d_part->num_cpu_experts == 0`, skips polling `cpu_done_seq`!
// - Otherwise polls ReBAR `d_reply->cpu_done_seq` and copies `cpu_moe_out` via nontemporal loads.
__global__ __launch_bounds__(256, 4) void k_doorbell_wait_cpu_reply(
    const uint64_t* __restrict__ d_step_base_seq,
    uint32_t layer_id,
    uint32_t n_tokens,
    const MoeRoutePartition* __restrict__ d_part,
    CpuReplyBox* __restrict__ d_reply,
    LayerDoorbell* __restrict__ d_abort_bell,
    float* __restrict__ d_out_cpu_moe,
    uint32_t* __restrict__ d_abort_flag) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_skip_or_abort;
    const uint32_t tid = threadIdx.x;
    const uint32_t total_floats = n_tokens * kHiddenDim;

    if (tid == 0U) {
        if (d_abort_flag != nullptr && *d_abort_flag != 0U) {
            s_skip_or_abort = 2U;
        } else if (d_part != nullptr && d_part->num_cpu_experts == 0U) {
            s_skip_or_abort = 1U;  // Fast-path bypass: 100% VRAM hot-cache hit!
        } else {
            const uint64_t seq = doorbell_make_seq(*d_step_base_seq, layer_id);
            uint64_t* abort_ptr = (d_abort_bell != nullptr) ? &d_abort_bell->gpu_ready_seq : nullptr;
            const bool ok = doorbell_gpu_poll_acquire(&d_reply->cpu_done_seq, seq, abort_ptr);
            if (!ok && d_abort_flag != nullptr) {
                *d_abort_flag = 1U;
            }
            s_skip_or_abort = ok ? 0U : 2U;
        }
    }
    __syncthreads();

    if (s_skip_or_abort == 2U) {
        return;
    }
    if (d_out_cpu_moe != nullptr) {
        if (s_skip_or_abort == 1U) {
            for (uint32_t i = tid; i < total_floats; i += 256U) {
                d_out_cpu_moe[i] = 0.0f;
            }
        } else {
            for (uint32_t i = tid; i < total_floats; i += 256U) {
                d_out_cpu_moe[i] = __builtin_nontemporal_load(&d_reply->cpu_moe_out[i]);
            }
        }
    }
#else
    (void)d_step_base_seq;
    (void)layer_id;
    (void)n_tokens;
    (void)d_part;
    (void)d_reply;
    (void)d_abort_bell;
    (void)d_out_cpu_moe;
    (void)d_abort_flag;
#endif
}

// HIP Graph epilog node: advances `*d_step_base_seq += stride` on device with zero host sync.
__global__ __launch_bounds__(32, 1) void k_doorbell_advance_step(
    uint64_t* __restrict__ d_step_base_seq,
    uint64_t stride) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (threadIdx.x == 0U) {
        *d_step_base_seq += stride;
    }
#else
    (void)d_step_base_seq;
    (void)stride;
#endif
}

// Single-layer asymmetric ping-pong hop kernel (capturable as 40 distinct nodes in a HIP Graph):
// 1. Writes 2 KiB quantized activation to mapped pinned `d_act_box->x_q8` + rings `gpu_ready_seq`.
// 2. Polls ReBAR `d_reply->cpu_done_seq` via system-scope acquire + `s_sleep(1)`.
// 3. Consumes 8 KiB (2048 FP32) ReBAR `d_reply->cpu_moe_out` via nontemporal loads into `d_accum`.
__global__ __launch_bounds__(256, 4) void k_doorbell_graph_hop_t1(
    const uint64_t* __restrict__ d_step_base_seq,
    uint32_t layer_id,
    LayerDoorbell* __restrict__ d_bell,
    LayerActBox* __restrict__ d_act_box,
    CpuReplyBox* __restrict__ d_reply,
    float* __restrict__ d_accum_2k,
    uint32_t* __restrict__ d_abort_flag) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_abort;
    const uint32_t tid = threadIdx.x;
    if (tid == 0U) {
        s_abort = (d_abort_flag != nullptr && *d_abort_flag != 0U) ? 1U : 0U;
    }
    __syncthreads();
    if (s_abort != 0U) {
        return;
    }

    const uint64_t seq = doorbell_make_seq(*d_step_base_seq, layer_id);

    // 256 threads * 8 bytes = 2048 B quantized activation payload
    reinterpret_cast<uint64_t*>(d_act_box->x_q8)[tid] =
        seq ^ (static_cast<uint64_t>(tid) << 16U);
    if (tid == 0U) {
        d_bell->n_tokens = 1U;
        d_bell->n_miss_unique = 1U;
        d_bell->layer_id = static_cast<uint16_t>(layer_id);
    }

    __syncthreads();
    __threadfence_system();

    if (tid == 0U) {
        doorbell_gpu_store_release(&d_bell->gpu_ready_seq, seq);
        const bool ok = doorbell_gpu_poll_acquire(
            &d_reply->cpu_done_seq, seq, &d_bell->gpu_ready_seq);
        if (!ok) {
            s_abort = 1U;
            if (d_abort_flag != nullptr) {
                *d_abort_flag = 1U;
            }
        }
    }
    __syncthreads();
    if (s_abort != 0U) {
        return;
    }

    // Consume 8 KiB (2048 floats) written by CPU 0 via MOVDIR64B to ReBAR VRAM
    const float base_add = (layer_id == 0U) ? 0.0f : 1.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8U; ++j) {
        const uint32_t idx = tid + j * 256U;
        const float val = __builtin_nontemporal_load(&d_reply->cpu_moe_out[idx]);
        d_accum_2k[idx] = base_add * d_accum_2k[idx] + val;
    }
#else
    (void)d_step_base_seq;
    (void)layer_id;
    (void)d_bell;
    (void)d_act_box;
    (void)d_reply;
    (void)d_accum_2k;
    (void)d_abort_flag;
#endif
}

#endif  // defined(__HIPCC__)

// ============================================================================
// 4. Static Zero-Alloc Asymmetric Doorbell Pool (40 Backbone Layers)
// ============================================================================

class AsymmetricDoorbellPool {
public:
    AsymmetricDoorbellPool() = default;
    ~AsymmetricDoorbellPool() { release(); }

    AsymmetricDoorbellPool(const AsymmetricDoorbellPool&) = delete;
    AsymmetricDoorbellPool& operator=(const AsymmetricDoorbellPool&) = delete;

    bool init(uint32_t num_layers = kNumBackboneLayers) {
        release();
        if (num_layers == 0 || num_layers > kDoorbellStepStride - 1U) {
            return false;
        }

        const std::size_t bells_bytes = static_cast<std::size_t>(num_layers) * sizeof(LayerDoorbell);
        const std::size_t acts_bytes = static_cast<std::size_t>(num_layers) * sizeof(LayerActBox);
        if (!pinned_uncached_.init(bells_bytes + 256U, PinnedMode::kUncachedDoorbell)) {
            return false;
        }
        if (!pinned_acts_.init(acts_bytes + 256U, PinnedMode::kCachedDma)) {
            release();
            return false;
        }

        void* h_b = nullptr;
        void* d_b = nullptr;
        if (!pinned_uncached_.suballoc(bells_bytes, &h_b, &d_b, kCpuCacheLineBytes)) {
            release();
            return false;
        }
        void* h_a = nullptr;
        void* d_a = nullptr;
        if (!pinned_acts_.suballoc(acts_bytes, &h_a, &d_a, kCpuCacheLineBytes)) {
            release();
            return false;
        }

        const std::size_t replies_bytes = static_cast<std::size_t>(num_layers) * sizeof(CpuReplyBox);
        int is_large_bar = 0;
        (void)hipDeviceGetAttribute(&is_large_bar, hipDeviceAttributeIsLargeBar, 0);
        void* d_rep = nullptr;
        void* h_rep = nullptr;
        if (is_large_bar != 0 &&
            rebar_vram_.init(replies_bytes + 4096U, VramAllocMode::kRebarHostVisible, 0) &&
            rebar_vram_.is_host_accessible()) {
            d_rep = rebar_vram_.suballoc(replies_bytes, kCpuCacheLineBytes);
            if (d_rep != nullptr) {
                const std::size_t rep_off =
                    static_cast<const uint8_t*>(d_rep) -
                    static_cast<const uint8_t*>(rebar_vram_.device_base());
                h_rep = static_cast<uint8_t*>(rebar_vram_.rebar_host_base()) + rep_off;
                use_rebar_replies_ = true;
            }
        }
        if (d_rep == nullptr || h_rep == nullptr) {
            rebar_vram_.release();
            use_rebar_replies_ = false;
            std::fprintf(stderr,
                         "[WARN] ReBAR disabled (IsLargeBar=%d); using PinnedHostArena doorbell fallback\n",
                         is_large_bar);
            if (!pinned_replies_.init(replies_bytes + 4096U, PinnedMode::kNonCoherentDoorbell) ||
                !pinned_replies_.suballoc(replies_bytes, &h_rep, &d_rep, kCpuCacheLineBytes)) {
                release();
                return false;
            }
        }

        if (!ctrl_vram_.init(kPageSize4KiB, VramAllocMode::kDeviceFast, 0)) {
            release();
            return false;
        }
        auto* d_seq = static_cast<uint64_t*>(ctrl_vram_.suballoc(64, 64));
        auto* d_ab = static_cast<uint32_t*>(ctrl_vram_.suballoc(64, 64));
        if (d_seq == nullptr || d_ab == nullptr) {
            release();
            return false;
        }

        num_layers_ = num_layers;
        h_bells_ = static_cast<LayerDoorbell*>(h_b);
        d_bells_ = static_cast<LayerDoorbell*>(d_b);
        h_acts_ = static_cast<LayerActBox*>(h_a);
        d_acts_ = static_cast<LayerActBox*>(d_a);
        h_rebar_replies_ = static_cast<CpuReplyBox*>(h_rep);
        d_rebar_replies_ = static_cast<CpuReplyBox*>(d_rep);
        d_step_base_seq_ = d_seq;
        d_abort_flag_ = d_ab;
        return reset();
    }

    void release() noexcept {
        ctrl_vram_.release();
        rebar_vram_.release();
        pinned_replies_.release();
        pinned_acts_.release();
        pinned_uncached_.release();
        num_layers_ = 0;
        use_rebar_replies_ = false;
        host_step_base_seq_ = 0;
        h_bells_ = nullptr;
        d_bells_ = nullptr;
        h_acts_ = nullptr;
        d_acts_ = nullptr;
        h_rebar_replies_ = nullptr;
        d_rebar_replies_ = nullptr;
        d_step_base_seq_ = nullptr;
        d_abort_flag_ = nullptr;
    }

    bool reset() noexcept {
        if (!is_initialized()) {
            return false;
        }
        std::memset(h_bells_, 0, static_cast<std::size_t>(num_layers_) * sizeof(LayerDoorbell));
        std::memset(h_acts_, 0, static_cast<std::size_t>(num_layers_) * sizeof(LayerActBox));
#if !defined(__HIP_DEVICE_COMPILE__)
        for (uint32_t l = 0; l < num_layers_; ++l) {
            if (use_rebar_replies_) {
                doorbell_cpu_post_u64_rebar(&h_rebar_replies_[l].cpu_done_seq, 0ULL);
            } else {
                std::atomic_ref<uint64_t>(h_rebar_replies_[l].cpu_done_seq)
                    .store(0ULL, std::memory_order_release);
            }
        }
#endif
        if (use_rebar_replies_) {
            if (hipMemset(d_rebar_replies_, 0,
                          static_cast<std::size_t>(num_layers_) * sizeof(CpuReplyBox)) != hipSuccess) {
                return false;
            }
        } else {
            std::memset(h_rebar_replies_, 0,
                        static_cast<std::size_t>(num_layers_) * sizeof(CpuReplyBox));
        }
        if (hipMemset(d_step_base_seq_, 0, sizeof(uint64_t)) != hipSuccess) {
            return false;
        }
        if (hipMemset(d_abort_flag_, 0, sizeof(uint32_t)) != hipSuccess) {
            return false;
        }
        host_step_base_seq_ = 0;
        return true;
    }

    bool is_initialized() const noexcept { return num_layers_ > 0 && h_bells_ != nullptr; }
    bool uses_rebar_replies() const noexcept { return use_rebar_replies_; }
    uint32_t num_layers() const noexcept { return num_layers_; }

    uint64_t host_step_base_seq() const noexcept { return host_step_base_seq_; }
    void advance_host_step() noexcept { host_step_base_seq_ += kDoorbellStepStride; }

    LayerDoorbell* host_bell(uint32_t layer) noexcept { return &h_bells_[layer]; }
    const LayerDoorbell* host_bell(uint32_t layer) const noexcept { return &h_bells_[layer]; }
    LayerDoorbell* device_bell(uint32_t layer) noexcept { return &d_bells_[layer]; }

    LayerActBox* host_act(uint32_t layer) noexcept { return &h_acts_[layer]; }
    const LayerActBox* host_act(uint32_t layer) const noexcept { return &h_acts_[layer]; }
    LayerActBox* device_act(uint32_t layer) noexcept { return &d_acts_[layer]; }

    CpuReplyBox* rebar_host_reply(uint32_t layer) noexcept { return &h_rebar_replies_[layer]; }
    CpuReplyBox* device_reply(uint32_t layer) noexcept { return &d_rebar_replies_[layer]; }

    uint64_t* device_step_base_seq() noexcept { return d_step_base_seq_; }
    uint32_t* device_abort_flag() noexcept { return d_abort_flag_; }

    std::size_t pinned_bytes() const noexcept {
        return pinned_uncached_.capacity() + pinned_acts_.capacity() + pinned_replies_.capacity();
    }
    std::size_t vram_bytes() const noexcept {
        return rebar_vram_.capacity() + ctrl_vram_.capacity();
    }

private:
    uint32_t num_layers_ = 0;
    bool use_rebar_replies_ = false;
    uint64_t host_step_base_seq_ = 0;
    PinnedHostArena pinned_uncached_;
    PinnedHostArena pinned_acts_;
    PinnedHostArena pinned_replies_;
    VramArena rebar_vram_;
    VramArena ctrl_vram_;

    LayerDoorbell* h_bells_ = nullptr;
    LayerDoorbell* d_bells_ = nullptr;
    LayerActBox* h_acts_ = nullptr;
    LayerActBox* d_acts_ = nullptr;
    CpuReplyBox* h_rebar_replies_ = nullptr;
    CpuReplyBox* d_rebar_replies_ = nullptr;
    uint64_t* d_step_base_seq_ = nullptr;
    uint32_t* d_abort_flag_ = nullptr;
};

}  // namespace xcal
