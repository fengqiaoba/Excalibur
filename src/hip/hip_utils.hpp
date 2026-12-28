#pragma once

#include <hip/hip_runtime.h>
#include <hip/atomic>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "xcal/config.hpp"
#include "xcal/types.hpp"

#define XCAL_HIP_RETURN_IF_ERR(expr)          \
    do {                                      \
        const hipError_t _err = (expr);       \
        if (_err != hipSuccess) {             \
            return _err;                      \
        }                                     \
    } while (0)

#define XCAL_HIP_CHECK_ABORT(expr)                                                  \
    do {                                                                            \
        const hipError_t _err = (expr);                                             \
        if (_err != hipSuccess) {                                                   \
            std::fprintf(stderr, "[XCAL-HIP] %s:%d failed: %s (%d)\n",              \
                         __FILE__, __LINE__, hipGetErrorString(_err), (int)_err);   \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

namespace xcal::hip_detail {

// ============================================================================
// 1. Lightweight RAII HIP Event & Stream Wrappers (Host-Side)
// ============================================================================

class ScopedHipEvent {
public:
    ScopedHipEvent() noexcept = default;
    explicit ScopedHipEvent(unsigned flags) noexcept { (void)init(flags); }
    ~ScopedHipEvent() { destroy(); }

    ScopedHipEvent(const ScopedHipEvent&) = delete;
    ScopedHipEvent& operator=(const ScopedHipEvent&) = delete;

    hipError_t init(unsigned flags = hipEventDefault) noexcept {
        destroy();
        return hipEventCreateWithFlags(&ev_, flags);
    }

    void destroy() noexcept {
        if (ev_ != nullptr) {
            (void)hipEventDestroy(ev_);
            ev_ = nullptr;
        }
    }

    hipEvent_t get() const noexcept { return ev_; }

private:
    hipEvent_t ev_ = nullptr;
};

// ============================================================================
// 2. Fast Hardware FP16 / BF16 Conversions & Nonlinearities (gfx1101 RDNA3)
// ============================================================================

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_f16_bits_to_f32(uint16_t bits) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const _Float16 h = __builtin_bit_cast(_Float16, bits);
    return static_cast<float>(h);
#else
    return fp16_t{bits}.to_f32();
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint16_t dev_f32_to_f16_bits(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const _Float16 h = static_cast<_Float16>(v);
    return __builtin_bit_cast(uint16_t, h);
#else
    return fp16_t::from_f32(v).bits;
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_round_via_f16(float v) noexcept {
    return dev_f16_bits_to_f32(dev_f32_to_f16_bits(v));
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_bf16_bits_to_f32(uint16_t bits) noexcept {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void unpack_bf16x2(uint32_t packed, float& f0, float& f1) noexcept {
    f0 = __builtin_bit_cast(float, packed << 16U);
    f1 = __builtin_bit_cast(float, packed & 0xffff0000U);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void unpack_bf16x8(const uint4& v, float out[8]) noexcept {
    unpack_bf16x2(v.x, out[0], out[1]);
    unpack_bf16x2(v.y, out[2], out[3]);
    unpack_bf16x2(v.z, out[4], out[5]);
    unpack_bf16x2(v.w, out[6], out[7]);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void unpack_f16x2(uint32_t packed, float& f0, float& f1) noexcept {
    f0 = dev_f16_bits_to_f32(static_cast<uint16_t>(packed & 0xffffU));
    f1 = dev_f16_bits_to_f32(static_cast<uint16_t>(packed >> 16U));
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void unpack_f16x8(const uint4& v, float out[8]) noexcept {
    unpack_f16x2(v.x, out[0], out[1]);
    unpack_f16x2(v.y, out[2], out[3]);
    unpack_f16x2(v.z, out[4], out[5]);
    unpack_f16x2(v.w, out[6], out[7]);
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + expf(-x));
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float dev_silu(float x) noexcept {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// 3. Wave32 Warp Shuffle Reductions (gfx1101 Native Wave32)
// ============================================================================

XCAL_DEVICE XCAL_ALWAYS_INLINE float wave32_sum_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
#endif
    return v;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE float wave32_max_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 32));
    }
#endif
    return v;
}

// Reduces sum across pairs..16-lane subwaves (SubWidth must be power of 2 in [2..32])
template <int SubWidth>
XCAL_DEVICE XCAL_ALWAYS_INLINE float subwave_sum_f32(float v) noexcept {
    static_assert(SubWidth >= 2 && SubWidth <= 32 && ((SubWidth & (SubWidth - 1)) == 0));
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
    for (int offset = SubWidth >> 1; offset >= 1; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
#endif
    return v;
}

// Deterministic Wave32 argmax (tie-break: smaller index wins)
XCAL_DEVICE XCAL_ALWAYS_INLINE void wave32_argmax_f32(float& val, int32_t& idx) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        const float o_val = __shfl_xor(val, offset, 32);
        const int32_t o_idx = __shfl_xor(idx, offset, 32);
        if ((o_val > val) || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
#else
    (void)val;
    (void)idx;
#endif
}

// ============================================================================
// 4. RDNA3 gfx1101 v_dot4_i32_iu8 Intrinsics & Q8 Block Quantization
// ============================================================================

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc = 0) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // RDNA3 gfx1101 (dot8-insts): sudot4 with a_signed=true, b_signed=true -> v_dot4_i32_iu8
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t sudot4_i8u8(int32_t a_i8, int32_t b_u8, int32_t acc = 0) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a_i8, false, b_u8, acc, false);
#else
    (void)a_i8;
    (void)b_u8;
    return acc;
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t sdot16_i8_u4(const uint4& w, const uint4& x) noexcept {
    int32_t acc = sdot4_i8(static_cast<int32_t>(w.x), static_cast<int32_t>(x.x), 0);
    acc = sdot4_i8(static_cast<int32_t>(w.y), static_cast<int32_t>(x.y), acc);
    acc = sdot4_i8(static_cast<int32_t>(w.z), static_cast<int32_t>(x.z), acc);
    acc = sdot4_i8(static_cast<int32_t>(w.w), static_cast<int32_t>(x.w), acc);
    return acc;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE int32_t sdot8_i8_u2(const uint2& w, const uint2& x) noexcept {
    int32_t acc = sdot4_i8(static_cast<int32_t>(w.x), static_cast<int32_t>(x.x), 0);
    acc = sdot4_i8(static_cast<int32_t>(w.y), static_cast<int32_t>(x.y), acc);
    return acc;
}

// Quantizes 1 float per lane across a 32-lane Wave32 into a bit-exact Q8 block matching CPU RNE.
XCAL_DEVICE XCAL_ALWAYS_INLINE void wave32_quantize_q8_lane(float val,
                                                            int8_t& out_q,
                                                            float& out_d_f16_f32) noexcept {
    const float clean_val = isfinite(val) ? val : 0.0f;
    const float amax = wave32_max_f32(fabsf(clean_val));
    const float d = amax / 127.0f;
    uint16_t d_bits = dev_f32_to_f16_bits(d);
    if ((d_bits & 0x7C00U) == 0x7C00U) {
        d_bits = 0x7BFFU;  // Clamp non-finite FP16 scale to max finite (65504.0f)
    }
    out_d_f16_f32 = dev_f16_bits_to_f32(d_bits);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const float scaled = clean_val * id;
    const float clamped = fminf(fmaxf(isfinite(scaled) ? scaled : 0.0f, -127.0f), 127.0f);
    out_q = static_cast<int8_t>(static_cast<int32_t>(rintf(clamped)));
}

// Quantizes 1 QSA KV head (256 dims = 8 groups of 32 held across 32 Wave32 lanes as d = lane + k*32)
// into compact 272 B Q8_0 layout: [int8_t qs[256] | fp16_t d[8]] (16-byte aligned, coalesced stores, 0 LDS).
XCAL_DEVICE XCAL_ALWAYS_INLINE void wave32_store_kv_head_q8(
    const float v[8],
    uint8_t* dst_head_272,
    uint32_t lane) noexcept {
    int8_t* qs = reinterpret_cast<int8_t*>(dst_head_272);
    uint16_t my_d_bits = 0U;
    #pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        const float clean_v = isfinite(v[k]) ? v[k] : 0.0f;
        const float amax = wave32_max_f32(fabsf(clean_v));
        uint16_t d_bits = dev_f32_to_f16_bits(amax * (1.0f / 127.0f));
        if ((d_bits & 0x7C00U) == 0x7C00U) {
            d_bits = 0x7BFFU;  // Clamp non-finite FP16 scale to max finite (65504.0f)
        }
        const float d_f32 = dev_f16_bits_to_f32(d_bits);
        const float id = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
        const float scaled = clean_v * id;
        const float clamped = fminf(fmaxf(isfinite(scaled) ? scaled : 0.0f, -127.0f), 127.0f);
        qs[k * 32U + lane] = static_cast<int8_t>(static_cast<int32_t>(rintf(clamped)));
        if (lane == k) {
            my_d_bits = d_bits;
        }
    }
    if (lane < 8U) {
        reinterpret_cast<uint16_t*>(dst_head_272 + 256U)[lane] = my_d_bits;
    }
}

XCAL_DEVICE XCAL_ALWAYS_INLINE void unpack_q8x8_to_f32(
    const uint2& qv, float scale, float out[8]) noexcept {
    const int32_t x0 = static_cast<int32_t>(qv.x);
    const int32_t x1 = static_cast<int32_t>(qv.y);
    out[0] = static_cast<float>(static_cast<int8_t>(x0)) * scale;
    out[1] = static_cast<float>(static_cast<int8_t>(x0 >> 8)) * scale;
    out[2] = static_cast<float>(static_cast<int8_t>(x0 >> 16)) * scale;
    out[3] = static_cast<float>(static_cast<int8_t>(x0 >> 24)) * scale;
    out[4] = static_cast<float>(static_cast<int8_t>(x1)) * scale;
    out[5] = static_cast<float>(static_cast<int8_t>(x1 >> 8)) * scale;
    out[6] = static_cast<float>(static_cast<int8_t>(x1 >> 16)) * scale;
    out[7] = static_cast<float>(static_cast<int8_t>(x1 >> 24)) * scale;
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 unpack_q8x8_to_f16x8_u4_h(
    const uint2& qv, uint16_t scale_f16_bits) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    using v2h = _Float16 __attribute__((ext_vector_type(2)));
    const _Float16 hs = __builtin_bit_cast(_Float16, scale_f16_bits);
    const v2h vs = {hs, hs};
    const int32_t x0 = static_cast<int32_t>(qv.x);
    const int32_t x1 = static_cast<int32_t>(qv.y);
    const v2h p0 = v2h{static_cast<_Float16>(static_cast<int8_t>(x0)),
                       static_cast<_Float16>(static_cast<int8_t>(x0 >> 8))} * vs;
    const v2h p1 = v2h{static_cast<_Float16>(static_cast<int8_t>(x0 >> 16)),
                       static_cast<_Float16>(static_cast<int8_t>(x0 >> 24))} * vs;
    const v2h p2 = v2h{static_cast<_Float16>(static_cast<int8_t>(x1)),
                       static_cast<_Float16>(static_cast<int8_t>(x1 >> 8))} * vs;
    const v2h p3 = v2h{static_cast<_Float16>(static_cast<int8_t>(x1 >> 16)),
                       static_cast<_Float16>(static_cast<int8_t>(x1 >> 24))} * vs;
    return uint4{__builtin_bit_cast(uint32_t, p0),
                 __builtin_bit_cast(uint32_t, p1),
                 __builtin_bit_cast(uint32_t, p2),
                 __builtin_bit_cast(uint32_t, p3)};
#else
    float f[8];
    unpack_q8x8_to_f32(qv, fp16_t{scale_f16_bits}.to_f32(), f);
    uint4 r;
    r.x = static_cast<uint32_t>(dev_f32_to_f16_bits(f[0])) | (static_cast<uint32_t>(dev_f32_to_f16_bits(f[1])) << 16U);
    r.y = static_cast<uint32_t>(dev_f32_to_f16_bits(f[2])) | (static_cast<uint32_t>(dev_f32_to_f16_bits(f[3])) << 16U);
    r.z = static_cast<uint32_t>(dev_f32_to_f16_bits(f[4])) | (static_cast<uint32_t>(dev_f32_to_f16_bits(f[5])) << 16U);
    r.w = static_cast<uint32_t>(dev_f32_to_f16_bits(f[6])) | (static_cast<uint32_t>(dev_f32_to_f16_bits(f[7])) << 16U);
    return r;
#endif
}

XCAL_DEVICE XCAL_ALWAYS_INLINE uint4 unpack_q8x8_to_f16x8_u4(
    const uint2& qv, float scale) noexcept {
    float f[8];
    unpack_q8x8_to_f32(qv, scale, f);
    uint4 r;
    r.x = static_cast<uint32_t>(dev_f32_to_f16_bits(f[0])) |
          (static_cast<uint32_t>(dev_f32_to_f16_bits(f[1])) << 16U);
    r.y = static_cast<uint32_t>(dev_f32_to_f16_bits(f[2])) |
          (static_cast<uint32_t>(dev_f32_to_f16_bits(f[3])) << 16U);
    r.z = static_cast<uint32_t>(dev_f32_to_f16_bits(f[4])) |
          (static_cast<uint32_t>(dev_f32_to_f16_bits(f[5])) << 16U);
    r.w = static_cast<uint32_t>(dev_f32_to_f16_bits(f[6])) |
          (static_cast<uint32_t>(dev_f32_to_f16_bits(f[7])) << 16U);
    return r;
}

}  // namespace xcal::hip_detail
