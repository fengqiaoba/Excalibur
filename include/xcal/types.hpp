#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "xcal/config.hpp"

#if defined(__HIPCC__)
#define XCAL_HOST_DEVICE __host__ __device__
#define XCAL_DEVICE __device__
#define XCAL_HOST __host__
#else
#define XCAL_HOST_DEVICE
#define XCAL_DEVICE
#define XCAL_HOST
#endif

#if defined(__GNUC__) || defined(__clang__)
#define XCAL_ALWAYS_INLINE inline __attribute__((always_inline))
#define XCAL_RESTRICT __restrict__
#else
#define XCAL_ALWAYS_INLINE inline
#define XCAL_RESTRICT
#endif

#define XCAL_CACHELINE_ALIGN alignas(::xcal::kCpuCacheLineBytes)
#define XCAL_SECTOR_ALIGN alignas(::xcal::kGpuSectorAlignBytes)
#define XCAL_PAGE_ALIGN alignas(::xcal::kPageSize4KiB)

namespace xcal {

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

inline bool is_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1U)) == 0U;
}

// ============================================================================
// Portable, Bit-Exact BF16 & IEEE FP16 Storage Types (Host GCC 15 + HIP Clang 24)
// ============================================================================

struct bf16_t {
    uint16_t bits;

    constexpr bf16_t() noexcept : bits(0) {}
    constexpr explicit bf16_t(uint16_t raw_bits) noexcept : bits(raw_bits) {}

    XCAL_HOST_DEVICE static constexpr bf16_t from_f32(float v) noexcept {
        const uint32_t u = std::bit_cast<uint32_t>(v);
        // Canonicalize quiet NaN to match ggml_fp32_to_bf16 / hardware RNE
        if ((u & 0x7fffffffU) > 0x7f800000U) {
            return bf16_t{static_cast<uint16_t>((u >> 16) | 0x0040U)};
        }
        const uint32_t rne_bias = 0x00007fffU + ((u >> 16) & 1U);
        return bf16_t{static_cast<uint16_t>((u + rne_bias) >> 16)};
    }

    XCAL_HOST_DEVICE constexpr float to_f32() const noexcept {
        return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    }
};
static_assert(sizeof(bf16_t) == 2 && std::is_trivially_copyable_v<bf16_t>);

struct fp16_t {
    uint16_t bits;

    constexpr fp16_t() noexcept : bits(0) {}
    constexpr explicit fp16_t(uint16_t raw_bits) noexcept : bits(raw_bits) {}

    XCAL_HOST_DEVICE constexpr float to_f32() const noexcept {
        const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
        uint32_t exp = (bits >> 10) & 0x1fU;
        uint32_t mant = bits & 0x03ffU;

        if (exp == 0U) {
            if (mant == 0U) {
                return std::bit_cast<float>(sign);
            }
            // Normalize subnormal FP16
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffU;
            const uint32_t f_exp = (exp + (127U - 15U)) << 23;
            return std::bit_cast<float>(sign | f_exp | (mant << 13));
        }
        if (exp == 0x1fU) {
            // Inf or NaN
            const uint32_t f_mant = (mant != 0U) ? ((mant << 13) | 0x00400000U) : 0U;
            return std::bit_cast<float>(sign | 0x7f800000U | f_mant);
        }
        const uint32_t f_exp = (exp + (127U - 15U)) << 23;
        return std::bit_cast<float>(sign | f_exp | (mant << 13));
    }

    XCAL_HOST_DEVICE static constexpr fp16_t from_f32(float v) noexcept {
        const uint32_t u = std::bit_cast<uint32_t>(v);
        const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000U);
        const uint32_t abs_u = u & 0x7fffffffU;

        if (abs_u >= 0x47800000U) {
            // Overflow -> Inf, or NaN
            if (abs_u > 0x7f800000U) {
                const uint16_t nan_payload = static_cast<uint16_t>((abs_u >> 13) & 0x03ffU);
                return fp16_t{static_cast<uint16_t>(sign | 0x7e00U | nan_payload)};
            }
            return fp16_t{static_cast<uint16_t>(sign | 0x7c00U)};
        }
        if (abs_u < 0x33000000U) {
            // Too small for FP16 subnormal -> signed zero
            return fp16_t{sign};
        }
        if (abs_u < 0x38800000U) {
            // Subnormal FP16 with round-to-nearest-even (exp in [102, 112] -> shift in [1, 11])
            const uint32_t exp = abs_u >> 23;
            const uint32_t mant = (abs_u & 0x007fffffU) | 0x00800000U;
            const uint32_t shift = 113U - exp;
            const uint32_t half_bit = 1U << (shift + 12U);
            const uint32_t odd = (mant >> (shift + 13U)) & 1U;
            const uint32_t rounded = (mant + (half_bit - 1U) + odd) >> (shift + 13U);
            return fp16_t{static_cast<uint16_t>(sign | rounded)};
        }

        const uint32_t rebiased = abs_u - 0x38000000U;
        const uint32_t odd = (rebiased >> 13) & 1U;
        const uint32_t rounded = (rebiased + 0x00000fffU + odd) >> 13;
        return fp16_t{static_cast<uint16_t>(sign | rounded)};
    }
};
static_assert(sizeof(fp16_t) == 2 && std::is_trivially_copyable_v<fp16_t>);

// ============================================================================
// Quantization Formats: Raw GGUF Q8_0 vs Excalibur De-interleaved Q8_0S Planes
// ============================================================================

inline constexpr uint32_t kQ8BlockSize = 32;

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    fp16_t d;                    // IEEE FP16 block scale (2 bytes)
    int8_t qs[kQ8BlockSize];     // 32 signed int8 weights (32 bytes)
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ8_0) == 34, "GGUF block_q8_0 must be strictly 34 bytes");

enum class DType : uint8_t {
    kF32 = 0,
    kF16 = 1,
    kBF16 = 2,
    kQ8_0S = 3,  // De-interleaved 128 B-aligned qs_plane + d_plane (+ optional w_sum_plane)
};

// De-interleaved Q8_0S tensor view (128-byte aligned planes for coalesced GPU int4/WMMA
// and zero-compensation-overhead CPU AVX-VNNI vpdpbusd):
// - qs_plane:    int8_t[rows * cols]
// - d_plane:     fp16_t[rows * (cols / 32)]
// - w_sum_plane: optional int16_t[rows * (cols / 32)] where w_sum = sum_{i=0..31} qs[i]
struct Q8_0SView {
    const int8_t* qs_plane = nullptr;
    const fp16_t* d_plane = nullptr;
    const int16_t* w_sum_plane = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;

    XCAL_HOST_DEVICE constexpr uint32_t blocks_per_row() const noexcept {
        return cols / kQ8BlockSize;
    }

    XCAL_HOST_DEVICE constexpr const int8_t* row_qs(uint32_t r) const noexcept {
        return qs_plane + static_cast<std::size_t>(r) * cols;
    }

    XCAL_HOST_DEVICE constexpr const fp16_t* row_d(uint32_t r) const noexcept {
        return d_plane + static_cast<std::size_t>(r) * blocks_per_row();
    }

    XCAL_HOST_DEVICE constexpr const int16_t* row_w_sum(uint32_t r) const noexcept {
        return w_sum_plane
                   ? (w_sum_plane + static_cast<std::size_t>(r) * blocks_per_row())
                   : nullptr;
    }
};

// Runtime activation quantization row for T in [1..5] (Q8_1-style FP32 scale + sum)
struct alignas(64) QuantActBlock32 {
    int8_t qs[kQ8BlockSize];
    float d;
    float sum;  // sum_{i=0..31} qs[i] * d (or raw int sum depending on kernel path)
};

}  // namespace xcal
