#include "xcal/cpu_pool.hpp"

#include <sys/mman.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <utility>

namespace xcal {

namespace {

bool set_err_msg(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

// Parallel 64 MiB chunked copy from mmap source into HugePageArena while dropping OS page cache
void copy_into_arena_dontneed(uint8_t* dst,
                              const uint8_t* src,
                              std::size_t total_bytes,
                              CpuThreadPool* pool) noexcept {
    static constexpr std::size_t kChunk = 64ULL * 1024 * 1024;
    const uint32_t num_chunks = static_cast<uint32_t>((total_bytes + kChunk - 1ULL) / kChunk);

    struct CopyCtx {
        uint8_t* dst;
        const uint8_t* src;
        std::size_t total_bytes;
    } ctx{dst, src, total_bytes};

    auto copy_one = [](uint32_t idx, CopyCtx* c) noexcept {
        const std::size_t off = static_cast<std::size_t>(idx) * kChunk;
        if (off >= c->total_bytes) {
            return;
        }
        const std::size_t len = std::min(kChunk, c->total_bytes - off);
        std::memcpy(c->dst + off, c->src + off, len);
        const std::size_t adv_beg = (off / kPageSize4KiB) * kPageSize4KiB;
        const std::size_t adv_end = ((off + len) / kPageSize4KiB) * kPageSize4KiB;
        if (adv_end > adv_beg) {
            (void)::madvise(const_cast<uint8_t*>(c->src + adv_beg), adv_end - adv_beg, MADV_DONTNEED);
        }
    };

    if (pool != nullptr && pool->is_running()) {
        struct PoolWrap {
            CopyCtx* c;
            decltype(copy_one) fn;
        } wrap{&ctx, copy_one};
        pool->run_tiles(
            [](uint32_t tile, uint32_t, bool, void* p) {
                auto* w = static_cast<PoolWrap*>(p);
                w->fn(tile, w->c);
            },
            &wrap,
            num_chunks);
        return;
    }

    const uint32_t n_threads = std::min<uint32_t>(8U, std::max<uint32_t>(1U, num_chunks));
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                const uint32_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_chunks) {
                    break;
                }
                copy_one(idx, &ctx);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
}

#if defined(__x86_64__) || defined(_M_X64)

// In-register 8x8 16-bit SSE2 transpose (8 rows x 8 blocks -> 8 blocks x 8 rows)
XCAL_ALWAYS_INLINE void transpose_8x8_u16(const uint16_t* const row_ptrs[8],
                                          uint32_t col_off,
                                          uint16_t out_8x8[8][8]) noexcept {
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[0] + col_off));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[1] + col_off));
    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[2] + col_off));
    const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[3] + col_off));
    const __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[4] + col_off));
    const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[5] + col_off));
    const __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[6] + col_off));
    const __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptrs[7] + col_off));

    const __m128i t0 = _mm_unpacklo_epi16(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi16(r0, r1);
    const __m128i t2 = _mm_unpacklo_epi16(r2, r3);
    const __m128i t3 = _mm_unpackhi_epi16(r2, r3);
    const __m128i t4 = _mm_unpacklo_epi16(r4, r5);
    const __m128i t5 = _mm_unpackhi_epi16(r4, r5);
    const __m128i t6 = _mm_unpacklo_epi16(r6, r7);
    const __m128i t7 = _mm_unpackhi_epi16(r6, r7);

    const __m128i u0 = _mm_unpacklo_epi32(t0, t2);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t2);
    const __m128i u2 = _mm_unpacklo_epi32(t1, t3);
    const __m128i u3 = _mm_unpackhi_epi32(t1, t3);
    const __m128i u4 = _mm_unpacklo_epi32(t4, t6);
    const __m128i u5 = _mm_unpackhi_epi32(t4, t6);
    const __m128i u6 = _mm_unpacklo_epi32(t5, t7);
    const __m128i u7 = _mm_unpackhi_epi32(t5, t7);

    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[0]), _mm_unpacklo_epi64(u0, u4));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[1]), _mm_unpackhi_epi64(u0, u4));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[2]), _mm_unpacklo_epi64(u1, u5));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[3]), _mm_unpackhi_epi64(u1, u5));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[4]), _mm_unpacklo_epi64(u2, u6));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[5]), _mm_unpackhi_epi64(u2, u6));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[6]), _mm_unpacklo_epi64(u3, u7));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_8x8[7]), _mm_unpackhi_epi64(u3, u7));
}

XCAL_ALWAYS_INLINE void transpose_8x8_wsum128(const int16_t* const row_ptrs[8],
                                              uint32_t col_off,
                                              int32_t out_8x8[8][8]) noexcept {
    alignas(32) uint16_t tmp[8][8];
    transpose_8x8_u16(reinterpret_cast<const uint16_t* const*>(row_ptrs), col_off, tmp);
    for (int k = 0; k < 8; ++k) {
        const __m128i v16 = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp[k]));
        const __m256i v32 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(v16), 7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_8x8[k]), v32);
    }
}

XCAL_ALWAYS_INLINE __m256i hsum_8x_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3,
                                         __m256i p4, __m256i p5, __m256i p6, __m256i p7) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    const __m256i h45 = _mm256_hadd_epi32(p4, p5);
    const __m256i h67 = _mm256_hadd_epi32(p6, p7);
    const __m256i h4567 = _mm256_hadd_epi32(h45, h67);
    const __m256i lo = _mm256_permute2x128_si256(h0123, h4567, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(h0123, h4567, 0x31);
    return _mm256_add_epi32(lo, hi);
}

// Core 8-row x K_TOK AVX-VNNI dot-product kernel with L1d burst-transposed d & pre-tiled w_sum
template <uint32_t K_TOK>
XCAL_ALWAYS_INLINE void dot_8rows_vnni(const int8_t* const qs_ptrs[8],
                                       const fp16_t* const d_ptrs[8],
                                       const int16_t* const wsum_ptrs[8],
                                       bool has_wsum,
                                       const uint8_t* const x_u8_ptrs[K_TOK],
                                       const float* const x_d_ptrs[K_TOK],
                                       uint32_t n_blocks,
                                       __m256 acc_out[K_TOK],
                                       const int16_t* pre_tiled_wsum = nullptr) noexcept {
    constexpr uint32_t kChunkBlocks = 64;  // 2048 columns per L1d metadata burst
    alignas(32) uint16_t d_T[kChunkBlocks][8];
    alignas(32) int32_t wsum128_T[kChunkBlocks][8];

    __m256 acc[K_TOK];
    for (uint32_t t = 0; t < K_TOK; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    const __m256i zero = _mm256_setzero_si256();
    const __m256i u8_128 = _mm256_set1_epi8(static_cast<char>(0x80));

    for (uint32_t b0 = 0; b0 < n_blocks; b0 += kChunkBlocks) {
        const uint32_t blk_cnt = std::min<uint32_t>(kChunkBlocks, n_blocks - b0);

        // 1. Burst-load & SIMD-transpose d_plane (and untiled w_sum if needed) into L1d stack
        uint32_t g = 0;
        for (; g + 8 <= blk_cnt; g += 8) {
            transpose_8x8_u16(
                reinterpret_cast<const uint16_t* const*>(d_ptrs), b0 + g, &d_T[g]);
        }
        for (; g < blk_cnt; ++g) {
            for (int r = 0; r < 8; ++r) {
                d_T[g][r] = d_ptrs[r][b0 + g].bits;
            }
        }

        if constexpr (K_TOK > 1) {
            if (has_wsum && pre_tiled_wsum == nullptr) {
                uint32_t gw = 0;
                for (; gw + 8 <= blk_cnt; gw += 8) {
                    transpose_8x8_wsum128(wsum_ptrs, b0 + gw, &wsum128_T[gw]);
                }
                for (; gw < blk_cnt; ++gw) {
                    for (int r = 0; r < 8; ++r) {
                        wsum128_T[gw][r] = static_cast<int32_t>(wsum_ptrs[r][b0 + gw]) << 7;
                    }
                }
            }
        }

        // 2. Pure sequential qs_plane streaming across all K_TOK active tokens
        const std::size_t q_base = static_cast<std::size_t>(b0) * kQ8BlockSize;
        const int8_t* p_qs0 = qs_ptrs[0] + q_base;
        const int8_t* p_qs1 = qs_ptrs[1] + q_base;
        const int8_t* p_qs2 = qs_ptrs[2] + q_base;
        const int8_t* p_qs3 = qs_ptrs[3] + q_base;
        const int8_t* p_qs4 = qs_ptrs[4] + q_base;
        const int8_t* p_qs5 = qs_ptrs[5] + q_base;
        const int8_t* p_qs6 = qs_ptrs[6] + q_base;
        const int8_t* p_qs7 = qs_ptrs[7] + q_base;

        for (uint32_t b = 0; b < blk_cnt; ++b) {
            const std::size_t off = static_cast<std::size_t>(b) * kQ8BlockSize;
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs0 + off));
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs1 + off));
            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs2 + off));
            const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs3 + off));
            const __m256i w4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs4 + off));
            const __m256i w5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs5 + off));
            const __m256i w6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs6 + off));
            const __m256i w7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_qs7 + off));

            const __m256 dw = _mm256_cvtph_ps(
                _mm_load_si128(reinterpret_cast<const __m128i*>(d_T[b])));

            if constexpr (K_TOK == 1) {
                // Single-token DRAM-bound path: compute 128*w_sum in-register on idle ALU ports
                // to save 196 KiB/expert of DDR4 wsum traffic while remaining bit-identical!
                (void)has_wsum;
                (void)wsum_ptrs;
                (void)pre_tiled_wsum;
                (void)wsum128_T;
                const __m256i xu = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(x_u8_ptrs[0] + q_base + off));
                const __m256i c0 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w0),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w0));
                const __m256i c1 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w1),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w1));
                const __m256i c2 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w2),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w2));
                const __m256i c3 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w3),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w3));
                const __m256i c4 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w4),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w4));
                const __m256i c5 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w5),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w5));
                const __m256i c6 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w6),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w6));
                const __m256i c7 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, xu, w7),
                                                    _mm256_dpbusd_avx_epi32(zero, u8_128, w7));
                const __m256i comp = hsum_8x_epi32(c0, c1, c2, c3, c4, c5, c6, c7);
                const __m256 scale = _mm256_mul_ps(dw, _mm256_set1_ps(x_d_ptrs[0][b0 + b]));
                acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(comp), scale, acc[0]);
            } else {
                __m256i bias128;
                if constexpr (K_TOK <= 5) {
                    // DDR4-3200 is 100% bandwidth-bound on 6P+8E: compute 128*w_sum in-register once
                    // across all K_TOK tokens to save 196 KiB/expert of DRAM wsum traffic (bit-identical!).
                    (void)pre_tiled_wsum;
                    (void)has_wsum;
                    (void)wsum128_T;
                    bias128 = hsum_8x_epi32(_mm256_dpbusd_avx_epi32(zero, u8_128, w0),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w1),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w2),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w3),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w4),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w5),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w6),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w7));
                } else if (pre_tiled_wsum != nullptr) {
                    const __m128i ws16 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(pre_tiled_wsum + (b0 + b) * 8U));
                    bias128 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(ws16), 7);
                } else if (has_wsum) {
                    bias128 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wsum128_T[b]));
                } else {
                    bias128 = hsum_8x_epi32(_mm256_dpbusd_avx_epi32(zero, u8_128, w0),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w1),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w2),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w3),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w4),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w5),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w6),
                                            _mm256_dpbusd_avx_epi32(zero, u8_128, w7));
                }

                for (uint32_t t = 0; t < K_TOK; ++t) {
                    const __m256i xu = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(x_u8_ptrs[t] + q_base + off));
                    const __m256i s0 = _mm256_dpbusd_avx_epi32(zero, xu, w0);
                    const __m256i s1 = _mm256_dpbusd_avx_epi32(zero, xu, w1);
                    const __m256i s2 = _mm256_dpbusd_avx_epi32(zero, xu, w2);
                    const __m256i s3 = _mm256_dpbusd_avx_epi32(zero, xu, w3);
                    const __m256i s4 = _mm256_dpbusd_avx_epi32(zero, xu, w4);
                    const __m256i s5 = _mm256_dpbusd_avx_epi32(zero, xu, w5);
                    const __m256i s6 = _mm256_dpbusd_avx_epi32(zero, xu, w6);
                    const __m256i s7 = _mm256_dpbusd_avx_epi32(zero, xu, w7);

                    const __m256i raw_sum = hsum_8x_epi32(s0, s1, s2, s3, s4, s5, s6, s7);
                    const __m256i comp = _mm256_sub_epi32(raw_sum, bias128);
                    const __m256 scale = _mm256_mul_ps(dw, _mm256_set1_ps(x_d_ptrs[t][b0 + b]));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(comp), scale, acc[t]);
                }
            }
        }
    }

    for (uint32_t t = 0; t < K_TOK; ++t) {
        acc_out[t] = acc[t];
    }
}

XCAL_ALWAYS_INLINE float dot_1row_vnni(const int8_t* qs,
                                       const fp16_t* ds,
                                       const int16_t* wsums,
                                       const uint8_t* x_u8,
                                       const float* x_d,
                                       uint32_t n_blocks) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i u8_128 = _mm256_set1_epi8(static_cast<char>(0x80));
    float sumf = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + b * 32U));
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_u8 + b * 32U));
        const __m256i p = _mm256_dpbusd_avx_epi32(zero, x, w);
        const __m128i p128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i p64 = _mm_add_epi32(p128, _mm_shuffle_epi32(p128, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i p32 = _mm_add_epi32(p64, _mm_shuffle_epi32(p64, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t bias128 = 0;
        if (wsums != nullptr) {
            bias128 = static_cast<int32_t>(wsums[b]) << 7;
        } else {
            const __m256i wb = _mm256_dpbusd_avx_epi32(zero, u8_128, w);
            const __m128i b128 = _mm_add_epi32(_mm256_castsi256_si128(wb), _mm256_extracti128_si256(wb, 1));
            const __m128i b64 = _mm_add_epi32(b128, _mm_shuffle_epi32(b128, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i b32 = _mm_add_epi32(b64, _mm_shuffle_epi32(b64, _MM_SHUFFLE(2, 3, 0, 1)));
            bias128 = _mm_cvtsi128_si32(b32);
        }
        const int32_t comp = _mm_cvtsi128_si32(p32) - bias128;
        sumf = std::fmaf(static_cast<float>(comp), ds[b].to_f32() * x_d[b], sumf);
    }
    return sumf;
}

#endif  // x86_64

}  // namespace

// ============================================================================
// TrunkExpertArena
// ============================================================================

bool TrunkExpertArena::load_from_pack(const PackLoader& pack,
                                      CpuThreadPool* pool,
                                      bool strict_2m_hugetlb,
                                      std::string* err_out) {
    release();
    if (!pack.is_open()) {
        return set_err_msg(err_out, "PackLoader is not open");
    }

    const std::size_t exp_bytes =
        static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * kTrunkExpertStrideBytes;
    const std::size_t wsum_bytes =
        static_cast<std::size_t>(kNumBackboneLayers) * kNumExperts * kTrunkExpertWsumStrideBytes;

    if (pack.file_mapped_size(PackFileKind::kExpertsTrunk) < exp_bytes ||
        pack.file_mapped_size(PackFileKind::kWsum) < wsum_bytes) {
        return set_err_msg(err_out, "Pack files smaller than trunk expert / wsum footprint");
    }

    if (!experts_arena_.init(exp_bytes, strict_2m_hugetlb, /*prefault_pages=*/false)) {
        return set_err_msg(err_out,
                           "Failed to allocate 32,640 MiB static HugePageArena for experts_trunk.xcal");
    }
    if (!wsum_tiled_arena_.init(wsum_bytes, /*strict_hugetlb=*/false, /*prefault_pages=*/false)) {
        experts_arena_.release();
        return set_err_msg(err_out, "Failed to allocate 1,920 MiB arena for pre-tiled wsum");
    }

    copy_into_arena_dontneed(static_cast<uint8_t*>(experts_arena_.base()),
                             pack.file_base(PackFileKind::kExpertsTrunk),
                             exp_bytes,
                             pool);

    experts_base_ = static_cast<const uint8_t*>(experts_arena_.base());
    const uint8_t* raw_wsum_src = pack.file_base(PackFileKind::kWsum);
    auto* tiled_dst_base = static_cast<uint8_t*>(wsum_tiled_arena_.base());

    // Pre-transpose wsum directly from mmap into 8-lane SIMD tile layout ([sub8][block][8])
    // in 2MiB THP RAM (eliminates redundant 1.875 GiB untiled wsum_arena_ on 96 GB DDR4).
    const uint32_t total_experts = kNumBackboneLayers * kNumExperts;
    auto pack_one_exp = [&](uint32_t idx) noexcept {
        const auto* src_gu = reinterpret_cast<const int16_t*>(
            raw_wsum_src + static_cast<std::size_t>(idx) * kTrunkExpertWsumStrideBytes);
        const auto* src_dn = reinterpret_cast<const int16_t*>(
            raw_wsum_src + static_cast<std::size_t>(idx) * kTrunkExpertWsumStrideBytes + kTrunkExpertGateUpWsumBytes);
        auto* dst_gu = reinterpret_cast<int16_t*>(
            tiled_dst_base + static_cast<std::size_t>(idx) * kTrunkExpertWsumStrideBytes);
        auto* dst_dn = reinterpret_cast<int16_t*>(
            tiled_dst_base + static_cast<std::size_t>(idx) * kTrunkExpertWsumStrideBytes + kTrunkExpertGateUpWsumBytes);

        for (uint32_t sub = 0; sub < 128U; ++sub) {
            const uint32_t c0 = sub * 4U;
            const uint32_t tile16 = c0 / kGateUpTileRows;
            const uint32_t lane16 = c0 % kGateUpTileRows;
            const uint32_t gr0 = tile16 * (2U * kGateUpTileRows) + lane16;
            const uint32_t ur0 = gr0 + kGateUpTileRows;
            for (uint32_t b = 0; b < 64U; ++b) {
                int16_t* out8 = dst_gu + (sub * 64U + b) * 8U;
                for (uint32_t k = 0; k < 4U; ++k) {
                    out8[k] = src_gu[(gr0 + k) * 64U + b];
                    out8[4U + k] = src_gu[(ur0 + k) * 64U + b];
                }
            }
        }
        for (uint32_t sub = 0; sub < 256U; ++sub) {
            const uint32_t r0 = sub * 8U;
            for (uint32_t b = 0; b < 16U; ++b) {
                int16_t* out8 = dst_dn + (sub * 16U + b) * 8U;
                for (uint32_t k = 0; k < 8U; ++k) {
                    out8[k] = src_dn[(r0 + k) * 16U + b];
                }
            }
        }
    };

    if (pool != nullptr && pool->is_running()) {
        struct TiledWrap { decltype(pack_one_exp)* fn; } wrap{&pack_one_exp};
        pool->run_tiles(
            [](uint32_t tile, uint32_t, bool, void* p) { (*static_cast<TiledWrap*>(p)->fn)(tile); },
            &wrap,
            total_experts);
    } else {
        for (uint32_t idx = 0; idx < total_experts; ++idx) {
            pack_one_exp(idx);
        }
    }

    (void)::madvise(const_cast<uint8_t*>(raw_wsum_src), wsum_bytes, MADV_DONTNEED);
    wsum_tiled_base_ = tiled_dst_base;
    loaded_ = true;
    return true;
}

void TrunkExpertArena::release() noexcept {
    experts_arena_.release();
    wsum_tiled_arena_.release();
    experts_base_ = nullptr;
    wsum_tiled_base_ = nullptr;
    loaded_ = false;
}

const int16_t* TrunkExpertArena::gate_up_tiled_wsum(uint32_t layer, uint32_t expert_id) const noexcept {
    if (wsum_tiled_base_ == nullptr) {
        return nullptr;
    }
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    return reinterpret_cast<const int16_t*>(wsum_tiled_base_ + idx * kTrunkExpertWsumStrideBytes);
}

const int16_t* TrunkExpertArena::down_tiled_wsum(uint32_t layer, uint32_t expert_id) const noexcept {
    if (wsum_tiled_base_ == nullptr) {
        return nullptr;
    }
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    return reinterpret_cast<const int16_t*>(
        wsum_tiled_base_ + idx * kTrunkExpertWsumStrideBytes + kTrunkExpertGateUpWsumBytes);
}

const void* TrunkExpertArena::raw_expert_slot(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    return experts_base_ + idx * kTrunkExpertStrideBytes;
}

Q8_0SView TrunkExpertArena::gate_up_view(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    const uint8_t* ebase = experts_base_ + idx * kTrunkExpertStrideBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertGateUpQsBytes);
    v.w_sum_plane = nullptr;
    v.rows = 2U * kExpertFfnDim;
    v.cols = kHiddenDim;
    return v;
}

Q8_0SView TrunkExpertArena::down_view(uint32_t layer, uint32_t expert_id) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(layer) * kNumExperts + expert_id;
    const uint8_t* ebase = experts_base_ + idx * kTrunkExpertStrideBytes +
                           kTrunkExpertGateUpQsBytes + kTrunkExpertGateUpDBytes;
    Q8_0SView v{};
    v.qs_plane = reinterpret_cast<const int8_t*>(ebase);
    v.d_plane = reinterpret_cast<const fp16_t*>(ebase + kTrunkExpertDownQsBytes);
    v.w_sum_plane = nullptr;
    v.rows = kHiddenDim;
    v.cols = kExpertFfnDim;
    return v;
}

// ============================================================================
// Activation Quantizer & General Q8_0S GEMV
// ============================================================================

void quantize_act_q8_u8(const float* x_f32,
                        uint32_t n_tokens,
                        uint32_t cols,
                        uint8_t* out_u8,
                        float* out_d) noexcept {
    const uint32_t n_blocks = cols / kQ8BlockSize;
#if defined(__x86_64__) || defined(_M_X64)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i pack_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i xor_128 = _mm256_set1_epi8(static_cast<char>(0x80));

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
        uint8_t* qt = out_u8 + static_cast<std::size_t>(t) * cols;
        float* dt = out_d + static_cast<std::size_t>(t) * n_blocks;

        for (uint32_t b = 0; b < n_blocks; ++b) {
            const float* xb = xt + b * 32U;
            __m256 v0 = _mm256_loadu_ps(xb);
            __m256 v1 = _mm256_loadu_ps(xb + 8);
            __m256 v2 = _mm256_loadu_ps(xb + 16);
            __m256 v3 = _mm256_loadu_ps(xb + 24);

            __m256 max_abs = _mm256_andnot_ps(sign_mask, v0);
            max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_mask, v1));
            max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_mask, v2));
            max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_mask, v3));

            __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
            const float amax = _mm_cvtss_f32(m4);

            const float d = amax / 127.0f;
            dt[b] = fp16_t::from_f32(d).to_f32();
            const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
            const __m256 mul = _mm256_set1_ps(id);

            v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

            __m256i i0 = _mm256_cvtps_epi32(v0);
            __m256i i1 = _mm256_cvtps_epi32(v1);
            __m256i i2 = _mm256_cvtps_epi32(v2);
            __m256i i3 = _mm256_cvtps_epi32(v3);

            i0 = _mm256_packs_epi32(i0, i1);
            i2 = _mm256_packs_epi32(i2, i3);
            i0 = _mm256_packs_epi16(i0, i2);
            i0 = _mm256_permutevar8x32_epi32(i0, pack_perm);
            i0 = _mm256_xor_si256(i0, xor_128);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qt + b * 32U), i0);
        }
    }
#else
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_f32 + static_cast<std::size_t>(t) * cols;
        uint8_t* qt = out_u8 + static_cast<std::size_t>(t) * cols;
        float* dt = out_d + static_cast<std::size_t>(t) * n_blocks;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32U; ++j) {
                amax = std::max(amax, std::fabs(xt[b * 32U + j]));
            }
            dt[b] = fp16_t::from_f32(amax / 127.0f).to_f32();
            const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
            for (uint32_t j = 0; j < 32U; ++j) {
                const int32_t q = static_cast<int32_t>(std::nearbyint(xt[b * 32U + j] * id));
                qt[b * 32U + j] = static_cast<uint8_t>(std::clamp(q, -127, 127) + 128);
            }
        }
    }
#endif
}

void q8_0s_gemv_vnni(const Q8_0SView& w,
                     const uint8_t* x_u8,
                     const float* x_d,
                     uint32_t n_tokens,
                     float* out_f32,
                     CpuThreadPool* pool,
                     const uint32_t* row_map,
                     uint32_t num_mapped_rows) noexcept {
    const uint32_t out_rows = (row_map != nullptr) ? num_mapped_rows : w.rows;
    if (out_rows == 0 || n_tokens == 0) {
        return;
    }
    const uint32_t cols = w.cols;
    const uint32_t n_blocks = w.blocks_per_row();
    const bool has_wsum = (w.w_sum_plane != nullptr);

    auto eval_row_span = [&](uint32_t r_beg, uint32_t r_end) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += 5U) {
            const uint32_t kt = std::min<uint32_t>(5U, n_tokens - t0);
            const uint8_t* x_u8_ptrs[5]{};
            const float* x_d_ptrs[5]{};
            for (uint32_t k = 0; k < kt; ++k) {
                x_u8_ptrs[k] = x_u8 + static_cast<std::size_t>(t0 + k) * cols;
                x_d_ptrs[k] = x_d + static_cast<std::size_t>(t0 + k) * n_blocks;
            }

            uint32_t r = r_beg;
            for (; r + 8U <= r_end; r += 8U) {
                const int8_t* qs_ptrs[8];
                const fp16_t* d_ptrs[8];
                const int16_t* wsum_ptrs[8];
                for (uint32_t l = 0; l < 8U; ++l) {
                    const uint32_t phys = (row_map != nullptr) ? row_map[r + l] : (r + l);
                    qs_ptrs[l] = w.row_qs(phys);
                    d_ptrs[l] = w.row_d(phys);
                    wsum_ptrs[l] = has_wsum ? w.row_w_sum(phys) : nullptr;
                }
                __m256 acc[5];
                switch (kt) {
                    case 1: dot_8rows_vnni<1>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, x_u8_ptrs, x_d_ptrs, n_blocks, acc); break;
                    case 2: dot_8rows_vnni<2>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, x_u8_ptrs, x_d_ptrs, n_blocks, acc); break;
                    case 3: dot_8rows_vnni<3>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, x_u8_ptrs, x_d_ptrs, n_blocks, acc); break;
                    case 4: dot_8rows_vnni<4>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, x_u8_ptrs, x_d_ptrs, n_blocks, acc); break;
                    default: dot_8rows_vnni<5>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, x_u8_ptrs, x_d_ptrs, n_blocks, acc); break;
                }
                for (uint32_t k = 0; k < kt; ++k) {
                    _mm256_storeu_ps(out_f32 + static_cast<std::size_t>(t0 + k) * out_rows + r, acc[k]);
                }
            }
            for (; r < r_end; ++r) {
                const uint32_t phys = (row_map != nullptr) ? row_map[r] : r;
                const int8_t* qs = w.row_qs(phys);
                const fp16_t* ds = w.row_d(phys);
                const int16_t* ws = has_wsum ? w.row_w_sum(phys) : nullptr;
                for (uint32_t k = 0; k < kt; ++k) {
                    out_f32[static_cast<std::size_t>(t0 + k) * out_rows + r] =
                        dot_1row_vnni(qs, ds, ws, x_u8_ptrs[k], x_d_ptrs[k], n_blocks);
                }
            }
        }
#else
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint8_t* xu = x_u8 + static_cast<std::size_t>(t) * cols;
            const float* xd = x_d + static_cast<std::size_t>(t) * n_blocks;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint32_t phys = (row_map != nullptr) ? row_map[r] : r;
                const int8_t* qs = w.row_qs(phys);
                const fp16_t* ds = w.row_d(phys);
                float sumf = 0.0f;
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    int32_t sumi = 0;
                    for (uint32_t j = 0; j < 32U; ++j) {
                        sumi += (static_cast<int32_t>(xu[b * 32U + j]) - 128) *
                                static_cast<int32_t>(qs[b * 32U + j]);
                    }
                    sumf += static_cast<float>(sumi) * (ds[b].to_f32() * xd[b]);
                }
                out_f32[static_cast<std::size_t>(t) * out_rows + r] = sumf;
            }
        }
#endif
    };

    if (pool == nullptr || !pool->is_running() || out_rows < 64U) {
        eval_row_span(0, out_rows);
        return;
    }

    static constexpr uint32_t kRowsPerTile = 32U;
    const uint32_t n_tiles = (out_rows + kRowsPerTile - 1U) / kRowsPerTile;
    struct GemvCtx {
        uint32_t out_rows;
        decltype(eval_row_span)* fn;
    } ctx{out_rows, &eval_row_span};

    pool->run_tiles(
        [](uint32_t tile, uint32_t, bool, void* p) {
            auto* c = static_cast<GemvCtx*>(p);
            const uint32_t beg = tile * kRowsPerTile;
            const uint32_t end = std::min(c->out_rows, beg + kRowsPerTile);
            (*c->fn)(beg, end);
        },
        &ctx,
        n_tiles,
        kNumCpuPoolPWorkers);
}

// ============================================================================
// Routed MoE Deduplication & 2-Stage Zero-Barrier AVX-VNNI SwiGLU Engine
// ============================================================================

RoutedMoEBatch build_routed_moe_batch(const int32_t* top_k_ids,
                                      const float* top_k_weights,
                                      uint32_t k_used,
                                      uint32_t n_tokens,
                                      const uint8_t* is_missed_mask) noexcept {
    RoutedMoEBatch out{};
    out.n_tokens = n_tokens;
    std::array<int16_t, kNumExperts> exp_to_slot{};
    exp_to_slot.fill(-1);

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < k_used; ++k) {
            const int32_t eid = top_k_ids[t * k_used + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= kNumExperts) {
                continue;
            }
            if (is_missed_mask != nullptr && is_missed_mask[eid] == 0U) {
                continue;
            }
            int16_t slot = exp_to_slot[eid];
            if (slot < 0) {
                slot = static_cast<int16_t>(out.num_unique_experts++);
                exp_to_slot[eid] = slot;
                out.expert_ids[static_cast<uint32_t>(slot)] = static_cast<uint32_t>(eid);
            }
            out.weights[static_cast<uint32_t>(slot) * n_tokens + t] += top_k_weights[t * k_used + k];
        }
    }
    return out;
}

VnniMoEWorkspace::VnniMoEWorkspace() = default;

namespace {

struct ExpertActiveTokens {
    uint32_t count = 0;
    uint32_t tok_idx[kMaxVerifyTokens]{};
    float weight[kMaxVerifyTokens]{};
    const uint8_t* x_u8_ptrs[kMaxVerifyTokens]{};
    const float* x_d_ptrs[kMaxVerifyTokens]{};
    const uint8_t* h_u8_ptrs[kMaxVerifyTokens]{};
    const float* h_d_ptrs[kMaxVerifyTokens]{};
};

struct MoETwoStageJob {
    const ExpertViewPair* views = nullptr;
    const int16_t* const* gu_tiled_wsums = nullptr;
    const int16_t* const* dn_tiled_wsums = nullptr;
    const ExpertActiveTokens* active = nullptr;
    uint32_t num_experts = 0;
    uint32_t n_tokens = 0;
    float* out_f32 = nullptr;
    bool accumulate_direct = false;
    VnniMoEWorkspace* ws = nullptr;
    CpuThreadPool* pool = nullptr;

    uint32_t p1_pairs_per_tile = 4;
    uint32_t p1_tiles_per_exp = 128;
    uint32_t total_p1_tiles = 0;
    uint32_t e_lim_p1 = 0;

    uint32_t p2_rows_per_tile = 16;
    uint32_t total_p2_tiles = 128;
    uint32_t e_lim_p2 = 126;

    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_p1_tile{0};
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_p2_tile{0};
};

void moe_two_stage_worker(uint32_t worker_idx, bool is_p_core, void* raw_ctx) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    auto& job = *static_cast<MoETwoStageJob*>(raw_ctx);
    VnniMoEWorkspace& ws = *job.ws;
    uint64_t local_tiles = 0;

    // ------------------------------------------------------------------------
    // Stage 1: Fused 8-lane (4 Gate + 4 Up) AVX-VNNI + SwiGLU + per-expert Q8
    // ------------------------------------------------------------------------
    while (true) {
        if (!is_p_core && job.next_p1_tile.load(std::memory_order_relaxed) >= job.e_lim_p1) {
            break;
        }
        const uint32_t tile = job.next_p1_tile.fetch_add(1, std::memory_order_relaxed);
        if (tile >= job.total_p1_tiles) {
            break;
        }
        ++local_tiles;

        const uint32_t m = tile / job.p1_tiles_per_exp;
        const uint32_t sub = tile % job.p1_tiles_per_exp;
        const ExpertActiveTokens& act = job.active[m];
        if (act.count == 0) {
            continue;
        }

        const Q8_0SView& gu = job.views[m].first;
        const int16_t* gu_tiled_base = (job.gu_tiled_wsums != nullptr) ? job.gu_tiled_wsums[m] : nullptr;
        const bool has_wsum = (gu_tiled_base != nullptr) || (gu.w_sum_plane != nullptr);
        const uint32_t c_start = sub * job.p1_pairs_per_tile;
        const uint32_t c_end = c_start + job.p1_pairs_per_tile;
        float* h_exp_base = ws.h_fp32.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;

        for (uint32_t c0 = c_start; c0 < c_end; c0 += 4U) {
            const uint32_t sub8 = c0 / 4U;
            const uint32_t tile16 = c0 / kGateUpTileRows;
            const uint32_t lane16 = c0 % kGateUpTileRows;
            const uint32_t gate_r0 = tile16 * (2U * kGateUpTileRows) + lane16;
            const uint32_t up_r0 = gate_r0 + kGateUpTileRows;

            const int8_t* qs_ptrs[8] = {
                gu.row_qs(gate_r0 + 0), gu.row_qs(gate_r0 + 1), gu.row_qs(gate_r0 + 2), gu.row_qs(gate_r0 + 3),
                gu.row_qs(up_r0 + 0),   gu.row_qs(up_r0 + 1),   gu.row_qs(up_r0 + 2),   gu.row_qs(up_r0 + 3)};
            const fp16_t* d_ptrs[8] = {
                gu.row_d(gate_r0 + 0), gu.row_d(gate_r0 + 1), gu.row_d(gate_r0 + 2), gu.row_d(gate_r0 + 3),
                gu.row_d(up_r0 + 0),   gu.row_d(up_r0 + 1),   gu.row_d(up_r0 + 2),   gu.row_d(up_r0 + 3)};
            const int16_t* wsum_ptrs[8] = {
                gu.row_w_sum(gate_r0 + 0), gu.row_w_sum(gate_r0 + 1), gu.row_w_sum(gate_r0 + 2), gu.row_w_sum(gate_r0 + 3),
                gu.row_w_sum(up_r0 + 0),   gu.row_w_sum(up_r0 + 1),   gu.row_w_sum(up_r0 + 2),   gu.row_w_sum(up_r0 + 3)};
            const int16_t* tiled_ws = (gu_tiled_base != nullptr) ? (gu_tiled_base + sub8 * 64U * 8U) : nullptr;

            __m256 acc[kMaxVerifyTokens];
            switch (act.count) {
                case 1: dot_8rows_vnni<1>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.x_u8_ptrs, act.x_d_ptrs, 64U, acc, tiled_ws); break;
                case 2: dot_8rows_vnni<2>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.x_u8_ptrs, act.x_d_ptrs, 64U, acc, tiled_ws); break;
                case 3: dot_8rows_vnni<3>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.x_u8_ptrs, act.x_d_ptrs, 64U, acc, tiled_ws); break;
                case 4: dot_8rows_vnni<4>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.x_u8_ptrs, act.x_d_ptrs, 64U, acc, tiled_ws); break;
                default: dot_8rows_vnni<5>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.x_u8_ptrs, act.x_d_ptrs, 64U, acc, tiled_ws); break;
            }

            for (uint32_t k = 0; k < act.count; ++k) {
                alignas(32) float gu_vals[8];
                _mm256_store_ps(gu_vals, acc[k]);
                float* hk = h_exp_base + static_cast<std::size_t>(k) * kExpertFfnDim + c0;
                for (uint32_t j = 0; j < 4U; ++j) {
                    const float g = gu_vals[j];
                    const float silu_g = g / (1.0f + std::exp(-g));
                    hk[j] = silu_g * gu_vals[4U + j];
                }
            }
        }

        if (ws.exp_sync[m].p1_rem.fetch_sub(1, std::memory_order_acq_rel) == 1U) {
            uint8_t* hu_base = ws.h_u8.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;
            float* hd_base = ws.h_d.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * (kExpertFfnDim / kQ8BlockSize);
            quantize_act_q8_u8(h_exp_base, act.count, kExpertFfnDim, hu_base, hd_base);
            ws.exp_sync[m].h_ready.store(1U, std::memory_order_release);
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Direct-Register Row-Block Down [2048, 512] + Weighted Sum
    //          (Zero thread-private buffer memset, zero cross-core reduction!)
    // ------------------------------------------------------------------------
    uint32_t known_ready_mask = 0U;

    while (true) {
        if (!is_p_core && job.next_p2_tile.load(std::memory_order_relaxed) >= job.e_lim_p2) {
            break;
        }
        const uint32_t rb = job.next_p2_tile.fetch_add(1, std::memory_order_relaxed);
        if (rb >= job.total_p2_tiles) {
            break;
        }
        ++local_tiles;

        const uint32_t r_start = rb * 16U;
        __m256 out_acc0[kMaxVerifyTokens];
        __m256 out_acc1[kMaxVerifyTokens];
        for (uint32_t t = 0; t < job.n_tokens; ++t) {
            float* dst = job.out_f32 + static_cast<std::size_t>(t) * kHiddenDim + r_start;
            if (job.accumulate_direct) {
                out_acc0[t] = _mm256_loadu_ps(dst);
                out_acc1[t] = _mm256_loadu_ps(dst + 8U);
            } else {
                out_acc0[t] = _mm256_setzero_ps();
                out_acc1[t] = _mm256_setzero_ps();
            }
        }

        for (uint32_t m = 0; m < job.num_experts; ++m) {
            const ExpertActiveTokens& act = job.active[m];
            if (act.count == 0) {
                continue;
            }
            if (m >= 32U || ((known_ready_mask & (1U << m)) == 0U)) {
                while (ws.exp_sync[m].h_ready.load(std::memory_order_acquire) == 0U) {
                    _mm_pause();
                }
                if (m < 32U) {
                    known_ready_mask |= (1U << m);
                }
            }

            const Q8_0SView& dn = job.views[m].second;
            const int16_t* dn_tiled_base = (job.dn_tiled_wsums != nullptr) ? job.dn_tiled_wsums[m] : nullptr;
            const bool has_wsum = (dn_tiled_base != nullptr) || (dn.w_sum_plane != nullptr);

            for (uint32_t sub_half = 0; sub_half < 2U; ++sub_half) {
                const uint32_t r0 = r_start + sub_half * 8U;
                const int8_t* qs_ptrs[8] = {
                    dn.row_qs(r0 + 0), dn.row_qs(r0 + 1), dn.row_qs(r0 + 2), dn.row_qs(r0 + 3),
                    dn.row_qs(r0 + 4), dn.row_qs(r0 + 5), dn.row_qs(r0 + 6), dn.row_qs(r0 + 7)};
                const fp16_t* d_ptrs[8] = {
                    dn.row_d(r0 + 0), dn.row_d(r0 + 1), dn.row_d(r0 + 2), dn.row_d(r0 + 3),
                    dn.row_d(r0 + 4), dn.row_d(r0 + 5), dn.row_d(r0 + 6), dn.row_d(r0 + 7)};
                const int16_t* wsum_ptrs[8] = {
                    dn.row_w_sum(r0 + 0), dn.row_w_sum(r0 + 1), dn.row_w_sum(r0 + 2), dn.row_w_sum(r0 + 3),
                    dn.row_w_sum(r0 + 4), dn.row_w_sum(r0 + 5), dn.row_w_sum(r0 + 6), dn.row_w_sum(r0 + 7)};
                const int16_t* tiled_ws = (dn_tiled_base != nullptr) ? (dn_tiled_base + (r0 / 8U) * 16U * 8U) : nullptr;

                __m256 acc[kMaxVerifyTokens];
                switch (act.count) {
                    case 1: dot_8rows_vnni<1>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.h_u8_ptrs, act.h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 2: dot_8rows_vnni<2>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.h_u8_ptrs, act.h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 3: dot_8rows_vnni<3>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.h_u8_ptrs, act.h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 4: dot_8rows_vnni<4>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.h_u8_ptrs, act.h_d_ptrs, 16U, acc, tiled_ws); break;
                    default: dot_8rows_vnni<5>(qs_ptrs, d_ptrs, wsum_ptrs, has_wsum, act.h_u8_ptrs, act.h_d_ptrs, 16U, acc, tiled_ws); break;
                }

                __m256* dst_acc = (sub_half == 0U) ? out_acc0 : out_acc1;
                for (uint32_t k = 0; k < act.count; ++k) {
                    const uint32_t t = act.tok_idx[k];
                    dst_acc[t] = _mm256_fmadd_ps(acc[k], _mm256_set1_ps(act.weight[k]), dst_acc[t]);
                }
            }
        }

        for (uint32_t t = 0; t < job.n_tokens; ++t) {
            float* dst = job.out_f32 + static_cast<std::size_t>(t) * kHiddenDim + r_start;
            _mm256_storeu_ps(dst, out_acc0[t]);
            _mm256_storeu_ps(dst + 8U, out_acc1[t]);
        }
    }

    job.pool->record_worker_tiles(worker_idx, local_tiles);
#else
    (void)worker_idx;
    (void)is_p_core;
    (void)raw_ctx;
#endif
}

}  // namespace

namespace {

void run_vnni_q8_moe_impl(const ExpertViewPair* expert_views,
                          const int16_t* const* gu_tiled_wsums,
                          const int16_t* const* dn_tiled_wsums,
                          const float* routing_weights_m_by_t,
                          uint32_t num_experts,
                          const float* x_f32,
                          uint32_t n_tokens,
                          float* out_f32,
                          VnniMoEWorkspace& ws,
                          CpuThreadPool& pool,
                          bool accumulate_into_out) noexcept {
    if (n_tokens == 0 || n_tokens > kMaxVerifyTokens) {
        return;
    }
    const std::size_t total_out_floats = static_cast<std::size_t>(n_tokens) * kHiddenDim;
    if (num_experts == 0) {
        if (!accumulate_into_out) {
            std::memset(out_f32, 0, total_out_floats * sizeof(float));
        }
        return;
    }

    // 1. Quantize shared input activation x_f32 [2048, n_tokens] once (< 0.4 us)
    quantize_act_q8_u8(x_f32, n_tokens, kHiddenDim, ws.x_u8.data(), ws.x_d.data());

    std::array<ExpertActiveTokens, VnniMoEWorkspace::kMaxUniqueExperts> active{};
    constexpr uint32_t kP1Pairs = 4U;
    constexpr uint32_t kP1Tpe = kExpertFfnDim / kP1Pairs;   // 128 tiles/expert
    constexpr uint32_t kP2Rows = 16U;
    constexpr uint32_t kP2Tiles = kHiddenDim / kP2Rows;     // 128 row-block tiles
    // 6 P-cores (5 pool + master CPU 0) run ~2x faster than 8 E-cores; guard final 12 tiles
    // so slow E-cores never grab a straggler tail tile at Stage 1 or Stage 2 boundary.
    constexpr uint32_t kETailGuard = 12U;

    for (uint32_t m = 0; m < num_experts; ++m) {
        ExpertActiveTokens& act = active[m];
        uint8_t* hu_base = ws.h_u8.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * kExpertFfnDim;
        float* hd_base = ws.h_d.data() + static_cast<std::size_t>(m) * kMaxVerifyTokens * (kExpertFfnDim / kQ8BlockSize);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float w = routing_weights_m_by_t[m * n_tokens + t];
            if (w != 0.0f) {
                const uint32_t k = act.count++;
                act.tok_idx[k] = t;
                act.weight[k] = w;
                act.x_u8_ptrs[k] = ws.x_u8.data() + static_cast<std::size_t>(t) * kHiddenDim;
                act.x_d_ptrs[k] = ws.x_d.data() + static_cast<std::size_t>(t) * (kHiddenDim / kQ8BlockSize);
                act.h_u8_ptrs[k] = hu_base + static_cast<std::size_t>(k) * kExpertFfnDim;
                act.h_d_ptrs[k] = hd_base + static_cast<std::size_t>(k) * (kExpertFfnDim / kQ8BlockSize);
            }
        }
        if (act.count > 0) {
            ws.exp_sync[m].p1_rem.store(kP1Tpe, std::memory_order_relaxed);
            ws.exp_sync[m].h_ready.store(0U, std::memory_order_relaxed);
        } else {
            ws.exp_sync[m].p1_rem.store(0U, std::memory_order_relaxed);
            ws.exp_sync[m].h_ready.store(1U, std::memory_order_relaxed);
        }
    }

    MoETwoStageJob job{};
    job.views = expert_views;
    job.gu_tiled_wsums = gu_tiled_wsums;
    job.dn_tiled_wsums = dn_tiled_wsums;
    job.active = active.data();
    job.num_experts = num_experts;
    job.n_tokens = n_tokens;
    job.out_f32 = out_f32;
    job.accumulate_direct = accumulate_into_out;
    job.ws = &ws;
    job.pool = &pool;
    job.p1_pairs_per_tile = kP1Pairs;
    job.p1_tiles_per_exp = kP1Tpe;
    job.total_p1_tiles = num_experts * kP1Tpe;
    job.e_lim_p1 = (job.total_p1_tiles > 24U) ? (job.total_p1_tiles - kETailGuard) : job.total_p1_tiles;
    job.p2_rows_per_tile = kP2Rows;
    job.total_p2_tiles = kP2Tiles;
    job.e_lim_p2 = kP2Tiles - kETailGuard;

    pool.run_custom_with_caller(moe_two_stage_worker, &job);
}

}  // namespace

void run_vnni_q8_moe_views(const ExpertViewPair* expert_views,
                           const float* routing_weights_m_by_t,
                           uint32_t num_experts,
                           const float* x_f32,
                           uint32_t n_tokens,
                           float* out_f32,
                           VnniMoEWorkspace& ws,
                           CpuThreadPool& pool,
                           bool accumulate_into_out) noexcept {
    run_vnni_q8_moe_impl(expert_views,
                         nullptr,
                         nullptr,
                         routing_weights_m_by_t,
                         num_experts,
                         x_f32,
                         n_tokens,
                         out_f32,
                         ws,
                         pool,
                         accumulate_into_out);
}

void run_vnni_q8_moe_layer(const TrunkExpertArena& arena,
                           uint32_t layer,
                           const RoutedMoEBatch& batch,
                           const float* x_f32,
                           float* out_f32,
                           VnniMoEWorkspace& ws,
                           CpuThreadPool& pool,
                           bool accumulate_into_out) noexcept {
    std::array<ExpertViewPair, VnniMoEWorkspace::kMaxUniqueExperts> views{};
    std::array<const int16_t*, VnniMoEWorkspace::kMaxUniqueExperts> gu_ws{};
    std::array<const int16_t*, VnniMoEWorkspace::kMaxUniqueExperts> dn_ws{};
    for (uint32_t m = 0; m < batch.num_unique_experts; ++m) {
        const uint32_t eid = batch.expert_ids[m];
        views[m] = {arena.gate_up_view(layer, eid), arena.down_view(layer, eid)};
        gu_ws[m] = arena.gate_up_tiled_wsum(layer, eid);
        dn_ws[m] = arena.down_tiled_wsum(layer, eid);
    }
    run_vnni_q8_moe_impl(views.data(),
                         gu_ws.data(),
                         dn_ws.data(),
                         batch.weights.data(),
                         batch.num_unique_experts,
                         x_f32,
                         batch.n_tokens,
                         out_f32,
                         ws,
                         pool,
                         accumulate_into_out);
}


// ============================================================================
// Small-Batch Prefill (n_tokens <= 256) CPU AVX-VNNI Cold-Expert Engine (Q23 i32)
// ============================================================================

namespace {

struct PrefillColdExpertEntry {
    uint32_t expert_id = 0;
    uint32_t offset = 0;
    uint32_t count = 0;
};

struct PrefillColdVnniState {
    static constexpr uint32_t kMaxTokens = 256U;
    static constexpr uint32_t kTotalWorkers = kNumCpuPoolWorkers + 1U;  // 13 pool + caller P-core 0 = 6P+8E
    std::vector<uint8_t> x_u8;
    std::vector<float> x_d;
    std::array<std::vector<int32_t>, kTotalWorkers> worker_acc;
    std::array<std::vector<float>, kTotalWorkers> worker_h_fp32;
    std::array<std::vector<uint8_t>, kTotalWorkers> worker_h_u8;
    std::array<std::vector<float>, kTotalWorkers> worker_h_d;
    std::array<uint8_t, kTotalWorkers> worker_dirty{};
    std::array<std::array<uint8_t, kMaxTokens>, kTotalWorkers> worker_tok_dirty{};

    void ensure_capacity(uint32_t n_tokens) {
        const std::size_t need_x = static_cast<std::size_t>(n_tokens) * kHiddenDim;
        const std::size_t need_d = static_cast<std::size_t>(n_tokens) * (kHiddenDim / kQ8BlockSize);
        const std::size_t need_h = static_cast<std::size_t>(n_tokens) * kExpertFfnDim;
        const std::size_t need_hd = static_cast<std::size_t>(n_tokens) * (kExpertFfnDim / kQ8BlockSize);
        if (x_u8.size() < need_x) x_u8.resize(need_x);
        if (x_d.size() < need_d) x_d.resize(need_d);
        for (uint32_t w = 0; w < kTotalWorkers; ++w) {
            if (worker_acc[w].size() < need_x) worker_acc[w].resize(need_x);
            if (worker_h_fp32[w].size() < need_h) worker_h_fp32[w].resize(need_h);
            if (worker_h_u8[w].size() < need_h) worker_h_u8[w].resize(need_h);
            if (worker_h_d[w].size() < need_hd) worker_h_d[w].resize(need_hd);
            worker_dirty[w] = 0U;
            std::memset(worker_tok_dirty[w].data(), 0, n_tokens);
        }
    }
};

struct PrefillColdMoEJob {
    const TrunkExpertArena* arena = nullptr;
    uint32_t layer = 0;
    uint32_t n_tokens = 0;
    const PrefillColdExpertEntry* experts = nullptr;
    uint32_t num_experts = 0;
    uint32_t e_core_exp_limit = 0;
    const uint32_t* pair_tok = nullptr;
    const float* pair_w = nullptr;
    PrefillColdVnniState* st = nullptr;
    CpuThreadPool* pool = nullptr;
    XCAL_CACHELINE_ALIGN std::atomic<uint32_t> next_exp{0};
};

void prefill_cold_moe_worker(uint32_t worker_idx, bool is_p_core, void* raw_ctx) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    auto& job = *static_cast<PrefillColdMoEJob*>(raw_ctx);
    PrefillColdVnniState& st = *job.st;
    int32_t* w_acc = st.worker_acc[worker_idx].data();
    uint8_t* w_tok_dirty = st.worker_tok_dirty[worker_idx].data();
    uint64_t local_exps = 0;

    float* h_fp32 = st.worker_h_fp32[worker_idx].data();
    uint8_t* h_u8 = st.worker_h_u8[worker_idx].data();
    float* h_d = st.worker_h_d[worker_idx].data();

    const __m256 v_pos_lim = _mm256_set1_ps(56.0f);
    const __m256 v_neg_lim = _mm256_set1_ps(-56.0f);
    const __m256 v_q22 = _mm256_set1_ps(4194304.0f);

    while (true) {
        if (!is_p_core && job.next_exp.load(std::memory_order_relaxed) >= job.e_core_exp_limit) {
            break;
        }
        const uint32_t idx = job.next_exp.fetch_add(1U, std::memory_order_relaxed);
        if (idx >= job.num_experts) {
            break;
        }
        st.worker_dirty[worker_idx] = 1U;
        ++local_exps;

        const PrefillColdExpertEntry& ent = job.experts[idx];
        for (uint32_t k = 0; k < ent.count; ++k) {
            const uint32_t tok = job.pair_tok[ent.offset + k];
            if (w_tok_dirty[tok] == 0U) {
                std::memset(w_acc + static_cast<std::size_t>(tok) * kHiddenDim,
                            0, kHiddenDim * sizeof(int32_t));
                w_tok_dirty[tok] = 1U;
            }
        }
        const Q8_0SView gu = job.arena->gate_up_view(job.layer, ent.expert_id);
        const Q8_0SView dn = job.arena->down_view(job.layer, ent.expert_id);
        const int16_t* gu_tiled_base = job.arena->gate_up_tiled_wsum(job.layer, ent.expert_id);
        const int16_t* dn_tiled_base = job.arena->down_tiled_wsum(job.layer, ent.expert_id);
        const bool gu_has_ws = (gu_tiled_base != nullptr) || (gu.w_sum_plane != nullptr);
        const bool dn_has_ws = (dn_tiled_base != nullptr) || (dn.w_sum_plane != nullptr);

        // Stage 1: Weight-outer / Token-inner! Each 16 KiB Gate+Up slab stays 100% L1d-resident
        // across ALL tokens routed to this expert -> 1.00x DRAM weight load regardless of ent.count!
        for (uint32_t c0 = 0U; c0 < kExpertFfnDim; c0 += 4U) {
            const uint32_t sub8 = c0 / 4U;
            const uint32_t tile16 = c0 / kGateUpTileRows;
            const uint32_t lane16 = c0 % kGateUpTileRows;
            const uint32_t gate_r0 = tile16 * (2U * kGateUpTileRows) + lane16;
            const uint32_t up_r0 = gate_r0 + kGateUpTileRows;

            const int8_t* qs_ptrs[8] = {
                gu.row_qs(gate_r0 + 0), gu.row_qs(gate_r0 + 1), gu.row_qs(gate_r0 + 2), gu.row_qs(gate_r0 + 3),
                gu.row_qs(up_r0 + 0),   gu.row_qs(up_r0 + 1),   gu.row_qs(up_r0 + 2),   gu.row_qs(up_r0 + 3)};
            const fp16_t* d_ptrs[8] = {
                gu.row_d(gate_r0 + 0), gu.row_d(gate_r0 + 1), gu.row_d(gate_r0 + 2), gu.row_d(gate_r0 + 3),
                gu.row_d(up_r0 + 0),   gu.row_d(up_r0 + 1),   gu.row_d(up_r0 + 2),   gu.row_d(up_r0 + 3)};
            const int16_t* wsum_ptrs[8] = {
                gu.row_w_sum(gate_r0 + 0), gu.row_w_sum(gate_r0 + 1), gu.row_w_sum(gate_r0 + 2), gu.row_w_sum(gate_r0 + 3),
                gu.row_w_sum(up_r0 + 0),   gu.row_w_sum(up_r0 + 1),   gu.row_w_sum(up_r0 + 2),   gu.row_w_sum(up_r0 + 3)};
            const int16_t* tiled_ws = (gu_tiled_base != nullptr) ? (gu_tiled_base + sub8 * 64U * 8U) : nullptr;

            for (uint32_t k0 = 0U; k0 < ent.count; k0 += kMaxVerifyTokens) {
                const uint32_t m = std::min<uint32_t>(kMaxVerifyTokens, ent.count - k0);
                const uint8_t* x_u8_ptrs[kMaxVerifyTokens];
                const float* x_d_ptrs[kMaxVerifyTokens];
                for (uint32_t k = 0; k < m; ++k) {
                    const uint32_t t = job.pair_tok[ent.offset + k0 + k];
                    x_u8_ptrs[k] = st.x_u8.data() + static_cast<std::size_t>(t) * kHiddenDim;
                    x_d_ptrs[k] = st.x_d.data() + static_cast<std::size_t>(t) * (kHiddenDim / kQ8BlockSize);
                }
                __m256 acc[kMaxVerifyTokens];
                switch (m) {
                    case 1: dot_8rows_vnni<1>(qs_ptrs, d_ptrs, wsum_ptrs, gu_has_ws, x_u8_ptrs, x_d_ptrs, 64U, acc, tiled_ws); break;
                    case 2: dot_8rows_vnni<2>(qs_ptrs, d_ptrs, wsum_ptrs, gu_has_ws, x_u8_ptrs, x_d_ptrs, 64U, acc, tiled_ws); break;
                    case 3: dot_8rows_vnni<3>(qs_ptrs, d_ptrs, wsum_ptrs, gu_has_ws, x_u8_ptrs, x_d_ptrs, 64U, acc, tiled_ws); break;
                    case 4: dot_8rows_vnni<4>(qs_ptrs, d_ptrs, wsum_ptrs, gu_has_ws, x_u8_ptrs, x_d_ptrs, 64U, acc, tiled_ws); break;
                    default: dot_8rows_vnni<5>(qs_ptrs, d_ptrs, wsum_ptrs, gu_has_ws, x_u8_ptrs, x_d_ptrs, 64U, acc, tiled_ws); break;
                }
                for (uint32_t k = 0; k < m; ++k) {
                    alignas(32) float gu_vals[8];
                    _mm256_store_ps(gu_vals, acc[k]);
                    float* hk = h_fp32 + static_cast<std::size_t>(k0 + k) * kExpertFfnDim + c0;
                    for (uint32_t j = 0; j < 4U; ++j) {
                        const float g = gu_vals[j];
                        hk[j] = (g / (1.0f + std::exp(-g))) * gu_vals[4U + j];
                    }
                }
            }
        }

        quantize_act_q8_u8(h_fp32, ent.count, kExpertFfnDim, h_u8, h_d);

        // Stage 2: Weight-outer / Token-inner! Each 4 KiB Down slab stays 100% L1d-resident!
        for (uint32_t r0 = 0U; r0 < kHiddenDim; r0 += 8U) {
            const int8_t* qs_ptrs[8] = {
                dn.row_qs(r0 + 0), dn.row_qs(r0 + 1), dn.row_qs(r0 + 2), dn.row_qs(r0 + 3),
                dn.row_qs(r0 + 4), dn.row_qs(r0 + 5), dn.row_qs(r0 + 6), dn.row_qs(r0 + 7)};
            const fp16_t* d_ptrs[8] = {
                dn.row_d(r0 + 0), dn.row_d(r0 + 1), dn.row_d(r0 + 2), dn.row_d(r0 + 3),
                dn.row_d(r0 + 4), dn.row_d(r0 + 5), dn.row_d(r0 + 6), dn.row_d(r0 + 7)};
            const int16_t* wsum_ptrs[8] = {
                dn.row_w_sum(r0 + 0), dn.row_w_sum(r0 + 1), dn.row_w_sum(r0 + 2), dn.row_w_sum(r0 + 3),
                dn.row_w_sum(r0 + 4), dn.row_w_sum(r0 + 5), dn.row_w_sum(r0 + 6), dn.row_w_sum(r0 + 7)};
            const int16_t* tiled_ws = (dn_tiled_base != nullptr) ? (dn_tiled_base + (r0 / 8U) * 16U * 8U) : nullptr;

            for (uint32_t k0 = 0U; k0 < ent.count; k0 += kMaxVerifyTokens) {
                const uint32_t m = std::min<uint32_t>(kMaxVerifyTokens, ent.count - k0);
                const uint8_t* h_u8_ptrs[kMaxVerifyTokens];
                const float* h_d_ptrs[kMaxVerifyTokens];
                for (uint32_t k = 0; k < m; ++k) {
                    h_u8_ptrs[k] = h_u8 + static_cast<std::size_t>(k0 + k) * kExpertFfnDim;
                    h_d_ptrs[k] = h_d + static_cast<std::size_t>(k0 + k) * (kExpertFfnDim / kQ8BlockSize);
                }
                __m256 acc[kMaxVerifyTokens];
                switch (m) {
                    case 1: dot_8rows_vnni<1>(qs_ptrs, d_ptrs, wsum_ptrs, dn_has_ws, h_u8_ptrs, h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 2: dot_8rows_vnni<2>(qs_ptrs, d_ptrs, wsum_ptrs, dn_has_ws, h_u8_ptrs, h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 3: dot_8rows_vnni<3>(qs_ptrs, d_ptrs, wsum_ptrs, dn_has_ws, h_u8_ptrs, h_d_ptrs, 16U, acc, tiled_ws); break;
                    case 4: dot_8rows_vnni<4>(qs_ptrs, d_ptrs, wsum_ptrs, dn_has_ws, h_u8_ptrs, h_d_ptrs, 16U, acc, tiled_ws); break;
                    default: dot_8rows_vnni<5>(qs_ptrs, d_ptrs, wsum_ptrs, dn_has_ws, h_u8_ptrs, h_d_ptrs, 16U, acc, tiled_ws); break;
                }
                for (uint32_t k = 0; k < m; ++k) {
                    const uint32_t tok = job.pair_tok[ent.offset + k0 + k];
                    const float wk = job.pair_w[ent.offset + k0 + k];
                    const __m256 vw = _mm256_mul_ps(acc[k], _mm256_set1_ps(wk));
                    const __m256 vc = _mm256_min_ps(_mm256_max_ps(vw, v_neg_lim), v_pos_lim);
                    const __m256i vq = _mm256_cvtps_epi32(_mm256_mul_ps(vc, v_q22));
                    int32_t* dst = w_acc + static_cast<std::size_t>(tok) * kHiddenDim + r0;
                    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(cur, vq));
                }
            }
        }
    }
    if (local_exps > 0 && job.pool != nullptr) {
        job.pool->record_worker_tiles(worker_idx, local_exps);
    }
#else
    (void)worker_idx; (void)raw_ctx;
#endif
}

}  // namespace

void run_vnni_q8_moe_prefill_cold_i32(const TrunkExpertArena& arena,
                                      uint32_t layer,
                                      const int32_t* top_k_ids,
                                      const float* top_k_weights,
                                      const uint8_t* is_cold_mask_256,
                                      const float* x_f32,
                                      uint32_t n_tokens,
                                      int32_t* out_i32_q22,
                                      CpuThreadPool& pool) noexcept {
    if (n_tokens == 0U || n_tokens > PrefillColdVnniState::kMaxTokens ||
        !arena.is_loaded() || !top_k_ids || !top_k_weights ||
        !is_cold_mask_256 || !x_f32 || !out_i32_q22) {
        return;
    }

    uint32_t counts[kNumExperts]{};
    uint32_t total_pairs = 0U;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < kNumExpertsUsed; ++k) {
            const int32_t raw_e = top_k_ids[static_cast<std::size_t>(t) * kNumExpertsUsed + k];
            if (raw_e >= 0 && static_cast<uint32_t>(raw_e) < kNumExperts &&
                is_cold_mask_256[static_cast<uint32_t>(raw_e)] != 0U) {
                ++counts[static_cast<uint32_t>(raw_e)];
                ++total_pairs;
            }
        }
    }
    if (total_pairs == 0U) {
        std::memset(out_i32_q22, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(int32_t));
        return;
    }

    uint32_t cursors[kNumExperts]{};
    std::array<PrefillColdExpertEntry, kNumExperts> entries{};
    uint32_t num_cold = 0U;
    uint32_t run_off = 0U;
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        if (counts[e] > 0U) {
            cursors[e] = run_off;
            entries[num_cold++] = PrefillColdExpertEntry{e, run_off, counts[e]};
            run_off += counts[e];
        }
    }
    std::sort(entries.begin(), entries.begin() + num_cold,
              [](const PrefillColdExpertEntry& a, const PrefillColdExpertEntry& b) {
                  return (a.count != b.count) ? (a.count > b.count) : (a.expert_id < b.expert_id);
              });

    std::array<uint32_t, PrefillColdVnniState::kMaxTokens * kNumExpertsUsed> pair_tok{};
    std::array<float, PrefillColdVnniState::kMaxTokens * kNumExpertsUsed> pair_w{};
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < kNumExpertsUsed; ++k) {
            const std::size_t idx = static_cast<std::size_t>(t) * kNumExpertsUsed + k;
            const int32_t raw_e = top_k_ids[idx];
            if (raw_e >= 0 && static_cast<uint32_t>(raw_e) < kNumExperts &&
                is_cold_mask_256[static_cast<uint32_t>(raw_e)] != 0U) {
                const uint32_t pos = cursors[static_cast<uint32_t>(raw_e)]++;
                pair_tok[pos] = t;
                pair_w[pos] = top_k_weights[idx];
            }
        }
    }

    static PrefillColdVnniState st;
    st.ensure_capacity(n_tokens);

    {
        struct QCtx {
            const float* x_f32;
            uint8_t* x_u8;
            float* x_d;
            uint32_t n_tokens;
        } qctx{x_f32, st.x_u8.data(), st.x_d.data(), n_tokens};
        static constexpr uint32_t kTokPerTile = 4U;
        const uint32_t n_tiles = (n_tokens + kTokPerTile - 1U) / kTokPerTile;
        pool.run_tiles(
            [](uint32_t tile, uint32_t, bool, void* p) {
                const auto& c = *static_cast<const QCtx*>(p);
                const uint32_t beg = tile * kTokPerTile;
                const uint32_t cnt = std::min<uint32_t>(kTokPerTile, c.n_tokens - beg);
                quantize_act_q8_u8(c.x_f32 + static_cast<std::size_t>(beg) * kHiddenDim,
                                   cnt, kHiddenDim,
                                   c.x_u8 + static_cast<std::size_t>(beg) * kHiddenDim,
                                   c.x_d + static_cast<std::size_t>(beg) * (kHiddenDim / kQ8BlockSize));
            },
            &qctx,
            n_tiles);
    }

    PrefillColdMoEJob job{};
    job.arena = &arena;
    job.layer = layer;
    job.n_tokens = n_tokens;
    job.experts = entries.data();
    job.num_experts = num_cold;
    job.e_core_exp_limit = (num_cold > 6U) ? (num_cold - 2U) : num_cold;
    job.pair_tok = pair_tok.data();
    job.pair_w = pair_w.data();
    job.st = &st;
    job.pool = &pool;
    pool.run_custom_with_caller(prefill_cold_moe_worker, &job);

    uint32_t dirty_ids[PrefillColdVnniState::kTotalWorkers];
    uint32_t n_dirty = 0U;
    for (uint32_t w = 0; w < PrefillColdVnniState::kTotalWorkers; ++w) {
        if (st.worker_dirty[w] != 0U) {
            dirty_ids[n_dirty++] = w;
        }
    }
    if (n_dirty == 0U) {
        std::memset(out_i32_q22, 0, static_cast<std::size_t>(n_tokens) * kHiddenDim * sizeof(int32_t));
        return;
    }

    struct RedCtx {
        const PrefillColdVnniState* st;
        const uint32_t* dirty_ids;
        uint32_t n_dirty;
        uint32_t n_tokens;
        int32_t* out;
    } rctx{&st, dirty_ids, n_dirty, n_tokens, out_i32_q22};
    static constexpr uint32_t kRedTokTile = 2U;
    const uint32_t r_tiles = (n_tokens + kRedTokTile - 1U) / kRedTokTile;
    pool.run_tiles(
        [](uint32_t tile, uint32_t, bool, void* p) {
            const auto& c = *static_cast<const RedCtx*>(p);
            const uint32_t t_beg = tile * kRedTokTile;
            const uint32_t t_end = std::min<uint32_t>(c.n_tokens, t_beg + kRedTokTile);
            for (uint32_t t = t_beg; t < t_end; ++t) {
                uint32_t active_w[PrefillColdVnniState::kTotalWorkers];
                uint32_t n_act = 0U;
                for (uint32_t d = 0U; d < c.n_dirty; ++d) {
                    const uint32_t wid = c.dirty_ids[d];
                    if (c.st->worker_tok_dirty[wid][t] != 0U) {
                        active_w[n_act++] = wid;
                    }
                }
                const std::size_t off0 = static_cast<std::size_t>(t) * kHiddenDim;
                int32_t* dst = c.out + off0;
                if (n_act == 0U) {
                    std::memset(dst, 0, kHiddenDim * sizeof(int32_t));
                    continue;
                }
                const int32_t* src0 = c.st->worker_acc[active_w[0]].data() + off0;
                if (n_act == 1U) {
                    std::memcpy(dst, src0, kHiddenDim * sizeof(int32_t));
                    continue;
                }
#if defined(__x86_64__) || defined(_M_X64)
                for (std::size_t i = 0; i < kHiddenDim; i += 8U) {
                    __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i));
                    for (uint32_t d = 1U; d < n_act; ++d) {
                        const int32_t* sd = c.st->worker_acc[active_w[d]].data() + off0 + i;
                        acc = _mm256_add_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sd)));
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), acc);
                }
#else
                for (std::size_t i = 0; i < kHiddenDim; ++i) {
                    int32_t sum = src0[i];
                    for (uint32_t d = 1U; d < n_act; ++d) {
                        sum += c.st->worker_acc[active_w[d]][off0 + i];
                    }
                    dst[i] = sum;
                }
#endif
            }
        },
        &rctx,
        r_tiles);
}

}  // namespace xcal
