#include "xcal/cpu_pool.hpp"

#include <sys/mman.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <utility>

namespace xcal {

namespace {

bool set_ple_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

XCAL_ALWAYS_INLINE void dequant_q8_block32_f32(const int8_t* qs, float d, float* dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const __m256 vd = _mm256_set1_ps(d);
    for (uint32_t off = 0; off < 32U; off += 8U) {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + off));
        const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        _mm256_storeu_ps(dst + off, _mm256_mul_ps(qf, vd));
    }
#else
    for (uint32_t j = 0; j < 32U; ++j) {
        dst[j] = static_cast<float>(qs[j]) * d;
    }
#endif
}

XCAL_ALWAYS_INLINE void dequant_ple_row_128(const uint8_t* table_base,
                                            uint64_t row_idx,
                                            float* out_128) noexcept {
    const auto* blks = reinterpret_cast<const RawBlockQ8_0*>(table_base + row_idx * kPleRowBytes);
    for (std::size_t b = 0; b < kPleRowQ8Blocks; ++b) {
        dequant_q8_block32_f32(blks[b].qs, blks[b].d.to_f32(), out_128 + b * kQ8BlockSize);
    }
}

}  // namespace

bool HostEmbdPle::init(const PackLoader& pack, bool mlock_tok_embd, std::string* err_out) {
    pack_ = nullptr;
    if (!pack.is_open()) {
        return set_ple_err(err_out, "PackLoader is not open");
    }

    const PackTensorDesc* tok_td = pack.find_tensor("token_embd.weight");
    if (tok_td == nullptr || static_cast<DType>(tok_td->dtype) != DType::kQ8_0S) {
        return set_ple_err(err_out, "Missing or non-Q8_0S token_embd.weight in pack");
    }
    tok_embd_view_ = pack.tensor_q8_view(*tok_td);
    if (tok_embd_view_.cols != kHiddenDim || tok_embd_view_.rows != kVocabSize) {
        return set_ple_err(err_out, "Unexpected token_embd.weight dimensions");
    }

    if (mlock_tok_embd) {
        const uint8_t* tbase = pack.file_base(PackFileKind::kTokEmbd);
        const std::size_t tsize = pack.file_mapped_size(PackFileKind::kTokEmbd);
        if (tbase != nullptr && tsize > 0) {
            (void)::mlock(tbase, tsize);
        }
    }

    ple_meta_ = pack.ple_meta();
    if (ple_meta_.total_heads != kPleNumHeads ||
        ple_meta_.head_dim != kPleHeadDim ||
        ple_meta_.ngram_size != kPleNgram) {
        return set_ple_err(err_out, "Unexpected PleHashMeta dimensions in vocab.xcal");
    }

    const uint8_t* s2_base = pack.file_base(PackFileKind::kShard2Direct);
    const std::size_t s2_size = pack.file_mapped_size(PackFileKind::kShard2Direct);
    const std::size_t needed =
        static_cast<std::size_t>(ple_meta_.shard2_data_offset) +
        static_cast<std::size_t>(ple_meta_.total_rows) * kPleRowBytes;
    if (s2_base == nullptr || s2_size < needed) {
        return set_ple_err(err_out, "Direct-mapped shard2 PLE table missing or truncated");
    }

    (void)::madvise(const_cast<uint8_t*>(s2_base), s2_size, MADV_RANDOM);
    ple_table_base_ = s2_base + ple_meta_.shard2_data_offset;
    async_indices_.reserve(static_cast<std::size_t>(kPrefillChunkTokens) * kPleNumHeads);
    pack_ = &pack;
    return true;
}

bool HostEmbdPle::lookup_token_embd(const int32_t* tokens,
                                    uint32_t n_tokens,
                                    float* out_f32,
                                    CpuThreadPool* pool) const noexcept {
    if (pack_ == nullptr || (n_tokens > 0 && (tokens == nullptr || out_f32 == nullptr))) {
        return false;
    }
    if (n_tokens == 0) {
        return true;
    }
    for (uint32_t t = 0; t < n_tokens; ++t) {
        if (tokens[t] < 0 || static_cast<uint32_t>(tokens[t]) >= tok_embd_view_.rows) {
            return false;
        }
    }

    auto dequant_one_tok = [this, tokens, out_f32](uint32_t t) noexcept {
        const uint32_t tid = static_cast<uint32_t>(tokens[t]);
        const int8_t* qs = tok_embd_view_.row_qs(tid);
        const fp16_t* ds = tok_embd_view_.row_d(tid);
        float* dst = out_f32 + static_cast<std::size_t>(t) * kHiddenDim;
        const uint32_t nb = tok_embd_view_.blocks_per_row();
        for (uint32_t b = 0; b < nb; ++b) {
            dequant_q8_block32_f32(qs + b * kQ8BlockSize, ds[b].to_f32(), dst + b * kQ8BlockSize);
        }
    };

    if (pool != nullptr && pool->is_running() && n_tokens >= 16U) {
        struct TokCtx {
            uint32_t n_tokens;
            decltype(dequant_one_tok)* fn;
        } ctx{n_tokens, &dequant_one_tok};

        constexpr uint32_t kTokPerTile = 4U;
        const uint32_t n_tiles = (n_tokens + kTokPerTile - 1U) / kTokPerTile;
        pool->run_tiles(
            [](uint32_t tile, uint32_t, bool, void* p) {
                auto* c = static_cast<TokCtx*>(p);
                const uint32_t beg = tile * kTokPerTile;
                const uint32_t end = std::min(c->n_tokens, beg + kTokPerTile);
                for (uint32_t t = beg; t < end; ++t) {
                    (*c->fn)(t);
                }
            },
            &ctx,
            n_tiles);
        return true;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        dequant_one_tok(t);
    }
    return true;
}

void HostEmbdPle::compute_ple_row_indices(const int32_t* tokens,
                                          uint32_t n_tokens,
                                          int32_t prev_minus2,
                                          int32_t prev_minus1,
                                          int32_t* out_indices_16xT) const noexcept {
    const int64_t eos = static_cast<int64_t>(ple_meta_.eos_token_id);  // 248044
    const int64_t img_tok = (ple_meta_.image_token_id != 0U)
                                ? static_cast<int64_t>(ple_meta_.image_token_id)
                                : eos;
    const uint64_t m0 = ple_meta_.layer_multipliers[0];
    const uint64_t m1 = ple_meta_.layer_multipliers[1];
    const uint64_t m2 = ple_meta_.layer_multipliers[2];

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // Negative token ID stands in for multimodal raw embedding position -> image_token_id
        const int64_t ctx0 = (tokens[i] < 0) ? img_tok : static_cast<int64_t>(tokens[i]);
        const int32_t p1 = (i >= 1U) ? tokens[i - 1U] : prev_minus1;
        const int32_t p2 = (i >= 2U) ? tokens[i - 2U] : ((i == 1U) ? prev_minus1 : prev_minus2);

        // Backward walk s = 1, 2: current token == 248044 does NOT cut ctx[1], ctx[2];
        // only strictly earlier predecessor (< 0 or == 248044) cuts itself and older ones.
        bool cut = false;

        const int32_t t1 = cut ? -1 : p1;
        cut = cut || (t1 < 0) || (static_cast<int64_t>(t1) == eos);
        const int64_t ctx1 = cut ? eos : static_cast<int64_t>(t1);

        const int32_t t2 = cut ? -1 : p2;
        cut = cut || (t2 < 0) || (static_cast<int64_t>(t2) == eos);
        const int64_t ctx2 = cut ? eos : static_cast<int64_t>(t2);

        const uint64_t mixed2 =
            (static_cast<uint64_t>(ctx0) * m0) ^ (static_cast<uint64_t>(ctx1) * m1);
        const uint64_t mixed3 =
            mixed2 ^ (static_cast<uint64_t>(ctx2) * m2);

        int32_t* dst = out_indices_16xT + static_cast<std::size_t>(i) * kPleNumHeads;
        for (uint32_t h = 0; h < 8U; ++h) {
            dst[h] = static_cast<int32_t>(
                (mixed2 % ple_meta_.head_vocab_sizes[h]) + ple_meta_.head_offsets[h]);
        }
        for (uint32_t h = 8U; h < 16U; ++h) {
            dst[h] = static_cast<int32_t>(
                (mixed3 % ple_meta_.head_vocab_sizes[h]) + ple_meta_.head_offsets[h]);
        }
    }
}

void HostEmbdPle::ple_tile_worker(uint32_t tile_idx,
                                  uint32_t /*worker_idx*/,
                                  bool /*is_p_core*/,
                                  void* ctx) noexcept {
    const auto& job = *static_cast<const AsyncPleJob*>(ctx);
    // Each tile gathers up to 4 PLE rows (4 * 128 floats)
    constexpr uint32_t kRowsPerTile = 4U;
    const uint32_t r_beg = tile_idx * kRowsPerTile;
    const uint32_t r_end = std::min(job.total_rows, r_beg + kRowsPerTile);
    const uint8_t* base = job.self->ple_table_base_;

#if defined(__x86_64__) || defined(_M_X64)
    const uint32_t pf_beg = r_end;
    const uint32_t pf_end = std::min(job.total_rows, pf_beg + kRowsPerTile);
    for (uint32_t r = pf_beg; r < pf_end; ++r) {
        const uint8_t* p = base + static_cast<uint64_t>(job.row_indices[r]) * kPleRowBytes;
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T0);
    }
#endif

    for (uint32_t r = r_beg; r < r_end; ++r) {
        const uint64_t row_id = static_cast<uint64_t>(job.row_indices[r]);
        dequant_ple_row_128(base, row_id, job.out_f32 + static_cast<std::size_t>(r) * kPleHeadDim);
    }
}

void HostEmbdPle::ple_tok_tile_worker(uint32_t tile_idx,
                                      uint32_t /*worker_idx*/,
                                      bool /*is_p_core*/,
                                      void* ctx) noexcept {
    const auto& job = *static_cast<const AsyncPleJob*>(ctx);
    const uint32_t t_beg = tile_idx * job.tokens_per_tile;
    const uint32_t t_end = std::min(job.n_tokens, t_beg + job.tokens_per_tile);
    const uint32_t n_tok = t_end - t_beg;
    if (n_tok == 0U) return;

    const auto& meta = job.self->ple_meta_;
    const int64_t eos = static_cast<int64_t>(meta.eos_token_id);
    const int64_t img_tok = (meta.image_token_id != 0U) ? static_cast<int64_t>(meta.image_token_id) : eos;
    const uint64_t m0 = meta.layer_multipliers[0];
    const uint64_t m1 = meta.layer_multipliers[1];
    const uint64_t m2 = meta.layer_multipliers[2];
    const int32_t* tokens = job.tokens;
    const uint8_t* base = job.self->ple_table_base_;

    // Compute all 16*n_tok row indices on stack (n_tok <= 4 -> <= 64 ints = 256 B)
    int32_t row_ids[64];
    for (uint32_t lt = 0U; lt < n_tok; ++lt) {
        const uint32_t i = t_beg + lt;
        const int64_t ctx0 = (tokens[i] < 0) ? img_tok : static_cast<int64_t>(tokens[i]);
        const int32_t p1 = (i >= 1U) ? tokens[i - 1U] : job.prev_minus1;
        const int32_t p2 = (i >= 2U) ? tokens[i - 2U] : ((i == 1U) ? job.prev_minus1 : job.prev_minus2);
        bool cut = false;
        const int32_t t1 = cut ? -1 : p1;
        cut = cut || (t1 < 0) || (static_cast<int64_t>(t1) == eos);
        const int64_t ctx1 = cut ? eos : static_cast<int64_t>(t1);
        const int32_t t2 = cut ? -1 : p2;
        cut = cut || (t2 < 0) || (static_cast<int64_t>(t2) == eos);
        const int64_t ctx2 = cut ? eos : static_cast<int64_t>(t2);
        const uint64_t mixed2 = (static_cast<uint64_t>(ctx0) * m0) ^ (static_cast<uint64_t>(ctx1) * m1);
        const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(ctx2) * m2);
        int32_t* dst = row_ids + lt * kPleNumHeads;
        for (uint32_t h = 0U; h < 8U; ++h) {
            dst[h] = static_cast<int32_t>((mixed2 % meta.head_vocab_sizes[h]) + meta.head_offsets[h]);
        }
        for (uint32_t h = 8U; h < 16U; ++h) {
            dst[h] = static_cast<int32_t>((mixed3 % meta.head_vocab_sizes[h]) + meta.head_offsets[h]);
        }
    }

    const uint32_t n_rows = n_tok * kPleNumHeads;
    const std::size_t out_row_base = static_cast<std::size_t>(t_beg) * kPleNumHeads;
    constexpr uint32_t kPrefetchDist = 8U;
#if defined(__x86_64__) || defined(_M_X64)
    const uint32_t init_pf = std::min(n_rows, kPrefetchDist);
    for (uint32_t r = 0U; r < init_pf; ++r) {
        const uint8_t* p = base + static_cast<uint64_t>(row_ids[r]) * kPleRowBytes;
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T0);
    }
#endif
    for (uint32_t r = 0U; r < n_rows; ++r) {
#if defined(__x86_64__) || defined(_M_X64)
        if (r + kPrefetchDist < n_rows) {
            const uint8_t* p = base + static_cast<uint64_t>(row_ids[r + kPrefetchDist]) * kPleRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p + 128), _MM_HINT_T0);
        }
#endif
        dequant_ple_row_128(base, static_cast<uint64_t>(row_ids[r]),
                            job.out_f32 + (out_row_base + r) * kPleHeadDim);
    }
}

bool HostEmbdPle::dispatch_ple_async(const int32_t* tokens,
                                     uint32_t n_tokens,
                                     int32_t prev_minus2,
                                     int32_t prev_minus1,
                                     float* out_f32,
                                     CpuThreadPool& pool) noexcept {
    if (pack_ == nullptr || !pool.is_running() ||
        (n_tokens > 0 && (tokens == nullptr || out_f32 == nullptr))) {
        return false;
    }
    pool.wait();
    if (n_tokens == 0) {
        return true;
    }

    if (n_tokens >= 64U) {
        async_tokens_.assign(tokens, tokens + n_tokens);
        constexpr uint32_t kTokensPerTile = 4U;  // 64 PLE rows/tile -> 16x less atomic contention + 8-row prefetch
        async_job_.self = this;
        async_job_.row_indices = nullptr;
        async_job_.tokens = async_tokens_.data();
        async_job_.out_f32 = out_f32;
        async_job_.total_rows = n_tokens * kPleNumHeads;
        async_job_.n_tokens = n_tokens;
        async_job_.prev_minus2 = prev_minus2;
        async_job_.prev_minus1 = prev_minus1;
        async_job_.tokens_per_tile = kTokensPerTile;
        const uint32_t n_tiles = (n_tokens + kTokensPerTile - 1U) / kTokensPerTile;
        pool.dispatch_tiles_async(&HostEmbdPle::ple_tok_tile_worker, &async_job_, n_tiles);
        return true;
    }

    const uint32_t total_rows = n_tokens * kPleNumHeads;
    async_indices_.resize(total_rows);
    compute_ple_row_indices(tokens, n_tokens, prev_minus2, prev_minus1, async_indices_.data());

    async_job_.self = this;
    async_job_.row_indices = async_indices_.data();
    async_job_.tokens = nullptr;
    async_job_.out_f32 = out_f32;
    async_job_.total_rows = total_rows;
    async_job_.n_tokens = n_tokens;

    constexpr uint32_t kRowsPerTile = 4U;
    const uint32_t n_tiles = (total_rows + kRowsPerTile - 1U) / kRowsPerTile;
    pool.dispatch_tiles_async(&HostEmbdPle::ple_tile_worker, &async_job_, n_tiles);
    return true;
}

bool HostEmbdPle::lookup_ple_sync(const int32_t* tokens,
                                  uint32_t n_tokens,
                                  int32_t prev_minus2,
                                  int32_t prev_minus1,
                                  float* out_f32,
                                  CpuThreadPool* pool) noexcept {
    if (pack_ == nullptr || (n_tokens > 0 && (tokens == nullptr || out_f32 == nullptr))) {
        return false;
    }
    if (n_tokens == 0) {
        return true;
    }
    if (pool != nullptr && pool->is_running()) {
        if (!dispatch_ple_async(tokens, n_tokens, prev_minus2, prev_minus1, out_f32, *pool)) {
            return false;
        }
        pool->wait();
        return true;
    }

    const uint32_t total_rows = n_tokens * kPleNumHeads;
    async_indices_.resize(total_rows);
    compute_ple_row_indices(tokens, n_tokens, prev_minus2, prev_minus1, async_indices_.data());
    for (uint32_t r = 0; r < total_rows; ++r) {
        const uint64_t row_id = static_cast<uint64_t>(async_indices_[r]);
        dequant_ple_row_128(
            ple_table_base_, row_id, out_f32 + static_cast<std::size_t>(r) * kPleHeadDim);
    }
    return true;
}

}  // namespace xcal
