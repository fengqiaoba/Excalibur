#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/hip/gemv_kernels.cuh"
#include "xcal/hip_ops.hpp"
#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;
using namespace xcal::hip_detail;

// ----------------------------------------------------------------------------
// 1. 96 MiB MALL + L2 Flush Kernel (exceeds 64 MiB Infinity Cache by 1.5x)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void k_flush_mall(
    const uint4* __restrict__ buf,
    std::size_t n_vec4,
    uint32_t* __restrict__ sink) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (std::size_t i = tid; i < n_vec4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.z;
    }
    if (acc == 0xdeadbeefU) {
        *sink = acc;
    }
#else
    (void)buf; (void)n_vec4; (void)sink;
#endif
}

// ----------------------------------------------------------------------------
// 2. Arm 0 Baseline Kernels (Textbook 1-row/wave, 32-bit loads, no LDS/slab)
// ----------------------------------------------------------------------------
template <int NTok>
__global__ __launch_bounds__(256, 4) void k_base_q8s_naive_w32(
    const int8_t* __restrict__ w_qs,
    const fp16_t* __restrict__ w_d,
    uint32_t cols,
    uint32_t out_rows,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t rm = blockIdx.x * 8U + wave_id;
    if (rm >= out_rows) {
        return;
    }
    const uint32_t phys = (row_map != nullptr) ? row_map[rm] : rm;
    const uint32_t n_blocks = cols >> 5U;
    const int8_t* wr_qs = w_qs + static_cast<std::size_t>(phys) * cols;
    const fp16_t* wr_d = w_d + static_cast<std::size_t>(phys) * n_blocks;

    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    const uint32_t sub_blk = lane >> 3U;     // 0..3
    const uint32_t lane_in_blk = lane & 7U;  // 0..7
    for (uint32_t b0 = 0; b0 < n_blocks; b0 += 4U) {
        const uint32_t blk = b0 + sub_blk;
        if (blk < n_blocks) {
            const uint32_t col = blk * 32U + lane_in_blk * 4U;
            const int32_t w4 = *reinterpret_cast<const int32_t*>(wr_qs + col);
            const float ws = dev_f16_bits_to_f32(wr_d[blk].bits);
            #pragma unroll
            for (int t = 0; t < NTok; ++t) {
                const int32_t x4 = *reinterpret_cast<const int32_t*>(
                    x_qs + static_cast<std::size_t>(t) * cols + col);
                int32_t sumi = sdot4_i8(w4, x4, 0);
                sumi += __shfl_xor(sumi, 4, 32);
                sumi += __shfl_xor(sumi, 2, 32);
                sumi += __shfl_xor(sumi, 1, 32);
                if (lane_in_blk == 0U) {
                    acc[t] += (ws * x_d[static_cast<std::size_t>(t) * n_blocks + blk]) *
                              static_cast<float>(sumi);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 16, 32);
        v += __shfl_xor(v, 8, 32);
        if (lane == 0U) {
            out_f32[static_cast<std::size_t>(t) * out_rows + rm] = v;
        }
    }
#else
    (void)w_qs; (void)w_d; (void)cols; (void)out_rows;
    (void)x_qs; (void)x_d; (void)out_f32; (void)row_map;
#endif
}

template <int NTok>
__global__ __launch_bounds__(256, 4) void k_base_bf16_naive_w32(
    const bf16_t* __restrict__ w_bf16,
    uint32_t cols,
    uint32_t out_rows,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ row_map) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t rm = blockIdx.x * 8U + wave_id;
    if (rm >= out_rows) {
        return;
    }
    const uint32_t phys = (row_map != nullptr) ? row_map[rm] : rm;
    const bf16_t* wr = w_bf16 + static_cast<std::size_t>(phys) * cols;

    float acc[NTok];
    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        acc[t] = 0.0f;
    }

    for (uint32_t col = lane * 2U; col < cols; col += 64U) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(wr + col);
        float w0 = 0.0f, w1 = 0.0f;
        unpack_bf16x2(packed, w0, w1);
        #pragma unroll
        for (int t = 0; t < NTok; ++t) {
            const float* xt = x_f32 + static_cast<std::size_t>(t) * cols + col;
            acc[t] += w0 * xt[0] + w1 * xt[1];
        }
    }

    #pragma unroll
    for (int t = 0; t < NTok; ++t) {
        const float v = wave32_sum_f32(acc[t]);
        if (lane == 0U) {
            out_f32[static_cast<std::size_t>(t) * out_rows + rm] = v;
        }
    }
#else
    (void)w_bf16; (void)cols; (void)out_rows; (void)x_f32; (void)out_f32; (void)row_map;
#endif
}

// ----------------------------------------------------------------------------
// 3. Multi-Arm Dispatch Tables (Arm 0 = Base, Arms 1..8 = Candidate Variants)
// ----------------------------------------------------------------------------
struct ArmMeta {
    int id;
    const char* name;
    int threads;
    int min_waves;
    int rows_per_wave;
    bool contig_slab;
    uint32_t slab_wgs;
};

constexpr ArmMeta kArms[] = {
    {0, "base_naive_w32",   256, 4, 1, false,   0},
    {1, "w256_r1_grid",     256, 4, 1, false,   0},
    {2, "w256_r2_grid",     256, 4, 2, false,   0},
    {3, "w256_r4_grid",     256, 4, 4, false,   0},
    {4, "w128_r2_grid",     128, 6, 2, false,   0},
    {5, "w256_r1_slab240",  256, 4, 1, true,  240},
    {6, "w256_r2_slab240",  256, 4, 2, true,  240},
    {7, "w256_r4_slab240",  256, 4, 4, true,  240},
    {8, "w256_r2_slab480",  256, 4, 2, true,  480},
};
constexpr int kNumArms = static_cast<int>(sizeof(kArms) / sizeof(kArms[0]));

template <int NTok>
void dispatch_q8_arm_ntok(int arm_id,
                          const Q8_0SView& w,
                          uint32_t out_rows,
                          const int8_t* d_x_qs,
                          const float* d_x_d,
                          float* d_out,
                          const uint32_t* d_row_map) {
    auto grid_for = [&](uint32_t rows_per_wg, bool slab, uint32_t slab_wgs) -> uint32_t {
        const uint32_t tiles = (out_rows + rows_per_wg - 1U) / rows_per_wg;
        return slab ? std::min<uint32_t>(tiles, slab_wgs) : tiles;
    };
    switch (arm_id) {
        case 0:
            k_base_q8s_naive_w32<NTok><<<dim3((out_rows + 7U) / 8U), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map);
            break;
        case 1:
            k_gemv_q8s_w32_tmpl<256, 4, 1, NTok, false><<<dim3(grid_for(8, false, 0)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 2:
            k_gemv_q8s_w32_tmpl<256, 4, 2, NTok, false><<<dim3(grid_for(16, false, 0)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 3:
            k_gemv_q8s_w32_tmpl<256, 4, 4, NTok, false><<<dim3(grid_for(32, false, 0)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 4:
            k_gemv_q8s_w32_tmpl<128, 6, 2, NTok, false><<<dim3(grid_for(8, false, 0)), dim3(128)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 5:
            k_gemv_q8s_w32_tmpl<256, 4, 1, NTok, true><<<dim3(grid_for(8, true, 240)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 6:
            k_gemv_q8s_w32_tmpl<256, 4, 2, NTok, true><<<dim3(grid_for(16, true, 240)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        case 7:
            k_gemv_q8s_w32_tmpl<256, 4, 4, NTok, true><<<dim3(grid_for(32, true, 240)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
        default:
            k_gemv_q8s_w32_tmpl<256, 4, 2, NTok, true><<<dim3(grid_for(16, true, 480)), dim3(256)>>>(
                w.qs_plane, w.d_plane, w.cols, out_rows, d_x_qs, d_x_d, d_out, d_row_map, nullptr, false);
            break;
    }
}

void run_q8_arm(int arm_id,
                const Q8_0SView& w,
                uint32_t out_rows,
                uint32_t ntok,
                const int8_t* d_x_qs,
                const float* d_x_d,
                float* d_out,
                const uint32_t* d_row_map) {
    switch (ntok) {
        case 1: dispatch_q8_arm_ntok<1>(arm_id, w, out_rows, d_x_qs, d_x_d, d_out, d_row_map); break;
        case 2: dispatch_q8_arm_ntok<2>(arm_id, w, out_rows, d_x_qs, d_x_d, d_out, d_row_map); break;
        case 3: dispatch_q8_arm_ntok<3>(arm_id, w, out_rows, d_x_qs, d_x_d, d_out, d_row_map); break;
        case 4: dispatch_q8_arm_ntok<4>(arm_id, w, out_rows, d_x_qs, d_x_d, d_out, d_row_map); break;
        default: dispatch_q8_arm_ntok<5>(arm_id, w, out_rows, d_x_qs, d_x_d, d_out, d_row_map); break;
    }
}

template <int NTok>
void dispatch_bf16_arm_ntok(int arm_id,
                            const bf16_t* d_w,
                            uint32_t cols,
                            uint32_t out_rows,
                            const float* d_x,
                            float* d_out,
                            const uint32_t* d_row_map) {
    auto grid_for = [&](uint32_t rows_per_wg, bool slab, uint32_t slab_wgs) -> uint32_t {
        const uint32_t tiles = (out_rows + rows_per_wg - 1U) / rows_per_wg;
        return slab ? std::min<uint32_t>(tiles, slab_wgs) : tiles;
    };
    switch (arm_id) {
        case 0:
            k_base_bf16_naive_w32<NTok><<<dim3((out_rows + 7U) / 8U), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 1:
            k_gemv_bf16_w32_tmpl<256, 4, 1, NTok, false><<<dim3(grid_for(8, false, 0)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 2:
            k_gemv_bf16_w32_tmpl<256, 4, 2, NTok, false><<<dim3(grid_for(16, false, 0)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 3:
            k_gemv_bf16_w32_tmpl<256, 4, 4, NTok, false><<<dim3(grid_for(32, false, 0)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 4:
            k_gemv_bf16_w32_tmpl<128, 6, 2, NTok, false><<<dim3(grid_for(8, false, 0)), dim3(128)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 5:
            k_gemv_bf16_w32_tmpl<256, 4, 1, NTok, true><<<dim3(grid_for(8, true, 240)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 6:
            k_gemv_bf16_w32_tmpl<256, 4, 2, NTok, true><<<dim3(grid_for(16, true, 240)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        case 7:
            k_gemv_bf16_w32_tmpl<256, 4, 4, NTok, true><<<dim3(grid_for(32, true, 240)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
        default:
            k_gemv_bf16_w32_tmpl<256, 4, 2, NTok, true><<<dim3(grid_for(16, true, 480)), dim3(256)>>>(
                d_w, cols, out_rows, d_x, d_out, d_row_map);
            break;
    }
}

void run_bf16_arm(int arm_id,
                  const bf16_t* d_w,
                  uint32_t cols,
                  uint32_t out_rows,
                  uint32_t ntok,
                  const float* d_x,
                  float* d_out,
                  const uint32_t* d_row_map) {
    switch (ntok) {
        case 1: dispatch_bf16_arm_ntok<1>(arm_id, d_w, cols, out_rows, d_x, d_out, d_row_map); break;
        case 2: dispatch_bf16_arm_ntok<2>(arm_id, d_w, cols, out_rows, d_x, d_out, d_row_map); break;
        case 3: dispatch_bf16_arm_ntok<3>(arm_id, d_w, cols, out_rows, d_x, d_out, d_row_map); break;
        case 4: dispatch_bf16_arm_ntok<4>(arm_id, d_w, cols, out_rows, d_x, d_out, d_row_map); break;
        default: dispatch_bf16_arm_ntok<5>(arm_id, d_w, cols, out_rows, d_x, d_out, d_row_map); break;
    }
}

std::vector<int> parse_csv_ints(std::string_view s) {
    std::vector<int> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t next = s.find(',', pos);
        const std::string tok(s.substr(pos, next == std::string_view::npos ? s.size() - pos : next - pos));
        if (!tok.empty()) {
            out.push_back(std::atoi(tok.c_str()));
        }
        if (next == std::string_view::npos) break;
        pos = next + 1;
    }
    return out;
}

struct ProbeShape {
    std::string name;
    bool is_q8 = true;
    uint32_t phys_rows = 0;
    uint32_t out_rows = 0;
    uint32_t cols = 2048;
    bool use_draft_map = false;
    Q8_0SView d_q8{};
    const bf16_t* d_bf16 = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    const char* env_pack = std::getenv("XCAL_PACK_DIR");
    std::string pack_dir =
        (env_pack != nullptr && env_pack[0] != '\0') ? std::string(env_pack) : std::string("./packs/qwen4-35b-a3b-q8");
    std::string dtype_filter = "all";
    std::string shape_filter = "all";
    std::string arms_str = "1,2,3,4,5,6,7,8";
    std::string ntok_str = "1,4";
    int base_arm = 0;
    int reps = 3;
    int warmup = 2;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--pack" && i + 1 < argc) pack_dir = argv[++i];
        else if (a == "--dtype" && i + 1 < argc) dtype_filter = argv[++i];
        else if (a == "--shape" && i + 1 < argc) shape_filter = argv[++i];
        else if (a == "--arms" && i + 1 < argc) arms_str = argv[++i];
        else if (a == "--ntok" && i + 1 < argc) ntok_str = argv[++i];
        else if (a == "--base" && i + 1 < argc) base_arm = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(1, std::atoi(argv[++i]));
        else if (a == "--list-arms") {
            for (const auto& m : kArms) {
                std::printf("%d:%s:threads=%d,min_waves=%d,rows_per_wave=%d,slab=%d,slab_wgs=%u\n",
                            m.id, m.name, m.threads, m.min_waves, m.rows_per_wave,
                            m.contig_slab ? 1 : 0, m.slab_wgs);
            }
            return 0;
        }
    }

    const std::vector<int> cand_arms =
        (arms_str == "all") ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8} : parse_csv_ints(arms_str);
    const std::vector<int> ntok_list = parse_csv_ints(ntok_str);

    PackLoader pack;
    std::string err;
    if (!pack.open(pack_dir, false, &err)) {
        std::fprintf(stderr, "FATAL: PackLoader::open(%s) failed: %s\n", pack_dir.c_str(), err.c_str());
        return 1;
    }

    const PackTensorDesc* td_out = pack.find_tensor("output.weight");
    const PackTensorDesc* td_qkv0 = pack.find_tensor("blk.0.attn_qkv_gate.weight");
    if (td_out == nullptr || td_qkv0 == nullptr) {
        std::fprintf(stderr, "FATAL: Missing output.weight or blk.0.attn_qkv_gate.weight\n");
        return 1;
    }
    const Q8_0SView h_out_q8 = pack.tensor_q8_view(*td_out);

    // Allocate single static VramArena (~1.1 GiB) for real weights, 96 MiB MALL flush, and scratch
    constexpr std::size_t kFlushBytes = 96ULL * 1024 * 1024;
    VramArena arena;
    if (!arena.init(1152ULL * 1024 * 1024)) {
        std::fprintf(stderr, "FATAL: VramArena::init failed (ensure exclusive GPU access — stop other GPU services first)\n");
        return 1;
    }

    auto* d_flush = static_cast<uint4*>(arena.suballoc(kFlushBytes));
    auto* d_sink = static_cast<uint32_t*>(arena.suballoc(4096));
    XCAL_HIP_CHECK_ABORT(hipMemset(d_flush, 0x3C, kFlushBytes));
    XCAL_HIP_CHECK_ABORT(hipMemset(d_sink, 0, 4096));

    // Upload real output.weight [248320, 2048] Q8_0S (516.04 MiB > 64 MiB MALL!) + draft_vocab_65k
    const std::size_t out_qs_bytes = static_cast<std::size_t>(h_out_q8.rows) * h_out_q8.cols;
    const std::size_t out_d_bytes =
        static_cast<std::size_t>(h_out_q8.rows) * h_out_q8.blocks_per_row() * sizeof(fp16_t);
    auto* d_out_qs = static_cast<int8_t*>(arena.suballoc(out_qs_bytes));
    auto* d_out_d = static_cast<fp16_t*>(arena.suballoc(out_d_bytes));
    auto* d_draft_map = static_cast<uint32_t*>(arena.suballoc(kDraftVocab65KSize * sizeof(uint32_t)));
    XCAL_HIP_CHECK_ABORT(hipMemcpy(d_out_qs, h_out_q8.qs_plane, out_qs_bytes, hipMemcpyHostToDevice));
    XCAL_HIP_CHECK_ABORT(hipMemcpy(d_out_d, h_out_q8.d_plane, out_d_bytes, hipMemcpyHostToDevice));
    XCAL_HIP_CHECK_ABORT(hipMemcpy(d_draft_map, pack.draft_vocab_65k(),
                                   kDraftVocab65KSize * sizeof(uint32_t), hipMemcpyHostToDevice));

    Q8_0SView d_lm_q8{};
    d_lm_q8.qs_plane = d_out_qs;
    d_lm_q8.d_plane = d_out_d;
    d_lm_q8.rows = h_out_q8.rows;
    d_lm_q8.cols = h_out_q8.cols;

    // Upload real multi-layer BF16 slab [65536, 2048] = 256.00 MiB (> 64 MiB MALL!) from real GDN QKV weights
    constexpr uint32_t kBf16MaxRows = 65536;
    constexpr std::size_t kBf16SlabBytes = static_cast<std::size_t>(kBf16MaxRows) * kHiddenDim * sizeof(bf16_t);
    auto* d_bf16_slab = static_cast<bf16_t*>(arena.suballoc(kBf16SlabBytes));
    {
        uint32_t copied_rows = 0;
        for (uint32_t l = 0; l < kNumBackboneLayers && copied_rows < kBf16MaxRows; ++l) {
            if (!is_gdn_layer(l)) continue;
            const std::string tname = "blk." + std::to_string(l) + ".attn_qkv_gate.weight";
            const PackTensorDesc* td = pack.find_tensor(tname);
            if (td == nullptr) continue;
            const uint32_t take = std::min<uint32_t>(kGdnQkvGateWidth, kBf16MaxRows - copied_rows);
            XCAL_HIP_CHECK_ABORT(hipMemcpy(
                d_bf16_slab + static_cast<std::size_t>(copied_rows) * kHiddenDim,
                pack.tensor_bf16_ptr(*td),
                static_cast<std::size_t>(take) * kHiddenDim * sizeof(bf16_t),
                hipMemcpyHostToDevice));
            copied_rows += take;
        }
    }

    // Input activations & output buffers (up to T=5 * 248320 floats)
    std::vector<float> h_x(kMaxVerifyTokens * kHiddenDim);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.03125f * std::sin(static_cast<float>(i) * 0.137f) +
                 0.015625f * std::cos(static_cast<float>(i) * 0.071f);
    }
    auto* d_x_f32 = static_cast<float*>(arena.suballoc(h_x.size() * sizeof(float)));
    auto* d_x_qs = static_cast<int8_t*>(arena.suballoc(h_x.size() * sizeof(int8_t)));
    auto* d_x_d = static_cast<float*>(arena.suballoc(kMaxVerifyTokens * 64U * sizeof(float)));
    XCAL_HIP_CHECK_ABORT(hipMemcpy(d_x_f32, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    XCAL_HIP_CHECK_ABORT(quantize_act_q8_gpu(d_x_f32, kMaxVerifyTokens, kHiddenDim, d_x_qs, d_x_d));

    const std::size_t max_out_elems = static_cast<std::size_t>(kMaxVerifyTokens) * kVocabSize;
    auto* d_out_base = static_cast<float*>(arena.suballoc(max_out_elems * sizeof(float)));
    auto* d_out_cand = static_cast<float*>(arena.suballoc(max_out_elems * sizeof(float)));

    std::vector<ProbeShape> shapes = {
        {"q8_lm_head_248k",  true,  kVocabSize,       kVocabSize,       kHiddenDim, false, d_lm_q8, nullptr},
        {"q8_draft_65k",     true,  kVocabSize,       kDraftVocab65KSize, kHiddenDim, true, d_lm_q8, nullptr},
        {"bf16_cold_65k",    false, kBf16MaxRows,     kBf16MaxRows,     kHiddenDim, false, {}, d_bf16_slab},
        {"bf16_cold_32k",    false, 32768U,           32768U,           kHiddenDim, false, {}, d_bf16_slab},
        {"bf16_qkv_12k",     false, kGdnQkvGateWidth, kGdnQkvGateWidth, kHiddenDim, false, {}, d_bf16_slab},
    };

    ScopedHipEvent ev0, ev1;
    XCAL_HIP_CHECK_ABORT(ev0.init());
    XCAL_HIP_CHECK_ABORT(ev1.init());

    std::vector<float> h_base_out;
    std::vector<float> h_cand_out;

    auto flush_mall = [&]() {
        k_flush_mall<<<240, 256>>>(d_flush, kFlushBytes / sizeof(uint4), d_sink);
    };

    auto time_one = [&](const ProbeShape& sh, int arm_id, uint32_t ntok, float* d_dst) -> float {
        const uint32_t* rmap = sh.use_draft_map ? d_draft_map : nullptr;
        XCAL_HIP_CHECK_ABORT(hipEventRecord(ev0.get()));
        if (sh.is_q8) {
            run_q8_arm(arm_id, sh.d_q8, sh.out_rows, ntok, d_x_qs, d_x_d, d_dst, rmap);
        } else {
            run_bf16_arm(arm_id, sh.d_bf16, sh.cols, sh.out_rows, ntok, d_x_f32, d_dst, rmap);
        }
        XCAL_HIP_CHECK_ABORT(hipEventRecord(ev1.get()));
        XCAL_HIP_CHECK_ABORT(hipEventSynchronize(ev1.get()));
        float ms = 0.0f;
        XCAL_HIP_CHECK_ABORT(hipEventElapsedTime(&ms, ev0.get(), ev1.get()));
        return ms;
    };

    for (const auto& sh : shapes) {
        if (dtype_filter == "q8" && !sh.is_q8) continue;
        if (dtype_filter == "bf16" && sh.is_q8) continue;
        if (shape_filter != "all" && shape_filter != sh.name) continue;

        for (int ntok_i : ntok_list) {
            const uint32_t ntok = static_cast<uint32_t>(std::clamp(ntok_i, 1, 5));
            const std::size_t n_out = static_cast<std::size_t>(ntok) * sh.out_rows;

            // Active weight + activation + output bytes transferred once per call
            const std::size_t weight_bytes = sh.is_q8
                ? (static_cast<std::size_t>(sh.out_rows) * sh.cols +
                   static_cast<std::size_t>(sh.out_rows) * (sh.cols / 32U) * sizeof(fp16_t) +
                   (sh.use_draft_map ? sh.out_rows * sizeof(uint32_t) : 0ULL))
                : (static_cast<std::size_t>(sh.out_rows) * sh.cols * sizeof(bf16_t));
            const std::size_t act_out_bytes =
                static_cast<std::size_t>(ntok) * sh.cols * (sh.is_q8 ? 1ULL : 4ULL) +
                n_out * sizeof(float);
            const std::size_t total_bytes = weight_bytes + act_out_bytes;

            // Reference baseline run + download for 0xFF poison & numerical parity gate
            XCAL_HIP_CHECK_ABORT(hipMemset(d_out_base, 0xFF, n_out * sizeof(float)));
            (void)time_one(sh, base_arm, ntok, d_out_base);
            h_base_out.resize(n_out);
            h_cand_out.resize(n_out);
            XCAL_HIP_CHECK_ABORT(hipMemcpy(h_base_out.data(), d_out_base,
                                           n_out * sizeof(float), hipMemcpyDeviceToHost));

            for (int cand_id : cand_arms) {
                if (cand_id < 0 || cand_id >= kNumArms) continue;

                // 1. 0xFF NaN-poison buffer verification + strict numerical check
                XCAL_HIP_CHECK_ABORT(hipMemset(d_out_cand, 0xFF, n_out * sizeof(float)));
                (void)time_one(sh, cand_id, ntok, d_out_cand);
                XCAL_HIP_CHECK_ABORT(hipMemcpy(h_cand_out.data(), d_out_cand,
                                               n_out * sizeof(float), hipMemcpyDeviceToHost));

                bool finite_ok = true;
                double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
                for (std::size_t k = 0; k < n_out; ++k) {
                    const float rv = h_base_out[k];
                    const float cv = h_cand_out[k];
                    if (!std::isfinite(rv) || !std::isfinite(cv)) {
                        finite_ok = false;
                        break;
                    }
                    const double d = static_cast<double>(cv) - static_cast<double>(rv);
                    max_abs = std::max(max_abs, std::fabs(d));
                    diff_sq += d * d;
                    ref_sq += static_cast<double>(rv) * static_cast<double>(rv);
                }
                const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
                const bool parity_ok = finite_ok && (rel_l2 < 1.0e-5) && (max_abs < 1.0e-3);

                // 2. Warmup
                for (int w = 0; w < warmup; ++w) {
                    (void)time_one(sh, base_arm, ntok, d_out_base);
                    (void)time_one(sh, cand_id, ntok, d_out_cand);
                }
                XCAL_HIP_CHECK_ABORT(hipDeviceSynchronize());

                // 3. ABBA interleaved timing with 96 MiB MALL flush before EVERY arm invocation
                std::vector<float> base1_ms(reps), cand1_ms(reps), cand2_ms(reps), base2_ms(reps);
                for (int r = 0; r < reps; ++r) {
                    flush_mall();
                    base1_ms[r] = time_one(sh, base_arm, ntok, d_out_base);
                    flush_mall();
                    cand1_ms[r] = time_one(sh, cand_id, ntok, d_out_cand);
                    flush_mall();
                    cand2_ms[r] = time_one(sh, cand_id, ntok, d_out_cand);
                    flush_mall();
                    base2_ms[r] = time_one(sh, base_arm, ntok, d_out_base);
                }

                // Emit single-line JSON record for tools/kernel_iter.py
                auto print_vec = [](const std::vector<float>& v) {
                    std::printf("[");
                    for (std::size_t idx = 0; idx < v.size(); ++idx) {
                        if (idx > 0) std::printf(",");
                        std::printf("%.6f", v[idx]);
                    }
                    std::printf("]");
                };

                std::printf("{\"shape\":\"%s\",\"dtype\":\"%s\",\"out_rows\":%u,\"cols\":%u,"
                            "\"ntok\":%u,\"weight_bytes\":%zu,\"total_bytes\":%zu,"
                            "\"base_id\":%d,\"base_name\":\"%s\",\"cand_id\":%d,\"cand_name\":\"%s\","
                            "\"parity_ok\":%s,\"max_abs_err\":%.3e,\"rel_l2_err\":%.3e,"
                            "\"base1_ms\":",
                            sh.name.c_str(), sh.is_q8 ? "q8_0s" : "bf16",
                            sh.out_rows, sh.cols, ntok, weight_bytes, total_bytes,
                            base_arm, kArms[base_arm].name, cand_id, kArms[cand_id].name,
                            parity_ok ? "true" : "false", max_abs, rel_l2);
                print_vec(base1_ms);
                std::printf(",\"base2_ms\":");
                print_vec(base2_ms);
                std::printf(",\"cand_ms\":[");
                for (int r = 0; r < reps; ++r) {
                    if (r > 0) std::printf(",");
                    std::printf("%.6f,%.6f", cand1_ms[r], cand2_ms[r]);
                }
                std::printf("]}\n");
                std::fflush(stdout);
            }
        }
    }

    const StabilityGateReport stab = check_stability_gates();
    std::fprintf(stderr, "[probe_kernels] Done. %s\n", stab.summary.c_str());
    return 0;
}
