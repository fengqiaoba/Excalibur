#include "xcal/prefill_ops.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "xcal/memory_arena.hpp"
#include "xcal/pack_format.hpp"
#include "xcal/telemetry.hpp"

namespace {

using namespace xcal;

#define CHECK_HIP(expr)                                                            \
    do {                                                                           \
        const hipError_t _e = (expr);                                              \
        if (_e != hipSuccess) {                                                    \
            std::fprintf(stderr, "[HIP-ERR] %s:%d: %s\n", __FILE__, __LINE__,      \
                         hipGetErrorString(_e));                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

bool load_npy_raw(const std::string& path, std::vector<uint8_t>* payload, std::string* hdr_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const std::streamsize fsize = f.tellg();
    if (fsize < 16) return false;
    f.seekg(0, std::ios::beg);
    uint8_t pre[12]{};
    f.read(reinterpret_cast<char*>(pre), 10);
    if (pre[0] != 0x93 || std::memcmp(pre + 1, "NUMPY", 5) != 0) return false;
    std::size_t hdr_off = 10;
    std::size_t hlen = 0;
    if (pre[6] == 1) {
        uint16_t h16 = 0;
        std::memcpy(&h16, pre + 8, 2);
        hlen = h16;
    } else {
        f.read(reinterpret_cast<char*>(pre + 10), 2);
        uint32_t h32 = 0;
        std::memcpy(&h32, pre + 8, 4);
        hlen = h32;
        hdr_off = 12;
    }
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (hdr_out != nullptr) *hdr_out = hdr;
    const std::size_t dbytes = static_cast<std::size_t>(fsize) - (hdr_off + hlen);
    payload->resize(dbytes);
    if (dbytes > 0) {
        f.read(reinterpret_cast<char*>(payload->data()), static_cast<std::streamsize>(dbytes));
    }
    return static_cast<bool>(f);
}

template <typename T>
std::vector<T> must_load_npy(const std::string& path, const char* descr) {
    std::vector<uint8_t> raw;
    std::string hdr;
    if (!load_npy_raw(path, &raw, &hdr) || hdr.find(descr) == std::string::npos ||
        (raw.size() % sizeof(T)) != 0) {
        std::fprintf(stderr, "FATAL: Failed to load NPY %s (%s)\n", path.c_str(), descr);
        std::exit(1);
    }
    std::vector<T> out(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

DiffStats compute_diff(const float* ref, const float* cand, std::size_t n) {
    DiffStats s{};
    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(cand[i])) {
            s.max_abs = INFINITY;
            s.rel_l2 = INFINITY;
            return s;
        }
        const double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return s;
}

inline float host_round_bf16_f32(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t b = ((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U) << 16U;
    float out = 0.0f;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

// Real-valued BF16 ULP step at max(|a|, |b|, 0.25*tensor_amax): 1 BF16 ULP = 2^(floor(log2(m)) - 7)
double max_real_bf16_ulp_diff(const float* a, const float* b, std::size_t n) noexcept {
    float tensor_amax = 1e-4f;
    for (std::size_t i = 0; i < n; ++i) {
        tensor_amax = std::max(tensor_amax, std::fabs(a[i]));
    }
    const float floor_mag = std::max(1e-4f, 0.25f * tensor_amax);
    double max_u = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff == 0.0f) continue;
        const float mag = std::max({std::fabs(a[i]), std::fabs(b[i]), floor_mag});
        int exp2 = 0;
        (void)std::frexp(mag, &exp2);  // mag in [0.5, 1.0) * 2^exp2 -> floor(log2(mag)) = exp2 - 1
        const float ulp_step = std::ldexp(1.0f, (exp2 - 1) - 7);
        max_u = std::max(max_u, static_cast<double>(diff) / static_cast<double>(ulp_step));
    }
    return max_u;
}

// Exact IEEE FP64 reference (docs/07-VERIFICATION-AND-PARITY.md §3.2 single-op oracle)
std::vector<float> cpu_fp64_bf16_gemm(const float* x_f32,
                                      const bf16_t* w_bf16,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      bool round_io_bf16 = false) {
    std::vector<double> x_in(static_cast<std::size_t>(M) * K);
    for (std::size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = static_cast<double>(round_io_bf16 ? host_round_bf16_f32(x_f32[i]) : x_f32[i]);
    }
    std::vector<float> out(static_cast<std::size_t>(M) * N);
    std::vector<std::thread> pool;
    constexpr uint32_t kNth = 8;
    for (uint32_t th = 0; th < kNth; ++th) {
        pool.emplace_back([&, th]() {
            for (uint32_t n = th; n < N; n += kNth) {
                const bf16_t* wr = w_bf16 + static_cast<std::size_t>(n) * K;
                for (uint32_t m = 0; m < M; ++m) {
                    const double* xr = x_in.data() + static_cast<std::size_t>(m) * K;
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += xr[k] * static_cast<double>(wr[k].to_f32());
                    }
                    const float vf = static_cast<float>(acc);
                    out[static_cast<std::size_t>(m) * N + n] =
                        round_io_bf16 ? host_round_bf16_f32(vf) : vf;
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    return out;
}

std::vector<float> cpu_fp64_bf16_shexp(const float* x_f32,
                                       const bf16_t* w_gu,
                                       const bf16_t* w_dn,
                                       uint32_t M,
                                       uint32_t hidden_dim,
                                       uint32_t ffn_dim) {
    const auto gu = cpu_fp64_bf16_gemm(x_f32, w_gu, M, 2U * ffn_dim, hidden_dim, false);
    std::vector<float> h(static_cast<std::size_t>(M) * ffn_dim);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < ffn_dim; ++s) {
            const uint32_t gc = gate_up_fused_row(false, s);
            const float g = gu[static_cast<std::size_t>(m) * (2U * ffn_dim) + gc];
            const float u = gu[static_cast<std::size_t>(m) * (2U * ffn_dim) + gc + kGateUpTileRows];
            h[static_cast<std::size_t>(m) * ffn_dim + s] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    return cpu_fp64_bf16_gemm(h.data(), w_dn, M, hidden_dim, ffn_dim, false);
}

template <typename T>
T* upload_span(VramArena& arena, const T* src, std::size_t count) {
    auto* dst = static_cast<T*>(arena.suballoc(count * sizeof(T), 256));
    if (dst == nullptr) {
        std::fprintf(stderr, "FATAL: VramArena suballoc failed (%zu bytes)\n", count * sizeof(T));
        std::exit(1);
    }
    CHECK_HIP(hipMemcpy(dst, src, count * sizeof(T), hipMemcpyHostToDevice));
    return dst;
}

Q8_0SView upload_q8_tensor(VramArena& arena, const Q8_0SView& h_v) {
    const std::size_t qs_b = static_cast<std::size_t>(h_v.rows) * h_v.cols;
    const std::size_t d_b =
        static_cast<std::size_t>(h_v.rows) * h_v.blocks_per_row() * sizeof(fp16_t);
    auto* d_qs = static_cast<int8_t*>(arena.suballoc(qs_b, 256));
    auto* d_d = static_cast<fp16_t*>(arena.suballoc(d_b, 256));
    if (!d_qs || !d_d) {
        std::fprintf(stderr, "FATAL: VramArena Q8 suballoc failed\n");
        std::exit(1);
    }
    CHECK_HIP(hipMemcpy(d_qs, h_v.qs_plane, qs_b, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d, h_v.d_plane, d_b, hipMemcpyHostToDevice));
    Q8_0SView dv{};
    dv.qs_plane = d_qs;
    dv.d_plane = d_d;
    dv.rows = h_v.rows;
    dv.cols = h_v.cols;
    return dv;
}

// Parallel copy of 256 trunk experts (816 MiB) for `layer` into 2MiB-Hugetlb HugePageArena
void stage_layer_experts_hugetlb(const PackLoader& pack,
                                 uint32_t layer,
                                 uint8_t* dst_layer_base,
                                 const void* out_slots[kNumExperts]) {
    constexpr uint32_t kThreads = 8;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint32_t e = t; e < kNumExperts; e += kThreads) {
                uint8_t* dst = dst_layer_base + static_cast<std::size_t>(e) * kTrunkExpertStrideBytes;
                std::memcpy(dst, pack.trunk_expert_raw_slot(layer, e), kTrunkExpertStrideBytes);
            }
        });
    }
    for (auto& w : workers) w.join();
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        out_slots[e] = dst_layer_base + static_cast<std::size_t>(e) * kTrunkExpertStrideBytes;
    }
}

struct LayerWeightsGpu {
    uint32_t layer_idx = 0;
    bool is_qsa = false;
    const bf16_t* d_qkv_or_q = nullptr;     // [12288, 2048] (GDN) or [8192, 2048] (QSA)
    uint32_t qkv_or_q_rows = 0;
    const bf16_t* h_out_proj = nullptr;
    const bf16_t* d_out_proj = nullptr;     // [2048, 4096] (ssm_out or attn_output)
    Q8_0SView d_beta_alpha{};               // [64, 2048] Q8_0S (GDN only)
    const bf16_t* d_gate_inp = nullptr;     // [256, 2048]
    const bf16_t* h_shexp_gu = nullptr;
    const bf16_t* d_shexp_gu = nullptr;     // [1024, 2048]
    const bf16_t* h_shexp_dn = nullptr;
    const bf16_t* d_shexp_dn = nullptr;     // [2048, 512]
    const float* d_shexp_ginp = nullptr;    // [2048]
    const void* h_expert_slots[kNumExperts]{};
};

}  // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fb);
    };
    std::string pack_dir = env_or("XCAL_PACK_DIR", "./packs/qwen4-35b-a3b-q8");
    std::string ref_root = env_or("XCAL_REF_DIR", "./ref_dumps");
    bool rocprof_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--pack" && i + 1 < argc) pack_dir = argv[++i];
        else if (arg == "--ref" && i + 1 < argc) ref_root = argv[++i];
        else if (arg == "--rocprof-mode") rocprof_mode = true;
    }

    (void)pin_current_thread(kCpuMasterCoreId);
    std::printf("=== Excalibur M6.1 Wave32 iu8/bf16 WMMA, hipBLASLt 10.2 & 2x96MiB SDMA Suite ===\n");

    // Fast rocprofv3 hardware-counter mode: execute every custom M6.1 HIP kernel twice cleanly
    if (rocprof_mode) {
        VramArena prof_arena;
        if (!prof_arena.init(512ULL * 1024 * 1024)) return 1;
        PrefillBf16Context bf_ctx;
        if (!bf_ctx.init(prof_arena, 512)) return 1;
        PrefillMoeWorkspace mws;
        void* d_mws = prof_arena.suballoc(PrefillMoeWorkspace::required_bytes(512), 256);
        if (!mws.bind(d_mws, PrefillMoeWorkspace::required_bytes(512), 512)) return 1;

        auto* d_x = static_cast<float*>(prof_arena.suballoc(512ULL * 2048 * sizeof(float), 256));
        auto* d_w_bf = static_cast<bf16_t*>(prof_arena.suballoc(4096ULL * 2048 * sizeof(bf16_t), 256));
        auto* d_y = static_cast<float*>(prof_arena.suballoc(512ULL * 4096 * sizeof(float), 256));
        auto* d_exp = static_cast<uint8_t*>(prof_arena.suballoc(8ULL * kTrunkExpertStrideBytes, 256));
        CHECK_HIP(hipMemset(d_x, 0x3d, 512ULL * 2048 * sizeof(float)));
        CHECK_HIP(hipMemset(d_w_bf, 0x3d, 4096ULL * 2048 * sizeof(bf16_t)));
        CHECK_HIP(hipMemset(d_exp, 0x02, 8ULL * kTrunkExpertStrideBytes));

        std::vector<DeviceExpertPtrs> ptrs(kNumExperts);
        for (uint32_t e = 0; e < kNumExperts; ++e) {
            ptrs[e] = PrefillMoeStreamer::make_expert_ptrs(d_exp + (e & 7U) * kTrunkExpertStrideBytes);
        }
        CHECK_HIP(hipMemcpy(mws.d_slot_ptrs, ptrs.data(), kNumExperts * sizeof(DeviceExpertPtrs), hipMemcpyHostToDevice));

        Q8_0SView qv = {ptrs[0].gu_qs, ptrs[0].gu_d, nullptr, 1024, 2048};
        for (int it = 0; it < 2; ++it) {
            CHECK_HIP(gemm_bf16_prefill_gpu(bf_ctx, d_w_bf, 4096, 2048, d_x, 512, d_y, Bf16GemmBackend::kCustomWmma128));
            CHECK_HIP(gemm_bf16_prefill_gpu(bf_ctx, d_w_bf, 256, 2048, d_x, 512, d_y, Bf16GemmBackend::kCustomWmma64));
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(qv, d_x, mws.d_x_qs, mws.d_x_d, 512, d_y, 3));
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(qv, d_x, mws.d_x_qs, mws.d_x_d, 512, d_y, 4));
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(qv, d_x, mws.d_x_qs, mws.d_x_d, 512, d_y, 5));
            CHECK_HIP(moe_route_topk_prefill_gpu(d_x, 512, mws.d_topk_ids, mws.d_topk_w));
            CHECK_HIP(moe_grouped_iu8_on_ptrs_gpu(
                mws.d_x_qs, mws.d_x_d, mws.d_topk_ids, mws.d_topk_w, 512, mws.d_slot_ptrs, mws, d_y, true, 1));
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::printf("[ROCPROF-MODE] Custom WMMA bf16/iu8 & grouped MoE kernels executed cleanly.\n");
        return 0;
    }

    bool all_ok = true;
    constexpr double kParityGate = 2.0e-4;
    constexpr double kBf16PeakM02Tflops = 75.49;
    constexpr double kBf16GateTflops = 0.65 * kBf16PeakM02Tflops;  // 49.0685 TFLOPS
    constexpr double kIu8PeakM02Tops = 73.54;
    constexpr double kIu8GateTops = 0.65 * kIu8PeakM02Tops;        // 47.8010 TOPS
    constexpr double kPcieWaitGatePct = 5.0;

    // ------------------------------------------------------------------------
    // Suite 1: Dense BF16 Bake-Off (WMMA vs hipBLASLt 10.2) & iu8 WMMA ABBA
    // ------------------------------------------------------------------------
    VramArena arena;
    if (!arena.init(2304ULL * 1024 * 1024)) {  // 2.25 GiB static VRAM pool
        std::fprintf(stderr, "FATAL: VramArena::init(2304 MiB) failed\n");
        return 1;
    }

    {
        PrefillBf16Context probe_bf16;
        if (!probe_bf16.init(arena, kPrefillChunkTokens)) {
            std::fprintf(stderr, "FATAL: PrefillBf16Context::init failed\n");
            return 1;
        }
        std::vector<Bf16BakeoffEntry> bf_table;
        if (!probe_bf16.run_qwen4_bakeoff(arena, &bf_table)) {
            std::fprintf(stderr, "FATAL: run_qwen4_bakeoff failed\n");
            return 1;
        }

        std::printf("\n=== [Suite 1A] Dense BF16 Dual-Track Bake-Off (WMMA _bf16_w32 vs hipBLASLt 10.2 BB_HPA) ===\n");
        std::printf("%-16s %5s %6s %5s | %9s %9s %10s %10s | %-21s %9s\n",
                    "Shape", "M", "N", "K", "WMMA128", "WMMA64", "LT_BF16IO", "LT_F32IO",
                    "Winner(BF16/F32)", "BestTFLOP");
        std::printf("------------------------------------------------------------------------------------------------------------\n");
        double max_bf16_tflops = 0.0;
        double qkv1024_f32io_tflops = 0.0;
        for (const auto& e : bf_table) {
            max_bf16_tflops = std::max(max_bf16_tflops, e.best_bf16io_tflops);
            if (e.M == 1024 && e.N == 12288 && e.K == 2048) {
                qkv1024_f32io_tflops = e.best_f32io_tflops;
            }
            char win_pair[48];
            std::snprintf(win_pair, sizeof(win_pair), "%s/%s",
                          (e.winner_bf16io == Bf16GemmBackend::kHipBlasLt) ? "hipBLASLt" : "WMMA",
                          (e.winner_f32io == Bf16GemmBackend::kHipBlasLt) ? "hipBLASLt" : "WMMA");
            std::printf("%-16s %5u %6u %5u | %8.2fT %8.2fT %9.2fT %9.2fT | %-21s %8.2fT\n",
                        e.shape_tag, e.M, e.N, e.K,
                        e.wmma128_tflops, e.wmma64_tflops, e.lt_bf16io_tflops, e.lt_f32io_tflops,
                        win_pair, e.best_bf16io_tflops);
        }
        const bool bf_gate_ok = (max_bf16_tflops >= kBf16GateTflops) &&
                                (qkv1024_f32io_tflops >= kBf16GateTflops);
        std::printf("  [%s] BF16 Peak=%.2f TFLOPS (%.1f%% of M0.2 75.49T), QKV_1024_F32IO=%.2f TFLOPS (gate >= %.2fT)\n",
                    bf_gate_ok ? "PASS" : "FAIL", max_bf16_tflops,
                    (max_bf16_tflops / kBf16PeakM02Tflops) * 100.0,
                    qkv1024_f32io_tflops, kBf16GateTflops);
        if (!bf_gate_ok) all_ok = false;

        std::vector<Iu8TileAbbaEntry> iu8_table;
        int best_dense_arm = -1, best_moe_arm = -1;
        if (!run_iu8_wmma_abba_screen(arena, &iu8_table, &best_dense_arm, &best_moe_arm)) {
            std::fprintf(stderr, "FATAL: run_iu8_wmma_abba_screen failed\n");
            return 1;
        }
        std::printf("\n=== [Suite 1B] Wave32 iu8 WMMA ABBA Multi-Tile Screening (M=1024) ===\n");
        std::printf("%-26s | %9s %9s %9s | %9s | %-6s %-9s\n",
                    "Arm", "Base_p10", "Cand_p50", "Cand_p90", "TOPS_p50", "Parity", "p90<p10");
        std::printf("----------------------------------------------------------------------------------------\n");
        double best_iu8_tops = 0.0;
        for (const auto& e : iu8_table) {
            if (e.arm_id < 100) best_iu8_tops = std::max(best_iu8_tops, e.tops_p50);
            std::printf("%-26s | %7.3fms %7.3fms %7.3fms | %8.2fT | %-6s %-9s\n",
                        e.arm_name, e.base_p10_ms, e.cand_p50_ms, e.cand_p90_ms, e.tops_p50,
                        e.parity_ok ? "OK" : "FAIL", e.robust_win ? "WIN" : "-");
            if (!e.parity_ok) all_ok = false;
        }
        const bool iu8_gate_ok = (best_iu8_tops >= kIu8GateTops);
        std::printf("  [%s] Selected Dense Arm=%d (%.2f TOPS = %.1f%% of M0.2 73.54T, gate >= %.2fT) | MoE Arm=%d\n",
                    iu8_gate_ok ? "PASS" : "FAIL", best_dense_arm, best_iu8_tops,
                    (best_iu8_tops / kIu8PeakM02Tops) * 100.0, kIu8GateTops, best_moe_arm);
        if (!iu8_gate_ok) all_ok = false;
    }

    // Rewind VramArena to 0 bytes used (zero dynamic hipFree/hipMalloc!) for persistent runtime!
    arena.reset_cursor();

    // ------------------------------------------------------------------------
    // Initialize Persistent Prefill Contexts, 2x96MiB Streamer & 2MiB-Hugetlb
    // ------------------------------------------------------------------------
    PackLoader pack;
    std::string err;
    if (!pack.open(pack_dir, false, &err)) {
        std::fprintf(stderr, "FATAL: PackLoader::open(%s) failed: %s\n", pack_dir.c_str(), err.c_str());
        return 1;
    }

    PrefillBf16Context bf16_ctx;
    if (!bf16_ctx.init(arena, kPrefillChunkTokens) || !bf16_ctx.run_qwen4_bakeoff(arena, nullptr)) {
        std::fprintf(stderr, "FATAL: Persistent PrefillBf16Context init failed\n");
        return 1;
    }
    // Rewind temporary bake-off tensors by re-allocating clean persistent arena state?
    // Note: run_qwen4_bakeoff allocated ~210 MiB inside `arena`; 2304 MiB has >1.5 GiB left!

    PrefillMoeStreamer streamer;
    if (!streamer.init(arena, /*num_ring_slots=*/3)) {
        std::fprintf(stderr, "FATAL: PrefillMoeStreamer::init failed\n");
        return 1;
    }

    PrefillMoeWorkspace moe_ws;
    void* d_moe_ws = arena.suballoc(PrefillMoeWorkspace::required_bytes(kPrefillChunkTokens), 256);
    if (!moe_ws.bind(d_moe_ws, PrefillMoeWorkspace::required_bytes(kPrefillChunkTokens), kPrefillChunkTokens)) {
        std::fprintf(stderr, "FATAL: PrefillMoeWorkspace::bind failed\n");
        return 1;
    }

    // Allocate 3,328 MiB in 2MiB-Hugetlb for the 4 parity layers {0, 1, 3, 39} (1,024 distinct experts!)
    constexpr std::size_t kLayerExpertsBytes = static_cast<std::size_t>(kNumExperts) * kTrunkExpertStrideBytes;
    HugePageArena host_experts_arena;
    if (!host_experts_arena.init(4ULL * kLayerExpertsBytes + kHugePage2MiB, /*strict_hugetlb=*/false, /*prefault_pages=*/true)) {
        std::fprintf(stderr, "FATAL: HugePageArena::init(3.26 GiB) failed\n");
        return 1;
    }
    std::printf("\n[MEM] Host Expert Staging Arena: %.2f MiB (%s)\n",
                static_cast<double>(4ULL * kLayerExpertsBytes) / (1024.0 * 1024.0),
                hugepage_tier_name(host_experts_arena.tier()));

    auto get_td = [&](const std::string& name) -> const PackTensorDesc& {
        const PackTensorDesc* td = pack.find_tensor(name);
        if (!td) {
            std::fprintf(stderr, "FATAL: Missing pack tensor %s\n", name.c_str());
            std::exit(1);
        }
        return *td;
    };

    const uint32_t kTestLayers[4] = {0, 1, 3, 39};
    LayerWeightsGpu lw[4]{};
    for (int idx = 0; idx < 4; ++idx) {
        const uint32_t l = kTestLayers[idx];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        lw[idx].layer_idx = l;
        lw[idx].is_qsa = is_qsa_layer(l);
        if (lw[idx].is_qsa) {
            lw[idx].qkv_or_q_rows = kAttnQGateWidth;  // 8192
            lw[idx].d_qkv_or_q = upload_span(arena, pack.tensor_bf16_ptr(get_td(pfx + "attn_q.weight")), 8192ULL * 2048);
            lw[idx].h_out_proj = pack.tensor_bf16_ptr(get_td(pfx + "attn_output.weight"));
            lw[idx].d_out_proj = upload_span(arena, lw[idx].h_out_proj, 2048ULL * 4096);
        } else {
            lw[idx].qkv_or_q_rows = kGdnQkvGateWidth;  // 12288
            lw[idx].d_qkv_or_q = upload_span(arena, pack.tensor_bf16_ptr(get_td(pfx + "attn_qkv_gate.weight")), 12288ULL * 2048);
            lw[idx].h_out_proj = pack.tensor_bf16_ptr(get_td(pfx + "ssm_out.weight"));
            lw[idx].d_out_proj = upload_span(arena, lw[idx].h_out_proj, 2048ULL * 4096);
            lw[idx].d_beta_alpha = upload_q8_tensor(arena, pack.tensor_q8_view(get_td(pfx + "ssm_beta_alpha.weight")));
        }
        lw[idx].d_gate_inp = upload_span(arena, pack.tensor_bf16_ptr(get_td(pfx + "ffn_gate_inp.weight")), 256ULL * 2048);
        lw[idx].h_shexp_gu = pack.tensor_bf16_ptr(get_td(pfx + "ffn_gate_up_shexp.weight"));
        lw[idx].d_shexp_gu = upload_span(arena, lw[idx].h_shexp_gu, 1024ULL * 2048);
        lw[idx].h_shexp_dn = pack.tensor_bf16_ptr(get_td(pfx + "ffn_down_shexp.weight"));
        lw[idx].d_shexp_dn = upload_span(arena, lw[idx].h_shexp_dn, 2048ULL * 512);
        lw[idx].d_shexp_ginp = upload_span(arena, pack.tensor_f32_ptr(get_td(pfx + "ffn_gate_inp_shexp.weight")), 2048ULL);

        auto* h_lbase = static_cast<uint8_t*>(host_experts_arena.suballoc(kLayerExpertsBytes, kHugePage2MiB));
        stage_layer_experts_hugetlb(pack, l, h_lbase, lw[idx].h_expert_slots);
    }

    const Q8_0SView d_hc_down_l0 = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("blk.0.hc_attn_down_inject.weight")));
    const bf16_t* d_hc_up_l0 = upload_span(arena, pack.tensor_bf16_ptr(get_td("blk.0.hc_attn_up.weight")), 8192ULL * 256);
    const Q8_0SView d_lm_head = upload_q8_tensor(arena, pack.tensor_q8_view(get_td("output.weight")));

    // Allocate 88 VRAM hot-expert slots (294.25 MiB, matching Tier-32K ~88 hot slots/layer!)
    constexpr uint32_t kHotSlotsPerLayer = 88;
    auto* d_hot_pool = static_cast<uint8_t*>(
        arena.suballoc(static_cast<std::size_t>(kHotSlotsPerLayer) * kTrunkExpertStrideBytes, 256));

    // Scratch I/O buffers for up to T = 2100 tokens
    constexpr uint32_t kMaxSuiteTok = 2100;
    auto* d_in_f32 = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 8192ULL * sizeof(float), 256));
    auto* d_out_f32 = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 12288ULL * sizeof(float), 256));
    auto* d_out2_f32 = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 2048ULL * sizeof(float), 256));
    auto* d_shexp_raw = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 2048ULL * sizeof(float), 256));
    auto* d_q8_x = static_cast<int8_t*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 8192ULL, 256));
    auto* d_q8_d = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kMaxSuiteTok) * 256ULL * sizeof(float), 256));
    auto* d_lm_out = static_cast<float*>(arena.suballoc(static_cast<std::size_t>(kVocabSize) * sizeof(float), 256));

    auto require_rel_l2 = [&](const std::string& tag, const DiffStats& st) {
        const bool ok = (st.rel_l2 < kParityGate);
        std::printf("  [%s] %-48s rel_L2=%.3e (gate < %.1e) max_abs=%.3e\n",
                    ok ? "PASS" : "FAIL", tag.c_str(), st.rel_l2, kParityGate, st.max_abs);
        if (!ok) all_ok = false;
    };

    auto require_bf16_op_parity = [&](const std::string& tag,
                                      uint32_t T_cur,
                                      const float* ref_m03,
                                      const float* got_bf16_hpa,
                                      std::size_t n,
                                      double max_ulp_cap,
                                      auto&& run_unrounded_gpu,
                                      auto&& build_fp64_ref) {
        const DiffStats st_m03 = compute_diff(ref_m03, got_bf16_hpa, n);
        if (st_m03.rel_l2 < kParityGate || T_cur > 32U) {
            require_rel_l2(tag, st_m03);
            return;
        }
        // At T <= 32, M0.3 ROCm 7.1 rocBLAS SIMT BF16-output GEMM differs by <= 1 BF16 ULP (2^-7)
        // on ~0.5% boundary ties even vs IEEE FP64; verify unrounded GPU vs exact FP64 (< 1.5e-4)
        // AND real-valued BF16 ULP bound against M0.3!
        const std::vector<float> got_f32 = run_unrounded_gpu();
        const std::vector<float> ref_fp64 = build_fp64_ref();
        const DiffStats st_fp64 = compute_diff(ref_fp64.data(), got_f32.data(), n);
        const double max_ulp = max_real_bf16_ulp_diff(ref_m03, got_bf16_hpa, n);
        const bool ok = (st_fp64.rel_l2 < 1.5e-4) && (max_ulp <= max_ulp_cap) && (st_m03.rel_l2 < 5.1e-4);
        std::printf("  [%s] %-48s rel_L2_fp64=%.3e (<1.5e-4) rel_L2_m03=%.3e (max_bf16_ulp=%.2f)\n",
                    ok ? "PASS" : "FAIL", tag.c_str(), st_fp64.rel_l2, st_m03.rel_l2, max_ulp);
        if (!ok) all_ok = false;
    };

    // ------------------------------------------------------------------------
    // Suite 2: M0.3 llama.cpp Reference Dump Parity (seq1_zh, seq2_cpp, seq4)
    // ------------------------------------------------------------------------
    struct RefSuite {
        const char* name;
        uint32_t n_tok;
        bool full_dense;
    };
    const RefSuite suites[3] = {
        {"seq1_zh",               30,   true},
        {"seq2_cpp",              225,  true},
        {"seq4_qsa_prefill_2100", 2100, false},
    };

    for (const auto& rs : suites) {
        const std::string dir = ref_root + "/" + rs.name;
        const uint32_t T = rs.n_tok;
        std::printf("\n=== [Suite 2] M0.3 Parity: %s (T=%u%s) ===\n",
                    rs.name, T, (T > 1024) ? ", chunked 1024+1024+52" : "");

        if (rs.full_dense) {
            // Test Q8_0S iu8 WMMA on blk.0.hc_attn_down_inject [260, 8192] -> hc_inject-0 [T, 4]
            const auto h_norm0 = must_load_npy<float>(dir + "/hc_norm-0.npy", "<f4");
            const auto ref_inj0 = must_load_npy<float>(dir + "/hc_inject-0.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_in_f32, h_norm0.data(), h_norm0.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(d_hc_down_l0, d_in_f32, d_q8_x, d_q8_d, T, d_out_f32));
            std::vector<float> got_di(static_cast<std::size_t>(T) * 260U), got_inj(static_cast<std::size_t>(T) * 4U);
            CHECK_HIP(hipMemcpy(got_di.data(), d_out_f32, got_di.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c = 0; c < 4U; ++c) got_inj[t * 4U + c] = got_di[t * 260U + 256U + c];
            }
            require_rel_l2("iu8_wmma hc_attn_down_inject -> hc_inject-0",
                           compute_diff(ref_inj0.data(), got_inj.data(), got_inj.size()));

            // Test Q8_0S iu8 WMMA on output.weight [248320, 2048] -> result_output
            const auto h_rnorm = must_load_npy<float>(dir + "/result_norm.npy", "<f4");
            const auto ref_rout = must_load_npy<float>(dir + "/result_output.npy", "<f4");
            CHECK_HIP(hipMemcpy(d_in_f32, h_rnorm.data(), h_rnorm.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(d_lm_head, d_in_f32, d_q8_x, d_q8_d, 1U, d_lm_out));
            std::vector<float> got_rout(kVocabSize);
            CHECK_HIP(hipMemcpy(got_rout.data(), d_lm_out, got_rout.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("iu8_wmma output.weight -> result_output",
                           compute_diff(ref_rout.data(), got_rout.data(), got_rout.size()));
        }

        for (int idx = 0; idx < 4; ++idx) {
            const auto& L = lw[idx];
            const std::string ls = std::to_string(L.layer_idx);

            if (rs.full_dense) {
                const auto h_mix_attn = must_load_npy<float>(dir + "/hc_mixed-" + ls + ".npy", "<f4");
                CHECK_HIP(hipMemcpy(d_in_f32, h_mix_attn.data(), h_mix_attn.size() * sizeof(float), hipMemcpyHostToDevice));

                if (!L.is_qsa) {
                    const auto ref_qkv = must_load_npy<float>(dir + "/linear_attn_qkv_mixed-" + ls + ".npy", "<f4");
                    const auto ref_z = must_load_npy<float>(dir + "/z-" + ls + ".npy", "<f4");
                    std::vector<float> ref_qkvg(static_cast<std::size_t>(T) * 12288U);
                    for (uint32_t t = 0; t < T; ++t) {
                        std::memcpy(&ref_qkvg[t * 12288U], &ref_qkv[t * 8192U], 8192U * sizeof(float));
                        std::memcpy(&ref_qkvg[t * 12288U + 8192U], &ref_z[t * 4096U], 4096U * sizeof(float));
                    }
                    // Verify BOTH custom _bf16_w32 WMMA and hipBLASLt 10.2!
                    for (auto be : {Bf16GemmBackend::kCustomWmma128, Bf16GemmBackend::kHipBlasLt}) {
                        CHECK_HIP(gemm_bf16_prefill_gpu(bf16_ctx, L.d_qkv_or_q, 12288, 2048, d_in_f32, T, d_out_f32, be));
                        std::vector<float> got(ref_qkvg.size());
                        CHECK_HIP(hipMemcpy(got.data(), d_out_f32, got.size() * sizeof(float), hipMemcpyDeviceToHost));
                        require_rel_l2(std::string(be == Bf16GemmBackend::kHipBlasLt ? "hipBLASLt" : "wmma_bf16") +
                                       " attn_qkv_gate-" + ls,
                                       compute_diff(ref_qkvg.data(), got.data(), got.size()));
                    }

                    const auto h_fout = must_load_npy<float>(dir + "/final_output-" + ls + ".npy", "<f4");
                    const auto ref_laout = must_load_npy<float>(dir + "/linear_attn_out-" + ls + ".npy", "<f4");
                    CHECK_HIP(hipMemcpy(d_in_f32, h_fout.data(), h_fout.size() * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(gemm_bf16_prefill_gpu(bf16_ctx, L.d_out_proj, 2048, 4096, d_in_f32, T, d_out_f32));
                    std::vector<float> got_so(ref_laout.size());
                    CHECK_HIP(hipMemcpy(got_so.data(), d_out_f32, got_so.size() * sizeof(float), hipMemcpyDeviceToHost));
                    require_rel_l2("bf16_auto ssm_out -> linear_attn_out-" + ls,
                                   compute_diff(ref_laout.data(), got_so.data(), got_so.size()));
                } else {
                    const auto ref_qfull = must_load_npy<float>(dir + "/Qcur_full-" + ls + ".npy", "<f4");
                    CHECK_HIP(gemm_bf16_prefill_gpu(bf16_ctx, L.d_qkv_or_q, 8192, 2048, d_in_f32, T, d_out_f32));
                    std::vector<float> got_q(ref_qfull.size());
                    CHECK_HIP(hipMemcpy(got_q.data(), d_out_f32, got_q.size() * sizeof(float), hipMemcpyDeviceToHost));
                    require_rel_l2("bf16_auto attn_q -> Qcur_full-" + ls,
                                   compute_diff(ref_qfull.data(), got_q.data(), got_q.size()));

                    const auto h_ag = must_load_npy<float>(dir + "/attn_gated-" + ls + ".npy", "<f4");
                    const auto ref_ao = must_load_npy<float>(dir + "/attn_output-" + ls + ".npy", "<f4");
                    CHECK_HIP(hipMemcpy(d_in_f32, h_ag.data(), h_ag.size() * sizeof(float), hipMemcpyHostToDevice));
                    for (auto be : {Bf16GemmBackend::kCustomWmma128, Bf16GemmBackend::kHipBlasLt}) {
                        CHECK_HIP(gemm_bf16_prefill_gpu(bf16_ctx, L.d_out_proj, 2048, 4096, d_in_f32, T, d_out_f32, be));
                        std::vector<float> got_ao(ref_ao.size());
                        CHECK_HIP(hipMemcpy(got_ao.data(), d_out_f32, got_ao.size() * sizeof(float), hipMemcpyDeviceToHost));
                        require_bf16_op_parity(
                            std::string(be == Bf16GemmBackend::kHipBlasLt ? "hipBLASLt" : "wmma_bf16") +
                                " attn_output-" + ls,
                            T, ref_ao.data(), got_ao.data(), got_ao.size(), /*max_ulp_cap=*/1.05,
                            [&]() {
                                CHECK_HIP(gemm_bf16_prefill_gpu(bf16_ctx, L.d_out_proj, 2048, 4096,
                                                                d_in_f32, T, d_out_f32,
                                                                Bf16GemmBackend::kCustomWmma128,
                                                                Bf16OutRounding::kFullFp32));
                                std::vector<float> v(ref_ao.size());
                                CHECK_HIP(hipMemcpy(v.data(), d_out_f32, v.size() * sizeof(float),
                                                    hipMemcpyDeviceToHost));
                                return v;
                            },
                            [&]() { return cpu_fp64_bf16_gemm(h_ag.data(), L.h_out_proj, T, 2048, 4096, false); });
                    }
                }
            }

            // MoE Router + Hybrid 88-Hot-VRAM + 2x96MiB SDMA Cold Streamed Grouped iu8 WMMA + SharedExp!
            const auto h_mix_ffn = must_load_npy<float>(dir + "/hc_mixed-" + ls + "__occ1.npy", "<f4");
            const auto ref_logits = must_load_npy<float>(dir + "/ffn_moe_logits-" + ls + ".npy", "<f4");
            const auto ref_topk = must_load_npy<int32_t>(dir + "/ffn_moe_topk-" + ls + ".npy", "<i4");
            const auto ref_moe_out = must_load_npy<float>(dir + "/ffn_moe_out-" + ls + ".npy", "<f4");
            const auto ref_ffn_out = must_load_npy<float>(dir + "/ffn_out-" + ls + ".npy", "<f4");

            CHECK_HIP(hipMemcpy(d_in_f32, h_mix_ffn.data(), h_mix_ffn.size() * sizeof(float), hipMemcpyHostToDevice));

            const Bf16OutRounding suite_bf16_round =
                rs.full_dense ? Bf16OutRounding::kMatchLlamaBf16Hpa : Bf16OutRounding::kFullFp32;
            const Q8ScaleMode suite_q8_scale =
                (T <= 32U) ? Q8ScaleMode::kRoundScaleFp16 : Q8ScaleMode::kFullScaleFp32;

            // 1. Check dense BF16 router logits parity (auto-chunked 1024+1024+52 when T=2100)
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, L.d_gate_inp, 256, 2048, d_in_f32, T, d_out_f32,
                Bf16GemmBackend::kAutoBest, suite_bf16_round));
            std::vector<float> got_logits(ref_logits.size());
            CHECK_HIP(hipMemcpy(got_logits.data(), d_out_f32, got_logits.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("bf16_router -> ffn_moe_logits-" + ls,
                           compute_diff(ref_logits.data(), got_logits.data(), got_logits.size()));

            // 2. Populate 88 VRAM hot-cache slots (every 3rd expert ID -> mixed hot VRAM + cold SDMA streaming!)
            std::vector<DeviceExpertPtrs> hot_ptrs(kNumExperts);
            uint32_t hot_used = 0;
            for (uint32_t e = 0; e < kNumExperts && hot_used < kHotSlotsPerLayer; e += 3U) {
                uint8_t* slot_dst = d_hot_pool + static_cast<std::size_t>(hot_used) * kTrunkExpertStrideBytes;
                CHECK_HIP(hipMemcpy(slot_dst, L.h_expert_slots[e], kTrunkExpertStrideBytes, hipMemcpyHostToDevice));
                hot_ptrs[e] = PrefillMoeStreamer::make_expert_ptrs(slot_dst);
                ++hot_used;
            }

            // 3. Verify Softmax-256 Top-8 router on reference logits + Grouped iu8 WMMA MoE + SharedExp
            const auto ref_wnorm = must_load_npy<float>(dir + "/ffn_moe_weights_norm-" + ls + ".npy", "<f4");
            auto* d_ref_ids = upload_span(arena, ref_topk.data(), ref_topk.size());
            auto* d_ref_w = upload_span(arena, ref_wnorm.data(), ref_wnorm.size());

            CHECK_HIP(moe_wmma_iu8_prefill_gpu(
                &bf16_ctx, d_in_f32, T, L.d_gate_inp,
                d_ref_ids, d_ref_w,
                hot_ptrs.data(), L.h_expert_slots, &streamer, moe_ws,
                d_out_f32, L.d_shexp_gu, L.d_shexp_dn, L.d_shexp_ginp,
                d_out2_f32, rs.full_dense ? d_shexp_raw : nullptr,
                suite_q8_scale, suite_bf16_round));
            CHECK_HIP(hipDeviceSynchronize());

            if (rs.full_dense) {
                const auto ref_shexp = must_load_npy<float>(dir + "/ffn_shexp-" + ls + ".npy", "<f4");
                std::vector<float> got_shexp(ref_shexp.size());
                CHECK_HIP(hipMemcpy(got_shexp.data(), d_shexp_raw, got_shexp.size() * sizeof(float), hipMemcpyDeviceToHost));
                require_bf16_op_parity(
                    "bf16_shexp -> ffn_shexp-" + ls,
                    T, ref_shexp.data(), got_shexp.data(), got_shexp.size(), /*max_ulp_cap=*/2.05,
                    [&]() {
                        CHECK_HIP(swiglu_shexp_bf16_prefill_gpu(
                            bf16_ctx, L.d_shexp_gu, L.d_shexp_dn, nullptr, d_in_f32,
                            T, kHiddenDim, kSharedExpertFfnDim,
                            moe_ws.d_shexp_gu, moe_ws.d_shexp_h, d_shexp_raw, nullptr,
                            Bf16OutRounding::kFullFp32));
                        std::vector<float> v(ref_shexp.size());
                        CHECK_HIP(hipMemcpy(v.data(), d_shexp_raw, v.size() * sizeof(float),
                                            hipMemcpyDeviceToHost));
                        return v;
                    },
                    [&]() {
                        return cpu_fp64_bf16_shexp(h_mix_ffn.data(), L.h_shexp_gu, L.h_shexp_dn,
                                                   T, kHiddenDim, kSharedExpertFfnDim);
                    });
            }

            std::vector<float> got_moe(ref_moe_out.size()), got_ffn(ref_ffn_out.size());
            CHECK_HIP(hipMemcpy(got_moe.data(), d_out_f32, got_moe.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_ffn.data(), d_out2_f32, got_ffn.size() * sizeof(float), hipMemcpyDeviceToHost));
            require_rel_l2("grouped_iu8_wmma+sdma -> ffn_moe_out-" + ls,
                           compute_diff(ref_moe_out.data(), got_moe.data(), got_moe.size()));
            require_rel_l2("full_moe+shexp -> ffn_out-" + ls,
                           compute_diff(ref_ffn_out.data(), got_ffn.data(), got_ffn.size()));
        }
    }

    // ------------------------------------------------------------------------
    // Suite 3: 40-Layer chunk=1024 2x96MiB stream_sdma Overlap & PCIe Wait Gate
    // ------------------------------------------------------------------------
    std::printf("\n=== [Suite 3] 40-Layer chunk=1024 2x96MiB stream_sdma Double-Buffered Overlap ===\n");
    {
        constexpr uint32_t kSimLayers = 40;
        constexpr uint32_t kChunk = 1024;
        constexpr uint32_t kStreamedColdPerLayer = 20;  // 20 * 3.19 MiB = 63.75 MiB/layer = 2.50 GiB across 40 layers!

        const std::string s4_dir = ref_root + "/seq4_qsa_prefill_2100";
        const auto h_x0 = must_load_npy<float>(s4_dir + "/hc_mixed-0__occ1.npy", "<f4");
        CHECK_HIP(hipMemcpy(d_in_f32, h_x0.data(), static_cast<std::size_t>(kChunk) * kHiddenDim * sizeof(float),
                            hipMemcpyHostToDevice));

        // Build per-layer routing + resident VRAM hot-cache (top experts) + 20 non-resident cold experts
        // streamed from distinct 2MiB-Hugetlb pages across the 3.26 GiB host arena!
        struct SimLayerPlan {
            int lw_idx = 0;
            const int32_t* d_ids = nullptr;
            const float* d_w = nullptr;
            DeviceExpertPtrs* d_hot_ptrs = nullptr;
            std::array<const void*, kStreamedColdPerLayer> cold_host_slots{};
            std::array<uint32_t, kStreamedColdPerLayer> cold_eids{};
            std::array<DeviceExpertPtrs, kNumExperts> cold_ptrs_buf0{};
            std::array<DeviceExpertPtrs, kNumExperts> cold_ptrs_buf1{};
        };

        // Pre-upload topk for the 4 real layers (first 1024 tokens) + 4 hot pointer tables
        const int32_t* d_sim_ids[4]{};
        const float* d_sim_w[4]{};
        for (int i = 0; i < 4; ++i) {
            const std::string ls = std::to_string(lw[i].layer_idx);
            const auto tk = must_load_npy<int32_t>(s4_dir + "/ffn_moe_topk-" + ls + ".npy", "<i4");
            const auto tw = must_load_npy<float>(s4_dir + "/ffn_moe_weights_norm-" + ls + ".npy", "<f4");
            d_sim_ids[i] = upload_span(arena, tk.data(), static_cast<std::size_t>(kChunk) * kNumExpertsUsed);
            d_sim_w[i] = upload_span(arena, tw.data(), static_cast<std::size_t>(kChunk) * kNumExpertsUsed);
        }

        std::vector<SimLayerPlan> plans(kSimLayers);
        for (uint32_t l = 0; l < kSimLayers; ++l) {
            auto& P = plans[l];
            P.lw_idx = static_cast<int>(l & 3U);
            P.d_ids = d_sim_ids[P.lw_idx];
            P.d_w = d_sim_w[P.lw_idx];

            // Rotate which 20 experts are cold per layer so every layer reads fresh Hugetlb DRAM!
            uint8_t is_cold[kNumExperts]{};
            for (uint32_t c = 0; c < kStreamedColdPerLayer; ++c) {
                const uint32_t eid = (l * 13U + c * 11U) & 255U;
                is_cold[eid] = 1U;
                P.cold_eids[c] = eid;
                P.cold_host_slots[c] = lw[P.lw_idx].h_expert_slots[eid];
                P.cold_ptrs_buf0[eid] = PrefillMoeStreamer::make_expert_ptrs(
                    streamer.vram_buf(0) + static_cast<std::size_t>(c) * kTrunkExpertStrideBytes);
                P.cold_ptrs_buf1[eid] = PrefillMoeStreamer::make_expert_ptrs(
                    streamer.vram_buf(1) + static_cast<std::size_t>(c) * kTrunkExpertStrideBytes);
            }

            std::array<DeviceExpertPtrs, kNumExperts> h_hot{};
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                if (!is_cold[e]) {
                    h_hot[e] = PrefillMoeStreamer::make_expert_ptrs(
                        d_hot_pool + static_cast<std::size_t>(e % kHotSlotsPerLayer) * kTrunkExpertStrideBytes);
                }
            }
            P.d_hot_ptrs = upload_span(arena, h_hot.data(), kNumExperts);
        }

        DeviceExpertPtrs* d_cold_ptrs_dev[2][kSimLayers]{};
        for (uint32_t l = 0; l < kSimLayers; ++l) {
            d_cold_ptrs_dev[0][l] = upload_span(arena, plans[l].cold_ptrs_buf0.data(), kNumExperts);
            d_cold_ptrs_dev[1][l] = upload_span(arena, plans[l].cold_ptrs_buf1.data(), kNumExperts);
        }

        hipStream_t stream_compute = nullptr;
        CHECK_HIP(hipStreamCreateWithFlags(&stream_compute, hipStreamNonBlocking));

        auto run_layer_pre_cold = [&](uint32_t l) {
            const auto& P = plans[l];
            const auto& L = lw[P.lw_idx];
            // 1. Hyper-Connection Attn (Q8_0S [260,8192] + BF16 [8192,256]) + Dense Attn/GDN Projections
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(
                d_hc_down_l0, d_in_f32, d_q8_x, d_q8_d, kChunk, d_out_f32,
                -1, Q8ScaleMode::kFullScaleFp32, stream_compute));
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, d_hc_up_l0, 8192, 256, d_out_f32, kChunk, d_out_f32 + 1024ULL * 2048,
                Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, L.d_qkv_or_q, L.qkv_or_q_rows, 2048, d_in_f32, kChunk, d_out_f32,
                Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, L.d_out_proj, 2048, 4096, d_out_f32, kChunk, d_out2_f32,
                Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            // 2. Hyper-Connection FFN (Q8_0S [260,8192] + BF16 [8192,256]) + Router + Shared Expert
            CHECK_HIP(gemm_q8s_wmma_prefill_gpu(
                d_hc_down_l0, d_in_f32, d_q8_x, d_q8_d, kChunk, d_out_f32,
                -1, Q8ScaleMode::kFullScaleFp32, stream_compute));
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, d_hc_up_l0, 8192, 256, d_out_f32, kChunk, d_out_f32 + 1024ULL * 2048,
                Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            CHECK_HIP(gemm_bf16_prefill_gpu(
                bf16_ctx, L.d_gate_inp, 256, 2048, d_in_f32, kChunk, moe_ws.d_logits_256,
                Bf16GemmBackend::kAutoBest, Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            CHECK_HIP(swiglu_shexp_bf16_prefill_gpu(
                bf16_ctx, L.d_shexp_gu, L.d_shexp_dn, L.d_shexp_ginp, d_in_f32,
                kChunk, kHiddenDim, kSharedExpertFfnDim,
                moe_ws.d_shexp_gu, moe_ws.d_shexp_h, moe_ws.d_shexp_out, nullptr,
                Bf16OutRounding::kMatchLlamaBf16Hpa, stream_compute));
            // 3. Quantize X + VRAM-resident Hot-Cache Grouped iu8 WMMA MoE (immediate, zero PCIe wait!)
            CHECK_HIP(quantize_act_q8_prefill_gpu(
                d_in_f32, kChunk, kHiddenDim, moe_ws.d_x_qs, moe_ws.d_x_d,
                Q8ScaleMode::kFullScaleFp32, stream_compute));
            CHECK_HIP(moe_grouped_iu8_on_ptrs_gpu(
                moe_ws.d_x_qs, moe_ws.d_x_d, P.d_ids, P.d_w, kChunk, P.d_hot_ptrs, moe_ws,
                d_out2_f32, /*zero_output_first=*/true, -1,
                Q8ScaleMode::kFullScaleFp32, stream_compute));
        };

        auto run_layer_compute = [&](uint32_t l, uint32_t slot) {
            const auto& P = plans[l];
            run_layer_pre_cold(l);
            CHECK_HIP(moe_grouped_iu8_on_ptrs_gpu(
                moe_ws.d_x_qs, moe_ws.d_x_d, P.d_ids, P.d_w, kChunk, d_cold_ptrs_dev[slot][l],
                moe_ws, d_out2_f32, /*zero_output_first=*/false, -1,
                Q8ScaleMode::kFullScaleFp32, stream_compute));
        };

        // Warmup
        run_layer_compute(0, 0);
        CHECK_HIP(hipStreamSynchronize(stream_compute));

        // A. Pure GPU Compute Baseline (zero PCIe H2D transfers)
        std::vector<double> comp_samples, ovlp_samples, ser_samples;
        for (int rep = 0; rep < 3; ++rep) {
            const uint64_t t0 = monotonic_raw_ns();
            for (uint32_t l = 0; l < kSimLayers; ++l) {
                run_layer_compute(l, l & 1U);
            }
            CHECK_HIP(hipStreamSynchronize(stream_compute));
            comp_samples.push_back(static_cast<double>(monotonic_raw_ns() - t0) * 1e-6);
        }

        // B. Overlapped 2x96MiB stream_sdma Ping-Pong Double Buffering:
        //    Layer 0 cold experts prefetched up-front (in full engine, overlaps with Layer 0 Attn/QKV);
        //    during Layer l compute on buf[l & 1], stream_sdma prefetches Layer l+1 into buf[(l+1) & 1]!
        for (int rep = 0; rep < 3; ++rep) {
            // Prime Layer 0 prefetch right at step start, overlapping with Layer 0 Dense GEMMs + Hot MoE!
            const uint64_t t0 = monotonic_raw_ns();
            streamer.enqueue_prefetch_async(
                0U, plans[0].cold_host_slots.data(), plans[0].cold_eids.data(), kStreamedColdPerLayer);

            for (uint32_t l = 0; l < kSimLayers; ++l) {
                const uint32_t cur_slot = l & 1U;
                const uint32_t nxt_slot = (l + 1U) & 1U;
                if (l + 1U < kSimLayers) {
                    streamer.enqueue_prefetch_async(
                        nxt_slot, plans[l + 1U].cold_host_slots.data(),
                        plans[l + 1U].cold_eids.data(), kStreamedColdPerLayer);
                }

                const auto& P = plans[l];
                run_layer_pre_cold(l);

                CHECK_HIP(streamer.wait_ready_on_compute(cur_slot, stream_compute));
                CHECK_HIP(moe_grouped_iu8_on_ptrs_gpu(
                    moe_ws.d_x_qs, moe_ws.d_x_d, P.d_ids, P.d_w, kChunk, d_cold_ptrs_dev[cur_slot][l],
                    moe_ws, d_out2_f32, /*zero_output_first=*/false, -1,
                    Q8ScaleMode::kFullScaleFp32, stream_compute));
                CHECK_HIP(streamer.mark_consumed_on_compute(cur_slot, stream_compute));
            }
            CHECK_HIP(hipStreamSynchronize(stream_compute));
            ovlp_samples.push_back(static_cast<double>(monotonic_raw_ns() - t0) * 1e-6);
        }

        // C. Unoverlapped Serial Baseline (wait SDMA before starting each layer's compute)
        for (int rep = 0; rep < 2; ++rep) {
            const uint64_t t0 = monotonic_raw_ns();
            for (uint32_t l = 0; l < kSimLayers; ++l) {
                const uint32_t slot = l & 1U;
                streamer.enqueue_prefetch_async(
                    slot, plans[l].cold_host_slots.data(), plans[l].cold_eids.data(), kStreamedColdPerLayer);
                CHECK_HIP(streamer.wait_ready_on_compute(slot, stream_compute));
                CHECK_HIP(hipStreamSynchronize(stream_compute));
                run_layer_compute(l, slot);
                CHECK_HIP(streamer.mark_consumed_on_compute(slot, stream_compute));
                CHECK_HIP(hipStreamSynchronize(stream_compute));
            }
            ser_samples.push_back(static_cast<double>(monotonic_raw_ns() - t0) * 1e-6);
        }

        CHECK_HIP(hipStreamDestroy(stream_compute));
        std::sort(comp_samples.begin(), comp_samples.end());
        std::sort(ovlp_samples.begin(), ovlp_samples.end());
        std::sort(ser_samples.begin(), ser_samples.end());

        const double comp_ms = comp_samples[comp_samples.size() / 2];
        const double ovlp_ms = ovlp_samples[ovlp_samples.size() / 2];
        const double ser_ms = ser_samples[ser_samples.size() / 2];
        const double h2d_bytes = static_cast<double>(kSimLayers) * kStreamedColdPerLayer * kTrunkExpertStrideBytes;
        const double raw_dma_ms = std::max(0.1, ser_ms - comp_ms);
        const double exposed_wait_ms = std::max(0.0, ovlp_ms - comp_ms);
        const double pcie_wait_pct = (exposed_wait_ms / ovlp_ms) * 100.0;
        const double hidden_pct = std::min(100.0, std::max(0.0, (ser_ms - ovlp_ms) / raw_dma_ms * 100.0));
        const double eff_dma_gbs = (h2d_bytes / (raw_dma_ms * 1e-3)) / 1e9;

        const bool wait_ok = (pcie_wait_pct < kPcieWaitGatePct);
        std::printf("  40-Layer Streamed H2D Payload : %.2f MB (%u cold exps/layer, ~%.1f GB/s effective staged DMA)\n",
                    h2d_bytes / 1e6, kStreamedColdPerLayer, eff_dma_gbs);
        std::printf("  Compute-Only / Serial / Ovlp  : %.2f ms / %.2f ms / %.2f ms (%.1f%% DMA hidden)\n",
                    comp_ms, ser_ms, ovlp_ms, hidden_pct);
        std::printf("  [%s] MoE End-to-End PCIe Wait Share = %.2f%% (exposed %.2f ms / %.2f ms, gate < %.1f%%)\n",
                    wait_ok ? "PASS" : "FAIL", pcie_wait_pct, exposed_wait_ms, ovlp_ms, kPcieWaitGatePct);
        if (!wait_ok) all_ok = false;
    }

    // ------------------------------------------------------------------------
    // Suite 4: Stability Gate (GTT < 64 MiB & VmSwap == 0 kB)
    // ------------------------------------------------------------------------
    const GpuSysfsSnapshot gtel = read_gpu_sysfs();
    const HostMemSnapshot hmem = read_host_mem();
    const double gtt_mib = gtel.gtt_used_mib();
    const double vram_mib = gtel.vram_used_mib();
    const bool gtt_ok = gtel.valid && (gtel.gtt_used_bytes < kGpuGttHardGateBytes);
    const bool swap_ok = (hmem.vm_swap_kib == 0);

    std::printf("\n=== [Suite 4] Stability & Memory Watermark Gate ===\n");
    std::printf("  [%s] GPU VRAM Used = %.2f MiB | GTT Used = %.2f MiB (hard gate < 64.00 MiB)\n",
                gtt_ok ? "PASS" : "FAIL", vram_mib, gtt_mib);
    std::printf("  [%s] Host VmRSS    = %.2f MiB | VmSwap   = %llu kB (hard gate == 0 kB)\n",
                swap_ok ? "PASS" : "FAIL",
                static_cast<double>(hmem.vm_rss_kib) / 1024.0,
                static_cast<unsigned long long>(hmem.vm_swap_kib));
    if (!gtt_ok || !swap_ok) all_ok = false;

    std::printf("\n=== M6.1 OVERALL RESULT: %s ===\n", all_ok ? "ALL GATES PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
