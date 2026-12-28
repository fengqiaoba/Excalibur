#include "roofline_host.hpp"

#include <cstdlib>
#include <fstream>

int main(int argc, char** argv) {
    using namespace xcal;
    using namespace xcal::bench;

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    bool gpu_mem_only = false;
    const char* env_root = std::getenv("XCAL_ROOT");
    std::string json_path =
        ((env_root != nullptr && env_root[0] != '\0') ? std::string(env_root) : std::string(".")) +
        "/logs/m0_2_roofline.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu-mem-only") == 0) {
            gpu_mem_only = true;
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        }
    }

    std::printf("=== Excalibur M0.2 Hardware Ceiling & Roofline Calibration Suite ===\n");

    // ------------------------------------------------------------------------
    // Section A: GPU VRAM (2 GiB) & 64 MiB MALL (32 MiB x 64 passes) Read BW
    // ------------------------------------------------------------------------
    constexpr std::size_t kVramTestBytes = 2ULL * 1024 * 1024 * 1024;  // 2 GiB >> 64 MiB MALL
    constexpr std::size_t kMallTestBytes = 32ULL * 1024 * 1024;        // 32 MiB (>4M L2, <64M MALL)

    VramArena vram_fast;
    if (!vram_fast.init(kVramTestBytes + 256ULL * 1024 * 1024)) {
        std::fprintf(stderr, "Failed to init VramArena (ensure exclusive GPU access — stop other GPU services first)!\n");
        return 1;
    }

    auto* d_vram_buf = static_cast<uint4*>(vram_fast.suballoc(kVramTestBytes));
    auto* d_sink_u32 = static_cast<uint32_t*>(vram_fast.suballoc(4096));
    XCAL_HIP_CHECK(hipMemset(d_vram_buf, 0x5A, kVramTestBytes));
    XCAL_HIP_CHECK(hipMemset(d_sink_u32, 0, 4096));

    hipEvent_t ev0{}, ev1{};
    XCAL_HIP_CHECK(hipEventCreate(&ev0));
    XCAL_HIP_CHECK(hipEventCreate(&ev1));

    const std::size_t n_vec4_vram = kVramTestBytes / sizeof(uint4);
    for (int w = 0; w < 3; ++w) {
        k_vram_stream_read<<<240, 256>>>(d_vram_buf, n_vec4_vram, d_sink_u32);
    }
    XCAL_HIP_CHECK(hipDeviceSynchronize());

    const int vram_iters = gpu_mem_only ? 4 : 20;
    XCAL_HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < vram_iters; ++i) {
        k_vram_stream_read<<<240, 256>>>(d_vram_buf, n_vec4_vram, d_sink_u32);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev1));
    XCAL_HIP_CHECK(hipEventSynchronize(ev1));
    float vram_ms = 0.0f;
    XCAL_HIP_CHECK(hipEventElapsedTime(&vram_ms, ev0, ev1));
    const double vram_read_gbs =
        (static_cast<double>(kVramTestBytes) * vram_iters) / (vram_ms * 1e-3) / 1e9;

    const std::size_t n_vec4_mall = kMallTestBytes / sizeof(uint4);
    constexpr uint32_t kMallPasses = 64;
    for (int w = 0; w < 2; ++w) {
        k_mall_hit_read<<<480, 256>>>(d_vram_buf, n_vec4_mall, kMallPasses, d_sink_u32);
    }
    XCAL_HIP_CHECK(hipDeviceSynchronize());

    const int mall_iters = gpu_mem_only ? 2 : 10;
    XCAL_HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < mall_iters; ++i) {
        k_mall_hit_read<<<480, 256>>>(d_vram_buf, n_vec4_mall, kMallPasses, d_sink_u32);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev1));
    XCAL_HIP_CHECK(hipEventSynchronize(ev1));
    float mall_ms = 0.0f;
    XCAL_HIP_CHECK(hipEventElapsedTime(&mall_ms, ev0, ev1));
    const double mall_hit_gbs =
        (static_cast<double>(kMallTestBytes) * kMallPasses * mall_iters) / (mall_ms * 1e-3) / 1e9;

    std::printf("[GPU-MEM] VRAM Seq Read=%.2f GB/s (%.1f%% of 623.6 GB/s) | 64MiB MALL Hit=%.2f GB/s\n",
                vram_read_gbs,
                (vram_read_gbs / 623.6) * 100.0,
                mall_hit_gbs);

    if (gpu_mem_only) {
        XCAL_HIP_CHECK(hipEventDestroy(ev1));
        XCAL_HIP_CHECK(hipEventDestroy(ev0));
        return 0;
    }

    // ------------------------------------------------------------------------
    // Section B: Clang 24 Wave32 iu8/bf16 WMMA & ROCm 10.2 hipBLASLt Bake-off
    // ------------------------------------------------------------------------
    constexpr uint32_t kWmmaBlocks = 480;
    constexpr uint32_t kWavesPerBlock = 8;
    constexpr uint32_t kWmmaInnerIters = 4096;
    const double ops_per_launch =
        static_cast<double>(kWmmaBlocks) * kWavesPerBlock * kWmmaInnerIters * 16.0 * 8192.0;

    auto* d_sink_i32 = reinterpret_cast<int32_t*>(d_sink_u32);
    auto* d_sink_f32 = reinterpret_cast<float*>(d_sink_u32);

    for (int w = 0; w < 2; ++w) {
        k_peak_wmma_iu8_w32<<<kWmmaBlocks, 256>>>(kWmmaInnerIters, 3, d_sink_i32);
    }
    XCAL_HIP_CHECK(hipDeviceSynchronize());
    XCAL_HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < 8; ++i) {
        k_peak_wmma_iu8_w32<<<kWmmaBlocks, 256>>>(kWmmaInnerIters, 3, d_sink_i32);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev1));
    XCAL_HIP_CHECK(hipEventSynchronize(ev1));
    float iu8_ms = 0.0f;
    XCAL_HIP_CHECK(hipEventElapsedTime(&iu8_ms, ev0, ev1));
    const double iu8_wmma_tops = (ops_per_launch * 8.0) / (iu8_ms * 1e-3) / 1e12;

    const uint16_t one_bf16 = bf16_t::from_f32(0.5f).bits;
    for (int w = 0; w < 2; ++w) {
        k_peak_wmma_bf16_w32<<<kWmmaBlocks, 256>>>(kWmmaInnerIters, one_bf16, d_sink_f32);
    }
    XCAL_HIP_CHECK(hipDeviceSynchronize());
    XCAL_HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < 8; ++i) {
        k_peak_wmma_bf16_w32<<<kWmmaBlocks, 256>>>(kWmmaInnerIters, one_bf16, d_sink_f32);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev1));
    XCAL_HIP_CHECK(hipEventSynchronize(ev1));
    float bf16_ms = 0.0f;
    XCAL_HIP_CHECK(hipEventElapsedTime(&bf16_ms, ev0, ev1));
    const double bf16_wmma_peak_tflops = (ops_per_launch * 8.0) / (bf16_ms * 1e-3) / 1e12;

    // Dense BF16 GEMM bake-off: [4096, 4096, 4096] & Qwen4 [1024, 12288, 2048]
    vram_fast.reset_cursor();
    constexpr std::size_t kWsBytes = 64ULL * 1024 * 1024;
    auto* d_gemm_a = static_cast<uint16_t*>(vram_fast.suballoc(4096ULL * 4096 * 2));
    auto* d_gemm_b = static_cast<uint16_t*>(vram_fast.suballoc(12288ULL * 4096 * 2));
    auto* d_gemm_c = static_cast<float*>(vram_fast.suballoc(4096ULL * 12288 * 4));
    void* d_lt_ws = vram_fast.suballoc(kWsBytes);
    XCAL_HIP_CHECK(hipMemset(d_gemm_a, 0x3C, 4096ULL * 4096 * 2));
    XCAL_HIP_CHECK(hipMemset(d_gemm_b, 0x3C, 12288ULL * 4096 * 2));

    hipblasLtHandle_t lt_handle = nullptr;
    (void)hipblasLtCreate(&lt_handle);
    const double hipblaslt_4k_tflops = bench_hipblaslt_bf16_f32(
        lt_handle, d_gemm_a, d_gemm_b, d_gemm_c, d_lt_ws, kWsBytes, 4096, 4096, 4096);
    const double hipblaslt_qwen_tflops = bench_hipblaslt_bf16_f32(
        lt_handle, d_gemm_a, d_gemm_b, d_gemm_c, d_lt_ws, kWsBytes, 1024, 12288, 2048);
    (void)hipblasLtDestroy(lt_handle);

    // Handwritten simple 64x64 LDS-tiled Wave32 BF16 WMMA GEMM baseline
    const dim3 grid_4k(4096 / 64, 4096 / 64);
    for (int w = 0; w < 3; ++w) {
        k_gemm_bf16_wmma_64x64<<<grid_4k, 128>>>(d_gemm_a, d_gemm_b, d_gemm_c, 4096, 4096, 4096);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < 12; ++i) {
        k_gemm_bf16_wmma_64x64<<<grid_4k, 128>>>(d_gemm_a, d_gemm_b, d_gemm_c, 4096, 4096, 4096);
    }
    XCAL_HIP_CHECK(hipEventRecord(ev1));
    XCAL_HIP_CHECK(hipEventSynchronize(ev1));
    float custom_4k_ms = 0.0f;
    XCAL_HIP_CHECK(hipEventElapsedTime(&custom_4k_ms, ev0, ev1));
    const double custom_wmma_4k_tflops =
        (2.0 * 4096.0 * 4096.0 * 4096.0 * 12.0) / (custom_4k_ms * 1e-3) / 1e12;

    std::printf("[GPU-WMMA] iu8_peak=%.2f TOPS | bf16_peak=%.2f TFLOPS\n",
                iu8_wmma_tops, bf16_wmma_peak_tflops);
    std::printf("[GPU-BF16-GEMM] hipBLASLt(4K)=%.2f TFLOPS | hipBLASLt(1024x12288x2048)=%.2f TFLOPS | naive_wmma_64x64(4K)=%.2f TFLOPS\n",
                hipblaslt_4k_tflops, hipblaslt_qwen_tflops, custom_wmma_4k_tflops);

    // ------------------------------------------------------------------------
    // Section C: PCIe 4.0 x16 Pinned H2D / D2H / Bidirectional DMA Bandwidth
    // ------------------------------------------------------------------------
    constexpr std::size_t kPcieBytes = 512ULL * 1024 * 1024;  // 512 MiB
    PinnedHostArena pinned_dma;
    if (!pinned_dma.init(2 * kPcieBytes + 4096, PinnedMode::kCachedDma)) {
        std::fprintf(stderr, "Failed to init PinnedHostArena!\n");
        return 1;
    }
    void* h_h2d = nullptr;
    void* h_d2h = nullptr;
    (void)pinned_dma.suballoc(kPcieBytes, &h_h2d);
    (void)pinned_dma.suballoc(kPcieBytes, &h_d2h);
    std::memset(h_h2d, 0x33, kPcieBytes);

    vram_fast.reset_cursor();
    void* d_h2d = vram_fast.suballoc(kPcieBytes);
    void* d_d2h = vram_fast.suballoc(kPcieBytes);

    hipStream_t s_h2d{}, s_d2h{};
    XCAL_HIP_CHECK(hipStreamCreateWithFlags(&s_h2d, hipStreamNonBlocking));
    XCAL_HIP_CHECK(hipStreamCreateWithFlags(&s_d2h, hipStreamNonBlocking));

    // Warmup + Unidirectional H2D
    XCAL_HIP_CHECK(hipMemcpyAsync(d_h2d, h_h2d, kPcieBytes, hipMemcpyHostToDevice, s_h2d));
    XCAL_HIP_CHECK(hipStreamSynchronize(s_h2d));
    uint64_t p0 = monotonic_raw_ns();
    for (int i = 0; i < 8; ++i) {
        XCAL_HIP_CHECK(hipMemcpyAsync(d_h2d, h_h2d, kPcieBytes, hipMemcpyHostToDevice, s_h2d));
    }
    XCAL_HIP_CHECK(hipStreamSynchronize(s_h2d));
    const double pcie_h2d_gbs =
        (static_cast<double>(kPcieBytes) * 8.0) / ((monotonic_raw_ns() - p0) * 1e-9) / 1e9;

    // Warmup + Unidirectional D2H
    XCAL_HIP_CHECK(hipMemcpyAsync(h_d2h, d_d2h, kPcieBytes, hipMemcpyDeviceToHost, s_d2h));
    XCAL_HIP_CHECK(hipStreamSynchronize(s_d2h));
    p0 = monotonic_raw_ns();
    for (int i = 0; i < 8; ++i) {
        XCAL_HIP_CHECK(hipMemcpyAsync(h_d2h, d_d2h, kPcieBytes, hipMemcpyDeviceToHost, s_d2h));
    }
    XCAL_HIP_CHECK(hipStreamSynchronize(s_d2h));
    const double pcie_d2h_gbs =
        (static_cast<double>(kPcieBytes) * 8.0) / ((monotonic_raw_ns() - p0) * 1e-9) / 1e9;

    // Concurrent Bidirectional H2D + D2H
    p0 = monotonic_raw_ns();
    for (int i = 0; i < 8; ++i) {
        XCAL_HIP_CHECK(hipMemcpyAsync(d_h2d, h_h2d, kPcieBytes, hipMemcpyHostToDevice, s_h2d));
        XCAL_HIP_CHECK(hipMemcpyAsync(h_d2h, d_d2h, kPcieBytes, hipMemcpyDeviceToHost, s_d2h));
    }
    XCAL_HIP_CHECK(hipStreamSynchronize(s_h2d));
    XCAL_HIP_CHECK(hipStreamSynchronize(s_d2h));
    const double bi_sec = (monotonic_raw_ns() - p0) * 1e-9;
    const double pcie_bi_total_gbs = (static_cast<double>(kPcieBytes) * 16.0) / bi_sec / 1e9;

    XCAL_HIP_CHECK(hipStreamDestroy(s_d2h));
    XCAL_HIP_CHECK(hipStreamDestroy(s_h2d));
    pinned_dma.release();
    std::printf("[PCIe-4.0x16] H2D=%.2f GB/s | D2H=%.2f GB/s | BiDir_Total=%.2f GB/s\n",
                pcie_h2d_gbs, pcie_d2h_gbs, pcie_bi_total_gbs);

    // ------------------------------------------------------------------------
    // Section D: Three 40-Layer GPU<->CPU Doorbell Round-Trip Schemes (CPU 0)
    // ------------------------------------------------------------------------
    PinnedHostArena bell_pinned;
    if (!bell_pinned.init(64 * 1024, PinnedMode::kUncachedDoorbell)) {
        std::fprintf(stderr, "Failed to init doorbell PinnedHostArena!\n");
        return 1;
    }
    VramArena rebar_arena;
    if (!rebar_arena.init(64 * 1024, VramAllocMode::kRebarHostVisible)) {
        std::fprintf(stderr, "Failed to init ReBAR VramArena!\n");
        return 1;
    }

    void *hp_act = nullptr, *dp_act = nullptr;
    void *hp_gseq = nullptr, *dp_gseq = nullptr;
    void *hp_rep = nullptr, *dp_rep = nullptr;
    void *hp_cseq = nullptr, *dp_cseq = nullptr;
    (void)bell_pinned.suballoc(2048, &hp_act, &dp_act, 64);
    (void)bell_pinned.suballoc(64, &hp_gseq, &dp_gseq, 64);
    (void)bell_pinned.suballoc(8192, &hp_rep, &dp_rep, 64);
    (void)bell_pinned.suballoc(64, &hp_cseq, &dp_cseq, 64);

    auto* dr_base = static_cast<uint8_t*>(rebar_arena.device_base());
    auto* hr_base = static_cast<uint8_t*>(rebar_arena.rebar_host_base());
    auto* dr_act = reinterpret_cast<int8_t*>(dr_base);
    auto* hr_act = reinterpret_cast<int8_t*>(hr_base);
    auto* dr_gseq = reinterpret_cast<uint64_t*>(dr_base + 2048);
    auto* hr_gseq = reinterpret_cast<uint64_t*>(hr_base + 2048);
    auto* dr_rep = reinterpret_cast<float*>(dr_base + 4096);
    auto* hr_rep = reinterpret_cast<float*>(hr_base + 4096);
    auto* dr_cseq = reinterpret_cast<uint64_t*>(dr_base + 12288);
    auto* hr_cseq = reinterpret_cast<uint64_t*>(hr_base + 12288);

    vram_fast.reset_cursor();
    auto* d_bell_sink = static_cast<float*>(vram_fast.suballoc(4096));

    // Scheme 1: Mapped Pinned Cacheline Polling + WAITPKG umwait
    const DoorbellResult db_pinned = bench_zero_sync_doorbell_40l(
        static_cast<int8_t*>(hp_act), static_cast<int8_t*>(dp_act),
        static_cast<uint64_t*>(hp_gseq), static_cast<uint64_t*>(dp_gseq),
        static_cast<float*>(hp_rep), static_cast<const float*>(dp_rep),
        static_cast<uint64_t*>(hp_cseq), static_cast<uint64_t*>(dp_cseq),
        d_bell_sink, /*use_umwait=*/true, /*use_movdir64b_reply=*/false);

    // Scheme 2: Asymmetric Posted-Write (GPU->Mapped Pinned + umwait, CPU MOVDIR64B->16GiB ReBAR)
    const DoorbellResult db_hybrid_rebar = bench_zero_sync_doorbell_40l(
        static_cast<int8_t*>(hp_act), static_cast<int8_t*>(dp_act),
        static_cast<uint64_t*>(hp_gseq), static_cast<uint64_t*>(dp_gseq),
        hr_rep, dr_rep,
        hr_cseq, dr_cseq,
        d_bell_sink, /*use_umwait=*/true, /*use_movdir64b_reply=*/true);

    // Scheme 2b: Pure ReBAR VRAM Both-Ways (CPU reads BAR0 + writes BAR0 via MOVDIR64B)
    const DoorbellResult db_pure_rebar = bench_zero_sync_doorbell_40l(
        hr_act, dr_act,
        hr_gseq, dr_gseq,
        hr_rep, dr_rep,
        hr_cseq, dr_cseq,
        d_bell_sink, /*use_umwait=*/false, /*use_movdir64b_reply=*/true, 10, 100);

    // Scheme 3: Traditional 40 x (hipKernel + hipEventRecord + hipEventSynchronize) baseline
    hipStream_t ev_stream{};
    hipEvent_t sync_ev{};
    XCAL_HIP_CHECK(hipStreamCreateWithFlags(&ev_stream, hipStreamNonBlocking));
    XCAL_HIP_CHECK(hipEventCreateWithFlags(&sync_ev, hipEventDisableTiming));
    std::vector<double> ev_step_ms;
    for (int s = 0; s < 120; ++s) {
        const uint64_t t0 = monotonic_raw_ns();
        for (uint32_t l = 0; l < kNumBackboneLayers; ++l) {
            k_event_layer_step<<<1, 256, 0, ev_stream>>>(
                l + 1ULL, static_cast<int8_t*>(dp_act), static_cast<const float*>(dp_rep), d_bell_sink);
            XCAL_HIP_CHECK(hipEventRecord(sync_ev, ev_stream));
            XCAL_HIP_CHECK(hipEventSynchronize(sync_ev));
            static_cast<float*>(hp_rep)[0] = static_cast<float>(static_cast<int8_t*>(hp_act)[0]);
        }
        const uint64_t t1 = monotonic_raw_ns();
        if (s >= 20) {
            ev_step_ms.push_back((t1 - t0) * 1e-6);
        }
    }
    std::sort(ev_step_ms.begin(), ev_step_ms.end());
    const double db_event_40l_ms = ev_step_ms[ev_step_ms.size() / 2];
    XCAL_HIP_CHECK(hipEventDestroy(sync_ev));
    XCAL_HIP_CHECK(hipStreamDestroy(ev_stream));

    const char* winner_name = "None";
    double winner_40l_ms = 1e9;
    if (db_pinned.median_40layer_ms > 0.0 && db_pinned.median_40layer_ms < winner_40l_ms) {
        winner_name = "MappedPinned_UC_umwait";
        winner_40l_ms = db_pinned.median_40layer_ms;
    }
    if (db_hybrid_rebar.median_40layer_ms > 0.0 &&
        db_hybrid_rebar.median_40layer_ms < winner_40l_ms) {
        winner_name = "Asymmetric_Pinned+ReBAR_MOVDIR64B";
        winner_40l_ms = db_hybrid_rebar.median_40layer_ms;
    }
    if (db_pure_rebar.median_40layer_ms > 0.0 &&
        db_pure_rebar.median_40layer_ms < winner_40l_ms) {
        winner_name = "PureReBAR_MOVDIR64B";
        winner_40l_ms = db_pure_rebar.median_40layer_ms;
    }

    std::printf("[DOORBELL-40L] Pinned+umwait=%.3f ms (%.2f us/L) | Pinned+ReBAR_MOVDIR64B=%.3f ms (%.2f us/L) | PureReBAR=%.3f ms | hipEvent=%.3f ms\n",
                db_pinned.median_40layer_ms, db_pinned.per_layer_us,
                db_hybrid_rebar.median_40layer_ms, db_hybrid_rebar.per_layer_us,
                db_pure_rebar.median_40layer_ms,
                db_event_40l_ms);
    std::printf("[DOORBELL-WINNER] %s -> %.3f ms / 40 layers (Gate < 0.500 ms: %s)\n",
                winner_name, winner_40l_ms, (winner_40l_ms < 0.500) ? "PASS" : "FAIL");

    // Release large VRAM buffers before 28 GiB static 2 MiB HugePage CPU DRAM test
    rebar_arena.release();
    bell_pinned.release();
    vram_fast.release();
    XCAL_HIP_CHECK(hipEventDestroy(ev1));
    XCAL_HIP_CHECK(hipEventDestroy(ev0));

    // ------------------------------------------------------------------------
    // Section E: 28 GiB Static 2 MiB HugePage Multi-Threaded AVX2 DRAM Read BW
    // ------------------------------------------------------------------------
    constexpr std::size_t kDramBytes = 28ULL * 1024 * 1024 * 1024;  // 14,336 x 2MiB hugepages
    HugePageArena hp_arena;
    if (!hp_arena.init(kDramBytes, /*strict_hugetlb=*/true, /*prefault_pages=*/true)) {
        std::fprintf(stderr, "Failed to allocate 28 GiB from static 2 MiB Hugetlb pool!\n");
        return 1;
    }
    auto* dram_buf = static_cast<uint8_t*>(hp_arena.base());
    // Fill non-zero pattern across 13 physical cores
    {
        std::vector<std::thread> init_workers;
        const std::size_t chunk = align_up(kDramBytes / kCpuMoEWorkerCores.size(), 4096);
        for (std::size_t i = 0; i < kCpuMoEWorkerCores.size(); ++i) {
            const std::size_t b0 = i * chunk;
            const std::size_t b1 = std::min(b0 + chunk, kDramBytes);
            const int cid = kCpuMoEWorkerCores[i];
            init_workers.emplace_back([dram_buf, b0, b1, cid]() {
                (void)pin_current_thread(cid);
                std::memset(dram_buf + b0, static_cast<int>(0xA5 ^ cid), b1 - b0);
            });
        }
        for (auto& w : init_workers) {
            w.join();
        }
    }

    const DramBwResult bw_1p = measure_dram_stream_read(dram_buf, 4ULL << 30, {2}, 2);
    const DramBwResult bw_1e = measure_dram_stream_read(dram_buf, 4ULL << 30, {12}, 2);
    const DramBwResult bw_5p = measure_dram_stream_read(
        dram_buf, kDramBytes,
        std::vector<int>(kCpuPWorkerCores.begin(), kCpuPWorkerCores.end()));
    const DramBwResult bw_8e = measure_dram_stream_read(
        dram_buf, kDramBytes,
        std::vector<int>(kCpuEWorkerCores.begin(), kCpuEWorkerCores.end()));
    const DramBwResult bw_5p8e = measure_dram_stream_read(
        dram_buf, kDramBytes,
        std::vector<int>(kCpuMoEWorkerCores.begin(), kCpuMoEWorkerCores.end()));
    const DramBwResult bw_smt = measure_dram_stream_read(
        dram_buf, kDramBytes,
        std::vector<int>(kCpuWorkersPlusSmtCores.begin(), kCpuWorkersPlusSmtCores.end()));

    std::printf("[CPU-DRAM (%s)] 1P=%.2f GB/s | 1E=%.2f GB/s (solo P/E=%.2fx)\n",
                hugepage_tier_name(hp_arena.tier()),
                bw_1p.total_gbs, bw_1e.total_gbs,
                bw_1p.total_gbs / std::max(bw_1e.total_gbs, 1e-6));
    std::printf("[CPU-DRAM] 5P=%.2f GB/s | 8E=%.2f GB/s | 5P+8E=%.2f GB/s (contended P/E=%.2fx) | 5P+SMT+8E=%.2f GB/s\n",
                bw_5p.total_gbs, bw_8e.total_gbs, bw_5p8e.total_gbs,
                bw_5p8e.pe_core_ratio, bw_smt.total_gbs);

    const StabilityGateReport gate = check_stability_gates();
    std::printf("[GATE] %s\n", gate.summary.c_str());
    hp_arena.release();

    // Write structured JSON report
    std::ofstream jfs(json_path);
    if (jfs.is_open()) {
        jfs << "{\n"
            << "  \"cpu_dram_2mib_hugetlb\": {\n"
            << "    \"buffer_gib\": 28.0,\n"
            << "    \"solo_1p_gbs\": " << bw_1p.total_gbs << ",\n"
            << "    \"solo_1e_gbs\": " << bw_1e.total_gbs << ",\n"
            << "    \"solo_pe_ratio\": " << (bw_1p.total_gbs / std::max(bw_1e.total_gbs, 1e-6)) << ",\n"
            << "    \"only_5p_gbs\": " << bw_5p.total_gbs << ",\n"
            << "    \"only_8e_gbs\": " << bw_8e.total_gbs << ",\n"
            << "    \"mixed_5p_8e_gbs\": " << bw_5p8e.total_gbs << ",\n"
            << "    \"mixed_p_per_core_gbs\": " << bw_5p8e.p_per_core_gbs << ",\n"
            << "    \"mixed_e_per_core_gbs\": " << bw_5p8e.e_per_core_gbs << ",\n"
            << "    \"mixed_pe_core_ratio\": " << bw_5p8e.pe_core_ratio << ",\n"
            << "    \"with_p_smt_18t_gbs\": " << bw_smt.total_gbs << "\n"
            << "  },\n"
            << "  \"gpu_memory_gfx1101\": {\n"
            << "    \"vram_seq_read_gbs\": " << vram_read_gbs << ",\n"
            << "    \"mall_64mib_hit_read_gbs\": " << mall_hit_gbs << "\n"
            << "  },\n"
            << "  \"gpu_compute_gfx1101\": {\n"
            << "    \"clang24_wmma_iu8_peak_tops\": " << iu8_wmma_tops << ",\n"
            << "    \"clang24_wmma_bf16_peak_tflops\": " << bf16_wmma_peak_tflops << ",\n"
            << "    \"hipblaslt_10_2_bf16_4096_tflops\": " << hipblaslt_4k_tflops << ",\n"
            << "    \"hipblaslt_10_2_bf16_1024x12288x2048_tflops\": " << hipblaslt_qwen_tflops << ",\n"
            << "    \"handwritten_naive_wmma_bf16_4096_tflops\": " << custom_wmma_4k_tflops << "\n"
            << "  },\n"
            << "  \"pcie_gen4x16_pinned_dma\": {\n"
            << "    \"h2d_unidir_gbs\": " << pcie_h2d_gbs << ",\n"
            << "    \"d2h_unidir_gbs\": " << pcie_d2h_gbs << ",\n"
            << "    \"bidir_total_gbs\": " << pcie_bi_total_gbs << "\n"
            << "  },\n"
            << "  \"doorbell_40layers_t1_payload\": {\n"
            << "    \"mapped_pinned_umwait_ms\": " << db_pinned.median_40layer_ms << ",\n"
            << "    \"mapped_pinned_umwait_per_layer_us\": " << db_pinned.per_layer_us << ",\n"
            << "    \"asymmetric_pinned_rebar_movdir64b_ms\": " << db_hybrid_rebar.median_40layer_ms << ",\n"
            << "    \"asymmetric_pinned_rebar_movdir64b_per_layer_us\": " << db_hybrid_rebar.per_layer_us << ",\n"
            << "    \"pure_rebar_both_ways_ms\": " << db_pure_rebar.median_40layer_ms << ",\n"
            << "    \"hip_event_synchronize_baseline_ms\": " << db_event_40l_ms << ",\n"
            << "    \"selected_scheme\": \"" << winner_name << "\",\n"
            << "    \"selected_40layer_ms\": " << winner_40l_ms << "\n"
            << "  },\n"
            << "  \"stability_gate\": {\n"
            << "    \"gtt_used_bytes\": " << gate.gtt_used_bytes << ",\n"
            << "    \"vm_swap_kib\": " << gate.vm_swap_kib << ",\n"
            << "    \"passed\": " << (gate.passed ? "true" : "false") << "\n"
            << "  }\n"
            << "}\n";
    }

    if (!gate.passed || winner_40l_ms >= 0.500) {
        std::fprintf(stderr, "M0.2 gate check FAILED!\n");
        return 1;
    }

    std::printf("=== M0.2 ALL GATES PASSED (Report saved to %s) ===\n", json_path.c_str());
    return 0;
}
