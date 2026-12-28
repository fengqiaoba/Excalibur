#pragma once

#include <array>
#include <string>
#include <vector>

namespace xcal_ref {

struct PromptSpec {
    std::string id;
    std::string category;
    std::string text;
};

inline std::string seq1_zh_text() {
    return "请用严谨的数学语言简述广义相对论中的爱因斯坦场方程及其物理意义，并推导弱场静态近似下的牛顿引力泊松方程。";
}

inline std::string seq2_cpp_text() {
    return R"(```cpp
template <int BLOCK_K>
__global__ void q8_gemv_wave32(const int8_t* __restrict__ qs,
                               const float* __restrict__ scale,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               int K) {
    int tid = threadIdx.x & 31;
    int row = blockIdx.x;
    float acc = 0.0f;
    for (int k = tid * 32; k < K; k += 32 * 32) {
        acc += static_cast<float>(qs[row * K + k]) * scale[row * (K / 32) + k / 32] * x[k];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, 32);
    }
    if (tid == 0) y[row] = acc;
}
```)";
}

inline std::pair<std::string, std::string> seq3_ple_eos_parts() {
    return {
        "前一段对话已经彻底结束，请忘记此前的所有历史状态。",
        "现在重新开始：请解释门控线性注意力（Gated DeltaNet）在遇到序列分隔符时的状态递推规则。"
    };
}

inline std::string seq4_qsa_source_text() {
    // Rich technical prose repeated deterministically until >= 2100 tokens
    std::string base =
        "在现代大语言模型推理引擎中，混合循环注意力（Gated DeltaNet）与块稀疏全注意力（Qwen Sparse Attention）"
        "通过超连接（Hyper-Connections）残差流协同工作。具体而言，每个解码块在进入子层前对四路残差流进行分组 RMSNorm，"
        "经低秩瓶颈投影生成门控权重后折叠为单路输入；子层计算完成后，再按分散权重写回四路并行残差流。"
        "当上下文长度超过 2051 个 token 时，闪电索引器（Lightning Indexer）以 4 个 token 为一个池块计算池化关键向量，"
        "通过四头部分旋转位置编码与内积打分，选出得分最高的 512 个块与未成块的尾部 token 参与精确 GQA 计算。"
        "Meanwhile, on AMD RDNA3 gfx1101 hardware, Wave32 execution with zero VGPR scratch spilling ensures predictable "
        "memory bandwidth utilization near the physical DRAM and VRAM roofline ceilings across both prefill and decode.\n\n";
    std::string out;
    out.reserve(base.size() * 24);
    for (int i = 0; i < 24; ++i) {
        out += "Section " + std::to_string(i + 1) + ": " + base;
    }
    return out;
}

inline std::vector<PromptSpec> greedy20_prompts() {
    return {
        {"p00_zh_physics", "zh", "请解释量子力学中海森堡不确定性原理的数学表述及其物理本质，不要使用比喻。"},
        {"p01_zh_history", "zh", "简述唐代两税法的改革背景、核心内容以及对后世赋税制度的深远影响。"},
        {"p02_zh_systems", "zh", "请分析 Linux 内核中 2MiB 静态大页（HugePages）减少 TLB miss 的硬件机制。"},
        {"p03_zh_ml", "zh", "在混合专家模型（MoE）中，为什么路由器需要 Top-K 权重归一化以及共享专家门控？"},
        {"p04_zh_logic", "zh", "甲、乙、丙三人中只有一人说了真话。甲说：乙在说谎。乙说：丙在说谎。丙说：甲和乙都在说谎。谁说了真话？请逐步推理。"},
        {"p05_en_arch", "en", "Explain why GPU global memory coalescing and LDS bank-conflict avoidance matter for GEMV kernels."},
        {"p06_en_math", "en", "State and prove Cauchy-Schwarz inequality in a real inner product space in concise steps."},
        {"p07_en_net", "en", "Compare TCP BBR congestion control with CUBIC in high-bandwidth-delay-product networks."},
        {"p08_en_compilers", "en", "What causes VGPR register spilling in AMDGPU shaders and how does ScratchSize affect occupancy?"},
        {"p09_en_summary", "en", "List five critical invariants when implementing lock-free SPSC ring buffers in C++20."},
        {"p10_cpp_hip", "code", "Write a C++20 HIP Wave32 warp-level sum reduction helper using __shfl_xor without shared memory."},
        {"p11_cpp_simd", "code", "Show how to use _mm256_dpbusd_avx_epi32 (AVX-VNNI) to accumulate signed int8 weights with uint8 activations in C++."},
        {"p12_py_algo", "code", "Implement an iterative topological sort (Kahn's algorithm) in Python returning [] if a cycle exists."},
        {"p13_rust_like", "code", "Write a small C++20 memory-mapped RAII file wrapper that guarantees unmap on destruction and supports move semantics."},
        {"p14_sql", "code", "Write a PostgreSQL query using a window function to find the top 3 highest-earning employees per department."},
        {"p15_math_calc", "math", "Compute the definite integral from 0 to pi/2 of x * cos(x) dx step by step."},
        {"p16_math_linalg", "math", "Let A = [[2, 1], [1, 2]]. Find the eigenvalues, eigenvectors, and A^5."},
        {"p17_math_prob", "math", "A fair coin is tossed until two consecutive heads appear. What is the expected number of tosses?"},
        {"p18_json", "struct", "Output a valid JSON object representing a GPU hardware profile with fields: arch, cu_count, vram_gib, bandwidth_gbps."},
        {"p19_mixed", "mixed", "结合 AVX-VNNI 与 GPU WMMA 的异构 MoE 推理中，如何按 P/E 核吞吐比 1.85:1 动态切分专家行？"}
    };
}

} // namespace xcal_ref
