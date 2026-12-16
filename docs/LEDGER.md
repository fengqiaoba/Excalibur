# Excalibur 工程进度与实验账本 (`LEDGER.md`)

> [!IMPORTANT]
> **每个新对话开工必读、收工必更**：本文件是跨对话的唯一状态真值表（Single Source of Truth）。每次新对话完成一个任务单元（如 `M0.1`、`M1.2`）后，必须在此更新状态、Commit Hash、核心实测指标与日志落盘路径，严禁把几千行原始编译/压测日志塞进聊天上下文。

---

## 1. 当前全局状态

- **当前活跃里程碑**：`M3 / M4 / M5 / M6.2 全线并发冲刺（M0.1–M2.2、M6.1 及 M3/M4/M7 底座已全部完成）`
- **目标主机与工具链**：`fengqiao@ssh.laonr.cn`（本机目录 `/data/Excalibur` · **ROCm 10.2.0 `/opt/rocm/core-10.2` · AMD Clang 24.0 + Ninja 1.13 + ccache 4.12 已实机装妥**，与 `/usr` 旧版 ROCm 7.1 硬 `RPATH` 隔离）
- **唯一数值真值源**：`/data/Avalon-latest`（`llama.cpp` `qwen4exp`，commit `2d0c982a46b9`）
- **首发目标模型**：`/data/models/UD-Q8_K_XL/`（`Qwen4-35B-A3B-abliterated-UD-Q8_K_XL` 双分片 + `mtp-bf16/mtp-q8_0.gguf`）
- **现网对照基线（Strata 二期特调 v3 · 基于旧版 `/usr` ROCm 7.1）**：
  - Prefill：4K `2,605 tok/s` · 12K `3,329 tok/s` · 32K `3,427 tok/s` · 170K `3,160 tok/s` · 290K `2,895 tok/s`
  - Decode：冷/热均值 `68.6 / 68.9 tok/s`（4K 热态 `72.3 tok/s`，290K `58.7–59.1 tok/s`）
  - 稳定性水位：`GTT = 35.4 MiB`（零溢出），`VmSwap = 0 kB`

---

## 2. 硬件实测天花板标定表（由 `M0.2` 实测回填）

| 指标项 | 理论峰值 | `M0.2` 实测上限 | 内核达标门禁线 | 实测日志路径 |
|---|---|---|---|---|
| CPU DRAM 顺序读带宽（5P+8E 物理核，`2 MiB` 巨页） | `42.7 GB/s` (DDR4-2666) | **`37.76 GB/s`** (`28 GiB` `2MiB-Hugetlb`；加 SMT `18T` 反降至 `37.26 GB/s`) | `≥ 90%` 实测上限 (**`≥ 33.98 GB/s`**) | `/data/Excalibur/logs/m0_2_roofline.json` |
| CPU DRAM 顺序读带宽（仅 5P vs 仅 8E 分离测试） | — | 仅 5P **`35.96 GB/s`** · 仅 8E **`33.91 GB/s`** · 单核 1P `31.67` vs 1E `12.39 GB/s`（独跑 `2.56×` / 13 核满载单核吞吐比 **`1.85×`**） | 用于标定动态 Tile 调度 P/E 吞吐比 | `/data/Excalibur/logs/m0_2_roofline.json` |
| GPU VRAM 有效读带宽（`gfx1101` 60 CU + 64 MiB MALL） | `623.6 GB/s` | VRAM 顺序读 **`539.81 GB/s`** (`86.6%`) · 64 MiB MALL 命中 **`2,313.18 GB/s`** | Decode GEMV `≥ 80%` (**`≥ 431.8 GB/s`**) | `/data/Excalibur/logs/m0_2_roofline.json`, `logs/m0_2_rocprof/` |
| GPU `iu8` (`16×16×16`) Clang 24 WMMA 实测算力 | `~74 TOPS`* (`iu8` 32 cyc/wave；仅 `iu4` 为 ~148 TOPS) | **`73.54 TOPS`**（RDNA3 `v_wmma_i32_16x16x16_iu8` 硬件与 `bf16` 同为 32 周期/Wave32 满速率） | Prefill `Q8_0S` GEMM `≥ 65%` (**`≥ 47.8 TOPS`**) | `/data/Excalibur/logs/m0_2_roofline.json`, `logs/m0_2_gfx1101.s` |
| GPU `bf16` (`16×16×16` WMMA vs `hipBLASLt 10.2` `gfx1101`) | `~74 TFLOPS` | 纯指令峰值 **`75.49 TFLOPS`** · `hipBLASLt 10.2` (`BB_BB_HPA` `HIP_R_16BF` 输出) 4K **`66.52 TFLOPS`** / Qwen4 `1024×12288×2048` **`64.26 TFLOPS`**（注：`FP32` 输出缺 Tensile 核仅 `7.27 TFLOPS`） | Prefill 稠密 BF16 择优 `≥ 65%` (**`≥ 49.1 TFLOPS`**) | `/data/Excalibur/logs/m0_2_roofline.json` |
| PCIe 4.0 x16 锁页 H2D / D2H DMA 带宽 | `~31.5 GB/s` | H2D **`27.58 GB/s`** (`87.6%`) · D2H **`28.59 GB/s`** (`90.8%`) · 双向并发总计 **`38.02 GB/s`** | Prefill 专家流掩盖 | `/data/Excalibur/logs/m0_2_roofline.json` |
| GPU↔CPU 单次往返交接延迟（锁页轮询 vs ReBAR vs `hipEvent`） | — | **胜出：非对称 Posted-Write（GPU→Pinned UC + `umwait`，CPU `MOVDIR64B`→16 GiB ReBAR VRAM）40 层 `0.128 ms` (`3.20 µs/层`)** vs 纯 Pinned `0.194 ms` vs 纯 ReBAR `0.177 ms` vs `hipEvent` `0.650 ms` | 40 层总交接 `< 0.5 ms` (**实测 `0.128 ms` PASS**) | `/data/Excalibur/logs/m0_2_roofline.json` |

---

## 3. 里程碑任务完成记录

| 任务 ID | 任务名称 | 状态 | Commit | 核心验收结果 / 误差 / 性能数据 | 落盘产物路径 |
|---|---|---|---|---|---|
| `DOC` | 全套架构与实施规范定稿（ROCm 10.2 + 五项无损调优黑科技合入） | `DONE` | *(见最新提交)* | 合入 ROCm 10.2 / Clang 24、同输入融合、ABBA 多臂快筛、65K 草稿提案头 + `min-p` 早停、`chunk=1024` 省显存与 NVMe 会话水合 | `docs/` |
| `M0.1` | ROCm 10.2.0 检视、CMake+HIP 硬 `RPATH` 骨架与遥测库 | `DONE` | `11d9168` | 零警告通过；`-isystem /opt/rocm/core-10.2/include` + `DT_RPATH` 100% 隔离 `/usr` 7.1；`ScratchSize=0`；`iu8/bf16 WMMA`、`sudot4`、`<hip/atomic>`、`hipBLASLt 10.2`、`AVX-VNNI/WAITPKG`、14 物理核绑核与 `rocprofv3 --hip-trace` 全 PASS | `CMakeLists.txt`, `include/xcal/{config,types,telemetry}.hpp`, `src/core/telemetry.cpp`, `bench/smoke_gfx1101.hip`, `logs/m0_1_*.log` |
| `M0.2` | 硬件理论上限微基准套件（DRAM/VRAM/WMMA/`hipBLASLt`/PCIe/Doorbell） | `DONE` | `8c81851` | 全部 7 核 `ScratchSize=0`；28 GiB 2MiB 大页 5P+8E `37.76 GB/s` (P/E `1.85×`)；VRAM `539.81 GB/s` / MALL `2,313.18 GB/s`；`iu8` `73.54 TOPS` / `bf16` `75.49 TFLOPS` / `hipBLASLt BB_BB_HPA` `66.52 TFLOPS`；PCIe H2D `27.58` / D2H `28.59 GB/s`；**非对称 Pinned+ReBAR `MOVDIR64B` 40 层门铃 `0.128 ms`**；`GTT=55.44 MiB < 64 MiB`，`VmSwap=0` | `include/xcal/memory_arena.hpp`, `src/core/memory_arena.cpp`, `bench/{bench_roofline.hip,roofline_host.hpp,roofline_kernels.cuh}`, `logs/m0_2_roofline.json` |
| `M0.3` | 纯净 `llama.cpp` 真值工具编译与逐层参考张量导出 | `DONE` | `0077c9f` | `/data/Avalon-latest` 零修改补编 `llama-cli`/`llama-perplexity`/`llama-eval-callback`；独立链接 `dump_llamacpp_ref`（`RUNPATH=/data/Avalon-latest/build/bin` 隔离 10.2）；确定性导出 `1,795` 个 `.npy` 张量（`2.0 GiB`）：覆盖纯中文、C++、含 `248044` PLE 重置、`L=2100`（`L<=2051` 全留 512 池 vs `L>2051` 512/525 选块）、Layer `0/1/3/39`、`h_nextn`、`result_norm`、`result_output`、`blk.40` MTP 及 20 条贪心前 64 token + 首步 FP32 Logits；`diff_tensors.py --self-check` 全 PASS（展开/融合一致性 `seq1_zh KL=0.0`、`seq4 KL=5.552e-5`）；峰值 `GTT=29.43 MiB < 64 MiB`，`VmSwap=0 kB` | `tools/{dump_llamacpp_ref.cpp,ref_dump_io.hpp,ref_prompts.hpp,build_ref_dumper.sh,diff_tensors.py}`, `ref_dumps/`, `logs/m0_3_*.log` |
| `M0.4` | `.xcal` 解交织对齐 + 同输入融合 + 65K 草稿表打包器 (`xcal-pack`) | `DONE` | `3803c11` | 20 线程 `75.22 s` 完成 `59.92 GiB` 7 容器打包（`dense_gpu 3,910.09 MiB`、`experts_trunk 32,640.00 MiB = 16,320×2MiB`、`experts_mtp 1,536 MiB`、`wsum 1,991.27 MiB`、`tok_embd 515.31 MiB`、`vocab 8.93 MiB` 含升序 `draft_vocab_65k[65536]` + `ple_ngram -> shard2` 零额外磁盘）；保持 4 组同输入融合矩阵不拆并按 16 行 Tile 融合专家/共享专家 `gate+up`；`test_xcal_pack` 全量 CRC64 + 68 稠密张量 + 64 专家 + 1,024 PLE 行共 `381,025,056` 元素反量化对拍 **`max_abs_err = 0.0f`**（逐位零误差），`6,630,400` 块 `w_sum` 零误差；`GTT=29.29 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/pack_format.hpp`, `src/core/pack_loader.cpp`, `tools/{xcal_pack.cpp,gguf_reader.hpp,xcal_draft_vocab.hpp,xcal_pack_io.hpp}`, `tests/test_xcal_pack.cpp`, `packs/qwen4-35b-a3b-q8/`, `logs/m0_4_*.log` |
| `M1.1` | CPU `AVX-VNNI` 专家内核与异构 P/E 无锁线程池 | `DONE` | `c78a975` | `5P+8E` 绑核 + `WAITPKG` (`_umwait`) 动态抢占线程池；`vnni_q8_moe` ($T=1..5$) 对比 `ggml_vec_dot_q8_0_q8_0` **`rel_L2 = 0.0f`**；`HostEmbdPle` 10 套真值（含 `248044` 截断，`9,838,592` 元素）**100% 逐位一致 (`max_abs_err = 0.0f`)**；`32.64 GiB` `2MiB-Hugetlb` 冷专家 SwiGLU 有效 DRAM 读带宽 **`37.36 GB/s`（达 `M0.2` 上限 `99.0%`）**、单冷专家均值 **`89.45 µs`** (`p50=89.02 µs < 95 µs`)、Top-8 均值 `89.83 µs/专家` (`37.21 GB/s`, `98.6%`)；`GTT=29.29 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/cpu_pool.hpp`, `src/cpu/{cpu_pool,vnni_q8_moe,host_embd_ple}.cpp`, `tests/test_cpu_vnni.cpp`, `logs/m1_1_*.log` |
| `M1.2` | GPU `gfx1101` 基础算子、Decode GEMV 与单进程多臂 ABBA 快筛探针 | `DONE` | `6907fd4` | 全量 `117/117` `gfx1101` 内核 **`ScratchSize = 0`**（零溢出）；`hc_mixed-0`、`output_hc->result_norm`、`ffn_moe_weights_norm-{0,39}`、`result_output` 相对真值 **`rel_L2 = 4.9e-8..2.9e-7`** (`<< 1.5e-4`)，`ffn_moe_topk` **100% 吻合**，`draft_vocab_65k` Gather **逐位零误差 (`0.0f`，耗时降 `72.7%` 至 `0.251 ms`)**；GPU `k_gemv_q8s_w32`/SwiGLU 对比 CPU `M1.1` ($T=1..5$) **`max_abs_err = 2.98e-8..3.58e-7`** (`<< 1e-4`)；`kernel_iter.py` 9 臂 ABBA (`cand_p90 < base_p10`) 锁定 `w256_r1_grid`，冷显存 `Q8_0S` `[248320,2048]` 有效带宽 **`588.77 GB/s`（达 `M0.2` 上限 `109.1%` / GDDR6 理论峰值 `94.4%`）**、`BF16` **`560.60 GB/s` (`103.9%`)**；峰值 `GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/hip_ops.hpp`, `src/hip/{hip_utils.hpp,gemv_kernels.cuh,hc_kernels.hip,gemv_decode.hip,moe_route_merge.hip}`, `bench/probe_kernels.hip`, `tools/kernel_iter.py`, `tests/test_hip_ops.cpp`, `logs/m1_2_*.log` |
| `M2.1` | 单层对齐：PLE + Hyper-Connections + 循环层 (DeltaNet 8→1 融合) | `DONE` | `0387aa8` | 全部 5 核 **`ScratchSize = 0`**（含 8→1 融合 `k_gdn_step_32h` 191 VGPR 零溢出）；`268/268` 真值校验全 PASS（含 `248044` 截断、`signed-sqrt sigmoid`、`K=4,D=3` 膨胀卷积、`1/sqrt(sum+1e-6)` L2Norm、32 头寄存器递推、`sigmoid(z)` 门控 RMSNorm 及 GPU热槽+CPU `AVX-VNNI` 混合 MoE）：`seq1_zh_decode` 双层串联 **`l_last-0 = 3.01e-7`**、**`l_last-1 = 3.63e-6`**，`seq3_ple_eos_*` **`l_last-{0,1} = 4.58e-8..3.94e-7`**，全套最坏 `rel_L2 = 2.950e-4 < 3.0e-4`；`T=4` 投机回退 `gdn_replay` + PLE 卷积回退 **`0` 比特残留 (`100.0%` 逐位一致)**；`GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/gdn_ple_ops.hpp`, `src/hip/{ple_kernels,gdn_decode}.hip`, `tests/test_single_layer_gdn.cpp`, `logs/m2_1_*.log` |
| `M2.2` | 单层对齐：GQA 全注意力层 + 256 专家 MoE + 共享专家 | `DONE` | `5664301` | 全量 `23/23` `gfx1101` 内核 **`ScratchSize = 0`**（16 waves/SIMD 满驻留）；覆盖 `blk.3/39/40` 短文 $L \le 2051$ 与长文 $L = 2100/2101$ 4-token 均值池化 + 首位置 IMRoPE + `ReLU` Top-512：`indexer_score-{3,39,40}` `rel_L2 = 7.72e-8..1.98e-6`，`indexer_top_k-{3,39,40}` 选块重合率 **`512/512 = 100.00%` (`≥ 99.8%` PASS)**，整层 **`l_last-3/39` `rel_L2 = 2.34e-8..3.00e-4 < 4.0e-4`**；`Tier-512K` 锁页主存+显存环形窗对比全显存 **`rel_L2 = 0.0f` 逐位一致**（并修复 `types.hpp` 主机 `fp16` 次正规数位移）；`GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/qsa_ops.hpp`, `src/hip/qsa_decode.hip`, `tests/{test_single_layer_qsa,test_single_layer}.cpp`, `logs/m2_2_*` |
| `M3.1` | 40 层端到端 Decode 闭环（静态专家热集，32K，无 MTP） | `TODO` | — | — | — |
| `M4.1` | 零同步门铃、一形状一张 HIP Graph 与 `3,398+` 槽自适应热专家缓存 | `TODO` | — | — | — |
| `M5.1` | MTP 65K 提案头 + `min-p` 早停草稿、全词表无损验证与 `gdn_replay` 回退 | `TODO` | — | — | — |
| `M6.1` | 微批 `chunk=1024` `iu8` 专家 WMMA、`BF16` 双轨择优与 PCIe 双缓冲 | `DONE` | `8619fe7` | 全量 `42/42` `gfx1101` 内核 **`ScratchSize = 0`**，`rocprofv3` 硬件计数 **`11,268,707` 条 LDS 指令 `SQ_LDS_BANK_CONFLICT = 0` (`0.00000`)**；稠密 `BF16` 双轨择优峰值 **`62.65–64.08 TFLOPS` (`BF16IO`, 达 `M0.2` 上限 `84.9%`)** / 含 `FP32` 转型端到端 **`50.69–54.28 TFLOPS` (`≥ 49.07 TFLOPS` PASS)**，`HC_Up` 绑定手写 `_bf16_w32` (`36.34T` vs `26.98T`)；`Q8_0S` `iu8` WMMA 7 轮 ABBA 锁定 `64x128x128_w8` 达 **`49.60 TOPS` (`≥ 47.8 TOPS` PASS)**；`72/72` 真值对拍全 PASS（`seq4` `ffn_moe_out` `2.78e-5..6.09e-5`、`ffn_out` `9.51e-5..1.62e-4 < 2.0e-4`）；40 层 `2×96 MiB` `stream_sdma` 双缓冲掩盖 `96.7%` DMA，**MoE 端到端 PCIe 等待占比 `3.10% < 5.0%`**；`GTT=54.42 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/prefill_ops.hpp`, `src/hip/prefill/{wmma_bf16_gemm,wmma_iu8_moe}.hip`, `tests/test_prefill_parity.cpp`, `logs/m6_1_*` |
| `M6.2` | Prefill 分块循环层与 FlashAttention-2 Wave32 长文内核 | `TODO` | — | — | — |
| `M7.1` | 512K 分层、内存前缀缓存 + NVMe 会话水合、OpenAI 服务与现网验收 | `TODO` | — | — | — |
| `M8.1` | 128 GB 内存扩容档、可选 `rk4v4` 4-bit KV、视觉 `mmproj` 与新模型适配 | `TODO` | — | — | — |
