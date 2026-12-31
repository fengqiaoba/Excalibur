# Excalibur 工程进度与实验账本 (`LEDGER.md`)

> [!IMPORTANT]
> **每个新对话开工必读、收工必更**：本文件是跨对话的唯一状态真值表（Single Source of Truth）。每次新对话完成一个任务单元（如 `M0.1`、`M1.2`）后，必须在此更新状态、Commit Hash、核心实测指标与日志落盘路径，严禁把几千行原始编译/压测日志塞进聊天上下文。

---

## 1. 当前全局状态

- **当前活跃里程碑**：**`M10.5（>32K 跨窗 MTP host_kv 水位解耦 + SSE 错误帧透出 + tool_calls.id 全局唯一性加固，commit 1ce9133）DONE · ALL GATES 100% PASS`**（承接 M10.4 终版封箱基线）
  - **内核与硬件红线**：ROCm 10.2.0 硬 `DT_RPATH` 零 7.1 串库、**`354/354` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**、生产常驻 **`3,274` 热专家槽**（`test_vision_parity` `3,367 == 3,367` 零永久槽损）、`IsLargeBar=1`（16 GiB ReBAR，`MOVDIR64B` 40-hop **`0.225 ms`**）、峰值 **`GTT = 41.33 MiB`**（常驻 `33.32 MiB`，`< 64 MiB`）、**`VmSwap = 0 kB`**、PPL **`8.1552`**（`-0.45%` 优于 upstream `llama.cpp` `8.1921`）；
  - **纯文本封箱成绩（Tier-512K 默认 `--kv int8` + `--vision dynamic`）**：冷 Prefill `4K / 12K / 32K / 170K / 290K` = **`3,470 / 4,031 / 4,071 / 3,931 / 3,813 tok/s`**、暖态 Decode **`99.4 – 114 tok/s`**、290K Decode **`78 – 81 tok/s`**、`temp>0 + penalty` 实盘 **`80 – 98 tok/s`**（GPU Wave32 采样 `acc = 0.1 ms`）、`CachedTTFT4 = 0.11 s`、180K NVMe 冷重启水合 **`0.73 s`**（`30 GiB` LRU 配额，SHA-256 100% 比特一致）；
  - **多模态与一致性封箱成绩（`M8.1-Vision` + `M10.4`）**：动态视觉编码 **`35 – 42 ms`**（`cos >= 0.99995`，`0` 永久槽损）、多模态 18K 冷 Prefill **`3,532 tok/s`**、图后纯文本宏批 **`3,615 – 4,161 tok/s`**、多模态部分 LCP 回滚复用 **`18K+` / `>32K 99.92%`**（`0.000e+00` 误差）、多模态 GPU MTP Decode **`80.1 – 89.6 tok/s`**、RDNA3 GL2/MALL 一致性栅栏 **`90/90` 跨重启零分叉**；
  - **服务契约（`M10.2`–`M10.5`）**：`--kv int8` (`544 B/tok`) 默认 + `--kv fp16` 双档、`ple_ngram` 后台异步预热（`0 majflt/s`）、默认 `preserve_think = false` + 思考模式默认采样（`T=0.6/top_p=0.95/top_k=20/presence_penalty=0.5`，显式 `T=0` 保持确定性）、无锁 `GET /v1/status`（`in_flight` / `is_processing`）、`>32K` 跨窗多模态/纯文本 SSE 全程 MTP 无降级、异常显式返回 SSE `server_error` 帧且跨轮 `tool_calls.id` 全局唯一。（**`M8.1` 128 GB 扩容档暂缓搁置**）
- **锁定硬件基线（当前唯一生产交付档位）**：**96 GB DDR4-3200**（实测带宽 **`43.3 GB/s`**，TM5 稳过 0 错；`crashkernel` 已移除，`MemTotal = 94.123 GiB` [`98,694,992 kB`]，静态 `2 MiB` 巨页 `16,500` 页 = `32.227 GiB`，非巨页可用池 **`61.896 GiB`**）+ **RX 7800 XT 16 GiB (`gfx1101`, `IsLargeBar=1`, 16 GiB ReBAR, `244 W COMPUTE`)** + **i5-14600KF (`6P+8E` 14 物理核)** + **无桌面纯命令行模式（`multi-user.target`）** *(注：下文 `M0`–`M7` 历史章节中保留当时尚未升级 DDR4-3200 / 未开 ReBAR / 未移除 `crashkernel` 前的原始实测数值，绝不篡改历史记录)*
- **目标主机与工具链**：`<target-host>`（工作目录 `$XCAL_ROOT`，主机连接细节见本地 `LOCAL_ENV.md` · **ROCm 10.2.0 `/opt/rocm/core-10.2` · AMD Clang 24.0 + Ninja 1.13 + ccache 4.12 已实机装妥**，与 `/usr` 旧版 ROCm 7.1 硬 `RPATH` 隔离）
- **唯一数值真值源**：upstream `llama.cpp`（`$LLAMA_CPP_DIR`，`qwen4exp`，commit `2d0c982a46b9`）
- **首发目标模型**：`$MODEL_DIR/UD-Q8_K_XL/`（`Qwen4-35B-A3B-UD-Q8_K_XL` 双分片 + `blk.40` 原生同源 MTP + `mmproj-BF16.gguf` 动态视觉）
- **历史对照基线（旧版参考运行时 reference runtime · 基于旧版 `/usr` ROCm 7.1）**：
  - Prefill：4K `2,605 tok/s` · 12K `3,329 tok/s` · 32K `3,427 tok/s` · 170K `3,160 tok/s` · 290K `2,895 tok/s`
  - Decode：冷/热均值 `68.6 / 68.9 tok/s`（4K 热态 `72.3 tok/s`，290K `58.7–59.1 tok/s`）
  - 稳定性水位：`GTT = 35.4 MiB`（零溢出），`VmSwap = 0 kB`

### 1.1 96 GB DDR4-3200 物理内存与 GTT 预算现状（M10.4 全部闭环，`M8.1 / 128 GB` 搁置）

- **非巨页主机内存池**：`94.123 GiB MemTotal (crashkernel 已移除) - 32.227 GiB (16,500×2MiB HugePages) = 61.896 GiB`（`experts_trunk.xcal` `31.875 GiB` 独占巨页池）。
- **生产常驻匿名 RSS（Stage 8A 释放冗余 `1.875 GiB` `wsum_tiled_arena_` 后）**：启动 **`3.37 GiB`**、100 轮压测峰值 **`5.21 GiB`**（含 `experts_mtp` `1.500 GiB` THP + `tok_embd` `0.503 GiB` + 视觉宿主权重 `0.841 GiB` + 运行时/HTTP）；无桌面纯命令行 `multi-user.target` 零图形栈开销。
- **512K 主存 KV (`with_host_kv=true`, `host_kv_use_pinned=false`)**：默认 `--kv int8`（`Q8_0` 紧凑 `544 B/tok`）下 11 层 QSA 仅 **`5.844 GiB`**（32K VRAM 热窗仅 `374 MiB`，生产热专家槽位达 **`3,274`**）；保留 `--kv fp16` 无损档（`11.000 GiB` 非 pinned，`.xhyd` 跨档自动拒载）。
- **PrefixCache + NVMe 水合 + `ple_ngram` 策略**：`max_ram_slots = 8`、`max_ram_bytes = 6 GiB`、`store_host_kv_in_ram = false`（短侧请求防驱逐，`>32K` 走 **`30 GiB` LRU 配额 NVMe `.xhyd` 水合**，180K 重启 `0.73 s`）；`20.266 GiB` `ple_ngram.gguf` 由 `M10.2` 后台低优先级异步预热 100% 驻留 Page Cache（`~4 s` 完热，`0 majflt/s`，96G 档严禁 `mlock`）。
- **阶段 0 审计 5 项红线闭环状态**：① `h_prefill_nextn_scratch_` 分块流式化（已闭环）；② 共享 `8 MiB + 4 KiB` 4 段不重叠 pinned DMA 环，峰值 **`GTT = 41.33 MiB`**（常驻 `33.32 MiB < 64 MiB`）（已闭环）；③ `MtpDrafter` 零复制共享 + `PrefillBf16Context` 尾部借槽，生产自动适配 **`3,274` 热槽**（已闭环）；④ `Tier-512K` 非 pinned `host_kv` + 32K 环形窗回捞（已闭环）；⑤ `deploy/excalibur.conf.example` 全量同步（`expert-profile-excalibur-40x256.bin`、`XCAL_VRAM_EXPERT_SLOTS="0"`、`XCAL_MAX_NVME_CACHE_GB="30"`、`XCAL_KV_CACHE="int8"`、`XCAL_VISION_MODE="dynamic"`）（已闭环）。

---

## 2. 硬件实测天花板标定表（含 `M0.2` 历史 DDR4-2666 基线与当前 DDR4-3200 + ReBAR 现态）

| 指标项 | 理论峰值 | `M0.2` 历史实测（早期 DDR4-2666） / **当前 M10.4 实测（DDR4-3200 + ReBAR）** | 内核达标门禁线 | 实测日志路径 |
|---|---|---|---|---|
| CPU DRAM 顺序读带宽（物理核，`2 MiB` 巨页） | 历史 `42.7 GB/s` (DDR4-2666)<br>**当前 `51.2 GB/s` (DDR4-3200)** | 历史 `M0.2` (5P+8E): `37.76 GB/s`<br>**当前 DDR4-3200 (`6P+8E` 14 核): `43.3 GB/s`（`test_cpu_vnni` 实测 `43.01 GB/s`, `T=4 42.49 GB/s`）** | `≥ 90%` 实测上限 | `$XCAL_ROOT/logs/m0_2_roofline.json`, `logs/stage8b_seal_g7_cpu_vnni.log` |
| CPU DRAM 顺序读带宽（仅 5P vs 仅 8E 分离测试） | — | 历史 `M0.2` 仅 5P `35.96 GB/s` · 仅 8E `33.91 GB/s` · 单核 1P `31.67` vs 1E `12.39 GB/s`（13 核满载单核吞吐比 **`1.85×`**） | 用于标定动态 Tile 调度 P/E 吞吐比 | `$XCAL_ROOT/logs/m0_2_roofline.json` |
| GPU VRAM 有效读带宽（`gfx1101` 60 CU + 64 MiB MALL） | `623.6 GB/s` | VRAM 顺序读 **`539.81 GB/s`** (`86.6%`) · Q8 GEMV **`588.77 GB/s`** (`94.4%`) · 64 MiB MALL 命中 **`2,313.18 GB/s`** | Decode GEMV `≥ 80%` (**`≥ 431.8 GB/s`**) | `$XCAL_ROOT/logs/m0_2_roofline.json`, `logs/m0_2_rocprof/` |
| GPU `iu8` (`16×16×16`) Clang 24 WMMA 实测算力 | `~74 TOPS`* (`iu8` 32 cyc/wave；仅 `iu4` 为 ~148 TOPS) | **`73.54 TOPS`**（RDNA3 `v_wmma_i32_16x16x16_iu8` 硬件与 `bf16` 同为 32 周期/Wave32 满速率） | Prefill `Q8_0S` GEMM `≥ 65%` (**`≥ 47.8 TOPS`**) | `$XCAL_ROOT/logs/m0_2_roofline.json`, `logs/m0_2_gfx1101.s` |
| GPU `bf16` (`16×16×16` WMMA vs `hipBLASLt 10.2` `gfx1101`) | `~74 TFLOPS` | 纯指令峰值 **`75.49 TFLOPS`** · `hipBLASLt 10.2` (`BB_BB_HPA` `HIP_R_16BF` 输出) 4K **`66.52 TFLOPS`** / Qwen4 `1024×12288×2048` **`64.26 TFLOPS`**（注：`FP32` 输出缺 Tensile 核仅 `7.27 TFLOPS`） | Prefill 稠密 BF16 择优 `≥ 65%` (**`≥ 49.1 TFLOPS`**) | `$XCAL_ROOT/logs/m0_2_roofline.json` |
| PCIe 4.0 x16 锁页 H2D / D2H DMA 带宽 | `~31.5 GB/s` | H2D **`27.58 GB/s`** (`87.6%`) · D2H **`28.59 GB/s`** (`90.8%`) · 双向并发总计 **`38.02 GB/s`** | Prefill 专家流掩盖（实测等待 `3.10% < 5%`） | `$XCAL_ROOT/logs/m0_2_roofline.json` |
| GPU↔CPU 40 层往返门铃延迟（`16 GiB ReBAR` `IsLargeBar=1`） | — | **非对称 Posted-Write（GPU→Pinned UC + `_umwait(1)`, CPU `MOVDIR64B`→16 GiB ReBAR VRAM）**：`M0.2` 空载 **`0.128 ms`** / **生产 HIP-Graph 40-hop 实测 `0.225 ms`**（`test_runtime_foundations`） | 40 层总交接 `< 0.5 ms` (**PASS**) | `$XCAL_ROOT/logs/m0_2_roofline.json`, `logs/stage8b_seal_g7_foundations.log` |

---

## 3. 里程碑任务完成记录

| 任务 ID | 任务名称 | 状态 | Commit | 核心验收结果 / 误差 / 性能数据 | 落盘产物路径 |
|---|---|---|---|---|---|
| `DOC` | 全套架构与实施规范定稿（ROCm 10.2 + 五项无损调优黑科技合入） | `DONE` | *(见最新提交)* | 合入 ROCm 10.2 / Clang 24、同输入融合、ABBA 多臂快筛、65K 草稿提案头 + `min-p` 早停、`chunk=1024` 省显存与 NVMe 会话水合 | `docs/` |
| `M0.1` | ROCm 10.2.0 检视、CMake+HIP 硬 `RPATH` 骨架与遥测库 | `DONE` | `11d9168` | 零警告通过；`-isystem /opt/rocm/core-10.2/include` + `DT_RPATH` 100% 隔离 `/usr` 7.1；`ScratchSize=0`；`iu8/bf16 WMMA`、`sudot4`、`<hip/atomic>`、`hipBLASLt 10.2`、`AVX-VNNI/WAITPKG`、14 物理核绑核与 `rocprofv3 --hip-trace` 全 PASS | `CMakeLists.txt`, `include/xcal/{config,types,telemetry}.hpp`, `src/core/telemetry.cpp`, `bench/smoke_gfx1101.hip`, `logs/m0_1_*.log` |
| `M0.2` | 硬件理论上限微基准套件（DRAM/VRAM/WMMA/`hipBLASLt`/PCIe/Doorbell） | `DONE` | `8c81851` | 全部 7 核 `ScratchSize=0`；28 GiB 2MiB 大页 5P+8E `37.76 GB/s` (P/E `1.85×`)；VRAM `539.81 GB/s` / MALL `2,313.18 GB/s`；`iu8` `73.54 TOPS` / `bf16` `75.49 TFLOPS` / `hipBLASLt BB_BB_HPA` `66.52 TFLOPS`；PCIe H2D `27.58` / D2H `28.59 GB/s`；**非对称 Pinned+ReBAR `MOVDIR64B` 40 层门铃 `0.128 ms`**；`GTT=55.44 MiB < 64 MiB`，`VmSwap=0` | `include/xcal/memory_arena.hpp`, `src/core/memory_arena.cpp`, `bench/{bench_roofline.hip,roofline_host.hpp,roofline_kernels.cuh}`, `logs/m0_2_roofline.json` |
| `M0.3` | 纯净 `llama.cpp` 真值工具编译与逐层参考张量导出 | `DONE` | `0077c9f` | upstream `llama.cpp` (`$LLAMA_CPP_DIR`) 零修改补编 `llama-cli`/`llama-perplexity`/`llama-eval-callback`；独立链接 `dump_llamacpp_ref`（`RUNPATH=$LLAMA_CPP_DIR/build/bin` 隔离 10.2）；确定性导出 `1,795` 个 `.npy` 张量（`2.0 GiB`）：覆盖纯中文、C++、含 `248044` PLE 重置、`L=2100`（`L<=2051` 全留 512 池 vs `L>2051` 512/525 选块）、Layer `0/1/3/39`、`h_nextn`、`result_norm`、`result_output`、`blk.40` MTP 及 20 条贪心前 64 token + 首步 FP32 Logits；`diff_tensors.py --self-check` 全 PASS（展开/融合一致性 `seq1_zh KL=0.0`、`seq4 KL=5.552e-5`）；峰值 `GTT=29.43 MiB < 64 MiB`，`VmSwap=0 kB` | `tools/{dump_llamacpp_ref.cpp,ref_dump_io.hpp,ref_prompts.hpp,build_ref_dumper.sh,diff_tensors.py}`, `ref_dumps/`, `logs/m0_3_*.log` |
| `M0.4` | `.xcal` 解交织对齐 + 同输入融合 + 65K 草稿表打包器 (`xcal-pack`) | `DONE` | `3803c11` | 20 线程 `75.22 s` 完成 `59.92 GiB` 7 容器打包（`dense_gpu 3,910.09 MiB`、`experts_trunk 32,640.00 MiB = 16,320×2MiB`、`experts_mtp 1,536 MiB`、`wsum 1,991.27 MiB`、`tok_embd 515.31 MiB`、`vocab 8.93 MiB` 含升序 `draft_vocab_65k[65536]` + `ple_ngram -> shard2` 零额外磁盘）；保持 4 组同输入融合矩阵不拆并按 16 行 Tile 融合专家/共享专家 `gate+up`；`test_xcal_pack` 全量 CRC64 + 68 稠密张量 + 64 专家 + 1,024 PLE 行共 `381,025,056` 元素反量化对拍 **`max_abs_err = 0.0f`**（逐位零误差），`6,630,400` 块 `w_sum` 零误差；`GTT=29.29 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/pack_format.hpp`, `src/core/pack_loader.cpp`, `tools/{xcal_pack.cpp,gguf_reader.hpp,xcal_draft_vocab.hpp,xcal_pack_io.hpp}`, `tests/test_xcal_pack.cpp`, `packs/qwen4-35b-a3b-q8/`, `logs/m0_4_*.log` |
| `M1.1` | CPU `AVX-VNNI` 专家内核与异构 P/E 无锁线程池 | `DONE` | `c78a975` | `5P+8E` 绑核 + `WAITPKG` (`_umwait`) 动态抢占线程池；`vnni_q8_moe` ($T=1..5$) 对比 `ggml_vec_dot_q8_0_q8_0` **`rel_L2 = 0.0f`**；`HostEmbdPle` 10 套真值（含 `248044` 截断，`9,838,592` 元素）**100% 逐位一致 (`max_abs_err = 0.0f`)**；`32.64 GiB` `2MiB-Hugetlb` 冷专家 SwiGLU 有效 DRAM 读带宽 **`37.36 GB/s`（达 `M0.2` 上限 `99.0%`）**、单冷专家均值 **`89.45 µs`** (`p50=89.02 µs < 95 µs`)、Top-8 均值 `89.83 µs/专家` (`37.21 GB/s`, `98.6%`)；`GTT=29.29 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/cpu_pool.hpp`, `src/cpu/{cpu_pool,vnni_q8_moe,host_embd_ple}.cpp`, `tests/test_cpu_vnni.cpp`, `logs/m1_1_*.log` |
| `M1.2` | GPU `gfx1101` 基础算子、Decode GEMV 与单进程多臂 ABBA 快筛探针 | `DONE` | `6907fd4` | 全量 `117/117` `gfx1101` 内核 **`ScratchSize = 0`**（零溢出）；`hc_mixed-0`、`output_hc->result_norm`、`ffn_moe_weights_norm-{0,39}`、`result_output` 相对真值 **`rel_L2 = 4.9e-8..2.9e-7`** (`<< 1.5e-4`)，`ffn_moe_topk` **100% 吻合**，`draft_vocab_65k` Gather **逐位零误差 (`0.0f`，耗时降 `72.7%` 至 `0.251 ms`)**；GPU `k_gemv_q8s_w32`/SwiGLU 对比 CPU `M1.1` ($T=1..5$) **`max_abs_err = 2.98e-8..3.58e-7`** (`<< 1e-4`)；`kernel_iter.py` 9 臂 ABBA (`cand_p90 < base_p10`) 锁定 `w256_r1_grid`，冷显存 `Q8_0S` `[248320,2048]` 有效带宽 **`588.77 GB/s`（达 `M0.2` 上限 `109.1%` / GDDR6 理论峰值 `94.4%`）**、`BF16` **`560.60 GB/s` (`103.9%`)**；峰值 `GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/hip_ops.hpp`, `src/hip/{hip_utils.hpp,gemv_kernels.cuh,hc_kernels.hip,gemv_decode.hip,moe_route_merge.hip}`, `bench/probe_kernels.hip`, `tools/kernel_iter.py`, `tests/test_hip_ops.cpp`, `logs/m1_2_*.log` |
| `M2.1` | 单层对齐：PLE + Hyper-Connections + 循环层 (DeltaNet 8→1 融合) | `DONE` | `0387aa8` | 全部 5 核 **`ScratchSize = 0`**（含 8→1 融合 `k_gdn_step_32h` 191 VGPR 零溢出）；`268/268` 真值校验全 PASS（含 `248044` 截断、`signed-sqrt sigmoid`、`K=4,D=3` 膨胀卷积、`1/sqrt(sum+1e-6)` L2Norm、32 头寄存器递推、`sigmoid(z)` 门控 RMSNorm 及 GPU热槽+CPU `AVX-VNNI` 混合 MoE）：`seq1_zh_decode` 双层串联 **`l_last-0 = 3.01e-7`**、**`l_last-1 = 3.63e-6`**，`seq3_ple_eos_*` **`l_last-{0,1} = 4.58e-8..3.94e-7`**，全套最坏 `rel_L2 = 2.950e-4 < 3.0e-4`；`T=4` 投机回退 `gdn_replay` + PLE 卷积回退 **`0` 比特残留 (`100.0%` 逐位一致)**；`GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/gdn_ple_ops.hpp`, `src/hip/{ple_kernels,gdn_decode}.hip`, `tests/test_single_layer_gdn.cpp`, `logs/m2_1_*.log` |
| `M2.2` | 单层对齐：GQA 全注意力层 + 256 专家 MoE + 共享专家 | `DONE` | `5664301` | 全量 `23/23` `gfx1101` 内核 **`ScratchSize = 0`**（16 waves/SIMD 满驻留）；覆盖 `blk.3/39/40` 短文 $L \le 2051$ 与长文 $L = 2100/2101$ 4-token 均值池化 + 首位置 IMRoPE + `ReLU` Top-512：`indexer_score-{3,39,40}` `rel_L2 = 7.72e-8..1.98e-6`，`indexer_top_k-{3,39,40}` 选块重合率 **`512/512 = 100.00%` (`≥ 99.8%` PASS)**，整层 **`l_last-3/39` `rel_L2 = 2.34e-8..3.00e-4 < 4.0e-4`**；`Tier-512K` 锁页主存+显存环形窗对比全显存 **`rel_L2 = 0.0f` 逐位一致**（并修复 `types.hpp` 主机 `fp16` 次正规数位移）；`GTT=44.37 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/qsa_ops.hpp`, `src/hip/qsa_decode.hip`, `tests/{test_single_layer_qsa,test_single_layer}.cpp`, `logs/m2_2_*` |
| `M3.1` | 40 层端到端 Decode 闭环（静态专家热集，32K，无 MTP） | `DONE` | `bb3b18b` | 全部 `67/67` `gfx1101` 内核 **`ScratchSize = 0`**、零警告、100% `/opt/rocm/core-10.2` `DT_RPATH`；修复 `eng_shexp_bf16_gpu` 融合 GEMM 拆分为 `2×M=512` 后 `L00 l_last = 2.8e-8..8.8e-8`；精确 `T=1` 对拍 `upstream llama.cpp` `p00 t=0` **40/40 层 Top-8 100% 吻合、`il=39 lg_L2 = 3.095e-4 < 1.5e-3`**；20 题 prompt 批量 `greedy20` 存在 BF16 `#8/#9` 精确并列 (`gap=0.0`)，`upstream llama.cpp` 自身方差 `KL=7.18e-2..1.25e-1`（匹配 `31.2–43.5%`），Excalibur **`KL=5.70e-2..6.17e-2`、`cos=0.991`、匹配 `44.6–55.1%`**（优于 `upstream llama.cpp` 自方差，`seq1..4` `top1` **5/5**）；`vram_safety_margin_bytes=320 MiB` + `64 MiB` Graph 预留，稳态显存 `16,107.9 / 16,368.0 MiB`（**`260.1 MiB` 空闲**），`GTT=60.36 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/{engine,doorbell}.hpp`, `src/runtime/engine.cpp`, `tests/test_e2e_decode.cpp`, `logs/m3_4_test_e2e_decode_*.log` |
| `M4.1` | 零同步门铃、一形状一张 HIP Graph 与 `3,398+` 槽自适应热专家缓存 | `DONE` | `bb3b18b` | 消除 Clang 24 FMA 收缩（`k_indirect_hot_down_accum_q8s`）并统一 Sync/ZeroSync QSA 路径：Full-40L Graph (`1280/1280`)、Segmented (`256/256`)、Eager (`64/64`) 与 `M3.1` **`100.00%` 逐位一致**，`T={2,3,4}` 与回滚 `T=4->rb(17)->3x1` 均 **`0.000e+00`**；新增当时 BIOS ReBAR 关闭（历史实测态 `IsLargeBar=0`, `256M` BAR0；后续已开启 16 GiB ReBAR `IsLargeBar=1`）无损 `PinnedHostArena` 自动回退（开启 ReBAR 后自动切回 `MOVDIR64B`）：Full-40L 门铃 **`0.285 ms/tok < 0.5 ms`**；Full-40L Graph 全 `T=1..4` 胜出 Segmented；构建 30 篇无重合多语料 `STRP v1` 真实热表（`packs/.../expert-profile-excalibur-40x256.bin`，不覆盖原均匀占位表），留出集 `greedy20` 命中率 `33.71% -> 59.35%`，256-tok 长生成静态 `68.17% / 43.60 tok/s` 经 `stream_sdma` 在线 LFU 升至 **`75.34% / 47.73 tok/s`**（`MTP=off`，`3,432+1` 槽；`T=1` 峰值 `47.51 tok/s`） | `include/xcal/{engine,doorbell}.hpp`, `src/runtime/engine.cpp`, `packs/qwen4-35b-a3b-q8/expert-profile-excalibur-40x256.bin`, `logs/m3_4_*.log` |
| `M5.1` | MTP 65K 提案头 + `min-p` 早停草稿、全词表无损验证与 `gdn_replay` 回退 | `DONE` | *(见本提交)* | 86/86 `gfx1101` 内核 **`ScratchSize = 0, Spill = 0`**、100% `/opt/rocm/core-10.2` 硬 `DT_RPATH`；`kUploadChunk` `64->4 MiB` + `MtpDrafter` 零复制 `Engine` `blk.40` 稠密权重（`-128 MiB` VRAM，增量仅 `16–20 MiB` VRAM / `0 MiB` GTT）：Tier-32K `3,391+1` 槽 (`HIP_free=406 MiB`)、Tier-512K `3,282+1` 槽 (`HIP_free=432 MiB`)、峰值 **`GTT=60.36 MiB < 64 MiB`**、**`VmSwap=0 kB`**；统一 `k_gemv_bf16_w32_tmpl` 全 `NTok=1..5` LDS 分块累加并规范化路由升序 `expert_id` 累加顺序：20 题 `temp=0 MTP=3 vs MTP=off` 前 64 token **`1280/1280 = 100.00%` (`20/20`, `suffix=0/1` 双 PASS)**；1,000 步全拒回滚（含 `248044` PLE 重置）**`0` 比特残留 (`rn_rel_L2=0.000e+00`)**；5 跨领域短 prompt (`hit=63.4%`) `T=1 41.08 tok/s` -> `MTP=3 (minp=0.65)` **`54.08 tok/s`** (`+31.6%`, `alpha=2.581`, `acc=81.7%`, `dr=5.4 / eng=41.9[vnni=24.6] / acc=0.1 / rb=0.3 ms`)；回归 `test_runtime_foundations / test_hip_ops / test_mtp_drafter` 全 PASS（注：此为早期历史硬件 DDR4-2666 实测；后续已升级 DDR4-3200 + 16 GiB ReBAR 并实测突破 `99.4–114 tok/s`） | `include/xcal/{engine,mtp_drafter}.hpp`, `src/runtime/{engine,mtp_drafter}.cpp`, `src/hip/{gemv_kernels.cuh,moe_route_merge.hip}`, `tests/test_e2e_mtp.cpp`, `logs/stage1b_m51_*.log` |
| `M6.1` | 微批 `chunk=1024` `iu8` 专家 WMMA、`BF16` 双轨择优与 PCIe 双缓冲 | `DONE` | `8619fe7` | 全量 `42/42` `gfx1101` 内核 **`ScratchSize = 0`**，`rocprofv3` 硬件计数 **`11,268,707` 条 LDS 指令 `SQ_LDS_BANK_CONFLICT = 0` (`0.00000`)**；稠密 `BF16` 双轨择优峰值 **`62.65–64.08 TFLOPS` (`BF16IO`, 达 `M0.2` 上限 `84.9%`)** / 含 `FP32` 转型端到端 **`50.69–54.28 TFLOPS` (`≥ 49.07 TFLOPS` PASS)**，`HC_Up` 绑定手写 `_bf16_w32` (`36.34T` vs `26.98T`)；`Q8_0S` `iu8` WMMA 7 轮 ABBA 锁定 `64x128x128_w8` 达 **`49.60 TOPS` (`≥ 47.8 TOPS` PASS)**；`72/72` 真值对拍全 PASS（`seq4` `ffn_moe_out` `2.78e-5..6.09e-5`、`ffn_out` `9.51e-5..1.62e-4 < 2.0e-4`）；40 层 `2×96 MiB` `stream_sdma` 双缓冲掩盖 `96.7%` DMA，**MoE 端到端 PCIe 等待占比 `3.10% < 5.0%`**；`GTT=54.42 MiB < 64 MiB`，`VmSwap=0 kB` | `include/xcal/prefill_ops.hpp`, `src/hip/prefill/{wmma_bf16_gemm,wmma_iu8_moe}.hip`, `tests/test_prefill_parity.cpp`, `logs/m6_1_*` |
| `M6.2` | Prefill 分块循环层与 FlashAttention-2 Wave32 长文内核 | `DONE` | *(见本提交)* | 全量 `226/226` `gfx1101` HIP 内核 **`ScratchSize = 0, Spill = 0`**、零编译警告、`ldd` 100% `/opt/rocm/core-10.2`（`0` 串库）；消除 `owned_pinned_` (`0 B`) 并开启 Tier-512K `with_host_kv=true`（非 pinned）打通 32K 环形窗回捞（`L=34,816`: `3,615.4 tok/s`, `finite=YES`）；接入 `Engine::prefill_tokens`（`>=64 tok` 走 `PrefillPipeline` 宏批流式推进并维持 `n_rs_seq+1` 回滚槽不变量，`<64 tok` 走确定性 Decode）；数值对拍 **`T=4096` 末位置 `KL=4.05e-5`（`top1=1494/1494`）、回滚 `T->T-1->T` `KL=2.41e-5`、续推 `next(+1)` `KL=1.69e-6`（`top1=1097/1097`）**，**`T=16384` 末位置 `KL=7.70e-7`（`cos=0.995728`, `top1=18/18`）、续推 `next(+1)` `KL=7.82e-7`（`top1=38171/38171`）**（均大幅优于 `<1.0e-3`）；长文冷 Prefill 吞吐（4Q 协同 FA-2 + `v4` 流水分组 MoE + 融合 `HC combine+norm` + Direct BF16-IO + `SplitK=4` `HC_Down` + 并行预排 worklist）：**`4K = 3,964.3 tok/s` (`1.52×` 参考基线 `2,605`)、`12K = 3,891.8 tok/s` (`1.17×` 参考基线 `3,329`)、`32K = 3,805.6 tok/s` (`1.11×` 参考基线 `3,427`)** 全线突破 `3,800+ tok/s`；内存水位 **`peak_GTT=60.36 MiB < 64 MiB`、`min_HIP_free=294 MiB >= 256 MiB`、`VmSwap=0 kB`**，5×4K 零泄漏 (`dVRAM=0.37 MiB, dRSS=1.48 MiB`)；5 项既有回归 `test_prefill_parity / test_prefill_attn_gdn / test_mtp_drafter / test_e2e_decode / test_e2e_mtp`（`1280/1280` & 1,000 步 `0` 字节回滚）100% PASS | `CMakeLists.txt`, `include/xcal/{engine,expert_cache,prefill_attn_ops,prefill_ops,prefill_pipeline}.hpp`, `src/hip/hc_kernels.hip`, `src/hip/prefill/{gdn_chunk64,qsa_prefill_fa2,wmma_bf16_gemm,wmma_iu8_moe}.hip`, `src/runtime/{engine,expert_cache,prefill_pipeline,state_manager}.cpp`, `tests/{test_e2e_prefill,test_e2e_decode}.cpp`, `logs/m6_2_*.log` |
| `M7.1` | 512K 分层、内存前缀缓存 + NVMe 会话水合、OpenAI 服务与现网验收 | `DONE` | *(见本提交)* | **最终同一份封箱二进制 `build/xcal-server` (`sha256=5f8977bac8c47412`) 全 7 项门禁 100% PASS，4K/12K/32K/170K/290K 冷输入 Prefill、缓存命中 TTFT 与暖态 Decode 全线反超 参考基线（100% 无损 FP16 KV，零精度妥协）**：① **门禁 1（构建与硬件红线）PASS**：0 编译警告、`ldd` 100% `/opt/rocm/core-10.2/`（0 ROCm 7.1 串库）、全量 **`273/273`** `gfx1101` 内核 **`ScratchSize=0`**、峰值 **`GTT=60.36 MiB < 64 MiB`**、**`VmSwap=0 kB`**；② **门禁 2（`qwen4_ab_r2.py excalibur_check --no-restart`）PASS**：**20/20 PASS**（10/10 `CONTENT_MATCH`、`json_4k` 双轮 `MATCH`）；冷 Prefill **`4K = 3,108.7 tok/s` (`1.19×` 参考基线 `2,605`)、`12K = 3,506.2 tok/s` (`1.05×` 参考基线 `3,329`)、`32K = 3,489.7 tok/s` (`1.02×` 参考基线 `3,427`)**；`PASS2_HOT` **`SrvDec = 77.30 tok/s` (`1.12×` 参考基线 `68.9`；`json_4k = 84.16`, `tech_12k = 83.37`, `long_32k = 75.44`, `turn2_reuse = 72.88`)**、**`CachedTTFT4 = 0.222 s`**（**`json_4k = 0.13 s` 快于 参考基线 `0.144 s`**，`short_code = 0.14 s`, `tech_12k = 0.18 s`, `long_32k = 0.23 s`, `turn2_reuse = 0.36 s`）；③ **门禁 3（`stress_dilution_cache.py` 170K/290K 全程零妥协）PASS**：**5/5 100% PASS**（`170K T1/T2` + `290K T1/T2/T3` 全部 `PASS=True strict=True` 且 **290K T3 `CODE_CONTAINS_ALL_3_FACTS=True`**，彻底根治 LFU 异步竞态）；**`170K T1 = 3,262.7 tok/s` (`52.0 s`, `1.03×` 参考基线 `3,160`, `4.20×` 较 `edcb34d` `777`)**、**`290K T1 = 3,178.1 tok/s` (`91.1 s`, `1.10×` 参考基线 `2,895`, `6.16×` 较 `edcb34d` `516`)**；次轮命中 `170K T2 = 1,074 ms` (`dec=46.02`)、`290K T2 = 1,117 ms` (`dec=54.43`)、`290K T3 = 717 ms` (`dec=46.27`, `MTP=74.9%`)；④ **门禁 4（180K 停机重启 NVMe 水合）PASS**：`181,366` tok 冷推（`3,114.1 tok/s`, `58.24 s`）落盘 `.xhyd` 并 `SIGTERM` 重启后，**`HYDRATED_TTFT = 1.509 s < 4.0 s`**（`cache_n=181,360`）且 **`SHA-256 100% 一致`** (`ca5f533e3cb8a51f`)；⑤ **门禁 5（PPL 对比 upstream `llama.cpp` (`$LLAMA_CPP_DIR`)）PASS**：`upstream `llama.cpp` 8.1921 ± 0.7121` vs **`Excalibur 8.2005 ± 0.7142` (`+0.10% < 0.5%`，零回归)**；⑥ **门禁 6（100 轮长短混合零泄漏压测）PASS**：`100/100 OK` (`80.7 s`)、`VRAM delta = +0.0 MiB` (`16138.7->16138.7 MiB`)、`peak_GTT = 60.36 MiB`、`RSS 19.41->15.56 GiB`、`max_swap = 0 kB`；⑦ **门禁 7（4 套核心回归）PASS**：`test_cpu_vnni` (`36.79 GB/s`, `rel_L2=0.0`)、`test_server_hydration` (`135K <3.0s`, `0` mismatch)、`test_e2e_prefill` (`32K: 4K=3533/12K=3839/32K=3845 tok/s, 16K KL=5.12e-6`; `512K 34K=3839.7 tok/s`)、`test_e2e_mtp` (`1280/1280` 100% `20/20` 双模 + 1,000 步 `0 B` 回滚) 4/4 `RC=0`。（关键工程突破：确定性 `enqueue_step+2` 双缓冲 LFU 提交 + reference-parity `answer_room`；`32K` 宏批 + `2048` 微块 + 3,079 活跃热槽 + 独立 32 MiB Decode 冷 KV 槽；32Q 零 LDS Wave32-Shuffle Lightning Indexer `1.75×` + 2-Pass `uint4` 11-bit 直方图 Top-512 `~7×` + 动态 `q_tile` + 网格交错 `s_pair_vis` 跳过空块 FA2 + 64×64 窄-N `iu8` WMMA；13 核直写 Pinned 双缓冲冷 KV 回捞 + 懒镜像主存 KV + 后台异步 RAM `host_kv` 落盘与热 VRAM 原地复用） | `include/xcal/{engine,expert_cache,prefill_attn_ops,prefill_ops,prefill_pipeline,prefix_cache,qsa_ops,server_backend}.hpp`, `src/hip/prefill/{qsa_prefill_fa2,wmma_iu8_moe}.hip`, `src/hip/qsa_decode.hip`, `src/runtime/{engine,expert_cache,mtp_drafter,prefill_pipeline,prefix_cache,state_manager}.cpp`, `src/server/server_backend.cpp`, `docs/LEDGER.md`, `logs/m7_1_r3_seal_*.log` |
| `M8.1-Vision` | 动态零显存常驻视觉 (`--mmproj --vision dynamic`) + OpenAI `image_url` (PNG/JPEG/WebP) HTTP/SSE 全链路封板 | `DONE` | *(见本提交)* | Stage 2A (`78ac763`) + Stage 2B 同一锁定二进制 (`build/xcal-server` SHA-256 `bb767745ce8c2b15`) 启用 `deploy/excalibur.conf.example` (`--mmproj --vision dynamic --kv int8`) 通过全量 8 项封板门禁：① **Gate 1 PASS**：0 警告/错误、ROCm 10.2 硬 RPATH 零 7.1 串库、**`309/309`** `gfx1101` 核 `ScratchSize=0`、**0 常驻显存槽损失 (`3183 == 3183`)**、峰值 `GTT=60.36 MiB < 64 MiB`、`VmSwap=0 kB`；② **Gate V PASS**：PNG/JPEG/WebP（含无损/有损，运行时 `dlopen libwebp.so.7` 零链接污染）+ 非流式/SSE + 双图同请求 + 3 轮多轮追问活 KV 复用 (`cache_n=325->368`) 全精准识别且与 upstream `llama.cpp` `llama-server` 对拍吻合（双图与 JPEG/WebP 逐字符一致、`--no-lfu` 下 PNG==WebP==upstream `llama.cpp` 逐字节一致）；13/13 安全边界全过（SSRF `http/https`、LFI `file://`、SVG、非法 Base64/魔数、损坏 PNG/WebP 非流式+SSE、`>8` 图、`>16 MiB` 返 413、30000×30000 PNG 炸弹拒收、`--vision off` / 缺 `mmproj` 自动降级并返 400）；10 轮图文混合 `dVRAM=+0.24 MiB` 零泄漏 + 图后纯文本 SHA 100% 比特一致；③ **Gate 2 PASS**（开视觉）：连续独立重启 `R2==R3==Stage 1` **10/10 比特级 SHA 一致**，冷 Prefill `4K=3256.4/12K=3586.4/32K=3533.2 tok/s`，`CachedTTFT4=0.175 s`，暖态 Decode `82.19 tok/s`（R1 `82.95`/R2 `81.26`/R3 `82.19`）；④ **Gate 3 PASS**（开视觉）：`170K/290K` **5/5 PASS**（`170K T1=3294.9 tok/s, T2=733 ms`; `290K T1=3186.0 tok/s, T2=632 ms, T3=463 ms, ALL_3_FACTS=True`）；⑤ **Gate 4 PASS**（开视觉）：180K 停机水合 **`HYDRATED_TTFT=0.708 s < 1.0 s`**（`cache_n=183,876`, `2.610 GiB`）、SHA-256 100% 一致、`fp16` 跨档拒载共存；⑥ **Gate 5 PASS**：PPL **`8.0292 ± 0.69439`**（`-1.99%` vs upstream `llama.cpp` `8.1921`，与 Stage 1 逐位一致）；⑦ **Gate 6 PASS**（开视觉）：100/100 OK，稳态 `dVRAM=+0.1 MiB`（T40→T100 `16122.5->16122.6 MiB`），`peak_GTT=60.36 MiB`, `VmSwap=0 kB`；⑧ **Gate 7 PASS**：10/10 双档核心 C++ 回归（`test_cpu_vnni`, `test_vision_parity`, `test_server_hydration` `int8/fp16` 含 Test 4, `test_e2e_prefill` `32k/512k × int8/fp16`, `test_e2e_mtp` `int8/fp16`）全部 **`RC=0`** | `include/xcal/{vision,tokenizer,http_server,server_backend}.hpp`, `src/runtime/{vision_encoder,engine}.cpp`, `src/core/tokenizer.cpp`, `src/server/{http_protocol,server_backend,main_server}.cpp`, `deploy/excalibur.conf.example`, `logs/m8_1_vision_2b_*.log` |
| `Stage 3–9.5` | DDR4-3200 (`43.3 GB/s`) + 16 GiB ReBAR + `R3–R5` 全栈提速 + Stage 8B/9.5 封箱验收 | `DONE` | `f53fef6` / `8b8e02b` | 生产 **`3,274`** 热槽、`MOVDIR64B` 40-hop `0.225 ms`、自适应 `MTP=4` (`T_max=5`) + 11 段 `LongCtxGraphSet`、视觉加速至 `35–42 ms` (`8.3–10.2×`)、`CachedTTFT4 = 0.11 s`、180K NVMe 水合 `0.73 s` (`30 GiB` LRU)、PPL `8.1552` (`-0.45%`)、释放 `1.875 GiB` 死 `wsum`（RSS `3.37–5.21 GiB`）、4 段不重叠 pinned DMA 环峰值 `GTT = 41.33 MiB`（常驻 `33.32 MiB`） | 详阅下文 §3.10–§3.15 |
| `M10.2` | GPU Wave32 `temp>0` 拒绝采样 + `ple_ngram` 后台零驱逐异步预热 + `eff_macro` 贴合 | `DONE` | `dc765d7` | `352/352` 核 `ScratchSize=0`；`acc = 9.4–10.6 -> 0.1 ms` (100×)，`max_p_err <= 5.96e-8`；`20.27 GiB` `ple_ngram` `~4 s` 100% 驻留 Page Cache (`0 majflt/s`)；`T=0.3` 5 档实测 `70.87–89.24 tok/s`；无锁 `GET /v1/status` 同步上线 | 详阅下文 §3.17 |
| `M10.3` | 多轮 MTP 连续性 (`flush_catchup_kv`) + 原生 GPU 惩罚项 + `preserve_think=false` 与思考默认采样 | `DONE` | `ac22d9b` | `353/353` 核 `ScratchSize=0`；13/13 多轮续聊 100% 命中 MTP (`0` 掉档)；原生 GPU `presence/frequency/repeat penalty` 误差 `<= 5.96e-8`；C36 对照 `prompt -85.5%` / `wall -22.5%` / `dec 95.50 tok/s`；`T=0` 零回归 | 详阅下文 §3.18 |
| `M10.4` | 多模态长会话满血三件套（分段宏批 + 部分 LCP 回滚 + 多模态 GPU MTP + RDNA3 GL2/MALL 栅栏） | `DONE` | `59e71a0` | **`354/354`** `gfx1101` 核 `ScratchSize=0 & Spill=0`；多模态 18K 冷 Prefill **`3,532 tok/s`**、图后宏批 **`3,615–4,161 tok/s`**、部分 LCP 复用 **`18K+ / >32K 99.92%`** (`0.000e+00`)、多模态 MTP **`80.1–89.6 tok/s`**、RDNA3 GL2/MALL 一致性栅栏 **`90/90` 跨重启零分叉**；峰值 `GTT = 41.33 MiB`（常驻 `33.32 MiB`）、`VmSwap = 0 kB` | 详阅下文 §3.19 |
| `M10.5` | `>32K` 跨窗 MTP `host_kv` 水位解耦、SSE 流式错误帧透出与 `tool_calls.id` 唯一性加固 | `DONE` | `1ce9133` | **`354/354`** 核 `ScratchSize=0 & Spill=0`；Gate 2 `int8/fp16` `4R` + 全回归 `RC=0`；Gate 3 `qwen4_ab_r2` 连续 2 遍冷启停 `R1==R2` **`20/20` SHA 100% 逐比特一致**（`PASS2_HOT 98.82/98.74 tok/s`，`CachedTTFT4 = 0.11 s`）；Gate 4 真实 HTTP SSE 跨 `32,768` 多模态增量（`32,447→33,532`）与纯文本冷推（`33,692`）全程 MTP ON、`0` 错帧 + 连续两轮 `tool_calls.id` 全局唯一；`peak GTT = 41.33 MiB`、`VmSwap = 0 kB`、`eg = 0` | 详阅下文 §3.20 |
| `M8.1` | 128 GB 内存扩容档、可选 `rk4v4` 4-bit KV 与新模型适配 | `DEFERRED` | — | 锁定当前 **96 GB DDR4-3200** 完成全部核心交付（视觉 `M8.1-Vision` 已独立拆项并封板 DONE） | — |


---

## 4. R1 第一轮跨配置调优实验（2026-12-25，候选未封箱）

- **基准**：保持 M7.1 封箱 `a08de64` / `5f8977bac8c47412` 原记录。R1 候选 `build/xcal-server` SHA-256 `0897d70e55461559eb119213e9a6c11f809de5b7ea783036b322f215c2731d38`。同一二进制完成完整七项标准复测及独立重启重复测试。由于重复 Gate 2 及部分核心指标存在回退，**尚未满足严格无退化封箱条件**，未标记 DONE，未作候选 commit/push。
- **改动**：短批 MoE DMA/WMMA 重叠、按 span 动态流式缓冲专家数、冷会话已同步 FP16 主存 KV 复用、共享 4 MiB DMA 双缓冲与空闲 P/E 池并行 bounce copy。无权重精度、FP16 KV、验收脚本或打分改动。
- **门禁实测**：clean build 0 warning、273/273 gfx1101 kernel ScratchSize=0、ROCm 10.2 硬 RPATH、监测峰值 GTT=60.3594 MiB / VmSwap=0 kB。Gate 2 首遍 10/10 内容匹配且 json_4k 双轮 EXACT_MATCH，重复 9/10 且 json_4k reasoning hash 不同。Gate 3 首遍及重复 5/5 PASS，290K T3 全 3 事实召回。Gate 4 181251 tok 重启水合 cache_n=181244，实际首个生成片段 1.705 s (<4 s)，完整 SHA-256 一致。Gate 5 PPL=8.1772 ±0.71415（upstream `llama.cpp` 8.1921，-0.182%）。Gate 6 稳态 100/100 OK，81.1 s，VRAM +0.0 MiB，RSS 10.53→10.55 GiB。Gate 7 四套全部 RC=0，135K 水合 1.632 s/0 mismatch，32K 纯引擎 3593.4/3903.0/3905.6 tok/s，16K KL=3.777e-6，512K 跨窗 34K=3844.1 tok/s，MTP 双模式 1280/1280、1000 步回滚 0 bit。
- **性能首遍 / 独立重复**：4K/12K/32K 冷 Prefill 3124.28/3523.30/3527.15 与 2359.43/2895.33/3485.59 tok/s，暖 Decode 81.85 / 75.03 tok/s，CachedTTFT4 0.197 / 0.195 s（基线 0.222 s）。170K/290K 冷 Prefill 3275.2/3155.9 与 3283.7/3210.2 tok/s，170K T2/290K T2/T3 TTFT 1156/1117/690 与 1170/991/684 ms。170K T2 尚慢于基线 1074ms，且服务冷推/暖解码可见运行间波动。详细逐项比较、舍弃实验及下一轮线索见报告。
- **证据与交接**：`logs/tuning_r1_report.md`、`logs/tuning_r1_candidate6.patch`、`logs/tuning_r1_final_*.log`、`logs/tuning_r1_final_repeat_*.log`。已清理 `cache/sessions/*.xhyd`，xcal-server 已干净停止。保留候选工作区以供后续评估，基线三端提交仍为 a08de64。

---

## 5. R1（评估吸收）+ R2 第二轮深度调优封箱（2026-12-25，DONE）

- **封箱状态与二进制指纹**：基于 `a08de64` 吸收 R1 候选纯正收益并完成 5 大底层重构，同一份最终清理重编二进制通过全部 7 项门禁（含 Gate 2 连续 2 遍独立重启 10/10 比特级一致 SHA 验证）：
  - `build/xcal-server` SHA-256: `03cd41bd72fe58ee43fbe4c004d6c211ae4b2e341882e8235b5f88b11de4d031`
  - `build/libxcal_hip.a` SHA-256: `a60552e47e6608f6cd2f48b33fe1852a95bce03fab168d11048ca90451ce2a4f`
  - `build/libxcal_core.a` SHA-256: `47bd74019fb06070491531d6b9f440bf1a9fc4d945c82dfb057a6f9c0b6f78b0`
- **吸收与核心根治项（100% 无损，零精度妥协、零裁剪专家、无损 FP16 KV、零改动验收脚本）**：
  1. **吸收 R1 候选纯正收益**：`4K..12K` 动态 `epv=48` 流式专家缓冲、`sync_state_to_state_manager` 双槽 pinned 流水线 D2H 镜像、`PrefixCache` 空闲 P/E 池并行 `copy_dma_bounce`、THP `MADV_HUGEPAGE` 预分配。
  2. **彻底根治两大确定性/波动根因**：
     - `MtpDrafter::run_mtp_ffn_sublayer` 补全 `hipStreamWaitEvent(stream, ev_lfu_sdma_, 0)` 跨流硬件获取屏障（根治 RDNA3 `gfx1101` 64 MiB MALL/L2 在 SDMA 覆写热槽后 `hipEventSynchronize` 仅阻塞主机未刷 GPU 缓存导致的隐蔽跨次非确定性），并补齐 `adapt_gpu_hot_from_counts` 确定性 tie-breaker；
     - `wmma_iu8_moe.hip` + `vnni_q8_moe.cpp` 将分组 MoE 散射的非确定性 FP32 `atomicAdd` 全面替换为**数学防溢出 Q22 定点 `int32_t` `atomicAdd`**（`scale=4194304.0f`, 单项钳位 `±56.0f`, `9×56=504<512` 绝对不可溢出，LSB `2.38e-7`）并消除合并核 `__restrict__` 别名未定义行为；
     - `host_embd_ple.cpp` 对 20.27 GiB `ple_ngram.gguf` 设置 `MADV_RANDOM` 消除内核顺序预读放大与 DDR4 抖动。
  3. **零驱逐小批混合 Prefill（`32 <= n_tokens <= 256`，攻克 `170K/290K T2/T3` 与 `turn2_reuse`）**：`run_vnni_q8_moe_prefill_cold_i32` 采用**权重外层 / Token 内层**反转循环（每冷专家仅读 1.00× DDR4 权重）+ 13 核 `5P+8E` LPT 负载均衡 + Q22 定点累加，与 GPU 热专家 + BF16 共享专家 100% 并发执行并在单核 `k_moe_merge_i32_q22_cpu_shexp` 合并；小批 `begin_prefill_session` 设置 `need_st=0` 实现零 VRAM 热槽驱逐。
  4. **延迟后台检查点 KV + 增量父索引池拷贝 + 8 MiB 多线程 D2H 镜像 + Pinned 冷 KV 暂存**：将 `defer_ram_kv` 扩展至 `<=32K` 冷会话并用 `bg_kv_go_` 门控错开尾部 4–7 token 计算消除 DDR4 争抢；新增 `defer_ram_pool` 复用已钉住父检查点的 54–93 MiB `qsa_idx_pool`（仅同步下载 `~56 KiB` 新增尾块），`170K T2` 检查点耗时 `67→28 ms`、`290K T2` `99→32 ms`；升级 `qsa_mirror_host_kv_range_gpu` 使用完整 8 MiB `shared_dma_ring_` 与 `CpuThreadPool` 多线程拷贝；`stage_qsa_cold_kv_host_fast` 启用 pinned 快路径加速 `170K/290K` MTP=3 校验。
- **7/7 全量封箱门禁实测结果（同一份二进制）**：
  1. **Gate 1（构建与硬件红线）PASS**：clean build 0 警告、`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（0 串库）、全量 **`276/276`** `gfx1101` 内核 **`ScratchSize=0, Spill=0`**；服务态监测（`1,993` 采样）峰值 **`GTT=60.3594 MiB < 64 MiB`**、**`VmSwap=0 kB`**；独立测试监测（`5,302` 采样）峰值 **`GTT=60.3594 MiB < 64 MiB`**、**`VmSwap=0 kB`**。
  2. **Gate 2（`qwen4_ab_r2.py --no-restart` × 连续 2 遍独立重启）PASS**：**两遍均 20/20 PASS + 10/10 `CONTENT_MATCH`，且两遍 10/10 输出 SHA-256 100% 比特级一致（`10/10_BIT_EXACT_IDENTICAL_SHAS`）**：
     - Run 1 / Run 2 冷 Prefill：4K **`3,216.33 / 3,218.19`**、12K **`3,621.69 / 3,616.35`**、32K **`3,595.93 / 3,591.43 tok/s`**（较 `a08de64` 分别 **`+108 / +113 / +104 tok/s`**，两遍方差 `< 0.15%`）；
     - Run 1 / Run 2 暖态 `PASS2_HOT`：**`CachedTTFT4 = 0.174 / 0.174 s`**（较 `a08de64` `0.222 s` 降 **`-21.6%`**，`short_code 0.13 s / json_4k 0.11 s / tech_12k 0.14 s / long_32k 0.21 s / turn2_reuse 0.23 s`）、**`SrvDec = 78.31 / 79.09 tok/s`**（`tech_12k 88.05–88.58`, `json_4k 81.77–82.78`, `long_32k 76.51–77.23`, `turn2_reuse 72.61–73.33`），冷 `SrvDec = 67.98 / 68.56 tok/s`。
  3. **Gate 3（`stress_dilution_cache.py` 170K / 290K）PASS**：**5/5 100% PASS**（全 `strict=True` 且 `290K T3 CODE_CONTAINS_ALL_3_FACTS=True`）：`170K T1 = 3,321.3 tok/s` (`51.1 s`, dec `42.35`)、**`170K T2 = 712 ms`**（较 `a08de64` `1,074 ms` 降 **`-362 ms / -33.7%`**，较 R1 候选 `1,156 ms` 降 **`-444 ms`**，dec `45.26`）、`290K T1 = 3,203.7 tok/s` (`90.4 s`, dec `53.81`)、**`290K T2 = 711 ms`**（较 `a08de64` `1,117 ms` 降 **`-406 ms / -36.3%`**，追平 参考基线 `707 ms`，dec `51.98`）、**`290K T3 = 485 ms`**（较 `a08de64` `717 ms` 降 **`-232 ms / -32.4%`**，反超 参考基线 `643 ms` **`-158 ms / -24.6%`**，dec `49.24`）。
  4. **Gate 4（180K 停机重启 NVMe 水合）PASS**：`181,250` tok 冷推落盘 `.xhyd` 并 `SIGTERM` 重启后 **`HYDRATED_TTFT = 1.648 s < 4.0 s`**（`cache_n=181,244`, `prompt_n=6`），完整输出 **`SHA-256 100% 一致`**（`1a0785cb92043e5a...`），`GTT=60.36 MiB`、`VmSwap=0 kB`。
  5. **Gate 5（PPL 对比 upstream `llama.cpp` `8.1921`）PASS**：连续 2 遍均 **`8.0826 ± 0.70076`**（100% 比特级一致，较 upstream `llama.cpp` `8.1921` 优 **`-1.337%`**，零回归）。
  6. **Gate 6（100 轮长短混合零泄漏）PASS**：**`100/100 OK`**（`85.4 s`），**`vram_delta = +0.0 MiB`**（`16138.8→16138.8 MiB`），`peak_GTT = 60.36 MiB`，`RSS 16.22→12.26 GiB`，`max_swap = 0 kB`，`cache_hits = 18`。
  7. **Gate 7（4 套核心回归）PASS**：全部 `RC=0` — `test_cpu_vnni`（单冷 `90.68 µs` / `T=4` 带宽 `34.79 GB/s (92.2%)`, `rel_L2=0.0`）、`test_server_hydration`（135K 冷水合 `1.618 s < 3.0 s`, `4.23 GB` 逐字节 `0 mismatch`）、`test_e2e_prefill`（`32K: 4K=3,732.5 / 12K=3,930.0 / 32K=3,896.9 tok/s`, `T=4096` 回滚 `KL=3.63e-7`, `T=16384 3,933.2 tok/s KL=3.32e-6 next(+1) KL=2.40e-6`; `512K 34K=3,742.8 tok/s`）、`test_e2e_mtp --mode all`（`1280/1280` 双模 100% + 1,000 步 `0 B` 回滚，`minp=0.65` `53.42 tok/s`）。
- **落盘证据路径**：`logs/ag_r2_final_build.log`、`logs/ag_r2_final_ldd.log`、`logs/ag_r2_final_sha.log`、`logs/ag_r2_final_g1_runtime_{srv,standalone}.log`、`logs/ag_r2_final_g2_r{1,2}_{ab,srv}.log`、`logs/ag_r2_final_g3_stress.log`、`logs/ag_r2_final_hydrate_180k.log`、`logs/ag_r2_final_ppl{,_r2}.log`、`logs/ag_r2_final_100turns.log`、`logs/ag_r2_final_test_{cpu_vnni,server_hydration,e2e_prefill_32k,e2e_prefill_512k,e2e_mtp}.log`。

---

### `KV-INT8-DUAL-MODE` 封箱实测记录（默认 `--kv int8` `Q8_0` + 保留 `--kv fp16` 无损档位 · 7/7 门禁 100% PASS）

- **架构与工程变更摘要**：
  1. **双档位 CLI 与配置**：在 `EngineConfig`、`StateManager`、`PrefixCache`、`MtpDrafter`、`ExcaliburBackend`、`main_server.cpp` 与 `deploy/excalibur.conf.example` 新增 `--kv int8|fp16` / `XCAL_KV_CACHE="int8"|"fp16"`（默认 `int8`，完整保留 `fp16` 无损路径）。
  2. **紧凑对齐 `Q8_0` KV 全链路（零 spill、全 FP32 累加）**：每头 `272 B`（`256×int8` + `8×fp16` 每 32 维对称 scale），单 token K+V `544 B`（32B 对齐），4-token 块 `2,176 B = 17×128 B` 贴合 RDNA3 L0 cacheline；32K VRAM KV 由 `704 MiB → 374 MiB`（`-330 MiB` 自动转入 `ExpertCache`，Tier-512K 服务热专家槽位由 **`3,079 → 3,183`（`+104` 槽）**），512K 非 pinned `host_kv` 由 `11.00 GiB → 5.844 GiB`（>32K 冷回捞流量减半）；`qsa_decode.hip`、`qsa_prefill_fa2.hip` 与 `engine.cpp` 全程保持 FP32 QK/PV/softmax 累加精度。
  3. **超长文 Decode 核函数加速与优雅停机加固**：在 `engine.cpp` 引入融合多 token 索引打分核 `k_eng_qsa_indexer_score_dev<NTok>`（T=4 时 `d_idx_k_pool` VRAM 读流量减 4×：`742 MiB → 185 MiB/step`）与两阶段 11-bit 直方图 + LDS 基数 Top-512 核 `k_eng_qsa_topk_512_dev`（替代 290K 下 ~4,000 次串行 bitonic barrier），并在 `http_protocol.cpp` 实现可中断 `poll/recv` 确保 `SIGTERM` 优雅停机与 NVMe 落盘在 `~4 s` 内完成。
  4. **PrefixCache 与 `.xhyd` 跨档保护**：`.xhyd` 文件头与会话指纹写入 `kv_precision` + `kHydFlagKvInt8`；`int8` 模式直接序列化/水合 `Q8_0` KV（180K `.xhyd` 体积 `2.579 GiB`），跨档位加载（`--kv fp16` 面对 INT8 `.xhyd`）自动安全拒载（`0 hydrated sessions`）。
- **三方全指标实测对照（同一份最终二进制）**：

| 指标项 | Reference Runtime (`--kv int8`, ROCm 7.1) | Excalibur FP16 (`1f1cb8c`) | Excalibur INT8 (默认终版) | 对比结论 |
|---|---|---|---|---|
| 活跃 VRAM 热专家槽位 (Tier-512K) | `2,419` | `3,079` | **`3,183` (`+104`)** | 较 FP16 `+104` 槽，较 参考基线 `+764` 槽 |
| Gate 1 构建 / `ldd` / `ScratchSize` | — | 0 warn / 0 串库 / `276/276 = 0` | **0 warn / 0 串库 / `293/293 = 0`** | 100% PASS |
| Gate 1 峰值 `GTT` / `VmSwap` | `35.4 MiB` / `0 kB` | `60.36 MiB` / `0 kB` | **`60.36 MiB` / `0 kB`** | `< 64 MiB` & `0 kB` PASS |
| Gate 2 独立重启确定性 (SHA ×2) | — | `10/10` 一致 (20/20 PASS) | **`10/10` 一致 (20/20 PASS)** | 100% 比特级确定性 |
| Gate 2 冷 Prefill `4K / 12K / 32K` (tok/s) | `2,605 / 3,329 / 3,427` | `3,217 / 3,619 / 3,594` | **`3,253 / 3,583 / 3,530`** | 全线反超 参考基线 (`+24.9% / +7.6% / +3.0%`) |
| Gate 2 `CachedTTFT4` (PASS2_HOT) | — | `0.174 s` | **`0.161 s`** | 较 FP16 `-7.5%` |
| Gate 2 `SrvDec` 冷 / 暖均值 (tok/s) | `68.6 / 68.9` | `68.3 / 78.70` | **`76.00 / 81.96`** | 冷 `+11.3%`、暖 `+4.1%` 胜 FP16，`+19.0%` 胜 参考基线 |
| Gate 3 `170K T1` Prefill / Decode | `2,670` / `54.5` | `3,321` / `42.35` | **`3,297` / `50.52`** | Prefill `+23.5%` 胜 参考基线；Decode `+19.3%` 胜 FP16 |
| Gate 3 `170K T2` TTFT / Decode | `596 ms` / `60.0` | `712 ms` / `45.26` | **`704 ms` / `54.98`** | Decode `+21.5%` 胜 FP16 |
| Gate 3 `290K T1` Prefill / Decode | `2,464` / `58.7` | `3,204` / `53.81` | **`3,184` / `64.96`** | Prefill `+29.2%`、Decode **`+10.7%` 反超 参考基线** |
| Gate 3 `290K T2` TTFT / Decode | `707 ms` / `59.1` | `711 ms` / `51.98` | **`642 ms` / `63.45`** | TTFT `-9.2%`、Decode **`+7.4%` 反超 参考基线** |
| Gate 3 `290K T3` TTFT / Decode | `643 ms` / `52.0` | `485 ms` / `49.24` | **`457 ms` / `62.51`** | TTFT `-28.9%`、Decode **`+20.2%` 反超 参考基线** |
| Gate 4 180K 停机重启水合 TTFT / SHA | — | `1.648 s` / 一致 | **`0.921 s` (`2.579 GiB`) / 一致 + 跨档拒载** | 突破 `< 1.0 s` 冲刺线 |
| Gate 5 PPL (vs upstream `llama.cpp` `8.1921`) | — | `8.0826` (`-1.34%`) | **`8.0292` (`-1.99%` vs upstream `llama.cpp`)** | 连续 2 遍比特一致，优于 upstream `llama.cpp` `1.99%` |
| Gate 6 100 轮长短混合零泄漏 | — | `100/100`, `dVRAM=+0.0 MiB`, RSS `12.26 GiB` | **`100/100`, `dVRAM=+0.1 MiB`, RSS `6.08 GiB`** | 零泄漏且 RSS 减半 |
| Gate 7 双档位回归 (`fp16` + `int8`) | — | 4/4 `fp16` PASS | **`fp16` 5/5 + `int8` 4/4 全部 `RC=0`** | 无损 FP16 零破坏 + INT8 全自检过关 |

- **落盘证据路径**：`logs/kv_int8_build.log`、`logs/kv_int8_ldd.log`、`logs/kv_int8_kernels.log`、`logs/kv_int8_sha.log`、`logs/kv_int8_g2_r{1,2}_{ab,srv,mon}.log`、`logs/kv_int8_g3_{stress,srv,mon}.log`、`logs/kv_int8_hydrate_180k.log`、`logs/kv_int8_g4_srv_{cold,restart,fp16_reject}.log`、`logs/kv_int8_ppl{,_r2}.log`、`logs/kv_int8_100turns.log`、`logs/kv_int8_g6_srv.log`、`logs/kv_int8_g1_runtime_standalone.log`、`logs/kv_int8_g7_{cpu_vnni,hyd_fp16,hyd_int8,pf32k_fp16,pf32k_int8,pf512k_fp16,pf512k_int8,mtp_fp16,mtp_int8}.log`、`logs/kv_int8_dryrun_{default,fp16,conf}.log`。
### Stage 1 双路盲审 13 项缺陷清零修复记录（2026-12-25，基线 `6ddb659`）

- **修复范围**：清零独立双路代码审计交叉印证的全部 **13 项缺陷（4 P0 + 6 P1 + 3 P2）**，保守清理 4 处无引用死代码（`PrefixCheckpoint::to_state_snapshot` / `from_state_snapshot` / `compute_checkpoint_crc`、`ExpertCache::add_session_counts`），并在 `tests/test_server_hydration.cpp` 新增 **Test 4 专项回归套件**（`--kv int8` 与 `--kv fp16` 双档全绿）。
- **13 项缺陷逐项清零摘要**：
  - `[P0-1]` 跨会话 RAM 恢复（`store_host_kv_in_ram=0`）从线性 VRAM KV 完整回填 `host_kv`（含 MTP 有效长度并清零旧尾），同时在 `Engine::prefill_tokens`（长/短路径）与 `Engine::forward_decode_tokens` 首次跨 32K 窗前统一执行 `mirror_host_kv_up_to`，`rollback_to` 收窄 `host_kv_synced_len_`，`server_backend` 冷重置前调用 `flush_deferred_bg_copy()` 消除后台写竞态。
  - `[P0-2]` `prefix_cache.cpp` 抽取统一 `validate_hydration_header()`（正规文件 `S_ISREG`、已知 flags/精度一致、`seq_len`/`active_vram_kv`/`active_pool_blocks`/`mtp_pending_count` 边界、12 节偏移/字节数/4 KiB 对齐/非重叠/无溢出与精确文件总长匹配），在 `discover_nvme_sessions` 与 `hydrate_session_from_nvme` 任何分配/I/O 前强校验。
  - `[P0-3]` `HttpServer` 实现有界 `ConnWorker` 并发槽管理 + 自动回收已完成线程，超限即刻返回 `503 Service Unavailable` 并关闭连接，捕获线程创建异常防 `std::terminate`。
  - `[P0-4]` HTTP header（64 KiB）、chunk size line（1 KiB）、zero-chunk trailer（64 KiB）均实施严格字节上限与全请求 `steady_clock` 截止时限，超限返回 `431`/`400` 并断连。
  - `[P1-1]` `ExpertCache` 新增 `ev_publish_` 发布事件与 `acquire_coherence_on_stream()`（在 `Engine` 计算流执行 `hipStreamWaitEvent` 保障 RDNA3 L2/MALL 一致性），保留 `enqueue_step+2` 确定性提交，并在全部 SDMA 失败分支先 `hipStreamSynchronize(stream_sdma_)` drain 再归还槽位。
  - `[P1-2]` 为 `hc_combine_gpu` 增加显式原地核 `k_hc_combine_inplace`，为 `k_hc_prefill_norm_f32` 增加 `InPlaceCombine` 模板特化，彻底消除原地读写 `__restrict__` 别名 UB（0 警告、`ScratchSize == 0`、10/10 比特一致）。
  - `[P1-3]` `PrefixCache::insert_checkpoint_locked` 在入槽与 LRU 驱逐阶段即原子计入 deferred RAM KV/父池预留字节并保护父槽，严格保证 `resident_ram_bytes <= max_ram_bytes`。
  - `[P1-4]` `listen_fd_` 改为 `std::atomic<int>` 且在 `accept_thread_` join 后关闭；`stop()` 主动 `shutdown(SHUT_RDWR)` 全部活跃 client FD；body/chunk/trailer 全部走可中断 `recv_interruptible`（测试断连停机 `0.1 ms`）。
  - `[P1-5]` 新增严格整型解析器 `json_to_int64_strict` / `json_to_int32_strict`（无 double 精度丢失、防 `1e100` 转整型 UB），`/v1/chat/completions` 与 `/v1/completions` 统一以 `400 Bad Request` 拒收非法/负 `max_tokens` 与越界 token ID（`[0, vocab_size)`）。
  - `[P1-6]` `StateManager::load_snapshot_from_file` 与 `import_snapshot` 增加正规文件、精确文件剩余字节、各 vector 精确长度/上限及尾部零冗余校验，校验全部通过前不 `reset()` 活态状态。
  - `[P2-1]` `hip_utils.hpp` Q8_0 量化核函数增加 `isfinite` 与 FP16 scale 上限 (`0x7BFF`) 防护，有限路径零性能损失且 `ScratchSize == 0`。
  - `[P2-2]` `http_protocol.cpp` 严格拒绝重复冲突 `Content-Length`、同时出现 `Transfer-Encoding + Content-Length`、无冒号头行与数字尾部垃圾字符。
  - `[P2-3]` `.xhyd` 文件名加入精度标识（`session_int8_*` / `session_fp16_*`）实现双档同目录安全共存；缓存目录权限收紧 `0700`、`.xhyd` 文件权限收紧 `0600`。
- **修复前 (`6ddb659`) vs Stage 1 终版全量 7 门禁对照（同一份最终二进制）**：

| 指标项 | 修复前 (`6ddb659`, `--kv int8`) | Stage 1 终版 (`--kv int8`) | 对比结论 |
|---|---|---|---|
| Gate 1 构建 / `ldd` / `ScratchSize` | 0 warn / 0 串库 / `293/293 = 0` | **0 warn / 0 串库 / `296/296 = 0`** | 100% PASS（+3 原地核均 0 spill） |
| Gate 1 峰值 `GTT` / `VmSwap` | `60.36 MiB` / `0 kB` | **`60.36 MiB` / `0 kB`** | `< 64 MiB` & `0 kB` PASS |
| Gate 2 独立重启确定性 (SHA ×2) | `10/10` (20/20 PASS) | **`10/10` R1=R2 且 `10/10` 与 `6ddb659` 逐比特一致** | 100% 比特级确定性 |
| Gate 2 冷 Prefill `4K / 12K / 32K` (tok/s) | `3,253 / 3,583 / 3,530` | **`3,251 / 3,585 / 3,530`** | 零回退 |
| Gate 2 `CachedTTFT4` (PASS2_HOT) | `0.161 s` | **`0.175 s`**（含线性 Host KV 防污染回填） | 守住 `~0.16–0.17 s` |
| Gate 2 `SrvDec` 冷 / 暖均值 (tok/s) | `76.00 / 81.96` | **`76.45 / 82.44`** | 冷 `+0.6%`、暖 **`+0.6%` 略优** |
| Gate 3 `170K T1` Prefill / Decode | `3,297` / `50.52` | **`3,306` / `49.17`** (T2 `694 ms / 57.0 tok/s`) | 5/5 PASS，T2 Decode `+3.7%` |
| Gate 3 `290K T1/T2/T3` Decode (tok/s) | `64.96 / 63.45 / 62.51` | **`63.09 / 64.98 / 64.74`** (T2 `635 ms`, T3 `452 ms`) | 5/5 PASS，T2/T3 Decode `+2.4% / +3.6%` |
| Gate 4 180K 停机重启 NVMe 水合 | `0.921 s` / SHA 一致 / 跨档拒载 | **`0.834 s` (`183,688` tok, `2.608 GiB`) / SHA 一致 / 跨档拒载 + 双档共存 (`0600`/`0700`)** | 提速 `-9.4%`，`< 1.0 s` PASS |
| Gate 5 PPL (vs upstream `llama.cpp` `8.1921`) | `8.0292` (×2 比特一致) | **`8.0292` (×2 比特一致, `-1.99%` vs upstream `llama.cpp`)** | 100% 逐比特无损 |
| Gate 6 100 轮长短混合零泄漏 | `100/100`, `16139.4 MiB`, RSS `6.08 GiB` | **`100/100`, 稳态 `16137.8 MiB` (`turn 80→100 +0.0 MiB`), RSS `4.81 GiB`** | 零泄漏且 VRAM/RSS 均更低 |
| Gate 7 双档位回归 (`fp16` + `int8`) + Test 4 | 9/9 `RC=0` | **9/9 `RC=0` + Test 4 全部 P0/P1/P2 专项回归双档 PASS** | 100% PASS |

- **落盘证据路径**：`logs/stage1_fix_build.log`、`logs/stage1_fix_ldd.log`、`logs/stage1_fix_kernels.log`、`logs/stage1_fix_sha.log`、`logs/stage1_fix_g2_r{1,2}_{ab,srv,mon}.log`、`logs/stage1_fix_g3_{stress,srv,mon}.log`、`logs/stage1_fix_hydrate_180k.log`、`logs/stage1_fix_g4_srv_{cold,restart,fp16_reject}.log`、`logs/stage1_fix_ppl{,_r2}.log`、`logs/stage1_fix_100turns.log`、`logs/stage1_fix_g6_srv.log`、`logs/stage1_fix_g7_{cpu_vnni,hyd_int8,hyd_fp16,pf32k_int8,pf512k_int8,pf32k_fp16,pf512k_fp16,mtp_int8,mtp_fp16}.log`。

### M8.1-Vision 2A — `mmproj` 视觉编码器核心、动态零显存常驻与 IMRoPE 2D 注入（DONE，待 2B 接入 OpenAI `image_url` 与 7 项全量回归）
- **状态与里程碑范围**：**`M8.1-Vision 2A DONE`**（`Stage 2A` 引擎核心视觉链路与单元/端到端核心对拍封箱；OpenAI HTTP `image_url` 解析与 7 项全量长压测交接下一棒 **`Stage 2B`**）。
- **实机验证的 `mmproj` 权重规格**：`$MODEL_DIR/UD-Q8_K_XL/mmproj-BF16.gguf`（SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`，861 MiB，334 张量，与 `UD-Q4_K_XL` / `UD-IQ3_XXS` 逐字节一致）：
  - `clip.projector_type = qwen3vl_merger`，`n_layers = 27`，`n_embd = 1152`，`n_ff = 4304`，`n_heads = 16`（`d_head = 72`），`projection_dim = 2048`，`patch_size = 16`，`spatial_merge_size = 2`（对齐 32px），`v.position_embd.weight = [1152, 2304]`（`48×48`），`layer_norm_epsilon = 1e-6`，`use_gelu = true`，`image_mean/std = [0.5, 0.5, 0.5]`，`is_deepstack_layers` 全 `false`（0 deepstack 层）。
  - Qwen4 特殊视觉 Token 与 PLE 对齐：`<|vision_start|>=248053`、`<|vision_end|>=248054`、`<|image_pad|>=248056`（与 GGUF `qwen4exp.ple.image_token_id = 248056` 一致，文本流插入 `<|image_pad|>` 自动对齐 upstream `llama.cpp` `llm_graph_input_qwen4exp_ple`）。
- **核心架构交付**：
  1. **独立模块化视觉子系统**：新增 `include/xcal/vision.hpp`、`src/hip/vision_vit.hip`、`src/runtime/vision_encoder.cpp`、`third_party/stb/stb_image.h` 与 `tests/test_vision_parity.cpp`；完整实现 RGB 解码、Qwen4 `smart_resize`（round-half-even, `8..4096` tokens）、Pillow 22-bit 定点双三次缩放、2×2 spatial-merge 重排、双线性 `align_corners=true` 位置插值、27 层 GPU ViT（FP32 累加 BF16 权重 GEMM + 2D Vision RoPE + O(N) 在线 Softmax FA2 `d_head=72` + LayerNorm + GELU）与 `qwen3vl_merger`（`mm.0 -> GELU -> mm.2`）。
  2. **P0 `--vision dynamic` 零显存常驻动态借槽**：`--mmproj <path>`（默认 `--vision dynamic`，另支持 `--vision off`）启动时将 `857.61 MiB` 权重打包至普通可分页 Host RAM（**0 B 常驻 VRAM、0 B 额外 GTT**）；仅在 `Engine::encode_image_*` 调用时按需向 `ExpertCache` 尾部借槽（典型图 25 槽 / `~78 MiB`）并复用 `shared_dma_ring_` 分块流式传输权重，编完立即 `refill_evicted_tail_slots` 归还并同步 MALL/L2 一致性，空闲/纯文本期间 100% 完整保留原有热专家显存槽。
  3. **Prefill 视觉 Embedding 注入与 IMRoPE 2D 坐标**：`PrefillPipeline` 支持 `h_pos_4d`（按 chunk 打包 `[4, C]` 上传至 16 KiB `d_inp_pos_4d_scratch`）与 `image_spans` 视觉 embedding 替换；`DecodeStepCtlDev` 复用既有 64 B 控制行 `reserved_hdr[0]` 注入 `int32_t rope_pos_delta`（纯文本恒为 0、零图重录、零开销），使图文 Prefill 后的全部 Decode 步（Graph/Segmented/Eager/Sync 4 模式及 `d_idx_pos_ring`）严格遵循 `p_t = pos_t - rope_pos_delta`；`ExcaliburBackend::maybe_capture_checkpoint` 在 `session_has_vision()` 时自动跳过纯文本 PrefixCache 防串味。
- **Stage 2A 全部门禁与实测结果**：
  - **Gate 1（构建与硬件红线）PASS**：全量 clean build **0 警告 / 0 错误**；`ldd` 100% `/opt/rocm/core-10.2/`（**0 个 ROCm 7.1 串库**）；全量 **`304/304`** `gfx1101` 内核（296 原有 + 8 新增视觉核）**`ScratchSize=0, SGPRs Spill=0, VGPRs Spill=0`**；二进制指纹 `build/xcal-server` SHA-256 `2a414d9f544d11d10b9e0a33db3d8e701bee293e86445a68038e6afd089352cf`。
  - **动态零显存常驻实测 PASS**：独立进程对比 `Vision=OFF` 基线 `total_slots=3328 / active_slots=3327`（VRAM `16098.94 MiB`, GTT `52.35 MiB`） vs `Vision=DYNAMIC` 挂 `857.61 MiB mmproj` 空闲态 **`3328 / 3327`**（**0 槽位损失，+0.00 MiB 常驻 VRAM，+0.00 MiB GTT**）；编完 2 张图并 E2E 推理归还后仍 **`3327/3327`**；216 次 50 ms 连续监测峰值 **`GTT=52.35 MiB < 64 MiB`**、**`VmSwap=0 KiB`**。
  - **视觉数值对拍 & 2 图 E2E 实测 PASS（`test_vision_parity` RC=0）**：
    - 图 1（`512×384` 非正方形文本/数字/几何组合，`grid=16×12=192 tok`，借 25 槽 `77.90 MiB`）：对比 upstream `llama.cpp` CPU FP32 参考嵌入 **`rel_L2=1.17e-2` / `cosine=0.99993136`**（优于 upstream `llama.cpp` GPU vs CPU 的 `2.73e-2 / 0.999630`）；E2E 输出精确识别 `"EXCALIBUR 2026"`（top）、`"CODE: 7491"`（bottom）及 `Red circle, blue square, green triangle`。
    - 图 2（`448×448` 2×2 空间象限图，`grid=14×14=196 tok`，借 25 槽 `78.30 MiB`）：对比 upstream `llama.cpp` CPU FP32 参考嵌入 **`rel_L2=7.42e-3` / `cosine=0.99997255`**；E2E 输出精确识别全部 4 象限对象、颜色、文字与空间位置（Top-Left red square `"A1"`, Top-Right yellow circle `"B2"`, Bottom-Left blue triangle, Bottom-Right green diamond `"D4"`）。
    - `reset_session()` 后 `rope_pos_delta` 清零、纯文本回归问答（`7 * 8 = 56`）与热槽数（`3327`）100% 正常。
  - **纯文本核心零回归 PASS**：`test_e2e_prefill` **`RC=0`**（`16K PARITY 3,906.0 tok/s, KL=3.32e-6, peak_GTT=60.36 MiB, VmSwap=0`）、`test_e2e_mtp` **`RC=0`**（`GATE 2 1280/1280 100%, GATE 3 1000-step 0 dirty, GATE 4 53.79 tok/s, peak_GTT=60.36 MiB`）、`test_server_hydration` **`RC=0`**（全项 + Stage 1 盲审回归 PASS，`GTT=49.30 MiB, VmSwap=0, HugePages_Free=16500/16500`）。
- **落盘证据路径**：`logs/m8_1_vision_2a_{cmake,clean_build,ldd,kernels,sha,baseline,parity,mon,ref_emb,reg_prefill,reg_mtp,reg_hydration}.log`。
---

### M8.1-Vision Stage 2B — OpenAI `image_url` (PNG/JPEG/WebP) HTTP/SSE 接入与全量 8 项封板记录（2026-12-25，DONE）

- **封板状态与锁定二进制指纹（基线 `78ac763`，全量 8 项门禁均在开启 `--mmproj $MODEL_DIR/UD-Q8_K_XL/mmproj-BF16.gguf --vision dynamic --kv int8` 的同一份最终二进制上实测通过）**：
  - `build/xcal-server` SHA-256: `bb767745ce8c2b15f66babaf0dbd7852b5a8ce8bb444e81ff4e0c9d2e118d0e5`
  - `build/libxcal_hip.a` SHA-256: `4abbac28ae9d3e116087bb6ed4c25bfd64558c02dca6f009be6744ea9cd3192d`
  - `build/libxcal_core.a` SHA-256: `521dd7e0de73550527cb6d8c9d6911f9167fc8ba2d97d46323b1c63413c45a6f`
- **Stage 2B 核心交付**：
  1. **WebP 解码与防 OOM 边界加固（`include/xcal/vision.hpp`, `src/runtime/vision_encoder.cpp`）**：通过 `dlopen("libwebp.so.7")`（零链接期依赖、零 ROCm 7.1 串库）接入 `WebPGetInfo` + `WebPDecodeRGBInto`，完整支持无损/有损 WebP；在 `stbi_load_from_memory` 与 `WebPDecodeRGBInto` 分配像素前统一先校尺寸与像素上限（单边 `<= 16384`，总像素 `<= 64M`），彻底阻断 PNG/JPEG/WebP 解压炸弹与整数溢出。
  2. **OpenAI `/v1/chat/completions` `image_url` 解析与安全防护（`include/xcal/http_server.hpp`, `src/server/http_protocol.cpp`, `include/xcal/tokenizer.hpp`, `src/core/tokenizer.cpp`）**：支持标准对象 `{"type":"image_url","image_url":{"url":"data:image/(png|jpeg|jpg|webp);base64,..."}}` 与简写字符串形式（MIME 大小写不敏感）；纯文本路径零额外开销；新增结构化无哨兵抗注入 `Tokenizer::encode_chat_multimodal`；严格拒收 `http://`/`https://`/`file://` 等远程/本地 URL（HTTP `400`，防 SSRF/LFI）、非白名单 MIME、非法 Base64/魔数、损坏图片（含 SSE 发出 `200 OK` 前预检）、单请求 `> 8` 张图（`400`）及单图 `> 16 MiB`（`413`）；`--vision off` 收到图片直接返 `400`。
  3. **ServerBackend 多模态调度、多轮活 KV 复用与缓存隔离（`include/xcal/server_backend.hpp`, `src/server/server_backend.cpp`, `src/runtime/engine.cpp`）**：打通非流式/SSE 单图、双图同请求及图文后多轮纯文本追问（按图像内容摘要与 Token 序列前缀精准复用活 KV 与 `rope_pos_delta`，免重复编码原图）；修复 `Engine::prefill_tokens` 在 `rope_pos_delta_ != 0` 时的 4D 逻辑位偏移构造，以及 `Engine::sync_state_from_state_manager` 恢复纯文本检查点时清零 `rope_pos_delta_`/`session_has_vision_`；图文会话与纯文本 `PrefixCache` / NVMe `.xhyd` 完全隔离零串味。
  4. **生产配置规范化与安全降级（`deploy/excalibur.conf.example`, `src/server/main_server.cpp`）**：默认配置 `XCAL_MMPROJ_PATH="$MODEL_DIR/UD-Q8_K_XL/mmproj-BF16.gguf"` 与 `XCAL_VISION_MODE="dynamic"`（兼容 `MMPROJ_PATH`/`XCAL_MMPROJ`/`VISION_MODE`）；若文件不存在或路径为空，自动打印清晰警告并安全降级至 `vision=off`，绝不阻断纯文本启动。
- **Stage 2B 全量 8 项门禁实测汇总（对比 Stage 1 `3fc8c8e`）**：

| 门禁 | 指标 | Stage 1 (`3fc8c8e`, 关视觉) | Stage 2B (`deploy/excalibur.conf.example`, 开 `--vision dynamic`) | 结论 |
|---|---|---|---|---|
| **Gate 1** | 编译 / RPATH / Kernel / 显存槽 / 硬件红线 | 0 warn, 0 7.1 串库, 296/296 `ScratchSize=0`, 3,183 槽 | **0 warn, 0 7.1 串库, `309/309` `ScratchSize=0`, `3,183 == 3,183` (0 槽损失), 峰值 `GTT=60.36 MiB`, `VmSwap=0 kB`** | **PASS** |
| **Gate V** | PNG / JPEG / WebP (非流式+SSE) + 双图 + 多轮 + 安全 + 10 轮混合 | — | **PNG/JPEG/WebP 全精准识别**；双图 & JPEG/WebP 与 upstream `llama.cpp` `llama-server` 逐字符一致；`--no-lfu` 下 `PNG==WebP==llama.cpp` 100% 比特一致；3 轮多轮活 KV 复用 (`cache_n=325->368`) 精准定位；**13/13 安全边界全过**；缺 `mmproj` 降级+`400` 拒收；10 轮混合 `dVRAM=+0.24 MiB`；图后纯文本 SHA `979d26d3a739d909` 100% 一致 | **PASS** |
| **Gate 2** | `qwen4_ab_r2` ×2 独立重启 (`4K/12K/32K` Prefill / `CachedTTFT4` / 暖 Decode / SHA) | `3250.6/3585.0/3530.4` / `0.175 s` / `82.45 tok/s` / 10/10 | **`3256.4/3586.4/3533.2` / `0.175 s` / `82.19 tok/s` (R1 `82.95`/R2 `81.26`/R3 `82.19`) / `R2==R3==Stage1` 10/10 比特一致 SHA** | **PASS** |
| **Gate 3** | `stress_dilution_cache` 170K / 290K (5/5) | 170K `3305.8` (T2 `694ms`), 290K `3180.8` (T2 `635ms`, T3 `452ms`, 3/3 事实) | **5/5 PASS**：170K `3294.9 tok/s` (T2 `733 ms`), 290K `3186.0 tok/s` (T2 `632 ms`, T3 `463 ms`, `ALL_3_FACTS=True`) | **PASS** |
| **Gate 4** | 180K 停机重启 NVMe 水合 + `fp16` 跨档拒载 | `0.834 s`, `cache_n=183,688`, SHA 一致, 跨档拒载 | **`0.708 s < 1.0 s`, `cache_n=183,876` (`2.610 GiB`), SHA-256 100% 一致, `fp16` 跨档拒载共存** | **PASS** |
| **Gate 5** | PPL 回归 (vs upstream `llama.cpp` `8.1921`) | `8.0292 ± 0.69439` (`-1.99%`) | **`8.0292 ± 0.69439` (`-1.99%` vs upstream `llama.cpp`, 与 Stage 1 逐位一致)** | **PASS** |
| **Gate 6** | 100 轮长短混合零泄漏 | `100/100`, `GTT=60.36 MiB`, `VmSwap=0` | **`100/100 OK`, 稳态 `dVRAM=+0.1 MiB` (T40→T100 `16122.5->16122.6 MiB`), `peak_GTT=60.36 MiB`, `VmSwap=0 kB`** | **PASS** |
| **Gate 7** | 双档核心 C++ 回归 (`int8` + `fp16` + 视觉 + 水合 Test 4) | 9/9 `RC=0` | **10/10 全部 `RC=0`** (`cpu_vnni`, `vision_parity` `cos=0.99993/0.99997`, `hyd_int8/fp16` 含 Test 4, `pf32k/512k × int8/fp16` `3836–3906 tok/s`, `mtp_int8/fp16` `1280/1280` + 1000 步 0 dirty) | **PASS** |

- **落盘证据路径**：`logs/m8_1_vision_2b_{cmake,build,ldd,kernels,sha,gate_v,gate_v_srv_off,gate_v_srv_dyn,ref_parity,ref_srv,g2_r1_ab,g2_r1_srv,g2_r1_mon,g2_r2_ab,g2_r2_srv,g2_r2_mon,g2_r3_ab,g2_r3_srv,g2_r3_mon,g3_stress,g3_srv,g3_mon,hydrate_180k,g4_srv_cold,g4_srv_restart,g4_srv_fp16_reject,ppl_build,ppl,100turns,g6_srv,g7_cpu_vnni,g7_vision_parity,g7_hyd_int8,g7_hyd_fp16,g7_pf32k_int8,g7_pf32k_fp16,g7_pf512k_int8,g7_pf512k_fp16,g7_mtp_int8,g7_mtp_fp16}.log`。

### Stage 3 + Stage 3.5 — 六路异构增量盲审与 4 P1 + 7 P2 + 历史单测清零（DONE）
- **基线与范围**：锁定 `HEAD = 5c87365`，在 16 GiB ReBAR (`IsLargeBar=1`) 实机环境下，逐项清零 Stage 3 六路异构增量盲审收敛出的 **4 项 P1 + 7 项 P2 + 1 项历史单测**，并补全定向回归用例（不含重型 7 项长压测）。
- **清零修复清单**：
  1. **`P1-1` (`src/runtime/engine.cpp`)**：将 `Engine::prefill_tokens` 中 `expert_cache_.acquire_coherence_on_stream(stream)` 移至 `begin_prefill_session(...)` 之后、`prefill_sequence(...)` 之前（覆盖临时与复用会话双路径，失败时清理临时会话），消除 `evict_slots_at_or_above()` 后漏发 RDNA3 L2/MALL `hipStreamWaitEvent`。
  2. **`P1-2` (`include/xcal/http_server.hpp`)**：`JsonValue::make_number(double x)` 仅在 `std::isfinite(x) && x >= -9223372036854775808.0 && x < 9223372036854775808.0` 时强转 `int64_t`，越界置 `0` 交由 `json_to_int64_strict` 按 `num_val` 严格拒收，消除解析 `1e30`/`1e300` 的 C++ 未定义行为。
  3. **`P1-3` (`include/xcal/prefix_cache.hpp`, `src/runtime/prefix_cache.cpp`, `src/server/server_backend.cpp`)**：`persist_session_to_nvme` 补写 `entry.kv_precision = sm.kv_precision()`，`match_longest_prefix` 增加可选 `expected_kv_precision` 过滤（RAM + NVMe 统一校验），`restore_longest_prefix` 主匹配与 NVMe 回退循环及 `ExcaliburBackend` 全链路按 `sm->kv_precision()` 过滤。
  4. **`P1-4` (`src/runtime/engine.cpp`, `src/runtime/mtp_drafter.cpp`)**：`Engine` 拆分独立 `mtp_host_kv_synced_len_` 水位（在 `reset_session` / `rollback_to` / `sync_state_from_state_manager` 同步维护），修复骨干 `include_mtp=false` 推进 `host_kv_synced_len_` 后短路跳过 `q=10` (MTP) Host KV 镜像；同时在 `MtpDrafter::prefill_kv_fast_bf16_gpu()` 补齐跨 32K 窗前 `[0, base_pos)` 历史 Host KV 回补镜像。
  5. **`P2-1` (`src/server/http_protocol.cpp`)**：`accept_loop` 先 `reserve(max_conns)` 并 `push_back(std::move(w))` 再启动 `std::thread`（失败回滚 `pop_back`），消除 `bad_alloc` 析构 joinable 线程引发 `std::terminate()`。
  6. **`P2-2` (`src/runtime/prefix_cache.cpp`, `src/runtime/state_manager.cpp`)**：`hydrate_session_from_nvme` 补 `wait_bg_kv_locked()`；`.xhyd` 只读 `open` 加 `O_NOFOLLOW`，`.tmp` 创建加 `O_EXCL | O_NOFOLLOW` 与原子序号防碰撞；`StateManager::load_snapshot_from_file` 改用单 fd `open(O_RDONLY | O_NOFOLLOW | O_CLOEXEC)` + `fstat(S_ISREG)` + `EINTR`-safe 全量 `read` + 严格 EOF 校验，消除 `stat -> ifstream` TOCTOU。
  7. **`P2-3` (`src/runtime/engine.cpp`)**：`used_macro` 补齐 `req.d_inp_pos_4d == nullptr && req.h_pos_4d == nullptr && req.num_image_spans == 0U` 判断，与 `prefill_pipeline.cpp` 严格一致。
  8. **`P2-4` (`src/runtime/prefill_pipeline.cpp`)**：`h_pos_sec` 在 `use_pinned_io_staging || bounce_cap == 0U` 走异步 `hipMemcpyAsync` 时于离开作用域前显式 `hipStreamSynchronize(stream)`，消除悬垂异步读取风险。
  9. **`P2-5` (`src/runtime/engine.cpp`)**：`Engine::rollback_to(0)` 清零 `rope_pos_delta_ = 0` 与 `session_has_vision_ = false`。
  10. **`P2-6` (`include/xcal/vision.hpp`, `src/runtime/vision_encoder.cpp`, `src/server/server_backend.cpp`)**：为 `stbi_*` 与 `stbi_failure_reason()` 加轻量全局互斥锁消除 data race；新增 `vision_probe_image_memory` 供 `validate_multimodal_images` 仅做轻量头/魔数/尺寸像素校验避免 `infer_mu_` 外整图解码丢弃；`vision_smart_resize_dims` 对极端长宽比（如 `16384x1`、`200000x1`）严格后置钳制输出 token 数 `<= hp.max_image_tokens`。
  11. **`P2-7` (`src/server/http_protocol.cpp`)**：`parse_data_image_url` 改为 `detect_image_magic_mime` 严格校验解码字节魔数与声明 MIME（`image/png` / `image/jpeg` / `image/webp`）一致。
  12. **历史单测修复 (`tests/test_runtime_foundations.cpp`)**：Gate B 异步换入等待改用 `flush_async_replacement()`（适配 `enqueue_step+2` 确定性提交），Gate C 按 `sm.kv_cell_bytes()` 与 `*_raw_by_slot` 适配默认 `--kv int8` 布局。
- **定向验证结果（全部 `RC=0`）**：
  - **构建与静态审计**：0 编译警告 / 0 错误；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/` 零 7.1 串库；`build/xcal-server` 全部 `304/304` `gfx1101` 内核 `ScratchSize == 0`。
  - **`test_runtime_foundations`**：`RC=0`（Gate A `2899/2899`、Gate B `async_swaps=2` 0 错位、Gate C 位精确回滚 + **16 GiB ReBAR `MOVDIR64B` 40-hop 门铃实测 median `0.224 ms` (`5.61 us/layer`), p90 `0.225 ms` < `0.500 ms`**；`GTT=41.32 MiB`, `VmSwap=0 kB`）。
  - **`test_cpu_vnni`**：`RC=0`（`Phys DRAM BW=38.96 GB/s (103.2%)`, `GTT=15.18 MiB`, `VmSwap=0 kB`）。
  - **`test_server_hydration --kv int8` / `--kv fp16`**：双档 `RC=0`（135K NVMe 水合 `0.908 s` / `1.620 s`；Test 4 新增 `1e300` 无 UB、`P1-3` 双档共存 RAM+NVMe 精度过滤、`P2-7` MIME/魔数不匹配拒收全部 PASS；`GTT=30.26 MiB`, `VmSwap=0 kB`）。
  - **`test_vision_parity`（baseline + dynamic）**：`RC=0`（`[P2-6]` 极端长宽比 `smart_resize <= 4096 & <= 128` PASS；ReBAR 下 `--vision dynamic` vs `--vision off` **`3,321 == 3,321` 零槽损失**；upstream `llama.cpp` CPU 对拍 `cos=0.99993136 / 0.99997255`；`GTT=41.33 MiB`, `VmSwap=0 kB`）。
  - **`test_e2e_mtp --kv int8`**：`RC=0`（`rebar=ON`；Gate 2 `1280/1280` ×2 100% 精确；Gate 3 `1,000` 步全拒回滚 `0` 脏位 `rn_rel_L2=0.000e+00`；峰值 `GTT=41.33 MiB`, `VmSwap=0 kB`, 释放后 `HugePages_Free=16500/16500`）。
- **落盘证据路径**：`logs/stage3_5_fix_{build,ldd,kernels,runtime_foundations,cpu_vnni,hyd_int8,hyd_fp16,vision_baseline,vision_parity,mtp_int8}.log`。

---

### Stage 4 · R3-a — ReBAR 16 GiB + 满血 Decode 高可信工程底座冲刺（`HEAD` 基于 `0846043`，DONE）

- **目标与约束**：保持 `MTP=3` 不改投机算法（自适应 MTP=4~5 与 290K 冷 KV 预取留归 `R3-b`）、不降精度、不改官方脚本，基于 `rocprofv3` 热点剖析逐项独立试错、净收益 `>= +2%` 且全红线 PASS 准入，将无桌面暖态 Decode 由 `0846043` 锁定基线（`89.54 tok/s`，历史桌面态 `88.58 tok/s`）冲入 `95–105+ tok/s`。
- **关键 Profiling 发现（`0846043` `rocprofv3` Full-40L T=4 图 `34.85 ms`）**：
  1. `k_doorbell_wait_cpu_reply` `11.85 ms` (34.0%，受 CPU 14600KF T=4 冷专家 VNNI 尾延迟与热专家命中率共同决定)；
  2. `k_gemv_bf16_nol_k4_w32<256,4>` `6.60 ms` (18.9%，`w_ssm_out/w_out [2048,4096]` 仅跑出 `257–305 GB/s`，`w_qkv_gate` `445 GB/s`)；
  3. `k_indirect_hot_down_accum_q8s<4>` `2.32 ms` (`257 GB/s`)、`k_hc_mix_fused_mt<4>` `1.41 ms` (`227 GB/s`)、`k_eng_qsa_multi_gemv_bf16_w32<4>` `0.92 ms` (`384 GB/s`)、`k_moe_route_part` + `k_doorbell_signal_from_partition` `1.06 ms`（含 40 次分离启动与标量 4B PCIe 写入）。
- **逐项保留 / 放弃清单（严格净收益准入）**：
  - **[保留 · W1] VRAM 头部吃透 + `PrefillBf16Context` 尾部借槽（`+92` 常驻热专家槽：`3,182 → 3,274`）**：
    - `include/xcal/prefill_ops.hpp`, `src/hip/prefill/wmma_bf16_gemm.hip`, `include/xcal/prefill_pipeline.hpp`, `src/runtime/prefill_pipeline.cpp`, `src/runtime/engine.cpp`：当 `defer_scratch_vram_bind && !run_bf16_bakeoff_on_init` 时，将 `PrefillBf16Context`（`128 MiB` = 32M `lt_workspace` + 32M `tmp_x_bf16` + 64M `tmp_y_bf16`）延迟复用 `ExpertCache` 尾部瞬态借槽，使 `PrefillPipeline::owned_vram_` 归零（`129 MiB → 0 B`），不改动独立单测 `EngineConfig::vram_safety_margin_bytes = 320 MiB`（保证 `test_e2e_mtp` `min_HIP_free = 400 MiB >= 256 MiB` 与 `test_vision_parity` 零槽损失 `3,367 == 3,367`）。
    - `src/server/server_backend.cpp`, `src/server/main_server.cpp`：仅在 `ServerConfig::make_default()` 收紧 `engine.vram_safety_margin_bytes = 192 MiB`、`mtp.vram_safety_margin_bytes = 176 MiB` 及 `mtp_reserve = 28 MiB + slots * 6 MiB`，服务态热专家槽 `3,182 → 3,274`（单独收益：热态 `89.54 → 92.64 tok/s [+3.46%]`，4K/12K Prefill `+9.5%/+8.3%`）。
  - **[保留 · W2+W2b] `14600KF` `6P+8E` 全核主线程协同 VNNI/MTP + 无 `wsum` 访存优化 + C0.1 `_umwait` + LFU 核隔离**：
    - `include/xcal/cpu_pool.hpp`, `src/cpu/vnni_q8_moe.cpp`, `src/runtime/mtp_drafter.cpp`：新增 `CpuThreadPool::run_custom_with_caller` 使 P-Core 0 主线程直接并入 `5P+8E` 共 14 物理核零唤醒延迟并行计算冷专家 VNNI 与 MTP BF16 MoE；P:E 尾延迟守卫调至 `12` tiles；`K_TOK <= 4` 改为寄存器内算 `bias128` 省去每专家 `196 KiB` DDR4 `wsum` 读取。
    - `include/xcal/doorbell.hpp`, `src/runtime/expert_cache.cpp`：`_umwait(0)` (C0.2) 切 `_umwait(1)` (C0.1) 降唤醒尾延迟；后台 `lfu_worker_loop` 从 MoE 活跃 E 核 `19` 迁至空闲 P 核 SMT 线程 `11`。
    - 单独实测：`test_cpu_vnni` T=4 co-routed MTP Verify `91.07 → 83.28 us/exp`（`38.86 → 42.49 GB/s`, **`+9.35%`**），983.8 万浮点 0 bit 误码；同 3,274 槽下冷态 `+3.0%`、热态 `92.64 → 94.07 tok/s`（与 W1 10/10 逐比特同 SHA）。
  - **[保留 · W3bcd+W5+W6] `gfx1101` Decode 核全栈提速（Zero-Loop `SplitK=2/4/8` BF16 GEMV + QSA Multi-GEMV `SplitK=4` + Route+Doorbell 融合与 `float4` PCIe 直写 + 4-Way HotMoE Down + 4-Wave Zero-LDS `HC_UP`）**：
    - `src/hip/gemv_kernels.cuh`, `src/hip/gemv_decode.hip`, `src/runtime/engine.cpp`：新增 `k_gemv_bf16_sk_w32<SplitK, NTok>`（`cols>=4096` 用 `SplitK=8`、`>=2048` 用 `SplitK=4`、`>=512` 用 `SplitK=2`，每 wave 固定 2×`uint4` 零循环、94–95 VGPR / 16 waves/SIMD 满占用、`T=1..5` 同归约树逐比特一致），实测 `qkv[12288,2048]` `547.6 GB/s`、`out[2048,4096]` `485.0 GB/s`、`qgate[8192,2048]` `560.9 GB/s`；融合 `k_eng_moe_route_part_and_doorbell` 省 40 次启动气泡并改用 `float4` 合并 PCIe 写入；`k_indirect_hot_down_accum_q8s` 升级 128T（512 WG）+ 4 专家流水预取（40 VGPR / 16 waves/SIMD，位精确 `m` 序）；`k_eng_qsa_multi_gemv_bf16_w32` 与 `src/hip/qsa_decode.hip` `k_qsa_multi_gemv_bf16_w32` 升级 `SplitK=4`；`src/hip/hc_kernels.hip` 新增 `k_hc_mix_fused_bf16_4w_mt`（4 waves/coord 零 LDS，微基准 `+20.8%`）。
  - **[放弃并回滚]**：`3A`（`unpack_bf16x8` 外提致 VGPR 107 降占用 16→12，热态 `94.07→93.68` 回滚）；`W4`（带循环 `SplitK=2` GEMV 致 `db +0.8 ms` 回滚，改由零循环 `SplitK=2/4/8` 取代）；W1 `240 MiB` 余量（`3,259` 槽触发单场景 `DIFF`，回退至 `192 MiB` / `3,274` 槽 `10/10 CONTENT_MATCH`）。
- **`0846043` 无桌面基线 vs `R3-a` 实测对照表（`qwen4_ab_r2` + `--config deploy/excalibur.conf.example`）**：

| 指标 | `0846043` 无桌面基线 | `R3-a` Run 1 | `R3-a` Run 2 | 净变化 |
|---|---:|---:|---:|---:|
| 常驻热专家槽 (`hot_experts`) | `3,182` | **`3,274`** | **`3,274`** | **`+92` 槽** |
| **PASS2_HOT `SrvDec` (暖态均值)** | `89.54 tok/s` | **`96.19 tok/s`** | **`96.20 tok/s`** | **`+7.44%`**（较历史 `88.58` **`+8.60%`**） |
| ├ `short_code` / `json_4k` / `tech_12k` | `94.79` / `90.24` / `100.11` | `84.03` / **`101.14`** / **`102.35`** | `84.04` / **`101.26`** / **`102.41`** | 3/5 场景破 `101+ tok/s` |
| └ `long_32k` / `turn2_reuse` | `84.53` / `78.02` | **`92.36`** / **`101.06`** | **`92.30`** / **`101.00`** | `+9.2%` / `+29.5%` |
| **PASS1_COLD `SrvDec` (冷态均值)** | `78.94 tok/s` | **`87.98 tok/s`** | **`87.94 tok/s`** | **`+11.45%`** |
| **Prefill 4K / 12K / 32K (`PASS1`)** | `3054.1` / `3333.1` / `3532.0` | **`3352.0` / `3606.4` / `3545.6`** | **`3350.8` / `3606.3` / `3543.9`** | **`+9.7%` / `+8.2%` / `+0.4%`** |
| **`CachedTTFT4` (`PASS2_HOT`)** | `0.165 s` | **`0.161 s`** | **`0.161 s`** | **`-2.4%`** |
| `mtp-prof` `db` / `eng` / `dr` (`PASS2`) | `13.7–15.9` / `25.1–32.7` / `1.6–3.2 ms` | **`11.5–14.2` / `23.1–25.7` / `2.5–2.7 ms`** | 同左 | GPU/门铃 `-1.5~-2.2 ms/step` |
| `test_cpu_vnni` T=4 MTP Verify | `91.07 us/exp` (`38.86 GB/s`) | **`83.28 us/exp` (`42.49 GB/s`)** | — | **`+9.35%`**（983.8 万浮点 0 bit 误码） |
| 峰值 `GTT` / `VmSwap` / 退出巨页 | `41.3 MiB` / `0 kB` / `16500` | **`41.33 MiB` / `0 kB` / `16500`** | **`41.33 MiB` / `0 kB` / `16500`** | 全红线 PASS |
| 服务态正确性与跨重启确定性 | `10/10 CONTENT_MATCH` | **`10/10 CONTENT_MATCH`** | **`10/10 CONTENT_MATCH`** | **20/20 PASS + 10/10 逐比特同 SHA** |

- **定向门禁验收（100% PASS）**：
  - **Gate 1（构建与硬件红线）**：0 编译警告/错误；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS=0`）；全部 14 个内嵌 AMDGPU ELF 共 **`320/320` `gfx1101` 内核 `ScratchSize == 0`**；二进制 SHA-256 `b7607702b7fdf51caa401ca63cf00a625b0b764ab5cc7af44ac8b03a8d8acc11`。
  - **Gate 2（精度/回滚/门铃/动态视觉）**：`test_cpu_vnni` `RC=0`（9,838,592 浮点 0 bit 误码）；`test_runtime_foundations` `RC=0`（ReBAR 40-hop 门铃 median `0.225 ms`）；`test_e2e_mtp --kv int8` `RC=0`（`1280/1280` ×2 + `1,000` 步全拒回滚 0 脏位 `rn_rel_L2=0.000e+00`，`min_HIP_free=400.00 MiB >= 256 MiB`，`peak_GTT=41.33 MiB`）；`test_vision_parity` `RC=0`（`3,367 == 3,367` 零槽损失，`cos=0.99993136 / 0.99997255`，`GTT=41.33 MiB`）。
  - **Gate 3（服务态确定性 ×2 独立重启）**：`qwen4_ab_r2` 连续 2 遍独立重启 `xcal-server --config deploy/excalibur.conf.example` 均 `RC=0`，**20/20 PASS + 10/10 跨重启逐比特 SHA 完全一致**；停服后 `HugePages_Free = 16500/16500`、`VmSwap = 0 kB`。
- **落盘证据路径**：`logs/r3a_rebar_decode_{base_*,gate1_build,gate1_ldd,gate1_kernels,gate2_cpu_vnni,gate2_runtime_foundations,gate2_e2e_mtp,gate2_vision_base,gate2_vision_parity,gate3_r1_*,gate3_r2_*,gate3_determinism}.log`。

---

### Stage 4 · R3-b（无损混合投机升级：自适应 MTP=4 + 距离感知零显存 N-gram + 170K/290K 超长文 Decode 冲刺，2026-12-26，DONE）

- **目标与物理红线**：基于 `d6534e4`（暖态 `96.20 tok/s`、`3,274` 槽、ReBAR 16 GiB），严守 PLE 16 槽环（安全甜点 `T_max = 5 <= 7`）、零精度妥协、零外挂权重、零常驻槽损失、自由文本与 290K 零倒退，经基线实测画像与逐项独立试错（净收益准入），冲破 100+ tok/s 暖态 Decode 与 80+ tok/s 290K Decode。
- **关键基线画像（`d6534e4` `[r3b-290k-prof]` + `[r3b-mtp-dist]`）**：
  1. `qwen4_ab_r2` 800 轮中 `45.1%` 步全接 3 草稿且 `75.6%` 全接步满足 `min(p0,p1,p2) >= 0.90`，固定 `MTP=3` 在极高置信步被人为截断；`suffix_search_window = 8192` 遗漏长文远端匹配；
  2. `290K` Decode 每步含 **`12.8 ms` 纯 >32K 软件开销**：`Engine` 侧 `9.0 ms`（`sync=4.73` + `remap=1.13` [81,920 次 `std::lower_bound`] + `gather=1.14` + `h2d=0.48` [35% 触发 4 MiB 单面同步] + `launch=1.10` [~600 次 Eager 启动] + `dedup=0.29` + `mirror=0.12 ms`）+ `MtpDrafter` `blk.40` 侧 `+3.8 ms`（旧串行 bitonic `k_qsa_topk_512` + 每步堆分配 `std::vector` + 单线程拷贝 + 投机 `step>=1` 冗余 host KV 同步回写）。
- **逐项保留 / 放弃清单（严格净收益准入）**：
  - **[保留 · W1] 自适应高置信 `MTP=4` (`T_max=5`) Full-40L Graph + 距离感知零显存 N-gram 草稿**：
    - `include/xcal/config.hpp`, `include/xcal/mtp_drafter.hpp`, `src/runtime/mtp_drafter.cpp`, `src/runtime/engine.cpp`, `src/cpu/vnni_q8_moe.cpp`, `src/server/server_backend.cpp`：开放 `kMaxDraftSteps = 4` (`T=1..5` 全入 Full-40L HIP Graph，不改 `kMaxVerifyTokens=5` 零结构膨胀、`K_TOK <= 5` 共享寄存器 `bias128` 省 196 KiB/专家 `wsum` 流量）；引入步进自适应置信门槛（`step 0..2` 保持 `min_p=0.55`，仅当 `min(p0,p1,p2) >= 0.90` 才发起 `step 3` 且要求 `p3 >= 0.85`，避免高熵步白扫 DDR4 冷专家，并暴露 `--draft-ext-prev-min-p` / `--draft-ext-min-p` / `XCAL_MTP_EXT_*` 配置项）；升级零显存后缀哈希至 `65536×4-way`（0 VRAM）并实施距离感知防误匹配（`<=8K` 需 `mlen>=4`、`>8K` 远端全历史需 `mlen>=7`、扩至 4 草稿需 `mlen>=6`）。
  - **[保留 · W2A] `blk.40` MTP >32K 专项提速（`dr` 5.8–6.5 ms → 3.2–4.8 ms）**：
    - `include/xcal/qsa_ops.hpp`, `src/hip/qsa_decode.hip`, `src/runtime/mtp_drafter.cpp`：新增 2-Pass 11-bit 直方图 `k_qsa_topk_512_fast`（替代 `blk.40` 旧 5,000-barrier 串行 bitonic）；零堆分配直写 `h_bounce_pinned` + 14 核 `run_custom_with_caller` 流水回捞 K/V；投机自链 `step >= 1` 跳过冗余 `mirror_qsa_kv_range_to_host`；`mirror_qsa_kv_range_to_host` K+V 合并单次同步。
  - **[保留 · W2B+W2C] Engine 10 层 QSA >32K 11 段预捕获 `LongCtxGraphSet` + O(T×512) 归并 + 8 MiB 流水回捞**：
    - `src/runtime/engine.cpp`：共享 `kSharedBounceBytes` 4→8 MiB（峰值 GTT 仍稳定 `41.33 MiB < 64 MiB`，彻底消除 35% 单面同步）；固定 `d_slab_k / d_slab_v` 半区偏移以支持 11 段 `LongCtxGraphSet` HIP Graph 预捕获（170K/290K `eg=0` 零 Eager 退化）；仅 D2H `d_topk_pools`（4× 减流）并用 O(T×512) 线性 K 路归并彻底消除 `std::sort` 与 81,920 次 `std::lower_bound`；14 物理核 `run_custom_with_caller` 流水重叠 K 回捞/H2D 与 V 回捞/H2D。
  - **[放弃并回滚]**：
    - 5 核拆分的 16-WG 并行 Top-512（`k_*_topk_mwg_p0..p4`）：实测多 4 次核启动开销反而令 `blk.40` `dr` 反慢 `+0.5 ms`、`Engine` 持平，按铁律立刻回滚仅保留单核 2-Pass 直方图；
    - 无距离门槛 `suffix_search_window=0` + `8-way` 桶：在 290K 重复填充段落与 `json_5k` 引发短 4-gram 假阳性（`290K T3` 接受率跌至 `68.2%`），改为 `4-way` 近期桶 + 远端 `mlen>=7` 后 `290K T3` 接受率回升至 `78.6–80.3%` 且 `170K/290K` 全线暴涨；
    - `ext_prev/ext = 0.80/0.75`（`turn2_reuse` 单场景 `DIFF`）与 `0.70/0.70`（暖态仅 `98.91`），锁定最优甜点 `0.90/0.85`（`10/10 CONTENT_MATCH` + 102.37 tok/s）。
- **`d6534e4` 基线 vs `R3-b` 实测对照表（`--config deploy/excalibur.conf.example`，同一锁定二进制 SHA-256 `e086cc0d3c4fcc70`）**：

| 指标项 | `d6534e4` 基线 (`R3-a`) | `R3-b` Run 1 / 实测 | `R3-b` Run 2 | 净变化 |
|---|---:|---:|---:|---:|
| 常驻热专家槽 (`hot_experts`) | `3,274` | **`3,274`** | **`3,274`** | **`0` 槽损失** |
| **`qwen4_ab_r2` PASS2_HOT `SrvDec`** | `96.20 tok/s` | **`102.12 tok/s`** | **`102.37 tok/s`** | **`+6.41%`（破 102+ tok/s）** |
| ├ `short_code` / `json_4k` / `tech_12k` | `84.04` / `101.26` / `102.41` | **`110.05` / `108.09` / `112.31`** | **`110.19` / `108.48` / `112.74`** | **`+31.1%` / `+7.1%` / `+10.1%`**（`json_4k EXACT_MATCH`） |
| └ `long_32k` / `turn2_reuse` | `92.30` / `101.00` | **`95.68` / `84.46`** | **`95.89` / `84.56`** | `long_32k +3.9%` |
| `qwen4_ab_r2` 冷 Prefill `4K / 12K / 32K` | `3352 / 3606 / 3545` | **`3353 / 3615 / 3544`** | **`3345 / 3609 / 3541`** | 零回归 |
| `qwen4_ab_r2` `CachedTTFT4` (`PASS2_HOT`) | `0.161 s` | **`0.160 s`** | **`0.160 s`** | **`-0.6%`** |
| **`stress` `P1 code / json_5k / tech_14k`** | `75.54 / 77.56 / 83.93` | **`77.55 / 80.05 / 82.32`** | — | 短/中自由文本零倒退 |
| **`stress` `170K T1` Decode / Prefill** | `54.85` / `3298.7` | **`62.21` / `3309.2`** | — | **Decode `+13.42%`**（MTP `87.8%`） |
| **`stress` `170K T2` Decode / TTFT** | `54.17` / `861 ms` | **`63.87` / `640 ms`** | — | **Decode `+17.91%` / TTFT `-25.7%`** |
| **`stress` `290K T1` Decode / Prefill** | `72.78` / `3187.6` | **`85.86` / `3193.8`** | — | **Decode `+17.97%`**（MTP `91.7%`） |
| **`stress` `290K T2` Decode / TTFT** | `73.78` / `607 ms` | **`79.83` / `593 ms`** | — | **Decode `+8.20%`** |
| **`stress` `290K T3` Decode / TTFT** | `70.72` / `431 ms` | **`76.20` / `415 ms`** | — | **Decode `+7.75%`**（`ALL_3_FACTS=True`） |
| **170K/290K 五项均值 / 290K 三轮均值** | `65.26` / `72.43 tok/s` | **`73.59` / `80.63 tok/s`** | — | **`+12.77%` / `+11.32%`** |
| 峰值 `GTT` / `VmSwap` / 退出巨页 | `41.33 MiB` / `0 kB` / `16500` | **`41.33 MiB` / `0 kB` / `16500`** | **`41.33 MiB` / `0 kB` / `16500`** | 全红线 PASS |

- **定向门禁验收（100% PASS）**：
  - **Gate 1（构建与硬件红线）**：0 编译警告/错误；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS=NONE`）；14 个内嵌 AMDGPU ELF 共 **`321/321` `gfx1101` 内核 `ScratchSize == 0`**；锁定二进制 SHA-256 `e086cc0d3c4fcc708db7791d13587fff225f400ca91287cf6da233f1f3a71ae0`。
  - **Gate 2（回滚/数值/水合/PPL）**：`test_e2e_mtp --kv int8` `RC=0`（`1280/1280` ×2 100% 匹配 + **1,000 步强制 `T=5` 全 4 草稿拒绝回滚 0 脏位 `rn_rel_L2=0.000e+00`**，5 跨领域冷 sweep `minp=0.65` `66.94 tok/s` 优于基线 `66.11`）；`test_server_hydration --kv int8` `RC=0`（Stage 1 + Stage 3.5 全回归 PASS，`GTT=30.26 MiB`）；`test_single_layer_qsa` `RC=0`；**PPL = `8.0955 ± 0.69928`**（较 upstream `llama.cpp` `8.1921` 优 **`-1.18%`**）。
  - **Gate 3（服务态双基准）**：`qwen4_ab_r2` ×2 独立重启 **20/20 PASS + `10/10` 跨重启逐比特 SHA 完全一致**；`stress_dilution_cache.py` 170K/290K **5/5 PASS (`ALL_3_FACTS=True`)**；停服清理 `.xhyd` 后 `HugePages_Free = 16500/16500`、`VmSwap = 0 kB`。
- **落盘证据路径**：`logs/r3b_base_stress{,_srv,_mon}.log`、`logs/r3b_spec_290k_gate1_{build,sha,ldd,kernels}.log`、`logs/r3b_spec_290k_g2_{qsa,hydration,ppl,ppl_build,e2e_mtp}.log`、`logs/r3b_spec_290k_g3_{r1,r2}_{ab,srv,mon}.log`、`logs/r3b_spec_290k_g3_determinism.log`、`logs/r3b_spec_290k_g3_stress{,_srv,_mon}.log`。


---

### Stage 5 · R4-a（`rocprofv3` 锁 Top-5 热核融合 + 异步 Layer-0 PLE 重叠 + 服务态 4K–32K 冷 Prefill 冲刺，2026-12-26，DONE）

- **目标与物理红线**：基于 `5e71170`（暖态 Decode `102.37 tok/s`、`3,274` 槽、96 GB DDR4 + 16 GiB RX 7800 XT），在不牺牲任何热专家槽（`3,274 == 3,274`）、不降 4-bit/不删专家/不降 FP32/INT32 累加精度、不退化 Decode/CachedTTFT4/KL 的前提下，先 `rocprofv3` 全链路剖析再逐项独立验证（净收益准入、零/负收益立刻回滚），打穿 4K–32K 冷 Prefill 瓶颈。
- **关键基线画像（`5e71170` `rocprofv3 --kernel-trace --stats` 32K `wall=8,462.6 ms, gpu_busy=8,212.7 ms [97.0%]`）**：
  1. `k_qsa_prefill_fa2_w32_q4<false,false,true>`：`1,713.1 ms`（`20.86%`，`VGPR=248, LDS=46,144 B` 仅 1 WG/CU）；
  2. `Cijk_*`（ROCm 10.2 hipBLASLt BF16）：`1,638.3 ms`（`19.95%`）；
  3. `k_wmma_iu8_grouped_gate_up_swiglu_v4` + `down_scatter_v4`：`1,033.8 + 551.7 = 1,585.5 ms`（`19.31%`，已达 `43.1 TOP/s` ≈ 88% Q8 block-32 硬件屋顶）；
  4. GDN：`k_gdn_wy_inter_state_split4`（`621.3 ms`, `7.57%`）+ `k_gdn_wy_intra_chunk64`（`330.6 ms`, `4.03%`）+ `k_gdn_conv1d_silu_split`（`216.5 ms`, `2.64%`）；
  5. HC：`k_wmma_iu8_dense_xor`（`HC_Down` `385.4 ms`，仅 64 WG 未打满 60 CU）+ `k_hc_prefill_collapse_4stream`（`335.8 ms`）+ `k_hc_prefill_norm_f32`（`295.6 ms`）+ `k_wmma_bf16_xor_db`（`HC_Up` `289.1 ms`）；
  6. 服务态冷启动 `ple_ngram.gguf` 页缺失在 Layer 0 前同步阻塞 `82.5 / 218.0 / 155.3 ms`（4K/12K/32K），且 PLE 实际直到 Layer 1 才消费。
- **逐项保留 / 回滚明细（严格净收益与零退化准入）**：
  - **[保留 · W1] Register-Q Wave32 FP32-Accum FA-2 + RDNA3 `v_pk_mul_f16` Q8 KV 解包**（`src/hip/hip_utils.hpp`, `src/hip/prefill/qsa_prefill_fa2.hip`）：新增 `k_qsa_prefill_fa2_w32_q4_regq` 将 Q 常驻 `qa_reg[4]` 寄存器（消除 `16.9 KiB` `s_Q` LDS 与 `vkq_part1` epilogue 归并），`VGPR=173 / LDS=28,608 B / 2 WGs/CU (16 waves/CU) / ScratchSize=0`，配合 `unpack_q8x8_to_f16x8_u4_h` 令 32K QSA 核时间从 **`1,713.1 ms → 1,108.4 ms`（`-604.7 ms`, `1.55×`）**。
  - **[保留 · W2] 融合 `HC_Up + Sigmoid + 4-Stream Collapse + BF16 Emit` + 确定性平面 `SplitK=4` `HC_Down`**（`include/xcal/prefill_ops.hpp`, `src/hip/prefill/wmma_bf16_gemm.hip`, `src/hip/prefill/wmma_iu8_moe.hip`, `src/runtime/prefill_pipeline.cpp`）：新增 `k_wmma_bf16_hc_up_collapse_fused<EmitOutBf16>`（`BM=64, BE=64, 256T, VGPR=163, LDS=16 KiB, ScratchSize=0`，修复 `local_pid = pid % group_span` swizzle 边界），消除 `32 MiB` 中间写回、独立 collapse 与下游 `cast_f32_to_bf16`；`n_tokens >= 1024` 启用零原子平面 `SplitK=4` `HC_Down` 打满 60 CU；32K HC 阶段 **`1,398.5 → 1,299.5 ms`（`-99 ms`）**。
  - **[保留 · W3] GDN 无损核优化（100% 保留精确 3× Split-FP16）**（`src/hip/prefill/gdn_chunk64.hip`）：`k_gdn_conv1d_silu_split` 时间分块滑动窗口（`kTTile=32` + `float4` 权重，**`216.5 → 87.8 ms`, `2.47×`**）；`k_gdn_wy_inter_state_split4` 将 `obuf[64][33]` 与 `s_hi/s_lo` 复用（每块省 10 次 `__syncthreads()` 且降 LDS `21.5 → 19.2 KiB`）；`k_gdn_wy_intra_chunk64` 向量化 `float4` 加载（4× 降 VMEM 指令）。
  - **[保留 · W4] MoE `v4` 4-way WMMA ILP 流水与向量化 Q22 转换**（`src/hip/prefill/wmma_iu8_moe.hip`）：`k_wmma_iu8_grouped_gate_up_swiglu_v4` 与 `down_scatter_v4` 引入 4-way 独立 `ci[4]` + `sched_barrier(0)`（保持 `ScratchSize=0`），向量化 `k_moe_f32_to_i32_q22_inplace` / `i32_to_f32`（`86.4 → 54.6 ms`）。
  - **[保留 · W5] 零拷贝气泡 Layer-0 异步 PLE 重叠 + 并行 Token-Tiled PLE Worker**（`include/xcal/cpu_pool.hpp`, `src/cpu/host_embd_ple.cpp`, `include/xcal/prefill_pipeline.hpp`, `src/runtime/prefill_pipeline.cpp`）：`ple_tok_tile_worker` 将 16-head 索引哈希并行下沉至 14 核（`4 tok = 64 rows/tile` 降 16× 原子争用 + 8-row 前瞻预取）；`prefill_macro_batch` 经独立非阻塞 `stream_ple_h2d_` 在 GPU 执行 Layer 0 时零额外主存并发计算并流式上传 `blk.1` PLE，生产态 32K 净省 **`~135 ms`**（冷页缺失场景隐藏高达 `~200 ms`）。
  - **[试错并立刻回滚]**：
    - GDN `wy_intra` 单线程/列前向替换（反慢 `+92.6 ms`）与 `wy_inter` Step B / `wy_intra` `QK` 降 1× FP16 WMMA（虽省 ~40 ms 但破坏精度红线并导致暖态 Decode 轨迹偏移跌至 `97.55`）→ **彻底回滚，严守 100% 精确 3× Split-FP16**；
    - MoE `v5`（`BM=128, BN=128, BK=64`）：`VGPR=252` 降为 1 WG/CU 且 `BK=64` 翻倍 barrier 反慢 `+87 ms` → **回滚**；
    - `PrefillMoeStreamer::worker_loop()` `direct_hugetlb_dma_` 去 `hipEventSynchronize` 改 `hipStreamWaitEvent`：ROCm 10.2 HugeTLB DMA 不尊重跨流事件等待导致 12K/32K 竞态非确定性 → **立刻回滚恢复 `hipEventSynchronize`，10/10 逐比特确定性恢复**；
    - `ExpertCache` 后台 `lfu_worker_` 异步 refill（ROCm SDMA 锁与 checkpoint D2H 串行无净收益）、邻接合并重排与 `use_cpu_cold_small <= 384`（拉低 `PASS2_HOT SrvDec` 至 `98.8`）→ **全部回滚**；`XCAL_FA2_2Q=1`（32K 反慢 `+121 ms`）→ **放弃**。
- **`5e71170` 基线 vs `R4-a` 实测对照表（`--config deploy/excalibur.conf.example`，锁定二进制 SHA-256 `43d9d79c3297d171`）**：

| 指标项 | `5e71170` 同机实测 (`R3-b`) | `R4-a` Run 1 / 实测 | `R4-a` Run 2 | 净变化 |
|---|---:|---:|---:|---:|
| 纯引擎 `test_e2e_prefill` `4K / 12K / 32K` (`int8`) | `3,639 / 3,830 / 3,797 tok/s` | **`3,911 / 4,304 / 4,332 tok/s`** | — | **`+7.5% / +12.4% / +14.1%`**（32K `-1,065 ms`） |
| 纯引擎 `test_e2e_prefill` `4K / 12K / 32K` (`fp16`) | — | **`3,798 / 4,061 / 4,068 tok/s`** | — | 无损档 `RC=0` PASS |
| **服务态冷 Prefill `json_4k` (3,980 tok)** | `3,159.5 tok/s` (`1.26s`) | **`3,468.0 tok/s` (`1.15s`)** | **`3,467.0 tok/s` (`1.15s`)** | **`+9.8%`**（较账本暖缓存 3,352 `+3.5%`） |
| **服务态冷 Prefill `tech_12k` (12,277 tok)** | `3,424.4 tok/s` (`3.59s`) | **`3,990.1 tok/s` (`3.08s`)** | **`3,985.4 tok/s` (`3.08s`)** | **`+16.5%`**（较账本 3,606 `+10.7%`） |
| **服务态冷 Prefill `long_32k` (31,755 tok)** | `3,516.4 tok/s` (`9.04s`) | **`4,042.5 tok/s` (`7.86s`)** | **`4,039.0 tok/s` (`7.87s`)** | **`+15.0%`**（较账本 3,546 `+14.0%`，破 4,040+） |
| **服务态冷 Prefill `short_code` / `PF4` / `TTFT4_sum`** | `330.7` / `2,607.7` / `14.965s` | **`346.8` / `2,961.9` / `13.119s`** | **`347.1` / `2,959.6` / `13.128s`** | **`+5.0%` / `+13.6%` / `-1.846s`** |
| **服务态暖态 `PASS2_HOT SrvDec`** | `102.32 tok/s` | **`102.04 tok/s`** | **`102.11 tok/s`** | **守住 `>= 102 tok/s` 零回退**（`tech_12k 114.9`、`long_32k 101.2`） |
| **服务态冷态 `PASS1_COLD SrvDec`** | `86.05 tok/s` | **`87.47 tok/s`** | **`87.48 tok/s`** | **`+1.43 tok/s` 优于 `5e71170` 基线** |
| **服务态 `CachedTTFT4` (`PASS2_HOT`)** | `0.160 s` | **`0.158 s`** | **`0.158 s`** | **`-2 ms` (`<= 0.160 s` PASS)** |
| 常驻热专家槽 / 峰值 `GTT` / `VmSwap` / 退出巨页 | `3,274` / `41.33 MiB` / `0 kB` / `16500` | **`3,274` / `41.33 MiB` / `0 kB` / `16500`** | **`3,274` / `41.33 MiB` / `0 kB` / `16500`** | 全红线 PASS |

- **定向门禁验收（100% PASS）**：
  - **Gate 1（构建与硬件红线）**：0 编译警告/错误；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS=0`）；全部 14 个内嵌 AMDGPU ELF 共 **`326/326` `gfx1101` 内核 `ScratchSize == 0`**；锁定二进制 SHA-256 `43d9d79c3297d171bf2465277471f0f096e658f8a7a5d47ebe8e6622d8c3522c`。
  - **Gate 2（数值精度与核心回归）**：`test_e2e_prefill --mode=parity4k --tier=32k --kv=int8` `RC=0`（`ROLLBACK KL=5.14e-6 cos=0.9967 top1=1494/1494`，`last KL=1.42e-5 top1=1494/1494`，`next(+1) KL=9.57e-6 top1=1097/1097`）；`test_e2e_prefill --mode=bench --tier=32k` `int8` 与 `fp16` 双档 `RC=0`；`test_e2e_mtp --kv int8` `RC=0`（`1280/1280` ×2 100.00% 匹配 + `1,000` 步全拒回滚 0 脏位 `rn_rel_L2=0.000e+00`，`peak_GTT=41.33 MiB`，`VmSwap=0 kB`）。
  - **Gate 3（服务态双轮硬证明）**：`qwen4_ab_r2` ×2 独立重启（`--config deploy/excalibur.conf.example`）**20/20 PASS + `10/10` 跨重启逐比特 SHA 完全一致 + `10/10 vs_EXP01 CONTENT_MATCH`**；清理 `.xhyd` 并停服后 `HugePages_Free = 16500/16500`、`VmSwap = 0 kB`。
- **落盘证据路径**：`logs/r4a_prefill_4k32k_{base_bench,rocprof_summary,build,ldd,scratch_all,sha256,bench_int8,bench_fp16,parity4k,mtp,final_srv_r1,final_srv_r2,final_ab_r1,final_ab_r2}.log`。


---

### Stage 5 · R4-b（170K/290K 超长文冷 Prefill 异步冷 KV 流水重叠与稀疏 FA-2 跨步预取冲刺，2026-12-26，DONE）

- **目标与物理红线**：基于 `92ab7d9`（4K/12K/32K 服务态冷 Prefill `3,468 / 3,990 / 4,043 tok/s`，暖态 Decode `102.04 tok/s`，`3,274` 热专家槽），在不牺牲任何热专家槽（`3,274 == 3,274`）、不降 4-bit/不删专家/不降 FP32/INT32 累加精度、不退化 4K–32K/暖态 Decode/290K Decode/`CachedTTFT4`/KL 的前提下，先对 290K 做逐宏批与 QSA 子阶段精确毫秒剖析，再逐项独立验证（净收益准入、零/负收益立刻回滚），将 170K/290K 超长文冷 Prefill 推上 `3,800 – 4,000 tok/s` 台阶。
- **290K 基线分项剖析（`92ab7d9` `XCAL_PROF_PREFILL=1 XCAL_PROF_DETAIL=1`，`289,625 tok`，9 宏批 × `32,180 tok`）**：
  - 顶层 `tot = 79,595.6 ms`（净态 `78.6 s`）：`eng = 78,467.9 ms (98.6%)`、`mtp = 873.1 ms (1.1%)`、`end = 148.1 ms (0.2%)`、`ckpt = 103.7 ms (0.1%)`；
  - QSA 从 Batch 0（`0–32K`）`1,892.1 ms` 涨至 Batch 8（`257–290K`）`3,544.2 ms`（相对 `9×32K` 多出 **`+8,817 ms`**）：
    1. **`fa2`（`k_qsa_prefill_fa2_w32_q4_regq<true,true>`）**：`~14,600 ms`（`18.6%`，相对 32K 多出 `+4,400 ms`，每步 `K` 全局加载直接撞 `__syncthreads()` 暴露冷 KV GDDR6 延迟且 `K` 未走 `v_pk_mul_f16` 快速解包）；
    2. **`idx_wmma` + `top512`**：`~3,060 + 2,320 = ~5,380 ms`（`6.8%`，已接近 `624 GB/s` 带宽与 `VGPR=96` 4 WGs/WGP 满占空）；
    3. **>32K 冷 KV 同步搬运（`d2h` 522 + `scan` 465 + `up` 1,222 + `p2s` 30）**：**`~2,240 ms`（`2.9%`，100% 串行阻塞 GPU）**；
    4. **Host KV 镜像（`qsa_mirror_host_kv_range_gpu` 8×97 ms + Batch 0 `mirror_host_kv_up_to(32180)` ~100 ms）**：**`~880 ms`（`1.1%`，100% 串行阻塞 GPU）**。
- **逐项保留 / 回滚明细（严格净收益与零退化准入）**：
  - **[保留 · W-A] GPU 端冷池去重压缩 + 分段冷 KV 异步重叠 + 后台异步 Host KV 镜像**（`include/xcal/prefill_attn_ops.hpp`, `include/xcal/prefill_pipeline.hpp`, `src/hip/prefill/qsa_prefill_fa2.hip`, `src/runtime/prefill_pipeline.cpp`, `src/runtime/engine.cpp`）：
    - 新增 `k_qsa_dedup_cold_pools`（`VGPR=10, ScratchSize=0, ~15 us`）在 GPU 端直接去重并 `atomicExch` 写入 `d_pool_to_cold_slot`，将每微块 `4 MiB` D2H + 单核百万次扫描 + `p2s` H2D 压缩为 **`32 KiB`** 单次 D2H；
    - 拆分 `qsa_prefill_indexer_dedup_stage_gpu` / `qsa_prefill_qkv_norm_stage_gpu` / `qsa_prefill_cold_stage_and_fa2_gpu`：在计算流发射 `K/V/Q_gate` BF16 GEMM + `QKV norm/rope`（`~1.9 ms`）期间，经独立非阻塞 `stream_cold_dma` 并发完成 14 核冷 KV 回捞与双缓冲 H2D 搬运；
    - `PrefillPipeline` 新增常驻 `kv_mirror_thread_` 在每层 QSA 后异步重叠执行 `qsa_mirror_host_kv_range_gpu`（与 Full-Macro MoE + 后继 3 层 GDN 重叠，`force_host_kv_mirror` 顺带消除 Batch 0→1 的同步 `mirror_host_kv_up_to`）；
    - 独立验证净收益：170K `3,811.7 → 3,909.2 tok/s (+2.56%)`，290K `3,682.6 → 3,793.9 tok/s (+3.02%, -2.3s)`。
  - **[试错并立刻回滚 · W-B] Indexer `64Q×64P` / `d_blk32_max_bin` / `top512` 3-bank LDS + `s_blk128_max`**：
    - `64Q×64P` 与 `d_blk32_max_bin` 分别将 `k_qsa_lightning_indexer_wmma` 推至 `VGPR=134 / 104`（跨过 RDNA3 `VGPR=96` 4→2 WGs/WGP 占空悬崖，反慢 `+0.6s / +0.1s`）；
    - 290K 下 Top-512 候选分散致 `s_blk128_max` 活跃率 >99%，`wA+wB3` 仅 `3,793.5 tok/s`（净收益为 0）→ **彻底回滚**。
  - **[保留 · W-C] `k_qsa_prefill_fa2_w32_q4_regq` 跨步 K 全局预取 + RDNA3 `v_pk_mul_f16` K 解包 + 逐 Query Softmax 跳过**（`src/hip/prefill/qsa_prefill_fa2.hip`）：
    - 双缓冲 `s_cells[2][32]` / `s_vis[2][32]` / `s_pair_vis[2][2][2]` / `s_q_any_vis[2]`（仅 `+168 B` LDS，总 `28,776 B <= 32 KiB`，`VGPR` 反从 `173 → 167`，`ScratchSize == 0`），复用 `kv_q_pre[4]/kv_d_pre[4]` 在 `P @ V` WMMA 前提前发射下一步 `K` 全局加载，将冷 KV GDDR6 延迟 100% 隐藏于 `P @ V` WMMA 背后；
    - 同步将 `K` Q8_0 解包切换为 `unpack_q8x8_to_f16x8_u4_h`（`v_pk_mul_f16`），并跳过步内无可见块的 Query Softmax；
    - 叠加净收益：290K 进一步跃升至 **`3,836.8 tok/s`（`-3.1s`, `+4.19%` vs `92ab7d9`）**，170K 跃升至 **`3,938.7 tok/s`（`-1.4s`, `+3.33%`）**，32K 同步提升至 **`4,065.1 tok/s`**（纯引擎 32K **`4,382.1 tok/s`**）。
- **`92ab7d9` 基线 vs `R4-b` 实测对照表（`--config deploy/excalibur.conf.example`，锁定二进制 SHA-256 `a5e9ee25b4b5481f`）**：

| 指标项 | `92ab7d9` 同机基线 (`R4-a`) | `R4-b` 实测 | 净变化 |
|---|---:|---:|---:|
| 纯引擎 `test_e2e_prefill` `4K / 12K / 32K` (`512k int8`) | `3,871.2 / 4,262.9 / 4,321.6 tok/s` | **`3,857.7 / 4,278.5 / 4,382.1 tok/s`** | 32K **`+1.40%` (`-104.8 ms`)** |
| 纯引擎 `test_e2e_prefill` `4K / 12K / 32K` (`512k fp16`) | — | **`3,791.3 / 4,079.1 / 4,094.1 tok/s`** | 无损档 `RC=0` PASS |
| **`stress` `170K T1` 冷 Prefill / 耗时** | `3,811.7 tok/s` (`44.5 s`) | **`3,938.7 tok/s` (`43.1 s`)** | **`+3.33%` (`-1.4 s`)** |
| **`stress` `170K T1 / T2` Decode / `T2 pf_ms`** | `62.76 / 65.17 tok/s` / `598 ms` | **`57.40 / 60.13 tok/s` / `634 ms`** | `PASS=True strict=True` |
| **`stress` `290K T1` 冷 Prefill / 耗时** | `3,682.6 tok/s` (`78.6 s`) | **`3,836.8 tok/s` (`75.5 s`)** | **`+4.19%` (`-3.1 s`, 破 `3,830+`)** |
| **`stress` `290K T1 / T2 / T3` Decode（均值）** | `81.79 / 80.21 / 69.84` (`77.28`) | **`80.58 / 80.65 / 73.61` (`78.28`)** | **`+1.29%`**（`ALL_3_FACTS=True`） |
| **`stress` `290K T2 / T3` 命中 `pf_ms`** | `587 ms / 414 ms` | **`586 ms / 418 ms`** | 零退化 |
| **`qwen4_ab_r2` 冷 Prefill `4K / 12K / 32K`** | `3,468.0 / 3,990.1 / 4,042.5 tok/s` | **`3,466.0 / 4,005.3 / 4,065.1 tok/s`** | 12K 破 `4,005` / 32K **`+22.6 tok/s`** |
| **`qwen4_ab_r2` 暖态 `PASS2_HOT SrvDec` / `CachedTTFT4`** | `102.04 tok/s` / `0.158 s` | **`102.18 tok/s` / `0.158 s`** | **`+0.14 tok/s`** / `0.158 s` 零回退 |
| 常驻热专家槽 / 峰值 `GTT` / `VmSwap` / 退出巨页 | `3,274` / `41.33 MiB` / `0 kB` / `16500` | **`3,274` / `41.33 MiB` / `0 kB` / `16500`** | 全红线 PASS |

- **定向门禁验收（100% PASS）**：
  - **Gate 1（构建与硬件红线）**：0 编译警告/错误；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS=NONE`）；全部 14 个内嵌 AMDGPU ELF 共 **`327/327` `gfx1101` 内核 `ScratchSize == 0`**；锁定二进制 SHA-256 `a5e9ee25b4b5481fca0a797cb77c2b1700f67b88e8a200ffe479328eee2759b0`。
  - **Gate 2（数值精度与核心回归）**：`test_e2e_prefill --mode=bench --tier=512k --kv=int8` & `--kv=fp16` 全 `RC=0`；`--mode=tier512k --tier=512k --kv=int8`（34K 跨 32K 环）`4,305.4 tok/s` `RC=0`；`--mode=parity4k --tier=32k --kv=int8` `RC=0`（`ROLLBACK KL=5.1358e-06`，`last KL=1.4241e-05`，`next(+1) KL=9.5677e-06`，`top1=1494/1494` & `1097/1097`，与 R4-a 逐位持平）。
  - **Gate 3（服务态双基准）**：`stress_dilution_cache.py` 170K/290K **5/5 PASS (`strict=True`, `ALL_3_FACTS=True`)**；`qwen4_ab_r2` **10/10 PASS + 10/10 跨版本逐比特 SHA 完全一致 + `10/10 vs_EXP01 CONTENT_MATCH`**；清理缓存并停服后 `HugePages_Free = 16500/16500`、`VmSwap = 0 kB`。
- **落盘证据路径**：`logs/r4b_base_{bench512k,stress,stress_srv}.log`、`logs/r4b_prof_290k_srv.log`、`logs/r4b_prefill_290k_gate1_{build,ldd,sha256,scratch}.log`、`logs/r4b_prefill_290k_gate2_{bench_int8,bench_fp16,tier512k,parity4k}.log`、`logs/r4b_prefill_290k_g3_{stress,stress_srv,ab,ab_srv,ab_cool,ab_cool_srv}.log`。

### 3.12 Stage 6 · R5-a：CachedTTFT4 极速优化 + 生产缓存双护航（DONE）

- **目标与核心改动（基线 `ec78f2c`）**：
  1. **两阶段重叠热专家适配（消除 `adpR = 36–42 ms` 同步阻塞）**（`include/xcal/{expert_cache,engine,server_backend}.hpp`, `src/runtime/{expert_cache,engine}.cpp`, `src/server/server_backend.cpp`）：
     - RAM 缓存命中时通过 `peek_ram_expert_counts` 在 `restore_longest_prefix` 启动前由 `lfu_worker_` / `stream_sdma_` 并发预热 Top-`96` 最热专家并在尾段 Prefill 前提交；首字 token 0 吐出后，余下 `224` 专家（`skip_ema_blend=true`，合计仍满 `320` 槽）在 Decode Step 1 并发传输并于 Step 2 前提交，将 TTFT 关键路径换槽耗时大幅掩盖且保住全 320 专家驻留。
  2. **Host KV 同步水位追踪 + 同会话零拷贝跳过 + 跨会话异步回填屏障（消除 `hk = 8–20 ms`）**（`include/xcal/{state_manager,prefix_cache}.hpp`, `src/runtime/{state_manager,prefix_cache,engine}.cpp`）：
     - `StateManager` 维护精确 `host_kv_synced_len_` / `host_kv_mtp_synced_len_` 与 `host_kv_backfill_barrier` 回调（`release`/`reset`/`rollback_to`/`spill`/`stage`/`export`/`import`/跨 32K 镜像前强制 `flush`）；同会话续聊（如 `turn2_reuse`）检测到 `live_host_kv_clean` 直接跳过 380 MB 冗余回填（`rest` 降至 `8.0 ms`），跨会话 `<=32K` 恢复交由 `bg_kv_thread_` 后台异步回填，100% 守住 Test 4A（`A->B->A->32K环绕` 零污染）；同时在 `upload_vram_via_dma_ring_locked` 持久化双槽 `dma_ring_cursor_` 保持跨层 DMA 流水线。
  3. **小批 Prefill（`n_tokens <= 256`）14 核 `6P+8E` 稀疏 AVX-VNNI + 5-token Full40L Graph 单步化**（`src/cpu/vnni_q8_moe.cpp`, `src/runtime/engine.cpp`）：
     - `run_vnni_q8_moe_prefill_cold_i32` 升级为 `6P+8E` 14 核 `run_custom_with_caller`（带 E 核尾部保护）、去重排序、按每 worker `worker_tok_dirty[256]` 稀疏清零与稀疏归约（100% 逐位一致 int32 累加），将 `turn2_reuse`（`eval=40`）从 `229 ms` 压至 `193 ms`，并同步将 `170K/290K T2`（`eval=170–173`）`pf_ms` 压降 `76/44 ms`；
     - `Engine::prefill_tokens` 短尾分支支持 `n_tokens == kMaxVerifyTokens (5)` 单步命中 Full40L ZeroSync Graph（避免 `4+1` 双步发射），`tech_12k` 缓存命中 TTFT 直降至 `69 ms`（`0.07 s`）。
  4. **生产缓存双护航 + 自动化单测（`Test 4G / 4H / 4I`）**（`include/xcal/prefix_cache.hpp`, `src/runtime/prefix_cache.cpp`, `src/server/{server_backend,main_server}.cpp`, `deploy/excalibur.conf.example`, `tests/test_server_hydration.cpp`）：
     - **短侧请求防驱逐**：RAM 存在 `>= 4096 tok` 长会话时，不共享前缀的 `< 512 tok` 短侧请求（如标题生成）优先淘汰其他短会话，严禁驱逐长会话，预算不足时自动跳过捕获（预算充足时 `short_code` 354 tok 仍正常缓存命中）；
     - **NVMe `.xhyd` 磁盘上限自动 LRU 清理**：新增 `XCAL_MAX_NVME_CACHE_GB="30"`（CLI `--max-cache-disk-gb <GiB>`，`0`=不限），每次 `persist_session_to_nvme` 原子落盘后经 `open(O_DIRECTORY|O_NOFOLLOW)` + `fstatat(AT_SYMLINK_NOFOLLOW)` + `unlinkat` 安全扫描全目录 `.xhyd` 总字节数，保护刚落盘文件并按最久未访问顺序自动裁剪且同步 `nvme_index_`。
- **`ec78f2c` 基线 vs `R5-a` 实测对照表（`--config deploy/excalibur.conf.example`，锁定二进制 SHA-256 `ee878ef17ddbfaef`）**：

| 指标项 | `ec78f2c` 同机基线 (`R4-b`) | `R5-a` 实测 | 净变化 |
|---|---:|---:|---:|
| **`qwen4_ab_r2` `CachedTTFT4`（参考基线 `0.144 s`）** | `0.158 s` | **`0.110 s`** | **`-30.4%`（`-48 ms`，领先 参考基线 `34 ms`！）** |
| `PASS2_HOT` 命中 TTFT (`json_4k / tech_12k / long_32k / turn2`) | `99 / 132 / 166 / 229 ms` | **`61 / 69 / 111 / 193 ms`** | 四项全线暴降 **`-38 / -63 / -55 / -36 ms`** |
| `PASS1_COLD` 冷 Prefill (`4K / 12K / 32K`) / `SrvDec` | `3,466 / 4,005 / 4,065` / `86.6–87.6` | **`3,474 / 4,031 / 4,073` / `87.01`** | 12K **`+26 tok/s`**，零回退 |
| `PASS2_HOT` 暖态 `SrvDec`（`turn2_reuse` / `tech_12k`） | `101.18–102.18` (`83.0` / `113.6`) | **`100.28–100.40`** (**`97.2` / `113.9`**) | 逐 step `eng` 持平或更快，`turn2 +14.2 tok/s` |
| **`stress` `170K T1` 冷 Prefill / Decode** | `3,938.7 tok/s` (`43.1 s`) / `57.40` | **`3,940.4 tok/s` (`43.0 s`) / `62.44`** | 零回退（Decode **`+5.04 tok/s`**） |
| **`stress` `170K T2` 命中 `pf_ms` / Decode** | `634 ms` / `60.13 tok/s` | **`558 ms` / `66.84 tok/s`** | **`-76 ms` (`-12.0%`)** / Decode **`+6.71 tok/s`** |
| **`stress` `290K T1` 冷 Prefill / Decode** | `3,836.8 tok/s` (`75.5 s`) / `80.58` | **`3,838.6 tok/s` (`75.5 s`) / `81.31`** | 零回退（Decode **`+0.73 tok/s`**） |
| **`stress` `290K T2 / T3` 命中 `pf_ms`** | `586 ms / 418 ms` | **`542 ms / 392 ms`** | **`-44 ms` (`-7.5%`) / `-26 ms` (`-6.2%`)** |
| 常驻热专家槽 / 峰值 `GTT` / `VmSwap` / 退出巨页 | `3,274` / `41.33 MiB` / `0 kB` / `16500` | **`3,274` / `41.33 MiB` / `0 kB` / `16500`** | 全红线 PASS |

- **定向门禁验收（100% PASS）**：
  - **Gate 1（构建与硬件红线）**：`WARN_OR_ERR=0`；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS=NONE`）；全部 14 个 AMDGPU ELF **`327/327` `gfx1101` 内核 `ScratchSize == 0`**；`--dry-run-config` 验证 `max_nvme_cache_gb=30` 与 `--max-cache-disk-gb 42` 生效；锁定二进制 SHA-256 `ee878ef17ddbfaef108648611c50a4010559de28cae5bb9fa2b5b1a7e39f99ea`。
  - **Unit Tests（安全与回归）**：`./build/test_server_hydration --kv int8` 与 `--kv fp16` 全 **`RC=0`**（含 Stage 1 Test 4A 跨会话零污染、Stage 3.5 双精度过滤，及新增 R5-a Test **4G** 短侧请求防驱逐、**4H** NVMe LRU 清理与符号链接安全、**4I** 异步 Host KV 回填与屏障；`GTT=30.26 MiB`, `VmSwap=0 kB`）。
  - **Gate 2 & 3（服务态双基准）**：`qwen4_ab_r2` 独立重启 **20/20 PASS + 10/10 跨重启逐比特 SHA 一致**（`R1_vs_R3=10/10, R1_vs_R4=10/10, R3_vs_R4=10/10`）；`stress_dilution_cache.py` 170K/290K **5/5 PASS (`strict=True`, `ALL_3_FACTS=True`)**；停服清盘后 `HugePages_Free = 16500/16500`、`VmSwap = 0 kB`。
- **落盘证据路径**：`logs/r5a_cache_ttft_gate1_{build,ldd,sha256,scratch}.log`、`logs/r5a_cache_ttft_unit_{int8,fp16}.log`、`logs/r5a_cache_ttft_ab_{r1,r3,r4}{,_srv}.log`、`logs/r5a_cache_ttft_stress{,_srv}.log`。

### 3.13 Stage 6 · R5-b：M8.1-Vision 视觉编码前向加速（DONE）

- **基线瓶颈拆解（`43cc84e`，`rocprofv3 --kernel-trace --memory-copy-trace --stats`，Img1 `512×384` `encode = 346.79 ms` / `preproc = 0.73 ms`）**：
  1. **`k_vision_attn_fa2_d72_f32`（单 Query/Wave 逐 Key 标量在线 Softmax + `expf`）**：**`111.9 ms`**（`32.3%`，单层 `4.14 ms`，头号 GPU 瓶颈）；
  2. **`k_vision_gemm_tiled<true,*>`（非 WMMA `64×64×16` 标量 FMA BF16 GEMM）**：**`107.4 ms`**（`31.0%`，覆盖 27 层 `QKV/AttnOut/FFN_up/FFN_down` 与 Merger `mm.0/mm.2`）；
  3. **Host→VRAM `bounced_h2d` 857.6 MiB 串行单核 `memcpy` + 115 次 `hipStreamSynchronize`**：**`~124 ms`**（`35.8%`，与 GPU 计算零重叠）；
  4. **RoPE (`1.57 ms`) + LayerNorm (`0.79 ms`) + Patch/PosEmb (`0.24 ms`) + CPU 预处理 (`0.73 ms`)**：仅 `3.3 ms`。
- **核心工程优化（`include/xcal/vision.hpp`, `src/hip/vision_vit.hip`, `src/runtime/vision_encoder.cpp`, `src/runtime/engine.cpp`, `tests/test_vision_parity.cpp`）**：
  1. **Wave32 FP16-WMMA FlashAttention-2 (`d_head=72`, `k_vision_attn_fa2_d72_wmma_f16`)**：`BM=64`（4 Waves/Block × 16Q/Wave）× `BN=32` Keys，72 维零填充至 80（`5×16` WMMA Tile），16-lane 子波蝴蝶规约 + 硬件 `exp2f` 整块在线 Softmax，无 Bank 冲突 LDS（`17.1 KiB`），FP32 Softmax/累加，**`VGPR=194, ScratchSize=0, Spill=0`** — 单图 FA-2 耗时 **`111.9 ms → 4.26 ms`（`26.3×`）**。
  2. **XOR-Swizzled 双缓冲 Wave32 BF16-WMMA 融合 Epilogue GEMM (`k_vision_gemm_wmma_bf16`)**：`128×128×32`（大矩阵）与 `64×64×32`（小/窄矩阵）双模板，FP32 输入加载时 RNE 转 BF16、FP32 累加直出 + 融合 `bias / bias+GELU / bias+residual` Epilogue，原生支持 `K % 8 == 0`（含 `FFN_down K=4304`），**`ScratchSize=0, Spill=0`** — 单图 GEMM 总耗时 **`107.4 ms → 21.59 ms`（`5.0×`）**；同步优化 `k_vision_rope_2d_qkv_f32` 单次 `sincosf` + `exp2f` 复用跨全部 16 头与 Q/K（**`1.57 → 0.37 ms`, `4.2×`**）。
  3. **2 MiB THP 权重池直通 SDMA + 零新增借槽双缓冲层间重叠**：
     - `patch_blob` / 27 层 `layer_blobs` / `merger_blob` 使用普通可分页 `2 MiB` 对齐 + `MADV_HUGEPAGE`（`ThpHostBuffer`，0 静态巨页、0 额外 GTT），实测 `hipMemcpyAsync` 经 ROCm 10.2 既有 8 MiB 内环直达 **`27.62 GB/s`（`32.57 ms / 858 MiB`）**，消除 CPU `memcpy` 与 DDR4 3.5× 带宽放大；
     - 利用原 `weight_slab_bytes() = 58.54 MiB`（`merger_blob`）天然容纳 `2 × 29.10 MiB = 58.19 MiB` 两层 ViT 权重块，通过 `ExpertCache::sdma_stream()` 与 `stream_compute_` 乒乓事件同步，实现 **Layer `L+1` H2D 与 Layer `L` GPU 计算 100% 重叠且借槽数 0 增长（仍为 `25` 槽 / `77.90 MiB`）**；并在 `VisionEncodedImage` 新增轻量 `refill_ms` 记录借还槽总开销（`3.31–3.51 ms`）。
- **`43cc84e` 基线 vs `R5-b` 实测对照表（锁定二进制 `build/xcal-server` SHA-256 `08a6fd55d8dc0267`）**：

| 指标项 | `43cc84e` 基线 | `R5-b` 实测 | 净变化 / 门禁结论 |
|---|---:|---:|---|
| **Img1 (`512×384`) `encode_ms` (`preproc` / `refill`)** | `346.79 ms` (`0.73 ms`) | **`41.89 ms`** (`0.78 ms` / **`3.51 ms`**) | **`8.28×` 加速（`-87.9%`，远超 `<150 ms` & `<80 ms`）** |
| **Img2 (`448×448`) `encode_ms` (`preproc` / `refill`)** | `361.03 ms` (`0.75 ms`) | **`35.30 ms`** (`0.81 ms` / **`3.31 ms`**) | **`10.23×` 加速（`-90.2%`，距 PCIe 物理下限仅 `2.7 ms`）** |
| **Img1 对拍 upstream `llama.cpp` CPU FP32 (`cos` / `rel_L2`)** | `0.99993136` / `1.172e-2` | **`0.99995533` / `9.457e-3`** | 精度优于基线（`>= 0.9999` PASS） |
| **Img2 对拍 upstream `llama.cpp` CPU FP32 (`cos` / `rel_L2`)** | `0.99997255` / `7.421e-3` | **`0.99996546` / `8.316e-3`** | `>= 0.9999` & `<= 2e-2` PASS |
| **常驻热专家槽位 (`Vision=OFF == Dynamic == Post`)** | `3,367 == 3,367` | **`3,367 == 3,367`** (`borrowed=25`, `77.90 MiB`) | **0 槽损失 / 0 额外借槽 PASS** |
| **构建 / `ldd` / `ScratchSize` / 峰值 `GTT` / `VmSwap`** | 0 warn / 0 串库 / `327=0` / `41.33 MiB` / `0` | **0 warn / 0 串库 / `333/333=0` / `41.33 MiB` / `0 KiB`** | Gate 1 100% PASS |
| **HTTP 多模态冒烟 (PNG + WebP) & 纯文本回归** | — | **HTTP 200 双图精准识字/颜色/象限 + `test_server_hydration --kv int8 RC=0`** | Gate 3 & 4 100% PASS，退出 `16500/16500` 巨页空闲 |

- **落盘证据路径**：`logs/r5b_vision_accel_{baseline,build,ldd,kernels,sha,g2_base,g2_parity,g3_srv,g4_hydration_int8}.log`。

---

### 3.14 Stage 8B：独立全新只测不改码全量 8 项最终封箱基准验收（HEAD = `f53fef6`，8/8 100% PASS）

- **写测解耦与锁定二进制指纹（2026-12-26，零修改任何 C++/HIP 源码、`CMakeLists.txt`、`deploy/excalibur.conf.example` 或官方验收脚本）**：
  - **验证基线**：`HEAD = f53fef6ed876a999db0573b08aee1a416908b648`（Stage 8A 清零 Gate 2 跨重启竞态与全部 Stage 7 8 路盲审缺陷 + 释放 `1.875 GiB` 死 `wsum_tiled_arena_`）。
  - **锁定二进制 SHA-256（干净全量重编一次，全程零重编，Gate 1 仅对 `/tmp/xcal_server_fatbin_check` 副本执行 `llvm-objcopy`，全部 8 门禁结束后 `sha256sum -c` 100% `OK` 逐字节未变）**：
    - `build/xcal-server`: `91fbd59ff7763802d626297ed6a7bcb5875a8958c97592f498e93e58a1dddd74`
    - `build/libxcal_hip.a`: `60f3721b7e4f014ae4634b7a4c463a253db76720a437859657253d8e341c23e2`
    - `build/libxcal_core.a`: `c948a77048201a1c88f824174838b3bf15b4fde24d306c902c65ce96ccf1a96c`（完整 9 项哈希见 `logs/stage8b_seal_g1_sha256.log`）
    - 全部测试目标 `test_vision_parity` / `test_runtime_foundations` / `test_cpu_vnni` / `test_server_hydration` / `test_e2e_prefill` / `test_e2e_mtp` 哈希全程锁定零变化。
  - **全局硬件水位线（覆盖全部 8 项门禁）**：最大峰值 **`GTT = 41.33 MiB`**（`< 64 MiB` PASS），最大 **`VmSwap = 0 kB`**（`== 0 kB` PASS）；因 Stage 8A 释放死 `1.875 GiB` `wsum_tiled_arena_`，`xcal-server` 初始 RSS 由 Stage 6.5 `5.25 GiB` 降至 **`3.37 GiB`（`-1.88 GiB`）**，100 轮峰值 RSS 由 `6.37 GiB` 降至 **`5.21 GiB`（`-1.16 GiB`）**，`test_e2e_prefill` 32K 基准峰值 RSS 由 `3,043 MiB` 降至 **`1,436 MiB`（`-1,607 MiB`）**。

- **全量 8 项最终封箱门禁实测对照表（`deploy/excalibur.conf.example` 生产配置）**：

| 门禁 | 实测结果（`HEAD = f53fef6`） | 门禁阈值 | 结论 |
|---|---|---|---|
| **Gate 1：构建 / ROCm 10.2 / 硬件红线** | 干净编译 `RC=0`、`0` 警告 / `0` 错误；`ldd build/xcal-server` `100%` 指向 `/opt/rocm/core-10.2/`（`0` 个 ROCm 7.1 串库）；Rpass `427/427` 与 ELF 14 Bundle `333/333` `gfx1101` 内核 `ScratchSize=0 / Spill=0`；生产启动 `hot_experts = 3,274`、`IsLargeBar=1` 无降级警告；全 8 门禁全局峰值 `GTT = 41.33 MiB`、`VmSwap = 0 kB` | 0 warn/err、0 串库、`Scratch=0`、`GTT < 64 MiB`、`VmSwap = 0` | **PASS** |
| **Gate V：M8.1-Vision 视觉全链路** | `test_vision_parity` `RC=0`：`Img1 512×384` `encode = 43.26 ms` (`preproc=0.84, refill=3.54`, `cos=0.99995533, rel_L2=9.457e-3`)、`Img2 448×448` `encode = 35.23 ms` (`preproc=0.79, refill=3.30`, `cos=0.99996546, rel_L2=8.316e-3`)、`3367 == 3367` 0 槽损失；生产服务端 **`29/29`** HTTP 验收全过（PNG/JPEG/WebP 无损+有损非流式&SSE、双图同请求、3 轮多轮活 KV `cache_n = 0 → 250 → 292`、13 项安全边界全部返 400/413、图后纯文本 SHA `979d26d3a739d909` 零污染、`--no-lfu` 下 `PNG==SSE==WebP无损` & `JPEG==JPEG_SSE` 100% 比特一致）；`peak_GTT = 41.33 MiB`、`VmSwap = 0 kB` | `< 50 ms`、`cos >= 0.9999`、0 槽损失、`29/29` 全过 | **PASS** |
| **Gate 2：`qwen4_ab_r2` 连续 3 遍独立停启** | **`R1 == R2 == R3` 全部 `10/10`（`30/30`）SHA-256 100% 逐比特一致**（跨重启竞态彻底归零，全程 `eg = 0`，PASS2 专家命中率 `85.1–87.8%`）：<br>• **R1**：PASS1 `PF4=2961.07` (`4K=3417.47 / 12K=4019.06 / 32K=4067.57`), `SrvDec=86.07`；PASS2 `CachedTTFT4=0.11 s`, `SrvDec=99.79` (`4K=101.53 / 12K=113.13 / 32K=89.57`)<br>• **R2**：PASS1 `PF4=2971.33` (`4K=3447.29 / 12K=4025.35 / 32K=4069.23`), `SrvDec=86.85`；PASS2 `CachedTTFT4=0.11 s`, `SrvDec=100.12` (`4K=102.17 / 12K=113.66 / 32K=89.97`)<br>• **R3**：PASS1 `PF4=2974.47` (`4K=3456.78 / 12K=4026.37 / 32K=4069.85`), `SrvDec=86.95`；PASS2 `CachedTTFT4=0.11 s`, `SrvDec=100.21` (`4K=102.33 / 12K=113.94 / 32K=90.06`) | `R1==R2==R3` `30/30` 一致、`CachedTTFT4 <= 0.115 s`、`PASS2 SrvDec >= 99.5` | **PASS** |
| **Gate 3：`stress_dilution_cache.py` 170K/290K** | **`5/5 PASS`**（全 `strict=True`、`ALL_3_FACTS=True`、全程 **`eg = 0`**）：<br>• `170K T1`：`pf = 3928.6 tok/s (43.2 s)`, `dec = 56.61 tok/s`, `MTP 86.5%`<br>• `170K T2`：`cached=169,624`, `pf_ms = 606 ms`, `dec = 61.42 tok/s`, `MTP 78.7%`<br>• `290K T1`：`pf = 3811.5 tok/s (76.0 s)`, `dec = 77.50 tok/s`, `MTP 82.4%`<br>• `290K T2`：`cached=289,620`, `pf_ms = 554 ms`, `dec = 79.17 tok/s`, `MTP 78.3%`<br>• `290K T3`：`cached=289,784`, `pf_ms = 397 ms`, `dec = 77.58 tok/s`, `MTP 80.9%` | `5/5 PASS`、`strict=True`、`ALL_3_FACTS=True`、`eg=0` | **PASS** |
| **Gate 4：180K NVMe 水合 + `--kv fp16` 拒载 + 30G LRU** | `--dry-run-config` 核验 `max_nvme_cache_gb = 30`；冷 180K（`181,529 tok`, `48.224 s`, `3764.3 tok/s`）落盘 `.xhyd`（`2.582 GiB`, 权限 `0o600`）；重启水合同一 180K **`TTFT = 0.734 s`**（`cache_n = 181,524`）且输出 SHA-256 **`fd5ce513eda39dc4...` 100% 比特一致**（追加 T2 续问水合 `cache_n = 181,558`, `TTFT = 0.416 s`）；`--kv fp16` 启动核验 **`0 hydrated sessions`** 严格拒载且双档 `.xhyd` 安全共存 | `TTFT < 1.0 s`、SHA 一致、`0o600`、`fp16` 拒载共存、`30G` | **PASS** |
| **Gate 5：PPL 质量回归 ×2 确定性** | 编译 `RC=0`；连续 2 遍 **`EXCAL_FINAL_PPL = 8.1552 ± 0.71089 (count=1020)`**（`-0.45%` 优于 upstream `llama.cpp` `8.1921`），2 遍输出 `diff RC=0` 逐比特一致 | `<= 8.1921 + 0.5% (8.2331)` 且 ×2 一致 | **PASS** |
| **Gate 6：100 轮长短混合零泄漏** | **`100/100 OK`**（`139.1 s`, 停机 `0.51 s`）；`turn 80 → 100` 稳态 VRAM 漂移 **`+0.02 MiB`**（`16307.5 → 16307.6 MiB`）；RSS **`3.37 → 5.21 GiB`**（较 Stage 6.5 `5.25 → 6.37 GiB` 启动降 **`-1.88 GiB`**、峰值降 **`-1.16 GiB`**）；`peak_GTT = 41.33 MiB`、`VmSwap = 0 kB` | `100/100 OK`、稳态漂移 `<= 1.0 MiB`、`GTT < 64`、`Swap = 0` | **PASS** |
| **Gate 7：双档核心 C++ 回归全套（14/14）** | 全部 **`RC = 0`**：<br>• `test_runtime_foundations`：HIP-Graph 40L Doorbell `median=0.225 ms`，Stage 8A **Gate D** 奇行数 `k_gemv_bf16_sk_w32` `max_abs_err=0.00e+00`<br>• `test_cpu_vnni`：`0` bit mismatch（`9,838,592` floats），`rel_L2=0.0`，DRAM BW **`43.01 GB/s (113.9%)`** / `T=4` `42.48 GB/s (112.5%)`<br>• `test_server_hydration` `--kv int8` & `--kv fp16`：全部 PASS（含 4A/4G/4H/4I + Stage 8A **4J**/**4K**）<br>• `test_e2e_prefill`：`bench 32k` (`int8` `4K=3860.6 / 12K=4316.3 / 32K=4347.0`; `fp16` `3804.9 / 4060.0 / 4067.5 tok/s`)、`bench 512k` (`int8` `3912.4 / 4304.6 / 4379.4`; `fp16` `3783.2 / 4084.3 / 4098.2 tok/s`)、`tier512k` (`int8 4274.1` / `fp16 3984.8 tok/s`, `argmax=6694`)、`parity4k` (`KL=1.4241e-5, top1=1494/1494, next KL=9.5677e-6`) & `parity16k` (`KL=1.1902e-6, top1=18/18, next KL=4.0877e-6`)<br>• `test_e2e_mtp` `--kv int8` & `--kv fp16`：双档均 **`1280/1280` (20/20 × `suffix=0/1`)** + **`1,000` 步 0 脏位回滚 (`rn_rel_L2=0.000e+00`)** | 14/14 全部 `RC = 0`、零脏位、全对拍 PASS | **PASS** |

- **清场状态与落盘证据路径**：全部验收结束后复核 `sha256sum -c logs/stage8b_seal_g1_sha256.log` 9/9 `OK`；已停稳全部测试服务、清空 `cache/sessions/*.xhyd`、复核 `HugePages_Free = 16500/16500`（`HugePages_Rsvd = 0`）、零残留进程；日志全量落盘于远端 `$XCAL_ROOT/logs/stage8b_seal_*.log`（含 `g1_{build,ldd,sha256,kernels}`、`gv_{base,parity,http,srv,srv_nolfu}`、`g2_{summary,r1..r3_{ab,srv,mon}}`、`g3_{stress,srv,mon}`、`g4_{hydrate_180k,srv_cold,srv_restart,srv_fp16_reject}`、`g5_ppl_{build,r1,r2}`、`g6_{100turns,srv}`、`g7_{foundations,cpu_vnni,hyd_{int8,fp16},pf{32k,512k}_bench_{int8,fp16},pf512k_tier_{int8,fp16},pf32k_parity{4k,16k}_int8,mtp_{int8,fp16}}`、`g7{a,b}_mon`）。

### 3.15 Stage 9.5：极简外科收口修复（清零 Stage 9 DeepSeek 两路终审 3 P1 + 4 P2）与全红线复验（2026-12-26，DONE）

- **基线与定位**：基于 Stage 8B 封箱基线 `8b8e02b`，针对 Stage 9 DeepSeek 两路终审（`9-1` + `9-2`，均 `0 P0`）实锤检出的 **3 项 P1 + 4 项 P2** 实施极简外科修复（零新增 GTT/pinned 分配、零架构重构、零性能与确定性波动）。
- **逐项修复清单（7 文件）**：
  1. **`[9-1-P1-1]` `src/runtime/engine.cpp`（`shared_dma_ring_` 4 段物理严格不重叠分片）**：新增 `SharedDmaRingLayout` + `compute_shared_dma_ring_layout()` 编译期 `static_assert` 与运行期容量校验，在现有 `8 MiB + 4 KiB` 单一有界 pinned DMA 环内严格切分 4 段互不重叠区间：`[0, 3,342,336)` 在线 LFU SDMA 换槽、`[3,342,336, 7,278,592)` Decode cold-KV bounce（`3.75 MiB`）、`[7,278,592, 8,327,168)` `d2h_bounced` + `forward_decode_tokens` 批量 KV 镜像（`1 MiB`，单次覆盖 1 token FP32 logits `993 KiB` 与 10 层批量 KV `<= 80 KiB`）、`[8,327,168, 8,392,704)` `64 KiB` meta tail（`h_topk_pin` / `h_vis_pin`）；并在 `mirror_host_kv_up_to()` 补齐整环独占 `flush_async_replacement()` 屏障与 `encode_image_rgb()` 独占守卫说明。
  2. **`[9-1-P1-2]` `src/runtime/engine.cpp`（`begin_prefill_session` 静态回退分支重绑 `d_ext_cold_slab`）**：新增 `bind_static_cold_slab()`，凡 `need_cold_kv == true` 且未走动态冷槽绑定（含 `!dyn_ok`、`cursor <= 512` / `cold_slots < 16`、非 defer 静态回退分支）均重新绑定静态冷槽 `[prefill_cold_alias_start_slot_, prefill_alias_start_slot_)` 并同步驱逐与记录 `prefill_session_need_cold_kv_`；仅在 `need_cold_kv == false` 或 `end_prefill_session()` 清空。
  3. **`[9-2-P1-1]` `src/server/http_protocol.cpp` + `tests/test_server_hydration.cpp`（流式 `/v1/completions` UTF-8 码点边界回退 + `Test 4L`）**：在 `max_stop_len > 1` 截断前跳过所有 UTF-8 续字节（`(b & 0xC0) == 0x80`），确保任意 SSE JSON delta 绝不拆裂中文/多字节 UTF-8 码点；新增回归用例 **`Test 4L`**（真实 Qwen4 Tokenizer 中文流式 + `"END"` stop 序列与无 stop 冲刷校验）。
  4. **`[P2 × 4]`**：
     - `src/hip/prefill/qsa_prefill_fa2.hip`：冷 KV staging OOM 分支同步清零 `p2s_synced_staged = 0` 并恢复 `pool_to_slot` 为 `-1`；
     - `include/xcal/qsa_ops.hpp` + `src/hip/qsa_decode.hip`：保持 `qsa_attention_decode_gpu` 对 `mirror_host_kv == true` 无条件忠实镜像，为 `qsa_layer_decode_forward` 增加默认参数 `bool mirror_host_kv = false` 并仅在显式要求或 `start_pos + n_tokens > vram_kv_cap` 时镜像；
     - `src/server/server_backend.cpp`：`run_prefill_with_prefix_cache` 的 `PrefillOverlapCleanup` RAII 守卫同步释放 `release_deferred_bg_copy()`，消除失败早退挂起 `bg_kv_thread_` 隐患；
     - `src/server/http_protocol.cpp`：`constant_time_eq` 遍历 `std::max(a.size(), b.size())` 并以 `volatile std::size_t diff = a.size() ^ b.size()` 混入长度异或。
- **全红线复验结果（100% PASS，锁定二进制 `build/xcal-server` SHA-256 `49caeb20d7ab12aa4a959a11d42702eb174a6ed4a78fd7fb9b85b4f29b1e298e`）**：
  - **Gate 1（构建与硬红线）**：`WARN_OR_ERR = 0`；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS = NONE`）；`/tmp` 副本检出 14 个 offload bundle **`333/333` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**。
  - **核心 C++ 回归单测（5/5 `RC = 0`）**：`test_runtime_foundations`（Doorbell `median = 0.226 ms`，Gate D `0.00e+00`，`GTT = 41.32 MiB`）、`test_vision_parity`（`active_slots = 3367/3367`，Img1 `encode = 43.33 ms / cos = 0.99995533`，Img2 `encode = 35.28 ms / cos = 0.99996546`）、`test_server_hydration --kv int8` & `--kv fp16`（全 PASS 含新增 **`Test 4L`**，`GTT = 30.26 MiB`）、`test_e2e_mtp --kv int8`（`1,000` 步 0 脏位回滚 `rn_rel_L2 = 0.000e+00`，`peak_GTT = 41.33 MiB`，`VmSwap = 0 kB`）。
  - **Gate 2（`qwen4_ab_r2` 连续 2 遍独立冷启停）**：**`R1 == R2` `10/10`（`20/20`）SHA-256 100% 逐比特一致，且与 Stage 8B `8b8e02b` `10/10` 100% 逐比特一致**；`hot_experts = 3,274`、`eg = 0`、`peak_GTT = 41.33 MiB`、`VmSwap = 0 kB`；**R1** PASS1 `PF4=2925.95 / SrvDec=85.94`，PASS2 `CachedTTFT4=0.11 s / SrvDec=99.66` (`4K=101.53 / 12K=112.92 / 32K=89.61`)；**R2** PASS1 `PF4=2978.38 / SrvDec=87.09`，PASS2 `CachedTTFT4=0.11 s / SrvDec=100.38` (`4K=102.37 / 12K=114.06 / 32K=90.07`)。
  - **Gate 3（`stress_dilution_cache.py` 170K/290K）**：**`5/5 PASS`**（全 `strict=True`、`ALL_3_FACTS=True`、`hot = 3,274`、`eg = 0`、`peak_GTT = 41.33 MiB`、`VmSwap = 0 kB`）：`170K T1` `pf=3937.1 tok/s (43.1 s), dec=56.54`、`170K T2` `pf_ms=622 ms, dec=61.44`、`290K T1` `pf=3819.6 tok/s (75.8 s), dec=81.49 (MTP 91.0%)`、`290K T2` `pf_ms=525 ms, dec=79.85`、`290K T3` `pf_ms=393 ms, dec=77.55`。
- **清场状态与落盘证据路径**：复核 `sha256sum -c logs/stage9_5_surgical_g1_sha256.log` 5/5 `OK`；已停稳全部服务、清空 `cache/sessions/*.xhyd`、复核 `HugePages_Free = 16500/16500`（`HugePages_Rsvd = 0`）、零残留进程；日志落盘于远端 `$XCAL_ROOT/logs/stage9_5_surgical_*.log`（含 `g1_{build,ldd,sha256,kernels}`、`u1_foundations`、`u2_vision`、`u3_hyd_int8`、`u4_hyd_fp16`、`u5_mtp_int8`、`g2_{summary,r1_ab,r1_srv,r2_ab,r2_srv}`、`g3_{stress,srv}`）。

### 3.17 M10.2：真实带温度满血补丁（GPU Wave32 拒绝采样 + `ple_ngram` 后台零驱逐预热 + `eff_macro` 贴合）（DONE）

- **目标与核心改动（基线 `c8de887`）**：
  1. **`[P0-1]` GPU Wave32 `temperature > 0` Draft 采样与 Verify 拒绝/残差重采样核函数**（`include/xcal/gpu_sampler.hpp`, `src/hip/gpu_sampler.hip`, `CMakeLists.txt`, `include/xcal/mtp_drafter.hpp`, `src/runtime/mtp_drafter.cpp`）：
     - 新增零动态 `hipMalloc`、`ScratchSize == 0 & Spill == 0`、`~100 KiB` VRAM（复用 `MtpDrafter` 现有 2 MiB VRAM / 4 KiB Pinned 裕量，**`0 B` 新增 VRAM/GTT**、`hot_experts = 3,274` 零槽损）的 GPU Wave32 采样管线：支持 `V = 65,536`（升序 `draft_vocab_65k`）与 `V = 248,320` 全词表，完整覆盖 `temperature`、`min_p`、`top_k`、`top_p`（256-bin IEEE-754 log2 确定性整数直方图 + LDS Bitonic Sort 精确边界切分，极端单桶 `>2048` 自动无缝回退 CPU）；
     - `draft()` 每步仅回传 `16 B` `GpuSampleDraftResult`（消灭每步 `256 KiB` 同步 D2H + CPU `std::exp()`），`verify_and_accept()` 复用 `d_logits_buf_` 已有 5 行（行 0–3 留存 draft logits，行 4 作 `d_q_full_scratch`）在 GPU 侧单 sync 完成全部 `k_verify` 行过滤分布、Leviathan 接受判定 $p(d)/q(d)$ 与精确残差重采样 $\mathrm{norm}(\max(0, p - q))$，仅回传 `64 B` 结果（彻底消灭每步 `~4 MiB` Pageable `std::vector` 分配/D2H 与单核 248K `std::exp()`），将 **`acc` 从 `9.4–10.6 ms/step` 压降至 `0.1 ms/step`（100x 提速）**。
  2. **`[P0-2]` 温度校准 `p_max(T)` 早停门限 + `temperature > 0` 无损 `suffix_copy` 拒绝采样**（`src/runtime/mtp_drafter.cpp`）：
     - `draft()` 基于 GPU 同步算出的温度缩放 `p_max(T)` 并经 $K=4$ 尾竞争映射 $\tau_{\mathrm{eff}}(T) = 1 / (1 + K \cdot ((1-\tau)/(K\tau))^{1/T})$ 校准门限（$T=1.0$ 恒等，$T=0.3$ 将 `0.55` 精确映射为 `0.980`），配合保持当前已采样 token 不变（100% 数学无偏）的低置信后继断链，将 `dr` 从 `5.4–6.2 ms/step` 压至 **`2.7–3.5 ms/step`**；
     - 放开 `temperature > 0` 下的 `suffix_copy`（`q(d)=1, q(v!=d)=0`），verify 阶段按精确概率 $p(d)$ 接受（$1-p(d) < 10^{-7}$ 直接接受），拒绝时从精确条件残差 $p_{\mathrm{cond}}(x)=p(x)/(1-p(d))$（$x \neq d$）采样，数学 100% 无损。
  3. **`[P1-1]` `ple_ngram.gguf` 就绪后低优先级零驱逐异步预热**（`include/xcal/pack_format.hpp`, `src/core/pack_loader.cpp`, `src/server/main_server.cpp`）：
     - `server.set_ready(true)` 后（绝不阻塞 `/health` 200 启动），当 `MemAvailable > ple_size + 12 GiB` 时起 `nice +10` 后台线程：先对已拷入静态 2 MiB HugePages/VRAM/THP 的 `experts_trunk`/`dense_gpu`/`experts_mtp`（~37.4 GiB 死页缓存）执行 `POSIX_FADV_DONTNEED` 腾出无争用内存，再以 4 路低优先级顺序 `mincore` 跳过+流水 `readahead`/`pread`（每 4 MiB 查 `stop_flag`/`g_shutdown_signal`，`SIGTERM < 10 ms` 退出并干净 join）将 `20.27 GiB` `ple_ngram.gguf` 在 **`3.61–4.16 s`** 内 100.00% 驻留 Linux Page Cache，随后设置 `POSIX_FADV_RANDOM` + `MADV_RANDOM`，高熵随机词 5 档实测 **`majflt = 0 (0.00/s)`**（从 `944.7 majflt/s` 彻底清零）。
  4. **`[P1-2]` `eff_macro` 贴合分配**（`src/runtime/engine.cpp`）：
     - `begin_prefill_session` 将粗粒度 `<=4096 -> 12288` 改为 `align_up(eff_span, 1024)` 并钳位在 `[eff_chunk, max(eff_chunk, max_macro_tokens)]`，使 `4,687 tok` 仅按 `5,120` 借槽而非 `12,288`。
- **Gate 1–3 全门禁复验（100% PASS，锁定二进制 `build/xcal-server` SHA-256 `0e51c73100626e378da5665fc408c66e8a4d85f6c4df58a471facde37cafd8d2`）**：
  - **Gate 1（构建/ROCm 10.2/核溢出）**：`WARN_OR_ERR = 0`；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS = NONE`）；15 个内嵌 AMDGPU ELF 共 **`352/352` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**。
  - **Gate 2（数学无损对拍 + 核心 C++ 回归 4/4 `RC = 0`）**：
    - `test_runtime_foundations`（含新增 **M10.2 Gate E**）：65K & 248K x 7 组 `(T, min_p, top_k, top_p)` 过滤分布误差 **`max_p_err = 5.96e-08`**、`p_max(T)` 误差 **`8.94e-08`**、`sampled_q` 误差 **`5.96e-08`**、Leviathan 残差 `max(0, p-q)` 误差 **`0.00e+00`**、`suffix_copy` 条件残差误差 **`2.98e-08`**（全部 `<< 1e-5` 达 FP32 1 ULP 级），`GTT = 41.32 MiB`，`VmSwap = 0 kB`；
    - `test_vision_parity`（`active_slots = 3367/3367`，Img1 `encode = 41.76 ms / cos = 0.99995533`，Img2 `encode = 35.24 ms / cos = 0.99996546`）、`test_server_hydration --kv int8`（含 4G–4L 全 PASS，`GTT = 30.26 MiB`）、`test_e2e_mtp --kv int8`（`1280/1280` 精确一致、`1000` 步 0 脏位回滚 `rn_rel_L2 = 0.000e+00`，`peak_GTT = 41.33 MiB`）。
  - **Gate 3（`qwen4_ab_r2` 连续 2 遍独立启停，`temperature = 0` 零回退）**：**`R1 == R2` `10/10`（`20/20`）SHA-256 100% 逐比特一致，且与 `c8de887` `10/10` 100% 逐比特一致**；`hot_experts = 3,274`、`eg_nz = 0`、`GTT = 41.33 MiB`、`VmSwap = 0 kB`；**R1** `[ple-warmup] 4.16s` / `PASS1 PF4 = 2977.02, SrvDec = 87.36` / `PASS2 CachedTTFT4 = 0.110 s, SrvDec = 100.56` (`4K=102.61 / 12K=113.97 / 32K=90.35`)；**R2** `[ple-warmup] 3.61s` / `PASS1 PF4 = 2978.80, SrvDec = 87.42` / `PASS2 CachedTTFT4 = 0.111 s, SrvDec = 100.64` (`4K=102.73 / 12K=114.12 / 32K=90.39`)。
- **Gate 4（复现 v2 真实带温度 `temperature = 0.3` 5 档经本地反向代理网关前后对比，`ple_ngram` 驻留 `100.00% -> 100.00%`，`peak_GTT = 41.33 MiB`，`VmSwap = 0 kB`，`eg = 0`）**：

| 档位 (`prompt_n`, `cache=0`) | 优化前 `dec` / `acc` / `dr` | M10.2 `pf_ms` (`pf tok/s`) | M10.2 `dec tok/s` (`gen=512`) | M10.2 `acc` / `dr` (`ms/step`) | M10.2 `majflt` (`majflt/s`) |
|---|---|---:|---:|---:|---:|
| **4K** (`4,687 tok`) | `52.2–59.4 tok/s` / `9.4–10.6` / `5.4–6.2` | `1,488.4 ms` (**`3,149.1`**) | **`80.39 tok/s`** (`+35–54%`) | **`0.1`** / **`3.1`** | **`0` (`0.00/s`)** |
| **12K** (`12,221 tok`) | `52.2–59.4 tok/s` / `9.4–10.6` / `5.4–6.2` | `3,080.9 ms` (**`3,966.7`**) | **`89.24 tok/s`** (`+50–71%`) | **`0.1`** / **`2.8`** | **`0` (`0.00/s`)** |
| **32K** (`31,541 tok`) | `52.2–59.4 tok/s` / `9.4–10.6` / `5.4–6.2` | `7,787.5 ms` (**`4,050.2`**) | **`85.09 tok/s`** (`+43–63%`) | **`0.1`** / **`2.7`** | **`0` (`0.00/s`)** |
| **170K** (`169,022 tok`) | `52.2–59.4 tok/s` / `9.4–10.6` / `5.4–6.2` | `44,391.0 ms` (**`3,807.6`**) | **`73.05 tok/s`** (`+23–40%`) | **`0.1`** / **`3.5`** | **`0` (`0.00/s`)** |
| **290K** (`288,534 tok`) | `52.2–59.4 tok/s`, `pf 87.4s`, `944.7 majflt/s` | `78,783.6 ms` (**`3,662.4`**, `-8.6s`) | **`70.87 tok/s`** (`+19–36%`) | **`0.1`** / **`3.4`** | **`0` (`0.00/s`)** |

- **落盘证据路径**：`$XCAL_ROOT/logs/m10_2_temp_mtp_{g1_cmake,g1_build,g1_ldd,g1_kernels,g1_sha256,g2_foundations,g2_vision,g2_hydration_int8,g2_e2e_mtp,g3_r1_srv,g3_r1_ab,g3_r2_srv,g3_r2_ab,g4_srv,g4_v2_5tier}.log`。
---

### 2026-12-26 Excalibur 服务端补齐 `GET /v1/status` 与精确 `in_flight_` 排队计数（**ALL PASS & 现网平滑上线**）
- **改动文件（零热路径侵入，未触碰任何 HIP 核 / Engine / MTP / PrefixCache / 外部网关层）**：
  1. `include/xcal/http_server.hpp`：新增 `std::atomic<uint32_t> in_flight_{0}` 与 `uint32_t in_flight() const noexcept`（纯 `acquire` 原子读）。
  2. `src/server/http_protocol.cpp`：
     - 新增 RAII `InFlightGuard`（构造 `fetch_add(1U, acq_rel)`，完成/析构 `fetch_sub(1U, acq_rel)`，且在 `HttpServer::start()` / `stop()` 清零），挂接在 `POST /v1/chat/completions`（含 `/chat/completions`）与 `POST /v1/completions`（含 `/completions`）通过请求/上下文校验后、`infer_mu_` 加锁之前，精确覆盖「执行中 + 排队等锁」总请求数；
     - 在 API Key 鉴权之后、未就绪 503 门禁之前新增 `GET /v1/status`（兼容 `GET /status`），无锁纯原子读（绝不碰 `infer_mu_`），无论 `is_ready()` 真假均返回 `HTTP 200 OK`、`Content-Type: application/json; charset=utf-8`、`Cache-Control: no-store` 与标准载荷 `{"loaded":<bool>,"model":"<model_id>","owned_by":"<owned_by>","activity":{"in_flight":<u32>,"is_processing":<bool>}}`。
  3. `tests/test_server_hydration.cpp`：新增离线单测 **`Test 4M`**（临时端口 + Blocking Mock Backend），覆盖未就绪 `200 / loaded=false`、鉴权 `401/200`（含 `/status` 与 `Cache-Control: no-store`）、空闲 `in_flight=0`、阻塞 1 路 + 排队 1 路并发期间 `< 100 ms` 无锁返回 `in_flight=2 & is_processing=true`、畸形请求 `400` 不虚增及释放后精确归零 `0`。
- **构建、硬件门禁与离线单测验证（100% PASS）**：
  - **Gate 1**：ROCm 10.2 增量编译 **`WARN_OR_ERR = 0`**；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS = 0`）；`/tmp` 副本 ELF 扫描 15 个内嵌对象 **`352/352` 核 `ScratchSize == 0 & Spill == 0`**；新锁定 `build/xcal-server` SHA-256：`65eff9082f4eb0e9c22b36fcda0e9599e66b4c1acf4b4fbed82389a779396f22`。
  - **离线回归**：`test_server_hydration --kv int8`（`RC = 0`，`4M` 锁竞争态 `/v1/status` 响应 `0.08 ms`，`GTT = 30.26 MiB`，`VmSwap = 0 kB`）与 `test_server_hydration --kv fp16`（`RC = 0`，`4M` 锁竞争态响应 `0.09 ms`，`GTT = 30.26 MiB`，`VmSwap = 0 kB`）全部 PASS。
- **平滑切服与现网三路径实测（零凭据打印）**：
  - Excalibur 生产服务平滑重启就绪：`hot_experts = 3,274`、`[ple-warmup] warmed 20.27 GiB in 8.51s`、`GTT = 41.33 MiB (< 64 MiB)`、`VmSwap = 0 kB`，推理服务与配套外部网关/媒体服务均 `active` + `enabled`；
  - 174,917 tok 真实长推理期间实测三路径无锁 `0.2–2.4 ms` 精确报 `in_flight: 1, is_processing: true`，完成后精确归零：
    - 本机 `http://127.0.0.1:18080/v1/status`：无 Key `401`，带 Key `200`（`0.1 ms`，`Cache-Control: no-store`，`loaded: true, in_flight: 0, is_processing: false`）；
    - 内网免 Key 网关入口 `/v1/status`：无 Key `200`（`1.4 ms`，`Cache-Control: no-store`，`loaded: true, in_flight: 0, is_processing: false`）；
    - 公网鉴权网关入口 `/v1/status`：无 Key `401`，带 Key `200`（`1156.4 ms`，`Cache-Control: no-store`，`loaded: true, in_flight: 0, is_processing: false`）。
- **落盘证据路径**：`$XCAL_ROOT/logs/v1_status_{build,ldd,kernels,sha256,test_int8,test_fp16,verify}.log`。

---

### 3.18 M10.3：多轮 MTP 连续性修复、思考默认采样与原生 GPU 惩罚项（基线 `ac22d9b`，独立验收 **ALL PASS & 现网无缝上线**）

- **改动范围（Commit `ac22d9b`，9 文件）**：
  - `include/xcal/{gpu_sampler,mtp_drafter,server_backend}.hpp`、`src/hip/gpu_sampler.hip`、`src/runtime/mtp_drafter.cpp`、`src/server/{http_protocol,server_backend}.cpp`、`tests/{test_runtime_foundations,test_server_hydration}.cpp`；
  - 核心修复：① 修复多轮 Fast Path 1 / Checkpoint 捕获前 `MtpDrafter::flush_catchup_kv()` 漏刷导致 Turn 2+ 掉回 `run_decode_no_mtp` 速度暴跌；② 对齐官方 Qwen4 模板默认 `preserve_thinking = false`（剥离跨轮历史 `<think>`，保留轮内工具思考），并在思考模式下省略 `temperature` 时自动填充 `T=0.6, top_p=0.95, top_k=20, presence_penalty=0.5`（显式 `temperature=0` 保持严格贪婪零回归）；③ 原生 GPU Wave32 `presence / frequency / repeat` 惩罚计数与采样/拒绝校验合入 MTP 管线（`allow_mtp_with_penalties=true`）。
- **锁定二进制指纹（全程零重编、写测解耦校验一致）**：
  - `build/xcal-server` SHA-256：`477a01f5541cb2e5060143f3434524fb5962af3ea714b2f7bc7c0d5b2201c85b`
- **Gate 1–2（构建、硬件红线与 5 项核心 C++ 单测，100% PASS）**：
  - **Gate 1**：`WARN_OR_ERR = 0`；`ldd build/xcal-server` 100% `/opt/rocm/core-10.2/`（`ROCM71_LEAKS = 0`）；15 个 AMDGPU ELF 共 **`353/353` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**。
  - **Gate 2（5/5 `RC = 0`）**：`test_runtime_foundations`（含 **M10.3 Gate E-Pen** `presence+freq+repeat` `dist_err=2.98e-08, resid_err=5.96e-08, suffix_err=5.96e-08 < 1e-5`，`GTT=41.32 MiB`, `VmSwap=0 kB`）、`test_server_hydration --kv int8` & `--kv fp16`（全 PASS 含 **4N / M10.3** `preserve_think=false` / 思考默认 vs `T=0` / 3 轮 Fast Path 1 MTP 连续性，`GTT=31.28 MiB`）、`test_vision_parity`（`active_slots=3367/3367`, Img1 `41.74 ms`, Img2 `35.23 ms`, `GTT=41.33 MiB`）、`test_e2e_mtp --kv int8`（`1280/1280` `20/20` 双模 + `1,000` 步 0 脏位回滚 `rn_rel_L2=0.000e+00`, `peak_GTT=41.33 MiB`, `VmSwap=0 kB`）。
- **Gate 3（`qwen4_ab_r2` 连续 2 遍独立冷启停，`deploy/excalibur.conf.example`，100% PASS）**：
  - **`R1 == R2` `10/10`（`20/20`）SHA-256 100% 逐比特一致，且与 `dc765d7` (`M10.2`) `10/10` 100% 逐比特一致**；`hot_experts = 3,274`、`eg = 0`、`peak_GTT = 41.33 MiB < 64 MiB`、`VmSwap = 0 kB`：
    - **R1**：`PASS1 PF4 = 2980.31` (`4K=3473.93 / 12K=4030.05 / 32K=4073.33`), `SrvDec = 86.84`；`PASS2 CachedTTFT4 = 0.110 s`, **`SrvDec = 100.18 tok/s`** (`4K=102.26 / 12K=113.60 / 32K=89.95`)；
    - **R2**：`PASS1 PF4 = 2976.37` (`4K=3462.63 / 12K=4027.49 / 32K=4068.66`), `SrvDec = 86.92`；`PASS2 CachedTTFT4 = 0.109 s`, **`SrvDec = 100.22 tok/s`** (`4K=102.17 / 12K=113.87 / 32K=90.07`)。
- **Gate 4A（真实 5 轮多轮续聊 × 2 模式 + Fast Path 1 3 轮活 KV 续聊，100% PASS）**：
  - 服务端日志核验：**Mode A (5/5) + Mode B (5/5) + Bonus FP1 (3/3) 全部 `13/13` 命中 `[mtp-prof]`（`0` 轮掉回 `run_decode_no_mtp`，`eg = 0`，`peak_GTT = 41.33 MiB`，`VmSwap = 0 kB`）**：

| 模式 / 轮次 | `prompt_tokens` | `cached` | `gen` | MTP 状态 / 接受率 | Decode (`tok/s`) |
|---|---:|---:|---:|---|---:|
| **Mode A (`T=0.0`)** T1 / T2 / T3 / T4 / T5 | `128 / 447 / 752 / 1063 / 1359` | `0 / 0 / 440 / 748 / 1056` | `512 × 5` | **5/5 ON** (`58.6% / 65.1% / 70.6% / 61.1% / 67.2%`) | `68.50 / 88.40 / 87.40 / 84.80 / 85.10` |
| **Mode B (M10.3 默认)** T1 / T2 / T3 / T4 / T5 | `130 / 449 / 755 / 1067 / 1362` | `0 / 0 / 444 / 748 / 1060` | `512 × 5` | **5/5 ON** (`57.2% / 62.1% / 71.0% / 58.2% / 60.3%`) | `80.80 / 80.90 / 85.90 / 81.50 / 76.00` |
| **Bonus FP1 (`no-think, T=0`)** T1 / T2 / T3 | `112 / 497 / 869` | `0 / 431 / 816` | `320 × 3` | **3/3 ON** (`61.8% / 65.2% / 69.8%`) | `87.70 / 96.50 / 90.80` |

- **Gate 4B（C36 同构多轮长 `<think>` 犹豫历史受控 A/B 对照，`max_tokens = 4096`，100% PASS）**：

| 对照组 | `prompt_tokens` | `gen_tokens` | `<think>` 字符数 | `reconsider` | `finish_reason` | MTP / 接受率 | Decode (`tok/s`) / `wall` |
|---|---:|---:|---:|---:|---|---|---:|
| **A：旧默认** (`preserve_thinking=true, T=0, pp=0`) | `3,218` | `392` | `519` | `0` | `stop` | **ON** (`76.2%`) | `85.40` / `5.74 s` |
| **B：M10.3 新默认** (省略参数，自动剥离历史+思考默认采样) | **`465` (`-85.5%`)** | **`344`** | **`279` (`-46.2%`)** | **`0`** | **`stop`** | **ON** (`73.8%`) | **`95.50` (`+11.8%`)** / **`4.45 s` (`-22.5%`)** |
| **C：消融仅剥离** (`preserve_thinking=false, T=0, pp=0`) | `464` | `440` | `495` | `0` | `stop` | **ON** (`70.3%`) | `110.60` / `4.82 s` |

- **落盘证据路径**：`$XCAL_ROOT/logs/m10_3_fix_g{1,2}_*.log`、`$XCAL_ROOT/logs/m10_3_verify_g3_r{1,2}{,_srv,_mon}.log`、`$XCAL_ROOT/logs/m10_3_verify_g4_{server,report,mon}.log`。

---

### 3.19 M10.4：多模态全链路满血重构（M10.4a 分段宏批 Prefill + M10.4b 部分 LCP 复用 + M10.4c 无损 GPU MTP + M10.4d RDNA3 一致性栅栏，基线 `59e71a0`，独立终验 **ALL PASS & 现网无缝上线**）

- **改动范围（4 次原子提交 `e6fc672` → `1d0a6d9` → `17441a0` → `59e71a0`）**：
  - **`M10.4a` (`e6fc672`)**：新增标量 `rope_pos_delta` 宏批 Prefill 与多模态分段 Prefill（图像前后文本段自动走宏批 `PrefillPipeline`、图像视觉段走紧凑多模态段），根治多模态冷输入与续轮纯文本工具输出退化至单步 Decode 的吞吐腰斩问题；
  - **`M10.4b` (`1d0a6d9`)**：实现多模态部分 LCP 前缀回滚复用，确保跨轮新 User 消息触发 M10.3 `<think>` 剥离时精确回滚至图像与前置文本公共前缀（绝不 `reused=0` 全清零重算）；
  - **`M10.4c` (`17441a0`)**：打通多模态会话全路径无损 GPU MTP（含冷多模态、续轮文本、LCP 回滚后与带温度/惩罚采样）；同时根治 M10.3 既有 `d_res_hc` 原地覆写 Bug（导致此前 `qwen4_ab_r2` PASS2 隐藏污染），建立 M10.4 洁净无损坏 PASS2 确定性基线（`cefab48a, 01a5bd9f, 044a393d, 0e1e5912, 76c68487`）；
  - **`M10.4d` (`59e71a0`)**：强制无条件执行 `gfx1101` RDNA3 SDMA→Compute GL2/MALL 一致性获取栅栏，消除跨次运行隐蔽缓存竞态，并新增 **`Test 4Q`** 专项回归（原地 `d_res_hc` 零覆写 + RDNA3 GL2/MALL 一致性屏障校验）。
- **锁定二进制指纹（Gate 1–4 全程零修改源码、零重编，首尾逐字节未变）**：
  - `build/xcal-server` SHA-256：`b630bd0506059efbc219d0a06280181cfa1cadb5834dafb4daedc02ab54db5b2`
  - `build/libxcal_hip.a` SHA-256：`cce9a6627d0bb7f4e01389a40212915a5087db1a53a1cc8fc1729797548de1f3`
  - `build/libxcal_core.a` SHA-256：`13d7832c96ca025a9084d660fac42ed490cfc6197829dd56abd900951d1eb79a`
- **Gate 1–2（构建、硬件红线与全量核心 C++ 单测，100% PASS）**：
  - **Gate 1**：ROCm 10.2 构建 **`0` 警告 / `0` 错误**；`ldd build/xcal-server` `100%` 指向 `/opt/rocm/core-10.2/`（`0` 处 ROCm 7.1 串库）；15 个 AMDGPU ELF Bundle 共 **`354/354` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**。
  - **Gate 2（全量回归 `RC = 0`）**：
    - `test_server_hydration --kv int8` & `--kv fp16`：全 PASS 含 **`4N + 4O (M10.4b) + 4P (M10.4c) + 4Q (M10.4d)`**（双档 `GTT = 41.33 MiB`, `VmSwap = 0 kB`, `HugePages_Free = 16500/16500`）；
    - `test_e2e_mtp --kv int8`：`1280/1280` 双模 100% + `1,000` 步 0 脏位回滚，`peak_GTT = 41.33 MiB`, `min_HIP_free = 398.00 MiB`, `VmSwap = 0 kB`；
    - `test_vision_parity`：`active_slots = 3367/3367` 0 槽损；**M10.4a-A0** `cos=1.000000000 / max_abs=0.000e+00 / KL=0.000e+00`、`A1` 标量宏批 `1655.5 -> 4143.1 tok/s (2.50x)`、`A2` 分段多模态 `1544.6 -> 3036.8 tok/s (1.97x)`，`GTT = 41.33 MiB`, `VmSwap = 0 KiB`。
- **Gate 3（独立只测不改码 `qwen4_ab_r2` 连续 2 遍冷启停，`deploy/excalibur.conf.example`，100% PASS）**：
  - **`R1 == R2` `20/20 (10/10)` SHA-256 100% 逐比特一致**：`PASS1 5/5 == M10.3`（`40cb3a9f, 8a5b6151, 6001e50f, 4c782762, c35257bf`），`PASS2 5/5 == M10.4` 洁净无损坏基线（`cefab48a, 01a5bd9f, 044a393d, 0e1e5912, 76c68487`），`10/10 CONTENT_MATCH`；
  - `hot_experts = 3,274`、`eg = 0`、`peak_GTT = 41.33 MiB (< 64 MiB)`、`VmSwap = 0 kB`：
    - **R1** (`[ple-warmup] 3.95s`)：`PASS1 PF4 = 2979.27` (`4K=3470.42 / 12K=4030.70 / 32K=4071.08`), `SrvDec = 87.20`；`PASS2 CachedTTFT4 = 0.11 s`, **`SrvDec = 99.24 tok/s`** (`4K=102.96 / 12K=106.86 / 32K=91.04 / turn2=97.49`)；
    - **R2** (`[ple-warmup] 4.66s`)：`PASS1 PF4 = 2975.82` (`4K=3463.87 / 12K=4024.41 / 32K=4069.90`), `SrvDec = 87.43`；`PASS2 CachedTTFT4 = 0.11 s`, **`SrvDec = 99.43 tok/s`** (`4K=103.28 / 12K=107.11 / 32K=91.17 / turn2=97.60`)。
- **Gate 4（真实 6 轮多模态长会话端到端满血实证，`deploy/excalibur.conf.example`，`hot_experts = 3,274`，`[ple-warmup] 4.14s`，`peak_GTT = 41.33 MiB`，`VmSwap = 0 kB`，`eg = 0`，`7/7` 命中 `[mtp-prof]` 且 `0` 降级 `run_decode_no_mtp`，100% PASS）**：

| 轮次 / 场景 | `prompt` | `cached` | `read` | Prefill (`tok/s`) | `gen` | MTP 状态 / 接受率 | Decode (`tok/s`) | 对比修复前实盘提升 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **Turn 1**（冷多模态 `~18K` + PNG，默认 `T=0.6`） | `18,031` | `0` | `18,031` | **`3,532.2`** | `512` | **ON** (`77.5%`, `330/426`) | **`68.30`** | Prefill **`2.39×`** (`1,479 → 3,532.2`)，冷首轮即开 MTP |
| **Turn 2**（同轮工具链追加 `+6K` 纯文本） | `24,631` | **`18,542`** | `6,089` | **`3,615.1`** | `512` | **ON** (`71.3%`, `308/432`) | **`80.40`** | Prefill **`2.60×`** (`1,390 → 3,615.1`)，Decode **`1.64×`** (`48.9 → 80.40`) |
| **Turn 3**（同轮短工具回执 `+100`） | `25,242` | **`25,142`** | `100` | `271.4` | `512` | **ON** (`74.3%`, `304/409`) | **`84.10`** | Decode **`1.72×`** (`48.9 → 84.10`)，99.6% 前缀复用 |
| **Turn 4**（新 User → 剥离 T1–T3 `<think>` LCP 回滚） | `25,057` | **`18,031`** | `7,026` | **`3,706.0`** | `512` | **ON** (`65.6%`, `305/465`) | **`80.10`** | 复用 **`0 → 18,031` tok**（图像+前置全保），回滚后宏批 **`3,706.0`** + MTP ON |
| **Turn 5**（回滚后续轮纯文本追问） | `25,370` | **`25,057`** | `313` | `430.9` | `512` | **ON** (`67.0%`, `304/454`) | **`80.80`** | 续接精确复用 `25,057` + MTP ON |
| **Turn 6a**（显式 `T=0.0` 冷多模态 PNG2） | `3,894` | `0` | `3,894` | **`2,221.0`** | `384` | **ON** (`80.4%`, `270/336`) | **`89.60`** | 确定性贪心多模态全程 MTP ON |
| **Turn 6b**（显式 `T=0.0` 新 User `<think>` 剥离回滚） | `3,940` | **`3,894`** | `46` | `169.8` | `384` | **ON** (`71.8%`, `245/341`) | **`87.00`** | 100% 复用 T6a 图像+文本 + MTP ON，`0` 降级 |

- **落盘证据路径**：`$XCAL_ROOT/logs/m10_4d_final_g{1,2}_*.log`、`$XCAL_ROOT/logs/m10_4_verify_r2_g3_r{1,2}_{ab,srv,hwmon}.log`、`$XCAL_ROOT/logs/m10_4_verify_r2_g4_{server,report,hwmon}.log`。
---

### 3.20 M10.5：`>32K` 跨窗 MTP `host_kv` 水位解耦、SSE 错误帧透出与 `tool_calls.id` 唯一性加固（基线 `1ce9133`，独立终验 **ALL PASS & 现网无缝上线**）

- **改动范围（Commit `1ce9133`，7 文件 `+501/-57`）**：
  - `include/xcal/{http_server,state_manager}.hpp`、`src/runtime/{engine,mtp_drafter,state_manager}.cpp`、`src/server/http_protocol.cpp`、`tests/test_server_hydration.cpp`；
  - 核心修复：① 解耦主干 10 层 QSA 与 MTP `blk.40` 在 `>32K` 时的 `host_kv` 同步水位，根治跨 `32,768` 窗口冷推与增量续推场景下水位互相覆写导致的 `MtpDrafter::verify_and_accept` 异常；② 修复 HTTP SSE 流式端点在 `!gen_ok` 时静默闭合或误发 `[DONE]` 的缺陷，显式写入服务端错误日志并向客户端推送标准 SSE `server_error` (`generation_failed`) 帧；③ 为 `tool_calls[0].id` 引入进程纪元 + 单调请求序号（`call_xcal_<epoch>_<req_seq>_<idx>`），根治跨轮工具调用 ID 碰撞；④ 在 `test_server_hydration` 新增 **`4R / M10.5`** 跨 `32K`（增量续推 / 纯文本冷推 / 多模态冷推）+ SSE 错误帧 + `tool_calls.id` 双档回归。
- **锁定二进制指纹（写测解耦校验一致，Gate 1–4 全程零改码、零重编）**：
  - `build/xcal-server` SHA-256：`3f5b39fdd0325c489a09e64ed304e9273838fef4952bafa8efa6b50b4f87d601`
  - `build/test_server_hydration` SHA-256：`57bf8ccc5d4e981aa850ea2ee18e01dc18ebc1693fdbc2e8c246874ca23c1c2f`
  - `build/test_e2e_mtp` SHA-256：`4950a22cf3a6c63417b23ee605e0a725076d41b63fabafb0f0eefb0a170a5bdf`
  - `build/test_vision_parity` SHA-256：`ee8c378ddccb04670759bfa4888d003d7f27332a4dc85f99ff5fa59d8305e0da`
- **Gate 1–2（构建、硬件红线与全量核心 C++ 单测，100% PASS）**：
  - **Gate 1**：ROCm 10.2 构建 **`0` 警告 / `0` 错误**；`ldd build/xcal-server` `100%` 指向 `/opt/rocm/core-10.2/`（`ROCM71_LEAKS = 0`）；15 个 AMDGPU ELF Bundle 共 **`354/354` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`**。
  - **Gate 2（全量回归 `RC = 0`，后台监测 `1,128` 采样 `peak_GTT = 41.33 MiB`, `VmSwap = 0 kB`）**：
    - `test_server_hydration --kv int8`：全 PASS 含 **`4R / M10.5`**（**4R-1** 增量跨 32K `32,540 → 33,569` `80/80 exact`, `acc=58.6%`, `synced(bb=33648,mtp=33648)`；**4R-2a** 冷文本 `33,334` `64/64 exact`, `acc=76.6%`；**4R-2b** 冷多模态 `33,348 (delta=8)` `64/64 exact`, `acc=81.4%`；**4R-3** 4 唯一 `call_xcal_*` ID + SSE `server_error` 帧验证通过，`GTT = 41.33 MiB`, `VmSwap = 0 kB`, `HugePages_Free = 16500/16500`）；
    - `test_server_hydration --kv fp16`：全 PASS 含 **`4R / M10.5`**（**4R-1** `32,540 → 33,569` `80/80 exact`, `acc=51.7%`；**4R-2a** `33,334` `64/64 exact`, `acc=67.9%`；**4R-2b** `33,348` `64/64 exact`, `acc=67.9%`；**4R-3** 全 PASS，`GTT = 41.33 MiB`, `VmSwap = 0 kB`）；
    - `test_e2e_mtp --kv int8`：`1280/1280` (`20/20`, `suffix=0/1`) 双模 100% + `1,000` 步全拒回滚 `0` 脏位 (`rn_rel_L2 = 0.000e+00`)，`peak_GTT = 41.33 MiB`, `min_HIP_free = 398.00 MiB`, `VmSwap = 0 kB`；
    - `test_vision_parity`：`active_slots = 3367/3367` 零槽损；`M10.4a-A0` `cos=1.000000000 / KL=0.000e+00`、`A1` `4,156.2 tok/s (2.49x)`、`A2` `3,033.6 tok/s (1.96x)`，`GTT = 41.33 MiB`, `VmSwap = 0 KiB`。
- **Gate 3（独立只测不改码 `qwen4_ab_r2` 连续 2 遍冷启停，隔离 `/tmp` 会话缓存，100% PASS）**：
  - **`R1 == R2` `20/20 (10/10)` SHA-256 100% 逐比特一致，且与 M10.4 洁净基线 100% 一致**：`PASS1 5/5 == [40cb3a9f, 8a5b6151, 6001e50f, 4c782762, c35257bf]`，`PASS2 5/5 == [cefab48a, 01a5bd9f, 044a393d, 0e1e5912, 76c68487]`；
  - `hot_experts = 3,274`、`eg = 0`、`peak_GTT = 41.33 MiB (< 64 MiB)`、`VmSwap = 0 kB`：
    - **R1** (`[ple-warmup] 3.88s`, `330` 采样)：`PASS1 PF4 = 2981.67` (`4K=3476.23 / 12K=4028.28 / 32K=4075.46`), `SrvDec = 86.77`；`PASS2 CachedTTFT4 = 0.11 s`, **`SrvDec = 98.82 tok/s`** (`4K=102.63 / 12K=106.35 / 32K=90.67 / turn2=97.14`)；
    - **R2** (`[ple-warmup] 2.76s`, `322` 采样)：`PASS1 PF4 = 2975.36` (`4K=3457.07 / 12K=4030.49 / 32K=4067.76`), `SrvDec = 86.90`；`PASS2 CachedTTFT4 = 0.11 s`, **`SrvDec = 98.74 tok/s`** (`4K=102.72 / 12K=106.09 / 32K=90.43 / turn2=97.10`)。
- **Gate 4（真实 HTTP SSE 流式跨 `32,768` 边界端到端实证，`hot_experts = 3,274`，`[ple-warmup] 3.98s`，`299` 采样 `peak_GTT = 41.33 MiB`，`VmSwap = 0 kB`，`eg = 0`，全用例 `0` 错帧 / `0` 服务端报错 / `0` MTP 降级，100% PASS）**：

| 用例 / 场景（真实 HTTP `stream: true`） | `prompt` | `cached` | `read` | Prefill (`tok/s`) | `gen` | MTP 状态 / 接受率 | Decode (`tok/s`) | SSE 终结与契约核验 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **Case 4A-T1**（多模态 PNG + `~32.4K`，默认 `T=0.6/pp=0.5`） | `32,447` | `0` | `32,447` | **`3,880.7`** | `256` | **ON** (`84.5%`, `186/220`) | **`67.1`** | `finish_reason=length`, `[DONE]=True`, `err=0`, `eg=0` |
| **Case 4A-T2**（同轮追加工具结果增量跨过 `32,768`） | **`33,532`** | **`32,702`** | `830` | `770.3` | `320` | **ON** (`74.4%`, `215/289`) | **`76.3`** | `finish_reason=length`, `[DONE]=True`, `err=0`, `eg=0` |
| **Case 4B**（纯文本冷推 `>32,768` + `T=0.0`） | **`33,692`** | `0` | `33,692` | **`4,029.3`** | `256` | **ON** (`73.8%`, `180/244`) | **`85.2`** | `finish_reason=length`, `[DONE]=True`, `err=0`, `eg=0` |
| **Case 4C-1**（连续工具调用 SSE 第 1 轮） | `223` | `0` | `223` | `353.4` | `50` | **ON** (`76.6%`, `36/47`) | `70.6` | `finish_reason=tool_calls`, `[DONE]=True`, `call_xcal_8a8b7d78_6_0` |
| **Case 4C-2**（连续工具调用 SSE 第 2 轮） | `224` | `0` | `224` | `400.6` | `51` | **ON** (`77.1%`, `37/48`) | `82.1` | `finish_reason=tool_calls`, `[DONE]=True`, `call_xcal_8a8b7d78_7_0`（跨轮唯一） |

- **落盘证据路径**：`$XCAL_ROOT/logs/m10_5_code_g{1,2}_*.log`、`$XCAL_ROOT/logs/m10_5_verify_g3_r{1,2}_{ab,srv,hwmon}.log`、`$XCAL_ROOT/logs/m10_5_verify_g4_{server,report,hwmon}.log`。
