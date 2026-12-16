# 08 — 完整代码目录树与分阶段原子任务实施清单 (`M0.1` → `M8.1`)

> [!IMPORTANT]
> **专为「一任务一新对话、零上下文压缩损耗」设计**：
> 下方 15 个原子任务已按依赖顺序严格拓扑排序。每个任务明确列出了 **「本任务只需读取的文档」**、**「是否需停线上服务」**、**「精确产出文件」** 与 **「定量过关门禁」**。新开对话只需复制 `docs/09-SESSION-PLAYBOOK.md` 的启动模板并填入任务编号即可直接开工。

---

## 1. Excalibur 标准源码目录树（所有对话严格遵守此路径命名）

```text
Excalibur/
├── CMakeLists.txt                   # 固定 gfx1101 + -march=raptorlake (见 01 §5)
├── README.md
├── docs/                            # 00..09 规格书 + LEDGER.md (跨对话状态账本)
├── include/xcal/
│   ├── config.hpp                   # Qwen4-35B-A3B 编译期 constexpr 超参常量
│   ├── types.hpp                    # bf16, fp16, Q8_0S 解交织平面视图, 缓存行对齐宏
│   ├── telemetry.hpp                # /sys/class/drm/card1 VRAM/GTT/功耗 + rdtsc 计时器
│   ├── pack_format.hpp              # .xcal manifest 与二进制对齐头结构
│   ├── memory_arena.hpp             # 2MiB/1GiB 巨页池, ReBAR/Pinned 分配器, 静态 VRAM 池
│   ├── cpu_pool.hpp                 # CPU 0 主控 + 5P(2,4,6,8,10)+8E(12..19) 无锁 Tile 线程池
│   ├── doorbell.hpp                 # LayerDoorbell & CpuReplyBox 零同步交接结构
│   ├── state_manager.hpp            # 11 层 QSA KV+紧凑索引器 + 30 层 GDN + gdn_replay + 前缀检查点
│   ├── expert_cache.hpp             # 3,398 槽 VRAM 热专家池 + 滑动 LFU 异步 SDMA 替换
│   ├── engine.hpp                   # 主干 40 层 + MTP blk.40 推理主循环接口
│   └── tokenizer.hpp                # Qwen4 GPT2/Tiktoken 分词器 + Chat Template / Tool 解析
├── src/
│   ├── core/                        # telemetry.cpp, memory_arena.cpp, pack_loader.cpp, tokenizer.cpp
│   ├── cpu/
│   │   ├── cpu_pool.cpp             # pthread_setaffinity_np 绑核与 umwait/tpause 门铃等待
│   │   ├── vnni_q8_moe.cpp          # AVX-VNNI (vpdpbusd + 离线 w_sum 补偿) Gate+Up/Down 内核
│   │   └── host_embd_ple.cpp        # token_embd 查表 + blk.0 并发 shard2 16 头质数模哈希查表
│   ├── hip/
│   │   ├── hip_utils.hpp            # Wave32 __shfl_xor 归约, sdot4, <hip/atomic>, Clang 24 WMMA 封装
│   │   ├── hc_kernels.hip           # k_hc_mix_fused (4 流 RMSNorm+低秩门控) & k_hc_combine
│   │   ├── ple_kernels.hip          # k_ple_inject_l1 (仅 blk.1: signed-sqrt 门控 + K=4,D=3 膨胀卷积)
│   │   ├── gemv_decode.hip          # k_gemv_bf16_w32 & k_gemv_q8s_w32 (T=1..5 多行归约)
│   │   ├── gdn_decode.hip           # k_gdn_step_32h (conv1d+L2Norm+寄存器 S 更新+gdn_replay+sigmoid 门控)
│   │   ├── qsa_decode.hip           # k_qsa_pool_index (4-tok 池化+IMRoPE+ReLU Top-512) & FlashDecoding GQA
│   │   ├── moe_route_merge.hip      # k_moe_route_part (Softmax Top-8 + 写门铃) & k_moe_merge_hc_combine
│   │   └── prefill/
│   │       ├── wmma_bf16_gemm.hip   # 稠密 BF16 GEMM: Clang 24 Wave32 _bf16_w32 vs hipBLASLt 10.2 gfx1101 择优封装
│   │       ├── wmma_iu8_moe.hip     # Clang 24 Wave32 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 分组专家 GEMM
│   │       ├── gdn_chunk64.hip      # WY Chunk-64 分块并行 Gated DeltaNet
│   │       └── qsa_prefill_fa2.hip  # 批量池化索引 + Wave32 FlashAttention-2 (d=256)
│   ├── runtime/
│   │   ├── state_manager.cpp        # KV/Indexer/GDN 状态分配、MTP 回滚与前缀检查点命中
│   │   ├── expert_cache.cpp         # 静态热集加载与在线异步替换
│   │   ├── mtp_drafter.cpp          # blk.40 自链草稿、延迟真实 h 刷新与拒绝采样验证
│   │   └── engine.cpp               # Decode (HIP Graph / 零同步门铃) 与 Prefill (PCIe 双缓冲) 编排
│   └── server/
│       └── main_server.cpp          # 127.0.0.1:18080 极简无依赖 OpenAI HTTP/SSE 服务
├── tools/
│   ├── xcal_pack.py / xcal_pack.cpp # shard1+shard2 -> .xcal 解交织对齐+同输入融合+65K草稿表打包器
│   ├── dump_llamacpp_ref.cpp        # 链接 /data/Avalon-latest libllama 用 cb_eval 导出逐层真值张量
│   ├── diff_tensors.py              # 算子/单层/全图 rel_L2, max_abs, cosine, KL 自动判分器
│   ├── kernel_iter.py               # 单进程多臂 ABBA 交错测量 + p90<p10 稳健胜内核快筛编排器
│   └── expert_profile.py            # 语料路由统计生成 40×256 非均匀显存热专家配额表
├── bench/
│   ├── bench_roofline.cpp / .hip    # M0.2 硬件天花板微基准 (DRAM 5P/8E, VRAM, WMMA, PCIe, Doorbell)
│   └── probe_kernels.hip            # M1.2 / M6.1 单进程多臂真实权重算子快筛探针
└── tests/
    ├── test_cpu_vnni.cpp            # M1.1 CPU VNNI vs ggml_vec_dot_q8_0_q8_0 对拍与带宽门禁
    ├── test_hip_ops.cpp             # M1.2 GPU 基础算子对拍
    ├── test_single_layer.cpp        # M2.1 / M2.2 喂入 llama.cpp 真值张量逐层对拍
    ├── test_e2e_decode.cpp          # M3 / M4 / M5 40 层贪心生成、KL 散度与 MTP 自洽门禁
    └── test_prefill_parity.cpp      # M6 T=16384 Prefill vs T=1 逐步推进等价门禁
```

---

## 2. 第一阶段任务书：`M0`–`M2`（基建、物理天花板、真值导出与算子/单层对齐）

### `M0.1` — ROCm 10.2.0 检视、CMake+HIP 硬 `RPATH` 编译骨架与硬件遥测库
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md`（全篇）
- **前置检查**：先检查 `/opt/rocm/core-10.2/lib/llvm/bin/amdclang++` 是否已就位（若未装，提示用户执行 `01 §5.1` 的一次性 `sudo apt install` 精简 ROCm 10.2.0 命令）。
- **需停线上服务吗**：**否**（仅做编译与轻量 `telemetry` 读 `/sys` / `amdsmi`，不占大显存；如需运行 `smoke_gfx1101` 小核函数，若显存不足 64 MiB 再临时 `llm-switch stop`）
- **产出文件**：在 `/data/Excalibur` 编写 `CMakeLists.txt`（绑定 `/opt/rocm/core-10.2`、Ninja、`DT_RPATH` 零 7.1 串库隔离）、`include/xcal/{config.hpp,types.hpp,telemetry.hpp}`、`src/core/telemetry.cpp` 及最小设备自检程序 `bench/smoke_gfx1101.hip`（验证 **AMD Clang 24** `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`、`__builtin_amdgcn_sdot4`、`<hip/atomic>` `thread_scope_system`、`hipBLASLt 10.2` 初始化，以及 `-march=raptorlake` `_mm256_dpbusd_epi32` / `_tpause` 编译运行全通）。
- **过关门禁**：
  1. `cmake` + `ninja` 零警告通过，`ldd build/smoke_gfx1101` 验证所有 ROCm 动态库 **100% 指向 `/opt/rocm/core-10.2/lib/`**（零 `/usr` 7.1 串库），且 `-Rpass-analysis=kernel-resource-usage` 打印 `ScratchSize: 0`。
  2. `smoke_gfx1101`（及 `/opt/rocm/core-10.2/bin/rocprofv3 --hip-trace` 冒烟）正确打印 ROCm `10.2`、`gfx1101` 60 CU、ReBAR 16 GiB、实时 VRAM/GTT/温度及 14 物理核亲和性自检 PASS。

### `M0.2` — 硬件理论上限微基准套件（DRAM / VRAM / WMMA / PCIe / 零同步门铃）
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md` §2–4、`docs/06-SCHEDULER-AND-RUNTIME.md` §1
- **需停线上服务吗**：**是**（先执行 `/home/fengqiao/.local/bin/llm-switch stop`，独占 16 GiB VRAM 与 `16,500` 个 2 MiB 静态大页）
- **产出文件**：`include/xcal/memory_arena.hpp`、`src/core/memory_arena.cpp`、`bench/bench_roofline.hip`
- **测量内容**：
  1. 32 GiB 静态 2 MiB 巨页池上的多线程 AVX2 流式读带宽：分别测 **仅 5P (`2,4,6,8,10`)**、**仅 8E (`12..19`)**、**5P+8E 混合**、以及 **加入 P 核超线程** 四组，定量得出 P/E 单核带宽比与全机 DRAM 真实天花板。
  2. `gfx1101` 60 CU 显存顺序读带宽（目标接近 `530–560 GB/s`）与 64 MiB MALL 命中带宽（配合 `rocprofv3` 采集硬件计数器）。
  3. 原生 Clang 24 Wave32 `iu8 WMMA`、`bf16 WMMA` 与 **ROCm 10.2 原生 `gfx1101` `hipBLASLt` (`BF16 -> FP32 HPA`)** 算力峰值 TOPS / TFLOPS 同场实测对决。
  4. PCIe 4.0 x16 锁页 H2D / D2H DMA 带宽（单向 & 双向并发）。
  5. **三种 GPU↔CPU 40 层往返门铃延迟实测对决**：① Mapped Pinned 缓存行轮询（`<hip/atomic>` `thread_scope_system`）+ `umwait`；② CPU `MOVDIR64B`/AVX2 直写 16 GiB ReBAR 设备显存 + GPU 系统域原子轮询；③ 传统 `hipEventSynchronize` 基线。
- **过关门禁**：全部实测上限写入 `/data/Excalibur/logs/m0_2_roofline.json` 并回填 `docs/LEDGER.md` 第 2 节表格；选定延迟最低的门铃方案（要求 40 层空载往返总耗时 **`< 0.5 ms`**）；`GTT < 64 MiB`。

### `M0.3` — 纯净 `llama.cpp` 真值工具构建与逐层参考张量导出
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §1 & §3.3、`docs/07-VERIFICATION-AND-PARITY.md` §3
- **需停线上服务吗**：**是**（加载 58 GiB `shard1+shard2` 导出参考张量需独占机器内存/显存）
- **产出文件**：在干净不改源码的 `/data/Avalon-latest/build` 补编 `llama-cli`、`llama-perplexity`；在 `/data/Excalibur/tools/` 编写 `dump_llamacpp_ref.cpp`（链接 `/data/Avalon-latest/build/bin/libllama.so`，通过 `cb_eval` 钩子按 `03 §3.3` 张量名精确截获中间张量）与 `tools/diff_tensors.py`。
- **导出内容**：固定 5 条覆盖全部边界的短序列（① 纯中文、② C++ 代码、③ 含 `<|endoftext|>` `248044` 触发 PLE 重置的序列、④ 长度 `2,100` token 跨过 `L > 2051` 触发 QSA Lightning Indexer Top-512 选块的序列、⑤ 20 条贪心解码前 64 token + 首步全词表 FP32 Logits 基准集），落盘至 `/data/Excalibur/ref_dumps/`。
- **过关门禁**：成功导出 Layer `0`（GDN）、Layer `1`（GDN+PLE）、Layer `3`（QSA，含 `L <= 2051` 与 `L > 2051` 两套）、Layer `39`、`h_nextn`、`result_norm`、`result_output` 及 `blk.40` MTP 真值张量；`diff_tensors.py` 自检通过。

### `M0.4` — `.xcal` 零拷贝解交织高速打包器 (`xcal-pack`)
- **按需读取文档**：`docs/LEDGER.md`、`docs/02-MODEL-QWEN4-SPEC.md` §3–5、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §1–2
- **需停线上服务吗**：否（纯磁盘 + CPU 流式转换，注意控制页缓存不挤爆运行态，或停服全速 20 线程写盘）
- **产出文件**：`include/xcal/pack_format.hpp`、`tools/xcal_pack.cpp`（C++ 多线程 `mmap` 直转，几分钟内完成 58 GiB 打包）、`src/core/pack_loader.cpp`
- **实现要点**：读取 `shard1` + `shard2`，将所有 `Q8_0` 权重无损拆分为 128 B 对齐的 `qs_plane` 与 `d_plane`（同时为 CPU 专家预计算每 32 元素的 `int16_t w_sum` 供 `vpdpbusd` 零开销符号补偿！），**原样保持 `shard1` 4 组同输入融合矩阵不拆分**并将专家/共享专家 `gate+up` 按行融合，提取覆盖 >99% 语料的 **升序 `uint32_t draft_vocab_65k[65536]` (`256 KiB` 零复制草稿提案头索引)**，将 `ffn_gate_inp` 校验零低位后无损存为 `BF16`，`blk.1.ple_conv1d` 存为 `F32`，`shard2` PLE 支持零额外磁盘直映射，生成 `manifest.json` 与校验和。
- **过关门禁**：编写反向还原抽检测试——随机抽 50 个稠密张量与 50 个专家，从 `.xcal` 反量化回 `FP32` 与原始 GGUF `to_float` 对比，要求 **`max_abs_err == 0.0f`（100% 逐位无损等价）**。

---

### `M1.1` — CPU `AVX-VNNI` 专家内核、异构无锁线程池与异步 PLE 查表
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md` §3、`docs/03-FORWARD-PASS-MATH.md` §2a & §2e & §3.2、`docs/05-KERNELS-GPU-AND-CPU.md` §1
- **需停线上服务吗**：**是**（使用 32 GiB 静态大页测真实专家延迟）
- **产出文件**：`include/xcal/cpu_pool.hpp`、`src/cpu/{cpu_pool.cpp,vnni_q8_moe.cpp,host_embd_ple.cpp}`、`tests/test_cpu_vnni.cpp`
- **过关门禁**：
  1. `vnni_q8_moe`（支持 $T = 1..5$）与 `ggml_vec_dot_q8_0_q8_0` 逐元素对拍：`rel_L2_err < 1e-4`。
  2. `host_embd_ple` 的 16 头 64 位质数模哈希（含 `248044` 截断边界）与 `M0.3` 导出的 `model.input_embed` 及 `ple_embd` **逐位 100% 相等**。
  3. 性能门禁：在 `5P + 8E` 物理核 + 2 MiB 巨页上，随机抽取未命中专家计算完整 SwiGLU `(gate+up -> silu -> down)`，有效 DRAM 带宽达到 **`M0.2` 实测上限的 `≥ 90%`**（单专家耗时 **`< 95 µs`**）。

### `M1.2` — GPU `gfx1101` 基础算子、Wave32 Decode GEMV (`T = 1..4`) 与单进程多臂 ABBA 快筛探针
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2b & §3.2、`docs/05-KERNELS-GPU-AND-CPU.md` §2 & §4
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/{hip_utils.hpp,hc_kernels.hip,gemv_decode.hip,moe_route_merge.hip}`、`bench/probe_kernels.hip`、`tools/kernel_iter.py`、`tests/test_hip_ops.cpp`
- **过关门禁**：
  1. `k_hc_mix_fused`（含 $T \le 8$ `F16` 激活规则与 `output_hc_*` 无 `inject` 模式）、`k_hc_combine`、`k_gemv_bf16_w32`、`k_gemv_q8s_w32`（`__builtin_amdgcn_sdot4` + 可选 `draft_vocab_65k` 升序 Gather）、`k_moe_route_part` 全部 `ScratchSize == 0`。
  2. 与 `M0.3` 真值 `hc_mixed-0`、`ffn_moe_topk-0`、`ffn_moe_weights_norm-0`、`result_output` 对拍：`rel_L2_err < 1.5e-4`；且同一专家在 GPU `k_gemv_q8s_w32` 与 CPU `vnni_q8_moe` 间 `max_abs_err < 1e-4`。
  3. 使用 `kernel_iter.py` + `probe_kernels.hip`（ABBA 交错 + `cand_p90 < base_p10` 稳健胜）筛选出最优 Wave 行块与 VGPR 配置，大矩阵实测显存带宽达到 **`M0.2` VRAM 实测上限的 `≥ 82%`**。

---

### `M2.1` — 单层前向对齐 I：GDN 循环层 (`blk.0`) 与 PLE 注入层 (`blk.1`)
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2a.3 & §2c & §2h、`docs/05-KERNELS-GPU-AND-CPU.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/{ple_kernels.hip,gdn_decode.hip}`、`tests/test_single_layer.cpp`（GDN & PLE 部分）
- **过关门禁**：喂入 `M0.3` 导出的真实 `hc_init` 与多步状态，验证 `blk.0` 与 `blk.1`（含 `signed-sqrt sigmoid`、`K=4,D=3` 膨胀卷积、`1/sqrt(sum+1e-6)` L2Norm、32 头寄存器状态递推、`gdn_replay` 延迟重放与 **`sigmoid(z)` 门控 RMSNorm**）：单层输出 `l_last-0`、`l_last-1` 相对 `llama.cpp` 真值 **`rel_L2_err < 3.0e-4`**，`ScratchSize == 0`。

### `M2.2` — 单层前向对齐 II：QSA 稀疏全注意力层 (`blk.3`，短文直通 + 长文 Top-512 选块)
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2d–2e、`docs/05-KERNELS-GPU-AND-CPU.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/qsa_decode.hip`、扩充 `tests/test_single_layer.cpp`（覆盖 $L \le 2051$ 稠密因果路径与 $L = 2100$ 4-token 均值池化 + 首元素位置 IMRoPE + Lightning Indexer `ReLU` 打分 Top-512 路径）
- **过关门禁**：在 $L \le 2051$ 和 $L = 2100$ 两组真值下，`indexer_score-3`、`indexer_top_k-3` 选块重合率 **`≥ 99.8%`**，整层输出 `l_last-3`（含 MoE + Sigmoid 门控共享专家）相对真值 **`rel_L2_err < 4.0e-4`**。

---

## 3. 第二阶段任务书：`M3`–`M8`（端到端闭环、零同步调度、MTP、WMMA Prefill 与上线验收）

### `M3.1` — 首个 40 层端到端 Decode 引擎（静态热专家池，32K 上下文，无 MTP）
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2f、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §3–4、`docs/07-VERIFICATION-AND-PARITY.md` §3.2
- **需停线上服务吗**：**是**
- **产出文件**：`include/xcal/{state_manager.hpp,expert_cache.hpp,engine.hpp,tokenizer.hpp}`、`src/core/tokenizer.cpp`、`src/runtime/{state_manager.cpp,expert_cache.cpp,engine.cpp}`（先用稳妥的同步调度跑通 40 层全链路 + `qwen4` Tiktoken 分词器）、`tests/test_e2e_decode.cpp`
- **过关门禁**：
  1. 40 层跑完后的 `result_norm` 相对 `llama.cpp` 真值 `rel_L2_err < 1.5e-3`；20 条基准测试集首步全词表 Logits **平均 `KL < 1.0e-3`**。
  2. 20 条中英/代码/数学 Prompt 贪心解码（`temp=0`）前 64 个 token 与 `llama.cpp` 一致率 **`≥ 95%`**。
  3. 全程 `GTT < 64 MiB`、`VmSwap = 0 kB`。

### `M4.1` — 零同步门铃交接、HIP Graph 整图/分段捕获与在线自适应热专家替换
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §4、`docs/06-SCHEDULER-AND-RUNTIME.md` §1
- **需停线上服务吗**：**是**
- **产出文件**：`include/xcal/doorbell.hpp`、升级 `src/runtime/{engine.cpp,expert_cache.cpp}` 与 `tools/expert_profile.py`
- **实现要点**：按 `M0.2` 胜出的最低延迟门铃机制（锁页 `umwait` 或 ReBAR 直写）替换同步屏障；实测对比「按验证宽度 $T \in \{1,2,3,4\}$ 预捕获一形状一张 40 层整图 HIP Graph（单流严禁补齐废列）」与「分段 Graph」；接入非均匀层间配额热专家表（**`3,502` 槽 @ 32K / `3,398` 槽 @ 512K 分层档**）与 `stream_sdma` 在线无阻塞滑动 LFU 换入。
- **过关门禁**：贪心输出与 `M3.1` 完全一致；记录纯单 token（`MTP=off`）稳态 Decode `tok/s`、平均专家命中率 $h$ 与每步交接净开销。

### `M5.1` — 原生同源 MTP (`blk.40`) 多步自链草稿、验证与 `gdn_replay` 无损回滚
- **按需读取文档**：`docs/LEDGER.md`、`docs/02-MODEL-QWEN4-SPEC.md` §3.2 (`blk.40`)、`docs/03-FORWARD-PASS-MATH.md` §2g–2h、`docs/06-SCHEDULER-AND-RUNTIME.md` §3
- **需停线上服务吗**：**是**
- **产出文件**：`src/runtime/mtp_drafter.cpp`、升级 `src/runtime/{state_manager.cpp,engine.cpp}`、扩充 `tests/test_e2e_decode.cpp`
- **实现要点**：实现 `blk.40`（`nextn.enorm/hnorm/eh_proj` + QSA + MoE + `nextn.hc_head_*` + **`draft_vocab_65k` 升序 65K 高频提案头 Gather**），支持 $S \le 3$ 自链草稿（第 $i=0$ 步合批刷新上一轮已接受 token 的真实 $h^{\text{tgt}}$ KV 并提前裁剪跳过追赶行 MoE；**加入单流草稿置信度早停 `draft min-p` 防止废草稿拉起额外 CPU 冷专家读取**，及可选前文 `suffix copy` 零成本旁路）、主干动态打包宽度 $K = 1 + S_{\text{act}}$ **全 `248,320` 词表严格无损验证**、精确拒绝采样以及 `gdn_replay` + 6 槽卷积历史微秒级无损回滚。
- **过关门禁**：
  1. `temp=0` 下 `MTP=3` 与 `MTP=off` 在 20 条测试集上前 64 token 自洽一致率 **`≥ 99%`**；人工强制制造连续全拒回滚压力测试 1,000 步后，循环状态与从未投机过的基准逐位零脏残留。
  2. 实测平均接受长度 $\bar{\alpha}$ 与端到端 Decode 速度：目标在现态 DDR4-2666 下稳定超越 Strata 二期基线（冲击 **`75–88+ tok/s`**）。

---

### `M6.1` — Wave32 `iu8` 分组专家 WMMA、稠密 `BF16` (`WMMA` vs `hipBLASLt 10.2`) 择优与 PCIe 双缓冲流
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §2、`docs/05-KERNELS-GPU-AND-CPU.md` §3、`docs/06-SCHEDULER-AND-RUNTIME.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/prefill/{wmma_bf16_gemm.hip,wmma_iu8_moe.hip}`、`tests/test_prefill_parity.cpp`（GEMM & MoE 部分）
- **实现要点**：锁定 Prefill 内部微批上限 **`chunk = 512 / 1024`**（常驻激活工作区 `≤ 48 MiB`，释放 `+172 MiB` 显存给热专家池）；`Q8_0S` 分组专家与 `output.weight` 直接调用 AMD Clang 24 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`（由 `kernel_iter.py` ABBA 快筛定最优 Tile）；稠密 `BF16` 投影按 `QKV/AttnOut/SSMOut` 真实形状在 `chunk=512/1024` 下实测对比手写 `_bf16_w32` 与 ROCm 10.2 `hipBLASLt (gfx1101 HPA)` 并绑定最快路径；配合 `stream_sdma` 2×`96 MiB` 乒乓缓冲流式搬运非常驻激活专家。
- **过关门禁**：自研内核全部 `ScratchSize == 0`（并经 `rocprofv3` 核查零异常 Bank Conflict）；单算子相对 `llama.cpp` `rel_L2_err < 2.0e-4`；`chunk = 512..1024` 下稠密 `BF16` GEMM 算力达成率 **`≥ 65%`** `M0.2` 峰值，MoE 层端到端 PCIe 等待占比 **`< 5%`**。

### `M6.2` — Prefill 分块并行 GDN (WY Chunk-64) 与 Wave32 FlashAttention-2 长文管线
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2c.4 & §2d.3–4、`docs/05-KERNELS-GPU-AND-CPU.md` §3.4
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/prefill/{gdn_chunk64.hip,qsa_prefill_fa2.hip}`、接入 `src/runtime/engine.cpp` Prefill 整链路（任意长文按 `chunk = 1024` 流式推进，严格保持末块 `n_rs_seq+1` 回滚槽填充不变量）
- **过关门禁**：
  1. `T=4096` 与 `T=16384` 分块 Prefill 产出的末位置全词表 Logits 与 `T=1` 逐步推进对比：**平均 `KL < 1.0e-3`**。
  2. 4K / 12K / 32K 冷输入吞吐实测：目标突破 **`3,800–5,000+ tok/s`**（全面超越 Strata 现网 `2,605 / 3,329 / 3,427 tok/s`）。

---

### `M7.1` — 512K QSA 分层存储、内存前缀缓存 + NVMe 会话水合、OpenAI 服务层与现网全量验收
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §3.2、`docs/06-SCHEDULER-AND-RUNTIME.md` §4、`docs/07-VERIFICATION-AND-PARITY.md` §4
- **需停线上服务吗**：**是**（作为 `:18080` 候选后端跑全量现网魔鬼验收）
- **产出文件**：`src/server/main_server.cpp`（支持 OpenAI `/v1/chat/completions` 流式 SSE、`<think>`、`reasoning_effort`、`<tool_call>`、`/health`、`/v1/models`）、`Tier-512K` 主存锁页 KV + 显存 `352 MiB` 全量池化索引器 + `32K` 热 KV 窗、8 槽内存前缀检查点 + **NVMe 整序列原子「会话水合（Session Hydration）」持久化恢复**，以及 `systemd` / `llm-switch` 档位文件 `excalibur.conf`。
- **终极上线门禁**：
  1. `python3 /data/benchmarks/qwen4_tune_r2/qwen4_ab_r2.py excalibur_check`：**20 / 20 无损 PASS**，对比并记录冷/热 Prefill、复用 TTFT 与 Decode 全指标。
  2. `python3 /data/benchmarks/stress_dilution_cache.py`：**170K 双轮 + 290K 三轮 100% PASS**（4 针 + 2 干扰排除 + 跨段算术 + Python 代码合成 + 严格 JSON）；且验证 130K+ 长会话停机落盘水合重启后 TTFT **`< 4 s`**、贪心输出 **SHA-256 100% 一致**。
  3. 跑完后检查：ROCm 10.2 硬 `RPATH` 零串库、`GTT < 64 MiB`、`VmSwap == 0 kB`、显存与 RSS 零泄漏；验收达标后即可通过 `llm-switch excalibur` 随时热切上线！

---

### `M8.1`（后续扩展） — 128 GB 内存满血档、可选 `rk4v4` 4-bit KV、视觉 `mmproj` 与 `Qwen3.8-Flash-Next`
- **触发时机**：`M7.1` 稳定上线后，或你完成 **128 GB 内存（推荐 4×32 GB DDR4-3200/3600 同套条）** 升级后开启。
- **扩展内容**：
  1. **128 GB 档位**：开启 `shard2` `20.27 GiB` PLE 全量 `mlock` 硬锁页 + 64 槽多会话前缀检查点池（`~4 GiB`）+ 全量 `FP16` 512K 主存 KV，并重新运行 `M0.2` 标定高频内存带来的 Decode 跃升。
  2. **可选 `--kv-quant rk4v4` 超长文极限压缩档（默认关闭）**：针对 `head_dim = 256` 实现归一化 Sylvester Hadamard 正交旋转 + 64 维分组 RMS + 固定 16 级高斯 Lloyd-Max 码表（映射为对称 INT8 `±{6,18,31,44,58,75,96,127}` 复用 `gfx1101` `__builtin_amdgcn_sdot4`）+ V 路 G32 INT4（共 **`4.375 bits/值`**），供 `512K–1M` 极限容量或多会话并发选配（需独立通过 PPL 与 290K 四针质量门）。
  3. **视觉支持（`mmproj-BF16.gguf`）与可选并行块草稿器槽位**：实现 27 层 `BF16` ViT + `2×2` `qwen3vl_merger`（`861 MiB`，激活 3D IMRoPE 与 `ple.image_token_id = 248056`）；同时预留同词表并行块式 Drafter（如 `DFlash2`）插件接口。
  3. **同族模型 `Qwen3.8-Flash-Next` (`UD-Q4_K_XL`, `103.7 GiB`)**：复用同一套 `qwen4exp` 引擎骨架与零同步调度器，仅在 `src/cpu/` 与 `src/hip/` 增补 `UD-Q4_K_XL` 所需的 `Q4_K`/`Q6_K` 算子插件即可一套引擎通吃两代主力模型。
