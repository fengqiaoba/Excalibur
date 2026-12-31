# 08 — 完整代码目录树与分阶段原子任务实施清单 (`M0.1` → `M10.5` 现状)

> [!IMPORTANT]
> **当前全线状态（M10.5 现网验收态，承接 M10.4 封箱基线）**：`M0.1` → `M7.1`、`KV-INT8` 双档、`M8.1-Vision`、ReBAR/DDR4-3200 深度调优（Stage 3–9.5）及 **`M10.2` → `M10.5`** 全部 **`DONE`**（`354/354` `gfx1101` 内核 `ScratchSize=0 & Spill=0`、`3,274` 生产热槽、峰值 `GTT=41.33 MiB` [常驻 `33.32 MiB`]、`VmSwap=0 kB`）。仅 **`M8.1`（128 GB 内存扩容档 / `rk4v4` / `Qwen3.8-Flash-Next`）** 为 **`DEFERRED`**。

## 0. 里程碑完成总表（M10.5 现状）

| 里程碑 | 核心范围 | 状态 | 实测落地摘要 |
|---|---|---|---|
| `M0.1`–`M0.4` | ROCm 10.2 隔离骨架、Roofline 标定、`llama.cpp` 真值导出、`.xcal` 打包器 | **`DONE`** | 零 7.1 串库、`xcal-pack` 反量化 `max_abs_err = 0.0f` |
| `M1.1`–`M2.2` | CPU `AVX-VNNI`、GPU Wave32 Decode、GDN/PLE 与 QSA 单层对齐 | **`DONE`** | `rel_L2 = 0.0f` / `< 3e-4`、`512/512` 索引器 100% 重合 |
| `M3.1`–`M5.1` | 40 层端到端 Decode、ReBAR 零同步门铃 + HIP Graph、原生 `blk.40` MTP | **`DONE`** | 40-hop `MOVDIR64B` `0.225 ms`、`1280/1280` 精确 + 1,000 步 `0` 脏位回滚 |
| `M6.1`–`M7.1` | `iu8`/`BF16` WMMA Prefill、Chunk-64 GDN + FA-2、512K 分层 + NVMe 水合 + `:18080` 服务 | **`DONE`** | 4K–290K 冷 Prefill `3,470–4,071 tok/s`、`180K` NVMe 水合 `0.73 s` |
| `KV-INT8` + `M8.1-Vision` | `--kv int8` (`Q8_0` `544 B/tok`) 默认 + `--kv fp16` 双档；零常驻动态视觉 (`mmproj`) | **`DONE`** | 生产 `3,274` 热槽；视觉 `35–42 ms` (`cos >= 0.99995`，`3,367==3,367` 0 槽损) |
| `Stage 3–9.5` | DDR4-3200 (`43.3 GB/s`) + 16 GiB ReBAR + `T=1..5` 自适应 `MTP=4` + `CachedTTFT4` + 30G NVMe LRU | **`DONE`** | 暖态 `99.4–114 tok/s`、290K `78–81 tok/s`、`CachedTTFT4 = 0.11 s`、PPL `8.1552` (`-0.45%`) |
| `M10.2`–`M10.3` | GPU Wave32 `temp>0` 拒绝采样 + `ple_ngram` 后台预热 + `/v1/status` + 多轮 MTP + 原生 GPU 惩罚 + 思考默认 | **`DONE`** | `acc = 0.1 ms`、`temp>0+penalty` `80–98 tok/s`、`0 majflt/s`、`preserve_think=false`、无锁 `/v1/status` |
| `M10.4` | 多模态长会话满血三件套（分段宏批 + 部分 LCP 回滚 + 多模态 GPU MTP + RDNA3 一致性栅栏） | **`DONE`** | 18K 多模态 `3,532 tok/s`、图后宏批 `3,615–4,161 tok/s`、LCP `18K+ / >32K 99.92%` (`0.000e+00`)、多模态 MTP `80.1–89.6 tok/s`、`90/90` 跨重启零分叉 |
| `M10.5` | `>32K` 跨窗 MTP `host_kv` 水位解耦、SSE 流式错误帧与 `tool_calls.id` 全局唯一性加固 | **`DONE`** | `1ce9133`：跨 `32,768` 多模态增量（`32,447→33,532`）与纯文本冷推（`33,692`）HTTP SSE 全程 MTP ON、`0` 错帧；`qwen4_ab_r2` 连续 2 遍 `20/20` SHA 100% 比特一致；跨轮 `tool_calls.id` 唯一 |
| `M8.1` | 128 GB 内存扩容档、可选 `rk4v4` 4-bit KV 与 `Qwen3.8-Flash-Next` 适配 | **`DEFERRED`** | 锁定 96 GB DDR4-3200 完成核心交付，128 GB 扩容暂缓 |

---

## 1. Excalibur 实际源码目录树（M10.4 现状）

```text
Excalibur/
├── CMakeLists.txt                   # 固定 gfx1101 + -march=raptorlake + ROCm 10.2 硬 DT_RPATH
├── README.md / AGENTS.md
├── deploy/excalibur.conf.example    # 96 GB DDR4-3200 / Tier-512K / --kv int8 / --vision dynamic 模板
├── docs/                            # 00..09 规格书 + LEDGER.md (跨对话唯一状态账本)
├── include/xcal/
│   ├── config.hpp                   # Qwen4-35B-A3B 编译期 constexpr 超参常量
│   ├── types.hpp                    # bf16, fp16, Q8_0S 解交织平面视图, 缓存行对齐宏
│   ├── telemetry.hpp                # /sys/class/drm/card1 VRAM/GTT/功耗 + rdtsc 计时器
│   ├── pack_format.hpp              # .xcal manifest 与二进制对齐头结构
│   ├── memory_arena.hpp             # 2MiB/1GiB 巨页池, ReBAR/Pinned 分配器, 静态 VRAM 池
│   ├── cpu_pool.hpp                 # CPU 0 主控协同 + 6P+8E 14 物理核无锁 Tile 线程池
│   ├── doorbell.hpp                 # LayerDoorbell & CpuReplyBox (16 GiB ReBAR MOVDIR64B 0.225 ms)
│   ├── state_manager.hpp            # 11 层 QSA KV (int8/fp16)+索引器 + 30 层 GDN + gdn_replay
│   ├── expert_cache.hpp             # 3,274 生产 VRAM 热专家槽 + 确定性异步 LFU + RDNA3 一致性栅栏
│   ├── hip_ops.hpp / gdn_ple_ops.hpp / qsa_ops.hpp / prefill_ops.hpp / prefill_attn_ops.hpp
│   ├── gpu_sampler.hpp              # M10.2/M10.3 GPU Wave32 temp>0 拒绝采样 + 原生惩罚核接口
│   ├── vision.hpp                   # M8.1-Vision 零常驻动态视觉编码与 2D/3D IMRoPE 接口
│   ├── mtp_drafter.hpp              # blk.40 自适应 MTP=4 (T_max=5) + flush_catchup_kv
│   ├── prefill_pipeline.hpp         # 32K 宏批 / 2048 微块 + M10.4a 多模态分段宏批
│   ├── prefix_cache.hpp             # 8 槽/6 GiB RAM 前缀缓存 + M10.4b 多模态 LCP + 30 GiB NVMe LRU
│   ├── engine.hpp                   # 主干 40 层 + MTP + Vision 推理引擎核心
│   ├── tokenizer.hpp                # Qwen4 GPT2/Tiktoken 分词器 + Chat Template / Tool 解析
│   └── http_server.hpp / server_backend.hpp # OpenAI HTTP/SSE + 无锁 GET /v1/status
├── src/
│   ├── core/                        # telemetry.cpp, memory_arena.cpp, pack_loader.cpp, tokenizer.cpp
│   ├── cpu/                         # cpu_pool.cpp, vnni_q8_moe.cpp, host_embd_ple.cpp
│   ├── hip/
│   │   ├── hip_utils.hpp / gemv_kernels.cuh / hc_kernels.hip / ple_kernels.hip
│   │   ├── gemv_decode.hip / gdn_decode.hip / qsa_decode.hip / moe_route_merge.hip
│   │   ├── gpu_sampler.hip          # M10.2/M10.3 GPU Wave32 采样/拒绝/惩罚内核
│   │   ├── vision_vit.hip           # M8.1-Vision Wave32 WMMA FA-2 + XOR-Swizzle BF16 GEMM
│   │   └── prefill/                 # wmma_bf16_gemm.hip, wmma_iu8_moe.hip, gdn_chunk64.hip, qsa_prefill_fa2.hip
│   ├── runtime/                     # state_manager, expert_cache, mtp_drafter, prefill_pipeline, prefix_cache, vision_encoder, engine
│   └── server/                      # http_protocol.cpp, server_backend.cpp, main_server.cpp
├── tools/                           # xcal_pack.cpp, dump_llamacpp_ref.cpp, diff_tensors.py, kernel_iter.py, expert_profile.py
├── bench/                           # smoke_gfx1101.hip, bench_roofline.hip, probe_kernels.hip
└── tests/                           # test_{xcal_pack,cpu_vnni,hip_ops,single_layer*,runtime_foundations,vision_parity,mtp_drafter,prefill*,e2e_*,server_hydration}.cpp
```

---

## 2. 第一阶段任务书：`M0`–`M2`（基建、物理天花板、真值导出与算子/单层对齐）

### `M0.1` `[DONE]` — ROCm 10.2.0 检视、CMake+HIP 硬 `RPATH` 编译骨架与硬件遥测库
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md`（全篇）
- **前置检查**：先检查 `/opt/rocm/core-10.2/lib/llvm/bin/amdclang++` 是否已就位（若未装，提示用户执行 `01 §5.1` 的一次性 `sudo apt install` 精简 ROCm 10.2.0 命令）。
- **需停线上服务吗**：**否**（仅做编译与轻量 `telemetry` 读 `/sys` / `amdsmi`，不占大显存；如需运行 `smoke_gfx1101` 小核函数，若显存不足 64 MiB 再临时停止常驻 GPU 服务）
- **产出文件**：在 `$XCAL_ROOT` 编写 `CMakeLists.txt`（绑定 `/opt/rocm/core-10.2`、Ninja、`DT_RPATH` 零 7.1 串库隔离）、`include/xcal/{config.hpp,types.hpp,telemetry.hpp}`、`src/core/telemetry.cpp` 及最小设备自检程序 `bench/smoke_gfx1101.hip`（验证 **AMD Clang 24** `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`、`__builtin_amdgcn_sdot4`、`<hip/atomic>` `thread_scope_system`、`hipBLASLt 10.2` 初始化，以及 `-march=raptorlake` `_mm256_dpbusd_epi32` / `_tpause` 编译运行全通）。
- **过关门禁**：
  1. `cmake` + `ninja` 零警告通过，`ldd build/smoke_gfx1101` 验证所有 ROCm 动态库 **100% 指向 `/opt/rocm/core-10.2/lib/`**（零 `/usr` 7.1 串库），且 `-Rpass-analysis=kernel-resource-usage` 打印 `ScratchSize: 0`。
  2. `smoke_gfx1101`（及 `/opt/rocm/core-10.2/bin/rocprofv3 --hip-trace` 冒烟）正确打印 ROCm `10.2`、`gfx1101` 60 CU、ReBAR 16 GiB、实时 VRAM/GTT/温度及 14 物理核亲和性自检 PASS。

### `M0.2` `[DONE]` — 硬件理论上限微基准套件（DRAM / VRAM / WMMA / PCIe / 零同步门铃）
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md` §2–4、`docs/06-SCHEDULER-AND-RUNTIME.md` §1
- **需停线上服务吗**：**是**（先停止常驻 GPU 服务（具体命令见本地 `LOCAL_ENV.md`），独占 16 GiB VRAM 与 `16,500` 个 2 MiB 静态大页）
- **产出文件**：`include/xcal/memory_arena.hpp`、`src/core/memory_arena.cpp`、`bench/bench_roofline.hip`
- **测量内容**：
  1. 32 GiB 静态 2 MiB 巨页池上的多线程 AVX2 流式读带宽：分别测 **仅 5P (`2,4,6,8,10`)**、**仅 8E (`12..19`)**、**5P+8E 混合**、以及 **加入 P 核超线程** 四组，定量得出 P/E 单核带宽比与全机 DRAM 真实天花板。
  2. `gfx1101` 60 CU 显存顺序读带宽（目标接近 `530–560 GB/s`）与 64 MiB MALL 命中带宽（配合 `rocprofv3` 采集硬件计数器）。
  3. 原生 Clang 24 Wave32 `iu8 WMMA`、`bf16 WMMA` 与 **ROCm 10.2 原生 `gfx1101` `hipBLASLt` (`BF16 -> FP32 HPA`)** 算力峰值 TOPS / TFLOPS 同场实测对决。
  4. PCIe 4.0 x16 锁页 H2D / D2H DMA 带宽（单向 & 双向并发）。
  5. **三种 GPU↔CPU 40 层往返门铃延迟实测对决**：① Mapped Pinned 缓存行轮询（`<hip/atomic>` `thread_scope_system`）+ `umwait`；② CPU `MOVDIR64B`/AVX2 直写 16 GiB ReBAR 设备显存 + GPU 系统域原子轮询；③ 传统 `hipEventSynchronize` 基线。
- **过关门禁**：全部实测上限写入 `$XCAL_ROOT/logs/m0_2_roofline.json` 并回填 `docs/LEDGER.md` 第 2 节表格；选定延迟最低的门铃方案（要求 40 层空载往返总耗时 **`< 0.5 ms`**）；`GTT < 64 MiB`。

### `M0.3` `[DONE]` — 纯净 `llama.cpp` 真值工具构建与逐层参考张量导出
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §1 & §3.3、`docs/07-VERIFICATION-AND-PARITY.md` §3
- **需停线上服务吗**：**是**（加载 58 GiB `shard1+shard2` 导出参考张量需独占机器内存/显存）
- **产出文件**：在干净不改源码的 `$LLAMA_CPP_DIR/build` 补编 `llama-cli`、`llama-perplexity`；在 `$XCAL_ROOT/tools/` 编写 `dump_llamacpp_ref.cpp`（链接 `$LLAMA_CPP_DIR/build/bin/libllama.so`，通过 `cb_eval` 钩子按 `03 §3.3` 张量名精确截获中间张量）与 `tools/diff_tensors.py`。
- **导出内容**：固定 5 条覆盖全部边界的短序列（① 纯中文、② C++ 代码、③ 含 `<|endoftext|>` `248044` 触发 PLE 重置的序列、④ 长度 `2,100` token 跨过 `L > 2051` 触发 QSA Lightning Indexer Top-512 选块的序列、⑤ 20 条贪心解码前 64 token + 首步全词表 FP32 Logits 基准集），落盘至 `$XCAL_ROOT/ref_dumps/`。
- **过关门禁**：成功导出 Layer `0`（GDN）、Layer `1`（GDN+PLE）、Layer `3`（QSA，含 `L <= 2051` 与 `L > 2051` 两套）、Layer `39`、`h_nextn`、`result_norm`、`result_output` 及 `blk.40` MTP 真值张量；`diff_tensors.py` 自检通过。

### `M0.4` `[DONE]` — `.xcal` 零拷贝解交织高速打包器 (`xcal-pack`)
- **按需读取文档**：`docs/LEDGER.md`、`docs/02-MODEL-QWEN4-SPEC.md` §3–5、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §1–2
- **需停线上服务吗**：否（纯磁盘 + CPU 流式转换，注意控制页缓存不挤爆运行态，或停服全速 20 线程写盘）
- **产出文件**：`include/xcal/pack_format.hpp`、`tools/xcal_pack.cpp`（C++ 多线程 `mmap` 直转，几分钟内完成 58 GiB 打包）、`src/core/pack_loader.cpp`
- **实现要点**：读取 `shard1` + `shard2`，将所有 `Q8_0` 权重无损拆分为 128 B 对齐的 `qs_plane` 与 `d_plane`（同时为 CPU 专家预计算每 32 元素的 `int16_t w_sum` 供 `vpdpbusd` 零开销符号补偿！），**原样保持 `shard1` 4 组同输入融合矩阵不拆分**并将专家/共享专家 `gate+up` 按行融合，提取覆盖 >99% 语料的 **升序 `uint32_t draft_vocab_65k[65536]` (`256 KiB` 零复制草稿提案头索引)**，将 `ffn_gate_inp` 校验零低位后无损存为 `BF16`，`blk.1.ple_conv1d` 存为 `F32`，`shard2` PLE 支持零额外磁盘直映射，生成 `manifest.json` 与校验和。
- **过关门禁**：编写反向还原抽检测试——随机抽 50 个稠密张量与 50 个专家，从 `.xcal` 反量化回 `FP32` 与原始 GGUF `to_float` 对比，要求 **`max_abs_err == 0.0f`（100% 逐位无损等价）**。

---

### `M1.1` `[DONE]` — CPU `AVX-VNNI` 专家内核、异构无锁线程池与异步 PLE 查表
- **按需读取文档**：`docs/LEDGER.md`、`docs/01-HARDWARE-AND-ENV.md` §3、`docs/03-FORWARD-PASS-MATH.md` §2a & §2e & §3.2、`docs/05-KERNELS-GPU-AND-CPU.md` §1
- **需停线上服务吗**：**是**（使用 32 GiB 静态大页测真实专家延迟）
- **产出文件**：`include/xcal/cpu_pool.hpp`、`src/cpu/{cpu_pool.cpp,vnni_q8_moe.cpp,host_embd_ple.cpp}`、`tests/test_cpu_vnni.cpp`
- **过关门禁**：
  1. `vnni_q8_moe`（支持 $T = 1..5$）与 `ggml_vec_dot_q8_0_q8_0` 逐元素对拍：`rel_L2_err < 1e-4`。
  2. `host_embd_ple` 的 16 头 64 位质数模哈希（含 `248044` 截断边界）与 `M0.3` 导出的 `model.input_embed` 及 `ple_embd` **逐位 100% 相等**。
  3. 性能门禁：在 `5P + 8E` 物理核 + 2 MiB 巨页上，随机抽取未命中专家计算完整 SwiGLU `(gate+up -> silu -> down)`，有效 DRAM 带宽达到 **`M0.2` 实测上限的 `≥ 90%`**（单专家耗时 **`< 95 µs`**）。

### `M1.2` `[DONE]` — GPU `gfx1101` 基础算子、Wave32 Decode GEMV (`T = 1..4`) 与单进程多臂 ABBA 快筛探针
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2b & §3.2、`docs/05-KERNELS-GPU-AND-CPU.md` §2 & §4
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/{hip_utils.hpp,hc_kernels.hip,gemv_decode.hip,moe_route_merge.hip}`、`bench/probe_kernels.hip`、`tools/kernel_iter.py`、`tests/test_hip_ops.cpp`
- **过关门禁**：
  1. `k_hc_mix_fused`（含 $T \le 8$ `F16` 激活规则与 `output_hc_*` 无 `inject` 模式）、`k_hc_combine`、`k_gemv_bf16_w32`、`k_gemv_q8s_w32`（`__builtin_amdgcn_sdot4` + 可选 `draft_vocab_65k` 升序 Gather）、`k_moe_route_part` 全部 `ScratchSize == 0`。
  2. 与 `M0.3` 真值 `hc_mixed-0`、`ffn_moe_topk-0`、`ffn_moe_weights_norm-0`、`result_output` 对拍：`rel_L2_err < 1.5e-4`；且同一专家在 GPU `k_gemv_q8s_w32` 与 CPU `vnni_q8_moe` 间 `max_abs_err < 1e-4`。
  3. 使用 `kernel_iter.py` + `probe_kernels.hip`（ABBA 交错 + `cand_p90 < base_p10` 稳健胜）筛选出最优 Wave 行块与 VGPR 配置，大矩阵实测显存带宽达到 **`M0.2` VRAM 实测上限的 `≥ 82%`**。

---

### `M2.1` `[DONE]` — 单层前向对齐 I：GDN 循环层 (`blk.0`) 与 PLE 注入层 (`blk.1`)
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2a.3 & §2c & §2h、`docs/05-KERNELS-GPU-AND-CPU.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/{ple_kernels.hip,gdn_decode.hip}`、`tests/test_single_layer.cpp`（GDN & PLE 部分）
- **过关门禁**：喂入 `M0.3` 导出的真实 `hc_init` 与多步状态，验证 `blk.0` 与 `blk.1`（含 `signed-sqrt sigmoid`、`K=4,D=3` 膨胀卷积、`1/sqrt(sum+1e-6)` L2Norm、32 头寄存器状态递推、`gdn_replay` 延迟重放与 **`sigmoid(z)` 门控 RMSNorm**）：单层输出 `l_last-0`、`l_last-1` 相对 `llama.cpp` 真值 **`rel_L2_err < 3.0e-4`**，`ScratchSize == 0`。

### `M2.2` `[DONE]` — 单层前向对齐 II：QSA 稀疏全注意力层 (`blk.3`，短文直通 + 长文 Top-512 选块)
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2d–2e、`docs/05-KERNELS-GPU-AND-CPU.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/qsa_decode.hip`、扩充 `tests/test_single_layer.cpp`（覆盖 $L \le 2051$ 稠密因果路径与 $L = 2100$ 4-token 均值池化 + 首元素位置 IMRoPE + Lightning Indexer `ReLU` 打分 Top-512 路径）
- **过关门禁**：在 $L \le 2051$ 和 $L = 2100$ 两组真值下，`indexer_score-3`、`indexer_top_k-3` 选块重合率 **`≥ 99.8%`**，整层输出 `l_last-3`（含 MoE + Sigmoid 门控共享专家）相对真值 **`rel_L2_err < 4.0e-4`**。

---

## 3. 第二阶段任务书：`M3`–`M10.4`（端到端闭环、零同步调度、MTP、WMMA Prefill、视觉与多模态满血上线）

### `M3.1` `[DONE]` — 首个 40 层端到端 Decode 引擎（静态热专家池，32K 上下文，无 MTP）
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2f、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §3–4、`docs/07-VERIFICATION-AND-PARITY.md` §3.2
- **需停线上服务吗**：**是**
- **产出文件**：`include/xcal/{state_manager.hpp,expert_cache.hpp,engine.hpp,tokenizer.hpp}`、`src/core/tokenizer.cpp`、`src/runtime/{state_manager.cpp,expert_cache.cpp,engine.cpp}`（先用稳妥的同步调度跑通 40 层全链路 + `qwen4` Tiktoken 分词器）、`tests/test_e2e_decode.cpp`
- **过关门禁**：
  1. 40 层跑完后的 `result_norm` 相对 `llama.cpp` 真值 `rel_L2_err < 1.5e-3`；20 条基准测试集首步全词表 Logits **平均 `KL < 1.0e-3`**。
  2. 20 条中英/代码/数学 Prompt 贪心解码（`temp=0`）前 64 个 token 与 `llama.cpp` 一致率 **`≥ 95%`**。
  3. 全程 `GTT < 64 MiB`、`VmSwap = 0 kB`。

### `M4.1` `[DONE]` — 零同步门铃交接、HIP Graph 整图/分段捕获与在线自适应热专家替换
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §4、`docs/06-SCHEDULER-AND-RUNTIME.md` §1
- **需停线上服务吗**：**是**
- **产出文件**：`include/xcal/doorbell.hpp`、升级 `src/runtime/{engine.cpp,expert_cache.cpp}` 与 `tools/expert_profile.py`
- **实现要点**：按 `M0.2` 胜出的非对称 `MOVDIR64B` + 16 GiB ReBAR 门铃替换同步屏障（实测 40-hop `0.225 ms`）；预捕获一形状一张 40 层 Full-40L HIP Graph（后续在 Stage 4 扩展至 `T ∈ {1..5}` 与 `>32K` 11 段 `LongCtxGraphSet`）；接入 30 篇多语料 `STRP v1` 真实热表（`expert-profile-excalibur-40x256.bin`，生产 Tier-512K 自动适配 **`3,274` 槽**）与 `stream_sdma` 在线确定性滑动 LFU 换入。
- **过关门禁（已全 PASS）**：贪心输出与 `M3.1` 100% 逐位一致；后续结合 RDNA3 GL2/MALL 一致性栅栏实现 `90/90` 跨重启零分叉。

### `M5.1` `[DONE]` — 原生同源 MTP (`blk.40`) 多步自链草稿、验证与 `gdn_replay` 无损回滚
- **按需读取文档**：`docs/LEDGER.md`、`docs/02-MODEL-QWEN4-SPEC.md` §3.2 (`blk.40`)、`docs/03-FORWARD-PASS-MATH.md` §2g–2h、`docs/06-SCHEDULER-AND-RUNTIME.md` §3
- **需停线上服务吗**：**是**
- **产出文件**：`src/runtime/mtp_drafter.cpp`、升级 `src/runtime/{state_manager.cpp,engine.cpp}`、扩充 `tests/test_e2e_mtp.cpp`
- **实现要点**：实现 `blk.40` + `draft_vocab_65k` 升序 65K 提案头 Gather、`min-p` 置信度早停、距离感知 N-gram 后缀复用、全 `248,320` 词表严格无损验证与 `gdn_replay` 微秒级回滚（后续在 R3-b/M10.2–M10.4 升级为自适应 `MTP=4` [`T_max=5`] + GPU Wave32 带温度/惩罚采样 + 多模态 MTP）。
- **过关门禁（已全 PASS）**：
  1. `temp=0` 下 20 条测试集 `1280/1280 = 100.00%` 双模一致；1,000 步全拒回滚 `0` 脏位（`rn_rel_L2 = 0.000e+00`）。
  2. 在当前 DDR4-3200 + 16 GiB ReBAR 生产基线下，纯文本暖态 Decode 实测达 **`99.4–114 tok/s`**（290K `78–81 tok/s`、`temp>0+penalty` `80–98 tok/s`、多模态 MTP `80.1–89.6 tok/s`），全面超越早期规划目标。

---

### `M6.1` `[DONE]` — Wave32 `iu8` 分组专家 WMMA、稠密 `BF16` (`WMMA` vs `hipBLASLt 10.2`) 择优与 PCIe 双缓冲流
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §2、`docs/05-KERNELS-GPU-AND-CPU.md` §3、`docs/06-SCHEDULER-AND-RUNTIME.md` §2
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/prefill/{wmma_bf16_gemm.hip,wmma_iu8_moe.hip}`、`tests/test_prefill_parity.cpp`（GEMM & MoE 部分）
- **实现要点**：锁定 Prefill 内部微批上限 **`chunk = 512 / 1024`**（常驻激活工作区 `≤ 48 MiB`，释放 `+172 MiB` 显存给热专家池）；`Q8_0S` 分组专家与 `output.weight` 直接调用 AMD Clang 24 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`（由 `kernel_iter.py` ABBA 快筛定最优 Tile）；稠密 `BF16` 投影按 `QKV/AttnOut/SSMOut` 真实形状在 `chunk=512/1024` 下实测对比手写 `_bf16_w32` 与 ROCm 10.2 `hipBLASLt (gfx1101 HPA)` 并绑定最快路径；配合 `stream_sdma` 2×`96 MiB` 乒乓缓冲流式搬运非常驻激活专家。
- **过关门禁**：自研内核全部 `ScratchSize == 0`（并经 `rocprofv3` 核查零异常 Bank Conflict）；单算子相对 `llama.cpp` `rel_L2_err < 2.0e-4`；`chunk = 512..1024` 下稠密 `BF16` GEMM 算力达成率 **`≥ 65%`** `M0.2` 峰值，MoE 层端到端 PCIe 等待占比 **`< 5%`**。

### `M6.2` `[DONE]` — Prefill 分块并行 GDN (WY Chunk-64) 与 Wave32 FlashAttention-2 长文管线
- **按需读取文档**：`docs/LEDGER.md`、`docs/03-FORWARD-PASS-MATH.md` §2c.4 & §2d.3–4、`docs/05-KERNELS-GPU-AND-CPU.md` §3.4
- **需停线上服务吗**：**是**
- **产出文件**：`src/hip/prefill/{gdn_chunk64.hip,qsa_prefill_fa2.hip}`、接入 `src/runtime/engine.cpp` Prefill 整链路（任意长文按 `chunk = 1024` 流式推进，严格保持末块 `n_rs_seq+1` 回滚槽填充不变量）
- **过关门禁**：
  1. `T=4096` 与 `T=16384` 分块 Prefill 产出的末位置全词表 Logits 与 `T=1` 逐步推进对比：**平均 `KL < 1.0e-3`**。
  2. 4K / 12K / 32K 冷输入吞吐实测：目标突破 **`3,800–5,000+ tok/s`**（全面超越旧版参考运行时基线 `2,605 / 3,329 / 3,427 tok/s`）。

---

### `M7.1` `[DONE]` — 512K QSA 分层存储、内存前缀缓存 + NVMe 会话水合、OpenAI 服务层与现网全量验收
- **按需读取文档**：`docs/LEDGER.md`、`docs/04-WEIGHT-FORMAT-AND-MEMORY.md` §3.2、`docs/06-SCHEDULER-AND-RUNTIME.md` §4、`docs/07-VERIFICATION-AND-PARITY.md` §4
- **需停线上服务吗**：**是**（作为 `:18080` 候选后端跑全量现网魔鬼验收）
- **产出文件**：`src/server/{http_protocol,server_backend,main_server}.cpp`（支持 OpenAI `/v1/chat/completions`、`/v1/completions`、无锁 `/v1/status`、`/health`、`/v1/models`、`image_url`、`<think>`、`reasoning_effort`、`<tool_call>`）、`Tier-512K` 非 pinned 主存 KV（默认 `--kv int8` `5.84 GiB` + 保留 `--kv fp16` `11.00 GiB`）+ 显存 `352 MiB` 全量池化索引器 + `32K` 热 KV 窗、8 槽/`6 GiB` 内存前缀检查点（短侧防驱逐）+ **30 GiB LRU 配额 NVMe `.xhyd` 整序列原子会话水合**，以及通用配置与 `systemd` 模板 `deploy/excalibur.conf.example`。
- **终极上线门禁（已全 PASS，并于 M10.4 进一步刷新）**：
  1. `qwen4_ab_r2.py excalibur_check`：**20 / 20 PASS**（M10.4 实测冷 Prefill `4K/12K/32K = 3,470 / 4,031 / 4,071 tok/s`、`CachedTTFT4 = 0.11 s`、暖态 Decode **`99.4–114 tok/s`**、跨重启 **`90/90` 零分叉**）。
  2. `stress_dilution_cache.py`：**170K 双轮 + 290K 三轮 5/5 PASS**（`170K = 3,931 tok/s`、`290K = 3,813 tok/s` / Decode `78–81 tok/s`）；180K 停机水合重启 **`TTFT = 0.73 s < 1.0 s`**、贪心输出 **SHA-256 100% 一致**。
  3. 硬件红线：ROCm 10.2 硬 `RPATH` 零串库、`354/354` 核 `ScratchSize == 0`、峰值 **`GTT = 41.33 MiB`**（常驻 `33.32 MiB < 64 MiB`）、**`VmSwap == 0 kB`**、100 轮零泄漏（`+0.02 MiB`）。

---

### `M8.1-Vision` `[DONE]` — 零常驻显存动态视觉编码与 OpenAI `image_url` HTTP/SSE 全链路
- **实测落地**：`include/xcal/vision.hpp`、`src/hip/vision_vit.hip`、`src/runtime/vision_encoder.cpp`、`tests/test_vision_parity.cpp`；Wave32 FP16-WMMA FA-2 + XOR-Swizzled BF16-WMMA + 2 MiB THP 权重双缓冲借槽，单图编码 **`35–42 ms`**（`cos >= 0.99995`，**`3,367 == 3,367` 零永久热槽损失**），支持 PNG/JPEG/WebP 与 13 项安全边界（`29/29` HTTP 验收全过）。

### `M10.2` → `M10.5` `[DONE]` — GPU Wave32 采样/惩罚、多轮连续性、无锁 `/v1/status`、多模态满血三件套与 `>32K` 跨窗 MTP/SSE 加固
- **`M10.2` (`DONE`)**：`gpu_sampler.hip` GPU Wave32 `temperature > 0` 过滤与 Leviathan 拒绝/残差采样（`acc = 0.1 ms`，误差 `<= 5.96e-8`）+ 温度校准 `p_max(T)` 早停 + `ple_ngram.gguf` 启动后后台异步预热（`~4 s` 100% 驻留，`0 majflt/s`）。
- **`M10.3` (`DONE`)**：无锁 `GET /v1/status`（`in_flight` / `is_processing`）、多轮 `flush_catchup_kv()` 根治 MTP 掉档、原生 GPU `presence/frequency/repeat penalty`、`preserve_think=false` 默认剥离跨轮 `<think>` 与思考模式默认采样（`T=0.6/top_p=0.95/top_k=20/presence_penalty=0.5`，显式 `T=0` 保持确定性）。
- **`M10.4` (`DONE`)**：标量 `rope_pos_delta` 宏批（`3,615–4,161 tok/s`）与多模态分段宏批（18K 冷输入 `3,532 tok/s`）+ 多模态部分 LCP 回滚复用（`18K+` / `>32K 99.92%`，`0.000e+00` 误差）+ 多模态无损 GPU MTP（`80.1–89.6 tok/s`）+ RDNA3 GL2/MALL 系统级一致性栅栏（`90/90` 跨重启零分叉）+ 全量 **`354/354`** `gfx1101` 核 `ScratchSize=0 & Spill=0`。
- **`M10.5` (`DONE`, `1ce9133`)**：解耦 `>32K` 主干与 MTP `host_kv` 同步水位，打通跨 `32,768` 边界多模态增量续推（`32,447→33,532`）与纯文本冷推（`33,692`）真实 HTTP SSE 全程 MTP ON（`0` 降级、`0` 错帧）；显式透出 SSE `server_error` 帧并加固跨轮 `tool_calls.id`（`call_xcal_<epoch>_<seq>_<idx>`）全局唯一性；`qwen4_ab_r2` 连续 2 遍冷启停 `20/20` SHA 100% 比特一致。

---

### `M8.1` `[DEFERRED]`（远期扩展） — 128 GB 内存扩容档、可选 `rk4v4` 4-bit KV 与 `Qwen3.8-Flash-Next`
- **当前状态**：`DEFERRED`（视觉部分已拆出为 `M8.1-Vision` 并封板 `DONE`；当前锁定 **96 GB DDR4-3200** 完成 M10.4 全量交付）。
- **远期保留项**：
  1. **128 GB 内存扩容档**：支持 `shard2` `20.27 GiB` PLE 可选全量 `mlock`、更大 RAM 前缀检查点池与 `Qwen3.8-Flash-Next` (`103.7 GiB`) 全量无 OOM 热跑。
  2. **可选 `--kv-quant rk4v4` 4-bit KV 极限压缩档（默认关闭）**：针对 `512K–1M` 极限容量或多会话并发选配。
  3. **同族模型 `Qwen3.8-Flash-Next` (`UD-Q4_K_XL`, `103.7 GiB`)**：增补 `Q4_K`/`Q6_K` 算子插件复用核心引擎骨架。
