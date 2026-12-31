# Excalibur

**Excalibur** 是专为单台本地大模型工作站 **（AMD Radeon RX 7800 XT `gfx1101` 16 GiB · 16 GiB ReBAR `IsLargeBar=1` · `244 W COMPUTE` + Intel Core i5-14600KF `6P+8E` 14 物理核 + 96 GB DDR4-3200 `43.3 GB/s` · `16,500` 静态 2 MiB HugePages · 无 `crashkernel` · 纯命令行 `multi-user.target`）** 从零打造的专属 C++20 / HIP 混合 MoE 推理引擎（当前现网版本：**M10.5**，承接 M10.4 终版封箱基线，`M8.1` 128 GB 扩容档暂缓）。

- **ROCm 10.2 专属栈与零溢出红线**：独立绑定官方 **ROCm 10.2.0 (`/opt/rocm/core-10.2` · AMD Clang 24 + `DT_RPATH` 硬隔离)**，仅编译 `--offload-arch=gfx1101`（Wave32 + 原生 `iu8`/`bf16` WMMA + `gfx1101` 原生 `hipBLASLt 10.2` + `<hip/atomic>` + `rocprofv3`）与 `-march=raptorlake`（`AVX2 + FMA + F16C + AVX-VNNI + WAITPKG`）；全量 **`354/354`** `gfx1101` 内核 **`ScratchSize == 0 & Spill == 0`**，峰值 **`GTT = 41.33 MiB`**（常驻 `33.32 MiB`，`< 64 MiB`），**`VmSwap = 0 kB`**。
- **首发模型与数值基准**：首发针对 `Qwen4-35B-A3B` (`UD-Q8_K_XL`，`qwen4exp` 架构，40 层主干 + `blk.40` 原生同源 MTP + `20.27 GiB` PLE + `mmproj-BF16` 动态视觉，完整支持 **512K 上下文**)，数学与数值严格对齐纯净 **upstream `llama.cpp`**（`$LLAMA_CPP_DIR`，PPL `8.1552` 较 `llama.cpp` `8.1921` 优 `-0.45%`）。

---

## 核心特性（M0 → M10.5 全量落地）

1. **`.xcal` 无损解交织对齐 + 同源输入按行融合**：消除原始 GGUF `block_q8_0` 34 字节非对齐税，保留 4 组同源输入融合矩阵并按 16 行 Tile 融合专家 `gate+up`；Tier-512K 生产自动适配 **`3,274` 常驻 VRAM 热专家槽**（`test_vision_parity` `3,367 == 3,367` 零永久槽损），较旧版参考运行时（`2,419` 槽）多 `+855` 槽（`+35.3%`）。
2. **16 GiB ReBAR `MOVDIR64B` 零同步门铃 + `T=1..5` 整图 HIP Graph + `6P+8E` 异构抢占**：非对称 Posted-Write 门铃 40-hop 仅 **`0.225 ms`**，`T ∈ {1..5}` 全入 Full-40L HIP Graph，`>32K` 启用 11 段 `LongCtxGraphSet`（`eg = 0`）；`6P+8E` 14 物理核主线程协同 `AVX-VNNI` 无锁 Tile 队列打满 DDR4-3200 **`43.3 GB/s`**，后台异步预热 `20.27 GiB` `ple_ngram.gguf`（`0 majflt/s`）。
3. **512K 双档位 QSA KV + 内存前缀缓存 + 30 GiB NVMe 会话水合**：默认 `--kv int8`（`Q8_0` `544 B/tok`，32K VRAM 热窗仅 `374 MiB`，512K 主存 KV 仅 `5.84 GiB`），同时保留无损 `--kv fp16` 双档（`.xhyd` 跨档自动拒载）；RAM 前缀缓存（8 槽 / `6 GiB` 上限 / 短侧请求防驱逐）达 **`CachedTTFT4 = 0.11 s`**，NVMe `.xhyd`（默认 `30 GiB` LRU 配额 `--max-cache-disk-gb 30`）180K 停机冷重启水合 **`0.73 s`**（SHA-256 100% 比特一致）。
4. **全场景无损 GPU MTP（`blk.40` 自适应 `MTP=4` / `T_max=5`）**：65K 升序高频提案头 + `min-p` 置信度早停 + 距离感知 `65536×4-way` N-gram 后缀复用 + `gdn_replay` 0 比特延迟回滚；完整覆盖 **`M10.2` GPU Wave32 带温度拒绝/残差采样（`acc = 0.1 ms`）**、**`M10.3` 多轮 `flush_catchup_kv` 连续性 + 原生 GPU `presence/frequency/repeat penalty`**、**`M10.4` 多模态无损 GPU MTP** 及 **`M10.5` `>32K` 跨窗 `host_kv` 水位解耦（跨 `32,768` 多模态/纯文本增量与冷推全程 MTP ON）**。
5. **零常驻显存动态视觉（`M8.1-Vision`）+ 多模态长会话满血三件套（`M10.4`）**：
   - Wave32 FP16-WMMA FlashAttention-2 + XOR-Swizzled BF16-WMMA + 2 MiB THP 双缓冲借槽编码（PNG/JPEG/WebP），单图仅 **`35–42 ms`**（`cos >= 0.99995`，**`0` 永久热槽损失**）；
   - **标量 `rope_pos_delta` 宏批 + 多模态分段宏批 Prefill**（18K 冷多模态 **`3,532 tok/s`**，图后纯文本宏批 **`3,615–4,161 tok/s`**）、**多模态部分 LCP 回滚复用**（`18K+` / `>32K` **`99.92%`**，`0.000e+00` 误差）、**多模态 GPU MTP**（**`80.1–89.6 tok/s`**）与 **RDNA3 GL2/MALL 系统级一致性栅栏**（**`90/90` 跨重启零分叉**）。
6. **生产级 OpenAI HTTP/SSE 服务（`127.0.0.1:18080`）**：提供 `GET /health`、无锁 **`GET /v1/status`**（实时原子 `in_flight` / `is_processing`）、`GET /v1/models`、`POST /v1/chat/completions`（含 `image_url`、`<think>`、`reasoning_effort`、`<tool_call>`）与 `POST /v1/completions`；默认 `preserve_think=false`（跨轮剥离历史 `<think>`）与思考模式默认采样（`T=0.6, top_p=0.95, top_k=20, presence_penalty=0.5`；显式 `temperature=0` 保持严格确定性）；`M10.5` 加固 SSE 异常标准 `server_error` 帧透出与跨轮 `tool_calls.id` 全局唯一性。

---

## M10.4 封箱实测成绩总表

> **实测平台**：RX 7800 XT 16 GiB (`gfx1101`, 16 GiB ReBAR, `244 W COMPUTE`) + i5-14600KF (`6P+8E`) + 96 GB DDR4-3200 (`43.3 GB/s`, `16,500` × 2 MiB HugePages, 无桌面 `multi-user.target`) · ROCm 10.2.0 · `Qwen4-35B-A3B UD-Q8_K_XL` · Tier-512K 默认 `--kv int8 --vision dynamic`。

| 维度 | 实测场景 | M10.4 实测结果 | 备注 / 门禁结论 |
|---|---|---:|---|
| **纯文本冷 Prefill** | `4K / 12K / 32K` 服务态 (`qwen4_ab_r2`) | **`3,470 / 4,031 / 4,071 tok/s`** | 纯引擎 `32K = 4,379 tok/s` |
| **超长文冷 Prefill** | `170K / 290K` 服务态 (`stress_dilution`) | **`3,931 / 3,813 tok/s`** | `5/5 PASS`, `ALL_3_FACTS=True`, `eg=0` |
| **纯文本 Decode** | 暖态 `PASS2_HOT` (`4K–32K`) | **`99.4 – 114 tok/s`** | 12K 峰值 `114 tok/s` |
| **超长文 / 带温度 Decode** | `290K` 3 轮 / `temp>0 + penalty` 实盘 | **`78 – 81 tok/s`** / **`80 – 98 tok/s`** | GPU Wave32 采样 `acc = 0.1 ms` |
| **前缀复用与冷重启** | `CachedTTFT4` (RAM) / `180K` NVMe 水合 | **`0.11 s`** / **`0.73 s`** | 180K 重启 SHA-256 100% 比特一致 |
| **动态视觉编码** | `M8.1-Vision` (`512×384` / `448×448`) | **`35 – 42 ms`** | `cos >= 0.99995`, `3,367==3,367` 0 槽损 |
| **多模态长会话 Prefill** | `18K` 冷多模态 / 图后纯文本宏批 | **`3,532 tok/s`** / **`3,615 – 4,161 tok/s`** | 分段宏批 + 标量 `rope_pos_delta` |
| **多模态 LCP 与 MTP** | 部分 LCP 回滚复用 / 多模态 GPU MTP | **`18K+` (`>32K 99.92%`, `0.000e+00`)** / **`80.1 – 89.6 tok/s`** | 全路径 MTP ON，0 降级 |
| **数值与确定性** | PPL (vs `llama.cpp` `8.1921`) / 跨重启一致性 | **`8.1552` (`-0.45%`)** / **`90/90` 零分叉** | RDNA3 GL2/MALL 一致性栅栏 |
| **内核与硬件红线** | Kernel Spill / 热槽 / `GTT` / `VmSwap` | **`354/354 = 0`** / **`3,274` 槽** / **`41.33 MiB` 峰 (`33.32 MiB` 驻)** / **`0 kB`** | 全红线 100% PASS |

---

## 编译与运行指南

### 1. 环境与 ROCm 10.2.0 隔离编译

```bash
export ROCM_PATH=/opt/rocm/core-10.2
export PATH="$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_BUILD_RPATH="/opt/rocm/core-10.2/lib;/opt/rocm/core-10.2/lib/llvm/lib" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--disable-new-dtags"
cmake --build build -j20
```

### 2. 离线打包 `.xcal` 权重

```bash
./build/xcal-pack \
  --shard1 /path/to/models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --shard2 /path/to/models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf \
  --out ./packs/qwen4-35b-a3b-q8
```

### 3. 基于模板配置启动生产服务

复制并编辑 [`deploy/excalibur.conf.example`](deploy/excalibur.conf.example) 为本地 `deploy/excalibur.conf`（已 gitignore，内含 `systemd --user` 单元示例），确认系统已预留 `16,500` 个 2 MiB 静态大页后启动：

```bash
cp deploy/excalibur.conf.example deploy/excalibur.conf
# 按本机路径修改 XCAL_PACK_DIR / XCAL_MMPROJ_PATH / XCAL_SESSION_CACHE_DIR
./build/xcal-server --config deploy/excalibur.conf --dry-run-config
./build/xcal-server --config deploy/excalibur.conf
```

常用开关：`--kv int8`（默认 `Q8_0`）/ `--kv fp16`（无损 FP16 KV）、`--mmproj <path> --vision dynamic`（零常驻显存视觉）、`--max-cache-disk-gb 30`（NVMe `.xhyd` LRU 上限）。服务监听 `127.0.0.1:18080`，可通过 `GET /health` 与无锁 `GET /v1/status` 监控就绪与实时并发状态。

---

## 文档导航（按需读取，切勿在新对话一次性全读）

> **新开对话开始开发前，请先阅读 [`docs/LEDGER.md`](docs/LEDGER.md) 与 [`docs/09-SESSION-PLAYBOOK.md`](docs/09-SESSION-PLAYBOOK.md)。**

| 文档路径 | 职责与核心内容 | 何时读取 |
|---|---|---|
| [`docs/LEDGER.md`](docs/LEDGER.md) | **跨对话唯一状态账本**：M0.1 → M10.5 全量验收实测数据、硬件天花板标定表与各阶段记录 | **每个新对话必读 & 收工必更** |
| [`docs/09-SESSION-PLAYBOOK.md`](docs/09-SESSION-PLAYBOOK.md) | **跨对话开发作战手册**：防上下文膨胀与防静默断流规范及通用启动 Prompt | **开新对话前复制 Prompt** |
| [`docs/08-ROADMAP-AND-TASKS.md`](docs/08-ROADMAP-AND-TASKS.md) | **完整源码目录树 + `M0.1`→`M10.5` 全量完成状态表**（`M8.1` 128 GB 扩容档暂缓） | 按里程碑查实现与门禁 |
| [`docs/00-ARCHITECTURE.md`](docs/00-ARCHITECTURE.md) | 总体架构拓扑、物理天花板（Roofline）实测对照与 96 GB DDR4-3200 内存预算 | 全局架构理解 |
| [`docs/01-HARDWARE-AND-ENV.md`](docs/01-HARDWARE-AND-ENV.md) | 实机硬件与工具链基线：ROCm 10.2.0、`gfx1101` + 16 GiB ReBAR、`14600KF` 大小核、`96 GB DDR4-3200` 与静态巨页 | 硬件参数与编译配方 |
| [`docs/02-MODEL-QWEN4-SPEC.md`](docs/02-MODEL-QWEN4-SPEC.md) | `Qwen4-35B-A3B` (`UD-Q8_K_XL`) 精确超参、40+1 层混合拓扑、全张量字节表与 `mmproj` 规格 | 模型结构与张量核验 |
| [`docs/03-FORWARD-PASS-MATH.md`](docs/03-FORWARD-PASS-MATH.md) | **`llama.cpp` (`qwen4exp.cpp`) 逐算子精确数学公式**、累加精度规则、`gdn_replay` 回滚与 `cb_eval` 张量名 | 算子数学与对拍参考 |
| [`docs/04-WEIGHT-FORMAT-AND-MEMORY.md`](docs/04-WEIGHT-FORMAT-AND-MEMORY.md) | `.xcal` 解交织零拷贝权重格式、16 GiB 显存预算（`--kv int8/fp16` 与 `3,274` 生产热槽）与 LFU 缓存 | 权重布局与显存规划 |
| [`docs/05-KERNELS-GPU-AND-CPU.md`](docs/05-KERNELS-GPU-AND-CPU.md) | CPU `6P+8E` `AVX-VNNI` 与 GPU `gfx1101` Wave32 Decode / WMMA Prefill / GPU Sampler / Vision ViT 算子规格 | 内核设计与优化参考 |
| [`docs/06-SCHEDULER-AND-RUNTIME.md`](docs/06-SCHEDULER-AND-RUNTIME.md) | 16 GiB ReBAR `MOVDIR64B` 门铃、HIP Graph、MTP 全场景状态机、多模态分段宏批/LCP 与 `:18080` 服务集成 | 运行时调度与服务契约 |
| [`docs/07-VERIFICATION-AND-PARITY.md`](docs/07-VERIFICATION-AND-PARITY.md) | `llama.cpp` 三层无损对拍门禁、两套现网验收脚本与五大硬件稳定性红线（零 Spill / 零 GTT 溢出 / 零 Swap） | 验收与质量门禁 |
| [`docs/appendix/GGUF_FULL_INVENTORY.md`](docs/appendix/GGUF_FULL_INVENTORY.md) | 全量 GGUF 分片结构、张量字节清单与视觉 `mmproj` 规格 | 底层 GGUF 细节查阅 |
