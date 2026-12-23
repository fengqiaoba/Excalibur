# 00 — Excalibur 总体架构与核心提速机制

> **项目定位**：**Excalibur** 是专为单台主机 **`fengqiao-ai-pc`（AMD RX 7800 XT `gfx1101` 16 GiB + Intel i5-14600KF `6P+8E` + 96→128 GB DDR4）** 从零编写的 C++20 / HIP 专属推理引擎。
> **首发模型**：`Qwen4-35B-A3B` (`UD-Q8_K_XL`，`qwen4exp` 架构，40 层主干 + 1 层同源 MTP + 20.27 GiB PLE，支持 512K 上下文)；第二顺位支持同族 `Qwen3.8-Flash-Next`。
> **数值基准**：100% 对齐本机纯净 **`llama.cpp`（`/data/Avalon-latest` `qwen4exp.cpp`）**。

---

## 1. 为什么要彻底重写：通用引擎与 Strata 在本机上的结构性浪费

通过实机拆解 GGUF 分片、`qwen4exp.cpp` 与本机硬件，我们定位了通用引擎与 Strata 在这套配置上的六大结构性浪费：

1. **原始 GGUF `block_q8_0` 34 字节非对齐税**：
   - `Qwen4-35B-A3B UD-Q8_K_XL` 全模型 **91.93% 的字节是纯 `Q8_0`，7.92% 是 `BF16`，零 K-quant/I-quant**。但原始 `block_q8_0` 为 `2B fp16 + 32B int8 = 34B`（非 4/16/32 字节对齐），导致直接跑 GGUF 的引擎在 GPU 和 CPU 上处处承受非对齐访存与解包惩罚。
   - **Excalibur 解法**：离线打包为 `.xcal` 格式，将 `int8 qs` 与 `fp16 scale` **100% 无损分离并按 64/128 字节对齐重排**，让 GPU `dwordx4` / `iu8 WMMA` 与 CPU `AVX-VNNI` 全程满跑对齐向量加载。
2. **每步 80 次驱动级同步交接税（GPU↔CPU Ping-Pong）**：
   - 16 GiB 显存只能驻留约 25%–35% 的路由专家，其余未命中专家必须由 CPU 在主存巨页中就地计算。通用调度每层走 `hipEventRecord` / `hipStreamWaitEvent` / 条件变量唤醒线程池，40 层往返 80 次驱动与内核态切换，每步白白损耗 1.5–3 ms。
   - **Excalibur 解法**：利用 16 GiB 全量 ReBAR 与锁页缓存行 **零同步门铃（Cacheline Doorbell）** + P-Core 0 `WAITPKG` (`umwait`/`tpause`) 微秒级用户态自旋交接，GPU 内核与 CPU 专家池直接通过原子序号握手，**全程零驱动同步调用**。
3. **`gfx1101` 在通用框架与旧版 ROCm 7.1 栈中沦为「二等公民」**：
   - Strata 运行在 Ubuntu 26.04 自带的残血 ROCm 7.1（Clang 21，缺失系统级 `hipBLASLt` 头文件与 `rocprofv3`），且底层混杂大量仅针对 NVIDIA CUDA 或 `gfx12` / `AVX-512` 的兼容分支。
   - **Excalibur 解法**：独立绑定 AMD 最新官方 **ROCm 10.2.0 (`/opt/rocm/core-10.2` · AMD Clang 24)** 并只编译 `--offload-arch=gfx1101` 单一目标——对占 91.9% 权重的 `Q8_0S` 采用手写 Clang 24 Wave32 内置指令 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` 与 `v_dot4_i32_i8`；对纯稠密 `BF16` Prefill 大矩阵引入 **ROCm 10.2 原生 `gfx1101` `hipBLASLt` (`origami` HPA) 与手写 `_bf16_w32` 实测赛马择优**；把 `D=2048`、`F=512`、`H_hc=4`、`E=256`、`K=8` 全部写死为 C++20 `constexpr` 常量，并用 `rocprofv3` 闭环核查 SQ 并发度与 64 MiB MALL 命中率，强制 **`ScratchSize == 0` 零寄存器溢出**。
4. **大小核异构木桶效应（`6P + 8E`）**：
   - 14600KF 的 5.3 GHz P 核（独占 2 MiB L2）与 4.0 GHz E 核（4 核共享 4 MiB L2）单核吞吐相差 ~1.5 倍，均分任务会导致全池等慢核。
   - **Excalibur 解法**：`CPU 0` 专职零延迟主控（`CPU 1` 留空防超线程争抢），`5P (2,4,6,8,10) + 8E (12..19)` 物理核运行无锁原子 Tile 抢占队列，并将每个专家的 `gate` 与 `up` 融合共享同一次输入向量读取、中间 `512` 维驻留 L1d 直接喂给 `down`。
5. **MTP 权重不同源与状态回滚笨重**：
   - Strata 外挂的 `mtp-q8_0.gguf` 来自未 abliterate 的原版权重，与主干分布错位降低草稿接受率；且朴素快照回滚每步要多写 300 MiB GDN 状态。
   - **Excalibur 解法**：直接打包 `shard1` 内置同源 `blk.40`，并采用 `llama.cpp` 验证过的 **延迟提交输入重放（Deferred-Commit GDN Input Replay）**：30 层循环矩阵状态仅占 **60 MiB** + **8.53 MiB** 重放暂存区，拒绝回滚仅需改一个整数指针。
6. **原生 QSA 索引器与 512K 上下文完美契合**：
   - `qwen4exp` 仅 **10 层主干（+1 层 MTP）有 KV 缓存**，且原生内置 4-token 池化 Lightning Indexer（每次精确选 `top_k = 2048` token）。512K 上下文的池化索引键仅占 **~369 MiB**，可 100% 常驻显存！即使把 512K 主 KV 放在锁页主存，每层 Decode 也只需经 PCIe 拉取被选中的 `2048` 个 token（约 `2.2 MiB/层` ≈ `85 µs`），无需牺牲显存里的 3,300+ 个热专家槽！

---

## 2. 系统总体拓扑与网关分工

Excalibur 采用 **「极简 C++/HIP 高速推理核 + 复用现网 `ai_gateway.py` 路由层」** 的清晰边界：

```mermaid
flowchart TB
    subgraph Offline["离线构建期 (/data/Excalibur/tools)"]
        G1["原始双分片 GGUF<br/>shard1 (37.75 GiB) + shard2 PLE (20.27 GiB)"] --> PACK["xcal-pack 离线打包器<br/>Q8_0 量化/缩放解交织 + 64B/2MiB 对齐"]
        PACK --> XCAL[".xcal 零拷贝权重包<br/>dense.xcal + experts.xcal + ple.xcal + mtp.xcal"]
        PROF["真实中英/代码语料路由剖析"] --> HOT["40×256 静态热专家表"]
    end

    subgraph HostRAM["主机内存层 (96 GB 现态 -> 128 GB 扩容)"]
        HUGE["32.23 GiB 静态 2 MiB 巨页池<br/>锁定全量 10,240 个主干专家 (31.88 GiB)"]
        PLE["shard2 PLE 哈希表 (20.27 GiB mmap/mlock)<br/>blk.0 期间异步查 16 行 = 2,176 B/tok"]
        HOSTKV["可选 512K 主存锁页 KV 溢出池 & 多会话前缀缓存"]
        CPUPOOL["CPU 专家池: 5P (2,4,6,8,10) + 8E (12..19)<br/>AVX-VNNI 无锁 Tile 抢占"]
    end

    subgraph GPUVRAM["RX 7800 XT 16 GiB VRAM (gfx1101 · ROCm 10.2 · 16G ReBAR)"]
        DENSE["全量主干+MTP 稠密权重 (~3.91 GiB)"]
        STATE["30 层 GDN 循环态 + 重放缓冲 (~72 MiB)<br/>+ 11 层 QSA 常驻 KV & 全量池化索引器"]
        VCACHE["显存热专家池 (~7.6–10.9 GiB = 2,450–3,500 槽)<br/>静态热集 + 在线滑动频次替换"]
        HIPK["Clang 24 Wave32 原生内核 + hipBLASLt 10.2 (BF16)"]
    end

    XCAL --> HUGE & PLE & DENSE
    HOT --> VCACHE
    GW["现网 ai_gateway.py (:8080)<br/>鉴权 / /v1/models 聚合"] -->|"HTTP :18080"| SRV["xcal-server (CPU 0 主控)<br/>Qwen4 分词 / Chat Template / Tool 解析"]
    SRV --> HIPK
    HIPK <-->|"锁页/ReBAR 门铃零同步握手"| CPUPOOL
    HUGE --> CPUPOOL
    PLE --> HIPK
    VCACHE --> HIPK
```

---

## 3. 物理天花板核算（Roofline Model）

1. **Decode / MTP Verify（`T = 1` 或 `T = 4` 验证窗口）**：
   - 单 token 激活 `40 层 × 8 专家 × 3.1875 MiB = 1,020.00 MiB`（`~1.00 GiB`）路由专家 + `~3.85 GiB` 显存稠密层（在 `T=4` MTP 验证窗口下，稠密层带宽被 4 个候选 token 均摊为 `~0.96 GiB/tok`，显存侧仅耗时 `~1.6 ms/tok`）。
   - 真正瓶颈在于 **未命中显存热缓存、落到 CPU 侧从 DDR4 读取的专家比例 $(1 - h)$**：
     - 设 `T=4` 验证窗口并集去重后每步需读 $M_{\text{miss}}$ 字节主存专家，平均每步接受 $\bar{\alpha} \approx 2.7\text{–}3.1$ 个 token：
     - 单步 CPU 专家耗时 $\approx M_{\text{miss}} / \text{BW}_{\text{DRAM}}$，通过与 GPU 命中专家 + 共享专家并行掩盖，加上每步消除了 80 次驱动同步（省 `1.5–2.5 ms/step`）及 `.xcal` 对齐 VNNI 提速，目标在 DDR4-2666 现态下稳态突破 **78–88+ tok/s**；未来升级 128 GB 高频双通道（DDR4-3600）后直接冲刺 **95–115+ tok/s**。
2. **Prefill（`T` 高达 `16,384` 分块）**：
   - 每层 256 个专家总计仅 `816 MiB`：计算第 `l` 层 GDN/QSA + 共享专家的同时，SDMA 异步流经 PCIe 4.0 x16（~25 GB/s）双缓冲预取第 `l+1` 层未驻留显存的专家（约 `540–600 MiB/层`，仅需 `~22 ms`，远小于大块 `T=16384` 的层计算耗时），**PCIe 传输被 100% 隐藏**。
   - 瓶颈纯属 `gfx1101` 矩阵核利用率：用编译期特化的原生 Wave32 `iu8 WMMA` (`16×16×16`) 分组 GEMM 取代通用查表，目标冷输入突破 **4,000–5,200+ tok/s**（较 Strata 现网 `3,427 tok/s` 再提速 `+20%–50%`）。

---

## 4. 96 GB 现态基线（128 GB 扩容档 `M8.1` 暂缓搁置）

> [!NOTE]
> 当前全部交付与验收严格锁定在实机 **96 GB DDR4-2666** + `16,500 × 2 MiB` 静态巨页 (`32.23 GiB`)；右列 128 GB 仅保留为远期 `M8.1` 参考，不作为现阶段依赖。

### 内存预算对照表（原 96 GB vs 远期 128 GB）

| 资源项 | 当前 **96 GB 内存档**（可用 `91.87 GiB`） | 升级 **128 GB 内存档**（可用 `~124 GiB`，推荐 4×32G 3200/3600） |
|---|---|---|
| 主干专家巨页池 | `31.88 GiB`（占用 `16,320` 个 2 MiB 巨页） | `31.88 GiB`（静态 2 MiB 或 32 个 1 GiB 巨页） |
| `shard2` PLE 表 | `20.27 GiB` `mmap`（由页缓存常驻托底） | `20.27 GiB` **全量 `mlock` 硬锁页**，彻底消灭长跑页面回收抖动 |
| MTP `blk.40` 专家 | `0.80 GiB`（离线转 `Q8_0`）或 `1.50 GiB`（原 `BF16`）锁页 | `1.50 GiB` 原生 `BF16` 全量锁页 |
| 512K KV 缓存与多会话前缀池 | 32K–128K 全驻显存；512K 采用「显存 369 MiB 全量 QSA 索引器 + 32K 热 KV 窗 + 主存 ~6 GiB 锁页 KV 池」 | 主存可常驻 **`24–32 GiB` 多会话 KV 前缀缓存池**（Agent 多分支切换零重算 TTFT `< 100 ms`），并支持 `Qwen3.8-Flash-Next` (`103.7 GiB`) 全量无 OOM 热跑 |
