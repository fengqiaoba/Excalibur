# 00 — Excalibur 总体架构与核心提速机制

> **项目定位**：**Excalibur** 是专为单台主机 **（AMD RX 7800 XT `gfx1101` 16 GiB · 16 GiB ReBAR `IsLargeBar=1` · `244 W COMPUTE` + Intel i5-14600KF `6P+8E` + 96 GB DDR4-3200 `43.3 GB/s` · 无桌面 `multi-user.target`；128 GB / `M8.1` 暂缓）** 从零编写的 C++20 / HIP 专属推理引擎（当前封箱状态：**M10.4 终版**）。
> **首发模型**：`Qwen4-35B-A3B` (`UD-Q8_K_XL`，`qwen4exp` 架构，40 层主干 + 1 层同源 MTP + `20.27 GiB` PLE + `mmproj-BF16` 动态视觉，支持 512K 上下文)；同族 `Qwen3.8-Flash-Next` 列为远期 `M8.1` 扩展。
> **数值基准**：100% 对齐纯净 **upstream `llama.cpp`（`$LLAMA_CPP_DIR` `qwen4exp.cpp`）**（PPL `8.1552` 较 `llama.cpp` `8.1921` 优 `-0.45%`）。

---

## 1. 为什么要彻底重写：通用引擎与旧版参考运行时在本机上的结构性浪费

通过实机拆解 GGUF 分片、`qwen4exp.cpp` 与本机硬件，我们定位了通用引擎与旧版参考运行时（reference runtime）在这套配置上的六大结构性浪费：

1. **原始 GGUF `block_q8_0` 34 字节非对齐税**：
   - `Qwen4-35B-A3B UD-Q8_K_XL` 全模型 **91.93% 的字节是纯 `Q8_0`，7.92% 是 `BF16`，零 K-quant/I-quant**。但原始 `block_q8_0` 为 `2B fp16 + 32B int8 = 34B`（非 4/16/32 字节对齐），导致直接跑 GGUF 的引擎在 GPU 和 CPU 上处处承受非对齐访存与解包惩罚。
   - **Excalibur 解法**：离线打包为 `.xcal` 格式，将 `int8 qs` 与 `fp16 scale` **100% 无损分离并按 64/128 字节对齐重排**，让 GPU `dwordx4` / `iu8 WMMA` 与 CPU `AVX-VNNI` 全程满跑对齐向量加载。
2. **每步 80 次驱动级同步交接税（GPU↔CPU Ping-Pong）**：
   - 16 GiB 显存只能驻留约 25%–35% 的路由专家，其余未命中专家必须由 CPU 在主存巨页中就地计算。通用调度每层走 `hipEventRecord` / `hipStreamWaitEvent` / 条件变量唤醒线程池，40 层往返 80 次驱动与内核态切换，每步白白损耗 1.5–3 ms。
   - **Excalibur 解法**：利用 16 GiB 全量 ReBAR（`IsLargeBar=1`）与锁页缓存行 **非对称 Posted-Write 零同步门铃（`MOVDIR64B` 40-hop 实测 `0.225 ms`）** + P-Core 0 `WAITPKG` (`_umwait(1)` C0.1) 微秒级用户态自旋交接，GPU 内核与 CPU 专家池直接通过原子序号握手，并配合 **`T=1..5` Full-40L HIP Graph** 与 `>32K` 11 段 `LongCtxGraphSet`（`eg = 0`），**全程零驱动同步调用**。
3. **`gfx1101` 在通用框架与旧版 ROCm 7.1 栈中沦为「二等公民」**：
   - 旧版参考运行时运行在 Ubuntu 26.04 自带的残血 ROCm 7.1（Clang 21，缺失系统级 `hipBLASLt` 头文件与 `rocprofv3`），且底层混杂大量仅针对 NVIDIA CUDA 或 `gfx12` / `AVX-512` 的兼容分支。
   - **Excalibur 解法**：独立绑定 AMD 最新官方 **ROCm 10.2.0 (`/opt/rocm/core-10.2` · AMD Clang 24)** 并只编译 `--offload-arch=gfx1101` 单一目标——对占 91.9% 权重的 `Q8_0S` 采用手写 Clang 24 Wave32 内置指令 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` 与 `v_dot4_i32_i8`；对纯稠密 `BF16` Prefill 大矩阵采用 **ROCm 10.2 原生 `gfx1101` `hipBLASLt` (`origami` HPA) 与手写 `_bf16_w32` 实测双轨择优**；把 `D=2048`、`F=512`、`H_hc=4`、`E=256`、`K=8` 全部写死为 C++20 `constexpr` 常量，并用 `rocprofv3` 闭环核查 SQ 并发度与 64 MiB MALL 命中率，实现全量 **`354/354` `gfx1101` 内核 `ScratchSize == 0 & Spill == 0`** 及 RDNA3 GL2/MALL 系统级一致性栅栏（`90/90` 跨重启零分叉）。
4. **大小核异构木桶效应（`6P + 8E`）**：
   - 14600KF 的 5.3 GHz P 核（独占 2 MiB L2）与 4.0 GHz E 核（4 核共享 4 MiB L2）单核吞吐相差 ~1.85 倍，均分任务会导致全池等慢核。
   - **Excalibur 解法**：Decode 与小批 Prefill 启用 **`6P + 8E` 全 14 物理核主线程协同（`run_custom_with_caller`）**（`CPU 0` 同时零唤醒参与计算，后台 LFU 线程迁至空闲 SMT `CPU 11`），运行 `AVX-VNNI` 无锁原子 Tile 抢占队列，打满 DDR4-3200 **`43.3 GB/s`** 实测带宽；并将每个专家的 `gate` 与 `up` 融合共享同一次输入向量读取、中间 `512` 维驻留 L1d 直接喂给 `down`（`K_TOK <= 5` 寄存器内算 `bias128` 省去 `196 KiB/exp` `wsum` 读流量）。
5. **MTP 权重不同源与状态回滚笨重**：
   - 独立外挂的 `mtp-q8_0.gguf` 来自不同微调基线的原版权重，与主干分布错位降低草稿接受率；且朴素快照回滚每步要多写 300 MiB GDN 状态。
   - **Excalibur 解法**：直接打包 `shard1` 内置同源 `blk.40`，已落地 **自适应 `MTP=4` (`T_max=5`) + 65K 提案头 + `min-p` 早停 + 距离感知 N-gram + `M10.2` GPU Wave32 `temp>0` 拒绝/残差采样 (`acc=0.1 ms`) + `M10.3` 多轮 `flush_catchup_kv` 与原生 GPU `presence/frequency/repeat penalty` + `M10.4` 多模态无损 GPU MTP**，并采用 **延迟提交输入重放（Deferred-Commit GDN Input Replay）**：30 层循环矩阵状态仅占 **60 MiB** + **8.53 MiB** 重放暂存区，拒绝回滚仅需改一个整数指针（1,000 步全拒 `0` 脏位）。
6. **原生 QSA 索引器与 512K 上下文 + 零常驻动态视觉完美契合**：
   - `qwen4exp` 仅 **10 层主干（+1 层 MTP）有 KV 缓存**，且原生内置 4-token 池化 Lightning Indexer（每次精确选 `top_k = 2048` token）。512K 上下文的池化索引键仅占 **~352 MiB**，100% 常驻显存；默认 `--kv int8`（`Q8_0` `544 B/tok`，并保留 `--kv fp16` 无损双档）下 32K 显存热窗仅 `374 MiB`、512K 非 pinned 主存 KV 仅 `5.84 GiB`，生产端仍常驻 **`3,274` 个热专家槽**！同时已落地 **`M8.1-Vision`**（Wave32 WMMA + XOR-Swizzle 瞬态借槽，编码 `35–42 ms`，`0` 永久槽损）与 **`M10.4`** 多模态分段宏批（`3,532–4,161 tok/s`）及部分 LCP 回滚复用（`18K+ / >32K 99.92%`）。

---

## 2. 系统总体拓扑与网关分工

Excalibur 采用 **「极简 C++/HIP 高速推理核 + 可插拔外部反向代理路由层」** 的清晰边界：

```mermaid
flowchart TB
    subgraph Offline["离线构建期 ($XCAL_ROOT/tools)"]
        G1["原始双分片 GGUF<br/>shard1 (37.75 GiB) + shard2 PLE (20.27 GiB)"] --> PACK["xcal-pack 离线打包器<br/>Q8_0 量化/缩放解交织 + 64B/2MiB 对齐"]
        PACK --> XCAL[".xcal 零拷贝权重包<br/>dense.xcal + experts.xcal + ple.xcal + mtp.xcal"]
        PROF["真实中英/代码语料路由剖析"] --> HOT["40×256 静态热专家表"]
    end

    subgraph HostRAM["主机内存层 (96 GB DDR4-3200 · 43.3 GB/s · 94.12 GiB OS 可见)"]
        HUGE["32.23 GiB 静态 2 MiB 巨页池 (16,500 页)<br/>锁定全量 10,240 个主干专家 (31.88 GiB)"]
        PLE["shard2 PLE 哈希表 (20.27 GiB Page Cache)<br/>M10.2 后台异步预热 100% 驻留 (0 majflt/s)"]
        HOSTKV["512K 非 pinned 主存 KV (5.84 GiB Q8_0 / 11 GiB FP16)<br/>+ 6 GiB RAM 前缀缓存 + 30 GiB NVMe LRU 水合"]
        CPUPOOL["CPU 专家池: 6P+8E 全 14 物理核主线程协同<br/>AVX-VNNI 无锁 Tile 抢占 (43.3 GB/s)"]
    end

    subgraph GPUVRAM["RX 7800 XT 16 GiB VRAM (gfx1101 · ROCm 10.2 · 16G ReBAR · 244 W)"]
        DENSE["全量主干+MTP 稠密权重 (~3.91 GiB)"]
        STATE["30 层 GDN 循环态 + 重放缓冲 (~87 MiB)<br/>+ 11 层 QSA 32K 热窗 (374M Q8_0) & 512K 池化索引器 (352M)"]
        VCACHE["显存热专家池 (生产常驻 3,274 槽 + 56 MTP 槽)<br/>静态热集 + 确定性异步 LFU + RDNA3 GL2/MALL 栅栏<br/>动态视觉借槽 0 永久槽损 (3,367==3,367)"]
        HIPK["354/354 零溢出 Clang 24 Wave32 内核 + hipBLASLt 10.2"]
    end

    XCAL --> HUGE & PLE & DENSE
    HOT --> VCACHE
    GW["可选外部反向代理网关<br/>鉴权 / /v1/models 聚合"] -->|"HTTP :18080"| SRV["xcal-server (OpenAI HTTP/SSE + 无锁 /v1/status)<br/>Qwen4 分词 / Chat Template / Tool / Vision"]
    SRV --> HIPK
    HIPK <-->|"16G ReBAR MOVDIR64B 非对称门铃 (0.225 ms)"| CPUPOOL
    HUGE --> CPUPOOL
    PLE --> HIPK
    VCACHE --> HIPK
```

---

## 3. 物理天花板核算与 M10.4 封箱实测（Roofline Model）

1. **Decode / MTP Verify（`T = 1..5` 自适应验证窗口）**：
   - 单 token 激活 `40 层 × 8 专家 × 3.1875 MiB = 1,020.00 MiB`（`~1.00 GiB`）路由专家 + `~3.85 GiB` 显存稠密层（在 `T=4..5` MTP 验证窗口下，稠密层带宽被候选 token 均摊至 `< 1.0 GiB/tok`，显存侧仅耗时 `~1.6 ms/tok`）。
   - 真正瓶颈在于 **未命中显存热缓存、落到 CPU 侧从 DDR4 读取的专家比例 $(1 - h)$**：
     - 升级 **96 GB DDR4-3200（实测带宽 `43.3 GB/s`）** + 开启 **16 GiB ReBAR（`MOVDIR64B` 40-hop `0.225 ms`）** + `3,274` 生产热槽 + 自适应 `MTP=4` (`T_max=5`) + `6P+8E` 14 核协同后，**M10.4 实测已全面超越早期目标**：
       - 纯文本暖态 Decode（`PASS2_HOT`）：**`99.4 – 114 tok/s`**（12K 峰值 `114 tok/s`）；
       - 290K 超长文 Decode：**`78 – 81 tok/s`**；
       - 真实带温度 + 惩罚采样（`temp>0 + penalty`）：**`80 – 98 tok/s`**（GPU Wave32 采样 `acc = 0.1 ms`）；
       - 多模态长会话 GPU MTP Decode：**`80.1 – 89.6 tok/s`**。
2. **Prefill（`32K` 宏批 / `2048` 微块 + 分段多模态宏批）**：
   - 每层 256 个专家总计仅 `816 MiB`：计算第 `l` 层 GDN/QSA + 共享专家的同时，SDMA 异步流经 PCIe 4.0 x16（实测 H2D `27.58 GB/s`）双缓冲预取未驻留显存的专家，**MoE 端到端 PCIe 等待占比实测仅 `3.10% < 5%`**。
   - 结合原生 Clang 24 Wave32 `iu8 WMMA` (`73.54 TOPS` 峰值)、`hipBLASLt 10.2` 稠密 BF16 双轨择优、Register-Q FA-2 跨步预取与 `M10.4a` 标量 `rope_pos_delta` 分段宏批，**M10.4 实测冷 Prefill**：
     - 纯文本服务态 `4K / 12K / 32K / 170K / 290K`：**`3,470 / 4,031 / 4,071 / 3,931 / 3,813 tok/s`**（纯引擎 32K **`4,379 tok/s`**）；
     - 多模态 `18K` 冷输入 **`3,532 tok/s`**，图后纯文本宏批 **`3,615 – 4,161 tok/s`**；
     - `CachedTTFT4 = 0.11 s`，`180K` NVMe 冷重启水合 **`0.73 s`**。

---

## 4. 96 GB DDR4-3200 生产基线（128 GB 扩容档 `M8.1` 暂缓搁置）

> [!NOTE]
> 当前全部交付与 M10.4 封箱验收严格锁定在实机 **96 GB DDR4-3200（`43.3 GB/s`，TM5 稳过 0 错）** + **`crashkernel` 移除（OS 可见 `94.12 GiB`）** + `16,500 × 2 MiB` 静态巨页（`32.23 GiB`，非巨页可用池 **`61.90 GiB`**）+ 无桌面纯命令行（`multi-user.target`）；右列 128 GB 仅保留为远期 `M8.1` 参考，不作为现阶段依赖。

### 内存预算对照表（当前 96 GB DDR4-3200 生产基线 vs 远期 128 GB）

| 资源项 | 当前 **96 GB DDR4-3200 生产档**（可用 `94.12 GiB`） | 远期 **128 GB 内存档**（可用 `~126 GiB`，`M8.1 DEFERRED`） |
|---|---|---|
| 主干专家巨页池 | `31.88 GiB`（占用 `16,320 / 16,500` 个静态 2 MiB 巨页） | `31.88 GiB`（静态 2 MiB 或 32 个 1 GiB 巨页） |
| 服务常驻匿名 RSS | **`3.37 – 5.21 GiB`**（含 `experts_mtp` `1.50 GiB` THP + `tok_embd` `0.50 GiB` + 视觉宿主权重 `0.84 GiB`；Stage 8A 已释放冗余 `1.875 GiB` `wsum`） | 同左 |
| `shard2` PLE 表 | `20.27 GiB` Page Cache（**M10.2 启动后 `~4 s` 低优先级异步预热 100% 驻留，`0 majflt/s`**，96G 档严禁 `mlock`） | `20.27 GiB` 可选全量 `mlock` 硬锁页 |
| 512K KV 缓存与前缀/水合池 | 默认 `--kv int8`：512K 非 pinned 主存 KV 仅 **`5.84 GiB`**（`--kv fp16` 为 `11.00 GiB`）+ 8 槽 / `6 GiB` RAM 前缀缓存（短侧防驱逐、`store_host_kv_in_ram=0`）+ **`30 GiB` NVMe `.xhyd` LRU 水合**（180K 重启 `0.73 s`）；生产峰值 `GTT = 41.33 MiB`（常驻 `33.32 MiB`）、`VmSwap = 0 kB` | 主存可常驻 `24–32 GiB` 多会话 KV 前缀缓存池，并支持 `Qwen3.8-Flash-Next` (`103.7 GiB`) 全量热跑 |
