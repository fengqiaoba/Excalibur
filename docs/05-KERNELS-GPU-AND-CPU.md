# 05 — CPU (`AVX-VNNI`) 与 GPU (`gfx1101` Wave32 / WMMA) 核心算子规格书

> 所有算子输入输出严格遵守 `docs/03-FORWARD-PASS-MATH.md` 的数学定义与累加精度规则，所有形状针对 `Qwen4-35B-A3B` (`D=2048`, `F=512`, `H_hc=4`, `R_hc=256`, `E=256`, `K=8`) 编译期特化（`constexpr` 模板参数）。

---

## 1. CPU 子系统（`i5-14600KF` · `-march=raptorlake` · `5P + 8E` 物理核）

CPU 子系统只干三件最擅长的事：**① 未命中显存缓存的路由专家就地计算**、**② `token_embd` 行查表**、**③ 在 GPU 跑 `blk.0` 期间异步查 `shard2` 的 16 行 PLE 哈希表（仅 `2,176 B/tok`）**。

### 1.1 `AVX-VNNI` 有符号 `int8 × int8` 点积指令技巧 (`_mm256_dpbusd_epi32`)

Raptor Lake 的 `AVX-VNNI` 提供 `_mm256_dpbusd_epi32(acc, u8_a, s8_b)`（**无符号 `u8` × 有符号 `s8` → `i32` 累加**），而不提供直接的 `s8 × s8`。针对 `.xcal` 解交织后的对齐 `int8_t w[K]` 与量化激活 `int8_t x[K]`，采用**零精度损失的符号平移补偿恒等式**（补偿项在激活量化期每 32 元素只算一次！）：

1. **激活量化期（每步进 MoE 前由主控核花 `< 2 µs` 对 $T \in [1..5]$ 个 token 执行一次）**：
   - 将激活 $x_j \in [-127, 127]$ 加上 `128` 转为无符号字节：`uint8_t x_u8[j] = (uint8_t)(x_i8[j] + 128)`（即 `x_i8 ^ 0x80`）。
   - 同时对解交织权重的每个 32 元素块在离线打包 `xcal-pack` 时**预先算好 16-bit 块和** `int16_t w_sum[b] = sum_{j=0..31} w_i8[j]`（或运行时用 `_mm256_sad_epu8` 零开销求权块和；离线预存进 `d_plane` 旁仅多占 2 字节/32元素，运行时**连运行时求块和的指令都彻底省掉**！）：
     $$\sum_{j=0}^{31} x_j w_j = \underbrace{\sum_{j=0}^{31} (x_j + 128)\, w_j}_{\text{单条 } \texttt{vpdpbusd}} - 128 \cdot \underbrace{\sum_{j=0}^{31} w_j}_{\text{离线预存常量 } w\_\text{sum}}$$
2. **内层循环指令密度**：
   - 每次处理 **4 行专家权重 × $T$ 个验证 token × 64 字节（2 个 32-块）**，全用 32 字节对齐 `_mm256_load_si256` 读 `qs_plane`，寄存器内跑满 8–12 个 `ymm` `i32` 累加器隐藏 `vpdpbusd` 延迟，每 32 元素块末尾转 `FP32` 乘 `(d_w * d_x)` 累加——**100% 匹配 `llama.cpp` `ggml_vec_dot_q8_0_q8_0` 块内 `i32`、块间 `FP32` 累加语义**！

### 1.2 融合 `Gate+Up → SiLU → Down` 两阶段无锁 Tile 引擎

当某层有 $M_{\text{miss}}$ 个未命中专家需要 CPU 计算（例如单 token $M_{\text{miss}} = 3$，或 `T=4` MTP 验证窗口并集去重后 $M_{\text{miss}} = 7$）：
- **阶段 1（`Gate + Up` 交错 Tile 队列）**：
  - 每个未命中专家的 `[2048, 1024]`（512 Gate + 512 Up）按 **32 输出行为 1 个 Tile**（共 $M_{\text{miss}} \times 32$ 个 Tile，每 Tile 权重正好 `64 KiB`！）放入全局原子计数器 `std::atomic<uint32_t> next_tile`。
  - `5P (2,4,6,8,10) + 8E (12..19)` 共 13 个绑定线程用 `fetch_add(1, memory_order_relaxed)` 抢 Tile：5.3 GHz P 核自动抢更多 Tile，4.0 GHz E 核抢较少 Tile，**最后一拍同时收尾，零木桶等待**。
  - 在写回每个专家的 512 维中间激活前，算完 `Gate_i` 与 `Up_i` 的同一线程直接在寄存器内做 `h_i = SiLU(Gate_i) * Up_i` 并当场量化为 `Q8_0_u8` 写入 L2/L3 热缓冲！
- **阶段 2（`Down` Tile 队列 + 加权归约）**：
  - 紧接着 13 核抢 `[512, 2048]` 的 64-行 Tile（每 Tile 权重 `32 KiB`），读刚才驻留在缓存中的 512 维 `h` 算出 $y_r \in \mathbb{R}^{2048}$，乘路由权重 $w_r$ 写入线程私有缓冲并归约为 `cpu_moe_out[2048][T]`。
- **硬件预取提示**：每个线程领到 Tile `k` 后对自身连续 `64 KiB` 块依赖 Raptor Lake L2 流预取器全速顺序拉取，严禁乱跳指针。
- **过关硬指标（`M1.1`）**：单未命中专家（`3.1875 MiB`）总耗时 **`< 95 µs`**（带宽利用率 `≥ 90%` 实测 DDR4 极限）。

---

## 2. GPU Decode / MTP Verify 算子群（`gfx1101` · Wave32 · $T \in [1..5]$）

所有 Decode 算子均为**显存带宽受限（Memory-Bandwidth Bound）**，设计核心是**最大化 128-bit (`dwordx4`) 合并访存、利用 64 MiB Infinity Cache 复用激活、极度融合消除中间显存读写**：

| 融合内核名 | 覆盖计算步骤（对照 `03-FORWARD-PASS-MATH.md`） | 网格与 Wave32 布局（60 CU） | 关键精度与带宽技巧 |
|---|---|---|---|
| `k_hc_mix_fused` | 4 流 `RMSNorm_2048 * w_norm` → `w_inject @ xn` + `SiLU(0.25 * w_down @ xn)` → `w_up @ lo` → `0.25 * sum(xn * sigmoid(gate))` | 阶段 A: `260` 行 × $T$（120 WGs）；阶段 B: `w_up` + 4 流门控均值归约融合在一个 Kernel 内 | 严格遵守 `qwen4exp.cpp` $T \le 8$ 规则：`w_down/inject` 乘 `F16` 激活 + `F32` 累加，`w_up` 乘 `F32` `lo`，中间 `gate[8192]` 不落全局显存直接归约出 `mixed[2048]`！ |
| `k_hc_combine` | `w_c = 2 * sigmoid(0.25 * inject_c)` → `res_hc[:,c] += B * w_c` | `64` WGs × 256 threads | 单次读写 `res_hc`（可与上一算子 `ssm_out` / `attn_output` / `ffn_add` 尾声直接融合！） |
| `k_ple_inject_l1` | 仅 `blk.1`：`ple_{value,key}` → 4 流 `RMSNorm` 点积 → `signed-sqrt sigmoid` → 膨胀卷积 `K=4,D=3` + `SiLU` → 双项残差相加 | `BF16` GEMV + 1 个融合门控膨胀卷积 Kernel | 输入 `E_ple[2048, T]` 已由 CPU 在 `blk.0` 运行期间从 `shard2` 异步查完写入锁页/ReBAR 缓冲，**零等待** |
| `k_gemv_bf16_w32` | 全部按行融合稠密 `BF16` 投影（`attn_qkv_gate` `[2048,12288]`、`attn_q` `[2048,8192]`、`ssm_out`、`attn_output`、融合 `shexp_gate_up` `[2048,1024]` + `shexp_down`） | 每 Wave32 负责 **1–4 输出行 × $T$ 列**（由多臂快筛定最优行数）；32 线程沿 `K=2048` 每次 `dwordx4` 读 8 个 `BF16` | 同源输入矩阵保持按行融合单次启动；激活 `cur[2048, T]` 预载入 `LDS`，`BF16 -> F32` FMA 寄存器累加 + 5 步 `__shfl_xor` 归约；目标带宽 **`≥ 500 GB/s` (80%+ 峰值)** |
| `k_gemv_q8s_w32` | 解交织 `Q8_0S` 权重（显存命中专家 `gate_up` + `down`、主干全词表 `output.weight` `248,320` 行、**MTP 草稿 `draft_vocab_65k` 升序 Gather 模式**、`ssm_beta_alpha`） | 每 Wave32 负责 2–4 输出行 × $T$ 列；`dwordx4` 对齐读 16 个 `int8`；支持可选 `const uint32_t* row_map` 零开销间接行索引 | 使用 RDNA3 原生 **`__builtin_amdgcn_sdot4`** 4 路 `int8` 点积，每 2 次 `sdot4`（32 元素）转 `F32` 乘 `(d_w * d_x)` 累加；MTP 草稿模式下仅扫 `65,536` 高频行（`134.6 MiB`），省 `73.6%` 头带宽！ |
| `k_gdn_step_32h` | **千核归一（GDN 8→1 全融合）**：`conv1d(K=4)+SiLU` → `Q/K` L2Norm (`1/sqrt(sum+1e-6)`) → `S` 状态更新与读取（支持 `gdn_replay` 延迟重放） → **`RMSNorm_128 * sigmoid(z)`** | **固定 `32` WGs**（对应 32 个 V 头，每 WG 8 Waves = 256 threads），每线程常驻矩阵 $S$ (`128×128`) 的 `64` 个 `F32` 元素在 VGPR 中！ | 把通用引擎 30 层 × 8 碎核 = 240 次微小启动压缩为每层单核；单头状态 `64 KiB` 完全装入 WG 寄存器堆，$T=1..4$ 步在寄存器内一气呵成算完再写回一次 HBM！ |
| `k_qsa_decode` | QSA：① 写 `k_raw` & 满 4 token 更新 `k_pool` (`RMSNorm+IMRoPE`)；② $L > 2051$ 时 4 头 `ReLU` 打分选 `Top-512` 块；③ FlashDecoding GQA (`16:2`, `d=256`) + `sigmoid(gate)` | 索引器打分：`60` WGs 并行扫 `N_pool` → 双调/基数归约 Top-512；GQA：`16` Q 头 × Split-K (`4–8` 路) = `64–128` WGs | 因被选 token 恒定 `≤ 2,051` 个，即使在 **512K 上下文** 下，GQA 主注意力每层也只读 `2051 × 2 × 256 × 2 × 2B = 4.0 MiB` KV（`< 10 µs`）！ |
| `k_moe_route_part` | `ffn_gate_inp` (`256` logits) → Softmax → Top-8 + 重归一化 (`/ max(sum, 2^-14)`) → 查 `vram_slot[l][e]` 拆分为 **GPU 命中表** 与 **CPU 未命中门铃包** | 单 WG (`256` threads) 全寄存器完成 | 结束时直接用设备原子写锁页门铃缓存行，零延迟唤醒 `CPU 0` 启动未命中专家计算！ |

---

## 3. GPU Prefill 算子群（`gfx1101` · ROCm 10.2 / AMD Clang 24 · 微批 `chunk = 512 / 1024`）

Prefill 阶段是算力受限（Compute-Bound），内部统一按 **微批 `chunk = 512` 或 `1024` token** 流式循环执行（既 100% 喂饱 60 CU 的 `16×16×16` WMMA，又将常驻激活工作区锁死在 `≤ 48 MiB`，把省出的 `+172 MiB` 显存全让给热专家池），并采用 **「量化块缩放 100% 手写 `iu8` WMMA + 稠密 `BF16` 双轨实测赛马」** 策略：

### 3.1 RDNA3 Wave32 WMMA 寄存器契约与 `hipBLASLt 10.2` 赛马准则

1. **`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_i8x16, true, b_i8x16, acc_i32x8, false)`（`Q8_0S` 不可替代主力）**：
   - 适用于所有 `Q8_0S` 大矩阵（**MoE 分组专家 GEMM**、`output.weight`、`hc_down`，占全模型 91.9% 权重）。
   - Wave32 中 `lane 0..15` 与 `lane 16..31` 镜像持有 16×16 `int8` 输入块（每 lane 传 `v4i32` = 16 个 `int8` 沿 $K=16$ 维），输出 `v8i32`（每 lane 8 个 `int32` 累加器）。
   - **32 元素块缩放对齐**：每执行 **2 次** $K=16$ 的 `iu8 WMMA`（恰好凑够 1 个 `QK8_0 = 32` 块！），将 `v8i32` 转为 `F32` 乘 `(d_w * d_x)` 累加到外层 `v8f32` 浮点主累加器中——**既吃满 148 TOPS INT8 Tensor 算力，又与 `llama.cpp` 每 32 元素缩放的 MMQ 精度完全一致**！
2. **稠密 `BF16` 投影双轨择优：手写 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` vs ROCm 10.2 原生 `gfx1101` `hipBLASLt`**：
   - 适用于所有 `BF16` 稠密投影（`attn_qkv_gate`、`attn_q`、`ssm_out`、`attn_output`、`shexp`、`hc_up`）。
   - **轨道 A（手写 Wave32 WMMA）**：每 WG `4` 或 `8` 个 Wave32（`128` / `256` threads），分块 `BM=128, BN=128, BK=32`（双缓冲 LDS `≤ 32 KiB`，`+8B` Padding 消除 Bank Conflict），支持与前后轻量激活算子紧耦合融合。
   - **轨道 B（`hipBLASLt 10.2` `gfx1101` TensileLite HPA）**：直接链接 `/opt/rocm/core-10.2/lib/libhipblaslt.so`（含 `gfx1101` 专属 `BB_BB_*_Type_BB_HPA` 预编译汇编核与 `origami` 解析选核）。在 `M0.2` 与 `M6.1` 按真实形状（$T \in [256, 16384]$）同场测速，在满足 `llama.cpp` 精度门禁前提下绑定实测 TFLOPS 更高者。
3. **MoE 分组矩阵乘（Grouped GEMM）+ PCIe 异步流融合**：
   - 路由后先在 GPU 上用 `rocPRIM` / 桶排序按专家 ID `0..255` 聚拢 token 索引，剔除激活 token 数为 0 的空专家，对非空专家按 `16` 行对齐分派固定网格（Persistent Threadblocks），一次 Kernel Launch 扫完本层全部 256 个专家（常驻显存槽 + 刚由上一层计算期间经 PCIe 双缓冲 DMA 预取到 `96 MiB` 暂存槽的非常驻专家）。
4. **分块并行 GDN（WY Chunk-64）与 Wave32 FlashAttention-2**：
   - GDN Prefill 采用 `delta-net-base.cpp` 同款精确 **Chunk-64 WY 分块并行递推**（块内 `64×64` 下三角矩阵乘走 `bf16/f16 WMMA`，块间推进 `[128,128]` `F32` 状态 $S$）。
   - QSA Prefill 先批量池化写入 `k_pool` 并批量跑 Lightning Indexer 选出每查询的 `512` 个块，随后运行 Wave32 FlashAttention-2（`head_dim = 256` 分两段寄存器或 `32 KiB` LDS 在线 Softmax）。
5. **编译期 + `rocprofv3` 硬件剖析双门禁**：所有自研 WMMA / Decode 内核编译加 `-Rpass-analysis=kernel-resource-usage`，**`ScratchSize` 必须为 `0`**，VGPR 控制在 `≤ 128`（保证每 SIMD 至少并发 4–8 Waves），并用 `/opt/rocm/core-10.2/bin/rocprofv3` 实测确认零 LDS Bank Conflict 恶化与 64 MiB MALL 高命中率。

---

## 4. 单进程多臂 `ABBA` 内核快筛工装（`xcal-kernel-iter`）

为避免「改一次算子 → 全量编译测端到端 → 被系统频率抖动误导」，所有核心 HIP 算子（`k_gemv_bf16_w32`、`k_gemv_q8s_w32`、`wmma_iu8_moe`、`wmma_bf16_gemm`）的寄存器/分块参数搜索统一走**独立单进程多臂探针**：

1. **一次加载、多臂同测（`ninja + ccache` 并行 TU 缓存）**：通过 C++20 模板特化一次实例化 10–24 个候选臂（搜索维度：每 Wave 输出行数 `1/2/4`、`__launch_bounds__(WG, MinWaves)` VGPR 压制档位、列 Tile、LDS Padding 与双缓冲预取深度），单进程只加载一次 `.xcal` 真实层权重与 `M0.3` 真实路由访问集（`visits`）。
2. **ABBA 交错抗噪与四重硬门禁**：每个真实 `visit` 按 `base1 → cand → cand → base2` 顺序交错计时（保持一致的 64 MiB MALL 冲刷策略），用 `base1` 与 `base2` 的 `p10` 漂移监控抢占/降频噪声（漂移 `> 10%` 标 `NOISY`，`> 20%` 自动 `PAUSE` 重测）；输出先做 `0xFF` 毒化缓冲检查与严格数值/逐位比对（不一致当场淘汰）。
3. **快慢两级筛选（只认稳健胜 `cand_p90 < base_p10`）**：快筛（`reps=3`）仅淘汰明显慢于 `1.02×` 的废臂；存活臂进入慢筛（`reps=9`），必须满足 **中位比值 `< 1.0` 且至少 3 个真实形状达成 `cand_p90 < base_p10` 分布级稳健胜** 方可合入 `src/hip/` 主干。
