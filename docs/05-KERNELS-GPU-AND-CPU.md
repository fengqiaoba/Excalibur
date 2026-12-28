# 05 — CPU (`AVX-VNNI`) 与 GPU (`gfx1101` Wave32 / WMMA) 核心算子规格书

> 所有算子输入输出严格遵守 `docs/03-FORWARD-PASS-MATH.md` 的数学定义与累加精度规则，所有形状针对 `Qwen4-35B-A3B` (`D=2048`, `F=512`, `H_hc=4`, `R_hc=256`, `E=256`, `K=8`) 编译期特化（`constexpr` 模板参数）。

---

## 1. CPU 子系统（`i5-14600KF` · `-march=raptorlake` · `6P + 8E` 14 物理核协同）

CPU 子系统专职三项高带宽/低延迟任务：**① 未命中显存缓存的路由专家就地计算**（Decode 与 `<=256` 小批 Prefill 启用 `6P + 8E` 全 14 物理核主线程协同 `run_custom_with_caller`）、**② `token_embd` 行查表**、**③ `blk.0` 期间异步查 `shard2` 16 行 PLE 哈希表（`2,176 B/tok`，配合 `M10.2` 启动后后台异步预热 `0 majflt/s`）**。

### 1.1 `AVX-VNNI` 有符号 `int8 × int8` 点积指令技巧 (`_mm256_dpbusd_epi32`)

Raptor Lake 的 `AVX-VNNI` 提供 `_mm256_dpbusd_epi32(acc, u8_a, s8_b)`（**无符号 `u8` × 有符号 `s8` → `i32` 累加**），而不提供直接的 `s8 × s8`。针对 `.xcal` 解交织后的对齐 `int8_t w[K]` 与量化激活 `int8_t x[K]`，采用**零精度损失的符号平移补偿恒等式**：

1. **激活量化与零 `wsum` 访存优化（M10.4 实装）**：
   - 将激活 $x_j \in [-127, 127]$ 加上 `128` 转为无符号字节：`uint8_t x_u8[j] = (uint8_t)(x_i8[j] + 128)`（即 `x_i8 ^ 0x80`）。
   - 对于 Decode / MTP 验证（`K_TOK <= 5`），在寄存器内直接计算 `bias128` 补偿项，**省去每专家 `196 KiB` 的 DDR4 `wsum` 读取流量**（同时 Stage 8A 已释放冗余 `1.875 GiB` `wsum_tiled_arena_`，服务启动 RSS 降至 `3.37 GiB`）：
     $$\sum_{j=0}^{31} x_j w_j = \underbrace{\sum_{j=0}^{31} (x_j + 128)\, w_j}_{\text{单条 } \texttt{vpdpbusd}} - 128 \cdot \sum_{j=0}^{31} w_j$$
2. **内层循环指令密度**：
   - 每次处理 **4 行专家权重 × $T$ 个验证 token × 64 字节（2 个 32-块）**，全用 32 字节对齐 `_mm256_load_si256` 读 `qs_plane`，寄存器内跑满 8–12 个 `ymm` `i32` 累加器隐藏 `vpdpbusd` 延迟，每 32 元素块末尾转 `FP32` 乘 `(d_w * d_x)` 累加——**100% 匹配 `llama.cpp` `ggml_vec_dot_q8_0_q8_0` 块内 `i32`、块间 `FP32` 累加语义**！

### 1.2 融合 `Gate+Up → SiLU → Down` 两阶段无锁 Tile 引擎

当某层有 $M_{\text{miss}}$ 个未命中专家需要 CPU 计算（例如单 token $M_{\text{miss}} = 3$，或 `T=4..5` MTP 验证窗口并集去重后 $M_{\text{miss}} = 7$）：
- **阶段 1（`Gate + Up` 交错 Tile 队列）**：
  - 每个未命中专家的 `[2048, 1024]`（512 Gate + 512 Up）按 **32 输出行为 1 个 Tile**（共 $M_{\text{miss}} \times 32$ 个 Tile，每 Tile 权重正好 `64 KiB`！）放入全局原子计数器 `std::atomic<uint32_t> next_tile`。
  - **`6P (0,2,4,6,8,10) + 8E (12..19)` 共 14 个物理核**通过 `run_custom_with_caller` 零唤醒协同抢 Tile（配 E 核 `12`-tile 尾延迟守卫）：5.3 GHz P 核自动抢更多 Tile，4.0 GHz E 核抢较少 Tile，**最后一拍同时收尾，零木桶等待**。
  - 在写回每个专家的 512 维中间激活前，算完 `Gate_i` 与 `Up_i` 的同一线程直接在寄存器内做 `h_i = SiLU(Gate_i) * Up_i` 并当场量化为 `Q8_0_u8` 写入 L2/L3 热缓冲！
- **阶段 2（`Down` Tile 队列 + 加权归约）**：
  - 紧接着 14 核抢 `[512, 2048]` 的 64-行 Tile（每 Tile 权重 `32 KiB`），读刚才驻留在缓存中的 512 维 `h` 算出 $y_r \in \mathbb{R}^{2048}$，乘路由权重 $w_r$ 写入线程私有缓冲并归约为 `cpu_moe_out[2048][T]`（小批 Prefill `<=256` 走确定性 Q22 定点 `int32` 归约）。
- **实测达成**：96 GB DDR4-3200 + 2 MiB 巨页实测 DRAM 有效带宽 **`43.01–43.3 GB/s`**，`T=4` co-routed MTP Verify 单冷专家仅 **`83.28 µs`**（`42.49 GB/s`），`rel_L2 = 0.0f`。

---

## 2. GPU Decode / MTP Verify 算子群（`gfx1101` · Wave32 · $T \in [1..5]$）

所有 Decode 算子均为**显存带宽受限（Memory-Bandwidth Bound）**，设计核心是**最大化 128-bit (`dwordx4`) 合并访存、利用 64 MiB Infinity Cache 复用激活、极度融合消除中间显存读写**：

| 融合内核名 | 覆盖计算步骤（对照 `03-FORWARD-PASS-MATH.md`） | 网格与 Wave32 布局（60 CU） | 关键精度与带宽技巧 |
|---|---|---|---|
| `k_hc_mix_fused` | 4 流 `RMSNorm_2048 * w_norm` → `w_inject @ xn` + `SiLU(0.25 * w_down @ xn)` → `w_up @ lo` → `0.25 * sum(xn * sigmoid(gate))` | 阶段 A: `260` 行 × $T$（120 WGs）；阶段 B: `w_up` + 4 流门控均值归约融合在一个 Kernel 内 | 严格遵守 `qwen4exp.cpp` $T \le 8$ 规则：`w_down/inject` 乘 `F16` 激活 + `F32` 累加，`w_up` 乘 `F32` `lo`，中间 `gate[8192]` 不落全局显存直接归约出 `mixed[2048]`！ |
| `k_hc_combine` | `w_c = 2 * sigmoid(0.25 * inject_c)` → `res_hc[:,c] += B * w_c` | `64` WGs × 256 threads | 单次读写 `res_hc`（可与上一算子 `ssm_out` / `attn_output` / `ffn_add` 尾声直接融合！） |
| `k_ple_inject_l1` | 仅 `blk.1`：`ple_{value,key}` → 4 流 `RMSNorm` 点积 → `signed-sqrt sigmoid` → 膨胀卷积 `K=4,D=3` + `SiLU` → 双项残差相加 | `BF16` GEMV + 1 个融合门控膨胀卷积 Kernel | 输入 `E_ple[2048, T]` 已由 CPU 在 `blk.0` 运行期间从 `shard2` 异步查完写入锁页/ReBAR 缓冲，**零等待** |
| `k_gemv_bf16_sk_w32` / `k_gemv_bf16_w32` | 全部按行融合稠密 `BF16` 投影（`attn_qkv_gate` `[2048,12288]`、`attn_q` `[2048,8192]`、`ssm_out`、`attn_output`、融合 `shexp_gate_up` + `shexp_down`、`qsa_multi_gemv`） | Zero-Loop `SplitK=2/4/8`（94–95 VGPR / 16 waves/SIMD 满驻留），支持 `T=1..5` 同归约树逐位一致 | 实测 `qkv` **`547.6 GB/s`**、`out` **`485.0 GB/s`**、`qgate` **`560.9 GB/s`**，含奇行数精确零误差（Stage 8A Gate D `0.00e+00`） |
| `k_gemv_q8s_w32` / `k_indirect_hot_down_accum_q8s` | 解交织 `Q8_0S` 权重（显存命中专家 `gate_up` + 4-Way 预取 `down`、主干全词表 `output.weight` `248,320` 行、**MTP 草稿 `draft_vocab_65k` 升序 Gather 模式**、`ssm_beta_alpha`） | `w256_r1_grid` + 128T 4 专家流水预取（40 VGPR / 16 waves/SIMD），支持 `const uint32_t* row_map` 零开销间接行索引 | `__builtin_amdgcn_sdot4` 实测冷显存 **`588.77 GB/s`（GDDR6 峰值 `94.4%`）**；MTP 65K 草稿头降流 `73.6%`（`0.251 ms`） |
| `k_gdn_step_32h` | **千核归一（GDN 8→1 全融合）**：`conv1d(K=4)+SiLU` → `Q/K` L2Norm (`1/sqrt(sum+1e-6)`) → `S` 状态更新与读取（支持 `gdn_replay` 延迟重放） → **`RMSNorm_128 * sigmoid(z)`** | **固定 `32` WGs**（对应 32 个 V 头，每 WG 8 Waves = 256 threads），每线程常驻矩阵 $S$ (`128×128`) 的 `64` 个 `F32` 元素在 VGPR 中（191 VGPR `ScratchSize=0`） | 30 层 × 8 碎核压为每层单核；$T=1..5$ 在寄存器内一气呵成，1,000 步全拒回滚 `0` 脏位 |
| `k_qsa_decode` / `k_qsa_topk_512_fast` | QSA：① 写 `k_raw` & 满 4 token 更新 `k_pool` (`RMSNorm+IMRoPE`)；② 多 token 融合打分 + 2-Pass 11-bit 直方图 Top-512；③ FlashDecoding GQA (`16:2`, `d=256`) + `sigmoid(gate)`（支持 `--kv int8` `Q8_0` 与 `--kv fp16` 全 FP32 累加） | 融合多 token 索引打分（`T=4` 减流 4×）+ 2-Pass 11-bit 直方图 Top-512（替代串行 bitonic）；GQA `16` Q 头 × Split-K | 默认 `--kv int8` (`544 B/tok`) `>32K` 冷回捞减半，290K Decode 达 **`78–81 tok/s`** |
| `k_eng_moe_route_part_and_doorbell` | 融合路由 + `float4` 合并 PCIe 门铃写入（Softmax Top-8 + 重归一化 + 查 `vram_slot` 拆分 GPU/CPU 并写 ReBAR 门铃） | 单 WG (`256` threads) 消除 40 次分离启动气泡 | 配合 `MOVDIR64B` 非对称回写实现 40-hop 门铃 **`0.225 ms`** |
| `gpu_sampler.hip`（`M10.2` / `M10.3`） | GPU Wave32 `temperature > 0` 过滤采样（`min_p / top_k / top_p` 256-bin log2 直方图 + LDS Bitonic）、Leviathan 拒绝/残差重采样、原生 GPU `presence / frequency / repeat penalty` | 零动态 `hipMalloc`，覆盖 `65K` 与 `248K` 词表，每步仅回传 `16–64 B` | 将 `temp>0` 验证耗时 **`acc` 从 `9.4–10.6 ms` 压降至 `0.1 ms`（100×）**，FP32 误差 `<= 5.96e-8` |
| `vision_vit.hip`（`M8.1-Vision`） | 动态视觉编码：Wave32 FP16-WMMA FlashAttention-2 (`d_head=72`) + XOR-Swizzled 双缓冲 BF16-WMMA 融合 Epilogue GEMM + 2D RoPE | 2 MiB THP 权重双缓冲瞬态借槽 `25` 槽（`0` 永久槽损） | 单图编码 **`35–42 ms`**（较标量基线 `8.3–10.2×` 加速），`cos >= 0.99995` |

---

## 3. GPU Prefill 算子群（`gfx1101` · ROCm 10.2 / AMD Clang 24 · `32K` 宏批 / `2048` 微块）

Prefill 阶段是算力受限（Compute-Bound），生产端采用 **`32K` 宏批 / `2048` 微块** 流式推进（工作区与 `PrefillBf16Context` 均瞬态借用 `ExpertCache` 尾部实现 **`0 B` 常驻显存占用**），并采用 **「量化块缩放 100% 手写 `iu8` WMMA + 稠密 `BF16` 双轨实测择优」** 策略（全部 **`354/354`** `gfx1101` 内核 **`ScratchSize == 0 & Spill == 0`**）：

### 3.1 RDNA3 Wave32 WMMA 寄存器契约与 `hipBLASLt 10.2` 双轨实测

1. **`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_i8x16, true, b_i8x16, acc_i32x8, false)`（`Q8_0S` 不可替代主力）**：
   - 适用于所有 `Q8_0S` 大矩阵（**MoE 分组专家 GEMM**、`output.weight`、`hc_down`，占全模型 91.9% 权重）；RDNA3 `iu8` WMMA 硬件为 32 周期/Wave32，实测峰值 **`73.54 TOPS`**（注：`~148 TOPS` 仅针对 `iu4`）。
   - **32 元素块缩放对齐 + Q22 防溢出定点合并**：每执行 **2 次** $K=16$ 的 `iu8 WMMA`（凑够 1 个 `QK8_0 = 32` 块）转 `F32` 乘 `(d_w * d_x)` 累加，分组 MoE 散射采用数学防溢出 Q22 定点 `int32_t` `atomicAdd` 保证 100% 比特确定性，4-way ILP 流水实测 `49.60 TOPS`（`SQ_LDS_BANK_CONFLICT = 0`）。
2. **稠密 `BF16` 投影双轨择优：手写 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` vs ROCm 10.2 原生 `gfx1101` `hipBLASLt`**：
   - 大矩阵绑定 `hipBLASLt 10.2` (`BB_BB_HPA` `BF16IO`，峰值 **`62.65–66.52 TFLOPS`**)，`HC_Up` 绑定手写融合核 `k_wmma_bf16_hc_up_collapse_fused`（一步融合 `HC_Up + Sigmoid + 4-Stream Collapse + BF16 Emit`）。
3. **MoE 分组矩阵乘（Grouped GEMM）+ PCIe 异步流融合**：
   - `stream_sdma` 双缓冲预取掩盖 `96.7%` DMA，**MoE 端到端 PCIe 等待占比实测 `3.10% < 5%`**。
4. **分块并行 GDN（WY Chunk-64）与 Wave32 Register-Q FlashAttention-2 + 多模态分段宏批**：
   - GDN Prefill 采用精确 3× Split-FP16 **Chunk-64 WY 分块并行递推** + 时间分块 `conv1d_silu`（`2.47×` 加速）。
   - QSA Prefill 采用 **`k_qsa_prefill_fa2_w32_q4_regq`**（Q 常驻寄存器、2 WGs/CU、跨步 K 全局预取、`v_pk_mul_f16` `Q8_0` 解包、GPU 端冷池去重 + 后台异步冷 KV/Host KV 镜像），并在 **`M10.4a`** 新增标量 `rope_pos_delta` 宏批与多模态分段宏批，实现纯文本 4K–290K **`3,470–4,071 tok/s`**（纯引擎 32K `4,379 tok/s`）、多模态 18K **`3,532 tok/s`** 与图后宏批 **`3,615–4,161 tok/s`**。
5. **编译期 + `rocprofv3` 硬件剖析双门禁**：全量 **`354/354`** `gfx1101` 内核经 AMD Clang 24 `-Rpass-analysis=kernel-resource-usage` 与 ELF 扫描确认 **`ScratchSize == 0 & Spill == 0`**，`rocprofv3` 核查 `11,268,707` 条 LDS 指令 `SQ_LDS_BANK_CONFLICT = 0`。

---

## 4. 单进程多臂 `ABBA` 内核快筛工装（`xcal-kernel-iter`）

为避免「改一次算子 → 全量编译测端到端 → 被系统频率抖动误导」，所有核心 HIP 算子（`k_gemv_bf16_w32`、`k_gemv_q8s_w32`、`wmma_iu8_moe`、`wmma_bf16_gemm`）的寄存器/分块参数搜索统一走**独立单进程多臂探针**：

1. **一次加载、多臂同测（`ninja + ccache` 并行 TU 缓存）**：通过 C++20 模板特化一次实例化 10–24 个候选臂（搜索维度：每 Wave 输出行数 `1/2/4`、`__launch_bounds__(WG, MinWaves)` VGPR 压制档位、列 Tile、LDS Padding 与双缓冲预取深度），单进程只加载一次 `.xcal` 真实层权重与 `M0.3` 真实路由访问集（`visits`）。
2. **ABBA 交错抗噪与四重硬门禁**：每个真实 `visit` 按 `base1 → cand → cand → base2` 顺序交错计时（保持一致的 64 MiB MALL 冲刷策略），用 `base1` 与 `base2` 的 `p10` 漂移监控抢占/降频噪声（漂移 `> 10%` 标 `NOISY`，`> 20%` 自动 `PAUSE` 重测）；输出先做 `0xFF` 毒化缓冲检查与严格数值/逐位比对（不一致当场淘汰）。
3. **快慢两级筛选（只认稳健胜 `cand_p90 < base_p10`）**：快筛（`reps=3`）仅淘汰明显慢于 `1.02×` 的废臂；存活臂进入慢筛（`reps=9`），必须满足 **中位比值 `< 1.0` 且至少 3 个真实形状达成 `cand_p90 < base_p10` 分布级稳健胜** 方可合入 `src/hip/` 主干。
