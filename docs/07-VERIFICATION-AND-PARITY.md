# 07 — 正确性对齐、无损验证与稳定性门禁规范 (`llama.cpp` 真值对拍)

> [!IMPORTANT]
> **最高准则**：用户已明确指定 **「新引擎和 `llama.cpp` 一致就行了」**。
> 因此，未经修改的 **upstream `llama.cpp`（`$LLAMA_CPP_DIR`**, commit `2d0c982a46b9`，含完整 `src/models/qwen4exp.cpp`）是 Excalibur 唯一的数学与数值真值源（Reference Oracle）。**不向旧版参考运行时的任何有损捷径或黑盒行为对齐**。

---

## 1. 为什么需要「三层无损对拍」而非逐字节死磕

即使两个引擎实现了完全相同的数学公式，由于以下底层物理事实，跨引擎浮点和量化算子不可能做到任意长序列 100% 逐位（Bitwise）一致：
1. **浮点加法非结合律**：`(a + b) + c != a + (b + c)`。CPU `AVX-VNNI` 8 路水平归约、GPU `Wave32` `__shfl_xor` 树形归约、以及 `WMMA 16×16×16` 矩阵块累加的顺序不同，会导致 FP32 尾数在 `1e-6 ~ 1e-4` 量级出现合法舍入差异。
2. **临界平局分叉（Tie-Breaking Bifurcation）**：当词表中排第一和第二的两个候选 token 的对数概率仅相差 `1e-5` 时，微小舍入差异会在某一步翻转贪心 `argmax`，自该位置起后续上下文输入改变，生成文本自然分叉——但分叉前后的两条轨迹在数学上都是完全正确的。

为此，Excalibur 采用严格的 **三层无损门禁（Three-Tier Lossless Gates）**，任何代码合入主线前必须逐层通关。

---

## 2. 第一层：算法严格无损（Algorithmic Losslessness）

代码审查与架构级硬红线，**禁止一切以牺牲模型数学等价性换取跑分的作弊手段**：
- **零专家丢弃**：每层路由选出的全部 `top-k` 路由专家 + 共享专家必须 100% 完整执行（严禁类似 `ROUTE_TAIL_SKIP` 丢弃低权重尾部专家）。
- **原位权重精度**：完整读取 GGUF 原始量化块（`Q8_0` / `Q6_K` / `BF16` / `F32` 等），打包过程 `.xcal` 仅重排内存布局与对齐，**绝不二次重编码或降位宽有损截断**。
- **精确注意力与精确循环态**：10 层 QSA 全注意力严格执行原生 Lightning Indexer Top-512 精确 GQA（支持 `--kv int8` `Q8_0` 全 FP32 累加默认档与 `--kv fp16` 无损双档），30 层循环层执行 100% 精确状态递推，不引入随机丢块。
- **MTP 严格等价**：多步草稿（自适应 `MTP=4` / `T_max=5`，含 `M10.2` GPU Wave32 带温度拒绝/残差采样、`M10.3` 原生 GPU 惩罚项与 `M10.4` 多模态 MTP）仅负责提出候选 token，主干 40 层一次并行全词表验证；被拒草稿对应的 KV 位置与 **30 层循环层历史状态精确回滚到锚点（1,000 步全拒 `0` 比特残留）**。

---

## 3. 第二层：算子级、逐层与输出分布数值对拍（Numerical Parity vs `llama.cpp`）

### 3.1 纯净真值导出环境搭建（`M0.3` 执行）

在 `M0.3` 中，直接基于干净未修改的 upstream `llama.cpp` 源码树（`$LLAMA_CPP_DIR`）增量编译纯净参考工具链（只读源码、不改任何一行代码）：

```bash
export PATH="$HOME/.local/bin:$PATH"
cmake --build "$LLAMA_CPP_DIR/build" --target llama-cli llama-eval-callback llama-perplexity -j20
```

利用自定义轻量导出钩子（基于 `llama_params.cb_eval` 回调或 `examples/eval-callback`），在固定种子与固定输入 token 序列下，将 `llama.cpp` 图执行过程中的关键张量落盘到 `$XCAL_ROOT/ref_dumps/`：
- `embd`、`ple_layer_{0..39}`
- 每层进入/退出注意力或循环子层后的张量：`hc_attn_in_{l}`、`attn_out_{l}` / `rec_out_{l}`、`rec_state_{l}`
- 每层 MoE 路由 `topk_ids_{l}`、`topk_weights_{l}`、`moe_out_{l}`、`shexp_out_{l}`、`layer_out_{l}`
- 最终 `result_norm`、`result_output`（全词表 FP32 Logits）

### 3.2 定量数值门禁阈值表

| 对拍粒度 | 对比基准 | 强制通过阈值 | 对应里程碑 |
|---|---|---|---|
| **单算子单元测试**（Q8 GEMV/GEMM、RMSNorm、RoPE、SwiGLU、DeltaNet 单步/分块） | `ggml-cpu` FP32 / 原生量化参考实现 | `rel_L2_err < 1.5e-4`，`cosine_sim > 0.999999` | `M1.1` / `M1.2` / `M6` |
| **单层独立前向**（喂入完全相同的 `llama.cpp` 第 `l` 层输入张量） | `llama.cpp` 第 `l` 层输出张量 | `rel_L2_err < 5.0e-4`，路由 `top-k` 集合重合率 `≥ 99.5%` | `M2.1` / `M2.2` |
| **40 层端到端单步全图**（逐层累积后对比最终 `result_norm` 与全词表 Logits） | `llama.cpp` 全词表 FP32 Logits | 隐藏态 `rel_L2_err < 1.5e-3`；20 条基准 Prompt 平均 **`KL(P_llama || P_xcal) < 1.0e-3`** | `M3.1` |
| **CPU 算专家 vs GPU 算同一专家一致性** | 同一输入强行走 CPU 池 vs 走 GPU 缓存核 | `max_abs_err < 1.0e-4`（消除缓存命中与否导致的输出漂移） | `M1` / `M4.1` |
| **Prefill 分块 WMMA vs 逐 Token Decode 等价性** | Excalibur `T=16384` Prefill vs `T=1` 逐步推进 | 末位置 Logits 平均 `KL < 1.0e-3` | `M6.1` / `M6.2` |
| **MTP 开启 vs 关闭自洽性** | Excalibur `temperature=0` 下 `MTP=4` vs `MTP=off` | 贪心前缀一致率 **`≥ 99%`**（实测 `1280/1280 = 100%`）；1,000 步全拒回滚 `0` 脏位（`rn_rel_L2 = 0.000e+00`） | `M5.1` / `M10.4` |
| **贪心解码与困惑度（PPL）回归** | `llama-cli --temp 0` & `llama-perplexity` | 20 条测试集前 64 token 一致率 `≥ 95%`；PPL 相对偏差 `< 0.5%`（M10.4 实测 **`8.1552` vs `8.1921`, `-0.45%`**） | `M3.1` / `M7.1` / `M10.4` |
| **动态视觉与 GPU 采样/多模态 LCP 门禁** | `llama.cpp` CPU FP32 ViT / CPU 参考采样器 / 纯净回滚基线 | 视觉 `cos >= 0.9999`（实测 `0.999955–0.999965`）；GPU 采样/惩罚误差 `< 1e-5`（实测 `<= 5.96e-8`）；多模态 LCP 回滚误差 **`0.000e+00`** | `M8.1-Vision` / `M10.2`–`M10.4` |

---

## 4. 第三层：现网任务无损与硬件稳定性铁律（M10.4 全量 PASS 封箱基线）

生产版本（`M7.1 → M10.4`）已在不修改测试脚本判分逻辑的前提下，全量通过以下生产级验收套件并满足全部硬件水位红线：

1. **确定性多负载回归套件**：
   - 脚本：`python3 $BENCH_DIR/qwen4_tune_r2/qwen4_ab_r2.py excalibur_check`
   - M10.4 实测：**20/20 PASS** + 跨重启 RDNA3 GL2/MALL 一致性 **`90/90` 零分叉**；冷 Prefill `4K/12K/32K = 3,470 / 4,031 / 4,071 tok/s`，`CachedTTFT4 = 0.11 s`，暖态 Decode **`99.4–114 tok/s`**。
2. **超长上下文抗稀释与多轮缓存复用压测**：
   - 脚本：`python3 $BENCH_DIR/stress_dilution_cache.py`
   - M10.4 实测：**170K 双轮 + 290K 三轮 5/5 PASS**（`strict=True`、`ALL_3_FACTS=True`、`eg=0`；`170K = 3,931 tok/s`，`290K = 3,813 tok/s` / Decode `78–81 tok/s`）；180K NVMe 停机水合重启 **`TTFT = 0.73 s`**（SHA-256 100% 比特一致）。
3. **多模态长会话与 `M8.1-Vision` 生产验收**：
   - 视觉编码 `35–42 ms`（`3,367==3,367` 零永久槽损），HTTP `29/29`（PNG/JPEG/WebP + 13 项安全边界）全过；多模态 18K 冷 Prefill **`3,532 tok/s`**、图后宏批 **`3,615–4,161 tok/s`**、部分 LCP 复用 **`18K+ / >32K 99.92%`**、多模态 GPU MTP **`80.1–89.6 tok/s`**。
4. **五大硬件稳定性与工具链纯净度死线（M10.4 全量实测达标）**：
   - **ROCm 10.2 动态库硬隔离（零 7.1 串库）**：`ldd` 检查 **100% 解析至 `/opt/rocm/core-10.2/lib/`**，零 ROCm 7.1 串库。
   - **零寄存器溢出**：全部 **`354/354`** `gfx1101` 内核经 AMD Clang 24 `-Rpass-analysis=kernel-resource-usage` 与 ELF 扫描确认 **`ScratchSize == 0 & Spill == 0`**。
   - **零 GTT 显存溢出**：`/sys/class/drm/card1/device/mem_info_gtt_used` 全程严格 **`< 64 MiB`**（M10.4 实测峰值 **`41.33 MiB`**，常驻 **`33.32 MiB`**）。
   - **零 Swap 恶化**：进程 `/proc/<pid>/status` 中 **`VmSwap == 0 kB`**。
   - **零内存/显存泄漏**：连续 100 轮长短会话压测 `100/100 OK`，稳态 VRAM 漂移 **`+0.02 MiB <= 1.0 MiB`**，启动 RSS `3.37 GiB` / 峰值 `5.21 GiB`。
