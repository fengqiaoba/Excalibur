# 07 — 正确性对齐、无损验证与稳定性门禁规范 (`llama.cpp` 真值对拍)

> [!IMPORTANT]
> **最高准则**：用户已明确指定 **「新引擎和 `llama.cpp` 一致就行了」**。
> 因此，本机未经修改的 **`/data/Avalon-latest`**（commit `2d0c982a46b9`，含完整 `src/models/qwen4exp.cpp`）是 Excalibur 唯一的数学与数值真值源（Reference Oracle）。**不向 Strata 的任何有损捷径或黑盒行为对齐**。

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
- **精确注意力与精确循环态**：在精确上下文档位（`≤ 128K` 默认档及 `128 GB` 扩容后的更高档位）下，10 层全注意力执行 100% 精确 GQA，30 层循环层执行 100% 精确状态递推，不引入随机丢块。
- **MTP 严格等价**：多步草稿（Multi-Token Prediction）仅负责提出候选 token，主干 40 层一次并行验证；被拒草稿对应的 KV 位置与 **30 层循环层历史状态必须精确回滚到锚点快照**。

---

## 3. 第二层：算子级、逐层与输出分布数值对拍（Numerical Parity vs `llama.cpp`）

### 3.1 纯净真值导出环境搭建（`M0.3` 执行）

本机 `/data/Avalon-custom` 改过 4 个底层文件，而 **`/data/Avalon-latest` 是完全干净的源码树**（当前仅编了 `llama-server`）。在 `M0.3` 中，直接在 `/data/Avalon-latest` 增量编译纯净工具链（只读源码、不改任何一行代码）：

```bash
export PATH="$HOME/.local/bin:$PATH"
cmake --build /data/Avalon-latest/build --target llama-cli llama-eval-callback llama-perplexity -j20
```

利用自定义轻量导出钩子（基于 `llama_params.cb_eval` 回调或 `examples/eval-callback`），在固定种子与固定输入 token 序列下，将 `llama.cpp` 图执行过程中的关键张量落盘到 `/data/Excalibur/ref_dumps/`：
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
| **MTP 开启 vs 关闭自洽性** | Excalibur `temperature=0` 下 `MTP=3` vs `MTP=off` | 除极少数浮点边界平局外，贪心前缀一致率 **`≥ 99%`**；且被拒分支回滚后循环态逐字节无脏残留 | `M5.1` |
| **贪心解码与困惑度（PPL）回归** | `llama-cli --temp 0` & `llama-perplexity` | 20 条中英/代码/数学测试集前 64 token 一致率 **`≥ 95%`**；PPL 相对偏差 **`< 0.5%`** | `M3.1` / `M7.1` |

---

## 4. 第三层：现网任务无损与硬件稳定性铁律（Production & Stability Gates）

上线候选版本（`M7.1`）必须在不修改测试脚本判分逻辑的前提下，直接通过本机现有的两套生产级魔鬼验收套件，并满足全部硬件水位红线：

1. **确定性多负载回归套件**：
   - 脚本：`python3 /data/benchmarks/qwen4_tune_r2/qwen4_ab_r2.py excalibur_check`
   - 门禁：双轮冷+热 5 负载 **20 / 20 100% PASS**，同时记录 Prefill `PF4` / 4K / 12K / 32K `tok/s`、复用 `TTFT` 与冷/热 Decode `tok/s` 对比 Strata 二期 v3 基线。
2. **超长上下文抗稀释与多轮缓存复用压测**：
   - 脚本：`python3 /data/benchmarks/stress_dilution_cache.py`
   - 门禁：在目标精确上下文档位下，大海捞针（4 针）+ 2 干扰项排除 + 跨段精确算术 + Python 代码合成 + 严格 JSON 结构 **100% PASS**。
3. **五大硬件稳定性与工具链纯净度死线（任一违背即判定 FAIL）**：
   - **ROCm 10.2 动态库硬隔离（零 7.1 串库）**：所有构建产物 `ldd` 检查中 `libamdhip64.so`、`libhsa-runtime64.so`、`libhipblaslt.so` 必须 **100% 解析至 `/opt/rocm/core-10.2/lib/`**，严禁滑落到 `/usr/lib/x86_64-linux-gnu` 下的旧版 ROCm 7.1。
   - **零寄存器溢出**：所有热路径 HIP 内核经 AMD Clang 24 `-Rpass-analysis=kernel-resource-usage` 检查 **`ScratchSize == 0`**（并由 `rocprofv3` 复核硬件 SQ 计数器）。
   - **零 GTT 显存溢出**：运行全程监控 `/sys/class/drm/card1/device/mem_info_gtt_used`，必须稳定在 **`< 64 MiB`**（严禁触发 ROCm 静默将显存分配滑落到主机 GTT 导致速度暴跌 10 倍或 `shmem-rss` 暴涨 OOM）。
   - **零 Swap 恶化**：进程 `/proc/<pid>/status` 中 **`VmSwap == 0 kB`**。
   - **零内存/显存泄漏**：连续 100 轮长短会话交替与前缀缓存淘汰后，`mem_info_vram_used` 与进程 `VmRSS` 保持恒定水平线。
