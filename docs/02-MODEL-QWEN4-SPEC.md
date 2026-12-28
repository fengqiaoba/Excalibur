# 02 — `Qwen4-35B-A3B` (`UD-Q8_K_XL`) 权威模型与张量规格书

> 本文档所有字节数、张量形状、元数据键值与量化块结构均由脚本直接从 `$MODEL_DIR/UD-Q8_K_XL/` 原始 GGUF 分片精确提取，并与 upstream `llama.cpp`（`$LLAMA_CPP_DIR` `qwen4exp.cpp` / `llama-model-loader.cpp`） 逐项交叉核验，**零估算、零猜测**。

---

## 1. 核心工程发现（彻底简化 Excalibur 内核矩阵）

1. **全模型零 K-Quant、零 I-Quant**：
   - 尽管文件名叫 `UD-Q8_K_XL`，其 `general.file_type = 7` (`MOSTLY_Q8_0`)。横跨 `shard1` + `shard2` 共 **912 个张量（`58.0024 GiB` 净载荷）**，**仅存在 4 种基础数据类型**：
     - **`Q8_0`**（`235` 个张量，`57,256,374,272` B = **`91.93%`**）
     - **`BF16`**（`341` 个张量，`4,930,011,136` B = **`7.92%`**）
     - **`F32`**（`335` 个张量，`93,199,872` B = **`0.15%`**）
     - **`F16`**（**仅 1 个张量**：`blk.1.ple_conv1d.weight`，`[4, 8192]`，`65,536` B，可在离线打包时无损转为 `F32`）
   - 40 层主干不存在任何跨层混合量化差异。Excalibur **无需编写繁杂的 `Q4_K`/`Q6_K`/`IQ*` 解码器**，即可把全部精力集中打磨极致的 **`Q8_0` + `BF16`** 内核。
2. **标准上游双分片直读（抛弃旧版参考运行时拆包中间态）**：
   - **唯一输入源**：`Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`（`shard1`，`37.747 GiB`，含 `blk.0..39` 主干 + `blk.40` 原生同源 MTP + 全局头） + `...-00002-of-00002.gguf`（`shard2`，`20.266 GiB`，仅含 `per_layer_token_embd.weight`）。
   - **重要避坑**：外部独立导出的 `mtp-bf16/mtp-q8_0.gguf` 来自不同微调基线的原版 BF16 权重，与主干分布存在细微偏差；而 **`shard1` 内置的 `blk.40.*` 与主干权重完全同源**，且 `llama.cpp` 直接加载 `shard1` 的 `blk.40`。因此 Excalibur 打包器直接提取 `shard1` 的 `blk.40`（支持保持 `BF16` 专家或离线按 `ggml` 标准无损量化为 `Q8_0` 以省 720 MiB）。
3. **100% 规整的路由专家与极小的稠密主干**：
   - 40 层主干 × 256 专家全部为 `Q8_0`：单个专家 `(gate + up + down)` 精确等于 **`3,342,336` B (`3.1875 MiB`)**；单层 256 专家 `816.00 MiB`；全主干 `10,240` 个专家共 **`34,225,520,640` B (`31.8750 GiB`)**，完美塞入本机预留的 `32.23 GiB` 静态 2 MiB 巨页池。
   - 全部稠密主干 + `output.weight` + `blk.40` 稠密部分仅占 **`~3.82–4.36 GiB` 显存**（不足 16 GiB 显存的 27%），在 Tier-512K 生产默认 `--kv int8` 下含 `MtpDrafter` 仍自动常驻 **`3,274` 个显存热专家槽**（`test_vision_parity` `3,367 == 3,367` 零永久槽损）。
4. **原生 QSA（Qwen Sparse Attention）天然化解 512K 显存墙**：
   - 模型架构本身只有 **10 层全注意力**（`3, 7, ..., 39`，其余 30 层为 $O(1)$ 状态 Gated DeltaNet），且全注意力层**原生内置 4-token 池化 Lightning Indexer（`top_k = 2048`）**——这是模型训练期固化的精确架构（`qwen4exp.cpp` 原生逻辑），而非引擎有损近似！512K 上下文下 11 层池化 Indexer Key 总计仅 ~369 MiB，可全驻显存高速选出 `top_k = 2048` 精确位置。

---

## 2. 架构超参数总表 (`general.architecture = "qwen4exp"`)

| GGUF 元数据键 | 值 | 架构语义 |
|---|---|---|
| `qwen4exp.block_count` / `nextn_predict_layers` | `41` / `1` | `0..39` 为 40 层主干；`40` (`blk.40`) 为 NextN / MTP 草稿层 |
| `qwen4exp.context_length` | `1048576` | 原生 1M 上下文上限（现网目标支持到 512K = `524,288`） |
| `qwen4exp.embedding_length` | `2048` | 单流隐藏维 $D = 2048$ |
| `qwen4exp.hyper_connection.{count,low_rank}` | `4` / `256` | **4 路并行残差流**（总残差宽 `4 × 2048 = 8192`），低秩瓶颈 `256` 取代传统 Pre-Norm 与 `output_norm` |
| `qwen4exp.expert_count` / `expert_used_count` | `256` / `8` | 每层 256 个路由专家，Softmax 选 **Top-8** 并对选中 8 项重归一化（`norm_w = true`） |
| `qwen4exp.expert_{feed_forward,shared_feed_forward}_length` | `512` / `512` | 每个路由专家与 1 个 Sigmoid 门控共享专家均为 SwiGLU `2048 -> 512 -> 2048` |
| `qwen4exp.full_attention_interval` | `4` | `[GDN, GDN, GDN, QSA] × 10`：层 `3,7,11,15,19,23,27,31,35,39`（及 `blk.40`）为 QSA 全注意力，其余 30 层为 GDN 循环层 |
| `qwen4exp.attention.{head_count,head_count_kv,key_length,value_length}` | `16` / `2` / `256` / `256` | 8:1 GQA（Q 宽 `4096`，KV 宽 `512`）；`attn_q` 输出 `8192` 为按头交错的 `[Q_h(256) \| Gate_h(256)]` |
| `qwen4exp.attention.indexer.{head_count,key_length,top_k}` + `compress_ratios` | `4` / `128` / `2048` + `kpool=4` | QSA 4-token 均值池化索引器：4 个 Q 头 × 1 个共享 K 头（128 维），超过 2048 可见位置时选 Top-512 池（2048 tokens + 尾部散点） |
| `qwen4exp.rope.{dimension_count,dimension_sections,freq_base}` | `64` / `[11,11,10,0]` / `1e7` | Partial IMRoPE：仅旋转每头前 **64 维**（纯文本下 3 段共享同一位置 ID $p$），$\theta = 10^7$ |
| `qwen4exp.ssm.{conv_kernel,state_size,group_count,time_step_rank,inner_size}` | `4` / `128` / `16` / `32` / `4096` | GDN：深度因果卷积 $K=4$（8192 通道），16 个 QK 头 × 128，32 个 V 头 × 128（状态每头 $128 \times 128$），**Sigmoid** 门控 RMSNorm |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `1e-6` | 全局 RMSNorm $\epsilon = 10^{-6}$（注：Gemma 风格 `(1+w)` 已在 GGUF 转换期预折叠进权重，运行时直接乘 $\gamma$） |
| `qwen4exp.ple.*` | `layers=[1]`, `ngram=3`, `heads=8×2` | **仅 `blk.1`** 注入 PLE：`shard2` 含 16 张质数模哈希表（`160,003,584` 行 × `128` 维 `Q8_0`），每 token 仅异步随机读取 `16 × 136 = 2,176` B |
| `tokenizer.ggml.*` | `n_vocab=248320`, `pre="qwen4"` | GPT2 Byte-BPE + Qwen3.5 正则 + `ignore_merges=true`；生成停止 `eos=248046` (`<\|im_end\|>`)，PLE 截断 `ple.eos=248044` (`<\|endoftext\|>`) |

---

## 3. 各层与全局张量完整清单（GGML 维度顺序 `[ne0, ne1, ...]`，`ne0` 连续）

### 3.1 `shard1` 中的 4 组行拼接张量（零拷贝切片规则）

上游 `shard1` 将 4 对同输入维的权重沿输出行 `ne1` 合并存放；`llama-model-loader.cpp:778-835` 加载时按行偏移零拷贝切开（Excalibur 既可融合一次算完，也可按切片视图访问）：
1. `blk.N.hc_attn_down_inject.weight` (`Q8_0`, `[8192, 260]`, `2,263,040` B, `N=0..39`；`blk.40` 为 `BF16` `4,259,840` B) → `hc_attn_down` `[8192, 256]` + `hc_attn_inject` `[8192, 4]`
2. `blk.N.hc_ffn_down_inject.weight` (同上) → `hc_ffn_down` `[8192, 256]` + `hc_ffn_inject` `[8192, 4]`
3. `blk.N.attn_qkv_gate.weight` (`BF16`, `[2048, 12288]`, `50,331,648` B, 30 个 GDN 层) → `attn_qkv` `[2048, 8192]` (`Q:2048|K:2048|V:4096`) + `attn_gate` `[2048, 4096]` (`z`)
4. `blk.N.ssm_beta_alpha.weight` (`Q8_0`, `[2048, 64]`, `139,264` B, 30 个 GDN 层) → `ssm_beta` `[2048, 32]` + `ssm_alpha` `[2048, 32]`

### 3.2 四类层与全局张量表

| 所属模块 | 张量名模板 | 形状 `[ne0, ne1, ...]` | 类型 | 精确字节数 | 说明 |
|---|---|---|---:|---:|---|
| **公用 HC + MoE（全部 `blk.0..39`）** | `blk.N.hc_{attn,ffn}_norm.weight` (×2) | `[8192]` (`[2048,4]`) | `F32` | `2 × 32,768` | 4 流分组 RMSNorm $\gamma$ |
| | `blk.N.hc_{attn,ffn}_down_inject.weight` (×2) | `[8192, 260]` | `Q8_0` | `2 × 2,263,040` | 低秩降维 `256` + 流写回门控 `4` |
| | `blk.N.hc_{attn,ffn}_up.weight` (×2) | `[256, 8192]` | `BF16` | `2 × 4,194,304` | 低秩升维 `256 -> 8192` |
| | `blk.N.ffn_gate_inp.weight` | `[2048, 256]` | `F32`* | `2,097,152` | 路由权重（*实际有效位为精确 `BF16`，可按 `BF16` 1 MiB 存储） |
| | `blk.N.ffn_gate_inp_shexp.weight` | `[2048]` (`blk.40` 为 `[2048,1]`) | `F32` | `8,192` | 共享专家标量 Sigmoid 门控向量 |
| | `blk.N.ffn_{gate,up,down}_shexp.weight` (×3) | `[2048,512]`×2, `[512,2048]` | `BF16` | `3 × 2,097,152` | 常驻显存的共享 SwiGLU 专家 |
| | `blk.N.ffn_{gate,up,down}_exps.weight` (×3) | `[2048,512,256]`×2, `[512,2048,256]` | **`Q8_0`** | `3 × 285,212,672` | 256 个路由专家：**单专家 `3,342,336` B (`3.1875 MiB`)**，单层 `816.00 MiB` |
| **GDN 循环子层（30 层：`0..2, 4..6, ..., 36..38`）** | `blk.N.attn_qkv_gate.weight` | `[2048, 12288]` | `BF16` | `50,331,648` | `QKV(8192)` + Sigmoid 输出门 `z(4096)` |
| | `blk.N.ssm_beta_alpha.weight` | `[2048, 64]` | `Q8_0` | `139,264` | 32 头写入率 $\beta$ + 衰减输入 $\alpha$ |
| | `blk.N.ssm_conv1d.weight` | `[4, 8192]` | `F32` | `131,072` | 深度因果 1D 卷积核 $K=4$ |
| | `blk.N.ssm_dt.bias` / `blk.N.ssm_a` | `[32]` / `[32]` | `F32` | `128` + `128` | $\Delta t$ 偏置与 $-\exp(A_{\log})$ |
| | `blk.N.ssm_norm.weight` | `[128]` | `F32` | `512` | 每 V 头 RMSNorm（接 `sigmoid(z)`） |
| | `blk.N.ssm_out.weight` | `[4096, 2048]` | `BF16` | `16,777,216` | 循环子层输出投影 |
| **`blk.1` 独有 PLE 注入（+6 张量）** | `blk.1.ple_{key,value}.weight` | `[2048, 8192]`, `[2048, 2048]` | `BF16` | `33,554,432` + `8,388,608` | 16 头拼接 PLE 向量投影 |
| | `blk.1.ple_norm_{key,query,conv}.weight` (×3) | `[8192]` | `F32` | `3 × 32,768` | 4 流分组 RMSNorm |
| | `blk.1.ple_conv1d.weight` | `[4, 8192]` | **`F16`** | `65,536` | 膨胀深度因果卷积 $K=4, D=3$（唯一 `F16` 张量） |
| **QSA 全注意力子层（10 层：`3,7,...,39`）** | `blk.N.attn_q.weight` | `[2048, 8192]` | `BF16` | `33,554,432` | 16 头交错 `[Q_h(256) \| Gate_h(256)]` |
| | `blk.N.attn_{k,v}.weight` (×2) | `[2048, 512]` | `BF16` | `2 × 2,097,152` | 2 个 KV 头 × 256 维 |
| | `blk.N.attn_output.weight` | `[4096, 2048]` | `BF16` | `16,777,216` | GQA 输出投影 |
| | `blk.N.attn_{q,k}_norm.weight` (×2) | `[256]` | `F32` | `2 × 1,024` | Q / K 头内 RMSNorm |
| | `blk.N.indexer.{q,k}_proj.weight` | `[2048, 512]`, `[2048, 128]` | `BF16` | `2,097,152` + `524,288` | QSA 索引器 4Q 头与 1K 头投影 |
| | `blk.N.indexer.{q,k}_norm.weight` (×2) | `[128]` | `F32` | `2 × 512` | QSA 索引器 RMSNorm |
| **全局头与词表（6 张量）** | `token_embd.weight` | `[2048, 248320]` | `Q8_0` | `540,344,320` | 主词表（`2,176` B/行，可放主存按 ID 查表） |
| | `output_hc_{norm,down,up}.weight` | `[8192]`, `[8192,256]`, `[256,8192]` | `F32`/`Q8_0`/`Q8_0` | `32,768` + `2 × 2,228,224` | 终态 4 流合并器（**注意：`output_hc_up` 为 `Q8_0`**，无 `output_norm`） |
| | `output.weight` | `[2048, 248320]` | `Q8_0` | `540,344,320` | 独立 LM Head（与 MTP 共用） |
| | `per_layer_token_embd.weight` (`shard2`) | `[128, 160003584]` | `Q8_0` | `21,760,487,424` | **20.266 GiB** 主存 PLE N-gram 表（`136` B/行） |
| **MTP 草稿层（`blk.40`，30 张量）** | `blk.40.nextn.{enorm,hnorm,eh_proj}` | `[2048]`, `[8192]`, `[4096,2048]` | `F32`/`F32`/`BF16` | `8,192`+`32,768`+`16,777,216` | 融合 $e_{t+1}$ 与主干 `blk.39` 后的 4 流 $H_t$ |
| | `blk.40.nextn.hc_head_{norm,down,up}` | `[8192]`, `[8192,256]`, `[256,8192]` | `F32`/`BF16`/`BF16` | `32,768` + `2 × 4,194,304` | MTP 专属终态 4 流合并器（接主干 `output.weight`） |
| | `blk.40.{hc_*,attn_*,indexer.*,ffn_*_shexp}` | *(同 QSA 层)* | `BF16` / `F32` | `82,521,088` | 注意 `blk.40.hc_*_down_inject` 为 `BF16`；`ffn_gate_inp_shexp` 为 `[2048,1]` |
| | `blk.40.ffn_{gate,up,down}_exps.weight` (×3) | `[2048,512,256]`×2, `[512,2048,256]` | **`BF16`** | `3 × 536,870,912` | `1,536.00 MiB`（打包时可选无损量化为 `Q8_0` `816.00 MiB`，放主存或热缓存） |

---

## 4. 全模型字节预算总表 (`58.0024 GiB` 净载荷)

| 资产大类 | 张量数 | `Q8_0` (B) | `BF16` (B) | `F32`+`F16` (B) | 合计 (MiB / GiB) | 默认驻留层级 |
|---|---:|---:|---:|---:|---:|---|
| 主干稠密权重（30 GDN + 10 QSA + HC + 共享专家 + 路由 + `blk.1` PLE 投影 + `output_hc` + `output`） | `760` | `730,021,888` | `3,213,885,440` | `91,017,728` | **`3,848.00 MiB` (`3.7578 GiB`)** | **100% 常驻 GPU VRAM**（路由转 `BF16` 后再减 `40.00 MiB`） |
| 主词表 `token_embd.weight` | `1` | `540,344,320` | `0` | `0` | **`515.31 MiB` (`0.5032 GiB`)** | **主存锁页查表**（每 token 仅 2,176 B，省出 0.5 GiB 显存多放 161 个热专家） |
| MTP `blk.40` 稠密权重 | `27` | `0` | `105,512,960` | `2,247,680` | **`102.77 MiB` (`0.1004 GiB`)** | **100% 常驻 GPU VRAM** |
| 主干路由专家（`40 × 256`） | `120` | `34,225,520,640` | `0` | `0` | **`32,640.00 MiB` (`31.8750 GiB`)** | **全量常驻 2 MiB 静态巨页 RAM** + **Tier-512K 生产 `3,274` 热槽镜像驻留 VRAM** |
| MTP `blk.40` 路由专家（`1 × 256`） | `3` | `0` (`Q8_0` 打包 `855.6M`) | `1,610,612,736` | `0` | **`1,536.00 MiB`**（或 `Q8_0` **`816.00 MiB`**） | 主存 THP + `56` 热门 BF16 槽常驻 VRAM |
| `shard2` PLE N-gram 哈希表 | `1` | `21,760,487,424` | `0` | `0` | **`20,752.42 MiB` (`20.2660 GiB`)** | **主存 `mmap` + M10.2 启动后低优先级异步预热 100% 驻留 Page Cache (`0 majflt/s`)**，在 `blk.0` 期间异步查 `2,176` B |
| **合计 (`shard1 + shard2`)** | **`912`** | **`57,256,374,272`** | **`4,930,011,136`** | **`93,265,408`** | **`59,394.50 MiB` (`58.0024 GiB`)** | 96 GB DDR4-3200（`94.12 GiB` OS 可见）绰绰有余 |

*(注：多模态视觉 `mmproj-BF16.gguf` 另占 `334` 个张量 = `860.98 MiB` [`BF16` + `F32`]，**已在 `M8.1-Vision` 与 `M10.4` 完整落地**——权重常驻宿主 2 MiB THP 内存、编码时瞬态借槽 `25` 槽乒乓搬运，单图 `35–42 ms`，**`0` 永久热专家槽损失**。)*

---

## 5. 原始 GGUF 数据块 C 布局与 `Q8_0` 34 字节非对齐陷阱

```c
#include <stdint.h>

typedef float    xcal_fp32_t; // GGML_TYPE_F32  (0): 4 B
typedef uint16_t xcal_fp16_t; // GGML_TYPE_F16  (1): 2 B (IEEE 754 binary16)
typedef uint16_t xcal_bf16_t; // GGML_TYPE_BF16 (30): 2 B (f32_bits = ((uint32_t)bf16) << 16)

// GGML_TYPE_Q8_0 (8): 每 32 个元素打包为 34 字节
#define QK8_0 32
typedef struct __attribute__((packed)) {
    xcal_fp16_t d;         // 2 B: FP16 缩放因子
    int8_t      qs[QK8_0]; // 32 B: 有符号 8-bit 整数 [-127, 127]
} ggml_block_q8_0;         // sizeof == 34 B (34 % 4 == 2, 非 4/16/32 字节对齐！)
```

> [!WARNING]
> **`block_q8_0` 的 34 字节非对齐陷阱（Excalibur `.xcal` 打包器的首要立功点）**：
> 在原始 GGUF 中，连续 `block_q8_0` 的偏移为 `0, 34, 68, 102...`：奇数块的 `qs[32]` 起始地址仅 2 字节对齐（非 4 字节、非 32 字节对齐），迫使直接运行 GGUF 的引擎在 GPU 上无法使用对齐的 128-bit `global_load_dwordx4`，在 CPU 上频繁跨 64 B 缓存行做非对齐 `_mm256_loadu_si256`。
> 在 `docs/04-WEIGHT-FORMAT-AND-MEMORY.md` 中，Excalibur 的离线打包器 `xcal-pack` 将把 `int8_t qs` 数组与 `fp16 d` 缩放数组**无损分离（De-interleave）并按 64/128 字节对齐重排**：数值与原始 GGUF **100% 逐位等价**，同时让 CPU `AVX-VNNI` 与 GPU `Wave32` / `iu8 WMMA` 全程满跑对齐向量指令。
