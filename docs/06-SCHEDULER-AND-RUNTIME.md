# 06 — 零同步异构调度器、MTP 状态机与线上服务集成规范

> 调度器的唯一使命：**把 GPU 显存计算、CPU 巨页专家池与 PCIe 4.0 x16 DMA 三条硬件流水线严丝合缝地叠在一起，把 40 层跨设备交接开销压到微秒级**。

---

## 1. 零同步 GPU↔CPU 门铃交接协议（Zero-Sync Cacheline Doorbell）

传统混合引擎每层调用 `hipMemcpyAsync` + `hipEventSynchronize` + `pthread_cond_signal`，单次往返开销高达 `25–60 µs`，40 层累计 `1–2.4 ms/step`。
Excalibur 利用 `iommu=pt` 锁页内存与 **16 GiB 全量 ReBAR**，实现**整步（40 层）仅 1 次 GPU 侧启动、全程零驱动同步 API** 的门铃握手：

### 1.1 共享控制区数据结构（64 字节缓存行严格隔离防伪共享）

```cpp
struct alignas(64) LayerDoorbell {
    // Cacheline 0: GPU 写 -> CPU 0 读 (hipHostMallocNonCoherent | hipHostMallocMapped)
    std::atomic<uint64_t> gpu_ready_seq; // 单调递增步序号 (step_id * 64 + layer_id + 1)
    uint16_t n_tokens;                   // T in [1..5]
    uint16_t n_miss_unique;              // 本层去重后的 CPU 未命中专家数 (0..40)
    uint16_t miss_expert_ids[40];        // 未命中专家 ID (0..255)
    float    miss_weights[5][8];         // 每个 token 在未命中专家上的归一化路由权重 (放紧邻行)
};

struct alignas(64) CpuReplyBox {
    // Cacheline K: CPU 0 写 -> GPU 轮询核读 (经 M0.2 对比选最快路径: ReBAR 设备指针直写 vs Mapped Pinned)
    float    cpu_moe_out[5][2048];       // CPU 累加完毕的未命中专家输出 (T<=5 时仅 8..40 KiB)
    std::atomic<uint64_t> cpu_done_seq;  // release 写入: 通知 GPU 数据已全部落定
};
```

### 1.2 单层重叠执行时序（GPU 与 CPU 零空闲并行）

```mermaid
sequenceDiagram
    participant GPU as GPU Compute Stream (gfx1101)
    participant C0 as CPU 0 (5.3GHz 主控 · umwait)
    participant Pool as CPU Workers (5P+8E · AVX-VNNI)

    Note over GPU,C0: 若 layer == 0: C0 同时异步查 shard2 PLE 16 行 (2,176 B) 写入 blk.1 ReBAR 槽
    GPU->>GPU: 1. k_hc_mix + (GDN 或 QSA) + k_hc_combine + k_hc_ffn_mix
    GPU->>GPU: 2. k_moe_route_part: 选 Top-8, 写 cur_q8[T,2048] + gpu_ready_seq 到锁页门铃
    par 完全并行执行 (0 驱动介入)
        GPU->>GPU: 3a. 共享专家 SwiGLU + 全部 VRAM 命中专家 k_gemv_q8s_w32
        C0->>Pool: 3b. umwait 秒醒 (<1.5 µs), 置原子 Tile 计数器启动 13 核 VNNI
        Pool->>C0: 算完未命中专家并归约 cpu_moe_out
        C0->>GPU: 写 cpu_moe_out (MOVDIR64B/AVX2 直写 ReBAR) + _mm_sfence() + cpu_done_seq
    end
    GPU->>GPU: 4. k_moe_merge_hc_combine: 设备端轻轮询 cpu_done_seq (若 n_miss==0 直接跳过!), 合并写回 res_hc -> 进下一层
```

- **全命中快速短路（Fast-Path Bypass）**：当某层 `n_miss_unique == 0`（8 个专家全在显存热池中）时，`k_moe_route_part` 仍写 `gpu_ready_seq` 让 `CPU 0` 滑过该层，但 GPU 端的 `k_moe_merge_hc_combine` **根本不等待 `cpu_done_seq`**，零停顿直奔下一层！
- **HIP Graph 分段/整图捕获（ROCm 10.2 + `libhipcxx` 系统域原子）**：设备端轻量轮询核统一采用 ROCm 10.2 `<hip/atomic>` 标准原语 `hip::atomic_ref<uint32_t, hip::thread_scope_system>::load(hip::std::memory_order_acquire)` + `__builtin_amdgcn_s_sleep(2)`（或 `__hip_atomic_load`）。借助 ROCm 10.2 `amdrocm-runtime10.2` 增强的 Graph Launch 稳定性，在 `gfx1101` 上实测验证无死锁后，可将 **整整 40 层主干（针对每个固定验证宽度 $T \in \{1, 2, 3, 4, 5\}$ 各捕获 1 张图）捕获为单张 HIP Graph**！一旦单图捕获生效，每步 40 层数百次 Kernel Launch 的驱动提交开销瞬间归零（同时保留「按层切分 40 段小 Graph」作为稳妥回退方案，在 `M4.1` 用 `rocprofv3` 实测核间空隙择优）。

---

## 2. Prefill 双缓冲 PCIe 流式调度（$T \le 16384$）

在 Prefill 大块输入（如 `T = 8192` 或 `16384`）时，每层 256 个专家几乎都会被不同 token 命中，此时把非常驻专家经 PCIe 4.0 x16 批量流式搬进 GPU 跑 `iu8 WMMA` 矩阵核（148 TOPS）远快于让 CPU 做大矩阵乘：
- **两条独立硬件队列**：`stream_compute`（计算流） + `stream_sdma`（异步 H2D DMA 流，配 2 个 `96 MiB` 乒乓显存暂存区；若某层未驻留显存的非空专家总大小 `> 96 MiB`，自动按 `30` 个专家一批分 5–6 次乒乓流转，全部与计算重叠）：
  1. `stream_compute` 跑第 `l` 层的 `HC + GDN/QSA + HC_FFN + Router + 显存常驻专家 WMMA` 期间，`stream_sdma` 从 2 MiB 巨页池并行 DMA 搬入非常驻被激活专家。
  2. 仅通过轻量级 `hipEventRecord` / `hipStreamWaitEvent` 在双缓冲批次间同步（Prefill 每层耗时达 `100+ ms`，微秒级 Event 同步开销占比 `< 0.05%`）。

---

## 3. MTP (`blk.40`) 多步自链草稿、验证与无损回滚状态机

严格复刻 `docs/03-FORWARD-PASS-MATH.md` §2g–2h 的 `llama.cpp` 原生无损状态机（默认草稿步数 $S = 3$，验证批次宽度 $K = S + 1 = 4$）：

1. **草稿阶段（Drafting $i = 0 \dots S-1$，运行 `blk.40` 单层图）**：
   - **第 $i = 0$ 步（顺带刷新上一轮已接受 token 的真实 $h^{\text{tgt}}$ KV）**：将上一轮延迟刷新的 $a_{\text{prev}}$ 个已接受三元组 `output=false` 与当前锚点 `(x_{t+1}, pos=t+1, h_t^tgt)` (`output=true`) 合并为一个微型 batch ($T_{\text{dft}} \le 4$) 送入 `blk.40`：`output=false` 的行仅写入 `blk.40` 的精确 KV/Indexer 并在进 MoE 前直接裁剪掉（**省掉 100% 追赶行的 MoE 开销**！），仅对最后一行跑 `blk.40` MoE + `nextn.hc_head_*` + 共享 `output.weight` 采样出 $\hat{x}_{t+2}$ 并导出自链状态 $h_{t+1}^{\text{mtp}} \in \mathbb{R}^{8192}$。
   - **第 $i = 1 \dots S-1$ 步**：单 token 运行 `blk.40` 喂入 `(\hat{x}_{t+1+i}, t+1+i, h_{t+i}^mtp)`，依次产出 $\hat{x}_{t+3}, \dots, \hat{x}_{t+1+S}$。
2. **主干单次并行验证（Target Verify，宽度 $K = S + 1 = 4$）**：
   - 40 层主干单次前向处理 `[x_{t+1}, \hat{x}_{t+2}, \dots, \hat{x}_{t+1+S}]`，产出 $S+1$ 组真实全词表 Logits 与真实 4 流隐藏态 $h_{t+1}^{\text{tgt}} \dots h_{t+1+S}^{\text{tgt}}$。
   - 贪心（`temp=0`）或精确拒绝采样（Rejection Sampling，`temp>0` 保持严格目标分布无偏！）判定接受前 $a \in [0, S]$ 个草稿 token，并从第 $a$ 个位置的目标分布直接采样出奖励 token $x_{t+2+a}$（单步总产出 **$1 + a \in [1..4]$ 个真实 token**）。
3. **微秒级无损回滚（当拒绝数 $R = S - a > 0$ 时）**：
   - **10 层主干 QSA KV + 索引器**：仅将序列长度游标 `kv_len` 回退 $R$（`O(1)` 零拷贝）；若最后 1 个 4-token 池化块跨越截断边界，清除其 `pooled_valid` 标记即可。
   - **30 层 GDN + `blk.1` PLE 卷积历史**：将卷积槽读取索引指向 `rs_idx = R`（该槽在验证步末尾已保存倒数第 $R$ 个位置的精确 3/9 token 窗口）。
   - **30 层 GDN 矩阵状态 $S$ (`60 MiB`)**：采用 **`gdn_replay` 延迟提交模式**，仅执行整数减法 `replay_n -= R`！下一轮主干进入 `k_gdn_step_32h` 时，先把 `stash` 中幸存的 $1+a$ 个已确认 `(k, v, g, beta)` 提交更新到 `S_committed`，再推进新窗口——**每步省下 `300 MiB` 显存占用与 `300 MiB` HBM 写流量**。
   - **`blk.40` 草稿层 KV**：回退到 $t+1$ 并把本轮已确认的 `(tok, pos, h^tgt)` 压入下一轮 `i=0` 待刷新队列。

---

## 4. 会话前缀缓存与现网无缝接入 (`:18080` + `llm-switch`)

1. **会话前缀缓存（Prefix & Recurrent Checkpoint Cache）**：
   - 难点：混合架构不仅要缓存 10 层 QSA KV，**还必须绑定对应位置的 30 层 GDN 状态（`63.1 MiB`/检查点）**，否则前缀命中也无法从中间续算循环层！
   - 方案：在主存维护一个环形检查点池（96 GB 下默认 **8 个检查点 × `63.1 MiB` ≈ `505 MiB`**，128 GB 下扩至 64 个检查点），自动在 System Prompt 结尾、每条用户/助手轮次结尾及每 `8,192` token 边界打快照。多轮对话续聊（包括客户端剥离 `<think>...</think>` 后的历史重发）直接定位最长公共前缀检查点，只重算几十到几百个增量 token，实现 **次轮 TTFT `< 120–500 ms`**。
2. **线上服务接口与 `llm-switch` 热切兼容**：
   - 守护进程 `xcal-server` 监听 **`127.0.0.1:18080`**，原生实现与现网 `ai_gateway.py` 100% 兼容的端点：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（流式 SSE & 非流式，内置 `qwen4` Tiktoken 分词、Jinja 子集渲染 `<think>` / `reasoning_effort`、`<tool_call>` 解析，以及 `timings` 吞吐字段方便 `qwen4_ab_r2.py` 和 `stress_dilution_cache.py` 直接读取！）。
   - 新增 `~/.config/systemd/user/excalibur-qwen4-512k.service` 与 `~/.config/llm-profiles/excalibur.conf`（`HUGEPAGES=16500`），让你随时用 `llm-switch excalibur` 与 `llm-switch qwen4`（Strata）一键秒级 A/B 切换或回滚，**现网外网隧道、API Key 鉴权与 WeMM Embedding 零改动**。
