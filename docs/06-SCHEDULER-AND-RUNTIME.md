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
    participant C0 as CPU 0 (5.3GHz 主控+协同 · _umwait(1) C0.1)
    participant Pool as CPU Workers (6P+8E 14 物理核 · AVX-VNNI)

    Note over GPU,C0: 若 layer == 0: 异步查 shard2 PLE (Page Cache 100% 预热, 0 majflt/s) 写入 blk.1
    GPU->>GPU: 1. k_hc_mix + (GDN 或 QSA) + k_hc_combine + k_hc_ffn_mix
    GPU->>GPU: 2. k_eng_moe_route_part_and_doorbell: Top-8 路由 + float4 写锁页门铃
    par 完全并行执行 (0 驱动介入)
        GPU->>GPU: 3a. 共享专家 SwiGLU + 全部 VRAM 命中专家 (3,274 槽)
        C0->>Pool: 3b. _umwait(1) 秒醒, 14 核 run_custom_with_caller 抢 Tile 算冷专家
        Pool->>C0: 算完未命中专家并归约 cpu_moe_out
        C0->>GPU: MOVDIR64B 直写 16 GiB ReBAR VRAM + _mm_sfence() + cpu_done_seq
    end
    GPU->>GPU: 4. k_moe_merge_hc_combine: 系统域原子轮询 (40-hop 0.225 ms; n_miss==0 跳过) -> 下一层
```

- **全命中快速短路（Fast-Path Bypass）**：当某层 `n_miss_unique == 0`（8 个专家全在显存热池中）时，GPU 端 **根本不等待 `cpu_done_seq`**，零停顿直奔下一层！
- **HIP Graph「一形状一张图」+ `LongCtxGraphSet` + RDNA3 一致性栅栏（M10.4 实装）**：
  - 针对实际验证宽度 **`T ∈ {1, 2, 3, 4, 5}`** 分别预捕获 1 张 40 层 Full-40L HIP Graph（单流严禁 Padding 废列）；`>32K` 超长文自动切换 **11 段预捕获 `LongCtxGraphSet`**（`170K/290K` 全程 `eg = 0` 零 Eager 退化）。
  - **`M10.4d` RDNA3 GL2/MALL 系统级一致性获取栅栏**：每次 SDMA 热槽更新或 Prefill 借槽回收后无条件执行 `ev_publish_` 跨流获取屏障，实现 **`90/90` 跨重启零分叉**。

---

## 2. Prefill 宏批/微块双缓冲 PCIe 流式调度 + 多模态分段宏批（`M10.4a`）

任意长输入在引擎内部采用 **`32K` 宏批 / `2048` 微块** 流式推进（工作区与 `PrefillBf16Context` 瞬态借槽，**`0 B` 常驻显存占用**），把非常驻专家经 PCIe 4.0 x16 双缓冲搬进 GPU 跑 `iu8 WMMA`（`73.5 TOPS` 峰值，`MoE PCIe` 等待占比仅 `3.10%`）；同时异步重叠 Layer-0 PLE 查找、GPU 端冷池去重（`32 KiB` D2H）与后台 Host KV 镜像：
- **小批零驱逐混合路径（`32 <= n_tokens <= 256`）**：走 `6P+8E` 14 核权重外层 `AVX-VNNI`（`Q22` 定点归约）与 GPU 热专家 100% 并发，**`0` 热专家槽驱逐**（大幅压降多轮续聊与 `170K/290K T2/T3` TTFT）。
- **`M10.4a` 标量 `rope_pos_delta` 宏批与多模态分段 Prefill**：图像前后文本段自动走满血 `PrefillPipeline` 宏批（18K 冷多模态 **`3,532 tok/s`**，图后纯文本宏批 **`3,615–4,161 tok/s`**），图像视觉段走紧凑多模态段，彻底消除多模态长会话退化至单步 Decode 的吞吐腰斩。

---

## 3. MTP (`blk.40`) 全场景无损自链草稿、GPU 拒绝采样与回滚状态机（M10.2–M10.4 完备形态）

严格复刻 `docs/03-FORWARD-PASS-MATH.md` §2g–2h 的原生无损状态机，已在 **M10.4** 升级为**自适应 `MTP=4`（`T_max = 5`）全场景无损管线**（覆盖纯文本、`temp > 0`、`presence/frequency/repeat penalty`、多轮续聊与多模态会话）：

1. **草稿阶段（自适应 $S \le 4$，65K 提案头 + 温度校准 `min-p` + 距离感知 N-gram）**：
   - **距离感知零显存 N-gram 后缀复用（`65536×4-way`）**：`<=8K` 需 `mlen>=4`，`>8K` 远端全历史需 `mlen>=7`，扩至 4 草稿需 `mlen>=6`；在 **`M10.2`** 中放开 `temperature > 0` 下的精确条件残差拒绝采样（数学 100% 无损）。
   - **多轮连续性修复（`M10.3` `flush_catchup_kv()`）**：在 Fast Path 1 续聊与检查点捕获前统一刷新 `blk.40` 待追赶 KV，彻底根治多轮续聊掉回 `run_decode_no_mtp` 问题；第 $i=0$ 步合批刷新上一轮已接受三元组并提前裁剪跳过追赶行 MoE。
   - **65K 升序高频提案头 + 步进自适应早停**：`step 0..2` 使用温度校准 `min_p = 0.55`（经 $K=4$ 尾竞争映射 $\tau_{\mathrm{eff}}(T)$），仅当 `min(p0,p1,p2) >= 0.90` 时发起 `step 3` 且要求 `p3 >= 0.85`。
2. **主干单次并行无损验证 + GPU Wave32 采样/惩罚（`T = 1 + S_act ∈ [1..5]`）**：
   - 40 层主干匹配对应宽度 $T$ 的预捕获 HIP Graph，使用完整 `248,320` 词表 `output.weight` 产出真实 Logits；
   - **`M10.2` / `M10.3` GPU Wave32 采样与惩罚核（`gpu_sampler.hip`）**：在 GPU 侧单 sync 原生完成 `presence / frequency / repeat penalty`、`temperature / min_p / top_k / top_p` 过滤、Leviathan 接受判定 $p(d)/q(d)$ 与精确残差重采样 $\mathrm{norm}(\max(0, p-q))$，仅回传 `64 B` 结果，将 `temp>0` 验证耗时 **`acc` 从 `9.4–10.6 ms` 降至 `0.1 ms`**（100× 提速），并完整打通 **`M10.4c` 多模态无损 GPU MTP（`80.1–89.6 tok/s`）**！
3. **微秒级无损回滚（当拒绝数 $R = S - a > 0$ 时）**：
   - **10 层 QSA KV + 索引器**：`O(1)` 游标回退（同步收窄 `host_kv_synced_len_`）；
   - **30 层 GDN + `blk.1` PLE 卷积历史**：指向对应 `rs_idx` 精确窗口；
   - **30 层 GDN 矩阵状态 $S$ (`60 MiB`)**：`gdn_replay` 延迟提交仅整数减法 `replay_n -= R`（1,000 步全拒 `0` 比特残留 `rn_rel_L2 = 0.000e+00`）；
   - **`blk.40` 草稿层 KV**：回退至 $t+1$ 并将已确认 `(tok, pos, h^tgt)` 压入下一轮待刷新队列。

---

## 4. 会话前缀缓存、多模态 LCP 回滚与生产服务集成 (`:18080` + `systemd`)

1. **内存级前缀检查点缓存 + 多模态部分 LCP 回滚 + 30 GiB NVMe「会话水合」**：
   - **带宽铁律**：逐 token 512K 稀疏读取走非 pinned 主存 KV（`--kv int8` `5.84 GiB` / `--kv fp16` `11.00 GiB`），NVMe SSD 专职整序列顺序持久化恢复。
   - **内存环形检查点（96 GB DDR4-3200 生产配置）**：上限 **`8` 槽 / `max_ram_bytes = 6 GiB` / `store_host_kv_in_ram = false`**，具备 **短侧请求防驱逐**（`<512 tok` 不驱逐 `>=4096 tok` 长会话）、两阶段重叠热专家适配与同会话零拷贝 Host KV 跳过，实测 **`CachedTTFT4 = 0.11 s`**。
   - **`M10.4b` 多模态部分 LCP 回滚复用**：跨轮新 User 消息触发 `<think>` 剥离时精确回滚至图像与前置文本公共前缀，实测复用 **`18K+` / `>32K 99.92%`**（`0.000e+00` 误差，绝不清零重算）。
   - **NVMe `.xhyd` 会话水合（`30 GiB` LRU 自动清理）**：通过 `XCAL_MAX_NVME_CACHE_GB="30"`（CLI `--max-cache-disk-gb 30`）管理磁盘配额，`O_NOFOLLOW` 符号链接安全 + `0o600` 权限 + 跨精度（`int8` vs `fp16`）严格拒载；**180K 停机冷重启水合实测仅 `0.73 s`**（SHA-256 100% 比特一致）。
2. **线上 OpenAI HTTP/SSE 服务接口与 M10.3/M10.4 默认契约**：
   - 守护进程 `xcal-server` 监听 **`127.0.0.1:18080`**，原生提供：
     - `GET /health`（就绪健康检查）；
     - **无锁 `GET /v1/status`**（兼容 `/status`，纯原子读绝不碰 `infer_mu_`，`Cache-Control: no-store`，无论加载或长推理中均 `< 1 ms` 返回 `loaded / model / activity.{in_flight, is_processing}`）；
     - `GET /v1/models`、`POST /v1/chat/completions`（流式 SSE & 非流式、OpenAI `image_url` PNG/JPEG/WebP、`<think>`、`reasoning_effort`、`<tool_call>`）与 `POST /v1/completions`（含 UTF-8 码点边界安全截断）。
   - **M10.3 默认采样与思考模板行为**：默认 **`preserve_think = false`**（跨轮剥离历史 `<think>`、保留轮内工具思考），思考模式下省略 `temperature` 自动应用 **`T=0.6, top_p=0.95, top_k=20, presence_penalty=0.5`**（显式 `temperature=0` 保持严格确定性零回归）。
   - 仓库提供通用配置与 `systemd --user` 单元模板（[`deploy/excalibur.conf.example`](../deploy/excalibur.conf.example)，`NR_HUGEPAGES=16500`、`XCAL_KV_CACHE="int8"`、`XCAL_VISION_MODE="dynamic"`、`XCAL_MAX_NVME_CACHE_GB="30"`）。
