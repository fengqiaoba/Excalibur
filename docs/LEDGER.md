# Excalibur 工程进度与实验账本 (`LEDGER.md`)

> [!IMPORTANT]
> **每个新对话开工必读、收工必更**：本文件是跨对话的唯一状态真值表（Single Source of Truth）。每次新对话完成一个任务单元（如 `M0.1`、`M1.2`）后，必须在此更新状态、Commit Hash、核心实测指标与日志落盘路径，严禁把几千行原始编译/压测日志塞进聊天上下文。

---

## 1. 当前全局状态

- **当前活跃里程碑**：`M0 — 基础工程、硬件实测天花板与 llama.cpp 真值导出`（待启动）
- **目标主机与工具链**：`fengqiao@ssh.laonr.cn`（本机目录 `/data/Excalibur` · **ROCm 10.2.0 `/opt/rocm/core-10.2` · AMD Clang 24.0 + Ninja 1.13 + ccache 4.12 已实机装妥**，与 `/usr` 旧版 ROCm 7.1 硬 `RPATH` 隔离）
- **唯一数值真值源**：`/data/Avalon-latest`（`llama.cpp` `qwen4exp`，commit `2d0c982a46b9`）
- **首发目标模型**：`/data/models/UD-Q8_K_XL/`（`Qwen4-35B-A3B-abliterated-UD-Q8_K_XL` 双分片 + `mtp-bf16/mtp-q8_0.gguf`）
- **现网对照基线（Strata 二期特调 v3 · 基于旧版 `/usr` ROCm 7.1）**：
  - Prefill：4K `2,605 tok/s` · 12K `3,329 tok/s` · 32K `3,427 tok/s` · 170K `3,160 tok/s` · 290K `2,895 tok/s`
  - Decode：冷/热均值 `68.6 / 68.9 tok/s`（4K 热态 `72.3 tok/s`，290K `58.7–59.1 tok/s`）
  - 稳定性水位：`GTT = 35.4 MiB`（零溢出），`VmSwap = 0 kB`

---

## 2. 硬件实测天花板标定表（由 `M0.2` 实测回填）

| 指标项 | 理论峰值 | `M0.2` 实测上限 | 内核达标门禁线 | 实测日志路径 |
|---|---|---|---|---|
| CPU DRAM 顺序读带宽（5P+8E 物理核，`2 MiB` 巨页） | `42.7 GB/s` (DDR4-2666) | *待填* | `≥ 90%` 实测上限 | *待填* |
| CPU DRAM 顺序读带宽（仅 5P vs 仅 8E 分离测试） | — | *待填* | 用于标定 P/E 吞吐比 | *待填* |
| GPU VRAM 有效读带宽（`gfx1101` 60 CU） | `623.6 GB/s` | *待填* | Decode GEMV `≥ 80%` | *待填* |
| GPU `iu8` (`16×16×16`) Clang 24 WMMA 实测算力 | `~148 TOPS` | *待填* | Prefill `Q8_0S` GEMM `≥ 65%` | *待填* |
| GPU `bf16` (`16×16×16` WMMA vs `hipBLASLt 10.2` `gfx1101`) | `~74 TFLOPS` | *待填* | Prefill 稠密 BF16 择优 `≥ 65%` | *待填* |
| PCIe 4.0 x16 锁页 H2D / D2H DMA 带宽 | `~31.5 GB/s` | *待填* | Prefill 专家流掩盖 | *待填* |
| GPU↔CPU 单次往返交接延迟（锁页轮询 vs ReBAR vs `hipEvent`） | — | *待填* | 40 层总交接 `< 0.6 ms` | *待填* |

---

## 3. 里程碑任务完成记录

| 任务 ID | 任务名称 | 状态 | Commit | 核心验收结果 / 误差 / 性能数据 | 落盘产物路径 |
|---|---|---|---|---|---|
| `DOC` | 全套架构与实施规范定稿（ROCm 10.2 + 五项无损调优黑科技合入） | `DONE` | *(见最新提交)* | 合入 ROCm 10.2 / Clang 24、同输入融合、ABBA 多臂快筛、65K 草稿提案头 + `min-p` 早停、`chunk=1024` 省显存与 NVMe 会话水合 | `docs/` |
| `M0.1` | ROCm 10.2.0 检视、CMake+HIP 硬 `RPATH` 骨架与遥测库 | `TODO` | — | — | — |
| `M0.2` | 硬件理论上限微基准套件（DRAM/VRAM/WMMA/`hipBLASLt`/PCIe/Doorbell） | `TODO` | — | — | — |
| `M0.3` | 纯净 `llama.cpp` 真值工具编译与逐层参考张量导出 | `TODO` | — | — | — |
| `M0.4` | `.xcal` 解交织对齐 + 同输入融合 + 65K 草稿表打包器 (`xcal-pack`) | `TODO` | — | — | — |
| `M1.1` | CPU `AVX-VNNI` 专家内核与异构 P/E 无锁线程池 | `TODO` | — | — | — |
| `M1.2` | GPU `gfx1101` 基础算子、Decode GEMV 与单进程多臂 ABBA 快筛探针 | `TODO` | — | — | — |
| `M2.1` | 单层对齐：PLE + Hyper-Connections + 循环层 (DeltaNet 8→1 融合) | `TODO` | — | — | — |
| `M2.2` | 单层对齐：GQA 全注意力层 + 256 专家 MoE + 共享专家 | `TODO` | — | — | — |
| `M3.1` | 40 层端到端 Decode 闭环（静态专家热集，32K，无 MTP） | `TODO` | — | — | — |
| `M4.1` | 零同步门铃、一形状一张 HIP Graph 与 `3,398+` 槽自适应热专家缓存 | `TODO` | — | — | — |
| `M5.1` | MTP 65K 提案头 + `min-p` 早停草稿、全词表无损验证与 `gdn_replay` 回退 | `TODO` | — | — | — |
| `M6.1` | 微批 `chunk=1024` `iu8` 专家 WMMA、`BF16` 双轨择优与 PCIe 双缓冲 | `TODO` | — | — | — |
| `M6.2` | Prefill 分块循环层与 FlashAttention-2 Wave32 长文内核 | `TODO` | — | — | — |
| `M7.1` | 512K 分层、内存前缀缓存 + NVMe 会话水合、OpenAI 服务与现网验收 | `TODO` | — | — | — |
| `M8.1` | 128 GB 内存扩容档、可选 `rk4v4` 4-bit KV、视觉 `mmproj` 与新模型适配 | `TODO` | — | — | — |
