# Excalibur

**Excalibur** 是专为单台本地大模型工作站 **（AMD Radeon RX 7800 XT `gfx1101` 16 GiB + Intel Core i5-14600KF `6P+8E` + 96 GB DDR4-2666；128 GB / `M8.1` 暂缓）** 从零打造的专属 C++20 / HIP 混合推理引擎。

- **零通用性包袱 & 最新 ROCm 10.2 专属栈**：摆脱旧版参考运行时所用的 Ubuntu 残血 ROCm 7.1，独立绑定 AMD 最新官方 **ROCm 10.2.0 (`/opt/rocm/core-10.2` · AMD Clang 24)**，只编译 `--offload-arch=gfx1101`（RDNA3 Wave32 + 原生 `iu8`/`bf16` WMMA + `gfx1101` 原生 `hipBLASLt 10.2` + `libhipcxx` 系统域原子 + `rocprofv3` 硬件剖析）与 `-march=raptorlake`（`AVX2` + `AVX-VNNI` + `WAITPKG`），模型维度全部编译期特化。
- **首发模型与数值基准**：首发针对 `Qwen4-35B-A3B` (`UD-Q8_K_XL`，`qwen4exp` 架构，40 层主干 + `blk.40` 原生同源 MTP + `20.27 GiB` PLE，完整支持 **512K 上下文**)，数学与数值 100% 对齐纯净 **upstream `llama.cpp`**（`$LLAMA_CPP_DIR`）。
- **六大专属结构优势**：
  1. **`.xcal` 无损解交织对齐 + 同源输入按行融合格式**：彻底消除原始 GGUF `block_q8_0` 34 字节非对齐访存惩罚，原样保留同输入矩阵融合（配单进程多臂 ABBA 内核快筛工装），单步立省 370+ 次微小 Kernel 启动。
  2. **零同步门铃交接 + 一形状一张 HIP Graph**：16 GiB ReBAR / 锁页缓存行 + `CPU 0` `umwait` 微秒级握手，按实际打包验证宽度 `T ∈ {1..4}` 精确匹配预捕获 Graph（消灭每步 80 次驱动事件同步且零废列开销）。
  3. **异构大小核无锁抢占**：`5P (2,4,6,8,10) + 8E (12..19)` 物理核运行 `AVX-VNNI` (`vpdpbusd` + 离线预存块和补偿) 无锁 Tile 队列，消灭大小核木桶等待。
  4. **512K 原生 QSA 分层 + 微批 `chunk=1024` 极致显存让路**：全量 512K 池化索引器仅占 **`352 MiB` 显存**，配合 `chunk=1024` 锁死激活工作区（`48 MiB`），使 512K 满血模式下仍能在显存常驻 **`3,398` 个热专家（较旧版参考运行时基线 `2,419` 槽多出 +40.5%！）**。
  5. **同源 `blk.40` MTP（零复制 65K 高频提案头 + `min-p` 早停）+ `gdn_replay` 延迟提交回滚**：草稿 LM Head 带宽直降 `73.6%`，主干 `248,320` 全词表严格无损验证，且省去每步 `300 MiB` 循环状态快照拷贝。
  6. **NVMe 整序列会话水合（20× 冷恢复）与现网无缝热切**：支持超长会话 `KV+池化索引+GDN+MTP` 原子落盘秒级恢复；监听 `127.0.0.1:18080` 提供 OpenAI 兼容接口，可无缝对接标准反向代理网关，附带通用配置与 `systemd` 模板（`deploy/excalibur.conf.example`）并兼容全套自动化验收脚本。

---

## 文档导航（按需读取，切勿在新对话一次性全读）

> **新开对话开始写代码前，请先阅读 [`docs/09-SESSION-PLAYBOOK.md`](docs/09-SESSION-PLAYBOOK.md) 获取直接复制粘贴的启动 Prompt 与防上下文膨胀规范！**

| 文档路径 | 职责与核心内容 | 何时读取 |
|---|---|---|
| [`docs/LEDGER.md`](docs/LEDGER.md) | **跨对话唯一状态账本**：当前进度、硬件实测天花板表、各任务 Commit 与验收结果 | **每个新对话必读 & 收工必更** |
| [`docs/09-SESSION-PLAYBOOK.md`](docs/09-SESSION-PLAYBOOK.md) | **跨对话开发作战手册**：如何做到「零上下文死命压缩、零 30s 静默断流」及通用启动 Prompt | **开新对话前复制 Prompt** |
| [`docs/08-ROADMAP-AND-TASKS.md`](docs/08-ROADMAP-AND-TASKS.md) | **标准源码目录树 + `M0.1`→`M8.1` 共 15 个原子任务实施书**（含精确产出文件与定量过关门禁） | **每个新对话按任务 ID 查对应小节** |
| [`docs/00-ARCHITECTURE.md`](docs/00-ARCHITECTURE.md) | 总体架构拓扑、物理天花板（Roofline）核算、96 GB → 128 GB 内存扩容演进规划 | 全局架构理解 |
| [`docs/01-HARDWARE-AND-ENV.md`](docs/01-HARDWARE-AND-ENV.md) | 实机硬件与工具链基线：**ROCm 10.2.0 (`/opt/rocm/core-10.2`, Clang 24)** 并存隔离配方、`gfx1101` 参数、`14600KF` 大小核编号与静态巨页 | `M0.1`, `M0.2`, `M1.1` |
| [`docs/02-MODEL-QWEN4-SPEC.md`](docs/02-MODEL-QWEN4-SPEC.md) | `Qwen4-35B-A3B` (`UD-Q8_K_XL`) 精确超参、40+1 层混合拓扑、全张量字节表与 `Q8_0` 34B 对齐分析 | `M0.4`, `M5.1` |
| [`docs/03-FORWARD-PASS-MATH.md`](docs/03-FORWARD-PASS-MATH.md) | **`llama.cpp` (`qwen4exp.cpp`) 逐算子精确数学公式**、累加精度规则、`gdn_replay` 回滚与 `cb_eval` 对拍张量名 | `M0.3`, `M1`–`M6` 按子层按需读 |
| [`docs/04-WEIGHT-FORMAT-AND-MEMORY.md`](docs/04-WEIGHT-FORMAT-AND-MEMORY.md) | `.xcal` 解交织零拷贝权重格式、16 GiB 显存四档（32K/128K/256K/512K）精确预算与热专家缓存设计 | `M0.4`, `M3.1`, `M4.1`, `M7.1` |
| [`docs/05-KERNELS-GPU-AND-CPU.md`](docs/05-KERNELS-GPU-AND-CPU.md) | CPU `AVX-VNNI` (`vpdpbusd` 符号平移) 与 GPU `gfx1101` Wave32 Decode / 原生 `iu8` & `bf16` WMMA Prefill 算子规格 | `M1.1`, `M1.2`, `M2`, `M6` |
| [`docs/06-SCHEDULER-AND-RUNTIME.md`](docs/06-SCHEDULER-AND-RUNTIME.md) | 零同步门铃协议、HIP Graph 捕获、Prefill 双缓冲 DMA、MTP 自链验证状态机、前缀检查点与 `:18080` 服务集成 | `M0.2`, `M4.1`, `M5.1`, `M7.1` |
| [`docs/07-VERIFICATION-AND-PARITY.md`](docs/07-VERIFICATION-AND-PARITY.md) | `llama.cpp` 三层无损对拍门禁阈值表、两套现网验收脚本与四大硬件稳定性死线（零 Spill / 零 GTT 溢出 / 零 Swap） | `M0.3`, `M2`–`M7` 验收必查 |
| [`docs/appendix/GGUF_FULL_INVENTORY.md`](docs/appendix/GGUF_FULL_INVENTORY.md) | 全量 GGUF 分片结构、张量字节清单与视觉 `mmproj` 规格 | `M8.1` 或深挖底层细节时查阅 |
