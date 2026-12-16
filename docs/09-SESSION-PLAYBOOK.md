# 09 — 跨对话开发作战手册：如何优雅控制上下文长度并稳步推进

> [!IMPORTANT]
> 你特意提到：**「注意本工具对话框的上下文长度，别死命压缩，找一个最好的方式去动手」**。
> 为什么普通 AI 写大工程会翻车？因为如果在一个对话框里从头写到尾，上下文涨到十几二十万 token 后，要么触发死命摘要压缩（把关键寄存器布局、张量偏移和误差阈值全忘光），要么逼近 ~29.9 万 token 触发 `unexpected EOF` 断连。
>
> **最优解不是「压缩上下文」，而是「按文件解耦 + 一任务一新对话 + 账本交接 + 子 Agent 隔离重活」**。

---

## 1. 核心工作流：为什么这套文档能让你「零压缩焦虑」

我们将整个 Excalibur 引擎拆成了 **10 份独立专职文档** 和 **15 个原子任务单元（`M0.1` → `M8.1`）**：

1. **按需加载文档（不一次性读全库）**：
   - 每个任务在 `docs/08-ROADMAP-AND-TASKS.md` 中都明确标出了 **「本任务只需读取哪 2–3 份文档」**。
   - 例如做 `M1.1`（CPU `AVX-VNNI` 专家内核）时，新对话只需要读 `LEDGER.md` + `01-HARDWARE-AND-ENV.md` + `05-KERNELS-GPU-AND-CPU.md` 的第 2 节——加起来不到 **8,000 token**！根本不需要把 HTTP 服务层、MTP 状态回滚或视觉编码器的文档装进脑子。
2. **一个新对话只干穿 1 个（最多 2 个相邻）原子任务**：
   - 每个原子任务的代码增量控制在 **400–1,200 行 C++/HIP**，在单次对话 **40K–90K token** 的黄金舒适区内就能完成「写代码 → 远端编译 → 数值对拍 → 性能门禁 → 更新 `LEDGER.md` → `git commit & push`」。
   - **绝不硬撑长对话，也绝不用 `/compact` 压缩丢失精度**：一个任务 `git push` 落袋为安后，直接关掉旧对话、开一个干净的新对话干下一个任务。代码在 Git 里，进度和实测数字在 `docs/LEDGER.md` 里，记忆 **100% 无损传承**。
3. **主对话与短周期子 Agent 分工（重日志绝不进主上下文）**：
   - 凡是会产生大段输出的动作（如 `cmake --build` 编译报错排查、`/opt/rocm/core-10.2/lib/llvm/bin/llvm-objdump` 反汇编查 VGPR、`rocprofv3` 硬件计数器采集、跑 `qwen4_ab_r2.py` 压测），一律在远端重定向到 `/data/Excalibur/logs/<task_id>.log`，只用 `tail` / `grep` 提取关键 20 行摘要，或者派一个短周期子 Agent 跑完闭环只回传结构化表格。
4. **防 30 秒静默断流规范**：
   - 写 C++/HIP 源文件或长文档时，坚持模块化拆分（单文件 200–400 行）或分段 `edit_file`（每次 ≤ 60 行），绝不单轮憋几百行超大工具调用。
   - 远端 SSH 命令固定走：`ssh -o BatchMode=yes -o ConnectTimeout=20 -o ProxyCommand="cloudflared access ssh --hostname %h" fengqiao@ssh.laonr.cn '<cmd>'`（若在同局域网可直连 `fengqiao@192.168.50.104`）。

---

## 2. 新开对话通用启动 Prompt（直接复制粘贴）

每次你准备推进下一个任务时，新建一个对话框，只需把下面这段话复制进去（把 `<任务ID>` 换成如 `M0.1`、`M1.1`，如果是第一次上机它会自动先看本地/远端仓库）：

```markdown
我们要推进 Excalibur 专属推理引擎项目的下一个原子任务：**<任务ID>**（仓库：`https://github.com/fengqiaoba/Excalibur`，本机工作区：`/Users/Fengqiaobaba/Documents/Excalibur`，远端编译与测试目录固定在 `fengqiao-ai-pc` 的 `/data/Excalibur`）。

请严格按以下规范执行：
1. 先读取仓库中的 `docs/LEDGER.md` 与 `docs/08-ROADMAP-AND-TASKS.md` 中对应 **<任务ID>** 的定义，然后**只按需读取**该任务指定的规格文档章节，不要一次性读取无关文档污染上下文。
2. 远端 SSH 命令：`ssh -o BatchMode=yes -o ConnectTimeout=20 -o ProxyCommand="cloudflared access ssh --hostname %h" fengqiao@ssh.laonr.cn '<cmd>'`。需要独占显卡或 32 GiB 静态大页时，已授权直接执行 `/home/fengqiao/.local/bin/llm-switch stop` 停止现网 Strata 服务（测试完告诉我或按需恢复）。
3. 严控上下文与防静默断流：
   - 远端编译、反汇编、对拍、压测的原始长日志一律重定向落盘到 `/data/Excalibur/logs/`，主对话只读取精简指标摘要；重度排查拆给短周期独立子 Agent 闭环完成。
   - 写/改代码文件小步高频推进，避免单次超大生成导致超过 25 秒静默断流。
4. 严格执行该任务的**定量过关门禁**（ROCm 10.2 硬 `RPATH` 零 7.1 串库、零寄存器 Spill、`llama.cpp` 数值误差阈值、带宽/算力达成率、GTT `< 64 MiB` 零溢出）。未达标前不得标记 DONE。
5. 验收通过后，更新 `docs/LEDGER.md`，在 `/data/Excalibur` 提交并推送到 GitHub `Excalibur` 仓库，向我汇报结果与下一个任务编号。
```

---

## 3. 什么时候适合配合 Antigravity 内置命令

- **`/goal`**：当你希望 Agent 自动连续干完一整个小里程碑（例如在同一个对话里连续跑完 `M0.1 + M0.2`，中间自动修复编译小错直到微基准全部落盘过关）时，可以在上面的启动 Prompt 前加上 `/goal`。
- **保持单会话边界**：即便用了 `/goal`，一旦当前对话完成了 1–2 个原子任务（上下文接近 120K–150K token），也应当在 `git push` 后主动收工，换新对话开下一个里程碑，始终让模型处于最敏锐的推理区间。
