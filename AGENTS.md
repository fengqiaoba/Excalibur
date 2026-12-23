---
description: Excalibur workspace engineering rules — auto-loaded in every conversation inside this project
---

# Excalibur Workspace Rules (`AGENTS.md`)

You are working on **Excalibur**, a from-scratch C++20 / HIP MoE inference engine locked exclusively to **`fengqiao-ai-pc`** (**AMD RX 7800 XT `gfx1101` 16 GiB + Intel Core i5-14600KF `6P+8E` + **96 GB DDR4-2666** (128 GB / `M8.1` deferred)**, Ubuntu 26.04, **ROCm 10.2.0 (`amdrocm-core-sdk10.2-gfx1101`) in `/opt/rocm/core-10.2`**).
Primary target model: **`Qwen4-35B-A3B` (`UD-Q8_K_XL`, `qwen4exp`)**, matching **`llama.cpp` (`/data/Avalon-latest`)** numerically.

## 1. Mandatory Turn-1 Context Discipline (Never Load All Docs at Once!)
1. Always read **`docs/LEDGER.md`** first to see current milestone status, hardware ceiling numbers, and last commit.
2. Read **only** the active task section (e.g., `M0.1`, `M1.1`) in **`docs/08-ROADMAP-AND-TASKS.md`**, and then read **only the 2–3 specification sections explicitly listed by that task**. Do NOT load unrelated `docs/00..09` files into context.
3. One conversation should complete **1 (at most 2 adjacent) atomic tasks**, pass all quantitative gates, update `docs/LEDGER.md`, `git commit && git push`, and hand off cleanly.

## 2. Host Execution & Build Environment
- **If running on Mac (local workspace)**: execute remote commands via `ssh fengqiao-ai-pc '<cmd>'` (configured in `~/.ssh/config` via `cloudflared` tunnel to `ssh.laonr.cn`), working inside `/data/Excalibur` on the Linux host, and keep git commits synced between `/data/Excalibur`, GitHub `fengqiaoba/Excalibur`, and local workspace.
- **If running directly on `fengqiao-ai-pc` (Antigravity SSH window in `/data/Excalibur`)**: run commands natively in `/data/Excalibur`.
- **Toolchain flags (ROCm 10.2.0 isolated in `/opt/rocm/core-10.2`; `/usr` ROCm 7.1 left untouched for legacy Strata/Avalon)**:
  - Always `export ROCM_PATH=/opt/rocm/core-10.2` and `export PATH="$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"`.
  - CMake must pass `-DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/amdclang++` and bake hard `RPATH` (`-Wl,-rpath,/opt/rocm/core-10.2/lib:/opt/rocm/core-10.2/lib/llvm/lib -Wl,--disable-new-dtags`) so binaries never link `/usr/lib/x86_64-linux-gnu` ROCm 7.1 libraries.
  - GPU target: `--offload-arch=gfx1101` ONLY (**AMD Clang 24** `<amdgpuintrin.h>` Wave32 builtins + `<hip/atomic>` + native `gfx1101` `hipBLASLt 10.2` for dense BF16 bake-offs; check `-Rpass-analysis=kernel-resource-usage`).
  - CPU target: `-march=raptorlake` (`AVX2 + FMA + F16C + AVX-VNNI + WAITPKG`; **no** `AVX-512` or `AMX`).
- **GPU & 32 GiB HugePages exclusivity**: You are authorized to run `/home/fengqiao/.local/bin/llm-switch stop` before any GPU benchmark/test or 32 GiB static 2 MiB hugepage (`16500` pages) run. Never print secrets (`*.env` / API keys).

## 3. Anti-Timeout & Log Hygiene
- Redirect verbose compiler, disassembly (`/opt/rocm/core-10.2/lib/llvm/bin/llvm-objdump`), profiler (`rocprofv3`), parity, and benchmark outputs to `/data/Excalibur/logs/<task_id>_*.log` (gitignored); inspect only short summaries (`tail`/`grep`) or delegate multi-step loops to short-lived subagents that return compact metric tables.
- Write/edit source files in modular chunks (200–400 lines per file, `<= 60` lines per `edit_file` hunk) to avoid >25s stream silence disconnects.

## 4. Non-Negotiable Quality & Stability Gates
Never mark a task `DONE` in `docs/LEDGER.md` until all task gates in `docs/07-VERIFICATION-AND-PARITY.md` & `docs/08-ROADMAP-AND-TASKS.md` pass:
- **`ScratchSize == 0`** (zero VGPR spill) on all hot HIP kernels.
- **`llama.cpp` numerical parity** against clean `/data/Avalon-latest` within the specified `rel_L2` / `KL` / greedy-prefix thresholds.
- **`GTT < 64 MiB`** (`/sys/class/drm/card1/device/mem_info_gtt_used` zero overflow) and **`VmSwap == 0 kB`**.
