---
description: Excalibur workspace engineering rules — auto-loaded in every conversation inside this project
---

# Excalibur Workspace Rules (`AGENTS.md`)

> [!IMPORTANT]
> 若仓库根目录存在本地未追踪文件 `LOCAL_ENV.md`，迭代与实机验证前请优先读取该文件获取本机 SSH/模型路径/服务运维信息；严禁提交 `LOCAL_ENV.md`、`*.env` 或本地 `deploy/excalibur.conf`。

You are working on **Excalibur**, a from-scratch C++20 / HIP MoE inference engine locked exclusively to a dedicated single-node Linux workstation (`<target-host>`: **AMD RX 7800 XT `gfx1101` 16 GiB [16 GiB ReBAR `IsLargeBar=1`, `244 W COMPUTE`] + Intel Core i5-14600KF `6P+8E` + 96 GB DDR4-3200 [`43.3 GB/s`, `16,500` static 2 MiB HugePages, `crashkernel` removed, headless `multi-user.target`]** [128 GB / `M8.1` deferred], Ubuntu 26.04, **ROCm 10.2.0 (`amdrocm-core-sdk10.2-gfx1101`) in `/opt/rocm/core-10.2`**).
Primary target model: **`Qwen4-35B-A3B` (`UD-Q8_K_XL`, `qwen4exp`, M10.4 sealed baseline with `--kv int8|fp16`, dynamic `M8.1-Vision`, full-scenario GPU MTP, and multimodal macro-batch/LCP)**, matching **upstream `llama.cpp` (`$LLAMA_CPP_DIR`)** numerically.

## 1. Mandatory Turn-1 Context Discipline (Never Load All Docs at Once!)
1. Always read **`docs/LEDGER.md`** first to see current milestone status, hardware ceiling numbers, and last commit.
2. Read **only** the active task section (e.g., `M0.1`, `M1.1`) in **`docs/08-ROADMAP-AND-TASKS.md`**, and then read **only the 2–3 specification sections explicitly listed by that task**. Do NOT load unrelated `docs/00..09` files into context.
3. One conversation should complete **1 (at most 2 adjacent) atomic tasks**, pass all quantitative gates, update `docs/LEDGER.md`, `git commit && git push`, and hand off cleanly.

## 2. Host Execution & Build Environment
- **If running from a remote workstation**: execute commands on `<target-host>` via SSH (configured locally; see gitignored `LOCAL_ENV.md` if present), working inside `$XCAL_ROOT` on the Linux host, and keep git commits synced between `$XCAL_ROOT`, upstream Git remote, and local workspace.
- **If running directly on `<target-host>` inside `$XCAL_ROOT`**: run commands natively in `$XCAL_ROOT`.
- **Toolchain flags (ROCm 10.2.0 isolated in `/opt/rocm/core-10.2`; `/usr` ROCm 7.1 left untouched for legacy reference runtimes)**:
  - Always `export ROCM_PATH=/opt/rocm/core-10.2` and `export PATH="$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"`.
  - CMake must pass `-DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/amdclang++` and bake hard `RPATH` (`-Wl,-rpath,/opt/rocm/core-10.2/lib:/opt/rocm/core-10.2/lib/llvm/lib -Wl,--disable-new-dtags`) so binaries never link `/usr/lib/x86_64-linux-gnu` ROCm 7.1 libraries.
  - GPU target: `--offload-arch=gfx1101` ONLY (**AMD Clang 24** `<amdgpuintrin.h>` Wave32 builtins + `<hip/atomic>` + native `gfx1101` `hipBLASLt 10.2` for dense BF16 bake-offs; check `-Rpass-analysis=kernel-resource-usage`).
  - CPU target: `-march=raptorlake` (`AVX2 + FMA + F16C + AVX-VNNI + WAITPKG`; **no** `AVX-512` or `AMX`).
- **GPU & 32 GiB HugePages exclusivity**: Stop any resident GPU/HugePage inference services (see `LOCAL_ENV.md` for host-specific service commands) before running exclusive GPU benchmarks/tests or 32 GiB static 2 MiB hugepage (`16500` pages) runs. Never print secrets (`*.env` / API keys).

## 3. Anti-Timeout & Log Hygiene
- Redirect verbose compiler, disassembly (`/opt/rocm/core-10.2/lib/llvm/bin/llvm-objdump`), profiler (`rocprofv3`), parity, and benchmark outputs to `$XCAL_ROOT/logs/<task_id>_*.log` (gitignored); inspect only short summaries (`tail`/`grep`) or delegate multi-step loops to short-lived subagents that return compact metric tables.
- Write/edit source files in modular chunks (200–400 lines per file, `<= 60` lines per `edit_file` hunk) to avoid >25s stream silence disconnects.

## 4. Non-Negotiable Quality & Stability Gates
Never mark a task `DONE` in `docs/LEDGER.md` until all task gates in `docs/07-VERIFICATION-AND-PARITY.md` & `docs/08-ROADMAP-AND-TASKS.md` pass:
- **`ScratchSize == 0`** (zero VGPR spill; M10.4 baseline **`354/354`** `gfx1101` kernels `ScratchSize=0 & Spill=0`) on all hot HIP kernels.
- **`llama.cpp` numerical parity** against clean upstream `llama.cpp` (`$LLAMA_CPP_DIR`) within the specified `rel_L2` / `KL` / greedy-prefix thresholds (PPL `8.1552` vs `8.1921`, `-0.45%`).
- **`GTT < 64 MiB`** (`/sys/class/drm/card1/device/mem_info_gtt_used` zero overflow; M10.4 peak `41.33 MiB`, resident `33.32 MiB`) and **`VmSwap == 0 kB`**.
