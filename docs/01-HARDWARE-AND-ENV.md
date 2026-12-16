# 01 — 硬件拓扑、工具链与实机环境基线 (`fengqiao-ai-pc`)

> 本文档基于 **2026-12-16 实机只读巡检** 生成，所有路径、频率、核心编号与编译器参数均为实测值，无需猜测。Excalibur **仅针对这一台机器编译与调优**，不为任何其他硬件保留兼容分支。

---

## 1. 主机与系统概览

| 项目 | 实机参数 | 工程含义 |
|---|---|---|
| 主机 / OS | `fengqiao-ai-pc` · Ubuntu 26.04.1 LTS (`Resolute Raccoon`) | 原生 FHS `/usr` 布局（**无 `/opt/rocm`**） |
| 内核 | `Linux 7.0.0-48-generic x86_64` (`PREEMPT_DYNAMIC`) | 支持 2 MiB / 1 GiB 静态大页、mTHP、`WaitPKG` |
| 内核启动参数 | `iommu=pt pcie_aspm=off crashkernel=...` | **IOMMU 直通零 DMA 转换开销**，PCIe 禁用节能休眠 |
| NUMA 拓扑 | 单节点 `Node 0`（CPUs `0..19`，`91.87 GiB` OS 可见内存） | 无跨 Socket NUMA 惩罚，统一内存控制器 |
| 锁页限制 | `ulimit -l` = **`unlimited`**，`vm.swappiness = 1` | 可直接 `mlock` / `hipHostMalloc` 大块锁页缓冲 |
| 工作目录磁盘 | `/data`（NVMe 2TB，剩余 **`1.1 TiB`**） | 源码、构建产物、`.xcal` 权重包与对拍张量统一放 **`/data/Excalibur`** |
| 权限约束 | 普通 SSH 无免密通用 `sudo`（仅 `/usr/local/sbin/llm-profile-mem` 免密切换 2 MiB 巨页） | 构建与运行不得依赖 `apt install` 或 `sudo perf` |

---

## 2. GPU 硬件规格（AMD Radeon RX 7800 XT — `gfx1101`）

| 属性 | 精确值 | 对内核设计的硬约束 |
|---|---|---|
| ASIC / PCIe BDF | Navi 32 XT (`1002:747e` rev `c8`) · `0000:03:00.0` (`/sys/class/drm/card1/device`) | Offload 目标固定为 **`--offload-arch=gfx1101`** |
| 计算单元拓扑 | **60 CUs**（30 WGPs = 3 SE × 2 SA/SE × 10 CU/SA），每 CU 2 个 SIMD32 | 满载网格块数应为 **60 或 120 的整数倍**，消除尾部 Wave 空转 |
| Wavefront 宽度 | **Wave32**（`warpSize = 32`），每 CU 最多 32 Waves（1024 threads） | 所有 Warp 归约（`__shfl_xor`）与 WMMA 均按 **32 线程** 编写 |
| 矩阵指令（WMMA） | RDNA3 Wave32 `16×16×16`：`f16→f32`、`bf16→f32`、**`iu8→i32`**、`iu4→i32`（**无 FP8**） | Prefill 主力采用 **`int8 × int8 → int32` (`iu8`)** 与 **`bf16/f16 → f32`** WMMA |
| 共享内存（LDS） | 每 Workgroup 最大可分配 **64 KiB**（每 WGP 物理 128 KiB） | 若每 CU 驻留 ≥2 Workgroups 隐藏延迟，单 WG LDS 宜控制在 **≤ 32 KiB** |
| 缓存层级 | L0 Vector `32 KiB/CU`（128 B 行）→ L2 **`4 MiB`** → L3 Infinity Cache (MALL) **`64 MiB`** | Decode 时复用激活与常驻热权重块可利用 **64 MiB MALL** 放大有效带宽 |
| 运行频率与功耗 | `SCLK 2581 MHz*`（DPM manual + `COMPUTE(5)`）· `MCLK 1218 MHz*` · `FCLK 1950 MHz*` · 功耗墙 **`244 W`** | 理论显存带宽 **`623.6 GB/s`**；FP16/BF16 WMMA 理论峰值约 **74 TFLOPS**，INT8 WMMA 约 **148 TOPS** |
| 显存（VRAM） | 总计 **`17,163,091,968` B (`16,368.0 MiB` / `15.984 GiB`)** | 严控常驻与峰值分配，预留 `≥ 192–256 MiB` 安全余量，确保 **GTT 零溢出** |
| Resizable BAR | **16 GiB 全量开启**（`mem_info_vis_vram_total = 100%` VRAM），`Coherent Host Access: FALSE` | CPU 可经 PCIe BAR0 直接写入设备显存（适合小体积控制标志/隐藏状态交接，M0 实测对比锁页轮询） |
| PCIe 链路 | **PCIe Gen 4.0 x16** (`16.0 GT/s x16`) | 单向理论载荷 ~31.5 GB/s，实测 DMA 有效带宽约 24–26 GB/s（M0 实测标定） |

---

## 3. CPU 架构与大小核精确编号图（Intel Core i5-14600KF）

**14 物理核 / 20 逻辑线程**（Raptor Lake-S Refresh，`6P + 8E`），全核共享 **`24 MiB` 统一 L3 缓存**（64 B 缓存行）。

### 3.1 逻辑核、超线程兄弟对与缓存簇映射表

| 核心簇类型 | 物理核 `core_id` | 逻辑 CPU ID | 超线程兄弟对 | 基准 / 最高睿频 | 每核 L1d / L1i | 独占 / 簇共享 L2 |
|---|---|---|---|---|---|---|
| **P-Core 0** (`cpu_core`) | `0` | **`0, 1`** | `(0, 1)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#0`) |
| **P-Core 1** (`cpu_core`) | `4` | **`2, 3`** | `(2, 3)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#1`) |
| **P-Core 2** (`cpu_core`) | `8` | **`4, 5`** | `(4, 5)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#2`) |
| **P-Core 3** (`cpu_core`) | `12` | **`6, 7`** | `(6, 7)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#3`) |
| **P-Core 4** (`cpu_core`) | `16` | **`8, 9`** | `(8, 9)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#4`) |
| **P-Core 5** (`cpu_core`) | `20` | **`10, 11`** | `(10, 11)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#5`) |
| **E-Cluster 0** (`cpu_atom`) | `24, 25, 26, 27` | **`12, 13, 14, 15`** | 无 SMT（单线程） | 2.60 / **4.00 GHz** | 32 KiB / 64 KiB | **4 MiB**（4 核共享 `L2#6`） |
| **E-Cluster 1** (`cpu_atom`) | `28, 29, 30, 31` | **`16, 17, 18, 19`** | 无 SMT（单线程） | 2.60 / **4.00 GHz** | 32 KiB / 64 KiB | **4 MiB**（4 核共享 `L2#7`） |

### 3.2 Excalibur 绑核与指令集铁律

1. **线程绑核拓扑（`pthread_setaffinity_np` 强制绑定）**：
   - **主控 + GPU 零同步交接线程（1 线程）**：绑定 **`CPU 0`**（P-Core 0 主线程，5.3 GHz，低延迟轮询 GPU Doorbell 并派发任务；其超线程兄弟 **`CPU 1` 留空**，杜绝同核抢占前端与 L1/L2）。
   - **CPU 专家计算主线程池（13 个物理核 = `5P + 8E`，零 SMT 争抢）**：
     - **P-Worker 组（5 核）**：**`2, 4, 6, 8, 10`**（对应 P-Core 1..5，其超线程兄弟 `3, 5, 7, 9, 11` 在纯内存带宽打满时默认留空，仅给异步 PCIe Stager / HTTP I/O 使用）。
     - **E-Worker 簇 0（4 核）**：**`12, 13, 14, 15`**（共享 4 MiB `L2#6`）。
     - **E-Worker 簇 1（4 核）**：**`16, 17, 18, 19`**（共享 4 MiB `L2#7`）。
   - **异构负载均衡**：P 核单核吞吐约为 E 核的 1.4–1.7 倍，**严禁静态均分任务**；采用按行块（Tile）的无锁原子领活队列（Work-Stealing / Atomic Fetch-Add），快核多领、慢核少领，零木桶效应。
2. **CPU 指令集（`-march=raptorlake`）**：
   - **核心主力**：`AVX2` + `FMA` + `F16C` + **`AVX-VNNI`**（256-bit `vpdpbusd` / `vpdpwssd`，P 核与 E 核**同时原生支持**）。
   - **同步与内存扩展**：`WAITPKG`（`umonitor` / `umwait` / `tpause` 用户态微秒级节能自旋等待）、`MOVDIRI` / `MOVDIR64B`、`BMI2`。
   - **严禁生成**：**无 `AVX-512`**、**无 `AMX`**。

---

## 4. 内存与静态巨页（96 GB 现态 → 128 GB 扩容演进）

- **当前物理可用内存**：**`91.87 GiB`**（96 GB DDR4，内核 `crashkernel` 预留 2 GiB）。
- **静态 2 MiB HugePages（`/dev/hugepages`）**：
  - 系统默认预留 **`16,500` 页 × 2 MiB = `32.227 GiB`**，无需 root 即可由 `fengqiao` 用户通过 `mmap(MAP_HUGETLB)` 或 `/dev/hugepages` 文件映射直接锁定全部路由专家权重（大幅降低 32 GiB 随机专家跳转时的 dTLB Miss）。
  - 免密切换助手：`sudo /usr/local/sbin/llm-profile-mem strata`（恢复 `16500` 页） / `avalon`（归零） / `status`。
- **1 GiB HugePages**：CPU（`pdpe1gb`）与内核已支持（`/sys/kernel/mm/hugepages/hugepages-1048576kB`，当前 `0` 页）；后续如需进一步压低 TLB 开销，可由用户手工配置开机 `hugepagesz=1G hugepages=33`，引擎内存分配器需自动兼容：`1 GiB Hugetlb → 2 MiB Hugetlb → mmap + madvise(MADV_HUGEPAGE)` 三级回退。
- **后续升级 128 GB 内存规划**：建议更换同套 **4×32 GB 高频 DDR4（3200–3600 MT/s）**，不仅将可用空间扩至 ~124 GiB（可同时驻留完整 PLE + 多会话长上下文 KV 主存池），更能直接拉升 CPU 未命中专家的 DRAM 带宽上限（+20%–35%）。

---

## 5. 编译工具链与 CMake 标准配方（Ubuntu 26.04 `/usr` FHS 特有）

> [!IMPORTANT]
> 本机 ROCm 7.1 直接安装在 `/usr`（**不存在 `/opt/rocm`**），且非交互式 SSH 默认 `PATH` 不含 `~/.local/bin`（`cmake 4.5.1` 所在位置）。任何新对话执行编译前必须遵守以下固定环境变量与参数。

### 5.1 关键路径清单

- **PATH 初始化**：`export PATH="$HOME/.local/bin:$PATH"`
- **CMake**：`/home/fengqiao/.local/bin/cmake` (`4.5.1`)，构建生成器用 `Unix Makefiles`（`/usr/bin/make -j20`；或先执行 `/home/fengqiao/venv/bin/pip install ninja` 后用 `Ninja`）
- **Host C++20 编译器**：`/usr/bin/g++` (`GCC 15.2.0`) 或 `/usr/bin/clang++-21` (`Clang 21.1.8`)
- **HIP 设备编译器**：
  - 命令行直编：`/usr/bin/hipcc -std=c++20 -O3 --offload-arch=gfx1101`
  - CMake `enable_language(HIP)` 垫片（本机已配好并经 Avalon 验证）：
    ```bash
    export PATH="$HOME/.local/bin:$PATH"
    cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
      -DCMAKE_HIP_COMPILER=/home/fengqiao/rocm-shim/lib/llvm/bin/clang++ \
      -DCMAKE_HIP_ARCHITECTURES=gfx1101
    cmake --build build -j20
    ```
- **Python & `gguf-py` 环境**：
  - Python 虚拟环境（含 `numpy 2.5.4` + `torch 2.14.1+rocm7.2`）：`/home/fengqiao/venv/bin/python3`
  - `gguf-py`（`v0.19.0`，已支持 `QWEN4EXP` 与 `HC_*` 张量定义）：`PYTHONPATH=/data/Avalon-latest/gguf-py /home/fengqiao/venv/bin/python3`

### 5.2 库依赖与 RDNA3 原生 WMMA 内置函数准则

1. **零外部矩阵库黑盒依赖**：
   - 本机 `/usr` **未安装 `librocwmma-dev` 与 `libhipblaslt-dev` 头文件**。这恰恰符合 Excalibur 的设计目标：**严禁依赖 `rocWMMA` 模板封装或 `hipBLASLt` 黑盒**，直接调用 Clang 21 原生 `<amdgpuintrin.h>` 中的 RDNA3 Wave32 WMMA 内置指令：
     - INT8 矩阵乘（Prefill Q8 主力）：`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`
     - BF16 矩阵乘：`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`
     - FP16 矩阵乘：`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
   - 系统已安装 `librocblas-dev`（含 `/usr/lib/x86_64-linux-gnu/rocblas/5.1.0/library/Kernels.so-000-gfx1101.hsaco`），仅可在基准测试中作为大矩阵 FP16/BF16 对照组。
2. **寄存器溢出（Register Spill）静态红线检查**：
   - 由于本机未装 `rocprofv3`，所有核心 HIP 内核编译时必须开启资源诊断标志：
     `-Rpass-analysis=kernel-resource-usage`（或用 `/usr/lib/llvm-21/bin/llvm-objdump --arch-name=amdgcn` 反汇编 `.hsaco`），强制门禁 **`ScratchSize = 0`（零寄存器溢出到显存）**，并核查 VGPR 数对应的每 SIMD Wave 并发度（Occupancy）。

---

## 6. 自带遥测与本机参考资产路径

- **无需 `rocm-smi` / `perf` 的轻量硬件遥测接口**：
  - 实时显存：`cat /sys/class/drm/card1/device/mem_info_vram_used`（总计 `mem_info_vram_total`）
  - 实时 GTT（**必须保持 `< 64 MiB` 零溢出**）：`cat /sys/class/drm/card1/device/mem_info_gtt_used`
  - 实时频率/温度/功耗：`/sys/class/drm/card1/device/pp_dpm_sclk`、`hwmon/hwmon*/{temp1_input,temp2_input,power1_average}`（亦可链接 `/usr/lib/x86_64-linux-gnu/librocm_smi64.so`）
  - CPU 周期级计时：`__rdtsc()` + `clock_gettime(CLOCK_MONOTONIC_RAW)`；GPU 内核计时：`hipEventElapsedTime` + 设备端 `wall_clock64()` / `s_memrealtime`。
- **本机 `llama.cpp` 唯一数值真值源（Reference Oracle）**：
  - 未修改干净源码树：**`/data/Avalon-latest`**（commit `2d0c982a46b9`，`0` 改动，含完整 `src/models/qwen4exp.cpp`）
  - 已编译全套 CLI 工具树：**`/data/Avalon-custom/build/bin/`**（含 `llama-cli`、`llama-eval-callback`、`llama-perplexity`、`llama-bench`；M0 阶段需在干净的 `/data/Avalon-latest` 中补编 `llama-eval-callback` 与 `llama-cli` 作为纯净真值导出器，确保不受 custom 4 个改动文件干扰）。
- **显卡独占操作规范**：
  - 跑任何 GPU 测试或申请 32 GiB 大页前，先执行 `/home/fengqiao/.local/bin/llm-switch stop` 释放 `strata-headless-q8-512k.service` 占用的 16.3 GiB VRAM 与 16,322 个大页，并确认 `sudo /usr/local/sbin/llm-profile-mem strata` 使 `16,500` 个 2 MiB 大页处于空闲态；测试结束后按需执行 `llm-switch qwen4` 恢复现网（用户已授权随时停服测试）。
