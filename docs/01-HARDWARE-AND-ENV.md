# 01 — 硬件拓扑、工具链与目标主机环境基线

> 本文档基于 **实机只读巡检** 生成并持续同步至 **M10.4 生产硬件基线（96 GB DDR4-3200 `43.3 GB/s` + 16 GiB ReBAR `IsLargeBar=1` + `crashkernel` 移除 + 无桌面 `multi-user.target` + ROCm 10.2.0）**，所有路径、频率、核心编号与编译器参数均为实测值。Excalibur **仅针对这一台机器编译与调优**，不为任何其他硬件保留兼容分支。

---

## 1. 主机与系统概览

| 项目 | 实机参数 | 工程含义 |
|---|---|---|
| 主机 / OS | `<target-host>` · Ubuntu 26.04.1 LTS (`Resolute Raccoon`) | 双栈零冲突并存：`/usr` 保留系统 ROCm 7.1 供旧版参考运行时与 `upstream llama.cpp`，Excalibur 独立绑定 **`/opt/rocm/core-10.2` (ROCm 10.2.0)** |
| 内核 | `Linux 7.0.0-48-generic x86_64` (`PREEMPT_DYNAMIC`) | 支持 2 MiB / 1 GiB 静态大页、mTHP、`WaitPKG` |
| 内核启动参数 | `iommu=pt pcie_aspm=off`（`crashkernel` 已移除） | **IOMMU 直通零 DMA 转换开销**，PCIe 禁用节能休眠，释放原 `2 GiB` 预留内存 |
| 运行级别 | **`multi-user.target`（无桌面纯命令行模式）** | 彻底消除 `gdm3`/`sway` 等图形栈的显存与主存常驻占用 |
| NUMA 拓扑 | 单节点 `Node 0`（CPUs `0..19`，**`94.12 GiB`** [`98,694,992 kB`] OS 可见内存） | 无跨 Socket NUMA 惩罚，统一内存控制器（96 GB DDR4-3200，实测 `43.3 GB/s`） |
| 锁页限制 | `ulimit -l` = **`unlimited`**，`vm.swappiness = 1`，生产强制 `MemorySwapMax=0` | 可直接 `mlock` / `hipHostMalloc` 大块锁页缓冲，全程 `VmSwap = 0 kB` |
| 工作目录磁盘 | NVMe 2TB 数据盘（可用空间 `> 1 TiB`） | 源码、构建产物、`.xcal` 权重包、NVMe `.xhyd` 会话缓存与日志统一放 **`$XCAL_ROOT`** |
| 权限约束 | 普通非特权用户运行（静态 2 MiB 巨页 `16,500` 页预配） | `/opt/rocm/core-10.2` 已装妥；日常构建与运行零 `sudo` 依赖 |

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
| 运行频率与功耗 | `SCLK 2581 MHz*`（DPM manual + `COMPUTE(5)`）· `MCLK 1218 MHz*` · `FCLK 1950 MHz*` · 功耗墙 **`244 W`** | 理论显存带宽 **`623.6 GB/s`**（实测 `539.81 GB/s`，Q8 GEMV 达 `588.77 GB/s`）；FP16/BF16 与 `iu8` WMMA 均为 32 周期/Wave32 约 **`74 TFLOPS/TOPS`**（实测 `bf16 75.49 TFLOPS`、`iu8 73.54 TOPS`；仅 `iu4` 约 `148 TOPS`） |
| 显存（VRAM） | 总计 **`17,163,091,968` B (`16,368.0 MiB` / `15.984 GiB`)** | 生产安全余量 **`192 MiB`**（自动适配 `3,274` 热专家槽），峰值 **`GTT = 41.33 MiB`**（常驻 `33.32 MiB`，`< 64 MiB` 零溢出） |
| Resizable BAR | **16 GiB 全量开启（`IsLargeBar=1`）**（`mem_info_vis_vram_total = 17,163,091,968` = **100%** VRAM），`Coherent Host Access: FALSE` | CPU 通过 `MOVDIR64B` 非对称 Posted-Write 直写 ReBAR 显存，实测 HIP-Graph 40-hop 门铃 **`0.225 ms`**（`M0.2` 空载 `0.128 ms`） |
| PCIe 链路 | **PCIe Gen 4.0 x16** (`16.0 GT/s x16`) | 单向理论载荷 ~31.5 GB/s，实测锁页 DMA H2D **`27.58 GB/s`** / D2H **`28.59 GB/s`** / 双向 `38.02 GB/s` |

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

1. **线程绑核拓扑（`pthread_setaffinity_np` 强制绑定，M10.4 生产形态）**：
   - **主控 + 零唤醒协同计算线程（`CPU 0`）**：绑定 **`CPU 0`**（P-Core 0 主线程，5.3 GHz，`_umwait(1)` C0.1 轮询 GPU Doorbell 并在冷专家 VNNI / 小批 Prefill / 冷 KV 回捞中通过 `run_custom_with_caller` 直接并入全核并行；其超线程兄弟 **`CPU 1` 留空**，杜绝同核抢占前端与 L1/L2）。
   - **CPU 专家计算全核池（14 个物理核 = `6P + 8E`，零 SMT 争抢）**：
     - **P-Worker 组（含 `CPU 0` 主线程共 6 核）**：**`0, 2, 4, 6, 8, 10`**（对应 P-Core 0..5；后台在线 LFU 线程隔离至空闲 P 核 SMT 线程 **`CPU 11`**，避免干扰 MoE 活跃 E 核）。
     - **E-Worker 簇 0（4 核）**：**`12, 13, 14, 15`**（共享 4 MiB `L2#6`）。
     - **E-Worker 簇 1（4 核）**：**`16, 17, 18, 19`**（共享 4 MiB `L2#7`）。
   - **异构负载均衡**：P 核满载单核吞吐约为 E 核的 `1.85×`，**严禁静态均分任务**；采用按行块（Tile）的无锁原子领活队列（Work-Stealing / Atomic Fetch-Add + E 核尾延迟守卫），快核多领、慢核少领，实测打满 DDR4-3200 **`43.01–43.3 GB/s`** 带宽。
2. **CPU 指令集（`-march=raptorlake`）**：
   - **核心主力**：`AVX2` + `FMA` + `F16C` + **`AVX-VNNI`**（256-bit `vpdpbusd` / `vpdpwssd`，P 核与 E 核**同时原生支持**）。
   - **同步与内存扩展**：`WAITPKG`（`umonitor` / `umwait` / `tpause` 用户态微秒级节能自旋等待）、`MOVDIRI` / `MOVDIR64B`、`BMI2`。
   - **严禁生成**：**无 `AVX-512`**、**无 `AMX`**。

---

## 4. 内存与静态巨页（96 GB DDR4-3200 生产基线；128 GB / `M8.1` 暂缓）

- **当前物理内存与带宽**：**96 GB DDR4-3200**（TM5 稳过 0 错，实测 DRAM 有效读带宽 **`43.3 GB/s`**，由早期 DDR4-2666 `37.76 GB/s` 升级而来）；`crashkernel` 已从内核启动参数移除，OS 可见内存 **`94.12 GiB`**（`MemTotal = 98,694,992 kB`）。
- **静态 2 MiB HugePages（`/dev/hugepages`）**：
  - 系统预留 **`16,500` 页 × 2 MiB = `33,000 MiB` (`32.23 GiB`)**，普通非特权用户直接通过 `mmap(MAP_HUGETLB)` 锁定全部 `31.875 GiB` 主干路由专家权重（非巨页可用池 **`61.90 GiB`**），消除 32 GiB 随机专家跳转的 dTLB Miss。
  - 静态巨页由系统 `/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages`（`16,500` 页）或主机本地运维脚本统一管理（本机专属命令见未追踪文件 `LOCAL_ENV.md`）。
- **1 GiB HugePages**：CPU（`pdpe1gb`）与内核已支持（`/sys/kernel/mm/hugepages/hugepages-1048576kB`，当前 `0` 页）；引擎内存分配器支持 `1 GiB Hugetlb → 2 MiB Hugetlb → mmap + madvise(MADV_HUGEPAGE)` 三级回退。
- **远期 128 GB 扩展规划（`M8.1 DEFERRED`）**：当前 96 GB DDR4-3200 已在 M10.4 全量封箱（含 `20.27 GiB` `ple_ngram.gguf` 后台异步预热 `0 majflt/s` 与 512K KV 池），128 GB 扩容档暂缓。

---

## 5. 编译工具链与 CMake 标准配方（ROCm 10.2.0 `/opt/rocm/core-10.2` 专属隔离栈）

> [!IMPORTANT]
> 旧版参考运行时与常规构建使用的是 Ubuntu 26.04 `universe` 自带的精简 **ROCm 7.1**（装在 `/usr`，仅 Clang 21.1，缺失 `hipBLASLt`、`rocWMMA`、`rocprofv3`、`amd-smi`，且常依赖手工 CMake 路径垫片）。
> 本机 `/etc/apt/sources.list.d/amdrocm-stable.sources` 已配好 AMD 官方源（`https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/`），提供最新 **ROCm 10.2.0 (`10.2.0-2`, TheRock 模块化架构)**。Excalibur 全面切换至 **`/opt/rocm/core-10.2`**，与 `/usr` 下的 ROCm 7.1 **零包冲突并存**（不影响系统既有参考运行时或上游 `llama.cpp` 源码树）。

### 5.1 一次性前置安装命令（已于实机装妥，留存复现配方）

实机 `apt-get -s` 已验证 **`0` 升级、`0` 卸载**（绝不触碰 `/usr` 现有包及 `Linux 7.0` 内核态 `amdgpu` 驱动）：

```bash
# 推荐：精简满血推理开发栈（仅 23 个包，精准限定 gfx1101，剔除 MIOpen/视频编解码等无关组件）
sudo apt update && sudo apt install -y --no-install-recommends \
  amdrocm-runtime-dev10.2 amdrocm-llvm-dev10.2 \
  amdrocm-blas-dev10.2 amdrocm-blas10.2-gfx1101 \
  amdrocm-ccl-dev10.2 amdrocm-threads10.2 \
  amdrocm-amdsmi10.2 amdrocm-profiler10.2 \
  ninja-build ccache
# （备选：若需包含 CK / OpenCL / RDC 的完整全家桶，可直接装：sudo apt install -y amdrocm-core-sdk10.2-gfx1101 ninja-build ccache）
```

### 5.2 关键路径与 CMake 原生隔离配方（原生目录布局 + 强制硬 `RPATH`）

- **环境初始化**：
  - `export ROCM_PATH=/opt/rocm/core-10.2`
  - `export PATH="$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"`
- **构建器与编译器**：
  - **CMake / Ninja**：`$HOME/.local/bin/cmake` (`4.5.1`) + `/usr/bin/ninja`（或 `make -j20`）+ `ccache`
  - **Host C++20 编译器**：`/usr/bin/g++` (`GCC 15.2.0`) 或 `$ROCM_PATH/lib/llvm/bin/amdclang++` (**`AMD Clang 24`**)
  - **HIP 设备编译器**：`/opt/rocm/core-10.2/lib/llvm/bin/amdclang++`（即 `clang-24`，内置头文件位于 `/opt/rocm/core-10.2/lib/llvm/lib/clang/24/include/amdgpuintrin.h`）
- **CMake `enable_language(HIP)` 标准命令（强制硬 `RPATH` 防 `/usr` ROCm 7.1 串库）**：
  ```bash
  export ROCM_PATH=/opt/rocm/core-10.2
  export PATH="$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/amdclang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
    -DCMAKE_BUILD_RPATH="/opt/rocm/core-10.2/lib;/opt/rocm/core-10.2/lib/llvm/lib" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--disable-new-dtags"
  cmake --build build -j20
  ```
  > **串库门禁**：因为 `/usr/lib/x86_64-linux-gnu` 下仍存在 ROCm 7.1 的 `libamdhip64.so.7.1`，所有 Excalibur 可执行文件必须启用 `--disable-new-dtags`（写入 `DT_RPATH` 而非 `DT_RUNPATH`），并通过 `ldd` 校验 `libamdhip64.so` / `libhsa-runtime64.so` / `libhipblaslt.so` **100% 指向 `/opt/rocm/core-10.2/lib/`**。
- **Python & `gguf-py` 环境**：
  - Python 虚拟环境：`python3`（venv，`PYTHONPATH=$LLAMA_CPP_DIR/gguf-py` 提供 `v0.19.0` `QWEN4EXP` 张量定义）

### 5.3 ROCm 10.2.0 相比旧版参考运行时 (ROCm 7.1) 解锁的四大技术升级

1. **编译器跨三代升级（Clang 21 → AMD Clang 24 `gfx1101` 后端）**：
   - 受益于 LLVM 24 对 RDNA3 Wave32 的寄存器分配、`s_waitcnt` 访存计数消减与 WMMA 流水调度优化，更易在复杂融合核（如 32 头寄存器常驻 GDN 核）中达成 **`ScratchSize == 0`**。
2. **原生 `gfx1101` `hipBLASLt 10.2` 解锁：确立「量化手写 `iu8` WMMA + 稠密 `BF16` 实测赛马」双轨准则**：
   - `amdrocm-blas10.2-gfx1101` 原生携带 `gfx1101` 预编译 TensileLite 汇编核（`lib/hipblaslt/library/gfx1101/TensileLibrary_BB_BB_*_Type_BB_HPA_*_gfx1101.co`）与 `origami` 解析选核器。
   - **量化 `Q8_0S`（占全模型 91.9% 权重，含 256 专家 Grouped MoE 与 `output.weight`）**：通用 BLAS 无法原生处理 32 元素块缩放，**100% 坚持手写 Clang 24 Wave32 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` + `__builtin_amdgcn_sdot4`**。
   - **纯稠密 `BF16` Prefill 大矩阵（`attn_qkv_gate`、`attn_q`、`ssm_out`、`attn_output`、`shexp`）**：不再因旧环境缺头文件而盲目排斥 `hipBLASLt`——在 `M0.2` 与 `M6.1` 中将 **`hipBLASLt 10.2 (gfx1101 FP32 HPA)`** 与 **手写 `wmma_bf16_gemm.hip` (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`)** 同场实测对决，在满足 `llama.cpp` 精度门禁前提下**谁实测 TFLOPS 高就选谁**！
3. **`libhipcxx` (`<hip/atomic>`) + `rocPRIM / hipCUB / rocWMMA / hipThreads 10.2` 原语齐全**：
   - GPU↔CPU 零同步门铃可直接使用标准 `<hip/atomic>` 中的 `hip::atomic_ref<uint32_t, hip::thread_scope_system>`（`acquire`/`release` 系统域原子操作），配合 ROCm 10.2 增强的 HIP Graph 捕获与大块 H2D Staging DMA 优化。
4. **`rocprofv3` + `rocprofiler-compute` + `amd-smi` 硬件级剖析闭环**：
   - 包含 ROCm 10.x 针对 `gfx11xx` 硬件性能计数器卡死的修复；编译期继续强制 `-Rpass-analysis=kernel-resource-usage`（`ScratchSize == 0`）与 `$ROCM_PATH/lib/llvm/bin/llvm-objdump` 静态审查，运行期直接使用 **`rocprofv3`** 实测 SQ Wave 并发度、LDS Bank Conflict、**64 MiB MALL (Infinity Cache) 命中率** 与 HIP Graph 核间空隙。

---

## 6. 硬件遥测接口与本机参考资产路径

- **双层硬件遥测体系（零开销常驻 `/sys` + 官方 `amd-smi` / `rocprofv3`）**：
  - 常驻微秒级零开销遥测：`/sys/class/drm/card1/device/{mem_info_vram_used,mem_info_gtt_used,pp_dpm_sclk}` 与 `hwmon/hwmon*/{temp1_input,temp2_input,power1_average}`（保持 **`GTT < 64 MiB` 零溢出**）。
  - 官方管理与深度剖析接口：`/opt/rocm/core-10.2/include/amd_smi/amdsmi.h`（`libamd_smi.so`）及 CLI `/opt/rocm/core-10.2/bin/rocprofv3`。
  - CPU 周期级计时：`__rdtsc()` + `clock_gettime(CLOCK_MONOTONIC_RAW)`；GPU 内核计时：`hipEventElapsedTime` + 设备端 `wall_clock64()` / `s_memrealtime`。
- **本机 `llama.cpp` 唯一数值真值源（Reference Oracle）**：
  - 未修改干净上游源码树：**`$LLAMA_CPP_DIR`**（commit `2d0c982a46b9`，`0` 改动，含完整 `src/models/qwen4exp.cpp`；M0 阶段直接在干净的 `$LLAMA_CPP_DIR/build` 增量编译 `llama-cli`、`llama-eval-callback` 与 `llama-perplexity` 作为纯净真值导出器）。
- **显卡独占操作规范**：
  - 跑任何独占 GPU 测试或申请 32 GiB 静态大页前，先停止常驻 GPU 推理服务以释放 16 GiB VRAM 与 `16,500` 个 2 MiB 静态大页（确认 `/proc/meminfo` 中 `HugePages_Free == 16500`）；测试结束后按需恢复服务（主机专属命令见本地 `LOCAL_ENV.md`）。
