# Excalibur Machine Environment Survey (`ENV_REPORT.md`)

**Target Host**: `fengqiao-ai-pc` (`Ubuntu 26.04.1 LTS`, `Linux 7.0.0-48-generic x86_64`, `PREEMPT_DYNAMIC`)  
**Hardware Target**: Single-machine dedicated build for **AMD Radeon RX 7800 XT (`gfx1101`)** + **Intel Core i5-14600KF** + **~96 GB DDR4**  
**Survey Date**: 2026-12-16 (strictly read-only inspection; production `strata-headless-q8-512k.service` active during capture)

---

## 1. Toolchain & Software Stack

### 1.1 ROCm Installation Layout (Ubuntu Native `/usr` FHS + User Shim)
ROCm is **not** installed under `/opt/rocm`. Instead, Ubuntu 26.04's native ROCm 7.1 packages are installed directly into `/usr`:
- **`ROCM_PATH` / `HIP_PATH`**: `/usr`
- **HIP Version**: `7.1.52801-9999` (`rocm 7.1.0-0ubuntu6`, `rocm-dev 7.1.0-0ubuntu6`, `hipcc 7.1.1+dfsg-0ubuntu1`, `libamdhip64-dev 7.1.0-0ubuntu2`, `libhsa-runtime-dev 7.1.0+dfsg-0ubuntu9`, `rocm-device-libs-21 7.1.1+dfsg-0ubuntu1`, `libamd-comgr-dev 7.1.1+dfsg-0ubuntu1`, `libdrm-amdgpu1 2.4.134-3~ubuntu0.26.04.1`)
- **HSA Runtime**: Runtime `1.1` (Ext `1.14`), `libhsa-runtime64.so.1.18.0`, `ROCk` kernel module loaded (`XNACK: NO`, `DMAbuf: YES`, `VMM: YES`)
- **CMake Compatibility Shim (`/home/fengqiao/rocm-shim`)**: Pre-existing user directory that reconstructs an `/opt/rocm`-style prefix for CMake's `enable_language(HIP)`:
  - `amdgcn -> /usr/lib/llvm-21/lib/clang/21/amdgcn`
  - `lib64 -> /usr/lib/x86_64-linux-gnu`
  - `lib/llvm-21 -> /usr/lib/llvm-21`
  - `lib/llvm/bin/clang++` (wrapper around Clang 21 used as `CMAKE_HIP_COMPILER` in existing Avalon builds)
  - `include -> /home/fengqiao/rocm-shim/include-real` and `lib/cmake`

### 1.2 Compilers & Build Tools

| Tool | Status / Version | Exact Path & Notes |
|---|---|---|
| `hipcc` | **7.1.52801-9999** (Clang **21.1.8**) | `/usr/bin/hipcc` -> `/usr/lib/llvm-21/bin` (`amdgcn` target enabled, default host CPU `raptorlake`) |
| `clang-21` / `clang++-21` | **21.1.8** (`6ubuntu1`) | `/usr/bin/clang-21`, `/usr/bin/clang++-21`, `/usr/lib/llvm-21/bin/clang++` (unversioned `clang` & `amdclang++` not in `PATH`) |
| `gcc` / `g++` | **15.2.0** (`15.2.0-16ubuntu1`) | `/usr/bin/gcc`, `/usr/bin/g++` (C++20/23, OpenMP 4.5) |
| `cmake` | **4.5.1** | `/home/fengqiao/.local/bin/cmake` (`~/.local/lib/python3.14/site-packages/cmake/data/bin/cmake`); **not** in `/usr/bin` — must add `~/.local/bin` to `PATH` |
| `make` (`gmake`) | **4.4.1** | `/usr/bin/make`, `/usr/bin/gmake` |
| `ninja` | **MISSING** | Not installed (`ninja-build 1.13.2-1` in apt cache, or installable user-local via `pip install ninja`) |
| `ccache` | **MISSING** | Not installed |
| `git` | **2.53.0** | `/usr/bin/git` |

### 1.3 ROCm Libraries, Headers & Profiling Tools

- **Installed in `/usr/include` & `/usr/lib/x86_64-linux-gnu`**:
  - **Core HIP/HSA**: `<hip/hip_runtime.h>`, `<hip/hip_fp16.h>`, `<hip/hip_bf16.h>`, `<hsa/hsa.h>` (`libamdhip64.so.7.1.52801`, `libhiprtc.so.7.1.52801`, `libhiprtc-builtins.so.7.1.52801`, `libhsa-runtime64.so.1.18.0`, `libamd_comgr.so.3.0.0`)
  - **Compiler Intrinsics**: `/usr/lib/llvm-21/lib/clang/21/include/amdgpuintrin.h` — exposes native RDNA3 wave32 WMMA builtins (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, `_bf16_w32`, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, etc.)
  - **BLAS & Primitives**:
    - `rocBLAS` (`librocblas-dev 7.1.0-1ubuntu4`, `librocblas.so.5.1`): **Includes `gfx1101` precompiled kernel library** at `/usr/lib/x86_64-linux-gnu/rocblas/5.1.0/library/Kernels.so-000-gfx1101.hsaco` (+ Tensile `gfx1101` archives)
    - `hipBLAS` (`libhipblas-dev 7.1.0-0ubuntu5`, `libhipblas.so.3.1`)
    - `rocPRIM` (`librocprim-dev 7.1.0-0ubuntu5`, `/usr/include/rocprim`) & `hipCUB` (`libhipcub-dev 7.1.0-0ubuntu3`, `/usr/include/hipcub`)
    - Also installed: `hipfft`/`rocfft`, `hiprand`/`rocrand`, `hipsolver`/`rocsolver`, `hipsparse`/`rocsparse`, `rocalution`, `librocm-smi-dev` (`librocm_smi64.so.7.8`), `/usr/include/roctracer`
- **NOT Installed in `/usr`**:
  - **`hipBLASLt`**: `libhipblaslt-dev` is **not** installed system-wide (only a private runtime `libhipblaslt.so.1` without headers exists inside `~/.local/share/strata/components/shapes/q4_lite/engine/0.1.79-linux-x86_64-hip-rx7900/`).
  - **`rocWMMA`**: `librocwmma-dev` (`/usr/include/rocwmma`) is **not** installed (use Clang 21 `__builtin_amdgcn_wmma_*` intrinsics directly).
- **ROCm CLI & Profiling Tools**:
  - **Present**: `/usr/bin/rocminfo`, `/usr/bin/roc-obj` (plus `/usr/lib/llvm-21/bin/llvm-objdump` / `llvm-readobj` for `.hsaco` ISA & VGPR inspection), `/usr/bin/hipconfig`, `/usr/bin/hipify-perl`.
  - **Missing**: `rocprofv3`, `rocprof`, `rocprofv2`, `rocprof-compute` (`omniperf`), `rocprof-sys-run` (`omnitrace`), `rocgdb`, `rocm-smi` CLI, `amd-smi` CLI.

### 1.4 Python & Host Profiling Utilities

- **Python Environments**:
  - `/usr/bin/python3` (`Python 3.14.4`): Base system interpreter; no `numpy`/`torch`/`gguf` in default site-packages.
  - **`/home/fengqiao/venv/bin/python3` (`Python 3.14.4`)**: Has **`numpy 2.5.4`** and **`torch 2.14.1+rocm7.2`**.
  - `/home/fengqiao/.local/share/strata/components/control/0.1.79/python/bin/python3.12` (`Python 3.12.15`): Has `numpy 2.5.3`.
  - **`gguf` Python package**: Source tree at **`/data/Avalon-custom/gguf-py`** (and `/data/Avalon-latest/gguf-py`), version **`0.19.0`** with `LLM_ARCH.QWEN4EXP` and `HC_*` hyper-connection tensor definitions; directly usable via `PYTHONPATH=/data/Avalon-custom/gguf-py /home/fengqiao/venv/bin/python3`.
- **System / Performance Tools**:
  - `perf`: `/usr/bin/perf` (`7.0.14`), **`/proc/sys/kernel/perf_event_paranoid = 4`** (blocks unprivileged hardware PMU events).
  - `numactl`: `/usr/bin/numactl` installed. `likwid-*`, `hwloc-ls`/`lstopo`, and McCalpin `stream` are **not** installed (`/usr/bin/stream` is ImageMagick).
  - `sudo`: Non-interactive `sudo -n` is **unavailable** (`interactive authentication is required`, except `NOPASSWD: /usr/local/sbin/llm-profile-mem`).

### 1.5 Official AMD ROCm 10.2.0 Repository (`amdrocm-stable.sources`) — Selected Excalibur Target
- **Pre-configured APT Source**: `/etc/apt/sources.list.d/amdrocm-stable.sources` (`https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/`, suite `stable`, signed by `/etc/apt/keyrings/amdrocm.gpg`).
- **Latest Official Release Available**: **ROCm 10.2.0 (`10.2.0-2`, TheRock modular packages)**, installing into **`/opt/rocm/core-10.2/`** with **`0` package upgrades and `0` conflicts/removals** against `/usr` ROCm 7.1 (`apt-get -s install` verified; `/` has `80 GiB` free).
- **Verified `.deb` Contents for `gfx1101`**:
  - `amdrocm-llvm10.2` / `amdrocm-llvm-dev10.2`: **AMD Clang 24** (`/opt/rocm/core-10.2/lib/llvm/bin/{amdclang++,clang-24,llvm-objdump}`, `/opt/rocm/core-10.2/lib/llvm/lib/clang/24/include/amdgpuintrin.h`).
  - `amdrocm-runtime10.2` / `amdrocm-runtime-dev10.2`: HIP/HSA 10.2 headers & first-party CMake configs (`/opt/rocm/core-10.2/lib/cmake/{hip,hip-lang,hsa-runtime64}`).
  - `amdrocm-blas-dev10.2` + `amdrocm-blas10.2-gfx1101`: Native `gfx1101` `hipBLASLt` (`lib/hipblaslt/library/gfx1101/TensileLibrary_BB_BB_*_Type_BB_HPA_*_gfx1101.co` + `origami`) and `rocBLAS`.
  - `amdrocm-ccl-dev10.2` + `amdrocm-threads10.2`: `rocWMMA`, `rocPRIM`, `hipCUB`, `libhipcxx` (`<hip/atomic>`), `rocThrust`, `hipThreads`.
  - `amdrocm-amdsmi10.2` + `amdrocm-profiler10.2`: `amd-smi`, `rocprofv3`, `rocprofiler-compute`, `rocprofiler-systems`, `rocpd2summary`.

---

## 2. GPU Architecture & Telemetry (`gfx1101` — AMD Radeon RX 7800 XT)

| Property | Value | Source |
|---|---|---|
| Marketing Name / ASIC | **AMD Radeon RX 7800 XT** (Navi 32 XT, PCI `1002:747e` rev `c8`) | `rocminfo`, `lspci` |
| PCIe BDF / DRM Node | `0000:03:00.0` (`/sys/class/drm/card1/device`), HSA Agent 2 (`Node 1`) | `sysfs`, `rocminfo` |
| Offload ISA Target | `amdgcn-amd-amdhsa--gfx1101` (also supports `gfx11-generic`) | `rocminfo` |
| Compute Topology | **60 CUs** (**30 WGPs**) = 3 Shader Engines × 2 Shader Arrays/SE × 10 CUs/SA | `rocminfo` |
| SIMDs & Wavefront | **2 SIMDs/CU**, **Wavefront Size = 32 (`wave32`)**, Max 32 waves/CU (1024 work-items/CU, max WG 1024) | `rocminfo` |
| Matrix / FP16 Capabilities | `Fast F16: TRUE`; RDNA3 wave32 WMMA (`16x16x16` FP16/BF16->FP32, IU8/IU4->INT32) | `rocminfo`, ISA |
| LDS (Group Memory) | **64 KiB** (`65,536` B) max allocatable per workgroup/CU (128 KiB physical per 2-CU WGP) | `rocminfo` |
| GPU Cache Hierarchy | **L1 (L0 vector)**: `32 KiB`/CU (`128 B` line) · **L2**: `4,096 KiB` (**4 MiB**) · **L3 / Infinity Cache (MALL)**: `65,536 KiB` (**64 MiB**) | `rocminfo` |
| Shader Clock (`SCLK`) | Active DPM state 1: **`2581 MHz *`** (`hwmon`: `2579 MHz`; states: `500`, `2581*`, `2213 MHz`; `rocminfo` base max `2213 MHz`) | `sysfs_gpu` |
| Memory Clock (`MCLK`) | Active DPM state 3: **`1218 MHz *`** (19.488 Gbps GDDR6 × 256-bit = **623.6 GB/s** peak theoretical BW) | `sysfs_gpu` |
| Fabric / SoC Clocks | `FCLK`: **`1950 MHz *`** (states `601..2301 MHz`) · `SOCCLK`: **`1285 MHz *`** (max `1500 MHz`) | `sysfs_gpu` |
| DPM & Power Profile | `power_dpm_force_performance_level = manual`, `pp_power_profile_mode = 5 (COMPUTE*)` | `sysfs_gpu` |
| Power Cap & Live Power | **`244 W`** (`power1_cap` = `power1_cap_max` = `244 W`, raised from `228 W` default); live `180 W` (`44°C` edge / `60°C` hotspot / `70°C` mem) | `hwmon6` |
| Total VRAM | **`17,163,091,968` B** (**`16,368.0 MiB`** / **`15.984 GiB`**; HSA coarse/fine pools report `16,760,832 KiB`, rec. granule `2 MiB`) | `sysfs`, `rocminfo` |
| Currently Used VRAM | **`17,107,144,704` B** (**`16,314.6 MiB`**, **99.67% used** by live `strata` service; only `53.4 MiB` free until `strata` stops) | `sysfs_gpu` |
| Resizable BAR (CPU-Visible VRAM) | **16 GiB Full ReBAR ACTIVE**: PCI Region 0 = `16G` (`0x4000000000`, 64-bit prefetchable); `mem_info_vis_vram_total = 17,163,091,968` (**100%** visible) | `lspci`, `sysfs_gpu` |
| GTT (GPU-Accessible Host RAM) | Total **`49,323,884,544` B** (**`47,038.9 MiB`** / **`45.94 GiB`**); currently used `37,117,952` B (`35.4 MiB`) | `sysfs_gpu` |
| PCIe Link Speed & Width | **`16.0 GT/s x16`** (PCIe **Gen 4.0 x16**, ~31.5 GB/s unidirectional raw payload; `current` == `max`) | `sysfs_gpu` |
| Host Coherency | `Coherent Host Access: FALSE`, `IOMMU Support: None` (`iommu=pt` passthrough) | `rocminfo` |

---

## 3. CPU & Core Topology Map (Intel Core i5-14600KF)

- **Processor**: `Intel(R) Core(TM) i5-14600KF` (Raptor Lake-S Refresh, Family `6`, Model `183`, Stepping `1`, Microcode `0x137`)
- **Counts**: **14 physical cores** (**6 P-cores** + **8 E-cores**), **20 logical CPUs** (`0..19`), Socket 0, NUMA Node 0
- **Frequency Scaling**: `intel_pstate` (`no_turbo = 0`, governor `powersave`, `energy_performance_preference = performance` on all 20 logical CPUs)

### 3.1 Exact Logical CPU ID & Cache Sharing Map

| Core Type / Cluster | Physical Core (`core_id`) | Logical CPU(s) | SMT Siblings | Base / Max Freq | L1d / L1i (per core) | Dedicated / Shared L2 | Shared L3 |
|---|---|---|---|---|---|---|---|
| **P-Core 0** (`cpu_core`) | `0` | **`0, 1`** | `(0, 1)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#0`, shared `0-1`) | 24 MiB (`0-19`) |
| **P-Core 1** (`cpu_core`) | `4` | **`2, 3`** | `(2, 3)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#1`, shared `2-3`) | 24 MiB (`0-19`) |
| **P-Core 2** (`cpu_core`) | `8` | **`4, 5`** | `(4, 5)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#2`, shared `4-5`) | 24 MiB (`0-19`) |
| **P-Core 3** (`cpu_core`) | `12` | **`6, 7`** | `(6, 7)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#3`, shared `6-7`) | 24 MiB (`0-19`) |
| **P-Core 4** (`cpu_core`) | `16` | **`8, 9`** | `(8, 9)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#4`, shared `8-9`) | 24 MiB (`0-19`) |
| **P-Core 5** (`cpu_core`) | `20` | **`10, 11`** | `(10, 11)` | 3.50 / **5.30 GHz** | 48 KiB / 32 KiB | **2 MiB** (`L2#5`, shared `10-11`) | 24 MiB (`0-19`) |
| **E-Cluster 0** (`cpu_atom`) | `24, 25, 26, 27` | **`12, 13, 14, 15`** | None (1T/core) | 2.60 / **4.00 GHz** | 32 KiB / 64 KiB | **4 MiB** (`L2#6`, shared `12-15`) | 24 MiB (`0-19`) |
| **E-Cluster 1** (`cpu_atom`) | `28, 29, 30, 31` | **`16, 17, 18, 19`** | None (1T/core) | 2.60 / **4.00 GHz** | 32 KiB / 64 KiB | **4 MiB** (`L2#7`, shared `16-19`) | 24 MiB (`0-19`) |

- **Pinning Fast-Reference**:
  - **6 Primary P-core physical threads (1T/core)**: `0, 2, 4, 6, 8, 10` (SMT siblings: `1, 3, 5, 7, 9, 11`)
  - **14 Full Physical Cores (6P + 8E, zero SMT contention)**: `0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19`
- **Cache Associativity & Line Size** (`64 B` coherency line across all levels):
  - P-core L1d `48 KiB` (12-way), L1i `32 KiB` (8-way), L2 `2048 KiB` (16-way); E-core L1d `32 KiB` (8-way), L1i `64 KiB` (8-way), L2 `4096 KiB`/4-core module (16-way)
  - Aggregate: `544 KiB` L1d (14 inst), `704 KiB` L1i (14 inst), `20 MiB` L2 (8 inst), **`24 MiB` (`24,576 KiB`, 12-way) shared Unified L3**

### 3.2 CPU ISA Flags
- **Supported SIMD / Dot-Product / Bit / Wait Extensions**:
  - **`avx2`**, **`fma`**, **`f16c`**, **`avx_vnni`** (256-bit `vpdpbusd` / `vpdpwssd` INT8/INT16 dot-product on **both** P-cores and E-cores — primary workhorse for quantized CPU MoE GEMV!)
  - `bmi1`, `bmi2` (`pext`/`pdep`), `gfni`, `vaes`, `vpclmulqdq`, `sha_ni`
  - `movdiri`, `movdir64b` (64B streaming/direct stores), `clflushopt`, `clwb`, `waitpkg` (`umonitor`/`umwait`/`tpause` low-power user spin-wait), `serialize`, `pdpe1gb`
- **Explicitly ABSENT**: **No `avx512*`**, **No `amx*`** (fused off on consumer Raptor Lake).

---

## 4. Memory, Hugepages & Kernel Configuration

- **System RAM**: `96,335,716 kB` = **`94,077.8 MiB` (`91.87 GiB`)** OS-visible (`2 GiB` reserved by `crashkernel=64G-128G:2048M` out of 96 GB physical DDR4).
  - *DIMM hardware geometry*: `dmidecode` requires root (`sudo` blocked), so exact DDR4 MT/s and dual-channel rank timing must be characterized empirically via multi-threaded AVX2 read bandwidth benchmarks once Strata is stopped.
  - *Current snapshot (Strata running)*: `73 GiB` used (`20.27 GiB` `Mlocked`, `32.23 GiB` `Hugetlb`), `18.8 GiB` `MemAvailable`, `973 MiB` `MemFree`.
- **Static HugePages (`hugetlbfs`)**:
  - **2 MiB HugePages** (`/sys/kernel/mm/hugepages/hugepages-2048kB`, mounted at `/dev/hugepages` with `pagesize=2M`):
    - **`nr_hugepages = 16500`** (**`33,792,000 kB` = `33,000 MiB` = `32.227 GiB`** pre-reserved!).
    - Currently `free_hugepages = 178` (`356 MiB`) because Strata PID `2914093` holds `16,322` hugepages (`33,427,456 kB`); stopping Strata frees the entire **`32.23 GiB`** 2 MiB hugepage pool.
  - **1 GiB HugePages** (`/sys/kernel/mm/hugepages/hugepages-1048576kB`): Kernel & CPU (`pdpe1gb`) support 1 GiB pages, currently **`nr_hugepages = 0`**.
- **Transparent Huge Pages (THP)**:
  - `enabled = [madvise]`, `defrag = [defer+madvise]`, `shmem_enabled = [never]`, `khugepaged/defrag = 1` (kernel 7.0 mTHP sizes `16kB..2048kB` present).
- **Memlock, Swap & VM Sysctls**:
  - `ulimit -l` (`MEMLOCK`): **`unlimited`**
  - Swap: `/dev/nvme0n1p3` (`59.6 GiB` NVMe partition, `292.5 MiB` used); `vm.swappiness = 1`, `vm.zone_reclaim_mode = 0`, `vm.overcommit_memory = 0`.
- **NUMA & Kernel Command Line**:
  - **NUMA**: Single node (`node 0`, CPUs `0-19`, `94,077 MB`, distance `10`).
  - **`/proc/cmdline`**:
    `BOOT_IMAGE=/boot/vmlinuz-7.0.0-48-generic root=UUID=ab16e023-c3b2-4bca-9e26-59343812749d ro quiet splash iommu=pt pcie_aspm=off crashkernel=2G-4G:320M,4G-32G:512M,32G-64G:1024M,64G-128G:2048M,128G-:4096M`
    - **`iommu=pt`** (zero-overhead IOMMU DMA passthrough) and **`pcie_aspm=off`** (no PCIe link power-saving latency) are both active.

---

## 5. Existing `llama.cpp` / Avalon Reference Trees

All three trees track `https://github.com/freriadoc/Avalon` and include full **`LLM_ARCH_QWEN4EXP` (`"qwen4exp"`, `src/models/qwen4exp.cpp`)** support (hybrid full-attention + chunked gated delta-rule recurrence, `HC_*` hyper-connections, 256-expert MoE, indexer top-k, MTP):

| Path | Git Commit & Tree State | Build Config (`build/CMakeCache.txt`) | Built Binaries in `build/bin/` | `gguf-py` |
|---|---|---|---|---|
| **`/data/Avalon-latest`** | `2d0c982a46b944f021ef7b414eb073f3ff7f57e0` (`2026-12-11`), **clean** (`0` modified) | `Release`, `GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1101`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_MMQ_MFMA=ON`, `GGML_HIP_NO_VMM=ON` | `llama-server` + `libllama.so`, `libggml-hip.so`, `libggml-cpu.so`, `libmtmd.so` *(CLI/eval tools not built yet)* | `/data/Avalon-latest/gguf-py` (`v0.19.0`, has `QWEN4EXP`) |
| **`/data/Avalon-custom`** | `2d0c982a46b944f021ef7b414eb073f3ff7f57e0` (`2026-12-11`), **4 dirty files** (`ggml-cpu/arch/x86/quants.c`, `ggml-cpu.c`, `quants.h`, `ggml-cuda/moe-cache.cu`) | Same `Release`, `GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1101` | **Full suite**: **`llama-cli`**, **`llama-server`**, **`llama-eval-callback`**, **`llama-perplexity`**, **`llama-bench`**, `llama-batched-bench`, `llama-speculative`, `llama-gguf`, `llama-quantize`, `test-backend-ops`, `test-recurrent-state-rollback`, etc. | `/data/Avalon-custom/gguf-py` (`v0.19.0`, has `QWEN4EXP`) |
| `/home/fengqiao/Avalon` | `bd30fae` (older commit) | `Release`, `GGML_HIP=ON`, `gfx1101` | `llama-server` + shared libs only | `/home/fengqiao/Avalon/gguf-py` |

*(Note: Source for `llama-eval-callback` resides at `examples/eval-callback` in both `/data/Avalon-latest` and `/data/Avalon-custom`. If strict unmodified upstream reference dumps are needed, build `llama-eval-callback`/`llama-perplexity` in clean `/data/Avalon-latest` or inspect `git diff` in `/data/Avalon-custom` first.)*

---

## 6. Model Files Inventory

### 6.1 Primary Target: `/data/models/UD-Q8_K_XL/` (`Qwen4-35B-A3B-abliterated-UD-Q8_K_XL`)

| File / Subdirectory | Exact Size (Bytes) | Size (GiB / MiB) | Role & Structure |
|---|---:|---:|---|
| `Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf` | `40,530,169,952` | **37.747 GiB** | **Original GGUF Shard 1 of 2**: Full 40-layer model trunk + MoE experts + token embeddings/LM head (pre-split source) |
| `Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf` | `21,760,487,616` | **20.266 GiB** | **Original GGUF Shard 2 of 2**: Per-Layer Embeddings (**PLE**, passed as `--ple-gguf` in Strata; shard 1 + shard 2 = **58.013 GiB** complete 2-part GGUF) |
| `trunk40-UD-Q8_K_XL.gguf` | `38,811,802,752` | **36.146 GiB** | **Split 40-Layer Trunk GGUF**: Generated by `qwen4_split_gguf` from shard `00001-of-00002.gguf` (`trunk40-UD-Q8_K_XL.gguf.prepared.json`); standalone 40-layer trunk + 256 experts without shard-2/PLE |
| `expert-profile-40x256.bin` | `81,944` | **80.0 KiB** | Expert activation hotness table (`40 layers × 256 experts`) used for VRAM vs RAM expert cache placement |
| `mmproj-BF16.gguf` | `902,822,144` | **0.841 GiB** (`861.0 MiB`) | Multimodal vision encoder/projector in BF16 |
| `mtp-bf16/mtp-q8_0.gguf` | `962,348,928` | **0.896 GiB** (`917.8 MiB`) | **MTP Draft Block (GGUF)**: 1-layer Qwen4 MTP module (`fc_embedding`, `fc_hidden`, `hyper_connection_mixer`, `layers.0` self-attn w/ `640×2048` indexer, shared expert + `256` routed experts `2048×512`) quantized to Q8_0/BF16/F32 |
| `mtp-bf16/tensors/*.bin` (31 files) | ~`1,717,000,000` | **~1.599 GiB** | Raw BF16 checkpoint tensors for the MTP block (`mtp-inventory.md`, `mtp-manifest.json`, `verified.json`) |
| `mtp-rt/dense.bin` (+ `dense.txt`) | `69,106,688` | **65.91 MiB** | Strata runtime pre-packed MTP non-expert weights (29 Q8_0/BF16/F32 tensors with byte offsets in `dense.txt`) |
| `mtp-rt/experts.bin` (+ `experts.txt`) | `855,638,016` | **816.00 MiB** | Strata runtime pre-packed MTP experts (`256` experts × `3,342,336` B, Q8_0 `n_embd=2048, n_ff=512`) |
| `/data/models/packs/qwen4-35b-a3b-ud-q8_k_xl/dense.bin` | `3,619,836,416` | **3.371 GiB** | Strata pre-packed non-expert dense trunk blob (+ `index.txt`, `native_experts.txt`, `tokenizer/`) |

### 6.2 Other Qwen4 & Qwen3.8 Models on `/data`

- **`/data/models/UD-Q4_K_XL/`** (`Qwen4-35B-A3B` UD-Q4_K_XL):
  - `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`24,719,106,144` B = `23.021 GiB`), `00002-of-00002.gguf` (`11,520,258,240` B = `10.729 GiB`), `trunk40.gguf` (`24,125,226,112` B = `22.468 GiB`), `mmproj-BF16.gguf` (`0.841 GiB`), `mtp-rt/`.
- **`/data/models/UD-IQ3_XXS/`** (`Qwen4-35B-A3B` UD-IQ3_XXS):
  - `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (`17,214,963,808` B = `16.033 GiB`), `00002-of-00002.gguf` (`11,520,258,240` B = `10.729 GiB`), `Qwen4-35B-A3B-PLE-Q4.gguf` (`11,520,226,288` B = `10.729 GiB`), `trunk40-UD-IQ3_XXS.gguf` (`16,728,177,792` B = `15.579 GiB`), `mmproj-BF16.gguf` (`0.841 GiB`).
- **`/data/Avalon-models/`** (Avalon-formatted GGUFs):
  - `Qwen4-35B-A3B-Avalon-IQ4K-00001..00003-of-00003.gguf`: `12,340,568,928` + `11,427,773,088` + `15,360,344,256` B (**`36.441 GiB`** across 3 shards).
  - `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`2,006,806,176` B = `1.869 GiB`) and `MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf` (`926,117,632` B = `0.863 GiB`).
  - `Qwen3.8-Flash-Next-UD-Q4_K_XL/`: 4 shards (`10,946,618` + `49,720,539,552` + `32,803,030,176` + `28,800,138,432` B = **`103.688 GiB`**), `mmproj-F16.gguf` (`0.842 GiB`), `MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-nohead.gguf` (`1.216 GiB`).

---

## 7. Current Runtime Services & Disk Capacity

### 7.1 Filesystems & NVMe Storage
- **`/`** (`/dev/nvme0n1p2`, `NVME SSD 2TB`, `ROTA=0`): `137G` total, `50G` used, **`80G` free** (`39%`)
- **`/data`** (`/dev/nvme0n1p4`, `NVME SSD 2TB`, `ROTA=0`): `1.6T` total, `506G` used, **`1.1T` free** (`33%`) — **use `/data/Excalibur` (or `/data/excalibur`) for all code, builds, and scratch artifacts** (neither exists yet).
- *(Unmounted secondary NVMe `/dev/nvme1n1` `HS-SSD-C2000 pro 2048G` `1.9T` also present on bus; leave untouched.)*

### 7.2 Active Services & Listening Ports (`127.0.0.1`)

| Port | Systemd User Unit | State | Process(es) & Resource Footprint |
|---|---|---|---|
| **`8080`** | `ai-gateway.service` | **active (running)** | `uvicorn` (PID `2100`) — Unified AI API Gateway fronting `18080` & `18081` |
| **`18080`** | `strata-headless-q8-512k.service` | **active (running)** | `python3.12` controller (PID `2901946`) + `strata-vision` (PID `2914086`, `895 MiB` RSS) + **`strata` engine (PID `2914093`, `37.14 GiB` RSS, `31.88 GiB` Hugetlb, `16.31 GiB` VRAM, 24 threads)** |
| **`18081`** | `wemm-embed-3b.service` | **active (running)** | `uvicorn` (PID `2099`) — `WeMM-Embedding-Omni-3B` Q8_0 **pure-CPU** service (`0` VRAM) |
| *(none)* | `avalon-qwen3.8-q4.service` | `inactive (dead)` | Standby Avalon unit (managed via `/home/fengqiao/.local/bin/llm-switch`) |

---

## 8. Build / Dev Readiness & Engineering Risks for Excalibur

1. **Must Stop `strata-headless-q8-512k.service` Before Any GPU Run or Hugepage Allocation**:
   - Live Strata currently consumes **99.67% of VRAM (`16,315 / 16,368 MiB`)**, **98.9% of static 2 MiB hugepages (`16,322 / 16,500`)**, and **~62.7 GiB cgroup RAM**. Once stopped (when authorized for benchmark/test phases), the full `15.98 GiB` VRAM and `32.23 GiB` pre-allocated 2 MiB `hugetlbfs` pool become immediately usable without root.
2. **Ubuntu `/usr` ROCm Layout & CMake Setup (`PATH` + `rocm-shim`)**:
   - Non-interactive SSH shells do **not** have `~/.local/bin` in `PATH`, hiding `cmake 4.5.1`. Build scripts must `export PATH="$HOME/.local/bin:$PATH"`.
   - Direct CLI compilation works cleanly via `/usr/bin/hipcc -std=c++20 -O3 --offload-arch=gfx1101`. For CMake `enable_language(HIP)`, set `-DCMAKE_HIP_COMPILER=/home/fengqiao/rocm-shim/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1101` (proven working with `g++ 15.2.0` host C++20 in `/data/Avalon-custom`).
   - Since `ninja` is missing and `sudo` is unavailable, either use `-G "Unix Makefiles"` (`make -j20`) or install `ninja` into `/home/fengqiao/venv/bin` (`pip install ninja`).
3. **No `rocWMMA` or `hipBLASLt` Headers Installed — Write Direct Wave32 WMMA + Custom Kernels**:
   - Do **not** include `<rocwmma/rocwmma.hpp>` or `<hipblaslt/hipblaslt.h>`. Target `gfx1101` directly using Clang 21's built-in RDNA3 wave32 intrinsics (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, `_bf16_w32`, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`), which also eliminates rocWMMA wrapper abstraction overhead and gives exact lane-to-matrix layout control. (`librocblas-dev` with `gfx1101` kernels *is* available in `/usr` if needed as a large-batch FP16/BF16 GEMM baseline).
4. **Telemetry & Kernel Profiling Without `rocprofv3` / `rocm-smi` / `perf` PMUs**:
   - With `rocprof*` missing and `perf_event_paranoid = 4` (no passwordless `sudo`), Excalibur must build first-class self-instrumentation into its test/bench harness:
     - **GPU**: `hipEventElapsedTime` + device shader cycle counters, `-save-temps` / `llvm-objdump-21` + `-Rpass-analysis=kernel-resource-usage` for static VGPR/SGPR/LDS/scratch spill verification (zero-spill gate!), and `/sys/class/drm/card1/device/{mem_info_*,hwmon/hwmon6/*}` (or `librocm_smi64.so`) for live VRAM, GTT, clocks, and power.
     - **CPU**: `rdtsc` / `CLOCK_MONOTONIC_RAW` across explicit cache/DRAM working-set sweeps.
5. **Hybrid Raptor Lake Thread Pinning & AVX-VNNI**:
   - Never use unpinned thread pools across 6 SMT P-cores (`0-11`, 5.3 GHz, 2 MiB L2/core) and 8 non-SMT E-cores (`12-19`, 4.0 GHz, 4 MiB L2/4-core cluster). Pin CPU MoE worker threads explicitly (`pthread_setaffinity_np`) to physical cores (`0,2,4,6,8,10` + `12..19`) with asymmetric work-stealing or dynamic chunking so slower E-cores never straggle P-cores, leaving P-core HT siblings (`1,3,5,7,9,11`) free or dedicated to async PCIe staging/control. Compile CPU kernels with `-march=raptorlake` (`AVX2 + FMA + F16C + AVX-VNNI + BMI2 + WAITPKG`).
6. **RDNA3 Memory Management Quirks**:
   - `Coherent Host Access` is `FALSE` and Avalon explicitly sets `GGML_HIP_NO_VMM=ON` on `gfx1101`. Prefer standard `hipMalloc` for persistent VRAM arenas, `hipHostMalloc` (`hipHostMallocNonCoherent` / pinned) + async `hipMemcpyAsync` on dedicated SDMA streams over PCIe 4.0 x16 (`iommu=pt`), and benchmark direct CPU writes to the **16 GiB Resizable BAR** (`hipMalloc` device pointer / host-visible VRAM) vs `hipHostMalloc` + SDMA for small per-step control/expert transfers.
