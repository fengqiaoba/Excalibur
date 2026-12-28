cmake_minimum_required(VERSION 3.25)

# Lock strictly to ROCm 10.2.0 (/opt/rocm/core-10.2) and gfx1101 (RX 7800 XT)
if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
        set(ROCM_PATH "/opt/rocm/core-10.2")
    endif()
endif()

list(PREPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER "${ROCM_PATH}/lib/llvm/bin/amdclang++")
endif()

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1101")
endif()

project(Excalibur VERSION 0.1.0 LANGUAGES CXX HIP)

if(NOT "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "gfx1101")
    message(FATAL_ERROR "Excalibur is strictly locked to gfx1101 (got ${CMAKE_HIP_ARCHITECTURES})")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Hard DT_RPATH isolation so binaries NEVER resolve /usr/lib/x86_64-linux-gnu ROCm 7.1 .so
set(XCAL_ROCM_RPATH_LIST "${ROCM_PATH}/lib;${ROCM_PATH}/lib/llvm/lib")
set(XCAL_ROCM_RPATH_COLON "${ROCM_PATH}/lib:${ROCM_PATH}/lib/llvm/lib")
set(CMAKE_BUILD_RPATH "${XCAL_ROCM_RPATH_LIST}")
set(CMAKE_INSTALL_RPATH "${XCAL_ROCM_RPATH_LIST}")
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)

find_package(Threads REQUIRED)
find_package(hip REQUIRED)
find_package(libhipcxx REQUIRED)
find_package(hipblaslt REQUIRED)
find_package(rocblas REQUIRED)
find_package(amd_smi REQUIRED)

function(xcal_configure_target tgt)
    target_include_directories(${tgt} PUBLIC "${PROJECT_SOURCE_DIR}/include")
    # Force -isystem /opt/rocm/core-10.2/include BEFORE /usr/include (and deduplicating
    # Clang HIP driver's late -idirafter) so legacy /usr/include/hip/* (ROCm 7.1) is NEVER used!
    target_compile_options(${tgt} PUBLIC
        "-isystem" "${ROCM_PATH}/include"
        $<$<COMPILE_LANGUAGE:HIP>:--rocm-path=${ROCM_PATH}>
    )
    target_compile_options(${tgt} PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        $<$<CONFIG:Release>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-march=raptorlake>
        $<$<COMPILE_LANGUAGE:HIP>:-Xarch_host;-march=raptorlake;-Rpass-analysis=kernel-resource-usage>
    )
    target_link_options(${tgt} PUBLIC
        "-L${ROCM_PATH}/lib"
        "-Wl,-rpath,${XCAL_ROCM_RPATH_COLON}"
        "-Wl,--disable-new-dtags"
    )
endfunction()

# Core host runtime & telemetry library
set(XCAL_CORE_SOURCES
    src/core/telemetry.cpp
)
if(EXISTS "${PROJECT_SOURCE_DIR}/src/core/memory_arena.cpp")
    list(APPEND XCAL_CORE_SOURCES src/core/memory_arena.cpp)
endif()
if(EXISTS "${PROJECT_SOURCE_DIR}/src/core/pack_loader.cpp")
    list(APPEND XCAL_CORE_SOURCES src/core/pack_loader.cpp)
endif()
if(EXISTS "${PROJECT_SOURCE_DIR}/src/core/tokenizer.cpp")
    list(APPEND XCAL_CORE_SOURCES src/core/tokenizer.cpp)
endif()
if(EXISTS "${PROJECT_SOURCE_DIR}/src/runtime/expert_cache.cpp")
    list(APPEND XCAL_CORE_SOURCES src/runtime/expert_cache.cpp)
endif()
if(EXISTS "${PROJECT_SOURCE_DIR}/src/server/http_protocol.cpp")
    list(APPEND XCAL_CORE_SOURCES src/server/http_protocol.cpp)
endif()
foreach(_cpu_src
    src/cpu/cpu_pool.cpp
    src/cpu/vnni_q8_moe.cpp
    src/cpu/host_embd_ple.cpp
)
    if(EXISTS "${PROJECT_SOURCE_DIR}/${_cpu_src}")
        list(APPEND XCAL_CORE_SOURCES ${_cpu_src})
    endif()
endforeach()

add_library(xcal_core STATIC ${XCAL_CORE_SOURCES})
xcal_configure_target(xcal_core)
target_link_libraries(xcal_core PUBLIC
    Threads::Threads
    hip::host
    amd_smi
)

# M0.1: ROCm 10.2.0 / Clang 24 / gfx1101 / Raptor Lake / Hard-RPATH smoke self-test
if(EXISTS "${PROJECT_SOURCE_DIR}/bench/smoke_gfx1101.hip")
    add_executable(smoke_gfx1101 bench/smoke_gfx1101.hip)
    xcal_configure_target(smoke_gfx1101)
    target_link_libraries(smoke_gfx1101 PRIVATE
        xcal_core
        hip::device
        libhipcxx::libhipcxx
        roc::hipblaslt
    )
endif()

# M0.2: Hardware ceiling roofline benchmark suite
if(EXISTS "${PROJECT_SOURCE_DIR}/bench/bench_roofline.hip")
    add_executable(bench_roofline bench/bench_roofline.hip)
    xcal_configure_target(bench_roofline)
    target_link_libraries(bench_roofline PRIVATE
        xcal_core
        hip::device
        libhipcxx::libhipcxx
        roc::hipblaslt
    )
endif()

# M0.4: .xcal zero-copy de-interleaved weight packer & lossless roundtrip verification test
if(EXISTS "${PROJECT_SOURCE_DIR}/tools/xcal_pack.cpp")
    add_executable(xcal_pack tools/xcal_pack.cpp)
    xcal_configure_target(xcal_pack)
    target_include_directories(xcal_pack PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(xcal_pack PRIVATE xcal_core)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_xcal_pack.cpp")
    add_executable(test_xcal_pack tests/test_xcal_pack.cpp)
    xcal_configure_target(test_xcal_pack)
    target_include_directories(test_xcal_pack PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_xcal_pack PRIVATE xcal_core)
endif()

# M1.1: CPU AVX-VNNI MoE + heterogeneous 5P+8E thread pool + async PLE verification & roofline gate
if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_cpu_vnni.cpp")
    add_executable(test_cpu_vnni tests/test_cpu_vnni.cpp)
    xcal_configure_target(test_cpu_vnni)
    target_include_directories(test_cpu_vnni PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_cpu_vnni PRIVATE xcal_core)
endif()

# M1.2+: GPU gfx1101 Wave32 kernel library, ABBA multi-arm probe & operator parity suite
set(XCAL_HIP_SOURCES)
foreach(_hip_src
    src/hip/hc_kernels.hip
    src/hip/gemv_decode.hip
    src/hip/moe_route_merge.hip
    src/hip/ple_kernels.hip
    src/hip/gdn_decode.hip
    src/hip/qsa_decode.hip
    src/hip/vision_vit.hip
    src/hip/gpu_sampler.hip
    src/hip/prefill/wmma_bf16_gemm.hip
    src/hip/prefill/wmma_iu8_moe.hip
    src/hip/prefill/gdn_chunk64.hip
    src/hip/prefill/qsa_prefill_fa2.hip
    src/runtime/state_manager.cpp
    src/runtime/engine.cpp
    src/runtime/mtp_drafter.cpp
)
    if(EXISTS "${PROJECT_SOURCE_DIR}/${_hip_src}")
        set_source_files_properties("${PROJECT_SOURCE_DIR}/${_hip_src}" PROPERTIES LANGUAGE HIP)
        list(APPEND XCAL_HIP_SOURCES ${_hip_src})
    endif()
endforeach()

if(XCAL_HIP_SOURCES)
    set(_xcal_hip_extra_cxx)
    if(EXISTS "${PROJECT_SOURCE_DIR}/src/runtime/prefix_cache.cpp")
        list(APPEND _xcal_hip_extra_cxx src/runtime/prefix_cache.cpp)
    endif()
    if(EXISTS "${PROJECT_SOURCE_DIR}/src/runtime/prefill_pipeline.cpp")
        list(APPEND _xcal_hip_extra_cxx src/runtime/prefill_pipeline.cpp)
    endif()
    if(EXISTS "${PROJECT_SOURCE_DIR}/src/runtime/vision_encoder.cpp")
        list(APPEND _xcal_hip_extra_cxx src/runtime/vision_encoder.cpp)
    endif()
    add_library(xcal_hip STATIC ${XCAL_HIP_SOURCES} ${_xcal_hip_extra_cxx})
    xcal_configure_target(xcal_hip)
    target_include_directories(xcal_hip PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(xcal_hip PUBLIC
        xcal_core
        roc::hipblaslt
        roc::rocblas
    )
    target_link_libraries(xcal_hip PRIVATE
        hip::device
        libhipcxx::libhipcxx
    )
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/bench/probe_kernels.hip" AND TARGET xcal_hip)
    add_executable(probe_kernels bench/probe_kernels.hip)
    xcal_configure_target(probe_kernels)
    target_include_directories(probe_kernels PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(probe_kernels PRIVATE
        xcal_hip
        hip::device
        libhipcxx::libhipcxx
    )
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_hip_ops.cpp" AND TARGET xcal_hip)
    add_executable(test_hip_ops tests/test_hip_ops.cpp)
    xcal_configure_target(test_hip_ops)
    target_include_directories(test_hip_ops PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_hip_ops PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_single_layer_gdn.cpp" AND TARGET xcal_hip)
    add_executable(test_single_layer_gdn tests/test_single_layer_gdn.cpp)
    xcal_configure_target(test_single_layer_gdn)
    target_include_directories(test_single_layer_gdn PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_single_layer_gdn PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_single_layer_qsa.cpp" AND TARGET xcal_hip)
    add_executable(test_single_layer_qsa tests/test_single_layer_qsa.cpp)
    xcal_configure_target(test_single_layer_qsa)
    target_include_directories(test_single_layer_qsa PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_single_layer_qsa PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_single_layer.cpp" AND TARGET xcal_hip)
    add_executable(test_single_layer tests/test_single_layer.cpp)
    xcal_configure_target(test_single_layer)
    target_link_libraries(test_single_layer PRIVATE xcal_core)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_runtime_foundations.cpp" AND TARGET xcal_hip)
    set_source_files_properties("${PROJECT_SOURCE_DIR}/tests/test_runtime_foundations.cpp"
                                PROPERTIES LANGUAGE HIP)
    add_executable(test_runtime_foundations tests/test_runtime_foundations.cpp)
    xcal_configure_target(test_runtime_foundations)
    target_include_directories(test_runtime_foundations PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_runtime_foundations PRIVATE
        xcal_hip
        hip::device
        libhipcxx::libhipcxx
    )
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_server_hydration.cpp" AND TARGET xcal_hip)
    add_executable(test_server_hydration
        tests/test_server_hydration.cpp
        src/server/server_backend.cpp
    )
    xcal_configure_target(test_server_hydration)
    target_include_directories(test_server_hydration PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_server_hydration PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_prefill_parity.cpp" AND TARGET xcal_hip)
    add_executable(test_prefill_parity tests/test_prefill_parity.cpp)
    xcal_configure_target(test_prefill_parity)
    target_include_directories(test_prefill_parity PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_prefill_parity PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_prefill_attn_gdn.cpp" AND TARGET xcal_hip)
    add_executable(test_prefill_attn_gdn tests/test_prefill_attn_gdn.cpp)
    xcal_configure_target(test_prefill_attn_gdn)
    target_include_directories(test_prefill_attn_gdn PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_prefill_attn_gdn PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_mtp_drafter.cpp" AND TARGET xcal_hip)
    add_executable(test_mtp_drafter tests/test_mtp_drafter.cpp)
    xcal_configure_target(test_mtp_drafter)
    target_include_directories(test_mtp_drafter PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_mtp_drafter PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_e2e_decode.cpp" AND TARGET xcal_hip)
    add_executable(test_e2e_decode tests/test_e2e_decode.cpp)
    xcal_configure_target(test_e2e_decode)
    target_include_directories(test_e2e_decode PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_e2e_decode PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_e2e_mtp.cpp" AND TARGET xcal_hip)
    add_executable(test_e2e_mtp tests/test_e2e_mtp.cpp)
    xcal_configure_target(test_e2e_mtp)
    target_include_directories(test_e2e_mtp PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_e2e_mtp PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_e2e_prefill.cpp" AND TARGET xcal_hip)
    add_executable(test_e2e_prefill tests/test_e2e_prefill.cpp)
    xcal_configure_target(test_e2e_prefill)
    target_include_directories(test_e2e_prefill PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_e2e_prefill PRIVATE xcal_hip)
endif()

# M7.1: Production OpenAI-compatible HTTP/SSE server (`xcal-server`)
if(EXISTS "${PROJECT_SOURCE_DIR}/src/server/main_server.cpp" AND
   EXISTS "${PROJECT_SOURCE_DIR}/src/server/server_backend.cpp" AND
   TARGET xcal_hip)
    add_executable(xcal-server
        src/server/server_backend.cpp
        src/server/main_server.cpp
    )
    xcal_configure_target(xcal-server)
    target_include_directories(xcal-server PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(xcal-server PRIVATE xcal_hip)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_vision_parity.cpp" AND TARGET xcal_hip)
    add_executable(test_vision_parity tests/test_vision_parity.cpp)
    xcal_configure_target(test_vision_parity)
    target_include_directories(test_vision_parity PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_vision_parity PRIVATE xcal_hip)
endif()
