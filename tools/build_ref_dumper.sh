#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AVALON_DIR="${AVALON_DIR:-/data/Avalon-latest}"
AVALON_BIN="${AVALON_DIR}/build/bin"
BUILD_DIR="${ROOT_DIR}/build"
OUT_BIN="${BUILD_DIR}/dump_llamacpp_ref"
CXX="${CXX:-/home/fengqiao/rocm-shim/bin/amdclang++}"

if [ ! -x "$CXX" ]; then
    CXX="g++"
fi

mkdir -p "${BUILD_DIR}"

echo "[build_ref_dumper] Compiling dump_llamacpp_ref against ${AVALON_BIN} using ${CXX}..."
"$CXX" -std=c++20 -O3 -DNDEBUG \
    -Wall -Wextra -Wpedantic \
    -I"${AVALON_DIR}/include" \
    -I"${AVALON_DIR}/ggml/include" \
    -I"${AVALON_DIR}/common" \
    -I"${AVALON_DIR}/src" \
    "${SCRIPT_DIR}/dump_llamacpp_ref.cpp" \
    -o "${OUT_BIN}" \
    -Wl,-rpath,"${AVALON_BIN}" \
    "${AVALON_BIN}/libllama-common.so.0.8.0" \
    "${AVALON_BIN}/libllama.so.0.8.0" \
    "${AVALON_BIN}/libggml.so.0.28.0" \
    "${AVALON_BIN}/libggml-cpu.so.0.28.0" \
    "${AVALON_BIN}/libggml-hip.so.0.28.0" \
    "${AVALON_BIN}/libggml-base.so.0.28.0" \
    "${AVALON_DIR}/build/common/libllama-common-base.a"

echo "[build_ref_dumper] Verifying runtime RPATH/RUNPATH isolation (must NOT reference /opt/rocm/core-10.2)..."
readelf -d "${OUT_BIN}" | grep -E "NEEDED|RPATH|RUNPATH"
if ldd "${OUT_BIN}" | grep -q "/opt/rocm/core-10.2"; then
    echo "ERROR: dump_llamacpp_ref accidentally linked /opt/rocm/core-10.2!" >&2
    exit 1
fi
echo "[build_ref_dumper] OK: ${OUT_BIN}"
