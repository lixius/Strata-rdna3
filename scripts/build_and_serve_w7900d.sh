#!/usr/bin/env bash
# One-click build & launch helper for Strata-rdna3 W7900D 48GB (gfx1100) optimized fork.
set -euo pipefail

# Pre-flight check: fresh Radeon Cloud PyTorch images may omit cmake / git / python regex
for cmd in cmake git ninja; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[preflight] Missing '$cmd' - please install via apt/pip (e.g. apt-get install -y git ninja-build && pip install cmake regex)"
    fi
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-q4lite}"
MODELS_DIR="${MODELS_DIR:-/root/models}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8082}"
MAX_CONTEXT="${MAX_CONTEXT:-131072}"

# Auto-detect ROCm shared libraries (supports Radeon Cloud Python rocm-sdk wheel or /opt/rocm)
detect_rocm_ld() {
  local ld=""
  for d in \
    /usr/local/lib/python3.12/dist-packages/_rocm_sdk_libraries/lib \
    /usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib \
    /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib \
    /opt/rocm/lib; do
    if [[ -d "$d" ]]; then
      ld="${ld:+${ld}:}${d}"
    fi
  done
  echo "$ld"
}

ROCM_LD="$(detect_rocm_ld)"
if [[ -n "$ROCM_LD" ]]; then
  export LD_LIBRARY_PATH="${ROCM_LD}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

usage() {
  cat <<EOF
Usage: $0 <command>

Commands:
  build      Configure & compile strata for gfx1100 (Qwen4-35B-A3B q4_lite build)
  serve-q8   Launch OpenAI-compatible server with Q8_0 + RadixArk DFlash2 + --ple-io ram
  serve-q4   Launch OpenAI-compatible server with UD-Q4_K_M + RadixArk DFlash2 + --ple-io ram

Environment overrides:
  MODELS_DIR   Base directory for packs/models (default: /root/models)
  HOST / PORT  Bind address and port (default: 0.0.0.0:8082)
  MAX_CONTEXT  KV context capacity (default: 131072; Q8_0 int8 supports up to ~512K in VRAM, q4_0 up to 1M)
EOF
}

cmd="${1:-}"
case "$cmd" in
  build)
    ROCM_ROOT="${ROCM_ROOT:-$(rocm-sdk path --root 2>/dev/null || echo /opt/rocm)}"
    HIP_CXX="${ROCM_ROOT}/lib/llvm/bin/clang++"
    [[ -x "${HIP_CXX}" ]] || HIP_CXX="${ROCM_ROOT}/llvm/bin/clang++"
    BITCODE_DIR="${ROCM_ROOT}/lib/llvm/amdgcn/bitcode"
    [[ -d "${BITCODE_DIR}" ]] || BITCODE_DIR="${ROCM_ROOT}/amdgcn/bitcode"
    export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr
    export ROCM_PATH="${ROCM_ROOT}" HIP_PATH="${ROCM_ROOT}"
    export PATH="${ROCM_ROOT}/bin:$(dirname "${HIP_CXX}"):${PATH}"

    CMAKE_EXTRA=()
    if [[ -n "${ROCWMMA_INCLUDE_DIR:-}" && -d "${ROCWMMA_INCLUDE_DIR}" ]]; then
      CMAKE_EXTRA+=("-DSTRATA_ROCWMMA_INCLUDE_DIR=${ROCWMMA_INCLUDE_DIR}")
    fi

    echo "[build] Configuring ${BUILD_DIR} (q4_lite, gfx1100, ROCM_ROOT=${ROCM_ROOT})..."
    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_ENABLE_HIP=ON \
      -DSTRATA_PREFILL_MMQ=ON \
      -DSTRATA_MMQ_KQUANTS=ON \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
      -DCMAKE_HIP_COMPILER="${HIP_CXX}" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_ROOT}" \
      "-DCMAKE_HIP_FLAGS=--rocm-path=${ROCM_ROOT} --rocm-device-lib-path=${BITCODE_DIR}" \
      -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
      "${CMAKE_EXTRA[@]}"
    cmake --build "${BUILD_DIR}" --target strata -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
    echo "[build] Done: ${BUILD_DIR}/strata"
    ;;

  serve-q8|serve-q4)
    if [[ "$cmd" == "serve-q8" ]]; then
      PACK_DIR="${MODELS_DIR}/strata_packs/q8_0/pack-trunk40"
      TRUNK_GGUF="${MODELS_DIR}/strata_packs/q8_0/qwen4-35b-a3b-trunk40.gguf"
      PLE_GGUF="${MODELS_DIR}/unsloth/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    else
      PACK_DIR="${MODELS_DIR}/strata_packs/ud_q4_k_m/pack-trunk40"
      TRUNK_GGUF="${MODELS_DIR}/strata_packs/ud_q4_k_m/qwen4-35b-a3b-trunk40.gguf"
      PLE_GGUF="${MODELS_DIR}/unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    fi
    PROFILE_BIN="${MODELS_DIR}/strata_packs/ud_q4_k_m/expert-profile.bin"
    DF2_PACK="${MODELS_DIR}/strata_packs/dflash2/qwen4-35b-a3b-dflash2-radixark-q8_0.pack"
    DF2_VOCAB="${MODELS_DIR}/strata_packs/dflash2/draft_vocab_full.bin"

    CFG_FILE="/tmp/strata_${cmd}.json"
    cat <<JSON > "${CFG_FILE}"
{
  "exe": "${BUILD_DIR}/strata",
  "gpu": [0],
  "port": ${PORT},
  "tokenizer": "${PACK_DIR}/tokenizer",
  "env": {
    "STRATA_HIP_WMMA": "1",
    "STRATA_SELECT_WMMA": "1",
    "STRATA_NO_ARENA_THP": "1",
    "LD_LIBRARY_PATH": "${LD_LIBRARY_PATH:-}"
  },
  "args": [
    "--pack", "${PACK_DIR}",
    "--native", "${TRUNK_GGUF}",
    "--native-dense-gguf", "${TRUNK_GGUF}",
    "--ple-gguf", "${PLE_GGUF}",
    "--ple-io", "ram",
    "--expert-profile", "${PROFILE_BIN}",
    "--expert-cache", "auto",
    "--prefill", "8192",
    "--max-context", "${MAX_CONTEXT}",
    "--kv", "int8",
    "--kv-grow",
    "--vram-reserve-mib", "512",
    "--mtp-draft-vocab", "${DF2_VOCAB}"
  ],
  "user_args": ["--spec", "8", "--draft-conf", "0.35"],
  "drafting": "dflash2",
  "dflash2": {
    "pack": "${DF2_PACK}",
    "fallback": "none",
    "tap": "block-input"
  }
}
JSON
    echo "[serve] Launching ${cmd} on http://${HOST}:${PORT} (config: ${CFG_FILE})..."
    exec python3 "${ROOT_DIR}/serve/server.py" --engine strata --config "${CFG_FILE}" --host "${HOST}" --port "${PORT}"
    ;;

  *)
    usage
    exit 1
    ;;
esac
