#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

cmake -S "${ROOT_DIR}/cpp" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --config Release -j
"${BUILD_DIR}/slimserve_core_tests"
"${BUILD_DIR}/slimserve_core_cli" --sessions 3 --prompt-len 2048 --decode-steps 16 --min-context-len 1024 >/dev/null

echo "optim_v003 smoke: ok"
