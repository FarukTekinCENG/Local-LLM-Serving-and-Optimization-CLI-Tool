#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

if [ ! -d "${VENV_DIR}" ]; then
  python3 -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -e "${ROOT_DIR}"

cmake -S "${ROOT_DIR}/cpp" -B "${ROOT_DIR}/build/cpp" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT_DIR}/build/cpp" --config Release -j

echo "SlimServe v001 installed."
echo "Python: ${VENV_DIR}/bin/python"
echo "C++ sim: ${ROOT_DIR}/build/cpp/kv_policy_sim"
