#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
echo "=== v009 KV Offload Smoke Test ==="
python3 tests/smoke.py
