#!/usr/bin/env bash
# REST Server Smoke Test

set -e
cd "$(dirname "$0")/.."

echo "=== Running REST Server Import & Route Check ==="
# Test import and check if FastAPI compiles without error
python3 -c "
from fastapi import FastAPI
from server import app
print('FastAPI application routes loaded correctly!')
"
echo "v008 smoke PASS"
