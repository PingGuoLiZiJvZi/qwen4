#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
exec python3 -u deployment/benchmark.py "$@"
