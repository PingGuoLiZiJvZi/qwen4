#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
case "${1:-help}" in
  start) exec curl --noproxy '*' --fail-with-body -sS -X POST http://127.0.0.1:8000/start_profile -H 'Content-Type: application/json' -d '{}' ;;
  stop) exec curl --noproxy '*' --fail-with-body -sS -X POST http://127.0.0.1:8000/stop_profile -H 'Content-Type: application/json' -d '{}' ;;
  decode) shift; python3 -u deployment/profile_decode.py "$@"; exec ./profile.sh analyse ;;
  memory) shift; exec python3 -u deployment/profile_memory.py "$@" ;;
  python) shift; exec python3 -u deployment/profile_python.py "$@" ;;
  analyse) shift; exec sudo -n docker exec qwen4-bf16-tp2 python3 -u /deployment/analyze_npu_trace.py --owner "$(id -u):$(id -g)" "$@" ;;
  *) echo 'Usage: ./qwen4.sh profile {start|stop|decode|memory|python|analyse}'
     echo 'Profiler configuration: config.env; traces: deployment/profiles/trace/' ;;
esac
