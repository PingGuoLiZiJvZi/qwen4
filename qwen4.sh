#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
case "${1:-help}" in
  start) shift; exec ./deployment/start.sh "$@" ;;
  dev) shift; export QWEN4_DEV=1; exec ./deployment/start.sh "$@" ;;
  profile) shift; exec ./profile.sh "$@" ;;
  test) shift; exec ./test.sh "$@" ;;
  batch) shift; exec python3 -B -u ./deployment/batch_decode/benchmark.py "$@" ;;
  trace) shift; exec python3 -B ./deployment/dflash_trace/launch.py "$@" ;;
  chat) shift; exec python3 -B -u ./deployment/chat.py "$@" ;;
  rebuild) shift; exec ./rebuild.sh "$@" ;;
  source) exec ./deployment/export-source.sh ;;
  stop) exec sudo -n docker stop qwen4-bf16-tp2 ;;
  remove) exec sudo -n docker rm qwen4-bf16-tp2 ;;
  logs) exec sudo -n docker logs -f --tail 100 qwen4-bf16-tp2 ;;
  status) exec sudo -n docker inspect qwen4-bf16-tp2 --format '{{json .State}}' ;;
  shell) exec sudo -n docker exec -it qwen4-bf16-tp2 bash ;;
  *) echo 'Usage: ./qwen4.sh {start|dev|source|rebuild|test|batch|chat|trace|profile|stop|remove|logs|status|shell}' ;;
esac
