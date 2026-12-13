#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
if [[ "${DFLASH2:-0}" == 1 ]]; then
  export QWEN4_DEV=1
  export MAX_NUM_SEQS=1 MAX_NUM_BATCHED_TOKENS=4096
fi
set -a
source ./config.env
set +a
image=qwen4-ascend:baseline
dev_flags=()
device_ids="${QWEN4_DEVICE_IDS:-10,11}"
if [[ "${DFLASH2:-0}" == 1 ]]; then
  [[ "$MTP_TOKENS" == 0 ]] || { echo "DFLASH2 and MTP are mutually exclusive" >&2; exit 2; }
  draft="$(realpath Qwen4-35B-A3B-Dflash2)"
  [[ -s "$draft/model.safetensors" && -s "$draft/config.json" ]] || {
    echo "Missing DFlash2 checkpoint in $draft" >&2; exit 2;
  }
  device_ids="${QWEN4_DEVICE_IDS:-8,9}"
  # The 1M QSA/GDN pool plus the five draft KV banks needs 19.11 GiB per rank.
  dev_flags+=(-v "$draft:/dflash2:ro" -e GPU_MEMORY_UTILIZATION=0.95)
  if [[ -d deployment/cache/piecewise-1011/static_kernel_compile_outputs ]]; then
    dev_flags+=(-v "$PWD/deployment/cache/piecewise-1011/static_kernel_compile_outputs:/workspace/static_kernel_compile_outputs")
  fi
  COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1],"max_decode_cudagraph_capture_tokens":8,"cache_dir":"/deployment/cache/dflash2-k7"}'
  set -- --speculative-config '{"method":"dflash","model":"/dflash2","num_speculative_tokens":7,"draft_tensor_parallel_size":2}' \
    --per-request-spec-decode-metrics detailed --enable-chunked-prefill "$@"
  if [[ -n "${DFLASH_EVAL_DIR:-}" ]]; then
    mkdir -p "$DFLASH_EVAL_DIR"
    dev_flags+=(-v "$(realpath "$DFLASH_EVAL_DIR"):/df-eval")
    set -- --worker-extension-cls dflash_eval.FirstProposal "$@"
  fi
fi
IFS=, read -r device0 device1 <<< "$device_ids"
[[ "$device_ids" =~ ^[0-9]+,[0-9]+$ && "$device0" != "$device1" ]] || {
  echo 'QWEN4_DEVICE_IDS must name two different cards' >&2; exit 2;
}
if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
  [[ -d src/vllm/vllm && -d src/vllm-ascend/vllm_ascend ]] || { echo 'Run ./qwen4.sh source first' >&2; exit 1; }
  compilation_identity=source
  dev_flags+=(-v /home/apo/qwen4/src:/workspace/src -e QWEN4_DEV=1)
else
  compilation_identity="$(sudo -n docker image inspect "$image" --format '{{.Id}}')"
fi
COMPILATION_CONFIG="$(python3 ./deployment/compilation-cache.py "${COMPILATION_CONFIG:-}" "$compilation_identity" "$@")"
mkdir -p deployment/cache
# Bind on all interfaces by default so reverse proxies reach the service through
# the LAN/WireGuard address; set QWEN4_BIND_ADDR=127.0.0.1 for loopback-only.
exec sudo -n docker run -d \
  --name qwen4-bf16-tp2 "${dev_flags[@]}" \
  --shm-size=16g \
  -p "${QWEN4_BIND_ADDR:-0.0.0.0}:8000:8000" \
  --device "/dev/davinci$device0" --device "/dev/davinci$device1" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /data1/apo/Qwen4-35B-A3B-Uncensored:/model:ro \
  -v /home/apo/qwen4/deployment:/deployment \
  -v /home/apo/qwen4/deployment/cache:/root/.cache \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}" \
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}" \
  -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}" \
  -e MTP_TOKENS="${MTP_TOKENS:-0}" \
  -e QWEN4_GRAPH_METRICS="${QWEN4_GRAPH_METRICS:-1}" \
  -e QWEN4_ITERATION_TIMING="${QWEN4_ITERATION_TIMING:-1}" \
  -e HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-HOST_TS}" \
  -e TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}" \
  -e QWEN4_LI_METADATA_DIAGNOSTIC="${QWEN4_LI_METADATA_DIAGNOSTIC:-0}" \
  -e ADDITIONAL_CONFIG="${ADDITIONAL_CONFIG:-}" \
  -e COMPILATION_CONFIG="${COMPILATION_CONFIG:-}" \
  -e PROFILER_CONFIG="${PROFILER_CONFIG:-}" \
  "$image" bash /deployment/serve.sh "$@"
