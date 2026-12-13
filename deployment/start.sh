#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
set -a
source ./config.env
set +a
image=qwen4-ascend:baseline
dev_flags=()
if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
  [[ -d src/vllm/vllm && -d src/vllm-ascend/vllm_ascend ]] || { echo 'Run ./qwen4.sh source first' >&2; exit 1; }
  compilation_identity=source
  dev_flags=(-v /home/apo/qwen4/src:/workspace/src -e QWEN4_DEV=1)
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
  --device /dev/davinci10 --device /dev/davinci11 \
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
