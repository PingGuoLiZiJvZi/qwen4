#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Reuse the checked-in model/operator optimization switches without inheriting
# the decode service's graph mode. Sourcing is read-only; all phase-specific
# values below override the sourced defaults locally.
QWEN4_DEV="${QWEN4_DEV:-1}"
set -a
source ./config.env
set +a

IMAGE="${PIECEWISE_IMAGE:-qwen4-ascend:baseline}"
CONTAINER="${PIECEWISE_CONTAINER:-qwen4-piecewise-1011}"
PORT="${PIECEWISE_PORT:-18081}"
BIND_ADDR="${PIECEWISE_BIND_ADDR:-${QWEN4_BIND_ADDR:-0.0.0.0}}"
CACHE_DIR="/deployment/cache/piecewise-1011"
DEVICE_IDS="${PIECEWISE_DEVICE_IDS:-10,11}"
IFS=',' read -r DEVICE0 DEVICE1 EXTRA_DEVICE <<< "$DEVICE_IDS"
if [[ ! "$DEVICE_IDS" =~ ^[0-9]+,[0-9]+$ || "$DEVICE0" == "$DEVICE1" ]]; then
  echo 'PIECEWISE_DEVICE_IDS must contain exactly two comma-separated card IDs' >&2
  exit 2
fi
MAX_MODEL_LEN="${PIECEWISE_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-1048576}}"
MAX_NUM_SEQS="${PIECEWISE_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-64}}"
MAX_NUM_BATCHED_TOKENS="${PIECEWISE_MAX_NUM_BATCHED_TOKENS:-4096}"
MTP_TOKENS=0
PREFILL_SIZES="${PIECEWISE_PREFILL_SIZES:-128,256,512,768,1024,1536,2048,3072,4096}"
PREFILL_SIZES_JSON="$(PREFILL_SIZES="$PREFILL_SIZES" python3 -c '
import os
values = [int(x) for x in os.environ["PREFILL_SIZES"].split(",") if x.strip()]
if not values or any(x <= 0 for x in values) or values != sorted(set(values)):
    raise SystemExit("PIECEWISE_PREFILL_SIZES must be sorted, unique, positive integers")
print("[" + ",".join(str(x) for x in values) + "]")
')"
PREFILL_MAX="$(python3 -c 'import json,sys; print(max(json.loads(sys.argv[1])))' "$PREFILL_SIZES_JSON")"
if (( MAX_NUM_BATCHED_TOKENS < PREFILL_MAX )); then
  echo "PIECEWISE_MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS is below largest prefill bucket $PREFILL_MAX" >&2
  exit 2
fi

if [[ "$QWEN4_DEV" == 1 ]]; then
  [[ -d src/vllm/vllm && -d src/vllm-ascend/vllm_ascend ]] || {
    echo 'Run ./qwen4.sh source first' >&2
    exit 1
  }
  DEV_FLAGS=(-v "$PWD/src:/workspace/src" -e QWEN4_DEV=1)
  COMPILATION_IDENTITY=source
else
  DEV_FLAGS=()
  COMPILATION_IDENTITY="$(sudo -n docker image inspect "$IMAGE" --format '{{.Id}}')"
fi

# One dynamic FX range serves all nine independently captured prefill shapes.
COMPILATION_CONFIG=$(cat <<JSON
{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","prefill_cudagraph_capture_token_sizes":$PREFILL_SIZES_JSON,"max_prefill_cudagraph_capture_tokens":$PREFILL_MAX,"compile_ranges_endpoints":[$MAX_NUM_BATCHED_TOKENS],"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64],"max_decode_cudagraph_capture_tokens":64,"cache_dir":"$CACHE_DIR"}
JSON
)
: "${ADDITIONAL_CONFIG:?config.env did not provide ADDITIONAL_CONFIG}"
# Use the same compiler and decode optimizations as the main service.
serve_flags=(--enable-chunked-prefill)
case "${PIECEWISE_BUCKET_BENCHMARK:-0}" in
  0) ;;
  1) serve_flags+=(--no-enable-prefix-caching) ;;
  *) echo 'PIECEWISE_BUCKET_BENCHMARK must be 0 or 1' >&2; exit 2 ;;
esac
export MAX_MODEL_LEN MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS MTP_TOKENS ADDITIONAL_CONFIG
COMPILATION_CONFIG="$(python3 ./deployment/compilation-cache.py "$COMPILATION_CONFIG" "$COMPILATION_IDENTITY" piecewise-1011 "${serve_flags[@]}")"

print_plan() {
  cat <<EOF
container=$CONTAINER
bind_addr=$BIND_ADDR
port=$PORT
devices=/dev/davinci$DEVICE0,/dev/davinci$DEVICE1
max_model_len=$MAX_MODEL_LEN
max_num_seqs=$MAX_NUM_SEQS
max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS
prefill_sizes=$PREFILL_SIZES_JSON
mtp_tokens=$MTP_TOKENS
serve_flags=${serve_flags[*]}
ascend_compilation_config=$(python3 -c 'import os,json; print(json.dumps(json.loads(os.environ["ADDITIONAL_CONFIG"])["ascend_compilation_config"]))')
compilation_config=$COMPILATION_CONFIG
EOF
}

if [[ "${1:-}" != --start ]]; then
  print_plan
  echo 'Dry run only. Pass --start to launch.'
  exit 0
fi
shift
if [[ "${1:-}" == --replace ]]; then
  shift
  REPLACE=1
else
  REPLACE=0
fi
if [[ "$#" != 0 ]]; then
  echo 'Unexpected arguments' >&2
  exit 2
fi

if sudo -n docker inspect "$CONTAINER" >/dev/null 2>&1; then
  if [[ "$REPLACE" != 1 ]]; then
    echo "Container $CONTAINER is running; pass --replace after --start to apply Piecewise." >&2
    exit 1
  fi
  sudo -n docker stop --time 30 "$CONTAINER" >/dev/null
  sudo -n docker rm "$CONTAINER" >/dev/null
fi

mkdir -p deployment/cache
# This phase explicitly exercises scheduler chunking; the decode-only service
# keeps its existing default invocation in deployment/serve.sh.
exec sudo -n docker run -d \
  --name "$CONTAINER" "${DEV_FLAGS[@]}" \
  --shm-size=16g \
  -p "$BIND_ADDR:$PORT:8000" \
  --device "/dev/davinci$DEVICE0" --device "/dev/davinci$DEVICE1" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /data1/apo/Qwen4-35B-A3B-Uncensored:/model:ro \
  -v "$PWD/deployment:/deployment" \
  -v "$PWD/deployment/cache:/root/.cache" \
  -v "$PWD/deployment/cache/piecewise-1011/static_kernel_compile_outputs:/workspace/static_kernel_compile_outputs" \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}" \
  -e MAX_MODEL_LEN="$MAX_MODEL_LEN" \
  -e MAX_NUM_SEQS="$MAX_NUM_SEQS" \
  -e MAX_NUM_BATCHED_TOKENS="$MAX_NUM_BATCHED_TOKENS" \
  -e MTP_TOKENS=0 \
  -e QWEN4_GRAPH_METRICS="${QWEN4_GRAPH_METRICS:-1}" \
  -e QWEN4_ITERATION_TIMING="${QWEN4_ITERATION_TIMING:-1}" \
  -e QWEN4_LI_METADATA_DIAGNOSTIC=0 \
  -e HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-HOST_TS}" \
  -e TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}" \
  -e ADDITIONAL_CONFIG="$ADDITIONAL_CONFIG" \
  -e COMPILATION_CONFIG="$COMPILATION_CONFIG" \
  -e PROFILER_CONFIG="$PROFILER_CONFIG" \
  "$IMAGE" bash /deployment/serve.sh "${serve_flags[@]}"
