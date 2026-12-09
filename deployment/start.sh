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
  dev_flags=(-v /home/apo/qwen4/src:/workspace/src -e QWEN4_DEV=1)
fi
mkdir -p deployment/cache
exec sudo -n docker run -d \
  --name qwen4-bf16-tp2 "${dev_flags[@]}" \
  --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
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
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}" \
  -e ADDITIONAL_CONFIG="${ADDITIONAL_CONFIG:-}" \
  -e COMPILATION_CONFIG="${COMPILATION_CONFIG:-}" \
  -e PROFILER_CONFIG="${PROFILER_CONFIG:-}" \
  "$image" bash /deployment/serve.sh "$@"
