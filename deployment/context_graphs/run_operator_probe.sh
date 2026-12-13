#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
physical=3
if [[ "${1:-}" == --physical-card ]]; then
    physical=${2:?physical card ID required}
    shift 2
fi
if [[ "$physical" != 3 && "$physical" != 8 && "$physical" != 9 ]]; then
    printf '%s\n' 'Only isolated test cards 3/8/9 may be selected; service cards are excluded.' >&2
    exit 1
fi
name=qwen4-context-operators-physical$physical
status=$(sudo -n npu-smi info)
if ! [[ "$status" =~ "No running processes found in NPU $physical" ]]; then
    printf 'Physical NPU %s is busy or its idle status is unavailable; probe not started.\n' "$physical" >&2
    exit 1
fi
sudo -n docker image inspect qwen4-ascend:baseline >/dev/null
sudo -n docker run --rm --init --name "$name" --network none --shm-size 1g \
    --device "/dev/davinci$physical" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v "$root/deployment/cache:/root/.cache" \
    -v "$root/src:/workspace/src:ro" -v "$root/deployment:/deployment" \
    -e PYTHONPATH=/workspace/src/vllm:/workspace/src/vllm-ascend \
    -e TRITON_CACHE_DIR=/deployment/context_graphs/cache/triton \
    -e OMP_NUM_THREADS=1 \
    qwen4-ascend:baseline \
    timeout --signal=TERM --kill-after=5s 120s python3 -u /deployment/context_graphs/operator_probe.py "$@"
