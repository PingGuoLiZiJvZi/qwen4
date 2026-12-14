#!/usr/bin/env bash
# Start the pinned Qwen4 TP2 service without replacing a running container.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
IMAGE=qwen4-ascend:baseline
NAME=qwen4-final
MODEL=/data1/apo/Qwen4-35B-A3B-Uncensored
DRAFT=/data1/apo/Qwen4-35B-A3B-Dflash2
PORT=${PORT:-8000}
BIND_ADDR=${BIND_ADDR:-0.0.0.0}
DEVICE_IDS=${DEVICE_IDS:-8,9}
IFS=, read -r first second <<< "$DEVICE_IDS"
[[ "$DEVICE_IDS" =~ ^[0-9]+,[0-9]+$ && "$first" != "$second" ]] || exit 2
docker_cmd=(sudo -n docker)
id=$("${docker_cmd[@]}" image inspect "$IMAGE" --format '{{.Id}}')
for file in "$MODEL/model.safetensors.index.json" "$DRAFT/model.safetensors" src/vllm/vllm/__init__.py src/vllm-ascend/vllm_ascend/__init__.py; do
  [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
static=cache/piecewise-1011/static_kernel_compile_outputs
mkdir -p "$static" cache/mega
common=(-v "$PWD:/deployment:ro" -v "$PWD/cache:/deployment/cache" -e IMAGE_ID="$id")
case "${1:-}" in
  --build) exec "${docker_cmd[@]}" run --rm --network none "${common[@]}" "$IMAGE" bash /deployment/build.sh ;;
  '') ;;
  *) echo 'Usage: ./start.sh [--build]' >&2; exit 2 ;;
esac
if "${docker_cmd[@]}" container inspect "$NAME" >/dev/null 2>&1; then
  echo "Container $NAME already exists. Check its status before starting." >&2
  exit 1
fi
info=$(sudo -n npu-smi info)
for card in "$first" "$second"; do
  grep -Eq "No running processes found in NPU $card[[:space:]]" <<< "$info" ||
    { echo "NPU $card busy or unavailable" >&2; exit 1; }
done
exec "${docker_cmd[@]}" run -d --name "$NAME" --shm-size=16g -p "$BIND_ADDR:$PORT:8000" \
  --device "/dev/davinci$first" --device "/dev/davinci$second" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v "$MODEL:/model:ro" -v "$DRAFT:/dflash2:ro" "${common[@]}" \
  -v "$PWD/src:/workspace/src:ro" -v "$PWD/cache:/root/.cache" \
  -v "$PWD/$static:/workspace/static_kernel_compile_outputs" \
  "$IMAGE" bash /deployment/serve.sh
