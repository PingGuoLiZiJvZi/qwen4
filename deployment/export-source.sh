#!/usr/bin/env bash
# Export exact baseline sources, including any packaged compiled extensions.
set -euo pipefail
cd /home/apo/qwen4
mkdir -p src
if [[ -e src/vllm || -e src/vllm-ascend ]]; then
  echo 'src already contains exported sources; refusing to overwrite.' >&2
  exit 1
fi
container_id=$(sudo -n docker create qwen4-ascend:baseline)
trap 'sudo -n docker rm "$container_id" >/dev/null' EXIT
sudo -n docker cp "$container_id:/vllm-workspace/vllm" src/vllm
sudo -n docker cp "$container_id:/vllm-workspace/vllm-ascend" src/vllm-ascend
sudo -n chown -R "$(id -u):$(id -g)" src
