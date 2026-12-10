#!/usr/bin/env bash
# Rebuild the editable AscendC/C++ operators in the pinned baseline image.
set -euo pipefail
cd /home/apo/qwen4
jobs=8
restore_service=1
while (($#)); do
  case "$1" in
    --jobs) [[ $# -ge 2 ]] || { echo '--jobs requires an integer' >&2; exit 2; }; jobs=$2; shift 2 ;;
    --no-restart) restore_service=0; shift ;;
    -h|--help)
      echo 'Usage: ./rebuild.sh [--jobs N] [--no-restart]'
      echo 'Rebuild src/vllm-ascend native operators in the pinned image.'
      echo 'Stops this task service first; restores a previously running service in dev mode on success.'
      echo 'Build failure leaves the service stopped. Logs: deployment/rebuild-*.log'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo '--jobs must be a positive integer' >&2; exit 2; }
[[ -f src/vllm-ascend/setup.py ]] || { echo 'Missing sources: run ./qwen4.sh source first' >&2; exit 1; }
sudo -n docker image inspect qwen4-ascend:baseline >/dev/null
if sudo -n docker container inspect qwen4-ops-build >/dev/null 2>&1; then
  echo 'qwen4-ops-build already exists; inspect the existing build before starting another.' >&2
  exit 1
fi
mkdir -p deployment/cache
log_file="deployment/rebuild-$(date -u +%Y%m%dT%H%M%SZ).log"
was_running=0
if [[ $(sudo -n docker inspect qwen4-bf16-tp2 --format '{{.State.Running}}' 2>/dev/null || true) == true ]]; then
  was_running=1
  echo 'Stopping qwen4-bf16-tp2 before replacing compiled operators...'
  sudo -n docker stop -t 60 qwen4-bf16-tp2 >/dev/null
fi
echo "Building AscendC/C++ operators with $jobs jobs. Log: $log_file"
if ! sudo -n docker run --rm --name qwen4-ops-build \
  -v /home/apo/qwen4/src:/workspace/src \
  -v /home/apo/qwen4/deployment:/deployment \
  -v /home/apo/qwen4/deployment/cache:/root/.cache \
  -e MAX_JOBS="$jobs" -e SOC_VERSION=ascend910b1 -e COMPILE_CUSTOM_KERNELS=1 \
  -e VLLM_ASCEND_BUILD_CACHE_DIR=/deployment/cache/native-build \
  -e BUILD_OWNER_UID="$(id -u)" -e BUILD_OWNER_GID="$(id -g)" \
  qwen4-ascend:baseline bash -c '
    set -euo pipefail
    cd /workspace/src/vllm-ascend
    trap '\''chown -R "$BUILD_OWNER_UID:$BUILD_OWNER_GID" /workspace/src/vllm-ascend'\'' EXIT
    python3 -m pip install -v --no-build-isolation --no-deps --no-cache-dir -e .
    nm -D --defined-only vllm_ascend/libqwen4_gbsa_provider_owned.so |
      grep " qwen4_gbsa_owned_provider_v1_launch$" >/dev/null
    # Verify the independent balanced dense library before any service restart.
    nm -D --defined-only vllm_ascend/libsingle_token_balanced_dense_gemv.so |
      grep " single_token_balanced_dense_gemv_launch$" >/dev/null
    # Fail before restarting if an old joint library was accidentally retained.
    nm -D --defined-only vllm_ascend/libjoint_expert_gemv.so |
      grep " joint_expert_down_raw_launch$" >/dev/null
    nm -D --defined-only vllm_ascend/libjoint_expert_gemv.so |
      grep " joint_expert_gate_raw_launch$" >/dev/null
    nm -D --defined-only vllm_ascend/libsingle_qsa_metadata.so |
      grep " single_qsa_metadata_v2_launch$" >/dev/null
    nm -D --defined-only vllm_ascend/libqwen4_moe_complete_tail.so |
      grep " qwen4_moe_complete_tail_v1_launch$" >/dev/null
    # The packed GDN entry must be installed under its independent new name.
    nm -D --defined-only vllm_ascend/libqwen4_gdn_sigmoid_packed_chain.so |
      grep " qwen4_gdn_sigmoid_chain_v1_launch$" >/dev/null
  ' 2>&1 | tee "$log_file"; then
  echo "Build failed; service remains stopped. See $log_file" >&2
  exit 1
fi
echo 'Native operator build completed.'
if ((was_running && restore_service)); then
  # Recreate in dev mode so the rebuilt source-tree extensions are actually used.
  sudo -n docker rm qwen4-bf16-tp2 >/dev/null
  ./qwen4.sh dev
  echo 'Development service started; follow startup with ./qwen4.sh logs'
else
  echo 'To launch the rebuilt sources: remove any stopped task container, then ./qwen4.sh dev'
fi
