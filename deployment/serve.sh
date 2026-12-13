#!/usr/bin/env bash
set -euo pipefail
if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
  export PYTHONPATH="/workspace/src/vllm:/workspace/src/vllm-ascend:/deployment:${PYTHONPATH:-}"
  python3 -c 'import vllm,vllm_ascend; print("Development source:",vllm.__file__,vllm_ascend.__file__,flush=True); assert vllm.__file__.startswith("/workspace/src/") and vllm_ascend.__file__.startswith("/workspace/src/")'
fi
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-HOST_TS}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-2400}" VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
profiler_flags=()
if [[ -n "${PROFILER_CONFIG:-}" ]]; then
  profiler_flags=(--profiler-config "$PROFILER_CONFIG")
fi
compilation_flags=()
if [[ -n "${COMPILATION_CONFIG:-}" ]]; then
  compilation_flags=(--compilation-config "$COMPILATION_CONFIG")
fi
additional_flags=()
if [[ -n "${ADDITIONAL_CONFIG:-}" ]]; then
  additional_flags=(--additional-config "$ADDITIONAL_CONFIG")
fi
observability_flags=()
if [[ "${QWEN4_GRAPH_METRICS:-1}" == 1 ]]; then
  observability_flags+=(--cudagraph-metrics)
fi
if [[ "${QWEN4_ITERATION_TIMING:-1}" == 1 ]]; then
  observability_flags+=(--enable-logging-iteration-details)
fi
speculative_flags=()
mtp_tokens="${MTP_TOKENS:-0}"
if [[ ! "$mtp_tokens" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo 'MTP_TOKENS must be a non-negative integer (0 disables MTP)' >&2
  exit 2
fi
if [[ "$mtp_tokens" != 0 ]]; then
  speculative_config="{\"method\":\"mtp\",\"num_speculative_tokens\":${mtp_tokens}}"
  if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
    speculative_config="${speculative_config%\}},\"use_local_argmax_reduction\":true}"
  fi
  speculative_flags=(--speculative-config "$speculative_config" --per-request-spec-decode-metrics detailed)
fi
exec vllm serve /model "${additional_flags[@]}" "${compilation_flags[@]}" "${profiler_flags[@]}" "${observability_flags[@]}" \
  --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen4-35B-A3B-Uncensored \
  --trust-remote-code --tokenizer-mode qwen4 \
  --dtype bfloat16 --kv-cache-dtype auto --mamba-ssm-cache-dtype bfloat16 \
  --tensor-parallel-size 2 \
  "${speculative_flags[@]}" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${MAX_NUM_SEQS:-64}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-2048}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  "$@"
