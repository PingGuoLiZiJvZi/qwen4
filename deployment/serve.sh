#!/usr/bin/env bash
set -euo pipefail
if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
  export PYTHONPATH="/workspace/src/vllm:/workspace/src/vllm-ascend:${PYTHONPATH:-}"
  python3 -c 'import vllm,vllm_ascend; print("Development source:",vllm.__file__,vllm_ascend.__file__,flush=True); assert vllm.__file__.startswith("/workspace/src/") and vllm_ascend.__file__.startswith("/workspace/src/")'
fi
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-HOST_TS}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
export VLLM_ENGINE_READY_TIMEOUT_S=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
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
speculative_config='{"method":"mtp","num_speculative_tokens":2}'
if [[ "${QWEN4_DEV:-0}" == 1 ]]; then
  speculative_config='{"method":"mtp","num_speculative_tokens":2,"use_local_argmax_reduction":true}'
fi
exec vllm serve /model "${additional_flags[@]}" "${compilation_flags[@]}" "${profiler_flags[@]}" \
  --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen4-35B-A3B-Uncensored \
  --trust-remote-code --tokenizer-mode qwen4 \
  --dtype bfloat16 --kv-cache-dtype auto --mamba-ssm-cache-dtype bfloat16 \
  --tensor-parallel-size 2 \
  --speculative-config "$speculative_config" \
  --per-request-spec-decode-metrics detailed \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  "$@"
