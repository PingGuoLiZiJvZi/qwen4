#!/usr/bin/env bash
set -euo pipefail
bash /deployment/build.sh
export PYTHONPATH="/workspace/src/vllm:/workspace/src/vllm-ascend:/deployment:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/root/.cache/triton
export HCCL_BUFFSIZE=512 HCCL_OP_EXPANSION_MODE=HOST_TS TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
cache_key=$(cd /deployment && { echo "$IMAGE_ID"; sha256sum ascend.json serve.sh
  find src -type f \( -name '*.py' -o -name '*.so' \) -print0 | sort -z | xargs -0 sha256sum
} | sha256sum | cut -c1-16)
cache_dir=/deployment/cache/piecewise-1011/source-$cache_key
echo "Qwen4 graph cache $cache_dir"
compile=$(cat <<EOF
{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE",
 "prefill_cudagraph_capture_token_sizes":[128,256,512,768,1024,1536,2048,3072,4096],
 "max_prefill_cudagraph_capture_tokens":4096,"compile_ranges_endpoints":[4096],
 "decode_cudagraph_capture_request_sizes":[4,8,16,24,32,48,64],
 "max_decode_cudagraph_capture_tokens":64,"cache_dir":"$cache_dir"}
EOF
)
exec vllm serve /model --additional-config "$(cat /deployment/ascend.json)" --compilation-config "$compile" \
  --host 0.0.0.0 --port 8000 --served-model-name Qwen4-35B-A3B-Uncensored \
  --override-generation-config '{"temperature":0}' \
  --trust-remote-code --tokenizer-mode qwen4 --tensor-parallel-size 2 \
  --dtype bfloat16 --kv-cache-dtype auto --mamba-ssm-cache-dtype bfloat16 \
  --max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --enable-chunked-prefill \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  --cudagraph-metrics --enable-logging-iteration-details
