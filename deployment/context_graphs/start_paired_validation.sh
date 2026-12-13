#!/usr/bin/env bash
set -euo pipefail
cd /home/apo/qwen4
set -a
source ./config.env
set +a
diagnostic_config=$(/tmp/qwen4-context-venv/bin/python - <<'PY'
import json, os
config = json.loads(os.environ.get('COMPILATION_CONFIG') or '{}')
config['decode_cudagraph_capture_request_sizes'] = [4]
config['max_decode_cudagraph_capture_requests'] = 4
config['max_decode_cudagraph_capture_tokens'] = 64
config['cache_dir'] = '/deployment/cache/context-paired-b4'
print(json.dumps(config, separators=(',', ':')))
PY
)
if [[ "${1:-}" != --start ]]; then
    printf 'Diagnostic capture configuration: %s\n' "$diagnostic_config"
    printf '%s\n' 'Use --start to replace the idle service with the B4 paired diagnostic worker.'
    exit 0
fi
shift
if [[ "$#" != 0 ]]; then
    printf '%s\n' 'Unexpected arguments' >&2
    exit 2
fi
sudo -n docker inspect --format '{{.State.Status}}' qwen4-bf16-tp2
sudo -n docker stop --time 30 qwen4-bf16-tp2
sudo -n docker rm qwen4-bf16-tp2
exec ./qwen4.sh dev \
    --worker-cls context_graphs.paired_worker.PairedNPUWorker \
    --compilation-config "$diagnostic_config"
