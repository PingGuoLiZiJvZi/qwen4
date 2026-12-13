"""Partition graph caches by source or image identity and launch config."""
import hashlib
import json
import os
from pathlib import Path
import sys

workspace = Path(__file__).resolve().parent.parent
config = json.loads(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else {}
digest = hashlib.sha256()
for launch_file in ("config.env", "deployment/serve.sh"):
    digest.update(launch_file.encode())
    digest.update((workspace / launch_file).read_bytes())
digest.update(json.dumps(config, sort_keys=True).encode())
launch_env = {
    key: os.environ.get(key)
    for key in (
        "MAX_MODEL_LEN", "MAX_NUM_SEQS", "MAX_NUM_BATCHED_TOKENS",
        "MTP_TOKENS", "QWEN4_GRAPH_METRICS", "QWEN4_ITERATION_TIMING",
        "ADDITIONAL_CONFIG",
    )
}
digest.update(json.dumps(launch_env, sort_keys=True).encode())
identity = sys.argv[2]
digest.update(json.dumps(sys.argv[2:]).encode())
if identity == "source":
    for package in ("src/vllm/vllm", "src/vllm-ascend/vllm_ascend"):
        for source in sorted((workspace / package).rglob("*.py")):
            relative = str(source.relative_to(workspace)).encode()
            content = source.read_bytes()
            digest.update(len(relative).to_bytes(8, "little"))
            digest.update(relative)
            digest.update(len(content).to_bytes(8, "little"))
            digest.update(content)
    # Native kernel changes must also select a new graph cache. In particular,
    # rebuilding Cube GEMV can change a captured launch without editing Python.
    for binary in sorted((workspace / "src/vllm-ascend/vllm_ascend").glob("*.so")):
        digest.update(str(binary.relative_to(workspace)).encode())
        with binary.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
base = config.get("cache_dir") or "/deployment/cache/compile-dev"
mode = "source" if identity == "source" else "image"
config["cache_dir"] = str(Path(base) / f"{mode}-{digest.hexdigest()[:16]}")
print(f"Compile cache ({mode}): {config['cache_dir']}", file=sys.stderr)
print(json.dumps(config, separators=(",", ":")))
