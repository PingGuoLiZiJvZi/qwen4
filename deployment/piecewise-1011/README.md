# Piecewise prefill service on cards 10/11

This launcher uses a separate container and port. Select idle cards with
`PIECEWISE_DEVICE_IDS` if cards 10 and 11 are occupied.

```bash
./deployment/start-piecewise-1011.sh       # print the resolved plan
./deployment/start-piecewise-1011.sh --start
```

The service uses container `qwen4-piecewise-1011`, binds `127.0.0.1:18081`, and
passes only `/dev/davinci10` and `/dev/davinci11`. Its compilation mode is
`FULL_AND_PIECEWISE` with prefill buckets 128, 256, 512, 768, 1024, 1536,
2048, 3072, and 4096 tokens, sharing one dynamic compile range.
`MAX_NUM_BATCHED_TOKENS` is 4096 and MTP is
disabled. Chunked prefill is enabled. Normal launches inherit the service prefix
cache policy and the static kernel and SuperKernel settings from `config.env`.
Compilation artifacts are isolated under
`deployment/cache/piecewise-1011`. The native CANN static kernel cache is
mounted at its original compilation path so matching packages can be reused.
Cold compilation of both sets of graphs can take over 40 minutes. This
launcher allows up to 7200 seconds for engine readiness by default.

The script refuses to replace an existing container with the same name unless
`--replace` is explicitly supplied.

Use the benchmark option only to measure entire prefill buckets. With prefix
caching enabled, the scheduler can split a 1024-token prompt at a 640-token
recurrent-state checkpoint. The two steps then measure different buckets.
The option disables prefix caching for this launch and uses a separate cache key.

```bash
PIECEWISE_BUCKET_BENCHMARK=1 ./deployment/start-piecewise-1011.sh --start
```

The per-step `QWEN4_CG_SELECT` records use DEBUG logging. Enable the runner
logger only when collecting dispatch evidence. Normal aggregate graph metrics
and iteration timing remain available without per-rank dispatch logs.

Acceptance is offline after collecting a log from this container. It requires
both TP ranks to report `mode=PIECEWISE`, no eager reuse, the requested padded
bucket, and a native pure-prefill iteration below each redline:

```bash
python3 deployment/context_graphs/piecewise_accept.py \
  --log piecewise.log --output deployment/context_graphs/results/piecewise.json
```

Mixed prefill/decode iterations are recorded separately and do not satisfy the
pure-prefill timing check. HTTP TTFT is not used as a device timing substitute.
