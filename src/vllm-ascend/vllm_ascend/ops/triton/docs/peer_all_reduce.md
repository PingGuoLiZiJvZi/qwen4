# Small BF16 peer all-reduce

`enable_peer_all_reduce` opts the TP communicator into two-rank same-host SUM
for contiguous BF16 inputs of 1–8192 elements. Other payloads retain the normal
communication path. Input tensors are read only; outputs have fresh storage.
This targets small PCIe 910B collectives; no quantization or model changes.

One Vector program publishes into an IPC-exportable allocation. CANN Notify
record/wait-reset ensures both publications complete before a second Vector
program sums the two buffers in FP32 and rounds to BF16. A second Notify pair
ensures both reads finish before either rank overwrites the shared slot.
There is no software polling of cacheable flags. Calls must be sequential on
both ranks; independent concurrent streams are unsupported.

`npu_stream` is acquired **after** each kernel launch, flushing TorchNPU's host
submission queue before directly submitting Notify tasks. This does not wait
for device completion. Notify/memory IPC export/import flags differ (0x02
versus 0x01). IPC handles and the 2MiB buffer are owned for the worker context
lifetime so captured graphs retain valid addresses.

The production entry is `PeerAllReduce.all_reduce`, called by
`NPUCommunicator.all_reduce`. Kernels JIT on eager warmup before graph capture;
there is no new upstream override. Width/block are constexpr; scalar peer
addresses are excluded from value specialization. Runtime compilation variants
therefore follow eligible widths, not individual tensor addresses. No global
warmup registry is required because the communicator's eager graph warmup
executes the same entry. The installed CANN must expose IPC Notify APIs.

Two-rank graph test (including masked width, maximum width, input updates and
slot reuse) compares every saved output exactly against BF16 HCCL SUM:

```bash
TASK_QUEUE_ENABLE=1 torchrun --standalone --nproc-per-node=2 \
  tests/e2e/nightly/single_node/ops/test_peer_all_reduce.py
```

Initial 2048-element microbenchmarks on PCIe 910B/CANN9.3: native HCCL graph
17.5–18.3us versus peer graph 5.7–6.6us, including both handshakes. These are
isolated device timings, not model throughput. Model results and final selection
are recorded separately in the deployment optimization log.
