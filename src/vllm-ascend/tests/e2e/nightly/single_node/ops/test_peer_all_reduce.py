# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=2 on peer-capable NPUs."""

import json
import os
import statistics

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from vllm_ascend.distributed.device_communicators.peer_all_reduce import PeerAllReduce


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("gloo")
    hccl = dist.new_group(backend="hccl")
    peer = PeerAllReduce(dist.group.WORLD)
    torch.manual_seed(42 + rank)
    results = []
    with torch.inference_mode():
        for width in (7, 2048, 8192):
            source = torch.randn(width, device="npu", dtype=torch.bfloat16)
            expected = source.clone()
            dist.all_reduce(expected, group=hccl)
            for _ in range(2):
                output = peer.all_reduce(source)
            torch.npu.synchronize()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, auto_dispatch_capture=True):
                outputs = [peer.all_reduce(source) for _ in range(16)]
            for iteration in range(3):
                if iteration:
                    source.add_(rank + iteration)
                    expected = source.clone()
                    dist.all_reduce(expected, group=hccl)
                graph.replay()
                torch.npu.synchronize()
                for output in outputs:
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
            durations = []
            for _ in range(3):
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                durations.append(start.elapsed_time(end) * 1000 / len(outputs))
            results.append({"width": width, "us": statistics.median(durations), "exact": True})
            graph.reset()
        assert not peer.supports(torch.empty(8193, device="npu", dtype=torch.bfloat16))
        assert not peer.supports(torch.empty(8, device="npu", dtype=torch.float32))
        assert not peer.supports(torch.empty(8, device="npu", dtype=torch.bfloat16)[::2])
    print(json.dumps({"rank": rank, "results": results}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
