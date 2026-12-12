# SPDX-License-Identifier: Apache-2.0
"""Vector kernels for a two-rank, full-precision peer sum.

The caller owns IPC memory and performs arrival/read-complete handshakes.
These kernels never poll cacheable memory for synchronization.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["address"])
def _publish_kernel(source, address, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    destination = address.to(tl.pointer_type(tl.bfloat16))
    tl.store(destination + offsets, tl.load(source + offsets, offsets < width, 0), offsets < width)


@triton.jit(do_not_specialize=["local", "remote"])
def _sum_kernel(local, remote, output, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    left = local.to(tl.pointer_type(tl.bfloat16))
    right = remote.to(tl.pointer_type(tl.bfloat16))
    value = tl.load(left + offsets, offsets < width, 0).to(tl.float32)
    value += tl.load(right + offsets, offsets < width, 0).to(tl.float32)
    tl.store(output + offsets, value, offsets < width)


# Each large-message program touches at most 4096 BF16 elements. Keeping the
# tile bounded avoids making an entire B64 hidden-state vector live in AIV UB.
_LARGE_TILE = 4096
_SINGLE_PROGRAM_LIMIT = 8192


@triton.jit(do_not_specialize=["address"])
def _publish_tiled_kernel(source, address, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    destination = address.to(tl.pointer_type(tl.bfloat16))
    tl.store(destination + offsets, tl.load(source + offsets, offsets < width, 0), offsets < width)


@triton.jit(do_not_specialize=["local", "remote"])
def _sum_tiled_kernel(local, remote, output, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    left = local.to(tl.pointer_type(tl.bfloat16))
    right = remote.to(tl.pointer_type(tl.bfloat16))
    value = tl.load(left + offsets, offsets < width, 0).to(tl.float32)
    value += tl.load(right + offsets, offsets < width, 0).to(tl.float32)
    tl.store(output + offsets, value, offsets < width)


def publish_peer_input(source: torch.Tensor, address: int) -> None:
    width = source.numel()
    if width <= _SINGLE_PROGRAM_LIMIT:
        _publish_kernel[(1,)](source, address, width, triton.next_power_of_2(width), num_warps=1)
    else:
        _publish_tiled_kernel[(triton.cdiv(width, _LARGE_TILE),)](
            source, address, width, _LARGE_TILE, num_warps=1,
        )


def sum_peer_inputs(local: int, remote: int, output: torch.Tensor) -> None:
    width = output.numel()
    if width <= _SINGLE_PROGRAM_LIMIT:
        _sum_kernel[(1,)](local, remote, output, width, triton.next_power_of_2(width), num_warps=1)
    else:
        _sum_tiled_kernel[(triton.cdiv(width, _LARGE_TILE),)](
            local, remote, output, width, _LARGE_TILE, num_warps=1,
        )
