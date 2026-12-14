# SPDX-License-Identifier: Apache-2.0
"""L2 weight prefetch for decode-time GEMV weight streaming.

A decode GEMV is bandwidth bound on its weight read. Between two weight reads
the block loop runs small vector kernels whose HBM demand is negligible, so
staging the next weight while they run moves that read off the critical path.
``npu_prefetch`` starts after ``dependency`` is produced, so callers pass the
tensor that the preceding matmul returns.

The decision is a pure function of the typed config and the static weight
size, so tracing it into the compiled model keeps the same choice at capture
and replay.
"""

import torch

from vllm_ascend.ascend_config import get_ascend_config

# Below this size the prefetch task costs more than the read it hides.
_MIN_PREFETCH_BYTES = 2 * 1024 * 1024


def prefetch_weight(weight: torch.Tensor | None, dependency: torch.Tensor) -> None:
    """Ask the device to stage ``weight`` in L2 while ``dependency`` produces."""
    if weight is None or not get_ascend_config().enable_weight_prefetch:
        return
    nbytes = weight.numel() * weight.element_size()
    if nbytes < _MIN_PREFETCH_BYTES:
        return
    # The op runs the prefetch on a side stream so the read overlaps the small
    # kernels after the producer instead of serializing the main stream.
    torch.ops.vllm.qwen4_exp_prefetch_weight(weight, dependency, nbytes)
