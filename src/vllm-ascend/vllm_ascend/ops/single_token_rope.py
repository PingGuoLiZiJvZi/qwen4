# SPDX-License-Identifier: Apache-2.0
"""One-token MRoPE position preparation outside the model graph.

The model state owns the native handle. Inputs are the original dynamic device
buffers; prefill/decode choice, request slot and delta are never frozen.
"""
import ctypes
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger


class SingleTokenRope:
    def __init__(self):
        self._logged = False
        path = Path(__file__).resolve().parents[1] / "libsingle_token_rope.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling enable_single_token_rope_prepare")
        self.library = ctypes.CDLL(str(path))
        self.library.single_token_rope_v2_launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint64] * 3 + [ctypes.c_uint32]
        self.library.single_token_rope_v2_launch.restype = ctypes.c_int

    def prepare(self, rope, batch, requests) -> bool:
        """Return False for unsupported metadata; the caller uses RopeState."""
        if not (batch.num_reqs == batch.num_tokens == batch.num_tokens_after_padding == 1 and rope.num_dims == 3):
            return False
        output, prefill = rope.positions, rope.prefill_positions.gpu
        delta, mapping = rope.prefill_delta.gpu, batch.idx_mapping
        starts, lengths, source = batch.query_start_loc, requests.prefill_len.gpu, batch.positions
        tensors = (output, prefill, delta, mapping, starts, lengths, source)
        if not (
            output.device.type == "npu"
            and all(t.device == output.device and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
            and output.dtype == source.dtype == torch.int64
            and all(t.dtype == torch.int32 for t in (prefill, delta, starts, lengths))
            and mapping.dtype in (torch.int32, torch.int64)
            and output.ndim == 2 and output.shape[0] == 3 and output.stride(1) == 1
            and all(t.is_contiguous() for t in (prefill, delta, mapping, starts, lengths, source))
            and prefill.numel() >= delta.numel() * 3 * rope.max_model_len
            and starts.numel() >= 2 and mapping.numel() >= 1 and source.numel() >= 1
        ):
            return False
        code = self.library.single_token_rope_v2_launch(
            torch.npu.current_stream(output.device).npu_stream, output.data_ptr(), prefill.data_ptr(),
            delta.data_ptr(), mapping.data_ptr(), starts.data_ptr(), lengths.data_ptr(), source.data_ptr(),
            output.stride(0), 3 * rope.max_model_len, rope.max_model_len, mapping.dtype == torch.int64,
        )
        if code:
            raise RuntimeError(f"Single-token RoPE preparation failed: {code}")
        if not self._logged:
            logger.info("Using native single-token RoPE position preparation on %s", output.device)
            self._logged = True
        return True
