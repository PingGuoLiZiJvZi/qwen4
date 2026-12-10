# SPDX-License-Identifier: Apache-2.0
"""Private metadata-only wrapper; construct before graph capture.

Use inside an existing opaque QSA transaction. No ctypes or storage inspection
may be traced by Dynamo. Original score arithmetic and cache updates are owned
by the caller; this operation consumes their ready FP32 scores.
"""
import ctypes
from pathlib import Path
import torch
import torch_npu

class NativeQsaSelection:
    def __init__(self,device,library=None):
        self.device=torch.device(device)
        if self.device.index is None:self.device=torch.device('npu',torch.npu.current_device())
        if not torch.npu.get_device_name(self.device).startswith('Ascend910B4'):
            raise RuntimeError('QSA selection candidate requires measured Ascend910B4')
        path=Path(library or Path(__file__).resolve().parents[1]/'libqwen4_qsa_selection.so')
        if not path.is_file():raise RuntimeError(f'Missing native QSA selection library: {path}')
        self.library=ctypes.CDLL(str(path));self.launch=self.library.qwen4_qsa_selection_launch
        self.launch.argtypes=[ctypes.c_void_p]*9;self.launch.restype=ctypes.c_int
        # Immutable integer labels, allocated once rather than per token.
        self.indices=torch.arange(8192,device=self.device,dtype=torch.int32).to(torch.uint32)

    def supports(self,scores,positions,lengths,requests,out):
        tensors=(scores,positions,lengths,requests,out)
        return bool(all(t.device==self.device and t.is_contiguous() and torch_npu.get_npu_format(t) in (0,2) for t in tensors)
                    and scores.shape==(8192,) and scores.dtype==torch.float32
                    and positions.shape==lengths.shape==requests.shape==(1,)
                    and positions.dtype==torch.int64 and lengths.dtype==requests.dtype==torch.int32
                    and out.shape==(1,2051) and out.dtype==torch.int32)

    def finish(self,scores,positions,lengths,requests,out):
        if not self.supports(scores,positions,lengths,requests,out):
            raise ValueError('Unsupported metadata: retain original TopK/pack/rows')
        sparse=torch.empty((1,1,512),device=self.device,dtype=torch.int32)
        count=torch.empty((1,1),device=self.device,dtype=torch.int32)
        code=self.launch(torch.npu.current_stream(self.device).npu_stream,scores.data_ptr(),self.indices.data_ptr(),
                         positions.data_ptr(),lengths.data_ptr(),requests.data_ptr(),out.data_ptr(),sparse.data_ptr(),count.data_ptr())
        if code:raise RuntimeError(f'Native QSA selection failed: {code}')
        return sparse,count

_ENGINES={}
def initialize_qsa_selection(device):
    from vllm_ascend.ascend_config import get_ascend_config
    config=get_ascend_config()
    if not config.enable_native_qsa or not config.enable_single_token_indexer:
        raise ValueError('enable_native_qsa_selection requires enable_native_qsa and enable_single_token_indexer')
    if not torch.npu.get_device_name(device).startswith('Ascend910B4'):
        return
    if device not in _ENGINES:
        engine=NativeQsaSelection(device)
        scores=torch.full((8192,),-float('inf'),device=device,dtype=torch.float32)
        pos=torch.full((1,),-1,device=device,dtype=torch.int64)
        lengths=torch.zeros((1,),device=device,dtype=torch.int32)
        requests=torch.zeros_like(lengths)
        out=torch.empty((1,2051),device=device,dtype=torch.int32)
        engine.finish(scores,pos,lengths,requests,out)
        _ENGINES[device]=engine

def maybe_native_qsa_selection(query,cache,weights,table,lengths,positions,requests,max_seq_len,out):
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.ops.triton.qwen4_exp.decode_indexer import supports_single_token_indexer
    config=get_ascend_config()
    engine=_ENGINES.get(query.device)
    if (not config.enable_native_qsa_selection or not config.enable_native_qsa or engine is None
            or max_seq_len!=32768 or out is None
            or not supports_single_token_indexer(query,cache,weights,table,lengths,max_seq_len)
            or positions.shape!=(1,) or positions.dtype!=torch.int64
            or requests.shape!=(1,) or requests.dtype!=torch.int32
            or out.shape!=(1,2051) or out.dtype!=torch.int32
            or any(t.device!=query.device or not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0,2)
                   for t in (positions,requests,out))):
        return None
    # Cache compression/update has completed in the caller before this point.
    # Keep existing scoring mathematics and the same dynamic table/lengths.
    scores=torch.ops.vllm.qwen4_decode_scores(query,cache,weights,table,lengths,max_seq_len)
    return engine.finish(scores,positions,lengths,requests,out)
