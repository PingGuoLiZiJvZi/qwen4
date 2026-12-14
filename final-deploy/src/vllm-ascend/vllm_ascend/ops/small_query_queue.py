# SPDX-License-Identifier: Apache-2.0
"""Tensor-only AOT calls submitted through TorchNPU's ordered task queue."""
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def load_small_query_queue_bridge(directory: str) -> None:
    # Load at component initialization, before capture. Importing this module is inert.
    path=Path(directory)/'libsmall_query_queue_bridge.so'
    if not path.is_file():
        raise RuntimeError(f'Missing {path}; rebuild the small-query queue bridge')
    import torch_npu  # Register PrivateUse1 and resolve libtorch_npu before loading the bridge.
    torch.ops.load_library(str(path))
    def gather_fake(input_ids,positions,logits_indices,expanded_idx_mapping,expanded_local_pos,prefill_len):
        return input_ids.new_empty(logits_indices.shape),positions.new_empty(logits_indices.shape)
    def rope_fake(output,prefill,delta,mapping,starts,lengths,source,out_stride,req_stride,axis_stride,abi_version,rows):
        return True
    torch.library.register_fake('vllm_ascend::small_query_draft_gather_queue',gather_fake)
    torch.library.register_fake('vllm_ascend::small_query_rope_prepare_queue',rope_fake)

class SmallQueryQueueBridge:
    def __init__(self,device,directory=None):
        self.device=torch.device(device)
        self.supported = (self.device.type == "npu" and
            torch.npu.get_device_name(self.device).startswith("Ascend910B4"))
        self._warm_owners=None
        if not self.supported:return
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("Set the worker current NPU device before initializing the small-query queue bridge")
        if directory is None:directory=Path(__file__).resolve().parents[1]
        load_small_query_queue_bridge(str(directory))
        self._warm_owners=None
    def supports_gather(self,input_ids,positions,logits_indices,expanded_idx_mapping,expanded_local_pos,prefill_len):
        tensors=(input_ids,positions,logits_indices,expanded_idx_mapping,expanded_local_pos,prefill_len)
        rows=logits_indices.numel()
        return (self.supported and rows in (1,3) and input_ids.numel()==positions.numel()>0 and prefill_len.numel()>0
            and expanded_idx_mapping.numel()==expanded_local_pos.numel()==rows
            and input_ids.dtype==torch.int32 and positions.dtype==logits_indices.dtype==torch.int64
            and expanded_idx_mapping.dtype in (torch.int32,torch.int64)
            and expanded_local_pos.dtype==prefill_len.dtype==torch.int32
            and all(t.ndim==1 and t.is_contiguous() and t.device==self.device for t in tensors))
    def gather(self,input_ids,positions,logits_indices,expanded_idx_mapping,expanded_local_pos,prefill_len):
        return torch.ops.vllm_ascend.small_query_draft_gather_queue(input_ids,positions,logits_indices,
            expanded_idx_mapping,expanded_local_pos,prefill_len)
    def prepare_rope(self,rope,batch,requests):
        if not self.supported:return False
        rows=batch.num_tokens
        if not (batch.num_reqs==1 and rows in (1,3) and batch.num_tokens_after_padding==rows and rope.num_dims==3):
            return False
        output=rope.positions
        if output.device.type!='npu':return False
        return torch.ops.vllm_ascend.small_query_rope_prepare_queue(output,rope.prefill_positions.gpu,
            rope.prefill_delta.gpu,batch.idx_mapping,batch.query_start_loc,requests.prefill_len.gpu,batch.positions,
            output.stride(0),3*rope.max_model_len,rope.max_model_len,2 if rows==1 else 3,rows)
    def warmup(self):
        if not self.supported or self._warm_owners is not None:return
        if torch.npu.is_current_stream_capturing():raise RuntimeError('Initialize the small-query queue bridge before capture')
        ids=torch.zeros(3,dtype=torch.int32,device=self.device)
        pos=torch.arange(3,dtype=torch.int64,device=self.device)
        idx=pos.clone();mapping=torch.zeros(3,dtype=torch.int64,device=self.device)
        local=ids.clone();prefill=torch.zeros(1,dtype=torch.int32,device=self.device)
        outputs=self.gather(ids,pos,idx,mapping,local,prefill)
        rope_output=torch.empty((3,4),dtype=torch.int64,device=self.device)
        rope_prefill=torch.zeros((3,4),dtype=torch.int32,device=self.device)
        starts=torch.tensor([0,3],dtype=torch.int32,device=self.device)
        torch.ops.vllm_ascend.small_query_rope_prepare_queue(rope_output,rope_prefill,prefill,mapping[:1],starts,prefill,pos,4,12,4,3,3)
        starts1=torch.tensor([0,1],dtype=torch.int32,device=self.device)
        torch.ops.vllm_ascend.small_query_rope_prepare_queue(rope_output,rope_prefill,prefill,mapping[:1],starts1,prefill,pos,4,12,4,2,1)
        self._warm_owners=(ids,pos,idx,mapping,local,prefill,outputs,rope_output,rope_prefill,starts,starts1)
        torch.npu.synchronize(self.device)


@lru_cache(maxsize=8)
def get_small_query_queue_bridge(device: torch.device) -> SmallQueryQueueBridge:
    # One owner per worker/device; startup only. Runtime dispatch does not load libraries.
    return SmallQueryQueueBridge(device)
