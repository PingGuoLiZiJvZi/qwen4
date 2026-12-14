"""Private M=1 QSA main Q/K preparation candidate; initialize before graph capture.

The model owner must also prove Q8/K1, head256, rotary64, NeoX,
interleaved [11,11,10], Gemma weight_offset=1, equal Q/K epsilon, and the
valid Torch cache indexing domain. Call inside an opaque custom op when
integrating; ctypes must never be traced by Dynamo.
"""
import ctypes
import math
from pathlib import Path
import torch
import torch_npu

class NativeMainPrepare:
    def __init__(self, device, library=None):
        self.device=torch.device(device)
        if self.device.index is None:self.device=torch.device('npu',torch.npu.current_device())
        if not torch.npu.get_device_name(self.device).startswith('Ascend910B4'):
            raise RuntimeError('r50 candidate requires measured Ascend910B4')
        self.library=Path(library or Path(__file__).resolve().parents[1]/'libqwen4_main_prepare.so')
        self.lib=ctypes.CDLL(str(self.library))
        self.launch=self.lib.qwen4_main_prepare_launch
        self.launch.argtypes=[ctypes.c_void_p]*10+[ctypes.c_float,ctypes.c_uint64,ctypes.c_uint32]
        self.launch.restype=ctypes.c_int
        indices=[]
        for j in range(64):
            lane=j%32
            axis=1 if lane%3==1 else 2 if lane%3==2 and lane<30 else 0
            indices.append((axis*64+j)*4)
        self.indices=torch.tensor(indices,device=self.device,dtype=torch.uint32)

    def supports(self,projection,qw,kw,cache,positions,eps):
        tensors=(projection,qw,kw,cache,positions)
        return bool(all(isinstance(x,torch.Tensor) and x.device==self.device and torch_npu.get_npu_format(x) in (0,2) for x in tensors)
                    and projection.dtype==qw.dtype==kw.dtype==cache.dtype==torch.bfloat16
                    and tuple(projection.shape)==(1,4608) and projection.is_contiguous()
                    and tuple(qw.shape)==tuple(kw.shape)==(256,) and qw.is_contiguous() and kw.is_contiguous()
                    and cache.ndim==2 and cache.shape[1]==64 and 0<cache.shape[0]<(1<<31) and cache.is_contiguous()
                    and positions.dtype==torch.int64 and tuple(positions.shape)==(3,1)
                    and positions.stride(0)>=1 and positions.stride(1)==1
                    and math.isfinite(eps) and eps>0)

    def __call__(self,projection,qw,kw,cache,positions,eps):
        if not self.supports(projection,qw,kw,cache,positions,eps):
            raise ValueError('Unsupported r50 metadata: caller must use original path')
        q=torch.empty((1,2048),device=self.device,dtype=torch.bfloat16)
        k=torch.empty((1,256),device=self.device,dtype=torch.bfloat16)
        gate=torch.empty_like(q)
        code=self.launch(torch.npu.current_stream(self.device).npu_stream,
                         projection.data_ptr(),qw.data_ptr(),kw.data_ptr(),cache.data_ptr(),positions.data_ptr(),self.indices.data_ptr(),
                         q.data_ptr(),k.data_ptr(),gate.data_ptr(),eps,positions.stride(0),cache.shape[0])
        if code:raise RuntimeError(f'r50 launch failed: {code}')
        return q,k,projection[:,4352:],gate

# Created once in the owner constructor, never in a captured token step.
_ENGINES={}
def initialize_qsa_main_prepare(device):
    if not torch.npu.get_device_name(device).startswith('Ascend910B4'):
        return
    if device not in _ENGINES:
        engine=NativeMainPrepare(device)
        p=torch.zeros((1,4608),device=device,dtype=torch.bfloat16)
        w=torch.zeros((256,),device=device,dtype=torch.bfloat16)
        c=torch.zeros((1,64),device=device,dtype=torch.bfloat16)
        positions=torch.zeros((3,1),device=device,dtype=torch.int64)
        engine(p,w,w,c,positions,1e-6)
        _ENGINES[device]=engine

def _prepare(projection:torch.Tensor,qw:torch.Tensor,kw:torch.Tensor,cache:torch.Tensor,positions:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    engine=_ENGINES.get(projection.device)
    if engine is not None and engine.supports(projection,qw,kw,cache,positions,eps):
        q,k,_,g=engine(projection,qw,kw,cache,positions,eps)
        return q,k,g
    # Retain the existing math path if any metadata guard fails at execution.
    from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
    qg,k,_=projection.split([4096,256,256],dim=-1)
    q,g=qg.view(1,8,512).chunk(2,dim=-1)
    q=q.reshape(1,2048);g=g.reshape(1,2048)
    q,_=torch.ops._C_ascend.npu_gemma_rms_norm(q.view(1,8,256),qw,eps)
    k,_=torch.ops._C_ascend.npu_gemma_rms_norm(k.view(1,1,256),kw,eps)
    cs=cache[positions];cos,sin=cs.chunk(2,dim=-1)
    q,k=triton_mrope(q.view(1,2048),k.view(1,256),cos.contiguous(),sin.contiguous(),[11,11,10],256,64,True,True)
    return q,k,g

def _fake(projection,qw,kw,cache,positions,eps):
    return (projection.new_empty((1,2048)),projection.new_empty((1,256)),projection.new_empty((1,2048)))

from vllm.utils.torch_utils import direct_register_custom_op
direct_register_custom_op(op_name='qwen4_main_prepare',op_func=_prepare,fake_impl=_fake,mutates_args=[],dispatch_key='PrivateUse1')
