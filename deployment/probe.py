import importlib.metadata as md,json,torch,torch_npu
for p in ['torch','torch-npu','vllm','vllm-ascend','transformers']:
 try:print(p,md.version(p),flush=True)
 except md.PackageNotFoundError:pass
print('available',torch.npu.is_available(),'device_count',torch.npu.device_count(),flush=True)
for i in range(torch.npu.device_count()):
 with torch.npu.device(i):
  x=torch.ones((128,128),device=f'npu:{i}',dtype=torch.bfloat16);y=x@x
  torch.npu.synchronize(); print('device',i,torch.npu.get_device_name(i),'BF16 matmul',y[0,0].item(),str(y.dtype),flush=True)
import cann_ops_transformer
from vllm_ascend.ops.gbsa import generic_block_sparse_attention
print('QSA/GBSA imports OK',flush=True)
