"""NCCL and BF16 preflight, independent of data/model smoke tests."""
from datetime import timedelta
import json,os
import torch
import torch.distributed as dist
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=timedelta(seconds=90))
try:
 value=torch.tensor(float(dist.get_rank()+1),device=f'cuda:{rank}')
 dist.all_reduce(value)
 assert value.item()==dist.get_world_size()*(dist.get_world_size()+1)/2
 assert torch.cuda.is_bf16_supported()
 a=torch.randn(64,64,device=f'cuda:{rank}',dtype=torch.bfloat16)
 assert torch.isfinite(a@a.T).all()
 print(json.dumps(dict(rank=dist.get_rank(),world_size=dist.get_world_size(),device=torch.cuda.get_device_name(rank),all_reduce_result=float(value),bf16=True)),flush=True)
finally:
 dist.destroy_process_group()
