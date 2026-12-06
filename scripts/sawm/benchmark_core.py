"""Synthetic full-size world/refiner benchmark; no data or pretrained encoder."""
import json,time
import torch
from navsim.agents.sawm_jepa.sa_jepa_world_model import SAJEPAWorldModel
from navsim.agents.sawm_jepa.future_feedback_refiner import FutureFeedbackGeometryRefiner
wm=SAJEPAWorldModel().cuda().train();ref=FutureFeedbackGeometryRefiner().cuda().train()
z=torch.randn(1,256,16,16,device='cuda',requires_grad=True)
s=torch.randn(1,8,256,device='cuda',requires_grad=True)
p=torch.zeros(1,32,8,3,device='cuda');p[...,0]=torch.arange(1,9,device='cuda')[None,None]*2
q=torch.randn(1,256,256,device='cuda',requires_grad=True)
torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
with torch.autocast('cuda',dtype=torch.bfloat16):
    future,ego,col,area=wm.rollout(z,p,s)
    qr,final=ref(q,p,ego,s)
    loss=future.square().mean()+col.square().mean()+area.square().mean()+qr.square().mean()+final.square().mean()
loss.backward();torch.cuda.synchronize()
print(json.dumps({'device':torch.cuda.get_device_name(),'future_shape':list(future.shape),'seconds_forward_backward':time.perf_counter()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'semantic_gradient_l1':s.grad.abs().sum().item(),'finite_loss':torch.isfinite(loss).item()},indent=2))
