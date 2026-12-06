"""Real official weights + synthetic observations; not a driving evaluation."""
import argparse,json,time
from pathlib import Path
import torch
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
from navsim.agents.sawm_jepa.sawm_jepa_model import SAWMJEPAModel
p=argparse.ArgumentParser();p.add_argument('--vlm',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2]
config=SAWMJEPAConfig(vjepa_checkpoint=str(root/'exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt'),
    enable_vlm=a.vlm,vlm_model_name=str(root/'weights/Qwen2.5-VL-3B-Instruct'))
model=SAWMJEPAModel(config).cuda().train()
cal=torch.eye(4,device='cuda')[None,None];cal[:,:,2,3]=20;cal[:,:,0,3]=5120;cal[:,:,1,3]=2560
features=dict(camera_feature_1=torch.rand(1,3,256,512,device='cuda'),camera_feature_2=torch.rand(1,3,256,512,device='cuda'),
    ego_status=torch.zeros(1,2,11,device='cuda'),lidar2img=cal,img_shape=torch.tensor([[[256.,512.,3.]]],device='cuda'),L_t=['Slow down and yield to pedestrians.'])
torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
with torch.autocast('cuda',dtype=torch.bfloat16):
    out=model(features)
    fact,_,_,_=model.world_model.rollout(out['z_bev'],torch.zeros(1,1,8,3,device='cuda'),out['c_sem'])
    target=model.target_projector(torch.randn(1,256,16,32,device='cuda'),cal).detach()
    loss=(fact[:,0]-target[:,None]).abs().mean()
loss.backward();torch.cuda.synchronize()
lora_grads=[p.grad for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None]
record={'official_weights':True,'synthetic_input':True,'vlm_enabled':a.vlm,'trajectory_shape':list(out['trajectory'].shape),'factual_loss':float(loss.detach()),'factual_lora_gradient_l1':sum(float(g.abs().sum()) for g in lora_grads),'seconds_forward_backward':time.perf_counter()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
assert torch.isfinite(loss)
if a.vlm: assert record['factual_lora_gradient_l1']>0
print('SAWM_SMOKE_RESULT='+json.dumps(record))
