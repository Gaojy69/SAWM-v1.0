"""Transfer matching Drive-JEPA / Stage-1 weights explicitly; report every skip.
Usage: python warmstart.py BASELINE.ckpt OUTPUT.pt
SAWM evaluation checkpoint loading remains strict; use Lightning warm-start
state via the saved state_dict (new parameters retain their initialization).
"""
import argparse
import json
import torch
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
from navsim.agents.sawm_jepa.sawm_jepa_agent import SAWMJEPAAgent
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--stage2',action='store_true');p.add_argument('--vlm',default='Qwen/Qwen2.5-VL-3B-Instruct');a=p.parse_args()
agent=SAWMJEPAAgent(SAWMJEPAConfig(enable_vlm=a.stage2,vlm_model_name=a.vlm),1e-4,checkpoint_path='')
src=torch.load(a.source,map_location='cpu',weights_only=False)['state_dict']
src={k.removeprefix('agent.'):v for k,v in src.items()}
current=agent.state_dict();match={k:v for k,v in src.items() if k in current and current[k].shape==v.shape}
result=agent.load_state_dict(match,strict=False)
agent._pad_model.target_projector.load_state_dict(agent._pad_model.bev_projector.state_dict())
agent._pad_model.target_image_projector.load_state_dict(agent._pad_model._backbone.projector.state_dict())
torch.save({'state_dict':agent.state_dict()},a.destination)
print(json.dumps({'loaded':len(match),'missing':result.missing_keys,'skipped':[k for k in src if k not in match]},indent=2))
