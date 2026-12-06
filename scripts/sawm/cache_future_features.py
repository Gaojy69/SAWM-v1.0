"""Convert SAWM target .gz files to frozen image-feature .npz caches.
Run after raw target caching; preserves online EMA target-projector semantics.
"""
import argparse,gzip,pickle
from pathlib import Path
import numpy as np
import torch
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
from navsim.agents.sawm_jepa.bevformer.simple_image_encoder import ImgEncoder
p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('output');p.add_argument('--checkpoint',default='');a=p.parse_args()
model=ImgEncoder(SAWMJEPAConfig(vjepa_checkpoint=a.checkpoint)).cuda().eval()
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None]
with torch.no_grad():
    for path in Path(a.cache).rglob('sawm_target_v1*.gz'):
        with gzip.open(path,'rb') as f: target=pickle.load(f)
        pairs=target['future_camera_pairs'].cuda()
        raw=model.img_backbone(((pairs-mean)/std).permute(0,2,1,3,4))
        feats=raw.transpose(1,2).reshape(len(pairs),1024,16,32)
        np.savez_compressed(out/f"{target['token']}.npz",future_img_features=feats.half().cpu().numpy(),future_lidar2img=target['future_lidar2img'].numpy())
