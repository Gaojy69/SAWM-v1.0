"""Calibrated image-to-BEV lifting, metric cell centres (+x rows, +y columns).
This is a multi-height projection with learned fusion, not a depth-supervised LSS.
"""
import torch
from torch import nn
from torch.nn import functional as F


class BEVLatentProjector(nn.Module):
    def __init__(self, d_model=256, bev_h=16, bev_w=16, nhead=8):
        super().__init__()
        self.bev_h, self.bev_w = bev_h, bev_w
        x = -32 + (torch.arange(bev_h)+0.5)*64/bev_h
        y = -32 + (torch.arange(bev_w)+0.5)*64/bev_w
        x, y, z = torch.meshgrid(x, y, torch.tensor([-1., 0., 1., 2.]), indexing='ij')
        self.register_buffer('points', torch.stack([x,y,z,torch.ones_like(x)],-1))
        self.pos = nn.Parameter(torch.randn(1,d_model,bev_h,bev_w)*0.02)
        self.fuse = nn.Sequential(nn.Conv2d(d_model,d_model,1), nn.GroupNorm(8,d_model), nn.GELU(), nn.Conv2d(d_model,d_model,1))

    def forward(self, img_feat, lidar2img, image_hw=(256,512)):
        if lidar2img.ndim == 4:
            lidar2img = lidar2img[:,0]
        projected = torch.einsum('bij,hwkj->bhwki', lidar2img.float(), self.points.float())
        depth = projected[...,2]
        uv = projected[...,:2] / depth.clamp_min(1e-5)[...,None]
        ih, iw = image_hw
        grid = torch.stack([2*(uv[...,0]+0.5)/iw-1, 2*(uv[...,1]+0.5)/ih-1],-1)
        valid = (depth>1e-5) & (grid.abs()<=1).all(-1)
        b,c,_,_ = img_feat.shape
        sampled = F.grid_sample(img_feat.float(), grid.reshape(b,self.bev_h,self.bev_w*4,2), align_corners=False)
        sampled = sampled.reshape(b,c,self.bev_h,self.bev_w,4)
        lifted = (sampled*valid[:,None]).sum(-1)/valid.sum(-1).clamp_min(1)[:,None]
        return self.fuse(lifted.to(img_feat.dtype)+self.pos)
