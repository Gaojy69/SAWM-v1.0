"""Portable PyTorch deformable attention (same sampling equation as MMCV).
Avoids ABI-specific mmcv-full extensions; autograd works on CPU/CUDA/BF16.
"""
import torch
from torch import nn
from torch.nn import functional as F


def multi_scale_deformable_attn_pytorch(value,spatial_shapes,sampling_locations,attention_weights):
    b,_,heads,d=value.shape
    _,q,_,levels,points,_=sampling_locations.shape
    chunks=value.split([int(h*w) for h,w in spatial_shapes],dim=1)
    samples=[]
    for level,(h,w) in enumerate(spatial_shapes.tolist()):
        feature=chunks[level].permute(0,2,3,1).reshape(b*heads,d,h,w)
        grid=(2*sampling_locations[:,:,:,level]-1).permute(0,2,1,3,4).reshape(b*heads,q,points,2)
        samples.append(F.grid_sample(feature.float(),grid.float(),align_corners=False))
    sampled=torch.stack(samples,dim=-2).flatten(-2)
    weights=attention_weights.permute(0,2,1,3,4).reshape(b*heads,1,q,levels*points)
    output=(sampled*weights.float()).sum(-1).reshape(b,heads*d,q).transpose(1,2)
    return output.to(value.dtype).contiguous()


class LearnedPositionalEncoding(nn.Module):
    def __init__(self,num_feats,row_num_embed,col_num_embed):
        super().__init__()
        self.row_embed=nn.Embedding(row_num_embed,num_feats)
        self.col_embed=nn.Embedding(col_num_embed,num_feats)
        nn.init.uniform_(self.row_embed.weight); nn.init.uniform_(self.col_embed.weight)
    def forward(self,mask):
        b,h,w=mask.shape
        x=self.col_embed(torch.arange(w,device=mask.device))
        y=self.row_embed(torch.arange(h,device=mask.device))
        return torch.cat([x[None].expand(h,-1,-1),y[:,None].expand(-1,w,-1)],-1).permute(2,0,1)[None].expand(b,-1,-1,-1)
