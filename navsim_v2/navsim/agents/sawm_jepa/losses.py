"""Explicit simulator time alignment and semantic intent supervision."""
import torch
from torch.nn import functional as F


def counterfactual_loss(pred_col,pred_area,gt_corners,gt_valid,gt_areas,proposals=None):
    # Upstream returns B,P,40,2,4,2 and B,P,40,2; not B,P,8,40,... .
    if gt_corners.shape[2:]!=(40,2,4,2) or gt_areas.shape[2:]!=(40,2):
        raise ValueError(f'Unexpected simulator contract: {gt_corners.shape}, {gt_areas.shape}')
    corners=gt_corners[:,:,9::10]
    if proposals is not None:
        pose=proposals.detach()[:,:,1::2]
        delta=corners-pose[...,:2][:,:,:,None,None,:]
        yaw=pose[...,2][:,:,:,None,None]
        corners=torch.stack([yaw.cos()*delta[...,0]+yaw.sin()*delta[...,1],-yaw.sin()*delta[...,0]+yaw.cos()*delta[...,1]],-1)
    corners=corners.flatten(-2)
    valid=gt_valid[:,:,9::10].bool()
    area=gt_areas[:,:,9::10].float()
    regression=F.l1_loss(pred_col[...,:8].float(),corners.float(),reduction='none')
    l1=(regression*valid[...,None]).sum()/(valid.sum()*8).clamp_min(1)
    ce=F.binary_cross_entropy_with_logits(pred_col[...,8].float(),valid.float())
    area_loss=F.binary_cross_entropy_with_logits(pred_area.float(),area)
    return l1,ce,area_loss


def semantic_consistency_targets(proposals,intent):
    """Documented intent-rule teacher, NOT a physical-score copy.
    Other scene attributes train the anchor and future predictor, not this rule.
    """
    end=proposals.detach()[:,:,-1]
    yaw=end[...,2]; distance=end[...,:2].norm(dim=-1)
    labels=torch.stack([torch.exp(-yaw.abs()*4),torch.sigmoid((yaw-.2)*8),
                        torch.sigmoid((-yaw-.2)*8),torch.exp(-distance/2)],-1)
    valid=(intent>=0)&(intent<4)
    selected=labels.gather(-1,intent.clamp(0,3)[:,None,None].expand(-1,labels.shape[1],1)).squeeze(-1)
    return selected,valid
