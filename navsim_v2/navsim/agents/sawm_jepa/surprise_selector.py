"""Episode-local corridor surprise, normalized against PRIOR statistics."""
import torch
from torch import nn
from torch.nn import functional as F


class CorridorSurpriseAdaptiveSelector(nn.Module):
    def __init__(self, alpha0=.125,beta0=.25,beta1=.75,kappa=1.5,tau0=.5,gamma=2.,topk=16,ema_momentum=.05):
        super().__init__()
        self.alpha0,self.beta0,self.beta1=alpha0,beta0,beta1
        self.kappa,self.tau0,self.gamma=kappa,tau0,gamma
        self.topk,self.ema_momentum=topk,ema_momentum
        self.register_buffer('ema_mean',torch.tensor(0.),persistent=False)
        self.register_buffer('ema_var',torch.tensor(1.),persistent=False)
        self.register_buffer('has_stats',torch.tensor(False),persistent=False)

    def reset_episode_stats(self):
        self.ema_mean.zero_(); self.ema_var.fill_(1); self.has_stats.fill_(False)

    @staticmethod
    def build_corridor_mask(proposals,H=16,W=16):
        # Densely rasterize segments, excluding out-of-range points (no edge clamping).
        pts=proposals[...,:2]
        prev=torch.cat([torch.zeros_like(pts[:,:,:1]),pts[:,:,:-1]],2)
        u=torch.linspace(0,1,32,device=pts.device)
        xy=prev[...,None,:]+(pts-prev)[...,None,:]*u[None,None,None,:,None]
        ix=((xy[...,0]+32)/64*H).floor().long()
        iy=((xy[...,1]+32)/64*W).floor().long()
        valid=(ix>=0)&(ix<H)&(iy>=0)&(iy<W)
        flat=pts.new_zeros(pts.shape[0],H*W)
        flat.scatter_add_(1,(ix.clamp(0,H-1)*W+iy.clamp(0,W-1)).flatten(1),valid.to(pts.dtype).flatten(1))
        return F.max_pool2d((flat.reshape(-1,1,H,W)>0).float(),3,1,1)

    @torch.no_grad()
    def compute_surprise(self,z_bev_curr,z_bev_pred_prev,proposals,update_stats=True):
        if z_bev_pred_prev is None:
            return z_bev_curr.new_zeros(z_bev_curr.shape[0])
        if update_stats and z_bev_curr.shape[0]!=1:
            raise ValueError('Stateful surprise requires a single chronological stream')
        h,w=z_bev_curr.shape[-2:]
        mask=self.build_corridor_mask(proposals,h,w).bool().flatten(1)
        err=(z_bev_curr.float()-z_bev_pred_prev.float()).norm(dim=1).flatten(1)
        raw=torch.stack([e[m].topk(min(self.topk,int(m.sum()))).values.mean() if m.any() else e.sum()*0 for e,m in zip(err,mask)])
        normalized=(raw-self.ema_mean)/self.ema_var.clamp_min(.01).sqrt() if self.has_stats else raw*0
        if update_stats:
            value=raw.mean()
            if not self.has_stats:
                self.ema_mean.copy_(value); self.ema_var.fill_(1); self.has_stats.fill_(True)
            else:
                delta=value-self.ema_mean
                m=self.ema_momentum
                self.ema_mean.add_(m*delta)
                self.ema_var.copy_((1-m)*(self.ema_var+m*delta.square()))
        return normalized

    def fuse_scores(self,s_phys,s_sem,s_comfort,e_norm):
        alpha=(self.alpha0*torch.exp(-self.kappa*F.relu(e_norm-self.tau0)))[:,None]
        beta=(self.beta0+self.beta1*torch.sigmoid(self.gamma*(e_norm-self.tau0)))[:,None]
        combined=s_phys if s_sem is None else s_phys+beta*s_sem
        return combined if s_comfort is None else (1-alpha)*combined+alpha*s_comfort
