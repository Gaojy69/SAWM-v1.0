import math
import pytest
import torch
from navsim.agents.sawm_jepa.sa_jepa_world_model import SAJEPAWorldModel,warp_bev_ego_motion
from navsim.agents.sawm_jepa.future_feedback_refiner import FutureFeedbackGeometryRefiner
from navsim.agents.sawm_jepa.surprise_selector import CorridorSurpriseAdaptiveSelector
from navsim.agents.sawm_jepa.losses import counterfactual_loss,semantic_consistency_targets
from navsim.agents.sawm_jepa.bev_latent_projector import BEVLatentProjector
from navsim.agents.sawm_jepa.bevformer.torch_deformable import multi_scale_deformable_attn_pytorch


def test_warp_identity_translation_rotation():
    z=torch.zeros(1,1,16,16); z[0,0,10,8]=1
    torch.testing.assert_close(warp_bev_ego_motion(z,torch.zeros(1,3)),z)
    w=warp_bev_ego_motion(z,torch.tensor([[8.,0.,0.]]))
    assert divmod(w.argmax().item(),16)==(8,8)
    w=warp_bev_ego_motion(z,torch.tensor([[0.,0.,math.pi/2]]))
    assert divmod(w.argmax().item(),16)==(8,5)


def test_deltas_wrap_and_local_coordinates():
    p=torch.zeros(1,1,8,3)
    p[:,:,1]=torch.tensor([1.,2.,math.pi/2])
    p[:,:,3]=torch.tensor([1.,4.,math.pi/2])
    delta=SAJEPAWorldModel.proposals_to_step_deltas(p)
    torch.testing.assert_close(delta[0,0,1],torch.tensor([2.,0.,0.]),atol=1e-6,rtol=1e-6)
    p[:,:,1,2]=3.13; p[:,:,3,2]=-3.13
    assert abs(SAJEPAWorldModel.proposals_to_step_deltas(p)[0,0,1,2])<.03


def test_32_rollouts_and_gradient_and_bounds():
    torch.manual_seed(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    wm=SAJEPAWorldModel(d_model=32,num_layers=2,bev_h=8,bev_w=8).to(device)
    ref=FutureFeedbackGeometryRefiner(d_model=32).to(device)
    z=torch.randn(1,32,8,8,device=device,requires_grad=True)
    sem=torch.randn(1,8,32,device=device,requires_grad=True)
    p=torch.randn(1,32,8,3,device=device)*.1
    q=torch.randn(1,256,32,device=device,requires_grad=True)
    future,ego,col,area=wm.rollout(z,p,sem)
    assert future.shape==(1,32,4,32,8,8)
    assert col.shape==(1,32,4,2,9) and area.shape==(1,32,4,2)
    qr,final=ref(q,p,ego,sem)
    assert ((final-p).abs()<=ref.max_delta+1e-6).all()
    (future.square().mean()+col.square().mean()+area.square().mean()+qr.square().mean()).backward()
    assert sem.grad.abs().sum()>0 and z.grad.abs().sum()>0
    assert all(p.grad is not None for p in wm.parameters())


def test_cf_uses_exact_keyframes_and_empty_collision_masks():
    corners=torch.zeros(1,32,40,2,4,2); valid=torch.zeros(1,32,40,2,dtype=torch.bool)
    areas=torch.zeros(1,32,40,2)
    corners[:,:,9::10]=3; valid[:,:,9::10]=True
    col=torch.zeros(1,32,4,2,9,requires_grad=True); area=torch.zeros(1,32,4,2,requires_grad=True)
    l1,ce,al=counterfactual_loss(col,area,corners,valid,areas)
    assert l1.item()==3
    (l1+ce+al).backward()
    assert col.grad.abs().sum()>0
    l1,_,_=counterfactual_loss(col,area,corners,valid&False,areas)
    assert l1.item()==0


def test_surprise_prior_statistics_and_reset():
    sel=CorridorSurpriseAdaptiveSelector(topk=16)
    z=torch.zeros(1,8,16,16); p=torch.zeros(1,32,8,3)
    assert sel.compute_surprise(z,None,p).item()==0
    sel.compute_surprise(z,z,p)
    # Second observation must compare with old stats before incorporating spike.
    e=sel.compute_surprise(z+10,z,p)
    assert e.item()>10
    phys=torch.tensor([[0.,1.]]); comfort=torch.tensor([[1.,0.]])
    low=sel.fuse_scores(phys,None,comfort,torch.tensor([0.]))
    high=sel.fuse_scores(phys,None,comfort,e)
    assert high[0,1]>low[0,1]
    sel.reset_episode_stats(); assert not sel.has_stats
    assert sel.build_corridor_mask(torch.full((1,1,8,3),1000.)).sum()>0 # segment includes origin


def test_semantic_teacher_distinguishes_intent():
    p=torch.zeros(1,2,8,3); p[:,0,-1,2]=.8; p[:,1,-1,2]=-.8
    left,_=semantic_consistency_targets(p,torch.tensor([1]))
    right,_=semantic_consistency_targets(p,torch.tensor([2]))
    assert left[0,0]>left[0,1] and right[0,0]<right[0,1]


def test_calibrated_lift_and_sampling_gradient():
    lift=BEVLatentProjector(32,8,8)
    image=torch.randn(1,32,16,32,requires_grad=True)
    matrix=torch.eye(4)[None]; matrix[:,2,3]=64; matrix[:,0,3]=256*64; matrix[:,1,3]=128*64
    out=lift(image,matrix); assert out.shape==(1,32,8,8)
    out.square().mean().backward(); assert image.grad.abs().sum()>0
    value=torch.arange(4.).view(1,4,1,1).requires_grad_()
    grid=torch.tensor([[[[[[.25,.25]]]]]])
    result=multi_scale_deformable_attn_pytorch(value,torch.tensor([[2,2]]),grid,torch.ones(1,1,1,1,1))
    torch.testing.assert_close(result,torch.zeros(1,1,1))
    result.sum().backward(); assert value.grad[0,0].item()==1


def test_counterfactual_corners_in_future_ego_frame():
    corners=torch.zeros(1,1,40,2,4,2);corners[...,0]=10
    proposals=torch.zeros(1,1,8,3);proposals[...,0]=10
    valid=torch.ones(1,1,40,2,dtype=torch.bool)
    l1,_,_=counterfactual_loss(torch.zeros(1,1,4,2,9),torch.zeros(1,1,4,2),corners,valid,torch.zeros(1,1,40,2),proposals)
    assert l1.item()==0


def test_half_second_rollout():
    wm=SAJEPAWorldModel(d_model=32,num_layers=1,bev_h=8,bev_w=8)
    z=torch.randn(1,32,8,8);sem=torch.randn(1,8,32)
    p=torch.zeros(1,1,8,3);p[:,:,0,0]=2
    future,ego,col,area=wm.rollout(z,p,sem,key_indices=(0,),step_seconds=.5)
    assert future.shape==(1,1,1,32,8,8)
    assert col.shape==(1,1,1,2,9)
    future.mean().backward();assert wm.act_enc[0].weight.grad.abs().sum()>0
