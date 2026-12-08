"""Full WADA + SAWM + Agent loss integration; synthetic encoder/simulator fixtures.
This deliberately does not claim real dataset or pretrained-weight validation.
"""
from pathlib import Path
import numpy as np
import torch
import pytest
from torch import nn
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
import navsim.agents.sawm_jepa.sawm_jepa_model as model_module
from navsim.agents.sawm_jepa.sawm_jepa_agent import SAWMJEPAAgent


class FixtureEncoder(nn.Module):
    def __init__(self,config):
        super().__init__(); self.img_backbone=nn.Conv2d(3,1024,1); self.projector=nn.Linear(1024,config.tf_d_model)
    def forward(self,x,**kwargs):
        raw=self.img_backbone(torch.nn.functional.adaptive_avg_pool2d(x[:,-1],(16,32)))
        feat=kwargs.pop("feature_projector",self.projector)(raw.permute(0,2,3,1)).permute(0,3,1,2)
        flat=feat.flatten(2).permute(2,0,1)[None]
        return flat,torch.tensor([[16,32]],device=x.device),torch.tensor([0],device=x.device),kwargs,feat


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("optimized", [False, True])
def test_full_wada_agent_training_and_inference(monkeypatch, overlap, optimized):
    monkeypatch.setattr(model_module,'ImgEncoder',FixtureEncoder)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    cfg=SAWMJEPAConfig(optimized_scoring=optimized,overlap_simulation=overlap,tf_d_model=32,tf_d_ffn=64,wm_num_layers=1,bev_latent_h=8,bev_latent_w=8,
                       anchors_path=str(Path(__file__).resolve().parents[2]/'navsim_v2/data/8192.npy'))
    agent=SAWMJEPAAgent(cfg,1e-4,checkpoint_path='').to(dev).train()
    def fake_score(targets,proposals,test=False):
        b,p=proposals.shape[:2]
        ts=proposals.new_full((b,p,9),.5)
        return ts[...,-1],ts[...,-1].amax(-1),ts,proposals.new_zeros(b,p,40,2,4,2),torch.zeros(b,p,40,2,dtype=torch.bool,device=dev),torch.zeros(b,p,40,2,dtype=torch.bool,device=dev),[np.array([0,1,2]) for _ in range(b)]
    monkeypatch.setattr(agent,'compute_score',fake_score)
    events=[]
    def submit(targets, proposals, test=False):
        events.append('submit')
        return proposals
    def resolve(pending, targets, proposals, test=False):
        assert pending is proposals
        events.append('resolve')
        return fake_score(targets,proposals,test)
    monkeypatch.setattr(agent,'submit_scores',submit)
    monkeypatch.setattr(agent,'resolve_scores',resolve)
    def paired_submit(targets, final, coarse):
        events.append('submit_pair')
        return (targets, final, coarse)
    def paired_resolve(pending, proposals):
        events.append('resolve_pair')
        targets, final, coarse = pending
        fin, ini = fake_score(targets, final), fake_score(targets, coarse)
        return fin[2], ini[3], ini[4], ini[5], fin[6]
    monkeypatch.setattr(agent,'submit_training_scores',paired_submit)
    monkeypatch.setattr(agent,'resolve_training_scores',paired_resolve)
    hook=agent._pad_model.target_image_projector.register_forward_hook(lambda *args: events.append('target'))
    cal=torch.eye(4,device=dev)[None,None]; cal[:,:,2,3]=20; cal[:,:,0,3]=5120; cal[:,:,1,3]=2560
    features=dict(camera_feature_1=torch.rand(1,3,256,512,device=dev),camera_feature_2=torch.rand(1,3,256,512,device=dev),
        ego_status=torch.zeros(1,2,11,device=dev),lidar2img=cal,img_shape=torch.tensor([[[256.,512.,3.]]],device=dev),L_t=['go straight'])
    pred=agent(features)
    assert pred['proposals'].shape==(1,32,8,3) and len(pred['proposal_list'])==5
    targets=dict(trajectory=torch.zeros(1,8,3,device=dev),future_img_features=torch.randn(1,5,1024,16,32,device=dev),future_lidar2img=cal[:,0,None].expand(-1,5,-1,-1))
    rng = np.random.get_state()
    loss=agent.compute_loss(features,targets,pred)
    hook.remove()
    if optimized:
        assert events[0] == 'submit_pair'
        assert (events.index('target') < events.index('resolve_pair')) == overlap
    elif overlap:
        assert events[:2] == ['submit','submit']
        assert events.index('target') < events.index('resolve')
        assert events.count('resolve') == 2
    # Same proposals/labels/RNG must give the same objective in either schedule.
    np.random.set_state(rng)
    cfg.optimized_scoring = not optimized
    cfg.overlap_simulation = not overlap
    reference = agent.compute_loss(features, targets, pred)
    cfg.optimized_scoring = optimized
    cfg.overlap_simulation = overlap
    for key in loss:
        torch.testing.assert_close(loss[key], reference[key])
    del reference
    assert torch.isfinite(loss['loss'])
    loss['loss'].backward()
    missing=[name for name,p in agent.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing
    before=[p.detach().clone() for p in agent._pad_model.target_projector.parameters()]
    opt=agent.get_optimizers(); opt.step(); agent._pad_model.update_target()
    assert any(not torch.equal(a,b) for a,b in zip(before,agent._pad_model.target_projector.parameters()))
    agent.eval()
    with torch.no_grad():
        inference=agent(features)
    assert inference['trajectory'].shape==(1,8,3)
    assert agent._pad_model._previous is None  # unordered samples cannot leak state
    # Real sequential model path must consume the half-second prediction and
    # clear statistics when a different route arrives.
    features.update(stream_id='route-A',timestamp_s=0.,global_ego_pose=torch.zeros(1,3,device=dev))
    with torch.no_grad():
        agent(features)
        assert agent._pad_model._previous['half_z'].shape==(1,32,8,8)
        features['timestamp_s']=.5
        agent(features)
        assert agent._pad_model.surprise_selector.has_stats
        features.update(stream_id='route-B',timestamp_s=1.)
        agent(features)
        assert not agent._pad_model.surprise_selector.has_stats


def test_target_ema_follows_optimizer_steps_with_accumulation():
    from types import SimpleNamespace
    updates = []
    callback = SAWMJEPAAgent.get_training_callbacks(None)[0]
    trainer = SimpleNamespace(global_step=10)
    module = SimpleNamespace(agent=SimpleNamespace(_pad_model=SimpleNamespace(update_target=lambda: updates.append(trainer.global_step))))
    callback.on_train_start(trainer, module)
    for step in [10, 10, 10, 11, 11, 11, 11, 12]:
        trainer.global_step = step
        callback.on_train_batch_end(trainer, module, None, None, 0)
    assert updates == [11, 12]
