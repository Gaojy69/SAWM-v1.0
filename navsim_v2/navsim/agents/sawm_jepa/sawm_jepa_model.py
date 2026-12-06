from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.simulation.planner.pdm_planner.simulation_v2.pdm_simulator import PDMSimulator
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.evaluate.pdm_score import fast_transform_trajectory
from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_two_frame_extended_comfort,
)
from .bevformer.simple_image_encoder import ImgEncoder
from .sawm_jepa_config import SAWMJEPAConfig
from .score_module.scorer import FutureAwareDualScorer
from .traj_refiner import Traj_refiner

proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
simulator = PDMSimulator(proposal_sampling)

from copy import deepcopy
from .bev_latent_projector import BEVLatentProjector
from .semantic_encoder import SingleForwardSemanticEncoder
from .sa_jepa_world_model import SAJEPAWorldModel, warp_bev_ego_motion
from .future_feedback_refiner import FutureFeedbackGeometryRefiner
from .surprise_selector import CorridorSurpriseAdaptiveSelector


class SAWMJEPAModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.use_resnet:
            raise ValueError("SAWM uses the two-frame V-JEPA encoder")
        self._config=config
        d=config.tf_d_model
        self._backbone=ImgEncoder(config)
        if config.freeze_backbone:
            self._backbone.img_backbone.requires_grad_(False)
        self.hist_encoding=nn.Linear(11,d)
        self.init_feature=nn.Embedding(config.num_poses*config.proposal_num,d)
        shared=Traj_refiner(config)
        if not config.enable_vlm:
            shared.sem_ada.requires_grad_(False)
        self._trajectory_head=nn.ModuleList([shared for _ in range(config.ref_num)])
        self.bev_projector=BEVLatentProjector(d,config.bev_latent_h,config.bev_latent_w)
        self.target_projector=deepcopy(self.bev_projector).requires_grad_(False)
        self.target_image_projector=deepcopy(self._backbone.projector).requires_grad_(False)
        # A frozen image encoder is required for stable online/cache targets.
        if not config.freeze_backbone:
            raise ValueError("Current target implementation requires freeze_backbone=True")
        self.sem_encoder=SingleForwardSemanticEncoder(config.vlm_model_name,d,config.num_sem_queries,config.num_sem_attrs,config.vlm_lora_r) if config.enable_vlm else None
        self.world_model=SAJEPAWorldModel(d,config.wm_num_layers,config.wm_rollout_steps,config.bev_latent_h,config.bev_latent_w)
        self.geom_refiner=FutureFeedbackGeometryRefiner(d,max_xy_shift=config.max_xy_shift,max_yaw_shift=config.max_yaw_shift)
        self.scorer=FutureAwareDualScorer(config)
        self.surprise_selector=CorridorSurpriseAdaptiveSelector(alpha0=config.surprise_alpha0,beta0=config.surprise_beta0,beta1=config.surprise_beta1,topk=config.surprise_topk)
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406])[None,None,:,None,None])
        self.register_buffer('image_std',torch.tensor([.229,.224,.225])[None,None,:,None,None])
        self.reset_episode()

    def train(self, mode=True):
        super().train(mode)
        self._backbone.eval()
        self.target_projector.eval()
        self.target_image_projector.eval()
        if mode:
            self.reset_episode()
        return self

    def reset_episode(self):
        self._previous=None
        self.surprise_selector.reset_episode_stats()

    @torch.no_grad()
    def update_target(self):
        m=self._config.target_ema
        for target,source in list(zip(self.target_projector.parameters(),self.bev_projector.parameters()))+list(zip(self.target_image_projector.parameters(),self._backbone.projector.parameters())):
            target.lerp_(source,1-m)

    @torch.no_grad()
    def encode_future_targets(self, camera_pairs, lidar2img):
        # B,H,2,3,256,512; each pair is in its own future ego coordinate system.
        result=[]
        for h in range(camera_pairs.shape[1]):
            enc=self._backbone((camera_pairs[:,h]-self.image_mean)/self.image_std,img_metas={},feature_projector=self.target_image_projector)
            result.append(self.target_projector(enc[-1],lidar2img[:,h]))
        return torch.stack(result,1)

    def forward(self, features):
        camera=torch.stack([features['camera_feature_2'],features['camera_feature_1']],1)
        image=self._backbone((camera-self.image_mean)/self.image_std,img_metas=features)
        z=self.bev_projector(image[-1],features['lidar2img'])
        b=z.shape[0]
        if self.sem_encoder is not None:
            vlm_inputs=features.get('vlm_inputs')
            if vlm_inputs is None:
                vlm_inputs=self.sem_encoder.prepare_inputs(features['camera_feature_1'],features['L_t'])
            c_sem,sem_logits=self.sem_encoder(vlm_inputs)
        else:
            c_sem=z.new_zeros(b,self._config.num_sem_queries,self._config.tf_d_model)
            sem_logits=None
        q=self.hist_encoding(features['ego_status'][:,-1])[:,None]+self.init_feature.weight[None]
        proposals=[]
        for refine in self._trajectory_head:
            q,w=refine(q,image[:4],c_sem if self.sem_encoder is not None else None)
            proposals.append(w)
        coarse=w
        z_coarse,ego_coarse,cf_col,cf_area=self.world_model.rollout(z,coarse,c_sem)
        q_ref,final=self.geom_refiner(q,coarse,ego_coarse,c_sem)
        proposals.append(final)
        # Re-roll after geometry changes: scoring/cache must describe FINAL actions.
        z_final,ego_final,_,_=self.world_model.rollout(z,final,c_sem)
        phys,sem=self.scorer(final,q_ref,ego_final,c_sem)
        comfort=None
        if features.get('past_ego_simulated_states') is not None:
            if b!=1:
                raise ValueError('NAVSIM comfort requires batch size 1')
            comfort=self.compute_comfort_scores(features,final)
        predicted=None
        stream=features.get('stream_id')
        timestamp=features.get('timestamp_s')
        sequential=not self.training and b==1 and stream is not None and timestamp is not None
        if sequential and self._previous is not None:
            prev=self._previous
            dt=float(timestamp)-prev['time']
            half=abs(dt-.5)<1e-4
            integer=abs(dt-round(dt))<1e-4 and 1<=round(dt)<=4
            if stream==prev['stream'] and (half or integer):
                k=0 if half else round(dt)-1
                predicted=prev['half_z'] if half else prev['z'][:,k]
                # Align predicted ego frame to ACTUAL current ego frame.
                if features.get('global_ego_pose') is not None and prev['global_pose'] is not None:
                    origin=prev['global_pose']; actual=features['global_ego_pose'].to(z)
                    diff=actual[:,:2]-origin[:,:2]; yaw=origin[:,2]
                    rel=torch.stack([yaw.cos()*diff[:,0]+yaw.sin()*diff[:,1],-yaw.sin()*diff[:,0]+yaw.cos()*diff[:,1],actual[:,2]-yaw],-1)
                    pp=prev['poses'][:,0] if half else prev['poses'][:,1::2][:,k]
                    shift=rel[:,:2]-pp[:,:2]; a=pp[:,2]
                    delta=torch.stack([a.cos()*shift[:,0]+a.sin()*shift[:,1],-a.sin()*shift[:,0]+a.cos()*shift[:,1],rel[:,2]-a],-1)
                    predicted=warp_bev_ego_motion(predicted,delta)
                else:
                    predicted=None  # Never compare latents in different ego frames.
            else:
                self.reset_episode()
        e=self.surprise_selector.compute_surprise(z,predicted,final,update_stats=sequential)
        scores=self.surprise_selector.fuse_scores(phys.sigmoid()[...,-1],None if sem is None else sem.sigmoid(),comfort,e)
        idx=scores.argmax(1); batch=torch.arange(b,device=z.device)
        trajectory=final[batch,idx]
        if sequential:
            half_future,_,_,_=self.world_model.rollout(z,trajectory[:,None],c_sem,key_indices=(0,),step_seconds=.5)
            self._previous={'stream':stream,'time':float(timestamp),'z':z_final[batch,idx].detach(),'half_z':half_future[:,0,0].detach(),'poses':trajectory.detach(),'global_pose':features.get('global_ego_pose')}
        return dict(trajectory=trajectory,proposals=final,coarse_proposals=coarse,proposal_list=proposals,
                    pred_logit=phys,sem_score_logit=sem,sem_logits=sem_logits,pdm_score=scores,
                    z_bev=z,c_sem=c_sem,cf_col=cf_col,cf_area=cf_area,surprise=e)

    def compute_comfort_scores(self, features, proposals):
        pdm_score = proposals.new_zeros(proposals.shape[:2])
        past_ego_simulated_states = features['past_ego_simulated_states']
        observation_interval = features['observation_interval']
        metric_cache: MetricCache = features['metric_cache']
        initial_ego_state = metric_cache.ego_state

        if past_ego_simulated_states is None:
            return pdm_score
        
        # Reuse upstream two-frame extended comfort without fixed score fusion.
        trajectory_states = []
        for model_trajectory in proposals[0]:
            pred_states = fast_transform_trajectory(Trajectory(model_trajectory.float().cpu().numpy()), simulator.proposal_sampling, initial_ego_state)
            trajectory_states.append(pred_states)

        trajectory_states = np.stack(trajectory_states, axis=0)
        extended = np.zeros((*trajectory_states.shape[:-1], 11), dtype=trajectory_states.dtype)
        extended[:, :, :3] = trajectory_states
        
        simulated_states = simulator.simulate_proposals(extended, initial_ego_state)#32,41,11
        
        for idx, sim_state in enumerate(simulated_states):
            interval_length = 0.1
            overlap_start = int(round(observation_interval / interval_length))

            current_states = past_ego_simulated_states 
            next_states = sim_state 

            # Ensure they have the same shape
            assert (
                current_states.shape == next_states.shape
            ), "Trajectories must be of equal length"

            # Extract only the overlapping part
            current_states_overlap = current_states[overlap_start:]
            next_states_overlap = next_states[:-overlap_start]

            # Define corresponding time points for overlap
            n_overlap = current_states_overlap.shape[
                0
            ]  # Compute the actual number of overlapping steps
            time_point_s = (
                np.arange(n_overlap) * interval_length
            )  # Generate aligned time steps

            # Compute two-frame extended comfort
            two_frame_comfort = ego_is_two_frame_extended_comfort(
                current_states_overlap[None, :],
                next_states_overlap[None, :],
                time_point_s,
            )[0].astype(np.float64)
            pdm_score[:, idx] = float(two_frame_comfort)

        return pdm_score
