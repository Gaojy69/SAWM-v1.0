from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Union

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
from navsim.agents.sawm_jepa.sawm_jepa_features import SAWMJEPAFeatureBuilder, SAWMJEPATargetBuilder
from navsim.agents.sawm_jepa.sawm_jepa_model import SAWMJEPAModel
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.utils import mean_time_every_5_calls

from .score_module.compute_navsim_score import get_scores, get_sub_score, get_training_scores
from .losses import counterfactual_loss, semantic_consistency_targets


class SAWMJEPAAgent(AbstractAgent):
    def __init__(
        self,
        config: SAWMJEPAConfig,
        lr: float,
        checkpoint_path: str = None,
    ):
        super().__init__(config.trajectory_sampling)
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path

        self._pad_model = None if config.cache_only else SAWMJEPAModel(config)
        self.bce_logit_loss = nn.BCEWithLogitsLoss()
        self.persistent_pool = None
        self.anchors = np.load(config.anchors_path)[:, 4::5]
        if checkpoint_path and not config.cache_only:
            self.initialize()

    def _ensure_simulator(self):
        if self.persistent_pool is None:
            import multiprocessing as mp
            self.persistent_pool=ProcessPoolExecutor(max_workers=self._config.simulator_workers,mp_context=mp.get_context('spawn'))
            path=self._config.metric_cache_path or str(Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/train_metric_cache_v2_pruned')
            cache=MetricCacheLoader(Path(path))
            self.train_metric_cache_paths=cache.metric_cache_paths
            self.test_metric_cache_paths=cache.metric_cache_paths

    def name(self) -> str:
        """Inherited, see superclass."""
        return 'sawm_jepa_perception_based_agent' 

    def initialize(self) -> None:
        """Inherited, see superclass."""

        if self._checkpoint_path:
            state=torch.load(self._checkpoint_path,map_location='cpu',weights_only=False)['state_dict']
            self.load_state_dict({k.replace('agent._pad_model','_pad_model'):v for k,v in state.items()},strict=True)

    def get_sensor_config(self):
        """Inherited, see superclass."""
        return SensorConfig(cam_f0=True,cam_l0=[],cam_l1=[],cam_l2=[],cam_r0=[],cam_r1=[],cam_r2=[],cam_b0=[],lidar_pc=[])

    @torch.no_grad()
    def compute_trajectory(self,agent_input,past_ego_simulated_states=None,metric_cache=None,observation_interval=None):
        from navsim.common.dataclasses import Trajectory
        self.eval()
        dev=next(self.parameters()).device
        features=self.get_feature_builders()[0].compute_features(agent_input)
        features={k:v[None].to(dev) if torch.is_tensor(v) else [v] for k,v in features.items()}
        features.update(past_ego_simulated_states=past_ego_simulated_states,metric_cache=metric_cache,observation_interval=observation_interval)
        if metric_cache is not None:
            pose=metric_cache.ego_state.rear_axle
            features['timestamp_s']=metric_cache.ego_state.time_point.time_s
            features['global_ego_pose']=torch.tensor([[pose.x,pose.y,pose.heading]],device=dev)
            # NAVSIM scene boundaries are indicated by missing history. Explicit
            # stream_id is supported by closed-loop callers via forward().
            features['stream_id']=metric_cache.log_name
        if past_ego_simulated_states is None:
            self._pad_model.reset_episode()
        return Trajectory(self(features)['trajectory'][0].float().cpu().numpy(),self._trajectory_sampling)

    def get_target_builders(self):
        return [SAWMJEPATargetBuilder(config=self._config)]

    def get_feature_builders(self):
        return [SAWMJEPAFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._pad_model(features)

    def worker_map(self, data_points):
        # Split data_points into chunks of size 2
        chunks = [data_points[i : i + 2] for i in range(0, len(data_points), 2)]

        # Submit all tasks at once and collect results more efficiently
        futures = [self.persistent_pool.submit(get_scores, chunk) for chunk in chunks]

        # Use list comprehension with extend for faster flattening
        all_res = [item for future in futures for item in future.result()]

        return all_res

    def submit_scores(self, targets, proposals, test=True):
        """Submit detached CPU work without waiting; no CUDA tensors enter workers."""
        self._ensure_simulator()
        paths = self.train_metric_cache_paths if self.training else self.test_metric_cache_paths
        tokens = targets['token']
        if len(tokens) != len(proposals):
            raise ValueError('One cache token is required per proposal batch element')
        data_points = [dict(token=paths[token], poses=poses, test=test)
                       for token, poses in zip(tokens, proposals.detach().float().cpu().numpy())]
        return [self.persistent_pool.submit(get_scores, data_points[i:i + 2])
                for i in range(0, len(data_points), 2)]

    def resolve_scores(self, futures, targets, proposals, test=True):
        # Preserve submission order: each result must remain aligned to its token.
        all_res = [item for future in futures for item in future.result()]
        if len(all_res) != len(proposals):
            raise RuntimeError('Simulator result count does not match the proposal batch')
        target_trajectory = targets['trajectory']
        proposals = proposals.detach()
        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)
        final_scores = target_scores[:, :, -1]
        best_scores = torch.amax(final_scores, dim=-1)
        scores_index = [res[-1] for res in all_res]

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]
            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)
            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)
            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)
            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas, scores_index

    def compute_score(self, targets, proposals, test=True):
        return self.resolve_scores(self.submit_scores(targets, proposals, test),
                                   targets, proposals, test)

    def submit_training_scores(self, targets, final, coarse):
        self._ensure_simulator()
        paths = self.train_metric_cache_paths if self.training else self.test_metric_cache_paths
        if len(targets['token']) != len(final) or final.shape != coarse.shape:
            raise ValueError('Token and both candidate batches must match')
        final_cpu = final.detach().float().cpu().numpy()
        coarse_cpu = coarse.detach().float().cpu().numpy()
        items = [dict(token=paths[token], final=fin, coarse=initial)
                 for token, fin, initial in zip(targets['token'], final_cpu, coarse_cpu)]
        return [self.persistent_pool.submit(get_training_scores, items[i:i + 2])
                for i in range(0, len(items), 2)]

    def resolve_training_scores(self, futures, proposals):
        results = [item for future in futures for item in future.result()]
        if len(results) != len(proposals):
            raise RuntimeError('Simulator result count must match the proposal batch')
        tensors = [torch.as_tensor(np.stack([r[i] for r in results]), device=proposals.device,
                                  dtype=torch.bool if i in (2, 3) else torch.float32)
                   for i in range(4)]
        return (*tensors, [r[4] for r in results])

    def score_loss(self, pred_logit, agents_state, pred_area_logits, target_scores, gt_states, gt_valid, gt_ego_areas):
        if agents_state is not None:
            pred_states = agents_state[..., :-1].reshape(gt_states.shape)
            pred_logits = agents_state[..., -1:].reshape(gt_valid.shape)

            pred_l1_loss = F.l1_loss(pred_states, gt_states, reduction="none")[gt_valid]

            if len(pred_l1_loss):
                pred_l1_loss = pred_l1_loss.mean()
            else:
                pred_l1_loss = pred_states.mean() * 0

            pred_ce_loss = F.binary_cross_entropy_with_logits(pred_logits, gt_valid.to(torch.float32), reduction="mean")

        else:
            pred_ce_loss = 0
            pred_l1_loss = 0

        if pred_area_logits is not None:
            pred_area_logits = pred_area_logits.reshape(gt_ego_areas.shape)

            pred_area_loss = F.binary_cross_entropy_with_logits(
                pred_area_logits, gt_ego_areas.to(torch.float32), reduction="mean"
            )
        else:
            pred_area_loss = 0

        sub_score_loss = self.bce_logit_loss(
            pred_logit, target_scores[..., -pred_logit.shape[-1] :]
        )  # .mean()[..., -6:]
        final_score_loss = self.bce_logit_loss(pred_logit[..., -1], target_scores[..., -1])  # .mean()

        return sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss

    def diversity_loss(self, proposals):
        dist = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(-1)

        dist = dist + (dist == 0)

        # dist[dist==0]=10000

        inter_loss = -dist.amin(1).amin(1).mean()

        return inter_loss
        
    def trajectory_loss_topk(self, proposals, proposal_list, target_trajectory, config, final_scores): 
        with torch.no_grad():
            # Select top-k proposals per batch element based on final_scores
            k = min(4, proposals.size(1))
            topk_scores, topk_indices = torch.topk(final_scores, k=k, dim=1)
            topk_proposals = proposals.gather(
                dim=1,
                index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.size(2), proposals.size(3)),
            )

        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        for proposals_i in proposal_list:
            # original loss using ground-truth trajectory (kept but unused)
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            # Compute loss for each of the top-k proposals used as target_trajectory,
            # weighted directly by their scores in [0, 1] (no normalization).
            diff = proposals_i[:, None] - topk_proposals[:, :, None]  # (B, k, P, T, D)
            per_k_min = (
                torch.linalg.norm(diff, dim=-1, ord=1)  # (B, k, P, T)
                .mean(-1)                               # (B, k, P)
                .amin(-1)                               # (B, k)
            )
            weighted_per_k = per_k_min * topk_scores    # (B, k)
            min_loss += weighted_per_k.sum(dim=1).mean()  # scalar
            min_loss = 0.5 * min_loss

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list

    def trajectory_loss_anchors(self, proposal_list, target_trajectory, config, scores_index): 
        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        for proposals_i in proposal_list:
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            pseudo_min_loss = 0 
            # Use scores_index to build pseudo targets from anchors
            for i, idx_arr in enumerate(scores_index):
                if idx_arr.shape[0] == 0:
                    continue

                if idx_arr.shape[0] > config.num_pseudo_targets:
                    sampled_idx = np.random.choice(idx_arr, size=config.num_pseudo_targets, replace=False)
                else:
                    sampled_idx = idx_arr

                # self.anchors: numpy; convert to torch on same device/dtype as proposals_i
                anchors_np = self.anchors[sampled_idx]
                pseudo_targets = torch.from_numpy(anchors_np).to(
                    device=proposals_i.device, dtype=proposals_i.dtype
                )

                # proposals_i: (B, P, T, D)
                # pseudo_targets: (K, T, D)
                diff = proposals_i[i, None] - pseudo_targets[:, None]  # (B, K, P, T, D)
                pseudo_min_loss += (
                    torch.linalg.norm(diff, dim=-1, ord=1)   # (B, K, P, T)
                    .mean(-1)                                # (B, K, P)
                    .amin(-1)                                # (B, K)
                    .mean()                                  # scalar
                )
            
            min_loss += 0.5 * pseudo_min_loss / len(scores_index) 

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list
    
    def pad_loss(self, targets, pred, config):
        # Both candidate sets retain independent simulations and normalization.
        # Submit before GPU target encoding so CPU work overlaps useful CUDA work.
        pending = None
        paired = None
        if config.optimized_scoring:
            paired = self.submit_training_scores(targets, pred['proposals'], pred['coarse_proposals'])
            if not config.overlap_simulation:
                paired_result = self.resolve_training_scores(paired, pred['proposals'])
        elif config.overlap_simulation:
            pending = (self.submit_scores(targets, pred['proposals'], test=False),
                       self.submit_scores(targets, pred['coarse_proposals'], test=False))
        else:
            final_result = self.compute_score(targets, pred['proposals'], test=False)
            coarse_result = self.compute_score(targets, pred['coarse_proposals'], test=False)
        zero=pred['z_bev'].sum()*0
        fact=zero
        if config.fact_loss_weight:
            with torch.no_grad():
                if 'future_img_features' in targets:
                    feats=targets['future_img_features']; cal=targets['future_lidar2img']
                    if feats.shape[2]!=1024: raise ValueError('Future cache must store raw frozen V-JEPA 1024-d features')
                    b,h,c,y,x=feats.shape
                    feats=self._pad_model.target_image_projector(feats.permute(0,1,3,4,2)).permute(0,1,4,2,3)
                    future=torch.stack([self._pad_model.target_projector(feats[:,h],cal[:,h]) for h in range(feats.shape[1])],1)
                elif 'future_camera_pairs' in targets:
                    future=self._pad_model.encode_future_targets(targets['future_camera_pairs'],targets['future_lidar2img'])
                else:
                    raise ValueError('L_fact enabled but future observations/cache are missing')
            predicted,_,_,_=self._pad_model.world_model.rollout(pred['z_bev'],targets['trajectory'][:,None],pred['c_sem'])
            if future.shape[1]!=5: raise ValueError('Future targets require 0.5,1,2,3,4 second observations')
            half,_,_,_=self._pad_model.world_model.rollout(pred['z_bev'],targets['trajectory'][:,None],pred['c_sem'],key_indices=(0,),step_seconds=.5)
            fact=F.l1_loss(predicted[:,0].float(),future[:,1:].detach().float())+0.25*F.l1_loss(half[:,0,0].float(),future[:,0].detach().float())
        sem=sem_score=zero
        if config.enable_vlm:
            sem=F.binary_cross_entropy_with_logits(pred['sem_logits'],targets['sem_attr_labels'])
            teacher,known=semantic_consistency_targets(pred['proposals'],targets['semantic_intent'])
            per_sample=F.binary_cross_entropy_with_logits(pred['sem_score_logit'],teacher,reduction='none').mean(1)
            sem_score=(per_sample*known).sum()/known.sum().clamp_min(1)
        if pending is not None:
            final_result = self.resolve_scores(pending[0], targets, pred['proposals'], test=False)
            coarse_result = self.resolve_scores(pending[1], targets, pred['coarse_proposals'], test=False)
        if paired is not None:
            if config.overlap_simulation:
                paired_result = self.resolve_training_scores(paired, pred['proposals'])
            ts, corners, valid, areas, indices = paired_result
        else:
            _, _, ts, _, _, _, indices = final_result
            _, _, _, corners, valid, areas, _ = coarse_result
        traj, _, _, _, _ = self.trajectory_loss_anchors(
            pred['proposal_list'], targets['trajectory'], config, indices)
        score = F.binary_cross_entropy_with_logits(pred['pred_logit'], ts[..., -6:])
        cf_l1, cf_ce, cf_area = counterfactual_loss(
            pred['cf_col'], pred['cf_area'], corners, valid, areas, pred['coarse_proposals'])
        loss=config.trajectory_weight*traj+config.final_score_weight*score+config.fact_loss_weight*fact+config.cf_col_ce_weight*cf_ce+config.cf_col_l1_weight*cf_l1+config.cf_area_weight*cf_area+config.sem_anchor_weight*sem+config.sem_score_weight*sem_score
        return dict(loss=loss,trajectory_loss=traj,score_loss=score,fact_loss=fact,cf_ce=cf_ce,cf_l1=cf_l1,cf_area=cf_area,sem_loss=sem,sem_score_loss=sem_score)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
    ) -> Dict:
        return self.pad_loss(targets, pred, self._config)

    def get_optimizers(self):
        groups={'backbone':[],'vlm':[],'heads':[]}
        for name,p in self._pad_model.named_parameters():
            if p.requires_grad:
                group='backbone' if name.startswith('_backbone') else 'vlm' if '.lora_' in name else 'heads'
                groups[group].append(p)
        multipliers={'backbone':self._config.backbone_lr_mult,'vlm':self._config.vlm_lr_mult,'heads':1.}
        return torch.optim.AdamW([{'params':ps,'lr':self._lr*multipliers[name],'name':name} for name,ps in groups.items() if ps],lr=self._lr)

    def get_training_callbacks(self):
        from pytorch_lightning import Callback
        class UpdateTarget(Callback):
            def __init__(self):
                self.last_optimizer_step = None

            def on_train_start(self, trainer, pl_module):
                self.last_optimizer_step = trainer.global_step

            def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
                # Gradient accumulation must not accelerate the target EMA.
                if trainer.global_step != self.last_optimizer_step:
                    pl_module.agent._pad_model.update_target()
                    self.last_optimizer_step = trainer.global_step
        return [UpdateTarget()]

    def __getstate__(self):
        state=self.__dict__.copy()
        state['persistent_pool']=None
        return state

    def __del__(self):
        pool=getattr(self,'persistent_pool',None)
        if pool is not None: pool.shutdown(wait=False)
