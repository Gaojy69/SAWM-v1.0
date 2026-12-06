import torch.nn as nn

from .bevformer.bev_refiner import Bev_refiner
from .bevformer.transformer_decoder import MLP
from .sawm_jepa_config import SAWMJEPAConfig


class Traj_refiner(nn.Module):
    def __init__(self, config: SAWMJEPAConfig):
        super().__init__()

        self.sem_ada = nn.Sequential(nn.SiLU(), nn.Linear(config.tf_d_model, 2*config.tf_d_model))
        nn.init.zeros_(self.sem_ada[-1].weight)
        nn.init.zeros_(self.sem_ada[-1].bias)
        self.poses_num = config.num_poses
        self.state_size = 3

        self.traj_bev = config.traj_bev
        self.b2d = config.b2d

        if self.traj_bev:
            self.Bev_refiner = Bev_refiner(config, config.proposal_num, self.poses_num, config.traj_proposal_query)

        self.traj_decoder = MLP(config.tf_d_model, config.tf_d_ffn, self.state_size)

    def forward(self, bev_feature, image_feature, c_sem=None):
        if c_sem is not None:
            scale, shift = self.sem_ada(c_sem.mean(1)).chunk(2, -1)
            bev_feature = bev_feature * (1 + scale[:, None]) + shift[:, None]
        proposals = self.traj_decoder(bev_feature).reshape(bev_feature.shape[0], -1, self.poses_num, self.state_size)

        if self.traj_bev:
            bev_feature = self.Bev_refiner(proposals, bev_feature, image_feature)

        return bev_feature, proposals
