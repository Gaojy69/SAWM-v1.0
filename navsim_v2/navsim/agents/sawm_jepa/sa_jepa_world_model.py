import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_bev_ego_motion(
    z_bev: torch.Tensor,
    delta_pose: torch.Tensor,
    pc_range=(-32.0, -32.0, 32.0, 32.0),
) -> torch.Tensor:
    """
    精确可微的刚体自车运动反向变换（Backward Warping）。
    坐标系：+x 向前（对应 H 维度），+y 向左（对应 W 维度），dpsi 逆时针为正。
    Args:
        z_bev:      (N, D, H_b, W_b)  上一步自车系下的 BEV 潜图
        delta_pose: (N, 3)            当前步相对上一步的自车局部运动 (dx, dy, dpsi)
    Returns:
        z_warp:     (N, D, H_b, W_b)  对齐到当前步自车系的静态几何预测潜图
    """
    N, D, H, W = z_bev.shape
    device, dtype = z_bev.device, z_bev.dtype
    xmin, ymin, xmax, ymax = pc_range

    xs = xmin + (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * (xmax-xmin)/H
    ys = ymin + (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * (ymax-ymin)/W
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")           # (H, W)
    grid_x = grid_x[None].expand(N, -1, -1)
    grid_y = grid_y[None].expand(N, -1, -1)

    dx = delta_pose[:, 0, None, None]
    dy = delta_pose[:, 1, None, None]
    dpsi = delta_pose[:, 2, None, None]
    cos_p, sin_p = torch.cos(dpsi), torch.sin(dpsi)

    # 目标系 (x', y') 映射回原系 (x, y)
    src_x = cos_p * grid_x - sin_p * grid_y + dx
    src_y = sin_p * grid_x + cos_p * grid_y + dy

    # 归一化到 [-1, 1]；注意 F.grid_sample 最后一维顺序为 (col=W=y, row=H=x)
    norm_x = 2.0 * (src_x - xmin) / (xmax - xmin) - 1.0
    norm_y = 2.0 * (src_y - ymin) / (ymax - ymin) - 1.0
    sample_grid = torch.stack([norm_y, norm_x], dim=-1)              # (N, H, W, 2)
    return F.grid_sample(z_bev.float(), sample_grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False).to(z_bev.dtype)


class ResidualSABlock(nn.Module):
    """语义-动作联合条件 Transformer 块：Self-Attn -> Semantic Cross-Attn -> Action-AdaLN FFN"""
    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.sem_cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor, c_sem: torch.Tensor, act_cond: torch.Tensor) -> torch.Tensor:
        # x: (N, 256, D), c_sem: (N, 8, D), act_cond: (N, D)
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.sem_cross_attn(self.norm2(x), c_sem, c_sem, need_weights=False)[0]
        scale, shift = self.ada_mod(act_cond).chunk(2, dim=-1)       # (N, D) each
        h = self.norm3(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return x + self.ffn(h)


class SAJEPAWorldModel(nn.Module):
    """
    语义-动作残差世界模型：
    1. 解析刚体 Warp 处理静态背景；
    2. 4层语义-动作残差预测器 P_phi 预测动态他车与规则引发的交互残差；
    3. 反事实碰撞/合规探针头直接对接 Drive-JEPA 仿真器真值，监督全部 32 路推演。
    """
    def __init__(self, d_model: int = 256, num_layers: int = 4, rollout_steps: int = 4, bev_h: int = 16, bev_w: int = 16):
        super().__init__()
        if rollout_steps != 4:
            raise ValueError("This implementation uses keyframes at 1,2,3,4 seconds")
        self.rollout_steps = rollout_steps
        self.bev_pos = nn.Parameter(torch.randn(1, bev_h * bev_w, d_model) * 0.02)
        self.act_enc = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([ResidualSABlock(d_model) for _ in range(num_layers)])
        self.res_head = nn.Linear(d_model, d_model)
        # 微小非零初始化：接近 Warp，同时首步允许梯度回传语义流。
        nn.init.normal_(self.res_head.weight, std=1e-4)
        nn.init.zeros_(self.res_head.bias)

        # 反事实物理安全探针（仅训练期前向，零推理开销）
        self.cf_col_probe = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * 9)
        )
        self.cf_area_probe = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2)
        )

    @staticmethod
    def proposals_to_step_deltas(proposals: torch.Tensor, key_indices=(1,3,5,7)) -> torch.Tensor:
        """
        将 (B, P, 8, 3) 轨迹按 1s 步长采样 4 个关键点 (idx=1,3,5,7)，
        计算每步局部自车相对位姿变化 (dx, dy, dpsi): (B, P, 4, 3)。
        """
        key_pts = proposals[:, :, list(key_indices), :]                           # (B, P, 4, 3)
        zeros = torch.zeros_like(key_pts[:, :, :1, :])
        prev_pts = torch.cat([zeros, key_pts[:, :, :-1, :]], dim=2)  # (B, P, 4, 3)
        dx_g = key_pts[..., 0] - prev_pts[..., 0]
        dy_g = key_pts[..., 1] - prev_pts[..., 1]
        dpsi = key_pts[..., 2] - prev_pts[..., 2]
        dpsi = torch.atan2(torch.sin(dpsi), torch.cos(dpsi))
        c, s = torch.cos(prev_pts[..., 2]), torch.sin(prev_pts[..., 2])
        dx_loc = c * dx_g + s * dy_g
        dy_loc = -s * dx_g + c * dy_g
        return torch.stack([dx_loc, dy_loc, dpsi], dim=-1)           # (B, P, 4, 3)

    def rollout(self, z_bev: torch.Tensor, proposals: torch.Tensor, c_sem: torch.Tensor, key_indices=(1,3,5,7), step_seconds=1.0):
        """
        支持 P=32 并行反事实推演，也支持 P=1 对专家真值轨迹算 L_fact。
        Args:
            z_bev:     (B, D, 16, 16)
            proposals: (B, P, 8, 3)
            c_sem:     (B, 8, D)
        """
        B, D, H, W = z_bev.shape
        P = proposals.shape[1]
        steps=len(key_indices)
        deltas = self.proposals_to_step_deltas(proposals,key_indices)            # (B, P, 4, 3)

        N = B * P
        z_curr = z_bev[:, None].expand(B, P, D, H, W).reshape(N, D, H, W)
        c_exp = c_sem[:, None].expand(B, P, -1, D).reshape(N, -1, D)
        c_global = c_exp.mean(dim=1)                                 # (N, D)

        z_futures = []
        for h in range(steps):
            dp = deltas[:, :, h, :].reshape(N, 3)                    # (N, 3)
            z_warp = warp_bev_ego_motion(z_curr, dp)                 # (N, D, 16, 16)
            tokens = z_warp.flatten(2).transpose(1, 2) + self.bev_pos  # (N, 256, D)
            act_cond = self.act_enc(torch.cat([dp,dp.new_full((N,1),step_seconds)],-1)) + c_global                   # (N, D)

            h_tok = tokens
            for blk in self.blocks:
                if self.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    h_tok = checkpoint(blk, h_tok, c_exp, act_cond, use_reentrant=False)
                else:
                    h_tok = blk(h_tok, c_exp, act_cond)
            delta_z = self.res_head(h_tok).transpose(1, 2).reshape(N, D, H, W)
            z_curr = z_warp + delta_z                                # Residual update
            z_futures.append(z_curr)

        # (B, P, 4, D, 16, 16)
        z_futures = torch.stack(z_futures, dim=1).reshape(B, P, steps, D, H, W)

        # 因为每步均已 Warp 到第 h 步自车系，自车恒定位于网格中心 (7:9, 7:9)！
        ego_future_feat = z_futures[..., H//2-1:H//2+1, W//2-1:W//2+1].mean(dim=(-2, -1))  # (B, P, 4, D)

        cf_col = cf_area = None
        if self.training:
            cf_col = self.cf_col_probe(ego_future_feat).reshape(B, P, steps, 2, 9)
            cf_area = self.cf_area_probe(ego_future_feat)            # (B, P, 4, 2)

        return z_futures, ego_future_feat, cf_col, cf_area
