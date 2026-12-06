import torch
import torch.nn as nn


class FutureFeedbackGeometryRefiner(nn.Module):
    """
    世界模型反馈驱动的几何精修模块：
    将 SA-JEPA 推演出的未来自车中心特征 + 语义意图反馈给 32 条粗候选轨迹，
    输出有界几何偏移量，主动将碰撞/违规粗轨迹弯折至安全绕行路径。
    """
    def __init__(self, d_model: int = 256, nhead: int = 8, max_xy_shift: float = 2.5, max_yaw_shift: float = 0.35):
        super().__init__()
        self.register_buffer("max_delta", torch.tensor([max_xy_shift, max_xy_shift, max_yaw_shift]))
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_model)
        self.delta_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        # 零初始化几何修正头，训练初期恒等映射，不破坏原版 WADA 收敛性
        nn.init.zeros_(self.delta_mlp[-1].weight)
        nn.init.zeros_(self.delta_mlp[-1].bias)

    def forward(
        self,
        q_coarse: torch.Tensor,
        coarse_proposals: torch.Tensor,
        ego_future_feat: torch.Tensor,
        c_sem: torch.Tensor,
    ):
        """
        Args:
            q_coarse:         (B, P*8, D)
            coarse_proposals: (B, P, 8, 3)
            ego_future_feat:  (B, P, 4, D)
            c_sem:            (B, 8, D)
        Returns:
            q_ref:            (B, P, 8, D)
            final_proposals:  (B, P, 8, 3)
        """
        B, P, T, _ = coarse_proposals.shape
        D = q_coarse.shape[-1]

        q = q_coarse.reshape(B * P, T, D)                            # (B*P, 8, D)
        kv_fut = ego_future_feat.reshape(B * P, -1, D)               # (B*P, 4, D)
        kv_sem = c_sem[:, None].expand(B, P, -1, D).reshape(B * P, -1, D)
        kv = torch.cat([kv_fut, kv_sem], dim=1)                      # (B*P, 12, D)

        fb, _ = self.cross_attn(q, kv, kv, need_weights=False)                           # (B*P, 8, D)
        g = self.gate(torch.cat([q, fb], dim=-1))
        q_ref = self.norm(q + g * fb).reshape(B, P, T, D)            # (B, P, 8, D)

        bound = self.max_delta.to(q_ref.device, q_ref.dtype)
        delta_w = bound * torch.tanh(self.delta_mlp(q_ref))          # (B, P, 8, 3)
        final_proposals = coarse_proposals + delta_w
        return q_ref, final_proposals
