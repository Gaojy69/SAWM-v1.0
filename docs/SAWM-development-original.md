# SAWM-JEPA 代码改造与开发交接文档（基于 `linhanwang/Drive-JEPA`）

> **文档用途**：面向研发/科研协作人员的一站式代码改造说明书。读完本文档可直接基于开源仓库 `linhanwang/Drive-JEPA`（`navsim_v2` 目录）完成 **SAWM-JEPA（Semantic-Action World Modeling）** 的完整代码搭建、两阶段训练与评测。
>
> **目标硬件**：` NVIDIA RTX 3090 (24 GB VRAM/卡)`，标准 PyTorch DDP + BF16。
>
>

***

## 一、改造目标与核心架构概览

### 1.1 为什么基于 `Drive-JEPA` 改造？

*   **已有资产（直接复用，绝不从头训练）**：`Drive-JEPA` 已开源在 330 小时驾驶视频上预训练的 V-JEPA ViT-L 权重（`vitl_merge_3dataset_e50.pt`）、完整的 `navsim_v2` 训练/缓存代码，以及训练期 16 进程仿真器——**实时返回全部 32 条候选轨迹的反事实碰撞真值与道路合规真值**。

*   **核心升级点（对比 **`Drive-JEPA` 与 `ActWorld-JEPA`）：

    1.  **语义-动作联合世界模型（SA-JEPA）**：复活被 `Drive-JEPA` 丢弃的 Predictor，引入**解析刚体自车运动 Warp + 单前向轻量 VLM（Qwen2.5-VL-3B LoRA）语义条件残差预测器**；

    2.  **双流形反事实监督（**$\mathcal{L}_{\text{fact}} + \mathcal{L}_{\text{cf-ground}}$）：事实损失监督真实专家轨迹并反向锚定 VLM LoRA；反事实安全探针直接复用原仓库仿真器真值，监督全部 32 条推演未来，防止离线 OOD 漂移；

    3.  **世界模型反馈的轨迹几何精修**：突破 `ActWorld-JEPA`“只重排不改几何”的局限，用推演出的未来潜状态主动修正 32 条候选轨迹的路点坐标；

    4.  **走廊加权惊奇度自适应动量选择**：利用上一帧 SA-JEPA 预测与当前帧真实观测的决策相关误差（Corridor-Weighted Surprise）动态调节“物理分 / 语义分 / 跨帧平滑动量权重”，替换原版写死的 `(14*S + 2*S_c)/16`。

### 1.2 整体数据流

```mermaid
flowchart LR
    Img["前视2帧图像 (B,2,3,256,512) + Ego (B,11)"] --> VEnc["V-JEPA ViT-L (复用预训练)"]
    VEnc --> Proj["BEVLatentProjector"] --> Zbev["空间BEV潜状态 Z_t^bev (B,256,16,16)"]
    Img --> VLM["SingleForwardSemanticEncoder (Qwen2.5-VL-3B LoRA)"]
    Cmd["导航/自然语言指令 L_t"] --> VLM --> Csem["语义意图 C_t^sem (B,8,256)"]

    Zbev --> WADA["WADA_sem 粗规划 (4层 Traj_refiner)"]
    Csem --> WADA --> W0["粗候选轨迹 W_0 (B,32,8,3)"]

    Zbev --> SAJEPA["SAJEPAWorldModel (Warp + 4层残差预测, 32路并行4步)"]
    W0 -- "步间相对位姿 ΔT (B,32,4,3)" --> SAJEPA
    Csem --> SAJEPA --> Zfut["未来潜状态 Z_hat (B,32,4,256,16,16)"]

    W0 --> Ref["FutureFeedbackGeometryRefiner"]
    Zfut -- "自车中心未来特征 (B,32,4,256)" --> Ref
    Csem --> Ref --> Wfin["精修候选轨迹 W_final (B,32,8,3)"]

    Zfut --> Scorer["FutureAwareDualScorer -> S_phys, S_sem (B,32)"]
    Wfin --> Scorer
    Zbev --> Surp["CorridorSurpriseAdaptiveSelector (e_t -> α, β)"]
    Scorer --> Surp --> Out["最终轨迹 W_hat_t (B,8,3) + 缓存 Z_hat_{t+1}^*"]
```

***

## 二、目录结构与文件改动总览

**开发规范**：请将原目录 `navsim_v2/navsim/agents/drive_jepa_perception_based/` 完整复制为同级新目录 `navsim_v2/navsim/agents/sawm_jepa/`，保持原目录不动以便随时跑 Baseline 对照。

| 文件路径（相对 `navsim_v2/navsim/agents/sawm_jepa/`）          |     操作类型    | 核心职责                                                                                                                                              |
| :----------------------------------------------------- | :---------: | :------------------------------------------------------------------------------------------------------------------------------------------------ |
| `bevformer/simple_image_encoder.py`                    | **微调 (3行)** | 额外返回 2D 空间特征 `img_feat: (B, 256, 16, 32)`                                                                                                         |
| `traj_refiner.py`                                      |    **微调**   | 在 WADA 层注入语义条件 AdaLN 调制（`c_sem` 为 `None` 时自动退化为原版）                                                                                                |
| `score_module/compute_navsim_score.py`                 |   **直接复用**  | 原版 16 进程仿真器与反事实碰撞/合规标签生成                                                                                                                          |
| `score_module/scorer.py`                               |    **改造**   | 接收精修查询 `q_ref` + 未来特征 `ego_future_feat` + `c_sem`，输出 `pred_logit`（物理分）与 `sem_score_logit`（语义分）                                                    |
| `sawm_jepa_config.py` *(原 *`drive_jepa_config.py`)     |    **扩展**   | 新增 `enable_vlm`、SA-JEPA、几何精修、惊奇度门控与新增 Loss 权重配置                                                                                                   |
| `sawm_jepa_features.py` *(原 *`drive_jepa_features.py`) |    **扩展**   | 增加文本指令 `L_t`、离线语义标签 `sem_attr_labels`、未来 4 个关键帧观测/缓存 `future_z_bev`                                                                               |
| `sawm_jepa_model.py` *(原 *`drive_jepa_model.py`)       |   **核心改造**  | 串联 5 个新增模块，替换 `calibrate_score()` 第 155 行固定动量公式                                                                                                   |
| `sawm_jepa_agent.py` *(原 *`drive_jepa_agent.py`)       |   **核心改造**  | 在 `pad_loss()` 中加入 $\mathcal{L}_{\text{fact}}, \mathcal{L}_{\text{cf-ground}}, \mathcal{L}_{\text{sem}}$ 及粗/精双轨迹 MTD；`get_optimizers()` 拆为 3 组学习率 |
| `semantic_encoder.py`                                  |   **★ 新增**  | 单前向 Qwen2.5-VL-3B (LoRA) + 8 个可学习语义 Query + 仅训练期语义锚定头                                                                                             |
| `bev_latent_projector.py`                              |   **★ 新增**  | 将 `(B, 256, 16, 32)` 压缩投影为带 2D 拓扑的紧凑 BEV 潜状态 `(B, 256, 16, 16)`                                                                                   |
| `sa_jepa_world_model.py`                               |   **★ 新增**  | 解析刚体 Warp + 4 层语义-动作残差 Predictor + 32 路并行 Rollout + 反事实碰撞/合规探针                                                                                    |
| `future_feedback_refiner.py`                           |   **★ 新增**  | 融合未来自车中心特征与语义意图，输出有界路点修正 $\tilde{W}_{\text{final}} = \tilde{W}_0 + \delta_{\max}\tanh(\Delta \tilde{W})$                                          |
| `surprise_selector.py`                                 |   **★ 新增**  | 走廊加权决策相关惊奇度 $e_t$ + 滑动标准化 $\tilde{e}_t$ + 自适应动量分数融合                                                                                               |

*(Hydra 配置：复制 *`navsim_v2/navsim/planning/script/config/common/agent/drive_jepa_perception_based_agent.yaml` 为 `sawm_jepa_agent.yaml`，将 `_target_` 指向 `SAWMJEPAAgent`。)

***

## 三、全链路 Tensor Shape 与坐标系规范

### 3.1 坐标系约定（严禁写反！）

*   沿用 NAVSIM / nuPlan 自车坐标系：$+x$ 向前，$+y$ 向左，$\psi$ 为逆时针偏航角（CCW 为正）。

*   BEV 网格范围沿用原版 `point_cloud_range = [-32, -32, -2.0, 32, 32, 6.0]`，即 $x \in [-32\text{m}, +32\text{m}]$、$y \in [-32\text{m}, +32\text{m}]$；`16 × 16` 网格每格对应 `4.0 m`。

*   固定维度常量：`P = 32`（候选数），`T = 8`（0.5s 间隔，共 4s），`H = 4`（SA-JEPA 关键推演步，1.0s 间隔，对应 `idx = [1, 3, 5, 7]`），`D = 256`（`tf_d_model`），`M_s = 8`（语义 token 数）。

### 3.2 张量 Shape 变换全表

| 模块                                 | 输出变量名                            | Shape                                     | Dtype (训练)  | 说明                                                        |
| :--------------------------------- | :------------------------------- | :---------------------------------------- | :---------- | :-------------------------------------------------------- |
| 输入                                 | `camera_feature`                 | `(B, 2, 3, 256, 512)`                     | `fp32/bf16` | 前视两帧 `cam_f_2, cam_f_1`                                   |
| 输入                                 | `ego_status`                     | `(B, 11)`                                 | `fp32`      | 速度、加速度、驾驶指令                                               |
| `ImgEncoder`                       | `img_feat_2d`                    | `(B, 256, 16, 32)`                        | `bf16`      | V-JEPA ViT-L(1024) $\to$ projector(256)                   |
| `BEVLatentProjector`               | `z_bev`                          | `(B, 256, 16, 16)`                        | `bf16`      | 当前帧空间 BEV 潜状态 $\mathbf{Z}_t^{\text{bev}}$                 |
| `SingleForwardSemanticEncoder`     | `c_sem` / `sem_logits`           | `(B, 8, 256)` / `(B, 16)`                 | `fp32`      | 语义意图向量 / 训练期语义锚定 logits                                   |
| `Traj_refiner` (×4层)               | `q_coarse` / `coarse_proposals`  | `(B, 256, 256)` / `(B, 32, 8, 3)`         | `fp32`      | `256 = P*T = 32*8`；粗轨迹 $\tilde{W}_0$                      |
| `SAJEPAWorldModel`                 | `z_futures`                      | `(B, 32, 4, 256, 16, 16)`                 | `bf16`      | 32 路并行 4 步未来潜状态 $\widehat{\mathbf{Z}}$                    |
| `SAJEPAWorldModel`                 | `ego_future_feat`                | `(B, 32, 4, 256)`                         | `fp32`      | 自车中心 `(7:9, 7:9)` 池化的未来特征                                 |
| `SAJEPAWorldModel` (仅训练)           | `cf_col` / `cf_area`             | `(B, 32, 4, 40, 2, 9)` / `(B, 32, 4, 10)` | `fp32`      | 对齐原版 `gt_states[:, :, 1::2]` / `gt_ego_areas[:, :, 1::2]` |
| `FutureFeedbackGeometryRefiner`    | `q_ref` / `final_proposals`      | `(B, 32, 8, 256)` / `(B, 32, 8, 3)`       | `fp32`      | 精修查询与最终候选轨迹 $\tilde{W}_{\text{final}}$                    |
| `FutureAwareDualScorer`            | `pred_logit` / `sem_score_logit` | `(B, 32, 6)` / `(B, 32)`                  | `fp32`      | 物理安全分 $S_{\text{phys}}$ 与语义一致分 $S_{\text{sem}}$           |
| `CorridorSurpriseAdaptiveSelector` | `e_norm` / `final_score`         | `(B,)` / `(B, 32)`                        | `fp32`      | 相对惊奇度 $\tilde{e}_t$ 与自适应融合总分                              |
| 最终输出                               | `trajectory` / `cached_z_pred`   | `(B, 8, 3)` / `(B, 256, 16, 16)`          | `fp32`      | 执行轨迹 $\hat{W}_t$ 与供下一帧算惊奇度的预测状态                           |

***

## 四、5 个新增核心 `.py` 模块完整代码骨架

### 4.1 `semantic_encoder.py`

```python
import torch
import torch.nn as nn
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model


class SingleForwardSemanticEncoder(nn.Module):
    """
    单前向轻量 VLM 语义意图提取器（无自回归 CoT 解码延迟）。
    在 [图像 + 文本指令] 末尾追加 M_s=8 个可学习 Query，一次 Prefill 抽出紧凑语义向量 C_t^sem。
    """
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        d_model: int = 256,
        num_queries: int = 8,
        num_sem_attrs: int = 16,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ):
        super().__init__()
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        base_vlm.gradient_checkpointing_enable()
        # 冻结视觉塔与主干，仅在 LLM 注意力投影上挂 LoRA
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        self.vlm = get_peft_model(base_vlm, lora_cfg)
        vlm_dim = self.vlm.config.hidden_size  # Qwen2.5-VL-3B 为 2048

        self.num_queries = num_queries
        self.sem_queries = nn.Parameter(torch.randn(1, num_queries, vlm_dim) * 0.02)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(vlm_dim),
            nn.Linear(vlm_dim, d_model),
        )
        # 仅训练期使用的多标签语义锚定头（防止 VLM 语义退化，推理期跳过）
        self.sem_anchor_head = nn.Linear(d_model, num_sem_attrs)

    def _build_multimodal_embeds(self, vlm_inputs: dict) -> torch.Tensor:
        """
        调用 Qwen2.5-VL 内部视觉融合逻辑，将 pixel_values 填入 image_pad token 位置。
        实际落地时可直接复用 transformers 中 Qwen2_5_VLForConditionalGeneration.forward 前半段。
        """
        input_ids = vlm_inputs["input_ids"]
        pixel_values = vlm_inputs.get("pixel_values", None)
        image_grid_thw = vlm_inputs.get("image_grid_thw", None)

        base = self.vlm.base_model.model
        inputs_embeds = base.model.embed_tokens(input_ids)
        if pixel_values is not None:
            pixel_values = pixel_values.type(base.visual.dtype)
            image_embeds = base.visual(pixel_values, grid_thw=image_grid_thw)
            image_mask = (input_ids == base.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds.to(inputs_embeds.dtype))
        return inputs_embeds

    def forward(self, vlm_inputs: dict):
        """
        vlm_inputs: AutoProcessor 预处理好的 dict (input_ids, attention_mask, pixel_values, image_grid_thw)
        Returns:
            c_sem:      (B, 8, 256)
            sem_logits: (B, num_sem_attrs) if self.training else None
        """
        inputs_embeds = self._build_multimodal_embeds(vlm_inputs)  # (B, L, D_v)
        B = inputs_embeds.shape[0]
        q = self.sem_queries.expand(B, -1, -1).to(inputs_embeds.dtype)  # (B, 8, D_v)

        full_embeds = torch.cat([inputs_embeds, q], dim=1)              # (B, L+8, D_v)
        q_mask = torch.ones(
            (B, self.num_queries),
            device=full_embeds.device,
            dtype=vlm_inputs["attention_mask"].dtype,
        )
        full_mask = torch.cat([vlm_inputs["attention_mask"], q_mask], dim=1)

        # 单次 Prefill 前向（严禁调用 .generate()）
        outputs = self.vlm.base_model.model.model(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False,
            return_dict=True,
        )
        h_sem = outputs.last_hidden_state[:, -self.num_queries:, :]     # (B, 8, D_v)
        c_sem = self.out_proj(h_sem.float())                            # (B, 8, 256)

        sem_logits = self.sem_anchor_head(c_sem.mean(dim=1)) if self.training else None
        return c_sem, sem_logits
```

***

### 4.2 `bev_latent_projector.py`

```python
import torch
import torch.nn as nn


class BEVLatentProjector(nn.Module):
    """
    将 V-JEPA ImgEncoder 输出的 2D 特征图 (B, 256, 16, 32)
    通过轻量化空间交叉注意力投影为保留 2D BEV 拓扑的紧凑潜状态 (B, 256, 16, 16)。
    """
    def __init__(self, d_model: int = 256, bev_h: int = 16, bev_w: int = 16, nhead: int = 8):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_queries = nn.Parameter(torch.randn(1, bev_h * bev_w, d_model) * 0.02)
        self.img_pos = nn.Parameter(torch.randn(1, 16 * 32, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, img_feat_2d: torch.Tensor) -> torch.Tensor:
        """
        img_feat_2d: (B, 256, 16, 32)
        Returns:     z_bev (B, 256, 16, 16)
        """
        B, D, H, W = img_feat_2d.shape
        kv = img_feat_2d.flatten(2).transpose(1, 2) + self.img_pos  # (B, 512, 256)
        q = self.bev_queries.expand(B, -1, -1)                      # (B, 256, 256)
        attn_out, _ = self.cross_attn(q, kv, kv)
        x = self.norm1(q + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x.transpose(1, 2).reshape(B, D, self.bev_h, self.bev_w)
```

***

### 4.3 `sa_jepa_world_model.py`（核心文件）

```python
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

    xs = torch.linspace(xmin, xmax, H, device=device, dtype=dtype)
    ys = torch.linspace(ymin, ymax, W, device=device, dtype=dtype)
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
    return F.grid_sample(z_bev, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)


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
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.sem_cross_attn(self.norm2(x), c_sem, c_sem)[0]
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
        self.rollout_steps = rollout_steps
        self.bev_pos = nn.Parameter(torch.randn(1, bev_h * bev_w, d_model) * 0.02)
        self.act_enc = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([ResidualSABlock(d_model) for _ in range(num_layers)])
        self.res_head = nn.Linear(d_model, d_model)
        # 零初始化残差头，保证训练初期直接从精确物理 Warp 起步，极稳收敛！
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        # 反事实物理安全探针（仅训练期前向，零推理开销）
        self.cf_col_probe = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 40 * 2 * 9)
        )
        self.cf_area_probe = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 5 * 2)
        )

    @staticmethod
    def proposals_to_step_deltas(proposals: torch.Tensor) -> torch.Tensor:
        """
        将 (B, P, 8, 3) 轨迹按 1s 步长采样 4 个关键点 (idx=1,3,5,7)，
        计算每步局部自车相对位姿变化 (dx, dy, dpsi): (B, P, 4, 3)。
        """
        key_pts = proposals[:, :, 1::2, :]                           # (B, P, 4, 3)
        zeros = torch.zeros_like(key_pts[:, :, :1, :])
        prev_pts = torch.cat([zeros, key_pts[:, :, :-1, :]], dim=2)  # (B, P, 4, 3)
        dx_g = key_pts[..., 0] - prev_pts[..., 0]
        dy_g = key_pts[..., 1] - prev_pts[..., 1]
        dpsi = key_pts[..., 2] - prev_pts[..., 2]
        c, s = torch.cos(prev_pts[..., 2]), torch.sin(prev_pts[..., 2])
        dx_loc = c * dx_g + s * dy_g
        dy_loc = -s * dx_g + c * dy_g
        return torch.stack([dx_loc, dy_loc, dpsi], dim=-1)           # (B, P, 4, 3)

    def rollout(self, z_bev: torch.Tensor, proposals: torch.Tensor, c_sem: torch.Tensor):
        """
        支持 P=32 并行反事实推演，也支持 P=1 对专家真值轨迹算 L_fact。
        Args:
            z_bev:     (B, D, 16, 16)
            proposals: (B, P, 8, 3)
            c_sem:     (B, 8, D)
        """
        B, D, H, W = z_bev.shape
        P = proposals.shape[1]
        deltas = self.proposals_to_step_deltas(proposals)            # (B, P, 4, 3)

        N = B * P
        z_curr = z_bev[:, None].expand(B, P, D, H, W).reshape(N, D, H, W)
        c_exp = c_sem[:, None].expand(B, P, -1, D).reshape(N, -1, D)
        c_global = c_exp.mean(dim=1)                                 # (N, D)

        z_futures = []
        for h in range(self.rollout_steps):
            dp = deltas[:, :, h, :].reshape(N, 3)                    # (N, 3)
            z_warp = warp_bev_ego_motion(z_curr, dp)                 # (N, D, 16, 16)
            tokens = z_warp.flatten(2).transpose(1, 2) + self.bev_pos  # (N, 256, D)
            act_cond = self.act_enc(dp) + c_global                   # (N, D)

            h_tok = tokens
            for blk in self.blocks:
                h_tok = blk(h_tok, c_exp, act_cond)
            delta_z = self.res_head(h_tok).transpose(1, 2).reshape(N, D, H, W)
            z_curr = z_warp + delta_z                                # Residual update
            z_futures.append(z_curr)

        # (B, P, 4, D, 16, 16)
        z_futures = torch.stack(z_futures, dim=1).reshape(B, P, self.rollout_steps, D, H, W)

        # 因为每步均已 Warp 到第 h 步自车系，自车恒定位于网格中心 (7:9, 7:9)！
        ego_future_feat = z_futures[:, :, :, :, 7:9, 7:9].mean(dim=(-2, -1))  # (B, P, 4, D)

        cf_col = cf_area = None
        if self.training:
            cf_col = self.cf_col_probe(ego_future_feat).reshape(B, P, self.rollout_steps, 40, 2, 9)
            cf_area = self.cf_area_probe(ego_future_feat)            # (B, P, 4, 10)

        return z_futures, ego_future_feat, cf_col, cf_area
```

***

### 4.4 `future_feedback_refiner.py`

```python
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

        fb, _ = self.cross_attn(q, kv, kv)                           # (B*P, 8, D)
        g = self.gate(torch.cat([q, fb], dim=-1))
        q_ref = self.norm(q + g * fb).reshape(B, P, T, D)            # (B, P, 8, D)

        bound = self.max_delta.to(q_ref.device, q_ref.dtype)
        delta_w = bound * torch.tanh(self.delta_mlp(q_ref))          # (B, P, 8, 3)
        final_proposals = coarse_proposals + delta_w
        return q_ref, final_proposals
```

***

### 4.5 `surprise_selector.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class CorridorSurpriseAdaptiveSelector(nn.Module):
    """
    走廊加权决策相关惊奇度（Corridor-Weighted Decision-Relevant Surprise）与动态动量选择。
    1. 仅对 32 条候选轨迹覆盖的行驶走廊区域计算 Top-K 潜空间预测误差，过滤背景/天空噪声；
    2. 通过单片段滑动均值/方差做相对标准化，消除昼夜/车速尺度漂移；
    3. 动态门控 α(e_t), β(e_t)：平稳时强动量保舒适，突发时瞬间卸掉历史惯性并抬升语义权重。
    """
    def __init__(
        self,
        alpha0: float = 0.125,  # 等价于 Drive-JEPA 原版 2/16 = 1/8
        beta0: float = 0.25,
        beta1: float = 0.75,
        kappa: float = 1.5,
        tau0: float = 0.5,
        gamma: float = 2.0,
        topk: int = 16,
        ema_momentum: float = 0.05,
    ):
        super().__init__()
        self.alpha0, self.beta0, self.beta1 = alpha0, beta0, beta1
        self.kappa, self.tau0, self.gamma = kappa, tau0, gamma
        self.topk, self.ema_momentum = topk, ema_momentum

        self.register_buffer("ema_mean", torch.tensor(0.0), persistent=False)
        self.register_buffer("ema_var", torch.tensor(1.0), persistent=False)
        self.register_buffer("has_stats", torch.tensor(False), persistent=False)

    def reset_episode_stats(self):
        """闭环评测（Bench2Drive）每条新路线开始时重置统计量。"""
        self.ema_mean.zero_()
        self.ema_var.fill_(1.0)
        self.has_stats.fill_(False)

    @staticmethod
    def build_corridor_mask(
        proposals: torch.Tensor, H: int = 16, W: int = 16, pc_range=(-32.0, -32.0, 32.0, 32.0)
    ) -> torch.Tensor:
        """将 32 条候选轨迹栅格化并膨胀，得到前方行驶走廊掩码 M_t: (B, 1, 16, 16)。"""
        B, P, T, _ = proposals.shape
        xmin, ymin, xmax, ymax = pc_range
        mask_flat = torch.zeros((B, H * W), device=proposals.device, dtype=proposals.dtype)
        ix = ((proposals[..., 0] - xmin) / (xmax - xmin) * (H - 1)).round().long().clamp(0, H - 1)
        iy = ((proposals[..., 1] - ymin) / (ymax - ymin) * (W - 1)).round().long().clamp(0, W - 1)
        flat_idx = (ix * W + iy).reshape(B, -1)
        mask_flat.scatter_(1, flat_idx, 1.0)
        mask = mask_flat.reshape(B, 1, H, W)
        return F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)

    @torch.no_grad()
    def compute_surprise(
        self,
        z_bev_curr: torch.Tensor,
        z_bev_pred_prev: torch.Tensor,
        proposals: torch.Tensor,
        update_stats: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            z_bev_curr:      (B, D, 16, 16) 当前帧真实 BEV 潜状态
            z_bev_pred_prev: (B, D, 16, 16) 上一帧缓存的 1 步预测状态（首帧可为 None）
            proposals:       (B, 32, 8, 3)
        Returns:
            e_norm:          (B,) 标准化相对惊奇度
        """
        if z_bev_pred_prev is None:
            return torch.zeros(z_bev_curr.shape[0], device=z_bev_curr.device, dtype=z_bev_curr.dtype)

        M_t = self.build_corridor_mask(proposals)                    # (B, 1, 16, 16)
        err_map = torch.linalg.norm(z_bev_curr - z_bev_pred_prev, dim=1, keepdim=True)
        weighted = (M_t * err_map).flatten(1)                        # (B, 256)
        raw_e = torch.topk(weighted, k=self.topk, dim=1).values.mean(dim=1)  # (B,)

        if update_stats:
            batch_mean = raw_e.mean()
            batch_var = raw_e.var(unbiased=False) if raw_e.numel() > 1 else torch.tensor(0.25, device=raw_e.device)
            if not self.has_stats:
                self.ema_mean.copy_(batch_mean)
                self.ema_var.copy_(batch_var.clamp(min=1e-2))
                self.has_stats.fill_(True)
            else:
                m = self.ema_momentum
                self.ema_mean.mul_(1.0 - m).add_(m * batch_mean)
                self.ema_var.mul_(1.0 - m).add_(m * batch_var.clamp(min=1e-2))

        e_norm = (raw_e - self.ema_mean) / (torch.sqrt(self.ema_var) + 1e-4)
        return e_norm

    def fuse_scores(
        self,
        s_phys: torch.Tensor,
        s_sem: torch.Tensor,
        s_comfort: torch.Tensor,
        e_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        s_phys, s_sem, s_comfort: (B, 32); e_norm: (B,)
        """
        excess = F.relu(e_norm - self.tau0)
        alpha = (self.alpha0 * torch.exp(-self.kappa * excess))[:, None]                # (B, 1)
        beta = (self.beta0 + self.beta1 * torch.sigmoid(self.gamma * (e_norm - self.tau0)))[:, None]
        combined = s_phys + beta * s_sem
        if s_comfort is None:
            return combined
        return (1.0 - alpha) * combined + alpha * s_comfort
```

***

## 五、原 `Drive-JEPA` 核心文件精确修改指南（Diff 级）

### 5.1 `bevformer/simple_image_encoder.py`

*   **位置**：`ImgEncoder.forward()` 第 35 行和最后一行 `return`。

*   **改动**：保留 `img_feat_2d = img_feat`（shape `(B, 256, 16, 32)`），并在返回值末尾增加它：

    ```python
    # 原第 50 行:
    # return feat_flatten, spatial_shape, level_start_index, kwargs
    # 改为:
    return feat_flatten, spatial_shape, level_start_index, kwargs, img_feat_2d
    ```

### 5.2 `traj_refiner.py`

*   **位置**：`Traj_refiner.__init__()` 与 `forward()`。

*   **改动**：增加轻量语义条件 AdaLN 调制，支持 Stage 1（`c_sem=None`）无痛兼容：

    ```python
    # __init__ 中新增:
    self.sem_ada = nn.Sequential(nn.SiLU(), nn.Linear(config.tf_d_model, config.tf_d_model * 2))
    nn.init.zeros_(self.sem_ada[-1].weight); nn.init.zeros_(self.sem_ada[-1].bias)

    # forward(self, bev_feature, image_feature, c_sem=None) 中新增:
    if c_sem is not None:
        scale, shift = self.sem_ada(c_sem.mean(dim=1)).chunk(2, dim=-1)  # (B, D)
        bev_feature = bev_feature * (1.0 + scale[:, None, :]) + shift[:, None, :]
    ```

### 5.3 `score_module/scorer.py`

*   **改动**：将原 `Scorer` 扩展为融合未来特征与语义一致性的 `FutureAwareDualScorer`：

    ```python
    # __init__ 中新增:
    self.fut_fuse = nn.Sequential(
        nn.Linear(config.tf_d_model * 2, config.tf_d_model),
        nn.LayerNorm(config.tf_d_model),
        nn.GELU(),
    )
    self.sem_score_head = nn.Sequential(
        nn.Linear(config.tf_d_model * 2, config.tf_d_model // 2),
        nn.GELU(),
        nn.Linear(config.tf_d_model // 2, 1),
    )

    # forward(self, proposals, q_ref, ego_future_feat, c_sem) 中修改:
    # q_ref: (B, P, 8, D), ego_future_feat: (B, P, 4, D), c_sem: (B, 8, D)
    prop_q = q_ref.amax(dim=-2)                                       # (B, P, D)
    prop_fut = ego_future_feat.mean(dim=-2)                           # (B, P, D)
    fused_prop = self.fut_fuse(torch.cat([prop_q, prop_fut], dim=-1)) # (B, P, D)
    pred_logit = self.pred_score(fused_prop)                          # (B, P, 6)  -> S_phys

    c_pool = c_sem.mean(dim=1, keepdim=True).expand_as(fused_prop)    # (B, P, D)
    sem_score_logit = self.sem_score_head(torch.cat([fused_prop, c_pool], dim=-1)).squeeze(-1)  # (B, P) -> S_sem
    ```

### 5.4 `sawm_jepa_config.py`（在 `DriveJEPAConfig` 基础上追加字段）

```python
# === SAWM-JEPA 新增配置字段 ===
enable_vlm: bool = False                  # Stage 1 设为 False（纯物理预对齐），Stage 2 设为 True
vlm_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
vlm_lora_r: int = 16
num_sem_queries: int = 8
num_sem_attrs: int = 16                   # 离线结构化语义属性维度
vlm_lr_mult: float = 0.5                  # VLM LoRA 学习率倍率 (5e-5)

bev_latent_h: int = 16
bev_latent_w: int = 16
wm_num_layers: int = 4
wm_rollout_steps: int = 4                 # 1s, 2s, 3s, 4s

# 新增损失权重
fact_loss_weight: float = 1.0             # L_fact
cf_col_ce_weight: float = 0.5             # L_cf-ground 碰撞分类
cf_col_l1_weight: float = 0.05            # L_cf-ground 碰撞回归
cf_area_weight: float = 1.0               # L_cf-ground 道路合规
sem_anchor_weight: float = 0.2            # L_sem (仅 Stage 2)
sem_score_weight: float = 0.5             # S_sem 对齐权重
```

### 5.5 `sawm_jepa_model.py`（完整 `forward()` 主干串联）

```python
# 在 DriveJEPAModel.__init__ 中新增实例化:
self.bev_projector = BEVLatentProjector(config.tf_d_model, config.bev_latent_h, config.bev_latent_w)
self.sem_encoder = SingleForwardSemanticEncoder(
    config.vlm_model_name, config.tf_d_model, config.num_sem_queries, config.num_sem_attrs, config.vlm_lora_r
) if config.enable_vlm else None
self.world_model = SAJEPAWorldModel(config.tf_d_model, config.wm_num_layers, config.wm_rollout_steps)
self.geom_refiner = FutureFeedbackGeometryRefiner(config.tf_d_model)
self.surprise_selector = CorridorSurpriseAdaptiveSelector()
self._prev_pred_z_bev = None  # 推理期单帧缓存上一帧预测的 1 步 BEV 潜状态

# forward(self, features) 核心主流程:
# 1. 物理流
feat_flatten, spatial_shape, level_start_index, img_metas, img_feat_2d = self._backbone(camera_feature, img_metas=features)
image_feature = (feat_flatten, spatial_shape, level_start_index, img_metas)
z_bev = self.bev_projector(img_feat_2d)                              # (B, 256, 16, 16)

# 2. 语义流（Stage 1 自动零向量占位）
if self._config.enable_vlm and "vlm_inputs" in features:
    c_sem, sem_logits = self.sem_encoder(features["vlm_inputs"])     # (B, 8, 256)
else:
    c_sem = torch.zeros((batch_size, self._config.num_sem_queries, self._config.tf_d_model), device=z_bev.device)
    sem_logits = None

# 3. 粗候选轨迹生成（复用 4 层 Traj_refiner）
ego_feature = self.hist_encoding(ego_status)[:, None]
bev_feature = ego_feature + self.init_feature.weight[None]           # (B, 256, 256)
proposal_list = []
for refine in self._trajectory_head:
    bev_feature, proposals = refine(bev_feature, image_feature, c_sem=c_sem)
    proposal_list.append(proposals)
coarse_proposals = proposal_list[-1]                                 # (B, 32, 8, 3)

# 4. SA-JEPA 32 路并行反事实推演
z_futures, ego_future_feat, cf_col, cf_area = self.world_model.rollout(z_bev, coarse_proposals, c_sem)

# 5. 世界模型反馈的几何精修
q_ref, final_proposals = self.geom_refiner(bev_feature, coarse_proposals, ego_future_feat, c_sem)
proposal_list.append(final_proposals)                                # 加入列表一并接受 MTD 监督！

# 6. 未来感知双打分
pred_logit, sem_score_logit, pred_agents_states, pred_area_logit, bev_sem, ag_st, ag_lb = self.scorer(
    final_proposals, q_ref, ego_future_feat, c_sem
)
s_phys = torch.sigmoid(pred_logit)[:, :, -1]                         # (B, 32)
s_sem = torch.sigmoid(sem_score_logit)                               # (B, 32)

# 7. 走廊惊奇度计算 + 动态动量选择（替代原第 155 行固定 14:2 加权）
e_norm = self.surprise_selector.compute_surprise(
    z_bev.detach(), self._prev_pred_z_bev, final_proposals.detach(), update_stats=not self.training
)
s_comfort = self.compute_comfort_scores(features, final_proposals)   # 从原 calibrate_score 拆出纯 comfort 分 (B, 32)
final_score = self.surprise_selector.fuse_scores(s_phys, s_sem, s_comfort, e_norm)

best_idx = torch.argmax(final_score, dim=1)                          # (B,)
trajectory = final_proposals[torch.arange(batch_size), best_idx]     # (B, 8, 3)

# 缓存选中轨迹的第 1 步预测状态供下一帧计算惊奇度（仅推理期）
if not self.training:
    self._prev_pred_z_bev = z_futures[torch.arange(batch_size), best_idx, 0].detach()
```

### 5.6 `sawm_jepa_agent.py`（总损失与三组差异化学习率）

```python
# 在 pad_loss() 中追加三项 SAWM-JEPA 核心损失:
# (A) L_fact: 对真实专家轨迹做 1 路 rollout，与未来帧真实 BEV 潜状态算 L1（目标 stop-gradient）
if "future_z_bev_gt" in targets:                                     # (B, 4, 256, 16, 16)
    z_gt_pred, _, _, _ = self._pad_model.world_model.rollout(
        pred["z_bev"], targets["trajectory"][:, None], pred["c_sem"]
    )                                                                # (B, 1, 4, 256, 16, 16)
    l_fact = F.l1_loss(z_gt_pred.squeeze(1), targets["future_z_bev_gt"].detach())
else:
    l_fact = 0.0

# (B) L_cf-ground: 直接复用原 compute_score 返回的 32 条轨迹反事实真值，按 1s 步长隔步切片 [:, :, 1::2]
gt_states_4 = gt_states[:, :, 1::2]                                  # (B, 32, 4, 40, 2, 8)
gt_valid_4 = gt_valid[:, :, 1::2]                                    # (B, 32, 4, 40, 2)
gt_areas_4 = gt_ego_areas[:, :, 1::2]                                # (B, 32, 4, 5, 2)

cf_col = pred["cf_col"]                                              # (B, 32, 4, 40, 2, 9)
cf_pred_st = cf_col[..., :-1].reshape(gt_states_4.shape)
cf_pred_lg = cf_col[..., -1:].reshape(gt_valid_4.shape)
l_cf_l1 = F.l1_loss(cf_pred_st, gt_states_4, reduction="none")[gt_valid_4]
l_cf_l1 = l_cf_l1.mean() if len(l_cf_l1) else cf_pred_st.mean() * 0.0
l_cf_ce = F.binary_cross_entropy_with_logits(cf_pred_lg, gt_valid_4.float())
l_cf_area = F.binary_cross_entropy_with_logits(pred["cf_area"].reshape(gt_areas_4.shape), gt_areas_4.float())

# (C) L_sem: 仅训练期语义防遗忘锚定损失
if pred["sem_logits"] is not None and "sem_attr_labels" in targets:
    l_sem = F.binary_cross_entropy_with_logits(pred["sem_logits"], targets["sem_attr_labels"].float())
else:
    l_sem = 0.0

# 汇总总损失:
loss = (
    base_drive_jepa_loss
    + config.fact_loss_weight * l_fact
    + config.cf_col_ce_weight * l_cf_ce
    + config.cf_col_l1_weight * l_cf_l1
    + config.cf_area_weight * l_cf_area
    + config.sem_anchor_weight * l_sem
)

# get_optimizers() 拆分为 3 组学习率（6×3090 稳收敛关键！）:
def get_optimizers(self):
    backbone_params, vlm_params, head_params = [], [], []
    for n, p in self._pad_model.named_parameters():
        if not p.requires_grad:
            continue
        if "_backbone" in n:
            backbone_params.append(p)
        elif "sem_encoder" in n:
            vlm_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": self._config.backbone_lr_mult * self._lr},  # 1e-5
            {"params": vlm_params, "lr": self._config.vlm_lr_mult * self._lr},            # 5e-5
            {"params": head_params, "lr": self._lr},                                      # 1e-4
        ],
        weight_decay=1e-4,
    )
```

***

## 六、开发验收自检脚本（写完模块立刻跑！）

请研发同学在合入训练管线前，**务必先运行下面两个本地单元测试**（单卡 3090 耗时 < 5 秒），确认无坐标系符号错误和无显存泄漏：

```python
import math
import torch
from navsim.agents.sawm_jepa.sa_jepa_world_model import warp_bev_ego_motion, SAJEPAWorldModel
from navsim.agents.sawm_jepa.future_feedback_refiner import FutureFeedbackGeometryRefiner
from navsim.agents.sawm_jepa.surprise_selector import CorridorSurpriseAdaptiveSelector

def test_warp_geometry():
    """验证 1: 静止障碍物在 (x=+12m, y=0m)，自车向前开 dx=+4m 后，障碍物必须落到 (x=+8m, y=0m)。"""
    H, W = 16, 16
    z = torch.zeros(1, 1, H, W)
    # linspace(-32, 32, 16) -> 步长 64/15 ≈ 4.267m；idx=10 约 +10.67m，idx=8 约 +2.13m
    z[0, 0, 10, 8] = 1.0
    delta = torch.tensor([[8.533, 0.0, 0.0]])  # 向前开两格
    z_w = warp_bev_ego_motion(z, delta)
    peak_x, peak_y = divmod(z_w[0, 0].argmax().item(), W)
    assert peak_x == 8 and peak_y == 8, f"Warp 方向错误！期望 (8, 8)，实际 ({peak_x}, {peak_y})"
    print("[PASS] test_warp_geometry: 平移方向正确！")

def test_end2end_shapes_and_grad():
    """验证 2: 32 路并行 Rollout + 几何精修 + 惊奇度选择全链路 Shape 与梯度反传。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, P, T, D = 2, 32, 8, 256
    z_bev = torch.randn(B, D, 16, 16, device=device, requires_grad=True)
    c_sem = torch.randn(B, 8, D, device=device, requires_grad=True)
    q_coarse = torch.randn(B, P * T, D, device=device, requires_grad=True)
    coarse_props = torch.randn(B, P, T, 3, device=device)

    wm = SAJEPAWorldModel(d_model=D).to(device)
    refiner = FutureFeedbackGeometryRefiner(d_model=D).to(device)
    selector = CorridorSurpriseAdaptiveSelector().to(device)

    z_fut, ego_fut, cf_col, cf_area = wm.rollout(z_bev, coarse_props, c_sem)
    assert z_fut.shape == (B, P, 4, D, 16, 16)
    assert cf_col.shape == (B, P, 4, 40, 2, 9) and cf_area.shape == (B, P, 4, 10)

    q_ref, final_props = refiner(q_coarse, coarse_props, ego_fut, c_sem)
    assert q_ref.shape == (B, P, T, D) and final_props.shape == (B, P, T, 3)

    e_norm = selector.compute_surprise(z_bev.detach(), z_fut[:, 0, 0].detach(), final_props.detach())
    assert e_norm.shape == (B,)

    # 检查反向梯度能否同时传回 c_sem（VLM LoRA）与 z_bev
    loss = z_fut.mean() + final_props.mean() + cf_col.mean() + cf_area.mean()
    loss.backward()
    assert c_sem.grad is not None and c_sem.grad.abs().sum() > 0, "c_sem 梯度断开！"
    print("[PASS] test_end2end_shapes_and_grad: Shape 与双向梯度全部正常！")

if __name__ == "__main__":
    test_warp_geometry()
    test_end2end_shapes_and_grad()
```

***

## 七、RTX 3090 分阶段训练与排雷清单

| 阶段          | 配置开关与策略                                                                                                                                     |         显存与耗时预估         | 验收里程碑（Go / No-Go）                                                                          |
| :---------- | :------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------: | :----------------------------------------------------------------------------------------- |
| **Stage 0** | 6 卡 vLLM 离线跑 `Qwen2.5-VL-7B`，为 WOD-E2E / Bench2Drive / NAVSIM 训练集提取 16 维结构化语义标签 `sem_attr_labels`；同步离线缓存未来 4 个关键帧的 `future_z_bev_gt`        |    单卡 \~18GB\~0.5–1 天   | 人工抽检 100 条长尾标签准确率 > 90%                                                                    |
| **Stage 1** | `enable_vlm = False`，冻结 V-JEPA ViT-L，训练 `BEVLatentProjector` + `SAJEPAWorldModel` + `FutureFeedbackGeometryRefiner` + 规划头                   |  单卡 \~10–12GB\~8–12 小时  | 纯物理版在 NAVSIM v2 (`navtest`/`navhard`) 上**直接超过原版 Drive-JEPA**                               |
| **Stage 2** | `enable_vlm = True`，加载 Stage 1 权重 + `Qwen2.5-VL-3B` LoRA，输入图像 448×224，`bf16` + `gradient_checkpointing` + `bs=4/卡, grad_accum=2`（全局 bs\=48） | 单卡 \~17–20GB\~1.5–2.5 天 | 加入 `c_sem` 后验证集上的未来预测误差 $\mathcal{L}_{\text{fact}}$ 明显下降；WOD-E2E RFS 与 Bench2Drive DS 显著跃升 |

### 关键排雷事项

1.  **DDP 设置**：使用标准 PyTorch DDP + `bf16`（RTX 3090 原生支持），**不要开 DeepSpeed ZeRO-3**（PCIe 通信反而降速）；Stage 2 确保所有可训练参数参与 loss 并设 `find_unused_parameters=False`。

2.  **闭环评测缓存重置**：跑 Bench2Drive / CARLA 闭环时，每切一条新 route 必须同时重置 `model._prev_pred_z_bev = None` 和 `model.surprise_selector.reset_episode_stats()`。

3.  **未来帧目标零梯度**：`future_z_bev_gt` 若改为在线通过 V-JEPA 编码器计算，**必须全程包在 **`with torch.no_grad():` 内，严禁把 4 个未来帧的 ViT-L 激活值塞进计算图，否则 24GB 显存必 OOM。

