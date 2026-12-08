"""Regenerate exact source line ranges after edits; run from repository root."""
import ast
from pathlib import Path
root=Path(__file__).resolve().parents[2]
pkg='navsim_v2/navsim/agents/sawm_jepa/'
entries=[
('图3：单前向 Qwen + 8 查询 + LoRA + 锚定', 'semantic_encoder.py','SingleForwardSemanticEncoder'),
('图3：校准几何 BEV 投影', 'bev_latent_projector.py','BEVLatentProjector'),
('图4：刚体 Warp', 'sa_jepa_world_model.py','warp_bev_ego_motion'),
('图4：语义 Cross-Attention / 动作 AdaLN', 'sa_jepa_world_model.py','ResidualSABlock'),
('图4/6：并行推演与反事实探针', 'sa_jepa_world_model.py','SAJEPAWorldModel'),
('图5：WADA 语义调制', 'traj_refiner.py','Traj_refiner'),
('图5：有界几何精修', 'future_feedback_refiner.py','FutureFeedbackGeometryRefiner'),
('图6：反事实时刻/坐标对齐损失', 'losses.py','counterfactual_loss'),
('图6：事实、反事实、语义、MTD 联合损失', 'sawm_jepa_agent.py','SAWMJEPAAgent.pad_loss'),
('CPU/GPU 重叠：提交仿真', 'sawm_jepa_agent.py','SAWMJEPAAgent.submit_scores'),
('训练仿真：同场景合并读取与按需指标', 'score_module/compute_navsim_score.py','get_training_score'),
('训练仿真：全部粗候选反事实标签', 'score_module/train_pdm_scorer.py','PDMScorer.score_counterfactual_proposals'),
('训练仿真：合并提交', 'sawm_jepa_agent.py','SAWMJEPAAgent.submit_training_scores'),
('DataLoader：按帧索引读取', 'streaming_dataset.py','SAWMStreamingDataset.__getitem__'),
('CPU/GPU 重叠：按序回收标签', 'sawm_jepa_agent.py','SAWMJEPAAgent.resolve_scores'),
('图6：分组学习率', 'sawm_jepa_agent.py','SAWMJEPAAgent.get_optimizers'),
('图7：未来感知双评分', 'score_module/scorer.py','FutureAwareDualScorer'),
('图7：走廊惊奇度与动态融合', 'surprise_selector.py','CorridorSurpriseAdaptiveSelector'),
('全链路、精修重推演、跨帧对齐', 'sawm_jepa_model.py','SAWMJEPAModel.forward'),
('未来 EMA 目标编码器', 'sawm_jepa_model.py','SAWMJEPAModel.encode_future_targets'),
('未来观测/标签/缓存数据接口', 'sawm_jepa_features.py','SAWMJEPATargetBuilder'),
('配置及超参数', 'sawm_jepa_config.py','SAWMJEPAConfig'),
('保留 WADA 的可微 PyTorch 采样', 'bevformer/torch_deformable.py','multi_scale_deformable_attn_pytorch'),
]
lines=['| 创新 / 功能 | 文件 | 精确行号（起–止） |','|---|---|---|']
for title,file,symbol in entries:
    path=root/pkg/file;nodes=ast.parse(path.read_text()).body
    for part in symbol.split('.'):
        node=next(n for n in nodes if getattr(n,'name',None)==part)
        nodes=getattr(node,'body',[])
    lines.append(f'| {title} | [{file}]({pkg+file}#L{node.lineno}) | {node.lineno}–{node.end_lineno} |')
p=root/'README.md';s=p.read_text();start='<!-- CODE_INDEX_START -->';end='<!-- CODE_INDEX_END -->'
s=s.split(start)[0]+start+'\n'+'\n'.join(lines)+'\n'+end+s.split(end)[1];p.write_text(s)
