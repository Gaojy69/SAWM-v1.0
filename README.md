# SAWM-JEPA：语义–动作联合世界模型

基于 [Drive-JEPA](https://github.com/linhanwang/Drive-JEPA) 提交 `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` 实现图3–图7及开发文档中的 SAWM。原 `drive_jepa_perception_based` 保留，原说明见 [README.Drive-JEPA.md](README.Drive-JEPA.md)；此前实验室部署状态存档于 [README.lab-20261207.md](README.lab-20261207.md)。

## 云端部署与训练状态（2026-12-08）

- 工程：`/hy-tmp/SAWM-v1.0`；数据：`/hy-tmp/sawm-data`；训练日志：`/hy-tmp/sawm-runs/stage1-full`。
- 独立环境：Python 3.10.22、PyTorch 2.7.1+cu118、torchvision 0.22.1、Transformers 4.51.3、PEFT 0.15.2、Lightning 2.2.1、NumPy 1.26.4、MMCV 1.7.2。
- 已完成原 11 项核心测试、EMA 梯度累积与多样本验证指标两个回归测试、双卡 NCCL/BF16 测试，以及每卡 batch 4 和 16 的四步真实数据训练/验证/检查点测试。调试检查点权重有限，171 组参数均有非零 Adam 动量。
- **Stage 1 首轮已完成**：2×RTX 3090，BF16，每卡 batch 16、全局 batch 32、梯度累积 1、学习率 `1e-4`（图像投影组 `1e-5`），先运行 1 个完整 epoch。保留粗/精轨迹 MTD、物理评分、事实与反事实损失。冻结 V-JEPA 主干，训练约 9.8M 参数。完成 2,659 个优化步，耗时约 5.67 小时（分配 GPU hours 约 11.34），检查点参数及 Adam 状态有限。验证 score 约 0.80654，仅为内部验证指标，不是正式 navtest 结果。
- 全量 navtrain 与 navtest 均已下载并通过覆盖审计，缺失项为 0。完成清单见 `sawm-data/manifests/training_ready.json` 与 `evaluation_ready.json`。
- Stage 2 尚未启动：3B 在线语义模型及 7B 离线教师权重已下载；语义标签还需离线生成、抽检，再用 Stage 1 检查点启动语义联合训练。当前启动验证不代表已完成收敛、消融或正式 benchmark。

原始开发文档：[SAWM-development-original.md](docs/SAWM-development-original.md)。云端安装、来源、预处理、调试和日志细节：[CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md)。首轮结果见 [Stage 1 检查报告](docs/STAGE1_REVIEW.md)。

## 2026-12-08 性能更新与实验室迁移

- 新训练默认每卡 batch **32**，两卡全局 batch **64**；每个 rank 的仿真进程数 **6**、DataLoader workers **2**。保持 AdamW 与原学习率，未进行 Muon 实验。Stage 2 的 VLM 会增加显存，不能直接沿用 Stage 1 的 batch 保证。
- 将两组候选的 CPU 仿真提前提交，与 GPU 未来目标编码及事实动力学损失重叠；候选组独立打分、结果按提交顺序回收。`--no-overlap-simulation` 可恢复同步调度。
- EMA 默认按全局 batch 调整：`0.996 ** (global_batch / 32)`，全局 64 时为 `0.992016`；可用 `--target-ema` 显式指定。
- 已有双卡短测支持 batch 32 / 仿真进程 6：峰值分配约 20.57 GiB/卡，约 5.526 scenes/s；旧 batch 16 / 仿真进程 4 约 4.404 scenes/s。**这些数值来自本次重叠改造前**，不能作为重叠改造的实测收益。新调度通过 CPU 回归测试，当前云实例无可见 GPU，待恢复 GPU 后复测显存与吞吐。
- 实验室工程目标路径 `/home/liulk/gaojy/SAWM`，数据沿用 `/data/liulk/gaojy/SAWM`。数据以云端已审计版本为基准同步，包含官方全量 navtrain/navtest 场景的前视相机、地图、场景日志、训练/测试 metric cache 和多模态锚点监督；不含 LiDAR 或其余相机。语义标签仍需后续离线生成。
- 训练入口已支持环境变量 `SAWM_DATA_ROOT` 和 `SAWM_RUN_DIR`，迁移后须重建 metric cache CSV 中的绝对路径。传输与校验方法见 [LAB_SYNC.md](docs/LAB_SYNC.md)，本次优化和测试边界见 [PERFORMANCE.md](docs/PERFORMANCE.md)。

## 2026-12-09 实验室 CPU/DataLoader 优化

- 训练每个场景合并提交粗轨迹和精修轨迹：共用一次 LZMA metric cache 与锚点索引读取，仍分别仿真各 **32 条候选 + 原 PDM 参考轨迹**。精修候选保留原完整评分；粗候选计算碰撞、TTC 和 ego-area 标签需要的全部操作，省去不参与损失的其余标量指标。损失公式、权重、MTD 锚点采样、监督时刻及候选数不变。
- `scripts/sawm/build_frame_cache.py` 将原日志无损拆为可 seek 的逐帧 pickle，DataLoader 每次只读场景需要的 14 帧；原 JPEG、resize 算法及标定不变。worker 中 OpenCV 限制为 1 线程，保留 Lightning 的随机种子初始化，避免每 worker 默认 96 线程争用。开启 `--frame-cache /data/liulk/gaojy/SAWM-frame-cache` 使用索引；额外约 16 GiB，不是模型特征缓存。
- 原始路径可用 `--legacy-scoring` 和省略 `--frame-cache` 对照；`--no-overlap-simulation` 同时适用于新旧评分路径。
- 实验室全量训练/测试图像、metric cache 与锚点覆盖审计均已完成。优化验收、性能边界、续训命令及日志说明见 [LAB_OPTIMIZATION.md](docs/LAB_OPTIMIZATION.md)。

## 创新模块与精确代码行号

行号由 Python AST 自动生成，包含函数/类完整范围。修改代码后在仓库根目录运行 `python scripts/sawm/update_readme_index.py` 更新。

<!-- CODE_INDEX_START -->
| 创新 / 功能 | 文件 | 精确行号（起–止） |
|---|---|---|
| 图3：单前向 Qwen + 8 查询 + LoRA + 锚定 | [semantic_encoder.py](navsim_v2/navsim/agents/sawm_jepa/semantic_encoder.py#L9) | 9–57 |
| 图3：校准几何 BEV 投影 | [bev_latent_projector.py](navsim_v2/navsim/agents/sawm_jepa/bev_latent_projector.py#L9) | 9–33 |
| 图4：刚体 Warp | [sa_jepa_world_model.py](navsim_v2/navsim/agents/sawm_jepa/sa_jepa_world_model.py#L6) | 6–43 |
| 图4：语义 Cross-Attention / 动作 AdaLN | [sa_jepa_world_model.py](navsim_v2/navsim/agents/sawm_jepa/sa_jepa_world_model.py#L46) | 46–68 |
| 图4/6：并行推演与反事实探针 | [sa_jepa_world_model.py](navsim_v2/navsim/agents/sawm_jepa/sa_jepa_world_model.py#L71) | 71–164 |
| 图5：WADA 语义调制 | [traj_refiner.py](navsim_v2/navsim/agents/sawm_jepa/traj_refiner.py#L8) | 8–35 |
| 图5：有界几何精修 | [future_feedback_refiner.py](navsim_v2/navsim/agents/sawm_jepa/future_feedback_refiner.py#L5) | 5–58 |
| 图6：反事实时刻/坐标对齐损失 | [losses.py](navsim_v2/navsim/agents/sawm_jepa/losses.py#L6) | 6–23 |
| 图6：事实、反事实、语义、MTD 联合损失 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L302) | 302–357 |
| CPU/GPU 重叠：提交仿真 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L106) | 106–116 |
| 训练仿真：同场景合并读取与按需指标 | [score_module/compute_navsim_score.py](navsim_v2/navsim/agents/sawm_jepa/score_module/compute_navsim_score.py#L152) | 152–165 |
| 训练仿真：全部粗候选反事实标签 | [score_module/train_pdm_scorer.py](navsim_v2/navsim/agents/sawm_jepa/score_module/train_pdm_scorer.py#L213) | 213–220 |
| 训练仿真：合并提交 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L143) | 143–153 |
| DataLoader：按帧索引读取 | [streaming_dataset.py](navsim_v2/navsim/agents/sawm_jepa/streaming_dataset.py#L30) | 30–58 |
| CPU/GPU 重叠：按序回收标签 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L118) | 118–137 |
| 图6：分组学习率 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L367) | 367–374 |
| 图7：未来感知双评分 | [score_module/scorer.py](navsim_v2/navsim/agents/sawm_jepa/score_module/scorer.py#L71) | 71–86 |
| 图7：走廊惊奇度与动态融合 | [surprise_selector.py](navsim_v2/navsim/agents/sawm_jepa/surprise_selector.py#L7) | 7–60 |
| 全链路、精修重推演、跨帧对齐 | [sawm_jepa_model.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_model.py#L91) | 91–155 |
| 未来 EMA 目标编码器 | [sawm_jepa_model.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_model.py#L83) | 83–89 |
| 未来观测/标签/缓存数据接口 | [sawm_jepa_features.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_features.py#L39) | 39–73 |
| 配置及超参数 | [sawm_jepa_config.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_config.py#L11) | 11–201 |
| 保留 WADA 的可微 PyTorch 采样 | [bevformer/torch_deformable.py](navsim_v2/navsim/agents/sawm_jepa/bevformer/torch_deformable.py#L9) | 9–21 |
<!-- CODE_INDEX_END -->

## 实现与附件骨架之间的必要修正

1. **BEV 几何**：使用校准矩阵投影多个高度的图像特征，融合成 `B,256,16,16` 的度量网格。`+x` 对应行、`+y` 对应列；范围 `[-32,32)`，4 m 单元中心；`align_corners=False`。这是校准多高度投影，不是带深度监督的 LSS，也不保证未观测区域具备真实可预测性。图像裁剪/缩放会同步更新相机矩阵。
2. **VLM**：保留 Qwen 原生图像 token 填充和多模态 RoPE；在输入末端追加 8 个可学习查询，经一次 prefill 输出语义 token，在线链路不调用 `generate()`。语言模型词表输出头用 Identity 替代以免分配无用 logits。基础权重冻结，只训练 LoRA、查询、投影和锚定头。Stage 1 显式禁用语义分支；Stage 2 缺图像/标签时不会静默回退。
3. **世界模型**：32 候选批量推演，关键时刻为 1、2、3、4 秒，粗轨迹索引 `[1,3,5,7]`。解析 Warp 加四层残差预测，梯度检查点降低激活显存。残差输出头用微小非零初始化，使第一步事实损失即可回传到语义流。几何修正头零初始化，位移限幅 ±2.5 m、偏航修正 ±0.35 rad。
4. **未来反馈坐标**：每一步潜状态已变到候选未来自车系，因此未来自车路点是网格原点；使用中心局部池化特征与语义 token 交叉注意力，不把当前坐标系的绝对路点再次当作未来坐标采样。精修后再次推演，评分与缓存对应精修轨迹。
5. **实际仿真器接口**：原始返回碰撞相关对象角点 `B,P,40,2,4,2`，有效位 `B,P,40,2`，道路状态 `B,P,40,2`。选择 `[9,19,29,39]`，角点转换到相应未来自车系。探针分别输出 `B,P,4,2,9`（8 坐标 + 1 有效 logit）和 `B,P,4,2`。附件的 `B,P,4,40,2,9` / `B,P,4,10` 与此版本源码不符。
6. **反事实标签同源**：粗候选未来探针只使用粗候选仿真标签；精修后的物理评分另行仿真。复用的标签是碰撞/TTC 相关对象及不可行驶/逆行区域标记，不应误称每个时刻都拥有真实反事实场景观测。log replay 本身也不能保证交互反事实真实。
7. **事实目标**：未来观测仅进入 target builder，使用冻结图像编码器和 EMA BEV 投影器，整个目标计算无梯度。target 的 5 个时刻依次为 `[0.5,1,2,3,4]` 秒。可选缓存保存原始 1024 维冻结 V-JEPA 特征，在线通过 EMA 图像投影器与 EMA BEV 投影器计算目标；不缓存会随训练变化的 BEV 潜状态。不同预训练编码器的缓存不可混用。
8. **MTD**：保留原专家/仿真锚点监督，并同时覆盖粗轨迹和精修轨迹。修复原代码把迭代层与 batch 标签 `zip` 导致小 batch 漏训后续层的问题。
9. **语义分监督**：16 维多标签 BCE 用于语义锚定；额外 `semantic_intent` 提供直行/左转/右转/停车让行规则教师，监督候选语义一致分。它不是物理分数的复制，也不是完整自然语言交通规则评判器。未知意图 `-1` 不监督这一分支。
10. **惊奇度**：密集轨迹走廊中的 Top-K 误差，使用更新前的历史均值/方差归一化，再更新统计量。只在单条连续路线、有时间戳和实际全局位姿时使用历史缓存，并进行预测/实际自车系对齐。支持 NAVSIM 的 0.5 秒观测间隔及 1–4 秒整数间隔；其他间隔、乱序或不同路线重置。额外半秒预测共享世界模型并注入时长条件，训练目标含 0.5 秒观测的事实损失（权重为主事实项的 0.25），主四步预测保持不变。每条新 route 调用 `reset_episode()`。
11. **兼容性**：保留 WADA 算法与权重结构，变形采样改用可微 PyTorch 实现，避免旧 `mmcv-full` ABI 与新 PyTorch 冲突。可能慢于专用 CUDA kernel；需部署计时。仅冻结 V-JEPA ViT 主干，1024→256 投影继续训练，并维护它的 EMA 副本用于未来目标。可用 warm-start 导入 Drive-JEPA planner 权重。

## 数据集是什么、包含什么

使用 **nuPlan 派生的 OpenScene v1.1 数据，按 NAVSIM v2 的标准场景划分训练与评测**。NAVSIM 提供划分、数据接口及非反应式仿真评测；OpenScene 提供 2 Hz 日志与传感器文件。

| 内容 | 本次用途 |
|---|---|
| 前视 CAM_F0 原始 JPEG | 当前/历史视觉输入与未来事实监督；其他相机及 LiDAR 不作为本 SAWM 的输入 |
| 场景日志 | 自车位姿、速度、加速度、导航命令、对象类别/框、轨迹、交通灯、标定与文件索引 |
| nuPlan 地图 | 车道、路口、路线和可行驶区域 |
| `train_metric_cache_v2_pruned` | 对全部候选轨迹进行 log-replay 仿真，生成物理评分及反事实监督 |
| `anchors_scores_index_v2` 与仓库 `8192.npy` | MTD 多模态轨迹锚点监督 |
| `metric_cache_v2` | 独立 navtest 评测用缓存 |

官方 navtrain 配置的 **103,288 个 token** 全部保留：训练 **85,109**、验证 **18,179**，按官方 log 分组，避免重叠帧随机拆分造成泄漏。去重后加载 **264,502 张前视图像**，实际大小 **53,830,270,977 字节（约 50.1 GiB）**；103,288 份训练仿真缓存及锚点索引均覆盖，无缺失。navtest 为 **12,146 个场景**，当前 14 帧加载契约对应 **30,635 张图像**。测试图像大小为 6,114,373,648 字节（约 5.69 GiB），12,146 份测试仿真缓存全部覆盖。完整记录见数据目录 `manifests/training_ready.json` 与 `evaluation_ready.json`。

训练图像采用固定版本的 [前视重打包镜像](https://huggingface.co/datasets/WeiXiCZ/navsim-trainval-full-front) 与 **12 个官方 OpenScene 补充分片**组合。镜像不是官方发布源，覆盖 248,775 张必需图像；其余 15,727 张从官方分片补齐。分卷 SHA-256 校验通过；完整提取中有 **18,737 张重合图像与已下载官方文件的 SHA-256 一致**。不替换官方日志/地图，不使用镜像的预处理代码。数据 revision、清单、校验值和实际来源详见部署文档及 `sawm-data/manifests/`。

这些原生标注不等于完整的施工/交警/特殊车辆行为语义或自然语言指令。Stage 2 的语义先验来自预训练 Qwen；`label_semantics.py` 使用离线 7B 生成 16 维属性及 `semantic_intent` 候选标签，再抽检。不能把模型生成标签当作人工真值，也不能仅凭下载数据宣称已完成语义监督。

## 如何预处理与读取

1. `build_cloud_index.py` 使用固定版本 NAVSIM YAML，逐日志建立 token/log/start 索引；不改变原始日志和官方训练/验证划分。
2. `download_cloud_sensors.py` / `download_front_mirror.py` 只保留索引要求的前视帧，校验归档，检查文件覆盖。原始 JPEG 不重复压缩。
3. `streaming_dataset.py` 按需读取原 JPEG；启用逐帧索引时只反序列化需要的 14 帧，未启用时兼容少量整日志 LRU。worker 中限制 OpenCV 线程。两者不创建约 1.95 TB 的 float32 图像缓存，因此本部署无需 3 TB 数据盘。
4. 前视 RGB 上下各裁剪 28 像素，缩放至 512×256、除以 255；同步变换相机内参。当前输入使用相邻两帧；自车状态保留 4 帧。
5. 未来 0.5、1、2、3、4 秒的图像对及其标定只进入 targets。冻结 V-JEPA 与 EMA 投影器在 `no_grad` 中生成事实目标，未来观测不进入推理输入。
6. `relocate_metric_cache.py` 保留作者原始 CSV 备份，生成本机绝对路径索引；训练缓存与锚点目录保持平行命名。粗轨迹和精修轨迹分别获取对应仿真监督。
7. `audit_cloud_data.py` 审计全部必需图像、仿真缓存和锚点；正式训练入口还核验场景索引的 SHA-256，防止把子集误当全量实验。

可选冻结未来特征缓存仍保留，但当前云端使用在线目标编码。NAVSIM v2 两阶段合成评测、WOD-E2E 与 Bench2Drive/CARLA 尚未在本次 Stage 1 中运行，不能把本训练启动当成这些基准的完成。

## 运行与日志

环境复现：`bash scripts/sawm/cloud_setup.sh`。数据恢复：`bash scripts/sawm/cloud_combined_data.sh`；此脚本仅准备数据，不自动重复启动正式训练。完整依赖冻结清单位于服务器 `/hy-tmp/sawm-runs/setup/requirements-resolved.txt`。

当前训练已经在运行，请勿重复启动。新任务或恢复训练可使用：

```bash
cd /hy-tmp/SAWM-v1.0
# 示例：从已存在的第 10 步检查点恢复中断的首轮训练。
# 若 last.ckpt 已生成，应使用它恢复较新的进度。
SAWM_RUN_DIR=/hy-tmp/sawm-runs/stage1-next \
  bash scripts/sawm/cloud_train.sh --batch-size 16 --accumulate 1 --epochs 1 \
  --resume /hy-tmp/sawm-runs/stage1-full/checkpoints/startup.ckpt
```

`--epochs` 是包括已完成轮次在内的总轮数。首轮完成后要继续第二轮，应从 `final.ckpt` 恢复并传入 `--epochs 2`。训练入口保留原实现的 `drop_last=True`，每卡每轮最后不足一个 batch 的样本会舍弃；完整场景索引未缩减。

| 文件（相对当前 run 目录） | 内容 |
|---|---|
| `train.log` | 控制台、异常和训练健康状态 |
| `metrics/0/metrics.csv` | 各项损失、学习率和验证指标 |
| `rank0-training.jsonl` / `rank1-training.jsonl` | 每卡步数、梯度范数、显存及 PyTorch 分配峰值 |
| `gpu.csv` | 每 5 秒记录显存、GPU/显存利用率、温度、功率 |
| `resource-summary.json` | 平均/采样峰值利用率、显存峰值、累计 GPU hours |
| `checkpoints/startup.ckpt` | 第 10 个优化器步的可恢复检查点 |
| `checkpoints/last.ckpt`、`best-*.ckpt`、`final.ckpt` | 每 100 步的最近状态、最佳验证模型、完成后的最终状态 |
| `run-config.json`、`command.json`、`source-index.json` | 运行参数、命令和精确场景索引 |

GPU hours 定义为任务墙钟小时×2 张 GPU（含任务启动/验证，不含此前下载/环境配置）；另记录采样利用率积分 `busy_gpu_hours`。利用率峰值为 5 秒采样峰值，不是硬件连续瞬时峰值。记录器随训练结束自行退出，不需要对话持续监控。容器重启会结束训练，需要从检查点恢复。

每卡 batch 16 的四步真实数据调试实测驱动显存峰值约 **11.2 GiB**，PyTorch 分配峰值约 **10.4 GiB**；正式训练以持续记录为准。短调试的平均 GPU 利用率含启动、验证和 CPU 仿真等待，不应当作稳态吞吐或论文性能结果。

Stage 2 需先运行 `warmstart.py --stage2`，并提供经过抽检的语义标签。旧的缓存式训练入口 `scripts/sawm/train.sh` 仍保留；本云部署使用 `train_cloud.py` 的按需读取入口。
