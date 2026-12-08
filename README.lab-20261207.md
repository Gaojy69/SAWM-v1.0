# SAWM-JEPA：语义–动作联合世界模型

在 [Drive-JEPA](https://github.com/linhanwang/Drive-JEPA) 提交 `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` 上实现。设计依据为用户提供的图3–图7及开发文档。原始 `drive_jepa_perception_based` 目录保留不动，原 README 在 [README.Drive-JEPA.md](README.Drive-JEPA.md)。论文：[Drive-JEPA](https://arxiv.org/abs/2601.22032)、[ActWorld-JEPA](https://arxiv.org/abs/2611.16579)。本文的性能描述仅限实测，不将设计假设当作已验证的研究结论。

## 部署与验收状态

- 服务器工程：`liulk@172.25.73.16:/home/liulk/gaojy/SAWM`。
- 环境：`.venv-sawm`，Python 3.10 / PyTorch 2.7.1+cu118 / Transformers 4.51.3 / PEFT 0.15.2 / MMCV 1.7.2。服务器为节约磁盘，通过 `.pth` 只读复用已有 PyTorch 及部分依赖；新增依赖均装在 SAWM 环境。移动或删除被复用环境会影响运行；移植时用 `scripts/sawm/setup.sh` 全新安装。
- 环境记录、测试输出、官方权重冒烟测试与基准结果均在 `reports/`。`pip check` 已通过；11 项测试通过，包含半秒缓存消费和跨路线重置；完整官方权重联合冒烟测试验证了事实损失到 LoRA 的非零梯度。官方权重均已下载完成。
- **尚未执行真实 NAVSIM 训练和 benchmark**：基础地图、筛选后的场景日志、anchor score index 和测试 metric cache 已下载；仍缺相机图像、训练 metric cache、人工抽检的语义标签，尚未完成真实数据预处理。测试中合成输入、缩小的随机 Qwen 架构、替代编码器/仿真器均明确标注。官方权重冒烟测试也使用合成图像，不能证明真实规划效果。
- 不承诺附件中的 15–25 ms、显存估计、超越 baseline 或消除 OOD 等性能结论。必须实际训练、消融和计时后确认。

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
| 图6：事实、反事实、语义、MTD 联合损失 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L275) | 275–307 |
| 图6：分组学习率 | [sawm_jepa_agent.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_agent.py#L317) | 317–324 |
| 图7：未来感知双评分 | [score_module/scorer.py](navsim_v2/navsim/agents/sawm_jepa/score_module/scorer.py#L71) | 71–86 |
| 图7：走廊惊奇度与动态融合 | [surprise_selector.py](navsim_v2/navsim/agents/sawm_jepa/surprise_selector.py#L7) | 7–60 |
| 全链路、精修重推演、跨帧对齐 | [sawm_jepa_model.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_model.py#L91) | 91–155 |
| 未来 EMA 目标编码器 | [sawm_jepa_model.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_model.py#L83) | 83–89 |
| 未来观测/标签/缓存数据接口 | [sawm_jepa_features.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_features.py#L39) | 39–73 |
| 配置及超参数 | [sawm_jepa_config.py](navsim_v2/navsim/agents/sawm_jepa/sawm_jepa_config.py#L11) | 11–198 |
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

## 数据与权重

`exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt` 为官方 V-JEPA 权重；`weights/Qwen2.5-VL-3B-Instruct/` 为官方 Qwen 权重。下载脚本 `scripts/sawm/download_weights.py` 只下载这两个模型，不下载整个 NAVSIM 数据集。训练还需：

- `OPENSCENE_DATA_ROOT`、`NUPLAN_MAPS_ROOT` 下的 NAVSIM 数据/地图，以及有效的 `NAVSIM_EXP_ROOT`。
- `SAWM_METRIC_CACHE_PATH` 指向 `train_metric_cache_v2_pruned`。原仿真代码通过将此路径中的目录名替换为 `anchors_scores_index_v2` 查找 `.npy` 锚点标签，请保持官方目录命名并修正 metadata CSV 中的绝对路径。
- 仓库已含 `navsim_v2/data/8192.npy`；新缓存使用 `sawm_feature_v1`、`sawm_target_v1` / `sawm_target_v1_sem`，不要直接复用原版 `pad_feature` 缓存。
- 特征包含 `L_t` 文本。NAVSIM 原始输入无自由文本时保留导航 command vector，不猜测四维命令的类别顺序；可在闭环输入的 `instruction` 或 `features['L_t']` 提供真实自然语言导航。
- Stage 2 语义标签为 `<token>.npz`：`sem_attr_labels` 是长度 16 的 `[0,1]` 数组，`semantic_intent` 是整数 `-1/0/1/2/3`。16 属性顺序见 `scripts/sawm/label_semantics.py` 的 `ATTRS`。该脚本用离线 7B 模型生成候选标签，生成文本只发生在离线阶段；上线训练前需人工抽检，不把模型标签当成人工真值。

## 数据集内容、下载状态与预处理

### 当前状态：下载已暂停（2026-12-07，Asia/Shanghai）

按用户要求停止后续下载，核实没有 `prepare_data.py` 下载进程运行。数据落盘于 **`/data/liulk/gaojy/SAWM`**，不在内存盘；本轮已完成文件逻辑大小合计约 **18.18 GiB**。临时压缩包经过 SHA-256 校验和解压后已清除，`/dev/shm/liulk-gaojy-sawm-download` 为空。数据盘最后核查约剩 **52 GiB**，这是共享磁盘的即时值，后续可能变化。

| 已完成内容 | 文件数 | 解压后逻辑大小 | 用途 |
|---|---:|---:|---|
| nuPlan 地图 | 7 | 1.329 GiB | 车道、路口、可行驶区域等地图查询 |
| navtrain 对应训练/验证日志 | 1,192 | 12.266 GiB | 场景状态、标注、轨迹和传感器标定/文件索引 |
| navtest 对应测试日志 | 136 | 0.929 GiB | 独立测试场景的状态与标注 |
| `anchors_scores_index_v2` | 103,288 | 0.141 GiB | 每个场景可用于 MTD 的轨迹锚点索引 |
| `metric_cache_v2` | 12,152 | 3.516 GiB | 测试仿真缓存及 metadata；文件数包含辅助文件，不等于场景数 |

**尚未下载**：训练/测试相机图像、`train_metric_cache_v2_pruned`（官方 tar 为 33,455,616,000 字节）、NAVSIM v2 两阶段评测的额外合成场景/传感器文件；**尚未生成**：SAWM feature/target 缓存、未来特征缓存和经过抽检的语义标签。因此目前不能声称数据已满足完整训练或正式 benchmark。没有启动真实训练。

完整来源、固定仓库 revision、压缩包 SHA-256、输出文件路径与字节数保存在服务器 `manifests/*.json`；摘要见 `reports/dataset-status.json`，过程见 `reports/download-data-foundation.log`。日志仅保留当前代码 `navtrain`/`navtest` 配置引用的 log 文件，未修改这些文件内容。图像尚未下载或缩放。

地图因原下载脚本使用的 S3 区域域名连接重置，实际来自 [pengxiang/nuplan_maps 镜像](https://huggingface.co/datasets/pengxiang/nuplan_maps)，已按该镜像发布的 SHA-256 校验；这不等同于完成与原站文件的独立逐字节比对。后续发现原站 `motional-nuplan.s3.amazonaws.com` 域名可以访问，但暂停后没有再次下载。OpenScene 的标注来自 [OpenDriveLab/OpenScene](https://huggingface.co/datasets/OpenDriveLab/OpenScene)，仿真缓存来自 [LinhanWang/Drive-JEPA](https://huggingface.co/datasets/LinhanWang/Drive-JEPA)。数据许可应遵循原始 nuPlan/OpenScene 条款；OpenScene 仓库声明 CC BY-NC-SA 4.0。

### 标准划分与“精简下载”的含义

OpenScene 将 nuPlan 数据整理为 2 Hz 的日志和独立传感器文件。`trainval`/`test` 是原始数据划分；NAVSIM 用场景过滤器从中定义标准 `navtrain`/`navtest`。当前固定版本配置列出 **103,288 个 navtrain token** 和 **12,146 个 navtest token**。navtrain 内部还由官方 log 列表划分训练与验证；测试集不能用于训练或选择超参数。

[NAVSIM 官方说明](https://github.com/autonomousvision/navsim/blob/main/docs/splits.md)给出的完整 trainval 传感器规模超过 2 TB，标准 navtrain 所需传感器约 445 GB（含历史帧），不含历史约 300 GB。这些是官方全传感器规模，**不是前视 SAWM 的精确空间估算**。精简包去除标准 navtrain 不需要的传感器帧，仍可覆盖标准训练场景；它不是随机抽取少量训练样本。只保留 SAWM 使用的前视相机还能减少落盘量，但也必须验证全部目标 token 的时间覆盖，不能按相机数量简单平分估算。

[Drive-JEPA 论文 §4.1](https://arxiv.org/html/2601.22032v1#S4.SS1)报告在约 103k/12k 的 Navtrain/Navtest 上训练和评测，而非整个 OpenScene trainval。另一个独立阶段是 §3.2 的编码器视频预训练，使用 CoVLA、DrivingDojo、OpenScene 筛选的约 208 小时视频；本项目已下载官方编码器权重，当前没有重做这一预训练。

固定版本的 `download/download_navtrain.sh` 中 metadata 下载被注释，current 循环为 `{2..4}`，history 为 `{1..4}`，单独从空目录执行会漏掉 current 第 1 分片。不能据此推断论文仅用了部分标准训练集。恢复下载时应以官方完整清单和 token/文件覆盖检查为准。SAWM 的事实损失需要未来图像，而 current/history 包不保证包含所有未来观测；未来轨迹坐标标签也不能替代未来图像。

### 完整 SAWM 训练的容量核算（2026-12-07，只读审计）

核查现有全部日志与固定版本场景过滤器后，103,288 个 navtrain token 均找到；其中训练 85,109、验证 18,179。按当前 `cam_f0=True` 和 4 历史 + 10 未来帧的 loader，去重后需要 **264,502 张前视 JPEG**。模型真正使用的时间步对应 226,176 张去重图片，但当前加载器还会读取其余帧，因此不能直接按较小数下载。详细核算见 [dataset-capacity-audit.json](reports/dataset-capacity-audit.json)。审计没有下载图像或恢复下载任务。

**数据本体与训练缓存分开计量，以下 GB/TB 为十进制，GiB 为二进制。**

| 项目 | 已知值或计算值 | 确定性 |
|---|---:|---|
| 训练日志、地图、锚点索引 | 约 14.75 GB | 已落盘文件逻辑大小 |
| 训练 metric cache | 官方 tar 33.456 GB；按约 33.5 GB 预算 | 已核查官方元数据；尚未解压，tar 含封装开销 |
| 必需前视图像，含未来帧 | 264,502 张 | 按现有加载器逐日志去重计数 |
| 每张 JPEG 平均 100 / 150 / 200 / 300 kB 时的图像总量 | 26.45 / 39.68 / 52.90 / 79.35 GB | 假设敏感性计算，**并未测得平均 JPEG 大小** |
| 上述四种 JPEG 假设下的原始训练数据总量 | 约 74.65 / 87.88 / 101.10 / 127.56 GB | 含约 48.20 GB 固定部分，不含预处理缓存 |
| 当前 float32 输入 + 未来图像缓存 | 未压缩 **1,949.50 GB = 1,815.61 GiB** | 由 103,288 × 12 × 3 × 256 × 512 × 4 字节精确计算 |
| 可选未来特征 FP16 缓存 | 仅未来特征未压缩 **541.53 GB = 504.34 GiB** | 尚须输入缓存；不是 541.53 GB 就包含全部数据 |

当前默认 `train.sh` 使用全量 feature/target 缓存。每场景的 12 张张量图像来自 2 张输入及 5 对未来目标，跨场景重复存储；实际 `.gz` 使用 gzip level 1，最终落盘会因图像内容而变小，但没有真实图像缓存测量，不能声称已确认某个压缩率。Stage 1/Stage 2 target 缓存若同时保留还会重复储存未来图像。可选特征转换过程也可能同时存在原 target、NPZ 和重建 target 三份数据，应另算峰值。

**容量规划：**如果精确筛选必需前视帧，原始训练数据可以暂按 **150–200 GB** 预算，包含对上述情景的余量；这不是已验证上限，尚需 JPEG 文件大小核验。沿用当前 float32 图像缓存路线，建议准备约 **3 TB 可用空间**，作为一个训练缓存版本、必需原始数据、分片临时空间和训练输出的保守预算；3 TB 不是数据集固有大小或已经测得的最低需求。该预算不包括同时保留两个完整 stage target 缓存或全部特征转换中间副本，也不覆盖未另行核算的两阶段合成评测数据。

目前 `prepare_data.py` 的 sensors 阶段只筛选 `CAM_F0`，会保留所选分片中无关时刻的前视图。要采用上述“264,502 张”的精简预算，还须先增加 token/时间步级文件筛选；这次容量审计没有修改模型或下载器。未来可用 JPEG 按需读取、共享帧索引或 uint8 缓存降低额外存储，不能直接把未实施的优化当作当前能力。当前数据盘约余 52 GiB，下载继续暂停。

### 数据包含什么，分别用于什么

- **场景日志 `.pkl`**：有时间顺序的帧，包含 token、车辆位姿/速度/加速度、导航 command、道路路径信息、动态目标标注、交通灯信息，以及相机内外参与图像路径。日志本身不包含 JPEG 像素。
- **传感器文件**：OpenScene 提供多相机图像和 LiDAR；当前 SAWM 只读取 `CAM_F0`。每个训练样本需要当前/历史前视图，以及构造未来目标所需的连续前视帧。
- **地图**：nuPlan 地图版本目录及 JSON 索引；压缩包名为 `nuplan-maps-v1.1.zip`，解压根目录及 devkit 环境变量仍为 `nuplan-maps-v1.0`。
- **metric cache / anchor index**：仿真环境状态、参考轨迹、道路与周边车辆等缓存用于计算候选轨迹物理分；锚点索引用于多模态轨迹蒸馏。这些不是直接输入模型的图像特征，也不是所有任意候选轨迹预先生成好的反事实标签。
- **SAWM 派生监督**：专家执行轨迹对应未来观测用于事实预测；32 路候选的碰撞/道路监督由仿真器按当前候选在线计算；语义标签须另外离线生成并抽检。OpenScene 不直接提供本方案定义的 16 属性标签或完整自然语言导航指令。

### 目录与预处理流程

当前真实目录（缺失项用注释标注，不能据此认为已经存在）：

```text
/data/liulk/gaojy/SAWM/
├── maps/
├── navsim_logs/
│   ├── trainval/                  # 1,192 个所需日志
│   └── test/                      # 136 个所需日志
├── Drive-JEPA-cache/
│   ├── anchors_scores_index_v2/
│   └── metric_cache_v2/
├── manifests/                     # 每个压缩包的来源和校验清单
# sensor_blobs/{trainval,test}/     # 待下载前视图像（含所需未来帧）
# Drive-JEPA-cache/train_metric_cache_v2_pruned/  # 待下载
# sawm_cache/ semantic_labels/ future_features/ # 尚未生成
```

后续恢复数据准备时按以下顺序执行；目前只完成下载清单中的基础文件校验，尚未执行后续缓存/训练。

1. **覆盖检查与分组**：以固定仓库的场景过滤 YAML 为准，核对所有 token 的日志、相机文件、metric cache 和 anchor index。用官方 log 级训练/验证划分，不能随机拆分重叠帧造成泄漏。当前 loader 默认加载 4 个历史帧及过滤器指定的未来帧，必须满足实际 loader 的文件读取需求；不仅检查当前一张图。
2. **图像与标定**：`sawm_jepa_features.py::front_image` 将 RGB 图像上下各裁 28 像素，缩放到 512×256，转成 CHW float32 并除以 255；同一裁剪/缩放仿射变换同步作用于相机投影矩阵。编码器内部再进行 ImageNet 均值/标准差归一化。保留原始图像，避免提前缩放后重复裁剪或使用错误内参。
3. **输入与轨迹**：当前及前一帧形成视觉输入，历史自车状态和导航向量形成辅助输入；专家轨迹为未来 4 秒的 8 个 `(x,y,yaw)`，间隔 0.5 秒。无自定义自然语言指令时，`L_t` 保存原始导航向量文本。
4. **未来事实目标**：target builder 在 `[0.5,1,2,3,4]` 秒取前一帧与该帧的图像对，输出 `future_camera_pairs`（单样本 `5×2×3×256×512`）和对应投影矩阵。训练中通过无梯度目标编码器得到监督。未来像素只进入 targets，不进入在线推理 features。
5. **可选冻结特征缓存**：先生成原始 target 缓存，再用 `scripts/sawm/cache_future_features.py` 转为 `5×1024×16×32` 的 FP16 特征及标定。训练时仍用 EMA 投影器计算 BEV 目标，不能缓存会变化的 BEV 潜状态。仅特征未压缩就约 5 MiB/样本，103,288 样本约 504 GiB，实际 NPZ 压缩率需实测；因此缓存并不必然比原始 JPEG 节省空间。
6. **仿真缓存重定位**：修正 `metadata/*.csv` 中原作者的绝对路径为本机路径，保留 `train_metric_cache_v2_pruned` 与 `anchors_scores_index_v2` 的平行目录名称，以满足原评分代码的路径替换逻辑。测试缓存和训练缓存分开；当前仅下载，尚未重定位和验收模拟器。
7. **离线语义标签**：准备 `token,image,instruction` JSONL，运行 `scripts/sawm/label_semantics.py` 离线 7B 教师生成 `<token>.npz`，包含长度 16 的 `sem_attr_labels` 和 `semantic_intent`（`-1/0/1/2/3`）。输出 JSON 的 `reviewed=False` 代表未抽检；标签是伪标签，不是人工真值。当前 7B 教师、标签及人工抽检均未完成。
8. **缓存与验收**：`cache.sh` 生成 `sawm_feature_v1` 和 `sawm_target_v1`；Stage 2 使用 `sawm_target_v1_sem`。先验收一个真实样本的读取、投影、损失与反向传播，再做全量缓存。完成后才运行训练/评测。NAVSIM v2 两阶段基准还需与固定代码版本匹配的合成场景和传感器，普通 navtest 不能自动等同于完整两阶段基准。

数据准备恢复后，可在激活脚本之前设置真实数据路径；这些环境变量只设置路径，不会启动下载：

```bash
export OPENSCENE_DATA_ROOT=/data/liulk/gaojy/SAWM
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
source /home/liulk/gaojy/SAWM/scripts/sawm/activate.sh
# train_metric_cache_v2_pruned 下载并重定位后再设置：
# export SAWM_METRIC_CACHE_PATH="$OPENSCENE_DATA_ROOT/Drive-JEPA-cache/train_metric_cache_v2_pruned"
```

`scripts/sawm/prepare_data.py` 提供分阶段下载、固定 HF revision、断点续传、压缩包 SHA-256 校验、安全路径检查、原文件选择性解压和默认 12 GiB 数据盘余量保护。`foundation` 阶段只准备上表的基础文件；`sensors`/训练 `cache` 阶段尚未运行。脚本不自动运行，也没有设置恢复任务；现按用户要求暂停后续下载。

## 使用

```bash
cd /home/liulk/gaojy/SAWM
source scripts/sawm/activate.sh  # 切到 navsim_v2；不修改 .bashrc
export CUDA_VISIBLE_DEVICES=1  # 运行前自行确认空闲 GPU
export WANDB_MODE=offline
```

生成缓存：设置数据与地图环境变量，`SAWM_CACHE_PATH` 为新目录；运行仓库根目录下 `bash scripts/sawm/cache.sh`。Stage 2 缓存需要额外传入 `+agent.config.enable_vlm=True +agent.config.semantic_label_dir=/path/to/labels`。`cache_only=True` 避免每个缓存 worker 加载大模型。可用 `cache_future_features.py` 生成原始冻结特征，再以 `+agent.config.future_cache_dir=/path` 重新缓存 targets。

训练（从根目录运行）：

```bash
export SAWM_CACHE_PATH=/path/to/sawm_cache
export SAWM_METRIC_CACHE_PATH=/path/to/train_metric_cache_v2_pruned
export SAWM_GPUS=1 SAWM_BATCH_SIZE=1
bash scripts/sawm/train.sh
# Stage 2 先使用 warmstart.py --stage2 将 Stage 1 权重转为完整 Stage 2 初始 checkpoint。
export SAWM_STAGE=2 SAWM_SEMANTIC_LABEL_DIR=/path/to/labels
export SAWM_VLM_PATH=/home/liulk/gaojy/SAWM/weights/Qwen2.5-VL-3B-Instruct
export SAWM_INIT_CHECKPOINT=/path/to/stage2_initial.pt
bash scripts/sawm/train.sh
```

`warmstart.py` 显式列出匹配/缺失的键，评测 checkpoint 使用 strict 加载。Stage 2 权重转换需在 `navsim_v2` 工作目录下运行；可传 `--vlm` 本地 Qwen 路径。未预热的新模块没有现成能力。默认每 GPU batch=1，先测完整数据链路再调整；脚本不会自动占满所有 GPU。

评测：设置 `SAWM_CHECKPOINT` 后运行 `bash scripts/sawm/evaluate.sh`，用 Hydra 参数指定真实 metric cache / 数据路径。运行核心测试：

```bash
cd /home/liulk/gaojy/SAWM
PYTHONPATH=navsim_v2 CUDA_VISIBLE_DEVICES=1 .venv-sawm/bin/python -m pytest tests/sawm -q
PYTHONPATH=navsim_v2 CUDA_VISIBLE_DEVICES=1 .venv-sawm/bin/python scripts/sawm/benchmark_core.py
```

全模型官方权重冒烟测试在 `navsim_v2` 下运行 `../scripts/sawm/smoke_pretrained.py`（加 `--vlm` 验证真实 3B 模型），仅验证可运行和梯度，不计算真实 benchmark。基准脚本的单次耗时含启动/首次 kernel 开销，不可当成稳态推理延迟。
