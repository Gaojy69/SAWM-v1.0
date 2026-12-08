# 恒源云双 RTX 3090 部署记录（2026-12-08）

代码：`/hy-tmp/SAWM-v1.0`；数据：`/hy-tmp/sawm-data`；任务日志：`/hy-tmp/sawm-runs`。
原始开发文档保存在 `docs/SAWM-development-original.md`。环境独立安装于 `.venv-sawm`，不依赖实验室服务器的 `.pth` 或其他项目。

## 环境与数据范围

Python 3.10.22、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、Transformers 4.51.3、PEFT 0.15.2、Lightning 2.2.1、NumPy 1.26.4、MMCV 1.7.2；nuPlan v1.2 固定提交 `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`。系统 Python 3.11 不作替换。`cloud_setup.sh` 与 `cloud_dependencies.sh` 记录安装步骤，实际完整依赖清单在服务器 `sawm-runs/setup/requirements-resolved.txt`。

当前实现的正式训练范围为 NAVSIM v2 的官方 navtrain：85,109 个训练场景、18,179 个验证场景，按官方 log 划分，共 103,288 个 token。只读取 CAM_F0；完整加载 4 个历史/当前帧及 10 个未来帧需要 264,502 张去重 JPEG。navtest 有 12,146 个场景，本加载配置对应 30,635 张去重前视 JPEG。WOD-E2E、Bench2Drive/CARLA 及 NAVSIM 两阶段合成评测场景不属于本次 Stage 1 训练输入，不能用普通 navtest 冒称完成这些 benchmark。

## 本次数据获取路线

训练日志、地图、MTD 锚点和训练/测试仿真缓存保持此前记录的来源。原始全相机训练分片共需传输约 1.242 TB；为减少传输，已先核验 [WeiXiCZ/navsim-trainval-full-front](https://huggingface.co/datasets/WeiXiCZ/navsim-trainval-full-front) 的前视 JPEG 重打包镜像，固定 revision `a08a0aa345c0f0d0f12693c4bae8e2ad0d15d6cc`。它不是 OpenDriveLab 官方发布仓库。

该镜像覆盖 248,775 张必需图像；缺失的 15,727 张来自 58 个日志，使用官方 OpenScene 分片 `83,135,158,180,192,193,194,195,196,197,198,199` 补齐。补充分片压缩总量为 77,664,863,173 字节。不会减少训练 token，也不使用镜像中的日志、地图或预处理代码替换官方元信息。

镜像各压缩分卷同时比对发布的 SHA256SUMS 和 HF LFS 哈希。首分卷审计中 200 张与已下载官方数据重合的 JPEG 的 SHA-256 完全一致；完整提取中，18,737 张与已下载官方文件重合的 JPEG 的 SHA-256 全部一致；比对不一致会失败。此交叉核验不等于已独立逐张取得全部官方 JPEG 的哈希。镜像覆盖审计、交叉比对及官方补充记录全部保留在 manifests 中；最终仍逐文件检查全部 264,502 张图像的覆盖。

官方 OpenScene 数据 revision 为 `a76f840b65e972bc45e56c2adced897498e9a026`。navtest 图像仍从官方测试分片取得。恢复组合流程使用 `scripts/sawm/cloud_combined_data.sh`；`cloud_sensors.sh` 为此前全相机分片路线，不应与组合流程同时运行。

## 读取与预处理

`build_cloud_index.py` 从固定版本场景过滤 YAML 和官方日志生成 token/log/start 索引；检查所有配置 token 均存在。`streaming_dataset.py` 每个 worker 只缓存少量日志，在读取样本时解码原始 JPEG，保留原 feature/target builder 的处理，不生成约 1.95 TB 的浮点图像缓存。

前视 RGB 图像上下各裁剪 28 像素，缩放为 512×256 并除以 255；相机内参随裁剪/缩放同步变换。输入为前后两帧和 4 帧 ego 状态；事实监督使用未来 0.5、1、2、3、4 秒的双帧图像及其标定。未来观测只进入 targets，通过冻结 V-JEPA 和 EMA 投影器在 `no_grad` 下编码，不泄漏到当前输入。

仿真缓存按原始 token 对齐，并将作者机器的绝对路径重定位到本机。`train_metric_cache_v2_pruned` 与 `anchors_scores_index_v2` 保持平行目录；前者提供模拟器状态/道路等信息，后者提供 MTD 锚点索引。训练中的粗轨迹反事实监督与精修轨迹打分分别仿真，不互换监督目标。

原始数据来源和每次下载的 revision、SHA-256、文件清单保存在 `sawm-data/manifests/`。正式训练入口要求 `manifests/training_ready.json` 中完整性审计成功，不会静默跳过缺失图像、仿真缓存或锚点。

最终覆盖审计：训练/验证 103,288 个场景、264,502 张图像（53,830,270,977 字节）、103,288 份仿真缓存和锚点；独立测试 12,146 个场景、30,635 张图像（6,114,373,648 字节）、12,146 份仿真缓存。两个审计的缺失项均为 0。可分别运行 `audit_cloud_data.py --data-root /hy-tmp/sawm-data --split navtrain` 和 `--split navtest` 复查。

## 训练与记录

先进行 Stage 1 物理预对齐，VLM 关闭；保留 MTD、精修轨迹、事实动力学和反事实安全损失。Stage 2 需要 Stage 1 权重及离线生成、抽检的语义标签；仅下载 3B/7B 权重不意味着已得到语义标签或完成语义训练。

双卡入口：

```bash
cd /hy-tmp/SAWM-v1.0
nohup setsid bash scripts/sawm/cloud_train.sh > /hy-tmp/sawm-runs/launcher.log 2>&1 < /dev/null &
```

首轮 Stage 1 任务于北京时间 2026-12-08 06:20 启动，使用两张 RTX 3090、BF16、每卡 batch 16 和梯度累积 1，于 12:00 完成一个 epoch。新版入口默认每卡 batch 32、每卡 6 个仿真进程并启用 CPU/GPU 重叠。首轮检查见 [STAGE1_REVIEW.md](STAGE1_REVIEW.md)，新版设置与验证范围见 [PERFORMANCE.md](PERFORMANCE.md)。

正式训练路径默认为 `/hy-tmp/sawm-runs/stage1-full`。`--debug` 明确表示小规模真实数据集成调试，调试数据和产物与正式实验分开；不将调试结果报告为完整实验。恢复训练时设置一个新的 `SAWM_RUN_DIR` 并使用 `--resume /path/to/checkpoint.ckpt`，恢复优化器和训练进度；`--init-checkpoint` 仅用于模型初始化。`--epochs` 是训练总轮数，完成首轮后继续第二轮需设为 2。入口保留 `drop_last=True`，每卡每轮丢弃最后不足一个 batch 的尾批，完整场景索引未缩减。

- `train.log`：进程输出、异常与训练健康状态。
- `metrics/0/metrics.csv`：各项损失、学习率和验证指标。
- `rank0-training.jsonl`、`rank1-training.jsonl`：各 rank 的梯度范数、步数、PyTorch 已分配/保留显存及真实分配峰值。
- `gpu.csv`：每 5 秒采样每张卡的显存、GPU/显存利用率、温度和功率。
- `resource-summary.json`：累计运行时间、每卡采样峰值/平均利用率、GPU hours。
- `checkpoints/`：第 10 个优化器 step 保存 `startup.ckpt`；此后每 100 步保存最近检查点，保留最佳验证检查点和最终检查点。
- `run-config.json`、`command.json`、`source-index.json`、`train.pid`、`monitor.pid`：可复现实验参数、完整场景索引和进程信息。

`allocated_gpu_hours` 定义为可见 GPU 数×任务墙钟小时，包含启动及验证；`busy_gpu_hours` 为采样利用率积分，仅为近似有效忙碌时间，不能替代云平台账单。利用率峰值是 5 秒采样峰值，不是硬件连续测量的绝对峰值。PyTorch 分配峰值另由每个训练 rank 记录。记录器随训练结束自行退出，不依赖对话持续监控。

## 已排查的问题

- Git TLS 中断：改用相同 nuPlan 提交的官方 codeload 源码包。
- Hugging Face 直连不可用：通过镜像访问并核验发布哈希；不跳过哈希校验。
- 官方归档路径含 `sensor_blobs/trainval/`，日志路径没有 split 前缀：明确映射，未命中或缺帧时失败。
- NAVSIM 在导入时读取地图根目录：训练入口先设环境变量，再导入 NAVSIM。
- 梯度累积下 EMA 更新频率：改为仅在优化器 global step 前进时更新，已有回归测试。
- 多样本验证评分误差：修复 B 与 B×1 广播成 B×B 的交叉场景比较，已有回归测试。
- 云容器重启会结束进程：已下载数据和断点仍保留；`nohup/setsid` 能抵抗 SSH 断开，不能跨容器重启自动恢复。

运行状态、数据容量和启动检查快照保存在 `reports/cloud-20261208/`；持续变化的训练指标仍以 `/hy-tmp/sawm-runs/stage1-full/` 为准。本文件不声称已经完成模型收敛或 benchmark。
