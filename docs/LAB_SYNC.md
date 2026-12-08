# 与云端一致的实验室数据

云端源：`/hy-tmp/sawm-data`。实验室目标：`/data/liulk/gaojy/SAWM`（数据盘现有个人目录）。工程与数据分开；旧工程保留为带日期的备份，避免覆盖原环境、权重及本地文件。

## 内容与预处理

- `maps/`：nuPlan 地图。
- `navsim_logs/{trainval,test}/`：OpenScene/NAVSIM 场景日志，包含轨迹、自车状态、标注及相机标定信息。
- `sensor_blobs/<log>/CAM_F0/`：前视 JPEG；覆盖官方全量 split，每场景保留加载器所需全部 14 帧。训练加载器动态裁剪/缩放、同步更新相机矩阵，未来 0.5/1/2/3/4 秒图像用于事实动力学监督。
- `Drive-JEPA-cache/anchors_scores_index_v2/`：多模态蒸馏的锚点索引。
- `Drive-JEPA-cache/train_metric_cache_v2_pruned/` 与 `metric_cache_v2/`：训练及测试的仿真缓存。反事实安全标签由模型当前候选轨迹在线仿真得到。
- `indexes/`：固定官方场景 token、前视图像列表与划分；`manifests/`：下载来源及覆盖校验记录。

navtrain 共 103,288 场景（train 85,109、val 18,179），264,502 张前视图，103,288 个 metric cache；navtest 共 12,146 场景、30,635 张前视图、12,146 个 metric cache。云端已提取集合约 107 GiB；传输复用已有文件，无须下载全部多相机/LiDAR 压缩包。预训练模型另计，不属于数据集。

这里的“全量”指官方 split 全量场景的所需模态，不是整个 OpenScene 所有模态。数据不含我们定义的结构化语义教师标签；后续由 7B VLM 离线生成、抽检，3B VLM 在线提取语义。

## 固定来源

OpenDriveLab/OpenScene `a76f840b65e972bc45e56c2adced897498e9a026`；LinhanWang/Drive-JEPA `65e0d7284f69bf29d1a4864affcfd84ca4e97a2e`；地图 pengxiang/nuplan_maps `002be96898c1dbf689a2ea2a3890dfd8ba54d301`。前视镜像 WeiXiCZ/navsim-trainval-full-front `a08a0aa345c0f0d0f12693c4bae8e2ad0d15d6cc`，缺失部分由官方 OpenScene 分片补齐。实验室以云端清单为基准，复用同一版本的镜像和训练缓存归档。归档通过云端清单记录的 SHA-256 校验，镜像覆盖的前视图逐张对比云端 SHA-256。其他必需图像、地图、日志、缓存与索引从云端传输。实验室生成的就绪清单与云端比对场景数、图像数、图像字节数、缓存数及索引 SHA-256。

## 传输后必须执行

```bash
cd /home/liulk/gaojy/SAWM
.venv-sawm/bin/python scripts/sawm/audit_cloud_data.py --data-root /data/liulk/gaojy/SAWM --split navtrain
.venv-sawm/bin/python scripts/sawm/audit_cloud_data.py --data-root /data/liulk/gaojy/SAWM --split navtest
```

审计会将 metric cache CSV 的云端绝对路径重建为实验室路径，保留原元数据，并检查每个场景的监督与图像文件。只有两份 ready 清单均 `complete: true` 才算数据就绪。复制自云端的旧 ready 清单本身不能证明本机下载完成。

训练时设置 `SAWM_DATA_ROOT=/data/liulk/gaojy/SAWM`，并为 `SAWM_RUN_DIR` 指定新的日志目录；此迁移不自动开启训练。
