# 实验室 Stage 1 优化与验收（2026-12-09）

## 监督契约

原基线提交 `a988876babb01c769918b8f216972d16f31ad879`。粗轨迹与精修轨迹各 32 条，仍分别模拟各自的 PDM 参考轨迹；没有把粗轨迹标签用于精修候选，也没有减少候选、抽稀监督或调整损失权重。保留粗/精 MTD、最终评分 BCE、L_fact、碰撞几何/有效性/ego-area 反事实损失及 Stage 2 原有语义损失接口。Stage 1 仍使用 AdamW，不测试 Muon。

同场景共用一次 LZMA metric cache 和锚点文件读取。精修候选保留完整评分，省去其未使用的碰撞几何提取；粗候选保留 `_reset → ego_area → no_at_fault_collision → TTC`，跳过训练未使用的标量合规/舒适/进度评分。每条候选的全部所需监督继续计算，结果按原 batch 顺序返回。CPU 提交仍先于 GPU 未来目标编码；同步与原始评分路径都可开关对照。

## DataLoader

原随机采样在每 worker 仅缓存 4 个整日志，跨日志时重复反序列化整个 pickle。新增逐帧二进制索引，按 offset 连续读取当前场景的 14 帧，再调用同一个 Scene、特征和 target builder。索引记录源文件大小、mtime_ns、SHA-256，读取时拒绝过期 size/mtime；原数据变更后必须重建索引。

实验室共构建 1,328 个日志（trainval 和 test），约 16 GiB；仅复制原始帧元数据，没有缓存可训练投影器的潜状态。图像仍从原 JPEG 读取，保持裁剪、resize、归一化、标定与 split。OpenCV 实测默认 96 线程/进程，改成 DataLoader worker 内 1 线程；保留 Lightning 的按 rank 随机种子初始化。最终实验室配置：每 rank 4 个 loader workers、prefetch_factor=2、persistent_workers、pin_memory，以及 8 个仿真进程。不会占用 GPU 0–3。

```bash
cd /home/liulk/gaojy/SAWM
.venv-sawm/bin/python scripts/sawm/build_frame_cache.py \
  --source /data/liulk/gaojy/SAWM/navsim_logs \
  --output /data/liulk/gaojy/SAWM-frame-cache
```

## 验收证据与性能边界

- `tests/sawm`：16 项通过，包含新/旧评分 × 同步/重叠四种组合的损失等价、32 候选、梯度和 EMA 检查。
- 从官方训练索引分散选取 8 个真实场景，每场景各 32 条粗/精候选，覆盖非零碰撞/TTC/越界。与 Git 基线的原始评分函数逐元素精确比较：最终评分、粗轨迹几何、valid、ego-area、锚点索引全部一致。原读取与索引读取、默认/单线程 OpenCV 输出的所有输入/目标张量也逐元素一致。
- GPU 4、5，2×3090，BF16，每卡 batch 32、全局 64，从同一 Stage 1 权重开始；每次性能短测使用新 AdamW，2 步热身、6 步计时（384 场景），不写生产权重。正式续训会恢复原优化器状态。
- 原基线：8.576 秒/步、7.463 场景/秒；优化后：6.975 秒/步、9.176 场景/秒，吞吐约 +23.0%，步耗时约 -18.7%。CPU 等待由每 rank 约 1.68–2.09 秒降到 0.52–0.55 秒。优化后数据等待含传输约 0.099 秒。PyTorch 峰值分配 19,976 MiB/卡（约 19.51 GiB）。
- 上述是短时、已预热实测，不含验证/检查点 IO；同步计时本身也有开销，不能直接承诺整轮相同比例提速。原基线数据等待已很低，不能用它证明冷读改善倍数；8 个单样本读取对照平均 1.20→0.24 秒仅作为定位证据，顺序读取和缓存会影响该值。共享服务器负载也会波动。
- 首步两卡 loss 与基线相同，之后各训练均为有限 loss/梯度。BF16/CUDA 可微采样的多步轨迹并非 bitwise 可复现；数学等价证据来自相同标签/输入和相同预测/RNG 的损失对照，不能把多步 loss 曲线相近当作逐元素等价。
- 一次早期短测在达到 max_steps 后，因仍在预取的 DataLoader worker 在 teardown 时 abort 而退出异常；8 个训练步本身完成。基准改为有限 `DistributedSampler`，保持原前 8 批顺序并自然耗尽，最终双卡测试正常退出。正式训练仍保留完整官方数据集。

缓存预热后再次复测原始路径：8.335 秒/步、7.678 场景/秒；相对此次复测，优化吞吐提高 19.5%。

原始指标、全部真实标签验证记录见 [lab-optimization-results.json](lab-optimization-results.json)。完整服务器基准目录 `/data/liulk/gaojy/SAWM-runs/performance-20261209/`；逐 rank 计时和 loss 见对应 `rank*-timings.jsonl`。环境与 CPU 回归日志位于 `/home/liulk/gaojy/sawm-opt-20261209/`。

## 正式续训和日志

从原实验室 Stage 1 的 `stage1-gpu45-20261209-041506/checkpoints/startup.ckpt`（global_step=10，epoch=0）恢复模型、EMA 和 AdamW 状态。`--epochs 5` 表示总计 5 轮，未把基准训练权重带入生产。每卡 batch 32、全局 64、lr=1e-4/1e-5、EMA=0.992016 保持不变。索引仍为 85,109 train / 18,179 val；原 drop_last 规则未改。普通 Lightning 中途恢复不保存迭代器/完整 RNG，未承诺逐 batch 无重放或 bitwise 续训。

```bash
run=/data/liulk/gaojy/SAWM-runs/stage1-gpu45-optimized-20261209
mkdir -p "$run"
nohup bash scripts/sawm/lab_train.sh "$run" \
  --frame-cache /data/liulk/gaojy/SAWM-frame-cache \
  --resume /data/liulk/gaojy/SAWM-runs/stage1-gpu45-20261209-041506/checkpoints/startup.ckpt \
  > "$run/launcher.log" 2>&1 < /dev/null &
```

已有 `train.pid` 时脚本拒绝重复启动；运行时先检查物理 GPU 4、5 空闲，再用 UUID 映射。`resume-state.json` 记录恢复步数、优化器状态数/步数及学习率。`gpu.csv` 每 5 秒只采样 GPU 4、5；`resource-summary.json` 记录显存/利用率采样峰值、分配 GPU hours 与按利用率积分的近似 busy GPU hours。`rank*-training.jsonl` 保存 loss 分量、梯度及 PyTorch 显存峰值。`epoch-times.jsonl` 每轮结束记录训练/验证/总时间；恢复轮只统计本次进程的剩余耗时。检查点每 100 步、验证指标变优时及训练结束时保存，运行正常后可退出对话，让日志脚本自行持续记录。
