# Dynamic RTC Refiner

分段触觉 VLA 训练、RTC 异步动作更新和独立夹爪修复。

![模型结构](assets/diagrams/dynamic_rtc_refiner_zh.png)

## 安装

Linux + NVIDIA GPU，使用 Conda。在仓库根目录执行：

```bash
conda create -n dynamic_rtc python=3.11 pip ffmpeg -c conda-forge -y
conda activate dynamic_rtc
bash install.sh
```

安装脚本包含本地客户端、PyTorch、模型依赖和触觉相关代码，并安装模型需要的 Transformers 扩展。无需单独安装 LeRobot 或额外的触觉仓库。

## 配置数据和权重

```bash
cp .env.train.example .env.train
```

修改 `.env.train` 中的三个路径：

```bash
DATA_DIRS=/path/to/dataset_1,/path/to/dataset_2
PYTORCH_WEIGHT_PATH=/path/to/old_checkpoint/29999
RUN_DIR=/path/to/new_training_run
```

多个数据集用逗号分隔。`PYTORCH_WEIGHT_PATH` 指向初始模型；训练使用新优化器，从 step 0 重新计步。置空则随机初始化。GPU、batch 和训练步数也在该文件中设置。

## 训练 VLA

```bash
bash train_vla.sh
```

脚本自动计算新数据的归一化统计，再训练 **30000 步**。支持增强后的原始 episode 和 LeRobot v3 数据集。每个 chunk 输出 30 步动作；前 6 个去噪步关闭触觉，后 4 步读取左右最近 6 帧触觉。RTC 复用图文缓存和原始 `x(0.4)`，只重跑后 4 步。

最终权重：`$RUN_DIR/vla/dynamic_rtc_refiner/$EXP_NAME/29999/`。

## 训练夹爪修复

VLA 完成后执行：

```bash
bash train_gripper.sh
```

脚本默认读取同一实验的新 VLA 最终权重，训练 **100 轮**；如需指定其他 VLA 权重，在 `.env.train` 设置 `VTLA_CHECKPOINT_DIR`。

夹爪使用 LeRobot v3 的原生 90 Hz 子帧数据，冻结 VLM 图文特征，拼接左右触觉特征，经 `2304 → 256 → 64 → 1` 预测相邻帧夹爪位移。每个训练 batch 的快接触闭合与双侧接触样本各占一半。

权重保存到 `$RUN_DIR/gripper/`：`best.pt` 用于推理，`last.pt` 用于续训。模型输出完整单步位移，推理接口已还原训练缩放，单位与原始记录一致。

## 推理

```bash
python scripts/serve_policy.py \
  --checkpoint_dir /path/to/new_checkpoint/29999 \
  --device cuda:0 --port 8000 --gripper-repair
```

仓库另保留 30 Hz 毫米残差接口，输出相对基础计划的额外修正，与上述 90 Hz `best.pt` 的语义不同。其训练入口为 `scripts/train_daimon_gripper_repair.py`，执行入口为 `scripts/execute_daimon_tactile_rtc.py`，需要配对修正日志、毫米标定和现场驱动适配器。该接口按当前计划接触信号介入，在 RTC 交接时一次性对齐未执行后缀。

离线评估入口：`scripts/eval_daimon_tactile_rtc.py` 和 `scripts/eval_gripper.py`。详细参数查看 `--help`，实现与维护约定见 `.claude/skills/`。

源码基于 [OpenPI](https://github.com/Physical-Intelligence/openpi)。许可证及模型使用条件见 `LICENSE`、`LICENSE_GEMMA.txt`。
