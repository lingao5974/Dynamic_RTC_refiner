# Dynamic RTC Refiner

分段触觉 VLA 训练、RTC 异步动作更新和独立夹爪修复。仓库包含模型、数据加载、训练、权重加载以及 WebSocket 服务与执行接口。

VLA 每个 chunk 输出 30 个动作。前 6 个 Euler 步使用起点图像、文本和机器人状态，后 4 步加入左右最近 6 帧触觉。同一 chunk 的 RTC 更新复用图文缓存和原始 `x(0.4)`，刷新触觉后重算后 4 步。

![VLA、触觉、RTC 和夹爪修复](assets/diagrams/dynamic_rtc_refiner_zh.png)

## 安装

使用 Linux、Python 3.11 或 3.12。以下命令在仓库根目录执行。

```bash
python -m pip install uv
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --dev
uv run --locked python scripts/install_transformers.py
```

`uv sync` 同时安装本仓库和本地 `openpi-client`。模型使用 PyTorch 2.7.1、TorchVision 0.22.1 和 Transformers 4.53.2。最后一条命令将仓库随附的 Gemma、PaliGemma、SigLIP 实现安装到当前 Python 环境，用于动作专家和触觉专家。首次使用 PaliGemma tokenizer 时会下载到 `~/.cache/openpi`，也可以用 `OPENPI_DATA_HOME` 指定已有缓存。

## 训练 VLA

VLA 的 RTC 入口支持增强后的原始 episode 和 LeRobot v3 数据集根目录。原始轨迹包含 `robot_change.csv`、`sync_index.csv`、两路相机视频和左右 `defm_change.mp4`。LeRobot v3 按 episode 元数据读取 Parquet 和共享视频的起始偏移，使用每行第 0 个 90 Hz 子帧作为 30 Hz 状态、动作与触觉。先计算与训练数据对应的归一化统计。

```bash
DATA_DIR=/path/to/dataset \
ASSETS_BASE_DIR=/path/to/norm_assets \
bash scripts/compute_norm_stats.sh
```

新建实验训练 30,000 步，默认不加载已有任务权重。

```bash
DATA_DIR=/path/to/dataset \
ASSETS_BASE_DIR=/path/to/norm_assets \
CHECKPOINT_BASE_DIR=/path/to/checkpoints \
EXP_NAME=dynamic_rtc_refiner_30k NUM_TRAIN_STEPS=30000 \
bash scripts/train_vla.sh
```

默认使用 8 张 GPU、全局 batch 192 和 bfloat16。可通过 `CUDA_VISIBLE_DEVICES`、`BATCH_SIZE` 调整设备和批量。设置 `PYTHON_BIN` 可以选择当前已安装的 Python 环境；使用 uv 环境时可先执行 `source .venv/bin/activate`。多数据集使用逗号分隔的 `DATA_DIRS`。

默认所有参数重新初始化。若保留通用预训练图文骨干，设置 `VLM_PRETRAINED_PATH=/path/to/base_checkpoint`，只加载 VLM，动作专家和触觉部分仍重新初始化。该选项不能与任务 checkpoint 或续训同时使用。

归一化和训练使用相同的数据目录及参数。模型保存目录采用零基训练步编号，完成 30,000 步对应 `29999`。训练时按去噪时间启用触觉，`t > 0.4` 关闭，`t <= 0.4` 开启。

## 训练夹爪修复

夹爪训练读取 LeRobot v3 数据集，按原始 90 Hz 子帧生成相邻位置差标签。冻结 VLA 的图文特征，左右触觉共享 ViT，三路各 768 维，拼接后由 `2304 → 256 → 64 → 1` 回归头预测夹爪单步位移。

```bash
DATA_DIR=/path/to/lerobot_dataset \
VTLA_CHECKPOINT_DIR=/path/to/vla_checkpoint/29999 \
OUTPUT_DIR=/path/to/gripper_run \
GPUS_PER_NODE=1 CUDA_VISIBLE_DEVICES=0 BATCH_SIZE=32 \
bash scripts/train_gripper.sh
```

单机多卡可设置 `GPUS_PER_NODE=8`、`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 和 `BATCH_SIZE=320`。默认训练 100 轮，每个训练 batch 的快接触与双侧接触样本各占一半，按 episode 留出验证集。输出 `best.pt` 用于推理，`last.pt` 用于续训。

标签为 `1000 × (g[n+1] − g[n])`，预测接口会除以 1000，返回 CSV 原始位置单位下的完整单步位移。该缩放因子用于训练数值尺度。训练器、采样器和模型均在当前仓库中。

## 推理与执行

```bash
uv run python scripts/serve_policy.py \
  --checkpoint_dir /path/to/vla_checkpoint/29999 \
  --device cuda:0 --port 8000 --gripper-repair
```

服务缓存每个 chunk 的图文 K/V 和 `x(0.4)`，返回动作、左右接触预测及供夹爪模块读取的 VLM 特征。夹爪动作槽为 92，反归一化后表示相对 chunk 起点的累计位置变化；`joint_gripper_actions[:, 6]` 已加回起点状态。

仓库还保留 30 Hz 毫米残差接口，用于相对基础计划的额外修正。其训练入口为 `scripts/train_daimon_gripper_repair.py`，部署入口为 `scripts/execute_daimon_tactile_rtc.py`，需要现场驱动适配器、毫米标定和配对专家修正日志。上面的 90 Hz `best.pt` 与该接口的 `repair.pt` 输出语义不同，加载器会校验格式。30 Hz 执行器在 RTC 交接时根据实际游标和实测夹爪位置，一次性对齐全部未执行后缀，并从零累计交接后的新修正。

离线动作回放使用 `scripts/eval_daimon_tactile_rtc.py`，夹爪离线评估使用 `scripts/eval_gripper.py`。各入口可通过 `--help` 查看参数。

## 目录

```text
src/openpi/models_pytorch/     VLA、触觉编码器、夹爪模型
src/openpi/training/           VLA 训练、配置、DDP、checkpoint 与验证
src/openpi/policies/           checkpoint 加载、归一化与 RTC 缓存
src/openpi/dataset_*.py        原始轨迹和 LeRobot 数据加载
scripts/                      训练、归一化、服务与离线评估入口
packages/openpi-client/        WebSocket 客户端和执行适配接口
```

实现与维护约定见 `.claude/skills/`。许可证与模型使用条件见 `LICENSE`、`LICENSE_GEMMA.txt`，源码基于 [OpenPI](https://github.com/Physical-Intelligence/openpi)。
