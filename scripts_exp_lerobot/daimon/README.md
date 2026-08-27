# daimon LeRobot 训练流程

本文档记录 daimon 数据直接使用 LeRobot/raw episode 目录训练 FTP1 的流程，不再转换 zarr。

## 数据约定

默认数据目录：

```bash
/home/iflytek/work/tactile_lerobot/lerobot_dataset
```

也支持把多个 LeRobot 数据集根目录合并成一个训练集。多个数据集要求相机、触觉视频、
`robot.csv` 列名和传感器结构一致；prompt 可以不同，代码会优先从每个数据集自己的
`meta/tasks.jsonl` 或 `meta/tasks.json` 读取。

脚本里推荐用逗号分隔：

```bash
DATA_DIRS=/path/to/data_a,/path/to/data_b
```

直接运行归一化脚本时也可以用显式 list 参数：

```bash
python scripts/daimon_compute_norm_stats.py \
  --data_dirs /path/to/data_a /path/to/data_b
```

每个 episode 目录需要包含：

```text
meta/tasks.jsonl
data/chunk-000/episode_000000.jsonl
videos/chunk-000/observation.images.camera_f/episode_000000.mp4
videos/chunk-000/observation.images.camera_l/episode_000000.mp4
videos/chunk-000/observation.tactile_videos.sensor_left.defm/episode_000000.mp4
videos/chunk-000/observation.tactile_videos.sensor_right.defm/episode_000000.mp4
```

当前实现中：

- 图像按 30Hz 读取。
- `state` 保持为 7 维：`joint_1..joint_6 + gripper`。
- LeRobot 原始 `action` 仍可保存 13 维：上述 7 维加
  `sensor_right_fx/fy/fz + sensor_left_fx/fy/fz`；策略忽略全部力分量，只读取前 7 维。
- `action_joint_rep=relative` 对未来每一步的 joint+gripper 7 维减去当前 7 维 state。
- FTP1 仍保持 120D。joint/gripper 使用原有左臂/手槽位；全部 force 槽位为 0 且 mask 无效。
- `gripper_binary`、`gripper_force_norm`、force 和 torque 分量都不进入 `state/action`。
- 触觉视频为 90Hz，但 dataset 只取每个 30Hz 行的 subframe 0；历史由截至当前位置的连续 6 个 30Hz 样本组成。
- 触觉历史使用 FTP1 tactile tensor 的时间维 `T` 表示，而不是占用多个 `function area` 槽位。
- daimon 是夹爪触觉，不是严格的人手 function-area 语义。这里的 `function area`
  只作为 FTP1 tactile token 网格里的槽位编号使用。
- `sensor_left/defm.mp4` 对应 `left_left_defm`，槽位编号为 `0`。
- `sensor_right/defm.mp4` 对应 `left_right_defm`，槽位编号为 `1`。
- 当前 FTP1 默认有 48 个全局触觉槽位（代码里来自 `2 * 24`），daimon 只占用其中
  2 个槽位；每个槽位内部的 6 帧历史由时间维 `T=6` 表示，时序融合后只向 tactile expert 输出当前帧 token。

## 归一化

先进入你的 conda 环境：

```bash
conda activate ftp
```

服务器快速安装 daimon/FTP1 PyTorch 训练环境：

```bash
conda create -n ftp python=3.11 -y
conda activate ftp
python -m pip install -U pip
python -m pip install -r requirements_daimon_ftp.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
cp -r src/openpi/models_pytorch/transformers_replace/* \
  $CONDA_PREFIX/lib/python3.11/site-packages/transformers/
```

`requirements_daimon_ftp.txt` 是 daimon 训练专用的轻量依赖，不安装 `open3d`、
`viser`、`tensorflow/rlds` 等当前流程不用的重依赖。

训练前先计算 norm stats：

```bash
bash scripts_exp_lerobot/daimon/compute_norm_stats_daimon.sh
```

可选环境变量：

```bash
DATA_DIR=/home/iflytek/work/tactile_lerobot/lerobot_dataset
DATA_DIRS=/path/to/data_a,/path/to/data_b
ASSETS_BASE_DIR=/home/iflytek/work/tactile_lerobot/assets
NORM_BATCH_SIZE=8
NORM_NUM_WORKERS=0
NORM_SAMPLE_RATIO=1.0
PYTHON_BIN=python
```

脚本会使用当前 conda 环境里的 `${PYTHON_BIN:-python}`，并自动设置本仓库源码的
`PYTHONPATH`。因此 daimon 训练流程不需要重新执行 `pip install -e .`，也不会触发
`open3d` 相关依赖解析。
归一化脚本调用的是 daimon 专用入口 `scripts/daimon_compute_norm_stats.py`，不会 import
通用的 `openpi.training.config`，因此不需要额外安装 `etils`。

如果已经执行：

```bash
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

并出现 `error: resolution-too-deep`，原因通常是 pip 在解析 `open3d`、`ipywidgets`、
`jax[cuda12]`、`lerobot` 等全量依赖时搜索空间过深。daimon 训练不需要让 pip 重新解析
这些依赖，推荐改用当前 conda 环境 + `PYTHONPATH`：

```bash
conda activate ftp
bash scripts_exp_lerobot/daimon/compute_norm_stats_daimon.sh
```

如果确实只想把本仓库注册成 editable 包，不安装依赖，用：

```bash
python -m pip install -e . --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple
```

`--no-deps` 很重要，它会跳过依赖解析，只安装当前源码包的 editable 入口。

输出位置：

```text
$ASSETS_BASE_DIR/ftp1/daimon/
```

其中关键文件包括：

```text
share_norm_stats_all_t0_zscore.json
tactile_input_config.json
norm_params_snapshot.json
```

注意：如果改变了 `state/action` 组成、动作 horizon、触觉历史长度、
数据路径或归一化模式，需要重新计算 norm stats。

## 触觉 ViT 训练

daimon 的触觉 defm 是 image tactile，会进入 FTP1 的 tactile tokenizer：

```text
left_left_defm / left_right_defm
  -> TactileDataEncoder(image)
  -> ViTEncoder
  -> SharedImageChunkEncoder
  -> tactile expert branch
```

当前训练脚本使用：

```bash
--model.use_tactile_input
--model.tactile_tokenizer_config.no_load_t3_pretrained_checkpoint
--model.tactile_tokenizer_config.no_frozen_shared_chunk
```

含义：

- `no_load_t3_pretrained_checkpoint`：新传感器 daimon 不加载 T3 预训练权重，从随机初始化开始训练 tactile ViT。
- `no_frozen_shared_chunk`：shared chunk encoder 也参与训练。
- tactile ViT 目前是随 VLA 任务一起端到端训练，不是单独自监督预训练脚本。

## VLA 训练

先完成归一化，然后启动训练：

```bash
bash scripts_exp_lerobot/daimon/train_daimon_ftp1.sh
```

### 路径说明

训练脚本里有三类路径，含义不同：

```text
DATA_DIR / DATA_DIRS
  输入数据路径，指向 LeRobot 数据集根目录。

ASSETS_BASE_DIR
  归一化和触觉配置输出路径。实际使用目录是：
  $ASSETS_BASE_DIR/ftp1/daimon/

CHECKPOINT_BASE_DIR
  训练 checkpoint 输出路径。实际使用目录是：
  $CHECKPOINT_BASE_DIR/ftp1/$EXP_NAME/
```

默认情况下：

```text
DATA_DIR=/home/iflytek/work/tactile_lerobot/lerobot_dataset
ASSETS_BASE_DIR=/home/iflytek/work/tactile_lerobot/assets
CHECKPOINT_BASE_DIR=/home/iflytek/work/tactile_lerobot/checkpoints
EXP_NAME=daimon_ftp1_lerobot
```

所以默认会读写：

```text
归一化文件:
  /home/iflytek/work/tactile_lerobot/assets/ftp1/daimon/

训练输出:
  /home/iflytek/work/tactile_lerobot/checkpoints/ftp1/daimon_ftp1_lerobot/
```

### 基础模型路径

`PYTORCH_WEIGHT_PATH` 是可选的“基础模型 / 预训练 checkpoint”路径，用来初始化当前训练。
它和 `CHECKPOINT_BASE_DIR` 不是同一个东西：

```text
PYTORCH_WEIGHT_PATH
  读已有模型权重，作为本次训练的初始化。

CHECKPOINT_BASE_DIR
  写本次训练产生的新 checkpoint。
```

如果不设置 `PYTORCH_WEIGHT_PATH`，当前 PyTorch 训练会从脚本配置对应的 FTP1 模型结构开始训练，
不会自动从 `config.py` 里的 `gs://openpi-assets/checkpoints/pi05_base/params` 加载权重。
那个 `weight_loader` 主要是原 OpenPI/JAX 训练配置里的字段；Daimon 这条 PyTorch 训练入口实际看的是
`PYTORCH_WEIGHT_PATH`。

常见写法：

```bash
# 从已有 FTP1 checkpoint 初始化
PYTORCH_WEIGHT_PATH=/home/iflytek/work/tactile_lerobot/checkpoints/ftp1/pretrain_run/50000 \
  bash scripts_exp_lerobot/daimon/train_daimon_ftp1.sh

# 或者给到包含多个 step 子目录的实验目录，代码会选最新可用 step
PYTORCH_WEIGHT_PATH=/home/iflytek/work/tactile_lerobot/checkpoints/ftp1/pretrain_run \
  bash scripts_exp_lerobot/daimon/train_daimon_ftp1.sh
```

`PYTORCH_WEIGHT_PATH` 指向的目录通常需要包含 `model.safetensors`，或者包含数字 step 子目录，例如：

```text
/path/to/pretrain_run/
  50000/
    model.safetensors
    model_config.json
    tactile_input_config_file.json
```

如果是继续同一个实验训练，不要用 `PYTORCH_WEIGHT_PATH`，应该用：

```bash
RESUME=true bash scripts_exp_lerobot/daimon/train_daimon_ftp1.sh
```

如果 checkpoint 目录已经存在，但你想从头重跑同名实验，用：

```bash
OVERWRITE=true bash scripts_exp_lerobot/daimon/train_daimon_ftp1.sh
```

常用环境变量：

```bash
DATA_DIR=/home/iflytek/work/tactile_lerobot/lerobot_dataset
DATA_DIRS=/path/to/data_a,/path/to/data_b
CHECKPOINT_BASE_DIR=/home/iflytek/work/tactile_lerobot/checkpoints
ASSETS_BASE_DIR=/home/iflytek/work/tactile_lerobot/assets
EXP_NAME=daimon_ftp1_lerobot
CUDA_VISIBLE_DEVICES=0
NUM_GPUS=1
BATCH_SIZE=8
NUM_TRAIN_STEPS=20000
USE_WANDB=false
PYTORCH_WEIGHT_PATH=/path/to/checkpoint
RESUME=false
OVERWRITE=false
FREEZE_VLM=false
```

训练脚本默认：

- `state_input_mode=adarms`
- `tactile_expert_variant=gemma_small`
- `norm_type=zscore`
- `norm_image_tactile_mode=image_norm`
- `action_joint_rep=relative`
- `pytorch_training_precision=bfloat16`

## VS Code 调试

已提供 `.vscode/launch.json`，包含：

- `Daimon: compute debug norm stats`
- `Daimon: train VLA debug 5 steps`

先运行归一化调试配置，再运行 5-step 训练配置。两者的 assets 和 checkpoint 都写入
`/tmp/ftp1-vscode-debug`，不会覆盖正式训练产物。训练调试使用 `batch_size=1`、`num_workers=0`、
5 个 step，适合断点调试 Dataset、tactile encoder、index condition 和 FTP1 forward。
