# Dynamic RTC Refiner

**简体中文** · [English](./README_EN.md)

分段触觉 VLA 训练、RTC 异步动作更新和独立夹爪修复。

## 模型权重、数据集与采集工具

| 资源 | 仓库 | 用途 |
| --- | --- | --- |
| 模型权重 | [lingao1/Dynamic_RTC_Refiner](https://modelscope.cn/models/lingao1/Dynamic_RTC_Refiner) | 下载 `base/` 目录，用检查点 `100000` 初始化微调 |
| 视触觉数据集 | [lingao1/iflytek_piper_daimon_tactile](https://modelscope.cn/datasets/lingao1/iflytek_piper_daimon_tactile) | 获取操作示范、批次索引和抓薯片样例 |
| 遥操作与数据采集 | [lingao5974/sl_tactile_teleop](https://github.com/lingao5974/sl_tactile_teleop) | 遥操作机械臂并采集视触觉示范 |
| 数据打包程序 | [lingao5974/tactile_lerobot](https://github.com/lingao5974/tactile_lerobot) | 将采集的数据打包为 LeRobot 格式 |

主权重位于 `base/model.safetensors`，两个触觉编码器位于 `base/hpt_tokenizer/`。微调时请保留 `base/` 下的全部 5 个文件，并将 `train_vla.sh` 的 `INITIAL_CHECKPOINT` 设为本地 `base/` 目录。首次微调设置 `RESUME=false`，用目标数据重新计算归一化统计。

如需自行采集和打包数据，可分别克隆以下两个仓库。

```bash
git clone https://github.com/lingao5974/sl_tactile_teleop.git
git clone https://github.com/lingao5974/tactile_lerobot.git
```

## 安装

Linux + NVIDIA GPU，使用 Conda。在仓库根目录执行：

```bash
conda create -n dynamic_rtc python=3.11 pip ffmpeg -c conda-forge -y
conda activate dynamic_rtc
bash install.sh
```

安装脚本包含本地客户端、PyTorch、模型依赖和触觉相关代码，并安装模型需要的 Transformers 扩展。无需单独安装 LeRobot 或额外的触觉仓库。

## 修改参数

直接修改根目录三个脚本顶部的 **配置区**，下方执行区无需修改：

| 脚本 | 配置内容 |
| --- | --- |
| [compute_norm_stats.sh](compute_norm_stats.sh) | 数据目录、输出目录、归一化 batch、验证集比例 |
| [train_vla.sh](train_vla.sh) | 数据目录、初始权重、实验名、GPU、batch、总步数、保存间隔 |
| [train_gripper.sh](train_gripper.sh) | 数据目录、VLA 检查点、夹爪输出目录、GPU、batch、总轮数 |

四份数据已逐行写入 `DATASET_DIRS`。归一化和 VLA 的数据列表、`RUN_DIR`、`VAL_RATIO` 必须一致。VLA 的 `INITIAL_CHECKPOINT` 指向初始模型；新实验使用新优化器，从 step 0 重新计步，置空则随机初始化。

## 归一化、VLA 和夹爪训练

依次执行三个入口：

```bash
bash compute_norm_stats.sh  # 只计算这四份数据的归一化
bash train_vla.sh           # VLA：8 卡，全局 batch 224，100000 步
bash train_gripper.sh       # VLA 完成后训练夹爪：全局 batch 320，100 轮
```

当前 `GPU_IDS="0,1,2,3,4,5,6,7"`，VLA 每卡 28 个样本，224 是所有卡合计的 batch。数据支持增强后的原始 episode 和 LeRobot v3。换数据时新建 `RUN_DIR` / `EXP_NAME`，重新计算归一化；VLA 启动和续训都不会自动重算归一化。

每个 chunk 输出 30 步动作；前 6 个去噪步关闭触觉，后 4 步读取左右最近 6 帧触觉。RTC 复用图文缓存和原始 `x(0.4)`，只重跑后 4 步。

最终 VLA 权重：`$RUN_DIR/vla/dynamic_rtc_refiner/$EXP_NAME/99999/`。训练从 0 计步，共 100000 次更新。

VLA 日志默认直接写入文件。启动时会显示日志路径和 `tail -f` 命令，在另一个终端执行该命令查看进度；训练不会等待终端读取日志。

## 中断后继续训练

保持脚本配置区的数据、实验名、输出路径、batch 和归一化不变：

```bash
bash train_vla.sh --resume
bash train_gripper.sh --resume
```

按需执行要恢复的那一条。VLA 自动选择最近的完整 checkpoint，恢复权重、优化器，从已保存步骤的下一步训练，达到**总计 100000 步**后结束。默认每 1000 步保存一次。`--resume` 会忽略配置中的初始权重路径，不会重新初始化。夹爪从 `$RUN_DIR/gripper/last.pt` 恢复模型、优化器、调度器和进度，训练到总计 100 轮。尚未产生完整 checkpoint 的实验不能续训。

当前脚本保留历史实验输出路径。输出父目录中的 `b184`、实验名中的 `b240` 是历史名称，实际 batch 由 `train_vla.sh` 的 `BATCH_SIZE` 决定；续训时应核对该值与原实验一致。

## 夹爪修复模型

夹爪脚本默认读取同一实验的新 VLA 最终权重；如需指定其他 VLA 权重，修改 `train_gripper.sh` 配置区的 `VLA_STEP` 或 `VTLA_CHECKPOINT_DIR`。

夹爪使用 LeRobot v3 的原生 90 Hz 子帧数据，冻结 VLM 图文特征，拼接左右触觉特征，经 `2304 → 256 → 64 → 1` 预测相邻帧夹爪位移。每个训练 batch 的快接触闭合与双侧接触样本各占一半。

权重保存到 `$RUN_DIR/gripper/`：`best.pt` 用于推理，`last.pt` 用于续训。模型输出完整单步位移，推理接口已还原训练缩放，单位与原始记录一致。

## 推理

```bash
python scripts/serve_policy.py \
  --checkpoint_dir /path/to/new_checkpoint/99999 \
  --device cuda:0 --port 8000 --gripper-repair
```

仓库另保留 30 Hz 毫米残差接口，输出相对基础计划的额外修正，与上述 90 Hz `best.pt` 的语义不同。其训练入口为 `scripts/train_daimon_gripper_repair.py`，执行入口为 `scripts/execute_daimon_tactile_rtc.py`，需要配对修正日志、毫米标定和现场驱动适配器。该接口按当前计划接触信号介入，在 RTC 交接时一次性对齐未执行后缀。

离线评估入口：`scripts/eval_daimon_tactile_rtc.py` 和 `scripts/eval_gripper.py`。详细参数查看 `--help`，实现与维护约定见 `.claude/skills/`。

源码基于 [OpenPI](https://github.com/Physical-Intelligence/openpi)。许可证及模型使用条件见 `LICENSE`、`LICENSE_GEMMA.txt`。
