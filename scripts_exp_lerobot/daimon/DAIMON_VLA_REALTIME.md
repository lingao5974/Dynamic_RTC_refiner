# Daimon VLA 与实时夹爪脚本索引

所有脚本都从仓库根目录运行。

## VLA（VTLA）

| 用途 | 使用文件 |
| --- | --- |
| 计算训练数据归一化参数 | `scripts_exp_lerobot/daimon/compute_norm_stats_daimon.sh` |
| VLA 训练 | `scripts_exp_lerobot/daimon/train_daimon_ftp1_mix.sh` |
| VLA 继续训练 | 仍使用 `scripts_exp_lerobot/daimon/train_daimon_ftp1_mix.sh`，设置 `RESUME=true` |
| 启动 VLA 推理服务 | `scripts/serve_ftp1_daimon_policy.py` |
| VLA 离线样本测试与画图 | `scripts/plot_daimon_raw_client_inference.py` |

给实时夹爪模块训练基础 VLA 时，请使用 `train_daimon_ftp1_mix.sh`。当前不要直接使用
`train_daimon_ftp1.sh` 或 `train_daimon_ftp1_e2e.sh`，它们的动作表示等配置与实时模块不一致。

## 实时夹爪矫正模块

| 用途 | 使用文件 |
| --- | --- |
| 训练实时夹爪模块 | `scripts_exp_lerobot/daimon/train_daimon_realtime_gripper.sh` |
| 实时夹爪训练的底层 Python 入口 | `scripts/train_ftp1_realtime_gripper.py` |
| 启动 VLA + 实时夹爪推理服务 | `scripts_exp_lerobot/daimon/serve_daimon_realtime_gripper.sh` |
| 实时推理服务的底层 Python 入口 | `scripts/serve_ftp1_daimon_realtime_gripper.py` |
| 实时模块测试 | `src/openpi/models_pytorch/ftp1_realtime_gripper_planner_test.py` |
| 实时推理封装测试 | `src/openpi/policies/ftp1_realtime_gripper_inference_wrapper_test.py` |
| 实时服务测试 | `scripts/serve_ftp1_daimon_realtime_gripper_test.py` |

实时夹爪训练需要先准备一个已经训练完成并测试通过的 VLA 数字 step checkpoint。
当前实时夹爪训练脚本不支持断点续训，新训练请使用新的输出目录。

`train_daimon_realtime_gripper.sh` 已与 `train_daimon_ftp1_mix.sh` 对齐以下输入：
LeRobot 数据目录、224 图像、9 帧原始触觉、`defm/daimon`、`current_subframe=0`、
LeRobot/pyav 视频后端、48/15 动作布局和 relative 动作表示。实时 planner 仍只使用
最近 3 帧已经编码好的触觉 token。启动时会读取 VTLA 的 `train_config.json`，关键输入不一致会直接报错。

## 离线画图

VLA 和实时夹爪都使用同一个文件：`scripts/plot_daimon_raw_client_inference.py`。
它同时支持 `--input_mode lerobot/raw` 和 `--policy_mode vtla/realtime`。

- `--output xxx.png`：保存原有的全关节总图。
- `--gripper_output_dir /path/to/dir`：保存每次 websocket 推理对应的独立夹爪图。
- 未指定 `--gripper_output_dir` 时，默认保存到 `xxx_gripper/`。
- VTLA 图包含 30 Hz 夹爪动作；实时图在同一张图中包含 30 Hz nominal 和 90 Hz corrected。

例如只测试一个 LeRobot chunk：

```bash
python scripts/plot_daimon_raw_client_inference.py \
  --input_mode lerobot \
  --policy_mode auto \
  --data_dir /path/to/lerobot_dataset \
  --sample_index 0 \
  --host 127.0.0.1 \
  --port 8000 \
  --output /tmp/daimon_offline.png
```

实时模式会对一个 chunk 的每个 `action_index` 发起一次请求，因此默认会在
`/tmp/daimon_offline_gripper/` 中为每个请求各保存一张图。

## 推荐顺序

```text
计算归一化参数
  -> 训练或继续训练 VLA
  -> 启动 VLA 服务做离线测试
  -> 训练实时夹爪模块
  -> 测试实时模块
  -> 启动 VLA + 实时夹爪推理服务
```
