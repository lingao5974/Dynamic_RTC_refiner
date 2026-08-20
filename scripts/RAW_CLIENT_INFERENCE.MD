# Daimon Raw Data Client Inference

这个说明用于直接从原始 Daimon episode 数据读取一条样本，通过 `openpi-client`
和 FTP1 policy server 通信，然后画出
`joint_1~joint_6 + gripper` 的真实 action 与模型推理轨迹。

## 1. 启动推理服务

先启动 websocket policy server：

```bash
python scripts/serve_ftp1_daimon_policy.py \
  --checkpoint_dir /b3-mix07/sppro/permanent/lingao/checkpoints/ftp/ftp1/daimon_ftp1_lerobot/9000 \
  --host 0.0.0.0 \
  --port 8000 \
  --domain_name daimon \
  --device cuda:7
```

`--checkpoint_dir` 可以传某个 step checkpoint，也可以传实验 checkpoint 父目录。
服务端会优先从 checkpoint 的 `train_config.json` 读取 `action_joint_rep`、
`current_subframe` 和 FTP1 layout；如果命令行显式值与 checkpoint 不一致，会拒绝启动。
`domain_name` 使用训练样本域 `daimon`，不要填写 normalization 的 `repo_id`。

如果 tactile config 没有自动找到，可以显式传：

```bash
--tactile_input_config_file /path/to/tactile_input_config.json
```

## 2. 调用客户端并画图

另开一个终端，运行：

```bash
python scripts/plot_daimon_raw_client_inference.py \
  --data_dir /home/iflytek/work/tactile_lerobot/lerobot_dataset \
  --host 127.0.0.1 \
  --port 8000 \
  --output daimon_raw_client_inference.png
```

指定某条 episode 和采样点：

```bash
python scripts/plot_daimon_raw_client_inference.py \
  --data_dir /train21/sppro/permanent/yuanzhang10/sl_tactile/0604_抓葡萄_SL01_648 \
  --episode episode_20260604_172251 \
  --sample_index 30 \
  --host 127.0.0.1 \
  --port 8000 \
  --output daimon_raw_client_inference.png
```

输出图片会包含 13 条曲线：

```text
joint_1
joint_2
joint_3
joint_4
joint_5
joint_6
gripper
sensor_right_fx
sensor_right_fy
sensor_right_fz
sensor_left_fx
sensor_left_fy
sensor_left_fz
```

每个子图里：

```text
raw  = LeRobot parquet 里的真实未来 action（raw 模式才读取 robot_gripper_binary.csv）
pred = policy server 返回的推理轨迹
```

## 3. Prompt 怎么传

LeRobot 模式默认读取数据集自己的 task prompt；只有需要覆盖时才传 `--prompt`：

```bash
python scripts/plot_daimon_raw_client_inference.py \
  --data_dir /home/iflytek/work/tactile_lerobot/lerobot_dataset \
  --episode file-000 \
  --sample_index 30 \
  --prompt "pick up the object." \
  --host 127.0.0.1 \
  --port 8000
```

raw 模式如果不传，默认是：

```text
tactile robot episode.
```

脚本会自动保证 prompt 以英文句号 `.` 结尾。

服务端会把 `action_joint_rep`、`current_subframe`、FTP1 layout 和 action layout
版本放进 metadata。客户端默认使用这些值；如果命令行显式参数与 checkpoint 或
服务端 metadata 不一致，会直接报错，避免用错误语义画出看似正常的结果。

## 4. Defm 是几帧

默认是 9 帧。

客户端参数：

```bash
--tactile_history_frames 9
```

它会分别从：

```text
tactile_videos/sensor_left/defm.mp4
tactile_videos/sensor_right/defm.mp4
```

取当前触觉帧之前到当前帧的 9 帧历史窗口。送给模型的 shape 是：

```text
left_left_defm:  (9, 1, 224, 224, 3)
left_right_defm: (9, 1, 224, 224, 3)
```

其中：

```text
9   = 触觉历史帧数
1   = 每侧一个 tactile token / area
224 = 图像高宽
3   = RGB
```

如果你训练时改过触觉历史长度，推理时也要保持一致，例如：

```bash
--tactile_history_frames 6
```

## 5. 当前 action 还原方式

训练脚本里当前是：

```bash
--action_joint_rep=relative
```

所以客户端画图时按下面方式还原：

```text
joint_1~joint_6: pred_delta + 当前 state
gripper:         pred_delta + 当前 state
```

state 和 action 都只使用 `joint_1~joint_6 + gripper`。默认 FTP1 120 维布局中
所有 supplementary force 槽位保持为 0，且 action mask 无效。
默认 `--tactile_index_mode direct` 直接使用 30/90 Hz 的 1:3 对齐关系，不读取
`sync_index.csv`。只有显式选择 `--tactile_index_mode sync` 才依赖同步文件。
