# Daimon Tactile RTC v17：0.4以下接入触觉

每个chunk首次生成时，`1→0.4` 仅使用视觉、prompt和初始state，`0.4→0` 接入触觉。
默认10步Euler采样：前6步不编码／访问触觉；在后4步开始前编码一次触觉并缓存其K/V。
后续触觉更新继续复用原始 `x_0.4`，只运行后4步，RTC已承诺前缀保持不变。

训练仍是单次forward、一次flow time采样和原来的后缀loss。全局 `t>0.4` 的样本不使用触觉，
`t<=0.4` 的样本使用触觉；RTC前缀token的 `t=0` 不会提前开启触觉。混合batch只为后半段
样本执行触觉编码器与触觉专家的投影／MLP，视觉和动作分支各执行一次。

## 用现有v16权重开启新实验

以下使用已有的v16第100000步模型权重初始化，重新建立v17训练状态：

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy

RESUME=false \
EXP_NAME=daimon_tactile_rtc_late_touch_v17 \
PYTORCH_WEIGHT_PATH=/workspace/mnt/lingao/code/checkpoints/ftp/ftp1/daimon_tactile_rtc_contact_v16/100000 \
LOG_INTERVAL=500 \
VAL_INTERVAL=50000 \
USE_EPISODE_BATCH_SAMPLER=false \
bash scripts_exp_lerobot/daimon/train_daimon_tactile_rtc.sh
```

首次启动前可在同一条命令中增加 `DRY_RUN=true`，只打印命令、不启动训练。
不设置 `PYTORCH_WEIGHT_PATH` 时，脚本沿用原先的默认初始化权重路径。

## 继续v17实验

待v17生成完整检查点后，用相同配置续训；不要同时设置初始化权重路径：

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy

env -u PYTORCH_WEIGHT_PATH \
RESUME=true EXP_NAME=daimon_tactile_rtc_late_touch_v17 \
bash scripts_exp_lerobot/daimon/train_daimon_tactile_rtc.sh
```

v16的训练语义是全程使用触觉，v17更换了注意力时段，不能把v16优化器状态直接当作v17续训。
模型参数形状及动作布局不变，可以像第一条命令那样复用v16权重。检查点缺少
`tactile_rtc_late_fusion` 字段时按旧语义读取；新训练入口明确启用该字段并保存进模型配置。

## 配置和效率

- 单机 8 卡，全局 batch size 为 192，每卡 24 个样本。
- batch 内跨 episode 随机混采，每个样本独立采样 index；允许偶然来自同一 episode。
- 每 500 步打印日志，每 50000 步验证，训练结束额外验证一次。
- 数据目录：`/workspace/mnt/lingao/sl_tactile/test_chip`，触觉使用 `defm_change.mp4`。
- 触觉历史 6 帧，动作 chunk 长度 30，RTC 延迟 3 步。
- 连续 state/action 使用均值和标准差归一化；接触标签不归一化。
- 复用现有 v16 归一化，无需重新计算。
- 视频默认 `DAIMON_VIDEO_BACKEND=opencv`：每个样本仅随机读取两张RGB及左右各6张触觉，
  保留原来的帧索引、重复帧补齐、缩放和RGB转换。episode缓存只保存元数据。
- 检查点目录：`/workspace/mnt/lingao/code/checkpoints/ftp/ftp1/daimon_tactile_rtc_late_touch_v17`。
- attention默认SDPA；梯度检查点默认开启。可通过 `GRADIENT_CHECKPOINTING_ENABLE=false`
  关闭重算，按实际显存余量选择；代码会遵守该配置。
- 不增加独立噪声修复网络、缓存配对采集或teacher前向。这里保持普通flow-matching训练路径，
  不声称解决了两段概率路径的全部分布匹配问题；精度与GPU吞吐需实际训练和回放验证。

双节点入口 `train_daimon_ftp1_mix_2node_16gpu.sh` 同样默认开启分段触觉，实验名为
`daimon_tactile_rtc_late_touch_v17_2node`。两节点必须使用一致的新代码及配置。

启动脚本会自动激活 `/workspace/mnt/lingao/conda/envs/ftp_policy` 环境。

## 数据加载提速与重启命令

2026-11-16的日志中，step 1～500平均每步等待数据13.77秒、计算4.10秒，约77%的时间在等数据。
原来的 `episode_cache` 在随机混采2961个训练episode时，缓存未命中会完整解码四路视频，
每个worker只缓存4个episode，容易反复解码。现默认按帧读取，并把视频解码及worker的
OpenCV线程数限制为1，避免8卡×8个worker各自创建线程池。

在本机3个真实episode上，包含CSV读取和样本组装的单样本平均耗时由3.18秒降到0.088秒；
两路RGB、触觉、state/action、RTC前缀及loss权重逐值一致，50项数据及采样测试通过。
该结果是CPU样本读取对照，未测8卡完整训练吞吐；重启后查看step 0之后的 `data_s/compute_s`。
保持 `NUM_WORKERS=8` 和跨episode随机混采，无需增大视频缓存、改batch或重算归一化。

修改代码不会自动更新已经启动的worker，需要重新启动训练进程。若已有完整v17检查点：

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy

env -u PYTORCH_WEIGHT_PATH \
RESUME=true EXP_NAME=daimon_tactile_rtc_late_touch_v17 \
DAIMON_VIDEO_BACKEND=opencv NUM_WORKERS=8 \
LOG_INTERVAL=50 SAVE_INTERVAL=1000 \
bash scripts_exp_lerobot/daimon/train_daimon_tactile_rtc.sh
```

没有完整检查点时，不能使用 `RESUME=true`，也不能恢复尚未保存的训练步数。
下面使用新实验名、沿用旧作业启动命令中的默认初始化权重，从头建立训练状态：

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy

env -u PYTORCH_WEIGHT_PATH \
RESUME=false EXP_NAME=daimon_tactile_rtc_late_touch_v17_io \
DAIMON_VIDEO_BACKEND=opencv NUM_WORKERS=8 \
LOG_INTERVAL=50 SAVE_INTERVAL=1000 \
bash scripts_exp_lerobot/daimon/train_daimon_tactile_rtc.sh
```

需要其他初始化模型时，设置 `PYTORCH_WEIGHT_PATH`，如前文的v16第100000步权重。
这里临时每50步打印、每1000步保存，便于观察提速效果并尽早生成检查点；训练入口原默认
保存间隔20000步，在原17.87秒/步的速度下首个检查点需要约99小时。
可在上述命令中加 `DRY_RUN=true` 先检查参数。显式设置
`DAIMON_VIDEO_BACKEND=episode_cache` 可回到整段解码方式。
