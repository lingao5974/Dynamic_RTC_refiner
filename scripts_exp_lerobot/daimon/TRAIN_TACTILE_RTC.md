# test_chip 训练命令

## 训练 FTP1 v17 主模型（30000 步）

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy-dyna-rtc
unset DATA_DIRS
export DATA_DIR=/workspace/mnt/lingao/data/sl_tactile/sl_tactile/test_chip
export ASSETS_BASE_DIR="$PWD/assets_test_chip_v17"
export CHECKPOINT_BASE_DIR=/workspace/mnt/lingao/checkpoints/vtla_fs/from_code/ftp

NUM_TRAIN_STEPS=30000 \
EXP_NAME=daimon_tactile_rtc_v17_chip_hold_30k \
PYTORCH_WEIGHT_PATH="$CHECKPOINT_BASE_DIR/ftp1/daimon_tactile_rtc_late_touch_v17/80000" \
RTC_HOLD_GRIPPER_PREFIX=true RESUME=false \
bash scripts_exp_lerobot/daimon/train_daimon_tactile_rtc.sh
```

## 训练独立夹爪修复模块

```bash
cd /workspace/mnt/lingao/model_code/ftp1-policy-dyna-rtc
DATA_DIRS=/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/test_chip \
bash scripts_exp_lerobot/daimon/train_v17_gripper_fs.sh
```

此命令直接使用相邻 `ftp1-policy-fs` 仓库的原生 90 Hz 训练器、模型和采样器。默认冻结本次主模型完成 30,000 步后的权重 `daimon_tactile_rtc_v17_chip_hold_30k/29999`。默认 8 卡、全局 batch 320、100 轮。启动时会打印输出目录，其中 `best.pt` 按两个阶段的平均验证 MAE 选择，`last.pt` 用于续训。可用 `VTLA_CHECKPOINT_DIR`、`OUTPUT_DIR`、`FTP1_FS_ROOT` 分别指定冻结的 VLM、训练输出及参考仓库位置。

## 数据和输出

**主模型。** 指定的 `/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/test_chip` 是 LeRobot v3 归档。v17 RTC 加载器读取对应的原始 episode 目录，即命令中的 `DATA_DIR`。其中 2,991 个 episode 均含 `robot_change.csv` 和 `sync_index.csv`。本机已有归一化统计。在新机器上首次生成统计时，执行主模型代码块中的 `cd`、`unset` 和 `export` 各行，再运行 `bash scripts_exp_lerobot/daimon/compute_norm_stats_daimon.sh`。

主模型从 v17 第 80,000 步权重初始化，默认单机 8 卡、全局 batch size 192，再训练 30,000 个优化步。`RTC_HOLD_GRIPPER_PREFIX=true` 使 RTC 尚待执行的承诺前缀沿用启动时的夹爪参考值。权重写入 `$CHECKPOINT_BASE_DIR/ftp1/daimon_tactile_rtc_v17_chip_hold_30k/<步数>/`。

**夹爪修复模块（FS）。** 从 LeRobot 每行的三个真实子帧还原 90 Hz 序列。以各 chunk 起点冻结 VLM 的末层有效 token 均值和当前左右单帧触觉为输入，训练标签为 `1000 × (action_gripper[n+1] − action_gripper[n])`，仅在同一 episode 内求差。推理用 `predict_delta` 或 `predict_images` 返回已除以 1000 的原始位置单位增量。该缩放因子用于训练数值尺度，物理单位换算仍依赖标定。

| FS 训练设置 | 规则 |
| --- | --- |
| 接触建立 | 下一次双侧接触前 0.3 秒（27 个原生帧）内，当前尚未双侧接触且位移增量小于 −1e−8，可包含单侧先接触。 |
| 双侧接触 | 当前左右接触标记都为 1，默认要求连续 1 帧。保留正、负和零位移。候选中剔除左右触觉同时全黑且位移为零的步。 |
| 采样与划分 | 每个训练 batch 两阶段各 50%，按整个 episode 留出 2% 验证，seed 42。未来接触时刻只用于离线选样。 |
| 架构 | 左右共享 ViT，patch 16、12 头、3 层编码和 9 层 trunk、CLS 池化。左右各 768 维，冻结 VLM 特征投影至 768 维，三路拼接后使用 `2304 → 256 → 64 → 1` 回归头。 |
| 优化 | Smooth L1（β=0.1）、AdamW（学习率和权重衰减均为 1e−4）、余弦学习率、梯度裁剪 1.0。 |

**执行接口。** FS 权重的输出是一个 90 Hz 周期内的完整位移，FS 的在线调用以实测位置加该位移得到目标。本仓库下文的 30 Hz RTC 执行器使用另一种权重，输出定义为相对基础计划的额外毫米修正。将 FS 权重直接传给这个残差执行器会被格式检查拒绝。

## v17 分段去噪

完整的中文结构图和按执行帧展开的交接算例见 [FTP1 v17 如何用触觉更新动作、修正夹爪](V17_ARCHITECTURE_ZH.md)。

每个chunk首次生成时，`1→0.4` 仅使用视觉、prompt和初始state，`0.4→0` 接入触觉。
默认10步Euler采样：前6步不编码／访问触觉；在后4步开始前编码一次触觉并缓存其K/V。
后续触觉更新继续复用原始 `x_0.4`，只运行后4步，RTC已承诺前缀保持不变。

训练仍是单次forward、一次flow time采样和原来的后缀loss。全局 `t>0.4` 的样本不使用触觉，
`t<=0.4` 的样本使用触觉；RTC前缀token的 `t=0` 不会提前开启触觉。混合batch只为后半段
样本执行触觉编码器与触觉专家的投影／MLP，视觉和动作分支各执行一次。

## v17 异步执行与独立夹爪修复

![共享 DiT 的两段去噪、30 Hz RTC 夹爪残差执行与 90 Hz FS 夹爪训练](../../assets/diagrams/ftp1_v17_dit_rtc_fs_vector_zh.svg)

### 从数据到驱动的夹爪坐标

| 环节 | 第 k 步夹爪通道的含义 |
| --- | --- |
| 原始记录 | `robot_change.csv.gripper` 为连续位置值。数据集按 `sample_index` 对齐，90 Hz 每三行取第 0 行组成 30 Hz 控制时间轴。state 和动作位置轨迹都来自该列。 |
| 主模型训练 | `raw_actions[k, :7] -= raw_state` 得到相对同一起点的累计量。默认 120 维布局中，关节占 57–62，夹爪占 92，接触占 118、119（均为零基）。v17 的 state 和动作连续通道使用 z-score。 |
| 服务返回 | `actions[:, 92]` 是反归一化后的累计量，单位沿用 CSV。`joint_gripper_actions[:, 6]` 已加回起始 state，可直接作为原始坐标中的绝对目标。两种输出使用同一份计划。 |
| 执行端 | 六个关节取已解码的 `joint_gripper_actions[:, :6]`。夹爪单独取 `actions[:, gripper_slot]`，乘标定比例后在毫米下对齐，再加回起点实测宽度一次。后续 RTC 输入在执行端换回 CSV 相对单位，服务的 `normalize_action_for_rtc` 负责转换回模型空间。 |

Daimon 采用数值减小为闭合、增大为张开；参考仓库的接触阶段分类也按负的位置变化识别收紧。
原始 CSV 表头和 checkpoint 归一化文件都没有声明该列的长度单位。样本中可见 `0.100000000`，
仅凭该值不能确定毫米比例。部署前用同一装置的两点标定计算
`mm_per_raw_unit = (width2_mm - width1_mm) / (raw2 - raw1)`。这里支持正斜率的线性位置标定，
起点的绝对零位由同一观测中的 `g0_mm` 给出。确认原始列以米计时比例为 1000，以毫米计时为 1。
驱动原生寄存器的方向和非线性换算由现场适配器处理。

### 启动服务与执行端

在本仓库根目录和 FTP1 Python 环境中运行。服务与执行端可以分机；执行端加载独立修复头。
下例使用本机已有的 v17 第 80000 步权重。不开 `--gripper-repair` 就走原有服务协议。

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENPI_DATA_HOME=/workspace/mnt/lingao/checkpoints/pretrained/openpi
V17=/workspace/mnt/lingao/checkpoints/vtla_fs/from_code/ftp/ftp1/daimon_tactile_rtc_late_touch_v17/80000
python scripts/serve_ftp1_daimon_policy.py \
  --checkpoint_dir "$V17" --device cuda:0 --port 8000 --gripper-repair
```

执行端也设置上述 `PYTHONPATH`。将 `DAIMON_ADAPTER` 设为现场 Python 驱动工厂的
`模块:函数`，`REPAIR_PT` 设为原 30 Hz 配对残差头的权重，`MM_PER_RAW_UNIT` 设为标定比例。

```bash
python scripts/execute_daimon_tactile_rtc.py \
  --host "${POLICY_HOST:-127.0.0.1}" --port 8000 \
  --adapter "${DAIMON_ADAPTER:?设置驱动工厂}" \
  --repair-checkpoint "${REPAIR_PT:?设置修复头权重}" \
  --mm-per-raw-unit "${MM_PER_RAW_UNIT:?设置实测标定比例}" \
  --device cpu --rtc-every 10 --chunks 1
```

冷启动和每次 RTC 都返回 `contact_probabilities` 与 `contact_states`，形状为 `(30, 2)`，列顺序为左、右。
服务端以预测分数 `>= 0.5` 判定该侧接触。执行端按当前计划的第 `k` 行判断：
默认 `--repair-contact any` 在任一侧有接触时运行夹爪 MLP；`--repair-contact both` 要求两侧同时接触，
与参考仓库的推理规则一致。两侧均无接触时，本步额外增量为零，上一步已经生效的累计修正保留至下次交接。
RTC 交接同时切换动作和接触序列。若回复在 MLP 计算期间到达，当前步按新计划的接触状态决定是否采用该增量。
这里使用的是主模型预测的接触信号。MLP 的输入仍是 chunk 起点 VLM 特征及本步下发前的左右触觉。

**驱动接入。** 本仓库的 Daimon 服务边界是 WebSocket。原来的 `plot_daimon_raw_client_inference.py`
和 `eval_daimon_tactile_rtc.py` 是记录回放入口。厂商下发 SDK、实测宽度回读和限速配置由现场提供。
`--adapter` 工厂返回上下文管理器，进入后提供下面三个方法。
`ControlFrame` 与 `DispatchAck` 均从 `openpi_client.daimon_rtc_execution` 导入。

| 方法 | 现场驱动需要提供的值 |
| --- | --- |
| `start_chunk()` | 返回 `(request, g0_mm)`。同一次采样读取原始单位的 6 关节 + 夹爪 state 和物理开度。请求含 `state`、`prompt`、`images`、`tactiles`。两路 RGB 键为 `camera_front_rgb_0`、`camera_left_rgb_0`。 |
| `observe(plan_id, k)` | 在 30 Hz 驱动控制节拍返回 `ControlFrame(plan_id, completed, width_mm, feedback_ns, left_ns, right_ns, tactiles)`。`completed=k` 来自驱动已执行步计数，宽度对应上一步执行之后；首次为 0。不要预排后续命令。每侧上报最新的 6 帧 30 Hz 历史，按旧到新排列，键为 `left_left_defm`、`left_right_defm`，各为 `uint8 RGB (6, 1, 224, 224, 3)` 的 `defm_change`。chunk 起点历史不足时按训练规则向前重复最早帧。 |
| `dispatch(plan_id, k, joints, target_mm, *, base_mm)` | 对同一份开度、速度限幅状态，分别求基础目标和修正目标的可达宽度。基础目标只做无副作用的试算；将六个绝对关节目标及修正目标下发一次。返回 `DispatchAck(实际接受的目标宽度_mm, 同步限幅后的基础宽度_mm, 下发时刻_ns)`。实测位置在下一个 `observe` 回读。驱动按 `(plan_id, k)` 区分命令，回执不明确时停止并核对控制游标。 |

全部时间戳使用执行机的同一 `time.monotonic_ns()` 时基；设备时钟需在适配器同步。
`left_ns/right_ns` 是左右最新帧的实际采集时间。传入的缓冲区在当前控制步内应保持一致。
执行线程独占下发和步计数。每个 chunk 最多一个在途 RTC 请求，后台线程只持有请求快照。
末步之后丢弃该 chunk 未用的迟到结果；同一 WebSocket 在前一请求结束后才开始下一 chunk。

### 一次交接的计算

1. 冷启动缓存图文 K/V、起点状态、原始 `x(0.4)`；开启修复时，同一次 VLM 前向对末层有效 token 做均值池化，返回 `gripper_vlm`。前 6 步的起始时间是 1.0 到 0.5。0.4、0.3、0.2、0.1 这 4 步由同一 DiT 增读触觉 K/V。
2. 协议 `index` 是已执行步数，也是下一未发步的零基索引。`index=10, delay=3` 时冻结 Python 切片 `[:13]`。夹爪在 `[10:13]` 填上 `[9]` 的实测相对参考值，六个关节仍用旧计划。服务返回的 `actions` 保留实际采用的前缀。后台从原始分界噪声重跑后四步，执行线程同时逐步读取最新左右触觉、计算单步增量并下发。
3. 交接时读取最后已执行帧 `a` 的实测宽度。对每个未下发帧 `k`，基础目标为 `width_mm[a] + (d_rtc[k] - d_rtc[a])`。两项 `d_rtc` 都取本次返回计划中对应帧的值，并已换成毫米。这样一次对齐整个后缀，随后从零累计新的触觉修正。[第 10～15 帧的逐帧算例](V17_ARCHITECTURE_ZH.md#交接时怎样接上实测宽度)
4. 每次下发使用 `base = g0_mm + aligned[k]`、`correction = touch_since_anchor + delta_touch[k]`、`target = base + correction`。驱动限幅后，用实际接受宽度减去同状态限幅后的基础宽度，再限制在此次申请修正的符号和幅值内。两者同时卡在同一边界时保留零修正。单纯基础轨迹触及限幅时，累计量不会凭空增加。下一次交接用新实测点重新对齐。

| 数值验收（mm） | 结果 |
| --- | --- |
| 起点 20，第 13 帧参考 19、实测 14 | `offset = (14−20)−(−1) = −5` |
| 第 14、15 帧相对预测 −2、−3 | 对齐后 −7、−8；加回起点为 **13、12** |
| 第 14、15 帧新增修正 −0.2、0 | 未限幅目标 **12.8、11.8** |
| 第 13、14 帧参考相同，新修正为 0 | 首个目标 **14** |
| 第 16 帧才执行完并交接 | 从第 17 帧下发，锚点随实际游标移动 |

### 原 30 Hz RTC 残差头的配对数据

修复头复用 `ftp1-policy-fs` 的设计：最新左右触觉经过共享 ViT 和 CLS 池化，按固定左右顺序与投影后的当前 chunk VLM 特征拼接，再经 MLP 输出一个标量。此处独立权重的语义为 **每控制步额外增加的毫米数**，使用独立 checkpoint 格式。参考仓库的 `next_pos_minus_current_pos` 权重训练目标不同。

检查的 v17 原始 episode 有位置、接触和同步帧号，缺少**同一下发前状态的专家期望单步增量与对应基础计划单步增量**。简单的位置差、接触标签或限幅后的执行误差均不能直接充当额外修正标签。收集配对数据时记录 episode、chunk/计划版本、控制步、当时生效的基础计划、专家目标与各路采集/下发时刻。在同一前序状态、同一控制时间间隔和同一物理方向计算两者增量，标签为 `expert_step_mm - base_step_mm`。已累计的触觉修正不能重复算入本步标签。按 episode 划分训练与验证集，训练目录仅放训练集。

保留的 `scripts/train_daimon_gripper_repair.py` 接受每个 chunk 一份 NPZ，包含以下字段。所有时间为同一单调时基的有符号整数纳秒。N 为该 chunk 中存在有效配对的步数。

| 字段 | 形状与来源 |
| --- | --- |
| `vlm`、`vlm_ns` | `(D,)` 和标量。采用与部署一致的冻结 v17 权重，在真实 chunk 起点获得的 `gripper_vlm` 及其可用时刻。80000 步权重的 D=2048。 |
| `tactile_rgb`、`left_ns`、`right_ns` | `(N,2,224,224,3)` 的 uint8 左、右最新 RGB 帧，及各自 `(N,)` 采集时间。 |
| `step`、`dispatch_ns` | `(N,)`，分别为严格递增的零基 chunk 步号和对应下发时间。输入特征的时间须早于或等于下发时间。 |
| `expert_step_mm`、`base_step_mm` | 两个 `(N,)` 单步增量。仅用于监督，模型输入只取 VLM 和两侧触觉。 |

主模型沿用现有 v17 权重即可运行。需要重新训练时，可按本文开头的流程分别生成主模型 checkpoint 和修复头权重。[test_chip 训练命令](#test_chip-训练命令)

### 修改文件索引

| 路径 | 改动 |
| --- | --- |
| `scripts_exp_lerobot/daimon/train_v17_gripper_fs.sh` | 以指定的 LeRobot 数据和 v17 冻结权重启动 FS 原版 90 Hz 训练器 |
| `src/openpi/models_pytorch/ftp1_pytorch.py`、`src/openpi/policies/ftp1_inference_wrapper.py` | 冷启动可选缓存 VLM 末层池化值，复用 v17 分段采样和反归一化 |
| `src/openpi/policies/daimon_tactile_rtc_policy.py`、`scripts/serve_ftp1_daimon_policy.py` | 服务开关、能力元数据、夹爪前缀占位及原样返回 |
| `src/openpi/models_pytorch/daimon_gripper_repair.py`、`scripts/train_daimon_gripper_repair.py` | 原 30 Hz 毫米残差头、因果配对数据读取和训练 |
| `packages/openpi-client/src/openpi_client/daimon_rtc_execution.py`、`scripts/execute_daimon_tactile_rtc.py` | 异步请求、控制游标、毫米制交接、限幅回执和驱动适配入口 |
| `src/openpi/dataset_daimon_tactile_rtc.py`、`src/openpi/training/config.py` | 主模型训练时可选持平未知夹爪前缀 |
| 本目录 `train_daimon_ftp1_mix.sh`、`train_daimon_ftp1_mix_2node_16gpu.sh`、`launch_daimon_ftp1_mix_2node_16gpu.sh` | 单机、双机训练透传前缀开关 |
| `scripts/test_daimon_gripper_repair.py`、`src/openpi/dataset_daimon_tactile_rtc_test.py`、`src/openpi/models_pytorch/ftp1_tactile_rtc_integration_test.py` | 回归测试覆盖执行端、训练占位、模型缓存及默认行为 |
| 本文件、`.claude/skills/daimon-realtime-gripper/SKILL.md`、`assets/diagrams/ftp1_v17_async_gripper_zh.png` | 部署说明、项目知识索引和中文原理图 |

### 离线验证

```bash
python -m pytest --strict-markers -m "not manual"
```

执行端回归用两个独立线程和可控返回时刻，检查真实切换游标、夹爪与关节前缀、连续交接、双向限幅和表中毫米数值。
部署兼容性另用 v17/80000 权重验证：原分支与当前分支分别启动默认 WebSocket 服务，
固定相同输入和随机种子，冷启动及 RTC 返回的动作、绝对关节与夹爪目标、接触概率及状态逐元素相等。
开启修复时，使用 `episode_20260917_092824` 的真实观测和仅用于测试的零输出头，经执行入口完成 30 个离线下发步及两次异步交接。
真实机械限速、反馈延迟、控制周期和训练后修复效果仍需在现场验证。

<details>
<summary>历史训练命令与性能记录（v16 和早期 v17）</summary>

## 历史实验：用现有v16权重开启新实验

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

</details>
