---
name: daimon-realtime-gripper
description: Maintain the native 90 Hz VLM tactile gripper model and the separate 30 Hz RTC execution residual contract.
---

# 独立夹爪模型与 RTC 执行

安装、训练和服务命令见根目录 [README](../../../README.md)。夹爪代码已包含在当前仓库中，不调用相邻 FS 仓库。

## 原生 90 Hz 模型

对外训练入口：`bash train_gripper.sh`，参数直接写在该文件顶部配置区。DATASET_DIRS 逐行列出与 VLA 相同的数据，RUN_DIR / EXP_NAME 选择 VLA 实验，VLA_STEP / VTLA_CHECKPOINT_DIR 选择基础模型，OUTPUT_DIR / CACHE_DIR 配置夹爪输出和缓存。内部调用 `scripts/train_gripper.sh` → `scripts/train_gripper.py`。离线评估：`scripts/eval_gripper.py`。模型：`src/openpi/models_pytorch/tactile_gripper_delta.py`。

VLA 默认总计 100000 步，因此夹爪默认读取索引 99999 的完整 checkpoint。夹爪默认 8 卡、全局 batch 320、100 轮。`bash train_gripper.sh --resume` 或配置区 RESUME=true 要求原输出目录存在 last.pt，恢复模型、优化器、调度器、混合精度 scaler、每 rank RNG 和已完成轮数，目标为 EPOCHS 的总轮数。修改数据或基础 VLA 权重应新建夹爪实验和缓存，不能冒充原实验续训。

- 与原 FS 实现保持相同架构、标签、采样和训练方法。冻结当前 chunk 起点 RGB+文本的 VLM 最后层有效 token 均值；投影为 768 维。左右当前触觉共享 ViT 编码器，各输出 768 维，保留左右次序。三路拼接经过 `2304 → 256 → 64 → 1`。
- 数据入口 `dataset_vlm_tactile_gripper.py` 读取 LeRobot v3 的 Parquet、episode 元数据与原始 90 Hz 子帧视频。只取快接触且正在闭合，以及左右同时接触的相邻子帧。每个训练 batch 两种阶段各半，按 episode 留出验证集；DDP 在每个 rank 保持阶段平衡。
- 标签为 `1000 * (action.gripper[n+1] - action.gripper[n])`，推理除以 1000，返回 CSV 原始位置单位下的**完整单步位移**。训练输入仅使用 n 帧已获得的信息。双侧接触仍使用真实相邻变化，不强行标零。
- `FrozenVLMExtractor` 只加载 VLM 权重，不构造动作/触觉专家。图文上下文按 chunk 缓存；缺失缓存才重新提取。`make_paligemma_config` 由完整 VLA 与提取器共用。
- 每个新 chunk 调用 `set_vlm_features()`，每个原生控制步读取最新左右触觉，`predict_images()` 输出位移后加到最新实测位置。加载 `best.pt` 必须读取 checkpoint 自身的尺度、采样率和输入契约。
- `OPENPI_PATH_LAYOUT` 可选，用于迁移旧数据和缓存位置；新训练无须设置。默认缓存为仓库 `.cache/gripper`。

## 30 Hz 额外残差接口

这是另一种监督和 checkpoint 契约，不能将上述 `best.pt` 当作额外残差加载。

模型为 `daimon_gripper_repair.py` 的 `GripperRepair`，训练入口 `scripts/train_daimon_gripper_repair.py`，执行入口 `scripts/execute_daimon_tactile_rtc.py`。输入当前 chunk 池化 VLM 特征和最新左右触觉；输出本步相对基础计划**额外新增**的毫米增量。

需要配对日志 NPZ：`vlm`、`tactile_rgb`、`step`、`left_ns`、`right_ns`、`vlm_ns`、`dispatch_ns`、`expert_step_mm`、`base_step_mm`。标签为专家期望单步增量减基础计划单步增量，时间戳不得晚于下发。仅含演示轨迹及同帧 action/state 的 LeRobot 数据不能构造此配对标签，不得伪造。

服务 `--gripper-repair` 返回 VLM 上下文。执行器按当前计划的左右 `contact_states[k]` 门控：默认任一侧接触介入，`--repair-contact both` 要求双侧。接触关闭只让本步新增量为零，已经执行的累计修正保留。RTC 后台推理期间仍用旧计划和最新触觉；切换时使用新计划同一步的接触信号。

### 后缀交接参考系

令 g0 为 chunk 起点毫米宽度，k 为首个尚未下发的零基索引，a=k-1，d_rtc 为返回计划相对原 chunk 起点的累计变化。RTC 返回较晚时，以实际 k 确定 a，不能使用提交请求时的预计交接索引。

```python
offset = (g_real[a] - g0) - d_rtc[a]
d_aligned[k:] = d_rtc[k:] + offset
touch_since_anchor = 0
```

只在本次交接时对完整未执行后缀平移一次。`d_rtc[a]` 必须取返回计划实际使用的前缀占位值。每次下发前：

```python
touch_since_anchor += delta_touch[k]
target_width = g0 + d_aligned[k] + touch_since_anchor
```

下次输出零表示保留已产生的触觉效果。下一次 RTC 交接再用新的实测宽度对齐，累计值清零。不得重复加 g0 或 offset。

数值验收：g0=20 mm，RTC 锚点为 -1 mm，实测为 14 mm，offset=-5 mm；预测后缀 -2/-3 mm 对齐后为 -7/-8 mm，绝对目标 13/12 mm。新增触觉修正 -0.2/0 mm 时为 12.8/11.8 mm。若首个后缀与锚点参考相同，则目标接上实测的 14 mm。

### 现场驱动适配器

`openpi_client.daimon_rtc_execution.execute_chunk` 只由执行线程读写驱动和控制游标。适配器提供：

- `start_chunk()`：同一快照的冷启动请求与 g0_mm。
- `observe(plan_id, k)`：`ControlFrame`，包含最新左右触觉、时间戳、实测宽度和已完成步数 k。
- `dispatch(plan_id, k, joints, target_mm, base_mm=...)`：返回 `DispatchAck`，含实际下发开度、同一限制器状态下基础开度和下发时间。

驱动沿用已有开度和速度限制。根据实际下发值与受限基础值保留真正可执行的修正量，防止限幅积分累积。机械臂通道不参与夹爪平移。调用者必须完成毫米标定和现场驱动实现；仓库离线验证不代表真机部署完成。
