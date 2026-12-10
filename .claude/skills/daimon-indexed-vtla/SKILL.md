---
name: daimon-indexed-vtla
description: Maintain VLA v17 tactile VLA training, normalization, staged denoising and cached RTC inference.
---

# VLA 触觉 VLA 与 RTC

安装和可复制训练命令统一维护在根目录 [README](../../../README.md)。用户使用 Conda 激活环境后运行 `bash install.sh`，由 pip 同时安装项目和本地客户端，并安装 Transformers 扩展。必要的兼容版本直接约束在 pyproject.toml，不能只写在某种包管理器的覆盖配置里。PyTorch 训练只需要 CPU JAX，不安装 JAX CUDA 插件。

`requirements.txt` 是供 Conda 环境中 pip 安装的运行依赖清单，包含两个本地可编辑包，由 `uv export --frozen --no-dev --no-hashes --output-file requirements.txt` 从开发锁文件导出。修改依赖后同时更新 uv.lock 和该清单，用户安装流程只使用 Conda 和 pip。

训练配置统一写在 `.env.train`（Git 忽略，模板 `.env.train.example`）。三个独立入口依次为 `bash compute_norm_stats.sh`、`bash train_vla.sh`、`bash train_gripper.sh`。归一化只由第一个入口计算；VLA 启动前检查已有归一化，不能隐式重算。默认 VLA 为 8 卡、全局 batch 184（每卡 23）、总计 100000 步，最终索引 99999。数据、初始权重、输出目录只在本地配置填写，发布代码不保留机器路径。运行中的任务使用源码快照，不受 README 或根目录启动脚本调整影响。

断点续训使用 `bash train_vla.sh --resume`，保持数据、归一化、batch、RUN_DIR 和 EXP_NAME 不变。根入口清除初始任务权重和 VLM 初始化路径，内部恢复最近完整 checkpoint 的模型、优化器、计步；忽略半写入目录。保存的 `global_step` 是已完成更新的索引，加载后返回 `global_step + 1`，避免重复执行保存时的更新。NUM_TRAIN_STEPS 是最终总更新数，不是本次额外更新数。夹爪同理使用 `bash train_gripper.sh --resume`，从原输出目录的 last.pt 恢复。

对外项目名为 Dynamic RTC Refiner，配置名及输出目录前缀为 `dynamic_rtc_refiner`，模型 Python 标识符使用 VLA。改名不改变 state_dict 参数键、动作布局版本或归一化语义。旧配置名和旧服务标识仅作为读取兼容别名保留。

新训练默认全部随机初始化、不加载任务 checkpoint。`VLM_PRETRAINED_PATH` 只初始化图文骨干：通过 `read_vlm_state` 严格校验全部 VLM 键和形状，再加载至 PaliGemma 内部模型；动作专家、触觉专家、触觉编码器与适配层保留随机初始化。它不能和任务 checkpoint 或 RESUME 同时使用。训练日志必须记录实际初始化模式，不能将加载旧任务权重的微调称为从头训练。

“继承旧模型，在新数据上从头计步”对应 `PYTORCH_WEIGHT_PATH=<old checkpoint>`、`RESUME=false`、`load_optimizer_from_weight_path=False`，新建实验，优化器与 global_step 从零开始；不会随机重置已加载的 VLM、动作专家或触觉参数。使用新数据的归一化，并在运行说明中写清楚初始化 checkpoint 和计步起点，避免和全随机初始化、原实验断点续训混淆。

## 模型与训练约定

- 每个 chunk 为 30 个 30 Hz 动作。RGB、任务文本与初始机器人 state 的参考系在同一 chunk 内固定。
- `model.tactile_rtc_late_fusion=True` 时，10 步 Euler 采样的前 6 步不读触觉，后 4 步读左右最近 6 帧触觉。起点 `t=0.4` 的步已启用触觉。两段共享 Action Expert 参数。
- 训练从完整时间范围采样 flow time，依据原始全局时间启闭触觉；不能根据已置零的前缀 token 时间判断。只编码启用触觉的子批，保持原 flow-matching 损失和有效后缀掩码。
- 模型配置的 late-fusion 开关默认关闭，v17 启动脚本显式开启。条件分支保留 DDP 的 unused-parameter 处理，不能改动已有 checkpoint 参数名。
- 冷启动缓存图文 K/V、VLM 最后一层池化特征和首次进入触觉段之前的原始 `x(0.4)`。同一 chunk 的 RTC 只刷新触觉 K/V、重跑后 4 步，保留原图文、初始 state、原始 split tensor。
- RTC 每一步去噪都固定已承诺前缀。默认训练延迟 3 帧，`index=k` 冻结 `[0:k+3)`。更新请求的 index、mask、plan_id 必须一致。
- 模型参数 `rtc_hold_gripper_prefix` 只改变夹爪前缀占位：尚未知的承诺帧保持 RTC 启动时最后已执行夹爪参考值；机械臂各维保留原前缀。真机线程不受该占位值限制。

## 数据与动作约定

当前 VLA RTC 入口使用 `DaimonTactileRTCDataset`，支持原始增强 episode 和 LeRobot v3 根目录。原始目录读取 `robot_change.csv`、`sync_index.csv`、相机视频和左右 `defm_change.mp4`，每 3 个 90 Hz 原始机器人帧采一个 30 Hz 帧，触觉增强视频按机器人 CSV 行对齐。归一化与训练必须选择相同的数据、动作布局和单位。

LeRobot v3 读取逻辑在 `src/openpi/lerobot_v3_rtc.py`：必须按 `meta/episodes` 的每条 episode 记录拆分数据，即使多个 episode 共享同一个 Parquet 或视频文件。按 episode_index 过滤行，校验连续 frame_index；从每行三个原生子帧中取第 0 帧。相机使用 30 Hz 起始偏移，左右增强触觉使用各自 90 Hz 起始偏移，不能把文件内全局帧号误当 episode 内帧号。episode_cache 只解码本轨迹，并相应转成本地帧索引。接触标签保留 0/1，末尾动作 padding 不计损失；train/val 按真实 episode 划分，不能按 Parquet 文件切分。

默认 action_dim=120；训练六关节、夹爪、两侧接触共 9 个槽。夹爪槽 92，接触槽 118/119。机器人动作反归一化后是相对 chunk 起点 state 的累计变化量；接触保持 0/1，不减 state。`joint_gripper_actions[:,6]` 已加回起点夹爪值，不能重复相加。

原始夹爪值的物理单位来自设备标定，代码不把它自动认定为毫米。执行毫米残差模块时必须提供正的 `mm_per_raw_unit`。在同一物理单位中对齐，不能对归一化动作和实测宽度相减。

## 修改入口

- `src/openpi/models_pytorch/vla_pytorch.py`：`_embed_flow_tactile`、`sample_actions`、split 缓存。
- `src/openpi/models_pytorch/vla_gemma_pytorch.py`：共享专家与冻结 VLM 的相同配置。
- `src/openpi/training/trainer.py`：实际 PyTorch 训练、恢复与验证。
- `src/openpi/training/config.py`：保留 VLA 配置与归一化兼容字段。
- `src/openpi/policies/vla_inference_wrapper.py`：权重、预处理、反归一化。
- `src/openpi/policies/daimon_tactile_rtc_policy.py`：服务缓存和前缀协议。
- `scripts/serve_policy.py`：正常 WebSocket 部署入口。

## 清理与验证约定

训练器已从历史脚本内部移入 `openpi.training`。只保留 VLA 训练实际依赖，禁止重新引入 Pi0/FAST 训练菜单、仿真基准和机器专用路径。

Tyro 的多预设菜单至少需要两个预设。精简为单个 VLA 配置后，`config.cli()` 使用单 dataclass 解析，并兼容历史前缀；不能继续调用多预设菜单函数，否则训练入口会在解析参数时断言失败。

测试、调试脚本与运行结果不随源码发布；修改前保留仓库外备份，修改后使用归档测试验证缓存、6+4 步、训练门控、前缀、动作单位、正常服务入口及夹爪交接。根目录执行 `ruff check .`、`ruff format --check .` 和脚本 `--help`。离线回放入口 `scripts/eval_daimon_tactile_rtc.py` 可验证实际 checkpoint；离线通过不代表真机验证。

安装时运行 `scripts/install_transformers.py` 将仓库的 Transformers 扩展复制到当前环境。需要 Transformers 4.53.2，不能删掉 `transformers_replace/models/siglip/check.py`：该文件是运行时兼容性探针。
