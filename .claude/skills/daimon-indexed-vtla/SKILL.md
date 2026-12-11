---
name: daimon-indexed-vtla
description: Maintain VLA v17 tactile VLA training, normalization, staged denoising and cached RTC inference.
---

# VLA 触觉 VLA 与 RTC

安装和可复制训练命令统一维护在根目录 [README](../../../README.md)。用户使用 Conda 激活环境后运行 `bash install.sh`，由 pip 同时安装项目和本地客户端，并安装 Transformers 扩展。必要的兼容版本直接约束在 pyproject.toml，不能只写在某种包管理器的覆盖配置里。PyTorch 训练只需要 CPU JAX，不安装 JAX CUDA 插件。

`requirements.txt` 是供 Conda 环境中 pip 安装的运行依赖清单，包含两个本地可编辑包，由 `uv export --frozen --no-dev --no-hashes --output-file requirements.txt` 从开发锁文件导出。修改依赖后同时更新 uv.lock 和该清单，用户安装流程只使用 Conda 和 pip。

用户要求参数直接写在三个根目录启动脚本顶部的配置区，使用清楚的数组、数字和路径赋值，不读取外部配置文件。三个独立入口依次为 `bash compute_norm_stats.sh`、`bash train_vla.sh`、`bash train_gripper.sh`，下方执行区负责校验和传递参数。每个 DATASET_DIRS 数组逐行列出数据；归一化和 VLA 的数据列表、RUN_DIR、VAL_RATIO 必须一致。归一化只由第一个入口计算；VLA 启动前检查已有归一化，不能隐式重算。当前 VLA 为 8 卡、全局 batch 224（每卡 28）、总计 100000 步，最终索引 99999。GPU 进程数从 GPU_IDS 计算，避免继承终端中的旧 NUM_GPUS。当前脚本保留历史实验路径，输出父目录 b184、实验名 b240 为历史名称，不能因重命名而破坏续训；续训时核对 batch 与原实验一致。参数显式写入脚本是用户指定的优先要求。

断点续训使用 `bash train_vla.sh --resume`，或将配置区 RESUME 设为 true，保持数据、归一化、batch、RUN_DIR 和 EXP_NAME 不变。配置区 INITIAL_CHECKPOINT 只用于新实验；根入口在续训时清除初始任务权重和 VLM 初始化路径，内部恢复最近完整 checkpoint 的模型、优化器、计步，忽略半写入目录。保存的 `global_step` 是已完成更新的索引，加载后返回 `global_step + 1`，避免重复执行保存时的更新。NUM_TRAIN_STEPS 是最终总更新数，不是本次额外更新数。夹爪同理使用 `bash train_gripper.sh --resume`，从原输出目录的 last.pt 恢复。

对外项目名为 Dynamic RTC Refiner，配置名及输出目录前缀为 `dynamic_rtc_refiner`，模型 Python 标识符使用 VLA。改名不改变 state_dict 参数键、动作布局版本或归一化语义。旧配置名和旧服务标识仅作为读取兼容别名保留。

论文候选命名集中保存在根目录 [PAPER_NAME.md](../../../PAPER_NAME.md)，推荐简称 DTR（Dynamic Tactile Refiner），英文标题包含 Real-Time Chunking 和 Vision-Language-Action Policies。用户目前只要求保存候选名称，未要求据此修改现有项目名、配置名、仓库名或 checkpoint 路径。

根脚本通过 INITIAL_CHECKPOINT 选择新实验的初始模型，当前指向已有 29999 权重；清空该项才随机初始化。Python 配置的 `VLM_PRETRAINED_PATH` 只初始化图文骨干：通过 `read_vlm_state` 严格校验全部 VLM 键和形状，再加载至 PaliGemma 内部模型；动作专家、触觉专家、触觉编码器与适配层保留随机初始化。它不能和任务 checkpoint 或 RESUME 同时使用。训练日志必须记录实际初始化模式，不能将加载旧任务权重的微调称为从头训练。

“继承旧模型，在新数据上从头计步”对应根脚本 `INITIAL_CHECKPOINT=<old checkpoint>`，执行区将其传为 `PYTORCH_WEIGHT_PATH`，配合 `RESUME=false`、`load_optimizer_from_weight_path=False`，新建实验，优化器与 global_step 从零开始；不会随机重置已加载的 VLM、动作专家或触觉参数。使用新数据的归一化，并在运行说明中写清楚初始化 checkpoint 和计步起点，避免和全随机初始化、原实验断点续训混淆。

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

## 常见问题：日志管道阻塞引起 NCCL 超时

若 rank 0 的多次栈转储都停在 `logging.StreamHandler.emit` 的 `stream.write`，其余 rank 停在 backward，NCCL 提示 rank 0 未进入下一个 ALLREDUCE，应先检查日志输出链路。同步 `torchrun 2>&1 | tee logfile` 会受终端输出速度限制；终端或下游管道不读取时，tee 阻塞后会填满 worker 的输出管道，训练线程在打印日志时卡住，引起其他 rank 超时。这种栈证据不能解释为已证实的显存不足或模型数值发散；也不能据此确认终端停止读取的具体原因。

默认文件日志模式将完整启动命令及 worker 的 stdout/stderr 直接重定向到日志文件，终端只打印路径和 `tail -f` 命令。不要重新引入同步 tee。`ENABLE_FILE_LOG=false` 交由调用方接管输出，调用方应重定向到文件或持续消费管道。验证时使用输出超过管道容量的模拟 worker，父进程保持控制台管道未读，检查任务仍能结束、两路输出完整保存、失败退出码不变，再验证正常根入口的续训参数。回归测试保留在仓库外。

排查实际实验时按日志修改时间定位，并核对日志中的 batch、实验名和 checkpoint；旧后台控制器的状态可能仅对应之前已停止的任务。最新完整检查点 N 仍可用 `bash train_vla.sh --resume` 从 N+1 恢复，无需更换数据、归一化或 batch。未经用户要求不要因为查看日志就重新启动训练。
