---
name: daimon-realtime-gripper
description: Maintain Daimon's standalone 90 Hz realtime gripper refiner, including action_index conditioning, independent tactile pi-MEM, focused sampling, loss, checkpoints, and serving.
---

# Daimon Realtime Gripper

Preserve the two-stage contract: frozen VTLA produces one complete 30-step nominal chunk, then the standalone realtime planner predicts normalized gripper-position corrections on a fixed 90-step timeline. VTLA keeps its full configured flow-matching denoising loop; continuation requests reuse the cached nominal plan and VLM K/V and do not rerun VTLA. A continuation request therefore contains only the current state, the newest tactile history, `action_index`, and the active `plan_id`; RGB, prompt, and action mask are chunk-start inputs only.

`action_index` is a 30 Hz categorical position in `[0, 30)`. Each value covers three 90 Hz output substeps. Encode its 30-way one-hot value with three independent FC layers (`state_index_fc`, `action_index_fc`, and `tactile_index_fc`) and add them only to their matching feature branches. Do not replace these with one shared projection or reinterpret the input as a 90-way index.

The realtime tactile encoder is owned and trained by `FTP1RealtimePlanner`; it must not call the frozen VTLA tactile encoder. Pack function areas 0 and 1 as left/right views, retain only the latest three normalized 90 Hz images, encode spatial patches, apply causal temporal attention between corresponding patches after every second spatial block, and expose only current-frame CLS tokens. Zero-initialize temporal-attention output projections so the new encoder begins as a per-frame spatial encoder while still learning temporal residuals. VTLA training/data still carries nine tactile frames; only the realtime encoder crops that normalized history to the latest three.

Use `MSE + small_error_l1_weight * L1` for the gripper correction. The L1 term is intentional: at small residuals its gradient does not collapse with the error magnitude. Keep the fixed 90-step coordinates, but supervise only the pending suffix beginning at `action_index * 3`; already-executed positions and episode-end padding have weight `0`, while pending real positions have weight `1`. Divide by the number of valid suffix elements, including in DDP. Log normalized MAE using the same suffix mask. Configure the L1 coefficient with `SMALL_ERROR_L1_WEIGHT` in `train_daimon_realtime_gripper.sh`.

Realtime training uses two-stage focused sampling over a per-episode score matrix `(T, 30)`. For base frame `i` and restart index `k`:

- `k=0` uses `state_window[i, current_subframe]` as the observed gripper state. The supported realtime launcher uses `current_subframe=0`, the first of the three 90 Hz subframes.
- `k>0` uses `state_window[i+k-1, -1]`, the last state subframe of the coarse action just completed.
- The motion signal always comes from `action_window[i+k]`, the coarse action about to be predicted. It is the maximum absolute adjacent 90 Hz gripper-target change in that window; the first subframe is compared with the previous window's last subframe.
- A matrix cell is invalid when `i+k` crosses the episode end. Invalid cells have score zero and are never sampled.
- A valid cell has score `1 + grasp_weight * is_closed + gripper_change_weight * is_changing`.

Closed-state and positive-motion thresholds come from dataset quantiles rather than hard-coded actuator values. Daimon currently treats lower gripper position as more closed; use `GRIPPER_CLOSED_DIRECTION=high` only for datasets with the opposite convention. The base-frame sampler uses the maximum valid score in each row. After a base frame is selected, `__getitem__` samples `action_index` in that row proportionally to its valid cell scores. This sampling bias changes which examples are seen; it does not change the binary pending-suffix loss mask. Keep the distributed weighted sampler deterministic by seed and epoch and give each rank a disjoint slice of the shared multinomial draw.

The returned dataset fields have distinct meanings:

- `planner_target_mask`: the real pending 90 Hz suffix; executed prefix and episode-end padding are false.
- `planner_execution_mask`: the real temporal suffix beginning at `action_index * 3`; it is the temporal support of the training target, while `planner_target_mask` additionally carries per-action-dimension validity.
- `planner_nominal_valid_mask`: the real 30 Hz nominal prefix before episode-end padding.
- `planner_action_index`: a sampled 30 Hz restart in `[0, 30)`.

Architecture v4 checkpoints contain the three index FCs, independent tactile encoder, and small-error L1 configuration. Reject v3 and older realtime checkpoints instead of partially loading them; retrain only the realtime module while reusing the existing VTLA checkpoint. Training and serving must use the same VTLA denoising-step count recorded in `planner_config.json` (default 10).

Keep this standalone master contract separate from the old `vtla_realtime` indexed-VTLA branch. The old branch's `readme.txt`, full-timeline supervision, `0.5/1.0` prefix/suffix loss weights, `timeline_valid_mask`, architecture v5 draft, and second-subframe overrides are not requirements for this module. Do not copy Conda or data-path overrides between branches; preserve the current launcher's overridable defaults unless the user explicitly requests an environment change. When comparing branches, restore the whole suffix contract together: mask executed query keys and nominal memory, zero executed outputs, exclude the prefix from targets, and use the same binary suffix mask for loss, DDP reduction, and MAE.

The supported mixed-data VTLA/norm launchers and the realtime launcher explicitly use `current_subframe=0`. The realtime Python entry checks that value against the frozen VTLA `train_config.json`; when the CLI value is omitted, it inherits the checkpoint value instead. Shell launchers use `${PYTHON_BIN:-python}`, so set `PYTHON_BIN=/path/to/python` when a specific environment is required.

Use these files together when changing the contract:

- `src/openpi/models_pytorch/ftp1_realtime_gripper_planner.py`
- `src/openpi/policies/ftp1_realtime_gripper_inference_wrapper.py`
- `src/openpi/dataset_lerobot_daimon.py`
- `scripts/train_ftp1_realtime_gripper.py`
- `scripts/serve_ftp1_daimon_realtime_gripper.py`
- `scripts_exp_lerobot/daimon/train_daimon_realtime_gripper.sh`
- `scripts_exp_lerobot/daimon/serve_daimon_realtime_gripper.sh`

Run the focused unit tests in `ftp1_realtime_gripper_planner_test.py`, `dataset_lerobot_daimon_test.py`, `ftp1_realtime_gripper_inference_wrapper_test.py`, and `serve_ftp1_daimon_realtime_gripper_test.py`. For a real-data smoke check, verify packed tactile shape `(B, 3, 2, 3, 224, 224)`, index 29 producing exactly three supervised/executable 90 Hz positions, zero executed-prefix output, finite correction/gradient values, and non-uniform `(T, 30)` sampling statistics.

For breakpoint-level debugging on a 12 GB GPU, use `scripts/debug_ftp1_realtime_gripper_train.py`. It replaces the frozen VLA and dataset with fixed synthetic nominal actions, K/V, state, tactile images, and a small correction target, but calls the real planner forward, nominal upsampling, suffix mask, and MSE+L1 loss. Its defaults use batch 1, AMP, a 128-wide two-layer planner, and a 64-wide two-layer tactile encoder while preserving the production 30/90-step and 224-image contracts. Use a smaller `--image-size` only for CPU smoke tests; do not treat its synthetic convergence as model-quality validation.

If VSCode reports `ModuleNotFoundError: No module named 'torch'`, the launch target is using the system Python rather than the project Conda environment. Set the launch configuration's `python` field to the environment's absolute Python executable (locally `/home/iflytek/anaconda3/envs/ftp/bin/python`; on another machine use that machine's actual environment path), then restart the debug session.

## v17 分段 RTC 部署

本分支 v17 使用 30 Hz 控制游标。服务通过 `--gripper-repair` 在 chunk 起点返回一次池化的 VLM 末层特征；
执行机独立读取本步下发前的左右触觉，预测毫米制单步额外修正。v17 保留原图文 K/V、起点条件和
原始 `x(0.4)`；异步更新只重跑共享 DiT 的后 4 步。Daimon 的 `gripper` 位于默认动作槽 92，
反归一化后是相对起点的累计位置变化。`joint_gripper_actions[:,6]` 已经是绝对位置。

执行端按当前下发步读取计划的 `contact_states[k]`（左、右），默认任一侧预测接触即启用修复。
`--repair-contact both` 可切换为双侧同时接触。接触关闭的步上，新增修正为零；
RTC 切换后缀时也切换接触状态，以同一步的有效计划决定是否应用修正。

交接时使用执行游标和该步实测宽度，以返回计划的实际参考为锚，一次平移所有未执行帧。
去噪时间与执行步的区别、接触门控和逐帧毫米算例见 [v17 中文结构图与说明](../../../scripts_exp_lerobot/daimon/V17_ARCHITECTURE_ZH.md)。两份说明共用一张 [可编辑的 SVG 源图](../../../assets/diagrams/ftp1_v17_dit_rtc_fs_vector_zh.svg)。
其后从零累计新修正，驱动限幅后的回执用于消除未执行的修正量。参考仓库的相邻位置差权重与此处监督目标不同。
部署命令、现场驱动三个方法、单位标定、配对日志格式及 PNG 见[训练与部署说明](../../../scripts_exp_lerobot/daimon/TRAIN_TACTILE_RTC.md#v17-异步执行与独立夹爪修复)。

`sl_tactile_change/test_chip` 的 LeRobot v3 归档有 2,991 个 episode，共 745,139 行。
每行包含三个 90 Hz 子帧，状态与动作形状均为 `(3, 15)`。全量比较的 2,235,417 个子帧中，
`action.gripper` 与同一子帧的 `observation.state.gripper` 全部相等。数据保有两路 30 Hz RGB、
两路 90 Hz `defm_change` 和接触标签。v17 主模型可使用演示轨迹，现有 RTC 数据入口读取原始 CSV；
直接使用此归档时需按 LeRobot episode 元数据读取 Parquet 和视频。独立残差头另需与控制步对齐的专家期望增量、
对应的基础计划及毫米标定；归档中的两条 gripper 列无法提供该配对。

使用当前机器的 `test_chip` 原始 episode 微调 v17 时，先在独立的 `ASSETS_BASE_DIR` 生成与当前数据路径匹配的归一化统计。
当前独立夹爪训练使用 `scripts_exp_lerobot/daimon/train_v17_gripper_fs.sh` 直接运行相邻 FS 仓库的原生 90 Hz 模型和训练器，默认冻结 v17 第 29999 步 checkpoint，读取 `sl_tactile_change/test_chip`，每个 batch 两种接触阶段各半。其 `best.pt` 预测原生子帧位移，训练缩放为 1000。原 30 Hz RTC 残差头的 `repair.pt` 使用另一种输出语义。两套启动命令见 [test_chip 训练命令](../../../scripts_exp_lerobot/daimon/TRAIN_TACTILE_RTC.md#test_chip-训练命令)。
