# Dynamic RTC Refiner

[简体中文](./README.md) · **English**

Dynamic RTC Refiner trains a vision-language-action (VLA) policy with fingertip feedback. It updates action chunks asynchronously using real-time chunking (RTC) and supports a separate gripper refinement model.

## Model weights, dataset and tools

| Resource | Repository | What it provides |
| --- | --- | --- |
| Base weights | [lingao1/Dynamic_RTC_Refiner](https://modelscope.cn/models/lingao1/Dynamic_RTC_Refiner) | Checkpoint `100000` for fine-tuning |
| Vision and tactile dataset | [lingao1/iflytek_piper_daimon_tactile](https://modelscope.cn/datasets/lingao1/iflytek_piper_daimon_tactile) | Robot demonstrations, a batch index and a potato chip grasping example |
| Teleoperation and data collection | [lingao5974/sl_tactile_teleop](https://github.com/lingao5974/sl_tactile_teleop) | Tools for controlling the robot and recording demonstrations |
| Data packaging | [lingao5974/tactile_lerobot](https://github.com/lingao5974/tactile_lerobot) | Tools for converting recordings to LeRobot format |

**To fine-tune from Base**, keep all five files under `base/` together. The main weights are in `base/model.safetensors`, and the two tactile encoders are in `base/hpt_tokenizer/`. Set `INITIAL_CHECKPOINT` in `train_vla.sh` to the local `base/` directory, set `RESUME=false` and compute normalization statistics on your own data.

To collect and package your own demonstrations, clone the two tools separately.

```bash
git clone https://github.com/lingao5974/sl_tactile_teleop.git
git clone https://github.com/lingao5974/tactile_lerobot.git
```

## Installation

Use Linux with an NVIDIA GPU and Conda. Run these commands from the repository root.

```bash
conda create -n dynamic_rtc python=3.11 pip ffmpeg -c conda-forge -y
conda activate dynamic_rtc
bash install.sh
```

The installer sets up PyTorch, the local client, model dependencies, tactile components and the required Transformers extensions. You can skip separate installations of LeRobot and the tactile code.

## Configure the training scripts

Edit the configuration block at the top of each root script. The scripts contain absolute paths from the training machine. Check the data directories, initial weights, output directories and GPU IDs before running them on another system.

| Script | Settings to check |
| --- | --- |
| [compute_norm_stats.sh](./compute_norm_stats.sh) | Dataset directories, output directory, normalization batch size and validation split |
| [train_vla.sh](./train_vla.sh) | Dataset directories, initial weights, experiment name, GPUs, global batch size, total training steps and save interval |
| [train_gripper.sh](./train_gripper.sh) | Dataset directories, VLA checkpoint, output and cache directories, GPUs, global batch size and epochs |

The example in this branch lists four dataset directories. With `GPU_IDS="0,1,2,3,4,5,6,7"` and `BATCH_SIZE=224`, each GPU processes 28 samples. The launchers use the values in your local configuration blocks.

For normalization and VLA training, keep `DATASET_DIRS`, `RUN_DIR`, `ASSETS_BASE_DIR` and `VAL_RATIO` consistent across both scripts. These stages support preprocessed raw episodes and LeRobot v3. The dataset list in the gripper script is configured separately.

After setting the paths, preview the launch commands without starting a job. A fresh VLA run still checks for an existing output directory. Choose a new experiment name if that directory already exists.

```bash
DRY_RUN=true bash compute_norm_stats.sh
DRY_RUN=true bash train_vla.sh
DRY_RUN=true bash train_gripper.sh
```

## Train the VLA policy

### Start a new experiment

Choose a new `RUN_DIR` and `EXP_NAME`. Set `RESUME=false` and choose an `INITIAL_CHECKPOINT`. Leave the checkpoint field empty for random initialization. A new run starts at step 0 with a fresh optimizer.

```bash
bash compute_norm_stats.sh
bash train_vla.sh
```

Recompute normalization statistics whenever you change datasets. The VLA launcher uses the existing statistics for both new and resumed runs. By default it writes logs directly to a file. Run the printed `tail -f` command in a second terminal to follow progress.

Each chunk contains 30 actions. The first six denoising steps run without tactile input. The last four use the six most recent tactile frames from each fingertip. RTC reuses the cached image and text features and the original intermediate state `x(0.4)` to rerun only those last four steps.

### Resume an interrupted experiment

Keep the dataset list, experiment name, output paths, batch size and normalization statistics unchanged.

```bash
bash train_vla.sh --resume
```

The trainer restores the model and optimizer from the latest complete checkpoint and continues at the next step. It ignores `INITIAL_CHECKPOINT` when resuming. `NUM_TRAIN_STEPS` includes all updates already completed. Resuming requires at least one complete checkpoint.

With `NUM_TRAIN_STEPS=100000` and `SAVE_INTERVAL=1000`, the trainer saves every 1,000 steps. Step indices start at zero, so the final checkpoint is `$RUN_DIR/vla/dynamic_rtc_refiner/$EXP_NAME/99999/`.

The `b184` and `b240` labels in existing paths are historical. Check `BATCH_SIZE` against the original run before resuming.

## Train the gripper refinement model

By default, `train_gripper.sh` selects `VLA_STEP=99999`, the last checkpoint of the 100,000-update example. For a different run, set `VLA_STEP` or `VTLA_CHECKPOINT_DIR` to an existing checkpoint. Verify that `$VTLA_CHECKPOINT_DIR/model.safetensors` exists before training.

The gripper model uses native 90 Hz LeRobot v3 subframes. It combines frozen vision-language features with left and right tactile features. A `2304 → 256 → 64 → 1` network predicts gripper displacement between consecutive frames. Each batch contains equal numbers of closing samples just before contact and samples with contact on both sides.

For a new gripper experiment, run the following command after the selected VLA checkpoint is available.

```bash
bash train_gripper.sh
```

To continue an interrupted gripper experiment, use the resume command instead.

```bash
bash train_gripper.sh --resume
```

The gripper configuration uses a global batch size of 320 across eight GPUs and a total of 100 epochs. The trainer saves checkpoints in `$RUN_DIR/gripper/`. Use `best.pt` for inference. The resume command restores the model, optimizer, scheduler and progress from `last.pt`. Use fresh output and cache directories if you change the dataset or the VLA weights.

The inference API reverses the training scale and returns the full one-step gripper displacement in the original recording units.

## Inference and evaluation

Point the server at a complete VLA checkpoint from your run. The `--gripper-repair` option exposes features for the execution-side refinement model, which is loaded separately. This option requires action normalization and ten denoising steps.

```bash
python scripts/serve_policy.py \
  --checkpoint_dir /path/to/new_checkpoint/99999 \
  --device cuda:0 --port 8000 --gripper-repair
```

The separate **30 Hz residual interface** predicts an additional correction in millimeters relative to the base plan. The 90 Hz `best.pt` predicts a full displacement and is incompatible with this interface. Use [train_daimon_gripper_repair.py](./scripts/train_daimon_gripper_repair.py) for residual training and [execute_daimon_tactile_rtc.py](./scripts/execute_daimon_tactile_rtc.py) for execution. This workflow requires paired correction logs, millimeter calibration and a hardware driver adapter. Contact predictions from the active plan gate the correction. At each RTC handoff, the executor realigns the remaining actions once.

For offline evaluation, see [eval_daimon_tactile_rtc.py](./scripts/eval_daimon_tactile_rtc.py) and [eval_gripper.py](./scripts/eval_gripper.py). Run each script with `--help` for its options. See [the subsystem guides](./.claude/skills/) for implementation and maintenance notes.

This project builds on [OpenPI](https://github.com/Physical-Intelligence/openpi). See [LICENSE](./LICENSE) and [LICENSE_GEMMA.txt](./LICENSE_GEMMA.txt) for the code license and model terms.
