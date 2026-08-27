---
name: daimon-indexed-vtla
description: Maintain Daimon's indexed realtime VTLA data, training, normalization, and cached inference path. Use when changing action_index, tactile history, the 30-frame action contract, or Daimon policy serving.
---

# Daimon Indexed VTLA

Preserve these coupled invariants:

- The action chunk is exactly 30 steps at 30 Hz. `action_index` is an integer in `[0, 30)` and only describes the current execution position.
- Training samples draw `action_index` uniformly. RGB and the complete action target remain anchored at the chunk start; state and tactile inputs come from `chunk_start + action_index`.
- Every action timestep remains present and supervised. Valid steps before `action_index` have loss multiplier 0.5; the step at `action_index` and all later valid steps have multiplier 1.0. Invalid action dimensions remain 0. Do not shift or truncate targets.
- Daimon's six arm joints and gripper action are all relative to the current seven-dimensional state. Keep normalization, training, checkpoint metadata, and inference denormalization on `action_joint_rep=relative`.
- Daimon state, action, and tactile use only subframe 0 from each 30 Hz row. Never reconstruct tactile history from consecutive 90 Hz subframes.
- Tactile history is six consecutive 30 Hz observations. The temporal tactile encoder applies causal attention between corresponding patches and emits only current-frame tokens to the tactile expert.
- The model uses three independent projections of the 30-way one-hot index and adds them to action, state, and valid tactile features.
- Indexed cache reuse requires `state_input_mode` to be `adarms` or `action_expert`; never put refreshed state in the cached VLM prefix. Missing `action_index` is an error when index conditioning is enabled.
- The first inference request has `action_index=0` and caches VLM K/V. Continuation requests provide the returned `plan_id`, new state/tactile, and a later index; they reuse the VLM cache and still return a full 30-step action chunk.
- The main FTP1 model owns realtime replanning. Do not reintroduce the removed standalone gripper planner, 90 Hz action upsampler, or suffix-only RTC loss.

When changing the data contract, update `DaimonLeRobotDataConfig`, norm-stat snapshot fields, Daimon shell entrypoints, server metadata, and client validation together. Regenerate normalization assets whenever the six-frame tactile shape or action representation changes; the categorical index itself is not normalized.

Accumulate the state normalization distribution over all 30 possible index values, including quantile/per-time fallback modes. Actions remain anchored to the chunk-start state and are accumulated once per chunk.

Initialize new temporal-attention output projections to zero so an old spatial tactile checkpoint starts with current-frame spatial behavior. When loading an old shared-image checkpoint, only missing `temporal_attention.*` and `temporal_norm.*` keys are allowed; ordinary missing or unexpected weights are errors. In mixed-domain temporal mode, non-image tactile tokenizers use their latest frame rather than silently taking the oldest frame.

Use `/home/iflytek/work/tactile_lerobot/lerobot_dataset` for local smoke tests in the `ftp` conda environment. Ensure a sample at index `d` has unchanged RGB/actions versus index 0, changed state/tactile when the recording changes, tactile shape `(6, 1, 224, 224, 3)` per side, action shape `(30, 120)`, and nonzero loss weights on all 30 timesteps.

For breakpoint debugging, use `.vscode/launch.json` with the `ftp` interpreter. Run `Daimon: compute debug norm stats` before `Daimon: train VLA debug 5 steps`; both use `/tmp/ftp1-vscode-debug` for generated assets and checkpoints so they cannot overwrite production artifacts.

Use `scripts/debug_daimon_tactile_mem.py` to isolate temporal tactile MEM. Its default synthetic mode uses a small nine-layer shared chunk and supports fast breakpoints in `SharedImageChunkEncoder.forward_temporal`; dataset mode reads one real six-frame Daimon sample and runs sensor ViT -> shared MEM -> current-frame token. The MEM branches at zero-based layers 3 and 7 intentionally have zero-initialized attention output projections, so an untrained sensitivity check reports zero history influence. Pass `--activate-temporal` only for standalone debugging when a visible nonzero history response is needed; never use that flag as a training initialization change.

FTP1's outer `--repo-id` is the only repo-id CLI source of truth. While Tyro constructs the global config registry, the derived `data` factory must use a non-missing placeholder; `finalize_config()` then rebuilds it with the parsed outer value. Do not add a duplicate `--data.repo-id` to launch or shell commands.

Use `scripts/smoke_test_ftp1_daimon_indexed_inference.py` against a live policy server for checkpoint-level acceptance. It verifies the 30-frame response contract, stable `plan_id`, fixed chunk-start RGB, refreshed state/tactile measurements, and reports first-call versus cached-call latency. Keep input-change and cached-speed assertions opt-in because static recordings and noisy networks can otherwise cause false failures.

`scripts_exp_lerobot/daimon/train_daimon_ftp1_mix.sh` activates `/workspace/mnt/lingao/conda/envs/ftp_policy` itself. Override the installation root with `CONDA_ROOT`, the complete environment path with `CONDA_ENV_PATH`, or the final interpreter with `PYTHON_BIN`; both single-process training and multi-GPU `torch.distributed.run` must use that resolved interpreter.

## Environment compatibility

FTP1's patched model stack uses `transformers==4.53.2`, which requires `huggingface-hub<1.0`; the repository lock selects `huggingface-hub==0.36.2`. A separately installed `lerobot==0.5.0` asks for hub >=1.0 and cannot share that dependency set. The default Daimon `episode_cache` backend does not import LeRobot, but using `daimon_video_backend=lerobot` requires installing the repository-pinned LeRobot revision in a compatible environment. Treat old checked-in Daimon assets whose snapshot/config still says nine tactile frames as incompatible and regenerate them before training.
