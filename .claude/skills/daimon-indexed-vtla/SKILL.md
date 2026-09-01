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

Start indexed-data debugging with `scripts/debug_daimon_indexed_sampling.py` or the VSCode launch entry `Daimon: debug indexed data sampling`. It loads no model and compares one real chunk at explicit indices (default `0,5,10,29`): RGB and all 30 action targets must remain identical, state and six-frame tactile windows move to `base_frame + action_index`, and valid action loss weights must be `0.5` before the index and `1.0` from the index onward. The output marks `clamped=True` when an indexed observation reaches the episode end; zero-valued defm frames can be valid no-contact data, so inspect a moving/contact sample such as local sample 100 before diagnosing the reader. Its optional `__getitem__` draws exercise the uniform random index path directly.

Use `scripts/debug_daimon_tactile_mem.py` to isolate temporal tactile MEM. Its default synthetic mode uses a small nine-layer shared chunk and supports fast breakpoints in `SharedImageChunkEncoder.forward_temporal`; dataset mode reads one real six-frame Daimon sample and runs sensor ViT -> shared MEM -> current-frame token. The MEM branches at zero-based layers 3 and 7 intentionally have zero-initialized attention output projections, so an untrained sensitivity check reports zero history influence. Pass `--activate-temporal` only for standalone debugging when a visible nonzero history response is needed; never use that flag as a training initialization change.

For a minimal conceptual walkthrough before debugging the production encoder, run `scripts/learn_pi_mem_step_by_step.py` or the VSCode entry `Daimon: learn pi-MEM step by step`. Its tiny CPU model mirrors the production tensor path `(B,T,A,P,D) -> (B*A*P,T,D) -> causal temporal attention -> current-frame CLS`, prints an identifiable corresponding-patch history and one per-head attention matrix, and changes only old frames to demonstrate the temporal route. Its default attention output projection is active for visibility; pass `--production-zero-init` to reproduce the production initialization where the temporal update and old-frame sensitivity begin at zero.

Use `scripts/learn_gradient_checkpointing.py` or the VSCode entry `Daimon: learn gradient checkpointing` to explain activation checkpointing independently of FTP1. The CPU example runs identical weights with and without `torch.utils.checkpoint`, counts tensors retained by the forward graph, shows checkpointed blocks being called again during backward, and verifies identical deterministic outputs and gradients. This is activation recomputation for training memory reduction, not model checkpoint saving or inference KV caching.

Use `scripts/debug_ftp1_embed_prefix.py` or the VSCode entry `Daimon: debug image prefix tokens and masks` to debug the real `preprocess_observation_pytorch()` and `FTP1Pytorch.embed_prefix()` paths without loading the multi-billion-parameter model. The CPU harness substitutes only a tiny patch/token embedding backend, while preserving image sorting, resize/padding, image-mask expansion, language concatenation, and final 2D attention-mask construction. With the defaults, two 224x224 images and 14x14 patches produce `2 * 256 + 6 = 518` prefix positions. The second sample deliberately masks one entire camera, making that camera's 256 token-mask entries false. Use `--hidden-dim=2048` only when the production embedding width itself matters; width 64 is sufficient for control-flow and mask debugging.

FTP1's outer `--repo-id` is the only repo-id CLI source of truth. While Tyro constructs the global config registry, the derived `data` factory must use a non-missing placeholder; `finalize_config()` then rebuilds it with the parsed outer value. Do not add a duplicate `--data.repo-id` to launch or shell commands.

Use `scripts/smoke_test_ftp1_daimon_indexed_inference.py` against a live policy server for checkpoint-level acceptance. It verifies the 30-frame response contract, stable `plan_id`, fixed chunk-start RGB, refreshed state/tactile measurements, and reports first-call versus cached-call latency. Keep input-change and cached-speed assertions opt-in because static recordings and noisy networks can otherwise cause false failures.

`scripts/plot_daimon_raw_client_inference.py --indexed_replan_interval 10` evaluates a 30-frame chunk with three cached indexed calls: inference at indices 0, 10, and 20 contributes action slices `[0:10]`, `[10:20]`, and `[20:30]` respectively. The default interval remains 1, preserving per-frame replanning. Each continuation refreshes state/tactile, reuses the same `plan_id` and VLM cache, and the standard output plot compares the stitched trajectory with ground truth.

`scripts_exp_lerobot/daimon/train_daimon_ftp1_mix.sh` activates `/workspace/mnt/lingao/conda/envs/ftp_policy` itself. Override the installation root with `CONDA_ROOT`, the complete environment path with `CONDA_ENV_PATH`, or the final interpreter with `PYTHON_BIN`; both single-process training and multi-GPU `torch.distributed.run` must use that resolved interpreter.

Use `scripts_exp_lerobot/daimon/train_daimon_ftp1_mix_2node_16gpu.sh` as the self-contained multi-node training entrypoint. It contains environment activation, the Daimon dataset list, training arguments, logging, and the final `torchrun` invocation; it does not delegate to another training shell. The cluster executes this same file on every node and injects `RANK`, a shared reachable `MASTER_ADDR`, and optionally the other standard variables `GPUS_PER_NODE`, `NNODES`, `MASTER_PORT`, and `RDZV_TIMEOUT`. Defaults are two nodes, eight GPUs per node, global batch 384, rank 0, and `127.0.0.1`; the loopback default is only a fallback and cannot connect separate hosts.

For launcher preflight, set `DRY_RUN=true` to print the fully quoted training command without starting `torchrun`. In shared-checkpoint multi-node jobs, only node rank 0 performs the fresh experiment-directory collision check; workers intentionally skip that guard so they do not mistake a directory just created by rank 0 for a stale experiment.

To launch both nodes from the master with one command, use `scripts_exp_lerobot/daimon/launch_daimon_ftp1_mix_2node_16gpu.sh` with `MASTER_ADDR` and `WORKER_HOST=user@host`. It requires non-interactive SSH access, assumes the repository is at the same absolute path on both nodes unless `REMOTE_REPO_ROOT` is set, forwards common training/path overrides, and starts rank 1 remotely before rank 0 locally.

Multi-node launchers explicitly source `scripts_exp_lerobot/daimon/setup_nccl.sh` on every node before `torchrun`; NCCL does not discover that file automatically. Its A800/InfiniBand HCA and `eth0` defaults match the target cluster but remain environment-overridable. Set `ENABLE_NCCL_SETUP=false` to bypass it, and verify `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, and `NCCL_IB_HCA` against both hosts whenever their network topology differs.

## Environment compatibility

FTP1's patched model stack uses `transformers==4.53.2`, which requires `huggingface-hub<1.0`; the repository lock selects `huggingface-hub==0.36.2`. A separately installed `lerobot==0.5.0` asks for hub >=1.0 and cannot share that dependency set. The default Daimon `episode_cache` backend does not import LeRobot, but using `daimon_video_backend=lerobot` requires installing the repository-pinned LeRobot revision in a compatible environment. Treat old checked-in Daimon assets whose snapshot/config still says nine tactile frames as incompatible and regenerate them before training.
