---
name: daimon-indexed-vtla
description: Maintain Daimon's tactile RTC data, training, normalization, cached inference, and serving. Use when changing tactile history, the 30-frame action contract, or Daimon policy serving.
---

# Daimon Tactile RTC

## Current late-tactile RTC contract (v17, 2026-11-16)

The user requests the minimal staged-attention change: at each chunk's cold
start, no tactile attention from t=1 down to the split; enable touch at t=0.4
and continue to zero. Subsequent tactile updates already start at the same
original split cache and keep their existing clean-prefix continuation.
Do not add a calibrator, reference-pair collection, rollout loss or dual loss.

- Launchers explicitly set `model.tactile_rtc_late_fusion=True`. The dataclass
  defaults False so checkpoints missing this field retain their trained legacy
  behavior. The existing split time is the only threshold; at t=0.4 touch is on.
- Gate by the original sample's global flow time, before clean-prefix token
  times become zero. This gates all action rows, including the clean prefix,
  preventing tactile information leaking through action self-attention.
- Training keeps one full-batch VLM/action forward and the existing masked
  loss. Encode only the t<=split sub-batch. Scatter its token/mask outputs into
  the shared layout; compact tactile-expert Q/K/V, output projections and MLPs
  back to those same rows at every layer. No-touch batches skip the encoder and
  expert entirely. Keep DDP find_unused_parameters=True for conditional paths.
- Cold sampling caches VLM first. Lazily encode touch/build its K/V exactly
  once before the first enabled step; do not change the original Euler schedule
  or the RTC prefix. A 10-step run has six visual-only steps and four touch steps.
  The saved x_split is captured before the first touch-enabled velocity call.
- Expert dispatch retains [VLM, tactile, action] slots when touch is absent.
  `[VLM, None, action]` and `[None, None, action]` must work without rebuilding
  modules or changing parameter names. The flow snapshot retains only tactile
  sensor keys, not old tactile image buffers; metadata remains available.
- Remove the old forced-gradient-checkpointing/debug block. Honor the configured
  flag; `GRADIENT_CHECKPOINTING_ENABLE=false` is exposed by both launchers and
  forwarded to the worker by the two-node wrapper. Default remains True.
- New runs use `daimon_tactile_rtc_late_touch_v17` / `_2node`. Reuse v16 layout,
  normalization and optionally model weights; changing the tactile schedule or
  split is rejected for optimizer resume, including non-strict config checks.
  This is ordinary FM with time-gated conditioning, not a claim of exact
  conditional probability-path matching or measured accuracy/speed gains.
- Copyable fine-tuning/resume commands live in
  `scripts_exp_lerobot/daimon/TRAIN_TACTILE_RTC.md`.

### Late-tactile mechanism figure (2026-11-19)

The user requested a principle diagram after checking the 1 -> 0.4 / 0.4 -> 0
schedule in this repository. Saved artifacts:
[PNG](../../../assets/diagrams/ftp1_v17_late_tactile_rtc_20261119.png),
[SVG](../../../assets/diagrams/ftp1_v17_late_tactile_rtc_20261119.svg), and
[Mermaid source](../../../assets/diagrams/ftp1_v17_late_tactile_rtc_20261119.mmd).
The figure shows cold sampling, the exact ten Euler-call start times, and
same-chunk tactile-only updates. Both stages use the same action expert;
the later stage retains visual/language/initial-state conditions and adds touch.
The original x(0.4) is captured before the first tactile-enabled call and reused
on every update, together with the original VLM cache and state reference.
Distinguish global denoising time t from execution index k; t=0.4 already has
touch enabled. The legacy dataclass default remains False, while current v17
launchers explicitly enable tactile_rtc_late_fusion.
Verified against `_embed_flow_tactile`, `sample_actions`, and the v17 launcher.
Three existing `ftp1_tactile_rtc_test.py -k late_tactile` CPU tests passed
(18 deselected), covering the 6+4 schedule, immutable original split/prefix,
global-time training sub-batch gating/gradients, and visual-cache compatibility.
PNG/SVG were visually checked for readable Chinese text and connected arrows.
No model, training, or serving behavior was changed for the figure.

## Shared v16 layout and legacy full-time tactile contract

The `train_daimon_ftp1_mix.sh`, `train_daimon_tactile_rtc.sh`, and two-node
launchers now select `model.tactile_rtc=True`, take `Observation.index` as RTC
progress. Legacy categorical action-index embeddings and indexed RTC branches
have been removed; only the single-observation clean-prefix RTC path remains.

- Read raw `/workspace/mnt/lingao/sl_tactile/test_chip/episode_*` recordings with
  `DaimonTactileRTCDataset`. Require `robot_change.csv` joint/gripper values and
  binary `left_contact`, `right_contact` labels. Join sync rows by `sample_index`,
  take every third 90 Hz robot row, and resolve camera frames through
  `sync_index.csv`. Processed `defm_change.mp4` has frame i aligned to robot CSV
  row i, so tactile histories use row positions 0,3,6,... independently of the
  original sensor IDs and independently of the CSV sample_index values.
- Inputs remain RGB, prompt, initial six joints + gripper, and six consecutive
  30 Hz tactile observations. The update history includes the latest frame and
  five earlier frames. Clamp episode-start history to the first observation.
- Keep all action coordinates relative to the chunk-start seven-value state.
  The full 30-step FTP1 layout supervises six joint slots, one gripper slot, and
  left/right contact in the final two reserved slots (118/119 for action_dim=120).
  Contact labels remain 0/1; do not subtract state or normalize contact slots.
- The current training contract is one `Observation` containing `index`, RGB,
  tokenized prompt, current tactile history, initial state and `actions` targets.
  `forward(observation)` performs one full-range flow-matching forward and one
  masked postfix loss; the former slow/fast dual loss and shared-prefix plumbing
  have been removed at the user's request. Sample index uniformly from positions
  with at least one real postfix target. The delay is fixed at `rtc_max_delay`
  (default 3, retained CLI name), matched by `model.tactile_rtc_prefix_steps`.
  For index k>0, freeze [0:min(k+3,30)); index=0 is a cold start supervising all
  valid actions. State/RGB/action coordinates remain at the chunk origin. Tactile
  is exactly six frames ending at index, e.g. index=10 uses frames 5..10.
  Prefix tokens use clean actions and time=0; only the postfix is noised and scored,
  excluding episode-end padding. Index is control metadata, not a new learned FC.
  Training samples do not carry `initial_tactile`; validation retains that optional
  history solely to build the original inference cache. Statistics/layout/parameter
  shapes are unchanged, so compatible v16 weights and optimizer can resume without
  regenerating normalization. The one-loss scale is not comparable to old summed
  dual-loss logs.
- `FTP1FlowCache` holds the original normalized observation, VLM K/V, and a cloned
  intermediate action tensor at t=0.4. Every update restarts at that same tensor
  and performs only the terminal Euler steps. Do not shift the chunk origin or
  refresh state, RGB, or prompt. Integration steps must land exactly on the split.
  Capture the new observation's RTC mask before replacing its static context with
  the cached chunk-start observation. Cache creation detaches/clones the static
  Observation tensors so later caller mutations cannot change the chunk origin;
  it clears training targets, loss weights, initial tactile history, index and RTC
  mask. Keep an owned tactile-key mapping, since updates replace its values before
  use. VLM K/V remain shared read-only cache tensors; do not deep-copy them.
  During sampling, an index and any supplied mask must agree with the configured
  prefix delay. Reject contradictory metadata before using cached context, and
  require a positive integer number of integration steps.
- `FTP1DaimonTactileRTCPolicy` accepts initial compact (7,) / (1,7) state or full
  FTP1 state. Continuations require `plan_id`, six-frame tactile histories and
  either `index` or a contiguous `rtc_prefix_mask`, with optional raw
  `rtc_prefix_actions` reflecting actions actually executed/committed. If both
  progress fields are supplied, they must agree. Continuations contain no new state.
  Keep that prefix during every denoising step and preserve it exactly in the
  returned full action chunk. With an update at 10 and delay 3, freeze [0:13).
  Static tactile area IDs and sensor names default to the loaded checkpoint's
  domain config and remain fixed in the cached plan. External committed prefixes
  must have zero inactive dimensions; mask all returned actions to the nine
  trained slots before restoring the exact valid prefix. Direct wrapper calls
  also require a boolean, nonempty contiguous prefix mask and finite full-chunk
  prefix actions with the configured horizon/dimension; do not silently cast a
  numeric mask to bool.
- The output includes full relative `actions`, absolute `joint_gripper_actions`,
  `contact_probabilities` (bounded continuous contact predictions), thresholded
  `contact_states`, and `prediction_from` indicating when updated actions take over.
- Normalization uses ordinary VLA chunk-start state/action distributions, without
  the former 26-index marginal. The active run uses population z-score (mean/std),
  as requested by the user, rather than quantile normalization;
  z-score accumulation is streamed to bound memory. Normalize only the seven
  continuous robot features; tactile images use `image_norm`. New assets live in
  `assets/ftp1/daimon_tactile_rtc_contact_v16`. Run
  `bash scripts_exp_lerobot/daimon/compute_norm_stats_daimon.sh` to regenerate them.
- The layout version is `left_arm_v16_chunk_start_relative_tactile_rtc_contact2_row_aligned`.
  Old assets/full training state cannot resume this layout. Name/shape migration
  of legacy weights is allowed only as fresh initialization when explicitly enabled.
  The current launchers default to the available v14 checkpoint
  `/workspace/mnt/lingao/code/checkpoints/ftp/ftp1/daimon_ftp1_mix_2node_16gpu_bs384_20260918/299999`
  as initialization, with a fresh v16 experiment and normalization. Override
  `PYTORCH_WEIGHT_PATH` to choose another initialization; `RESUME=true` applies
  only to a compatible v16 experiment and does not also inject initialization weights.
- Validation builds a real chunk-start cache using initial tactile, then evaluates
  current tactile with GT committed prefix only. Do not give GT postfix actions to
  the action expert. `scripts/eval_daimon_tactile_rtc.py` replays local or websocket
  inference at offsets 0/10/20 with an explicit delay, reports robot RMSE, per-side
  contact accuracy/F1/Brier and timings, and saves NPZ plus JSON. The existing
  `plot_daimon_raw_client_inference.py` auto-detects tactile RTC and plots robot and contact
  trajectories through the same protocol.
  `bash scripts_exp_lerobot/daimon/test_daimon_tactile_rtc.sh --checkpoint_dir PATH`
  runs the local replay with the FTP environment; `--host localhost --port 8000`
  selects a running policy server instead.
- Functional tests cover real CSV/sync contracts, normalization, clean-prefix
  training/backpropagation, original split reuse, per-token flow times, and
  tactile-only serving. No GPU timing or trained-policy success claim follows from
  CPU functional tests.
- Training defaults to `USE_EPISODE_BATCH_SAMPLER=false` in all three launchers
  and the training config. Use global frame shuffling: single-device training uses
  `RandomSampler`, and DDP uses `DistributedSampler`, mixing origins from different
  episodes inside a batch. This does not guarantee that every sample has a unique
  episode. Set `USE_EPISODE_BATCH_SAMPLER=true` only to opt into episode-local
  cache reuse and balanced rank batch counts; that sampler pads episode tails.
  Launchers now default to `DAIMON_VIDEO_BACKEND=opencv` for this frame shuffle;
  the legacy four-video `episode_cache` repeatedly decodes whole episodes on LRU
  misses. Inspect `data_s` when comparing throughput. Shell launchers use environment variables (e.g.
  `NUM_TRAIN_STEPS=2`), and reject command-line options they cannot consume.

### Known issues fixed after the initial v15 implementation

- On 2026-11-16 the v17 eight-GPU run (global batch192, 8 workers/rank,
  2961 train episodes) averaged `data_s=13.77`, `compute_s=4.10` at step500.
  Preserve the user's global frame shuffle. The new `opencv` backend uses one
  FFmpeg decode thread, seeks once per requested camera/history span and resizes
  only selected frames with the exact legacy INTER_AREA/BGR-to-RGB conversion.
  Sort/deduplicate requested frames and restore their original order/repeats;
  fail on missing frames rather than substitute silently. Release each decoder
  before returning; the episode LRU holds metadata only. Worker initialization
  also sets `cv2.setNumThreads(1)` because spawn does not inherit that setting.
  No LeRobot import, offline conversion or normalization recomputation is needed.
  Three real 185/248/339-frame episodes gave 3.18s -> 0.088s per complete raw
  sample with all fields identical (CPU, filesystem warmed, no GPU throughput
  claim). Fifty dataset/sampler regressions passed, including real encoded-video
  seeks, repeated start padding, last frames, frame order and RTC target equality.
  The copyable MD includes checkpoint resume and fresh `_io` experiment commands;
  an empty checkpoint directory cannot restore unsaved progress. Code changes
  require restarting existing workers. Keep `episode_cache` as an explicit
  alternative for episode-local access. Training config classes retain their
  old backend default; the Daimon shell launchers explicitly choose `opencv`.
- The joint multi-expert attention previously always called eager attention even
  when the model selected SDPA. It now dispatches through the pinned Transformers
  SDPA helper, retaining its grouped-K/V expansion and additive mask behavior.
  The Daimon launchers default `ATTN_IMPLEMENTATION=sdpa`; set it to `eager` for a
  controlled fallback. CPU regressions compare masked outputs and gradients and
  cached/full continuation in FP32/BF16. GPU throughput must be measured separately.
- The superseded dual-pass implementation first shared identical RGB embeddings.
  Current single-observation training has one encoder/trunk forward, one sampled
  flow time and one postfix loss. Tests compare its loss and all gradients with
  the direct flow-loss implementation in FP32/BF16, both state modes and both
  attention backends, including gradient checkpointing. Average every sample over
  its own supervised valid elements; do not scale the loss by suffix length.
- Training logs now include robot/contact flow-velocity MSE (`robot_mse`,
  `contact_mse`), `supervised_steps`, `data_s` (rank-0 loader wait), and
  `compute_s` (rank-0 H2D/forward/backward/update, including DDP waits). These MSEs
  are normalized flow errors, not denormalized rollout accuracy. Default logging
  is every 500 steps and validation every 50000 (`LOG_INTERVAL`, `VAL_INTERVAL`).
  Skip validation at step 0; validation still runs at training completion, including
  runs shorter than the configured interval.
  A plateau in flow loss alone does not identify which target
  is limiting progress; inspect these components and actual sampled validation.
  Changes take effect on restart; `RESUME=true` restores a compatible v16 model
  and optimizer while using the current attention/logging configuration. Coordinate
  restart with a completed checkpoint to avoid discarding unsaved progress.
- Incident `train_20261106_104201.log`: the 8-GPU single-node run stopped near
  step 41400 on Nov 8 around 11:48. Ranks 1-7 timed out after 1800 seconds on
  BROADCAST sequence 4741637 (256 elements), with last completed work 4741636;
  rank 0 reported completed work 4741638. The watchdog subsequently reported its
  own CUDA/NCCL monitoring hang. These facts establish a collective-progress
  failure, but do not identify a faulty GPU/link or prove a collective-order bug.
  The failing collective stack was unavailable because FlightRecorder was off.
  The launcher's `setup_nccl.sh` is sourced only for multi-node jobs, so its trace
  and monitoring defaults did not protect this single-node run. For a diagnostic
  retry, explicitly export `TORCH_NCCL_TRACE_BUFFER_SIZE=4096`,
  `TORCH_NCCL_DUMP_ON_TIMEOUT=1`, `TORCH_NCCL_DESYNC_DEBUG=1`, and
  `TORCH_NCCL_ENABLE_MONITORING=1`; collect host GPU/Xid/NVLink evidence at the
  original hang time. Do not infer GPU failure merely from inaccessible CUDA in
  the assistant sandbox or claim that increasing the timeout fixes the hang.
  Checkpoint 40000 has the complete model/optimizer/metadata files. Before failure,
  training-window loss decreased from about 0.0732 (steps 10100-15000) to 0.0606
  (35000-39900), while validation total RMSE stayed near 0.0584; crash diagnosis
  and the limited validation improvement are separate questions.
- Follow-up mitigations (Nov 9): the real checkpoint model was instantiated on
  the meta device to audit buffers. It has only SigLIP `position_ids` (1,256,
  int64) and three default RoPE `inv_freq` buffers (128 each), with no BatchNorm.
  `should_broadcast_ftp1_buffers()` now skips per-forward broadcasts only for these
  audited constants; unknown buffers or non-default RoPE restore synchronization.
  Gradient reduction and parameter synchronization remain active. Set
  `FTP1_DDP_BROADCAST_BUFFERS=true` for a controlled fallback. Removing unnecessary
  broadcasts does not prove that a GPU/NCCL hardware failure has been repaired.
- `scripts/ftp1_training_diagnostics.py` applies trace/timeout-dump/desync/monitoring
  defaults before process-group initialization for single- and multi-node jobs,
  without overriding explicit environment values. Dumps and per-rank native
  Python stall traces go to `<checkpoint_base>/<name>/_logs/<exp>/diagnostics`;
  override with `FTP1_DIAGNOSTICS_DIR`. A native faulthandler timer dumps stacks
  after 600 seconds without a completed batch, including GIL stalls. Override
  `FTP1_STALL_TRACE_SECONDS` (0 disables it). PyTorch worker DataLoaders also time
  out after 600 seconds (`FTP1_DATALOADER_TIMEOUT_SECONDS`, 0 disables), while
  single-process validation loaders retain the required zero timeout. The two-node
  SSH launcher forwards these controls. Save intervals now default to 2000 steps;
  existing 10000-step milestones remain governed by `KEEP_PERIOD`.
- The optional episode-local sampler shuffles individual chunk origins within
  each episode instead of grouping 24 consecutive origins. When explicitly enabled,
  one episode supplies a batch, preserving video-cache behavior and DDP-balanced
  counts. The current default instead globally shuffles frames across episodes.
  In a 250-frame, horizon-30, batch-24 illustrative calculation, mean pairwise
  target-window overlap falls from 72.2% to about 10.2% for seed 42. This is a
  sampling-diversity check, not a measured convergence gain. Ordering changes on
  resume, while action values, masks, statistics and layout remain compatible;
  normalization regeneration is unnecessary.
- Validation uses deterministic per-sample tactile offset/delay and a local seeded
  noise generator, so evaluation does not consume training RNG. It records pooled
  `rtc_initial_*`, `rtc_updated_*`, and `rtc_stale_tactile_*` robot RMSE/contact
  Brier/accuracy/F1, plus contact positive rates and a committed-action hold baseline.
  All compare the same valid postfix. The stale-tactile ablation uses identical
  flow cache, noise and GT committed prefix, changing only tactile freshness; this
  isolates new tactile information from the benefit of learning the executed prefix.
  It adds one four-step cached continuation per validation batch. Sufficient
  statistics are pooled before RMSE/F1 across batches/ranks. Legacy `rmse_total`
  mixes robot/contact units and is retained only for continuity; do not compare
  its average-of-batch-RMSE numerically with the new pooled metrics.
- A CPU metadata audit of all 30 validation episodes (7118 frames) found left/right
  contact positive rates 21.75%/22.51%, 70/114 contact transitions, and no per-frame
  joint jump above 0.5 (largest 0.1184 in raw joint units). Under the fixed new RTC
  scenarios, holding the last committed action gives joint/gripper RMSE
  0.1898/0.00554 pooled, or 0.1338/0.00342 under legacy batch averaging. The old
  checkpoint log reports joint/gripper RMSE about 0.0219/0.0012 with random scenarios;
  these are encouraging relative to the hold baseline, but fair checkpoint/ablation
  comparisons must use the same fixed evaluation scenarios. Do not treat plateauing
  mixed-unit total RMSE alone as proof of failure or change loss weights to lower it.
- The subsequent metadata audit covered all 2991 episodes and reported zero
  anomalies. This verifies the audited recording metadata, not trained-policy
  accuracy or a full decoded-video content check.
- RTC review: `sample_tactile_rtc_validation()` measures an oracle GT-prefix
  condition, whereas the service defaults to prior predicted actions unless the
  caller supplies executed/committed actions. With tactile at k and delay d, the
  GT prefix includes contacts at [k:k+d), which are future measurements at capture
  time, not executable commands. Consequently, report this validation as
  conditional postfix accuracy; use `eval_daimon_tactile_rtc.py`'s predicted-prefix
  replay to assess deployment behavior. The stale-tactile ablation remains a
  controlled comparison within that oracle-prefix condition, not a claim of
  closed-loop benefit. Single-pass training uses analytical GT noising over the full
  flow range, rather than a sampled model x_split; cached inference still uses
  actual x_split, so track their state-distribution gap in rollout evaluations.
  Additional real-expert CPU checks passed sequential prefix boundaries 13 -> 23,
  exact prefix preservation, immutable original split, and empty-prefix agreement
  with the initial plan (max FP32 difference 2.4e-7), across both state modes and
  FP32/BF16 SDPA. They do not substitute for a trained-checkpoint GPU replay.
- v15 incorrectly re-applied original `sensor_*_fid` to already aligned processed
  tactile videos. All 2991 processing summaries specify `video frame i = robot.csv
  row i`; the mismatch can exceed two seconds. v16 uses row positions and rejects
  old checkpoint layout metadata in both serving and evaluation. Regenerate the
  v16 assets and start a compatible experiment; the old v15 artifacts are retained
  separately. Continuous state/action statistics have unchanged values when the
  valid episode lengths are unchanged.
- Cached model continuation previously lost a mask carried on the fresh
  Observation. Tests now cover both an explicit mask argument and an Observation
  mask, including the required executed-action prefix. A supplied index must match
  either mask rather than silently losing to argument precedence. Cached static
  Observation tensors are owned snapshots, so mutation of the original caller's
  state, masks or token tensors cannot change later continuations; VLM K/V reuse
  does not incur an additional deep copy.
- Initial requests may omit static tactile metadata; the wrapper now resolves
  it from the real JSON config. Reject conflicting metadata before inference.
  A final prefix copy previously restored inactive action dimensions after the
  model had masked them; supplied inactive values are now rejected and the
  output is always layout-masked.
- Terminal indices: with horizon 30 and delay 3, indices 27..29 have no replaceable
  actions. In particular index=28 yields prediction_from=30 and returns the prior
  committed plan without tactile encoding or denoising. Both the service and the
  model's cached continuation support this no-op; an all-true prefix mask is valid.
  Training never randomly selects such empty-target positions (full chunks sample
  0..26), and rejects externally constructed all-masked training batches. Explicit
  dataset replay samples may include index=28 with zero target weights. The replay
  client records that terminal update at prediction_from=30, without reading new
  tactile frames or calling the wrapper, then stops further chunk updates.
- Dataset entrypoints reject negative/out-of-range global sample indices before
  episode lookup, avoiding accidental Python negative-index wraparound. Global
  sample indices, explicit update steps and delays must implement the integer
  index protocol; floats cannot be silently truncated. Update steps and delays
  must be nonnegative, and the tactile index must refer to a real episode frame.
- Actual Gemma integration tests cover both `adarms` and `action_expert`, real
  loss/backpropagation, cached/full-forward velocity equality, and immutable
  original VLM K/V plus x_split over repeated updates, in both float32 and bfloat16.


### RTC design review and research options (2026-11-12)

These are research recommendations, not implemented behavior or measured gains.

- Distinguish flow time tau (1 = Gaussian noise, 0 = clean action here) from
  controller index k. The 0.4 split is an acceleration choice, separate from
  freezing actions [0:k+d). T-Rex also uses a 10-step 6+4 split at tau=0.4,
  but has separate cascaded action/tactile experts; this repository reuses its
  action denoiser with refreshed tactile conditioning. Similar scheduling does
  not imply architecture equivalence or validate this checkpoint's split.
- Current clean-prefix training already implements the central training-time
  RTC idea: clean prefix tokens, per-token flow times and postfix-only loss.
  Its analytical GT interpolation differs from the sampled old-tactile x_split
  used at continuation. This is a distribution-gap hypothesis to evaluate, not
  proof of a broken sampler. Each update reuses the original suffix latent;
  earlier corrections can still influence later updates through the committed
  prefix. Preserving prefix values does not guarantee velocity/jerk continuity.
- First compare original cached 0.4 continuation against fresh-tactile full-range
  clean-prefix RTC while retaining the same chunk origin and VLM K/V. Include a
  10-step quality reference and a 4-step compute-matched full-range sampler.
  Sweep cached splits 0.2/0.4/0.6/0.8 with 10 Euler steps; they require different
  continuation compute. Current caches bind their split/settings, so adaptive
  selection requires separately saved states or an explicit restart path.
- Soft RTC / Legato offer learned continuation over a hard committed prefix,
  soft editable overlap and free tail. Change training and inference together;
  post-hoc averaging is not equivalent. Prior strength must be checked against
  contact-response delay. Legato also changes the velocity training target.
- TacForcing is a larger streaming alternative: position-dependent flow times,
  retained unfinished block states and execution-aware tactile attention to the
  next block. Existing per-action times are a starting point, but block schedules,
  visibility masks and training-stage tactile alignment require changes. The
  project page still says code is coming soon as of this review.
- TacPAC provides public model/training/deployment code for single-pass suffix
  correction using a clean plan and predicted-tactile/action cache. FTP1's two
  contact labels are not its predicted tactile representation. A smaller
  plan-conditioned corrector would be an adaptation, not a faithful reproduction.
  TF2-Steering instead learns tactile residuals in the flow velocity field;
  importing that idea also requires training and a deliberate correction window.
- Compare predicted-prefix replay, fresh/stale tactile under identical prefixes,
  joint/gripper errors, contact Brier/F1, switch velocity/acceleration/jerk, contact
  response delay and end-to-end latency percentiles. Offline replay does not
  simulate how changed commands alter later tactile observations. Keep oracle
  GT-prefix validation separately labeled; future contacts within [k:k+d) are
  not executable commands or measurements available at capture time.

Primary references and released code:

- Training-time RTC: https://arxiv.org/abs/2512.05964 ;
  https://github.com/Physical-Intelligence/real-time-chunking-kinetix
- T-Rex: https://arxiv.org/abs/2606.17055
- Soft RTC: https://arxiv.org/abs/2605.25537 ;
  https://github.com/SubwayStar/soft-RTC-action-prior-denoising
- Legato: https://arxiv.org/abs/2602.12978 ;
  https://github.com/lyfeng001/Legato-kinetix
- TacForcing: https://arxiv.org/abs/2608.25798 ;
  https://88runaway.github.io/tacforcing/
- TacPAC: https://arxiv.org/abs/2609.05266 ;
  https://github.com/LogosIntelligenceLab/TacPAC
- TF2-Steering: https://arxiv.org/abs/2611.01483

### Official T-Rex code and checkpoint downloader (2026-11-19)

The user requested a runnable download script. Use `scripts/download_trex.sh`,
which calls `scripts/download_trex.py` with the existing `ftp_policy` Python
by default; `PYTHON_BIN` overrides it. Weight downloads use `huggingface_hub`
(the checked environment has 0.36.2), without installing T-Rex's training stack.
Source downloads use Git or the official GitHub source archive.

- Official code: https://github.com/ZhuoyangLiu2005/T-Rex . The `main` branch is
  post-training/inference; `full-pipeline` also contains pretraining/midtraining
  code. Select `--branch full-pipeline --code-dir /workspace/mnt/lingao/model_code/T-Rex-full-pipeline`
  when keeping a separate checkout. Existing source checkouts are reused only
  when their origin and branch match; local changes are preserved.
- Source method defaults to `--code-method auto`: retry Git using HTTP/1.1,
  capture complete errors in `<code-dir>.download.log`, then fall back to the
  official GitHub API/codeload archive at an exact resolved commit. Explicit
  `--code-method git` or `archive` selects one path. Downloads unpack/clone into
  owned staging directories and publish the target only after success. Archive
  extraction validates paths, and `.trex_code_source.json` records branch,
  commit, method and archive SHA256. Reruns recognize this marker without Git
  and preserve local source changes.
- Default code directory: `/workspace/mnt/lingao/model_code/T-Rex`.
  Default weights directory: `/workspace/mnt/lingao/code/checkpoints/T-Rex`.
- Default checkpoint: `miniFranka/T-Rex_midtrain_mecka23k_ucb100_vqvae_epoch6`
  (8.52 GB at inspection), recommended by the authors for fine-tuning and already
  containing the tactile VQ-VAE. `--weights all` also downloads
  `miniFranka/T-Rex_pretrain_mecka22k_epoch1` (9.98 GB). Preserve nested checkpoint
  folders; the downloader prints each actual directory containing `model.pt`.
- Run `bash scripts/download_trex.sh --dry-run` to inspect the plan without
  creating directories or accessing the network. Normal execution pins each
  model's first resolved commit in `trex_download_source.json`, retries network
  failures, reuses the SDK's incomplete-file cache, checks every remote file
  length and available LFS SHA256, and records completed downloads in
  `trex_download_manifest.json`. Keep `.cache/huggingface` and source records
  when resuming. `--force-download` repairs damaged files at the pinned revision.
  `HF_TOKEN`, `HF_ENDPOINT`, and proxy variables use the SDK's normal handling.
- Domestic mirror: `bash scripts/download_trex.sh --mirror` selects
  `https://hf-mirror.com` for both `HfApi` and `snapshot_download`.
  `--hf-endpoint URL` or `HF_ENDPOINT` selects a custom endpoint. Public mirror
  requests are anonymous, and mirror mode defaults `HF_HUB_DISABLE_XET=1` before
  importing the SDK. Existing proxy routing is preserved. On this host direct
  mirror access timed out, while the configured proxy successfully returned the
  exact pinned midtrain commit and all 15 file metadata records. Do not assume
  domestic mirror access should always bypass the user's proxy.
- A subsequent rerun hit proxy tunnel HTTP503 on an unnecessary metadata request,
  even though all weights were already complete. Completed local source records
  now trigger local file-length/SHA256 verification before importing the Hub SDK
  or querying any endpoint. A successful cache hit reuses the files completely
  offline; a corrupt completed cache raises a specific error. `--force-download`
  deliberately bypasses that path. The real 8.52GB local checkpoint and tokenizer
  passed this offline rerun in the sandbox, with no download-site requests.
  `--mirror --check-remote --retries 1` is an explicit, metadata-only connectivity
  probe; it skips source download and does not overwrite completed manifests.
- Verified official release links, branch roles, and model file listings online.
  Bash syntax, default/all/mirror dry runs, and sixteen offline checks passed: real local
  Git clone/reuse, local-change preservation, foreign-origin/branch rejection,
  partial-transfer retry with a pinned revision, and missing/corrupt-file
  rejection, plus Git exit-128 error logging/archive fallback, archive rerun,
  explicit Git-only failure and archive path-escape rejection, completed-cache
  reuse with SDK/network blocked, corrupt-cache rejection, endpoint propagation,
  anonymous mirror/proxy preservation, and a metadata probe without file writes.
- A user subsequently reported Git clone exit 128 without the preceding stderr.
  Do not attribute that code alone to HTTP/2, TLS, proxy or permissions. The
  default target did not exist; sandbox networking could not reach GitHub through
  the configured localhost proxy. An approved outside-sandbox `git ls-remote`
  confirmed both official branches. The repaired real HTTP/1.1 clone succeeded
  on its first attempt at commit `ba4047ce3e9f3d2013d60de600e136897e90ccb8` in
  the default directory. Weight downloads likewise need a network-enabled host
  context; do not modify or disable the user's proxy globally to fix sandbox
  isolation.
- The same follow-up completed the user's default midtrain download: Hub commit
  `62efb3bcb45a3df0e088c8909d759b582cfb98af`, all 15 files, 8,521,171,718 bytes,
  in the default weights directory. The downloader verified file lengths and
  the two LFS SHA256 values before setting status `complete`. `model.pt` is
  8,505,209,422 bytes with SHA256
  `5c86368a2c8ee0e3d06638d5b64b8e30494e836b5776eecd8f93b6c94a84582b`;
  `processor/tokenizer.json` also passed SHA256 verification.
  `trex_download_manifest.json` and the model's `trex_download_source.json`
  record the completed source/model provenance. Repeated runs reuse these
  pinned files and verify them; the actual download was tested, not only a dry run.

### Joint-error diagnosis for the T-Rex-style RTC direction (2026-11-12)

- The user clarified that the intended direction is T-Rex-like tactile fast
  updates plus RTC. Grasping already works; the concern is that joint error has
  not improved over ordinary OpenPI. Distinguish offline action-prediction RMSE
  from hardware tracking error before interpreting that comparison. No matched
  ordinary-OpenPI baseline result was identified in this review.
- The latest local log, `_logs/daimon_tactile_rtc_contact_v16/train_20261109_160854.log`
  under the FTP1 checkpoint base, records at step 100000: pooled
  `rtc_initial_joint_rmse=0.0447`, `rtc_updated_joint_rmse=0.0291`, and
  `rtc_stale_tactile_joint_rmse=0.0291`. Updated/stale gripper RMSE are both
  0.0018. At step 50000 updated/stale joint RMSE are both 0.0299. These are
  equal at the log's four-decimal precision, not evidence of identical tensors.
  The controlled GT-prefix validation shows no visible aggregate gain from
  tactile freshness at these checkpoints. Initial-to-updated improvement also
  changes prefix conditioning and cannot be attributed to fresh touch alone.
  GT future contact prefix values and event averaging may mask tactile benefits;
  this does not establish that the deployed model ignores tactile inputs.
- For a full 30-step training chunk with delay 3, uniform update indices 0..26
  give cold starts probability 1/27. Actions 0..3 receive supervision only on
  those cold starts. Near-episode-end samples have different probabilities, so
  1/27 is not the global dataset cold-start fraction. This is a possible ordinary
  planning/RTC training imbalance, not a measured cause of the user's result.
- `sample_time()` uses an affine Beta(1.5,1.0); only about 25.24% of flow times
  fall at or below 0.4. Candidate single-loss ablations are a higher explicit
  cold-start fraction and increased low-time sampling for updates. Test them
  separately and retain full-range coverage; neither adds inference work.
- First compare fresh/stale histories under identical predicted committed
  prefixes and noise/cache, split by contact stage and distance from the
  replaceable boundary. A fresh/stale full-range offline reference can help
  separate an old-latent continuation limitation from weak tactile conditioning.
  Preserve joint RMSE as a target while also checking gripper/contact outcomes;
  the T-Rex paper reports task success, not a guarantee of lower imitation RMSE.
- Further clarification: the user's specific hypothesis is that repeated partial
  updates should reduce the growing error toward the end of a 30-step chunk.
  Test the same physical target step across predictions made at offsets 0/10/20,
  and compare the executed composite with the initial plan using one checkpoint.
  At delay 3, the default replay uses initial actions [0:13), the offset-10 plan
  [13:23), and the offset-20 plan [23:30). Existing replay preserves these
  boundaries correctly, but stores only the final composite and aggregate RMSE,
  not the initial/per-update predictions needed for a direct correction-gain
  curve. Do not diagnose a stitching bug from the lack of improvement.
- Tactile updates retain original measured state/RGB and restart the editable
  suffix from the original x_split. The committed prefix carries planned
  commands, which can inform position but do not measure actual tracking error.
  Fresh tactile may help contact control without observing all arm-state errors.
  Adding current measured proprioception to the fast branch is a candidate
  requiring training/interface changes; preserve the original action-coordinate
  reference and avoid silently overwriting the cached chunk-start state.
- Recommended next experiment (proposal only): retain the original VLM cache,
  four terminal Euler calls and committed-prefix protocol, and add measured
  current joint/gripper feedback to the action-side condition. Keep q0 as the
  output coordinate reference; qk-q0 is an additional feature, not a replacement
  for q0 or for commands already committed. Use synchronized measurements at k,
  never future measurements inside the inference-delay window. Train the new
  condition before evaluating it; existing checkpoints cannot consume it as-is.
  First isolate this change. Then separately test a low-flow-time sampling mixture
  and greater weight on the first replaceable execution window, retaining one
  masked flow objective, full-range coverage and cold-start examples. The focused
  window should cover the interval until the next update actually takes over.
  Primary outcome is lower per-position error of the executed composite versus
  its initial plan at the same timestamps; compare fresh/stale tactile at the same
  measured state to identify the tactile contribution. All remain unmeasured
  recommendations, not a guarantee of lower joint RMSE.

### GR00T 2 noisy-prefix RTC review (2026-11-12)

- Official November 2026 whitepaper sections 4.6.2 / I.2 propose Gaussian
  perturbations of the conditioning action prefix during fine-tuning; deployment
  still conditions on clean committed commands. This tests whether reducing
  reliance on the previous plan improves correction. Table 28 reports success
  and jerk, not demonstration joint RMSE. Its improvements are delay-dependent.
- Proposed FTP1 ablation: retain the current single loss, original cache and
  four-step update. Perturb only the training input's committed continuous
  joint/gripper slots, leaving targets, prefix loss masking and inference prefix
  preservation intact. Do not add this augmentation to robot commands or binary
  contact labels. Sweep noise strengths in FTP1's normalized coordinates rather
  than interpreting a paper sigma as raw joint units. This is a proposed adaptation,
  not a verified implementation match or a measured improvement.
- Prioritize this inexpensive ablation separately from adding current state;
  compare fresh/stale tactile under matched prefixes and per-position correction
  gains. Prefix perturbation does not supply missing current-state information
  or remove the old-x_split distribution gap. Official code is announced for
  December on the project page as of this review.
- Sources: https://research.nvidia.com/labs/gear/gr00t-2/ and
  https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf

### Removing obsolete indexed RTC code

- The active model/config/Observation no longer contain `use_action_index_condition`,
  the three index projections, learned state-role embeddings, `action_index`, or
  a second `chunk_start_state` tensor. The one state tensor is the chunk-start
  reference. `Observation.index` only determines the current clean prefix.
- `_preprocess_observation` returns named fields, replacing the old positional
  tuple protocol. `build_rtc_prefix_mask`, per-action flow times, and one clean
  constraint applied at every Euler step are the only RTC mask path. The dead
  static-state-prefill attention helper and its arguments have been removed.
- The inference wrapper's ordinary `infer()` no longer accepts indexed state/RTC
  arguments; use `infer_tactile_rtc()` and `FTP1DaimonTactileRTCPolicy` for updates.
  The server rejects non-tactile-RTC checkpoints, and the plotting script now
  exposes only current tactile RTC replay and robot/contact plots. Its options are
  `--data_dir`, `--episode`, `--sample_index`, `--chunk_stride`, `--max_chunks`,
  `--host`, `--port`, `--image_size`, `--prompt`, `--tactile_update_steps`,
  `--rtc_delay_steps`, and `--output`.
- Removed obsolete `train_daimon_ftp1.sh`, `train_daimon_ftp1_e2e.sh`, and indexed
  smoke-test commands, together with their feature-specific tests. Active
  entrypoints are `train_daimon_tactile_rtc.sh` / `train_daimon_ftp1_mix.sh`, the
  two-node mix launcher, `serve_ftp1_daimon_policy.py`, and
  `eval_daimon_tactile_rtc.py`. MEM dataset debugging now uses raw RTC recordings
  and `--index`; synthetic MEM mode is unchanged.
- A meta-device compatibility audit checked all 1113 tensors in the real v16
  checkpoint 40000: parameter names and shapes match. The shared/tied embedding
  alias omitted by SafeTensors and separately stored HPT tokenizer weights are
  accounted for. Old JSON's removed false index flag is filtered by the existing
  dataclass config loader. This cleanup does not require new normalization or
  prevent resuming a v16 checkpoint. Old indexed-policy inference is unsupported;
  legacy weights may still be used solely by guarded name/shape initialization.

## Environment compatibility

FTP1's patched model stack uses `transformers==4.53.2`, which requires `huggingface-hub<1.0`; the repository lock selects `huggingface-hub==0.36.2`. A separately installed `lerobot==0.5.0` asks for hub >=1.0 and cannot share that dependency set. The default Daimon `episode_cache` backend does not import LeRobot, but using `daimon_video_backend=lerobot` requires installing the repository-pinned LeRobot revision in a compatible environment. Treat old checked-in Daimon assets whose snapshot/config still says nine tactile frames as incompatible and regenerate them before training.


## Git branch for this Dyna RTC checkout (2026-12-04)

This checkout is `/workspace/mnt/lingao/model_code/ftp1-policy-dyna-rtc`. Its
current late-tactile RTC code is saved on the independent `dyna-rtc` branch of
`gaolin1/ftp1-policy` on Gitee. The branch starts from the old `vtla_realtime`
commit `a7c3daf`; the accumulated source, launchers, assets and existing
documentation changes are committed together as this version's snapshot.

The sibling `ftp1-policy-fs` directory is a different implementation, stored on
`ftp-vtla-fs-v2`. Keep these checkout and branch mappings distinct when uploading
either version. A new snapshot branch should retain the previous branch history.

The root `.gitignore` excludes Python caches, model weights and generated run
outputs. Keep normalization JSON and maintained diagrams under `assets/` tracked.
For this machine, direct Gitee SSH connections timed out; a command-scoped SSH
HTTP CONNECT proxy using the existing `HTTPS_PROXY` worked. Preserve the remote
repository and host-key checking when choosing that transport.
