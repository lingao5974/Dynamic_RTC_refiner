#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

repo_id="daimon_joint_gripper_relative_no_force_v1"
current_time="$(date +%Y%m%d)"
exp_name="${EXP_NAME:-daimon_ftp1_mix_2node_16gpu_bs384_${current_time}}"
conda_root="${CONDA_ROOT:-/workspace/mnt/lingao/conda}"
conda_env_path="${CONDA_ENV_PATH:-${conda_root}/envs/ftp_policy}"
conda_init_script="${conda_root}/etc/profile.d/conda.sh"
if [ ! -f "${conda_init_script}" ]; then
  echo "Conda initialization script not found: ${conda_init_script}. Set CONDA_ROOT=/path/to/conda." >&2
  exit 1
fi
if [ ! -x "${conda_env_path}/bin/python" ]; then
  echo "Conda environment Python not found: ${conda_env_path}/bin/python. Set CONDA_ENV_PATH=/path/to/env." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${conda_init_script}"
conda activate "${conda_env_path}"

python_bin="${PYTHON_BIN:-${conda_env_path}/bin/python}"
if [ ! -x "${python_bin}" ]; then
  echo "Python executable is not available: ${python_bin}" >&2
  exit 1
fi
echo "Using conda environment: ${conda_env_path} (${python_bin})"

# 在这里直接写 LeRobot 数据集路径。
# 必须和 compute_norm_stats_daimon.sh 中使用的数据集列表保持一致。
LEROBOT_DATA_DIRS=(
    "/workspace/mnt/lingao/sl_tactile_lerobot/0629_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0707_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0708_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0711_garbage_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0604_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0713_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0716_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0718_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0719_grape"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0720_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0722_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0723_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0725_cherry_tomato"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0727_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0729_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0730_senbei"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0801_senbei_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0801_senbei_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0728_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0730_bag"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0731_bag_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0731_bag_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0805_chips_tang"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0806_chips_tang"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0807_chips_tang_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0807_chips_tang_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0819_chips_tang_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0819_chips_tang_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0820_chips_tang_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0820_chips_tang_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0810_disposable_cup_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0810_disposable_cup_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0811_disposable_cup_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0811_disposable_cup_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_disposable_cup"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0820_disposable_cup_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0820_disposable_cup_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_egg_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0812_egg_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0813_egg_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0813_egg_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0814_egg"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0814_egg_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0815_fries"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0816_fries"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0817_fries_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0817_fries_2"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0818_fries_1"
    "/workspace/mnt/lingao/sl_tactile_lerobot/0818_fries_2"
)

checkpoint_base_dir="${CHECKPOINT_BASE_DIR:-/workspace/mnt/lingao/code/checkpoints/ftp}"
assets_base_dir="${ASSETS_BASE_DIR:-/workspace/mnt/lingao/model_code/ftp1-policy/assets}"
cuda_visible_devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
nnodes="${NNODES:-2}"
node_rank="${RANK:-${NODE_RANK:-0}}"
master_addr="${MASTER_ADDR:-127.0.0.1}"
master_port="${MASTER_PORT:-29500}"
rdzv_timeout="${RDZV_TIMEOUT:-3600}"
distributed_timeout="${TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-${rdzv_timeout}}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/workspace/mnt/lingao/code/checkpoints/openpi}"
export CUDA_VISIBLE_DEVICES="${cuda_visible_devices}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"
export TORCH_DISTRIBUTED_TIMEOUT_SECONDS="${distributed_timeout}"

batch_size="${BATCH_SIZE:-384}"
num_train_steps="${NUM_TRAIN_STEPS:-80000}"
log_interval="${LOG_INTERVAL:-100}"
val_interval="${VAL_INTERVAL:-40000}"
save_interval="${SAVE_INTERVAL:-10000}"
keep_period="${KEEP_PERIOD:-10000}"
max_episode_cache_size="${MAX_EPISODE_CACHE_SIZE:-4}"
daimon_video_backend="${DAIMON_VIDEO_BACKEND:-lerobot}"
lerobot_video_tolerance_s="${LEROBOT_VIDEO_TOLERANCE_S:-0.02}"
lerobot_video_backend="${LEROBOT_VIDEO_BACKEND:-pyav}"
use_episode_batch_sampler="${USE_EPISODE_BATCH_SAMPLER:-false}"
num_workers="${NUM_WORKERS:-8}"
val_num_workers="${VAL_NUM_WORKERS:-0}"
use_torch_compile="${USE_TORCH_COMPILE:-false}"
use_wandb="${USE_WANDB:-false}"
resume="${RESUME:-false}"
overwrite="${OVERWRITE:-false}"
freeze_vlm="${FREEZE_VLM:-false}"
enable_file_log="${ENABLE_FILE_LOG:-true}"
allow_random_init="${ALLOW_RANDOM_INIT:-false}"
allow_daimon_layout_migration="${ALLOW_DAIMON_LAYOUT_MIGRATION:-true}"
# The default legacy checkpoint is used only through guarded layout migration;
# its optimizer and normalization state are not restored.
default_pytorch_weight_path="/workspace/mnt/lingao/code/checkpoints/ftp_0831/ftp1/daimon_ftp1_lerobot_relative_no_force_v2/120000"
pytorch_weight_path="${PYTORCH_WEIGHT_PATH-${default_pytorch_weight_path}}"

trim_spaces() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "${value}"
}

count_visible_cuda_devices() {
  local devices
  local count
  devices="$(trim_spaces "$1")"
  if [ -z "${devices}" ]; then
    printf '1'
    return
  fi
  IFS=',' read -r -a cuda_device_array <<< "${devices}"
  count=0
  for cuda_device_item in "${cuda_device_array[@]}"; do
    cuda_device_item="$(trim_spaces "${cuda_device_item}")"
    if [ -n "${cuda_device_item}" ]; then
      count=$((count + 1))
    fi
  done
  if [ "${count}" -eq 0 ]; then
    count=1
  fi
  printf '%s' "${count}"
}

num_gpus="${GPUS_PER_NODE:-${NUM_GPUS:-$(count_visible_cuda_devices "${cuda_visible_devices}")}}"

case "${num_gpus}" in
  ''|*[!0-9]*)
    echo "NUM_GPUS must be a positive integer, got: ${num_gpus}" >&2
    exit 1
    ;;
esac

case "${batch_size}" in
  ''|*[!0-9]*)
    echo "BATCH_SIZE must be a positive integer, got: ${batch_size}" >&2
    exit 1
    ;;
esac

if [ "${num_gpus}" -lt 1 ]; then
  echo "NUM_GPUS must be >= 1, got: ${num_gpus}" >&2
  exit 1
fi

visible_gpu_count="$(count_visible_cuda_devices "${cuda_visible_devices}")"
if [ "${visible_gpu_count}" -ne "${num_gpus}" ]; then
  echo "CUDA_VISIBLE_DEVICES exposes ${visible_gpu_count} GPUs, but GPUS_PER_NODE/NUM_GPUS=${num_gpus}." >&2
  exit 1
fi

case "${nnodes}" in
  ''|*[!0-9]*)
    echo "NNODES must be a positive integer, got: ${nnodes}" >&2
    exit 1
    ;;
esac

case "${node_rank}" in
  ''|*[!0-9]*)
    echo "NODE_RANK must be a non-negative integer, got: ${node_rank}" >&2
    exit 1
    ;;
esac

case "${rdzv_timeout}" in
  ''|*[!0-9]*)
    echo "RDZV_TIMEOUT must be a positive integer, got: ${rdzv_timeout}" >&2
    exit 1
    ;;
esac

case "${distributed_timeout}" in
  ''|*[!0-9]*)
    echo "TORCH_DISTRIBUTED_TIMEOUT_SECONDS must be a positive integer, got: ${distributed_timeout}" >&2
    exit 1
    ;;
esac

case "${master_port}" in
  ''|*[!0-9]*)
    echo "MASTER_PORT must be an integer in [1, 65535], got: ${master_port}" >&2
    exit 1
    ;;
esac

if [ "${rdzv_timeout}" -lt 1 ]; then
  echo "RDZV_TIMEOUT must be >= 1, got: ${rdzv_timeout}" >&2
  exit 1
fi

if [ "${distributed_timeout}" -lt 1 ]; then
  echo "TORCH_DISTRIBUTED_TIMEOUT_SECONDS must be >= 1, got: ${distributed_timeout}" >&2
  exit 1
fi

if [ "${master_port}" -lt 1 ] || [ "${master_port}" -gt 65535 ]; then
  echo "MASTER_PORT must be in [1, 65535], got: ${master_port}" >&2
  exit 1
fi

if [ "${nnodes}" -lt 1 ]; then
  echo "NNODES must be >= 1, got: ${nnodes}" >&2
  exit 1
fi

if [ "${node_rank}" -ge "${nnodes}" ]; then
  echo "NODE_RANK=${node_rank} must be smaller than NNODES=${nnodes}." >&2
  exit 1
fi

if [ "${nnodes}" -gt 1 ] && [ -z "${master_addr}" ]; then
  echo "MASTER_ADDR must be set for multi-node training." >&2
  exit 1
fi

if [ "${nnodes}" -gt 1 ]; then
  case "${master_addr}" in
    127.0.0.1|localhost|::1|0.0.0.0)
      echo "MASTER_ADDR=${master_addr} is not a worker-reachable rank-0 address." >&2
      echo "Set MASTER_ADDR to the rank-0 node's reachable IP for multi-node training." >&2
      exit 1
      ;;
  esac
fi

if [ "${batch_size}" -lt 1 ]; then
  echo "BATCH_SIZE must be >= 1, got: ${batch_size}" >&2
  exit 1
fi

world_size=$((nnodes * num_gpus))
if [ "${world_size}" -gt 1 ] && [ $((batch_size % world_size)) -ne 0 ]; then
  echo "BATCH_SIZE=${batch_size} must be divisible by world size ${world_size} (NNODES=${nnodes} * NUM_GPUS=${num_gpus}) for DDP." >&2
  exit 1
fi

echo "Launching Daimon FTP1: node_rank=${node_rank}/${nnodes}, gpus_per_node=${num_gpus}, world_size=${world_size}"
echo "Rendezvous: ${master_addr}:${master_port}, rdzv_timeout=${rdzv_timeout}s, collective_timeout=${distributed_timeout}s, global_batch=${batch_size}"

if [ "${nnodes}" -gt 1 ] && [ "${ENABLE_NCCL_SETUP:-true}" = "true" ]; then
  setup_nccl_script="${SETUP_NCCL_SCRIPT:-${SCRIPT_DIR}/setup_nccl.sh}"
  if [ ! -f "${setup_nccl_script}" ]; then
    echo "NCCL setup script not found: ${setup_nccl_script}" >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${setup_nccl_script}"
fi

if [ "${resume}" = "true" ] && [ "${overwrite}" = "true" ]; then
  echo "RESUME=true and OVERWRITE=true cannot be used together." >&2
  exit 1
fi

if [ "${resume}" = "true" ] && [ -n "${pytorch_weight_path}" ]; then
  echo "RESUME=true cannot be used with PYTORCH_WEIGHT_PATH. Resume uses the existing checkpoint." >&2
  exit 1
fi

if [ "${resume}" != "true" ] && [ -z "${pytorch_weight_path}" ] && [ "${allow_random_init}" != "true" ]; then
  echo "Fresh two-node training requires a PYTORCH_WEIGHT_PATH initialization source." >&2
  echo "Set ALLOW_RANDOM_INIT=true only when training the entire model from random initialization is intentional." >&2
  exit 1
fi

DATA_ARGS=()
if [ -n "${DATA_DIRS:-}" ]; then
  IFS=',' read -r -a data_dirs_array <<< "${DATA_DIRS}"
  DATA_ARGS+=(--data_dirs)
  for data_dir_item in "${data_dirs_array[@]}"; do
    data_dir_item="$(trim_spaces "${data_dir_item}")"
    if [ -n "${data_dir_item}" ]; then
      DATA_ARGS+=("${data_dir_item}")
    fi
  done
else
  if [ -n "${DATA_DIR:-${LEROBOT_DATA_DIR:-}}" ]; then
    DATA_ARGS+=(--data_dir="$(trim_spaces "${DATA_DIR:-${LEROBOT_DATA_DIR}}")")
  elif [ "${#LEROBOT_DATA_DIRS[@]}" -eq 1 ]; then
    DATA_ARGS+=(--data_dir="${LEROBOT_DATA_DIRS[0]}")
  else
    DATA_ARGS+=(--data_dirs "${LEROBOT_DATA_DIRS[@]}")
  fi
fi

checkpoint_dir="${checkpoint_base_dir}/ftp1/${exp_name}"
# Only rank 0 owns the fresh-run directory guard. A worker may reach this check
# after rank 0 has already created the shared checkpoint directory.
if [ "${node_rank}" -eq 0 ] && [ -d "${checkpoint_dir}" ] && [ "${resume}" != "true" ] && [ "${overwrite}" != "true" ]; then
  echo "Checkpoint directory already exists: ${checkpoint_dir}" >&2
  echo "Set RESUME=true to continue it, OVERWRITE=true to replace it, or EXP_NAME=<new_name> for a new run." >&2
  exit 1
fi

TRAIN_ARGS=(
  ftp1
  --exp_name=${exp_name}
  --repo_id=${repo_id}
  --checkpoint_base_dir=${checkpoint_base_dir}
  --assets_base_dir=${assets_base_dir}
  "${DATA_ARGS[@]}"
  --image_size=224
  --tactile_history_frames=6
  --tactile_modality=defm
  --tactile_sensor_name=daimon
  --max-episode-cache-size=${max_episode_cache_size}
  --daimon-video-backend=${daimon_video_backend}
  --lerobot-video-tolerance-s=${lerobot_video_tolerance_s}
  --batch_size=${batch_size}
  --model.action_horizon=30
  --single_arm_action_rep_dim=48
  --reserved_action_dim=15
  --action_down_sample_steps=1
  --num_train_steps=${num_train_steps}
  --log_interval=${log_interval}
  --val_interval=${val_interval}
  --val_ratio=0.001
  --save_interval=${save_interval}
  --keep_period=${keep_period}
  --num_workers=${num_workers}
  --val_num_workers=${val_num_workers}
  --use_val_dataset
  --create_train_val_split
  --norm_type=zscore
  --norm_image_tactile_mode=image_norm
  --pytorch_training_precision=bfloat16
  --model.state_input_mode=adarms
  --model.tactile_expert_variant=gemma_small
  --model.use_tactile_input
  --model.tactile_temporal_fusion
  --model.tactile_history_frames=6
  --model.use_action_index_condition
  --model.tactile_tokenizer_config.no_load_t3_pretrained_checkpoint
  --model.tactile_tokenizer_config.no_frozen_shared_chunk
  --proprioception_pose_rep=relative
  --action_pose_rep=relative
  --proprioception_joint_rep=abs
  --action_joint_rep=relative
  --lr_schedule.warmup_steps=500
  --lr_schedule.peak_lr=5e-5
  --lr_schedule.decay_steps=${num_train_steps}
  --lr_schedule.decay_lr=5e-6
  --optimizer.b1=0.9
  --optimizer.b2=0.95
  --optimizer.eps=1e-8
  --optimizer.weight_decay=1e-10
  --optimizer.clip_gradient_norm=1.0
  --lr_decay_till_end
  --ema_decay=0.99
)

if [ "${use_wandb}" = "true" ]; then
  TRAIN_ARGS+=(--wandb_enabled)
else
  TRAIN_ARGS+=(--no-wandb_enabled)
fi

if [ "${use_torch_compile}" = "true" ]; then
  TRAIN_ARGS+=(--use_torch_compile)
else
  TRAIN_ARGS+=(--no-use_torch_compile)
fi

if [ "${use_episode_batch_sampler}" = "true" ]; then
  TRAIN_ARGS+=(--use-episode-batch-sampler)
else
  TRAIN_ARGS+=(--no-use-episode-batch-sampler)
fi

if [ "${resume}" = "true" ]; then
  TRAIN_ARGS+=(--resume)
else
  TRAIN_ARGS+=(--no-resume)
fi

if [ "${overwrite}" = "true" ]; then
  TRAIN_ARGS+=(--overwrite)
else
  TRAIN_ARGS+=(--no-overwrite)
fi

if [ "${freeze_vlm}" = "true" ]; then
  TRAIN_ARGS+=(--freeze_vlm_branch)
else
  TRAIN_ARGS+=(--no-freeze_vlm_branch)
fi

if [ "${allow_daimon_layout_migration}" = "true" ]; then
  TRAIN_ARGS+=(--allow_daimon_layout_migration)
else
  TRAIN_ARGS+=(--no-allow_daimon_layout_migration)
fi

if [ -n "${pytorch_weight_path}" ]; then
  TRAIN_ARGS+=(--pytorch_weight_path=${pytorch_weight_path})
fi

if [ -n "${lerobot_video_backend}" ]; then
  TRAIN_ARGS+=(--lerobot_video_backend=${lerobot_video_backend})
fi

RUN_CMD=()
if [ "${world_size}" -gt 1 ] && [ "${nnodes}" -eq 1 ]; then
  RUN_CMD=(
    "${python_bin}" -m torch.distributed.run
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${num_gpus}" \
    scripts/lerobot_train_ftp1_pytorch.py "${TRAIN_ARGS[@]}"
  )
elif [ "${world_size}" -gt 1 ]; then
  RUN_CMD=(
    "${python_bin}" -m torch.distributed.run
    --nnodes="${nnodes}" \
    --nproc_per_node="${num_gpus}" \
    --node_rank="${node_rank}" \
    --master_addr="${master_addr}" \
    --master_port="${master_port}" \
    --rdzv-conf="timeout=${rdzv_timeout}" \
    scripts/lerobot_train_ftp1_pytorch.py "${TRAIN_ARGS[@]}"
  )
else
  RUN_CMD=("${python_bin}" scripts/lerobot_train_ftp1_pytorch.py "${TRAIN_ARGS[@]}")
fi

if [ "${DRY_RUN:-false}" = "true" ]; then
  printf 'Dry-run command:'
  printf ' %q' "${RUN_CMD[@]}"
  printf '\n'
  exit 0
fi

if [ "${enable_file_log}" = "true" ]; then
  log_dir="${LOG_DIR:-${checkpoint_base_dir}/ftp1/_logs/${exp_name}}"
  mkdir -p "${log_dir}"
  log_timestamp="$(date +%Y%m%d_%H%M%S)"
  if [ "${nnodes}" -gt 1 ]; then
    default_log_file="${log_dir}/train_${log_timestamp}_node${node_rank}.log"
  else
    default_log_file="${log_dir}/train_${log_timestamp}.log"
  fi
  log_file="${LOG_FILE:-${default_log_file}}"
  echo "Writing training log to: ${log_file}"
  echo "Command: ${RUN_CMD[*]}" | tee "${log_file}"
  "${RUN_CMD[@]}" 2>&1 | tee -a "${log_file}"
else
  "${RUN_CMD[@]}"
fi
