#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

python_bin="${PYTHON_BIN:-python}"

# 和 train_daimon_ftp1_mix.sh 一样，可以直接在这里维护 LeRobot 数据集列表。
# 也可以在启动时通过逗号分隔的 DATA_DIRS，或单个 DATA_DIR/LEROBOT_DATA_DIR 覆盖。
LEROBOT_DATA_DIRS=(
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0624_banana"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0704_banana"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0705_banana"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0706_banana"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0709_banana"
    "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0629_garbage_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0707_garbage_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0708_garbage_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0711_garbage_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0604_grape"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0713_grape"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0716_grape"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0718_grape"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0719_grape"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0720_cherry_tomato"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0722_cherry_tomato"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0723_cherry_tomato"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0725_cherry_tomato"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0727_senbei"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0729_senbei"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0801_senbei_1"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0801_senbei_2"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0728_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0730_bag"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0731_bag_1"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0731_bag_2"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0803_chips"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0804_chips_1"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0804_chips_2"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_1"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_2"
    # # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0806_chips"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0805_chips_tang"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0806_chips_tang"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0807_chips_tang_1"
    # "/train21/sppro/permanent/lingao/sl_tactile_lerobot_force_pos/0807_chips_tang_2"
)

# 实时模块使用已经完成的 VTLA checkpoint。可以给具体数字 step，也可以给实验父目录，
# 父目录会自动选择最新的完整数字 step。VTLA_CHECKPOINT_DIR 可覆盖这个默认值。
default_vtla_checkpoint_dir="/b3-mix07/sppro/permanent/lingao/checkpoints/ftp_0817/ftp1/daimon_ftp1_lerobot_relative_no_force_v1/115000"
vtla_checkpoint_dir="${VTLA_CHECKPOINT_DIR-${default_vtla_checkpoint_dir}}"

# OUTPUT_DIR 可覆盖实时模块 checkpoint 的默认输出目录。
default_output_dir="/b3-mix07/sppro/permanent/lingao/checkpoints/daimon_realtime_gripper_v1"
output_dir="${OUTPUT_DIR-${default_output_dir}}"

cuda_visible_devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="${cuda_visible_devices}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/b3-mix03/sppro/permanent/lingao/checkpoint/openpi}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"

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

data_dirs=()
if [ -n "${DATA_DIRS:-}" ]; then
  IFS=',' read -r -a data_dirs_array <<< "${DATA_DIRS}"
  for data_dir_item in "${data_dirs_array[@]}"; do
    data_dir_item="$(trim_spaces "${data_dir_item}")"
    if [ -n "${data_dir_item}" ]; then
      data_dirs+=("${data_dir_item}")
    fi
  done
elif [ -n "${DATA_DIR:-${LEROBOT_DATA_DIR:-}}" ]; then
  data_dirs+=("$(trim_spaces "${DATA_DIR:-${LEROBOT_DATA_DIR}}")")
else
  data_dirs=("${LEROBOT_DATA_DIRS[@]}")
fi

if [ "${#data_dirs[@]}" -eq 0 ]; then
  echo "No LeRobot dataset path configured. Set DATA_DIRS/DATA_DIR or edit LEROBOT_DATA_DIRS." >&2
  exit 1
fi
if [ -z "$(trim_spaces "${vtla_checkpoint_dir}")" ]; then
  echo "VTLA checkpoint path is empty. Set VTLA_CHECKPOINT_DIR or edit default_vtla_checkpoint_dir." >&2
  exit 1
fi
if [ -z "$(trim_spaces "${output_dir}")" ]; then
  echo "Realtime output path is empty. Set OUTPUT_DIR or edit default_output_dir." >&2
  exit 1
fi

num_gpus="${NUM_GPUS:-$(count_visible_cuda_devices "${cuda_visible_devices}")}"
batch_size="${BATCH_SIZE:-${num_gpus}}"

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
if [ "${num_gpus}" -lt 1 ] || [ "${batch_size}" -lt 1 ]; then
  echo "NUM_GPUS and BATCH_SIZE must both be >= 1." >&2
  exit 1
fi
if [ "${num_gpus}" -gt 1 ] && [ $((batch_size % num_gpus)) -ne 0 ]; then
  echo "BATCH_SIZE=${batch_size} must be divisible by NUM_GPUS=${num_gpus} for DDP." >&2
  exit 1
fi

train_args=(
  scripts/train_ftp1_realtime_gripper.py
  --vtla_checkpoint_dir "${vtla_checkpoint_dir}"
  --output_dir "${output_dir}"
  --data_dirs "${data_dirs[@]}"
  # 以下数据和 VTLA 输入契约与 train_daimon_ftp1_mix.sh 保持一致。
  # Python 入口会与 VTLA checkpoint 的 train_config.json 逐项核对，防止静默错配。
  --repo_id "daimon_joint_gripper_relative_no_force_v1"
  --domain_name "${DOMAIN_NAME:-daimon}"
  --image_size 224
  --input_tactile_history_frames 9
  --tactile_modality defm
  --tactile_sensor_name daimon
  --current_subframe 0
  --max_episode_cache_size "${MAX_EPISODE_CACHE_SIZE:-4}"
  --daimon_video_backend "${DAIMON_VIDEO_BACKEND:-lerobot}"
  --lerobot_video_tolerance_s "${LEROBOT_VIDEO_TOLERANCE_S:-0.02}"
  --lerobot_video_backend "${LEROBOT_VIDEO_BACKEND:-pyav}"
  --single_arm_action_rep_dim 48
  --reserved_action_dim 15
  --action_joint_rep relative
  # 实时 planner 只取 VTLA 编码后的最近 3 帧触觉 token；原始 VTLA 输入仍为上面的 9 帧。
  --tactile_history_frames "${PLANNER_TACTILE_HISTORY_FRAMES:-3}"
  --num_train_steps "${NUM_TRAIN_STEPS:-100000}"
  --batch_size "${batch_size}"
  --num_workers "${NUM_WORKERS:-0}"
  --learning_rate "${LEARNING_RATE:-1e-4}"
  --save_interval "${SAVE_INTERVAL:-10000}"
  --log_interval "${LOG_INTERVAL:-1000}"
  --num_inference_steps "${NUM_INFERENCE_STEPS:-10}"
)

if [ "${num_gpus}" -gt 1 ]; then
  "${python_bin}" -m torch.distributed.run --standalone --nproc_per_node "${num_gpus}" "${train_args[@]}"
else
  "${python_bin}" "${train_args[@]}" --device "${DEVICE:-cuda:0}"
fi
