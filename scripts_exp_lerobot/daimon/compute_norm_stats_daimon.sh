#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

repo_id="daimon_joint_gripper_relative_no_force_v1"
python_bin="${PYTHON_BIN:-python}"

# 在这里直接写 LeRobot 数据集路径。
# 单数据集：保留一行即可。
# 多数据集：继续往数组里追加路径，每个数据集都应是 LeRobot 根目录。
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

assets_base_dir="${ASSETS_BASE_DIR:-/b3-mix07/sppro/permanent/lingao/ftp1-policy/ftp1-policy/assets}"
daimon_video_backend="${DAIMON_VIDEO_BACKEND:-lerobot}"
lerobot_video_tolerance_s="${LEROBOT_VIDEO_TOLERANCE_S:-0.02}"
lerobot_video_backend="${LEROBOT_VIDEO_BACKEND:-pyav}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/b3-mix07/sppro/permanent/lingao/ftp1-policy/ftp1-policy/openpi}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"

DATA_ARGS=()
if [ -n "${DATA_DIRS:-}" ]; then
  IFS=',' read -r -a data_dirs_array <<< "${DATA_DIRS}"
  DATA_ARGS+=(--data_dirs)
  for data_dir_item in "${data_dirs_array[@]}"; do
    if [ -n "${data_dir_item}" ]; then
      DATA_ARGS+=("${data_dir_item}")
    fi
  done
else
  if [ -n "${DATA_DIR:-${LEROBOT_DATA_DIR:-}}" ]; then
    DATA_ARGS+=(--data_dir="${DATA_DIR:-${LEROBOT_DATA_DIR}}")
  elif [ "${#LEROBOT_DATA_DIRS[@]}" -eq 1 ]; then
    DATA_ARGS+=(--data_dir="${LEROBOT_DATA_DIRS[0]}")
  else
    DATA_ARGS+=(--data_dirs "${LEROBOT_DATA_DIRS[@]}")
  fi
fi

COMPUTE_ARGS=(
  --repo_id=${repo_id}
  --assets_base_dir=${assets_base_dir}
  "${DATA_ARGS[@]}"
  --image_size=224
  --tactile_history_frames=9
  --tactile_modality=defm
  --tactile_sensor_name=daimon
  --current_subframe=0
  --daimon_video_backend=${daimon_video_backend}
  --lerobot_video_tolerance_s=${lerobot_video_tolerance_s}
  --action_horizon=30
  --single_arm_action_rep_dim=48
  --reserved_action_dim=15
  --proprioception_joint_rep=abs
  --action_joint_rep=relative
  --norm_type=zscore
  --norm_image_tactile_mode=image_norm
  --norm_batch_size=${NORM_BATCH_SIZE:-8}
  --norm_num_workers=${NORM_NUM_WORKERS:-0}
  --norm_sample_ratio=${NORM_SAMPLE_RATIO:-1.0}
  --val_ratio=${VAL_RATIO:-0.001}
)


if [ -n "${lerobot_video_backend}" ]; then
  COMPUTE_ARGS+=(--lerobot_video_backend=${lerobot_video_backend})
fi
"${python_bin}" scripts/daimon_compute_norm_stats.py "${COMPUTE_ARGS[@]}"
