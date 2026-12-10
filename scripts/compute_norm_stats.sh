#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

repo_id="${REPO_ID:-daimon_tactile_rtc}"
config_name="${CONFIG_NAME:-dynamic_rtc_refiner}"
python_bin="${PYTHON_BIN:-python}"

# 在这里直接写 LeRobot 数据集路径。
# 单数据集：保留一行即可。
# 多数据集：继续往数组里追加路径，每个数据集都应是 LeRobot 根目录。
LEROBOT_DATA_DIRS=()

assets_base_dir="${ASSETS_BASE_DIR:-${REPO_ROOT}/assets}"
daimon_video_backend="${DAIMON_VIDEO_BACKEND:-episode_cache}"
lerobot_video_tolerance_s="${LEROBOT_VIDEO_TOLERANCE_S:-0.02}"
lerobot_video_backend="${LEROBOT_VIDEO_BACKEND:-pyav}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${HOME}/.cache/openpi}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"

if [[ -z "${DATA_DIR:-}${DATA_DIRS:-}${LEROBOT_DATA_DIR:-}" ]]; then
  echo "Set DATA_DIR=/path/to/raw_episodes or DATA_DIRS=/path/one,/path/two" >&2
  exit 2
fi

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
  "--repo_id=${repo_id}"
  "--config_name=${config_name}"
  "--assets_base_dir=${assets_base_dir}"
  "${DATA_ARGS[@]}"
  --image_size=224
  --tactile_history_frames=6
  --tactile_modality=defm_change
  --tactile_rtc
  --tactile_sensor_name=daimon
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
  --val_ratio=${VAL_RATIO:-0.01}
)


if [ -n "${lerobot_video_backend}" ]; then
  COMPUTE_ARGS+=(--lerobot_video_backend=${lerobot_video_backend})
fi
COMMAND=("${python_bin}" scripts/compute_norm_stats.py "${COMPUTE_ARGS[@]}")
if [[ "${DRY_RUN:-false}" == true ]]; then
  printf 'Dry-run command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi
exec "${COMMAND[@]}"
