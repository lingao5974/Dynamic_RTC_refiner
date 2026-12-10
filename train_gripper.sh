#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
config_file="${TRAIN_CONFIG:-${REPO_ROOT}/.env.train}"
if [[ -f "${config_file}" ]]; then
  set -a
  source "${config_file}"
  set +a
fi
if [[ -z "${DATA_DIRS:-}${DATA_DIR:-}" ]]; then
  echo "请复制 .env.train.example 为 .env.train，填写 LeRobot 数据路径。" >&2
  exit 2
fi

exp_name="${EXP_NAME:-chip_new_data_30k}"
run_dir="${RUN_DIR:-${REPO_ROOT}/checkpoints/${exp_name}}"
steps="${NUM_TRAIN_STEPS:-30000}"
if [[ ! "${steps}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_TRAIN_STEPS 必须是正整数。" >&2
  exit 2
fi
export VTLA_CHECKPOINT_DIR="${VTLA_CHECKPOINT_DIR:-${run_dir}/vla/${CONFIG_NAME:-dynamic_rtc_refiner}/${exp_name}/$((steps - 1))}"
export OUTPUT_DIR="${OUTPUT_DIR:-${run_dir}/gripper}"
export CACHE_DIR="${CACHE_DIR:-${run_dir}/gripper_cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "${CUDA_VISIBLE_DEVICES}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-${#visible_devices[@]}}"
export BATCH_SIZE="${GRIPPER_BATCH_SIZE:-${BATCH_SIZE:-320}}"
export EPOCHS="${GRIPPER_EPOCHS:-${EPOCHS:-100}}"
if [[ "${DRY_RUN:-false}" != true && ! -f "${VTLA_CHECKPOINT_DIR}/model.safetensors" ]]; then
  echo "VLA 权重不存在：${VTLA_CHECKPOINT_DIR}。请先完成 VLA 训练，或设置 VTLA_CHECKPOINT_DIR。" >&2
  exit 2
fi
exec bash scripts/train_gripper.sh "$@"
