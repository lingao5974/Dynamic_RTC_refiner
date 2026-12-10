#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
resume_requested=false
if [[ "$#" -gt 0 ]]; then
  case "$1" in
    --resume) resume_requested=true ;;
    --help) echo '用法：bash train_vla.sh [--resume]；参数配置在 .env.train。'; exit 0 ;;
    *) echo '用法：bash train_vla.sh [--resume]' >&2; exit 2 ;;
  esac
  shift
fi
if [[ "$#" -ne 0 ]]; then
  echo '用法：bash train_vla.sh [--resume]' >&2
  exit 2
fi
config_file="${TRAIN_CONFIG:-${REPO_ROOT}/.env.train}"
if [[ -f "${config_file}" ]]; then
  set -a
  source "${config_file}"
  set +a
fi
if [[ -z "${DATA_DIRS:-}${DATA_DIR:-}" ]]; then
  echo "请复制 .env.train.example 为 .env.train，填写数据和初始权重路径。" >&2
  exit 2
fi

export EXP_NAME="${EXP_NAME:-chip_new_data_100k}"
export RUN_DIR="${RUN_DIR:-${REPO_ROOT}/checkpoints/${EXP_NAME}}"
export ASSETS_BASE_DIR="${ASSETS_BASE_DIR:-${RUN_DIR}/assets}"
export CHECKPOINT_BASE_DIR="${CHECKPOINT_BASE_DIR:-${RUN_DIR}/vla}"
export NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-100000}"
export BATCH_SIZE="${VLA_BATCH_SIZE:-${BATCH_SIZE:-184}}"
export RESUME="${RESUME:-false}"
if [[ "${resume_requested}" == true ]]; then export RESUME=true; fi
if [[ "${RESUME}" == true ]]; then
  # The experiment checkpoint supplies weights and optimizer on resume.
  unset PYTORCH_WEIGHT_PATH VLM_PRETRAINED_PATH
fi

checkpoint_dir="${CHECKPOINT_BASE_DIR}/${CONFIG_NAME:-dynamic_rtc_refiner}/${EXP_NAME}"
norm_dir="${ASSETS_BASE_DIR}/${CONFIG_NAME:-dynamic_rtc_refiner}/${REPO_ID:-daimon_tactile_rtc}"
if [[ "${DRY_RUN:-false}" != true ]]; then
  if [[ ! -f "${norm_dir}/norm_params_snapshot.json" ]]; then
    echo "缺少归一化统计：${norm_dir}。请先执行 bash compute_norm_stats.sh。" >&2
    exit 2
  fi
  if [[ -n "${PYTORCH_WEIGHT_PATH:-}" && ! -e "${PYTORCH_WEIGHT_PATH}" ]]; then
    echo "初始权重路径不存在：${PYTORCH_WEIGHT_PATH}。请修改 .env.train。" >&2
    exit 2
  fi
  if [[ -d "${checkpoint_dir}" && "${RESUME}" != true && "${OVERWRITE:-false}" != true ]]; then
    echo "实验目录已存在：${checkpoint_dir}。请更换 EXP_NAME，或使用原实验的续训设置。" >&2
    exit 2
  fi
  if [[ "${RESUME}" == true && ! -d "${checkpoint_dir}" ]]; then
    echo "续训实验不存在：${checkpoint_dir}。请保持原来的 RUN_DIR 和 EXP_NAME。" >&2
    exit 2
  fi
fi
exec bash scripts/train_vla.sh
