#!/usr/bin/env bash
# Run once for each dataset/configuration, before VLA training.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
if [[ "$#" -gt 0 ]]; then
  if [[ "$#" == 1 && "$1" == --help ]]; then
    echo '用法：bash compute_norm_stats.sh；数据和输出路径配置在 .env.train。'
    exit 0
  fi
  echo '用法：bash compute_norm_stats.sh' >&2
  exit 2
fi
config_file="${TRAIN_CONFIG:-${REPO_ROOT}/.env.train}"
if [[ -f "${config_file}" ]]; then
  set -a
  source "${config_file}"
  set +a
fi
if [[ -z "${DATA_DIRS:-}${DATA_DIR:-}" ]]; then
  echo '请复制 .env.train.example 为 .env.train，填写 LeRobot 数据路径。' >&2
  exit 2
fi
export EXP_NAME="${EXP_NAME:-chip_new_data_100k}"
export RUN_DIR="${RUN_DIR:-${REPO_ROOT}/checkpoints/${EXP_NAME}}"
export ASSETS_BASE_DIR="${ASSETS_BASE_DIR:-${RUN_DIR}/assets}"
exec bash scripts/compute_norm_stats.sh
