#!/usr/bin/env bash
# 只计算归一化；修改下方配置区后运行：bash compute_norm_stats.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# ==================== 配置区 ====================
DATASET_DIRS=(
  "/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/1208_chip_SL01"
  "/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/1208_chip_SL02"
  "/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/1209_chip_SL01"
  "/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/1209_chip_SL02"
)
# 与 train_vla.sh 保持相同的 RUN_DIR、数据列表和 VAL_RATIO。
RUN_DIR="/workspace/mnt/lingao/checkpoints/dynamic_rtc_refiner/chip_1208_1209_sl01_sl02_b184_100k_20261210_220326"
NORM_BATCH_SIZE=256
NORM_NUM_WORKERS=0
NORM_SAMPLE_RATIO=1.0
VAL_RATIO=0.01
# ==================== 执行区 ====================

if [[ "$#" -gt 0 ]]; then
  if [[ "$#" == 1 && "$1" == --help ]]; then
    echo '用法：bash compute_norm_stats.sh；参数在本文件顶部配置区。'
    exit 0
  fi
  echo '用法：bash compute_norm_stats.sh' >&2
  exit 2
fi
export DATA_DIRS="$(IFS=,; printf '%s' "${DATASET_DIRS[*]}")"
export ASSETS_BASE_DIR="${RUN_DIR}/assets"
export CONFIG_NAME=dynamic_rtc_refiner REPO_ID=daimon_tactile_rtc
export NORM_BATCH_SIZE NORM_NUM_WORKERS NORM_SAMPLE_RATIO VAL_RATIO
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/workspace/mnt/lingao/checkpoints/pretrained/openpi}"
exec bash scripts/compute_norm_stats.sh
