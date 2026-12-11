#!/usr/bin/env bash
# 首次训练：bash train_vla.sh；断点续训：bash train_vla.sh --resume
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
# 沿用现有实验目录；目录中的 b184、实验名中的 b240 是历史名称。
RUN_DIR="/workspace/mnt/lingao/checkpoints/dynamic_rtc_refiner/chip_1208_1209_sl01_sl02_b184_100k_20261210_220326"
EXP_NAME="chip_1208_1209_sl01_sl02_b240_100k"
INITIAL_CHECKPOINT="/workspace/mnt/lingao/checkpoints/vtla_fs/from_code/ftp/ftp1/daimon_tactile_rtc_v17_chip_hold_30k/29999"
GPU_IDS="0,1,2,3,4,5,6,7"
BATCH_SIZE=224                 # 全部 GPU 合计；8 卡时每卡 28
NUM_TRAIN_STEPS=100000         # 总训练步数，包含续训前已经完成的步数
NUM_WORKERS=4                 # 每张卡的数据加载进程数
LOG_INTERVAL=10
SAVE_INTERVAL=1000
VAL_INTERVAL=1000
VAL_RATIO=0.01
RESUME=false                  # 或直接使用 --resume
# ==================== 执行区 ====================

if [[ "$#" -gt 0 ]]; then
  case "$1" in
    --resume) RESUME=true ;;
    --help) echo '用法：bash train_vla.sh [--resume]；参数在本文件顶部配置区。'; exit 0 ;;
    *) echo '用法：bash train_vla.sh [--resume]' >&2; exit 2 ;;
  esac
  shift
fi
if [[ "$#" -ne 0 ]]; then
  echo '用法：bash train_vla.sh [--resume]' >&2
  exit 2
fi
export DATA_DIRS="$(IFS=,; printf '%s' "${DATASET_DIRS[*]}")"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
IFS=',' read -r -a gpu_list <<< "${GPU_IDS}"
export NUM_GPUS="${#gpu_list[@]}"
export CONFIG_NAME=dynamic_rtc_refiner REPO_ID=daimon_tactile_rtc
export ASSETS_BASE_DIR="${RUN_DIR}/assets"
export CHECKPOINT_BASE_DIR="${RUN_DIR}/vla"
export EXP_NAME BATCH_SIZE NUM_TRAIN_STEPS NUM_WORKERS
export LOG_INTERVAL SAVE_INTERVAL VAL_INTERVAL VAL_RATIO RESUME
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/workspace/mnt/lingao/checkpoints/pretrained/openpi}"
if [[ "${RESUME}" == true ]]; then
  unset PYTORCH_WEIGHT_PATH VLM_PRETRAINED_PATH
else
  export PYTORCH_WEIGHT_PATH="${INITIAL_CHECKPOINT}"
fi

checkpoint_dir="${CHECKPOINT_BASE_DIR}/${CONFIG_NAME}/${EXP_NAME}"
norm_dir="${ASSETS_BASE_DIR}/${CONFIG_NAME}/${REPO_ID}"
if [[ "${DRY_RUN:-false}" != true ]]; then
  if [[ ! -f "${norm_dir}/norm_params_snapshot.json" ]]; then
    echo '缺少归一化统计。请先检查两个脚本的数据配置，再执行 bash compute_norm_stats.sh。' >&2
    exit 2
  fi
  if [[ "${RESUME}" != true && -n "${INITIAL_CHECKPOINT}" && ! -e "${INITIAL_CHECKPOINT}" ]]; then
    echo "初始权重不存在：${INITIAL_CHECKPOINT}。请修改本文件的 INITIAL_CHECKPOINT。" >&2
    exit 2
  fi
  if [[ -d "${checkpoint_dir}" && "${RESUME}" != true && "${OVERWRITE:-false}" != true ]]; then
    echo '实验目录已存在。继续训练请执行 bash train_vla.sh --resume；新实验请修改 RUN_DIR / EXP_NAME。' >&2
    exit 2
  fi
  if [[ "${RESUME}" == true && ! -d "${checkpoint_dir}" ]]; then
    echo "续训实验不存在：${checkpoint_dir}。请检查本文件的 RUN_DIR / EXP_NAME。" >&2
    exit 2
  fi
fi
exec bash scripts/train_vla.sh
