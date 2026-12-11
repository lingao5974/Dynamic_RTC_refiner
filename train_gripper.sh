#!/usr/bin/env bash
# VLA 完成后训练：bash train_gripper.sh；断点续训：bash train_gripper.sh --resume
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
RUN_DIR="/workspace/mnt/lingao/checkpoints/dynamic_rtc_refiner/chip_1208_1209_sl01_sl02_b184_100k_20261210_220326"
EXP_NAME="chip_1208_1209_sl01_sl02_b240_100k"
VLA_STEP=99999                 # 要使用的 VLA 检查点；100000 步训练的最终索引
VTLA_CHECKPOINT_DIR="${RUN_DIR}/vla/dynamic_rtc_refiner/${EXP_NAME}/${VLA_STEP}"
OUTPUT_DIR="${RUN_DIR}/gripper"
CACHE_DIR="${RUN_DIR}/gripper_cache"
GPU_IDS="0,1,2,3,4,5,6,7"
BATCH_SIZE=320                 # 全部 GPU 合计；8 卡时每卡 40，接近触碰 / 双侧接触各半
EPOCHS=100                    # 总轮数，包含续训前已经完成的轮数
NUM_WORKERS=4
VLM_BATCH_SIZE=4
CACHE_WORKERS=4
CPU_THREADS=8
RESUME=false                  # 或直接使用 --resume
# ==================== 执行区 ====================

if [[ "$#" -gt 0 ]]; then
  case "$1" in
    --resume) RESUME=true; shift ;;
    --help) echo '用法：bash train_gripper.sh [--resume] [训练参数]；参数在本文件顶部配置区。'; exit 0 ;;
  esac
fi
export DATA_DIRS="$(IFS=,; printf '%s' "${DATASET_DIRS[*]}")"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
IFS=',' read -r -a gpu_list <<< "${GPU_IDS}"
export GPUS_PER_NODE="${#gpu_list[@]}"
export VTLA_CHECKPOINT_DIR OUTPUT_DIR CACHE_DIR BATCH_SIZE EPOCHS
export NUM_WORKERS VLM_BATCH_SIZE CACHE_WORKERS CPU_THREADS RESUME
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/workspace/mnt/lingao/checkpoints/pretrained/openpi}"
if [[ "${DRY_RUN:-false}" != true ]]; then
  if [[ "${RESUME}" == true && ! -f "${OUTPUT_DIR}/last.pt" ]]; then
    echo "续训权重不存在：${OUTPUT_DIR}/last.pt。请检查本文件的 OUTPUT_DIR。" >&2
    exit 2
  fi
  if [[ ! -f "${VTLA_CHECKPOINT_DIR}/model.safetensors" ]]; then
    echo "VLA 权重不存在：${VTLA_CHECKPOINT_DIR}。请先完成 VLA 训练，或修改本文件的 VLA_STEP / VTLA_CHECKPOINT_DIR。" >&2
    exit 2
  fi
fi
exec bash scripts/train_gripper.sh "$@"
