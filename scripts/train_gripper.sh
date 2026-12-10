#!/usr/bin/env bash
# Native 90Hz defm_change corrector: one node, eight GPUs by default.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
cd "${REPO_ROOT}"
python_bin="${PYTHON_BIN:-python}"
gpu_count="${GPUS_PER_NODE:-${NUM_GPUS:-8}}"
global_batch="${BATCH_SIZE:-320}"
output_dir="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/gripper/tactile_gripper_vlm90_$(date +%Y%m%d_%H%M%S)}"
export GRIPPER_TRAIN_LOG_DIR="${GRIPPER_TRAIN_LOG_DIR:-${output_dir}.logs}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${HOME}/.cache/openpi}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
if [[ "${RESUME:-false}" == true && -z "${OUTPUT_DIR:-}" ]]; then
  echo 'RESUME=true requires OUTPUT_DIR pointing to the original VLM90 run.' >&2
  exit 2
fi
if [[ ! "$gpu_count" =~ ^[1-9][0-9]*$ || ! "$global_batch" =~ ^[1-9][0-9]*$ ]]; then
  echo 'GPUS_PER_NODE and BATCH_SIZE must be positive integers.' >&2
  exit 2
fi
if (( global_batch % (2 * gpu_count) != 0 )); then
  echo 'Global BATCH_SIZE must be divisible by 2 * GPUS_PER_NODE for exact per-GPU 50/50 sampling.' >&2
  exit 2
fi
if [[ "${PREPARE_ONLY:-false}" != true && "${DEVICE:-cuda}" != cpu ]]; then
  IFS=',' read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
  if (( ${#visible_gpus[@]} < gpu_count )); then
    echo 'CUDA_VISIBLE_DEVICES contains fewer GPUs than GPUS_PER_NODE.' >&2
    exit 2
  fi
fi
if (( gpu_count > 1 )) && [[ -n "${VLM_DEVICE:-}" ]]; then
  echo 'Omit VLM_DEVICE in DDP: each process uses its own local GPU for VLM extraction.' >&2
  exit 2
fi
if [[ -z "${DATA_DIR:-}${DATA_DIRS:-}" ]]; then
  echo "Set DATA_DIR to the LeRobot dataset, or DATA_DIRS to comma-separated datasets" >&2
  exit 2
fi
ARGS=(
  --data-dir "${DATA_DIR:-${REPO_ROOT}/data}"
  --vtla-checkpoint "${VTLA_CHECKPOINT_DIR:?Set VTLA_CHECKPOINT_DIR=/path/to/vla/checkpoint}"
  --output-dir "$output_dir"
  --cache-dir "${CACHE_DIR:-${REPO_ROOT}/.cache/gripper}"
  --device "${DEVICE:-cuda}" --precision "${PRECISION:-bf16}"
  --batch-size "$global_batch" --epochs "${EPOCHS:-100}"
  --embed-dim 768 --vlm-projection-dim 768
  --vlm-batch-size "${VLM_BATCH_SIZE:-4}" --cache-workers "${CACHE_WORKERS:-4}"
  --cpu-threads "${CPU_THREADS:-8}"
  --num-workers "${NUM_WORKERS:-0}" --val-fraction "${VAL_FRACTION:-0.02}"
  --near-contact-seconds "${NEAR_CONTACT_SECONDS:-0.3}"
)
if [[ -n "${DATA_DIRS:-}" ]]; then
  IFS=',' read -r -a data_roots <<< "$DATA_DIRS"
  ARGS+=(--data-dirs "${data_roots[@]}")
fi
if [[ -n "${VLM_DEVICE:-}" ]]; then ARGS+=(--vlm-device "${VLM_DEVICE}"); fi
if [[ -n "${TOKENIZER_PATH:-}" ]]; then ARGS+=(--tokenizer-path "${TOKENIZER_PATH}"); fi
if [[ "${RESUME:-false}" == true ]]; then ARGS+=(--resume); fi
COMMAND=("${python_bin}" -u)
if [[ "${PREPARE_ONLY:-false}" == true ]]; then
  ARGS+=(--prepare-only)
elif (( gpu_count > 1 )); then
  COMMAND+=(-m torch.distributed.run --standalone --nnodes=1 "--nproc_per_node=${gpu_count}"
            --log-dir "${GRIPPER_TRAIN_LOG_DIR}/torchrun" --tee 3)
fi
COMMAND+=("${REPO_ROOT}/scripts/train_gripper.py" "${ARGS[@]}" "$@")
if [[ "${DRY_RUN:-false}" == true ]]; then
  printf 'Diagnostics: %s\n' "$GRIPPER_TRAIN_LOG_DIR"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
  printf 'Global batch=%s; processes=%s; per-GPU batch=%s\n' "$global_batch" "$gpu_count" "$((global_batch / gpu_count))"
  printf 'Command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi
printf 'Training output: %s\nDiagnostics: %s\n' "$output_dir" "$GRIPPER_TRAIN_LOG_DIR"
exec "${COMMAND[@]}"
