#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${MASTER_ADDR:?Set MASTER_ADDR to the master node IP or resolvable hostname}"
: "${WORKER_HOST:?Set WORKER_HOST to the worker SSH target, for example user@10.0.0.11}"

if ! command -v ssh >/dev/null 2>&1; then
  echo "ssh is required to launch the worker node." >&2
  exit 1
fi

master_port="${MASTER_PORT:-29500}"
rdzv_timeout="${RDZV_TIMEOUT:-3600}"
remote_repo_root="${REMOTE_REPO_ROOT:-${REPO_ROOT}}"
exp_name="${EXP_NAME:-daimon_tactile_rtc_late_touch_v17_2node}"
local_cuda_visible_devices="${LOCAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
remote_cuda_visible_devices="${REMOTE_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
launcher_name="train_daimon_ftp1_mix_2node_16gpu.sh"

case "${NNODES:-2}" in
  2) ;;
  *)
    echo "This launcher manages exactly two nodes; NNODES must be 2." >&2
    exit 1
    ;;
esac

count_cuda_devices() {
  local devices="$1"
  local -a items
  local item
  local count=0
  IFS=',' read -r -a items <<< "${devices}"
  for item in "${items[@]}"; do
    item="${item//[[:space:]]/}"
    if [ -n "${item}" ]; then
      count=$((count + 1))
    fi
  done
  printf '%s' "${count}"
}

local_gpu_count="$(count_cuda_devices "${local_cuda_visible_devices}")"
remote_gpu_count="$(count_cuda_devices "${remote_cuda_visible_devices}")"
if [ "${local_gpu_count}" -lt 1 ] || [ "${remote_gpu_count}" -lt 1 ]; then
  echo "Both nodes must expose at least one CUDA device." >&2
  exit 1
fi
if [ "${local_gpu_count}" -ne "${remote_gpu_count}" ]; then
  echo "This torchrun launcher requires equal GPUs per node: local=${local_gpu_count}, remote=${remote_gpu_count}." >&2
  exit 1
fi
if [ -n "${GPUS_PER_NODE:-}" ]; then
  case "${GPUS_PER_NODE}" in
    ''|*[!0-9]*)
      echo "GPUS_PER_NODE must be a positive integer, got: ${GPUS_PER_NODE}" >&2
      exit 1
      ;;
  esac
  if [ "${GPUS_PER_NODE}" -ne "${local_gpu_count}" ]; then
    echo "GPUS_PER_NODE=${GPUS_PER_NODE} disagrees with LOCAL_CUDA_VISIBLE_DEVICES (${local_gpu_count})." >&2
    exit 1
  fi
fi

ssh_args=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
if [ -n "${SSH_PORT:-}" ]; then
  ssh_args+=(-p "${SSH_PORT}")
fi
if [ -n "${SSH_IDENTITY_FILE:-}" ]; then
  ssh_args+=(-i "${SSH_IDENTITY_FILE}")
fi

remote_launch=(
  env
  "NNODES=2"
  "GPUS_PER_NODE=${remote_gpu_count}"
  "RANK=1"
  "NODE_RANK=1"
  "MASTER_ADDR=${MASTER_ADDR}"
  "MASTER_PORT=${master_port}"
  "RDZV_TIMEOUT=${rdzv_timeout}"
  "TORCH_DISTRIBUTED_TIMEOUT_SECONDS=${TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-${rdzv_timeout}}"
  "EXP_NAME=${exp_name}"
  "CUDA_VISIBLE_DEVICES=${remote_cuda_visible_devices}"
)

# Forward common optional overrides so both nodes resolve the same training job.
forwarded_env_names=(
  CONDA_ROOT
  CONDA_ENV_PATH
  PYTHON_BIN
  CHECKPOINT_BASE_DIR
  ASSETS_BASE_DIR
  OPENPI_DATA_HOME
  DATA_DIRS
  RTC_MAX_DELAY
  RTC_HOLD_GRIPPER_PREFIX
  VAL_RATIO
  ATTN_IMPLEMENTATION
  DATA_DIR
  LEROBOT_DATA_DIR
  LOG_DIR
  DRY_RUN
  BATCH_SIZE
  NUM_TRAIN_STEPS
  LOG_INTERVAL
  VAL_INTERVAL
  SAVE_INTERVAL
  KEEP_PERIOD
  MAX_EPISODE_CACHE_SIZE
  DAIMON_VIDEO_BACKEND
  LEROBOT_VIDEO_TOLERANCE_S
  LEROBOT_VIDEO_BACKEND
  PYTORCH_WEIGHT_PATH
  ALLOW_RANDOM_INIT
  ALLOW_DAIMON_LAYOUT_MIGRATION
  ENABLE_FILE_LOG
  USE_WANDB
  USE_TORCH_COMPILE
  GRADIENT_CHECKPOINTING_ENABLE
  USE_EPISODE_BATCH_SAMPLER
  NUM_WORKERS
  VAL_NUM_WORKERS
  RESUME
  OVERWRITE
  FREEZE_VLM
  ENABLE_NCCL_SETUP
  SETUP_NCCL_SCRIPT
  NCCL_NET
  NCCL_DEBUG
  NCCL_DEBUG_SUBSYS
  NCCL_IB_DISABLE
  NCCL_NET_GDR_LEVEL
  NCCL_IB_HCA
  NCCL_IB_GID_INDEX
  NCCL_IB_TIMEOUT
  NCCL_IB_RETRY_CNT
  NCCL_SOCKET_IFNAME
  GLOO_SOCKET_IFNAME
  NCCL_SOCKET_NTHREADS
  NCCL_NSOCKS_PERTHREAD
  CUDA_DEVICE_MAX_CONNECTIONS
  TORCH_NCCL_ASYNC_ERROR_HANDLING
  TORCH_NCCL_ENABLE_MONITORING
  TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC
  TORCH_NCCL_TRACE_BUFFER_SIZE
  TORCH_NCCL_DUMP_ON_TIMEOUT
  TORCH_NCCL_DESYNC_DEBUG
  TORCH_NCCL_DEBUG_INFO_TEMP_FILE
  TORCH_NCCL_TRACE_CPP_STACK
  NCCL_DEBUG_FILE
  FTP1_DIAGNOSTICS_DIR
  FTP1_STALL_TRACE_SECONDS
  FTP1_DATALOADER_TIMEOUT_SECONDS
  FTP1_DDP_BROADCAST_BUFFERS
  TORCH_DISTRIBUTED_DEBUG
  PYTORCH_CUDA_ALLOC_CONF
  OMP_NUM_THREADS
  FTP1_ENABLE_RANK_LOCAL_COMPILE_CACHE
  FTP1_COMPILE_CACHE_BASE
  FTP1_TORCHDYNAMO_RECOMPILE_LIMIT
  FTP1_TORCHDYNAMO_ACCUMULATED_RECOMPILE_LIMIT
  FTP1_TORCHDYNAMO_CACHE_SIZE_LIMIT
)
for env_name in "${forwarded_env_names[@]}"; do
  if [[ -v "${env_name}" ]]; then
    remote_launch+=("${env_name}=${!env_name}")
  fi
done
remote_launch+=(bash "${remote_repo_root}/scripts_exp_lerobot/daimon/${launcher_name}")

printf -v quoted_remote_repo '%q' "${remote_repo_root}"
printf -v quoted_remote_launcher '%q' "${remote_repo_root}/scripts_exp_lerobot/daimon/${launcher_name}"
printf -v quoted_remote_launch '%q ' "${remote_launch[@]}"
remote_command="cd ${quoted_remote_repo} && ${quoted_remote_launch}"

echo "Checking SSH access and repository path on ${WORKER_HOST}"
if ! ssh "${ssh_args[@]}" "${WORKER_HOST}" "test -d ${quoted_remote_repo} && test -f ${quoted_remote_launcher}"; then
  echo "Worker preflight failed; check passwordless SSH and REMOTE_REPO_ROOT=${remote_repo_root}." >&2
  exit 1
fi

echo "Launching worker node ${WORKER_HOST} as NODE_RANK=1"
ssh "${ssh_args[@]}" "${WORKER_HOST}" "${remote_command}" &
worker_ssh_pid=$!

terminate_worker_launcher() {
  if kill -0 "${worker_ssh_pid}" 2>/dev/null; then
    kill "${worker_ssh_pid}" 2>/dev/null || true
  fi
}

master_pid=""
terminate_local_launcher() {
  if [ -n "${master_pid}" ] && kill -0 "${master_pid}" 2>/dev/null; then
    kill "${master_pid}" 2>/dev/null || true
  fi
}

terminate_launchers() {
  terminate_local_launcher
  terminate_worker_launcher
}
trap 'terminate_launchers; exit 130' INT TERM
trap terminate_launchers EXIT

echo "Launching local master as NODE_RANK=0"
set +e
env \
  NNODES=2 \
  GPUS_PER_NODE="${local_gpu_count}" \
  RANK=0 \
  NODE_RANK=0 \
  MASTER_ADDR="${MASTER_ADDR}" \
  MASTER_PORT="${master_port}" \
  RDZV_TIMEOUT="${rdzv_timeout}" \
  TORCH_DISTRIBUTED_TIMEOUT_SECONDS="${TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-${rdzv_timeout}}" \
  EXP_NAME="${exp_name}" \
  CUDA_VISIBLE_DEVICES="${local_cuda_visible_devices}" \
  bash "${SCRIPT_DIR}/${launcher_name}" &
master_pid=$!

# Observe both launchers. If either node fails, stop its peer immediately
# instead of waiting for the rendezvous/collective timeout to expire.
while kill -0 "${worker_ssh_pid}" 2>/dev/null && kill -0 "${master_pid}" 2>/dev/null; do
  sleep 1
done

primary_status=0
if ! kill -0 "${worker_ssh_pid}" 2>/dev/null; then
  wait "${worker_ssh_pid}"
  worker_status=$?
  if [ "${worker_status}" -ne 0 ]; then
    primary_status="${worker_status}"
    echo "Worker launcher failed with status ${worker_status}; stopping local master." >&2
    terminate_local_launcher
  fi
  wait "${master_pid}"
  master_status=$?
else
  wait "${master_pid}"
  master_status=$?
  if [ "${master_status}" -ne 0 ]; then
    primary_status="${master_status}"
    echo "Local master failed with status ${master_status}; stopping worker launcher." >&2
    terminate_worker_launcher
  fi
  wait "${worker_ssh_pid}"
  worker_status=$?
fi
set -e

trap - INT TERM EXIT
if [ "${primary_status}" -ne 0 ]; then
  exit "${primary_status}"
fi
if [ "${master_status}" -ne 0 ]; then
  exit "${master_status}"
fi
exit "${worker_status}"
