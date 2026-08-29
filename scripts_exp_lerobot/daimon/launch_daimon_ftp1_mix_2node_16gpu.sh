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
remote_repo_root="${REMOTE_REPO_ROOT:-${REPO_ROOT}}"
exp_name="${EXP_NAME:-daimon_ftp1_mix_2node_16gpu_bs384}"
local_cuda_visible_devices="${LOCAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
remote_cuda_visible_devices="${REMOTE_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
launcher_name="train_daimon_ftp1_mix_2node_16gpu.sh"

ssh_args=(-o BatchMode=yes)
if [ -n "${SSH_PORT:-}" ]; then
  ssh_args+=(-p "${SSH_PORT}")
fi
if [ -n "${SSH_IDENTITY_FILE:-}" ]; then
  ssh_args+=(-i "${SSH_IDENTITY_FILE}")
fi

remote_launch=(
  env
  "NODE_RANK=1"
  "MASTER_ADDR=${MASTER_ADDR}"
  "MASTER_PORT=${master_port}"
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
  DATA_DIR
  LEROBOT_DATA_DIR
  LOG_DIR
  USE_WANDB
  USE_TORCH_COMPILE
  USE_EPISODE_BATCH_SAMPLER
  NUM_WORKERS
  VAL_NUM_WORKERS
  RESUME
  OVERWRITE
  FREEZE_VLM
  ENABLE_NCCL_SETUP
  SETUP_NCCL_SCRIPT
  NCCL_DEBUG
  NCCL_DEBUG_SUBSYS
  NCCL_IB_DISABLE
  NCCL_NET_GDR_LEVEL
  NCCL_IB_HCA
  NCCL_IB_GID_INDEX
  NCCL_SOCKET_IFNAME
  GLOO_SOCKET_IFNAME
  NCCL_SOCKET_NTHREADS
  NCCL_NSOCKS_PERTHREAD
  NCCL_CONNECT_TIMEOUT
  NCCL_EXEC_TIMEOUT
  CUDA_DEVICE_MAX_CONNECTIONS
  TORCH_NCCL_ASYNC_ERROR_HANDLING
  PYTORCH_CUDA_ALLOC_CONF
  OMP_NUM_THREADS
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
trap terminate_worker_launcher INT TERM EXIT

echo "Launching local master as NODE_RANK=0"
set +e
env \
  NODE_RANK=0 \
  MASTER_ADDR="${MASTER_ADDR}" \
  MASTER_PORT="${master_port}" \
  EXP_NAME="${exp_name}" \
  CUDA_VISIBLE_DEVICES="${local_cuda_visible_devices}" \
  bash "${SCRIPT_DIR}/${launcher_name}"
master_status=$?

if [ "${master_status}" -ne 0 ]; then
  terminate_worker_launcher
fi
wait "${worker_ssh_pid}"
worker_status=$?
set -e

trap - INT TERM EXIT
if [ "${master_status}" -ne 0 ]; then
  exit "${master_status}"
fi
exit "${worker_status}"
