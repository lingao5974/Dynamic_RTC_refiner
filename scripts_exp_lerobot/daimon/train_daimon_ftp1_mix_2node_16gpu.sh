#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${NODE_RANK:?Set NODE_RANK=0 on the master node and NODE_RANK=1 on the worker node}"
: "${MASTER_ADDR:?Set MASTER_ADDR to the master node IP or resolvable hostname}"

# Two nodes with eight local GPUs each. BATCH_SIZE is global: 384 / 16 = 24 per rank.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NNODES=2
export NUM_GPUS=8
export MASTER_PORT="${MASTER_PORT:-29500}"
export BATCH_SIZE=384
export EXP_NAME="${EXP_NAME:-daimon_ftp1_mix_2node_16gpu_bs384}"

exec bash "${SCRIPT_DIR}/train_daimon_ftp1_mix.sh" "$@"
