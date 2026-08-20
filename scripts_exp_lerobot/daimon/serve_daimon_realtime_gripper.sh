#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a realtime gripper checkpoint step}"

"${PYTHON_BIN:-python}" scripts/serve_ftp1_daimon_realtime_gripper.py \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  --device "${DEVICE:-cuda:0}" \
  --domain_name "${DOMAIN_NAME:-daimon}" \
  --num_inference_steps "${NUM_INFERENCE_STEPS:-5}"
