#!/usr/bin/env bash
# Download the official tactile T-Rex release without installing its training stack.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="$PYTHON_BIN"
elif [[ -x /workspace/mnt/lingao/conda/envs/ftp_policy/bin/python ]]; then
  python_bin=/workspace/mnt/lingao/conda/envs/ftp_policy/bin/python
else
  python_bin=python3
fi
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
exec "$python_bin" -u "${script_dir}/download_trex.py" "$@"
