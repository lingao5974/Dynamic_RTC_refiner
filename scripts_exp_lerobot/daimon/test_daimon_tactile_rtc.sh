#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
cd "${repo_root}"
conda_root="${CONDA_ROOT:-/workspace/mnt/lingao/conda}"
conda_env_path="${CONDA_ENV_PATH:-${conda_root}/envs/ftp_policy}"
python_bin="${PYTHON_BIN:-${conda_env_path}/bin/python}"
if [ ! -x "${python_bin}" ]; then
  echo "Python executable not found: ${python_bin}. Set PYTHON_BIN or CONDA_ENV_PATH." >&2
  exit 1
fi
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/workspace/mnt/lingao/checkpoints/pretrained/openpi}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export PYTHONPATH="${repo_root}/src:${repo_root}/packages/openpi-client/src:${PYTHONPATH:-}"
exec "${python_bin}" scripts/eval_daimon_tactile_rtc.py "$@"
