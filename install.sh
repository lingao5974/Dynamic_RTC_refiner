#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
python_bin="${PYTHON_BIN:-python}"
package_index="${PACKAGE_INDEX_URL:-https://pypi.org/simple}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "请先执行 conda activate dynamic_rtc，再运行 bash install.sh。" >&2
  exit 2
fi
"${python_bin}" -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 13), "需要 Python 3.11 或 3.12"'
"${python_bin}" -m pip install --index-url "${package_index}" --upgrade pip
"${python_bin}" -m pip install --index-url "${package_index}" -r requirements.txt
"${python_bin}" scripts/install_transformers.py
echo "安装完成。修改根目录 compute_norm_stats.sh、train_vla.sh、train_gripper.sh 顶部配置区后运行。"
