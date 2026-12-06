#!/usr/bin/env bash
# Use the FS model, native-90-Hz dataset, balanced sampler and trainer together.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
fs_root="${FTP1_FS_ROOT:-$(dirname "$repo_root")/ftp1-policy-fs}"
launcher="$fs_root/scripts_exp_lerobot/daimon/train_vlm_tactile_gripper.sh"
if [[ ! -f "$launcher" ]]; then
  echo "FS training entrypoint missing: $launcher. Set FTP1_FS_ROOT to the reference checkout." >&2
  exit 1
fi

# The main-model launcher may have exported DATA_DIR pointing to raw episodes.
# FS's explicit LeRobot roots take priority over that variable.
export DATA_DIRS="${DATA_DIRS:-/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/test_chip}"
export VTLA_CHECKPOINT_DIR="${VTLA_CHECKPOINT_DIR:-/workspace/mnt/lingao/checkpoints/vtla_fs/from_code/ftp/ftp1/daimon_tactile_rtc_v17_chip_hold_30k/29999}"

exec bash "$launcher" "$@"
