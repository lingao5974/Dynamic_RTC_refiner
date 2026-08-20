"""Compute FTP1 normalization stats for direct LeRobot/raw-episode datasets."""

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT / "src", _REPO_ROOT / "packages" / "openpi-client" / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import openpi.training.config as _config
from scripts.zarr_compute_norm_stats import main


if __name__ == "__main__":
    main(_config.cli())
