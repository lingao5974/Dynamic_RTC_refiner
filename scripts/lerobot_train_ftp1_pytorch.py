"""FTP1 PyTorch training entrypoint for direct daimon LeRobot datasets."""

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (
    _REPO_ROOT,
    _REPO_ROOT / "src",
    _REPO_ROOT / "packages" / "openpi-client" / "src",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.zarr_train_ftp1_pytorch import main


if __name__ == "__main__":
    main()
