"""Install FTP1's transformer extensions into the current Python environment."""

from pathlib import Path
import shutil

import transformers


def main():
    if transformers.__version__ != "4.53.2":
        raise RuntimeError("Install transformers==4.53.2 in this environment first")
    source = Path(__file__).resolve().parents[1] / "src/openpi/models_pytorch/transformers_replace"
    target = Path(transformers.__file__).resolve().parent
    for path in sorted(source.rglob("*.py")):
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        print(destination)


if __name__ == "__main__":
    main()
