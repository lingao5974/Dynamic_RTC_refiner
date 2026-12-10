# Contributing

Use Python 3.11 or 3.12 on Linux and follow the installation in [README](README.md).

Run `ruff check .` and `ruff format --check .` before submitting changes. Keep imports sorted, one import per line, with a maximum line length of 120.

Install development tools with `python -m pip install pytest ruff pre-commit` in the active Conda environment.

Keep changes focused on VLA VLA training, tactile RTC inference and gripper refinement. Preserve checkpoint parameter names, normalization contracts, physical units and causal timestamps. Include validation results and clearly distinguish offline checks from robot experiments.

Subsystem design and maintenance notes live in `.claude/skills/`. Do not commit datasets, checkpoints, caches or generated experiment outputs.
