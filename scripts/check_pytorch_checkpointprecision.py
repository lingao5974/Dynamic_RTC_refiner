#!/usr/bin/env python3
"""Inspect model and Adam-state dtypes in an FTP1 PyTorch checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def _resolve_checkpoint(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "model.safetensors").is_file():
        return path
    candidates = [child for child in path.iterdir() if child.is_dir() and child.name.isdigit()]
    candidates = [child for child in candidates if (child / "model.safetensors").is_file()]
    if not candidates:
        raise FileNotFoundError(f"no model.safetensors or numbered checkpoints found under {path}")
    return max(candidates, key=lambda child: int(child.name))


def _format_count(counter: Counter, total: int) -> str:
    parts = []
    for dtype, count in counter.most_common():
        ratio = count / total if total else 0.0
        parts.append(f"{dtype}: {count:,} elements ({ratio:.2%})")
    return "\n".join(f"  {part}" for part in parts) or "  <none>"


def _inspect_model(path: Path) -> tuple[Counter, int]:
    from safetensors import safe_open

    counts = Counter()
    tensors = Counter()
    examples: dict[str, list[str]] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            tensor = handle.get_tensor(name)
            dtype = str(tensor.dtype).removeprefix("torch.")
            counts[dtype] += tensor.numel()
            tensors[dtype] += 1
            examples.setdefault(dtype, [])
            if len(examples[dtype]) < 3:
                examples[dtype].append(name)

    total = sum(counts.values())
    print("\nModel parameters/buffers (model.safetensors)")
    print(_format_count(counts, total))
    print("Tensor counts:")
    for dtype, count in tensors.most_common():
        print(f"  {dtype}: {count:,} tensors; examples: {', '.join(examples[dtype])}")
    return counts, total


def _inspect_optimizer(path: Path) -> dict[str, Counter]:
    import torch

    optimizer = torch.load(path, map_location="cpu", weights_only=False)
    state = optimizer.get("state", {})
    field_counts: dict[str, Counter] = {}
    field_tensors: dict[str, int] = Counter()
    for parameter_state in state.values():
        for field, value in parameter_state.items():
            if not torch.is_tensor(value):
                continue
            dtype = str(value.dtype).removeprefix("torch.")
            field_counts.setdefault(field, Counter())[dtype] += value.numel()
            field_tensors[field] += 1

    print("\nOptimizer state (optimizer.pt)")
    print(f"  parameter states: {len(state):,}")
    if not state:
        print("  <empty: checkpoint may have been saved before the first optimizer step>")
    for field, counts in field_counts.items():
        total = sum(counts.values())
        print(f"  {field}: {field_tensors[field]:,} tensors")
        print(_format_count(counts, total))
    return field_counts


def _verdict(model_counts: Counter, model_total: int, optimizer_fields: dict[str, Counter] | None) -> None:
    bf16_model_ratio = model_counts.get("bfloat16", 0) / model_total if model_total else 0.0
    print("\nVerdict")
    print(f"  BF16 model-element ratio: {bf16_model_ratio:.2%}")
    if optimizer_fields is None:
        print("  Optimizer was not inspected; cannot determine Adam-state precision.")
        return

    moment_counts = optimizer_fields.get("exp_avg", Counter()) + optimizer_fields.get("exp_avg_sq", Counter())
    moment_total = sum(moment_counts.values())
    bf16_moment_ratio = moment_counts.get("bfloat16", 0) / moment_total if moment_total else 0.0
    print(f"  BF16 Adam-moment ratio: {bf16_moment_ratio:.2%}")
    if bf16_model_ratio > 0.5 and bf16_moment_ratio > 0.5:
        print("  WARNING: most model values and Adam moments are BF16; this is pure/mostly-BF16 optimization,")
        print("  not conventional mixed precision with FP32 master parameters and FP32 optimizer moments.")
    elif bf16_model_ratio > 0.5 and bf16_moment_ratio < 0.1:
        print("  Model storage is mostly BF16, but Adam moments are mostly FP32.")
    elif bf16_model_ratio < 0.1 and bf16_moment_ratio < 0.1:
        print("  Model storage and Adam moments are mostly FP32; BF16 may only be used for autocast compute.")
    else:
        print("  The checkpoint uses mixed dtypes; inspect the per-dtype counts above.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="A numbered checkpoint directory or its parent run directory")
    parser.add_argument("--skip-optimizer", action="store_true", help="Do not load optimizer.pt (saves RAM/time)")
    args = parser.parse_args()

    checkpoint = _resolve_checkpoint(Path(args.checkpoint))
    print(f"checkpoint={checkpoint}")
    model_counts, model_total = _inspect_model(checkpoint / "model.safetensors")

    optimizer_fields = None
    optimizer_path = checkpoint / "optimizer.pt"
    if not args.skip_optimizer:
        if optimizer_path.is_file():
            optimizer_fields = _inspect_optimizer(optimizer_path)
        else:
            print(f"\nOptimizer state: not found at {optimizer_path}")
    _verdict(model_counts, model_total, optimizer_fields)


if __name__ == "__main__":
    main()
