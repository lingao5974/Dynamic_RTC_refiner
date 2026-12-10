from contextlib import nullcontext
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def atomic_save(payload: dict, path: Path) -> None:
    with tempfile.NamedTemporaryFile(prefix=".checkpoint-", suffix=".pt", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def backward_and_step(
    loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
) -> None:
    """Unscale before clipping and let FP16 GradScaler recover from overflow.

    unscale_ records nonfinite gradients for scaler.step to skip the update.
    Raising during clipping would prevent scaler.update from reducing the
    scale. FP32/BF16 paths still reject nonfinite gradients immediately.
    """
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=not scaler.is_enabled())
    scaler.step(optimizer)
    scaler.update()


def compute_metrics(rows: list[dict], *, moving_epsilon: float, motion_threshold: float, eligible_only: bool = True):
    selected = [r for r in rows if r["eligible_for_metrics"] or not eligible_only]
    if not selected:
        return None
    target = np.asarray([r["target_delta"] for r in selected], dtype=np.float64)
    predicted = np.asarray([r["pred_delta"] for r in selected], dtype=np.float64)
    moving = np.abs(target) > moving_epsilon
    error = predicted - target
    absolute = np.abs(error)
    group_mae = [float(absolute[mask].mean()) if mask.any() else None for mask in (~moving, moving)]
    baseline_groups = [float(np.abs(target[mask]).mean()) for mask in (~moving, moving) if mask.any()]
    predicted_moving = np.abs(predicted) > motion_threshold
    return {
        "samples": len(selected),
        "moving_samples": int(moving.sum()),
        "holding_samples": int((~moving).sum()),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "p95_abs_error": float(np.quantile(absolute, 0.95)),
        "max_abs_error": float(absolute.max()),
        "moving_mae": group_mae[1],
        "holding_mae": group_mae[0],
        "balanced_mae": float(np.mean([v for v in group_mae if v is not None])),
        "zero_baseline_mae": float(np.abs(target).mean()),
        "zero_baseline_balanced_mae": float(np.mean(baseline_groups)),
        "moving_direction_accuracy": float(
            np.mean((np.sign(predicted[moving]) == np.sign(target[moving])) & predicted_moving[moving])
        )
        if moving.any()
        else None,
        "holding_false_motion_rate": float(predicted_moving[~moving].mean()) if (~moving).any() else None,
    }
