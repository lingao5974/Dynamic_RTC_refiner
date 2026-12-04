"""Pooled RTC rollout metrics with separate robot and contact units."""

from __future__ import annotations

import numpy as np

from openpi.daimon_action_layout import get_daimon_contact_layout_indices
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices


def compute_rtc_metric_stats(initial, updated, target, mask, *, single_arm_action_rep_dim=48, stale=None):
    """Compare initial/updated plans on exactly the same supervised postfix."""
    mask = np.asarray(mask, dtype=bool)
    joints, gripper = get_daimon_ftp1_layout_indices(single_arm_action_rep_dim)
    stats = {}

    def add(name, numerator, denominator, kind="ratio"):
        stats[f"rtc_{name}"] = {
            "numerator": float(numerator),
            "denominator": float(denominator),
            "kind": kind,
        }

    predictions = [("initial", initial), ("updated", updated)]
    if stale is not None:
        predictions.append(("stale_tactile", stale))
    for label, prediction in predictions:
        for part, slots in (("joint", joints), ("gripper", gripper)):
            valid = mask[..., slots]
            squared = np.square(prediction[..., slots] - target[..., slots])
            add(f"{label}_{part}_rmse", squared[valid].sum(dtype=np.float64), valid.sum(), "rmse")

    # A hold baseline uses only the final committed action; cold starts hold the
    # chunk-start state (zero relative displacement). Never inspect GT postfix.
    hold = np.zeros_like(target)
    for index, valid_steps in enumerate(mask.any(axis=-1)):
        positions = np.flatnonzero(valid_steps)
        if len(positions) and positions[0] > 0:
            hold[index] = target[index, positions[0] - 1]
    for part, slots in (("joint", joints), ("gripper", gripper)):
        valid = mask[..., slots]
        squared = np.square(hold[..., slots] - target[..., slots])
        add(f"hold_{part}_rmse", squared[valid].sum(dtype=np.float64), valid.sum(), "rmse")

    for side, slot in zip(("left", "right"), get_daimon_contact_layout_indices(target.shape[-1]), strict=True):
        valid = mask[..., slot]
        truth = target[..., slot][valid] >= 0.5
        for label, prediction in predictions:
            probability = np.clip(prediction[..., slot][valid], 0, 1)
            predicted = probability >= 0.5
            tp = np.count_nonzero(predicted & truth)
            fp = np.count_nonzero(predicted & ~truth)
            fn = np.count_nonzero(~predicted & truth)
            add(f"{label}_{side}_contact_brier", np.square(probability - truth).sum(dtype=np.float64), truth.size)
            add(f"{label}_{side}_contact_accuracy", np.count_nonzero(predicted == truth), truth.size)
            add(f"{label}_{side}_contact_f1", 2 * tp, 2 * tp + fp + fn, "f1")
        add(f"{side}_contact_positive_rate", np.count_nonzero(truth), truth.size)
    return stats


def aggregate_rtc_metric_stats(statistics):
    """Pool sufficient statistics before computing RMSE/F1 across batches/ranks."""
    pooled = {}
    for stats in statistics:
        for name, value in stats.items():
            total = pooled.setdefault(name, {"numerator": 0.0, "denominator": 0.0, "kind": value["kind"]})
            total["numerator"] += value["numerator"]
            total["denominator"] += value["denominator"]
    result = {}
    for name, value in pooled.items():
        if value["denominator"] == 0:
            result[name] = 0.0 if value["kind"] == "f1" else -1.0
        else:
            score = value["numerator"] / value["denominator"]
            result[name] = float(np.sqrt(score) if value["kind"] == "rmse" else score)
    return result
