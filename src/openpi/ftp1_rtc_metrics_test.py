import numpy as np
import pytest

from openpi.ftp1_rtc_metrics import aggregate_rtc_metric_stats
from openpi.ftp1_rtc_metrics import compute_rtc_metric_stats


def test_rtc_metrics_compare_same_postfix_and_hold_only_committed_actions():
    target = np.zeros((1, 4, 120))
    target[:, :2, 57:63] = 5
    target[:, 2:, 57:63] = 7
    target[:, :, 118:] = 1
    mask = np.zeros_like(target, dtype=bool)
    mask[:, 2:, [57, 58, 59, 60, 61, 62, 92, 118, 119]] = True
    initial = np.zeros_like(target)
    updated = target.copy()
    # Huge errors in an unsupervised prefix must not enter the comparison.
    updated[:, :2] = -10000
    metrics = aggregate_rtc_metric_stats([compute_rtc_metric_stats(initial, updated, target, mask)])
    assert metrics["rtc_initial_joint_rmse"] == 7
    assert metrics["rtc_updated_joint_rmse"] == 0
    assert metrics["rtc_hold_joint_rmse"] == 2
    assert metrics["rtc_updated_left_contact_f1"] == 1
    assert metrics["rtc_initial_left_contact_brier"] == 1
    assert metrics["rtc_updated_left_contact_brier"] == 0


def test_rtc_rmse_and_f1_are_pooled_over_elements_instead_of_batch_averages():
    first = {
        "error": {"numerator": 0, "denominator": 1, "kind": "rmse"},
        "f1": {"numerator": 2, "denominator": 2, "kind": "f1"},
    }
    second = {
        "error": {"numerator": 12, "denominator": 3, "kind": "rmse"},
        "f1": {"numerator": 0, "denominator": 8, "kind": "f1"},
    }
    metrics = aggregate_rtc_metric_stats([first, second])
    assert metrics["error"] == pytest.approx(np.sqrt(3))
    assert metrics["f1"] == pytest.approx(0.2)
