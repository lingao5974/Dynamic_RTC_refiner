from openpi.training.config import check_norm_params_snapshot_matches


def test_norm_snapshot_ignores_legacy_force_loss_weight() -> None:
    saved = {"repo_id": "daimon", "force_action_loss_weight": 0.1}
    current = {"repo_id": "daimon", "force_action_loss_weight": 0.01}

    assert check_norm_params_snapshot_matches(saved, current) == []
