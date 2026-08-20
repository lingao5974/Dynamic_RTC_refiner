import pytest
import torch

from openpi.models_pytorch.ftp1_realtime_gripper_planner import FTP1RealtimePlanner
from openpi.models_pytorch.ftp1_realtime_gripper_planner import FTP1RealtimePlannerConfig
from openpi.models_pytorch.ftp1_realtime_gripper_planner import mask_executed_high_rate_prefix


def _planner() -> FTP1RealtimePlanner:
    return FTP1RealtimePlanner(
        action_dim=8,
        action_horizon=4,
        upsample_factor=3,
        tactile_history_frames=3,
        vlm_kv_dim=8,
        tactile_token_dim=6,
        hidden_dim=16,
        num_layers=1,
        num_heads=4,
        mlp_dim=32,
    ).eval()


def _forward(planner: FTP1RealtimePlanner, action_index: int):
    return planner(
        vlm_key=torch.randn(1, 2, 5, 4),
        vlm_value=torch.randn(1, 2, 5, 4),
        current_state=torch.randn(1, 8),
        nominal_actions=torch.randn(1, 4, 8),
        tactile_tokens=torch.randn(1, 3, 2, 6),
        action_index=action_index,
        vlm_pad_mask=torch.ones(1, 5, dtype=torch.bool),
        tactile_pad_mask=torch.ones(1, 3, 2, dtype=torch.bool),
        nominal_valid_mask=torch.ones(1, 4, dtype=torch.bool),
    )


def test_mask_executed_prefix_preserves_absolute_timeline() -> None:
    values = torch.arange(12).reshape(1, 12, 1).float()
    masked, valid = mask_executed_high_rate_prefix(values, 2, upsample_factor=3)

    assert valid.tolist() == [[False] * 6 + [True] * 6]
    assert masked[0, :6].eq(0).all()
    torch.testing.assert_close(masked[0, 6:], values[0, 6:])


def test_forward_masks_prefix_without_shifting_output() -> None:
    output = _forward(_planner(), action_index=2)

    assert output.relative_position.shape == (1, 12, 1)
    assert output.valid_mask.tolist() == [[False] * 6 + [True] * 6]
    assert output.future_steps.tolist() == [6]
    assert torch.isfinite(output.relative_position).all()
    assert output.relative_position[:, :6].eq(0).all()


def test_masked_loss_ignores_executed_prefix() -> None:
    planner = _planner()
    output = _forward(planner, action_index=2)
    target = output.relative_position.detach().clone()
    target[:, :6] = 1_000_000

    assert planner.masked_loss(output, target).item() == pytest.approx(0.0)


def test_config_rejects_old_force_semantics() -> None:
    with pytest.raises(ValueError, match="gripper_position_relative_delta"):
        FTP1RealtimePlannerConfig(
            action_dim=8,
            action_horizon=4,
            vlm_kv_dim=8,
            tactile_token_dim=6,
            output_semantics="gripper_force_relative_delta",
        )
