import pytest
import torch

from openpi.ftp1_action_groups import compute_weighted_masked_loss
from openpi.ftp1_action_groups import zero_invalid_action_dims


def test_weighted_masked_loss_scales_force_without_renormalizing_weight() -> None:
    loss = torch.ones((1, 1, 3))
    mask = torch.tensor([[[1.0, 1.0, 0.0]]])
    weights = torch.tensor([[[1.0, 0.1, 0.0]]])

    result = compute_weighted_masked_loss(loss, mask, weights)

    assert result.item() == pytest.approx((1.0 + 0.1) / 2.0)


def test_weighted_masked_loss_rejects_negative_weights() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_weighted_masked_loss(
            torch.ones((1, 1, 1)),
            torch.ones((1, 1, 1)),
            -torch.ones((1, 1, 1)),
        )


def test_index_prefix_half_weight_is_an_absolute_loss_multiplier() -> None:
    per_element_loss = torch.ones((1, 30, 1))
    mask = torch.ones_like(per_element_loss)
    weights = torch.ones_like(per_element_loss)
    weights[:, :6] = 0.5

    result = compute_weighted_masked_loss(per_element_loss, mask, weights)

    assert result.item() == pytest.approx((6 * 0.5 + 24) / 30)


def test_zero_invalid_action_dims_removes_unsupervised_noise() -> None:
    values = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    mask = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]])

    result = zero_invalid_action_dims(values, mask)

    torch.testing.assert_close(result, torch.tensor([[[1.0, 0.0, 3.0, 0.0]]]))
