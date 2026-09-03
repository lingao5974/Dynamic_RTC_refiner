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


def test_indexed_suffix_loss_normalizes_each_sample_by_its_supervised_count() -> None:
    per_element_loss = torch.stack(
        [
            torch.full((30, 1), 2.0),
            torch.full((30, 1), 4.0),
        ]
    ).requires_grad_()
    mask = torch.ones_like(per_element_loss)
    weights = torch.ones_like(per_element_loss)
    weights[1, :27] = 0.0

    result = compute_weighted_masked_loss(
        per_element_loss,
        mask,
        weights,
        normalize_by_supervised_count_per_sample=True,
    )

    # The 30-step cold-start sample and 3-step index-25 sample contribute
    # equally; their respective supervised means are 2 and 4.
    assert result.item() == pytest.approx(3.0)
    result.backward()
    assert per_element_loss.grad is not None
    assert per_element_loss.grad[0].sum().item() == pytest.approx(0.5)
    assert per_element_loss.grad[1].sum().item() == pytest.approx(0.5)


def test_all_daimon_indices_receive_equal_total_gradient() -> None:
    per_element_loss = torch.ones((26, 30, 1), requires_grad=True)
    mask = torch.ones_like(per_element_loss)
    weights = torch.zeros_like(per_element_loss)
    for action_index in range(26):
        prediction_start = 0 if action_index == 0 else action_index + 2
        weights[action_index, prediction_start:] = 1.0

    result = compute_weighted_masked_loss(
        per_element_loss,
        mask,
        weights,
        normalize_by_supervised_count_per_sample=True,
    )

    assert result.item() == pytest.approx(1.0)
    result.backward()
    assert per_element_loss.grad is not None
    total_gradient_per_index = per_element_loss.grad.sum(dim=(1, 2))
    torch.testing.assert_close(total_gradient_per_index, torch.full((26,), 1.0 / 26.0))


def test_indexed_suffix_loss_keeps_positive_weights_as_absolute_multipliers() -> None:
    per_element_loss = torch.ones((1, 3, 1))
    mask = torch.ones_like(per_element_loss)
    weights = torch.tensor([[[1.0], [0.1], [0.0]]])

    result = compute_weighted_masked_loss(
        per_element_loss,
        mask,
        weights,
        normalize_by_supervised_count_per_sample=True,
    )

    assert result.item() == pytest.approx((1.0 + 0.1) / 2.0)


def test_indexed_suffix_loss_counts_only_valid_positive_weight_elements() -> None:
    per_element_loss = torch.tensor([[[1.0], [100.0], [100.0]]])
    mask = torch.tensor([[[1.0], [0.0], [1.0]]])
    weights = torch.tensor([[[1.0], [1.0], [0.0]]])

    result = compute_weighted_masked_loss(
        per_element_loss,
        mask,
        weights,
        normalize_by_supervised_count_per_sample=True,
    )

    assert result.item() == pytest.approx(1.0)


def test_indexed_suffix_loss_rejects_samples_without_supervision() -> None:
    per_element_loss = torch.tensor([[[100.0]], [[3.0]]])
    mask = torch.ones_like(per_element_loss)
    weights = torch.tensor([[[0.0]], [[1.0]]])

    with pytest.raises(ValueError, match="at least one supervised element"):
        compute_weighted_masked_loss(
            per_element_loss,
            mask,
            weights,
            normalize_by_supervised_count_per_sample=True,
        )


def test_zero_invalid_action_dims_removes_unsupervised_noise() -> None:
    values = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    mask = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]])

    result = zero_invalid_action_dims(values, mask)

    torch.testing.assert_close(result, torch.tensor([[[1.0, 0.0, 3.0, 0.0]]]))
