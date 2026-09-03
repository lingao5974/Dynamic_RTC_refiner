from types import SimpleNamespace

import pytest
import torch

from scripts import zarr_train_ftp1_pytorch as train_module
from scripts.zarr_train_ftp1_pytorch import _get_epoch_progress
from scripts.zarr_train_ftp1_pytorch import _validate_direct_daimon_index_condition
from scripts.zarr_train_ftp1_validation_func import combine_validation_action_masks
from scripts.zarr_train_ftp1_validation_func import get_rtc_validation_prefix


@pytest.mark.parametrize(
    ("global_step", "expected"),
    [
        (0, (0, 0, 0.25)),
        (3, (0, 3, 1.0)),
        (4, (1, 0, 1.25)),
        (9, (2, 1, 2.5)),
    ],
)
def test_get_epoch_progress_updates_across_infinite_loader(global_step: int, expected: tuple[int, int, float]) -> None:
    assert _get_epoch_progress(global_step, steps_per_epoch=4) == expected


def test_get_epoch_progress_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="global_step"):
        _get_epoch_progress(-1, steps_per_epoch=4)
    with pytest.raises(ValueError, match="steps_per_epoch"):
        _get_epoch_progress(0, steps_per_epoch=0)


def test_direct_daimon_training_requires_index_condition() -> None:
    with pytest.raises(ValueError, match="use_action_index_condition=True"):
        _validate_direct_daimon_index_condition(
            uses_lerobot_dataset=True,
            model_config=SimpleNamespace(use_action_index_condition=False),
        )

    _validate_direct_daimon_index_condition(
        uses_lerobot_dataset=True,
        model_config=SimpleNamespace(use_action_index_condition=True),
    )
    _validate_direct_daimon_index_condition(
        uses_lerobot_dataset=False,
        model_config=SimpleNamespace(use_action_index_condition=False),
    )


def test_direct_daimon_contract_is_checked_before_ddp_setup(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    config = SimpleNamespace(
        assets_dirs=tmp_path,
        model=SimpleNamespace(use_action_index_condition=False),
        data=SimpleNamespace(
            create=lambda *_: SimpleNamespace(dataset_config_path="", lerobot_data_dir="dataset", data_dirs=[])
        ),
    )
    monkeypatch.setattr(train_module, "setup_ddp", lambda: pytest.fail("DDP setup must not run"))

    with pytest.raises(ValueError, match="use_action_index_condition=True"):
        train_module.train_loop(config)


def test_validation_mask_excludes_unsupervised_indexed_prefix() -> None:
    layout_mask = torch.ones((1, 5, 2), dtype=torch.bool)
    loss_weights = torch.ones((1, 5, 2), dtype=torch.float32)
    loss_weights[:, :3] = 0.0

    metric_mask = combine_validation_action_masks(layout_mask, loss_weights)

    assert not metric_mask[:, :3].any()
    assert metric_mask[:, 3:].all()


def test_indexed_validation_uses_ground_truth_as_rtc_previous_plan() -> None:
    gt_actions = torch.randn(2, 5, 2)

    assert get_rtc_validation_prefix(torch.tensor([0, 0]), gt_actions) is None
    assert get_rtc_validation_prefix(torch.tensor([0, 3]), gt_actions) is gt_actions
