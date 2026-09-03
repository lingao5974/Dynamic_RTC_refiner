import json
from types import SimpleNamespace

import pytest
import torch

from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from scripts import zarr_train_ftp1_pytorch as train_module
from scripts.train_pytorch import _get_distributed_timeout_seconds
from scripts.train_pytorch import setup_ddp
from scripts.zarr_train_ftp1_pytorch import _get_epoch_progress
from scripts.zarr_train_ftp1_pytorch import _get_latest_resumable_checkpoint_step
from scripts.zarr_train_ftp1_pytorch import _prepare_checkpoint_directory
from scripts.zarr_train_ftp1_pytorch import _validate_daimon_initialization_checkpoint_layout
from scripts.zarr_train_ftp1_pytorch import _validate_direct_daimon_index_condition
from scripts.zarr_train_ftp1_pytorch import _validate_distributed_config_consistency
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


def test_distributed_config_consistency_detects_rank_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "_distributed_config_fingerprint", lambda _config: "local")
    monkeypatch.setattr(train_module.dist, "get_world_size", lambda: 2)

    def fake_all_gather(output, _fingerprint) -> None:
        output[:] = ["local", "remote"]

    monkeypatch.setattr(train_module.dist, "all_gather_object", fake_all_gather)
    with pytest.raises(ValueError, match="different training configurations"):
        _validate_distributed_config_consistency(SimpleNamespace(), use_ddp=True)


def test_checkpoint_directory_overwrite_is_rank_zero_only(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    checkpoint_dir = tmp_path / "experiment"
    checkpoint_dir.mkdir()
    marker = checkpoint_dir / "keep-on-worker"
    marker.write_text("worker must not mutate shared storage")
    config = SimpleNamespace(checkpoint_dir=checkpoint_dir, resume=False, overwrite=True)

    def fake_broadcast(objects, src) -> None:
        assert src == 0
        assert objects == [None]
        objects[0] = {"ok": True, "resuming": False, "latest_step": None}

    monkeypatch.setattr(train_module.dist, "broadcast_object_list", fake_broadcast)
    resuming, returned_dir, latest_step = _prepare_checkpoint_directory(
        config,
        use_ddp=True,
        is_main=False,
    )

    assert not resuming
    assert returned_dir == checkpoint_dir
    assert latest_step is None
    assert marker.exists()


def test_checkpoint_directory_rank_zero_replaces_existing_directory(tmp_path) -> None:
    checkpoint_dir = tmp_path / "experiment"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "stale").write_text("old")
    config = SimpleNamespace(checkpoint_dir=checkpoint_dir, resume=False, overwrite=True)

    resuming, returned_dir, latest_step = _prepare_checkpoint_directory(
        config,
        use_ddp=False,
        is_main=True,
    )

    assert not resuming
    assert returned_dir == checkpoint_dir
    assert latest_step is None
    assert checkpoint_dir.is_dir()
    assert not (checkpoint_dir / "stale").exists()


def test_latest_resumable_checkpoint_skips_incomplete_newer_step(tmp_path) -> None:
    complete = tmp_path / "100"
    complete.mkdir()
    for filename in train_module._RESUME_REQUIRED_FILES:
        (complete / filename).touch()
    incomplete = tmp_path / "200"
    incomplete.mkdir()
    (incomplete / "model.safetensors").touch()

    assert _get_latest_resumable_checkpoint_step(tmp_path) == 100


def test_daimon_initialization_checkpoint_requires_current_layout(tmp_path) -> None:
    checkpoint_dir = tmp_path / "100"
    normalization_dir = checkpoint_dir / "normalization"
    normalization_dir.mkdir(parents=True)
    (checkpoint_dir / "model.safetensors").touch()

    with pytest.raises(ValueError, match="no action-layout metadata"):
        _validate_daimon_initialization_checkpoint_layout(str(checkpoint_dir))
    with pytest.raises(ValueError, match="no action-layout metadata"):
        _validate_daimon_initialization_checkpoint_layout(str(checkpoint_dir), allow_layout_migration=True)

    snapshot_path = normalization_dir / "norm_params_snapshot.json"
    snapshot_path.write_text(json.dumps({"daimon_action_layout_version": "stale"}))
    with pytest.raises(ValueError, match="action layout mismatch"):
        _validate_daimon_initialization_checkpoint_layout(str(checkpoint_dir))
    assert _validate_daimon_initialization_checkpoint_layout(
        str(checkpoint_dir), allow_layout_migration=True
    )

    snapshot_path.write_text(json.dumps({"daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION}))
    assert not _validate_daimon_initialization_checkpoint_layout(str(checkpoint_dir))


def test_distributed_timeout_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", "123")
    assert _get_distributed_timeout_seconds() == 123

    monkeypatch.setenv("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        _get_distributed_timeout_seconds()


def test_setup_ddp_applies_explicit_process_group_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", "321")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda **kwargs: captured.update(kwargs))

    use_ddp, local_rank, device = setup_ddp()

    assert use_ddp
    assert local_rank == 0
    assert device.type == "cpu"
    assert captured["backend"] == "gloo"
    assert captured["timeout"].total_seconds() == 321
