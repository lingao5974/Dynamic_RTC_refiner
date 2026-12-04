import json
from types import SimpleNamespace

import pytest
import torch

from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.models.model import Observation
from scripts import zarr_train_ftp1_pytorch as train_module
from scripts.train_pytorch import _get_distributed_timeout_seconds
from scripts.train_pytorch import setup_ddp
from scripts.zarr_train_ftp1_pytorch import _get_epoch_progress
from scripts.zarr_train_ftp1_pytorch import _get_latest_resumable_checkpoint_step
from scripts.zarr_train_ftp1_pytorch import _prepare_checkpoint_directory
from scripts.zarr_train_ftp1_pytorch import _validate_daimon_initialization_checkpoint_layout
from scripts.zarr_train_ftp1_pytorch import _validate_direct_daimon_training
from scripts.zarr_train_ftp1_pytorch import _validate_distributed_config_consistency
from scripts.zarr_train_ftp1_validation_func import combine_validation_action_masks
from scripts.zarr_train_ftp1_validation_func import aggregate_validation_metrics
from scripts.zarr_train_ftp1_validation_func import compute_validation_metrics
from scripts.zarr_train_ftp1_validation_func import sample_tactile_rtc_validation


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
    with pytest.raises(ValueError, match="tactile_rtc=True"):
        _validate_direct_daimon_training(
            uses_lerobot_dataset=True,
            model_config=SimpleNamespace(tactile_rtc=False),
        )

    _validate_direct_daimon_training(
        uses_lerobot_dataset=True,
        model_config=SimpleNamespace(tactile_rtc=True),
    )
    _validate_direct_daimon_training(
        uses_lerobot_dataset=False,
        model_config=SimpleNamespace(tactile_rtc=False),
    )


def test_direct_daimon_contract_is_checked_before_ddp_setup(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    config = SimpleNamespace(
        assets_dirs=tmp_path,
        model=SimpleNamespace(tactile_rtc=False),
        data=SimpleNamespace(
            create=lambda *_: SimpleNamespace(dataset_config_path="", lerobot_data_dir="dataset", data_dirs=[])
        ),
    )
    monkeypatch.setattr(train_module, "setup_ddp", lambda: pytest.fail("DDP setup must not run"))

    with pytest.raises(ValueError, match="tactile_rtc=True"):
        train_module.train_loop(config)


@pytest.mark.parametrize(("saved_late", "current_late"), [(None, True), (False, True), (True, False)])
def test_resume_rejects_changed_tactile_schedule_even_without_strict_config_checks(tmp_path, saved_late, current_late):
    from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
    from scripts.zarr_train_ftp1_utils import check_train_config_consistency

    step = tmp_path / "10"
    step.mkdir()
    saved = {"tactile_rtc": True, "tactile_rtc_split_time": 0.4}
    if saved_late is not None:
        saved["tactile_rtc_late_fusion"] = saved_late
    (step / "model_config.json").write_text(json.dumps(saved))
    current = SimpleNamespace(model=FTP1ModelConfig(
        tactile_rtc=True, tactile_temporal_fusion=True, tactile_rtc_late_fusion=current_late
    ))
    with pytest.raises(ValueError, match="different tactile attention schedule"):
        check_train_config_consistency(current, tmp_path, 10, strict=False)


def test_validation_mask_excludes_unsupervised_indexed_prefix() -> None:
    layout_mask = torch.ones((1, 5, 2), dtype=torch.bool)
    loss_weights = torch.ones((1, 5, 2), dtype=torch.float32)
    loss_weights[:, :3] = 0.0

    metric_mask = combine_validation_action_masks(layout_mask, loss_weights)

    assert not metric_mask[:, :3].any()
    assert metric_mask[:, 3:].all()




def test_tactile_validation_seed_is_repeatable_without_changing_training_rng():
    observation = Observation(
        images={"camera": torch.zeros(1, 2, 2, 3)},
        image_masks={"camera": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 120),
        tactiles={"touch": torch.ones(1)}, initial_tactiles={"touch": torch.zeros(1)},
        rtc_prefix_mask=torch.arange(30)[None] < 13,
    )
    target = torch.zeros(1, 30, 120)
    calls = []

    def sample(device, obs, **kwargs):
        calls.append(kwargs)
        if kwargs.get("return_flow_cache"):
            return kwargs["noise"], kwargs["noise"]
        return kwargs["flow_cache"] + obs.tactiles["touch"].mean()

    model = SimpleNamespace(sample_actions=sample)
    state = torch.get_rng_state().clone()
    first, initial = sample_tactile_rtc_validation(model, "cpu", observation, target, seed=42, return_initial_actions=True)
    second = sample_tactile_rtc_validation(model, "cpu", observation, target, seed=42)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first, initial + 1)
    updated, cold, stale = sample_tactile_rtc_validation(
        model, "cpu", observation, target, seed=42, return_tactile_ablation=True,
    )
    torch.testing.assert_close(updated, first)
    torch.testing.assert_close(stale, cold)
    assert calls[-1]["flow_cache"] is calls[-2]["flow_cache"]
    assert calls[-1]["rtc_prefix_actions"] is calls[-2]["rtc_prefix_actions"]
    assert torch.equal(state, torch.get_rng_state())
    assert len(calls) == 7  # Two ordinary evaluations and one three-call tactile ablation.


def test_rtc_validation_logs_initial_update_and_stale_tactile_with_pooled_metrics():
    target = torch.zeros(1, 4, 120)
    mask = torch.zeros_like(target)
    mask[:, 2:, [57, 58, 59, 60, 61, 62, 92, 118, 119]] = 1
    target[:, :, 57:63] = 2
    target[..., 118:] = 1
    result = compute_validation_metrics(
        sample_actions=target, gt_actions=target, action_masks=mask, domain_names="daimon",
        val_dataset=SimpleNamespace(norm_stats=None), single_arm_action_rep_dim=48,
        arm_joints_dim=7, reserved_action_dim=15, initial_sample_actions=torch.zeros_like(target),
        stale_sample_actions=torch.zeros_like(target),
    )
    pooled = aggregate_validation_metrics([result, result])
    assert pooled["total"]["rtc_initial_joint_rmse"] == 2
    assert pooled["total"]["rtc_updated_joint_rmse"] == 0
    assert pooled["total"]["rtc_stale_tactile_joint_rmse"] == 2
    assert pooled["by_domain"]["daimon"]["rtc_updated_left_contact_f1"] == 1


def test_main_initializes_diagnostics_with_string_checkpoint_base_dir(monkeypatch, tmp_path):
    config = SimpleNamespace(checkpoint_base_dir=str(tmp_path), name="ftp1", exp_name="run")
    monkeypatch.setattr(train_module._config, "cli", lambda: config)
    monkeypatch.setenv("FTP1_STALL_TRACE_SECONDS", "0")
    monkeypatch.delenv("FTP1_DIAGNOSTICS_DIR", raising=False)
    configured = []
    monkeypatch.setattr(train_module, "configure_training_diagnostics", configured.append)
    trained = []
    monkeypatch.setattr(train_module, "train_loop", lambda config, **kwargs: trained.append(config))
    train_module.main()
    assert configured == [tmp_path / "ftp1" / "_logs" / "run" / "diagnostics"]
    assert trained == [config]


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
