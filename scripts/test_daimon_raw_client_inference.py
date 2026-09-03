import numpy as np
import pytest

from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_ACTION_DIM
from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.daimon_action_layout import DAIMON_MAX_ACTION_INDEX
from openpi.daimon_action_layout import DAIMON_RTC_FROZEN_FUTURE_STEPS
from openpi.daimon_action_layout import DAIMON_STATE_DIM
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from scripts.plot_daimon_raw_client_inference import _extract_pred_as_absolute
from scripts.plot_daimon_raw_client_inference import _extract_server_actions
from scripts.plot_daimon_raw_client_inference import _infer_indexed_chunk
from scripts.plot_daimon_raw_client_inference import _make_action_mask
from scripts.plot_daimon_raw_client_inference import _make_lerobot_dataset_config
from scripts.plot_daimon_raw_client_inference import _print_horizon_metrics
from scripts.plot_daimon_raw_client_inference import _resolve_server_contract_value
from scripts.plot_daimon_raw_client_inference import _validate_server_action_layout


def test_inference_mask_includes_only_joint_gripper_slots() -> None:
    mask = _make_action_mask(
        action_horizon=4,
        action_dim=120,
        single_arm_action_rep_dim=48,
        arm_side="left",
    )
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")

    assert mask.shape == (1, 4, 120)
    assert mask.sum() == 4 * DAIMON_ACTION_DIM
    np.testing.assert_allclose(mask[0, :, [*joint_indices, *gripper_indices]], 1.0)
    np.testing.assert_allclose(mask[0, :, [105, 106, 107, 108, 109, 110]], 0.0)


def test_relative_inference_reconstructs_joint_gripper() -> None:
    current_state = np.asarray([1, 2, 3, 4, 5, 6, 0.08], dtype=np.float32)
    pred_layout = np.zeros((2, 120), dtype=np.float32)
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    pred_layout[:, joint_indices] = [1, 2, 3, 4, 5, 6]
    pred_layout[:, gripper_indices[0]] = 0.02

    reconstructed = _extract_pred_as_absolute(
        pred_layout,
        current_state,
        single_arm_action_rep_dim=48,
        arm_side="left",
        action_joint_rep="relative",
    )

    assert reconstructed.shape == (2, DAIMON_ACTION_DIM)
    np.testing.assert_allclose(
        reconstructed[:, :DAIMON_STATE_DIM],
        np.asarray([[2, 4, 6, 8, 10, 12, 0.1]] * 2),
    )


def test_server_action_response_accepts_only_the_expected_single_trajectory() -> None:
    expected = np.zeros((1, 4, 120), dtype=np.float32)
    actual = _extract_server_actions(
        {"actions": expected},
        expected_action_horizon=4,
        expected_action_dim=120,
    )
    assert actual.shape == (4, 120)

    with pytest.raises(KeyError, match="neither"):
        _extract_server_actions({}, expected_action_horizon=4, expected_action_dim=120)
    with pytest.raises(ValueError, match="shape mismatch"):
        _extract_server_actions(
            {"actions": np.zeros((4, 119), dtype=np.float32)},
            expected_action_horizon=4,
            expected_action_dim=120,
        )
    with pytest.raises(ValueError, match="NaN/Inf"):
        _extract_server_actions(
            {"actions": np.full((4, 120), np.nan, dtype=np.float32)},
            expected_action_horizon=4,
            expected_action_dim=120,
        )


def test_indexed_inference_replans_every_ten_frames() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.requested_indices = []

        def infer(self, request: dict) -> dict:
            action_index = request["action_index"]
            self.requested_indices.append(action_index)
            return {
                "actions": np.full((30, 2), action_index, dtype=np.float32),
                "action_index": action_index,
                "plan_id": "same-plan",
            }

    client = FakeClient()

    def build_observation(current_frame: int) -> tuple[dict, np.ndarray, np.ndarray]:
        return {}, np.asarray([current_frame], dtype=np.float32), np.zeros((30, 2), dtype=np.float32)

    stitched, chunk_start_raw = _infer_indexed_chunk(
        client,
        build_observation=build_observation,
        frame_index_30hz=30,
        num_30hz_frames=60,
        nominal_action_horizon=30,
        output_action_horizon=30,
        action_dim=2,
        actions_to_absolute=lambda actions, _current_raw: actions,
        replan_interval=10,
    )

    assert client.requested_indices == [0, 10, 20]
    np.testing.assert_allclose(stitched[:10], 0)
    np.testing.assert_allclose(stitched[10:20], 10)
    np.testing.assert_allclose(stitched[20:30], 20)
    np.testing.assert_allclose(chunk_start_raw, [30])


def test_indexed_inference_stops_at_25_and_converts_each_segment_with_its_current_state() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.requested_indices = []

        def infer(self, request: dict) -> dict:
            action_index = request["action_index"]
            self.requested_indices.append(action_index)
            # Relative actions are expressed against current_raw = 30 + action_index.
            relative_value = 100.0 - (30.0 + action_index)
            return {
                "actions": np.full((30, 2), relative_value, dtype=np.float32),
                "action_index": action_index,
                "plan_id": "same-plan",
            }

    client = FakeClient()

    def build_observation(current_frame: int) -> tuple[dict, np.ndarray, np.ndarray]:
        return {}, np.asarray([current_frame], dtype=np.float32), np.zeros((30, 2), dtype=np.float32)

    stitched, _ = _infer_indexed_chunk(
        client,
        build_observation=build_observation,
        frame_index_30hz=30,
        num_30hz_frames=60,
        nominal_action_horizon=30,
        output_action_horizon=30,
        action_dim=2,
        actions_to_absolute=lambda actions, current_raw: actions + current_raw[0],
        max_action_index=DAIMON_MAX_ACTION_INDEX,
        replan_interval=1,
    )

    assert client.requested_indices == list(range(DAIMON_MAX_ACTION_INDEX + 1))
    np.testing.assert_allclose(stitched, 100.0)


def test_server_metadata_drives_contract_and_rejects_cli_mismatch() -> None:
    metadata = {"action_joint_rep": "relative"}
    assert (
        _resolve_server_contract_value(
            "action_joint_rep",
            None,
            metadata,
            fallback="mix",
            cast=str,
        )
        == "relative"
    )
    with pytest.raises(ValueError, match="contract mismatch"):
        _resolve_server_contract_value(
            "action_joint_rep",
            "mix",
            metadata,
            fallback="relative",
            cast=str,
        )


def test_server_layout_metadata_rejects_old_version_or_column_order() -> None:
    _validate_server_action_layout(
        {
            "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
            "daimon_action_columns": list(DAIMON_ACTION_COLUMNS),
        }
    )
    with pytest.raises(ValueError, match="layout mismatch"):
        _validate_server_action_layout({"daimon_action_layout_version": "old-layout"})
    with pytest.raises(ValueError, match="column mismatch"):
        _validate_server_action_layout({"daimon_action_columns": list(reversed(DAIMON_ACTION_COLUMNS))})


def test_realtime_server_requires_complete_v14_contract() -> None:
    metadata = {
        "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
        "daimon_action_columns": list(DAIMON_ACTION_COLUMNS),
        "action_joint_rep": "relative",
        "relative_action_reference": "indexed_current_state",
        "max_action_index": DAIMON_MAX_ACTION_INDEX,
        "rtc_frozen_future_steps": DAIMON_RTC_FROZEN_FUTURE_STEPS,
        "rtc_semantics": "clean_prefix_action_index_to_action_index_plus_3_exclusive",
    }
    _validate_server_action_layout(metadata, require_indexed_contract=True)

    for missing_key in metadata:
        incomplete = dict(metadata)
        incomplete.pop(missing_key)
        with pytest.raises(ValueError, match="Realtime server"):
            _validate_server_action_layout(incomplete, require_indexed_contract=True)


def test_lerobot_prompt_uses_dataset_by_default_and_allows_override(tmp_path) -> None:
    common = {
        "data_dir": tmp_path,
        "data_dirs": [],
        "repo_id": "daimon",
        "assets_base_dir": tmp_path,
        "image_size": 224,
        "tactile_history_frames": 6,
        "tactile_modality": "defm",
        "tactile_sensor_name": "daimon",
        "single_arm_action_rep_dim": 48,
        "reserved_action_dim": 15,
        "action_joint_rep": "relative",
        "val_ratio": 0.01,
        "seed": 42,
        "daimon_video_backend": "lerobot",
        "lerobot_video_tolerance_s": 0.02,
        "lerobot_video_backend": "pyav",
    }

    dataset_prompt = _make_lerobot_dataset_config(prompt=None, **common)
    override_prompt = _make_lerobot_dataset_config(prompt="override task.", **common)

    assert dataset_prompt.prompt == ""
    assert override_prompt.prompt == "override task."


def test_horizon_metrics_report_joints_and_gripper(capsys: pytest.CaptureFixture[str]) -> None:
    raw = np.zeros((1, DAIMON_ACTION_DIM), dtype=np.float32)
    pred = np.zeros_like(raw)
    pred[:, :6] = 1.0
    pred[:, 6] = 2.0

    _print_horizon_metrics([(0, raw, pred)])

    output = capsys.readouterr().out
    assert "rmse_gripper" in output
    assert "rmse_force" not in output
    assert "1.000000  1.000000  2.000000  2.000000" in output
