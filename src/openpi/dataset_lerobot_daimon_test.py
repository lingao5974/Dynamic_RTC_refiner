from types import SimpleNamespace

import numpy as np

from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_PACKAGED_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset


def _dataset_without_io() -> DaimonLeRobotDataset:
    dataset = object.__new__(DaimonLeRobotDataset)
    dataset.data_config = SimpleNamespace(
        single_arm_action_rep_dim=48,
        reserved_action_dim=15,
        action_joint_rep="relative",
    )
    dataset.current_subframe = 1
    dataset.realtime_upsample_factor = 3
    return dataset


def test_state_and_action_use_only_joint_gripper_slots() -> None:
    dataset = _dataset_without_io()
    state_raw = np.asarray([1, 2, 3, 4, 5, 6, 0.075], dtype=np.float32)
    action_raw = np.asarray([[11, 12, 13, 14, 15, 16, 0.1]], dtype=np.float32)
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    inactive_force_indices = (105, 106, 107, 108, 109, 110)

    state, state_mask = dataset._map_state_to_ftp1_layout(state_raw)  # noqa: SLF001
    action, action_mask = dataset._map_action_to_ftp1_layout(action_raw)  # noqa: SLF001
    action_loss_weight = dataset._make_action_loss_weights(action_mask)  # noqa: SLF001

    np.testing.assert_allclose(state[0, joint_indices], state_raw[:6])
    assert state[0, gripper_indices[0]] == state_raw[6]
    np.testing.assert_allclose(action[0, joint_indices], action_raw[0, :6])
    assert action[0, gripper_indices[0]] == action_raw[0, 6]
    np.testing.assert_allclose(action[0, inactive_force_indices], 0.0)
    np.testing.assert_allclose(state_mask[0, [*joint_indices, *gripper_indices]], 1.0)
    np.testing.assert_allclose(action_mask[0, [*joint_indices, *gripper_indices]], 1.0)
    np.testing.assert_allclose(action_mask[0, inactive_force_indices], 0.0)
    np.testing.assert_allclose(action_loss_weight[0, [*joint_indices, *gripper_indices]], 1.0)
    np.testing.assert_allclose(action_loss_weight[0, inactive_force_indices], 0.0)


def test_relative_representation_changes_all_joints_and_gripper() -> None:
    dataset = _dataset_without_io()
    state = np.asarray([1, 2, 3, 4, 5, 6, 0.08], dtype=np.float32)
    actions = np.asarray([[2, 4, 6, 8, 10, 12, 0.1]], dtype=np.float32)
    represented = dataset._convert_actions_to_configured_joint_rep(state, actions)  # noqa: SLF001
    np.testing.assert_allclose(
        represented[0],
        [1, 2, 3, 4, 5, 6, 0.02],
        atol=1e-7,
    )


def test_mix_representation_keeps_gripper_absolute() -> None:
    dataset = _dataset_without_io()
    dataset.data_config.action_joint_rep = "mix"
    state = np.asarray([1, 2, 3, 4, 5, 6, 0.08], dtype=np.float32)
    actions = np.asarray([[2, 4, 6, 8, 10, 12, 0.1]], dtype=np.float32)
    represented = dataset._convert_actions_to_configured_joint_rep(state, actions)  # noqa: SLF001
    np.testing.assert_allclose(
        represented[0],
        [1, 2, 3, 4, 5, 6, 0.1],
        atol=1e-7,
    )


def test_extract_uses_independent_state_and_action_column_windows() -> None:
    dataset = _dataset_without_io()
    state_rows = [[float(index + column / 10) for column in range(7)] for index in range(3)]
    action_rows = [[float(index + column / 10) for column in range(13)] for index in range(5)]
    row = {
        "observation.state": np.asarray(state_rows).reshape(-1).tolist(),
        "observation.state_columns": list(DAIMON_STATE_COLUMNS) * 3,
        "action": np.asarray(action_rows).reshape(-1).tolist(),
        "action_columns": list(DAIMON_PACKAGED_ACTION_COLUMNS) * 5,
    }
    np.testing.assert_allclose(
        dataset._extract_lerobot_values(row, "observation.state", DAIMON_STATE_COLUMNS),  # noqa: SLF001
        state_rows[1],
    )
    np.testing.assert_allclose(
        dataset._extract_lerobot_values(row, "action", DAIMON_ACTION_COLUMNS),  # noqa: SLF001
        action_rows[1][:7],
    )


def test_realtime_extract_preserves_all_three_action_subframes() -> None:
    dataset = _dataset_without_io()
    action_rows = [[float(index + column / 10) for column in range(13)] for index in range(3)]
    row = {
        "action": np.asarray(action_rows).reshape(-1).tolist(),
        "action_columns": list(DAIMON_PACKAGED_ACTION_COLUMNS) * 3,
    }

    window = dataset._extract_lerobot_value_window(row, "action", DAIMON_ACTION_COLUMNS)  # noqa: SLF001

    assert window.shape == (3, 7)
    np.testing.assert_allclose(window, np.asarray(action_rows)[:, :7])


def test_realtime_target_masks_executed_prefix_without_shifting(monkeypatch) -> None:
    dataset = _dataset_without_io()
    dataset.action_horizon = 4
    dataset.realtime_upsample_factor = 3
    dataset.tactile_history_frames = 3
    dataset.daimon_video_backend = "episode_cache"
    monkeypatch.setattr(np.random, "randint", lambda start, stop: 2)

    action_windows = np.zeros((5, 3, 7), dtype=np.float32)
    action_windows[..., 6] = np.arange(15, dtype=np.float32).reshape(5, 3)
    state_windows = np.zeros((5, 3, 7), dtype=np.float32)
    frame_indices = [np.arange(index * 3, index * 3 + 3) for index in range(5)]
    episode = {
        "robot_action_windows": action_windows,
        "robot_joint_windows": state_windows,
        "left_frame_indices": frame_indices,
        "right_frame_indices": frame_indices,
        "left_defm": np.zeros((15, 2, 2, 3), dtype=np.uint8),
        "right_defm": np.zeros((15, 2, 2, 3), dtype=np.uint8),
    }
    sample = {"state": dataset._map_state_to_ftp1_layout(np.zeros(7, dtype=np.float32))[0]}  # noqa: SLF001
    info = SimpleNamespace(length_30hz=5, left_tactile_len=15, right_tactile_len=15)

    dataset._add_realtime_gripper_fields(  # noqa: SLF001
        sample,
        episode=episode,
        info=info,
        frame_idx=0,
        raw_state=np.zeros(7, dtype=np.float32),
        left_tactile=episode["left_defm"][:3],
        right_tactile=episode["right_defm"][:3],
    )

    assert sample["planner_target_actions"].shape == (12, 120)
    assert sample["planner_execution_mask"].tolist() == [False] * 6 + [True] * 6
    assert not sample["planner_target_mask"][:6].any()
    np.testing.assert_allclose(
        sample["planner_target_actions"][6:],
        dataset._map_action_to_ftp1_layout(action_windows[:4].reshape(12, 7))[0][6:],  # noqa: SLF001
    )
