from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_MAX_ACTION_INDEX
from openpi.daimon_action_layout import DAIMON_PACKAGED_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.daimon_action_layout import get_daimon_prediction_start
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset
from openpi.dataset_lerobot_daimon import _read_video_rgb
from openpi.dataset_lerobot_daimon import _read_video_rgb_frames_opencv


@pytest.fixture
def encoded_video(tmp_path):
    path = tmp_path / "frames.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (32, 24))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    for _ in range(48):
        writer.write(rng.integers(0, 256, (24, 32, 3), dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("indices", [[0], [47], [0, 0, 0, 3, 6, 9], [31, 16, 31, 17], [18, 21, 24, 27, 30, 33]])
def test_random_access_video_matches_full_decode_with_padding_and_reordering(encoded_video, indices):
    reference = _read_video_rgb(encoded_video, 16)
    selected = _read_video_rgb_frames_opencv(encoded_video, np.asarray(indices), image_size=16)
    np.testing.assert_array_equal(selected, reference[indices])


@pytest.mark.parametrize("indices", [[], [-1], [[0, 1]]])
def test_random_access_video_rejects_invalid_frame_indices(encoded_video, indices):
    with pytest.raises(ValueError, match="frame indices"):
        _read_video_rgb_frames_opencv(encoded_video, np.asarray(indices), image_size=16)


def test_random_access_video_does_not_substitute_frames_past_end(encoded_video):
    with pytest.raises(IndexError, match="frame 48"):
        _read_video_rgb_frames_opencv(encoded_video, np.asarray([45, 48]), image_size=16)
    # The failed read releases its decoder and does not poison the next sample.
    selected = _read_video_rgb_frames_opencv(encoded_video, np.asarray([0]), image_size=16)
    assert selected.shape == (1, 16, 16, 3)


def _dataset_without_io() -> DaimonLeRobotDataset:
    dataset = object.__new__(DaimonLeRobotDataset)
    dataset.data_config = SimpleNamespace(
        single_arm_action_rep_dim=48,
        reserved_action_dim=15,
        action_joint_rep="relative",
    )
    dataset.tactile_history_frames = 6
    dataset.daimon_video_backend = "episode_cache"
    return dataset


def test_state_and_action_use_only_joint_gripper_slots() -> None:
    dataset = _dataset_without_io()
    state_raw = np.asarray([1, 2, 3, 4, 5, 6, 0.075], dtype=np.float32)
    action_raw = np.asarray([[11, 12, 13, 14, 15, 16, 0.1]], dtype=np.float32)
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    inactive_force_indices = (105, 106, 107, 108, 109, 110)

    state, state_mask = dataset._map_state_to_ftp1_layout(state_raw)  # noqa: SLF001
    action, action_mask = dataset._map_action_to_ftp1_layout(action_raw)  # noqa: SLF001
    action_loss_weight = dataset._make_action_loss_weights(action_mask, 0)  # noqa: SLF001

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


def test_action_loss_weights_mask_steps_before_index() -> None:
    dataset = _dataset_without_io()
    _, action_mask = dataset._map_action_to_ftp1_layout(  # noqa: SLF001
        np.zeros((4, len(DAIMON_ACTION_COLUMNS)), dtype=np.float32)
    )

    weights = dataset._make_action_loss_weights(action_mask, 2)  # noqa: SLF001

    valid = action_mask > 0
    np.testing.assert_allclose(weights[:2][valid[:2]], 0.0)
    np.testing.assert_allclose(weights[2:][valid[2:]], 1.0)
    np.testing.assert_allclose(weights[~valid], 0.0)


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


def test_nonrelative_representation_is_rejected() -> None:
    dataset = _dataset_without_io()
    dataset.data_config.action_joint_rep = "mix"
    state = np.asarray([1, 2, 3, 4, 5, 6, 0.08], dtype=np.float32)
    actions = np.asarray([[2, 4, 6, 8, 10, 12, 0.1]], dtype=np.float32)
    with pytest.raises(ValueError, match="requires action_joint_rep='relative'"):
        dataset._convert_actions_to_configured_joint_rep(state, actions)  # noqa: SLF001


def test_indexed_sample_expresses_actions_relative_to_indexed_state() -> None:
    dataset = _dataset_without_io()
    dataset.action_horizon = 30
    dataset.episode_infos = [SimpleNamespace(length_30hz=30, left_tactile_len=1, right_tactile_len=1)]
    dataset.skip_normalization = True
    dataset.domain_name = "daimon"
    dataset.tactile_sensor_name = "daimon"

    robot_joints = np.repeat(np.arange(30, dtype=np.float32)[:, None], len(DAIMON_STATE_COLUMNS), axis=1)
    robot_actions = robot_joints + 10.0
    episode = {
        "robot_joints": robot_joints,
        "robot_actions": robot_actions,
        "front_frame_indices": np.arange(30),
        "left_camera_frame_indices": np.arange(30),
        "prompts": ["move"] * 30,
    }
    dataset._global_to_episode_frame = lambda _: (0, 0)  # type: ignore[method-assign]  # noqa: SLF001
    dataset._load_episode = lambda _: episode  # type: ignore[method-assign]  # noqa: SLF001
    dataset._read_camera_frame = (  # type: ignore[method-assign]  # noqa: SLF001
        lambda *_: np.zeros((1, 1, 3), dtype=np.uint8)
    )
    dataset._read_tactile_history = (  # type: ignore[method-assign]  # noqa: SLF001
        lambda *_: np.zeros((6, 1, 1, 3), dtype=np.uint8)
    )

    sample_at_zero = dataset.get_indexed_sample(0, 0)
    sample_at_five = dataset.get_indexed_sample(0, 5)
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    active_indices = [*joint_indices, *gripper_indices]

    np.testing.assert_allclose(sample_at_zero["actions"][:, active_indices], robot_actions - robot_joints[0])
    np.testing.assert_allclose(sample_at_five["actions"][:, active_indices], robot_actions - robot_joints[5])
    np.testing.assert_allclose(
        sample_at_five["actions"][:, active_indices],
        sample_at_zero["actions"][:, active_indices] - 5.0,
    )
    np.testing.assert_allclose(sample_at_five["action_mask"][:, active_indices], 1.0)
    np.testing.assert_allclose(sample_at_five["action_loss_weight"][:8, active_indices], 0.0)
    np.testing.assert_allclose(sample_at_five["action_loss_weight"][8:, active_indices], 1.0)
    np.testing.assert_allclose(sample_at_zero["chunk_start_state"][0, active_indices], robot_joints[0])
    np.testing.assert_allclose(sample_at_five["chunk_start_state"][0, active_indices], robot_joints[0])
    np.testing.assert_array_equal(sample_at_five["chunk_start_state_mask"], np.ones((1,), dtype=np.bool_))
    np.testing.assert_allclose(sample_at_five["state"][0, active_indices], robot_joints[5])


def test_daimon_rtc_prediction_window_reserves_current_plus_two_future_steps_and_stops_at_25() -> None:
    assert get_daimon_prediction_start(0) == 0
    assert get_daimon_prediction_start(5) == 8
    assert get_daimon_prediction_start(DAIMON_MAX_ACTION_INDEX) == 28
    dataset = _dataset_without_io()
    max_index_weights = dataset._make_action_loss_weights(  # noqa: SLF001
        np.ones((30, 1), dtype=np.float32),
        get_daimon_prediction_start(DAIMON_MAX_ACTION_INDEX),
    )
    np.testing.assert_array_equal(max_index_weights[:28], 0.0)
    np.testing.assert_array_equal(max_index_weights[28:], 1.0)
    for invalid_index in (26, 29):
        with pytest.raises(ValueError, match=r"\[0, 25\]"):
            get_daimon_prediction_start(invalid_index)
        with pytest.raises(ValueError, match=r"\[0, 25\]"):
            dataset.get_indexed_sample(0, invalid_index)


def test_streaming_norm_stats_include_every_indexed_action_reference() -> None:
    dataset = _dataset_without_io()
    dataset.action_horizon = 2
    dataset.episode_infos = [SimpleNamespace(length_30hz=2)]

    robot_joints = np.asarray([[0.0] * 7, [5.0] * 7], dtype=np.float32)
    robot_actions = np.asarray([[10.0] * 7, [30.0] * 7], dtype=np.float32)
    episode = {"robot_joints": robot_joints, "robot_actions": robot_actions}
    dataset._global_to_episode_frame = lambda _: (0, 0)  # type: ignore[method-assign]  # noqa: SLF001
    dataset._load_lerobot_jsonl_episode_metadata = lambda _: episode  # type: ignore[method-assign]  # noqa: SLF001

    stats = dataset._generate_streaming_zscore_stats([0], None)  # noqa: SLF001
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(48, arm_side="left")
    active_indices = [*joint_indices, *gripper_indices]

    # Index 0 contributes [10, 30]. Index 1 has no supervised postfix in this
    # miniature horizon, but its visible clean action contributes 30 - 5 = 25.
    np.testing.assert_allclose(stats["params"]["actions"]["mean"][active_indices], 65.0 / 3.0)
    np.testing.assert_allclose(stats["params"]["state"]["mean"][active_indices], 2.5)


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
        state_rows[0],
    )
    np.testing.assert_allclose(
        dataset._extract_lerobot_values(row, "action", DAIMON_ACTION_COLUMNS),  # noqa: SLF001
        action_rows[0][:7],
    )


def test_tactile_history_uses_only_subframe_zero_from_six_30hz_rows() -> None:
    dataset = _dataset_without_io()
    frames = np.arange(18, dtype=np.uint8).reshape(18, 1, 1, 1)
    episode = {
        "left_frame_indices": np.arange(0, 18, 3, dtype=np.int64),
        "left_defm": frames,
    }

    history = dataset._read_tactile_history(episode, "left_defm", 5, len(frames))  # noqa: SLF001

    assert history.shape == (6, 1, 1, 1)
    assert history[:, 0, 0, 0].tolist() == [0, 3, 6, 9, 12, 15]
