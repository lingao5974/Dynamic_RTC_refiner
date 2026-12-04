import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openpi.daimon_action_layout import get_daimon_contact_layout_indices
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.dataset_daimon_tactile_rtc import DaimonTactileRTCDataset
from openpi.dataset_daimon_tactile_rtc import read_raw_episode_metadata
from openpi.dataset_lerobot_daimon import _read_video_rgb
from openpi.normalization import apply_norm_stats


@pytest.fixture
def rtc_dataset(tmp_path, monkeypatch):
    episode = tmp_path / "episode_001"
    episode.mkdir()
    robot_keys = [
        "sample_index",
        "timestamp",
        *[f"joint_{i}" for i in range(1, 7)],
        "gripper",
        "left_contact",
        "right_contact",
    ]
    with (episode / "robot_change.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=robot_keys)
        writer.writeheader()
        for i in range(120):
            writer.writerow(dict(zip(robot_keys, [i, i / 90, *[i / 100] * 6, i / 1000, i % 2, 1 - i % 2], strict=True)))
    sync_keys = ["sample_index", "camera_f_video_frame", "camera_l_video_frame", "sensor_left_fid", "sensor_right_fid"]
    with (episode / "sync_index.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=sync_keys)
        writer.writeheader()
        for i in range(120):
            # Original sensor streams may lag and repeat; processed change
            # videos are already aligned to robot rows and must ignore these IDs.
            writer.writerow(dict(zip(sync_keys, [i, i // 3, i // 3, i // 2 + 1, i // 3 + 1], strict=True)))
    monkeypatch.setattr("openpi.dataset_daimon_tactile_rtc._video_frame_count", lambda path: 120)
    monkeypatch.setattr(
        "openpi.dataset_daimon_tactile_rtc._read_video_rgb",
        lambda path, size: np.broadcast_to(
            np.arange(120, dtype=np.uint8)[:, None, None, None], (120, size, size, 3)
        ).copy(),
    )
    config = SimpleNamespace(
        data_dir=str(tmp_path),
        lerobot_data_dir=str(tmp_path),
        data_dirs=[],
        repo_id="test",
        assets_dirs=tmp_path / "assets",
        image_size=8,
        tactile_history_frames=6,
        tactile_modality="defm_change",
        tactile_sensor_name="daimon",
        single_arm_action_rep_dim=48,
        reserved_action_dim=15,
        action_joint_rep="relative",
        prompt="test chip",
        use_val_dataset=False,
        seed=42,
        rtc_max_delay=3,
        daimon_video_backend="episode_cache",
        max_episode_cache_size=1,
    )
    dataset = DaimonTactileRTCDataset(config, 30)
    dataset.set_skip_normalization(True)
    return dataset


@pytest.mark.parametrize(("frame_index", "update_step"), [(0, 0), (3, 10), (39, 0)])
def test_random_access_rtc_preserves_images_tactile_actions_and_prefix(
    rtc_dataset, monkeypatch, frame_index, update_step
):
    episode_dir = rtc_dataset.episode_infos[0].path.parent
    for video_path in rtc_dataset._video_paths(episode_dir).values():  # noqa: SLF001
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (16, 16))
        assert writer.isOpened()
        for i in range(120):
            writer.write(np.full((16, 16, 3), i, dtype=np.uint8))
        writer.release()
    monkeypatch.setattr("openpi.dataset_daimon_tactile_rtc._read_video_rgb", _read_video_rgb)
    reference = rtc_dataset.get_rtc_sample(frame_index, update_step=update_step)
    config = SimpleNamespace(**(vars(rtc_dataset.data_config) | {"daimon_video_backend": "opencv"}))
    sparse_dataset = DaimonTactileRTCDataset(config, 30)
    sparse_dataset.set_skip_normalization(True)
    selected = sparse_dataset.get_rtc_sample(frame_index, update_step=update_step)
    assert selected.keys() == reference.keys()
    for key, value in reference.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                np.testing.assert_array_equal(selected[key][nested_key], nested_value)
        else:
            np.testing.assert_array_equal(selected[key], value)


def test_update_changes_only_tactile_and_rtc_prefix(rtc_dataset):
    initial = rtc_dataset.get_rtc_sample(3, update_step=0, delay=0)
    update = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    assert "action_index" not in update
    assert int(update["index"]) == 10
    assert "initial_tactile" not in update
    assert "chunk_start_state" not in update
    np.testing.assert_array_equal(initial["state"], update["state"])
    np.testing.assert_array_equal(initial["actions"], update["actions"])
    np.testing.assert_array_equal(initial["image"]["camera_front_rgb_0"], update["image"]["camera_front_rgb_0"])
    history = update["tactile"]["left_left_defm"]
    assert history.shape == (6, 1, 8, 8, 3)
    np.testing.assert_array_equal(history[:, 0, 0, 0, 0], [24, 27, 30, 33, 36, 39])
    assert initial["tactile"]["left_left_defm"][-1, 0, 0, 0, 0] == 9
    np.testing.assert_array_equal(update["rtc_prefix_mask"], np.arange(30) < 13)
    assert update["action_mask"].sum() == 30 * 9
    assert update["action_loss_weight"][:13].sum() == 0
    assert update["action_loss_weight"][13:].sum() == 17 * 9


def test_processed_tactile_frames_use_csv_row_positions_and_cameras_use_sync(rtc_dataset):
    info = rtc_dataset.episode_infos[0]
    metadata = read_raw_episode_metadata(info.path.parent, "test")
    np.testing.assert_array_equal(metadata["left_frame_indices"], np.arange(0, 120, 3))
    np.testing.assert_array_equal(metadata["right_frame_indices"], np.arange(0, 120, 3))
    sample = rtc_dataset.get_rtc_sample(3, update_step=0, delay=0)
    assert sample["image"]["camera_front_rgb_0"][0, 0, 0] == 3
    assert sample["tactile"]["left_left_defm"][-1, 0, 0, 0, 0] == 9


def test_processed_tactile_alignment_does_not_use_nonzero_sample_ids(rtc_dataset):
    directory = rtc_dataset.episode_infos[0].path.parent
    for name in ("robot_change.csv", "sync_index.csv"):
        path = directory / name
        with path.open() as handle:
            reader = csv.DictReader(handle)
            keys = reader.fieldnames
            rows = list(reader)
        for row in rows:
            row["sample_index"] = str(1000 + int(row["sample_index"]))
        with path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    metadata = read_raw_episode_metadata(directory, "test")
    np.testing.assert_array_equal(metadata["left_frame_indices"], np.arange(0, 120, 3))
    np.testing.assert_array_equal(metadata["right_frame_indices"], np.arange(0, 120, 3))


def test_contact_targets_are_binary_and_never_relative(rtc_dataset):
    sample = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    slots = get_daimon_contact_layout_indices(120)
    np.testing.assert_array_equal(sample["actions"][:4, slots], [[1, 0], [0, 1], [1, 0], [0, 1]])
    joints, gripper = get_daimon_ftp1_layout_indices(48)
    np.testing.assert_allclose(sample["actions"][0, [*joints, *gripper]], 0)
    assert not sample["state"][:, slots].any()


def test_default_delay_is_fixed_and_terminal_sample_has_no_new_targets(rtc_dataset):
    update = rtc_dataset.get_rtc_sample(3, update_step=10)
    assert update["rtc_prefix_mask"].sum() == 13
    terminal = rtc_dataset.get_rtc_sample(3, update_step=28)
    assert int(terminal["index"]) == 28
    assert terminal["rtc_prefix_mask"].all()
    assert not terminal["action_loss_weight"].any()


def test_single_observation_carries_index_and_actions_through_data_loader(rtc_dataset):
    from openpi.models.model import Observation

    sample = rtc_dataset.get_rtc_sample(3, update_step=10)
    batch = {
        "image": {key: value[None] for key, value in sample["image"].items()},
        "image_mask": {key: np.asarray([value]) for key, value in sample["image_mask"].items()},
        "state": sample["state"][None],
        "index": sample["index"][None],
        "actions": sample["actions"][None],
        "tactile": {key: value[None] for key, value in sample["tactile"].items()},
    }
    observation = Observation.from_dict(batch)
    assert observation.index.item() == 10
    assert observation.actions is batch["actions"]
    assert observation.initial_tactiles is None


def test_episode_padding_has_no_loss(rtc_dataset):
    sample = rtc_dataset.get_rtc_sample(39, update_step=0, delay=0)
    assert sample["action_loss_weight"][0].sum() == 9
    assert sample["action_loss_weight"][1:].sum() == 0
    with pytest.raises(ValueError, match="real tactile"):
        rtc_dataset.get_rtc_sample(39, update_step=1, delay=3)


@pytest.mark.parametrize("idx", [-1, 40])
def test_sample_indices_cannot_wrap_across_episode_boundaries(rtc_dataset, idx):
    with pytest.raises(IndexError, match="RTC sample index"):
        rtc_dataset[idx]


@pytest.mark.parametrize("kwargs", [{"idx": 3.5}, {"idx": 3, "update_step": 1.5}, {"idx": 3, "delay": 1.5}])
def test_rtc_coordinates_must_be_integer_frame_indices(rtc_dataset, kwargs):
    with pytest.raises(TypeError):
        rtc_dataset.get_rtc_sample(**kwargs)
    if kwargs == {"idx": 3.5}:
        with pytest.raises(TypeError):
            rtc_dataset[kwargs["idx"]]


def test_validation_tactile_and_prefix_are_fixed_per_sample_without_changing_global_rng(rtc_dataset):
    rtc_dataset.split = "val"
    original = np.random.get_state()
    first = rtc_dataset.get_rtc_sample(3)
    second = rtc_dataset.get_rtc_sample(3)
    np.testing.assert_array_equal(first["rtc_prefix_mask"], second["rtc_prefix_mask"])
    np.testing.assert_array_equal(first["tactile"]["left_left_defm"], second["tactile"]["left_left_defm"])
    current = np.random.get_state()
    np.testing.assert_array_equal(original[1], current[1])
    assert original[2:] == current[2:]


@pytest.mark.parametrize("norm_type", ["zscore", "quantile"])
def test_vla_normalization_roundtrip_and_contact_exclusion(rtc_dataset, norm_type):
    rtc_dataset.split = "val"
    raw = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    rtc_dataset.generate_norm_stats(batch_size=8, norm_type=norm_type)
    rtc_dataset.set_skip_normalization(False)
    normalized = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    restored = apply_norm_stats(normalized, rtc_dataset.norm_stats, unnormalize=True)
    active = raw["action_mask"].astype(bool)
    np.testing.assert_allclose(restored["actions"][active], raw["actions"][active], atol=1e-5)
    contacts = get_daimon_contact_layout_indices(120)
    assert not set(contacts) & set(rtc_dataset.norm_stats["norm_dim"]["actions"])
    np.testing.assert_array_equal(normalized["actions"][:, contacts], raw["actions"][:, contacts])
    np.testing.assert_allclose(normalized["initial_tactile"]["left_left_defm"][-1, 0, 0, 0, 0], 9 / 255 * 2 - 1)


def test_missing_contact_labels_are_rejected(rtc_dataset):
    path = Path(rtc_dataset.episode_infos[0].path)
    path.write_text(path.read_text().replace("left_contact", "missing_contact"))
    with pytest.raises(ValueError, match="Missing robot/contact"):
        read_raw_episode_metadata(path.parent, "test")


def test_normalization_matches_ordinary_chunk_start_population_stats(rtc_dataset):
    episode = rtc_dataset._load_lerobot_jsonl_episode_metadata(rtc_dataset.episode_infos[0])  # noqa: SLF001
    states = episode["robot_joints"]
    pending = []
    for start in range(len(states)):
        end = min(start + 30, len(states))
        pending.append(episode["robot_actions"][start:end, :7] - states[start])
    actions = np.concatenate(pending)
    rtc_dataset.generate_norm_stats(batch_size=8)
    for key, values in (("state", states), ("actions", actions)):
        params = rtc_dataset.norm_stats["params"][key]
        np.testing.assert_allclose(params["mean"], values.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(params["std"], values.std(axis=0), atol=1e-6)


def test_training_holds_only_unobserved_gripper_refs_before_normalization(rtc_dataset):
    baseline = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    rtc_dataset.data_config.rtc_hold_gripper_prefix = True
    sample = rtc_dataset.get_rtc_sample(3, update_step=10, delay=3)
    expected = baseline["actions"].copy()
    expected[10:13, 92] = expected[9, 92]
    np.testing.assert_array_equal(sample["actions"], expected)
    np.testing.assert_array_equal(sample["action_loss_weight"], baseline["action_loss_weight"])
