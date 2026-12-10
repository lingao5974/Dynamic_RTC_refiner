"""Daimon recordings and LeRobot v3 on a chunk-start-relative tactile RTC timeline."""

from __future__ import annotations

import csv
import math
import operator
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from openpi import lerobot_v3_rtc
from openpi.daimon_action_layout import DAIMON_CONTACT_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.daimon_action_layout import get_daimon_contact_layout_indices
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset
from openpi.dataset_lerobot_daimon import _EpisodeInfo
from openpi.dataset_lerobot_daimon import _EpisodeSource
from openpi.dataset_lerobot_daimon import _norm_stats_to_jsonable
from openpi.dataset_lerobot_daimon import _read_video_rgb
from openpi.dataset_lerobot_daimon import _StreamingZScore
from openpi.dataset_lerobot_daimon import _video_frame_count
from openpi.json_utils import dump_json_with_inline_lists
from openpi.normalization import apply_norm_stats
from openpi.normalization import calculate_norm_stats


def _csv_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_raw_episode_metadata(episode_dir: Path, prompt: str) -> dict:
    """Join by sample_index, then take subframe zero of each three 90 Hz rows.

    Processed defm_change videos have one frame per robot CSV row, as specified
    by processing_summary.json. Original sensor frame IDs must not be applied a
    second time. Camera frame IDs still come from the sample_index sync join.
    Contact labels are required from robot_change.csv.
    """
    robot = _csv_rows(episode_dir / "robot_change.csv")
    sync = {int(row["sample_index"]): row for row in _csv_rows(episode_dir / "sync_index.csv")}
    if not robot:
        raise ValueError(f"Empty robot recording: {episode_dir}")
    missing = {*DAIMON_STATE_COLUMNS, *DAIMON_CONTACT_COLUMNS} - robot[0].keys()
    if missing:
        raise ValueError(f"Missing robot/contact columns {sorted(missing)} in {episode_dir}")
    selected = robot[::3]
    aligned = []
    for row in selected:
        sample_id = int(row["sample_index"])
        if sample_id not in sync:
            raise ValueError(f"Missing sync row for sample_index={sample_id} in {episode_dir}")
        aligned.append(sync[sample_id])
    state = np.asarray([[float(row[key]) for key in DAIMON_STATE_COLUMNS] for row in selected], np.float32)
    contacts = np.asarray([[float(row[key]) for key in DAIMON_CONTACT_COLUMNS] for row in selected], np.float32)
    if not np.isfinite(state).all() or not np.isin(contacts, [0, 1]).all():
        raise ValueError(f"Non-finite robot values or non-binary contact labels in {episode_dir}")
    return {
        "robot_joints": state,
        "robot_actions": np.concatenate([state, contacts], axis=-1),
        "front_frame_indices": np.asarray([int(row["camera_f_video_frame"]) for row in aligned]),
        "left_camera_frame_indices": np.asarray([int(row["camera_l_video_frame"]) for row in aligned]),
        "left_frame_indices": np.arange(0, len(robot), 3, dtype=np.int64),
        "right_frame_indices": np.arange(0, len(robot), 3, dtype=np.int64),
        "prompts": [prompt] * len(selected),
    }


class DaimonTactileRTCDataset(DaimonLeRobotDataset):
    """Initial RGB/prompt/state, six-frame tactile updates, nine supervised values.

    A sampled index selects tactile history and the RTC boundary. Actions always
    reference the initial state. Training uses one observation and one postfix loss.
    """

    def __init__(self, data_config, action_horizon: int, **kwargs):
        if int(getattr(data_config, "reserved_action_dim", 15)) < 2:
            raise ValueError("Contact targets require reserved_action_dim >= 2")
        if str(data_config.tactile_modality) != "defm_change":
            raise ValueError("Tactile RTC training requires tactile_modality='defm_change'")
        super().__init__(data_config, action_horizon, **kwargs)

    def _discover_episode_dirs(self) -> list[_EpisodeSource]:
        sources = []
        for root in self.dataset_dirs:
            if (root / "meta/info.json").is_file():
                sources.extend(lerobot_v3_rtc.discover_episodes(root, self.prompt))
                continue
            episodes = [root] if (root / "robot_change.csv").exists() else sorted(root.glob("episode_*"))
            for episode in episodes:
                if not episode.is_dir():
                    continue
                if not (episode / "robot_change.csv").is_file():
                    raise FileNotFoundError(f"Missing robot_change.csv with contact labels: {episode}")
                prompt = self.prompt or "Manipulate the chip using visual and tactile feedback."
                sources.append(_EpisodeSource(episode / "robot_change.csv", root, prompt))
        if not sources:
            raise FileNotFoundError(f"No raw Daimon or LeRobot v3 episodes in {self.dataset_dirs}")
        return sources

    def _video_paths(self, episode_dir: Path) -> dict[str, Path]:
        return {
            "camera_front_rgb_path": episode_dir / "videos/camera_f.mp4",
            "camera_left_rgb_path": episode_dir / "videos/camera_l.mp4",
            "left_defm_path": episode_dir / "tactile_videos/sensor_left/defm_change.mp4",
            "right_defm_path": episode_dir / "tactile_videos/sensor_right/defm_change.mp4",
        }

    def _build_episode_info(self, source: _EpisodeSource) -> _EpisodeInfo:
        if isinstance(source, lerobot_v3_rtc.V3EpisodeSource):
            return lerobot_v3_rtc.build_episode_info(source)
        data = read_raw_episode_metadata(source.path.parent, source.prompt)
        counts = {key: _video_frame_count(path) for key, path in self._video_paths(source.path.parent).items()}
        valid = np.ones(len(data["robot_joints"]), dtype=bool)
        for index_key, path_key in (
            ("front_frame_indices", "camera_front_rgb_path"),
            ("left_camera_frame_indices", "camera_left_rgb_path"),
            ("left_frame_indices", "left_defm_path"),
            ("right_frame_indices", "right_defm_path"),
        ):
            indices = data[index_key]
            valid &= (indices >= 0) & (indices < counts[path_key])
        invalid = np.flatnonzero(~valid)
        length = int(invalid[0]) if len(invalid) else len(valid)
        if length == 0:
            raise ValueError(f"No synchronized video/robot samples in {source.path.parent}")
        return _EpisodeInfo(
            source.path, source.dataset_dir, source.prompt, length, counts["right_defm_path"], counts["left_defm_path"]
        )

    def _load_lerobot_jsonl_episode_metadata(self, info: _EpisodeInfo) -> dict:
        if isinstance(info, lerobot_v3_rtc.V3EpisodeInfo):
            return lerobot_v3_rtc.read_episode_metadata(info)
        data = read_raw_episode_metadata(info.path.parent, info.prompt)
        return {key: value[: info.length_30hz] for key, value in data.items()}

    def _load_lerobot_jsonl_episode(self, info: _EpisodeInfo) -> dict:
        if isinstance(info, lerobot_v3_rtc.V3EpisodeInfo):
            return lerobot_v3_rtc.read_episode(info, backend=self.daimon_video_backend, image_size=self.image_size)
        data = self._load_lerobot_jsonl_episode_metadata(info)
        data.update(self._video_paths(info.path.parent))
        if self.daimon_video_backend == "episode_cache":
            for key in ("camera_front_rgb", "camera_left_rgb", "left_defm", "right_defm"):
                data[key] = _read_video_rgb(data[f"{key}_path"], self.image_size)
        return data

    def _map_action_to_ftp1_layout(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(values, np.float32)
        if values.ndim == 1:
            values = values[None]
        if values.shape[-1] not in {7, 9}:
            raise ValueError(f"Expected joint/gripper/contact action with 9 values, got {values.shape}")
        mapped, mask = super()._map_action_to_ftp1_layout(values[..., :7])
        contact_indices = get_daimon_contact_layout_indices(mapped.shape[-1])
        if values.shape[-1] == 9:
            mapped[:, contact_indices] = values[:, 7:9]
        mask[:, contact_indices] = 1
        return mapped, mask

    def _convert_actions_to_configured_joint_rep(self, raw_state: np.ndarray, raw_actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(raw_actions, np.float32).copy()
        actions[..., :7] -= np.asarray(raw_state, np.float32)
        return actions

    def __getitem__(self, idx) -> dict:
        return self.get_rtc_sample(idx)

    def get_rtc_sample(self, idx: int, update_step: int | None = None, delay: int | None = None) -> dict:
        idx = operator.index(idx)
        if not 0 <= idx < len(self):
            raise IndexError(f"RTC sample index must be in [0, {len(self)}), got {idx}")
        if update_step is not None:
            update_step = operator.index(update_step)
        if delay is not None:
            delay = operator.index(delay)
        episode_idx, frame_idx = self._global_to_episode_frame(idx)
        episode = self._load_episode(episode_idx)
        info = self.episode_infos[episode_idx]
        real_steps = min(self.action_horizon, info.length_30hz - frame_idx)
        max_delay = int(getattr(self.data_config, "rtc_max_delay", 3))
        if max_delay < 0:
            raise ValueError("rtc_max_delay must be non-negative")
        # Hold validation scenarios fixed across epochs and worker assignments.
        # Training keeps drawing fresh coupled tactile offsets and prefix masks.
        rng = (
            np.random.default_rng(np.random.SeedSequence([int(getattr(self.data_config, "seed", 42)), int(idx)]))
            if self.split == "val"
            else None
        )
        if update_step is None:
            # Include cold starts and leave at least one real postfix target.
            max_update = max(0, real_steps - max_delay - 1)
            update_step = int(rng.integers(max_update + 1) if rng is not None else np.random.randint(max_update + 1))
        if delay is None:
            delay = max_delay if update_step else 0
        if update_step < 0 or delay < 0:
            raise ValueError("update_step and delay must be non-negative")
        if update_step >= real_steps:
            raise ValueError("update_step must refer to a real tactile frame")
        frozen_until = min(self.action_horizon, update_step + delay) if update_step else 0
        raw_state = self._raw_state_at(episode, frame_idx)
        state, _ = self._map_state_to_ftp1_layout(raw_state)
        action_indices = np.minimum(np.arange(frame_idx, frame_idx + self.action_horizon), info.length_30hz - 1)
        raw_actions = self._convert_actions_to_configured_joint_rep(raw_state, episode["robot_actions"][action_indices])
        if update_step and getattr(self.data_config, "rtc_hold_gripper_prefix", False):
            # Replace only the unknown, zero-loss gripper references before normalization.
            gripper = DAIMON_STATE_COLUMNS.index("gripper")
            raw_actions[update_step:frozen_until, gripper] = raw_actions[update_step - 1, gripper]
        actions, action_mask = self._map_action_to_ftp1_layout(raw_actions)
        loss_weight = action_mask.copy()
        loss_weight[:frozen_until] = 0
        loss_weight[real_steps:] = 0
        prefix_mask = np.arange(self.action_horizon) < frozen_until

        def history(offset: int) -> dict:
            return {
                "left_left_defm": self._read_tactile_history(
                    episode, "left_defm", frame_idx + offset, info.left_tactile_len
                )[:, None],
                "left_right_defm": self._read_tactile_history(
                    episode, "right_defm", frame_idx + offset, info.right_tactile_len
                )[:, None],
            }

        sample = {
            "image": {
                "camera_front_rgb_0": self._read_camera_frame(
                    episode, "camera_front_rgb", int(episode["front_frame_indices"][frame_idx])
                ),
                "camera_left_rgb_0": self._read_camera_frame(
                    episode, "camera_left_rgb", int(episode["left_camera_frame_indices"][frame_idx])
                ),
            },
            "image_mask": {"camera_front_rgb_0": True, "camera_left_rgb_0": True},
            "state": state,
            "state_mask": np.ones(state.shape[:-1], bool),
            "tactile": history(update_step),
            "index": np.asarray(update_step, np.int64),
            "tactile_function_area": {
                "left_left_defm": np.asarray([0], np.int32),
                "left_right_defm": np.asarray([1], np.int32),
            },
            "tactile_sensor": dict.fromkeys(("left_left_defm", "left_right_defm"), self.tactile_sensor_name),
            "tactile_type": dict.fromkeys(("left_left_defm", "left_right_defm"), "image"),
            "actions": actions,
            "action_mask": action_mask,
            "action_loss_weight": loss_weight,
            "rtc_prefix_mask": prefix_mask,
            "prompt": info.prompt,
            "domain_name": self.domain_name,
        }
        # Only rollout evaluation needs a separate initial history to create the
        # original inference cache. The training observation has one tactile input.
        if self.split == "val":
            sample["initial_tactile"] = history(0)
        if not self.skip_normalization:
            if self.norm_stats is None:
                raise ValueError("Generate and load tactile RTC normalization assets first")
            initial = None
            if "initial_tactile" in sample:
                initial = apply_norm_stats(
                    {"tactile": sample["initial_tactile"]}, self.norm_stats, use_keys=["tactile"]
                )["tactile"]
            sample = apply_norm_stats(sample, self.norm_stats)
            if initial is not None:
                sample["initial_tactile"] = initial
        return sample

    def get_val_dataset(self):
        if not getattr(self.data_config, "use_val_dataset", False):
            return None
        return type(self)(self.data_config, self.action_horizon, split="val")

    def generate_norm_stats(
        self,
        batch_size: int,
        *,
        independent_norm_mode="all",
        norm_time_dim=False,
        norm_type="zscore",
        sample_ratio=1.0,
        num_workers=0,
        image_tactile_norm_mode=None,
        **kwargs,
    ):
        """Use ordinary VLA statistics at chunk starts, without an index marginal.

        Keep compact seven-value arrays during statistics calculation. Contact is
        categorical (0/1), and is deliberately excluded from normalization.
        """
        if not 0 < sample_ratio <= 1:
            raise ValueError("sample_ratio must be in (0, 1]")
        if independent_norm_mode != "all" or image_tactile_norm_mode not in {None, "image_norm"}:
            raise ValueError("Daimon tactile RTC uses all-domain VLA stats and image_norm tactile")
        rng = np.random.default_rng(int(self.data_config.seed))
        indices = np.arange(len(self))
        if sample_ratio < 1:
            indices = np.sort(rng.choice(indices, max(1, math.ceil(len(indices) * sample_ratio)), replace=False))
        states, actions, masks = [], [], []
        streaming = norm_type == "zscore" and not norm_time_dim
        state_accumulator, action_accumulator = _StreamingZScore(7), _StreamingZScore(7)

        def flush():
            if states:
                state_accumulator.update(np.stack(states))
                action_accumulator.update(np.stack(actions), np.stack(masks))
                states.clear()
                actions.clear()
                masks.clear()

        cached_idx, episode = None, None
        for idx in tqdm(indices, desc="VLA chunk-start normalization"):
            episode_idx, frame_idx = self._global_to_episode_frame(int(idx))
            if cached_idx != episode_idx:
                episode = self._load_lerobot_jsonl_episode_metadata(self.episode_infos[episode_idx])
                cached_idx = episode_idx
            length = len(episode["robot_joints"])
            future = np.arange(frame_idx, frame_idx + self.action_horizon)
            state = episode["robot_joints"][frame_idx]
            represented = episode["robot_actions"][np.minimum(future, length - 1), :7] - state
            states.append(state[None])
            actions.append(represented)
            masks.append(np.broadcast_to((future < length)[:, None], represented.shape))
            if streaming and len(states) >= max(1, batch_size):
                flush()
        if streaming:
            flush()
            # The same population mean/std as the ordinary VLA algorithm, with
            # bounded memory. Dummy arrays supply the standard tactile schema.
            states = [np.zeros((1, 7), np.float32)]
            actions = [np.zeros((self.action_horizon, 7), np.float32)]
            masks = [np.ones((self.action_horizon, 7), bool)]
        tactile_keys = ("left_left_defm", "left_right_defm")
        stats = calculate_norm_stats(
            {
                "norm_time_dim": norm_time_dim,
                "norm_type": norm_type,
                "data_cache": {
                    "state": [torch.from_numpy(np.stack(states))],
                    "actions": [torch.from_numpy(np.stack(actions))],
                    "tactile": {key: [torch.zeros((1, 6, 1, 1, 1, 3), dtype=torch.uint8)] for key in tactile_keys},
                },
                "data_norm_dim": {"state": None, "actions": None, "tactile": None},
            },
            data_cache_tactile_type=dict.fromkeys(tactile_keys, "image"),
            data_cache_action_mask=[torch.from_numpy(np.stack(masks))],
            image_tactile_norm_mode="image_norm",
        )
        if streaming:
            stats["params"]["state"] = state_accumulator.finalize()
            stats["params"]["actions"] = action_accumulator.finalize()
        joints, gripper = get_daimon_ftp1_layout_indices(self.data_config.single_arm_action_rep_dim, "left")
        full_dim = 2 * self.data_config.single_arm_action_rep_dim + 9 + self.data_config.reserved_action_dim
        for key in ("state", "actions"):
            stats["norm_dim"][key] = [*joints, *gripper]
            stats["data_dim"][key] = full_dim
        self.norm_stats = stats
        path = Path(self.assets_dir) / f"share_norm_stats_all_t{int(norm_time_dim)}_{norm_type}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        dump_json_with_inline_lists(_norm_stats_to_jsonable(stats), path, indent=4)
