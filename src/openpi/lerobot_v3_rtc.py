"""Episode boundaries and native video offsets for LeRobot v3 RTC training."""

import dataclasses
import functools
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from openpi.daimon_action_layout import DAIMON_CONTACT_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.dataset_lerobot_daimon import _EpisodeInfo
from openpi.dataset_lerobot_daimon import _EpisodeSource
from openpi.dataset_lerobot_daimon import _feature_inner_names
from openpi.dataset_lerobot_daimon import _make_prompt
from openpi.dataset_lerobot_daimon import _open_video_capture
from openpi.dataset_lerobot_daimon import _read_video_rgb_frames_opencv

VIDEO_KEYS = {
    "camera_front_rgb": ("observation.images.camera_f", 30, "front_frame_indices"),
    "camera_left_rgb": ("observation.images.camera_l", 30, "left_camera_frame_indices"),
    "left_defm": ("observation.tactile_videos.sensor_left.defm_change", 90, "left_frame_indices"),
    "right_defm": ("observation.tactile_videos.sensor_right.defm_change", 90, "right_frame_indices"),
}


@dataclasses.dataclass(frozen=True)
class V3EpisodeSource(_EpisodeSource):
    record: dict
    dataset_info: dict


@dataclasses.dataclass(frozen=True)
class V3EpisodeInfo(_EpisodeInfo):
    source: V3EpisodeSource
    video_paths: dict[str, Path]
    offsets: dict[str, int]


def discover_episodes(root: Path, prompt: str) -> list[V3EpisodeSource]:
    """Discover individual episodes, including episodes sharing a Parquet file."""
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0" or info.get("fps") != 30:
        raise ValueError(f"Expected a 30 Hz LeRobot v3 dataset: {root}")
    for video_key, rate, _ in VIDEO_KEYS.values():
        if info["features"][video_key].get("video.fps") != rate:
            raise ValueError(f"Expected {rate} Hz video for {video_key}: {root}")
    records = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        records.extend(pq.read_table(path).to_pylist())
    if not records or len({row["episode_index"] for row in records}) != len(records):
        raise ValueError(f"Missing or duplicate LeRobot episode metadata: {root}")
    fallback = _make_prompt(prompt, root)
    sources = []
    for record in sorted(records, key=lambda row: row["episode_index"]):
        tasks = record.get("tasks") or []
        if not prompt and len(tasks) > 1:
            raise ValueError("RTC training requires a constant task within each episode")
        task = str(prompt or (tasks[0] if tasks else fallback)).strip()
        task = task if task.endswith(".") else task + "."
        path = root / info["data_path"].format(
            chunk_index=record["data/chunk_index"], file_index=record["data/file_index"]
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append(V3EpisodeSource(path, root, task, record, info))
    return sources


@functools.lru_cache(maxsize=2048)
def _video_geometry(path: Path, size: int, mtime_ns: int) -> tuple[int, float]:
    # Include the file identity in the cache key so a regenerated video is checked.
    del size, mtime_ns
    capture = _open_video_capture(path)
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video: {path}")
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()


def build_episode_info(source: V3EpisodeSource) -> V3EpisodeInfo:
    length = int(source.record["length"])
    if length < 1:
        raise ValueError(f"Empty episode: {source.path}, {source.record['episode_index']}")
    paths, offsets, counts = {}, {}, {}
    for key, (video_key, rate, _) in VIDEO_KEYS.items():
        record = source.record
        path = source.dataset_dir / source.dataset_info["video_path"].format(
            video_key=video_key,
            chunk_index=record[f"videos/{video_key}/chunk_index"],
            file_index=record[f"videos/{video_key}/file_index"],
        )
        stat = path.stat()
        count, fps = _video_geometry(path, stat.st_size, stat.st_mtime_ns)
        start = float(record[f"videos/{video_key}/from_timestamp"]) * rate
        offset = round(start)
        if not np.isfinite(start) or abs(start - offset) > 0.05 or offset < 0:
            raise ValueError(f"Invalid native video offset for episode {record['episode_index']}: {path}")
        if abs(fps - rate) > 0.5 or offset + length * (rate // 30) > count:
            raise ValueError(f"Video rate/length does not match episode metadata: {path}")
        paths[key], offsets[key], counts[key] = path, offset, count
    return V3EpisodeInfo(
        source.path,
        source.dataset_dir,
        source.prompt,
        length,
        counts["right_defm"],
        counts["left_defm"],
        source,
        paths,
        offsets,
    )


def read_episode_metadata(info: V3EpisodeInfo) -> dict:
    """Use subframe zero for VLA state/actions; preserve unnormalized contacts."""
    source = info.source
    rows = pq.read_table(
        source.path,
        filters=[("episode_index", "=", int(source.record["episode_index"]))],
        columns=["observation.state", "action", "frame_index"],
        use_threads=False,
    ).to_pylist()
    length = info.length_30hz
    if len(rows) != length or [row["frame_index"] for row in rows] != list(range(length)):
        raise ValueError(f"Invalid episode boundaries/frame indices: {source.path}, {source.record['episode_index']}")
    arrays = {}
    for field, columns in (
        ("observation.state", DAIMON_STATE_COLUMNS),
        ("action", (*DAIMON_STATE_COLUMNS, *DAIMON_CONTACT_COLUMNS)),
    ):
        names = _feature_inner_names(source.dataset_info, field)
        values = np.asarray([row[field] for row in rows], dtype=np.float32)
        if values.shape != (length, 3, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Expected three finite native subframes for {field}: {source.path}")
        arrays[field] = values[:, 0, [names.index(name) for name in columns]]
    if not np.isin(arrays["action"][:, 7:9], (0, 1)).all():
        raise ValueError(f"Nonbinary action contact labels: {source.path}")
    data = {
        "robot_joints": arrays["observation.state"],
        "robot_actions": arrays["action"],
        "prompts": [info.prompt] * length,
    }
    for key, (_, rate, index_key) in VIDEO_KEYS.items():
        data[index_key] = info.offsets[key] + np.arange(length, dtype=np.int64) * (rate // 30)
    return data


def read_episode(info: V3EpisodeInfo, *, backend: str, image_size: int) -> dict:
    data = read_episode_metadata(info)
    for key, (_, rate, index_key) in VIDEO_KEYS.items():
        data[f"{key}_path"] = info.video_paths[key]
        if backend == "episode_cache":
            # Decode this episode only, rather than the entire shared video file.
            start = info.offsets[key]
            indices = np.arange(start, start + info.length_30hz * (rate // 30), dtype=np.int64)
            data[key] = _read_video_rgb_frames_opencv(info.video_paths[key], indices, image_size=image_size)
            data[index_key] -= start
    return data
