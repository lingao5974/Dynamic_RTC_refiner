from __future__ import annotations

from collections import OrderedDict
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import SupportsIndex

import cv2
import numpy as np
import torch
from tqdm import tqdm

from openpi.daimon_action_layout import DAIMON_ARM_JOINT_DIM
from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_ACTION_DIM
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS
from openpi.daimon_action_layout import DAIMON_STATE_DIM
from openpi.daimon_action_layout import FTP1_SINGLE_ARM_JOINT_DIM
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.ftp1_action_groups import count_action_group_presence
from openpi.ftp1_action_groups import get_action_group_stats_path
from openpi.ftp1_action_groups import get_ftp1_action_group_slices
from openpi.json_utils import _deserialize_params_value
from openpi.json_utils import _serialize_params_value
from openpi.json_utils import dump_json_with_inline_lists
from openpi.normalization import apply_norm_stats
from openpi.normalization import calculate_norm_stats

# daimon 的 LeRobot state/action 使用不同的本体布局：
# - state:  joint_1..joint_6 + gripper
# - action: joint_1..joint_6 + gripper
#
# FTP1 原始动作表示是为更通用的机器人/手部结构设计的，维度远大于 7。
# 共享布局把 Daimon action 塞进 FTP1 槽位：
# - 前 6 维机械臂关节写入 arm joint 槽；
# - state/action 的连续 gripper 共享一个 hand 槽位；
# - 全部 force 槽位保持为 0 且不参与 loss。

# LeRobot state/action 中必须存在的列。两者都只读取 joint/gripper；
# force 和力矩分量不进入策略动作。
_STATE_COLUMNS = DAIMON_STATE_COLUMNS
_ACTION_COLUMNS = DAIMON_ACTION_COLUMNS


class _StreamingZScore:
    """Element-wise population z-score statistics with optional validity masks."""

    def __init__(self, feature_dim: int):
        self.count = np.zeros(feature_dim, dtype=np.int64)
        self.sum = np.zeros(feature_dim, dtype=np.float64)
        self.sum_sq = np.zeros(feature_dim, dtype=np.float64)

    def update(self, values: np.ndarray, mask: np.ndarray | None = None) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.count.size)
        valid = (
            np.ones(values.shape, dtype=bool)
            if mask is None
            else np.asarray(mask, dtype=bool).reshape(values.shape)
        )
        if np.any(valid & ~np.isfinite(values)):
            raise ValueError("Cannot compute z-score statistics: valid state/action values contain NaN or Inf")
        safe_values = np.where(valid, values, 0.0)
        self.count += valid.sum(axis=0)
        self.sum += safe_values.sum(axis=0)
        self.sum_sq += np.square(safe_values).sum(axis=0)

    def finalize(self) -> dict[str, np.ndarray]:
        valid = self.count > 0
        mean = np.zeros(self.count.size, dtype=np.float64)
        variance = np.zeros(self.count.size, dtype=np.float64)
        mean[valid] = self.sum[valid] / self.count[valid]
        variance[valid] = self.sum_sq[valid] / self.count[valid] - np.square(mean[valid])
        variance = np.maximum(variance, 0.0)
        std = np.sqrt(variance)
        std[(~valid) | np.isclose(std, 0.0, atol=1e-8) | (~np.isfinite(std))] = 1.0
        return {"mean": mean, "std": std}


@dataclasses.dataclass(frozen=True)
class _EpisodeSource:
    """扫描阶段发现的 episode 来源。

    多 LeRobot 数据集模式下，一个训练集会合并多个 data root。每个 root 可以有
    自己的 meta/tasks prompt，所以 episode 除了路径以外，还需要记住它来自哪个
    dataset_dir，以及这个 dataset_dir 对应的 prompt。
    """

    path: Path
    dataset_dir: Path
    prompt: str


@dataclasses.dataclass(frozen=True)
class _EpisodeInfo:
    """一个 episode 的轻量元信息。

    这里只保存长度和路径，不缓存真实视频帧。这样初始化 dataset 时只需要读取
    jsonl 行数和视频帧数，避免一开始就把所有 mp4 全部解码进内存。

    length_30hz 是真正可作为训练样本的长度：它会同时受前视/左视 RGB 视频长度、
    LeRobot jsonl 行数、左右触觉 90Hz 视频长度约束，取对齐后的最短长度。
    """

    path: Path
    dataset_dir: Path
    prompt: str
    length_30hz: int
    state_90hz_len: int
    right_tactile_len: int
    left_tactile_len: int


def _read_jsonl_rows(jsonl_path: Path) -> list[dict]:
    """读取标准 LeRobot episode jsonl。

    daimon 的真正 LeRobot 数据同时有 parquet 和 jsonl。当前 ftp 环境里的
    pandas/pyarrow 与 numpy 版本不完全匹配，所以这里优先用纯 Python 的 jsonl，
    避免为了读 parquet 再引入/修复依赖。
    """
    rows = []
    with jsonl_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"LeRobot jsonl contains no rows: {jsonl_path}")
    return rows


def _read_lerobot_info(dataset_dir: Path) -> dict:
    with (dataset_dir / "meta" / "info.json").open("r") as f:
        return json.load(f)


def _read_parquet_table(parquet_path: Path):
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Reading Daimon LeRobot parquet data requires pyarrow. Install pyarrow or use a jsonl dataset."
        ) from exc
    return pq.read_table(parquet_path)


def _count_lerobot_rows(path: Path) -> int:
    if path.suffix == ".jsonl":
        return _count_jsonl_rows(path)
    if path.suffix == ".parquet":
        table = _read_parquet_table(path)
        if table.num_rows <= 0:
            raise ValueError(f"LeRobot parquet contains no rows: {path}")
        return int(table.num_rows)
    raise ValueError(f"Unsupported LeRobot episode file: {path}")


def _feature_inner_names(info: dict, key: str) -> list[str]:
    names = info["features"][key].get("names")
    if not names or len(names) < 2 or names[1] is None:
        raise ValueError(f"LeRobot info.json feature {key!r} does not contain inner column names")
    return [str(name) for name in names[1]]


def _relative_video_path(info: dict, video_key: str, episode_file: Path) -> str:
    chunk_name = episode_file.parent.name
    file_name = episode_file.with_suffix(".mp4").name
    chunk_index = int(chunk_name.split("-")[-1])
    file_index = int(episode_file.stem.split("-")[-1])
    video_path_template = str(info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"))
    return video_path_template.format(
        video_key=video_key,
        chunk_index=chunk_index,
        file_index=file_index,
        episode_index=file_index,
        chunk_name=chunk_name,
        file_name=file_name,
    )


def _read_tasks_by_index(dataset_dir: Path) -> dict[int, str]:
    tasks_parquet = dataset_dir / "meta" / "tasks.parquet"
    if tasks_parquet.exists():
        table = _read_parquet_table(tasks_parquet)
        rows = table.to_pylist()
        return {
            int(row.get("task_index", i)): str(row.get("task", "")).strip()
            for i, row in enumerate(rows)
            if str(row.get("task", "")).strip()
        }

    tasks_jsonl = dataset_dir / "meta" / "tasks.jsonl"
    if tasks_jsonl.exists():
        out = {}
        with tasks_jsonl.open("r") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                value = str(row.get("task") or row.get("prompt") or row.get("instruction") or row.get("name") or "").strip()
                if value:
                    out[int(row.get("task_index", i))] = value
        return out

    return {}


def _read_parquet_rows(parquet_path: Path, dataset_dir: Path, prompt: str) -> list[dict]:
    info = _read_lerobot_info(dataset_dir)
    table = _read_parquet_table(parquet_path)
    records = table.to_pylist()
    state_columns = _feature_inner_names(info, "observation.state")
    action_columns = _feature_inner_names(info, "action")
    tasks = _read_tasks_by_index(dataset_dir)

    camera_f_key = "observation.images.camera_f"
    camera_l_key = "observation.images.camera_l"
    left_key = "observation.tactile_videos.sensor_left.defm"
    right_key = "observation.tactile_videos.sensor_right.defm"
    video_paths = {
        camera_f_key: _relative_video_path(info, camera_f_key, parquet_path),
        camera_l_key: _relative_video_path(info, camera_l_key, parquet_path),
        left_key: _relative_video_path(info, left_key, parquet_path),
        right_key: _relative_video_path(info, right_key, parquet_path),
    }

    rows = []
    for i, record in enumerate(records):
        frame_index = int(record.get("frame_index", i))
        task_index = int(record.get("task_index", 0) or 0)
        row_prompt = str(tasks.get(task_index) or prompt).strip()

        state_values = np.asarray(record["observation.state"], dtype=np.float32)
        action_values = np.asarray(record["action"], dtype=np.float32)
        if state_values.ndim != 2 or action_values.ndim != 2:
            raise ValueError(
                f"Expected parquet state/action as (subframes, dims), got "
                f"state={state_values.shape}, action={action_values.shape} in {parquet_path}"
            )
        tactile_indices = np.arange(frame_index * 3, frame_index * 3 + state_values.shape[0], dtype=np.int64)

        rows.append(
            {
                "observation.state": state_values.reshape(-1).tolist(),
                "observation.state_columns": state_columns * state_values.shape[0],
                "action": action_values.reshape(-1).tolist(),
                "action_columns": action_columns * action_values.shape[0],
                "state_window_size": int(state_values.shape[0]),
                "action_chunk_size": int(action_values.shape[0]),
                "observation.images.camera_f.path": video_paths[camera_f_key],
                "observation.images.camera_l.path": video_paths[camera_l_key],
                "observation.images.camera_f.frame_index": frame_index,
                "observation.images.camera_l.frame_index": frame_index,
                f"{left_key}.path": video_paths[left_key],
                f"{right_key}.path": video_paths[right_key],
                f"{left_key}.frame_indices": tactile_indices.tolist(),
                f"{right_key}.frame_indices": tactile_indices.tolist(),
                "prompt": row_prompt,
                "task": row_prompt,
            }
        )
    return rows


def _read_lerobot_rows(path: Path, dataset_dir: Path, prompt: str) -> list[dict]:
    if path.suffix == ".jsonl":
        return _read_jsonl_rows(path)
    if path.suffix == ".parquet":
        return _read_parquet_rows(path, dataset_dir, prompt)
    raise ValueError(f"Unsupported LeRobot episode file: {path}")


def _read_first_lerobot_row(path: Path, dataset_dir: Path, prompt: str) -> dict:
    if path.suffix == ".jsonl":
        return _read_first_jsonl_row(path)
    if path.suffix == ".parquet":
        rows = _read_parquet_rows(path, dataset_dir, prompt)
        if not rows:
            raise ValueError(f"LeRobot parquet contains no rows: {path}")
        return rows[0]
    raise ValueError(f"Unsupported LeRobot episode file: {path}")


def _read_first_jsonl_row(jsonl_path: Path) -> dict:
    """只读取 jsonl 第一行，用于初始化阶段获取视频路径和 prompt。"""
    with jsonl_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                return json.loads(line)
    raise ValueError(f"LeRobot jsonl contains no rows: {jsonl_path}")


def _count_jsonl_rows(jsonl_path: Path) -> int:
    """统计 jsonl 行数，也就是该 episode 的 30Hz 样本数。"""
    count = 0
    with jsonl_path.open("r") as f:
        for line in f:
            if line.strip():
                count += 1
    if count <= 0:
        raise ValueError(f"LeRobot jsonl contains no rows: {jsonl_path}")
    return count


def _norm_stats_to_jsonable(norm_stats: dict) -> dict:
    """把 norm stats 中的 numpy 参数序列化成 json 友好的格式。"""
    jsonable = norm_stats.copy()
    jsonable["params"] = _serialize_params_value(norm_stats["params"])
    return jsonable


def _norm_stats_from_jsonable(json_stats: dict) -> dict:
    """从 json 文件恢复 norm stats，重新转回训练时可用的 numpy/数组结构。"""
    parsed = json_stats.copy()
    parsed["params"] = _deserialize_params_value(json_stats["params"])
    return parsed


def _video_frame_count(video_path: Path) -> int:
    """只读取视频帧数，不解码真实图像。

    这个函数主要用于 dataset 初始化阶段做长度对齐检查。用 OpenCV 的
    CAP_PROP_FRAME_COUNT 可以快速得到 mp4 帧数，避免初始化时加载完整视频。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    return count


def _read_video_rgb(video_path: Path, image_size: int) -> np.ndarray:
    """读取一个 mp4，缩放到 image_size，并从 OpenCV 的 BGR 转成 RGB。

    返回形状：
      (num_frames, image_size, image_size, 3)

    注意这里会把整个视频解码到内存中。为了避免重复解码，同一个 episode 第一次
    被访问后会进入 self._episode_cache，后续该 episode 的样本会复用缓存。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_bgr = cv2.resize(frame_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    return np.asarray(frames, dtype=np.uint8)


def _import_lerobot_decode_video_frames():
    """Import the official LeRobot video decoder across package layouts."""
    import importlib

    errors = []
    for module_name in (
        "lerobot.datasets.video_utils",
        "lerobot.common.datasets.video_utils",
    ):
        try:
            module = importlib.import_module(module_name)
            return module.decode_video_frames
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
    raise ModuleNotFoundError(
        "Could not import official LeRobot video decoder. Install lerobot in this environment "
        "or use daimon_video_backend='episode_cache'. Import attempts:\n" + "\n".join(errors)
    )


def _read_video_rgb_frames_lerobot(
    video_path: Path,
    frame_indices: np.ndarray,
    *,
    fps: float,
    image_size: int,
    tolerance_s: float,
    video_backend: str | None,
) -> np.ndarray:
    """Read selected RGB frames using official LeRobot's random-access decoder."""
    decode_video_frames = _import_lerobot_decode_video_frames()
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    timestamps = (frame_indices.astype(np.float64) / float(fps)).tolist()

    frames = decode_video_frames(video_path, timestamps, tolerance_s, video_backend)
    if isinstance(frames, torch.Tensor):
        frames = frames.detach().cpu()
        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
        if frames.ndim != 4:
            raise ValueError(f"Unexpected LeRobot decoded frame tensor shape: {tuple(frames.shape)}")
        # LeRobot returns channel-first tensors in current versions: (T, C, H, W).
        if frames.shape[1] in {1, 3, 4}:
            frames = frames.permute(0, 2, 3, 1)
        frames = frames.numpy()
    else:
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None, ...]

    if frames.dtype != np.uint8:
        if np.issubdtype(frames.dtype, np.floating) and float(np.nanmax(frames)) <= 1.0:
            frames = frames * 255.0
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    if frames.shape[-1] == 4:
        frames = frames[..., :3]
    if frames.shape[1] != image_size or frames.shape[2] != image_size:
        frames = np.stack(
            [cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA) for frame in frames],
            axis=0,
        )
    return frames


def _subframe_offset(current_subframe: int, window: int = 3) -> int:
    """把 30Hz 帧映射到 90Hz 子帧偏移。

    图像是 30Hz，LeRobot state/action 和触觉是 90Hz。一个 30Hz 时间步对应
    3 个 90Hz 子帧：

      30Hz frame i -> 90Hz rows 3*i + 0, 3*i + 1, 3*i + 2

    current_subframe 控制选哪一个 90Hz 子帧作为当前状态：
    - 0：取窗口第 1 个 90Hz 子帧；
    - 1：取窗口第 2 个，也就是当前 daimon 默认的中间帧；
    - 2 或 -1：取窗口最后一个，也就是 3*i+2。
    """
    if current_subframe < 0:
        current_subframe = window + current_subframe
    if current_subframe < 0 or current_subframe >= window:
        raise ValueError(f"current_subframe out of range: {current_subframe}, window={window}")
    return current_subframe


def _read_lerobot_task_prompt(dataset_dir: Path) -> str:
    """从 LeRobot 风格 meta/tasks 文件里尽量读取任务文本。

    使用 LeRobot 数据时，prompt 通常可以从 meta/tasks.jsonl 或 meta/tasks.json
    自动获得，所以训练脚本不需要用户手动输入 prompt。这里兼容几种常见字段名：
    task/prompt/instruction/name。
    """
    tasks_jsonl = dataset_dir / "meta" / "tasks.jsonl"
    if tasks_jsonl.exists():
        with tasks_jsonl.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for key in ("task", "prompt", "instruction", "name"):
                    value = str(row.get(key, "")).strip()
                    if value:
                        return value

    tasks_json = dataset_dir / "meta" / "tasks.json"
    if tasks_json.exists():
        with tasks_json.open("r") as f:
            rows = json.load(f)
        if isinstance(rows, dict):
            candidates = rows.values()
        else:
            candidates = rows
        for row in candidates:
            if isinstance(row, str) and row.strip():
                return row.strip()
            if isinstance(row, dict):
                for key in ("task", "prompt", "instruction", "name"):
                    value = str(row.get(key, "")).strip()
                    if value:
                        return value
    tasks_parquet = dataset_dir / "meta" / "tasks.parquet"
    if tasks_parquet.exists():
        tasks = _read_tasks_by_index(dataset_dir)
        if tasks:
            return next(iter(tasks.values()))
    return ""


def _make_prompt(prompt: str, dataset_dir: Path) -> str:
    """生成最终 prompt。

    优先级：
    1. data_config.prompt 显式传入的文本；
    2. LeRobot meta/tasks 中读取到的任务文本；
    3. 兜底文本 "tactile robot episode."

    最后统一保证以句号结尾，方便进入文本 tokenizer。
    """
    prompt = str(prompt).strip() or _read_lerobot_task_prompt(dataset_dir) or "tactile robot episode."
    return prompt if prompt.endswith(".") else prompt + "."


def _split_data_dir_string(value: str) -> list[str]:
    """把一个字符串形式的数据根目录参数拆成多个目录。

    为了兼容旧脚本，单个 --data_dir 仍然可用；如果用户想快速传多个目录，也可以写：

      --data_dir /path/a,/path/b

    或使用 Linux 常见的冒号分隔：

      --data_dir /path/a:/path/b

    更推荐的新接口是 --data_dirs /path/a /path/b，这里只是做向后兼容和手工调试便利。
    """
    value = str(value).strip()
    if not value:
        return []
    if "," in value:
        return [item.strip() for item in value.split(",") if item.strip()]
    if ":" in value:
        return [item.strip() for item in value.split(":") if item.strip()]
    return [value]


def _resolve_dataset_dirs(data_config) -> list[Path]:
    """从 data_config 中解析一个或多个 LeRobot 数据集根目录。

    支持三种来源，优先级从高到低：
    1. data_config.data_dirs：推荐的新接口，list[str]；
    2. data_config.lerobot_data_dir：旧接口，可以是单路径，也可以逗号/冒号分隔；
    3. data_config.data_dir：旧接口，可以是单路径，也可以逗号/冒号分隔。
    """
    raw_dirs: list[str] = []
    for value in getattr(data_config, "data_dirs", []) or []:
        raw_dirs.extend(_split_data_dir_string(value))
    if not raw_dirs:
        raw_dirs.extend(_split_data_dir_string(getattr(data_config, "lerobot_data_dir", "")))
    if not raw_dirs:
        raw_dirs.extend(_split_data_dir_string(getattr(data_config, "data_dir", "")))

    dataset_dirs = [Path(path).expanduser() for path in raw_dirs]
    if not dataset_dirs:
        raise ValueError("No daimon LeRobot data directory configured. Set data_dir or data_dirs.")

    # 去重但保留顺序，避免用户同时设置 data_dir/data_dirs 时重复扫描同一个数据集。
    deduped: list[Path] = []
    seen = set()
    for path in dataset_dirs:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


class DaimonLeRobotDataset(torch.utils.data.Dataset):
    """直接读取 daimon 的标准 LeRobot episode，不再转换成 zarr。

    一个 __getitem__ 样本以 30Hz 图像帧为索引：
    - RGB 图像：30Hz，取 camera_f.mp4 / camera_l.mp4 当前帧；
    - state：从 LeRobot `observation.state` 里取当前 30Hz 行对应的 90Hz 子帧；
    - actions：未来 action_horizon 个 30Hz 步，从 LeRobot `action` 字段读取；
    - tactile defm：保持 90Hz，取截至当前 90Hz 子帧的 tactile_history_frames 帧历史。

    输出字段结构尽量模拟 FTP1 zarr dataset 的 batch 格式，这样后面的训练代码、
    norm stats 代码和模型输入处理可以复用原来的通路。
    """

    domain_name = "daimon"
    domain_list = ["daimon"]

    def __init__(
        self,
        data_config,
        action_horizon: int,
        *,
        split: str = "train",
        episode_dirs: list[_EpisodeSource] | None = None,
        realtime_gripper_enabled: bool = False,
        realtime_upsample_factor: int = 3,
    ):
        # data_config 是训练配置或 daimon_compute_norm_stats.py 里手工构造的
        # SimpleNamespace。这里只读取本 dataset 真正需要的字段。
        self.data_config = data_config
        self.action_horizon = int(action_horizon)
        self.realtime_gripper_enabled = bool(realtime_gripper_enabled)
        self.realtime_upsample_factor = int(realtime_upsample_factor)
        if self.realtime_gripper_enabled and self.realtime_upsample_factor != 3:
            raise ValueError("Daimon realtime gripper training requires a 30Hz-to-90Hz factor of 3")
        self.dataset_dirs = _resolve_dataset_dirs(data_config)
        self.dataset_dir = self.dataset_dirs[0]
        self.assets_dir = str(Path(data_config.assets_dirs) / data_config.repo_id)
        self.image_size = int(data_config.image_size)
        self.tactile_history_frames = int(data_config.tactile_history_frames)
        self.tactile_modality = str(data_config.tactile_modality)
        self.tactile_sensor_name = str(data_config.tactile_sensor_name)
        self.current_subframe = int(data_config.current_subframe)
        if self.realtime_gripper_enabled and self.tactile_history_frames < self.realtime_upsample_factor:
            raise ValueError(
                "Realtime gripper training needs at least one complete high-rate tactile interval: "
                f"history={self.tactile_history_frames}, factor={self.realtime_upsample_factor}"
            )
        self.max_episode_cache_size = int(getattr(data_config, "max_episode_cache_size", 2))
        self.daimon_video_backend = str(getattr(data_config, "daimon_video_backend", "episode_cache"))
        self.lerobot_video_tolerance_s = float(getattr(data_config, "lerobot_video_tolerance_s", 0.02))
        self.lerobot_video_backend = getattr(data_config, "lerobot_video_backend", None) or None
        self.prompt = str(data_config.prompt).strip()
        self.split = split
        if self.daimon_video_backend not in {"episode_cache", "lerobot"}:
            raise ValueError(
                "daimon_video_backend must be one of ['episode_cache', 'lerobot'], "
                f"got {self.daimon_video_backend!r}"
            )

        # skip_normalization=True 时，__getitem__ 返回原始数据；False 时需要先通过
        # load_norm_stats() 加载归一化参数，再对 state/actions/tactile 等字段归一化。
        # 计算 norm stats 时会临时打开 skip_normalization，避免“用归一化后的数据再算归一化”。
        self.skip_normalization = False
        self.norm_stats = None

        # episode 级缓存。第一次访问某个 episode 时会解码视频和读取 jsonl，之后同一
        # episode 的其它 frame 直接复用内存数据，减少 OpenCV 反复 seek/解码的开销。
        # 多卡 DDP 下每个 rank 都有一份 dataset；无上限缓存会把完整视频 episode
        # 在每个 rank 里各存一份，长时间随机训练容易触发 CPU OOM。这里使用 LRU 上限。
        self._episode_cache: OrderedDict[int, dict] = OrderedDict()

        # 支持传入 episode_dirs，主要用于复用同一批 episode 做 train/val 派生；
        # 默认则扫描一个或多个标准 LeRobot dataset_dir 下的 data/chunk-*/episode_*.jsonl。
        all_dirs = episode_dirs or self._discover_episode_dirs()
        train_dirs, val_dirs = self._split_episode_dirs(all_dirs)
        selected_dirs = val_dirs if split == "val" else train_dirs
        if not selected_dirs:
            raise RuntimeError(f"No {split} episodes found in {self.dataset_dir}")

        self.episode_infos = [self._build_episode_info(path) for path in selected_dirs]

        # episode_starts 是全局样本索引到 episode 内部帧索引的前缀和表。
        # 例如 episode 长度分别是 [100, 80]，episode_starts=[0,100]；
        # 全局 idx=120 会映射到 episode 1 的 frame 20。
        self.episode_starts = np.cumsum([0] + [info.length_30hz for info in self.episode_infos[:-1]]).astype(np.int64)
        self.total_len = int(sum(info.length_30hz for info in self.episode_infos))
        self.n_episodes = len(self.episode_infos)

    def _discover_episode_dirs(self) -> list[_EpisodeSource]:
        """扫描一个或多个标准 LeRobot data_dir 下的 episode。

        只支持真正的 LeRobot 根目录：
          data/chunk-000/episode_000000.jsonl
          videos/chunk-000/observation.images.camera_f/episode_000000.mp4
          videos/chunk-000/observation.tactile_videos.sensor_left.defm/episode_000000.mp4
        """
        episode_dirs = []
        missing_dirs = []
        for dataset_dir in self.dataset_dirs:
            if not dataset_dir.exists():
                missing_dirs.append(str(dataset_dir))
                continue

            # 如果用户显式传入 prompt，则所有数据集共享该 prompt；否则每个 LeRobot
            # 根目录从自己的 meta/tasks.* 读取任务文本。这样多个数据集可以来自同一
            # 传感器，但保持不同任务指令。
            dataset_prompt = _make_prompt(self.prompt, dataset_dir)

            episode_files = sorted((dataset_dir / "data").glob("chunk-*/*.jsonl"))
            if not episode_files:
                episode_files = sorted((dataset_dir / "data").glob("chunk-*/*.parquet"))
            for path in episode_files:
                episode_dirs.append(
                    _EpisodeSource(
                        path=path,
                        dataset_dir=dataset_dir,
                        prompt=dataset_prompt,
                    )
                )
        if missing_dirs:
            raise FileNotFoundError(f"daimon dataset directories do not exist: {missing_dirs}")
        if not episode_dirs:
            raise FileNotFoundError(
                f"No daimon episode directories found under {[str(path) for path in self.dataset_dirs]}. "
                "Expected standard LeRobot data/chunk-*/*.jsonl or data/chunk-*/*.parquet."
            )
        return episode_dirs

    def _split_episode_dirs(self, episode_dirs: list[_EpisodeSource]) -> tuple[list[_EpisodeSource], list[_EpisodeSource]]:
        """按 episode 维度切分 train/val。

        这里不是按单帧随机切分，而是整个 episode 进入 train 或 val。这样验证集
        不会和训练集共享同一条轨迹的相邻帧，评估更干净一点。
        """
        if not getattr(self.data_config, "use_val_dataset", False):
            return episode_dirs, []
        val_count = max(1, int(round(len(episode_dirs) * float(self.data_config.val_ratio))))
        val_count = min(val_count, max(1, len(episode_dirs) - 1)) if len(episode_dirs) > 1 else 1
        rng = np.random.default_rng(int(self.data_config.seed))
        order = np.arange(len(episode_dirs))
        rng.shuffle(order)
        val_indices = set(order[:val_count].tolist())
        train_dirs = [path for i, path in enumerate(episode_dirs) if i not in val_indices]
        val_dirs = [path for i, path in enumerate(episode_dirs) if i in val_indices]
        if not train_dirs:
            train_dirs = val_dirs
        return train_dirs, val_dirs

    def _build_episode_info(self, source: _EpisodeSource) -> _EpisodeInfo:
        """读取一个 episode 的长度信息，并计算对齐后的 30Hz 可用长度。

        daimon 的数据频率关系：
        - camera_f/camera_l：30Hz；
        - LeRobot jsonl/parquet：每行是一个 30Hz 样本，state/action 内部带 3 个 90Hz 子帧；
        - sensor_left/right defm：90Hz。

        为了让每个样本都有图像、state/action 和左右触觉，最终长度取数据行数
        和两路 RGB 视频长度对齐后的最短值。触觉视频保持 90Hz，具体历史窗口在
        __getitem__ 阶段根据 frame_indices 计算。
        """
        first_row = _read_first_lerobot_row(source.path, source.dataset_dir, source.prompt)
        length_30hz = _count_lerobot_rows(source.path)
        left_path = source.dataset_dir / first_row[f"observation.tactile_videos.sensor_left.{self.tactile_modality}.path"]
        right_path = source.dataset_dir / first_row[
            f"observation.tactile_videos.sensor_right.{self.tactile_modality}.path"
        ]
        camera_f_path = source.dataset_dir / first_row["observation.images.camera_f.path"]
        camera_l_path = source.dataset_dir / first_row["observation.images.camera_l.path"]

        left_tactile_len = _video_frame_count(left_path)
        right_tactile_len = _video_frame_count(right_path)
        camera_f_len = _video_frame_count(camera_f_path)
        camera_l_len = _video_frame_count(camera_l_path)
        length_30hz = min(length_30hz, camera_f_len, camera_l_len)
        prompt = str(first_row.get("prompt") or first_row.get("task") or source.prompt).strip()
        prompt = prompt if prompt.endswith(".") else prompt + "."
        if length_30hz <= 0:
            raise ValueError(f"Episode has no aligned LeRobot samples: {source.path}")
        return _EpisodeInfo(
            path=source.path,
            dataset_dir=source.dataset_dir,
            prompt=prompt,
            length_30hz=length_30hz,
            state_90hz_len=length_30hz * 3,
            right_tactile_len=right_tactile_len,
            left_tactile_len=left_tactile_len,
        )

    def _load_episode(self, episode_idx: int) -> dict:
        """加载并缓存一个 episode 的真实数据。

        返回的 data 中：
        - robot_joints: (T_30hz, 7)，来自 LeRobot observation.state；
        - robot_actions: (T_30hz, 7)，来自 LeRobot action；
        - camera_front_rgb/camera_left_rgb: (T_30hz, H, W, 3)；
        - left_defm/right_defm: (T_90hz, H, W, 3)。

        robot_joints 和 robot_actions 都只包含 joint/gripper。LeRobot 原始 action
        中的力分量不会进入策略目标。
        """
        if episode_idx in self._episode_cache:
            self._episode_cache.move_to_end(episode_idx)
            return self._episode_cache[episode_idx]

        info = self.episode_infos[episode_idx]
        data = self._load_lerobot_jsonl_episode(info)
        if self.max_episode_cache_size > 0:
            self._episode_cache[episode_idx] = data
            self._episode_cache.move_to_end(episode_idx)
            while len(self._episode_cache) > self.max_episode_cache_size:
                self._episode_cache.popitem(last=False)
        return data

    def _extract_lerobot_values(
        self,
        row: dict,
        value_key: str,
        required_columns: tuple[str, ...],
    ) -> np.ndarray:
        """从 LeRobot state/action 中抽取当前 90Hz 子帧的目标列。

        daimon LeRobot 行里 `observation.state` 和 `action` 是把 3 个 90Hz 子帧拼在
        一个 30Hz 行中；对应的 `*_columns` 也重复 3 组：

          state:  [joint_1..joint_6, gripper, ...]
          action: [joint_1..joint_6, gripper,
                   sensor_right_fx..fz, sensor_left_fx..fz, ...]

        这里用 current_subframe 选择第几组 90Hz 子帧。所有力和力矩分量都不进入
        state/action。
        """
        columns_key = "observation.state_columns" if value_key == "observation.state" else "action_columns"
        values = row[value_key]
        columns = row[columns_key]
        matches = {name: [] for name in required_columns}
        for i, name in enumerate(columns):
            if name in matches:
                matches[name].append(i)

        available_windows = [len(indices) for indices in matches.values()]
        if not available_windows or min(available_windows) <= 0:
            missing = [name for name, indices in matches.items() if not indices]
            raise KeyError(f"LeRobot row missing required {value_key} columns: {missing}")
        offset = _subframe_offset(self.current_subframe, window=min(available_windows))

        selected = []
        for name in required_columns:
            if len(matches[name]) <= offset:
                raise KeyError(f"LeRobot row missing {name} at subframe {offset}")
            selected.append(float(values[matches[name][offset]]))
        return np.asarray(selected, dtype=np.float32)

    def _extract_lerobot_value_window(
        self,
        row: dict,
        value_key: str,
        required_columns: tuple[str, ...],
    ) -> np.ndarray:
        """Return all three aligned 90 Hz subframes for realtime supervision."""
        columns_key = "observation.state_columns" if value_key == "observation.state" else "action_columns"
        values = row[value_key]
        columns = row[columns_key]
        matches = {name: [] for name in required_columns}
        for column_index, name in enumerate(columns):
            if name in matches:
                matches[name].append(column_index)
        missing = [name for name, indices in matches.items() if not indices]
        if missing:
            raise KeyError(f"LeRobot row missing required {value_key} columns: {missing}")
        window_sizes = {len(indices) for indices in matches.values()}
        if window_sizes != {self.realtime_upsample_factor}:
            raise ValueError(
                f"Realtime {value_key} must contain exactly {self.realtime_upsample_factor} aligned subframes "
                f"for every selected column, got {sorted(window_sizes)}"
            )
        return np.asarray(
            [
                [float(values[matches[name][subframe]]) for name in required_columns]
                for subframe in range(self.realtime_upsample_factor)
            ],
            dtype=np.float32,
        )

    def _load_lerobot_jsonl_episode(self, info: _EpisodeInfo) -> dict:
        """加载标准 LeRobot jsonl episode。

        LeRobot 根目录中的 jsonl 行已经提供：
        - 两路 RGB 视频相对路径和当前 30Hz frame_index；
        - 左右触觉 defm 视频相对路径和当前 30Hz 样本对应的 3 个 90Hz frame_indices；
        - observation.state/action 及其列名。

        因此这里不再读旧 raw data 的 robot.csv，也不读 tactile_force_filter.csv。
        """
        rows = _read_lerobot_rows(info.path, info.dataset_dir, info.prompt)[: info.length_30hz]
        first_row = rows[0]
        left_key = f"observation.tactile_videos.sensor_left.{self.tactile_modality}"
        right_key = f"observation.tactile_videos.sensor_right.{self.tactile_modality}"

        data = {
            "rows": rows,
            "robot_joints": np.stack(
                [self._extract_lerobot_values(row, "observation.state", _STATE_COLUMNS) for row in rows], axis=0
            ),
            "robot_actions": np.stack(
                [self._extract_lerobot_values(row, "action", _ACTION_COLUMNS) for row in rows], axis=0
            ),
            "camera_front_rgb_path": info.dataset_dir / first_row["observation.images.camera_f.path"],
            "camera_left_rgb_path": info.dataset_dir / first_row["observation.images.camera_l.path"],
            "left_defm_path": info.dataset_dir / first_row[f"{left_key}.path"],
            "right_defm_path": info.dataset_dir / first_row[f"{right_key}.path"],
            "front_frame_indices": np.asarray(
                [int(row.get("observation.images.camera_f.frame_index", i)) for i, row in enumerate(rows)],
                dtype=np.int64,
            ),
            "left_camera_frame_indices": np.asarray(
                [int(row.get("observation.images.camera_l.frame_index", i)) for i, row in enumerate(rows)],
                dtype=np.int64,
            ),
            "left_frame_indices": [
                np.asarray(row[f"{left_key}.frame_indices"], dtype=np.int64)
                for row in rows
            ],
            "right_frame_indices": [
                np.asarray(row[f"{right_key}.frame_indices"], dtype=np.int64)
                for row in rows
            ],
            "prompts": [
                (str(row.get("prompt") or row.get("task") or info.prompt).strip() or info.prompt)
                for row in rows
            ],
        }
        if self.realtime_gripper_enabled:
            data["robot_joint_windows"] = np.stack(
                [self._extract_lerobot_value_window(row, "observation.state", _STATE_COLUMNS) for row in rows],
                axis=0,
            )
            data["robot_action_windows"] = np.stack(
                [self._extract_lerobot_value_window(row, "action", _ACTION_COLUMNS) for row in rows],
                axis=0,
            )
        if self.daimon_video_backend == "episode_cache":
            data.update(
                {
                    "camera_front_rgb": _read_video_rgb(data["camera_front_rgb_path"], self.image_size),
                    "camera_left_rgb": _read_video_rgb(data["camera_left_rgb_path"], self.image_size),
                    "left_defm": _read_video_rgb(data["left_defm_path"], self.image_size),
                    "right_defm": _read_video_rgb(data["right_defm_path"], self.image_size),
                }
            )
        return data

    def _load_lerobot_jsonl_episode_metadata(self, info: _EpisodeInfo) -> dict:
        """Load only per-frame metadata needed for state/action normalization.

        Norm stats for Daimon do not need RGB frames, and image-type tactile stats
        currently use the fixed ``image_norm`` transform. Avoiding video decode here
        makes norm-stat generation much faster while keeping state/action statistics
        identical to the regular dataset path.
        """
        rows = _read_lerobot_rows(info.path, info.dataset_dir, info.prompt)[: info.length_30hz]
        return {
            "robot_joints": np.stack(
                [self._extract_lerobot_values(row, "observation.state", _STATE_COLUMNS) for row in rows], axis=0
            ),
            "robot_actions": np.stack(
                [self._extract_lerobot_values(row, "action", _ACTION_COLUMNS) for row in rows], axis=0
            ),
        }

    def _global_to_episode_frame(self, idx: int) -> tuple[int, int]:
        """把 PyTorch Dataset 的全局 idx 转成 (episode_idx, frame_idx_30hz)。"""
        episode_idx = int(np.searchsorted(self.episode_starts, idx, side="right") - 1)
        frame_idx = int(idx - self.episode_starts[episode_idx])
        return episode_idx, frame_idx

    def _make_tactile_window(self, frames: np.ndarray, current_90hz_idx: int) -> np.ndarray:
        """截取触觉历史窗口。

        对当前 30Hz 样本，触觉保留 90Hz 高频信息：

          [current_90hz_idx - tactile_history_frames + 1, ..., current_90hz_idx]

        episode 开头历史不足时，用 clip 复制第 0 帧，相当于左侧 padding。这样所有样本
        都有固定长度，默认 shape 为 (9, 224, 224, 3)。
        """
        start = current_90hz_idx - self.tactile_history_frames + 1
        indices = np.arange(start, current_90hz_idx + 1, dtype=np.int64)
        indices = np.clip(indices, 0, len(frames) - 1)
        return frames[indices]

    def _read_camera_frame(self, episode: dict, key: str, frame_idx: int) -> np.ndarray:
        if self.daimon_video_backend == "episode_cache":
            return episode[key][frame_idx]
        path_key = f"{key}_path"
        return _read_video_rgb_frames_lerobot(
            episode[path_key],
            np.asarray([frame_idx], dtype=np.int64),
            fps=30.0,
            image_size=self.image_size,
            tolerance_s=self.lerobot_video_tolerance_s,
            video_backend=self.lerobot_video_backend,
        )[0]

    def _read_tactile_window(self, episode: dict, key: str, current_90hz_idx: int, total_frames: int) -> np.ndarray:
        if self.daimon_video_backend == "episode_cache":
            return self._make_tactile_window(episode[key], current_90hz_idx)

        start = current_90hz_idx - self.tactile_history_frames + 1
        indices = np.arange(start, current_90hz_idx + 1, dtype=np.int64)
        indices = np.clip(indices, 0, total_frames - 1)
        return _read_video_rgb_frames_lerobot(
            episode[f"{key}_path"],
            indices,
            fps=90.0,
            image_size=self.image_size,
            tolerance_s=self.lerobot_video_tolerance_s,
            video_backend=self.lerobot_video_backend,
        )

    def _empty_ftp1_layout(self, row_count: int) -> tuple[np.ndarray, np.ndarray]:
        """Allocate the full FTP1 vector and validity mask."""
        total_dim = 2 * self.data_config.single_arm_action_rep_dim + 9 + self.data_config.reserved_action_dim
        return (
            np.zeros((row_count, total_dim), dtype=np.float32),
            np.zeros((row_count, total_dim), dtype=np.float32),
        )

    def _map_state_to_ftp1_layout(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map 6 joints + continuous gripper state into the FTP1 left-arm slots."""
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[-1] != DAIMON_STATE_DIM:
            raise ValueError(
                f"Expected Daimon state with {DAIMON_STATE_DIM} values "
                f"({', '.join(DAIMON_STATE_COLUMNS)}), got {values.shape}"
            )

        mapped, mask = self._empty_ftp1_layout(values.shape[0])
        joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(
            self.data_config.single_arm_action_rep_dim,
            arm_side="left",
        )
        mapped[:, joint_indices] = values[:, :DAIMON_ARM_JOINT_DIM]
        mask[:, joint_indices] = 1.0
        mapped[:, gripper_indices[0]] = values[:, DAIMON_ARM_JOINT_DIM]
        mask[:, gripper_indices[0]] = 1.0
        return mapped, mask

    def _map_action_to_ftp1_layout(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map relative joint/gripper into FTP1 slots."""
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[-1] != DAIMON_ACTION_DIM:
            raise ValueError(
                f"Expected Daimon action with {DAIMON_ACTION_DIM} values "
                f"({', '.join(DAIMON_ACTION_COLUMNS)}), got {values.shape}"
            )

        mapped, mask = self._empty_ftp1_layout(values.shape[0])
        joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(
            self.data_config.single_arm_action_rep_dim,
            arm_side="left",
        )
        mapped[:, joint_indices] = values[:, :DAIMON_ARM_JOINT_DIM]
        mask[:, joint_indices] = 1.0
        mapped[:, gripper_indices[0]] = values[:, DAIMON_ARM_JOINT_DIM]
        mask[:, gripper_indices[0]] = 1.0
        return mapped, mask

    def _make_action_loss_weights(self, action_mask: np.ndarray) -> np.ndarray:
        """Return unit loss weights on valid joint/gripper action slots."""
        return np.asarray(action_mask, dtype=np.float32).copy()

    def _raw_state_at(self, episode: dict, frame_idx_30hz: int) -> np.ndarray:
        """读取某个 30Hz 帧对应的原始 7 维 robot state。"""
        return episode["robot_joints"][frame_idx_30hz].astype(np.float32)

    def _raw_action_at(self, episode: dict, frame_idx_30hz: int) -> np.ndarray:
        """读取某个 30Hz 帧对应的 7 维有效 action（关节/夹爪）。"""
        return episode["robot_actions"][frame_idx_30hz].astype(np.float32)

    def _convert_actions_to_configured_joint_rep(self, raw_state: np.ndarray, raw_actions: np.ndarray) -> np.ndarray:
        """按 action_joint_rep 把 daimon 7 维有效 action 转成训练目标。

        顺序是 joint_1..joint_6 + gripper。
        这里在映射到 FTP1 大 action layout 之前处理：
        - abs：保持 LeRobot action 原值；
        - relative：joint + gripper 这 7 维使用相对当前 state 的 delta；
        - mix：仅 6 个机械臂 joint 使用 delta，gripper 保持绝对。
        """
        rep = str(getattr(self.data_config, "action_joint_rep", "relative"))
        if rep == "abs":
            return raw_actions
        if rep not in {"relative", "mix"}:
            raise ValueError(f"Unsupported action_joint_rep for daimon: {rep!r}")

        actions = np.asarray(raw_actions, dtype=np.float32).copy()
        state = np.asarray(raw_state, dtype=np.float32)
        if state.shape[-1] != DAIMON_STATE_DIM or actions.shape[-1] != DAIMON_ACTION_DIM:
            raise ValueError(
                f"daimon action_joint_rep={rep!r} expects state={DAIMON_STATE_DIM}D and "
                f"action={DAIMON_ACTION_DIM}D, "
                f"got state={state.shape}, actions={actions.shape}"
            )

        if rep == "relative":
            actions[..., :DAIMON_STATE_DIM] -= state
        else:
            actions[..., :DAIMON_ARM_JOINT_DIM] -= state[:DAIMON_ARM_JOINT_DIM]
        return actions

    def _current_tactile_index(self, episode: dict, frame_idx_30hz: int, side: str) -> int:
        """返回触觉历史窗口的当前 90Hz 帧号。"""
        key = "left_frame_indices" if side == "left" else "right_frame_indices"
        indices = episode[key][frame_idx_30hz]
        offset = _subframe_offset(self.current_subframe, window=len(indices))
        return int(indices[offset])

    def _realtime_tactile_index(self, episode: dict, frame_idx_30hz: int, action_index: int, side: str) -> int:
        """Return the newest causal 90 Hz tactile frame at a realtime restart."""
        if action_index == 0:
            return self._current_tactile_index(episode, frame_idx_30hz, side)
        completed_frame = frame_idx_30hz + action_index - 1
        key = "left_frame_indices" if side == "left" else "right_frame_indices"
        indices = np.asarray(episode[key][completed_frame], dtype=np.int64)
        if indices.shape != (self.realtime_upsample_factor,):
            raise ValueError(
                f"Realtime tactile indices must have shape ({self.realtime_upsample_factor},), got {indices.shape}"
            )
        if np.any(np.diff(indices) != 1):
            raise ValueError(f"Realtime tactile frame indices must be consecutive, got {indices.tolist()}")
        return int(indices[-1])

    def __len__(self) -> int:
        return self.total_len

    def _add_realtime_gripper_fields(
        self,
        sample: dict,
        *,
        episode: dict,
        info: _EpisodeInfo,
        frame_idx: int,
        raw_state: np.ndarray,
        left_tactile: np.ndarray,
        right_tactile: np.ndarray,
    ) -> None:
        """Attach opt-in fixed-timeline targets for the second-stage planner."""
        valid_coarse_steps = min(self.action_horizon, info.length_30hz - frame_idx)
        if valid_coarse_steps <= 0:
            raise ValueError(f"No executable action remains at frame {frame_idx}")
        action_index = int(np.random.randint(0, valid_coarse_steps))

        coarse_indices = np.arange(frame_idx, frame_idx + self.action_horizon, dtype=np.int64)
        coarse_indices = np.clip(coarse_indices, 0, info.length_30hz - 1)
        raw_high_rate_actions = episode["robot_action_windows"][coarse_indices].reshape(
            self.action_horizon * self.realtime_upsample_factor,
            DAIMON_ACTION_DIM,
        )
        represented_high_rate_actions = self._convert_actions_to_configured_joint_rep(
            raw_state,
            raw_high_rate_actions,
        )
        target_actions, target_mask = self._map_action_to_ftp1_layout(represented_high_rate_actions)

        coarse_valid_mask = np.arange(self.action_horizon, dtype=np.int64) < valid_coarse_steps
        temporal_valid_mask = np.repeat(coarse_valid_mask, self.realtime_upsample_factor)
        execution_mask = temporal_valid_mask & (
            np.arange(len(temporal_valid_mask), dtype=np.int64)
            >= action_index * self.realtime_upsample_factor
        )
        target_mask *= execution_mask[:, None]

        if action_index == 0:
            planner_state = sample["state"].copy()
            planner_left_tactile = left_tactile
            planner_right_tactile = right_tactile
        else:
            completed_frame = frame_idx + action_index - 1
            completed_state = episode["robot_joint_windows"][completed_frame, -1]
            planner_state, _ = self._map_state_to_ftp1_layout(completed_state)
            left_index = self._realtime_tactile_index(episode, frame_idx, action_index, "left")
            right_index = self._realtime_tactile_index(episode, frame_idx, action_index, "right")
            if left_index >= info.left_tactile_len or right_index >= info.right_tactile_len:
                raise ValueError(
                    "Realtime tactile alignment exceeds the available video instead of forming a causal window: "
                    f"left={left_index}/{info.left_tactile_len}, right={right_index}/{info.right_tactile_len}"
                )
            planner_left_tactile = self._read_tactile_window(
                episode,
                "left_defm",
                left_index,
                info.left_tactile_len,
            )
            planner_right_tactile = self._read_tactile_window(
                episode,
                "right_defm",
                right_index,
                info.right_tactile_len,
            )

        sample.update(
            {
                "planner_state": planner_state,
                "planner_tactile": {
                    "left_left_defm": planner_left_tactile[:, None, ...],
                    "left_right_defm": planner_right_tactile[:, None, ...],
                },
                "planner_target_actions": target_actions,
                "planner_target_mask": target_mask,
                "planner_nominal_valid_mask": coarse_valid_mask,
                "planner_execution_mask": execution_mask,
                "planner_action_index": np.asarray(action_index, dtype=np.int64),
            }
        )

    def __getitem__(self, idx: SupportsIndex) -> dict:
        """返回一个 FTP1 训练样本。

        主要输出字段：
        - image: 两路 RGB 图像，key 名带 _0 是为了兼容 FTP1 原有多历史帧命名；
        - tactile: 左/右夹爪 defm 触觉历史，shape 为 (T, N, H, W, C)，默认 (9,1,224,224,3)；
        - tactile_function_area: 每个触觉 token 的位置编号，daimon 左/右分别用 0/1；
        - state: 当前 7 维 robot state 映射后的 FTP1 大布局；
        - actions: 未来 action_horizon 个 30Hz 动作，同样映射到 FTP1 大布局；
        - action_mask: 标出 actions 中哪些维度是真实监督，未使用槽位不参与 loss。
        - action_loss_weight: joint/gripper 有效槽位为 1，其余为 0。
        """
        idx = int(idx)
        episode_idx, frame_idx = self._global_to_episode_frame(idx)
        episode = self._load_episode(episode_idx)
        info = self.episode_infos[episode_idx]

        raw_state = self._raw_state_at(episode, frame_idx)
        state, _ = self._map_state_to_ftp1_layout(raw_state)

        # actions 是未来 action_horizon 个 30Hz 步。episode 尾部不够长时，用最后一帧
        # padding，保持训练 batch 中 action 序列长度固定。
        action_indices = np.arange(frame_idx, frame_idx + self.action_horizon, dtype=np.int64)
        action_indices = np.clip(action_indices, 0, info.length_30hz - 1)
        raw_actions = np.stack([self._raw_action_at(episode, int(i)) for i in action_indices], axis=0)
        raw_actions = self._convert_actions_to_configured_joint_rep(raw_state, raw_actions)
        actions, action_mask = self._map_action_to_ftp1_layout(raw_actions)
        action_loss_weight = self._make_action_loss_weights(action_mask)

        left_tactile_idx = self._current_tactile_index(episode, frame_idx, "left")
        right_tactile_idx = self._current_tactile_index(episode, frame_idx, "right")
        left_tactile = self._read_tactile_window(episode, "left_defm", left_tactile_idx, info.left_tactile_len)
        right_tactile = self._read_tactile_window(episode, "right_defm", right_tactile_idx, info.right_tactile_len)

        front_frame_idx = int(episode["front_frame_indices"][frame_idx])
        left_camera_frame_idx = int(episode["left_camera_frame_indices"][frame_idx])
        prompt = str(episode["prompts"][frame_idx]).strip()
        prompt = prompt if prompt.endswith(".") else prompt + "."

        # function area 这里只是触觉 tokenizer 的槽位编号：
        # - 左侧 defm 占 0 号槽；
        # - 右侧 defm 占 1 号槽。
        # 它不是严格的人手区域语义；daimon 是夹爪，也可以用这两个编号表达左右触觉源。
        left_areas = np.asarray([0], dtype=np.int32)
        right_areas = np.asarray([1], dtype=np.int32)

        sample = {
            "image": {
                "camera_front_rgb_0": self._read_camera_frame(episode, "camera_front_rgb", front_frame_idx),
                "camera_left_rgb_0": self._read_camera_frame(episode, "camera_left_rgb", left_camera_frame_idx),
            },
            "image_mask": {
                "camera_front_rgb_0": True,
                "camera_left_rgb_0": True,
            },
            "tactile": {
                # 增加 None 这一维后，shape 从 (T,H,W,C) 变成 (T,N,H,W,C)。
                # N=1 表示每一侧夹爪当前只有一个触觉 token/槽位；历史长度放在 T 维，
                # 不占用 function area 的多个槽位。
                "left_left_defm": left_tactile[:, None, ...],
                "left_right_defm": right_tactile[:, None, ...],
            },
            "tactile_function_area": {
                "left_left_defm": left_areas,
                "left_right_defm": right_areas,
            },
            "tactile_sensor": {
                "left_left_defm": self.tactile_sensor_name,
                "left_right_defm": self.tactile_sensor_name,
            },
            "tactile_type": {
                "left_left_defm": "image",
                "left_right_defm": "image",
            },
            "state": state,
            "state_mask": np.ones(state.shape[:-1], dtype=np.bool_),
            "actions": actions,
            "action_mask": action_mask,
            "action_loss_weight": action_loss_weight,
            "prompt": prompt,
            "domain_name": self.domain_name,
        }
        if self.realtime_gripper_enabled:
            self._add_realtime_gripper_fields(
                sample,
                episode=episode,
                info=info,
                frame_idx=frame_idx,
                raw_state=raw_state,
                left_tactile=left_tactile,
                right_tactile=right_tactile,
            )
        if not self.skip_normalization:
            # 训练时默认返回归一化后的样本；计算 norm stats 或生成 tactile config 时
            # 会临时跳过归一化，直接使用原始数据。
            if self.norm_stats is None:
                raise ValueError("daimon norm stats not found. Please run load_norm_stats() first.")
            sample = apply_norm_stats(sample, self.norm_stats, unnormalize=False)
            if self.realtime_gripper_enabled:
                planner_inputs = apply_norm_stats(
                    {
                        "state": sample["planner_state"],
                        "tactile": sample["planner_tactile"],
                        "tactile_function_area": sample["tactile_function_area"],
                        "tactile_sensor": sample["tactile_sensor"],
                        "tactile_type": sample["tactile_type"],
                    },
                    self.norm_stats,
                    unnormalize=False,
                    use_keys=["state", "tactile"],
                )
                sample["planner_state"] = planner_inputs["state"]
                sample["planner_tactile"] = planner_inputs["tactile"]
                sample["planner_target_actions"] = apply_norm_stats(
                    {"actions": sample["planner_target_actions"]},
                    self.norm_stats,
                    unnormalize=False,
                    use_keys=["actions"],
                )["actions"]
        return sample

    def set_sample_ratio(self, sample_ratio: float) -> None:
        # 保留这个接口是为了兼容 FTP1 zarr dataset 的共享训练代码。
        # daimon 直接 reader 的抽样在 generate_norm_stats() 内部通过 Subset 实现。
        _ = sample_ratio

    def set_skip_normalization(self, value: bool) -> None:
        """控制 __getitem__ 返回原始数据还是归一化数据。"""
        self.skip_normalization = bool(value)

    def set_ignore_rgb(self, value: bool) -> None:
        # 共享 norm 代码里可能会调用 set_ignore_rgb() 来减少 zarr 数据读取开销。
        # daimon reader 已经按 episode 懒加载并缓存，这里不需要额外处理，但保留接口。
        _ = value

    def get_val_dataset(self):
        """返回使用同一 data_config 切出来的 val dataset；如果未启用验证集则返回 None。"""
        if not getattr(self.data_config, "use_val_dataset", False):
            return None
        return DaimonLeRobotDataset(
            self.data_config,
            self.action_horizon,
            split="val",
            realtime_gripper_enabled=self.realtime_gripper_enabled,
            realtime_upsample_factor=self.realtime_upsample_factor,
        )

    def generate_norm_stats(
        self,
        batch_size: int,
        independent_norm_mode: str = "all",
        norm_time_dim: bool = False,
        norm_type: str = "zscore",
        sample_ratio: float = 1.0,
        num_workers: int = 0,
        image_tactile_norm_mode: str | None = None,
        **_: object,
    ) -> None:
        """遍历 daimon 数据并生成归一化统计文件。

        这个函数会写出：
          share_norm_stats_<independent_norm_mode>_t<norm_time_dim>_<norm_type>.json

        统计对象包括：
        - actions：未来动作序列，使用 action_mask 忽略无效 FTP1 槽位；
        - state：当前状态；
        - tactile：左右 defm 触觉图像。

        这里没有把 RGB image 放进 data_cache，是因为当前 FTP1 的图像处理通常走
        预训练视觉 backbone 自己的预处理路径；触觉 defm 作为新传感器输入，需要
        和 state/action 一起保存归一化统计。
        """
        indices: range | list[int] = range(len(self))
        if not 0.0 < sample_ratio <= 1.0:
            raise ValueError(f"sample_ratio must be in (0, 1], got {sample_ratio}")
        if image_tactile_norm_mode not in {None, "image_norm", "channel_wise"}:
            raise ValueError(
                "image_tactile_norm_mode must be one of ['image_norm', 'channel_wise'], "
                f"got {image_tactile_norm_mode!r}"
            )
        if sample_ratio < 1.0:
            # 抽样计算 norm stats，主要用于快速调试。正式训练建议 sample_ratio=1.0。
            rng = np.random.default_rng(int(self.data_config.seed))
            keep = max(1, int(math.ceil(len(indices) * float(sample_ratio))))
            indices = sorted(rng.choice(indices, size=keep, replace=False).tolist())

        if independent_norm_mode == "joint":
            streaming_norm_dim = list(range(9))
            streaming_norm_dim += list(
                range(
                    self.data_config.single_arm_action_rep_dim,
                    self.data_config.single_arm_action_rep_dim + 9,
                )
            )
            streaming_norm_dim += list(
                range(
                    2 * self.data_config.single_arm_action_rep_dim,
                    2 * self.data_config.single_arm_action_rep_dim + 9,
                )
            )
        elif independent_norm_mode in {"all", "none"}:
            streaming_norm_dim = None
        else:
            raise ValueError("independent_norm_mode must be one of ['none', 'joint', 'all']")

        # The standard Daimon path supports exact, constant-memory accumulation.
        # Quantile and per-horizon statistics still require the materialized path below.
        if norm_type == "zscore" and not norm_time_dim:
            self.norm_stats = self._generate_streaming_zscore_stats(indices, streaming_norm_dim)
            Path(self.assets_dir).mkdir(parents=True, exist_ok=True)
            norm_filename = f"share_norm_stats_{independent_norm_mode}_t0_zscore.json"
            norm_path = Path(self.assets_dir) / norm_filename
            dump_json_with_inline_lists(_norm_stats_to_jsonable(self.norm_stats), norm_path, indent=4)
            return

        # 计算归一化时必须读取原始数值，所以临时关闭 __getitem__ 里的 apply_norm_stats。
        prev_skip = self.skip_normalization
        self.set_skip_normalization(True)
        data_cache_action = []
        data_cache_state = []
        data_cache_action_mask = []
        first_batch_size = max(1, min(int(batch_size), len(indices)))
        tactile_shape = (
            first_batch_size,
            self.tactile_history_frames,
            1,
            self.image_size,
            self.image_size,
            3,
        )
        data_cache_tactile = {
            "left_left_defm": [torch.zeros(tactile_shape, dtype=torch.uint8)],
            "left_right_defm": [torch.zeros(tactile_shape, dtype=torch.uint8)],
        }

        # The original implementation used __getitem__ through a DataLoader, which
        # decodes image/tactile videos even though norm stats only need state/actions
        # plus the tactile shape. Keep this path metadata-only.
        cached_episode_idx = None
        cached_episode = None
        pending_actions = []
        pending_states = []
        pending_action_masks = []
        for global_idx in tqdm(indices, desc="iterating daimon lerobot metadata to get normalization"):
            episode_idx, frame_idx = self._global_to_episode_frame(int(global_idx))
            if episode_idx != cached_episode_idx:
                cached_episode = self._load_lerobot_jsonl_episode_metadata(self.episode_infos[episode_idx])
                cached_episode_idx = episode_idx
            episode = cached_episode
            info = self.episode_infos[episode_idx]

            raw_state = self._raw_state_at(episode, frame_idx)
            state, _ = self._map_state_to_ftp1_layout(raw_state)

            action_indices = np.arange(frame_idx, frame_idx + self.action_horizon, dtype=np.int64)
            action_indices = np.clip(action_indices, 0, info.length_30hz - 1)
            raw_actions = np.stack([self._raw_action_at(episode, int(i)) for i in action_indices], axis=0)
            raw_actions = self._convert_actions_to_configured_joint_rep(raw_state, raw_actions)
            actions, action_mask = self._map_action_to_ftp1_layout(raw_actions)

            pending_states.append(state)
            pending_actions.append(actions)
            pending_action_masks.append(action_mask)
            if len(pending_actions) >= batch_size:
                data_cache_state.append(torch.from_numpy(np.stack(pending_states, axis=0)))
                data_cache_action.append(torch.from_numpy(np.stack(pending_actions, axis=0)))
                data_cache_action_mask.append(torch.from_numpy(np.stack(pending_action_masks, axis=0)))
                pending_states.clear()
                pending_actions.clear()
                pending_action_masks.clear()

        if pending_actions:
            data_cache_state.append(torch.from_numpy(np.stack(pending_states, axis=0)))
            data_cache_action.append(torch.from_numpy(np.stack(pending_actions, axis=0)))
            data_cache_action_mask.append(torch.from_numpy(np.stack(pending_action_masks, axis=0)))

        if independent_norm_mode == "joint":
            # joint 模式下只对与关节/pose 相关的维度独立统计。daimon 当前默认用 all，
            # 这里保留是为了和 FTP1 原有 norm stats 接口一致。
            action_norm_dim = list(range(9))
            action_norm_dim += list(
                range(
                    self.data_config.single_arm_action_rep_dim,
                    self.data_config.single_arm_action_rep_dim + 9,
                )
            )
            action_norm_dim += list(
                range(
                    2 * self.data_config.single_arm_action_rep_dim,
                    2 * self.data_config.single_arm_action_rep_dim + 9,
                )
            )
        elif independent_norm_mode in {"all", "none"}:
            # all/none 由 calculate_norm_stats 内部解释；这里传 None 表示不指定特殊维度列表。
            action_norm_dim = None
        else:
            raise ValueError("independent_norm_mode must be one of ['none', 'joint', 'all']")

        data_cache = {
            "norm_time_dim": norm_time_dim,
            "norm_type": norm_type,
            "data_cache": {
                "actions": data_cache_action,
                "state": data_cache_state,
                "tactile": data_cache_tactile,
            },
            "data_norm_dim": {
                "actions": action_norm_dim,
                "state": action_norm_dim,
                "tactile": None,
            },
        }
        self.norm_stats = calculate_norm_stats(
            data_cache,
            data_cache_tactile_type={"left_left_defm": "image", "left_right_defm": "image"},
            data_cache_action_mask=data_cache_action_mask,
            image_tactile_norm_mode=image_tactile_norm_mode or "image_norm",
        )
        Path(self.assets_dir).mkdir(parents=True, exist_ok=True)
        norm_filename = f"share_norm_stats_{independent_norm_mode}_t{int(norm_time_dim)}_{norm_type}.json"
        norm_path = Path(self.assets_dir) / norm_filename
        dump_json_with_inline_lists(_norm_stats_to_jsonable(self.norm_stats), norm_path, indent=4)

        # 恢复调用前状态，避免外部后续继续使用 dataset 时归一化开关被意外改变。
        self.set_skip_normalization(prev_skip)

    def _generate_streaming_zscore_stats(
        self,
        indices: range | list[int],
        action_norm_dim: list[int] | None,
    ) -> dict:
        """Compute non-time-dependent z-score statistics with constant memory."""
        total_dim = 2 * self.data_config.single_arm_action_rep_dim + 9 + self.data_config.reserved_action_dim
        norm_dim = list(range(total_dim)) if action_norm_dim is None else list(action_norm_dim)
        action_accumulator = _StreamingZScore(len(norm_dim))
        state_accumulator = _StreamingZScore(len(norm_dim))

        cached_episode_idx = None
        cached_episode = None
        for global_idx in tqdm(indices, desc="streaming daimon lerobot metadata for zscore normalization"):
            episode_idx, frame_idx = self._global_to_episode_frame(int(global_idx))
            if episode_idx != cached_episode_idx:
                cached_episode = self._load_lerobot_jsonl_episode_metadata(self.episode_infos[episode_idx])
                cached_episode_idx = episode_idx
            episode = cached_episode
            info = self.episode_infos[episode_idx]

            raw_state = self._raw_state_at(episode, frame_idx)
            state, _ = self._map_state_to_ftp1_layout(raw_state)
            action_indices = np.arange(frame_idx, frame_idx + self.action_horizon, dtype=np.int64)
            action_indices = np.clip(action_indices, 0, info.length_30hz - 1)
            raw_actions = np.stack([self._raw_action_at(episode, int(i)) for i in action_indices], axis=0)
            represented_actions = self._convert_actions_to_configured_joint_rep(raw_state, raw_actions)
            actions, action_mask = self._map_action_to_ftp1_layout(represented_actions)

            state_accumulator.update(state[..., norm_dim])
            action_accumulator.update(actions[..., norm_dim], action_mask[..., norm_dim])

        tactile_params = {"left_left_defm": "image_norm", "left_right_defm": "image_norm"}
        tactile_norm_dim = {"left_left_defm": [0, 1, 2], "left_right_defm": [0, 1, 2]}
        tactile_data_dim = {"left_left_defm": 3, "left_right_defm": 3}
        return {
            "norm_time_dim": False,
            "norm_type": "zscore",
            "params": {
                "actions": action_accumulator.finalize(),
                "state": state_accumulator.finalize(),
                "tactile": tactile_params,
            },
            "norm_dim": {"actions": norm_dim, "state": norm_dim, "tactile": tactile_norm_dim},
            "data_dim": {
                "actions": total_dim,
                "state": total_dim,
                "tactile": tactile_data_dim,
            },
        }

    def load_norm_stats(self, independent_norm_mode: str, norm_time_dim: bool, norm_type: str) -> None:
        """加载 generate_norm_stats() 生成的归一化统计。"""
        norm_filename = f"share_norm_stats_{independent_norm_mode}_t{int(norm_time_dim)}_{norm_type}.json"
        norm_path = Path(self.assets_dir) / norm_filename
        print(f"Loading daimon shared norm stats from {norm_path}")
        with norm_path.open() as f:
            self.norm_stats = _norm_stats_from_jsonable(json.load(f))

    def generate_action_group_frequency_stats(
        self,
        batch_size: int,
        sample_ratio: float = 1.0,
        num_workers: int = 0,
        split: str | None = None,
    ) -> dict:
        """生成 FTP1 action group 频率统计。

        FTP1 的完整 action 向量包含很多组槽位，但 daimon 当前只监督：
        - 6 个 arm joint；
        - 1 个 gripper 槽位。

        这里通过 action_mask 判断哪些 group 有真实数据，并写出统计文件。训练端可以
        用这些统计避免把永远没有监督的 group 当成有效动作分支。
        """
        _ = batch_size, num_workers
        group_slices = get_ftp1_action_group_slices(
            self.data_config.single_arm_action_rep_dim,
            FTP1_SINGLE_ARM_JOINT_DIM,
            self.data_config.reserved_action_dim,
        )
        sample_count = len(self)
        if sample_ratio < 1.0:
            sample_count = max(1, int(math.ceil(sample_count * float(sample_ratio))))

        # daimon 每个样本的有效 action 维度位置相同，不需要读取真实样本。
        # 直接用一个 9D 占位 action 生成 mask，避免为了 action group 统计触发视频解码。
        _, action_mask = self._map_action_to_ftp1_layout(
            np.zeros((self.action_horizon, DAIMON_ACTION_DIM), dtype=np.float32)
        )
        _, present_count = count_action_group_presence(action_mask, group_slices)
        group_present_count = {
            name: sample_count if present_count.get(name, 0) > 0 else 0 for name in group_slices.keys()
        }
        group_frequency = {}
        for name in group_slices.keys():
            group_frequency[name] = group_present_count[name] / sample_count if sample_count > 0 else 0.0
        dataset_hash = hashlib.sha1("|".join(str(path) for path in self.dataset_dirs).encode("utf-8")).hexdigest()
        stats = {
            "split": split or self.split,
            "sample_ratio": sample_ratio,
            "sample_count": sample_count,
            "counting_method": "single_domain_group_presence",
            "repo_id": self.data_config.repo_id,
            "dataset_config_path": "",
            "dataset_config_sha1": dataset_hash,
            "dataset_dirs": [str(path) for path in self.dataset_dirs],
            "single_arm_action_rep_dim": self.data_config.single_arm_action_rep_dim,
            "arm_joints_dim": FTP1_SINGLE_ARM_JOINT_DIM,
            "reserved_action_dim": self.data_config.reserved_action_dim,
            "group_names": list(group_slices.keys()),
            "group_present_count": group_present_count,
            "group_frequency": group_frequency,
            "domain_statistics": {
                self.domain_name: {
                    "sample_count": sample_count,
                    "group_present_count": group_present_count,
                    "group_frequency": group_frequency,
                }
            },
        }
        dump_json_with_inline_lists(stats, self.default_action_group_frequency_stats_path, indent=2)
        return stats

    @property
    def default_action_group_frequency_stats_path(self) -> str:
        """action group 统计文件的默认保存路径。"""
        return get_action_group_stats_path(self.assets_dir, split=self.split)

    def generate_tactile_input_config(self, save_path: str | None = None) -> str:
        """生成 tactile_input_config.json。

        这个文件告诉 FTP1 触觉 tokenizer 每个触觉输入分支的：
        - shape：例如 [9, 1, 224, 224, 3]；
        - function_areas：例如 [0] 或 [1]；
        - sensor：传感器名，daimon；
        - type：当前是 image，表示 defm 以图像形式输入。

        这里不读取真实样本，避免在 norm 统计结束后为了拿 shape 额外触发视频解码。
        Daimon 当前触觉输入结构固定为左右两路 defm，每路 shape 为
        [tactile_history_frames, 1, image_size, image_size, 3]。
        """
        tactile_shape = [self.tactile_history_frames, 1, self.image_size, self.image_size, 3]
        config = {
            self.domain_name: {
                "left_left_defm": {
                    "shape": tactile_shape,
                    "function_areas": [0],
                    "sensor": self.tactile_sensor_name,
                    "type": "image",
                },
                "left_right_defm": {
                    "shape": tactile_shape,
                    "function_areas": [1],
                    "sensor": self.tactile_sensor_name,
                    "type": "image",
                },
            }
        }
        if save_path is None:
            save_path = self.default_tactile_input_config_path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        dump_json_with_inline_lists(config, save_path, indent=4)
        return save_path

    def _sample_without_norm(self) -> dict:
        """临时跳过归一化取一个样本，然后恢复原来的 skip_normalization 状态。"""
        prev_skip = self.skip_normalization
        self.skip_normalization = True
        try:
            return self[0]
        finally:
            self.skip_normalization = prev_skip

    @property
    def default_tactile_input_config_path(self) -> str:
        """触觉输入配置文件的默认保存路径。"""
        return str(Path(self.assets_dir) / "tactile_input_config.json")
