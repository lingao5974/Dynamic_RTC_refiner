#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ftp1-policy")

import cv2
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (
    _REPO_ROOT,
    _REPO_ROOT / "src",
    _REPO_ROOT / "packages" / "openpi-client" / "src",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from openpi_client.websocket_client_policy import WebsocketClientPolicy
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset

ROBOT_COLUMNS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper")
FTP1_SINGLE_ARM_JOINT_DIM = 7
FTP1_GRIPPER_HAND_SLOT_INDEX = 28


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = str(row.get(key, "")).strip()
    if not value:
        return default
    return float(value)


def _to_int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = str(row.get(key, "")).strip()
    if not value:
        return default
    return int(float(value))


def _resolve_episode(data_dir: pathlib.Path, episode: str | None) -> pathlib.Path:
    if (data_dir / "robot.csv").exists():
        return data_dir
    if episode:
        episode_path = pathlib.Path(episode)
        return episode_path if episode_path.is_absolute() else data_dir / episode
    episodes = sorted(path for path in data_dir.iterdir() if path.is_dir() and path.name.startswith("episode_"))
    if not episodes:
        raise FileNotFoundError(f"No episode_* folders found under {data_dir}")
    return episodes[0]


def _find_frame_index(num_30hz_frames: int, horizon: int, requested: int | None) -> int:
    if requested is not None:
        if requested < 0 or requested >= num_30hz_frames:
            raise ValueError(f"frame/sample index out of range: {requested}, num_30hz_frames={num_30hz_frames}")
        return requested
    if num_30hz_frames <= 0:
        raise RuntimeError("No 30Hz frames available.")
    return 0


def _sync_row_for_90hz_index(sync_by_sample: dict[int, dict[str, str]], index_90hz: int) -> dict[str, str]:
    if index_90hz not in sync_by_sample:
        raise KeyError(f"90Hz sample_index={index_90hz} not found in sync_index.csv")
    return sync_by_sample[index_90hz]


def _camera_frame_from_sync(sync_by_sample: dict[int, dict[str, str]], index_90hz: int, key: str) -> int:
    """Find the camera frame id aligned to a 90Hz row, matching training jsonl metadata."""
    for idx in range(index_90hz, -1, -1):
        row = sync_by_sample.get(idx)
        if row is None:
            continue
        value = str(row.get(key, "")).strip()
        if value:
            return int(float(value))
    raise RuntimeError(f"Could not find non-empty {key} at or before 90Hz sample_index={index_90hz}")


def _video_frame_count(path: pathlib.Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        raise RuntimeError(f"Video has no readable frames: {path}")
    return count


def _read_video_frame(path: pathlib.Path, frame_idx: int, image_size: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {path}")
    frame_bgr = cv2.resize(frame_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _read_video_window(path: pathlib.Path, current_frame_idx: int, history: int, image_size: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.arange(current_frame_idx - history + 1, current_frame_idx + 1, dtype=np.int64)
    indices = np.clip(indices, 0, max(0, frame_count - 1))
    frames = []
    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame_bgr = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Could not read frame {frame_idx} from {path}")
        frame_bgr = cv2.resize(frame_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(frames, dtype=np.uint8)


def _robot_values(row: dict[str, str]) -> np.ndarray:
    return np.asarray([_to_float(row, key) for key in ROBOT_COLUMNS], dtype=np.float32)


def _layout_indices(single_arm_action_rep_dim: int, arm_side: str) -> tuple[list[int], int]:
    if arm_side == "right":
        arm_start = 0
    elif arm_side == "left":
        arm_start = single_arm_action_rep_dim
    else:
        raise ValueError(f"arm_side must be 'left' or 'right', got {arm_side!r}")
    arm_joint_start = arm_start + 9
    hand_start = arm_joint_start + FTP1_SINGLE_ARM_JOINT_DIM
    hand_end = arm_start + single_arm_action_rep_dim
    hand_dim = hand_end - hand_start
    if hand_dim <= 0:
        raise ValueError(f"single_arm_action_rep_dim={single_arm_action_rep_dim} leaves no hand/gripper slots")
    joint_indices = list(range(arm_joint_start, arm_joint_start + 6))
    gripper_index = hand_start + min(FTP1_GRIPPER_HAND_SLOT_INDEX, hand_dim - 1)
    return joint_indices, gripper_index


def _infer_layout_from_action_dim(action_dim: int) -> tuple[int, int]:
    """Infer the common FTP1 arm/reserved layout from action_dim."""
    known_layouts = {
        120: (48, 15),
        95: (37, 12),
    }
    if action_dim in known_layouts:
        return known_layouts[action_dim]

    remainder = action_dim - 9
    if remainder > 0:
        for reserved_action_dim in range(0, min(64, remainder) + 1):
            arm_total = remainder - reserved_action_dim
            if arm_total > 0 and arm_total % 2 == 0:
                single_arm_action_rep_dim = arm_total // 2
                if single_arm_action_rep_dim >= 16:
                    return single_arm_action_rep_dim, reserved_action_dim
    raise ValueError(f"Cannot infer FTP1 layout from action_dim={action_dim}")


def _map_raw_state(
    raw_state: np.ndarray,
    action_dim: int,
    single_arm_action_rep_dim: int,
    arm_side: str,
) -> np.ndarray:
    joint_indices, gripper_index = _layout_indices(single_arm_action_rep_dim, arm_side)
    state = np.zeros((1, action_dim), dtype=np.float32)
    state[0, joint_indices] = raw_state[:6]
    state[0, gripper_index] = raw_state[6]
    return state


def _make_action_mask(
    action_horizon: int,
    action_dim: int,
    single_arm_action_rep_dim: int,
    arm_side: str,
) -> np.ndarray:
    joint_indices, gripper_index = _layout_indices(single_arm_action_rep_dim, arm_side)
    mask = np.zeros((1, action_horizon, action_dim), dtype=np.float32)
    mask[:, :, joint_indices] = 1.0
    mask[:, :, gripper_index] = 1.0
    return mask


def _effective_action_indices(single_arm_action_rep_dim: int, arm_side: str) -> list[int]:
    joint_indices, gripper_index = _layout_indices(single_arm_action_rep_dim, arm_side)
    return [*joint_indices, gripper_index]


def _extract_pred_as_absolute(
    pred_actions: np.ndarray,
    current_raw_state: np.ndarray,
    single_arm_action_rep_dim: int,
    arm_side: str,
    action_joint_rep: str,
) -> np.ndarray:
    joint_indices, gripper_index = _layout_indices(single_arm_action_rep_dim, arm_side)
    pred = np.zeros((pred_actions.shape[0], 7), dtype=np.float32)
    if action_joint_rep == "abs":
        pred[:, :6] = pred_actions[:, joint_indices]
        pred[:, 6] = pred_actions[:, gripper_index]
    elif action_joint_rep == "relative":
        pred[:, :6] = pred_actions[:, joint_indices] + current_raw_state[:6]
        pred[:, 6] = pred_actions[:, gripper_index] + current_raw_state[6]
    elif action_joint_rep == "mix":
        # Training default: arm joints are deltas, gripper is absolute.
        pred[:, :6] = pred_actions[:, joint_indices] + current_raw_state[:6]
        pred[:, 6] = pred_actions[:, gripper_index]
    else:
        raise ValueError(f"Unsupported action_joint_rep={action_joint_rep!r}")
    return pred


def _plot(
    raw_future: np.ndarray,
    pred_abs: np.ndarray,
    output: pathlib.Path,
    title: str,
    *,
    chunk_starts: list[int] | None = None,
) -> None:
    horizon = min(len(raw_future), len(pred_abs))
    raw_future = raw_future[:horizon]
    pred_abs = pred_abs[:horizon]
    t = np.arange(horizon)

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    axes_flat = axes.ravel()
    for i, name in enumerate(ROBOT_COLUMNS):
        ax = axes_flat[i]
        ax.plot(t, raw_future[:, i], label="raw", linewidth=1.6)
        ax.plot(t, pred_abs[:, i], label="pred", linewidth=1.3)
        if chunk_starts:
            for start in chunk_starts:
                ax.axvline(start, color="0.75", linewidth=0.6, alpha=0.5)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
    axes_flat[-1].axis("off")
    axes_flat[0].legend(loc="best")
    fig.suptitle(title)
    fig.supxlabel("future step")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _build_raw_daimon_observation(
    *,
    episode_dir: pathlib.Path,
    sync_by_sample: dict[int, dict[str, str]],
    robot_rows: list[dict[str, str]],
    frame_index_30hz: int,
    current_subframe: int,
    action_horizon: int,
    action_dim: int,
    single_arm_action_rep_dim: int,
    arm_side: str,
    image_size: int,
    tactile_history_frames: int,
    tactile_index_mode: str,
    tactile_sensor_name: str,
    prompt: str,
) -> tuple[dict, np.ndarray, np.ndarray]:
    index_90hz = frame_index_30hz * 3 + current_subframe
    index_90hz = min(index_90hz, len(robot_rows) - 1)
    sync_row = _sync_row_for_90hz_index(sync_by_sample, index_90hz)
    current_raw = _robot_values(robot_rows[index_90hz])
    raw_future = np.stack(
        [
            _robot_values(robot_rows[min((frame_index_30hz + i) * 3 + current_subframe, len(robot_rows) - 1)])
            for i in range(action_horizon)
        ],
        axis=0,
    )

    state = _map_raw_state(current_raw, action_dim, single_arm_action_rep_dim, arm_side)
    action_mask = _make_action_mask(action_horizon, action_dim, single_arm_action_rep_dim, arm_side)

    images = {
        "camera_front_rgb_0": _read_video_frame(
            episode_dir / "videos" / "camera_f.mp4",
            _camera_frame_from_sync(sync_by_sample, index_90hz, "camera_f_video_frame"),
            image_size,
        ),
        "camera_left_rgb_0": _read_video_frame(
            episode_dir / "videos" / "camera_l.mp4",
            _camera_frame_from_sync(sync_by_sample, index_90hz, "camera_l_video_frame"),
            image_size,
        ),
    }
    if tactile_index_mode == "direct":
        # Matches the LeRobot training jsonl frame_indices: frame k uses [3k, 3k+1, 3k+2].
        left_fid = index_90hz
        right_fid = index_90hz
    elif tactile_index_mode == "sync":
        # Raw sync_index fids are 1-based in many recordings.
        left_fid = max(0, _to_int(sync_row, "sensor_left_fid") - 1)
        right_fid = max(0, _to_int(sync_row, "sensor_right_fid") - 1)
    else:
        raise ValueError(f"Unsupported tactile_index_mode={tactile_index_mode!r}")
    tactiles = {
        "left_left_defm": _read_video_window(
            episode_dir / "tactile_videos" / "sensor_left" / "defm.mp4",
            left_fid,
            tactile_history_frames,
            image_size,
        )[:, None, ...],
        "left_right_defm": _read_video_window(
            episode_dir / "tactile_videos" / "sensor_right" / "defm.mp4",
            right_fid,
            tactile_history_frames,
            image_size,
        )[:, None, ...],
    }
    obs = {
        "images": images,
        "state": state,
        "prompt": prompt if prompt.endswith(".") else prompt + ".",
        "tactiles": tactiles,
        "tactile_function_areas": {
            "left_left_defm": [0],
            "left_right_defm": [1],
        },
        "tactile_sensors": {
            "left_left_defm": tactile_sensor_name,
            "left_right_defm": tactile_sensor_name,
        },
        "action_mask": action_mask,
    }
    return obs, current_raw, raw_future


def _make_lerobot_dataset_config(
    *,
    data_dir: pathlib.Path,
    data_dirs: list[str],
    repo_id: str,
    assets_base_dir: pathlib.Path,
    image_size: int,
    tactile_history_frames: int,
    tactile_modality: str,
    tactile_sensor_name: str,
    current_subframe: int,
    single_arm_action_rep_dim: int,
    reserved_action_dim: int,
    action_joint_rep: str,
    val_ratio: float,
    seed: int,
    daimon_video_backend: str,
    lerobot_video_tolerance_s: float,
    lerobot_video_backend: str,
) -> SimpleNamespace:
    primary_data_dir = data_dirs[0] if data_dirs else str(data_dir)
    return SimpleNamespace(
        repo_id=repo_id,
        assets_dirs=assets_base_dir / "ftp1",
        data_dir=primary_data_dir,
        lerobot_data_dir=primary_data_dir,
        data_dirs=data_dirs,
        image_size=image_size,
        tactile_history_frames=tactile_history_frames,
        tactile_modality=tactile_modality,
        tactile_sensor_name=tactile_sensor_name,
        current_subframe=current_subframe,
        prompt="",
        single_arm_action_rep_dim=single_arm_action_rep_dim,
        reserved_action_dim=reserved_action_dim,
        action_joint_rep=action_joint_rep,
        use_val_dataset=True,
        val_ratio=val_ratio,
        seed=seed,
        max_episode_cache_size=1,
        daimon_video_backend=daimon_video_backend,
        lerobot_video_tolerance_s=lerobot_video_tolerance_s,
        lerobot_video_backend=lerobot_video_backend,
    )


def _find_lerobot_episode_index(dataset: DaimonLeRobotDataset, episode: str | None) -> int:
    if not episode:
        return 0
    episode_path = pathlib.Path(episode)
    episode_key = episode_path.stem if episode_path.suffix else episode_path.name
    for i, info in enumerate(dataset.episode_infos):
        if info.path.stem == episode_key or info.path.name == episode_path.name or str(info.path) == episode:
            return i
    available = ", ".join(info.path.stem for info in dataset.episode_infos[:10])
    raise ValueError(f"LeRobot episode {episode!r} not found in split. First available episodes: {available}")


def _ensure_state_time_dim(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.ndim == 1:
        return state[None, :]
    return state


def _ensure_action_mask_batch_dim(action_mask: np.ndarray) -> np.ndarray:
    action_mask = np.asarray(action_mask, dtype=np.float32)
    if action_mask.ndim == 2:
        return action_mask[None, :, :]
    return action_mask


def _build_lerobot_daimon_observation(
    *,
    dataset: DaimonLeRobotDataset,
    episode_idx: int,
    frame_index_30hz: int,
    action_horizon: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    info = dataset.episode_infos[episode_idx]
    if frame_index_30hz < 0 or frame_index_30hz >= info.length_30hz:
        raise ValueError(
            f"frame/sample index out of range: {frame_index_30hz}, episode_len={info.length_30hz}, "
            f"episode={info.path}"
        )
    global_idx = int(dataset.episode_starts[episode_idx] + frame_index_30hz)
    sample = dataset[global_idx]
    episode = dataset._load_episode(episode_idx)  # noqa: SLF001

    action_indices = np.arange(frame_index_30hz, frame_index_30hz + action_horizon, dtype=np.int64)
    action_indices = np.clip(action_indices, 0, info.length_30hz - 1)
    current_raw = dataset._raw_state_at(episode, frame_index_30hz)  # noqa: SLF001
    raw_future = np.stack([dataset._raw_action_at(episode, int(i)) for i in action_indices], axis=0)  # noqa: SLF001

    obs = {
        "images": sample["image"],
        "state": _ensure_state_time_dim(sample["state"]),
        "prompt": sample["prompt"],
        "tactiles": sample["tactile"],
        "tactile_function_areas": {
            key: np.asarray(value, dtype=np.int64).tolist()
            for key, value in sample["tactile_function_area"].items()
        },
        "tactile_sensors": dict(sample["tactile_sensor"]),
        "action_mask": _ensure_action_mask_batch_dim(sample["action_mask"]),
    }
    return obs, current_raw, raw_future


def _print_prompt_debug(obs: dict, *, source: str, frame_index_30hz: int) -> None:
    prompt = str(obs.get("prompt", ""))
    print(
        f"prompt[{source} frame30={frame_index_30hz}] len={len(prompt)} text={prompt!r}",
        flush=True,
    )


def _print_metrics(raw: np.ndarray, pred: np.ndarray) -> None:
    valid = np.isfinite(pred).all(axis=1)
    if not np.any(valid):
        print("metrics: no finite prediction points")
        return
    err = pred[valid] - raw[valid]
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))
    print("metrics:")
    for name, mae_i, rmse_i in zip(ROBOT_COLUMNS, mae, rmse, strict=True):
        print(f"  {name}: mae={mae_i:.6f}, rmse={rmse_i:.6f}")


def _print_horizon_metrics(chunks: list[tuple[int, np.ndarray, np.ndarray]]) -> None:
    """Print prediction error grouped by relative action-horizon step."""
    if not chunks:
        print("horizon_metrics: no chunks")
        return

    max_horizon = max(min(len(raw), len(pred)) for _, raw, pred in chunks)
    print("horizon_metrics: per relative future step")
    print("  h  count  rmse_total  mae_total  rmse_joints  mae_joints  rmse_gripper  mae_gripper")
    for h in range(max_horizon):
        raw_items = []
        pred_items = []
        for _, raw, pred in chunks:
            if h >= len(raw) or h >= len(pred):
                continue
            if not np.isfinite(pred[h]).all():
                continue
            raw_items.append(raw[h])
            pred_items.append(pred[h])
        if not raw_items:
            continue
        raw_arr = np.asarray(raw_items, dtype=np.float32)
        pred_arr = np.asarray(pred_items, dtype=np.float32)
        err = pred_arr - raw_arr
        rmse_dim = np.sqrt(np.mean(err * err, axis=0))
        mae_dim = np.mean(np.abs(err), axis=0)
        rmse_total = float(np.sqrt(np.mean(err * err)))
        mae_total = float(np.mean(np.abs(err)))
        rmse_joints = float(np.sqrt(np.mean(err[:, :6] * err[:, :6])))
        mae_joints = float(np.mean(np.abs(err[:, :6])))
        rmse_gripper = float(rmse_dim[6])
        mae_gripper = float(mae_dim[6])
        print(
            f"  {h:2d}  {len(raw_items):5d}  {rmse_total:.6f}  {mae_total:.6f}  "
            f"{rmse_joints:.6f}  {mae_joints:.6f}  {rmse_gripper:.6f}  {mae_gripper:.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser("Send raw Daimon episode samples to an openpi-client server and plot action curves.")
    parser.add_argument(
        "--input_mode",
        choices=["raw", "lerobot"],
        default="raw",
        help="raw reads the original episode folder; lerobot reuses DaimonLeRobotDataset, matching training samples.",
    )
    parser.add_argument("--data_dir", default="/home/iflytek/work/tactile_lerobot/data")
    parser.add_argument("--data_dirs", nargs="*", default=None, help="Optional multiple LeRobot dataset roots.")
    parser.add_argument(
        "--episode",
        default=None,
        help="Raw mode: episode folder name/path. LeRobot mode: episode jsonl stem/path, e.g. episode_000000.",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=None,
        help="30Hz camera frame index. If set, only infer this one chunk. If omitted, infer chunks from frame 0, 31, 62, ...",
    )
    parser.add_argument("--chunk_stride", type=int, default=30, help="Stride between rollout chunk starts.")
    parser.add_argument("--max_chunks", type=int, default=0, help="Debug limit. 0 means no limit.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repo_id", default="daimon_banana")
    parser.add_argument("--assets_base_dir", default="/home/iflytek/work/tactile_lerobot/assets")
    parser.add_argument("--prompt", default="tactile_robot_episode")
    parser.add_argument("--print_prompt", action="store_true", help="Print the prompt sent to the policy server.")
    parser.add_argument(
        "--print_horizon_metrics",
        action="store_true",
        help="Print RMSE/MAE grouped by relative action-horizon step.",
    )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--tactile_history_frames", type=int, default=9)
    parser.add_argument("--tactile_modality", default="defm")
    parser.add_argument(
        "--current_subframe",
        type=int,
        default=0,
        help="Which 90Hz subframe to use for each 30Hz camera frame. Training default is 1.",
    )
    parser.add_argument(
        "--tactile_index_mode",
        choices=["direct", "sync"],
        default="direct",
        help="direct matches LeRobot training frame_indices; sync uses raw sync_index sensor_*_fid.",
    )
    parser.add_argument("--tactile_sensor_name", default="daimon")
    parser.add_argument(
        "--action_joint_rep",
        choices=["mix", "abs", "relative"],
        default="mix",
        help="Must match training. mix means joints are delta and gripper is absolute.",
    )
    parser.add_argument(
        "--arm_side",
        choices=["left", "right"],
        default="left",
        help="Use left for checkpoints trained after the Daimon left-arm layout fix. Use right for older checkpoints.",
    )
    parser.add_argument(
        "--single_arm_action_rep_dim",
        type=int,
        default=None,
        help="Override arm layout. Default: infer from server action_dim.",
    )
    parser.add_argument(
        "--reserved_action_dim",
        type=int,
        default=None,
        help="Override reserved layout. Default: infer from server action_dim.",
    )
    parser.add_argument("--action_horizon", type=int, default=30)
    parser.add_argument("--val_ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--daimon_video_backend",
        choices=["episode_cache", "lerobot"],
        default="episode_cache",
        help="Only used by --input_mode lerobot. Use lerobot for faster selected-frame video decoding.",
    )
    parser.add_argument(
        "--lerobot_video_tolerance_s",
        type=float,
        default=0.02,
        help="Timestamp tolerance for LeRobot video decoding.",
    )
    parser.add_argument(
        "--lerobot_video_backend",
        default="",
        help="LeRobot video backend, e.g. pyav. Empty lets LeRobot choose its default.",
    )
    parser.add_argument("--output", default="daimon_raw_client_inference.png")
    args = parser.parse_args()

    if args.input_mode == "lerobot" and args.daimon_video_backend == "lerobot" and not args.lerobot_video_backend:
        args.lerobot_video_backend = "pyav"

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    server_metadata = client.get_server_metadata()
    print("server_metadata:", server_metadata)

    action_horizon = int(server_metadata.get("action_horizon") or args.action_horizon)
    action_dim = int(server_metadata.get("action_dim") or server_metadata.get("state_dim") or 0)
    if action_dim <= 0:
        if args.single_arm_action_rep_dim is None or args.reserved_action_dim is None:
            raise ValueError(
                "Server metadata did not provide action_dim/state_dim. "
                "Please pass --single_arm_action_rep_dim and --reserved_action_dim."
            )
        action_dim = 2 * args.single_arm_action_rep_dim + 9 + args.reserved_action_dim

    inferred_single_arm_dim, inferred_reserved_dim = _infer_layout_from_action_dim(action_dim)
    single_arm_action_rep_dim = args.single_arm_action_rep_dim or inferred_single_arm_dim
    reserved_action_dim = args.reserved_action_dim or inferred_reserved_dim
    expected_action_dim = 2 * single_arm_action_rep_dim + 9 + reserved_action_dim
    if expected_action_dim != action_dim:
        raise ValueError(
            "Layout mismatch: "
            f"2*{single_arm_action_rep_dim}+9+{reserved_action_dim}={expected_action_dim}, "
            f"but server action_dim={action_dim}"
        )

    data_dir = pathlib.Path(args.data_dir).expanduser()
    output = pathlib.Path(args.output).expanduser()

    if args.input_mode == "lerobot":
        data_dirs = [str(pathlib.Path(path).expanduser()) for path in (args.data_dirs or [])]
        dataset_cfg = _make_lerobot_dataset_config(
            data_dir=data_dir,
            data_dirs=data_dirs,
            repo_id=args.repo_id,
            assets_base_dir=pathlib.Path(args.assets_base_dir).expanduser(),
            image_size=args.image_size,
            tactile_history_frames=args.tactile_history_frames,
            tactile_modality=args.tactile_modality,
            tactile_sensor_name=args.tactile_sensor_name,
            current_subframe=args.current_subframe,
            single_arm_action_rep_dim=single_arm_action_rep_dim,
            reserved_action_dim=reserved_action_dim,
            action_joint_rep=args.action_joint_rep,
            val_ratio=args.val_ratio,
            seed=args.seed,
            daimon_video_backend=args.daimon_video_backend,
            lerobot_video_tolerance_s=args.lerobot_video_tolerance_s,
            lerobot_video_backend=args.lerobot_video_backend,
        )
        dataset = DaimonLeRobotDataset(dataset_cfg, action_horizon=action_horizon, split="train")
        dataset.set_skip_normalization(True)
        episode_idx = _find_lerobot_episode_index(dataset, args.episode)
        episode_info = dataset.episode_infos[episode_idx]
        num_30hz_frames = episode_info.length_30hz

        if args.sample_index is not None:
            frame_index = _find_frame_index(num_30hz_frames, action_horizon, args.sample_index)
            obs, current_raw, raw_future = _build_lerobot_daimon_observation(
                dataset=dataset,
                episode_idx=episode_idx,
                frame_index_30hz=frame_index,
                action_horizon=action_horizon,
            )
            if args.print_prompt:
                _print_prompt_debug(obs, source="lerobot", frame_index_30hz=frame_index)
            result = client.infer(obs)
            pred_actions = np.asarray(result.get("actions", result.get("action")), dtype=np.float32)
            if pred_actions.ndim == 3:
                pred_actions = pred_actions[0]
            pred_abs = _extract_pred_as_absolute(
                pred_actions,
                current_raw,
                single_arm_action_rep_dim,
                args.arm_side,
                args.action_joint_rep,
            )
            title = f"{episode_info.path.stem} frame30={frame_index} input=lerobot"
            _plot(raw_future, pred_abs, output, title)
            _print_metrics(raw_future, pred_abs)
            if args.print_horizon_metrics:
                _print_horizon_metrics([(frame_index, raw_future, pred_abs)])
            chunk_starts = [frame_index]
        else:
            if args.chunk_stride <= 0:
                raise ValueError(f"--chunk_stride must be > 0, got {args.chunk_stride}")
            chunk_starts = list(range(0, num_30hz_frames, args.chunk_stride))
            if args.max_chunks > 0:
                chunk_starts = chunk_starts[: args.max_chunks]

            episode = dataset._load_episode(episode_idx)  # noqa: SLF001
            raw_full = episode["robot_actions"][:num_30hz_frames].astype(np.float32)
            pred_full = np.full_like(raw_full, np.nan, dtype=np.float32)
            used_chunk_starts = []
            horizon_metric_chunks = []
            for chunk_i, frame_index in enumerate(chunk_starts):
                print(f"infer chunk {chunk_i + 1}/{len(chunk_starts)} frame30={frame_index}", flush=True)
                obs, current_raw, _ = _build_lerobot_daimon_observation(
                    dataset=dataset,
                    episode_idx=episode_idx,
                    frame_index_30hz=frame_index,
                    action_horizon=action_horizon,
                )
                if args.print_prompt and chunk_i == 0:
                    _print_prompt_debug(obs, source="lerobot", frame_index_30hz=frame_index)
                result = client.infer(obs)
                pred_actions = np.asarray(result.get("actions", result.get("action")), dtype=np.float32)
                if pred_actions.ndim == 3:
                    pred_actions = pred_actions[0]
                pred_abs = _extract_pred_as_absolute(
                    pred_actions,
                    current_raw,
                    single_arm_action_rep_dim,
                    args.arm_side,
                    args.action_joint_rep,
                )
                write_len = min(action_horizon, num_30hz_frames - frame_index, len(pred_abs))
                pred_full[frame_index : frame_index + write_len] = pred_abs[:write_len]
                used_chunk_starts.append(frame_index)
                raw_chunk = raw_full[frame_index : frame_index + write_len]
                horizon_metric_chunks.append((frame_index, raw_chunk, pred_abs[:write_len]))

            title = f"{episode_info.path.stem} rollout stride={args.chunk_stride} horizon={action_horizon} input=lerobot"
            _plot(raw_full, pred_full, output, title, chunk_starts=used_chunk_starts)
            _print_metrics(raw_full, pred_full)
            if args.print_horizon_metrics:
                _print_horizon_metrics(horizon_metric_chunks)
            chunk_starts = used_chunk_starts

        episode_label = str(episode_info.path)
    else:
        episode_dir = _resolve_episode(data_dir, args.episode)
        robot_rows = _read_csv(episode_dir / "robot.csv")
        sync_rows = _read_csv(episode_dir / "sync_index.csv")
        camera_f_len = _video_frame_count(episode_dir / "videos" / "camera_f.mp4")
        camera_l_len = _video_frame_count(episode_dir / "videos" / "camera_l.mp4")
        num_30hz_frames = min(camera_f_len, camera_l_len, max(0, (len(robot_rows) - args.current_subframe + 2) // 3))
        sync_by_sample = {_to_int(row, "sample_index"): row for row in sync_rows}

        if args.sample_index is not None:
            frame_index = _find_frame_index(num_30hz_frames, action_horizon, args.sample_index)
            obs, current_raw, raw_future = _build_raw_daimon_observation(
                episode_dir=episode_dir,
                sync_by_sample=sync_by_sample,
                robot_rows=robot_rows,
                frame_index_30hz=frame_index,
                current_subframe=args.current_subframe,
                action_horizon=action_horizon,
                action_dim=action_dim,
                single_arm_action_rep_dim=single_arm_action_rep_dim,
                arm_side=args.arm_side,
                image_size=args.image_size,
                tactile_history_frames=args.tactile_history_frames,
                tactile_index_mode=args.tactile_index_mode,
                tactile_sensor_name=args.tactile_sensor_name,
                prompt=args.prompt,
            )
            if args.print_prompt:
                _print_prompt_debug(obs, source="raw", frame_index_30hz=frame_index)
            result = client.infer(obs)
            pred_actions = np.asarray(result.get("actions", result.get("action")), dtype=np.float32)
            if pred_actions.ndim == 3:
                pred_actions = pred_actions[0]
            pred_abs = _extract_pred_as_absolute(
                pred_actions,
                current_raw,
                single_arm_action_rep_dim,
                args.arm_side,
                args.action_joint_rep,
            )
            title = f"{episode_dir.name} frame30={frame_index} input=raw"
            _plot(raw_future, pred_abs, output, title)
            _print_metrics(raw_future, pred_abs)
            if args.print_horizon_metrics:
                _print_horizon_metrics([(frame_index, raw_future, pred_abs)])
            chunk_starts = [frame_index]
        else:
            if args.chunk_stride <= 0:
                raise ValueError(f"--chunk_stride must be > 0, got {args.chunk_stride}")
            chunk_starts = list(range(0, num_30hz_frames, args.chunk_stride))
            if args.max_chunks > 0:
                chunk_starts = chunk_starts[: args.max_chunks]

            raw_full = np.stack(
                [
                    _robot_values(robot_rows[min(frame_index * 3 + args.current_subframe, len(robot_rows) - 1)])
                    for frame_index in range(num_30hz_frames)
                ],
                axis=0,
            )
            pred_full = np.full_like(raw_full, np.nan, dtype=np.float32)
            used_chunk_starts = []
            horizon_metric_chunks = []
            for chunk_i, frame_index in enumerate(chunk_starts):
                print(f"infer chunk {chunk_i + 1}/{len(chunk_starts)} frame30={frame_index}", flush=True)
                obs, current_raw, _ = _build_raw_daimon_observation(
                    episode_dir=episode_dir,
                    sync_by_sample=sync_by_sample,
                    robot_rows=robot_rows,
                    frame_index_30hz=frame_index,
                    current_subframe=args.current_subframe,
                    action_horizon=action_horizon,
                    action_dim=action_dim,
                    single_arm_action_rep_dim=single_arm_action_rep_dim,
                    arm_side=args.arm_side,
                    image_size=args.image_size,
                    tactile_history_frames=args.tactile_history_frames,
                    tactile_index_mode=args.tactile_index_mode,
                    tactile_sensor_name=args.tactile_sensor_name,
                    prompt=args.prompt,
                )
                if args.print_prompt and chunk_i == 0:
                    _print_prompt_debug(obs, source="raw", frame_index_30hz=frame_index)
                result = client.infer(obs)
                pred_actions = np.asarray(result.get("actions", result.get("action")), dtype=np.float32)
                if pred_actions.ndim == 3:
                    pred_actions = pred_actions[0]
                pred_abs = _extract_pred_as_absolute(
                    pred_actions,
                    current_raw,
                    single_arm_action_rep_dim,
                    args.arm_side,
                    args.action_joint_rep,
                )
                write_len = min(action_horizon, num_30hz_frames - frame_index, len(pred_abs))
                pred_full[frame_index : frame_index + write_len] = pred_abs[:write_len]
                used_chunk_starts.append(frame_index)
                raw_chunk = raw_full[frame_index : frame_index + write_len]
                horizon_metric_chunks.append((frame_index, raw_chunk, pred_abs[:write_len]))

            title = f"{episode_dir.name} rollout stride={args.chunk_stride} horizon={action_horizon} input=raw"
            _plot(raw_full, pred_full, output, title, chunk_starts=used_chunk_starts)
            _print_metrics(raw_full, pred_full)
            if args.print_horizon_metrics:
                _print_horizon_metrics(horizon_metric_chunks)
            chunk_starts = used_chunk_starts

        episode_label = str(episode_dir)

    print(f"episode={episode_label}")
    print(f"chunk_starts={chunk_starts}")
    print(f"num_30hz_frames={num_30hz_frames}, current_subframe={args.current_subframe}")
    print(
        "layout="
        f"action_dim={action_dim}, action_horizon={action_horizon}, "
        f"single_arm_action_rep_dim={single_arm_action_rep_dim}, reserved_action_dim={reserved_action_dim}, "
        f"arm_side={args.arm_side}, action_joint_rep={args.action_joint_rep}, "
        f"input_mode={args.input_mode}, tactile_index_mode={args.tactile_index_mode}"
    )
    print(f"effective_action_indices={_effective_action_indices(single_arm_action_rep_dim, args.arm_side)}")
    print(f"plot={output.resolve()}")


if __name__ == "__main__":
    main()
