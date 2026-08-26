#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Callable
import contextlib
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

from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

from openpi.daimon_action_layout import DAIMON_ARM_JOINT_DIM  # noqa: E402
from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS  # noqa: E402
from openpi.daimon_action_layout import DAIMON_ACTION_DIM  # noqa: E402
from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION  # noqa: E402
from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS  # noqa: E402
from openpi.daimon_action_layout import DAIMON_STATE_DIM  # noqa: E402
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices  # noqa: E402
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset  # noqa: E402

ROBOT_COLUMNS = DAIMON_ACTION_COLUMNS
RAW_ROBOT_FILENAME = "robot_gripper_binary.csv"


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _read_robot_rows(episode_dir: pathlib.Path) -> list[dict[str, str]]:
    path = episode_dir / RAW_ROBOT_FILENAME
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"Raw robot CSV contains no rows: {path}")
    required_columns = list(dict.fromkeys([*DAIMON_STATE_COLUMNS, *DAIMON_ACTION_COLUMNS]))
    missing = [key for key in required_columns if not str(rows[0].get(key, "")).strip()]
    if missing:
        raise ValueError(f"Raw robot CSV is missing required columns {missing}: {path}")
    return rows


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
    if (data_dir / RAW_ROBOT_FILENAME).exists():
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


def _robot_values(row: dict[str, str], columns: tuple[str, ...]) -> np.ndarray:
    missing = [key for key in columns if not str(row.get(key, "")).strip()]
    if missing:
        raise ValueError(f"Raw robot row is missing required values: {missing}")
    return np.asarray([_to_float(row, key) for key in columns], dtype=np.float32)


def _layout_indices(single_arm_action_rep_dim: int, arm_side: str) -> tuple[list[int], list[int]]:
    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(single_arm_action_rep_dim, arm_side)
    return list(joint_indices), list(gripper_indices)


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
        for reserved_action_dim in range(min(64, remainder) + 1):
            arm_total = remainder - reserved_action_dim
            if arm_total > 0 and arm_total % 2 == 0:
                single_arm_action_rep_dim = arm_total // 2
                if single_arm_action_rep_dim >= 16:
                    return single_arm_action_rep_dim, reserved_action_dim
    raise ValueError(f"Cannot infer FTP1 layout from action_dim={action_dim}")


def _resolve_server_contract_value(
    name: str,
    cli_value,
    server_metadata: dict,
    *,
    fallback,
    cast,
):
    """Resolve one inference-contract value and reject a CLI/server mismatch."""
    metadata_value = server_metadata.get(name)
    if metadata_value not in {None, ""}:
        metadata_value = cast(metadata_value)
    else:
        metadata_value = None

    if cli_value is None:
        return metadata_value if metadata_value is not None else cast(fallback)

    cli_value = cast(cli_value)
    if metadata_value is not None and cli_value != metadata_value:
        raise ValueError(
            f"Inference contract mismatch for {name}: "
            f"client requested {cli_value!r}, server reports {metadata_value!r}"
        )
    return cli_value


def _validate_server_action_layout(server_metadata: dict) -> None:
    server_layout_version = server_metadata.get("daimon_action_layout_version")
    if server_layout_version not in {None, "", DAIMON_ACTION_LAYOUT_VERSION}:
        raise ValueError(
            "Daimon action layout mismatch: "
            f"client={DAIMON_ACTION_LAYOUT_VERSION!r}, server={server_layout_version!r}"
        )
    server_action_columns = server_metadata.get("daimon_action_columns")
    if server_action_columns is not None and tuple(server_action_columns) != DAIMON_ACTION_COLUMNS:
        raise ValueError(
            "Daimon action column mismatch: "
            f"client={list(DAIMON_ACTION_COLUMNS)!r}, server={list(server_action_columns)!r}"
        )


def _extract_server_actions(
    result: dict,
    *,
    expected_action_horizon: int,
    expected_action_dim: int,
) -> np.ndarray:
    """Validate and return one server action trajectory as ``(T, D)``."""
    if "actions" in result:
        raw_actions = result["actions"]
    elif "action" in result:
        raw_actions = result["action"]
    else:
        raise KeyError(f"Server response contains neither 'actions' nor 'action': {sorted(result)}")

    actions = np.asarray(raw_actions, dtype=np.float32)
    if actions.ndim == 3:
        if actions.shape[0] != 1:
            raise ValueError(f"Expected a single inference batch, got actions shape {actions.shape}")
        actions = actions[0]
    if actions.ndim != 2:
        raise ValueError(f"Expected server actions with shape (T, D) or (1, T, D), got {actions.shape}")

    expected_shape = (int(expected_action_horizon), int(expected_action_dim))
    if actions.shape != expected_shape:
        raise ValueError(f"Server action shape mismatch: got {actions.shape}, expected {expected_shape}")
    if not np.all(np.isfinite(actions)):
        invalid_count = int(np.size(actions) - np.count_nonzero(np.isfinite(actions)))
        raise ValueError(f"Server actions contain {invalid_count} NaN/Inf value(s)")
    return actions


def _resolve_policy_mode(requested_mode: str, server_metadata: dict) -> str:
    """Resolve whether the connected server is standard VTLA or realtime refinement."""
    policy_name = str(server_metadata.get("policy", "")).strip().lower()
    detected_mode = None
    if policy_name == "ftp1_daimon_realtime_gripper" or server_metadata.get("max_output_steps") is not None:
        detected_mode = "realtime"
    elif policy_name == "ftp1_daimon" or server_metadata.get("action_horizon") is not None:
        detected_mode = "vtla"

    if requested_mode == "auto":
        if detected_mode is None:
            raise ValueError("Cannot infer server mode from metadata; pass --policy_mode vtla or realtime")
        return detected_mode
    if detected_mode is not None and requested_mode != detected_mode:
        raise ValueError(
            f"Policy mode mismatch: client requested {requested_mode!r}, server metadata describes {detected_mode!r}"
        )
    return requested_mode


def _resolve_action_horizons(
    policy_mode: str,
    server_metadata: dict,
    *,
    fallback_nominal_horizon: int,
) -> tuple[int, int, int]:
    """Return nominal 30 Hz horizon, output horizon, and output upsample factor."""
    nominal_horizon = int(
        server_metadata.get("nominal_action_horizon")
        or server_metadata.get("action_horizon")
        or fallback_nominal_horizon
    )
    if nominal_horizon <= 0:
        raise ValueError(f"Invalid nominal action horizon: {nominal_horizon}")

    if policy_mode == "realtime":
        output_horizon = int(server_metadata.get("max_output_steps") or nominal_horizon * 3)
        if output_horizon <= 0 or output_horizon % nominal_horizon != 0:
            raise ValueError(
                "Realtime output horizon must be a positive multiple of nominal_action_horizon: "
                f"output={output_horizon}, nominal={nominal_horizon}"
            )
        upsample_factor = output_horizon // nominal_horizon
    else:
        output_horizon = nominal_horizon
        upsample_factor = 1
    return nominal_horizon, output_horizon, upsample_factor


def _extract_realtime_valid_mask(result: dict, *, expected_output_horizon: int) -> np.ndarray:
    if "valid_mask" not in result:
        raise KeyError("Realtime server response is missing 'valid_mask'")
    valid_mask = np.asarray(result["valid_mask"], dtype=np.bool_)
    if valid_mask.ndim == 2 and valid_mask.shape[0] == 1:
        valid_mask = valid_mask[0]
    if valid_mask.shape != (expected_output_horizon,):
        raise ValueError(
            f"Realtime valid_mask shape mismatch: got {valid_mask.shape}, expected {(expected_output_horizon,)}"
        )
    return valid_mask


def _infer_realtime_chunk(
    client,
    *,
    build_observation: Callable[[int], tuple[dict, np.ndarray, np.ndarray]],
    frame_index_30hz: int,
    num_30hz_frames: int,
    nominal_action_horizon: int,
    output_action_horizon: int,
    action_dim: int,
    on_inference: Callable[[dict, int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay one cached VTLA plan and stitch each 30 Hz correction into its 90 Hz slice."""
    if output_action_horizon % nominal_action_horizon != 0:
        raise ValueError("Realtime output horizon must be divisible by nominal action horizon")
    upsample_factor = output_action_horizon // nominal_action_horizon
    valid_coarse_steps = min(nominal_action_horizon, num_30hz_frames - frame_index_30hz)
    if valid_coarse_steps <= 0:
        raise ValueError(f"No realtime action remains at frame30={frame_index_30hz}")

    stitched_actions = np.full((output_action_horizon, action_dim), np.nan, dtype=np.float32)
    plan_id = None
    chunk_start_raw = None
    for action_index in range(valid_coarse_steps):
        obs, current_raw, _ = build_observation(frame_index_30hz + action_index)
        request = dict(obs)
        request["new_chunk"] = action_index == 0
        request["action_index"] = action_index
        if plan_id is not None:
            request["plan_id"] = plan_id

        result = client.infer(request)
        returned_plan_id = result.get("plan_id")
        if not isinstance(returned_plan_id, str) or not returned_plan_id:
            raise ValueError("Realtime server returned an invalid plan_id")
        if plan_id is None:
            plan_id = returned_plan_id
            chunk_start_raw = np.asarray(current_raw, dtype=np.float32)
        elif returned_plan_id != plan_id:
            raise ValueError("Realtime server changed plan_id within one cached VTLA chunk")

        returned_action_index = result.get("action_index")
        if returned_action_index is not None and int(returned_action_index) != action_index:
            raise ValueError(
                f"Realtime server returned action_index={returned_action_index}, expected {action_index}"
            )
        actions = _extract_server_actions(
            result,
            expected_action_horizon=output_action_horizon,
            expected_action_dim=action_dim,
        )
        valid_mask = _extract_realtime_valid_mask(result, expected_output_horizon=output_action_horizon)
        start = action_index * upsample_factor
        stop = start + upsample_factor
        if not bool(np.all(valid_mask[start:stop])):
            raise ValueError(
                f"Realtime server masked the executable slice [{start}:{stop}] at action_index={action_index}"
            )
        stitched_actions[start:stop] = actions[start:stop]
        if on_inference is not None:
            on_inference(result, action_index, chunk_start_raw)

    if chunk_start_raw is None:
        raise RuntimeError("Realtime rollout did not produce a chunk-start state")
    return stitched_actions, chunk_start_raw


def _map_raw_state(
    raw_state: np.ndarray,
    action_dim: int,
    single_arm_action_rep_dim: int,
    arm_side: str,
) -> np.ndarray:
    joint_indices, gripper_indices = _layout_indices(single_arm_action_rep_dim, arm_side)
    state = np.zeros((1, action_dim), dtype=np.float32)
    state[0, joint_indices] = raw_state[:DAIMON_ARM_JOINT_DIM]
    state[0, gripper_indices[0]] = raw_state[DAIMON_ARM_JOINT_DIM]
    return state


def _make_action_mask(
    action_horizon: int,
    action_dim: int,
    single_arm_action_rep_dim: int,
    arm_side: str,
) -> np.ndarray:
    joint_indices, gripper_indices = _layout_indices(single_arm_action_rep_dim, arm_side)
    mask = np.zeros((1, action_horizon, action_dim), dtype=np.float32)
    mask[:, :, joint_indices] = 1.0
    mask[:, :, gripper_indices] = 1.0
    return mask


def _effective_action_indices(
    single_arm_action_rep_dim: int,
    reserved_action_dim: int,
    arm_side: str,
) -> list[int]:
    _ = reserved_action_dim
    joint_indices, gripper_indices = _layout_indices(single_arm_action_rep_dim, arm_side)
    return [*joint_indices, *gripper_indices]


def _extract_pred_as_absolute(
    pred_actions: np.ndarray,
    current_raw_state: np.ndarray,
    single_arm_action_rep_dim: int,
    arm_side: str,
    action_joint_rep: str,
) -> np.ndarray:
    joint_indices, gripper_indices = _layout_indices(single_arm_action_rep_dim, arm_side)
    pred = np.zeros((pred_actions.shape[0], DAIMON_ACTION_DIM), dtype=np.float32)
    if action_joint_rep == "abs":
        pred[:, :DAIMON_ARM_JOINT_DIM] = pred_actions[:, joint_indices]
        pred[:, DAIMON_ARM_JOINT_DIM] = pred_actions[:, gripper_indices[0]]
    elif action_joint_rep == "relative":
        pred[:, :DAIMON_ARM_JOINT_DIM] = pred_actions[:, joint_indices] + current_raw_state[:DAIMON_ARM_JOINT_DIM]
        pred[:, DAIMON_ARM_JOINT_DIM] = (
            pred_actions[:, gripper_indices[0]] + current_raw_state[DAIMON_ARM_JOINT_DIM]
        )
    elif action_joint_rep == "mix":
        pred[:, :DAIMON_ARM_JOINT_DIM] = pred_actions[:, joint_indices] + current_raw_state[:DAIMON_ARM_JOINT_DIM]
        pred[:, DAIMON_ARM_JOINT_DIM] = pred_actions[:, gripper_indices[0]]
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

    num_columns = 3
    num_rows = int(np.ceil(len(ROBOT_COLUMNS) / num_columns))
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, 3 * num_rows), sharex=True)
    axes_flat = np.asarray(axes).ravel()
    for i, name in enumerate(ROBOT_COLUMNS):
        ax = axes_flat[i]
        ax.plot(t, raw_future[:, i], label="raw", linewidth=1.6)
        ax.plot(t, pred_abs[:, i], label="pred", linewidth=1.3)
        if chunk_starts:
            for start in chunk_starts:
                ax.axvline(start, color="0.75", linewidth=0.6, alpha=0.5)
        ax.set_title(name)
        ax.grid(visible=True, alpha=0.3)
    for ax in axes_flat[len(ROBOT_COLUMNS) :]:
        ax.set_visible(False)
    axes_flat[0].legend(loc="best")
    fig.suptitle(title)
    fig.supxlabel("future step")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_gripper_30hz_90hz(
    nominal_30hz: np.ndarray,
    output: pathlib.Path,
    title: str,
    *,
    corrected_90hz: np.ndarray | None = None,
    ground_truth_90hz: np.ndarray | None = None,
    nominal_valid_mask: np.ndarray | None = None,
    corrected_valid_mask: np.ndarray | None = None,
    action_index: int = 0,
) -> None:
    """Save a standalone gripper plot for one policy request."""
    nominal_30hz = np.asarray(nominal_30hz, dtype=np.float32).reshape(-1)
    if nominal_valid_mask is None:
        nominal_valid_mask = np.ones(len(nominal_30hz), dtype=np.bool_)
    nominal_valid_mask = np.asarray(nominal_valid_mask, dtype=np.bool_).reshape(-1)
    if nominal_valid_mask.shape != nominal_30hz.shape:
        raise ValueError(
            f"nominal gripper valid mask shape mismatch: {nominal_valid_mask.shape} != {nominal_30hz.shape}"
        )

    nominal_plot = nominal_30hz.copy()
    nominal_plot[~nominal_valid_mask] = np.nan
    fig, ax = plt.subplots(figsize=(11, 4.5))
    nominal_time = np.arange(len(nominal_plot), dtype=np.float32) / 30.0
    ax.plot(
        nominal_time,
        nominal_plot,
        marker="o",
        markevery=1,
        markersize=3.5,
        linewidth=1.4,
        label="nominal 30 Hz",
    )

    if ground_truth_90hz is not None:
        ground_truth_90hz = np.asarray(ground_truth_90hz, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(ground_truth_90hz)):
            raise ValueError("ground-truth gripper data contains NaN/Inf")
        ground_truth_time = np.arange(len(ground_truth_90hz), dtype=np.float32) / 90.0
        ax.plot(
            ground_truth_time,
            ground_truth_90hz,
            color="tab:green",
            marker="o",
            markevery=1,
            markersize=2.6,
            linewidth=1.45,
            label="ground truth 90 Hz",
        )

    if corrected_90hz is not None:
        corrected_90hz = np.asarray(corrected_90hz, dtype=np.float32).reshape(-1)
        if corrected_valid_mask is None:
            corrected_valid_mask = np.ones(len(corrected_90hz), dtype=np.bool_)
        corrected_valid_mask = np.asarray(corrected_valid_mask, dtype=np.bool_).reshape(-1)
        if corrected_valid_mask.shape != corrected_90hz.shape:
            raise ValueError(
                "corrected gripper valid mask shape mismatch: "
                f"{corrected_valid_mask.shape} != {corrected_90hz.shape}"
            )
        corrected_plot = corrected_90hz.copy()
        corrected_plot[~corrected_valid_mask] = np.nan
        corrected_time = np.arange(len(corrected_plot), dtype=np.float32) / 90.0
        ax.plot(
            corrected_time,
            corrected_plot,
            marker="o",
            markevery=1,
            markersize=2.6,
            linewidth=1.35,
            label="corrected 90 Hz",
        )

    ax.axvline(action_index / 30.0, color="0.45", linestyle="--", linewidth=0.9, label="action_index")
    ax.set_title(title)
    ax.set_xlabel("time in current chunk (s)")
    ax.set_ylabel("absolute gripper position")
    ax.grid(visible=True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


class _GripperPlotWriter:
    """Write exactly one standalone gripper image for each websocket inference."""

    def __init__(self, output_dir: pathlib.Path, *, action_joint_rep: str, upsample_factor: int):
        self.output_dir = output_dir
        self.action_joint_rep = action_joint_rep
        self.upsample_factor = upsample_factor
        self.counter = 0
        self.saved_count = 0

    def _next_path(self, *, frame_index_30hz: int, action_index: int, policy_mode: str) -> pathlib.Path:
        while True:
            self.counter += 1
            path = self.output_dir / (
                f"inference_{self.counter:06d}_{policy_mode}_frame_{frame_index_30hz:06d}_"
                f"action_{action_index:02d}.png"
            )
            if not path.exists():
                self.saved_count += 1
                return path

    def save_vtla(self, pred_abs: np.ndarray, *, frame_index_30hz: int) -> pathlib.Path:
        path = self._next_path(frame_index_30hz=frame_index_30hz, action_index=0, policy_mode="vtla")
        _plot_gripper_30hz_90hz(
            np.asarray(pred_abs, dtype=np.float32)[:, DAIMON_ARM_JOINT_DIM],
            path,
            f"VTLA gripper frame30={frame_index_30hz}",
        )
        print(f"gripper_plot={path.resolve()}")
        return path

    def save_realtime(
        self,
        result: dict,
        *,
        frame_index_30hz: int,
        action_index: int,
        chunk_start_raw: np.ndarray,
        ground_truth_actions_90hz: np.ndarray | None = None,
    ) -> pathlib.Path:
        required_fields = ("nominal_gripper_positions", "corrected_gripper_positions")
        missing_fields = [name for name in required_fields if name not in result]
        if missing_fields:
            raise KeyError(f"Realtime server response is missing gripper plot fields: {missing_fields}")
        nominal_90hz = np.asarray(result["nominal_gripper_positions"], dtype=np.float32).reshape(-1)
        corrected_90hz = np.asarray(result["corrected_gripper_positions"], dtype=np.float32).reshape(-1)
        valid_mask = _extract_realtime_valid_mask(result, expected_output_horizon=len(corrected_90hz))
        if nominal_90hz.shape != corrected_90hz.shape or len(nominal_90hz) % self.upsample_factor != 0:
            raise ValueError(
                "Realtime gripper metadata shape mismatch: "
                f"nominal={nominal_90hz.shape}, corrected={corrected_90hz.shape}, "
                f"upsample_factor={self.upsample_factor}"
            )
        if not np.all(np.isfinite(nominal_90hz)) or not np.all(np.isfinite(corrected_90hz)):
            raise ValueError("Realtime gripper metadata contains NaN/Inf")

        if self.action_joint_rep == "relative":
            reference = float(np.asarray(chunk_start_raw)[DAIMON_ARM_JOINT_DIM])
            nominal_90hz = nominal_90hz + reference
            corrected_90hz = corrected_90hz + reference
        elif self.action_joint_rep not in {"abs", "mix"}:
            raise ValueError(f"Unsupported action_joint_rep={self.action_joint_rep!r}")

        ground_truth_gripper_90hz = None
        if ground_truth_actions_90hz is not None:
            ground_truth_actions_90hz = np.asarray(ground_truth_actions_90hz, dtype=np.float32)
            if ground_truth_actions_90hz.ndim != 2 or ground_truth_actions_90hz.shape[1] != DAIMON_ACTION_DIM:
                raise ValueError(
                    "ground_truth_actions_90hz must have shape "
                    f"(steps, {DAIMON_ACTION_DIM}), got {ground_truth_actions_90hz.shape}"
                )
            if len(ground_truth_actions_90hz) > len(corrected_90hz):
                raise ValueError(
                    "ground-truth horizon exceeds realtime output horizon: "
                    f"{len(ground_truth_actions_90hz)} > {len(corrected_90hz)}"
                )
            ground_truth_gripper_90hz = ground_truth_actions_90hz[:, DAIMON_ARM_JOINT_DIM]

        nominal_30hz = nominal_90hz[:: self.upsample_factor]
        nominal_valid_mask = valid_mask.reshape(-1, self.upsample_factor).all(axis=1)
        path = self._next_path(
            frame_index_30hz=frame_index_30hz,
            action_index=action_index,
            policy_mode="realtime",
        )
        _plot_gripper_30hz_90hz(
            nominal_30hz,
            path,
            f"Realtime gripper frame30={frame_index_30hz} action_index={action_index}",
            corrected_90hz=corrected_90hz,
            ground_truth_90hz=ground_truth_gripper_90hz,
            nominal_valid_mask=nominal_valid_mask,
            corrected_valid_mask=valid_mask,
            action_index=action_index,
        )
        print(f"gripper_plot={path.resolve()}")
        return path


def _make_realtime_gripper_plot_callback(
    writer: _GripperPlotWriter,
    *,
    frame_index_30hz: int,
    ground_truth_actions_90hz: np.ndarray,
) -> Callable[[dict, int, np.ndarray], None]:
    def save(result: dict, action_index: int, chunk_start_raw: np.ndarray) -> None:
        writer.save_realtime(
            result,
            frame_index_30hz=frame_index_30hz,
            action_index=action_index,
            chunk_start_raw=chunk_start_raw,
            ground_truth_actions_90hz=ground_truth_actions_90hz,
        )

    return save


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
    sync_row = (
        _sync_row_for_90hz_index(sync_by_sample, index_90hz)
        if tactile_index_mode == "sync"
        else {}
    )
    current_raw = _robot_values(robot_rows[index_90hz], DAIMON_STATE_COLUMNS)
    raw_future = np.stack(
        [
            _robot_values(
                robot_rows[min((frame_index_30hz + i) * 3 + current_subframe, len(robot_rows) - 1)],
                DAIMON_ACTION_COLUMNS,
            )
            for i in range(action_horizon)
        ],
        axis=0,
    )

    state = _map_raw_state(current_raw, action_dim, single_arm_action_rep_dim, arm_side)
    action_mask = _make_action_mask(action_horizon, action_dim, single_arm_action_rep_dim, arm_side)

    images = {
        "camera_front_rgb_0": _read_video_frame(
            episode_dir / "videos" / "camera_f.mp4",
            frame_index_30hz
            if tactile_index_mode == "direct"
            else _camera_frame_from_sync(sync_by_sample, index_90hz, "camera_f_video_frame"),
            image_size,
        ),
        "camera_left_rgb_0": _read_video_frame(
            episode_dir / "videos" / "camera_l.mp4",
            frame_index_30hz
            if tactile_index_mode == "direct"
            else _camera_frame_from_sync(sync_by_sample, index_90hz, "camera_l_video_frame"),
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


def _build_raw_realtime_observation(
    *,
    episode_dir: pathlib.Path,
    sync_by_sample: dict[int, dict[str, str]],
    robot_rows: list[dict[str, str]],
    chunk_start_frame_30hz: int,
    action_index: int,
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
    """Build the raw-data restart observation used by realtime training."""
    current_frame_30hz = chunk_start_frame_30hz + action_index
    obs, current_raw, raw_future = _build_raw_daimon_observation(
        episode_dir=episode_dir,
        sync_by_sample=sync_by_sample,
        robot_rows=robot_rows,
        frame_index_30hz=current_frame_30hz,
        current_subframe=current_subframe,
        action_horizon=action_horizon,
        action_dim=action_dim,
        single_arm_action_rep_dim=single_arm_action_rep_dim,
        arm_side=arm_side,
        image_size=image_size,
        tactile_history_frames=tactile_history_frames,
        tactile_index_mode=tactile_index_mode,
        tactile_sensor_name=tactile_sensor_name,
        prompt=prompt,
    )
    if action_index == 0:
        return obs, current_raw, raw_future

    completed_index_90hz = min(
        (chunk_start_frame_30hz + action_index - 1) * 3 + 2,
        len(robot_rows) - 1,
    )
    current_raw = _robot_values(robot_rows[completed_index_90hz], DAIMON_STATE_COLUMNS)
    obs["state"] = _map_raw_state(current_raw, action_dim, single_arm_action_rep_dim, arm_side)
    if tactile_index_mode == "direct":
        left_fid = completed_index_90hz
        right_fid = completed_index_90hz
    elif tactile_index_mode == "sync":
        sync_row = _sync_row_for_90hz_index(sync_by_sample, completed_index_90hz)
        left_fid = max(0, _to_int(sync_row, "sensor_left_fid") - 1)
        right_fid = max(0, _to_int(sync_row, "sensor_right_fid") - 1)
    else:
        raise ValueError(f"Unsupported tactile_index_mode={tactile_index_mode!r}")
    obs["tactiles"] = {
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
    return obs, current_raw, raw_future


def _raw_realtime_future_from_rows(
    robot_rows: list[dict[str, str]],
    *,
    frame_index_30hz: int,
    output_action_horizon: int,
    upsample_factor: int,
) -> np.ndarray:
    start_90hz = frame_index_30hz * upsample_factor
    stop_90hz = min(start_90hz + output_action_horizon, len(robot_rows))
    if stop_90hz <= start_90hz:
        raise ValueError(f"No raw 90Hz target remains at frame30={frame_index_30hz}")
    return np.stack(
        [_robot_values(robot_rows[index_90hz], DAIMON_ACTION_COLUMNS) for index_90hz in range(start_90hz, stop_90hz)],
        axis=0,
    )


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
    prompt: str | None,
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
        prompt=prompt or "",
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
    aliases = {episode_key}
    if episode_key.startswith("episode_"):
        with contextlib.suppress(ValueError):
            aliases.add(f"file-{int(episode_key.removeprefix('episode_')):03d}")
    if episode_key.startswith("file-"):
        with contextlib.suppress(ValueError):
            aliases.add(f"episode_{int(episode_key.removeprefix('file-')):06d}")
    for i, info in enumerate(dataset.episode_infos):
        if info.path.stem in aliases or info.path.name in aliases or str(info.path) == episode:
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
            f"frame/sample index out of range: {frame_index_30hz}, episode_len={info.length_30hz}, episode={info.path}"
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
            key: np.asarray(value, dtype=np.int64).tolist() for key, value in sample["tactile_function_area"].items()
        },
        "tactile_sensors": dict(sample["tactile_sensor"]),
        "action_mask": _ensure_action_mask_batch_dim(sample["action_mask"]),
    }
    return obs, current_raw, raw_future


def _build_lerobot_realtime_observation(
    *,
    dataset: DaimonLeRobotDataset,
    episode_idx: int,
    chunk_start_frame_30hz: int,
    action_index: int,
    action_horizon: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Build the deterministic restart input used by realtime-gripper training."""
    frame_index_30hz = chunk_start_frame_30hz + action_index
    obs, current_raw, raw_future = _build_lerobot_daimon_observation(
        dataset=dataset,
        episode_idx=episode_idx,
        frame_index_30hz=frame_index_30hz,
        action_horizon=action_horizon,
    )
    if action_index == 0:
        return obs, current_raw, raw_future

    episode = dataset._load_episode(episode_idx)  # noqa: SLF001
    completed_frame = chunk_start_frame_30hz + action_index - 1
    completed_state = np.asarray(episode["robot_joint_windows"][completed_frame, -1], dtype=np.float32)
    planner_state, _ = dataset._map_state_to_ftp1_layout(completed_state)  # noqa: SLF001
    left_index = dataset._realtime_tactile_index(  # noqa: SLF001
        episode,
        chunk_start_frame_30hz,
        action_index,
        "left",
    )
    right_index = dataset._realtime_tactile_index(  # noqa: SLF001
        episode,
        chunk_start_frame_30hz,
        action_index,
        "right",
    )
    info = dataset.episode_infos[episode_idx]
    if left_index >= info.left_tactile_len or right_index >= info.right_tactile_len:
        raise ValueError(
            "Realtime tactile restart exceeds the available video: "
            f"left={left_index}/{info.left_tactile_len}, right={right_index}/{info.right_tactile_len}"
        )
    obs["state"] = _ensure_state_time_dim(planner_state)
    obs["tactiles"] = {
        "left_left_defm": dataset._read_tactile_window(  # noqa: SLF001
            episode,
            "left_defm",
            left_index,
            info.left_tactile_len,
        )[:, None, ...],
        "left_right_defm": dataset._read_tactile_window(  # noqa: SLF001
            episode,
            "right_defm",
            right_index,
            info.right_tactile_len,
        )[:, None, ...],
    }
    return obs, completed_state, raw_future


def _lerobot_realtime_raw_future(
    dataset: DaimonLeRobotDataset,
    *,
    episode_idx: int,
    frame_index_30hz: int,
    nominal_action_horizon: int,
    upsample_factor: int,
) -> np.ndarray:
    episode = dataset._load_episode(episode_idx)  # noqa: SLF001
    if "robot_action_windows" not in episode:
        raise RuntimeError("LeRobot dataset was not opened with realtime_gripper_enabled=True")
    info = dataset.episode_infos[episode_idx]
    valid_coarse_steps = min(nominal_action_horizon, info.length_30hz - frame_index_30hz)
    if valid_coarse_steps <= 0:
        raise ValueError(f"No LeRobot 90Hz target remains at frame30={frame_index_30hz}")
    coarse_indices = np.arange(frame_index_30hz, frame_index_30hz + valid_coarse_steps, dtype=np.int64)
    windows = np.asarray(episode["robot_action_windows"][coarse_indices], dtype=np.float32)
    expected_window_shape = (valid_coarse_steps, upsample_factor, DAIMON_ACTION_DIM)
    if windows.shape != expected_window_shape:
        raise ValueError(f"Realtime LeRobot target shape mismatch: got {windows.shape}, expected {expected_window_shape}")
    return windows.reshape(valid_coarse_steps * upsample_factor, DAIMON_ACTION_DIM)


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
    print(
        "  h  count  rmse_total  mae_total  rmse_joints  mae_joints  "
        "rmse_gripper  mae_gripper"
    )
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
        rmse_total = float(np.sqrt(np.mean(err * err)))
        mae_total = float(np.mean(np.abs(err)))
        rmse_joints = float(np.sqrt(np.mean(err[:, :DAIMON_ARM_JOINT_DIM] ** 2)))
        mae_joints = float(np.mean(np.abs(err[:, :DAIMON_ARM_JOINT_DIM])))
        gripper_err = err[:, DAIMON_ARM_JOINT_DIM:DAIMON_STATE_DIM]
        rmse_gripper = float(np.sqrt(np.mean(gripper_err**2)))
        mae_gripper = float(np.mean(np.abs(gripper_err)))
        print(
            f"  {h:2d}  {len(raw_items):5d}  {rmse_total:.6f}  {mae_total:.6f}  "
            f"{rmse_joints:.6f}  {mae_joints:.6f}  {rmse_gripper:.6f}  {mae_gripper:.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        "Send raw Daimon episode samples to an openpi-client server and plot action curves."
    )
    parser.add_argument(
        "--input_mode",
        choices=["raw", "lerobot"],
        default="lerobot",
        help="raw reads the original episode folder; lerobot reuses DaimonLeRobotDataset, matching training samples.",
    )
    parser.add_argument(
        "--policy_mode",
        choices=["auto", "vtla", "realtime"],
        default="auto",
        help="auto reads server metadata; vtla plots 30Hz plans; realtime replays cached plans and plots stitched 90Hz output.",
    )
    parser.add_argument("--data_dir", default="/home/iflytek/work/tactile_lerobot/lerobot_dataset")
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
        help="30Hz camera frame index. If set, only infer this one chunk. If omitted, use --chunk_stride.",
    )
    parser.add_argument("--chunk_stride", type=int, default=30, help="Stride between rollout chunk starts.")
    parser.add_argument("--max_chunks", type=int, default=0, help="Debug limit. 0 means no limit.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repo_id", default="daimon_joint_gripper_relative_no_force_v1")
    parser.add_argument("--assets_base_dir", default="/b3-mix07/sppro/permanent/lingao/ftp1-policy/ftp1-policy/assets")
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional prompt override. LeRobot mode uses the dataset task prompt when omitted.",
    )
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
        default=None,
        help="Which 90Hz subframe to use. Default: server metadata, then 0 for older servers.",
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
        default=None,
        help="Must match training. Default: server metadata, then relative for older servers.",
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
    parser.add_argument(
        "--gripper_output_dir",
        default=None,
        help="Standalone per-request gripper plots. Default: <output_stem>_gripper next to --output.",
    )
    args = parser.parse_args()

    if args.input_mode == "lerobot" and args.daimon_video_backend == "lerobot" and not args.lerobot_video_backend:
        args.lerobot_video_backend = "pyav"

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    server_metadata = client.get_server_metadata()
    print("server_metadata:", server_metadata)

    _validate_server_action_layout(server_metadata)
    policy_mode = _resolve_policy_mode(args.policy_mode, server_metadata)
    args.action_joint_rep = _resolve_server_contract_value(
        "action_joint_rep",
        args.action_joint_rep,
        server_metadata,
        fallback="relative",
        cast=str,
    )
    args.current_subframe = _resolve_server_contract_value(
        "current_subframe",
        args.current_subframe,
        server_metadata,
        fallback=0,
        cast=int,
    )

    action_horizon, output_action_horizon, realtime_upsample_factor = _resolve_action_horizons(
        policy_mode,
        server_metadata,
        fallback_nominal_horizon=args.action_horizon,
    )
    action_dim = int(server_metadata.get("action_dim") or server_metadata.get("state_dim") or 0)
    if action_dim <= 0:
        if args.single_arm_action_rep_dim is None or args.reserved_action_dim is None:
            raise ValueError(
                "Server metadata did not provide action_dim/state_dim. "
                "Please pass --single_arm_action_rep_dim and --reserved_action_dim."
            )
        action_dim = 2 * args.single_arm_action_rep_dim + 9 + args.reserved_action_dim

    inferred_single_arm_dim, inferred_reserved_dim = _infer_layout_from_action_dim(action_dim)
    single_arm_action_rep_dim = _resolve_server_contract_value(
        "single_arm_action_rep_dim",
        args.single_arm_action_rep_dim,
        server_metadata,
        fallback=inferred_single_arm_dim,
        cast=int,
    )
    reserved_action_dim = _resolve_server_contract_value(
        "reserved_action_dim",
        args.reserved_action_dim,
        server_metadata,
        fallback=inferred_reserved_dim,
        cast=int,
    )
    expected_action_dim = 2 * single_arm_action_rep_dim + 9 + reserved_action_dim
    if expected_action_dim != action_dim:
        raise ValueError(
            "Layout mismatch: "
            f"2*{single_arm_action_rep_dim}+9+{reserved_action_dim}={expected_action_dim}, "
            f"but server action_dim={action_dim}"
        )

    data_dir = pathlib.Path(args.data_dir).expanduser()
    output = pathlib.Path(args.output).expanduser()
    gripper_output_dir = (
        pathlib.Path(args.gripper_output_dir).expanduser()
        if args.gripper_output_dir
        else output.parent / f"{output.stem}_gripper"
    )
    gripper_plot_writer = _GripperPlotWriter(
        gripper_output_dir,
        action_joint_rep=args.action_joint_rep,
        upsample_factor=realtime_upsample_factor,
    )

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
            prompt=args.prompt,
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
        dataset = DaimonLeRobotDataset(
            dataset_cfg,
            action_horizon=action_horizon,
            split="train",
            realtime_gripper_enabled=policy_mode == "realtime",
            realtime_upsample_factor=realtime_upsample_factor,
        )
        dataset.set_skip_normalization(True)
        episode_idx = _find_lerobot_episode_index(dataset, args.episode)
        episode_info = dataset.episode_infos[episode_idx]
        num_30hz_frames = episode_info.length_30hz

        if args.sample_index is not None:
            frame_index = _find_frame_index(num_30hz_frames, action_horizon, args.sample_index)
            if policy_mode == "realtime":
                raw_future = _lerobot_realtime_raw_future(
                    dataset,
                    episode_idx=episode_idx,
                    frame_index_30hz=frame_index,
                    nominal_action_horizon=action_horizon,
                    upsample_factor=realtime_upsample_factor,
                )
                build_observation = lambda current_frame: _build_lerobot_realtime_observation(
                    dataset=dataset,
                    episode_idx=episode_idx,
                    chunk_start_frame_30hz=frame_index,
                    action_index=current_frame - frame_index,
                    action_horizon=action_horizon,
                )
                if args.print_prompt:
                    prompt_obs, _, _ = build_observation(frame_index)
                    _print_prompt_debug(prompt_obs, source="lerobot", frame_index_30hz=frame_index)
                pred_actions, current_raw = _infer_realtime_chunk(
                    client,
                    build_observation=build_observation,
                    frame_index_30hz=frame_index,
                    num_30hz_frames=num_30hz_frames,
                    nominal_action_horizon=action_horizon,
                    output_action_horizon=output_action_horizon,
                    action_dim=action_dim,
                    on_inference=_make_realtime_gripper_plot_callback(
                        gripper_plot_writer,
                        frame_index_30hz=frame_index,
                        ground_truth_actions_90hz=raw_future,
                    ),
                )
            else:
                obs, current_raw, raw_future = _build_lerobot_daimon_observation(
                    dataset=dataset,
                    episode_idx=episode_idx,
                    frame_index_30hz=frame_index,
                    action_horizon=action_horizon,
                )
                if args.print_prompt:
                    _print_prompt_debug(obs, source="lerobot", frame_index_30hz=frame_index)
                result = client.infer(obs)
                pred_actions = _extract_server_actions(
                    result,
                    expected_action_horizon=action_horizon,
                    expected_action_dim=action_dim,
                )
            pred_abs = _extract_pred_as_absolute(
                pred_actions,
                current_raw,
                single_arm_action_rep_dim,
                args.arm_side,
                args.action_joint_rep,
            )
            pred_abs = pred_abs[: len(raw_future)]
            if policy_mode == "vtla":
                gripper_plot_writer.save_vtla(pred_abs, frame_index_30hz=frame_index)
            title = (
                f"{episode_info.path.stem} frame30={frame_index} input=lerobot "
                f"policy={policy_mode} output={30 * realtime_upsample_factor}Hz"
            )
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
            if policy_mode == "realtime":
                raw_full = np.asarray(episode["robot_action_windows"][:num_30hz_frames], dtype=np.float32).reshape(
                    num_30hz_frames * realtime_upsample_factor,
                    DAIMON_ACTION_DIM,
                )
            else:
                raw_full = episode["robot_actions"][:num_30hz_frames].astype(np.float32)
            pred_full = np.full_like(raw_full, np.nan, dtype=np.float32)
            used_chunk_starts = []
            horizon_metric_chunks = []
            for chunk_i, frame_index in enumerate(chunk_starts):
                print(f"infer chunk {chunk_i + 1}/{len(chunk_starts)} frame30={frame_index}", flush=True)
                if policy_mode == "realtime":
                    chunk_ground_truth = _lerobot_realtime_raw_future(
                        dataset,
                        episode_idx=episode_idx,
                        frame_index_30hz=frame_index,
                        nominal_action_horizon=action_horizon,
                        upsample_factor=realtime_upsample_factor,
                    )
                    build_observation = lambda current_frame, chunk_start=frame_index: (
                        _build_lerobot_realtime_observation(
                            dataset=dataset,
                            episode_idx=episode_idx,
                            chunk_start_frame_30hz=chunk_start,
                            action_index=current_frame - chunk_start,
                            action_horizon=action_horizon,
                        )
                    )
                    if args.print_prompt and chunk_i == 0:
                        prompt_obs, _, _ = build_observation(frame_index)
                        _print_prompt_debug(prompt_obs, source="lerobot", frame_index_30hz=frame_index)
                    pred_actions, current_raw = _infer_realtime_chunk(
                        client,
                        build_observation=build_observation,
                        frame_index_30hz=frame_index,
                        num_30hz_frames=num_30hz_frames,
                        nominal_action_horizon=action_horizon,
                        output_action_horizon=output_action_horizon,
                        action_dim=action_dim,
                        on_inference=_make_realtime_gripper_plot_callback(
                            gripper_plot_writer,
                            frame_index_30hz=frame_index,
                            ground_truth_actions_90hz=chunk_ground_truth,
                        ),
                    )
                else:
                    obs, current_raw, _ = _build_lerobot_daimon_observation(
                        dataset=dataset,
                        episode_idx=episode_idx,
                        frame_index_30hz=frame_index,
                        action_horizon=action_horizon,
                    )
                    if args.print_prompt and chunk_i == 0:
                        _print_prompt_debug(obs, source="lerobot", frame_index_30hz=frame_index)
                    result = client.infer(obs)
                    pred_actions = _extract_server_actions(
                        result,
                        expected_action_horizon=action_horizon,
                        expected_action_dim=action_dim,
                    )
                pred_abs = _extract_pred_as_absolute(
                    pred_actions,
                    current_raw,
                    single_arm_action_rep_dim,
                    args.arm_side,
                    args.action_joint_rep,
                )
                if policy_mode == "vtla":
                    gripper_plot_writer.save_vtla(pred_abs, frame_index_30hz=frame_index)
                output_start = frame_index * realtime_upsample_factor
                write_len = min(len(pred_abs), len(raw_full) - output_start)
                pred_full[output_start : output_start + write_len] = pred_abs[:write_len]
                used_chunk_starts.append(frame_index)
                raw_chunk = raw_full[output_start : output_start + write_len]
                horizon_metric_chunks.append((frame_index, raw_chunk, pred_abs[:write_len]))

            title = (
                f"{episode_info.path.stem} rollout stride={args.chunk_stride} horizon={action_horizon} "
                f"input=lerobot policy={policy_mode} output={30 * realtime_upsample_factor}Hz"
            )
            plot_chunk_starts = [start * realtime_upsample_factor for start in used_chunk_starts]
            _plot(raw_full, pred_full, output, title, chunk_starts=plot_chunk_starts)
            _print_metrics(raw_full, pred_full)
            if args.print_horizon_metrics:
                _print_horizon_metrics(horizon_metric_chunks)
            chunk_starts = used_chunk_starts

        episode_label = str(episode_info.path)
    else:
        episode_dir = _resolve_episode(data_dir, args.episode)
        robot_rows = _read_robot_rows(episode_dir)
        sync_rows = (
            _read_csv(episode_dir / "sync_index.csv")
            if args.tactile_index_mode == "sync"
            else []
        )
        camera_f_len = _video_frame_count(episode_dir / "videos" / "camera_f.mp4")
        camera_l_len = _video_frame_count(episode_dir / "videos" / "camera_l.mp4")
        num_30hz_frames = min(camera_f_len, camera_l_len, max(0, (len(robot_rows) - args.current_subframe + 2) // 3))
        sync_by_sample = {_to_int(row, "sample_index"): row for row in sync_rows}

        if args.sample_index is not None:
            frame_index = _find_frame_index(num_30hz_frames, action_horizon, args.sample_index)
            if policy_mode == "realtime":
                raw_future = _raw_realtime_future_from_rows(
                    robot_rows,
                    frame_index_30hz=frame_index,
                    output_action_horizon=output_action_horizon,
                    upsample_factor=realtime_upsample_factor,
                )
                build_observation = lambda current_frame: _build_raw_realtime_observation(
                    episode_dir=episode_dir,
                    sync_by_sample=sync_by_sample,
                    robot_rows=robot_rows,
                    chunk_start_frame_30hz=frame_index,
                    action_index=current_frame - frame_index,
                    current_subframe=args.current_subframe,
                    action_horizon=action_horizon,
                    action_dim=action_dim,
                    single_arm_action_rep_dim=single_arm_action_rep_dim,
                    arm_side=args.arm_side,
                    image_size=args.image_size,
                    tactile_history_frames=args.tactile_history_frames,
                    tactile_index_mode=args.tactile_index_mode,
                    tactile_sensor_name=args.tactile_sensor_name,
                    prompt=args.prompt or "tactile robot episode.",
                )
                if args.print_prompt:
                    prompt_obs, _, _ = build_observation(frame_index)
                    _print_prompt_debug(prompt_obs, source="raw", frame_index_30hz=frame_index)
                pred_actions, current_raw = _infer_realtime_chunk(
                    client,
                    build_observation=build_observation,
                    frame_index_30hz=frame_index,
                    num_30hz_frames=num_30hz_frames,
                    nominal_action_horizon=action_horizon,
                    output_action_horizon=output_action_horizon,
                    action_dim=action_dim,
                    on_inference=_make_realtime_gripper_plot_callback(
                        gripper_plot_writer,
                        frame_index_30hz=frame_index,
                        ground_truth_actions_90hz=raw_future,
                    ),
                )
            else:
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
                    prompt=args.prompt or "tactile robot episode.",
                )
                if args.print_prompt:
                    _print_prompt_debug(obs, source="raw", frame_index_30hz=frame_index)
                result = client.infer(obs)
                pred_actions = _extract_server_actions(
                    result,
                    expected_action_horizon=action_horizon,
                    expected_action_dim=action_dim,
                )
            pred_abs = _extract_pred_as_absolute(
                pred_actions,
                current_raw,
                single_arm_action_rep_dim,
                args.arm_side,
                args.action_joint_rep,
            )
            pred_abs = pred_abs[: len(raw_future)]
            if policy_mode == "vtla":
                gripper_plot_writer.save_vtla(pred_abs, frame_index_30hz=frame_index)
            title = (
                f"{episode_dir.name} frame30={frame_index} input=raw "
                f"policy={policy_mode} output={30 * realtime_upsample_factor}Hz"
            )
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

            if policy_mode == "realtime":
                raw_full = np.stack(
                    [_robot_values(row, DAIMON_ACTION_COLUMNS) for row in robot_rows],
                    axis=0,
                )[: num_30hz_frames * realtime_upsample_factor]
            else:
                raw_full = np.stack(
                    [
                        _robot_values(
                            robot_rows[min(frame_index * 3 + args.current_subframe, len(robot_rows) - 1)],
                            DAIMON_ACTION_COLUMNS,
                        )
                        for frame_index in range(num_30hz_frames)
                    ],
                    axis=0,
                )
            pred_full = np.full_like(raw_full, np.nan, dtype=np.float32)
            used_chunk_starts = []
            horizon_metric_chunks = []
            for chunk_i, frame_index in enumerate(chunk_starts):
                print(f"infer chunk {chunk_i + 1}/{len(chunk_starts)} frame30={frame_index}", flush=True)
                if policy_mode == "realtime":
                    chunk_ground_truth = _raw_realtime_future_from_rows(
                        robot_rows,
                        frame_index_30hz=frame_index,
                        output_action_horizon=output_action_horizon,
                        upsample_factor=realtime_upsample_factor,
                    )
                    build_observation = lambda current_frame, chunk_start=frame_index: (
                        _build_raw_realtime_observation(
                            episode_dir=episode_dir,
                            sync_by_sample=sync_by_sample,
                            robot_rows=robot_rows,
                            chunk_start_frame_30hz=chunk_start,
                            action_index=current_frame - chunk_start,
                            current_subframe=args.current_subframe,
                            action_horizon=action_horizon,
                            action_dim=action_dim,
                            single_arm_action_rep_dim=single_arm_action_rep_dim,
                            arm_side=args.arm_side,
                            image_size=args.image_size,
                            tactile_history_frames=args.tactile_history_frames,
                            tactile_index_mode=args.tactile_index_mode,
                            tactile_sensor_name=args.tactile_sensor_name,
                            prompt=args.prompt or "tactile robot episode.",
                        )
                    )
                    if args.print_prompt and chunk_i == 0:
                        prompt_obs, _, _ = build_observation(frame_index)
                        _print_prompt_debug(prompt_obs, source="raw", frame_index_30hz=frame_index)
                    pred_actions, current_raw = _infer_realtime_chunk(
                        client,
                        build_observation=build_observation,
                        frame_index_30hz=frame_index,
                        num_30hz_frames=num_30hz_frames,
                        nominal_action_horizon=action_horizon,
                        output_action_horizon=output_action_horizon,
                        action_dim=action_dim,
                        on_inference=_make_realtime_gripper_plot_callback(
                            gripper_plot_writer,
                            frame_index_30hz=frame_index,
                            ground_truth_actions_90hz=chunk_ground_truth,
                        ),
                    )
                else:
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
                        prompt=args.prompt or "tactile robot episode.",
                    )
                    if args.print_prompt and chunk_i == 0:
                        _print_prompt_debug(obs, source="raw", frame_index_30hz=frame_index)
                    result = client.infer(obs)
                    pred_actions = _extract_server_actions(
                        result,
                        expected_action_horizon=action_horizon,
                        expected_action_dim=action_dim,
                    )
                pred_abs = _extract_pred_as_absolute(
                    pred_actions,
                    current_raw,
                    single_arm_action_rep_dim,
                    args.arm_side,
                    args.action_joint_rep,
                )
                if policy_mode == "vtla":
                    gripper_plot_writer.save_vtla(pred_abs, frame_index_30hz=frame_index)
                output_start = frame_index * realtime_upsample_factor
                write_len = min(len(pred_abs), len(raw_full) - output_start)
                pred_full[output_start : output_start + write_len] = pred_abs[:write_len]
                used_chunk_starts.append(frame_index)
                raw_chunk = raw_full[output_start : output_start + write_len]
                horizon_metric_chunks.append((frame_index, raw_chunk, pred_abs[:write_len]))

            title = (
                f"{episode_dir.name} rollout stride={args.chunk_stride} horizon={action_horizon} "
                f"input=raw policy={policy_mode} output={30 * realtime_upsample_factor}Hz"
            )
            plot_chunk_starts = [start * realtime_upsample_factor for start in used_chunk_starts]
            _plot(raw_full, pred_full, output, title, chunk_starts=plot_chunk_starts)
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
    print(
        "effective_action_indices="
        f"{_effective_action_indices(single_arm_action_rep_dim, reserved_action_dim, args.arm_side)}"
    )
    print(f"plot={output.resolve()}")
    print(f"gripper_plot_dir={gripper_output_dir.resolve()} count={gripper_plot_writer.saved_count}")


if __name__ == "__main__":
    main()
