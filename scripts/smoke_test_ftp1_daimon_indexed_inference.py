#!/usr/bin/env python3
"""End-to-end smoke test for Daimon's indexed cached inference protocol.

Start ``scripts/serve_ftp1_daimon_policy.py`` first, then run this script from a
client machine that can access the LeRobot dataset and normalization assets.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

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

from openpi.daimon_action_layout import DAIMON_MAX_ACTION_INDEX  # noqa: E402
from openpi.daimon_action_layout import DAIMON_RTC_FROZEN_FUTURE_STEPS  # noqa: E402
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset  # noqa: E402
from scripts.plot_daimon_raw_client_inference import _build_lerobot_indexed_observation  # noqa: E402
from scripts.plot_daimon_raw_client_inference import _extract_server_actions  # noqa: E402
from scripts.plot_daimon_raw_client_inference import _find_lerobot_episode_index  # noqa: E402
from scripts.plot_daimon_raw_client_inference import _make_lerobot_dataset_config  # noqa: E402


def _max_abs_delta(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    if first.shape != second.shape:
        raise ValueError(f"Input shape changed across indices: {first.shape} vs {second.shape}")
    return float(np.max(np.abs(first - second))) if first.size else 0.0


def _dict_max_abs_delta(first: dict[str, np.ndarray], second: dict[str, np.ndarray], *, name: str) -> float:
    if set(first) != set(second):
        raise ValueError(f"{name} keys changed across indices: {sorted(first)} vs {sorted(second)}")
    return max((_max_abs_delta(first[key], second[key]) for key in first), default=0.0)


def _validate_metadata(metadata: dict) -> tuple[int, int, int, str]:
    if not metadata.get("requires_plan_id_for_continuation"):
        raise ValueError("Server does not advertise indexed continuation support")
    if not metadata.get("returns_full_action_chunk"):
        raise ValueError("Server does not advertise full action chunks")
    action_horizon = int(metadata.get("action_horizon", 0))
    action_dim = int(metadata.get("action_dim", 0))
    if action_horizon != 30 or action_dim <= 0:
        raise ValueError(f"Unexpected server action contract: horizon={action_horizon}, dim={action_dim}")
    tactile_history_frames = int(metadata.get("tactile_history_frames", 0))
    if tactile_history_frames != 6:
        raise ValueError(f"Expected six tactile history frames, got {tactile_history_frames}")
    if int(metadata.get("max_action_index", -1)) != DAIMON_MAX_ACTION_INDEX:
        raise ValueError("Server does not advertise the max action index 25 contract")
    if int(metadata.get("rtc_frozen_future_steps", -1)) != DAIMON_RTC_FROZEN_FUTURE_STEPS:
        raise ValueError("Server does not advertise the current-plus-two-frame RTC contract")
    single_arm_dim = int(metadata["single_arm_action_rep_dim"])
    reserved_dim = int(metadata["reserved_action_dim"])
    action_joint_rep = str(metadata["action_joint_rep"])
    if 2 * single_arm_dim + 9 + reserved_dim != action_dim:
        raise ValueError("Server action layout metadata is internally inconsistent")
    return action_horizon, action_dim, single_arm_dim, action_joint_rep


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Smoke-test FTP1 Daimon indexed cached inference against a live server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data_dir", default="/home/iflytek/work/tactile_lerobot/lerobot_dataset")
    parser.add_argument("--assets_base_dir", default="/home/iflytek/work/tactile_lerobot/assets")
    parser.add_argument("--repo_id", default="daimon")
    parser.add_argument("--episode", default=None)
    parser.add_argument("--sample_index", type=int, default=30)
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 6])
    parser.add_argument("--device_video_backend", default="pyav")
    parser.add_argument("--require_input_change", action="store_true")
    parser.add_argument("--require_cached_faster", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    indices = [int(index) for index in args.indices]
    if not indices or indices[0] != 0:
        raise ValueError(f"--indices must start at 0, got {indices}")
    if any(next_index <= index for index, next_index in itertools.pairwise(indices)) or any(
        index < 0 or index > DAIMON_MAX_ACTION_INDEX for index in indices
    ):
        raise ValueError(
            f"--indices must be strictly increasing values in [0, {DAIMON_MAX_ACTION_INDEX}], got {indices}"
        )

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = client.get_server_metadata()
    action_horizon, action_dim, single_arm_dim, action_joint_rep = _validate_metadata(metadata)
    reserved_dim = int(metadata["reserved_action_dim"])

    dataset_config = _make_lerobot_dataset_config(
        data_dir=pathlib.Path(args.data_dir).expanduser(),
        data_dirs=[],
        repo_id=args.repo_id,
        assets_base_dir=pathlib.Path(args.assets_base_dir).expanduser(),
        image_size=224,
        tactile_history_frames=6,
        tactile_modality="defm",
        tactile_sensor_name="daimon",
        prompt=None,
        single_arm_action_rep_dim=single_arm_dim,
        reserved_action_dim=reserved_dim,
        action_joint_rep=action_joint_rep,
        val_ratio=0.001,
        seed=42,
        daimon_video_backend="lerobot",
        lerobot_video_tolerance_s=0.02,
        lerobot_video_backend=args.device_video_backend,
    )
    dataset = DaimonLeRobotDataset(dataset_config, action_horizon=action_horizon, split="train")
    dataset.set_skip_normalization(True)
    episode_idx = _find_lerobot_episode_index(dataset, args.episode)
    episode_info = dataset.episode_infos[episode_idx]
    if args.sample_index < 0 or args.sample_index + max(indices) >= episode_info.length_30hz:
        raise ValueError(
            f"Indexed test exceeds episode bounds: start={args.sample_index}, max_index={max(indices)}, "
            f"episode_length={episode_info.length_30hz}"
        )

    requests: list[dict] = []
    responses: list[dict] = []
    latencies_ms: list[float] = []
    plan_id: str | None = None
    for action_index in indices:
        observation, _, _ = _build_lerobot_indexed_observation(
            dataset=dataset,
            episode_idx=episode_idx,
            chunk_start_frame_30hz=args.sample_index,
            action_index=action_index,
            action_horizon=action_horizon,
        )
        request = {
            **observation,
            "action_index": action_index,
            "new_chunk": action_index == 0,
        }
        if plan_id is not None:
            request["plan_id"] = plan_id

        started = time.perf_counter()
        response = client.infer(request)
        latency_ms = (time.perf_counter() - started) * 1000.0
        actions = _extract_server_actions(
            response,
            expected_action_horizon=action_horizon,
            expected_action_dim=action_dim,
        )
        returned_plan_id = response.get("plan_id")
        if not isinstance(returned_plan_id, str) or not returned_plan_id:
            raise ValueError("Server returned an invalid plan_id")
        if plan_id is None:
            plan_id = returned_plan_id
        elif returned_plan_id != plan_id:
            raise ValueError("Server changed plan_id during one indexed chunk")
        if int(response.get("action_index", -1)) != action_index:
            raise ValueError(
                f"Server action_index mismatch: requested={action_index}, returned={response.get('action_index')}"
            )
        if not np.all(np.isfinite(actions[action_index])):
            raise ValueError(f"Selected action at index {action_index} contains NaN/Inf")

        requests.append(request)
        responses.append(response)
        latencies_ms.append(latency_ms)
        print(f"index={action_index:02d} latency={latency_ms:.1f}ms actions={actions.shape} plan_id={plan_id}")

    image_delta = _dict_max_abs_delta(requests[0]["images"], requests[-1]["images"], name="images")
    state_delta = _max_abs_delta(requests[0]["state"], requests[-1]["state"])
    tactile_delta = _dict_max_abs_delta(requests[0]["tactiles"], requests[-1]["tactiles"], name="tactiles")
    if image_delta != 0.0:
        raise ValueError(f"RGB changed inside a cached chunk; max_abs_delta={image_delta}")
    if args.require_input_change and (state_delta == 0.0 or tactile_delta == 0.0):
        raise ValueError(
            f"Expected refreshed state and tactile values, got state_delta={state_delta}, tactile_delta={tactile_delta}"
        )
    cached_mean_ms = float(np.mean(latencies_ms[1:])) if len(latencies_ms) > 1 else float("nan")
    if args.require_cached_faster and len(latencies_ms) > 1 and cached_mean_ms >= latencies_ms[0]:
        raise ValueError(
            f"Cached inference was not faster: first={latencies_ms[0]:.1f}ms, cached_mean={cached_mean_ms:.1f}ms"
        )

    summary = {
        "status": "PASS",
        "episode": episode_info.path.stem,
        "sample_index": args.sample_index,
        "indices": indices,
        "action_shape": [action_horizon, action_dim],
        "first_latency_ms": latencies_ms[0],
        "cached_mean_latency_ms": cached_mean_ms,
        "cached_over_first_ratio": cached_mean_ms / latencies_ms[0] if len(latencies_ms) > 1 else None,
        "image_max_abs_delta": image_delta,
        "state_max_abs_delta": state_delta,
        "tactile_max_abs_delta": tactile_delta,
        "plan_id_stable": all(response.get("plan_id") == plan_id for response in responses),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
