#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import uuid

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

from openpi_client import base_policy  # noqa: E402

from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS  # noqa: E402
from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION  # noqa: E402
from openpi.daimon_action_layout import DAIMON_MAX_ACTION_INDEX  # noqa: E402
from openpi.daimon_action_layout import DAIMON_RTC_FROZEN_FUTURE_STEPS  # noqa: E402
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices  # noqa: E402
from openpi.daimon_action_layout import get_daimon_prediction_start  # noqa: E402


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed


def _reanchor_rtc_actions(
    actions: np.ndarray,
    previous_state: np.ndarray,
    current_state: np.ndarray,
    *,
    action_joint_rep: str,
    single_arm_action_rep_dim: int,
) -> np.ndarray:
    """Express a previous chunk relative to the current indexed state."""
    actions = np.asarray(actions, dtype=np.float32).copy()
    previous_state = np.asarray(previous_state, dtype=np.float32)
    current_state = np.asarray(current_state, dtype=np.float32)
    if previous_state.shape != current_state.shape:
        raise ValueError(
            f"RTC state shape changed within a plan: {previous_state.shape} -> {current_state.shape}"
        )
    previous_row = previous_state.reshape(-1, previous_state.shape[-1])[-1]
    current_row = current_state.reshape(-1, current_state.shape[-1])[-1]
    if actions.shape[-1] != previous_row.shape[-1]:
        raise ValueError(
            f"RTC action/state dimension mismatch: actions={actions.shape}, state={previous_state.shape}"
        )

    joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(
        single_arm_action_rep_dim,
        arm_side="left",
    )
    if action_joint_rep == "relative":
        relative_indices = [*joint_indices, *gripper_indices]
    elif action_joint_rep == "mix":
        relative_indices = list(joint_indices)
    elif action_joint_rep == "abs":
        relative_indices = []
    else:
        raise ValueError(f"Unsupported action_joint_rep={action_joint_rep!r}")
    actions[..., relative_indices] += previous_row[relative_indices] - current_row[relative_indices]
    return actions


def _resolve_daimon_action_mask(
    supplied_mask: np.ndarray | None,
    *,
    action_dim: int,
    single_arm_action_rep_dim: int,
) -> np.ndarray:
    """Build the Daimon layout mask and reject activation of untrained slots."""
    joints, gripper = get_daimon_ftp1_layout_indices(single_arm_action_rep_dim, arm_side="left")
    active_indices = [*joints, *gripper]
    if max(active_indices) >= action_dim:
        raise ValueError(
            f"state/action dimension {action_dim} cannot represent Daimon layout index {max(active_indices)}"
        )
    layout_mask = np.zeros((1, 30, action_dim), dtype=np.float32)
    layout_mask[:, :, active_indices] = 1.0
    if supplied_mask is None:
        return layout_mask

    supplied = np.asarray(supplied_mask, dtype=np.float32)
    if supplied.ndim == 1 and supplied.shape == (action_dim,):
        supplied = np.broadcast_to(supplied[None, None, :], layout_mask.shape).copy()
    elif supplied.ndim == 2 and supplied.shape == (30, action_dim):
        supplied = supplied[None, ...]
    if supplied.shape != layout_mask.shape:
        raise ValueError(f"action_mask must have shape {layout_mask.shape}, got {supplied.shape}")
    supplied_binary = (supplied > 0).astype(np.float32)
    if not np.array_equal(supplied_binary, layout_mask):
        raise ValueError("action_mask must exactly match the fixed Daimon action layout")
    return layout_mask


def _validate_daimon_action_joint_rep(action_joint_rep: str) -> None:
    if action_joint_rep != "relative":
        raise ValueError(
            "Daimon indexed VTLA v14 requires checkpoint action_joint_rep='relative', "
            f"got {action_joint_rep!r}"
        )


class FTP1DaimonWebsocketPolicy(base_policy.BasePolicy):
    """Per-connection indexed planner with a reusable chunk-start VLM cache."""

    def __init__(self, wrapper, *, action_joint_rep: str = "relative", single_arm_action_rep_dim: int = 48):
        self._wrapper = wrapper
        self._action_joint_rep = action_joint_rep
        self._single_arm_action_rep_dim = single_arm_action_rep_dim
        self._vlm_cache = None
        self._plan_id: str | None = None
        self._chunk_start_state: np.ndarray | None = None
        self._latest_actions: np.ndarray | None = None
        self._latest_reference_state: np.ndarray | None = None
        self._last_action_index: int | None = None

    def infer(self, obs: dict) -> dict:
        action_index = obs.get("action_index", 0)
        if isinstance(action_index, bool | np.bool_) or not isinstance(action_index, int | np.integer):
            raise TypeError(f"action_index must be an integer, got {type(action_index).__name__}")
        action_index = int(action_index)
        if not 0 <= action_index <= DAIMON_MAX_ACTION_INDEX:
            raise ValueError(f"action_index must be in [0, {DAIMON_MAX_ACTION_INDEX}], got {action_index}")
        new_chunk = obs.get("new_chunk", action_index == 0)
        if not isinstance(new_chunk, bool | np.bool_):
            raise TypeError("new_chunk must be a boolean")
        if new_chunk and action_index != 0:
            raise ValueError("A new chunk must start at action_index=0")
        if not new_chunk and action_index == 0:
            raise ValueError("A continuation requires action_index>=1")
        current_state = np.asarray(obs["state"], dtype=np.float32)
        expected_state_shape = (1, self._wrapper.get_state_dim())
        if current_state.shape != expected_state_shape:
            raise ValueError(f"state must have shape {expected_state_shape}, got {current_state.shape}")
        if not np.all(np.isfinite(current_state)):
            raise ValueError("state contains NaN/Inf")
        if not new_chunk:
            supplied_plan_id = obs.get("plan_id")
            if self._vlm_cache is None or self._plan_id is None:
                raise RuntimeError("No active plan; start with action_index=0,new_chunk=True")
            if not isinstance(supplied_plan_id, str) or supplied_plan_id != self._plan_id:
                raise ValueError("Missing or stale plan_id")
            if self._latest_actions is None or self._latest_reference_state is None:
                raise RuntimeError("RTC state is unavailable; start a new chunk at action_index=0")
            if self._last_action_index is not None and action_index < self._last_action_index:
                raise ValueError(
                    "action_index cannot move backwards within a plan: "
                    f"last={self._last_action_index}, current={action_index}"
                )
        request_chunk_start_state = current_state.copy() if new_chunk else self._chunk_start_state
        if request_chunk_start_state is None:
            raise RuntimeError("Chunk-start state is unavailable; start a new chunk at action_index=0")

        inference_kwargs = {
            "images": obs["images"],
            "state": current_state,
            "chunk_start_state": request_chunk_start_state,
            "prompt": str(obs.get("prompt", "tactile robot episode.")),
            "tactiles": obs.get("tactiles"),
            "tactile_function_areas": obs.get("tactile_function_areas"),
            "tactile_sensors": obs.get("tactile_sensors"),
            "action_mask": _resolve_daimon_action_mask(
                obs.get("action_mask"),
                action_dim=current_state.shape[-1],
                single_arm_action_rep_dim=self._single_arm_action_rep_dim,
            ),
            "action_index": action_index,
            "rtc_frozen_future_steps": DAIMON_RTC_FROZEN_FUTURE_STEPS,
        }
        new_vlm_cache = None
        if new_chunk:
            actions, new_vlm_cache = self._wrapper.infer(
                **inference_kwargs,
                return_vlm_cache=True,
            )
            if new_vlm_cache is None:
                raise ValueError("Indexed wrapper returned an empty VLM cache for a new chunk")
        else:
            inference_kwargs["rtc_prefix_actions"] = _reanchor_rtc_actions(
                self._latest_actions,
                self._latest_reference_state,
                current_state,
                action_joint_rep=self._action_joint_rep,
                single_arm_action_rep_dim=self._single_arm_action_rep_dim,
            )
            actions = self._wrapper.infer(
                **inference_kwargs,
                vlm_cache=self._vlm_cache,
            )

        actions = np.asarray(actions, dtype=np.float32)
        expected_action_shape = (30, current_state.shape[-1])
        if actions.shape != expected_action_shape:
            raise ValueError(
                f"Indexed wrapper actions must have shape {expected_action_shape}, got {actions.shape}"
            )
        if not np.all(np.isfinite(actions)):
            raise ValueError("Indexed wrapper actions contain NaN/Inf")
        actions = actions.copy()

        # Commit all per-plan state only after every wrapper output has passed validation.
        if new_chunk:
            self._vlm_cache = new_vlm_cache
            self._plan_id = uuid.uuid4().hex
            self._chunk_start_state = request_chunk_start_state.copy()
        self._latest_actions = actions
        self._latest_reference_state = current_state.copy()
        self._last_action_index = action_index
        prediction_from = get_daimon_prediction_start(action_index)
        return {
            "actions": actions,
            "action_index": action_index,
            "plan_id": self._plan_id,
            "valid_from": action_index,
            "valid_mask": np.arange(30) >= action_index,
            "prediction_from": prediction_from,
            "rtc_frozen_until": prediction_from,
            "rtc_frozen_future_steps": DAIMON_RTC_FROZEN_FUTURE_STEPS,
        }

    def reset(self) -> None:
        self._vlm_cache = None
        self._plan_id = None
        self._chunk_start_state = None
        self._latest_actions = None
        self._latest_reference_state = None
        self._last_action_index = None


def _load_checkpoint_action_contract(checkpoint_dir: pathlib.Path) -> dict:
    """Read action semantics saved with the training checkpoint, when available."""
    contract = {}
    for path in (checkpoint_dir / "train_config.json", checkpoint_dir.parent / "train_config.json"):
        if path.exists():
            with path.open() as f:
                config = json.load(f)
            contract.update(
                {
                    key: config.get(key)
                    for key in (
                        "action_joint_rep",
                        "single_arm_action_rep_dim",
                        "reserved_action_dim",
                    )
                }
            )
            break

    for path in (
        checkpoint_dir / "normalization" / "norm_params_snapshot.json",
        checkpoint_dir.parent / "normalization" / "norm_params_snapshot.json",
    ):
        if path.exists():
            with path.open() as f:
                snapshot = json.load(f)
            contract["daimon_action_layout_version"] = snapshot.get("daimon_action_layout_version")
            break
    return contract


def _resolve_checkpoint_contract_value(name: str, cli_value, saved_contract: dict, *, fallback, cast):
    saved_value = saved_contract.get(name)
    saved_value = cast(saved_value) if saved_value not in {None, ""} else None
    if cli_value is None:
        return saved_value if saved_value is not None else cast(fallback)
    cli_value = cast(cli_value)
    if saved_value is not None and cli_value != saved_value:
        raise ValueError(
            f"Checkpoint contract mismatch for {name}: "
            f"CLI requested {cli_value!r}, train_config.json contains {saved_value!r}"
        )
    return cli_value


def _validate_indexed_model_contract(model_config) -> None:
    """Reject checkpoints that cannot implement indexed cache-based replanning."""
    if int(model_config.action_horizon) != 30:
        raise ValueError(f"Daimon indexed VTLA requires action_horizon=30, got {model_config.action_horizon}")
    if not bool(getattr(model_config, "use_action_index_condition", False)):
        raise ValueError("Daimon indexed VTLA requires use_action_index_condition=True")
    if not bool(getattr(model_config, "use_tactile_input", False)):
        raise ValueError("Daimon indexed VTLA requires use_tactile_input=True")
    if not bool(getattr(model_config, "tactile_temporal_fusion", False)):
        raise ValueError("Daimon indexed VTLA requires tactile_temporal_fusion=True")
    history = int(getattr(model_config, "tactile_history_frames", -1))
    if history != 6:
        raise ValueError(f"Daimon indexed VTLA requires tactile_history_frames=6, got {history}")
    state_input_mode = str(getattr(model_config, "state_input_mode", "none"))
    if state_input_mode not in {"adarms", "action_expert"}:
        raise ValueError(
            "Daimon indexed VTLA cache reuse requires dynamic state outside the VLM prefix; "
            f"got state_input_mode={state_input_mode!r}"
        )


def main() -> None:
    # Keep heavyweight model/training imports out of module scope so the request
    # protocol can be unit-tested without constructing the FTP runtime.
    from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM  # noqa: PLC0415
    from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM  # noqa: PLC0415
    from openpi.policies import FTP1InferenceWrapper  # noqa: PLC0415
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: PLC0415
    from scripts.train_pytorch import init_logging  # noqa: PLC0415

    parser = argparse.ArgumentParser("Serve an FTP1 checkpoint over the openpi websocket protocol.")
    parser.add_argument("--checkpoint_dir", required=True, help="Checkpoint step dir or parent checkpoint dir.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--domain_name", default="daimon")
    parser.add_argument("--tactile_input_config_file", default=None)
    parser.add_argument("--num_inference_steps", type=_positive_int, default=10)
    parser.add_argument(
        "--action_joint_rep",
        choices=("abs", "relative", "mix"),
        default=None,
        help="Default: read train_config.json, then relative.",
    )
    parser.add_argument("--single_arm_action_rep_dim", type=int, default=None)
    parser.add_argument("--reserved_action_dim", type=int, default=None)
    parser.add_argument("--skip_normalization", action="store_true")
    args = parser.parse_args()

    init_logging()
    wrapper = FTP1InferenceWrapper(
        checkpoint_dir=args.checkpoint_dir,
        domain_name=args.domain_name,
        tactile_input_config_file=args.tactile_input_config_file,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        skip_normalization=args.skip_normalization,
    )
    saved_contract = _load_checkpoint_action_contract(wrapper.ckpt_dir)
    _validate_indexed_model_contract(wrapper.model_config)
    action_joint_rep = _resolve_checkpoint_contract_value(
        "action_joint_rep",
        args.action_joint_rep,
        saved_contract,
        fallback="relative",
        cast=str,
    )
    single_arm_action_rep_dim = _resolve_checkpoint_contract_value(
        "single_arm_action_rep_dim",
        args.single_arm_action_rep_dim,
        saved_contract,
        fallback=FTP1_SINGLE_ARM_ACTION_REP_DIM,
        cast=int,
    )
    reserved_action_dim = _resolve_checkpoint_contract_value(
        "reserved_action_dim",
        args.reserved_action_dim,
        saved_contract,
        fallback=FTP1_RESERVED_ACTION_DIM,
        cast=int,
    )
    _validate_daimon_action_joint_rep(action_joint_rep)
    saved_layout_version = saved_contract.get("daimon_action_layout_version")
    if saved_layout_version != DAIMON_ACTION_LAYOUT_VERSION:
        raise ValueError(
            "Checkpoint Daimon action layout mismatch: "
            f"code={DAIMON_ACTION_LAYOUT_VERSION!r}, checkpoint={saved_layout_version!r}"
        )

    expected_action_dim = 2 * single_arm_action_rep_dim + 9 + reserved_action_dim
    if wrapper.get_action_dim() != expected_action_dim:
        raise ValueError(
            "Daimon server layout mismatch: "
            f"model action_dim={wrapper.get_action_dim()}, but "
            f"2*single_arm_action_rep_dim+9+reserved_action_dim={expected_action_dim}"
        )
    metadata = {
        "policy": "ftp1_daimon",
        "checkpoint_dir": str(wrapper.ckpt_dir),
        "domain_name": args.domain_name,
        "action_dim": wrapper.get_action_dim(),
        "action_horizon": wrapper.get_action_horizon(),
        "state_dim": wrapper.get_state_dim(),
        "action_joint_rep": action_joint_rep,
        "relative_action_reference": "indexed_current_state",
        "subframe_policy": "subframe0_only",
        "tactile_history_frames": 6,
        "requires_plan_id_for_continuation": True,
        "returns_full_action_chunk": True,
        "max_action_index": DAIMON_MAX_ACTION_INDEX,
        "rtc_frozen_future_steps": DAIMON_RTC_FROZEN_FUTURE_STEPS,
        "rtc_semantics": "clean_prefix_action_index_to_action_index_plus_3_exclusive",
        "single_arm_action_rep_dim": single_arm_action_rep_dim,
        "reserved_action_dim": reserved_action_dim,
        "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
        "daimon_action_columns": list(DAIMON_ACTION_COLUMNS),
    }
    WebsocketPolicyServer(
        host=args.host,
        port=args.port,
        metadata=metadata,
        policy_factory=lambda: FTP1DaimonWebsocketPolicy(
            wrapper,
            action_joint_rep=action_joint_rep,
            single_arm_action_rep_dim=single_arm_action_rep_dim,
        ),
    ).serve_forever()


if __name__ == "__main__":
    main()
