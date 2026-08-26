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


class FTP1DaimonWebsocketPolicy(base_policy.BasePolicy):
    """Per-connection indexed planner with a reusable chunk-start VLM cache."""

    def __init__(self, wrapper):
        self._wrapper = wrapper
        self._vlm_cache = None
        self._plan_id: str | None = None

    def infer(self, obs: dict) -> dict:
        action_index = obs.get("action_index", 0)
        if isinstance(action_index, bool | np.bool_) or not isinstance(action_index, int | np.integer):
            raise TypeError(f"action_index must be an integer, got {type(action_index).__name__}")
        action_index = int(action_index)
        if not 0 <= action_index < 30:
            raise ValueError(f"action_index must be in [0, 30), got {action_index}")
        new_chunk = obs.get("new_chunk", action_index == 0)
        if not isinstance(new_chunk, bool | np.bool_):
            raise TypeError("new_chunk must be a boolean")
        if new_chunk and action_index != 0:
            raise ValueError("A new chunk must start at action_index=0")
        if not new_chunk:
            supplied_plan_id = obs.get("plan_id")
            if self._vlm_cache is None or self._plan_id is None:
                raise RuntimeError("No active plan; start with action_index=0,new_chunk=True")
            if not isinstance(supplied_plan_id, str) or supplied_plan_id != self._plan_id:
                raise ValueError("Missing or stale plan_id")

        inference_kwargs = {
            "images": obs["images"],
            "state": obs["state"],
            "prompt": str(obs.get("prompt", "tactile robot episode.")),
            "tactiles": obs.get("tactiles"),
            "tactile_function_areas": obs.get("tactile_function_areas"),
            "tactile_sensors": obs.get("tactile_sensors"),
            "action_mask": obs.get("action_mask"),
            "action_index": action_index,
        }
        if new_chunk:
            actions, self._vlm_cache = self._wrapper.infer(
                **inference_kwargs,
                return_vlm_cache=True,
            )
            self._plan_id = uuid.uuid4().hex
        else:
            actions = self._wrapper.infer(
                **inference_kwargs,
                vlm_cache=self._vlm_cache,
            )
        return {
            "actions": actions,
            "action_index": action_index,
            "plan_id": self._plan_id,
        }

    def reset(self) -> None:
        self._vlm_cache = None
        self._plan_id = None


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
    parser.add_argument("--num_inference_steps", type=int, default=10)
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
    if action_joint_rep not in {"abs", "relative", "mix"}:
        raise ValueError(f"Unsupported checkpoint action_joint_rep={action_joint_rep!r}")
    saved_layout_version = saved_contract.get("daimon_action_layout_version")
    if saved_layout_version not in {None, "", DAIMON_ACTION_LAYOUT_VERSION}:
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
        "subframe_policy": "subframe0_only",
        "tactile_history_frames": 6,
        "requires_plan_id_for_continuation": True,
        "returns_full_action_chunk": True,
        "single_arm_action_rep_dim": single_arm_action_rep_dim,
        "reserved_action_dim": reserved_action_dim,
        "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
        "daimon_action_columns": list(DAIMON_ACTION_COLUMNS),
    }
    WebsocketPolicyServer(
        host=args.host,
        port=args.port,
        metadata=metadata,
        policy_factory=lambda: FTP1DaimonWebsocketPolicy(wrapper),
    ).serve_forever()


if __name__ == "__main__":
    main()
