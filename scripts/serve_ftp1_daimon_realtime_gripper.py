#!/usr/bin/env python3
"""Serve VTLA planning plus always-on 90 Hz gripper-position refinement."""

from __future__ import annotations

import argparse
import pathlib
import sys
import uuid

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src", _REPO_ROOT / "packages" / "openpi-client" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from openpi_client import base_policy
from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.policies.ftp1_realtime_gripper_inference_wrapper import FTP1RealtimeGripperInferenceWrapper
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from scripts.train_pytorch import init_logging


def _parse_strict_int(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


class RealtimeGripperPolicy(base_policy.BasePolicy):
    """Per-connection plan cache; all realtime requests run the refiner."""

    def __init__(self, wrapper: FTP1RealtimeGripperInferenceWrapper):
        self._wrapper = wrapper
        self._plan = None
        self._plan_id: str | None = None

    def _default_action_mask(self) -> np.ndarray:
        horizon = self._wrapper.vtla.get_action_horizon()
        action_dim = self._wrapper.vtla.get_action_dim()
        mask = np.zeros((1, horizon, action_dim), dtype=np.float32)
        joint_indices, gripper_indices = get_daimon_ftp1_layout_indices(
            self._wrapper.planner_config.single_arm_action_rep_dim,
            arm_side="left",
        )
        mask[0, :, [*joint_indices, *gripper_indices]] = 1.0
        return mask

    def infer(self, obs: dict) -> dict:
        action_index = _parse_strict_int(obs.get("action_index", 0), name="action_index")
        new_chunk = obs.get("new_chunk", action_index == 0)
        if not isinstance(new_chunk, (bool, np.bool_)):
            raise TypeError("new_chunk must be a boolean")

        action_mask = obs.get("action_mask")
        if action_mask is None:
            action_mask = self._default_action_mask()
        request = {
            "images": obs["images"],
            "state": obs["state"],
            "prompt": str(obs.get("prompt", "tactile robot episode.")),
            "tactiles": obs.get("tactiles"),
            "tactile_function_areas": obs.get("tactile_function_areas"),
            "tactile_sensors": obs.get("tactile_sensors"),
        }

        if new_chunk:
            if action_index != 0:
                raise ValueError("A new chunk must start at action_index=0")
            self._plan = self._wrapper.start_plan(request, action_mask=np.asarray(action_mask))
            self._plan_id = uuid.uuid4().hex
        else:
            supplied_plan_id = obs.get("plan_id")
            if self._plan is None or self._plan_id is None:
                raise RuntimeError("No active VTLA plan; start with action_index=0,new_chunk=True")
            if not isinstance(supplied_plan_id, str) or supplied_plan_id != self._plan_id:
                raise ValueError("Missing or stale plan_id")

        result = self._wrapper.refine_plan(self._plan, request, action_index=action_index)
        return {
            "actions": result.actions,
            "valid_mask": result.valid_mask,
            "plan_id": self._plan_id,
            "action_index": result.action_index,
            "future_steps": result.future_steps,
            "output_hz": result.output_hz,
            "nominal_gripper_positions": result.nominal_gripper_positions,
            "corrected_gripper_positions": result.corrected_gripper_positions,
            "gripper_position_delta": result.gripper_position_delta,
            "correction_semantics": "normalized_delta_added_before_denormalization",
        }

    def reset(self) -> None:
        self._plan = None
        self._plan_id = None


def main() -> None:
    parser = argparse.ArgumentParser("Serve always-on realtime Daimon gripper refinement.")
    parser.add_argument("--checkpoint_dir", required=True, help="Combined VTLA + realtime checkpoint.")
    parser.add_argument("--vtla_checkpoint_dir", default=None, help="Optional separate frozen VTLA checkpoint.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--domain_name", default="daimon")
    parser.add_argument("--tactile_input_config_file", default=None)
    parser.add_argument("--num_inference_steps", type=int, default=5)
    args = parser.parse_args()

    init_logging()
    wrapper = FTP1RealtimeGripperInferenceWrapper(
        vtla_checkpoint_dir=args.vtla_checkpoint_dir or args.checkpoint_dir,
        realtime_checkpoint_dir=args.checkpoint_dir,
        domain_name=args.domain_name,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
        tactile_input_config_file=args.tactile_input_config_file,
    )
    metadata = {
        "policy": "ftp1_daimon_realtime_gripper",
        "vtla_checkpoint_dir": str(wrapper.vtla.ckpt_dir),
        "realtime_checkpoint_dir": str(wrapper.realtime_ckpt_dir),
        "domain_name": args.domain_name,
        "action_dim": wrapper.vtla.get_action_dim(),
        "nominal_action_horizon": wrapper.get_action_horizon(),
        "max_output_steps": wrapper.get_max_output_steps(),
        "nominal_hz": 30,
        "output_hz": 90,
        "action_joint_rep": wrapper.planner_config.action_joint_rep,
        "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
        "realtime_output_semantics": "gripper_position_relative_delta",
        "timeline_semantics": "fixed_full_chunk_prefix_mask",
        "always_refine_gripper": True,
        "requires_plan_id_for_continuation": True,
    }
    WebsocketPolicyServer(
        host=args.host,
        port=args.port,
        metadata=metadata,
        policy_factory=lambda: RealtimeGripperPolicy(wrapper),
    ).serve_forever()


if __name__ == "__main__":
    main()
