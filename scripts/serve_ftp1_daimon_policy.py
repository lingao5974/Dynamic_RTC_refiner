#!/usr/bin/env python3
from __future__ import annotations

import argparse
from functools import partial
import json
import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (
    _REPO_ROOT,
    _REPO_ROOT / "src",
    _REPO_ROOT / "packages" / "openpi-client" / "src",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)


from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_ACTION_COLUMNS  # noqa: E402
from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_LAYOUT_VERSION  # noqa: E402
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices  # noqa: E402


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed


def _validate_daimon_action_joint_rep(action_joint_rep: str) -> None:
    if action_joint_rep != "relative":
        raise ValueError(
            f"Daimon tactile RTC requires checkpoint action_joint_rep='relative', got {action_joint_rep!r}"
        )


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
                        "rtc_max_delay",
                    )
                    if key in config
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


def _validate_tactile_rtc_model_contract(model_config) -> None:
    """Require the current chunk-start-relative tactile RTC architecture."""
    if not getattr(model_config, "tactile_rtc", False):
        raise ValueError("Daimon serving requires model.tactile_rtc=True")
    required = {
        "action_horizon": 30,
        "tactile_history_frames": 6,
        "use_tactile_input": True,
        "tactile_temporal_fusion": True,
    }
    for name, expected in required.items():
        if getattr(model_config, name, None) != expected:
            raise ValueError(f"Daimon tactile RTC requires {name}={expected}")
    if model_config.state_input_mode not in {"adarms", "action_expert"}:
        raise ValueError("Daimon tactile RTC requires the chunk-start state outside the VLM prefix")


def main() -> None:
    # Keep heavyweight model/training imports out of module scope so the request
    # protocol can be unit-tested without constructing the FTP runtime.
    from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM
    from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM
    from openpi.policies import FTP1InferenceWrapper
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training.runtime import init_logging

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
    parser.add_argument(
        "--gripper-repair", action="store_true", help="Expose v17 chunk features for the execution-side repair head"
    )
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
    if args.gripper_repair and (
        args.skip_normalization
        or args.num_inference_steps != 10
        or not getattr(wrapper.model_config, "tactile_rtc_late_fusion", False)
        or wrapper.model_config.tactile_rtc_split_time != 0.4
    ):
        raise ValueError("Gripper repair requires v17 late fusion, 10 steps, split 0.4 and action normalization")
    saved_contract = _load_checkpoint_action_contract(wrapper.ckpt_dir)
    _validate_tactile_rtc_model_contract(wrapper.model_config)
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
    expected_layout_version = DAIMON_TACTILE_RTC_LAYOUT_VERSION
    if saved_layout_version != expected_layout_version:
        raise ValueError(
            "Checkpoint Daimon action layout mismatch: "
            f"code={expected_layout_version!r}, checkpoint={saved_layout_version!r}"
        )

    expected_action_dim = 2 * single_arm_action_rep_dim + 9 + reserved_action_dim
    if wrapper.get_action_dim() != expected_action_dim:
        raise ValueError(
            "Daimon server layout mismatch: "
            f"model action_dim={wrapper.get_action_dim()}, but "
            f"2*single_arm_action_rep_dim+9+reserved_action_dim={expected_action_dim}"
        )
    metadata = {
        "policy": "ftp1_daimon_tactile_rtc",
        "checkpoint_dir": str(wrapper.ckpt_dir),
        "domain_name": args.domain_name,
        "action_dim": wrapper.get_action_dim(),
        "action_horizon": wrapper.get_action_horizon(),
        "state_dim": wrapper.get_state_dim(),
        "action_joint_rep": action_joint_rep,
        "relative_action_reference": "chunk_start_state",
        "subframe_policy": "subframe0_only",
        "tactile_history_frames": 6,
        "requires_plan_id_for_continuation": True,
        "returns_full_action_chunk": True,
        "single_arm_action_rep_dim": single_arm_action_rep_dim,
        "reserved_action_dim": reserved_action_dim,
        "daimon_action_layout_version": expected_layout_version,
        "daimon_action_columns": list(DAIMON_TACTILE_RTC_ACTION_COLUMNS),
    }
    from openpi.policies.daimon_tactile_rtc_policy import FTP1DaimonTactileRTCPolicy

    metadata.update(
        {
            "rtc_semantics": "committed_prefix_mask",
            "tactile_modality": "defm_change",
            "tactile_rtc_split_time": wrapper.model_config.tactile_rtc_split_time,
            "requires_state_for_continuation": False,
            "supports_index": True,
            "rtc_prefix_steps": wrapper.model_config.tactile_rtc_prefix_steps,
            "terminal_index_returns_previous_plan": True,
            "image_size": next(iter(wrapper.tactile_key_shape_map.values()))[-3],
        }
    )
    if args.gripper_repair:
        _, (gripper_slot,) = get_daimon_ftp1_layout_indices(single_arm_action_rep_dim)
        wrapper.require_normalization(
            ("state", "actions"),
            feature_indices={"state": gripper_slot, "actions": gripper_slot},
            purpose="Physical gripper repair",
        )
        metadata.update(gripper_repair=True, gripper_slot=gripper_slot)
    policy_factory = partial(
        FTP1DaimonTactileRTCPolicy,
        wrapper,
        single_arm_action_rep_dim=single_arm_action_rep_dim,
        gripper_repair=args.gripper_repair,
    )
    WebsocketPolicyServer(
        host=args.host,
        port=args.port,
        metadata=metadata,
        policy_factory=policy_factory,
    ).serve_forever()


if __name__ == "__main__":
    main()
