#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

from openpi_client import base_policy
from openpi.daimon_action_layout import DAIMON_ACTION_COLUMNS
from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM
from openpi.policies import FTP1InferenceWrapper
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from scripts.train_pytorch import init_logging


class FTP1DaimonWebsocketPolicy(base_policy.BasePolicy):
    """Small websocket adapter for raw Daimon client observations."""

    def __init__(self, wrapper: FTP1InferenceWrapper):
        self._wrapper = wrapper

    def infer(self, obs: dict) -> dict:
        actions = self._wrapper.infer(
            images=obs["images"],
            state=obs["state"],
            prompt=str(obs.get("prompt", "tactile robot episode.")),
            tactiles=obs.get("tactiles"),
            tactile_function_areas=obs.get("tactile_function_areas"),
            tactile_sensors=obs.get("tactile_sensors"),
            action_mask=obs.get("action_mask"),
        )
        return {"actions": actions}

    def reset(self) -> None:
        pass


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
                        "current_subframe",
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
    if saved_value not in {None, ""}:
        saved_value = cast(saved_value)
    else:
        saved_value = None
    if cli_value is None:
        return saved_value if saved_value is not None else cast(fallback)
    cli_value = cast(cli_value)
    if saved_value is not None and cli_value != saved_value:
        raise ValueError(
            f"Checkpoint contract mismatch for {name}: "
            f"CLI requested {cli_value!r}, train_config.json contains {saved_value!r}"
        )
    return cli_value


def main() -> None:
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
    parser.add_argument(
        "--current_subframe",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="Default: read train_config.json, then 0.",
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
    action_joint_rep = _resolve_checkpoint_contract_value(
        "action_joint_rep",
        args.action_joint_rep,
        saved_contract,
        fallback="relative",
        cast=str,
    )
    current_subframe = _resolve_checkpoint_contract_value(
        "current_subframe",
        args.current_subframe,
        saved_contract,
        fallback=0,
        cast=int,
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
    if current_subframe not in {0, 1, 2}:
        raise ValueError(f"Unsupported checkpoint current_subframe={current_subframe!r}")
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
    policy = FTP1DaimonWebsocketPolicy(wrapper)
    metadata = {
        "policy": "ftp1_daimon",
        "checkpoint_dir": str(wrapper.ckpt_dir),
        "domain_name": args.domain_name,
        "action_dim": wrapper.get_action_dim(),
        "action_horizon": wrapper.get_action_horizon(),
        "state_dim": wrapper.get_state_dim(),
        "action_joint_rep": action_joint_rep,
        "current_subframe": current_subframe,
        "single_arm_action_rep_dim": single_arm_action_rep_dim,
        "reserved_action_dim": reserved_action_dim,
        "daimon_action_layout_version": DAIMON_ACTION_LAYOUT_VERSION,
        "daimon_action_columns": list(DAIMON_ACTION_COLUMNS),
    }
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
