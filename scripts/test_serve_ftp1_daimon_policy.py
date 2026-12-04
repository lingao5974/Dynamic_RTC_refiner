import argparse
import json
from types import SimpleNamespace

import pytest

from scripts.serve_ftp1_daimon_policy import _load_checkpoint_action_contract
from scripts.serve_ftp1_daimon_policy import _positive_int
from scripts.serve_ftp1_daimon_policy import _resolve_checkpoint_contract_value
from scripts.serve_ftp1_daimon_policy import _validate_daimon_action_joint_rep
from scripts.serve_ftp1_daimon_policy import _validate_tactile_rtc_model_contract


def test_server_reads_action_contract_from_checkpoint(tmp_path) -> None:
    contract = {
        "action_joint_rep": "relative",
        "single_arm_action_rep_dim": 48,
        "reserved_action_dim": 15,
    }
    (tmp_path / "train_config.json").write_text(json.dumps(contract))

    loaded = _load_checkpoint_action_contract(tmp_path)

    assert loaded == contract
    assert (
        _resolve_checkpoint_contract_value(
            "action_joint_rep",
            None,
            loaded,
            fallback="mix",
            cast=str,
        )
        == "relative"
    )


def test_server_cli_rejects_nonpositive_inference_steps() -> None:
    assert _positive_int("1") == 1
    with pytest.raises(argparse.ArgumentTypeError, match="must be >= 1"):
        _positive_int("0")


def test_server_rejects_cli_checkpoint_contract_mismatch() -> None:
    with pytest.raises(ValueError, match="Checkpoint contract mismatch"):
        _resolve_checkpoint_contract_value(
            "action_joint_rep",
            "mix",
            {"action_joint_rep": "relative"},
            fallback="relative",
            cast=str,
        )


def test_server_rejects_nonrelative_checkpoint() -> None:
    _validate_daimon_action_joint_rep("relative")
    with pytest.raises(ValueError, match="requires checkpoint action_joint_rep='relative'"):
        _validate_daimon_action_joint_rep("mix")


def test_server_requires_current_tactile_rtc_contract():
    config = SimpleNamespace(
        tactile_rtc=True,
        action_horizon=30,
        use_tactile_input=True,
        tactile_temporal_fusion=True,
        tactile_history_frames=6,
        state_input_mode="adarms",
    )
    _validate_tactile_rtc_model_contract(config)
    config.tactile_rtc = False
    with pytest.raises(ValueError, match="tactile_rtc=True"):
        _validate_tactile_rtc_model_contract(config)
