import json

import pytest

from scripts.serve_ftp1_daimon_policy import _load_checkpoint_action_contract
from scripts.serve_ftp1_daimon_policy import _resolve_checkpoint_contract_value


def test_server_reads_action_contract_from_checkpoint(tmp_path) -> None:
    contract = {
        "action_joint_rep": "relative",
        "current_subframe": 0,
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


def test_server_rejects_cli_checkpoint_contract_mismatch() -> None:
    with pytest.raises(ValueError, match="Checkpoint contract mismatch"):
        _resolve_checkpoint_contract_value(
            "current_subframe",
            1,
            {"current_subframe": 0},
            fallback=0,
            cast=int,
        )
