import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.serve_ftp1_daimon_policy import FTP1DaimonWebsocketPolicy
from scripts.serve_ftp1_daimon_policy import _load_checkpoint_action_contract
from scripts.serve_ftp1_daimon_policy import _resolve_checkpoint_contract_value
from scripts.serve_ftp1_daimon_policy import _validate_indexed_model_contract


class _FakeWrapper:
    def __init__(self) -> None:
        self.calls = []

    def infer(self, **kwargs):
        self.calls.append(kwargs)
        actions = np.full((30, 120), kwargs["action_index"], dtype=np.float32)
        if kwargs.get("return_vlm_cache"):
            return actions, object()
        return actions


def _observation(action_index: int, **extra) -> dict:
    return {
        "images": {},
        "state": np.zeros((1, 120), dtype=np.float32),
        "action_index": action_index,
        **extra,
    }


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


def test_server_rejects_cli_checkpoint_contract_mismatch() -> None:
    with pytest.raises(ValueError, match="Checkpoint contract mismatch"):
        _resolve_checkpoint_contract_value(
            "action_joint_rep",
            "mix",
            {"action_joint_rep": "relative"},
            fallback="relative",
            cast=str,
        )


def test_server_validates_indexed_model_contract() -> None:
    config = SimpleNamespace(
        action_horizon=30,
        use_action_index_condition=True,
        use_tactile_input=True,
        tactile_temporal_fusion=True,
        tactile_history_frames=6,
        state_input_mode="adarms",
    )

    _validate_indexed_model_contract(config)

    config.use_action_index_condition = False
    with pytest.raises(ValueError, match="use_action_index_condition=True"):
        _validate_indexed_model_contract(config)


def test_indexed_policy_reuses_cache_and_returns_full_action_chunk() -> None:
    wrapper = _FakeWrapper()
    policy = FTP1DaimonWebsocketPolicy(wrapper)

    initial = policy.infer(_observation(0, new_chunk=True))
    continuation = policy.infer(_observation(6, new_chunk=False, plan_id=initial["plan_id"]))

    assert initial["actions"].shape == (30, 120)
    assert continuation["actions"].shape == (30, 120)
    assert continuation["action_index"] == 6
    assert continuation["plan_id"] == initial["plan_id"]
    assert wrapper.calls[0]["return_vlm_cache"] is True
    assert "vlm_cache" in wrapper.calls[1]


def test_indexed_policy_rejects_stale_plan() -> None:
    policy = FTP1DaimonWebsocketPolicy(_FakeWrapper())
    policy.infer(_observation(0, new_chunk=True))

    with pytest.raises(ValueError, match="stale plan_id"):
        policy.infer(_observation(1, new_chunk=False, plan_id="stale"))


@pytest.mark.parametrize("action_index", [-1, 30])
def test_indexed_policy_rejects_index_outside_30_frame_chunk(action_index: int) -> None:
    policy = FTP1DaimonWebsocketPolicy(_FakeWrapper())

    with pytest.raises(ValueError, match=r"\[0, 30\)"):
        policy.infer(_observation(action_index))
