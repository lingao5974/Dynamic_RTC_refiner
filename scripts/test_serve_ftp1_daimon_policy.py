import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from scripts.serve_ftp1_daimon_policy import FTP1DaimonWebsocketPolicy
from scripts.serve_ftp1_daimon_policy import _load_checkpoint_action_contract
from scripts.serve_ftp1_daimon_policy import _positive_int
from scripts.serve_ftp1_daimon_policy import _reanchor_rtc_actions
from scripts.serve_ftp1_daimon_policy import _resolve_checkpoint_contract_value
from scripts.serve_ftp1_daimon_policy import _resolve_daimon_action_mask
from scripts.serve_ftp1_daimon_policy import _validate_daimon_action_joint_rep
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

    def get_state_dim(self) -> int:
        return 120


def _observation(action_index: int, *, state_value: float = 0.0, **extra) -> dict:
    return {
        "images": {},
        "state": np.full((1, 120), state_value, dtype=np.float32),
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


def test_server_rejects_nonrelative_v14_checkpoint() -> None:
    _validate_daimon_action_joint_rep("relative")
    with pytest.raises(ValueError, match="requires checkpoint action_joint_rep='relative'"):
        _validate_daimon_action_joint_rep("mix")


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

    initial = policy.infer(_observation(0, state_value=1.0, new_chunk=True))
    continuation = policy.infer(
        _observation(6, state_value=6.0, new_chunk=False, plan_id=initial["plan_id"])
    )

    assert initial["actions"].shape == (30, 120)
    assert continuation["actions"].shape == (30, 120)
    assert continuation["action_index"] == 6
    assert continuation["plan_id"] == initial["plan_id"]
    assert wrapper.calls[0]["return_vlm_cache"] is True
    assert "vlm_cache" in wrapper.calls[1]
    np.testing.assert_allclose(wrapper.calls[0]["chunk_start_state"], 1.0)
    np.testing.assert_allclose(wrapper.calls[1]["chunk_start_state"], 1.0)
    np.testing.assert_allclose(wrapper.calls[1]["state"], 6.0)
    assert continuation["valid_from"] == 6
    assert continuation["prediction_from"] == 9
    assert not continuation["valid_mask"][:6].any()
    assert continuation["valid_mask"][6:].all()


@pytest.mark.parametrize(
    "bad_state",
    [
        np.zeros((2, 120), dtype=np.float32),
        np.zeros((120,), dtype=np.float32),
        np.full((1, 120), np.nan, dtype=np.float32),
    ],
)
def test_indexed_policy_rejects_invalid_state_before_inference(bad_state: np.ndarray) -> None:
    wrapper = _FakeWrapper()
    policy = FTP1DaimonWebsocketPolicy(wrapper)

    with pytest.raises(ValueError, match="state"):
        policy.infer(_observation(0, new_chunk=True, state=bad_state))

    assert wrapper.calls == []


def test_rtc_prefix_is_reanchored_to_the_current_relative_state() -> None:
    actions = np.zeros((30, 120), dtype=np.float32)
    previous_state = np.ones((1, 120), dtype=np.float32)
    current_state = np.full((1, 120), 6.0, dtype=np.float32)

    reanchored = _reanchor_rtc_actions(
        actions,
        previous_state,
        current_state,
        action_joint_rep="relative",
        single_arm_action_rep_dim=48,
    )

    joints, gripper = get_daimon_ftp1_layout_indices(48, arm_side="left")
    active = [*joints, *gripper]
    np.testing.assert_allclose(reanchored[:, active], -5.0)
    np.testing.assert_allclose(np.delete(reanchored, active, axis=1), 0.0)


def test_server_requires_the_exact_fixed_layout_mask() -> None:
    mask = _resolve_daimon_action_mask(None, action_dim=120, single_arm_action_rep_dim=48)
    joints, gripper = get_daimon_ftp1_layout_indices(48, arm_side="left")
    active = [*joints, *gripper]

    np.testing.assert_allclose(mask[:, :, active], 1.0)
    assert int(mask.sum()) == 30 * len(active)

    invalid = mask.copy()
    invalid[:, :, 0] = 1.0
    with pytest.raises(ValueError, match="fixed Daimon"):
        _resolve_daimon_action_mask(invalid, action_dim=120, single_arm_action_rep_dim=48)

    missing_trained_slot = mask.copy()
    missing_trained_slot[:, 5, active[0]] = 0.0
    with pytest.raises(ValueError, match="fixed Daimon"):
        _resolve_daimon_action_mask(missing_trained_slot, action_dim=120, single_arm_action_rep_dim=48)


@pytest.mark.parametrize(
    ("bad_actions", "match"),
    [
        (np.zeros((29, 120), dtype=np.float32), "must have shape"),
        (np.full((30, 120), np.nan, dtype=np.float32), "NaN/Inf"),
    ],
)
def test_new_chunk_does_not_commit_malformed_wrapper_output(bad_actions: np.ndarray, match: str) -> None:
    class MalformedThenGoodWrapper:
        def __init__(self) -> None:
            self.first = True

        def infer(self, **kwargs):
            if self.first:
                self.first = False
                return bad_actions, object()
            return np.zeros((30, 120), dtype=np.float32), object()

        def get_state_dim(self) -> int:
            return 120

    policy = FTP1DaimonWebsocketPolicy(MalformedThenGoodWrapper())

    with pytest.raises(ValueError, match=match):
        policy.infer(_observation(0, new_chunk=True))
    recovered = policy.infer(_observation(0, new_chunk=True))

    assert isinstance(recovered["plan_id"], str)


def test_new_chunk_rejects_empty_cache_without_committing_plan() -> None:
    class EmptyCacheWrapper:
        def infer(self, **kwargs):
            return np.zeros((30, 120), dtype=np.float32), None

        def get_state_dim(self) -> int:
            return 120

    policy = FTP1DaimonWebsocketPolicy(EmptyCacheWrapper())

    with pytest.raises(ValueError, match="empty VLM cache"):
        policy.infer(_observation(0, new_chunk=True))
    with pytest.raises(RuntimeError, match="No active plan"):
        policy.infer(_observation(1, new_chunk=False, plan_id="never-committed"))


def test_indexed_policy_rejects_stale_plan() -> None:
    policy = FTP1DaimonWebsocketPolicy(_FakeWrapper())
    policy.infer(_observation(0, new_chunk=True))

    with pytest.raises(ValueError, match="stale plan_id"):
        policy.infer(_observation(1, new_chunk=False, plan_id="stale"))


def test_indexed_policy_rejects_backward_index() -> None:
    policy = FTP1DaimonWebsocketPolicy(_FakeWrapper())
    initial = policy.infer(_observation(0, new_chunk=True))
    policy.infer(_observation(6, new_chunk=False, plan_id=initial["plan_id"]))

    with pytest.raises(ValueError, match="cannot move backwards"):
        policy.infer(_observation(5, new_chunk=False, plan_id=initial["plan_id"]))


@pytest.mark.parametrize("action_index", [-1, 26])
def test_indexed_policy_rejects_index_outside_30_frame_chunk(action_index: int) -> None:
    policy = FTP1DaimonWebsocketPolicy(_FakeWrapper())

    with pytest.raises(ValueError, match=r"\[0, 25\]"):
        policy.infer(_observation(action_index))
