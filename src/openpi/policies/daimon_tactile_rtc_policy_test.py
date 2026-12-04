# ruff: noqa: SLF001
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi.daimon_action_layout import get_daimon_contact_layout_indices
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.policies.daimon_tactile_rtc_policy import FTP1DaimonTactileRTCPolicy
from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper


class FakeWrapper:
    def __init__(self):
        self.calls = []
        self.cache = object()

    def get_action_dim(self):
        return 120

    def get_action_horizon(self):
        return 30

    def infer_tactile_rtc(self, **kwargs):
        self.calls.append(kwargs)
        actions = np.zeros((30, 120), np.float32)
        actions[:, _active_slots()] = len(self.calls)
        return actions, self.cache


def _active_slots():
    joints, gripper = get_daimon_ftp1_layout_indices(48, arm_side="left")
    return [*joints, *gripper, *get_daimon_contact_layout_indices(120)]


def _initial_request():
    return {
        "new_chunk": True,
        "state": np.arange(7, dtype=np.float32),
        "images": {"camera_front_rgb_0": np.zeros((8, 8, 3), np.uint8)},
        "prompt": "test",
        "tactiles": {"left": np.zeros((6, 1, 8, 8, 3), np.uint8)},
    }


def test_tactile_update_needs_no_state_or_index_and_preserves_executed_actions():
    wrapper = FakeWrapper()
    policy = FTP1DaimonTactileRTCPolicy(wrapper)
    first = policy.infer(_initial_request())
    executed = np.zeros((13, 120), np.float32)
    executed[:, _active_slots()] = 0.25
    second = policy.infer(
        {
            "new_chunk": False,
            "plan_id": first["plan_id"],
            "tactiles": _initial_request()["tactiles"],
            "rtc_prefix_mask": np.arange(30) < 13,
            "rtc_prefix_actions": executed,
        }
    )
    np.testing.assert_array_equal(second["actions"][:13], executed)
    np.testing.assert_array_equal(second["actions"][13:, _active_slots()], 2)
    inactive = np.ones(120, dtype=bool)
    inactive[_active_slots()] = False
    np.testing.assert_array_equal(second["actions"][:, inactive], 0)
    assert second["plan_id"] == first["plan_id"]
    assert second["prediction_from"] == 13
    assert second["contact_states"].shape == (30, 2)
    assert second["joint_gripper_actions"].shape == (30, 7)
    assert not {"state", "images", "prompt", "action_index"} & wrapper.calls[1].keys()
    assert wrapper.calls[1]["flow_cache"] is wrapper.cache


def test_nonzero_inactive_committed_slots_are_rejected_before_inference():
    wrapper = FakeWrapper()
    policy = FTP1DaimonTactileRTCPolicy(wrapper)
    first = policy.infer(_initial_request())
    executed = np.zeros((13, 120), np.float32)
    executed[:, _active_slots()] = 0.25
    executed[:, 0] = 7
    update = {
        "new_chunk": False,
        "plan_id": first["plan_id"],
        "tactiles": _initial_request()["tactiles"],
        "rtc_prefix_mask": np.arange(30) < 13,
        "rtc_prefix_actions": executed,
    }
    with pytest.raises(ValueError, match="inactive action dimensions"):
        policy.infer(update)
    assert len(wrapper.calls) == 1
    assert policy._plan_id == first["plan_id"]
    executed[:, 0] = 0
    valid = policy.infer(update)
    np.testing.assert_array_equal(valid["actions"][:13], executed)


def test_wrapper_outputs_cannot_activate_inactive_action_slots():
    wrapper = FakeWrapper()
    wrapper.infer_tactile_rtc = lambda **kwargs: (np.ones((30, 120), np.float32), wrapper.cache)
    result = FTP1DaimonTactileRTCPolicy(wrapper).infer(_initial_request())
    inactive = np.ones(120, dtype=bool)
    inactive[_active_slots()] = False
    np.testing.assert_array_equal(result["actions"][:, inactive], 0)
    np.testing.assert_array_equal(result["actions"][:, _active_slots()], 1)


@pytest.mark.parametrize(
    "bad_update",
    [
        {"state": np.zeros((1, 120))},
        {"action_index": 10},
        {"plan_id": "stale"},
        {"rtc_prefix_mask": np.arange(30) % 2 == 0},
        {"rtc_prefix_mask": np.ones(31, bool)},
    ],
)
def test_invalid_update_does_not_replace_active_plan(bad_update):
    wrapper = FakeWrapper()
    policy = FTP1DaimonTactileRTCPolicy(wrapper)
    first = policy.infer(_initial_request())
    update = {
        "new_chunk": False,
        "plan_id": first["plan_id"],
        "tactiles": _initial_request()["tactiles"],
        "rtc_prefix_mask": np.arange(30) < 13,
        **bad_update,
    }
    with pytest.raises((ValueError, TypeError)):
        policy.infer(update)
    assert len(wrapper.calls) == 1
    assert policy._plan_id == first["plan_id"]


def test_index_drives_prefix_and_terminal_index_returns_previous_plan_without_model_call():
    wrapper = FakeWrapper()
    policy = FTP1DaimonTactileRTCPolicy(wrapper)
    first = policy.infer(_initial_request())
    second = policy.infer(
        {"new_chunk": False, "plan_id": first["plan_id"], "index": 10, "tactiles": _initial_request()["tactiles"]}
    )
    assert second["prediction_from"] == 13
    assert len(wrapper.calls) == 2
    terminal = policy.infer({"new_chunk": False, "plan_id": first["plan_id"], "index": 28})
    assert terminal["prediction_from"] == 30
    assert len(wrapper.calls) == 2
    np.testing.assert_array_equal(terminal["actions"], second["actions"])


def test_wrapper_update_reuses_cached_observation_without_visual_preprocessing():
    wrapper = object.__new__(FTP1InferenceWrapper)
    wrapper.device = torch.device("cpu")
    wrapper.skip_normalization = True
    wrapper.domain_name = "daimon"
    wrapper.num_inference_steps = 10
    wrapper.model_config = SimpleNamespace(use_tactile_input=True, action_dim=120, action_horizon=30)
    wrapper.model = SimpleNamespace(config=SimpleNamespace(tactile_rtc=True, action_horizon=30), action_dim=120)
    wrapper.tactile_key_shape_map = {"left_left_defm": (6, 1, 8, 8, 3)}
    wrapper._tokenize_prompt = lambda text: (np.zeros(2, np.int64), np.ones(2, bool))
    calls = []

    def sample_actions(device, observation, **kwargs):
        calls.append((observation, kwargs))
        result = torch.zeros(1, 30, 120)
        if kwargs["return_flow_cache"]:
            return result, SimpleNamespace(observation=observation)
        return result

    wrapper.model.sample_actions = sample_actions
    tactile = {"left_left_defm": np.zeros((6, 1, 8, 8, 3), np.float32)}
    _, cache = wrapper.infer_tactile_rtc(
        images={"camera_front_rgb_0": np.zeros((8, 8, 3), np.uint8)},
        state=np.zeros((1, 120), np.float32),
        prompt="test",
        tactiles=tactile,
        tactile_function_areas={"left_left_defm": [0]},
        tactile_sensors={"left_left_defm": "daimon"},
        action_mask=np.ones((1, 30, 120), np.float32),
    )
    wrapper.build_observation = lambda **kwargs: pytest.fail("Update must not rebuild visual/state observation")
    wrapper.infer_tactile_rtc(
        tactiles={key: value + 1 for key, value in tactile.items()},
        flow_cache=cache,
        rtc_prefix_actions=np.zeros((30, 120), np.float32),
        rtc_prefix_mask=np.arange(30) < 13,
    )
    assert calls[0][0].index is None
    assert calls[1][0].state is cache.observation.state
    assert calls[1][0].tactiles["left_left_defm"].eq(1).all()
