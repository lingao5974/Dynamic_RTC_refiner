from types import SimpleNamespace

import numpy as np
import pytest

from scripts.serve_ftp1_daimon_realtime_gripper import RealtimeGripperPolicy


class _FakeWrapper:
    def __init__(self):
        self.started = 0
        self.refined: list[int] = []

    def start_plan(self, request, *, action_mask):
        self.started += 1
        return {"request": request, "mask": action_mask}

    def refine_plan(self, plan, request, *, action_index):
        self.refined.append(action_index)
        valid = np.arange(12) >= action_index * 3
        return SimpleNamespace(
            actions=np.zeros((12, 8), dtype=np.float32),
            valid_mask=valid,
            nominal_gripper_positions=np.zeros(12, dtype=np.float32),
            corrected_gripper_positions=np.zeros(12, dtype=np.float32),
            gripper_position_delta=np.zeros(12, dtype=np.float32),
            action_index=action_index,
            future_steps=int(valid.sum()),
            output_hz=90,
        )


def _observation(**extra):
    obs = {
        "images": {},
        "state": np.zeros((1, 8), dtype=np.float32),
        "tactiles": {},
        "action_mask": np.ones((1, 4, 8), dtype=np.float32),
    }
    obs.update(extra)
    return obs


def test_every_request_runs_realtime_refinement_and_keeps_fixed_timeline() -> None:
    wrapper = _FakeWrapper()
    policy = RealtimeGripperPolicy(wrapper)
    first = policy.infer(_observation(action_index=0, new_chunk=True))
    continued = policy.infer(
        _observation(action_index=2, new_chunk=False, plan_id=first["plan_id"])
    )

    assert wrapper.started == 1
    assert wrapper.refined == [0, 2]
    assert continued["valid_mask"].tolist() == [False] * 6 + [True] * 6
    assert continued["actions"].shape == (12, 8)


def test_continuation_rejects_stale_plan_id() -> None:
    policy = RealtimeGripperPolicy(_FakeWrapper())
    policy.infer(_observation(action_index=0, new_chunk=True))

    with pytest.raises(ValueError, match="stale plan_id"):
        policy.infer(_observation(action_index=1, new_chunk=False, plan_id="old"))
