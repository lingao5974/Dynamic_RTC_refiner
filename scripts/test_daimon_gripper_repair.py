from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
from openpi_client import daimon_rtc_execution as execution
import pytest
import torch

from openpi.models_pytorch.daimon_gripper_repair import CONTRACT
from openpi.models_pytorch.daimon_gripper_repair import GripperRepair
from openpi.policies.daimon_tactile_rtc_policy import FTP1DaimonTactileRTCPolicy
from scripts.train_daimon_gripper_repair import PairedChunk


class Harness:
    """Real policy + execution loop with a latency-controlled fake DiT and driver."""

    def __init__(self, monkeypatch, *, switch=13, flat=False, delta=0.0, clip=None):
        self.switch = switch
        self.flat = flat
        self.delta = delta
        self.clip = clip
        self.calls = []
        self.contact_scores = np.ones((3, 30, 2), np.float32)
        self.repair_calls = []
        self.targets = []
        self.accepted = []
        self.measured = {}
        self.release = Event()
        self.second_release = Event()
        self.finished = Event()
        self.second_finished = Event()
        self.cache = SimpleNamespace(vlm_cache=SimpleNamespace(pooled_hidden=torch.ones(1, 4)))
        self.policy = FTP1DaimonTactileRTCPolicy(self, gripper_repair=True)
        self.policy.get_server_metadata = lambda: {
            "gripper_repair": True,
            "action_horizon": 30,
            "action_dim": 120,
            "rtc_prefix_steps": 3,
            "gripper_slot": 92,
        }
        events = iter((self.finished, self.second_finished))

        class ObservableWorker(ThreadPoolExecutor):
            def submit(self, *args, **kwargs):
                task = super().submit(*args, **kwargs)
                done = next(events)
                task.add_done_callback(lambda _: done.set())
                return task

        monkeypatch.setattr(execution, "ThreadPoolExecutor", ObservableWorker)

    def get_action_dim(self):
        return 120

    def get_action_horizon(self):
        return 30

    def infer_tactile_rtc(self, **kwargs):
        self.calls.append(kwargs)
        actions = np.zeros((30, 120), np.float32)
        actions[:, -2:] = self.contact_scores[len(self.calls) - 1]
        actions[:, 57] = np.arange(30)
        # Native raw representation is 1/1000 of the mm values used by the driver.
        actions[:, 92] = -0.001
        if "flow_cache" in kwargs:
            gate = self.release if len(self.calls) == 2 else self.second_release
            assert gate.wait(5)
            np.testing.assert_array_equal(
                kwargs["tactiles"]["left_left_defm"][-1, 0], 10 if len(self.calls) == 2 else 20
            )
            actions[13:, 92] = (-np.arange(2, 19) + int(self.flat)) / 1000
            actions[13:, 57] += len(self.calls)
        return actions, self.cache

    def start_chunk(self):
        state = np.zeros(7, np.float32)
        state[-1] = 0.020
        self.tactile = {key: np.zeros((6, 1, 1, 1, 3), np.uint8) for key in ("left_left_defm", "left_right_defm")}
        return {"images": {}, "state": state, "tactiles": self.tactile, "prompt": "test"}, 20.0

    def observe(self, plan_id, k):
        if k == self.switch:
            self.release.set()
            assert self.finished.wait(5)
        if k == 23:
            self.second_release.set()
            assert self.second_finished.wait(5)
        for images in self.tactile.values():
            images.fill(k)
        now = time.monotonic_ns()
        width = self.measured.get(k, self.accepted[-1] if k else 20.0)
        return execution.ControlFrame(plan_id, k, width, now, now, now, self.tactile)

    def dispatch(self, plan_id, k, joints, target_mm, *, base_mm):
        assert len(self.targets) == k
        self.targets.append((joints, target_mm))
        applied = self.clip(k, target_mm) if self.clip else target_mm
        self.accepted.append(applied)
        limited_base = self.clip(k, base_mm) if self.clip else base_mm
        return execution.DispatchAck(applied, limited_base, time.monotonic_ns())

    def predict_mm(self, vlm, tactile):
        assert np.array_equal(vlm, np.ones(4))
        # Corrections continue even while the RPC is blocked.
        k = int(tactile["left_left_defm"][-1, 0, 0, 0, 0])
        assert len(self.targets) == k
        self.repair_calls.append(k)
        return -1.0 if 10 <= k < self.switch else self.delta if k == self.switch else 0.0

    def run(self, contact_mode="any"):
        execution.execute_chunk(self.policy, self, self, mm_per_raw_unit=1000, contact_mode=contact_mode)
        return np.asarray([width for _, width in self.targets])


@pytest.mark.parametrize(
    ("flat", "delta", "expected"),
    [
        (False, 0.0, [13.0, 12.0]),
        (False, -0.2, [12.8, 11.8]),
        (True, 0.0, [14.0, 13.0]),
    ],
)
def test_handoff_uses_actual_prefix_and_original_g0(monkeypatch, flat, delta, expected):
    h = Harness(monkeypatch, flat=flat, delta=delta)
    h.measured[13] = 14.0
    widths = h.run()
    prefix = h.calls[1]["rtc_prefix_actions"]
    assert h.calls[1]["flow_cache"] is h.cache
    np.testing.assert_allclose(prefix[9:13, 92] * 1000, -1)
    np.testing.assert_array_equal(prefix[:13, 57], np.arange(13))
    offset = (14 - 20) - prefix[12, 92] * 1000
    assert offset == pytest.approx(-5)
    if not flat:
        np.testing.assert_allclose(np.array([-2.0, -3.0]) + offset, [-7.0, -8.0])
    np.testing.assert_allclose(widths[10:13], [18, 17, 16], atol=1e-6)
    np.testing.assert_allclose(widths[13:15], expected, atol=1e-6)
    assert h.targets[12][0][0] == 12
    assert h.targets[13][0][0] == 15


def test_early_reply_switches_at_first_unsent_step(monkeypatch):
    h = Harness(monkeypatch, switch=11)
    h.measured[11] = 15.0
    widths = h.run()
    # The returned plan still has two held gripper references at 11 and 12.
    np.testing.assert_allclose(widths[11:14], [15.0, 15.0, 14.0], atol=1e-6)


def test_late_reply_skips_issued_frames_and_anchors_at_actual_cursor(monkeypatch):
    h = Harness(monkeypatch, switch=16)
    h.measured[16] = 11.0
    widths = h.run()
    # Real anchor = index 15, where returned d=-4; index 16 has d=-5.
    np.testing.assert_allclose(widths[16:18], [10.0, 9.0], atol=1e-6)
    np.testing.assert_array_equal([j[0] for j, _ in h.targets[:16]], np.arange(16))
    assert h.targets[16][0][0] == 18
    assert len(widths) == 30


def test_second_handoff_absorbs_previous_touch_and_clears_the_accumulator(monkeypatch):
    h = Harness(monkeypatch, delta=-0.2)
    h.measured.update({13: 14.0, 23: 8.5})
    widths = h.run()
    # Second RTC uses actual reference at index 19, held through 22.
    held = h.calls[2]["rtc_prefix_actions"][22, 92] * 1000
    np.testing.assert_allclose(widths[23:25], 8.5 + np.array([-12.0, -13.0]) - held, atol=1e-6)


def test_driver_limits_do_not_accumulate_blocked_touch(monkeypatch):
    h = Harness(monkeypatch, delta=-0.2, clip=lambda k, width: max(width, 12.9) if k == 13 else width)
    h.measured[13] = 14.0
    widths = h.run()
    np.testing.assert_allclose(widths[13:15], [12.8, 11.9], atol=1e-6)


def test_saturated_base_and_repair_leave_no_unexecuted_delta(monkeypatch):
    # Both 13 and 12.8 are above the driver's reachable width at this tick.
    h = Harness(monkeypatch, delta=-0.2, clip=lambda k, w: min(w, 12.5) if k == 13 else w)
    h.measured[13] = 14.0
    widths = h.run()
    assert h.accepted[13] == pytest.approx(12.5)
    assert widths[14] == pytest.approx(12.0)


def test_out_of_order_feedback_fails_before_dispatch(monkeypatch):
    h = Harness(monkeypatch)
    read = h.observe
    h.observe = lambda plan_id, k: replace(read(plan_id, k), completed=k + 1)
    with pytest.raises(ValueError, match="control step"):
        h.run()
    assert not h.targets


@pytest.mark.parametrize(
    ("mode", "expected_steps"),
    [("any", [8, 9, 10, 12, 13, 15]), ("both", [10, 13])],
)
def test_repair_follows_current_plan_contact_at_dispatch(monkeypatch, mode, expected_steps):
    h = Harness(monkeypatch, delta=-0.2)
    cold, updated, _ = h.contact_scores
    h.contact_scores.fill(0)
    cold[8:13] = [[0.6, 0.4], [0.49, 0.5], [0.5, 0.5], [0, 0], [0, 1]]
    cold[14] = [1, 1]
    updated[13] = [1, 1]
    updated[15] = [1, 0]
    h.measured[13] = 14.0
    widths = h.run(mode)
    assert h.repair_calls == expected_steps
    # Touch at step 10 tightened by 1 mm. Step 11 has no contact and retains it.
    np.testing.assert_allclose(widths[10:12], [18.0, 18.0], atol=1e-6)
    # Handoff switches contact and plan together; zero new delta at step 14.
    np.testing.assert_allclose(widths[13:15], [12.8, 11.8], atol=1e-6)


@pytest.mark.parametrize("updated_contact", [0, 1])
def test_rtc_reply_during_repair_uses_new_gate_once(monkeypatch, updated_contact):
    h = Harness(monkeypatch, switch=14)
    h.contact_scores[1, 13] = updated_contact
    h.measured[13] = 14.0
    predict = h.predict_mm

    def complete_rtc_while_predicting(vlm, tactile):
        delta = predict(vlm, tactile)
        if h.repair_calls[-1] == 13:
            h.release.set()
            assert h.finished.wait(5)
        return delta

    h.predict_mm = complete_rtc_while_predicting
    widths = h.run()
    assert h.repair_calls.count(13) == 1
    assert widths[13] == pytest.approx(13.0 - updated_contact)


def test_paired_labels_and_independent_head(tmp_path):
    path = tmp_path / "chunk.npz"
    fields = {
        "vlm": np.ones(8),
        "tactile_rgb": np.zeros((2, 2, 224, 224, 3), np.uint8),
        "step": np.array([13, 14]),
        "left_ns": np.array([99, 100]),
        "right_ns": np.array([98, 100]),
        "vlm_ns": np.array(0),
        "dispatch_ns": np.array([100, 101]),
        "expert_step_mm": np.array([-1.2, -1.0]),
        "base_step_mm": np.array([-1.0, -1.0]),
    }
    np.savez(path, **fields)
    chunk = PairedChunk(path)
    np.testing.assert_allclose(chunk.target, [-0.2, 0], atol=1e-7)
    model = GripperRepair(8)
    y = model(torch.from_numpy(chunk.vlm)[None], torch.from_numpy(chunk.images[:1]))
    assert y.shape == (1,)
    y.sum().backward()
    assert model.head[-1].weight.grad is not None
    ckpt = tmp_path / "head.pt"
    torch.save({"contract": CONTRACT, "vlm_width": 8, "image_size": 224, "weights": model.state_dict()}, ckpt)
    restored = GripperRepair.load(ckpt)
    assert restored.predict_mm(
        chunk.vlm, {k: chunk.images[:, i : i + 1] for i, k in enumerate(("left_left_defm", "left_right_defm"))}
    ) == pytest.approx(y.item(), abs=1e-6)
    fields["left_ns"][0] = 101
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="pre-dispatch"):
        PairedChunk(path)
    del fields["base_step_mm"]
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="base_step_mm"):
        PairedChunk(path)
    torch.save({"output_semantics": "next_pos_minus_current_pos"}, ckpt)
    with pytest.raises(ValueError, match="residual checkpoint"):
        GripperRepair.load(ckpt)
