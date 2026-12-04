"""Execute one v17 chunk. Only the control thread owns the cursor and writes to the driver."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ControlFrame:
    """Feedback after completed commands, and the latest causal tactile histories."""

    plan_id: str
    completed: int
    width_mm: float
    feedback_ns: int
    left_ns: int
    right_ns: int
    tactiles: dict


@dataclass(frozen=True)
class DispatchAck:
    """Both openings use the same pre-command limiter state. Only width_mm is issued."""

    width_mm: float
    limited_base_mm: float
    issued_ns: int


def _repair_steps(reply, horizon, contact_mode):
    states = np.asarray(reply["contact_states"])
    if states.shape != (horizon, 2) or not np.isin(states, (0, 1)).all():
        raise ValueError("Expected binary left/right contact_states for each plan step")
    return states.any(axis=1) if contact_mode == "any" else states.all(axis=1)


def execute_chunk(policy, robot, repair, *, mm_per_raw_unit: float, rtc_every: int = 10, contact_mode: str = "any"):
    """Run on the single driver thread. robot owns the control clock and performs limit checks.

    start_chunk() -> (cold request, measured g0_mm) from the same sensor snapshot.
    observe(plan_id, k) -> ControlFrame at the next tick, including feedback for k-1.
    dispatch(plan_id, k, joints, target_mm, *, base_mm) -> DispatchAck after one successful issue.
    """
    metadata = policy.get_server_metadata()
    if not metadata.get("gripper_repair"):
        raise ValueError("Start the v17 server with --gripper-repair")
    if not np.isfinite(mm_per_raw_unit) or mm_per_raw_unit <= 0 or rtc_every < 1:
        raise ValueError("Need a positive calibrated mm_per_raw_unit and RTC interval")
    if contact_mode not in ("any", "both"):
        raise ValueError("contact_mode must be 'any' or 'both'")
    horizon = metadata["action_horizon"]
    dim = metadata["action_dim"]
    slot = metadata["gripper_slot"]
    delay = metadata["rtc_prefix_steps"]
    initial, g0_mm = robot.start_chunk()
    if not np.isfinite(g0_mm):
        raise ValueError("Missing measured chunk-start width")
    cold = policy.infer({**initial, "new_chunk": True})
    plan_id = cold["plan_id"]
    vlm = np.array(cold["gripper_vlm"], copy=True)
    reference = np.array(cold["actions"], copy=True)
    joints = np.array(cold["joint_gripper_actions"][:, :6], copy=True)
    repair_steps = _repair_steps(cold, horizon, contact_mode)
    if reference.shape != (horizon, dim) or joints.shape != (horizon, 6):
        raise ValueError("Unexpected cold plan layout")
    # reference uses native CSV units. All alignment, repair and limit feedback use mm.
    aligned_mm = reference[:, slot].astype(np.float64) * mm_per_raw_unit
    touch_since_anchor = 0.0
    pending = None
    rtc_available = True
    last_issue_ns = 0
    last_left_ns = last_right_ns = 0
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="daimon-rtc") as worker:
        for k in range(horizon):
            frame = robot.observe(plan_id, k)
            now = time.monotonic_ns()
            if (
                frame.plan_id != plan_id
                or frame.completed != k
                or not np.isfinite(frame.width_mm)
                or not last_issue_ns <= frame.feedback_ns <= now
                or not last_left_ns <= frame.left_ns <= now
                or not last_right_ns <= frame.right_ns <= now
            ):
                raise ValueError("Feedback/touch does not match the next unsent control step")
            last_left_ns, last_right_ns = frame.left_ns, frame.right_ns
            if k:
                reference[k - 1, slot] = (frame.width_mm - g0_mm) / mm_per_raw_unit
            if rtc_available and pending is None and k and k % rtc_every == 0 and k + delay < horizon:
                frozen_until = k + delay
                # Own the snapshot: camera buffers and the live plan advance while infer() runs.
                prefix = reference[:frozen_until].copy()
                prefix[k:, slot] = reference[k - 1, slot]
                request = {
                    "new_chunk": False,
                    "plan_id": plan_id,
                    "index": k,
                    "rtc_prefix_actions": prefix,
                    "tactiles": {key: np.array(value, copy=True) for key, value in frame.tactiles.items()},
                }
                pending = worker.submit(policy.infer, request)

            # When RTC is in flight, run contact-enabled repair on the old plan.
            # Its inputs (chunk VLM, current touch) are also valid after handoff.
            delta_mm = None
            if pending is not None and not pending.done() and repair_steps[k]:
                delta_mm = repair.predict_mm(vlm, frame.tactiles)
            if pending is not None and pending.done():
                try:
                    result = pending.result()
                except Exception:
                    logger.exception("RTC request failed; finish this chunk on the active plan")
                    rtc_available = False
                else:
                    if (
                        result["plan_id"] != plan_id
                        or result["prediction_from"] != frozen_until
                        or result["actions"].shape != (horizon, dim)
                        or result["joint_gripper_actions"].shape != (horizon, 7)
                    ):
                        raise ValueError("Mismatched RTC reply")
                    repair_steps = _repair_steps(result, horizon, contact_mode)
                    # a=k-1 can fall beyond the requested prefix if RTC is late.
                    # Read the unmodified returned plan, including its actual clamped prefix.
                    d_rtc = result["actions"][:, slot].astype(np.float64) * mm_per_raw_unit
                    offset = (frame.width_mm - g0_mm) - d_rtc[k - 1]
                    aligned_mm[k:] = d_rtc[k:] + offset
                    reference[k:] = result["actions"][k:]
                    reference[k:, slot] = aligned_mm[k:] / mm_per_raw_unit
                    joints[k:] = result["joint_gripper_actions"][k:, :6]
                    touch_since_anchor = 0.0
                    logger.info(
                        "RTC handoff plan=%s first_unsent=%d frozen_until=%d feedback_ns=%d offset_mm=%.4f",
                        plan_id,
                        k,
                        frozen_until,
                        frame.feedback_ns,
                        offset,
                    )
                pending = None
            if not repair_steps[k]:
                delta_mm = 0.0
            elif delta_mm is None:
                delta_mm = repair.predict_mm(vlm, frame.tactiles)
            base_mm = g0_mm + aligned_mm[k]
            correction = touch_since_anchor + delta_mm
            target_mm = base_mm + correction
            if not np.isfinite(joints[k]).all() or not np.isfinite(target_mm):
                raise ValueError("Nonfinite control target")
            ack = robot.dispatch(plan_id, k, joints[k].copy(), target_mm, base_mm=base_mm)
            if (
                not np.isfinite(ack.width_mm)
                or not np.isfinite(ack.limited_base_mm)
                or not max(last_issue_ns, frame.feedback_ns, frame.left_ns, frame.right_ns)
                <= ack.issued_ns
                <= time.monotonic_ns()
            ):
                raise ValueError("Invalid driver acknowledgement")
            last_issue_ns = ack.issued_ns
            # Keep only the requested correction supported by the limited command.
            # A clipped nominal plan alone must never create a correction of its own.
            touch_since_anchor = float(
                np.clip(ack.width_mm - ack.limited_base_mm, min(0.0, correction), max(0.0, correction))
            )
    return plan_id
