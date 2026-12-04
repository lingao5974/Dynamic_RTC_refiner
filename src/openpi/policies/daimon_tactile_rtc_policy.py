"""Stateful tactile-only chunk updates for the Daimon websocket protocol."""

import uuid

import numpy as np
from openpi_client import base_policy

from openpi.daimon_action_layout import get_daimon_contact_layout_indices
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices


class FTP1DaimonTactileRTCPolicy(base_policy.BasePolicy):
    def __init__(self, wrapper, *, single_arm_action_rep_dim=48, gripper_repair=False):
        self._gripper_repair = gripper_repair
        self._wrapper = wrapper
        self._single_arm_action_rep_dim = single_arm_action_rep_dim
        self.reset()

    def reset(self):
        self._flow_cache = None
        self._plan_id = None
        self._latest_actions = None
        self._initial_state = None
        self._frozen_until = 0

    def infer(self, obs: dict) -> dict:
        if "action_index" in obs:
            raise ValueError("Use index for RTC progress, not the legacy action_index feature")
        new_chunk = obs.get("new_chunk", self._flow_cache is None)
        if not isinstance(new_chunk, bool | np.bool_):
            raise TypeError("new_chunk must be boolean")
        dim = self._wrapper.get_action_dim()
        horizon = self._wrapper.get_action_horizon()
        index = obs.get("index")
        if index is not None and (
            isinstance(index, bool | np.bool_) or not isinstance(index, int | np.integer) or not 0 <= index < horizon
        ):
            raise ValueError(f"index must be an integer in [0, {horizon})")
        joints, gripper = get_daimon_ftp1_layout_indices(self._single_arm_action_rep_dim, arm_side="left")
        robot_slots = [*joints, *gripper]
        contact_slots = get_daimon_contact_layout_indices(dim)
        active_slots = np.zeros(dim, dtype=bool)
        active_slots[[*robot_slots, *contact_slots]] = True
        committed_prefix = None
        tactile_kwargs = {key: obs.get(key) for key in ("tactiles", "tactile_function_areas", "tactile_sensors")}
        if new_chunk:
            if index not in (None, 0):
                raise ValueError("A new chunk starts at index=0")
            state = np.asarray(obs["state"], np.float32)
            if state.shape in {(7,), (1, 7)}:
                packed = np.zeros((1, dim), np.float32)
                packed[:, robot_slots] = state.reshape(1, 7)
                state = packed
            if state.shape != (1, dim) or not np.isfinite(state).all():
                raise ValueError(f"Initial state must be finite joint/gripper (1,7) or layout (1,{dim})")
            action_mask = np.zeros((1, horizon, dim), np.float32)
            action_mask[:, :, active_slots] = 1
            actions, cache = self._wrapper.infer_tactile_rtc(
                **tactile_kwargs,
                images=obs["images"],
                state=state,
                prompt=str(obs["prompt"]),
                action_mask=action_mask,
                cache_vlm_hidden=self._gripper_repair,
            )
            frozen_until = 0
            plan_id = uuid.uuid4().hex
        else:
            if self._flow_cache is None or obs.get("plan_id") != self._plan_id:
                raise ValueError("Missing or stale plan_id; start a new chunk")
            if any(key in obs for key in ("state", "images", "prompt", "chunk_start_state", "action_mask")):
                raise ValueError("A tactile update reuses the chunk-start state, images, prompt, and layout")
            model_config = getattr(getattr(self._wrapper, "model", None), "config", None)
            prefix_steps = int(getattr(model_config, "tactile_rtc_prefix_steps", 3))
            indexed_mask = (
                None if index is None else np.arange(horizon) < (min(horizon, index + prefix_steps) if index else 0)
            )
            if "rtc_prefix_mask" not in obs and indexed_mask is None:
                raise ValueError("A tactile update requires index or rtc_prefix_mask")
            mask = np.asarray(obs.get("rtc_prefix_mask", indexed_mask))
            if mask.shape != (horizon,) or mask.dtype != np.bool_:
                raise ValueError(f"rtc_prefix_mask must be a boolean vector of length {horizon}")
            frozen_until = int(mask.sum())
            if not 0 < frozen_until <= horizon or not np.array_equal(mask, np.arange(horizon) < frozen_until):
                raise ValueError("RTC mask must be a nonempty contiguous prefix")
            if indexed_mask is not None and not np.array_equal(mask, indexed_mask):
                raise ValueError("RTC prefix mask must match index + tactile_rtc_prefix_steps")
            if frozen_until < self._frozen_until:
                raise ValueError("Committed RTC prefix cannot move backwards")
            prefix = self._latest_actions.copy()
            if "rtc_prefix_actions" in obs:
                supplied = np.asarray(obs["rtc_prefix_actions"], np.float32)
                if supplied.shape not in {(frozen_until, dim), (horizon, dim)} or not np.isfinite(supplied).all():
                    raise ValueError("rtc_prefix_actions must be finite actions in the chunk-start reference")
                if np.any(supplied[:frozen_until, ~active_slots] != 0):
                    raise ValueError("rtc_prefix_actions must keep inactive action dimensions zero")
                prefix[:frozen_until] = supplied[:frozen_until]
            if self._gripper_repair:
                if not index or "rtc_prefix_actions" not in obs:
                    raise ValueError("Gripper repair needs index and the executed prefix in original chunk coordinates")
                # index counts completed steps. Only the unknown gripper references are held.
                prefix[index:frozen_until, gripper[0]] = prefix[index - 1, gripper[0]]
            if frozen_until == horizon:
                # The remaining trajectory is already committed. No denoising
                # or tactile encoding is needed, e.g. index=28 with horizon=30.
                actions, cache = prefix, self._flow_cache
            else:
                actions, cache = self._wrapper.infer_tactile_rtc(
                    **tactile_kwargs,
                    flow_cache=self._flow_cache,
                    rtc_prefix_actions=prefix,
                    rtc_prefix_mask=mask,
                )
            committed_prefix = prefix
            state = self._initial_state
            plan_id = self._plan_id
        actions = np.asarray(actions, np.float32).copy()
        if cache is None or actions.shape != (horizon, dim) or not np.isfinite(actions).all():
            raise ValueError("Invalid cached tactile RTC output")
        actions[:, ~active_slots] = 0
        if committed_prefix is not None:
            actions[:frozen_until] = committed_prefix[:frozen_until]
        probabilities = np.clip(actions[:, contact_slots], 0, 1)
        context = {}
        if self._gripper_repair and new_chunk:
            context["gripper_vlm"] = cache.vlm_cache.pooled_hidden[0].float().cpu().numpy()
        # Commit only after all validation has succeeded.
        self._flow_cache, self._plan_id = cache, plan_id
        self._latest_actions, self._initial_state = actions.copy(), state.copy()
        self._frozen_until = frozen_until
        return {
            **context,
            "actions": actions,
            "plan_id": plan_id,
            "prediction_from": frozen_until,
            "joint_gripper_actions": actions[:, robot_slots] + state[:, robot_slots],
            "contact_probabilities": probabilities,
            "contact_states": (probabilities >= 0.5).astype(np.int32),
        }
