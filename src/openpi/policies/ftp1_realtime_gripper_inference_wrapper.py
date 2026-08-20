"""Opt-in realtime gripper-position refinement layered on an unchanged VTLA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.models_pytorch.ftp1_realtime_gripper_planner import RealtimePlannerContext
from openpi.models_pytorch.ftp1_realtime_gripper_planner import compute_vtla_compatibility_fingerprint
from openpi.models_pytorch.ftp1_realtime_gripper_planner import load_realtime_planner
from openpi.models_pytorch.ftp1_realtime_gripper_planner import mask_nominal_actions
from openpi.models_pytorch.ftp1_realtime_gripper_planner import reshape_realtime_tactile_tokens
from openpi.models_pytorch.ftp1_realtime_gripper_planner import resolve_realtime_planner_checkpoint
from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper


@dataclass(frozen=True)
class RealtimeVTLAPlan:
    """Frozen chunk-start context reused while one nominal plan executes."""

    context: RealtimePlannerContext
    nominal_actions_denormalized: np.ndarray
    action_mask: torch.Tensor | None


@dataclass(frozen=True)
class RealtimeGripperResult:
    """Fixed-timeline corrected actions and the explicit execution mask."""

    actions: np.ndarray
    valid_mask: np.ndarray
    nominal_gripper_positions: np.ndarray
    corrected_gripper_positions: np.ndarray
    gripper_position_delta: np.ndarray
    action_index: int
    future_steps: int
    output_hz: int = 90


def _require_finite(name: str, value: np.ndarray | torch.Tensor) -> None:
    finite = torch.isfinite(value).all() if isinstance(value, torch.Tensor) else np.isfinite(value).all()
    if not bool(finite):
        raise FloatingPointError(f"{name} contains NaN or infinity")


def _validate_action_index(action_index: int, action_horizon: int) -> None:
    if isinstance(action_index, (bool, np.bool_)) or not isinstance(action_index, (int, np.integer)):
        raise TypeError(f"action_index must be an integer, got {type(action_index).__name__}")
    if not 0 <= int(action_index) < action_horizon:
        raise ValueError(f"action_index must be in [0, {action_horizon}), got {action_index}")


def decode_normalized_position_delta(
    vtla: FTP1InferenceWrapper,
    nominal_normalized: np.ndarray,
    normalized_delta: np.ndarray,
    *,
    gripper_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add the correction in normalized space, then decode both trajectories."""
    nominal_normalized = np.asarray(nominal_normalized, dtype=np.float32)
    normalized_delta = np.asarray(normalized_delta, dtype=np.float32)
    if nominal_normalized.ndim != 2:
        raise ValueError("nominal_normalized must have shape (steps, action_dim)")
    if normalized_delta.shape != (nominal_normalized.shape[0],):
        raise ValueError("normalized_delta must contain one value per high-rate step")
    if not 0 <= gripper_index < nominal_normalized.shape[1]:
        raise ValueError(f"gripper_index must be in [0, {nominal_normalized.shape[1]})")
    corrected_normalized = nominal_normalized.copy()
    corrected_normalized[:, gripper_index] += normalized_delta
    nominal_raw = vtla.denormalize_action(nominal_normalized)
    corrected_raw = vtla.denormalize_action(corrected_normalized)
    raw_delta = corrected_raw[:, gripper_index] - nominal_raw[:, gripper_index]
    return nominal_raw, corrected_raw, raw_delta


def encode_realtime_inputs(model, observation):
    """Encode normalized state and tactile history with the frozen VTLA encoders."""
    processed = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    state = processed[4]
    tactile_tokens, tactile_pad_mask = model.embed_tactile(processed[6], processed[7], processed[8])
    if tactile_tokens is None:
        raise ValueError("Realtime gripper inference requires tactile inputs")
    tactile_encoder = getattr(model, "hpt_tactile_encoder", None)
    tokens_per_frame = getattr(tactile_encoder, "total_num_tactile_tokens", None)
    if not tokens_per_frame:
        raise RuntimeError("VTLA tactile encoder does not expose total_num_tactile_tokens")
    tactile_tokens, tactile_pad_mask = reshape_realtime_tactile_tokens(
        tactile_tokens,
        tactile_pad_mask,
        tokens_per_frame=int(tokens_per_frame),
    )
    _require_finite("normalized realtime state", state)
    _require_finite("encoded realtime tactile tokens", tactile_tokens)
    return state, tactile_tokens, tactile_pad_mask


class FTP1RealtimeGripperInferenceWrapper:
    """Compose a frozen VTLA with a separately trained gripper refiner.

    Constructing this wrapper is opt-in.  ``FTP1InferenceWrapper`` and its
    standard ``infer`` method remain the VTLA-only deployment path.
    """

    def __init__(
        self,
        *,
        vtla_checkpoint_dir: str,
        realtime_checkpoint_dir: str,
        domain_name: str = "daimon",
        device: str = "cuda:0",
        num_inference_steps: int = 5,
        tactile_input_config_file: str | None = None,
    ) -> None:
        resolved_realtime = resolve_realtime_planner_checkpoint(realtime_checkpoint_dir)
        vtla_source = vtla_checkpoint_dir
        if str(vtla_checkpoint_dir) == str(realtime_checkpoint_dir):
            vtla_source = str(resolved_realtime)
        self.vtla = FTP1InferenceWrapper(
            checkpoint_dir=vtla_source,
            domain_name=domain_name,
            device=device,
            num_inference_steps=num_inference_steps,
            tactile_input_config_file=tactile_input_config_file,
        )
        self.planner, self.planner_config, self.realtime_ckpt_dir = load_realtime_planner(
            resolved_realtime,
            device=self.vtla.device,
        )
        if self.planner_config.action_dim != self.vtla.get_action_dim():
            raise ValueError("Realtime planner action_dim does not match the VTLA checkpoint")
        if self.planner_config.action_horizon != self.vtla.get_action_horizon():
            raise ValueError("Realtime planner action_horizon does not match the VTLA checkpoint")
        if (
            self.planner_config.vtla_num_inference_steps is not None
            and self.planner_config.vtla_num_inference_steps != self.vtla.num_inference_steps
        ):
            raise ValueError("Realtime checkpoint VTLA denoising-step contract mismatch")
        expected_fingerprint = self.planner_config.vtla_compatibility_fingerprint
        if expected_fingerprint:
            actual_fingerprint = compute_vtla_compatibility_fingerprint(
                self.vtla.ckpt_dir,
                tactile_input_config_file=self.vtla.model_config.tactile_input_config_file,
            )
            if actual_fingerprint != expected_fingerprint:
                raise ValueError("Realtime checkpoint was trained against a different VTLA checkpoint")

        _, gripper_indices = get_daimon_ftp1_layout_indices(
            self.planner_config.single_arm_action_rep_dim,
            arm_side="left",
        )
        self.gripper_index = gripper_indices[0]
        self.vtla.require_normalization(
            ("state", "actions"),
            feature_indices={"actions": self.gripper_index},
            purpose="Realtime gripper-position inference",
        )

    def _build_observation(self, request: dict, *, action_mask: np.ndarray | None):
        return self.vtla.build_observation(
            images=request["images"],
            state=request["state"],
            prompt=request["prompt"],
            tactiles=request.get("tactiles"),
            tactile_function_areas=request.get("tactile_function_areas"),
            tactile_sensors=request.get("tactile_sensors"),
            action_mask=action_mask,
        )

    @torch.no_grad()
    def start_plan(self, request: dict, *, action_mask: np.ndarray | None = None) -> RealtimeVTLAPlan:
        """Run VTLA once and cache its normalized nominal chunk and final VLM K/V."""
        observation = self._build_observation(request, action_mask=action_mask)
        nominal, context = self.vtla.model.sample_actions(
            device=self.vtla.device,
            observation=observation,
            num_steps=self.vtla.num_inference_steps,
            return_realtime_context=True,
        )
        _require_finite("VTLA nominal actions", nominal)
        context = RealtimePlannerContext(
            nominal_actions=mask_nominal_actions(context.nominal_actions, observation.action_masks),
            vlm_key=context.vlm_key,
            vlm_value=context.vlm_value,
            vlm_pad_mask=context.vlm_pad_mask,
        )
        nominal_raw = self.vtla.denormalize_action(context.nominal_actions[0].float().cpu().numpy())
        return RealtimeVTLAPlan(context, nominal_raw, observation.action_masks)

    @torch.no_grad()
    def refine_plan(
        self,
        plan: RealtimeVTLAPlan,
        request: dict,
        *,
        action_index: int,
    ) -> RealtimeGripperResult:
        """Always refine the gripper; mask the absolute timeline before ``action_index``."""
        _validate_action_index(action_index, self.vtla.get_action_horizon())
        observation = self._build_observation(request, action_mask=None)
        current_state, tactile_tokens, tactile_pad_mask = encode_realtime_inputs(self.vtla.model, observation)

        if plan.action_mask is None:
            nominal_valid_mask = torch.ones(
                1,
                self.vtla.get_action_horizon(),
                dtype=torch.bool,
                device=self.vtla.device,
            )
        else:
            nominal_valid_mask = plan.action_mask[:, :, self.gripper_index].to(dtype=torch.bool)
        output = self.planner(
            vlm_key=plan.context.vlm_key,
            vlm_value=plan.context.vlm_value,
            vlm_pad_mask=plan.context.vlm_pad_mask,
            current_state=current_state,
            nominal_actions=plan.context.nominal_actions,
            tactile_tokens=tactile_tokens,
            tactile_pad_mask=tactile_pad_mask,
            action_index=int(action_index),
            nominal_valid_mask=nominal_valid_mask,
        )
        if int(output.future_steps[0].item()) <= 0:
            raise ValueError(f"No executable gripper action remains at action_index={action_index}")
        _require_finite("realtime gripper correction", output.relative_position)

        normalized_nominal = plan.context.nominal_actions.repeat_interleave(
            self.planner_config.upsample_factor,
            dim=1,
        )[0].float().cpu().numpy()
        nominal_raw, corrected_raw, delta = decode_normalized_position_delta(
            self.vtla,
            normalized_nominal,
            output.relative_position[0, :, 0].float().cpu().numpy(),
            gripper_index=self.gripper_index,
        )
        valid_mask = output.valid_mask[0].cpu().numpy().astype(np.bool_)
        actions = corrected_raw.astype(np.float32, copy=True)
        actions[~valid_mask] = 0.0
        nominal_gripper = nominal_raw[:, self.gripper_index].copy()
        corrected_gripper = corrected_raw[:, self.gripper_index].copy()
        delta = delta.copy()
        nominal_gripper[~valid_mask] = 0.0
        corrected_gripper[~valid_mask] = 0.0
        delta[~valid_mask] = 0.0
        _require_finite("corrected realtime actions", actions)
        return RealtimeGripperResult(
            actions=actions,
            valid_mask=valid_mask,
            nominal_gripper_positions=nominal_gripper,
            corrected_gripper_positions=corrected_gripper,
            gripper_position_delta=delta,
            action_index=int(action_index),
            future_steps=int(output.future_steps[0].item()),
        )

    @torch.no_grad()
    def infer_with_metadata(
        self,
        request: dict,
        *,
        action_index: int = 0,
        action_mask: np.ndarray | None = None,
    ) -> RealtimeGripperResult:
        """Convenience one-shot path; continuations should reuse ``start_plan`` output."""
        plan = self.start_plan(request, action_mask=action_mask)
        return self.refine_plan(plan, request, action_index=action_index)

    def get_action_horizon(self) -> int:
        return self.vtla.get_action_horizon()

    def get_max_output_steps(self) -> int:
        return self.vtla.get_action_horizon() * self.planner_config.upsample_factor
