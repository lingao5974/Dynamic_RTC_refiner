"""Tactile-reactive 90 Hz gripper-position refinement for a coarse FTP1 chunk.

The nominal VTLA remains unchanged at 30 Hz.  This standalone module predicts
only a normalized gripper-position correction.  Outputs keep the complete
fixed 90 Hz timeline; ``action_index`` masks the already-executed prefix rather
than shifting the pending suffix to index zero.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812

from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION


@dataclasses.dataclass(frozen=True)
class FTP1RealtimePlannerConfig:
    """Standalone checkpoint config for the second-stage Transformer."""

    action_dim: int
    action_horizon: int
    vlm_kv_dim: int
    tactile_token_dim: int
    upsample_factor: int = 3
    tactile_history_frames: int = 3
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    mlp_dim: int = 2048
    dropout: float = 0.0
    single_arm_action_rep_dim: int = 48
    action_joint_rep: str = "relative"
    daimon_action_layout_version: str = DAIMON_ACTION_LAYOUT_VERSION
    output_semantics: str = "gripper_position_relative_delta"
    vtla_checkpoint: str = ""
    vtla_num_inference_steps: int | None = None
    vtla_compatibility_fingerprint: str = ""
    vtla_domain_name: str = ""
    architecture_version: int = 3

    def __post_init__(self) -> None:
        positive_fields = {
            "action_dim": self.action_dim,
            "action_horizon": self.action_horizon,
            "vlm_kv_dim": self.vlm_kv_dim,
            "tactile_token_dim": self.tactile_token_dim,
            "upsample_factor": self.upsample_factor,
            "tactile_history_frames": self.tactile_history_frames,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim,
        }
        invalid = [name for name, value in positive_fields.items() if value <= 0]
        if invalid:
            raise ValueError(f"Realtime Transformer config fields must be positive: {invalid}")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.upsample_factor != 3:
            raise ValueError("Daimon realtime Transformer requires upsample_factor=3 for the 30Hz-to-90Hz contract")
        if self.tactile_history_frames < self.upsample_factor:
            raise ValueError(
                "tactile_history_frames must be at least upsample_factor so one complete high-rate "
                "action interval is available"
            )
        if self.output_semantics != "gripper_position_relative_delta":
            raise ValueError("Only gripper_position_relative_delta Transformer checkpoints are supported")
        if self.action_joint_rep != "relative":
            raise ValueError("Realtime gripper checkpoints require action_joint_rep='relative'")
        if self.daimon_action_layout_version != DAIMON_ACTION_LAYOUT_VERSION:
            raise ValueError(
                "Realtime checkpoint Daimon layout mismatch: "
                f"checkpoint={self.daimon_action_layout_version!r}, code={DAIMON_ACTION_LAYOUT_VERSION!r}"
            )
        if self.vtla_num_inference_steps is not None and self.vtla_num_inference_steps <= 0:
            raise ValueError("vtla_num_inference_steps must be positive when recorded")
        if self.architecture_version != 3:
            raise ValueError("Only realtime gripper Transformer architecture_version=3 is supported")

    def create(self) -> "FTP1RealtimePlanner":
        return FTP1RealtimePlanner(
            action_dim=self.action_dim,
            action_horizon=self.action_horizon,
            upsample_factor=self.upsample_factor,
            tactile_history_frames=self.tactile_history_frames,
            vlm_kv_dim=self.vlm_kv_dim,
            tactile_token_dim=self.tactile_token_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            mlp_dim=self.mlp_dim,
            dropout=self.dropout,
        )


@dataclasses.dataclass(frozen=True)
class RealtimePlannerOutput:
    """Fixed-shape planner output suitable for passing between async workers."""

    relative_position: Tensor
    valid_mask: Tensor
    future_steps: Tensor
    action_index: Tensor


@dataclasses.dataclass(frozen=True)
class RealtimePlannerContext:
    """Immutable, normalized data produced once per nominal VLA chunk."""

    nominal_actions: Tensor
    vlm_key: Tensor
    vlm_value: Tensor
    vlm_pad_mask: Tensor


def _as_batched_index(action_index: int | Tensor, *, batch_size: int, device: torch.device) -> Tensor:
    index = torch.as_tensor(action_index, dtype=torch.long, device=device)
    if index.ndim == 0:
        index = index.expand(batch_size)
    if index.shape != (batch_size,):
        raise ValueError(f"action_index must be scalar or shape ({batch_size},), got {tuple(index.shape)}")
    return index


def mask_executed_high_rate_prefix(
    values: Tensor,
    action_index: int | Tensor,
    *,
    upsample_factor: int,
) -> tuple[Tensor, Tensor]:
    """Keep the absolute 90 Hz timeline and zero steps before ``action_index``.

    For a 3x rate conversion, ``action_index=8`` masks positions ``[0, 24)``.
    No values are shifted, so absolute time indices remain stable across
    repeated realtime refinements of the same VTLA chunk.
    """
    if values.ndim < 2:
        raise ValueError(f"values must have at least two dimensions, got {tuple(values.shape)}")
    if upsample_factor <= 0:
        raise ValueError("upsample_factor must be positive")

    batch_size, high_rate_horizon = values.shape[:2]
    if high_rate_horizon % upsample_factor != 0:
        raise ValueError(
            f"high-rate horizon {high_rate_horizon} must be divisible by upsample_factor={upsample_factor}"
        )
    index = _as_batched_index(action_index, batch_size=batch_size, device=values.device)
    max_action_index = high_rate_horizon // upsample_factor
    if torch.any((index < 0) | (index > max_action_index)):
        raise ValueError(f"action_index must be in [0, {max_action_index}]")

    absolute_ids = torch.arange(high_rate_horizon, device=values.device)[None, :]
    valid_mask = absolute_ids >= index[:, None] * upsample_factor
    expanded_shape = (batch_size, high_rate_horizon, *([1] * (values.ndim - 2)))
    expanded_valid = valid_mask.reshape(expanded_shape).expand_as(values)
    if values.dtype == torch.bool:
        masked = values & expanded_valid
    else:
        masked = values * expanded_valid.to(dtype=values.dtype)
    return masked, valid_mask


def reshape_realtime_tactile_tokens(
    tactile_tokens: Tensor,
    tactile_pad_mask: Tensor | None,
    *,
    tokens_per_frame: int,
) -> tuple[Tensor, Tensor | None]:
    """Restore the explicit tactile-history axis expected by the Transformer."""
    if tokens_per_frame <= 0:
        raise ValueError("tokens_per_frame must be positive")
    if tactile_tokens.ndim != 3 or tactile_tokens.shape[1] % tokens_per_frame != 0:
        raise ValueError(
            f"Encoded tactile shape {tuple(tactile_tokens.shape)} is incompatible with "
            f"tokens_per_frame={tokens_per_frame}"
        )
    batch_size, flat_tokens, token_dim = tactile_tokens.shape
    history = flat_tokens // tokens_per_frame
    tactile_tokens = tactile_tokens.reshape(batch_size, history, tokens_per_frame, token_dim)
    if tactile_pad_mask is not None:
        tactile_pad_mask = tactile_pad_mask.reshape(batch_size, history, tokens_per_frame)
    return tactile_tokens, tactile_pad_mask


def mask_nominal_actions(nominal_actions: Tensor, action_mask: Tensor | None) -> Tensor:
    """Zero VTLA action slots that were not supervised, only for the realtime module."""
    if not isinstance(nominal_actions, Tensor) or nominal_actions.ndim != 3:
        raise ValueError("nominal_actions must be a tensor with shape (B, horizon, action_dim)")
    if not torch.isfinite(nominal_actions).all():
        raise FloatingPointError("nominal_actions contains NaN or infinity")
    if action_mask is None:
        return nominal_actions
    mask = torch.as_tensor(action_mask, device=nominal_actions.device)
    if mask.shape != nominal_actions.shape:
        raise ValueError(
            f"action_mask shape {tuple(mask.shape)} must match nominal_actions shape {tuple(nominal_actions.shape)}"
        )
    if mask.is_floating_point() and not torch.isfinite(mask).all():
        raise FloatingPointError("action_mask contains NaN or infinity")
    return torch.where(mask.to(dtype=torch.bool), nominal_actions, torch.zeros_like(nominal_actions))


def compute_vtla_compatibility_fingerprint(
    checkpoint_dir: str | Path,
    *,
    tactile_input_config_file: str | Path | None = None,
) -> str:
    """Hash every VTLA artifact that changes realtime inputs or cached features.

    Labels are relative to the resolved step, so copying an intact checkpoint
    does not change its identity. Contents are streamed so hashing the model
    weights does not allocate another multi-gigabyte host buffer.
    """
    checkpoint_dir = Path(checkpoint_dir)
    paths = [
        checkpoint_dir / "model.safetensors",
        checkpoint_dir / "model_config.json",
        checkpoint_dir / "train_config.json",
        checkpoint_dir / "tactile_input_config_file.json",
    ]
    normalization_dir = checkpoint_dir / "normalization"
    if normalization_dir.is_dir():
        paths.extend(normalization_dir.rglob("*.json"))
    tokenizer_dir = checkpoint_dir / "hpt_tokenizer"
    if tokenizer_dir.is_dir():
        paths.extend(path for path in tokenizer_dir.rglob("*") if path.is_file())
    entries = [
        (path.relative_to(checkpoint_dir).as_posix(), path)
        for path in sorted(
            set(paths),
            key=lambda candidate: candidate.relative_to(checkpoint_dir).as_posix(),
        )
        if path.is_file()
    ]
    if tactile_input_config_file is not None:
        active_tactile_config = Path(tactile_input_config_file)
        if active_tactile_config.is_file():
            entries.append(("active_tactile_input_config.json", active_tactile_config))
    if not entries:
        return ""

    digest = hashlib.sha256()
    for label, path in entries:
        relative_path = label.encode()
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def resolve_realtime_planner_checkpoint(checkpoint_dir: str | Path) -> Path:
    """Resolve either a complete step or the latest complete numeric child."""
    checkpoint_dir = Path(checkpoint_dir)

    def is_complete(path: Path) -> bool:
        return (path / "planner_config.json").is_file() and (path / "planner.safetensors").is_file()

    if is_complete(checkpoint_dir):
        return checkpoint_dir
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Realtime gripper checkpoint directory not found: {checkpoint_dir}")
    steps = [path for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit() and is_complete(path)]
    if not steps:
        raise FileNotFoundError(f"No complete realtime gripper checkpoint found in {checkpoint_dir}")
    return max(steps, key=lambda path: int(path.name))


def load_realtime_planner(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device,
) -> tuple["FTP1RealtimePlanner", FTP1RealtimePlannerConfig, Path]:
    """Load the independently trained Transformer without modifying the VTLA model."""
    import safetensors.torch

    resolved = resolve_realtime_planner_checkpoint(checkpoint_dir)
    with (resolved / "planner_config.json").open() as file:
        config_dict = json.load(file)
    if int(config_dict.get("architecture_version", 1)) != 3:
        raise RuntimeError(
            "Realtime gripper checkpoint does not use the fixed-timeline prefix-mask contract; "
            "retrain it with architecture_version=3"
        )
    config = FTP1RealtimePlannerConfig(**config_dict)
    planner = config.create().to(device)
    state_dict = safetensors.torch.load_file(resolved / "planner.safetensors", device=str(device))
    planner.load_state_dict(state_dict, strict=True)
    planner.eval()
    return planner, config, resolved


class FTP1RealtimePlanner(nn.Module):
    """Transformer decoder that predicts a high-rate gripper-position delta."""

    def __init__(
        self,
        *,
        action_dim: int,
        action_horizon: int,
        upsample_factor: int,
        tactile_history_frames: int,
        vlm_kv_dim: int,
        tactile_token_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if action_horizon <= 0 or upsample_factor <= 0:
            raise ValueError("action_horizon and upsample_factor must be positive")
        if upsample_factor != 3:
            raise ValueError("Daimon realtime Transformer requires upsample_factor=3 for the 30Hz-to-90Hz contract")
        if tactile_history_frames <= 0:
            raise ValueError("tactile_history_frames must be positive")
        if tactile_history_frames < upsample_factor:
            raise ValueError(
                "tactile_history_frames must be at least upsample_factor so one complete high-rate "
                "action interval is available"
            )

        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.upsample_factor = upsample_factor
        self.tactile_history_frames = tactile_history_frames
        self.max_high_rate_horizon = action_horizon * upsample_factor
        self.num_heads = num_heads

        self.vlm_kv_proj = nn.Sequential(nn.LayerNorm(vlm_kv_dim * 2), nn.Linear(vlm_kv_dim * 2, hidden_dim))
        self.tactile_proj = nn.Sequential(nn.LayerNorm(tactile_token_dim), nn.Linear(tactile_token_dim, hidden_dim))
        self.state_proj = nn.Sequential(nn.LayerNorm(action_dim), nn.Linear(action_dim, hidden_dim))
        self.action_proj = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.coarse_position = nn.Embedding(action_horizon, hidden_dim)
        self.substep_position = nn.Embedding(upsample_factor, hidden_dim)
        self.tactile_time = nn.Embedding(tactile_history_frames, hidden_dim)
        # VLM cache, tactile history, current state, and the complete coarse
        # nominal action chunk are distinct decoder-memory sources.  Keep the
        # first three ids stable and append the nominal-chunk id so the mapping
        # remains explicit when inspecting checkpoints.
        self.memory_type = nn.Embedding(4, hidden_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(hidden_dim))
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        causal_mask = torch.triu(
            torch.ones(self.max_high_rate_horizon, self.max_high_rate_horizon, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def _prepare_vlm_memory(self, vlm_key: Tensor, vlm_value: Tensor) -> Tensor:
        if vlm_key.shape != vlm_value.shape or vlm_key.ndim != 4:
            raise ValueError(
                "vlm_key and vlm_value must have matching (B, kv_heads, tokens, head_dim) shapes, "
                f"got {tuple(vlm_key.shape)} and {tuple(vlm_value.shape)}"
            )
        key = vlm_key.transpose(1, 2).flatten(2)
        value = vlm_value.transpose(1, 2).flatten(2)
        projection_dtype = self.vlm_kv_proj[0].weight.dtype
        key = key.to(dtype=projection_dtype)
        value = value.to(dtype=projection_dtype)
        return self.vlm_kv_proj(torch.cat([key, value], dim=-1)) + self.memory_type.weight[0]

    def _prepare_tactile_memory(
        self,
        tactile_tokens: Tensor,
        tactile_pad_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if tactile_tokens.ndim == 3:
            tactile_tokens = tactile_tokens[:, None, :, :]
        if tactile_tokens.ndim != 4:
            raise ValueError(
                "tactile_tokens must have shape (B, history, tokens, dim) or (B, tokens, dim), "
                f"got {tuple(tactile_tokens.shape)}"
            )
        if tactile_tokens.shape[1] < self.tactile_history_frames:
            raise ValueError(
                f"tactile_tokens must contain at least {self.tactile_history_frames} history frames, "
                f"got {tactile_tokens.shape[1]}"
            )

        tactile_tokens = tactile_tokens[:, -self.tactile_history_frames :]
        batch_size, history, tokens_per_frame, _ = tactile_tokens.shape
        if tactile_pad_mask is None:
            tactile_pad_mask = torch.ones(
                batch_size,
                history,
                tokens_per_frame,
                dtype=torch.bool,
                device=tactile_tokens.device,
            )
        else:
            if tactile_pad_mask.ndim == 2:
                tactile_pad_mask = tactile_pad_mask[:, None, :]
            tactile_pad_mask = tactile_pad_mask[:, -history:].to(dtype=torch.bool, device=tactile_tokens.device)
            if tactile_pad_mask.shape != tactile_tokens.shape[:3]:
                raise ValueError(
                    f"tactile_pad_mask shape {tuple(tactile_pad_mask.shape)} does not match "
                    f"tactile tokens {tuple(tactile_tokens.shape[:3])}"
                )

        # Right-align short histories so the newest frame always uses the final time embedding.
        time_ids = torch.arange(
            self.tactile_history_frames - history,
            self.tactile_history_frames,
            device=tactile_tokens.device,
        )
        tactile_tokens = tactile_tokens.to(dtype=self.tactile_proj[0].weight.dtype)
        tactile_memory = self.tactile_proj(tactile_tokens)
        tactile_memory = tactile_memory + self.tactile_time(time_ids)[None, :, None, :]
        tactile_memory = tactile_memory + self.memory_type.weight[1]
        return tactile_memory.flatten(1, 2), tactile_pad_mask.flatten(1, 2)

    def forward(
        self,
        *,
        vlm_key: Tensor,
        vlm_value: Tensor,
        current_state: Tensor,
        nominal_actions: Tensor,
        tactile_tokens: Tensor,
        action_index: int | Tensor,
        vlm_pad_mask: Tensor | None = None,
        tactile_pad_mask: Tensor | None = None,
        nominal_valid_mask: Tensor | None = None,
    ) -> RealtimePlannerOutput:
        """Predict gripper-position deltas on the fixed high-rate timeline.

        ``action_index`` is the next unexecuted 30 Hz action.  For a 30-frame
        chunk and index 15, the returned tensor remains ``(B, 90, 1)`` while
        positions ``[0, 45)`` are zero and invalid.  Pending positions retain
        their original absolute time indices.
        """
        if nominal_actions.ndim != 3 or nominal_actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(
                f"nominal_actions must have shape (B, {self.action_horizon}, {self.action_dim}), "
                f"got {tuple(nominal_actions.shape)}"
            )
        batch_size = nominal_actions.shape[0]
        if current_state.ndim == 3:
            current_state = current_state[:, -1]
        if current_state.shape != (batch_size, self.action_dim):
            raise ValueError(
                f"current_state must have shape (B, {self.action_dim}) or (B, T, {self.action_dim}), "
                f"got {tuple(current_state.shape)}"
            )
        planner_dtype = self.action_proj[0].weight.dtype
        current_state = current_state.to(dtype=planner_dtype)
        nominal_actions = nominal_actions.to(dtype=planner_dtype)
        if nominal_valid_mask is None:
            nominal_valid_mask = torch.ones(
                batch_size,
                self.action_horizon,
                dtype=torch.bool,
                device=nominal_actions.device,
            )
        else:
            nominal_valid_mask = torch.as_tensor(nominal_valid_mask, device=nominal_actions.device)
            if nominal_valid_mask.shape != (batch_size, self.action_horizon):
                raise ValueError(
                    f"nominal_valid_mask must have shape (B, {self.action_horizon}), "
                    f"got {tuple(nominal_valid_mask.shape)}"
                )
            if nominal_valid_mask.is_floating_point() and not torch.isfinite(nominal_valid_mask).all():
                raise FloatingPointError("nominal_valid_mask contains NaN or infinity")
            nominal_valid_mask = nominal_valid_mask.to(dtype=torch.bool)
        valid_counts = nominal_valid_mask.sum(dim=1)
        expected_valid_mask = (
            torch.arange(self.action_horizon, device=nominal_actions.device)[None, :] < valid_counts[:, None]
        )
        if not torch.equal(nominal_valid_mask, expected_valid_mask):
            raise ValueError("nominal_valid_mask valid actions must form one contiguous prefix")

        index = _as_batched_index(action_index, batch_size=batch_size, device=nominal_actions.device)
        if torch.any((index < 0) | (index > self.action_horizon)):
            raise ValueError(f"action_index must be in [0, {self.action_horizon}]")

        high_rate_position = torch.arange(self.max_high_rate_horizon, device=nominal_actions.device)
        coarse_ids_1d = torch.div(high_rate_position, self.upsample_factor, rounding_mode="floor")
        gather_ids = coarse_ids_1d[None, :].expand(batch_size, -1)
        valid_mask = gather_ids >= index[:, None]
        valid_mask = valid_mask & nominal_valid_mask.gather(1, gather_ids)
        gather_index = gather_ids[:, :, None].expand(-1, -1, self.action_dim)
        nominal_high_rate = nominal_actions.gather(1, gather_index)

        query = self.action_proj(nominal_high_rate)
        query = query + self.coarse_position(gather_ids)
        query = query + self.substep_position(high_rate_position.remainder(self.upsample_factor))[None]
        query = query + self.state_proj(current_state)[:, None, :]

        vlm_memory = self._prepare_vlm_memory(vlm_key, vlm_value)
        if vlm_memory.shape[0] != batch_size:
            raise ValueError("VLM cache batch size does not match nominal_actions")
        if vlm_pad_mask is None:
            vlm_pad_mask = torch.ones(vlm_memory.shape[:2], dtype=torch.bool, device=vlm_memory.device)
        else:
            vlm_pad_mask = vlm_pad_mask.to(dtype=torch.bool, device=vlm_memory.device)
            if vlm_pad_mask.shape != vlm_memory.shape[:2]:
                raise ValueError(
                    f"vlm_pad_mask shape {tuple(vlm_pad_mask.shape)} does not match cache tokens "
                    f"{tuple(vlm_memory.shape[:2])}"
                )

        tactile_memory, tactile_valid = self._prepare_tactile_memory(tactile_tokens, tactile_pad_mask)
        state_memory = self.state_proj(current_state)[:, None, :] + self.memory_type.weight[2]
        coarse_position = torch.arange(self.action_horizon, device=nominal_actions.device)
        nominal_memory = self.action_proj(nominal_actions)
        nominal_memory = nominal_memory + self.coarse_position(coarse_position)[None]
        nominal_memory = nominal_memory + self.memory_type.weight[3]
        pending_nominal_mask = nominal_valid_mask & (coarse_position[None, :] >= index[:, None])
        memory = torch.cat([vlm_memory, tactile_memory, state_memory, nominal_memory], dim=1)
        memory_valid = torch.cat(
            [
                vlm_pad_mask,
                tactile_valid,
                torch.ones(batch_size, 1, dtype=torch.bool, device=nominal_actions.device),
                pending_nominal_mask,
            ],
            dim=1,
        )

        # Mask every executed/padded key while keeping one self-key available
        # for each invalid query.  This avoids all-masked attention rows (NaN)
        # without allowing pending queries to consume the executed prefix.
        tgt_mask = self.causal_mask[None].expand(batch_size, -1, -1).clone()
        tgt_mask |= ~valid_mask[:, None, :]
        invalid_batch, invalid_query = torch.where(~valid_mask)
        tgt_mask[invalid_batch, invalid_query, invalid_query] = False
        tgt_mask = tgt_mask.repeat_interleave(self.num_heads, dim=0)
        decoded = self.decoder(
            query,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=~memory_valid,
        )
        # Do not silently turn numerical failures into a plausible zero-position
        # correction. The trainer performs a DDP-synchronized finite check and
        # inference callers can reject the non-finite result explicitly.
        relative_position = self.output_proj(decoded)
        relative_position = relative_position * valid_mask.unsqueeze(-1).to(relative_position.dtype)
        future_steps = valid_mask.sum(dim=1)
        return RealtimePlannerOutput(relative_position, valid_mask, future_steps, index)

    @staticmethod
    def masked_loss(
        output: RealtimePlannerOutput,
        target_relative_position: Tensor,
        target_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute position-correction MSE over the unexecuted high-rate suffix."""
        if target_relative_position.shape != output.relative_position.shape:
            raise ValueError(
                f"target shape {tuple(target_relative_position.shape)} does not match planner output "
                f"{tuple(output.relative_position.shape)}"
            )
        mask = output.valid_mask.unsqueeze(-1)
        if target_mask is not None:
            if target_mask.ndim == 2:
                target_mask = target_mask.unsqueeze(-1)
            mask = mask & target_mask.to(dtype=torch.bool, device=mask.device)
        mask_f = mask.to(dtype=output.relative_position.dtype)
        squared_error = F.mse_loss(output.relative_position, target_relative_position, reduction="none")
        denominator = mask_f.expand_as(squared_error).sum().clamp(min=1)
        return (squared_error * mask_f).sum() / denominator

    def upsample_nominal_field(
        self,
        nominal_actions: Tensor,
        output: RealtimePlannerOutput,
        *,
        field_index: int,
    ) -> Tensor:
        """Upsample one VTLA field without shifting the absolute chunk timeline."""
        if field_index < 0 or field_index >= self.action_dim:
            raise ValueError(f"field_index must be in [0, {self.action_dim}), got {field_index}")
        high_rate = nominal_actions.repeat_interleave(self.upsample_factor, dim=1)
        masked, _ = mask_executed_high_rate_prefix(
            high_rate[..., field_index : field_index + 1],
            output.action_index,
            upsample_factor=self.upsample_factor,
        )
        return masked * output.valid_mask.unsqueeze(-1).to(masked.dtype)
