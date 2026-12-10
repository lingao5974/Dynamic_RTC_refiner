"""Single-frame, two-view tactile prediction of pos[t+1] - pos[t].

The encoder architecture is reused from FTP1's tactile branch. Every instance
starts with independent random weights; no VTLA or T3 checkpoint is loaded.
VTLA's desired contact state (1, 1) is an external enable condition, not an
extra model input. Optional prompt conditioning adds a trainable projection of
independent frozen text embeddings. ``forward`` predicts scaled deltas for training, while
``predict_delta`` and ``predict_images`` return deltas in the original pos unit.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from openpi.models_pytorch.t3_tactile_encoder import TransformerTrunk
from openpi.models_pytorch.t3_tactile_encoder import ViTEncoder

CHECKPOINT_FORMAT_VERSION = 3


@dataclasses.dataclass(frozen=True)
class TactileGripperDeltaConfig:
    image_size: int = 224
    patch_size: int = 16
    embed_dim: int = 768
    num_heads: int = 12
    encoder_depth: int = 3
    trunk_depth: int = 9
    mlp_ratio: float = 4.0
    head_dims: tuple[int, ...] = (256, 64)
    dropout: float = 0.1
    delta_scale: float = 1000.0
    sample_rate_hz: float = 60.0
    output_semantics: str = "next_pos_minus_current_pos"
    text_embed_dim: int = 0
    text_projection_dim: int = 128
    vlm_embed_dim: int = 0
    vlm_projection_dim: int = 768

    def __post_init__(self) -> None:
        for name in ("image_size", "patch_size", "embed_dim", "num_heads", "encoder_depth", "trunk_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.text_embed_dim, bool) or not isinstance(self.text_embed_dim, int) or self.text_embed_dim < 0:
            raise ValueError("text_embed_dim must be a nonnegative integer")
        if (
            isinstance(self.text_projection_dim, bool)
            or not isinstance(self.text_projection_dim, int)
            or self.text_projection_dim < 1
        ):
            raise ValueError("text_projection_dim must be a positive integer")
        if isinstance(self.vlm_embed_dim, bool) or not isinstance(self.vlm_embed_dim, int) or self.vlm_embed_dim < 0:
            raise ValueError("vlm_embed_dim must be a nonnegative integer")
        if (
            not isinstance(self.vlm_projection_dim, int)
            or isinstance(self.vlm_projection_dim, bool)
            or self.vlm_projection_dim < 1
        ):
            raise ValueError("vlm_projection_dim must be a positive integer")
        if self.text_embed_dim and self.vlm_embed_dim:
            raise ValueError("Choose prompt OR VLM conditioning, not both")
        if self.image_size % self.patch_size or self.embed_dim % self.num_heads:
            raise ValueError("image_size must divide by patch_size, and embed_dim by num_heads")
        if not self.head_dims or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in self.head_dims):
            raise ValueError("head_dims must contain positive integers")
        for name in ("mlp_ratio", "delta_scale", "sample_rate_hz"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.output_semantics != "next_pos_minus_current_pos":
            raise ValueError("Only next_pos_minus_current_pos is supported")

    @classmethod
    def from_dict(cls, values: dict) -> TactileGripperDeltaConfig:
        values = dict(values)
        if "head_dims" in values:
            values["head_dims"] = tuple(values["head_dims"])
        return cls(**values)


class TactileGripperDelta(nn.Module):
    """Shared fresh ViT for left/right RGB images, followed by a regression MLP.

    Inputs: left and right float32 tensors (B, 3, image_size, image_size),
    RGB in [0, 1]. Output: (B, 1), in delta_scale times the original pos unit.
    Left/right retain their identity through ordered feature concatenation.
    Prompt models concatenate a projected raw text embedding before the head.
    """

    def __init__(self, config: TactileGripperDeltaConfig | None = None) -> None:
        super().__init__()
        self.config = config or TactileGripperDeltaConfig()
        cfg = self.config
        self.encoder = ViTEncoder(
            tokenizer_name="gripper_delta",
            sensor_name="daimon",
            img_size=(cfg.image_size, cfg.image_size),
            patch_size=cfg.patch_size,
            in_chans=3,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            depth=cfg.encoder_depth,
            load_t3_pretrained_checkpoint=False,
        )
        self.trunk = TransformerTrunk(
            embed_dim=cfg.embed_dim,
            depth=cfg.trunk_depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            pooling_type="cls",
            load_t3_pretrained_checkpoint=False,
        )
        layers: list[nn.Module] = []
        self.text_projection = (
            nn.Sequential(nn.Linear(cfg.text_embed_dim, cfg.text_projection_dim), nn.GELU())
            if cfg.text_embed_dim
            else None
        )
        # Text encoder stays outside the trainable model; only raw cached
        # features enter this module. Task context is not checkpoint weight state.
        self.vlm_projection = (
            nn.Sequential(nn.Linear(cfg.vlm_embed_dim, cfg.vlm_projection_dim), nn.GELU())
            if cfg.vlm_embed_dim
            else None
        )
        self._current_vlm_features = None
        self.prompt_cache = None
        self._current_text_features = None
        width = (
            2 * cfg.embed_dim
            + (cfg.text_projection_dim if cfg.text_embed_dim else 0)
            + (cfg.vlm_projection_dim if cfg.vlm_embed_dim else 0)
        )
        for hidden in cfg.head_dims:
            layers.extend((nn.Linear(width, hidden), nn.GELU(), nn.Dropout(cfg.dropout)))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.head = nn.Sequential(*layers)

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        text_features: torch.Tensor | None = None,
        *,
        vlm_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        expected = (3, self.config.image_size, self.config.image_size)
        if left.ndim != 4 or left.shape != right.shape or tuple(left.shape[1:]) != expected or left.shape[0] < 1:
            raise ValueError(f"left/right must have identical nonempty (B, {expected}) shapes")
        if not left.is_floating_point() or not right.is_floating_point():
            raise ValueError("left/right must be floating point RGB images in [0, 1]")
        batch_size = left.shape[0]
        features = self.trunk(self.encoder(torch.cat((left, right), dim=0)))
        combined = torch.cat((features[:batch_size], features[batch_size:]), dim=-1)
        if self.text_projection is not None:
            if text_features is None or text_features.shape != (batch_size, self.config.text_embed_dim):
                raise ValueError("Prompt model requires one raw text_features vector per tactile pair")
            if not text_features.is_floating_point() or not torch.isfinite(text_features).all():
                raise ValueError("text_features must be finite floating point embeddings")
            projected = self.text_projection(text_features.to(device=features.device, dtype=features.dtype))
            combined = torch.cat((combined, projected), dim=-1)
        elif text_features is not None:
            raise ValueError("This image-only checkpoint does not accept prompt features")
        if self.vlm_projection is not None:
            if vlm_features is None or vlm_features.shape != (batch_size, self.config.vlm_embed_dim):
                raise ValueError("VLM model requires one vlm_features vector per tactile pair")
            if not vlm_features.is_floating_point() or not torch.isfinite(vlm_features).all():
                raise ValueError("vlm_features must be finite floating point embeddings")
            projected = self.vlm_projection(vlm_features.to(device=features.device, dtype=features.dtype))
            combined = torch.cat((combined, projected), dim=-1)
        elif vlm_features is not None:
            raise ValueError("This checkpoint does not accept VLM features")
        return self.head(combined)

    @torch.inference_mode()
    def predict_delta(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        text_features: torch.Tensor | None = None,
        *,
        vlm_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return a (B, 1) FP32 delta in the original CSV unit; call eval() first."""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_delta()")
        if self.config.text_embed_dim and text_features is None:
            if self._current_text_features is None:
                raise ValueError("Call set_prompt(prompt) or supply text_features for this prompt checkpoint")
            text_features = self._current_text_features.expand(len(left), -1)
        if self.config.vlm_embed_dim and vlm_features is None:
            if self._current_vlm_features is None:
                raise ValueError("Call set_vlm_features once per chunk or supply vlm_features")
            vlm_features = self._current_vlm_features.expand(len(left), -1)
        return self(left, right, text_features, vlm_features=vlm_features).float() / self.config.delta_scale

    def set_vlm_features(self, features: torch.Tensor) -> None:
        """Cache the frozen pooled VLM vector at a new chunk boundary."""
        if features.ndim == 1:
            features = features[None]
        if not self.config.vlm_embed_dim or features.shape != (1, self.config.vlm_embed_dim):
            raise ValueError("Expected one pooled VLM feature vector for this chunk")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("VLM features must be finite floating point")
        self._current_vlm_features = features.detach()

    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Return one cached raw embedding. Encode once at task start."""
        if not self.config.text_embed_dim or self.prompt_cache is None:
            raise ValueError("No prompt encoder/cache is attached to this model")
        return self.prompt_cache.encode([prompt])

    def set_prompt(self, prompt: str) -> None:
        """Set context once per task; it is reused by predict_images/predict_delta."""
        self._current_text_features = self.encode_prompt(prompt)

    @torch.inference_mode()
    def predict_images(
        self,
        left: np.ndarray,
        right: np.ndarray,
        *,
        color_order: str = "RGB",
        prompt: str | None = None,
        vlm_features: torch.Tensor | None = None,
    ) -> float:
        """Predict from two uint8 defm_change frames using the training preprocessing.

        Use color_order='BGR' with OpenCV frames. Apply the returned delta to
        the latest measured pos, not to VTLA's predicted target position.
        """
        from openpi.tactile_images import resize_tactile_image

        if prompt is not None:
            self.set_prompt(prompt)
        if vlm_features is not None:
            self.set_vlm_features(vlm_features)
        images = np.stack(
            [resize_tactile_image(frame, self.config.image_size, color_order=color_order) for frame in (left, right)]
        )
        parameter = next(self.parameters())
        inputs = torch.from_numpy(images).to(device=parameter.device, dtype=parameter.dtype).div_(255)
        return float(self.predict_delta(inputs[:1], inputs[1:]).item())


def load_tactile_gripper_delta(path: str | Path, *, device: str | torch.device = "cpu") -> TactileGripperDelta:
    """Load this module's own best.pt/last.pt checkpoint, including its scale."""
    model, _ = load_tactile_gripper_delta_with_metadata(path, device=device)
    return model


def load_tactile_gripper_delta_with_metadata(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[TactileGripperDelta, dict]:
    """Load weights and their epoch/validation metadata from the same checkpoint."""
    path = Path(path)
    if path.is_dir():
        path /= "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") not in (1, 2, CHECKPOINT_FORMAT_VERSION):
        raise ValueError("Unsupported tactile gripper delta checkpoint")
    model = TactileGripperDelta(TactileGripperDeltaConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if model.config.text_embed_dim:
        from openpi.tactile_prompt import PromptFeatureCache

        conditioning = checkpoint.get("prompt_conditioning")
        if not conditioning or conditioning["embedding_dim"] != model.config.text_embed_dim:
            raise ValueError("Missing or incompatible checkpoint prompt conditioning")
        model.prompt_cache = PromptFeatureCache(conditioning, path.parent / "text_encoder")
    if model.config.vlm_embed_dim:
        from openpi.vlm_tactile_features import POOLING

        conditioning = checkpoint.get("vlm_conditioning", {})
        if (
            conditioning.get("width") != model.config.vlm_embed_dim
            or conditioning.get("vlm", {}).get("pooling") != POOLING
        ):
            raise ValueError("Missing or incompatible frozen VLM feature contract")
    metadata = {
        key: checkpoint[key]
        for key in (
            "epoch",
            "global_step",
            "best_score",
            "validation",
            "expected_contact",
            "sample_filter",
            "preprocessing",
            "data_signature",
            "vlm_conditioning",
        )
        if key in checkpoint
    }
    if model.prompt_cache is not None:
        metadata["prompt_conditioning"] = model.prompt_cache.metadata
    return model.to(device).eval(), metadata
