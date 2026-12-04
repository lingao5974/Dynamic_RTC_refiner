"""Independent v17 execution-side residual in millimetres per control step."""

import numpy as np
import torch
from torch import nn

from openpi.models_pytorch.t3_tactile_encoder import TransformerTrunk
from openpi.models_pytorch.t3_tactile_encoder import ViTEncoder

CONTRACT = "v17_masked_mean_defm_lr_expert_minus_base_step_mm_v1"


class GripperRepair(nn.Module):
    """Ordered left/right CLS features and projected frozen chunk VLM context."""

    def __init__(self, vlm_width: int, image_size: int = 224):
        super().__init__()
        self.vlm_width = vlm_width
        self.image_size = image_size
        self.encoder = ViTEncoder(
            tokenizer_name="gripper_repair",
            sensor_name="daimon",
            embed_dim=96,
            num_heads=4,
            mlp_ratio=2,
            depth=1,
            img_size=image_size,
            patch_size=16,
            in_chans=3,
        )
        self.trunk = TransformerTrunk(embed_dim=96, num_heads=4, mlp_ratio=2, depth=1, pooling_type="cls")
        self.vlm_projection = nn.Sequential(nn.Linear(vlm_width, 96), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * 96, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, vlm, tactile_rgb):
        """vlm (B,D), tactile_rgb (B,2,H,W,3) uint8 in left, right order."""
        batch = vlm.shape[0]
        if (
            vlm.shape != (batch, self.vlm_width)
            or tactile_rgb.shape != (batch, 2, self.image_size, self.image_size, 3)
            or tactile_rgb.dtype != torch.uint8
        ):
            raise ValueError("Expected chunk VLM features and matching left/right uint8 RGB frames")
        images = tactile_rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        sides = self.trunk(self.encoder(images)).reshape(batch, -1)
        return self.head(torch.cat([self.vlm_projection(vlm.float()), sides], dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def predict_mm(self, vlm, tactiles):
        pair = np.stack([tactiles[side][-1, 0] for side in ("left_left_defm", "left_right_defm")])
        device = self.head[0].weight.device
        images = torch.as_tensor(pair, device=device)[None]
        return self(torch.as_tensor(vlm, device=device)[None], images).item()

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("contract") != CONTRACT:
            raise ValueError("Expected a trained v17 extra-step-mm residual checkpoint")
        model = cls(checkpoint["vlm_width"], checkpoint["image_size"])
        model.load_state_dict(checkpoint["weights"], strict=True)
        return model.to(device).eval()
