"""Train the legacy 30 Hz RTC residual from paired logs.

For FS-compatible 90 Hz LeRobot training, run scripts_exp_lerobot/daimon/train_v17_gripper_fs.sh.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from openpi.models_pytorch.daimon_gripper_repair import CONTRACT
from openpi.models_pytorch.daimon_gripper_repair import GripperRepair


class PairedChunk(Dataset):
    """One NPZ per chunk. Each row represents one actually issued control step."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            fields = {
                "vlm",
                "tactile_rgb",
                "step",
                "left_ns",
                "right_ns",
                "vlm_ns",
                "dispatch_ns",
                "expert_step_mm",
                "base_step_mm",
            }
            if missing := fields - set(data.files):
                raise ValueError(f"{path}: missing paired fields {sorted(missing)}")
            step = data["step"]
            n = len(step)
            if not (
                0 < n <= 30
                and step.shape == (n,)
                and step.dtype.kind in "iu"
                and np.all(np.diff(step.astype(np.int64)) > 0)
                and step.min() >= 0
                and step.max() < 30
            ):
                raise ValueError(f"{path}: invalid or repeated control step")
            dispatch = data["dispatch_ns"]
            left, right, vlm_ns = data["left_ns"], data["right_ns"], data["vlm_ns"]
            if (
                dispatch.shape != (n,)
                or left.shape != (n,)
                or right.shape != (n,)
                or vlm_ns.shape != ()
                or any(t.dtype.kind != "i" for t in (dispatch, left, right, vlm_ns))
                or np.any(np.diff(dispatch) <= 0)
                or any(np.any(t > dispatch) for t in (left, right, vlm_ns))
            ):
                raise ValueError(f"{path}: invalid pre-dispatch timestamps")
            expert, base = data["expert_step_mm"], data["base_step_mm"]
            if expert.shape != (n,) or base.shape != (n,):
                raise ValueError(f"{path}: expected a paired increment per step")
            self.target = expert.astype(np.float32) - base.astype(np.float32)
            self.vlm = data["vlm"].astype(np.float32)
            self.images = data["tactile_rgb"]
            if (
                self.vlm.ndim != 1
                or not self.vlm.size
                or not np.isfinite(self.vlm).all()
                or not np.isfinite(self.target).all()
                or self.images.ndim != 5
                or self.images.shape != (n, 2, 224, 224, 3)
                or self.images.dtype != np.uint8
            ):
                raise ValueError(f"{path}: invalid features or residual labels")

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return self.vlm, self.images[index], self.target[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory of aligned training chunk NPZs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    chunks = sorted(args.data.glob("*.npz"))
    if not chunks or args.epochs < 1:
        parser.error("Provide paired chunk logs and at least one epoch")
    model = GripperRepair(len(PairedChunk(chunks[0]).vlm)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(args.epochs):
        for i in torch.randperm(len(chunks)).tolist():
            for vlm, frames, target in DataLoader(PairedChunk(chunks[i]), batch_size=16, shuffle=True):
                loss = torch.nn.functional.smooth_l1_loss(
                    model(vlm.to(args.device), frames.to(args.device)), target.to(args.device)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    torch.save(
        {
            "contract": CONTRACT,
            "weights": model.state_dict(),
            "vlm_width": model.vlm_width,
            "image_size": model.image_size,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
