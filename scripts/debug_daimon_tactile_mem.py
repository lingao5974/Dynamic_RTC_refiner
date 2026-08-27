#!/usr/bin/env python3
"""Debug Daimon's temporal tactile memory (MEM) path.

The default ``synthetic`` mode is intentionally small and is the fastest way to
step through ``SharedImageChunkEncoder.forward_temporal``.  ``dataset`` mode
reads one real LeRobot sample and executes the complete path:

    six tactile images -> sensor ViT -> temporal shared chunk -> current token
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (
    _REPO_ROOT,
    _REPO_ROOT / "src",
    _REPO_ROOT / "packages" / "openpi-client" / "src",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset  # noqa: E402
from openpi.models_pytorch.ftp1_blocks import FTP1HptTactileEncoder  # noqa: E402
from openpi.models_pytorch.ftp1_blocks import SharedImageChunkEncoder  # noqa: E402
from openpi.models_pytorch.ftp1_model_config import FTP1TactileTokenizerConfig  # noqa: E402


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {value!r} was requested, but CUDA is unavailable")
    return device


def _small_shared_config(embed_dim: int, num_heads: int) -> SimpleNamespace:
    if embed_dim % num_heads:
        raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
    return SimpleNamespace(
        embed_dim=embed_dim,
        depth=9,
        num_heads=num_heads,
        mlp_ratio=2,
        pooling_type="none",
    )


def _activate_temporal_residuals(encoder: SharedImageChunkEncoder) -> None:
    """Make untrained temporal branches visible in a standalone sensitivity check."""
    for attention in encoder.temporal_attention.values():
        nn.init.xavier_uniform_(attention.out_proj.weight)
        if attention.out_proj.bias is not None:
            nn.init.zeros_(attention.out_proj.bias)


def _register_mem_hooks(encoder: SharedImageChunkEncoder) -> list[torch.utils.hooks.RemovableHandle]:
    handles = []

    def make_hook(layer_name: str):
        def hook(_module, inputs, output):
            query = inputs[0]
            update = output[0]
            print(
                f"[MEM layer {layer_name}] query={tuple(query.shape)} "
                f"update={tuple(update.shape)} update_abs_mean={update.detach().abs().mean().item():.6g}"
            )

        return hook

    for layer_name, attention in encoder.temporal_attention.items():
        handles.append(attention.register_forward_hook(make_hook(layer_name)))
    return handles


def _print_output(name: str, tensor: torch.Tensor) -> None:
    detached = tensor.detach().float()
    print(
        f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}, "
        f"finite={bool(torch.isfinite(detached).all())}, mean={detached.mean().item():.6g}, "
        f"std={detached.std().item():.6g}"
    )


def _run_synthetic(args: argparse.Namespace, device: torch.device) -> None:
    config = _small_shared_config(args.embed_dim, args.num_heads)
    encoder = SharedImageChunkEncoder(
        embed_dim=args.embed_dim,
        token_dim=args.token_dim,
        shared_chunk_config=config,
        load_t3_pretrained_checkpoint=False,
        temporal_fusion=True,
    ).to(device)
    encoder.eval()
    if args.activate_temporal:
        _activate_temporal_residuals(encoder)

    hooks = _register_mem_hooks(encoder)
    tokens = torch.randn(
        args.batch_size,
        args.history,
        args.areas,
        args.patches,
        args.embed_dim,
        device=device,
        requires_grad=args.backward,
    )
    # Give each history frame an identifiable offset while retaining patch variation.
    frame_offsets = torch.arange(args.history, device=device, dtype=tokens.dtype).view(1, -1, 1, 1, 1)
    model_input = tokens + frame_offsets / max(args.history - 1, 1)

    print(f"temporal attention is inserted after zero-based transformer layers {list(encoder.temporal_attention)}")
    print(f"temporal out_proj activated manually: {args.activate_temporal}")
    _print_output("input patch tokens", model_input)
    if args.pdb:
        breakpoint()  # noqa: T100

    output = encoder.forward_temporal(model_input)
    _print_output("current-frame area tokens", output)

    # Causality/current-frame checks are diagnostic, not pass/fail assertions.
    with torch.no_grad():
        channel_pattern = torch.linspace(
            -3.0,
            3.0,
            args.embed_dim,
            device=device,
            dtype=model_input.dtype,
        ).view(1, 1, 1, 1, -1)
        history_changed = model_input.detach().clone()
        history_changed[:, :-1] += channel_pattern
        history_delta = (encoder.forward_temporal(history_changed) - output.detach()).abs().max().item()

        current_changed = model_input.detach().clone()
        current_changed[:, -1:] += channel_pattern
        current_delta = (encoder.forward_temporal(current_changed) - output.detach()).abs().max().item()
    print(f"max output delta after changing only frames [0:{args.history - 1}] = {history_delta:.6g}")
    print(f"max output delta after changing only current frame             = {current_delta:.6g}")
    if not args.activate_temporal:
        print("note: history delta starts at 0 because MEM out_proj is intentionally zero-initialized")

    if args.backward:
        loss = output.square().mean()
        loss.backward()
        input_grad = tokens.grad.detach().float().norm().item()
        temporal_grad = sum(
            parameter.grad.detach().float().norm().item()
            for name, parameter in encoder.named_parameters()
            if name.startswith("temporal_attention") and parameter.grad is not None
        )
        print(
            f"backward loss={loss.item():.6g}, input_grad_norm={input_grad:.6g}, "
            f"temporal_grad_norm={temporal_grad:.6g}"
        )

    for handle in hooks:
        handle.remove()


def _dataset_config(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        repo_id=args.repo_id,
        assets_dirs=pathlib.Path(args.assets_base_dir) / "ftp1",
        data_dir=args.data_dir,
        lerobot_data_dir=args.data_dir,
        data_dirs=[],
        image_size=args.image_size,
        tactile_history_frames=args.history,
        tactile_modality="defm",
        tactile_sensor_name="daimon",
        prompt="",
        single_arm_action_rep_dim=48,
        reserved_action_dim=15,
        proprioception_joint_rep="abs",
        action_joint_rep="relative",
        use_val_dataset=False,
        val_ratio=0.0,
        seed=args.seed,
        max_episode_cache_size=1,
        daimon_video_backend=args.video_backend,
        lerobot_video_tolerance_s=0.02,
        lerobot_video_backend=args.lerobot_video_backend,
    )


def _write_tactile_config(path: pathlib.Path, args: argparse.Namespace) -> None:
    tactile_shape = [args.history, 1, args.image_size, args.image_size, 3]
    config = {
        "daimon": {
            "left_left_defm": {
                "shape": tactile_shape,
                "function_areas": [0],
                "sensor": "daimon",
                "type": "image",
            },
            "left_right_defm": {
                "shape": tactile_shape,
                "function_areas": [1],
                "sensor": "daimon",
                "type": "image",
            },
        }
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def _as_model_tactile(value: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(value), device=device).float().unsqueeze(0)
    # Raw LeRobot images are uint8. Training image_norm maps them to roughly [-1, 1].
    if tensor.numel() and tensor.max().item() > 1.5:
        tensor = tensor / 127.5 - 1.0
    return tensor


def _run_dataset(args: argparse.Namespace, device: torch.device) -> None:
    if args.history != 6:
        raise ValueError(f"Daimon MEM requires --history=6, got {args.history}")
    dataset = DaimonLeRobotDataset(_dataset_config(args), action_horizon=30, split="train")
    dataset.set_skip_normalization(True)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(f"sample_index must be in [0, {len(dataset)}), got {args.sample_index}")
    sample = dataset.get_indexed_sample(args.sample_index, args.action_index)

    tactiles = {key: _as_model_tactile(value, device) for key, value in sample["tactile"].items()}
    areas = {
        key: torch.as_tensor(np.asarray(value), device=device, dtype=torch.long).unsqueeze(0)
        for key, value in sample["tactile_function_area"].items()
    }
    sensors = {key: [str(value)] for key, value in sample["tactile_sensor"].items()}
    for key, tensor in tactiles.items():
        _print_output(f"dataset tactile[{key}]", tensor)
        print(f"  function areas={areas[key].tolist()}, sensor={sensors[key]}")

    with tempfile.TemporaryDirectory(prefix="ftp1-tactile-mem-") as temp_dir:
        tactile_config_path = pathlib.Path(temp_dir) / "tactile_input_config.json"
        _write_tactile_config(tactile_config_path, args)
        model_config = SimpleNamespace(
            tactile_input_config_file=str(tactile_config_path),
            tactile_tokenizer_config=FTP1TactileTokenizerConfig(
                single_hand_num_tactile_areas=24,
                frozen_shared_chunk=False,
                load_t3_pretrained_checkpoint=False,
            ),
            tactile_history_frames=args.history,
            tactile_temporal_fusion=True,
        )
        encoder = FTP1HptTactileEncoder(model_config, token_dim=args.token_dim).to(device).eval()
        if args.activate_temporal:
            _activate_temporal_residuals(encoder.shared_image_chunk_encoder)
        hooks = _register_mem_hooks(encoder.shared_image_chunk_encoder)

        episode_idx, frame_idx = dataset._global_to_episode_frame(args.sample_index)
        indexed_frame_idx = min(
            frame_idx + args.action_index,
            dataset.episode_infos[episode_idx].length_30hz - 1,
        )
        print(
            f"sample={args.sample_index}, episode={episode_idx}, base_frame={frame_idx}, "
            f"action_index={args.action_index}, indexed_frame={indexed_frame_idx}"
        )
        if args.pdb:
            breakpoint()  # noqa: T100
        with torch.set_grad_enabled(args.backward):
            tokens, pad_mask = encoder(tactiles, areas, sensors)
            _print_output("FTP1 tactile tokens", tokens)
            print(f"pad_mask shape={tuple(pad_mask.shape)}, valid positions={pad_mask.nonzero().tolist()}")
            if args.backward:
                loss = tokens.square().mean()
                loss.backward()
                print(f"backward loss={loss.item():.6g}")
        for handle in hooks:
            handle.remove()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "dataset"), default="synthetic")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history", type=int, default=6)
    parser.add_argument("--token-dim", type=int, default=64)
    parser.add_argument(
        "--activate-temporal",
        action="store_true",
        help="Randomize zero-init MEM out_proj for sensitivity checks",
    )
    parser.add_argument("--backward", action="store_true", help="Also run loss.backward()")
    parser.add_argument("--pdb", action="store_true", help="Pause immediately before the MEM/model forward call")

    synthetic = parser.add_argument_group("synthetic mode")
    synthetic.add_argument("--batch-size", type=int, default=1)
    synthetic.add_argument("--areas", type=int, default=2)
    synthetic.add_argument("--patches", type=int, default=17)
    synthetic.add_argument("--embed-dim", type=int, default=64)
    synthetic.add_argument("--num-heads", type=int, default=4)

    dataset = parser.add_argument_group("dataset mode")
    dataset.add_argument("--data-dir", default="/home/iflytek/work/tactile_lerobot/lerobot_dataset")
    dataset.add_argument("--assets-base-dir", default="/home/iflytek/work/tactile_lerobot/assets")
    dataset.add_argument("--repo-id", default="daimon")
    dataset.add_argument("--sample-index", type=int, default=0)
    dataset.add_argument("--action-index", type=int, default=0)
    dataset.add_argument("--image-size", type=int, default=224)
    dataset.add_argument("--video-backend", choices=("episode_cache", "lerobot"), default="lerobot")
    dataset.add_argument("--lerobot-video-backend", default="pyav")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.history < 1:
        raise ValueError("history must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)
    print(f"mode={args.mode}, device={device}, seed={args.seed}")
    if args.mode == "synthetic":
        _run_synthetic(args, device)
    else:
        _run_dataset(args, device)


if __name__ == "__main__":
    main()
