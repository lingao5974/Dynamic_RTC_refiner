from __future__ import annotations

import argparse
import pathlib
from types import SimpleNamespace

import numpy as np

from openpi.daimon_action_layout import DAIMON_ARM_JOINT_DIM
from openpi.daimon_action_layout import DAIMON_STATE_DIM
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset
from openpi.normalization import apply_norm_stats


def _format(values: np.ndarray) -> str:
    return np.array2string(np.asarray(values), precision=6, suppress_small=False, floatmode="fixed")


def main() -> None:
    parser = argparse.ArgumentParser(
        "Inspect Daimon raw, represented, normalized, denormalized, and reconstructed actions."
    )
    parser.add_argument("--data_dir", default="/home/iflytek/work/tactile_lerobot/lerobot_dataset")
    parser.add_argument("--assets_base_dir", default="/home/iflytek/work/tactile_lerobot/assets")
    parser.add_argument("--repo_id", default="daimon_joint_gripper_relative_no_force_v1")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--action_horizon", type=int, default=30)
    parser.add_argument("--single_arm_action_rep_dim", type=int, default=48)
    parser.add_argument("--reserved_action_dim", type=int, default=15)
    parser.add_argument("--current_subframe", type=int, default=0)
    parser.add_argument("--action_joint_rep", choices=["abs", "relative", "mix"], default="relative")
    parser.add_argument("--norm_type", choices=["zscore", "quantile"], default="zscore")
    parser.add_argument("--norm_time_dim", action="store_true")
    parser.add_argument("--breakpoint", action="store_true", help="Enter pdb after all intermediate arrays are built.")
    args = parser.parse_args()

    assets_dirs = pathlib.Path(args.assets_base_dir) / "ftp1"
    config = SimpleNamespace(
        repo_id=args.repo_id,
        assets_dirs=assets_dirs,
        data_dir=args.data_dir,
        lerobot_data_dir=args.data_dir,
        data_dirs=[],
        image_size=224,
        tactile_history_frames=9,
        tactile_modality="defm",
        tactile_sensor_name="daimon",
        current_subframe=args.current_subframe,
        daimon_video_backend="episode_cache",
        lerobot_video_tolerance_s=0.02,
        lerobot_video_backend="",
        prompt="",
        single_arm_action_rep_dim=args.single_arm_action_rep_dim,
        reserved_action_dim=args.reserved_action_dim,
        proprioception_joint_rep="abs",
        action_joint_rep=args.action_joint_rep,
        use_val_dataset=True,
        val_ratio=0.01,
        seed=42,
    )
    dataset = DaimonLeRobotDataset(config, action_horizon=args.action_horizon, split="train")
    dataset.load_norm_stats("all", args.norm_time_dim, args.norm_type)

    expected_dim = 2 * args.single_arm_action_rep_dim + 9 + args.reserved_action_dim
    stats_action_dim = int(dataset.norm_stats["data_dim"]["actions"])
    stats_state_dim = int(dataset.norm_stats["data_dim"]["state"])
    if stats_action_dim != expected_dim or stats_state_dim != expected_dim:
        raise ValueError(
            "Normalization layout mismatch: "
            f"expected action/state dim {expected_dim}, got actions={stats_action_dim}, state={stats_state_dim}. "
            "Regenerate norm stats with the same layout used for training."
        )
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"sample_index must be in [0, {len(dataset) - 1}], got {args.sample_index}")

    episode_idx, frame_idx = dataset._global_to_episode_frame(args.sample_index)
    info = dataset.episode_infos[episode_idx]
    episode = dataset._load_lerobot_jsonl_episode_metadata(info)
    raw_state = dataset._raw_state_at(episode, frame_idx)

    action_indices = np.arange(frame_idx, frame_idx + args.action_horizon, dtype=np.int64)
    action_indices = np.clip(action_indices, 0, info.length_30hz - 1)
    raw_actions = np.stack([dataset._raw_action_at(episode, int(i)) for i in action_indices], axis=0)
    represented_actions = dataset._convert_actions_to_configured_joint_rep(raw_state, raw_actions)

    state, _ = dataset._map_state_to_ftp1_layout(raw_state)
    actions, action_mask = dataset._map_action_to_ftp1_layout(represented_actions)
    normalized = apply_norm_stats(
        {"state": state.copy(), "actions": actions.copy()},
        dataset.norm_stats,
        unnormalize=False,
        use_keys=["state", "actions"],
    )
    denormalized = apply_norm_stats(
        {"state": normalized["state"].copy(), "actions": normalized["actions"].copy()},
        dataset.norm_stats,
        unnormalize=True,
        use_keys=["state", "actions"],
    )

    joint_dims, gripper_dims = get_daimon_ftp1_layout_indices(args.single_arm_action_rep_dim)
    valid_dims = np.asarray([*joint_dims, *gripper_dims], dtype=np.int64)
    actual_valid_dims = np.flatnonzero(action_mask[0].astype(bool))
    if not np.array_equal(actual_valid_dims, valid_dims):
        raise ValueError(
            f"Expected joint/gripper dims {valid_dims.tolist()}, "
            f"got {actual_valid_dims.tolist()}"
        )

    roundtrip_error = np.abs(denormalized["actions"] - actions) * action_mask
    state_roundtrip_error = np.abs(denormalized["state"] - state)

    reconstructed_actions = np.empty_like(raw_actions)
    reconstructed_actions[:, :DAIMON_ARM_JOINT_DIM] = denormalized["actions"][:, joint_dims]
    reconstructed_actions[:, DAIMON_ARM_JOINT_DIM] = denormalized["actions"][:, gripper_dims[0]]
    if args.action_joint_rep == "relative":
        reconstructed_actions[:, :DAIMON_STATE_DIM] += raw_state
    elif args.action_joint_rep == "mix":
        reconstructed_actions[:, :DAIMON_ARM_JOINT_DIM] += raw_state[:DAIMON_ARM_JOINT_DIM]

    print(f"sample={args.sample_index}, episode={episode_idx}, frame={frame_idx}")
    print(f"action_rep={args.action_joint_rep}, norm={args.norm_type}, layout_dim={expected_dim}")
    print(
        f"joint_dims={list(joint_dims)}, gripper_dims={list(gripper_dims)}"
    )
    print(f"raw_state                 = {_format(raw_state)}")
    print(f"raw_action[t=0]           = {_format(raw_actions[0])}")
    print(f"represented_action[t=0]   = {_format(represented_actions[0])}")
    print(f"normalized_action[t=0]    = {_format(normalized['actions'][0, valid_dims])}")
    print(f"denormalized_action[t=0]  = {_format(denormalized['actions'][0, valid_dims])}")
    print(f"reconstructed_abs[t=0]    = {_format(reconstructed_actions[0])}")
    print(f"action_roundtrip_max_abs  = {float(roundtrip_error.max()):.9g}")
    print(f"state_roundtrip_max_abs   = {float(state_roundtrip_error.max()):.9g}")
    print(f"absolute_rebuild_max_abs  = {float(np.max(np.abs(reconstructed_actions - raw_actions))):.9g}")

    if args.breakpoint:
        breakpoint()  # noqa: T100


if __name__ == "__main__":
    main()
