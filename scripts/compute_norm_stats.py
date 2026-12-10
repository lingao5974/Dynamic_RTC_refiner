from __future__ import annotations

import argparse
import json
import pathlib
from types import SimpleNamespace

import numpy as np

from openpi.daimon_action_layout import DAIMON_ACTION_LAYOUT_VERSION
from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_LAYOUT_VERSION
from openpi.dataset_daimon_tactile_rtc import DaimonTactileRTCDataset
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset


def _jsonable(value):
    """把 numpy/pathlib 等 Python 对象递归转换成 json.dump 可以直接保存的类型。

    归一化统计里经常会出现 numpy.ndarray、numpy 标量和 Path。如果直接
    json.dump，会报 "not JSON serializable"。这里统一转换成 list/int/float/str，
    这样生成的 json 文件既能被训练脚本读取，也方便人直接打开检查。
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _dataset_stats(dataset: DaimonLeRobotDataset, split_name: str, batch_size: int) -> dict:
    """统计一个 split 的样本规模，并整理成 dataset_stats.json 里使用的结构。

    这里的 steps_per_epoch 只是根据样本数和 batch size 粗略估算的训练步数：
    - len(dataset)：30Hz 采样后的样本数；
    - dataset.n_episodes：episode/trajectory 数量；
    - dataset.domain_name：当前固定为 daimon，保持和 VLA 多 domain 统计格式一致。

    注意：这个函数不真正构造 DataLoader，也不读取全部视频帧，只读取 dataset
    初始化阶段已经统计好的 episode 信息，所以开销很小。
    """
    steps_per_epoch = (len(dataset) + batch_size - 1) // batch_size
    stats = {
        "split_name": split_name,
        "batch_size": batch_size,
        "domains": [
            {
                "domain_name": dataset.domain_name,
                "tasks": 1,
                "trajectories": dataset.n_episodes,
                "frames": len(dataset),
                "steps_per_epoch": steps_per_epoch,
            }
        ],
        "total": {
            "tasks": 1,
            "trajectories": dataset.n_episodes,
            "frames": len(dataset),
            "steps_per_epoch": steps_per_epoch,
        },
    }
    print(f"{split_name}: episodes={dataset.n_episodes}, frames={len(dataset)}, steps_per_epoch={steps_per_epoch}")
    return stats


def _resolve_data_dirs(args: argparse.Namespace) -> list[str]:
    """整理命令行传入的一个或多个 LeRobot 数据集根目录。

    兼容两种用法：
    - 老用法：--data_dir /path/to/data
    - 新用法：--data_dirs /path/to/data_a /path/to/data_b

    如果两者都传，优先使用 --data_dirs。训练脚本里也支持把多个目录写成
    --data_dir /path/a,/path/b，用于不方便传 list 参数的场景。
    """
    if args.data_dirs:
        return [str(path) for path in args.data_dirs]
    data_dir = str(args.data_dir)
    if "," in data_dir:
        return [item.strip() for item in data_dir.split(",") if item.strip()]
    if ":" in data_dir:
        return [item.strip() for item in data_dir.split(":") if item.strip()]
    return [data_dir]


def main() -> None:
    # 这个脚本是 daimon 数据专用的轻量版 norm stats 入口。
    #
    # 原始 openpi.training.config 会引入较多训练依赖，例如 etils/jax 等；用户当前环境
    # 主要只需要对 daimon LeRobot-style 数据算归一化，因此这里用 argparse + SimpleNamespace
    # 手动拼出 DaimonLeRobotDataset 需要的最小配置，避免因为训练栈依赖没装全而卡住。
    parser = argparse.ArgumentParser("Compute daimon VLA norm stats without importing openpi.training.config.")

    # 数据和输出位置：
    # - repo_id 会成为 assets 下的子目录名，默认输出到 assets_base_dir/vla/daimon。
    # - data_dir 指向原始 daimon episode 目录，不经过 zarr 转换。
    parser.add_argument("--repo_id", default="daimon_joint_gripper_relative_no_force_v1")
    parser.add_argument("--config_name", default="dynamic_rtc_refiner")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--data_dirs", nargs="*", default=None)
    parser.add_argument("--assets_base_dir", default="assets")

    # 采样/模态参数：
    # - 图像、state、action 按 30Hz 对齐；
    # - 触觉历史只取连续 30Hz 行的第 0 个子帧，不读取子帧 1/2。
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--tactile_history_frames", type=int, default=6)
    parser.add_argument("--tactile_modality", default="defm")
    parser.add_argument("--tactile_rtc", action="store_true")
    parser.add_argument("--rtc_max_delay", type=int, default=3)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tactile_sensor_name", default="daimon")
    parser.add_argument(
        "--daimon_video_backend", choices=["episode_cache", "opencv", "lerobot"], default="episode_cache"
    )
    parser.add_argument("--lerobot_video_tolerance_s", type=float, default=0.02)
    parser.add_argument("--lerobot_video_backend", default="")

    # VLA 动作空间相关参数：
    # action_horizon 是模型一次预测的未来动作步数；state 使用 6 关节 + 连续 gripper，
    # action 只包含 6 关节 + 连续 gripper；模型仍保持 120D VLA 布局。
    parser.add_argument("--action_horizon", type=int, default=30)
    parser.add_argument("--single_arm_action_rep_dim", type=int, default=48)
    parser.add_argument("--reserved_action_dim", type=int, default=15)
    parser.add_argument("--proprioception_joint_rep", default="abs", choices=["abs", "relative"])
    parser.add_argument("--action_joint_rep", default="relative", choices=["abs", "relative", "mix"])

    # 归一化参数：
    # - zscore：保存 mean/std；
    # - quantile：保存分位数范围；
    # - norm_time_dim=False 时，时间维会被合并统计，训练时同一维度共享一套归一化参数；
    # - image_norm/channel_wise 控制图像和触觉视频帧按整体还是按通道统计。
    parser.add_argument("--norm_type", default="zscore", choices=["zscore", "quantile"])
    parser.add_argument("--norm_time_dim", action="store_true")
    parser.add_argument("--norm_batch_size", type=int, default=8)
    parser.add_argument("--norm_num_workers", type=int, default=0)
    parser.add_argument("--norm_sample_ratio", type=float, default=1.0)
    parser.add_argument("--norm_image_tactile_mode", default="image_norm", choices=["image_norm", "channel_wise"])
    parser.add_argument("--val_ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    resolved_data_dirs = _resolve_data_dirs(args)
    explicit_data_dirs = [str(path) for path in args.data_dirs] if args.data_dirs else []
    primary_data_dir = explicit_data_dirs[0] if explicit_data_dirs else str(args.data_dir)

    # 训练脚本约定 VLA 资产目录形如：
    #   <assets_base_dir>/vla/<repo_id>/
    # 该目录会放归一化统计、触觉输入配置、action group 统计和参数快照。
    assets_dirs = pathlib.Path(args.assets_base_dir) / args.config_name

    # DaimonLeRobotDataset 期待的是 data_config 风格对象。这里用 SimpleNamespace
    # 模拟训练配置对象，只传它实际会访问的字段，避免引入完整训练配置系统。
    cfg = SimpleNamespace(
        repo_id=args.repo_id,
        assets_dirs=assets_dirs,
        data_dir=primary_data_dir,
        lerobot_data_dir=primary_data_dir,
        data_dirs=explicit_data_dirs,
        image_size=args.image_size,
        tactile_history_frames=args.tactile_history_frames,
        tactile_modality=args.tactile_modality,
        tactile_sensor_name=args.tactile_sensor_name,
        daimon_video_backend=args.daimon_video_backend,
        lerobot_video_tolerance_s=args.lerobot_video_tolerance_s,
        lerobot_video_backend=args.lerobot_video_backend,
        prompt=args.prompt,
        tactile_rtc=args.tactile_rtc,
        rtc_max_delay=args.rtc_max_delay,
        single_arm_action_rep_dim=args.single_arm_action_rep_dim,
        reserved_action_dim=args.reserved_action_dim,
        proprioception_joint_rep=args.proprioception_joint_rep,
        action_joint_rep=args.action_joint_rep,
        use_val_dataset=True,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    output_dir = assets_dirs / args.repo_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # 构建 train/val 数据集。
    #
    # DaimonLeRobotDataset 内部会：
    # 1. 扫描 data_dir 下所有 episode 目录；
    # 2. 从 LeRobot state/action 读取 joint_1..joint_6、gripper；忽略所有力分量；
    # 3. 读取 camera_f.mp4、camera_l.mp4 作为 30Hz 图像；
    # 4. 读取 sensor_left/right 的 defm.mp4，并取连续 6 个 30Hz 行的 subframe-0 触觉历史；
    # 5. 按 seed 和 val_ratio 切分 train/val episode。
    dataset_cls = DaimonTactileRTCDataset if args.tactile_rtc else DaimonLeRobotDataset
    train_dataset = dataset_cls(cfg, action_horizon=args.action_horizon, split="train")
    val_dataset = train_dataset.get_val_dataset()

    # 保存一些可读的数据规模信息，方便训练前确认 episode 数、帧数和每轮步数是否合理。
    train_stats = _dataset_stats(train_dataset, "TRAIN", args.norm_batch_size)
    val_stats = _dataset_stats(val_dataset, "VAL", args.norm_batch_size) if val_dataset is not None else None

    # 计算并写出归一化统计。
    #
    # 输出文件默认是：
    #   share_norm_stats_all_t0_zscore.json
    #
    # 文件名里几个字段的含义：
    # - all：所有 daimon 数据共享同一套归一化参数；
    # - t0：norm_time_dim=False，即不为每个时间步单独保存统计；
    # - zscore：当前使用 mean/std 归一化。
    #
    # sample_ratio 可以用于快速抽样调试，例如 0.01 表示只抽 1% 样本计算统计；
    # 正式训练前建议保持 1.0，避免统计偏差。
    train_dataset.generate_norm_stats(
        batch_size=args.norm_batch_size,
        independent_norm_mode="all",
        norm_time_dim=args.norm_time_dim,
        norm_type=args.norm_type,
        sample_ratio=args.norm_sample_ratio,
        num_workers=args.norm_num_workers,
        image_tactile_norm_mode=args.norm_image_tactile_mode,
    )

    # 立即重新加载刚生成的 norm stats，做一次基本校验：
    # 如果文件路径、命名规则或 json 格式有问题，这里会直接报错，而不是等到训练时才发现。
    train_dataset.load_norm_stats("all", args.norm_time_dim, args.norm_type)

    # 生成 tactile_input_config.json。
    #
    # 这个文件告诉 VLA 触觉 tokenizer 每个触觉输入分支的形状和 function area：
    # - left_left_defm  : shape = [6, 1, 224, 224, 3], function_areas = [0]
    # - left_right_defm : shape = [6, 1, 224, 224, 3], function_areas = [1]
    #
    # 这里的 6 是连续 30Hz subframe-0 历史时间维 T；1 是每侧当前占用一个触觉槽位 N。
    # function area 在 daimon 里只是 VLA 触觉 token 的位置编号，不代表严格的人手区域语义。
    train_dataset.generate_tactile_input_config()

    # 统计 action group 出现频率。
    #
    # VLA 的动作空间被划分成多个 group；daimon 目前只有 7 维机械臂/夹爪动作有效，
    # 其它预留维度由 action mask 屏蔽。这个统计会帮助训练脚本了解哪些 action group
    # 在数据里真实出现，避免把没有标注的预留槽位误当成有效监督。
    action_group_stats = train_dataset.generate_action_group_frequency_stats(
        batch_size=args.norm_batch_size,
        sample_ratio=args.norm_sample_ratio,
        num_workers=args.norm_num_workers,
        split="train",
    )

    # 保存 norm_params_snapshot.json。
    #
    # 训练脚本启动时会检查当前训练参数是否和归一化统计生成时一致。这个快照就是
    # “生成 norm stats 时使用了哪些关键参数”的记录。这样可以避免一种很隐蔽的问题：
    # 先用 A 配置算了归一化，后来改成 B 配置训练，但忘了重新计算 norm stats。
    snapshot = {
        "repo_id": args.repo_id,
        "dataset_config_path": "",
        "data_dir": primary_data_dir,
        "data_dirs": explicit_data_dirs,
        "lerobot_data_dir": primary_data_dir,
        "image_size": args.image_size,
        "tactile_history_frames": args.tactile_history_frames,
        "tactile_modality": args.tactile_modality,
        "tactile_sensor_name": args.tactile_sensor_name,
        "action_horizon": args.action_horizon,
        "single_arm_action_rep_dim": args.single_arm_action_rep_dim,
        "reserved_action_dim": args.reserved_action_dim,
        "action_down_sample_steps": 1,
        "state_down_sample_steps": [],
        "image_down_sample_steps": [],
        "tactile_down_sample_steps": [],
        "disable_history": True,
        "proprioception_pose_rep": "relative",
        "action_pose_rep": "relative",
        "proprioception_joint_rep": args.proprioception_joint_rep,
        "action_joint_rep": args.action_joint_rep,
        "daimon_action_layout_version": (
            DAIMON_TACTILE_RTC_LAYOUT_VERSION if args.tactile_rtc else DAIMON_ACTION_LAYOUT_VERSION
        ),
        "norm_type": args.norm_type,
        "independent_norm_mode": "all",
        "norm_time_dim": args.norm_time_dim,
        "norm_image_tactile_mode": args.norm_image_tactile_mode,
        "norm_image_channel_pool_max_size": 2_000_000,
        "norm_image_channel_batch_samples": 0,
        "contact_detection_threshold_k": 3.0,
    }
    with (output_dir / "norm_params_snapshot.json").open("w") as f:
        json.dump(_jsonable(snapshot), f, indent=2)

    # 保存 dataset_stats.json。
    #
    # 这个文件偏向“人看”和“实验记录”：
    # - 数据集路径、归一化参数；
    # - train/val split 规模；
    # - action group 频率；
    # - action group stats 文件路径。
    #
    # 它不是模型训练的核心必需文件，但对排查数据是否读对非常有用。
    stats_doc = {
        "repo_id": args.repo_id,
        "assets_directory": str(assets_dirs),
        "data_dirs": resolved_data_dirs,
        "normalization_config": {
            "norm_time_dim": args.norm_time_dim,
            "norm_type": args.norm_type,
            "independent_norm_mode": "all",
            "norm_sample_ratio": args.norm_sample_ratio,
            "norm_batch_size": args.norm_batch_size,
            "norm_num_workers": args.norm_num_workers,
            "norm_image_tactile_mode": args.norm_image_tactile_mode,
        },
        "train_split": train_stats,
        "val_split": val_stats,
        "action_group_frequency_stats": action_group_stats,
        "action_group_frequency_stats_path": str(train_dataset.default_action_group_frequency_stats_path),
    }
    with (output_dir / "dataset_stats.json").open("w") as f:
        json.dump(_jsonable(stats_doc), f, indent=2)

    print(f"Assets directory: {output_dir}")
    print("Norm stats, tactile input config, action group stats, and snapshot generated successfully.")


if __name__ == "__main__":
    main()
