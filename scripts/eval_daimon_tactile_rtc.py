"""Replay a raw episode through chunk-start inference and tactile-only updates.

Example (local checkpoint):
  python scripts/eval_daimon_tactile_rtc.py --checkpoint_dir /path/to/step --device cuda:0
Example (websocket server):
  python scripts/eval_daimon_tactile_rtc.py --host localhost --port 8000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src", _ROOT / "packages/openpi-client/src"):
    sys.path.insert(0, str(_path))

from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_LAYOUT_VERSION  # noqa: E402
from openpi.daimon_action_layout import get_daimon_contact_layout_indices  # noqa: E402
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices  # noqa: E402
from openpi.dataset_daimon_tactile_rtc import DaimonTactileRTCDataset  # noqa: E402


def run_chunk(policy, dataset, global_idx: int, *, update_steps=(10, 20), delay=3):
    """Simulate committed execution; every update keeps the same chunk origin."""
    sample = dataset.get_rtc_sample(global_idx, update_step=0, delay=0)
    initial_request = {
        "new_chunk": True,
        "images": sample["image"],
        "state": sample["state"],
        "prompt": sample["prompt"],
        "tactiles": sample["tactile"],
        "tactile_function_areas": sample["tactile_function_area"],
        "tactile_sensors": sample["tactile_sensor"],
    }
    start = time.perf_counter()
    result = policy.infer(initial_request)
    timings = [{"update_step": 0, "prediction_from": 0, "seconds": time.perf_counter() - start}]
    episode_idx, frame_idx = dataset._global_to_episode_frame(global_idx)  # noqa: SLF001
    real_steps = min(dataset.action_horizon, dataset.episode_infos[episode_idx].length_30hz - frame_idx)
    last_frozen = 0
    for offset in sorted(set(update_steps)):
        frozen_until = min(dataset.action_horizon, offset + delay)
        if offset <= 0 or offset >= real_steps:
            continue
        if frozen_until >= real_steps and real_steps < dataset.action_horizon:
            continue
        if offset < last_frozen:
            raise ValueError("An update cannot arrive before the previous simulated inference finishes")
        previous = np.asarray(result["actions"]).copy()
        request = {
            "new_chunk": False,
            "plan_id": result["plan_id"],
            "rtc_prefix_mask": np.arange(dataset.action_horizon) < frozen_until,
            "rtc_prefix_actions": previous[:frozen_until],
        }
        if frozen_until < dataset.action_horizon:
            updated = dataset.get_rtc_sample(global_idx, update_step=offset, delay=delay)
            np.testing.assert_array_equal(updated["rtc_prefix_mask"], request["rtc_prefix_mask"])
            request["tactiles"] = updated["tactile"]
        start = time.perf_counter()
        result = policy.infer(request)
        elapsed = time.perf_counter() - start
        if result["prediction_from"] != frozen_until:
            raise ValueError("Server RTC boundary differs from the committed execution prefix")
        np.testing.assert_allclose(result["actions"][:frozen_until], previous[:frozen_until], atol=1e-6)
        timings.append({"update_step": offset, "prediction_from": frozen_until, "seconds": elapsed})
        last_frozen = frozen_until
        if frozen_until == dataset.action_horizon:
            break
    return result, sample, timings, real_steps


def compute_metrics(result, sample, *, single_arm_action_rep_dim=48, real_steps=30):
    joints, gripper = get_daimon_ftp1_layout_indices(single_arm_action_rep_dim, arm_side="left")
    robot_slots = [*joints, *gripper]
    contact_slots = get_daimon_contact_layout_indices(sample["actions"].shape[-1])
    prediction = np.asarray(result["actions"])[:real_steps]
    target = sample["actions"][:real_steps]
    error = prediction[:, robot_slots] - target[:, robot_slots]
    probability = np.clip(prediction[:, contact_slots], 0, 1)
    truth = target[:, contact_slots].astype(bool)
    predicted_contact = probability >= 0.5
    tp = (predicted_contact & truth).sum(axis=0)
    fp = (predicted_contact & ~truth).sum(axis=0)
    fn = (~predicted_contact & truth).sum(axis=0)
    return {
        "joint_rmse": float(np.sqrt(np.mean(error[:, :6] ** 2))),
        "gripper_rmse": float(np.sqrt(np.mean(error[:, 6] ** 2))),
        "contact_accuracy_left_right": (predicted_contact == truth).mean(axis=0).tolist(),
        "contact_f1_left_right": (2 * tp / np.maximum(2 * tp + fp + fn, 1)).tolist(),
        "contact_brier_left_right": np.mean((probability - truth) ** 2, axis=0).tolist(),
    }


def validate_server_metadata(metadata):
    if metadata.get("policy") != "ftp1_daimon_tactile_rtc":
        raise ValueError("The server must expose the tactile RTC protocol")
    if metadata.get("daimon_action_layout_version") != DAIMON_TACTILE_RTC_LAYOUT_VERSION:
        raise ValueError("The server checkpoint must use the current row-aligned tactile RTC layout")


def make_raw_dataset(
    episode,
    *,
    image_size=224,
    single_arm=48,
    reserved=15,
    delay=3,
    prompt="Manipulate the chip using visual and tactile feedback.",
):
    config = SimpleNamespace(
        data_dir=str(episode),
        lerobot_data_dir=str(episode),
        data_dirs=[],
        repo_id="evaluation",
        assets_dirs=Path("/tmp/ftp1-tactile-rtc-eval"),
        image_size=image_size,
        tactile_history_frames=6,
        tactile_modality="defm_change",
        tactile_sensor_name="daimon",
        single_arm_action_rep_dim=single_arm,
        reserved_action_dim=reserved,
        action_joint_rep="relative",
        prompt=prompt,
        use_val_dataset=False,
        seed=42,
        rtc_max_delay=delay,
        daimon_video_backend="episode_cache",
        max_episode_cache_size=1,
    )
    dataset = DaimonTactileRTCDataset(config, 30)
    dataset.set_skip_normalization(True)
    return dataset


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data_dir", default="/workspace/mnt/lingao/data/sl_tactile/sl_tactile/test_chip")
    parser.add_argument("--episode", default=None)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--prompt", default="Manipulate the chip using visual and tactile feedback.")
    parser.add_argument("--checkpoint_dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--update_steps", type=int, nargs="*", default=[10, 20])
    parser.add_argument("--delay", type=int, default=3)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("debug/daimon_tactile_rtc_eval.npz"))
    args = parser.parse_args()
    if (args.checkpoint_dir is None) == (args.host is None):
        parser.error("Provide exactly one of --checkpoint_dir or --host")
    if args.delay < 0 or args.frame < 0:
        parser.error("--delay and --frame must be non-negative")
    root = Path(args.data_dir)
    episode = root / args.episode if args.episode else next(iter(sorted(root.glob("episode_*"))), root)
    if args.host:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        policy = WebsocketClientPolicy(host=args.host, port=args.port)
        metadata = policy.get_server_metadata()
        validate_server_metadata(metadata)
        single_arm = int(metadata["single_arm_action_rep_dim"])
        reserved = int(metadata["reserved_action_dim"])
        image_size = int(metadata.get("image_size", 224))
    else:
        from openpi.policies.daimon_tactile_rtc_policy import FTP1DaimonTactileRTCPolicy
        from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper
        from scripts.serve_ftp1_daimon_policy import _load_checkpoint_action_contract
        from scripts.serve_ftp1_daimon_policy import _validate_tactile_rtc_model_contract

        wrapper = FTP1InferenceWrapper(
            checkpoint_dir=args.checkpoint_dir,
            domain_name="daimon",
            device=args.device,
            num_inference_steps=args.num_inference_steps,
        )
        _validate_tactile_rtc_model_contract(wrapper.model_config)
        contract = _load_checkpoint_action_contract(wrapper.ckpt_dir)
        if not getattr(wrapper.model_config, "tactile_rtc", False) or (
            contract.get("daimon_action_layout_version") != DAIMON_TACTILE_RTC_LAYOUT_VERSION
        ):
            raise ValueError(
                "Evaluation requires a current row-aligned tactile RTC checkpoint and its matching normalization"
            )
        single_arm = int(contract.get("single_arm_action_rep_dim") or 48)
        reserved = int(contract.get("reserved_action_dim") or 15)
        image_size = next(iter(wrapper.tactile_key_shape_map.values()))[-3]
        policy = FTP1DaimonTactileRTCPolicy(wrapper, single_arm_action_rep_dim=single_arm)
    dataset = make_raw_dataset(
        episode, image_size=image_size, single_arm=single_arm, reserved=reserved, delay=args.delay, prompt=args.prompt
    )
    if args.frame >= len(dataset):
        parser.error("--frame exceeds the selected episode")
    result, sample, timings, real_steps = run_chunk(
        policy, dataset, args.frame, update_steps=args.update_steps, delay=args.delay
    )
    metrics = compute_metrics(result, sample, single_arm_action_rep_dim=single_arm, real_steps=real_steps)
    metrics.update({"episode": str(episode), "frame": args.frame, "timings": timings})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        predicted=result["actions"],
        target=sample["actions"],
        contact_probabilities=result["contact_probabilities"],
        real_steps=real_steps,
    )
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
