from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from openpi.daimon_action_layout import DAIMON_TACTILE_RTC_LAYOUT_VERSION
from openpi.policies.daimon_tactile_rtc_policy import FTP1DaimonTactileRTCPolicy
from scripts.eval_daimon_tactile_rtc import compute_metrics
from scripts.eval_daimon_tactile_rtc import run_chunk
from scripts.eval_daimon_tactile_rtc import validate_server_metadata


@pytest.mark.parametrize(
    ("update_steps", "boundaries"),
    [([10, 20], [0, 13, 23]), ([10, 20, 28, 29], [0, 13, 23, 30])],
)
def test_offline_client_stitches_updates_at_actual_takeover_boundaries(update_steps, boundaries):
    requests = []
    cache = object()

    def infer(**kwargs):
        requests.append(kwargs)
        return requests[0]["action_mask"][0] * len(requests), cache

    wrapper = SimpleNamespace(get_action_dim=lambda: 120, get_action_horizon=lambda: 30, infer_tactile_rtc=infer)
    policy = FTP1DaimonTactileRTCPolicy(wrapper)

    def get_sample(idx, *, update_step, delay):
        assert update_step < 27, "A fully committed chunk needs no further tactile reads"
        return {
            "image": {},
            "state": np.zeros((1, 120), np.float32),
            "prompt": "test",
            "tactile": {"touch": np.full((6, 1, 8, 8, 3), update_step, np.uint8)},
            "tactile_function_area": {"touch": [0]},
            "tactile_sensor": {"touch": "daimon"},
            "rtc_prefix_mask": np.arange(30) < (update_step + delay if update_step else 0),
            "actions": np.zeros((30, 120), np.float32),
        }

    dataset = SimpleNamespace(
        get_rtc_sample=get_sample,
        action_horizon=30,
        _global_to_episode_frame=lambda idx: (0, idx),
        episode_infos=[SimpleNamespace(length_30hz=30)],
    )
    result, sample, timings, real_steps = run_chunk(policy, dataset, 0, update_steps=update_steps, delay=3)
    layout = requests[0]["action_mask"][0]
    np.testing.assert_array_equal(result["actions"][:13], layout[:13])
    np.testing.assert_array_equal(result["actions"][13:23], layout[13:23] * 2)
    np.testing.assert_array_equal(result["actions"][23:], layout[23:] * 3)
    assert [row["prediction_from"] for row in timings] == boundaries
    assert len(requests) == 3
    assert real_steps == 30
    for request in requests[1:]:
        assert not {"state", "images", "prompt", "action_index"} & request.keys()
        assert request["flow_cache"] is cache
    metrics = compute_metrics(result, sample, real_steps=real_steps)
    assert metrics["joint_rmse"] > 0
    assert metrics["contact_accuracy_left_right"] == [0, 0]


def test_clients_reject_the_previous_misaligned_checkpoint_contract():
    metadata = {
        "policy": "ftp1_daimon_tactile_rtc",
        "daimon_action_layout_version": "left_arm_v15_chunk_start_relative_tactile_rtc_contact2",
    }
    with pytest.raises(ValueError, match="row-aligned"):
        validate_server_metadata(metadata)
    metadata["daimon_action_layout_version"] = DAIMON_TACTILE_RTC_LAYOUT_VERSION
    validate_server_metadata(metadata)


@pytest.mark.parametrize(
    "launcher", ["train_daimon_tactile_rtc.sh", "train_daimon_ftp1_mix.sh", "train_daimon_ftp1_mix_2node_16gpu.sh"]
)
def test_training_launchers_reject_silently_ignored_command_line_options(launcher):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["bash", str(root / "scripts_exp_lerobot/daimon" / launcher), "--num_train_steps=2"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "NUM_TRAIN_STEPS=2" in result.stderr
