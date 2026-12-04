import numpy as np

from scripts.plot_daimon_raw_client_inference import _plot
from scripts.plot_daimon_raw_client_inference import _resolve_episode


def test_current_rtc_plot_writes_joint_and_gripper_figure(tmp_path):
    output = tmp_path / "trajectory.png"
    _plot(np.zeros((30, 7)), np.ones((30, 7)), output, "RTC")
    assert output.is_file()
    assert output.stat().st_size > 0


def test_episode_selection_resolves_explicit_episode(tmp_path):
    episode = tmp_path / "episode_001"
    episode.mkdir()
    assert _resolve_episode(tmp_path, "episode_001") == episode
