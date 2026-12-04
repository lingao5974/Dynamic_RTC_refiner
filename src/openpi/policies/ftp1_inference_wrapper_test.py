import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi.models_pytorch.ftp1_pytorch import apply_rtc_clean_constraint
from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper


def _wrapper_without_checkpoint() -> FTP1InferenceWrapper:
    wrapper = object.__new__(FTP1InferenceWrapper)
    wrapper.device = torch.device("cpu")
    wrapper.skip_normalization = True
    wrapper.domain_name = "daimon"
    wrapper.model = SimpleNamespace(config=SimpleNamespace(action_horizon=4), action_dim=120)
    wrapper.model_config = SimpleNamespace(use_tactile_input=True)
    wrapper.tactile_key_shape_map = {"left_left_defm": (9, 1, 8, 8, 3)}
    wrapper._tokenize_prompt = lambda _: (  # noqa: SLF001
        np.zeros((5,), dtype=np.int64),
        np.ones((5,), dtype=np.bool_),
    )
    return wrapper


@pytest.mark.parametrize("num_inference_steps", [0, -1])
def test_wrapper_rejects_nonpositive_inference_steps_before_loading_checkpoint(num_inference_steps: int) -> None:
    with pytest.raises(ValueError, match="num_inference_steps must be a positive integer"):
        FTP1InferenceWrapper(
            checkpoint_dir="does-not-need-to-exist",
            domain_name="daimon",
            device="cpu",
            num_inference_steps=num_inference_steps,
        )


def _build_observation(wrapper: FTP1InferenceWrapper, tactile: np.ndarray):
    return wrapper.build_observation(
        images={"camera_front_rgb_0": np.zeros((8, 8, 3), dtype=np.uint8)},
        state=np.zeros((1, 120), dtype=np.float32),
        prompt="test.",
        tactiles={"left_left_defm": tactile},
        tactile_function_areas={"left_left_defm": [0]},
        tactile_sensors={"left_left_defm": "daimon"},
        action_mask=np.ones((1, 4, 120), dtype=np.float32),
    )


def test_build_observation_adds_exactly_one_tactile_batch_dimension() -> None:
    wrapper = _wrapper_without_checkpoint()
    unbatched = np.zeros((9, 1, 8, 8, 3), dtype=np.float32)
    already_batched = unbatched[None, ...]

    unbatched_observation = _build_observation(wrapper, unbatched)
    batched_observation = _build_observation(wrapper, already_batched)

    assert unbatched_observation.tactiles["left_left_defm"].shape == (1, 9, 1, 8, 8, 3)
    assert batched_observation.tactiles["left_left_defm"].shape == (1, 9, 1, 8, 8, 3)


def test_build_observation_rejects_tactile_shape_mismatch() -> None:
    wrapper = _wrapper_without_checkpoint()
    with pytest.raises(ValueError, match="tactile.*shape mismatch"):
        _build_observation(wrapper, np.zeros((8, 1, 8, 8, 3), dtype=np.float32))




@pytest.mark.parametrize(
    ("norm_type", "params", "model_value", "ordinary_clipped_value"),
    [
        (
            "quantile",
            {"q01": np.zeros(2, dtype=np.float32), "q99": np.ones(2, dtype=np.float32)},
            3.0,
            2.0,
        ),
        (
            "zscore",
            {"mean": np.zeros(2, dtype=np.float32), "std": np.ones(2, dtype=np.float32)},
            20.0,
            10.0,
        ),
    ],
)
def test_rtc_action_normalization_exactly_inverts_denormalization_outside_clip_range(
    norm_type: str,
    params: dict,
    model_value: float,
    ordinary_clipped_value: float,
) -> None:
    wrapper = _wrapper_without_checkpoint()
    wrapper.skip_normalization = False
    wrapper.model.action_dim = 2
    wrapper.domain_norm_stats = {
        "norm_time_dim": False,
        "norm_type": norm_type,
        "params": {"actions": params},
        "norm_dim": {"actions": np.asarray([0, 1])},
        "data_dim": {"actions": 2},
    }
    wrapper.shared_norm_stats = None
    model_actions = np.full((4, 2), model_value, dtype=np.float32)
    raw_actions = wrapper.denormalize_action(model_actions)

    ordinary = wrapper.normalize_action(raw_actions)
    rtc_prefix = wrapper.normalize_action_for_rtc(raw_actions)

    np.testing.assert_allclose(ordinary, ordinary_clipped_value, atol=1e-5)
    np.testing.assert_allclose(rtc_prefix, model_actions, atol=1e-5)

    frozen = apply_rtc_clean_constraint(
        latent=torch.zeros((1, 4, 2)),
        prefix_actions=torch.from_numpy(rtc_prefix[None, ...]),
        clean_mask=torch.ones((1, 4, 2), dtype=torch.bool),
    )
    frozen_raw = wrapper.denormalize_action(frozen[0].numpy())
    np.testing.assert_allclose(frozen_raw, raw_actions, atol=1e-5)


def _rtc_wrapper_with_loaded_metadata(tmp_path, config_domain="daimon"):
    """Load the real checkpoint-side JSON metadata, avoiding model weights."""
    entries = {
        "left_left_defm": {"shape": [6, 1, 8, 8, 3], "function_areas": [0], "sensor": "daimon", "type": "image"},
        "left_right_defm": {"shape": [6, 1, 8, 8, 3], "function_areas": [1], "sensor": "daimon", "type": "image"},
    }
    path = tmp_path / "tactile_input_config.json"
    path.write_text(json.dumps({config_domain: entries}))
    wrapper = _wrapper_without_checkpoint()
    wrapper.num_inference_steps = 10
    wrapper.tactile_input_config_file = None
    wrapper.model_config = SimpleNamespace(
        use_tactile_input=True,
        action_dim=120,
        action_horizon=30,
        tactile_input_config_file=str(path),
    )
    wrapper.model = SimpleNamespace(config=SimpleNamespace(tactile_rtc=True, action_horizon=30), action_dim=120)
    wrapper._load_tactile_type_map()  # noqa: SLF001
    calls = []

    def sample_actions(device, observation, **kwargs):
        calls.append(observation)
        actions = torch.zeros(1, 30, 120)
        return (actions, SimpleNamespace(observation=observation)) if kwargs["return_flow_cache"] else actions

    wrapper.model.sample_actions = sample_actions
    request = {
        "images": {"camera_front_rgb_0": np.zeros((8, 8, 3), np.uint8)},
        "state": np.zeros((1, 120), np.float32),
        "prompt": "test",
        "tactiles": {key: np.zeros(entry["shape"], np.float32) for key, entry in entries.items()},
        "action_mask": np.ones((1, 30, 120), np.float32),
    }
    return wrapper, calls, request


@pytest.mark.parametrize("config_domain", ["daimon", "recording_domain"])
def test_tactile_rtc_loads_omitted_static_metadata_from_checkpoint(tmp_path, config_domain):
    wrapper, calls, request = _rtc_wrapper_with_loaded_metadata(tmp_path, config_domain)
    _, cache = wrapper.infer_tactile_rtc(**request)
    for key, area in (("left_left_defm", 0), ("left_right_defm", 1)):
        torch.testing.assert_close(calls[0].tactile_function_areas[key], torch.tensor([[area]]))
        assert calls[0].tactile_sensors[key] == ["daimon"]
    wrapper.infer_tactile_rtc(
        tactiles=request["tactiles"],
        flow_cache=cache,
        rtc_prefix_actions=np.zeros((30, 120), np.float32),
        rtc_prefix_mask=np.arange(30) < 13,
    )
    assert calls[1].tactile_function_areas is cache.observation.tactile_function_areas
    assert calls[1].tactile_sensors is cache.observation.tactile_sensors


@pytest.mark.parametrize(
    "metadata",
    [
        {"tactile_function_areas": {"left_left_defm": [1], "left_right_defm": [0]}},
        {"tactile_sensors": {"left_left_defm": "other_sensor", "left_right_defm": "daimon"}},
    ],
)
def test_tactile_rtc_rejects_metadata_changes_before_inference(tmp_path, metadata):
    wrapper, calls, request = _rtc_wrapper_with_loaded_metadata(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        wrapper.infer_tactile_rtc(**request, **metadata)
    assert not calls
    _, cache = wrapper.infer_tactile_rtc(**request)
    with pytest.raises(ValueError, match="does not match"):
        wrapper.infer_tactile_rtc(
            tactiles=request["tactiles"],
            flow_cache=cache,
            rtc_prefix_actions=np.zeros((30, 120), np.float32),
            rtc_prefix_mask=np.arange(30) < 13,
            **metadata,
        )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "mask",
    [
        (np.arange(30) < 13).astype(np.int32),
        np.arange(31) < 13,
        np.zeros(30, bool),
        np.isin(np.arange(30), [0, 2]),
    ],
)
def test_tactile_rtc_wrapper_rejects_invalid_prefix_masks(tmp_path, mask):
    wrapper, calls, request = _rtc_wrapper_with_loaded_metadata(tmp_path)
    _, cache = wrapper.infer_tactile_rtc(**request)
    with pytest.raises(ValueError, match="prefix|RTC mask"):
        wrapper.infer_tactile_rtc(
            tactiles=request["tactiles"],
            flow_cache=cache,
            rtc_prefix_actions=np.zeros((30, 120), np.float32),
            rtc_prefix_mask=mask,
        )
    assert len(calls) == 1


@pytest.mark.parametrize("actions", [np.zeros((13, 120), np.float32), np.full((30, 120), np.nan, np.float32)])
def test_tactile_rtc_wrapper_rejects_invalid_prefix_actions(tmp_path, actions):
    wrapper, calls, request = _rtc_wrapper_with_loaded_metadata(tmp_path)
    _, cache = wrapper.infer_tactile_rtc(**request)
    with pytest.raises(ValueError, match="rtc_prefix_actions"):
        wrapper.infer_tactile_rtc(
            tactiles=request["tactiles"],
            flow_cache=cache,
            rtc_prefix_actions=actions,
            rtc_prefix_mask=np.arange(30) < 13,
        )
    assert len(calls) == 1
