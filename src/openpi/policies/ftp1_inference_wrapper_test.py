from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi.models_pytorch.ftp1_pytorch import apply_rtc_hard_constraint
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


def test_indexed_observation_keeps_chunk_start_state_and_layout_mask() -> None:
    wrapper = _wrapper_without_checkpoint()
    wrapper.model.config.use_action_index_condition = True
    state = np.full((1, 120), 5.0, dtype=np.float32)
    chunk_start_state = np.full((1, 120), 1.0, dtype=np.float32)

    observation = wrapper.build_observation(
        images={"camera_front_rgb_0": np.zeros((8, 8, 3), dtype=np.uint8)},
        state=state,
        chunk_start_state=chunk_start_state,
        prompt="test.",
        action_index=2,
    )

    torch.testing.assert_close(observation.state[0, 0], torch.full((120,), 5.0))
    torch.testing.assert_close(observation.chunk_start_state[0, 0], torch.full((120,), 1.0))
    assert observation.action_masks.all()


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

    frozen = apply_rtc_hard_constraint(
        latent=torch.zeros((1, 4, 2)),
        flow_time=torch.tensor(0.0),
        base_noise=torch.ones((1, 4, 2)),
        prefix_actions=torch.from_numpy(rtc_prefix[None, ...]),
        frozen_mask=torch.ones((1, 4, 2), dtype=torch.bool),
    )
    frozen_raw = wrapper.denormalize_action(frozen[0].numpy())
    np.testing.assert_allclose(frozen_raw, raw_actions, atol=1e-5)
