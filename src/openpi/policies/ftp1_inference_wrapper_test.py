from types import SimpleNamespace

import numpy as np
import pytest
import torch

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
