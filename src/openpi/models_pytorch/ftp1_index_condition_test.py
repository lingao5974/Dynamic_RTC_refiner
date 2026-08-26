from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
from openpi.models_pytorch.ftp1_pytorch import FTP1VLMCache
from openpi.models_pytorch.ftp1_pytorch import FTP1Pytorch


def _index_only_model() -> FTP1Pytorch:
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(action_horizon=30)
    model.vlm_cache_num_layers = 1
    model.use_action_index_condition = True
    model.action_index_proj = nn.Linear(30, 5, bias=False)
    model.state_index_proj = nn.Linear(30, 7, bias=False)
    model.tactile_index_proj = nn.Linear(30, 9, bias=False)
    return model


def test_action_index_is_a_30_way_condition_for_all_three_branches() -> None:
    model = _index_only_model()
    action, state, tactile = model._embed_action_index(torch.tensor([0, 29]), 2, torch.device("cpu"))  # noqa: SLF001

    assert action.shape == (2, 5)
    assert state.shape == (2, 7)
    assert tactile.shape == (2, 9)


def test_action_index_projection_respects_mixed_precision_weights() -> None:
    model = _index_only_model().to(dtype=torch.bfloat16)

    action, state, tactile = model._embed_action_index(torch.tensor([6]), 1, torch.device("cpu"))  # noqa: SLF001

    assert action.dtype == torch.bfloat16
    assert state.dtype == torch.bfloat16
    assert tactile.dtype == torch.bfloat16


@pytest.mark.parametrize("value", [-1, 30])
def test_action_index_rejects_values_outside_the_chunk(value: int) -> None:
    model = _index_only_model()

    with pytest.raises(ValueError, match=r"\[0, 30\)"):
        model._embed_action_index(torch.tensor([value]), 1, torch.device("cpu"))  # noqa: SLF001


def test_index_condition_requires_the_30_frame_contract() -> None:
    with pytest.raises(ValueError, match="action_horizon=30"):
        FTP1ModelConfig(action_horizon=29, use_action_index_condition=True)


def test_index_condition_requires_an_explicit_index() -> None:
    model = _index_only_model()

    with pytest.raises(ValueError, match="action_index is required"):
        model._embed_action_index(None, 1, torch.device("cpu"))  # noqa: SLF001


def test_indexed_cache_contract_rejects_state_in_vlm_prefix() -> None:
    with pytest.raises(ValueError, match="state_input_mode='vl_expert'"):
        FTP1ModelConfig(state_input_mode="vl_expert", use_action_index_condition=True)


def test_vlm_cache_is_bound_to_the_creating_model() -> None:
    model = _index_only_model()
    past_key_values = DynamicCache()
    key = torch.zeros(1, 1, 3, 2)
    past_key_values.update(key, key.clone(), 0)
    cache = FTP1VLMCache(
        past_key_values=past_key_values,
        prefix_pad_masks=torch.ones(1, 3, dtype=torch.bool),
        prefix_position_ids=torch.arange(3).unsqueeze(0),
        model_id=id(model),
    )

    model._validate_vlm_cache(cache, 1, torch.device("cpu"))  # noqa: SLF001

    other_model = _index_only_model()
    with pytest.raises(ValueError, match="different model instance"):
        other_model._validate_vlm_cache(cache, 1, torch.device("cpu"))  # noqa: SLF001
