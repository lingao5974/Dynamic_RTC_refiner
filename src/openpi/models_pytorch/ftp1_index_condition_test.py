from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
from openpi.models_pytorch.ftp1_pytorch import FTP1Pytorch
from openpi.models_pytorch.ftp1_pytorch import FTP1VLMCache
from openpi.models_pytorch.ftp1_pytorch import apply_rtc_clean_constraint
from openpi.models_pytorch.ftp1_pytorch import build_indexed_action_token_mask
from openpi.models_pytorch.ftp1_pytorch import build_per_action_flow_time
from openpi.models_pytorch.ftp1_pytorch import build_rtc_clean_prefix_mask
from openpi.models_pytorch.ftp1_pytorch import build_rtc_preserved_output_mask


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


def _indexed_forward_validation_model(action_masks, action_loss_weights) -> FTP1Pytorch:
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)
    model.use_action_index_condition = True
    model.action_dim = 1
    model._embed_action_index = lambda *args: (None, None, None)  # noqa: SLF001
    model._preprocess_observation = lambda observation, train: (  # noqa: SLF001
        [],
        [],
        None,
        None,
        torch.zeros(1, 1, 1),
        None,
        torch.zeros(1, 1, 1),
        None,
        None,
        None,
        None,
        None,
        action_masks,
        action_loss_weights,
        torch.tensor([25]),
    )
    return model


@pytest.mark.parametrize(
    ("action_masks", "action_loss_weights", "message"),
    [
        (None, torch.ones(1, 30, 1), "requires action_masks"),
        (torch.ones(1, 30, 1), None, "requires action_loss_weights"),
    ],
)
def test_indexed_training_requires_explicit_supervision_masks(action_masks, action_loss_weights, message) -> None:
    model = _indexed_forward_validation_model(action_masks, action_loss_weights)

    with pytest.raises(ValueError, match=message):
        model.forward(None, torch.zeros(1, 30, 1))


def test_indexed_training_rejects_a_sample_without_supervised_elements() -> None:
    model = _indexed_forward_validation_model(
        torch.ones(1, 30, 1),
        torch.zeros(1, 30, 1),
    )

    with pytest.raises(ValueError, match="at least one supervised valid element"):
        model.forward(None, torch.zeros(1, 30, 1))


def test_chunk_start_and_current_state_use_distinct_learned_positions() -> None:
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)
    model.use_action_index_condition = True
    model.state_encoder = nn.Identity()
    model.state_position_embedding = nn.Embedding(2, 3)
    with torch.no_grad():
        model.state_position_embedding.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                ]
            )
        )

    state = torch.zeros(1, 1, 3)
    _, chunk_start, _, _ = model._encode_state_tokens(state, None, position_id=0)  # noqa: SLF001
    _, current, _, _ = model._encode_state_tokens(state, None, position_id=1)  # noqa: SLF001

    torch.testing.assert_close(chunk_start[0, 0], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(current[0, 0], torch.tensor([4.0, 5.0, 6.0]))


def test_indexed_masks_separate_executed_committed_and_predicted_actions() -> None:
    action_masks = torch.ones(2, 30, 3, dtype=torch.bool)
    action_masks[:, :, 2] = False

    preserved = build_rtc_preserved_output_mask(
        torch.tensor([0, 5]),
        action_horizon=30,
        frozen_future_steps=3,
        action_masks=action_masks,
    )
    clean = build_rtc_clean_prefix_mask(
        torch.tensor([0, 5]),
        action_horizon=30,
        frozen_future_steps=3,
        action_masks=action_masks,
    )
    tokens = build_indexed_action_token_mask(
        torch.tensor([0, 5]),
        action_horizon=30,
        action_masks=action_masks,
    )

    assert not preserved[0].any()
    assert preserved[1, :8, :2].all()
    assert not preserved[1, 8:].any()
    assert not preserved[:, :, 2].any()
    assert not clean[0].any()
    assert not clean[1, :5].any()
    assert clean[1, 5:8, :2].all()
    assert not clean[1, 8:].any()
    assert tokens[0].all()
    assert not tokens[1, :5].any()
    assert tokens[1, 5:].all()


def test_rtc_clean_constraint_is_exact_at_every_flow_step() -> None:
    latent = torch.full((1, 4, 1), 9.0)
    previous = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1)
    frozen = torch.tensor([[[True], [True], [False], [False]]])

    constrained = apply_rtc_clean_constraint(latent, previous, frozen)

    torch.testing.assert_close(constrained[:, :2], previous[:, :2])
    torch.testing.assert_close(constrained[:, 2:], latent[:, 2:])


def test_index_10_uses_clean_time_only_for_actions_10_through_12() -> None:
    action_masks = torch.ones(1, 30, 1, dtype=torch.bool)
    action_index = torch.tensor([10])
    token_mask = build_indexed_action_token_mask(
        action_index,
        action_horizon=30,
        action_masks=action_masks,
    )
    clean_mask = build_rtc_clean_prefix_mask(
        action_index,
        action_horizon=30,
        frozen_future_steps=3,
        action_masks=action_masks,
    )

    action_time = build_per_action_flow_time(
        torch.tensor([0.6]),
        batch_size=1,
        action_horizon=30,
        clean_prefix_mask=clean_mask,
        action_token_masks=token_mask,
    )

    torch.testing.assert_close(action_time[:, :13], torch.zeros(1, 13))
    torch.testing.assert_close(action_time[:, 13:], torch.full((1, 17), 0.6))


@pytest.mark.parametrize("num_steps", [2, 5, 7])
def test_sample_actions_applies_rtc_constraint_inside_euler_loop(num_steps: int) -> None:
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(action_horizon=5, action_dim=1, use_tactile_input=False)
    model.state_input_mode = "none"
    model.use_tactile_expert_branch = False
    model.use_action_index_condition = True
    model._preprocess_observation = lambda observation, train: (  # noqa: SLF001
        [],
        [],
        None,
        None,
        observation.state,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        torch.ones(1, 5, 1, dtype=torch.bool),
        None,
        torch.tensor([1]),
    )
    model._embed_action_index = lambda *args: (None, None, None)  # noqa: SLF001
    model._validate_vlm_cache = lambda *args: None  # noqa: SLF001
    model._resolve_attn_implementation = lambda **kwargs: "eager"  # noqa: SLF001
    denoise_calls = []

    def denoise_step(*args, **kwargs):
        denoise_calls.append((args[3].clone(), kwargs["action_token_masks"].clone()))
        return torch.zeros_like(args[2])

    model.denoise_step = denoise_step
    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(
            language_model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"))
        ),
        gemma_expert=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"))),
    )
    cache = FTP1VLMCache(
        past_key_values=DynamicCache(),
        prefix_pad_masks=torch.ones(1, 1, dtype=torch.bool),
        prefix_position_ids=torch.zeros(1, 1, dtype=torch.long),
        model_id=id(model),
    )
    previous = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0]]])

    sampled = model.sample_actions(
        torch.device("cpu"),
        SimpleNamespace(state=torch.zeros(1, 1, 1)),
        noise=torch.full_like(previous, -3.0),
        num_steps=num_steps,
        vlm_cache=cache,
        rtc_prefix_actions=previous,
        rtc_frozen_future_steps=3,
    )

    assert torch.equal(sampled[:, :4], previous[:, :4])
    torch.testing.assert_close(sampled[:, 4:], torch.full((1, 1, 1), -3.0))
    for per_action_time, token_mask in denoise_calls:
        assert per_action_time.shape == (1, 5)
        torch.testing.assert_close(per_action_time[:, 1:4], torch.zeros(1, 3))
        assert per_action_time[:, 4].item() > 0
        assert torch.equal(token_mask, torch.tensor([[False, True, True, True, True]]))


@pytest.mark.parametrize("num_steps", [0, -1])
def test_sample_actions_rejects_nonpositive_step_count(num_steps: int) -> None:
    model = FTP1Pytorch.__new__(FTP1Pytorch)
    nn.Module.__init__(model)

    with pytest.raises(ValueError, match="num_steps must be a positive integer"):
        model.sample_actions(
            torch.device("cpu"),
            SimpleNamespace(state=torch.zeros(1, 1, 1)),
            num_steps=num_steps,
        )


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
